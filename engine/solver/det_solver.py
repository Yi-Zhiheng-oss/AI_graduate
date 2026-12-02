"""
RT-DETRv4: Painlessly Furthering Real-Time Object Detection with Vision Foundation Models
Copyright (c) 2025 The RT-DETRv4 Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import time
import json
import datetime
import math

import torch

from ..misc import dist_utils, stats

from ._solver import BaseSolver
from .det_engine import train_one_epoch, evaluate
from ..optim.lr_scheduler import FlatCosineLRScheduler


class DecoupledGAMController:
    """FG/BG-Decoupled Gradient Adaptive Modulation controller.

    At the end of each epoch, independently updates the foreground / background
    distillation weights (lambda_fg, lambda_bg) in `criterion.weight_dict`
    following the remote-boundary feedback rule, so that the F5 gradient
    ratios r_fg / r_bg converge to their target bands [rho-delta, rho+delta].
    """

    def __init__(self, cfg: dict):
        cfg = cfg or {}
        self.enabled = cfg.get('enabled', False) and cfg.get('decoupled', False)
        self.rho_fg = float(cfg.get('rho_fg', 20.0))
        self.delta_fg = float(cfg.get('delta_fg', 5.0))
        self.min_w_fg = float(cfg.get('min_weight_fg', 0.5))
        self.max_w_fg = float(cfg.get('max_weight_fg', 100.0))

        self.rho_bg = float(cfg.get('rho_bg', 2.0))
        self.delta_bg = float(cfg.get('delta_bg', 1.0))
        self.min_w_bg = float(cfg.get('min_weight_bg', 0.0))
        self.max_w_bg = float(cfg.get('max_weight_bg', 10.0))

    @staticmethod
    def _boundary_update(lam: float, r_avg, rho: float, delta: float, min_w: float, max_w: float) -> float:
        if r_avg is None or r_avg <= 1e-6:
            return lam
        if r_avg > rho + delta:
            new_lam = lam * ((rho - delta) / r_avg)
        elif r_avg < rho - delta:
            new_lam = lam * ((rho + delta) / r_avg)
        else:
            new_lam = lam
        return float(max(min_w, min(max_w, new_lam)))

    def step_epoch(self, criterion, gam_stats: dict):
        if not self.enabled or not gam_stats:
            return None

        wd = criterion.weight_dict
        cur_fg = float(wd.get('loss_distill_fg', 15.0))
        cur_bg = float(wd.get('loss_distill_bg', 1.0))

        new_fg = self._boundary_update(
            cur_fg, gam_stats.get('avg_r_fg'), self.rho_fg, self.delta_fg, self.min_w_fg, self.max_w_fg
        )
        new_bg = self._boundary_update(
            cur_bg, gam_stats.get('avg_r_bg'), self.rho_bg, self.delta_bg, self.min_w_bg, self.max_w_bg
        )

        wd['loss_distill_fg'] = new_fg
        wd['loss_distill_bg'] = new_bg

        return {
            'avg_r_fg': gam_stats.get('avg_r_fg'),
            'avg_r_bg': gam_stats.get('avg_r_bg'),
            'lambda_fg': new_fg,
            'lambda_bg': new_bg,
        }


class DetSolver(BaseSolver):

    def fit(self, ):
        self.train()
        args = self.cfg

        n_parameters, model_stats = stats(self.cfg)
        print(model_stats)
        print("-"*42 + "Start training" + "-"*43)

        self.self_lr_scheduler = False
        if args.lrsheduler is not None:
            iter_per_epoch = len(self.train_dataloader)
            print("     ## Using Self-defined Scheduler-{} ## ".format(args.lrsheduler))
            self.lr_scheduler = FlatCosineLRScheduler(self.optimizer, args.lr_gamma, iter_per_epoch, total_epochs=args.epoches,
                                                warmup_iter=args.warmup_iter, flat_epochs=args.flat_epoch, no_aug_epochs=args.no_aug_epoch)
            self.self_lr_scheduler = True
        n_parameters = sum([p.numel() for p in self.model.parameters() if p.requires_grad])
        print(f'number of trainable parameters: {n_parameters}')

        top1 = 0
        best_stat = {'epoch': -1, }
        # evaluate again before resume training
        if self.last_epoch > 0:
            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )
            for k in test_stats:
                best_stat['epoch'] = self.last_epoch
                best_stat[k] = test_stats[k][0]
                top1 = test_stats[k][0]
                print(f'best_stat: {best_stat}')

        best_stat_print = best_stat.copy()
        start_time = time.time()
        start_epoch = self.last_epoch + 1

        # FG/BG-Decoupled GAM controller
        adaptive_cfg = getattr(self.criterion, 'distill_adaptive_params', None) or {}
        decoupled_gam = DecoupledGAMController(adaptive_cfg)

        for epoch in range(start_epoch, args.epoches):

            self.train_dataloader.set_epoch(epoch)
            # self.train_dataloader.dataset.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            if epoch == self.train_dataloader.collate_fn.stop_epoch:
                self.load_resume_state(str(self.output_dir / 'best_stg1.pth'))
                self.ema.decay = self.train_dataloader.collate_fn.ema_restart_decay
                print(f'Refresh EMA at epoch {epoch} with decay {self.ema.decay}')

            train_stats, grad_percentages = train_one_epoch(
                self.self_lr_scheduler,
                self.lr_scheduler,
                self.model,
                self.criterion,
                self.train_dataloader,
                self.optimizer,
                self.device,
                epoch,
                max_norm=args.clip_max_norm,
                print_freq=args.print_freq,
                ema=self.ema,
                scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
                teacher_model=self.teacher_model, # NEW: Pass teacher model to train_one_epoch
            )

            # FG/BG-Decoupled GAM: pop stats (avoid polluting JSON logs) and update lambda_fg / lambda_bg.
            # Runs on all ranks so that every process keeps an identical criterion.weight_dict.
            gam_stats = train_stats.pop('gam_stats', None)
            if decoupled_gam.enabled and gam_stats is not None:
                gam_log = decoupled_gam.step_epoch(self.criterion, gam_stats)
                if dist_utils.is_main_process() and gam_log is not None:
                    r_fg_str = f"{gam_log['avg_r_fg']:.2f}%" if gam_log['avg_r_fg'] is not None else "N/A"
                    r_bg_str = f"{gam_log['avg_r_bg']:.2f}%" if gam_log['avg_r_bg'] is not None else "N/A"
                    print(
                        f"[Epoch {epoch}] Decoupled GAM | "
                        f"r_fg={r_fg_str} -> w_fg={gam_log['lambda_fg']:.4f} | "
                        f"r_bg={r_bg_str} -> w_bg={gam_log['lambda_bg']:.4f}"
                    )

            if not self.self_lr_scheduler:  # update by epoch
                if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                    self.lr_scheduler.step()

            self.last_epoch += 1
            # Original single-path GAM: skip entirely when FG/BG-Decoupled GAM is enabled
            if dist_utils.is_main_process() and not decoupled_gam.enabled and \
                hasattr(self.criterion, 'distill_adaptive_params') and \
                self.criterion.distill_adaptive_params and self.criterion.distill_adaptive_params.get('enabled', False):

                params = self.criterion.distill_adaptive_params
                default_weight = params.get('default_weight')

                avg_percentage = sum(grad_percentages) / len(grad_percentages) if grad_percentages else 0.0

                current_weight = self.criterion.weight_dict.get('loss_distill', 0.0)
                new_weight = current_weight
                reason = 'unchanged'

                if avg_percentage < 1e-6:
                    if default_weight is not None:
                        new_weight = default_weight
                        reason = 'reset_to_default_zero_grad'
                elif epoch >= self.train_dataloader.collate_fn.stop_epoch:
                    if default_weight is not None:
                        new_weight = default_weight
                        reason = 'ema_phase_default'
                else:
                    rho = params['rho']
                    delta = params['delta']
                    lower_bound = rho - delta
                    upper_bound = rho + delta
                    if not (lower_bound <= avg_percentage <= upper_bound):
                        target_percentage = upper_bound if avg_percentage < lower_bound else lower_bound
                        if current_weight > 1e-6:
                            p_current = avg_percentage / 100.0
                            p_target = target_percentage / 100.0
                            numerator = p_target * (1.0 - p_current)
                            denominator = p_current * (1.0 - p_target)
                            if abs(denominator) >= 1e-9:
                                ratio = numerator / denominator
                                ratio = max(ratio, 0.1)  # clamp non-positive to 0.1
                                new_weight = current_weight * ratio
                                new_weight = min(max(new_weight, current_weight / 10.0), current_weight * 10.0)
                                reason = f'adjusted_to_{target_percentage:.2f}%'

                if abs(new_weight - current_weight) > 0:
                    self.criterion.weight_dict['loss_distill'] = new_weight
                print(f"Epoch {epoch}: avg encoder grad {avg_percentage:.2f}% | distill {current_weight:.6f} -> {new_weight:.6f} ({reason})")

            if self.output_dir and epoch < self.train_dataloader.collate_fn.stop_epoch:
                checkpoint_paths = [self.output_dir / 'last.pth']
                # extra checkpoint before LR drop and every 100 epochs
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device
            )

            # TODO
            for k in test_stats:
                if self.writer and dist_utils.is_main_process():
                    for i, v in enumerate(test_stats[k]):
                        self.writer.add_scalar(f'Test/{k}_{i}'.format(k), v, epoch)

                if k in best_stat:
                    best_stat['epoch'] = epoch if test_stats[k][0] > best_stat[k] else best_stat['epoch']
                    best_stat[k] = max(best_stat[k], test_stats[k][0])
                else:
                    best_stat['epoch'] = epoch
                    best_stat[k] = test_stats[k][0]

                if best_stat[k] > top1:
                    best_stat_print['epoch'] = epoch
                    top1 = best_stat[k]
                    if self.output_dir:
                        if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg2.pth')
                        else:
                            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg1.pth')

                best_stat_print[k] = max(best_stat[k], top1)
                print(f'best_stat: {best_stat_print}')  # global best

                if best_stat['epoch'] == epoch and self.output_dir:
                    if epoch >= self.train_dataloader.collate_fn.stop_epoch:
                        if test_stats[k][0] > top1:
                            top1 = test_stats[k][0]
                            dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg2.pth')
                    else:
                        top1 = max(test_stats[k][0], top1)
                        dist_utils.save_on_master(self.state_dict(), self.output_dir / 'best_stg1.pth')

                elif epoch >= self.train_dataloader.collate_fn.stop_epoch:
                    best_stat = {'epoch': -1, }
                    self.ema.decay -= 0.0001
                    self.load_resume_state(str(self.output_dir / 'best_stg1.pth'))
                    print(f'Refresh EMA at epoch {epoch} with decay {self.ema.decay}')


            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'test_{k}': v for k, v in test_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters
            }

            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a") as f:
                    f.write(json.dumps(log_stats) + "\n")

                # for evaluation logs
                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                    self.output_dir / "eval" / name)

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print('Training time {}'.format(total_time_str))


    def val(self, ):
        self.eval()

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(module, self.criterion, self.postprocessor,
                self.val_dataloader, self.evaluator, self.device)

        if self.output_dir:
            dist_utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, self.output_dir / "eval.pth")

        return


    def state_dict(self):
        """State dict, train/eval"""
        state = {}
        state['date'] = datetime.datetime.now().isoformat()

        # For resume
        state['last_epoch'] = self.last_epoch

        for k, v in self.__dict__.items():
            if k == 'teacher_model':
                continue
            if hasattr(v, 'state_dict'):
                v = dist_utils.de_parallel(v)
                state[k] = v.state_dict()

        # Persist adaptive distill weights (lambda_fg / lambda_bg) so that
        # resuming training does not reset them to the initial values.
        criterion = getattr(self, 'criterion', None)
        if criterion is not None and getattr(criterion, 'weight_dict', None) is not None:
            state['criterion_weight_dict'] = {k: float(v) for k, v in criterion.weight_dict.items()}

        return state

    def load_state_dict(self, state):
        """Load state dict, train/eval"""
        super().load_state_dict(state)

        if 'criterion_weight_dict' in state:
            criterion = getattr(self, 'criterion', None)
            if criterion is not None and getattr(criterion, 'weight_dict', None) is not None:
                criterion.weight_dict.update(state['criterion_weight_dict'])
                print('Load criterion_weight_dict (adaptive distill weights restored)')