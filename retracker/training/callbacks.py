'''callbacks for pl trainer'''
import os
from pathlib import Path
import shutil
import time
import json

from lightning.pytorch.callbacks.model_checkpoint import ModelCheckpoint
import lightning.pytorch as pl
import torch
import torch.distributed as dist
import copy
import gc
from collections import defaultdict

from retracker.utils.checkpoint import (
    DINOV3_DEFAULT_COMPANION_NAME,
    extract_state_dict,
    safe_torch_load,
    split_dinov3_state_dict,
)
from retracker.utils.rich_utils import CONSOLE

class FreezeBackboneCallback(pl.Callback):
    def __init__(self, freeze_epoch):
        super().__init__()
        self.freeze_epoch = freeze_epoch

    def on_train_epoch_start(self, trainer, pl_module):
        # Freezing feature backbone and coarse matching bkb
        if trainer.current_epoch == self.freeze_epoch:
            for name, param in pl_module.matcher.named_parameters():
                if 'backbone' in name or 'loftr_coarse' in name:
                    param.requires_grad = False
                else: 
                    param.requires_grad = True
            CONSOLE.print(f"[yellow]Backbone frozen from epoch {self.freeze_epoch} on.[/yellow]")

class FreezeAllButConvPredCallback(pl.Callback):
    def __init__(self, freeze_epoch):
        super().__init__()
        self.freeze_epoch = freeze_epoch

    def on_train_epoch_start(self, trainer, pl_module):
        # Freezing feature backbone and coarse matching bkb
        if trainer.current_epoch == self.freeze_epoch:
            for name, param in pl_module.matcher.named_parameters():
                if 'unc_refinement' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
                    
            CONSOLE.print(
                f"[yellow]All freeze but unc_predictor from epoch {self.freeze_epoch} on.[/yellow]"
            )


class SimpleTrainingProgress(pl.Callback):
    """Rank-0-only text progress output, safe for distributed / non-TTY environments.

    Replaces TQDMProgressBar which hangs in non-TTY when closing the bar.
    Only prints on rank 0 to avoid stdout pipe buffer deadlocks on other ranks.
    """

    def __init__(self, log_every_n_steps: int = 10):
        super().__init__()
        self.log_every_n_steps = max(1, log_every_n_steps)
        self._epoch_start_time: float = 0.0
        self._epoch_steps: int = 0
        self._total_steps: int = 0

    def _is_rank0(self, trainer) -> bool:
        return getattr(trainer, "global_rank", 0) == 0

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        if not self._is_rank0(trainer):
            return
        self._epoch_start_time = time.time()
        self._epoch_steps = 0
        total_batches = trainer.num_training_batches
        if isinstance(total_batches, float) and total_batches == float("inf"):
            total_batches = "?"
        CONSOLE.print(
            f"[cyan]Epoch {trainer.current_epoch}[/cyan] "
            f"started (batches={total_batches})"
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if not self._is_rank0(trainer):
            return
        self._epoch_steps += 1
        self._total_steps = trainer.global_step

        if self._epoch_steps % self.log_every_n_steps != 0:
            return

        elapsed = time.time() - self._epoch_start_time
        it_per_sec = self._epoch_steps / elapsed if elapsed > 0 else 0.0

        # Collect logged metrics for display
        metrics = {}
        cb_metrics = trainer.callback_metrics
        for key in ("train/loss", "loss", "train_loss", "lr"):
            val = cb_metrics.get(key)
            if val is not None:
                try:
                    metrics[key] = f"{float(val):.4g}"
                except (TypeError, ValueError):
                    pass

        # Also show learning rate from optimizer
        if "lr" not in metrics:
            try:
                lr = trainer.optimizers[0].param_groups[0]["lr"]
                metrics["lr"] = f"{lr:.2e}"
            except (IndexError, KeyError, TypeError):
                pass

        total_batches = trainer.num_training_batches
        if isinstance(total_batches, float):
            total_batches = "?"
        progress = f"{self._epoch_steps}/{total_batches}"

        metric_str = "  ".join(f"{k}={v}" for k, v in metrics.items())
        CONSOLE.print(
            f"  [dim]step {progress}  {it_per_sec:.2f}it/s  {metric_str}[/dim]"
        )

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if not self._is_rank0(trainer):
            return
        elapsed = time.time() - self._epoch_start_time
        CONSOLE.print(
            f"[cyan]Epoch {trainer.current_epoch}[/cyan] "
            f"done ({self._epoch_steps} steps, {elapsed:.1f}s)"
        )


class NaNLossCallback(pl.Callback):
    def on_batch_end(self, trainer, pl_module):
        loss = getattr(pl_module, "batch_loss", None)
        if loss is None:
            return
        # todo check update for each inner branch
        if torch.isnan(loss).any() or torch.isinf(loss).any():
            CONSOLE.print("[yellow]Loss is NaN/Inf, callback[/yellow]")
            if getattr(trainer, "optimizers", None):
                trainer.optimizers[0].zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


class ReduceBackboneLearningRateCallback(pl.Callback):
    def __init__(self, backbone_lr_multiplier=0.1):
        super().__init__()
        self.backbone_lr_multiplier = backbone_lr_multiplier

    def on_train_start(self, trainer, pl_module):
        optimizer = trainer.optimizers[0]
        current_lr = optimizer.param_groups[0]["lr"]

        backbone_groups = [g for g in optimizer.param_groups if g.get("retracker_group") == "backbone"]
        if not backbone_groups:
            CONSOLE.print(
                "[yellow]ReduceBackboneLearningRateCallback: no backbone param_group found. "
                "Ensure retracker.training.optim.build_optimizer creates separate param groups "
                "for backbone parameters.[/yellow]"
            )
            return

        for group in backbone_groups:
            group["lr"] = current_lr * self.backbone_lr_multiplier

        CONSOLE.print(
            f"[yellow]set backbone & loftr_coarse lr to {current_lr} * {self.backbone_lr_multiplier}[/yellow]"
        )

class AllowedUncertaintyLossCallback(pl.Callback):
    def __init__(self, from_epoch_n_on, per_n_epoch):
        super().__init__()
        self.from_epoch_n_on = from_epoch_n_on
        self.per_n_epoch = per_n_epoch

    def on_train_epoch_start(self, trainer, pl_module):
        # get loss
        # allowed uncertainty loss every N epoch
        if trainer.current_epoch >= self.from_epoch_n_on and \
        trainer.current_epoch % self.per_n_epoch == 0:
            pl_module.loss.train_uncertainty = True
            CONSOLE.print(f"[yellow]Allowed Unc loss in epoch {trainer.current_epoch}.[/yellow]")
        else:
            pl_module.loss.train_uncertainty = False
            
class LongSequenceModeCallback(pl.Callback):
    '''Open Long Sequence Mode for training
    applied after a model can recognize which memory is more important.
    '''
    def __init__(self, from_epoch_n_on):
        super().__init__()
        self.from_epoch_n_on = from_epoch_n_on

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.current_epoch >= self.from_epoch_n_on:
            pl_module.matcher.LONG_SEQUENCE_MODE = True
            CONSOLE.print(f"[yellow]set LONG_SEQUENCE_MODE from epoch {trainer.current_epoch} on.[/yellow]")
        else:
            pl_module.matcher.LONG_SEQUENCE_MODE = False
 
class DumpModelParametersCallback(pl.Callback):
    def __init__(self, per_n_step):
        super().__init__()
        self.per_n_step = per_n_step

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if trainer.global_step % self.per_n_step == 0:
            # pl_module.last_normal_parameters['model'] = [p.clone() for p in pl_module.matcher.parameters()]
            # NOTE: avoid nan exp_avg in optimizer! 
            # save optimizer state_dict
            # pl_module.last_normal_parameters['optimizer'] = copy.deepcopy(pl_module.optimizers().state_dict())
            
            CONSOLE.print("[yellow][CallBack][/yellow]: backup matcher parameters")


class SaveSharedCheckpointCallback(pl.Callback):
    def __init__(self):
        """Save version independent last checkpoints for elastic training"""
        super().__init__()

    @staticmethod
    def _bool_env(name: str, default: bool = False) -> bool:
        raw = str(os.environ.get(name, "")).strip().lower()
        if not raw:
            return bool(default)
        return raw in {"1", "true", "yes", "on"}

    def _rewrite_checkpoint_without_dinov3(self, src_ckpt: Path, dst_ckpt: Path) -> tuple[int, int, int]:
        ckpt_obj = safe_torch_load(src_ckpt, map_location="cpu", weights_only=True)
        state_dict = extract_state_dict(ckpt_obj, checkpoint_path=src_ckpt)
        non_dinov3_state, dinov3_state = split_dinov3_state_dict(state_dict)

        if not isinstance(ckpt_obj, dict):
            ckpt_obj = {"state_dict": dict(state_dict)}
        else:
            ckpt_obj = dict(ckpt_obj)

        target_key = None
        for key in ("state_dict", "model_state_dict", "model", "net"):
            cand = ckpt_obj.get(key)
            if isinstance(cand, dict):
                target_key = key
                break
        if target_key is None:
            target_key = "state_dict"

        ckpt_obj[target_key] = non_dinov3_state

        meta = ckpt_obj.get("retracker_ckpt_meta")
        if not isinstance(meta, dict):
            meta = {}
        else:
            meta = dict(meta)
        meta["dinov3_stripped"] = True
        meta["dinov3_companion_name"] = DINOV3_DEFAULT_COMPANION_NAME
        meta["dinov3_num_keys"] = int(len(dinov3_state))
        meta["state_num_keys"] = int(len(non_dinov3_state))
        ckpt_obj["retracker_ckpt_meta"] = meta

        tmp_dst = dst_ckpt.with_suffix(dst_ckpt.suffix + ".tmp")
        if tmp_dst.exists():
            tmp_dst.unlink()
        torch.save(ckpt_obj, tmp_dst)
        os.replace(tmp_dst, dst_ckpt)

        return len(state_dict), len(non_dinov3_state), len(dinov3_state)

    def _write_dinov3_companion_checkpoint(self, src_ckpt: Path, companion_ckpt: Path) -> int:
        ckpt_obj = safe_torch_load(src_ckpt, map_location="cpu", weights_only=True)
        state_dict = extract_state_dict(ckpt_obj, checkpoint_path=src_ckpt)
        _, dinov3_state = split_dinov3_state_dict(state_dict)

        payload = {
            "state_dict": dinov3_state,
            "retracker_ckpt_meta": {
                "dinov3_only": True,
                "state_num_keys": int(len(dinov3_state)),
            },
        }
        tmp_dst = companion_ckpt.with_suffix(companion_ckpt.suffix + ".tmp")
        if tmp_dst.exists():
            tmp_dst.unlink()
        torch.save(payload, tmp_dst)
        os.replace(tmp_dst, companion_ckpt)
        return len(dinov3_state)

    # def on_train_epoch_end(self, trainer, pl_module):
    def on_validation_epoch_end(self, trainer, pl_module):
        # Save a version-independent pointer to the latest checkpoint.
        #
        # Primary destination: `pl_module.dump_dir` (wired by scripts/train/train.sh as
        # <run_dir>/version_shared_ckpt). Fallback: ELASTIC_RESUME_CKPT_DIR.
        #
        # This keeps `version_shared_ckpt/last.ckpt` stable across logger versions so
        # train.sh auto-resume and evaluation scripts can find it.
        if getattr(trainer, "sanity_checking", False):
            return
        if trainer.global_rank != 0:
            return

        dump_dir = getattr(pl_module, "dump_dir", None) or os.environ.get("ELASTIC_RESUME_CKPT_DIR")
        if not dump_dir:
            return

        ckpt_cb = getattr(trainer, "checkpoint_callback", None)
        dirpath = getattr(ckpt_cb, "dirpath", None)
        if not dirpath:
            return

        last_ckpt_path = Path(dirpath) / "last.ckpt"
        if not last_ckpt_path.exists():
            return

        dump_dir_path = Path(dump_dir)
        dump_dir_path.mkdir(parents=True, exist_ok=True)
        link_path = dump_dir_path / "last.ckpt"

        # Prefer a relative symlink when possible; fallback to copy.
        try:
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            rel_target = os.path.relpath(last_ckpt_path, start=dump_dir_path)
            link_path.symlink_to(rel_target)
        except OSError:
            shutil.copy2(last_ckpt_path, link_path)

        CONSOLE.print(
            f"[dim][CallBack]: shared last.ckpt -> {link_path} (epoch={trainer.current_epoch})[/dim]"
        )

        save_wo_dinov3 = self._bool_env("RETRACKER_SAVE_WO_DINOV3", default=True)
        export_dinov3_only = self._bool_env("RETRACKER_EXPORT_DINOV3_ONLY", default=True)
        if not save_wo_dinov3:
            return

        wo_ckpt_path = dump_dir_path / "last_wo_dinov3.ckpt"
        try:
            total_k, kept_k, dinov3_k = self._rewrite_checkpoint_without_dinov3(last_ckpt_path, wo_ckpt_path)
        except Exception as exc:
            CONSOLE.print(
                "[yellow][CallBack][/yellow] failed to write split checkpoint "
                f"{wo_ckpt_path}: {type(exc).__name__}: {exc}"
            )
            return

        CONSOLE.print(
            "[dim][CallBack]: wrote "
            f"{wo_ckpt_path} (kept={kept_k}, stripped_dinov3={dinov3_k}, total={total_k})"
            "[/dim]"
        )

        if not export_dinov3_only:
            return

        companion_path = dump_dir_path / DINOV3_DEFAULT_COMPANION_NAME
        try:
            dinov3_count = self._write_dinov3_companion_checkpoint(last_ckpt_path, companion_path)
        except Exception as exc:
            CONSOLE.print(
                "[yellow][CallBack][/yellow] failed to write DINOv3 companion "
                f"{companion_path}: {type(exc).__name__}: {exc}"
            )
            return

        CONSOLE.print(
            f"[dim][CallBack]: wrote {companion_path} (dinov3_keys={dinov3_count})[/dim]"
        )

class PredOcclusionCallback(pl.Callback):
    def __init__(self, from_epoch_n_on):
        super().__init__()
        self.from_epoch_n_on = from_epoch_n_on

    def on_train_epoch_start(self, trainer, pl_module):
        # Freezing feature backbone and coarse matching bkb
        if trainer.current_epoch == self.from_epoch_n_on:
            if hasattr(pl_module, "loss"):
                pl_module.loss.pred_occlusion = True
            CONSOLE.print(f"[yellow]Allow pred occlusion from epoch {self.from_epoch_n_on} on.[/yellow]")



class MemoryUsageCallback(pl.Callback):
    def __init__(self, print_every_n_steps: int = 50):
        super().__init__()
        self.print_every_n_steps = print_every_n_steps
        self.memory_usage = defaultdict(float)
        self.hooks = []

    def on_train_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        if not torch.cuda.is_available():
            CONSOLE.print("[yellow]CUDA not available. MemoryUsageCallback will not run.[/yellow]")
            return

        for name, module in pl_module.named_modules():
            pre_hook = self._create_pre_hook()
            post_hook = self._create_post_hook(name)
            self.hooks.append(module.register_forward_pre_hook(pre_hook))
            self.hooks.append(module.register_forward_hook(post_hook))

    def _create_pre_hook(self):
        def pre_hook(module, inputs):
            torch.cuda.synchronize()
            module._memory_before_forward = torch.cuda.memory_allocated()
        return pre_hook

    def _create_post_hook(self, name):
        def post_hook(module, inputs, outputs):
            torch.cuda.synchronize()
            mem_before = module._memory_before_forward
            mem_after = torch.cuda.memory_allocated()
            self.memory_usage[name] += (mem_after - mem_before) / (1024 ** 2)  # Convert to MB
            del module._memory_before_forward
        return post_hook

    def on_train_batch_end(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule", outputs, batch, batch_idx: int
    ) -> None:
        if not self.hooks or (trainer.global_step + 1) % self.print_every_n_steps != 0:
            return

        CONSOLE.print(f"\n--- [Memory Usage Report at Step {trainer.global_step + 1}] ---")
        sorted_usage = sorted(self.memory_usage.items(), key=lambda item: item[1], reverse=True)
        
        total_activation_memory = sum(self.memory_usage.values())

        CONSOLE.print(f"{'Module Name':<70} | {'Activation Memory (MB)'}")
        CONSOLE.print("-" * 90)

        for name, usage_mb in sorted_usage:
            if usage_mb > 0.01:
                CONSOLE.print(f"{name:<70} | {usage_mb:.4f}")

        CONSOLE.print("-" * 90)
        CONSOLE.print(f"{'Total Activation Memory in this Interval':<70} | {total_activation_memory:.4f}")
        CONSOLE.print(
            f"{'Peak Memory Allocated (Total)':<70} | {torch.cuda.max_memory_allocated() / (1024 ** 2):.2f}"
        )
        CONSOLE.print("--- [End of Report] ---\n")

        self.memory_usage.clear()
        gc.collect()
        torch.cuda.empty_cache()

    def on_train_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


class EMACallback(pl.Callback):
    """
    Implements Exponential Moving Average (EMA) for model parameters.
    Reference: https://www.tensorflow.org/api_docs/python/tf/train/ExponentialMovingAverage
    
    Why this version?
    - It does NOT wrap the optimizer, ensuring compatibility with other callbacks 
      that modify LR or param_groups (like ReduceBackboneLearningRateCallback).
    - It maintains a separate copy of weights and swaps them in during validation/testing.
    """
    def __init__(self, decay: float = 0.999, use_ema_for_validation: bool = True):
        super().__init__()
        self.decay = decay
        self.use_ema_for_validation = use_ema_for_validation
        
        # Storage for EMA weights and temporary backup of original weights
        self.ema_state_dict = {}
        self.original_state_dict = {}
        self._ema_initialized = False
        # Cached parameter groups for fast foreach-style EMA updates.
        self._ema_groups: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
        self._swap_groups: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []


    def on_fit_start(self, trainer, pl_module):
        """Initialize EMA weights when training starts."""
        params = [(name, param) for name, param in pl_module.named_parameters() if param.requires_grad]
        if not params:
            return

        # Only initialize if not already loaded from checkpoint.
        if not self._ema_initialized or not self.ema_state_dict:
            self.ema_state_dict = {}
            for name, param in params:
                self.ema_state_dict[name] = param.detach().clone()
            self._ema_initialized = True
            CONSOLE.print(f"[dim]EMA initialized with decay {self.decay}[/dim]")

        # Build cached foreach groups (by (device, dtype)) to avoid per-step Python loops.
        grouped: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for name, param in params:
            ema = self.ema_state_dict.get(name)
            if ema is None:
                ema = param.detach().clone()
                self.ema_state_dict[name] = ema
            if ema.device != param.device or ema.dtype != param.dtype:
                ema = ema.to(device=param.device, dtype=param.dtype)
                self.ema_state_dict[name] = ema

            key = (param.device, param.dtype)
            bucket = grouped.get(key)
            if bucket is None:
                ema_bucket: list[torch.Tensor] = []
                param_bucket: list[torch.Tensor] = []
                grouped[key] = (ema_bucket, param_bucket)
                bucket = grouped[key]
            bucket[0].append(ema)
            bucket[1].append(param)

        self._ema_groups = list(grouped.values())
        # Reuse the same grouping for weight swaps (EMA <-> model params).
        self._swap_groups = [(params, ema) for ema, params in self._ema_groups]

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Update EMA weights after each training step."""
        if not self._ema_initialized or not self._ema_groups:
            return

        decay = float(self.decay)
        alpha = 1.0 - decay
        with torch.no_grad():
            for ema_tensors, param_tensors in self._ema_groups:
                torch._foreach_mul_(ema_tensors, decay)
                torch._foreach_add_(ema_tensors, param_tensors, alpha=alpha)

    def on_validation_start(self, trainer, pl_module):
        """Swap original weights with EMA weights for validation."""
        if not self._ema_initialized or not self.use_ema_for_validation:
            return

        CONSOLE.print(f"[dim]Swapping to EMA weights for validation (Step {trainer.global_step})[/dim]")
        self._swap_weights(pl_module)

    def on_validation_end(self, trainer, pl_module):
        """Restore original weights after validation."""
        if not self._ema_initialized or not self.use_ema_for_validation:
            return

        CONSOLE.print("[dim]Restoring training weights after validation[/dim]")
        self._restore_weights(pl_module)

    def on_test_start(self, trainer, pl_module):
        if not self._ema_initialized:
            return
        CONSOLE.print("[dim]Swapping to EMA weights for testing[/dim]")
        self._swap_weights(pl_module)

    def on_test_end(self, trainer, pl_module):
        if not self._ema_initialized:
            return
        CONSOLE.print("[dim]Restoring training weights after testing[/dim]")
        self._restore_weights(pl_module)

    def _swap_weights(self, pl_module):
        """Helper to save current weights and load EMA weights."""
        if not self._ema_groups:
            return

        # Backup current parameters (in grouped order) for fast restore.
        self.original_state_dict = {
            name: param.detach().clone()
            for name, param in pl_module.named_parameters()
            if param.requires_grad
        }

        with torch.no_grad():
            for params, ema in self._swap_groups:
                torch._foreach_copy_(params, ema)

    def _restore_weights(self, pl_module):
        """Helper to restore original weights."""
        if not self.original_state_dict:
            return

        with torch.no_grad():
            for name, param in pl_module.named_parameters():
                if not param.requires_grad:
                    continue
                orig = self.original_state_dict.get(name)
                if orig is None:
                    continue
                param.data.copy_(orig)
        
        # Clear backup to save memory
        self.original_state_dict = {}

    def state_dict(self):
        """Save EMA state to checkpoint."""
        return {
            'ema_state_dict': self.ema_state_dict,
            'decay': self.decay,
            '_ema_initialized': self._ema_initialized
        }

    def load_state_dict(self, state_dict):
        """Load EMA state from checkpoint."""
        self.ema_state_dict = state_dict.get('ema_state_dict', {})
        self.decay = state_dict.get('decay', self.decay)
        self._ema_initialized = state_dict.get('_ema_initialized', False)
        CONSOLE.print("[dim]EMA state loaded from checkpoint.[/dim]")


class TapVidDavisEvalCallback(pl.Callback):
    """Run TAP-Vid DAVIS evaluation during training (multi-GPU sharded by scene).

    This callback reuses the in-memory model weights on each DDP rank to avoid
    loading a second model copy (which often OOMs). Each rank evaluates a
    disjoint shard of sequences, then rank0 aggregates metrics.

    Note:
      - Output directory must be on a shared filesystem when using multi-node.
      - Recommended to keep `visualize_every=0` and `save_video=false` for speed.
    """

    def __init__(
        self,
        every_n_epochs: int = 2,
        every_n_steps: int | None = None,
        dataset_name: str = "tapvid_davis_first",
        config_name: str = "eval_tapvid_davis_first",
        dataset_root: str | None = None,
        eval_outputs_root: str | None = None,
        max_sequences: int | None = None,
        interp_shape: tuple[int, int] = (512, 512),
        coarse_resolution: tuple[int, int] = (512, 512),
        enable_highres_inference: bool = False,
        query_batch_size: int = 256,
        num_workers: int = 4,
        tapvid_resize_to: tuple[int, int] | None = (256, 256),
        load_dump: bool = True,
        save_dump: bool = False,
        skip_if_done: bool = True,
        visualize_every: int = 0,
        save_video: bool = False,
        tapvid_visibility_source: str = "model",
        tapvid_visibility_threshold: float | None = None,
        tapvid_visibility_smoothing: int = 0,
        fast_eval: bool = False,
        run_on_train_epoch_end_if_no_val: bool = False,
        eval_sequence_mode: str = "inherit",
        eval_joint_video_forward_frames: int = 12,
        eval_joint_video_forward_overlap: float = 0.5,
        eval_multi_frame_decoder: bool | None = None,
        freeze_bn_for_eval: bool = False,
    ):
        super().__init__()
        self.every_n_epochs = int(every_n_epochs)
        self.every_n_steps = None if every_n_steps is None else int(every_n_steps)
        if self.every_n_steps is not None and self.every_n_steps <= 0:
            self.every_n_steps = None
        self._last_eval_step: int | None = None
        self._last_eval_epoch: int | None = None
        self.dataset_name = str(dataset_name)
        self.config_name = str(config_name)
        self.dataset_root = dataset_root
        self.eval_outputs_root = eval_outputs_root
        self.max_sequences = None if max_sequences is None else int(max_sequences)
        self.interp_shape = tuple(int(x) for x in interp_shape)
        self.coarse_resolution = tuple(int(x) for x in coarse_resolution)
        self.enable_highres_inference = bool(enable_highres_inference)
        self.query_batch_size = int(query_batch_size)
        self.num_workers = int(num_workers)
        self.tapvid_resize_to = tapvid_resize_to
        self.load_dump = bool(load_dump)
        self.save_dump = bool(save_dump)
        self.skip_if_done = bool(skip_if_done)
        self.visualize_every = int(visualize_every)
        self.save_video = bool(save_video)
        self.tapvid_visibility_source = str(tapvid_visibility_source)
        self.tapvid_visibility_threshold = tapvid_visibility_threshold
        self.tapvid_visibility_smoothing = int(tapvid_visibility_smoothing)
        self.fast_eval = bool(fast_eval)
        self.run_on_train_epoch_end_if_no_val = bool(run_on_train_epoch_end_if_no_val)
        mode = str(eval_sequence_mode).lower().replace("-", "_")
        if mode == "offline":
            mode = "sliding_window"
        self.eval_sequence_mode = mode
        self.eval_joint_video_forward_frames = int(eval_joint_video_forward_frames)
        self.eval_joint_video_forward_overlap = float(eval_joint_video_forward_overlap)
        self.eval_multi_frame_decoder = (
            None if eval_multi_frame_decoder is None else bool(eval_multi_frame_decoder)
        )
        self.freeze_bn_for_eval = bool(freeze_bn_for_eval)
        # Cache the heavy TAP-Vid pickle load across epochs (per rank).
        self._tapvid_dataset_cache = None
        self._tapvid_dataset_cache_key = None
        # Snapshot of BatchNorm running statistics from the initial checkpoint.
        # Captured at on_fit_start and restored before each eval to avoid drift.
        self._initial_bn_snapshot: dict[str, torch.Tensor] = {}

    def on_fit_start(self, trainer, pl_module) -> None:
        """Snapshot BatchNorm running statistics from the loaded checkpoint.

        During training, BN running_mean/running_var are updated by each forward
        pass even when the backbone is frozen.  The EMA callback only tracks
        parameters (requires_grad=True), so BN buffers drift silently.  When
        ``freeze_bn_for_eval=True``, we capture the initial (checkpoint) BN
        state here and restore it before each evaluation to match
        standalone-eval behaviour.
        """
        if not self.freeze_bn_for_eval:
            return
        model = getattr(pl_module, "matcher", None)
        if model is not None:
            self._initial_bn_snapshot = self._snapshot_bn_buffers(model)

    def _capture_eval_runtime(self, model) -> dict[str, object]:
        refinement = getattr(model, "matches_refinement", None)
        return {
            "mem_sample_method": getattr(getattr(model, "mem_manager", None), "sample_method", None),
            "max_queries": getattr(model, "fixed_fine_queries_num", None),
            "use_joint_video_forward": getattr(model, "use_joint_video_forward", None),
            "joint_video_forward_frames": getattr(model, "joint_video_forward_frames", None),
            "joint_video_forward_sliding": getattr(model, "joint_video_forward_sliding", None),
            "joint_video_forward_overlap": getattr(model, "joint_video_forward_overlap", None),
            "multi_frame_decoder": getattr(model, "multi_frame_decoder", None),
            "pips_multi_frame_decoder": (
                getattr(refinement, "multi_frame_decoder", None) if refinement is not None else None
            ),
        }

    def _restore_eval_runtime(self, model, snapshot: dict[str, object]) -> None:
        mem_manager = getattr(model, "mem_manager", None)
        if mem_manager is not None and snapshot.get("mem_sample_method") is not None:
            mem_manager.sample_method = snapshot["mem_sample_method"]

        if snapshot.get("max_queries") is not None:
            model.fixed_fine_queries_num = snapshot["max_queries"]

        scalar_keys = (
            "use_joint_video_forward",
            "joint_video_forward_frames",
            "joint_video_forward_sliding",
            "joint_video_forward_overlap",
            "multi_frame_decoder",
        )
        for key in scalar_keys:
            value = snapshot.get(key)
            if value is not None and hasattr(model, key):
                setattr(model, key, value)

        refinement = getattr(model, "matches_refinement", None)
        pips_multi = snapshot.get("pips_multi_frame_decoder")
        if refinement is not None and pips_multi is not None and hasattr(refinement, "multi_frame_decoder"):
            refinement.multi_frame_decoder = pips_multi

    def _apply_eval_runtime(self, model) -> None:
        mode = self.eval_sequence_mode
        if mode in {"", "inherit", "same", "default"}:
            return

        if mode == "online":
            if hasattr(model, "use_joint_video_forward"):
                model.use_joint_video_forward = False
            if hasattr(model, "joint_video_forward_sliding"):
                model.joint_video_forward_sliding = False
            if self.eval_multi_frame_decoder is not None:
                if hasattr(model, "multi_frame_decoder"):
                    model.multi_frame_decoder = bool(self.eval_multi_frame_decoder)
                refinement = getattr(model, "matches_refinement", None)
                if refinement is not None and hasattr(refinement, "multi_frame_decoder"):
                    refinement.multi_frame_decoder = bool(self.eval_multi_frame_decoder)
            return

        if mode == "sliding_window":
            if hasattr(model, "use_joint_video_forward"):
                model.use_joint_video_forward = True
            if hasattr(model, "joint_video_forward_sliding"):
                model.joint_video_forward_sliding = True
            if hasattr(model, "joint_video_forward_frames"):
                model.joint_video_forward_frames = int(self.eval_joint_video_forward_frames)
            if hasattr(model, "joint_video_forward_overlap"):
                model.joint_video_forward_overlap = float(self.eval_joint_video_forward_overlap)

            decoder_enabled = (
                bool(self.eval_multi_frame_decoder)
                if self.eval_multi_frame_decoder is not None
                else True
            )
            if hasattr(model, "multi_frame_decoder"):
                model.multi_frame_decoder = decoder_enabled
            refinement = getattr(model, "matches_refinement", None)
            if refinement is not None and hasattr(refinement, "multi_frame_decoder"):
                refinement.multi_frame_decoder = decoder_enabled
            return

        raise ValueError(
            f"Unsupported eval_sequence_mode={self.eval_sequence_mode!r}; "
            "expected one of: inherit, online, sliding_window"
        )

    @staticmethod
    def _snapshot_bn_buffers(model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Save BatchNorm running statistics (running_mean, running_var, num_batches_tracked)."""
        snapshot = {}
        for name, module in model.named_modules():
            if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                for buf_name in ("running_mean", "running_var", "num_batches_tracked"):
                    buf = getattr(module, buf_name, None)
                    if buf is not None:
                        snapshot[f"{name}.{buf_name}"] = buf.clone()
        return snapshot

    @staticmethod
    def _restore_bn_buffers(model: torch.nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
        """Restore BatchNorm running statistics from a snapshot."""
        if not snapshot:
            return
        bn_modules = {}
        for name, module in model.named_modules():
            if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                bn_modules[name] = module
        for key, value in snapshot.items():
            parts = key.rsplit(".", 1)
            mod_name, buf_name = parts[0], parts[1]
            module = bn_modules.get(mod_name)
            if module is not None:
                getattr(module, buf_name).copy_(value)

    def _get_project_root(self) -> Path:
        current = Path(__file__).resolve()
        for parent in [current] + list(current.parents):
            if (parent / "pyproject.toml").is_file():
                return parent
            if (parent / "configs" / "paths.yaml").is_file():
                return parent
        return Path.cwd()

    def _load_paths_config(self, project_root: Path):
        try:
            from omegaconf import OmegaConf
        except Exception:
            return None

        cfg = OmegaConf.create()
        defaults = project_root / "configs" / "paths.yaml"
        local = project_root / "configs" / "paths_local.yaml"
        if defaults.is_file():
            cfg = OmegaConf.load(str(defaults))
        if local.is_file():
            cfg = OmegaConf.merge(cfg, OmegaConf.load(str(local)))
        OmegaConf.resolve(cfg)
        return cfg

    def _resolve_path(self, path: str, project_root: Path) -> str:
        p = Path(str(path))
        if not p.is_absolute():
            p = project_root / p
        return str(p.resolve())

    @staticmethod
    def _infer_num_devices(trainer) -> int:
        try:
            value = int(getattr(trainer, "num_devices", 0) or 0)
            if value > 0:
                return value
        except Exception:
            pass

        devices = getattr(trainer, "devices", None)
        if isinstance(devices, int):
            return max(1, int(devices))
        if isinstance(devices, (list, tuple, set)):
            return max(1, len(devices))
        return 1

    def _resolve_rank_world_size(self, trainer) -> tuple[int, int]:
        """Resolve rank/world_size robustly across strategy variants.

        Prefer torch.distributed runtime values because some trainer properties can
        temporarily report local/placeholder values during callback hooks.
        """
        if dist.is_available() and dist.is_initialized():
            try:
                return int(dist.get_rank()), int(dist.get_world_size())
            except Exception:
                pass

        rank = 0
        world_size = 1

        try:
            rank = int(getattr(trainer, "global_rank", 0) or 0)
        except Exception:
            rank = 0

        for candidate in (
            getattr(trainer, "world_size", None),
            getattr(getattr(trainer, "strategy", None), "world_size", None),
            getattr(getattr(trainer, "strategy", None), "num_processes", None),
        ):
            try:
                value = int(candidate)
            except Exception:
                continue
            if value > world_size:
                world_size = value

        if world_size <= 1:
            try:
                num_nodes = max(1, int(getattr(trainer, "num_nodes", 1) or 1))
            except Exception:
                num_nodes = 1
            world_size = max(world_size, num_nodes * self._infer_num_devices(trainer))

        return max(0, int(rank)), max(1, int(world_size))

    def _should_run(self, trainer) -> bool:
        if getattr(trainer, "sanity_checking", False):
            return False
        if self.every_n_steps is not None:
            step = int(getattr(trainer, "global_step", 0) or 0)
            if step <= 0:
                return False
            if self._last_eval_step == step:
                return False
            if step % self.every_n_steps != 0:
                return False
            self._last_eval_step = step
            return True
        if self.every_n_epochs <= 0:
            return False
        epoch = int(trainer.current_epoch)
        if self._last_eval_epoch == epoch:
            return False
        # Lightning uses 0-based epochs; users think 1-based.
        should = (epoch + 1) % self.every_n_epochs == 0
        if should:
            self._last_eval_epoch = epoch
        return should

    def _get_run_id(self, trainer) -> str:
        logger = getattr(trainer, "logger", None)
        name = getattr(logger, "name", None) if logger is not None else None
        if name:
            return str(name)
        root_dir = getattr(trainer, "default_root_dir", None)
        if root_dir:
            return Path(str(root_dir)).name
        return "run"

    def _broadcast_str(self, trainer, value: str) -> str:
        rank, world_size = self._resolve_rank_world_size(trainer)
        if world_size <= 1:
            return value
        strategy = getattr(trainer, "strategy", None)
        if strategy is not None and hasattr(strategy, "broadcast"):
            return strategy.broadcast(value, src=0)
        if dist.is_available() and dist.is_initialized():
            obj_list = [value if rank == 0 else None]
            dist.broadcast_object_list(obj_list, src=0)
            return str(obj_list[0])
        return value

    def _broadcast_obj(self, trainer, value):
        rank, world_size = self._resolve_rank_world_size(trainer)
        if world_size <= 1:
            return value
        strategy = getattr(trainer, "strategy", None)
        if strategy is not None and hasattr(strategy, "broadcast"):
            return strategy.broadcast(value, src=0)
        if dist.is_available() and dist.is_initialized():
            obj_list = [value if rank == 0 else None]
            dist.broadcast_object_list(obj_list, src=0)
            return obj_list[0]
        return value

    def _barrier(self, trainer) -> None:
        _, world_size = self._resolve_rank_world_size(trainer)
        if world_size <= 1:
            return
        # Use dist.barrier() directly — strategy.barrier() can hang due to
        # extra CUDA/filesystem sync in Lightning's DDPStrategy.
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            return
        strategy = getattr(trainer, "strategy", None)
        if strategy is not None and hasattr(strategy, "barrier"):
            strategy.barrier()

    def _any_rank_true(self, trainer, value: bool) -> bool:
        """Return True when any rank reports True."""
        _, world_size = self._resolve_rank_world_size(trainer)
        if world_size <= 1:
            return bool(value)

        if dist.is_available() and dist.is_initialized():
            if torch.cuda.is_available():
                device = torch.device("cuda", torch.cuda.current_device())
            else:
                device = torch.device("cpu")
            flag = torch.tensor([1 if value else 0], dtype=torch.int32, device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            return bool(int(flag.item()) > 0)

        return bool(self._broadcast_obj(trainer, bool(value)))

    def _log_davis_unavailable(self, trainer, pl_module) -> None:
        """Log placeholder DAVIS metrics so monitored keys always exist."""
        _, world_size = self._resolve_rank_world_size(trainer)
        sync_dist = world_size > 1
        logger_enabled = getattr(trainer, "logger", None) is not None
        placeholder = -1.0

        try:
            pl_module.log(
                "davis_jac_avg",
                placeholder,
                prog_bar=False,
                logger=logger_enabled,
                on_step=False,
                on_epoch=True,
                sync_dist=sync_dist,
                add_dataloader_idx=False,
            )
            pl_module.log(
                "davis_pck_avg",
                placeholder,
                prog_bar=False,
                logger=logger_enabled,
                on_step=False,
                on_epoch=True,
                sync_dist=sync_dist,
                add_dataloader_idx=False,
            )
        except Exception:
            pass

    def _trainer_has_validation(self, trainer) -> bool:
        enable_validation = getattr(trainer, "enable_validation", None)
        if enable_validation is False:
            return False
        limit_val = getattr(trainer, "limit_val_batches", None)
        if limit_val is not None:
            try:
                if float(limit_val) == 0.0:
                    return False
            except Exception:
                pass
        val_loaders = getattr(trainer, "val_dataloaders", None)
        if val_loaders is None:
            return False
        if isinstance(val_loaders, (list, tuple)) and len(val_loaders) == 0:
            return False
        return True

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if not self.run_on_train_epoch_end_if_no_val:
            return
        if self._trainer_has_validation(trainer):
            return
        self.on_validation_epoch_end(trainer, pl_module)

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if not self._should_run(trainer):
            return

        rank, world_size = self._resolve_rank_world_size(trainer)
        if rank == 0:
            CONSOLE.print(
                f"[cyan][TapVidDavisEval][/cyan] distributed: rank={rank}, world_size={world_size}"
            )

        project_root = self._get_project_root()
        paths_cfg = self._load_paths_config(project_root)

        dataset_root = self.dataset_root
        if paths_cfg is not None:
            try:
                if dataset_root is None:
                    dataset_root = str(paths_cfg.paths.TAPVID_ROOT)
            except Exception:
                pass

        if dataset_root is None:
            dataset_root = str(project_root / "data" / "tapvid_local")

        dataset_root = self._resolve_path(dataset_root, project_root)

        run_id = self._get_run_id(trainer)
        epoch = int(trainer.current_epoch) + 1
        step = int(getattr(trainer, "global_step", 0) or 0)

        # Evaluation output root:
        # - Prefer an explicit override (`eval_outputs_root`) or `paths.EVAL_OUTPUTS_ROOT`.
        # - Fall back to a per-run directory under `trainer.default_root_dir` (writable and shared).
        global_eval_root = self.eval_outputs_root
        if global_eval_root is None and paths_cfg is not None:
            try:
                global_eval_root = str(paths_cfg.paths.EVAL_OUTPUTS_ROOT)
            except Exception:
                global_eval_root = None
        if global_eval_root is not None:
            global_eval_root = self._resolve_path(global_eval_root, project_root)

        run_root = getattr(trainer, "default_root_dir", None)
        if not run_root:
            # Best-effort fallback (should rarely happen): keep outputs under repo-local scratch.
            run_root = str(project_root / "scratch" / "training_runs" / run_id)
        run_root = self._resolve_path(str(run_root), project_root)
        run_eval_root = os.path.join(run_root, "eval")

        ts = None
        if rank == 0:
            ts = time.strftime("%Y%m%d_%H%M%S")
        ts = self._broadcast_str(trainer, str(ts))

        exp_dir = None
        exp_dir_error: str | None = None
        if rank == 0:
            # Try global layout first: <eval_root>/<run_id>/<config>/<ts_epoch_step>
            # If that fails (e.g. unwritable shared outputs), fall back to:
            #   <trainer.default_root_dir>/eval/<config>/<ts_epoch_step>
            candidates = []
            if global_eval_root is not None:
                candidates.append(
                    os.path.join(
                        global_eval_root,
                        run_id,
                        self.config_name,
                        f"{ts}_epoch{epoch:04d}_step{step}",
                    )
                )
            candidates.append(
                os.path.join(
                    run_eval_root,
                    self.config_name,
                    f"{ts}_epoch{epoch:04d}_step{step}",
                )
            )

            last_err: Exception | None = None
            for cand in candidates:
                try:
                    Path(cand).mkdir(parents=True, exist_ok=True)
                except PermissionError as exc:
                    last_err = exc
                    continue
                exp_dir = cand
                break
            if exp_dir is None:
                exp_dir_error = str(last_err or RuntimeError("Failed to create eval output directory"))
            else:
                CONSOLE.print(f"[cyan][TapVidDavisEval][/cyan] exp_dir={exp_dir}")

        exp_dir_error = self._broadcast_obj(trainer, exp_dir_error)
        if exp_dir_error:
            if rank == 0:
                CONSOLE.print(
                    "[yellow][TapVidDavisEval][/yellow] skipped: failed to prepare eval output dir: "
                    f"{exp_dir_error}"
                )
            self._log_davis_unavailable(trainer, pl_module)
            return

        exp_dir = self._broadcast_str(trainer, str(exp_dir))

        self._barrier(trainer)

        eval_skip_reason: str | None = None
        eval_error_message: str | None = None
        try:
            self._run_eval_shard(trainer, pl_module, exp_dir, dataset_root)
        except FileNotFoundError as exc:
            # Keep training alive even when eval data is missing.
            eval_skip_reason = str(exc)
        except Exception as exc:
            eval_error_message = f"{type(exc).__name__}: {exc}"

        self._barrier(trainer)

        any_eval_error = self._any_rank_true(trainer, eval_error_message is not None)
        if any_eval_error:
            if rank == 0:
                detail = eval_error_message or "an exception occurred on at least one rank"
                CONSOLE.print(
                    f"[red][TapVidDavisEval][/red] failed on distributed shard; skip this epoch: "
                    f"{detail}"
                )
            self._log_davis_unavailable(trainer, pl_module)
            return

        any_eval_skip = self._any_rank_true(trainer, eval_skip_reason is not None)
        if any_eval_skip:
            if rank == 0:
                detail = eval_skip_reason or "missing eval data on at least one rank"
                CONSOLE.print(f"[yellow][TapVidDavisEval][/yellow] skipped: {detail}")
            self._log_davis_unavailable(trainer, pl_module)
            return

        # Aggregate on rank0.
        prog_jac = None
        prog_pck = None
        prog_enabled = False
        aggregate_error: str | None = None
        if rank == 0:
            try:
                from retracker.evaluation.aggregate import aggregate_metrics

                out = aggregate_metrics(exp_dir, self.dataset_name)
                out_path = os.path.join(exp_dir, f"result_eval_{self.dataset_name}.json")
                with open(out_path, "w") as f:
                    json.dump(out, f, indent=2)
                CONSOLE.print(f"[cyan][TapVidDavisEval][/cyan] wrote {out_path}")

                avg = out.get("avg", {}) if isinstance(out, dict) else {}
                avg = {k: float(v) for k, v in avg.items()} if isinstance(avg, dict) else {}

                if avg:
                    jac = avg.get("average_jaccard")
                    pck = avg.get("average_pts_within_thresh")
                    occ = avg.get("occlusion_accuracy")
                    num_seq = int(out.get("num_sequences", 0) or 0) if isinstance(out, dict) else 0
                    summary_bits = [f"n={num_seq}"]
                    if jac is not None:
                        summary_bits.append(f"jac={jac:.4f}")
                    if pck is not None:
                        summary_bits.append(f"pck={pck:.4f}")
                    if occ is not None:
                        summary_bits.append(f"occ={occ:.4f}")
                    CONSOLE.print(f"[cyan][TapVidDavisEval][/cyan] " + "  ".join(summary_bits))

                # Log metrics:
                # - as `davis/jac/*` and `davis/pck/*` for easy TensorBoard grouping
                # - plus convenience `davis/jac` and `davis/pck` for progress bar display
                if avg and getattr(trainer, "logger", None) is not None:
                    def _remap_metric_key(key: str) -> str:
                        if key == "average_jaccard":
                            return "davis/jac/avg"
                        if key == "average_pts_within_thresh":
                            return "davis/pck/avg"
                        if key == "occlusion_accuracy":
                            return "davis/occ_acc"
                        if key.startswith("jaccard_"):
                            thr = key.rsplit("_", 1)[-1]
                            return f"davis/jac/{thr}"
                        if key.startswith("pts_within_"):
                            thr = key.rsplit("_", 1)[-1]
                            return f"davis/pck/{thr}"
                        return f"davis/{key}"

                    tb_metrics = {_remap_metric_key(k): float(v) for k, v in avg.items()}
                    if "davis/jac/avg" in tb_metrics:
                        tb_metrics["davis/jac"] = tb_metrics["davis/jac/avg"]
                    if "davis/pck/avg" in tb_metrics:
                        tb_metrics["davis/pck"] = tb_metrics["davis/pck/avg"]

                    prog_jac = tb_metrics.get("davis/jac")
                    prog_pck = tb_metrics.get("davis/pck")
                    prog_enabled = prog_jac is not None or prog_pck is not None

                    try:
                        trainer.logger.log_metrics(tb_metrics, step=step)
                    except Exception:
                        pass
            except Exception as exc:
                aggregate_error = f"{type(exc).__name__}: {exc}"

        any_aggregate_error = self._any_rank_true(trainer, aggregate_error is not None)
        if any_aggregate_error:
            if rank == 0:
                detail = aggregate_error or "aggregation failed on at least one rank"
                CONSOLE.print(
                    "[yellow][TapVidDavisEval][/yellow] skip metric logging this epoch: "
                    f"{detail}"
                )
            self._log_davis_unavailable(trainer, pl_module)
            return

        # Progress bar / console training logs: broadcast aggregated jac/pck to all ranks
        # and log with sync_dist so Lightning doesn't warn.
        has_jac = bool(self._broadcast_obj(trainer, bool(prog_jac is not None)))
        has_pck = bool(self._broadcast_obj(trainer, bool(prog_pck is not None)))
        _, world_size = self._resolve_rank_world_size(trainer)
        sync_dist = world_size > 1
        if has_jac:
            prog_jac = float(self._broadcast_obj(trainer, float(prog_jac if prog_jac is not None else 0.0)))
        if has_pck:
            prog_pck = float(self._broadcast_obj(trainer, float(prog_pck if prog_pck is not None else 0.0)))
        if has_jac or has_pck:
            try:
                if has_jac:
                    pl_module.log(
                        "davis/jac",
                        prog_jac,
                        prog_bar=True,
                        logger=False,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=sync_dist,
                        add_dataloader_idx=False,
                    )
                if has_pck:
                    pl_module.log(
                        "davis/pck",
                        prog_pck,
                        prog_bar=True,
                        logger=False,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=sync_dist,
                        add_dataloader_idx=False,
                    )
                    pl_module.log(
                        "davis/pck/avg",
                        prog_pck,
                        prog_bar=False,
                        logger=False,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=sync_dist,
                        add_dataloader_idx=False,
                    )
                logger_enabled = getattr(trainer, "logger", None) is not None
                if has_jac:
                    pl_module.log(
                        "davis_jac_avg",
                        prog_jac,
                        prog_bar=False,
                        logger=logger_enabled,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=sync_dist,
                        add_dataloader_idx=False,
                    )
                if has_pck:
                    pl_module.log(
                        "davis_pck_avg",
                        prog_pck,
                        prog_bar=False,
                        logger=logger_enabled,
                        on_step=False,
                        on_epoch=True,
                        sync_dist=sync_dist,
                        add_dataloader_idx=False,
                    )
            except Exception:
                pass

    def _run_eval_shard(self, trainer, pl_module, exp_dir: str, dataset_root: str) -> None:
        from retracker.data.datasets.tap_vid_datasets import TapVidDataset
        from retracker.data.datasets.utils import collate_fn
        from retracker.evaluation.publicevaluator import PublicEvaluator
        from retracker.inference.engine import ReTrackerEngine

        # Ensure the default CUDA device matches this rank.
        if torch.cuda.is_available():
            try:
                torch.cuda.set_device(pl_module.device)
            except Exception:
                pass

        if "tapvid" not in self.dataset_name:
            raise ValueError(f"Unsupported dataset_name={self.dataset_name!r} (expected tapvid_*)")

        dataset_type = self.dataset_name.split("_")[1]
        if dataset_type != "davis":
            raise ValueError(
                f"TapVidDavisEvalCallback only supports DAVIS, got dataset_name={self.dataset_name!r}"
            )

        data_root = os.path.join(dataset_root, "tapvid_davis", "tapvid_davis.pkl")
        if not os.path.exists(data_root):
            raise FileNotFoundError(f"TAP-Vid DAVIS pkl not found: {data_root}")

        resize_to = self.tapvid_resize_to
        if resize_to is not None:
            resize_to = tuple(int(x) for x in resize_to)

        queried_first = "strided" not in self.dataset_name
        cache_key = (data_root, resize_to, queried_first, bool(self.fast_eval))
        test_dataset = None
        if self._tapvid_dataset_cache is not None and self._tapvid_dataset_cache_key == cache_key:
            test_dataset = self._tapvid_dataset_cache
        else:
            test_dataset = TapVidDataset(
                dataset_type="davis",
                data_root=data_root,
                resize_to=resize_to,
                queried_first=queried_first,
                fast_eval=self.fast_eval,
            )
            self._tapvid_dataset_cache = test_dataset
            self._tapvid_dataset_cache_key = cache_key

        if self.max_sequences is not None and self.max_sequences > 0:
            max_n = min(int(self.max_sequences), len(test_dataset))
            test_dataset = torch.utils.data.Subset(test_dataset, list(range(max_n)))

        shard_id, world_size = self._resolve_rank_world_size(trainer)
        if world_size > 1:
            indices = list(range(shard_id, len(test_dataset), world_size))
            test_dataset = torch.utils.data.Subset(test_dataset, indices)

        CONSOLE.print(
            "[dim][TapVidDavisEval] "
            f"rank={shard_id}/{world_size} local_sequences={len(test_dataset)}[/dim]"
        )

        test_dataloader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

        evaluator = PublicEvaluator(
            exp_dir,
            load_dump=self.load_dump,
            save_dump=self.save_dump,
            skip_if_done=self.skip_if_done,
            save_video=self.save_video,
            tapvid_visibility_source=self.tapvid_visibility_source,
            tapvid_visibility_threshold=self.tapvid_visibility_threshold,
            tapvid_visibility_smoothing=self.tapvid_visibility_smoothing,
        )

        model = getattr(pl_module, "matcher", None)
        if model is None:
            raise AttributeError("pl_module has no attribute 'matcher' (expected PL_ReTracker)")

        # Snapshot and restore the training-only knobs that ReTrackerEngine tweaks for inference.
        orig_mode = model.training
        runtime_snapshot = self._capture_eval_runtime(model)

        # Save current (possibly drifted) BN running stats so we can restore them
        # after eval.  Then swap in the initial checkpoint BN stats for evaluation
        # to match standalone-eval behaviour and avoid systematic metric bias.
        training_bn_snapshot: dict[str, torch.Tensor] = {}
        if self._initial_bn_snapshot:
            training_bn_snapshot = self._snapshot_bn_buffers(model)
            self._restore_bn_buffers(model, self._initial_bn_snapshot)

        try:
            self._apply_eval_runtime(model)

            engine = ReTrackerEngine(
                retracker_model=model,
                interp_shape=self.interp_shape,
                enable_highres_inference=self.enable_highres_inference,
                coarse_resolution=self.coarse_resolution,
                query_batch_size=self.query_batch_size,
            )
            metrics = evaluator.evaluate(
                engine,
                dataset_name=self.dataset_name,
                dataloader=test_dataloader,
                visualize_every=self.visualize_every,
                step=int(getattr(trainer, "global_step", 0) or 0),
            )

            # Per-rank quick summary (useful for debugging multi-GPU sharding).
            avg = metrics.get("avg", {}) if isinstance(metrics, dict) else {}
            avg = {k: float(v) for k, v in avg.items()} if isinstance(avg, dict) else {}
            shard_suffix = f"_shard{shard_id}" if world_size > 1 else ""
            shard_out = os.path.join(exp_dir, f"result_eval_{self.dataset_name}{shard_suffix}.json")
            with open(shard_out, "w") as f:
                json.dump(avg, f, indent=2)
        finally:
            # Reset any leftover inference state before resuming training.
            try:
                if hasattr(model, "mem_manager"):
                    model.mem_manager.reset_all_memory()
            except Exception:
                pass
            try:
                self._restore_eval_runtime(model, runtime_snapshot)
                # Restore training-time BN stats so training continues normally.
                self._restore_bn_buffers(model, training_bn_snapshot)
                model.train(orig_mode)
            except Exception:
                pass
