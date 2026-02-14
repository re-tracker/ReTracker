from __future__ import annotations

from contextlib import contextmanager
from numbers import Real
import os
from pathlib import Path
import time
from typing import Any, Dict, Literal

import torch
from omegaconf import OmegaConf

from retracker.training.utils.logging import configure_logger
from retracker.training.utils.videodata import construct_pairs
from retracker.utils.checkpoint import load_retracker_state_dict
from retracker.utils.rich_utils import CONSOLE

try:
    import lightning.pytorch as pl  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal envs
    pl = None  # type: ignore[assignment]


class _LightningModuleFallback:
    """Minimal fallback for unit tests when Lightning is not installed."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.trainer = None
        self.logger = None
        self.loggers = []
        self.global_step = 0
        self.current_epoch = 0

    def log(self, *args: Any, **kwargs: Any) -> None:
        return None


LightningModuleBase = pl.LightningModule if pl is not None else _LightningModuleFallback


@contextmanager
def _passthrough_profile(_name: str):
    yield


def _build_default_profiler():
    """Best-effort profiler to keep training module importable without Lightning."""
    try:
        from retracker.training.profiler import PassThroughProfiler  # type: ignore[import-not-found]

        return PassThroughProfiler()
    except ModuleNotFoundError:
        return type("FallbackProfiler", (), {"profile": staticmethod(_passthrough_profile)})()
    except Exception:
        if pl is not None:
            raise
        return type("FallbackProfiler", (), {"profile": staticmethod(_passthrough_profile)})()


def class_parser(class_and_args, Class):
    from jsonargparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--model", type=Class)
    parser.add_argument("--data", type=dict)  # to ignore data
    config = class_and_args["init_args"]["config"]
    config_init = parser.instantiate_classes(config)
    return config_init.model


class PL_ReTracker(LightningModuleBase):
    def __init__(
        self,
        config,
        profiler: str | None = None,
        automatic_optimization: bool = True,
        pretrained_ckpt=None,
        dump_dir=None,
    ):
        super().__init__()
        self.automatic_optimization = automatic_optimization
        if isinstance(profiler, str):
            from retracker.training.profiler import build_profiler

            self.profiler = build_profiler(profiler)
        elif profiler is not None:
            self.profiler = profiler
        else:
            self.profiler = _build_default_profiler()
        self.config = OmegaConf.create(config)
        self.dump_dir = dump_dir
        # task_mode allows overriding runtime task (tracking vs matching)
        self.task_mode = None

        self._initialize_matcher_and_loss()
        self._initialize_flags_and_logs()
        self.debug_mode_init()
        self._load_pretrained_ckpt(pretrained_ckpt)
        self._configure_logging(dump_dir)

    @staticmethod
    def _disable_progress_bar_multinode(trainer) -> None:
        """Remove TQDMProgressBar in distributed / non-TTY runs to prevent hang.

        TQDMProgressBar.on_train_epoch_end hangs on rank 0 when refreshing /
        closing the tqdm bar in non-TTY environments (SLURM, redirected stdout,
        etc.).  This affects both multi-node AND single-node multi-GPU setups.
        cb.disable() alone is insufficient — the callback's hooks still run.
        We must remove it from the callback list entirely.
        """
        import sys

        from lightning.pytorch.callbacks.progress.tqdm_progress import TQDMProgressBar

        world_size = max(1, int(getattr(trainer, "world_size", 1) or 1))
        is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

        # Remove when: distributed (world_size > 1) OR non-TTY environment
        if world_size <= 1 and is_tty:
            return

        removed = []
        remaining = []
        for cb in trainer.callbacks:
            if isinstance(cb, TQDMProgressBar):
                removed.append(cb)
            else:
                remaining.append(cb)

        if removed:
            trainer.callbacks = remaining
            # Add safe text-based progress (rank-0 only, no tqdm).
            try:
                from retracker.training.callbacks import SimpleTrainingProgress

                trainer.callbacks.append(SimpleTrainingProgress())
            except Exception:
                pass
            rank = getattr(trainer, "global_rank", 0)
            if rank == 0:
                CONSOLE.print(
                    "[dim][PL_ReTracker] Replaced TQDMProgressBar with "
                    f"SimpleTrainingProgress (world_size={world_size}, is_tty={is_tty})[/dim]"
                )

    def on_fit_start(self) -> None:
        """Optionally enable TAP-Vid DAVIS evaluation during training.

        We can't always rely on editing YAML configs (e.g. read-only configs on shared
        filesystems). This hook allows enabling multi-GPU sharded DAVIS evaluation via
        environment variables:

          - RETRACKER_TAPVID_DAVIS_EVAL_EVERY_N_EPOCHS=2  (default when unset)

        Optional overrides:
          - RETRACKER_TAPVID_DAVIS_EVAL_DATASET_ROOT=/path/to/tapvid_root
          - RETRACKER_TAPVID_DAVIS_EVAL_OUTPUTS_ROOT=/path/to/outputs/eval
          - RETRACKER_TAPVID_DAVIS_EVAL_SAVE_VIDEO=0/1
          - RETRACKER_TAPVID_DAVIS_EVAL_VISUALIZE_EVERY=0
          - RETRACKER_TAPVID_DAVIS_EVAL_SEQUENCE_MODE=online|sliding_window|offline
            - RETRACKER_TAPVID_DAVIS_EVAL_JOINT_VIDEO_FRAMES=12
            - RETRACKER_TAPVID_DAVIS_EVAL_JOINT_VIDEO_OVERLAP=0.5
            - RETRACKER_TAPVID_DAVIS_EVAL_MULTI_FRAME_DECODER=0|1

        If `RETRACKER_TAPVID_DAVIS_EVAL_SEQUENCE_MODE` is not set, the callback
        now auto-follows training mode:
          - sliding_window training -> sliding_window DAVIS eval
          - non-sliding training -> online DAVIS eval
        """

        trainer = getattr(self, "trainer", None)
        if trainer is None:
            return

        # ── Fix: disable TQDMProgressBar on multi-node to prevent hang ────
        self._disable_progress_bar_multinode(trainer)

        # Enabled by default every 2 epochs; set 0/false/off/none/null to disable.
        every_raw = os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_EVERY_N_EPOCHS", "").strip()
        if not every_raw:
            every_raw = "2"
        if every_raw.lower() in {"0", "false", "off", "none", "null"}:
            return
        try:
            every_n_epochs = int(every_raw)
        except ValueError:
            if getattr(trainer, "global_rank", 0) == 0:
                CONSOLE.print(
                    f"[yellow]Invalid RETRACKER_TAPVID_DAVIS_EVAL_EVERY_N_EPOCHS={every_raw!r} (expected int)[/yellow]"
                )
            return
        if every_n_epochs <= 0:
            return

        try:
            from retracker.training.callbacks import TapVidDavisEvalCallback
        except Exception as exc:
            if getattr(trainer, "global_rank", 0) == 0:
                CONSOLE.print(f"[yellow]Failed to import TapVidDavisEvalCallback: {exc}[/yellow]")
            return

        callbacks = list(getattr(trainer, "callbacks", []) or [])
        if any(isinstance(cb, TapVidDavisEvalCallback) for cb in callbacks):
            return

        dataset_root = os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_DATASET_ROOT")
        outputs_root = os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_OUTPUTS_ROOT")

        save_video = bool(int(os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_SAVE_VIDEO", "0") or 0))
        visualize_every = int(os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_VISUALIZE_EVERY", "0") or 0)
        save_dump = bool(int(os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_SAVE_DUMP", "0") or 0))
        fast_eval = bool(int(os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_FAST", "0") or 0))

        matcher = getattr(self, "matcher", None)
        train_joint = bool(getattr(matcher, "use_joint_video_forward", False))
        train_sliding = bool(getattr(matcher, "joint_video_forward_sliding", False))
        train_multiframe_eval = train_joint and train_sliding

        eval_sequence_mode_raw = os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_SEQUENCE_MODE", "").strip()
        if eval_sequence_mode_raw:
            eval_sequence_mode = eval_sequence_mode_raw
        else:
            eval_sequence_mode = "sliding_window" if train_multiframe_eval else "online"

        eval_joint_video_forward_frames = int(
            getattr(matcher, "joint_video_forward_frames", 12) or 12
        )
        frames_raw = os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_JOINT_VIDEO_FRAMES", "").strip()
        if frames_raw:
            try:
                eval_joint_video_forward_frames = int(frames_raw)
            except ValueError:
                if getattr(trainer, "global_rank", 0) == 0:
                    CONSOLE.print(
                        "[yellow]Invalid RETRACKER_TAPVID_DAVIS_EVAL_JOINT_VIDEO_FRAMES="
                        f"{frames_raw!r} (expected int); fallback to 12[/yellow]"
                    )

        eval_joint_video_forward_overlap = float(
            getattr(matcher, "joint_video_forward_overlap", 0.5) or 0.5
        )
        overlap_raw = os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_JOINT_VIDEO_OVERLAP", "").strip()
        if overlap_raw:
            try:
                eval_joint_video_forward_overlap = float(overlap_raw)
            except ValueError:
                if getattr(trainer, "global_rank", 0) == 0:
                    CONSOLE.print(
                        "[yellow]Invalid RETRACKER_TAPVID_DAVIS_EVAL_JOINT_VIDEO_OVERLAP="
                        f"{overlap_raw!r} (expected float); fallback to 0.5[/yellow]"
                    )

        decoder_raw = os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_MULTI_FRAME_DECODER", "").strip().lower()
        eval_multi_frame_decoder = None
        if decoder_raw:
            if decoder_raw in {"1", "true", "on", "yes"}:
                eval_multi_frame_decoder = True
            elif decoder_raw in {"0", "false", "off", "no"}:
                eval_multi_frame_decoder = False
            elif getattr(trainer, "global_rank", 0) == 0:
                CONSOLE.print(
                    "[yellow]Invalid RETRACKER_TAPVID_DAVIS_EVAL_MULTI_FRAME_DECODER="
                    f"{decoder_raw!r} (expected 0/1/true/false); fallback to inherit[/yellow]"
                )
        else:
            eval_mode_norm = str(eval_sequence_mode).lower().replace("-", "_")
            if eval_mode_norm == "offline":
                eval_mode_norm = "sliding_window"
            eval_multi_frame_decoder = eval_mode_norm == "sliding_window"

        max_seqs_raw = os.getenv("RETRACKER_TAPVID_DAVIS_EVAL_MAX_SEQS", "").strip()
        max_sequences = None
        if max_seqs_raw:
            try:
                max_sequences = int(max_seqs_raw)
            except ValueError:
                if getattr(trainer, "global_rank", 0) == 0:
                    CONSOLE.print(
                        f"[yellow]Invalid RETRACKER_TAPVID_DAVIS_EVAL_MAX_SEQS={max_seqs_raw!r} (expected int)[/yellow]"
                    )

        cb = TapVidDavisEvalCallback(
            every_n_epochs=every_n_epochs,
            dataset_root=(dataset_root.strip() or None) if dataset_root else None,
            eval_outputs_root=(outputs_root.strip() or None) if outputs_root else None,
            max_sequences=max_sequences,
            visualize_every=visualize_every,
            save_video=save_video,
            save_dump=save_dump,
            fast_eval=fast_eval,
            eval_sequence_mode=eval_sequence_mode,
            eval_joint_video_forward_frames=eval_joint_video_forward_frames,
            eval_joint_video_forward_overlap=eval_joint_video_forward_overlap,
            eval_multi_frame_decoder=eval_multi_frame_decoder,
        )
        trainer.callbacks.append(cb)

        if getattr(trainer, "global_rank", 0) == 0:
            CONSOLE.print(
                f"[cyan]Enabled training-time TAP-Vid DAVIS eval every {every_n_epochs} epoch(s).[/cyan]"
            )

    def _initialize_matcher_and_loss(self):
        """Initialize the matcher and loss function based on the config."""
        from retracker.models import ReTracker
        from retracker.training.losses.retracker_loss import ReTrackerLoss

        self.matcher = ReTracker(config=self.config.retracker_config)
        self.loss = ReTrackerLoss(config=self.config.loss_config, model=self.matcher)
        self.matcher.model_task_type = self.config.model_task_type
        CONSOLE.print(f"{self.config.model_task_type}")

    def _load_pretrained_ckpt(self, pretrained_ckpt):
        """Load pretrained checkpoint if provided.

        Supports:
        - raw `state_dict` checkpoints produced by `torch.save(model.state_dict())`
        - Lightning checkpoints that store weights under `state_dict` (often with a
          `matcher.` prefix for this project).
        """
        if pretrained_ckpt is None:
            return
        if isinstance(pretrained_ckpt, str) and pretrained_ckpt.strip().lower() in {"", "none", "null"}:
            return

        state_dict, load_meta = load_retracker_state_dict(
            pretrained_ckpt,
            map_location="cpu",
            weights_only=True,
            # Allow loading public split checkpoints without a companion;
            # DINOv3 backbone can be initialized separately from configured
            # local/authorized weights.
            require_companion_for_split=False,
        )

        # Heuristic: Lightning checkpoints typically prefix weights with `matcher.` or `module.`
        # (DDP). Try a few variants and pick the one that matches most keys.
        matcher_keys = set(self.matcher.state_dict().keys())

        def score(candidate: dict) -> int:
            return len(matcher_keys.intersection(candidate.keys()))

        candidates: list[tuple[str | None, dict]] = [(None, state_dict)]
        known_prefixes = [
            "matcher.",
            "module.",
            "model.",
            "net.",
            "module.matcher.",
            "matcher.module.",
        ]
        for prefix in known_prefixes:
            if any(str(k).startswith(prefix) for k in state_dict.keys()):
                stripped = {
                    str(k)[len(prefix) :]: v for k, v in state_dict.items() if str(k).startswith(prefix)
                }
                candidates.append((prefix, stripped))

        best_prefix, best_state = max(candidates, key=lambda item: score(item[1]))
        # Load only matching keys to avoid huge "unexpected key" lists when strict=False.
        filtered = {k: v for k, v in best_state.items() if k in matcher_keys}

        incompatible = self.matcher.load_state_dict(filtered, strict=False)

        total = len(matcher_keys)
        matched = len(filtered)
        dinov3_ckpt = load_meta.get("dinov3_checkpoint")
        resolved_alias = load_meta.get("resolved_alias")
        if load_meta.get("main_dinov3_stripped") and not dinov3_ckpt:
            CONSOLE.print(
                "[yellow][WARNING][/yellow] Pretrained split checkpoint has no DINOv3 companion; "
                "keeping initialized backbone weights."
            )
        if dinov3_ckpt:
            CONSOLE.print(
                "[dim]Merged split checkpoint: "
                f"main={load_meta.get('main_checkpoint')} + dinov3={dinov3_ckpt}"
                "[/dim]"
            )
        if resolved_alias:
            CONSOLE.print(
                f"[dim]Pretrained checkpoint alias resolved: {resolved_alias}"
                f" -> {load_meta.get('main_checkpoint')}[/dim]"
            )
        if best_prefix:
            CONSOLE.print(f"[dim]Pretrained checkpoint: stripped prefix '{best_prefix}'[/dim]")
        CONSOLE.print(
            f"[dim]Loaded pretrained checkpoint: {pretrained_ckpt} "
            f"(matched {matched}/{total} tensors)[/dim]"
        )

        # Print short summaries (avoid spamming full key lists).
        if incompatible.missing_keys:
            CONSOLE.print(f"[dim]Missing keys: {len(incompatible.missing_keys)}[/dim]")
        if incompatible.unexpected_keys:
            CONSOLE.print(f"[yellow]Unexpected keys: {len(incompatible.unexpected_keys)}[/yellow]")

    def _configure_logging(self, dump_dir):
        """Configure logging and create dump directory if specified."""
        if dump_dir is not None:
            Path(dump_dir).mkdir(parents=True, exist_ok=True)
            configure_logger(dump_dir)
            CONSOLE.print(f"[dim]Dumped to: {dump_dir}[/dim]")

    def _initialize_flags_and_logs(self):
        """Initialize flags and logging containers."""
        self.abort_current_branch_flag = False
        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []
        self.validation_sequence_outputs = []
        self.frame_logs = {}
        self.video_logs = {}
        self.video_data_cache = []
        self._last_task_label = None
        self._train_task_plot_counts = {"matching": 0, "tracking": 0}
        self._val_task_plot_counts = {"matching": 0, "tracking": 0}
        # Perf/sys monitoring (logged from hooks; cheap and optional).
        self._perf_batch_start_time: float | None = None
        self._last_sys_metrics_step: int = -1

    def configure_optimizers(self):
        from retracker.training.optim import build_optimizer, build_scheduler

        optimizer = build_optimizer(self, self.config.optimizer_config)
        scheduler = build_scheduler(self.config.optimizer_config, optimizer)
        return [optimizer], [scheduler]

    def optimizer_zero_grad(self, epoch: int, batch_idx: int, optimizer: torch.optim.Optimizer) -> None:
        # Using `set_to_none=True` reduces memory writes and can improve throughput
        # for large models.
        optimizer.zero_grad(set_to_none=True)

    def on_fit_end(self) -> None:
        # Print profiler summary when explicitly enabled.
        if getattr(self.trainer, "global_rank", 0) != 0:
            return
        if not hasattr(self.profiler, "summary"):
            return
        try:
            summary = self.profiler.summary()
        except Exception:
            return
        if isinstance(summary, str) and summary.strip():
            CONSOLE.print("\n[bold]Profiler Summary[/bold]")
            CONSOLE.print(summary, markup=False)

    def training_step(self, batch, batch_idx):
        # Debug: Comprehensive data logging for distributed training verification
        if self.debug_mode and batch_idx < self.debug_batches:
            self._log_debug_info(batch, batch_idx, mode="train")

        loss_dict = {}
        loss_dict = self._unified_training_step(batch, batch_idx)
        return loss_dict

    def on_train_batch_start(self, batch, batch_idx) -> None:
        # Used by `on_train_batch_end` for perf metrics.
        self._perf_batch_start_time = time.perf_counter()

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        """Lightweight system/perf metrics (rank0 only).

        Keep this cheap; anything expensive should be gated by env vars.
        """

        trainer = getattr(self, "trainer", None)
        if trainer is None:
            return
        if getattr(trainer, "global_rank", 0) != 0:
            return
        if not getattr(self, "loggers", None):
            return

        step = int(getattr(self, "global_step", 0) or 0)
        if step == self._last_sys_metrics_step:
            return

        log_every = int(getattr(trainer, "log_every_n_steps", 50) or 50)
        if log_every > 1 and step % log_every != 0:
            return
        self._last_sys_metrics_step = step

        from retracker.training.utils.monitoring import compute_global_grad_norm, infer_batch_size

        # Performance timing.
        if self._perf_batch_start_time is not None:
            dt = max(0.0, time.perf_counter() - self._perf_batch_start_time)
            self.log("train/sys/perf/batch_time_ms", dt * 1000.0, on_step=True, on_epoch=False)
            bs = infer_batch_size(batch)
            if bs is not None and dt > 0:
                self.log("train/sys/perf/samples_per_sec", float(bs) / dt, on_step=True, on_epoch=False)

        # Learning rate (first optimizer).
        try:
            opt = trainer.optimizers[0]
        except Exception:
            opt = None
        if opt is not None:
            for i, group in enumerate(getattr(opt, "param_groups", [])):
                lr = group.get("lr")
                if lr is None:
                    continue
                name = group.get("retracker_group") or group.get("name") or f"group_{i}"
                safe = str(name).replace("/", "_").replace(" ", "_")
                self.log(f"train/sys/lr/{safe}", float(lr), on_step=True, on_epoch=False)

        # GPU memory (current device).
        if torch.cuda.is_available():
            gb = float(1024**3)
            self.log(
                "train/sys/gpu/mem_allocated_gb",
                float(torch.cuda.memory_allocated() / gb),
                on_step=True,
                on_epoch=False,
            )
            self.log(
                "train/sys/gpu/mem_reserved_gb",
                float(torch.cuda.memory_reserved() / gb),
                on_step=True,
                on_epoch=False,
            )
            self.log(
                "train/sys/gpu/max_mem_allocated_gb",
                float(torch.cuda.max_memory_allocated() / gb),
                on_step=True,
                on_epoch=False,
            )

        # Optional: gradient norm (can be expensive; disabled by default).
        grad_every = int(os.getenv("RETRACKER_TB_GRAD_NORM_EVERY_N", "0") or 0)
        if grad_every > 0 and step % grad_every == 0:
            self.log(
                "train/sys/grad/global_norm",
                compute_global_grad_norm(self.parameters()),
                on_step=True,
                on_epoch=False,
            )

    def on_train_epoch_start(self):
        """
         Epoch , Dataloader  Sampler  epoch.
        """
        current_epoch = self.current_epoch

        # Track peak CUDA memory per-epoch (rank0 only).
        if torch.cuda.is_available() and getattr(self.trainer, "global_rank", 0) == 0:
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        loaders = self.trainer.train_dataloader

        def _set_epoch(loader):
            #  batch_sampler (TaskSynchronizedBatchSampler)
            if hasattr(loader, "batch_sampler") and hasattr(loader.batch_sampler, "set_epoch"):
                loader.batch_sampler.set_epoch(current_epoch)
                # print(f"[ReTracker] Set batch_sampler epoch to {current_epoch}")
            #  sampler (RandomConcatSampler)
            elif hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
                loader.sampler.set_epoch(current_epoch)

        if loaders is None:
            return

        #  A: CombinedLoader (PL 2.0+ )
        if hasattr(loaders, "loaders"):
            loaders = loaders.loaders  #  dict  list

        #  B: List of Loaders
        if isinstance(loaders, list):
            for loader in loaders:
                _set_epoch(loader)

        #  C: Dict of Loaders
        elif isinstance(loaders, dict):
            for loader in loaders.values():
                _set_epoch(loader)

        #  D:  Loader
        else:
            _set_epoch(loaders)

    def on_train_epoch_end(self):
        if len(self.training_step_outputs) == 0:
            return

        # Debug: Detailed analysis of training_step_outputs
        loss_tensor = torch.stack(self.training_step_outputs)
        avg_loss = loss_tensor.mean()
        max_loss = loss_tensor.max()
        min_loss = loss_tensor.min()
        std_loss = loss_tensor.std()

        # Check for problematic values
        has_nan = torch.isnan(loss_tensor).any()
        has_inf = torch.isinf(loss_tensor).any()
        large_values = (loss_tensor > 1000).sum()

        if self.trainer.global_rank == 0:
            CONSOLE.print(f"\n[bold][Loss Analysis][/bold] @ Epoch {self.current_epoch:03}:")
            CONSOLE.print(f"  avg_loss={avg_loss:.6f}")
            CONSOLE.print(f"  max_loss={max_loss:.6f}")
            CONSOLE.print(f"  min_loss={min_loss:.6f}")
            CONSOLE.print(f"  std_loss={std_loss:.6f}")
            CONSOLE.print(f"  num_steps={len(self.training_step_outputs)}")
            CONSOLE.print(f"  has_nan={has_nan}, has_inf={has_inf}")
            CONSOLE.print(f"  large_values(>1000)={large_values}")

            # Show some sample values
            if len(loss_tensor) > 0:
                sample_values = loss_tensor[: min(10, len(loss_tensor))].tolist()
                CONSOLE.print(f"  sample_values={[f'{v:.3f}' for v in sample_values]}")

            # Check if this epoch has abnormal values
            if avg_loss > 100 or has_nan or has_inf:
                CONSOLE.print(
                    f"[yellow]WARNING: abnormal epoch detected (epoch={self.current_epoch})[/yellow]"
                )
                CONSOLE.print(f"   All loss values: {loss_tensor.tolist()}")
                CONSOLE.print(f"   Rank: {self.trainer.global_rank}")

        from retracker.training.utils.tb_tags import normalize_tb_tag

        self.log(normalize_tb_tag("training_epoch_average", namespace="train"), avg_loss)
        self.log(normalize_tb_tag("training_epoch_max_loss", namespace="train"), max_loss)
        self.log(normalize_tb_tag("training_epoch_min_loss", namespace="train"), min_loss)
        self.log(normalize_tb_tag("training_epoch_std_loss", namespace="train"), std_loss)
        self.log(normalize_tb_tag("training_epoch_has_nan", namespace="train"), float(has_nan))
        self.log(normalize_tb_tag("training_epoch_has_inf", namespace="train"), float(has_inf))
        self.log(
            normalize_tb_tag("training_epoch_large_values", namespace="train"), float(large_values)
        )

        self.training_step_outputs.clear()  # free memory

        # Avoid logging scalars with `global_step=current_epoch` while other logs
        # use the real `global_step`, which creates out-of-order steps in the same
        # event file and can break TensorBoard scalar panels.

    def validation_step(self, batch, batch_idx):
        # Debug: Log validation data for verification
        if self.debug_mode and batch_idx < self.debug_batches:
            self._log_debug_info(batch, batch_idx, mode="val")

        ret = self._unified_validation_step(batch, batch_idx)
        task_mode = self._infer_task_mode_from_batch(batch) if isinstance(batch, dict) else "tracking"

        # Log validation loss/metrics so TensorBoard shows train vs val clearly.
        if ret is not None and isinstance(ret, dict) and "loss" in ret:
            from retracker.training.utils.tb_tags import normalize_tb_tag

            trainer = getattr(self, "trainer", None)
            sync_dist = bool(getattr(trainer, "world_size", 1) > 1) if trainer is not None else False
            task_namespace = f"val/{task_mode}"
            compare_loss_tag = self._build_task_compare_tag(
                "loss",
                mode_namespace="val",
                task_mode=task_mode,
            )

            self.log(
                normalize_tb_tag("loss", namespace="val"),
                ret["loss"],
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=sync_dist,
            )
            self.log(
                normalize_tb_tag("loss", namespace=task_namespace),
                ret["loss"],
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=sync_dist,
            )
            self.log(
                compare_loss_tag,
                ret["loss"],
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=sync_dist,
            )

            if isinstance(batch, dict):
                for k, v in (batch.get("loss_scalars") or {}).items():
                    if k == "loss":
                        continue
                    compare_tag = self._build_task_compare_tag(
                        k,
                        mode_namespace="val",
                        task_mode=task_mode,
                    )
                    self.log(
                        normalize_tb_tag(k, namespace="val"),
                        v,
                        on_step=False,
                        on_epoch=True,
                        prog_bar=False,
                        sync_dist=sync_dist,
                    )
                    self.log(
                        normalize_tb_tag(k, namespace=task_namespace),
                        v,
                        on_step=False,
                        on_epoch=True,
                        prog_bar=False,
                        sync_dist=sync_dist,
                    )
                    self.log(
                        compare_tag,
                        v,
                        on_step=False,
                        on_epoch=True,
                        prog_bar=False,
                        sync_dist=sync_dist,
                    )
                for k, v in (batch.get("metrics") or {}).items():
                    if not self._is_loggable_scalar(v):
                        continue
                    compare_tag = self._build_task_compare_tag(
                        k,
                        mode_namespace="val",
                        task_mode=task_mode,
                    )
                    self.log(
                        normalize_tb_tag(k, namespace="val"),
                        v,
                        on_step=False,
                        on_epoch=True,
                        prog_bar=False,
                        sync_dist=sync_dist,
                    )
                    self.log(
                        normalize_tb_tag(k, namespace=task_namespace),
                        v,
                        on_step=False,
                        on_epoch=True,
                        prog_bar=False,
                        sync_dist=sync_dist,
                    )
                    self.log(
                        compare_tag,
                        v,
                        on_step=False,
                        on_epoch=True,
                        prog_bar=False,
                        sync_dist=sync_dist,
                    )
        return ret

    def on_validation_epoch_start(self):
        pass

    def on_validation_epoch_end(self):
        pass

    ############################################
    ######### IMPLEMENTED PIPELINE #############
    ############################################
    def _unified_validation_step(self, batch, batch_idx):
        task_mode = self._infer_task_mode_from_batch(batch)
        task_group = self._infer_task_group_from_batch(batch)
        if hasattr(self, "matcher"):
            self.matcher.set_task_mode(task_mode)

        if task_mode == "matching":
            loss_dict = self._trainval_image_matching(batch, type="validation")
            if loss_dict is None or batch is None:
                self.zero_grad()
                return None

            if self.config.viz_config.enable_plotting:
                plot_interval = self.config.viz_config.matches_plot_interval
                match_plot_idx = int(self._val_task_plot_counts.get(task_group, 0))
                self._val_task_plot_counts[task_group] = match_plot_idx + 1
                if match_plot_idx % plot_interval == 0:
                    self.compute_metrics_for_matching_task(
                        batch, batch_idx, self.config, mode="Validation", has_gt_pos=True
                    )
                    self._log_matching_pairs(
                        batch,
                        batch_idx,
                        self.config,
                        mode="Validation",
                        has_gt_pos=True,
                        plot_flow=False,
                    )
            return {"loss": batch["loss_scalars"]["loss"]}

        # Tracking / video path (legacy).
        loss_dict = self._causal_trainval_video(batch, type="validation")
        if batch is None:
            self.zero_grad()
            return None
        ret = {"loss": batch["loss_scalars"]["loss"]}

        prepared_data = self._prepare_data_for_viz_and_eval(batch)
        if self.config.viz_config.enable_plotting:
            plot_interval = self.config.viz_config.matches_plot_interval
            tracking_plot_idx = int(self._val_task_plot_counts.get(task_group, 0))
            self._val_task_plot_counts[task_group] = tracking_plot_idx + 1
            if tracking_plot_idx % plot_interval == 0:
                metric_dict, _ = self._compute_metrics(prepared_data)
                prepared_data.update(metric_dict["metrics"])
                self._log_visualization(prepared_data, mode="Validation", task_group=task_group)

        with self.profiler.profile("Compute metrics"):
            from retracker.training.utils.metrics import compute_traj_errors_video

            compute_traj_errors_video(prepared_data, self.config)

        metrics = {
            "traj_errs": prepared_data["traj_errs"],
            "traj_errs_raw": prepared_data["traj_errs_raw"],
            "occ_errs": prepared_data["occ_errs"],
            "identifiers": prepared_data["identifiers"],
        }
        self.validation_step_outputs.append(metrics)
        return ret

    def _unified_training_step(self, batch, batch_idx):
        rank = self.trainer.global_rank
        task_mode = self._infer_task_mode_from_batch(batch)
        task_group = self._infer_task_group_from_batch(batch)

        if hasattr(self, "matcher"):
            self.matcher.set_task_mode(task_mode)

        # Avoid per-step console printing in normal training (very slow).
        if self.debug_mode and "images" in batch and rank == 0:
            seq_len = int(batch["images"].shape[1])
            task_label = "MATCHING" if task_mode == "matching" else f"TRACKING(T={seq_len})"
            if task_label != self._last_task_label:
                self._last_task_label = task_label
                CONSOLE.print(f"[dim]>>> [Rank {rank}] Step {batch_idx}: {task_label}[/dim]")

        if task_mode == "matching":
            loss_dict = self._trainval_image_matching(batch, type="training")
        else:
            loss_dict = self._causal_trainval_video(batch, type="training")
        if loss_dict is None:
            self.zero_grad()
            return None
        ret = {"loss": batch["loss_scalars"]["loss"]} | (
            {"metrics": batch["metrics"]} if "metrics" in batch.keys() else {"metrics": {}}
        )

        from retracker.training.utils.tb_tags import normalize_tb_tag

        trainer = getattr(self, "trainer", None)
        sync_dist = bool(getattr(trainer, "world_size", 1) > 1) if trainer is not None else False
        task_namespace = f"train/{task_mode}"

        for key, value in ret["metrics"].items():
            if not self._is_loggable_scalar(value):
                continue
            compare_tag = self._build_task_compare_tag(
                key,
                mode_namespace="train",
                task_mode=task_mode,
            )
            self.log(
                normalize_tb_tag(key, namespace="train"),
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=sync_dist,
            )
            self.log(
                normalize_tb_tag(key, namespace=task_namespace),
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=sync_dist,
            )
            self.log(
                compare_tag,
                value,
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                sync_dist=sync_dist,
            )
        show_loss_prog = bool(int(os.getenv("RETRACKER_TQDM_LOSS", "0") or 0))
        for key, value in batch["loss_scalars"].items():
            # Keep TensorBoard tidy: only the total loss gets per-step logging.
            # Component losses are epoch-aggregated to reduce tag spam and improve readability.
            on_step = key == "loss"
            compare_tag = self._build_task_compare_tag(
                key,
                mode_namespace="train",
                task_mode=task_mode,
            )
            self.log(
                normalize_tb_tag(key, namespace="train"),
                value,
                on_epoch=True,
                on_step=on_step,
                prog_bar=(key == "loss" and show_loss_prog),
                sync_dist=sync_dist,
            )
            self.log(
                normalize_tb_tag(key, namespace=task_namespace),
                value,
                on_epoch=True,
                on_step=on_step,
                prog_bar=False,
                sync_dist=sync_dist,
            )
            self.log(
                compare_tag,
                value,
                on_epoch=True,
                on_step=on_step,
                prog_bar=False,
                sync_dist=sync_dist,
            )

        if self.config.viz_config.enable_plotting:
            plot_interval = self.config.viz_config.matches_plot_interval
            task_plot_idx = int(self._train_task_plot_counts.get(task_group, 0))
            self._train_task_plot_counts[task_group] = task_plot_idx + 1
            if task_plot_idx % plot_interval == 0:
                if task_mode == "matching":
                    self.compute_metrics_for_matching_task(
                        batch, batch_idx, self.config, mode="Train", has_gt_pos=True
                    )
                    self._log_matching_pairs(
                        batch,
                        batch_idx,
                        self.config,
                        mode="Train",
                        has_gt_pos=True,
                        plot_flow=False,
                    )
                else:
                    prepared_data = self._prepare_data_for_viz_and_eval(batch)
                    metric_dict, _ = self._compute_metrics(prepared_data, mode="Train")
                    prepared_data.update(metric_dict["metrics"])
                    self._log_visualization(prepared_data, mode="Train", task_group=task_group)
                    # self._log_video_for_causal_tracking(batch, ret, self.global_step, 'Train')
        return loss_dict

    @staticmethod
    def _infer_task_mode_from_batch(batch: Dict[str, Any]) -> Literal["matching", "tracking"]:
        """Infer runtime task mode from the batch structure.

        UnifiedDataModule sets `task_type` to a list of strings ('matching'/'tracking').
        As a fallback, we also infer from the frame dimension of `images`.
        """
        if batch is None:
            return "tracking"

        # If the batch already contains tracking-style supervision tensors, it must
        # go through the video path regardless of what `task_type` says.
        # (E.g. MegaDepth multi-view "matching-as-video" returns trajs/valids/occs.)
        if any(k in batch for k in ("trajs", "valids", "occs")):
            return "tracking"

        task_type = batch.get("task_type", None)
        if isinstance(task_type, (list, tuple)) and len(task_type) > 0:
            if str(task_type[0]).lower() == "matching":
                # Some "matching" datasets (e.g. MegaDepth multi-view) return
                # tracking-style clips with T>2. Route them through the video path
                # to avoid pairwise supervision logic.
                if "images" in batch and hasattr(batch["images"], "shape"):
                    if int(batch["images"].shape[1]) > 2:
                        return "tracking"
                return "matching"
            return "tracking"

        if "images" in batch and hasattr(batch["images"], "shape"):
            # For MegaDepth/ScanNet matching datasets, images are stacked as T=2.
            if int(batch["images"].shape[1]) == 2:
                return "matching"

        return "tracking"

    @staticmethod
    def _infer_task_group_from_batch(batch: Dict[str, Any]) -> Literal["matching", "tracking"]:
        """Infer original task group for visualization namespace.

        Different from `_infer_task_mode_from_batch`: matching datasets with multi-frame
        clips may run through tracking mode for loss/forward, but visualization should still
        be grouped under matching.
        """
        if batch is None:
            return "tracking"

        task_type = batch.get("task_type", None)
        if isinstance(task_type, (list, tuple)) and len(task_type) > 0:
            return "matching" if str(task_type[0]).lower() == "matching" else "tracking"
        if isinstance(task_type, str):
            return "matching" if task_type.lower() == "matching" else "tracking"

        return PL_ReTracker._infer_task_mode_from_batch(batch)

    @staticmethod
    def _build_task_compare_tag(
        raw_metric_key: str,
        *,
        mode_namespace: Literal["train", "val"],
        task_mode: Literal["matching", "tracking"],
    ) -> str:
        """Build mirrored TB tag for task-wise trend comparison.

        Example:
            key='Fine/pck@8', mode='train', task='matching'
            -> train/compare/metrics/fine/pck/8px/matching
        """
        from retracker.training.utils.tb_tags import normalize_tb_tag

        task_ns = f"{mode_namespace}/{task_mode}"
        full_task_tag = normalize_tb_tag(raw_metric_key, namespace=task_ns)
        task_prefix = f"{task_ns}/"
        core_tag = full_task_tag[len(task_prefix) :] if full_task_tag.startswith(task_prefix) else full_task_tag
        return f"{mode_namespace}/compare/{core_tag}/{task_mode}"

    @staticmethod
    def _is_loggable_scalar(value: Any) -> bool:
        if isinstance(value, torch.Tensor):
            return value.numel() == 1
        return isinstance(value, Real)

    def _trainval_image_matching(self, batch: Dict[str, Any], type: str):
        """Train/val a single image-pair matching batch (e.g. MegaDepth).

        Matching datasets do not come with tracking-style `occs/trajs/valids`
        tensors by default, so we:
        1) build supervision via depth/pose warping (compute_supervision_coarse),
        2) run the model on the pair,
        3) compute loss with ReTrackerLoss.forward.
        """
        self.video_data = batch  # used by optimizer_closure (kept for compatibility)
        self.matcher.mem_manager.reset_all_memory()
        self.abort_current_branch_flag = False
        self.video_data_cache = []

        # Some codepaths expect image0/image1 even if `images` exists.
        if "image0" not in batch and "images" in batch:
            batch["image0"] = batch["images"][:, 0]
            batch["image1"] = batch["images"][:, 1]

        # Build supervision for matching datasets (MegaDepth, ScanNet).
        from retracker.training.supervision import (
            add_items_for_matching_task,
            compute_supervision_coarse,
        )

        with self.profiler.profile("1. Matching supervision"):
            compute_supervision_coarse(batch, self.config)
            add_items_for_matching_task(batch)

        # Forward the pair.
        mode = "train" if type == "training" else "eval"
        with self.profiler.profile("2. ReTracker matching forwarding"):
            ret_state = self.matcher(batch, mode=mode)
        if ret_state:
            return None

        # Compute matching loss (populates batch['loss'] and batch['loss_scalars']).
        with self.profiler.profile("3. Compute matching losses"):
            self.loss(batch, batch)

        # For visualization/metrics helpers, mirror the keys used by the video path.
        if "mkpts1_f" in batch and "pred_visibles" in batch:
            batch.update(
                {
                    "pred_trajs": batch["mkpts1_f"],  # (B*N), F=1, 2
                    "pred_occs": ~batch["pred_visibles"],  # (B*N), F=1, 1
                }
            )

        # Track loss stats for epoch logging (keep behavior similar to video path).
        self.batch_loss = batch["loss_scalars"]["loss"]
        loss_value = batch["loss_scalars"]["loss"]
        if self.debug_mode or bool(int(os.getenv("RETRACKER_NUMERIC_CHECK", "0") or 0)):
            if not torch.isfinite(loss_value):
                CONSOLE.print(
                    "[yellow]WARNING: NaN/Inf loss detected in matching batch; skipping value.[/yellow]"
                )
                CONSOLE.print(f"   Loss value: {loss_value}")
                CONSOLE.print(f"   Epoch: {self.current_epoch}, Rank: {self.trainer.global_rank}")
                return {"loss": batch["loss"]}

        if self.debug_mode:
            self.training_step_outputs.append(loss_value.detach())
        return {"loss": batch["loss"]}

    def _causal_trainval_video(self, batch, type):
        """Train or val a pair and dump useful information to cache;
            - apply some strategies and flags;
            - prepare data and supervisions;
            - forward;
            - optimize (if training);
            - cache data(remove later)
        Input:
        Outputs:
        """
        self.video_data = batch  # used in optimizer_closure
        # self.matcher.current_epoch = self.current_epoch
        self.matcher.mem_manager.reset_all_memory()
        self.abort_current_branch_flag = False
        self.video_data_cache = []

        _, loss_dict = self._causal_video_forward_and_compute_loss(self.video_data, self.video_logs)

        batch.update(
            {
                # trajs in frame0 are GT
                "pred_trajs": self.video_logs["video_trajs"],  # BXN, F, 2
                "pred_occs": self.video_logs["video_occs"],  # BXN, F, 1
            }
        )

        self.batch_loss = batch["loss_scalars"]["loss"]

        # Debug: Check for abnormal loss values before appending
        loss_value = batch["loss_scalars"]["loss"]

        if self.debug_mode or bool(int(os.getenv("RETRACKER_NUMERIC_CHECK", "0") or 0)):
            # Check for NaN or infinite values.
            if not torch.isfinite(loss_value):
                CONSOLE.print("[yellow]WARNING: NaN/Inf loss detected; skipping this value.[/yellow]")
                CONSOLE.print(f"   Loss value: {loss_value}")
                CONSOLE.print(f"   Epoch: {self.current_epoch}, Rank: {self.trainer.global_rank}")
                return loss_dict

            # Check for abnormally large values.
            if loss_value > 1000:
                CONSOLE.print(f"[yellow]WARNING: large loss detected: {loss_value:.6f}[/yellow]")
                CONSOLE.print(f"   Epoch: {self.current_epoch}, Rank: {self.trainer.global_rank}")

        if self.debug_mode:
            self.training_step_outputs.append(loss_value.detach())
        return loss_dict

    def _causal_video_forward_and_compute_loss(self, data, video_logs):
        """train/inference a video, and log losses to video_logs
        len(sliding_res) == 1
        """
        self._ensure_batched_tracking(data)
        self._ensure_gt_cls_ids(data)
        # Optional fast path: run the whole clip (e.g. 12 frames) in one joint forward.
        # This is gated by the model config so older configs/checkpoints keep the legacy
        # pairwise loop behavior.
        if (
            getattr(self.matcher, "use_joint_video_forward", False)
            and "images" in data
            and (
                bool(getattr(self.matcher, "joint_video_forward_sliding", False))
                or int(data["images"].shape[1])
                <= int(getattr(self.matcher, "joint_video_forward_frames", 12))
            )
        ):
            use_sliding_train = bool(
                getattr(self.config.retracker_config, "joint_video_forward_sliding_train", False)
            )
            if (
                use_sliding_train
                and bool(getattr(self.matcher, "joint_video_forward_sliding", False))
                and int(data["images"].shape[1])
                > int(getattr(self.matcher, "joint_video_forward_frames", 12))
            ):
                return self._joint_video_forward_sliding_train(data, video_logs)
            # Dense flow predictions are only needed when the batch provides flow supervision.
            # Generating them unconditionally is expensive and can easily OOM on long clips.
            return_dense_flow = bool(
                "flow_gt" in data
                and bool(getattr(self.loss, "loss_config", {}).get("compute_flow_loss", False))
            )
            with self.profiler.profile("2. ReTracker joint forwarding"):
                video_res = self.matcher.joint_forward_sequence(
                    data, mode="train", return_dense_flow=return_dense_flow
                )

            # Align with the legacy structure expected by the loss code.
            video_res |= {"gt_cls_map_i_16x_j_8x": None}

            from einops import rearrange

            # `joint_forward_sequence` may sub-sample queries (fixed_fine_queries_num). Make
            # sure GT supervision matches the same query count to avoid CE shape mismatches.
            pred_cls_queries = video_res.get("pred_cls_queries")
            n_queries = int(pred_cls_queries.shape[2]) if pred_cls_queries is not None else None
            if "gt_cls_ids_S" in data and "gt_cls_ids_vis_S" in data:
                gt_cls_ids_src = data["gt_cls_ids_S"][:, 1:]
                gt_cls_ids_vis_src = data["gt_cls_ids_vis_S"][:, 1:]
                if n_queries is not None and int(gt_cls_ids_src.shape[-1]) != n_queries:
                    gt_cls_ids_src = gt_cls_ids_src[:, :, :n_queries]
                    gt_cls_ids_vis_src = gt_cls_ids_vis_src[:, :, :n_queries]

                gt_cls_ids = rearrange(gt_cls_ids_src, "B F N -> (B N) F")
                gt_cls_ids_vis = rearrange(gt_cls_ids_vis_src, "B F N -> (B N) F")
                video_res |= {"gt_cls_ids": gt_cls_ids, "gt_cls_ids_vis": gt_cls_ids_vis}
            else:
                # If supervision is unavailable, drop coarse-classification outputs.
                video_res.pop("pred_cls_queries", None)
                video_res.pop("pred_certainty_queries", None)
                video_res.pop("b_ids", None)
                video_res.pop("i_ids", None)

            if "flow_gt" in data.keys():
                video_res.update({"flow_gt": data["flow_gt"], "flow_valid_mask": data["flow_valid_mask"]})
                video_res.update({"queries": data["queries"]})  # B, N, 2

            with self.profiler.profile("3. Compute losses"):
                loss_dict = self.loss.causal_video_forward(data, video_res)

            with self.profiler.profile("4. Summarization tracking results"):
                if "loss_f" not in data["loss_scalars"]:
                    data["loss_scalars"]["loss_f"] = torch.tensor(0)

                video_logs.update(
                    {
                        "avg_loss_scalar": data["loss_scalars"]["loss"],
                        "avg_c_loss_scalar": 0,
                        "avg_f_loss_scalar": data["loss_scalars"]["loss_f"],
                        "video_trajs": video_res["mkpts1_f"],
                        "b_ids": video_res.get("b_ids"),
                        "fine_certainty_logits": video_res["fine_certainty_logits"],
                        "fine_occlusion_logits": video_res["fine_occlusion_logits"],
                        "video_occs": ~video_res["pred_visibles"],
                        "updated_pos_nlvl_flow": video_res.get("updated_pos_nlvl_flow"),
                    }
                )

            return video_res, loss_dict

        video_res_list = []

        with self.profiler.profile("2. ReTracker forwarding"):
            triplet_N = construct_pairs(data)
            for _idx, triplet in enumerate(triplet_N):
                # with self.profiler.profile("Compute coarse supervision"):
                #     compute_supervision_coarse(triplet, self.config)
                ret_state = self.matcher(triplet)
                if ret_state:  # exception
                    return ret_state, None

                video_res_list.append(
                    {
                        "mkpts1_f": triplet["mkpts1_f"],  # BN F 2
                        "pred_visibles": triplet["pred_visibles"],  # BN F 1
                        "fine_occlusion_logits": triplet["fine_occlusion_logits"],
                        "fine_certainty_logits": triplet["fine_certainty_logits"],
                        "updated_pos_nlvl": triplet["updated_pos_nlvl"],  # BN F nlvl 2
                        "updated_occ_nlvl": triplet["updated_occ_nlvl"],  # BN F nlvl 2
                        "updated_exp_nlvl": triplet["updated_exp_nlvl"],  # BN F nlvl 2
                        "is_masked_list": triplet.get("is_masked_list", [False, False, False]),
                        "updated_pos_nlvl_flow": triplet["updated_pos_nlvl_flow"],  # BN F nlvl 2
                        "updated_occ_nlvl_flow": triplet["updated_occ_nlvl_flow"],  # BN F nlvl 2
                        "updated_exp_nlvl_flow": triplet["updated_exp_nlvl_flow"],  # BN F nlvl 2
                    }
                    | (
                        {
                            "b_ids": triplet["b_ids"][:, None],  # BN 1
                            "i_ids": triplet["i_ids"][:, None],  # BN 1
                            "pred_cls_queries": triplet["pred_cls_queries"][:, None],  # B 1 N C
                            "pred_certainty_queries": triplet["pred_certainty_queries"][
                                :, None
                            ],  # B 1 N 1
                        }
                        if "b_ids" in triplet.keys()
                        else {}
                    )
                )

        from retracker.models.utils.misc import _robust_cat

        # Collect all outputs to build res
        video_res = {
            "mkpts1_f": torch.cat([res["mkpts1_f"] for res in video_res_list], dim=1),
            "pred_visibles": torch.cat([res["pred_visibles"] for res in video_res_list], dim=1),
            "fine_certainty_logits": torch.cat(
                [res["fine_certainty_logits"] for res in video_res_list], dim=1
            ),
            "fine_occlusion_logits": torch.cat(
                [res["fine_occlusion_logits"] for res in video_res_list], dim=1
            ),
            "updated_pos_nlvl": _robust_cat(
                [res["updated_pos_nlvl"] for res in video_res_list], dim=1
            ),
            "updated_occ_nlvl": _robust_cat(
                [res["updated_occ_nlvl"] for res in video_res_list], dim=1
            ),
            "updated_exp_nlvl": _robust_cat(
                [res["updated_exp_nlvl"] for res in video_res_list], dim=1
            ),
            "is_masked_list": [
                res.get("is_masked_list", [False, False, False]) for res in video_res_list
            ],
            "updated_pos_nlvl_flow": _robust_cat(
                [res["updated_pos_nlvl_flow"] for res in video_res_list], dim=2
            ),
            "updated_occ_nlvl_flow": _robust_cat(
                [res["updated_occ_nlvl_flow"] for res in video_res_list], dim=2
            ),
            "updated_exp_nlvl_flow": _robust_cat(
                [res["updated_exp_nlvl_flow"] for res in video_res_list], dim=2
            ),
        }
        video_res |= (
            {
                "b_ids": torch.cat([res["b_ids"] for res in video_res_list], dim=1),
                "i_ids": torch.cat([res["i_ids"] for res in video_res_list], dim=1),
                "pred_cls_queries": torch.cat(
                    [res["pred_cls_queries"] for res in video_res_list], dim=1
                ),  # B F N C
                "pred_certainty_queries": torch.cat(
                    [res["pred_certainty_queries"] for res in video_res_list], dim=1
                ),  # B F N 1
            }
            if "b_ids" in video_res_list[0].keys()
            else {}
        )
        video_res |= {"gt_cls_map_i_16x_j_8x": None}

        from einops import rearrange

        # B F N to BN F
        pred_cls_queries = video_res.get("pred_cls_queries")
        n_queries = int(pred_cls_queries.shape[2]) if pred_cls_queries is not None else None
        if "gt_cls_ids_S" in data and "gt_cls_ids_vis_S" in data:
            gt_cls_ids_src = data["gt_cls_ids_S"][:, 1:]
            gt_cls_ids_vis_src = data["gt_cls_ids_vis_S"][:, 1:]
            if n_queries is not None and int(gt_cls_ids_src.shape[-1]) != n_queries:
                gt_cls_ids_src = gt_cls_ids_src[:, :, :n_queries]
                gt_cls_ids_vis_src = gt_cls_ids_vis_src[:, :, :n_queries]

            gt_cls_ids = rearrange(gt_cls_ids_src, "B F N -> (B N) F")
            gt_cls_ids_vis = rearrange(gt_cls_ids_vis_src, "B F N -> (B N) F")
            video_res |= {
                "gt_cls_ids": gt_cls_ids,  #
                "gt_cls_ids_vis": gt_cls_ids_vis,
            }
        else:
            video_res.pop("pred_cls_queries", None)
            video_res.pop("pred_certainty_queries", None)
            video_res.pop("b_ids", None)
            video_res.pop("i_ids", None)

        if "flow_gt" in data.keys():
            video_res.update(
                {"flow_gt": data["flow_gt"], "flow_valid_mask": data["flow_valid_mask"]}
            )
            video_res.update({"queries": data["queries"]})  # B, N, 2

        # Calculate loss
        with self.profiler.profile("3. Compute losses"):
            loss_dict = self.loss.causal_video_forward(data, video_res)

        with self.profiler.profile("4. Summarization tracking results"):
            B = data["images"].shape[0]

            if "loss_f" not in data["loss_scalars"]:
                data["loss_scalars"]["loss_f"] = torch.tensor(0)

            video_logs.update(
                {
                    "avg_loss_scalar": data["loss_scalars"]["loss"],
                    "avg_c_loss_scalar": 0,
                    "avg_f_loss_scalar": data["loss_scalars"]["loss_f"],
                    "video_trajs": video_res["mkpts1_f"],
                    "b_ids": video_res["b_ids"] if "b_ids" in video_res.keys() else None,
                    "fine_certainty_logits": video_res["fine_certainty_logits"],
                    "fine_occlusion_logits": video_res["fine_occlusion_logits"],
                    "video_occs": ~video_res["pred_visibles"],
                    "updated_pos_nlvl_flow": video_res["updated_pos_nlvl_flow"],
                }
            )
        return video_res, loss_dict

    def _slice_tracking_window(
        self, data: Dict[str, Any], start: int, end: int
    ) -> Dict[str, Any]:
        """Slice time-dependent tracking tensors to a window [start:end]."""
        time_keys = {
            "images",
            "trajs",
            "valids",
            "visibles",
            "occs",
            "gt_cls_ids_S",
            "gt_cls_ids_vis_S",
            "flow_gt",
            "flow_valid_mask",
        }
        chunk: Dict[str, Any] = dict(data)
        for key in time_keys:
            value = data.get(key)
            if isinstance(value, torch.Tensor) and value.dim() >= 2:
                chunk[key] = value[:, start:end]
        return chunk

    def _joint_video_forward_sliding_train(self, data, video_logs):
        """Sliding-window joint forward during training with per-window losses."""
        images = data["images"]
        b, total_frames = int(images.shape[0]), int(images.shape[1])
        window = int(getattr(self.matcher, "joint_video_forward_frames", 12))
        overlap_cfg = getattr(self.matcher, "joint_video_forward_overlap", 0.5)
        if isinstance(overlap_cfg, float):
            overlap = int(round(window * overlap_cfg))
        else:
            overlap = int(overlap_cfg)
        overlap = max(0, min(overlap, max(0, window - 1)))
        stride = max(1, window - overlap)

        use_prev_queries = bool(
            getattr(self.config.retracker_config, "joint_video_forward_train_use_prev_queries", False)
        )

        return_dense_flow = bool(
            "flow_gt" in data
            and bool(getattr(self.loss, "loss_config", {}).get("compute_flow_loss", False))
        )

        sum_mkpts = None
        sum_scores = None
        sum_counts = None
        sum_fine_occ = None
        sum_fine_cert = None
        sum_pos_nlvl = None
        sum_occ_nlvl = None
        sum_exp_nlvl = None
        sum_pos_flow = None
        sum_occ_flow = None
        sum_exp_flow = None

        loss_weight_sum = 0.0
        loss_sum = None
        loss_scalars_sum: Dict[str, torch.Tensor] = {}
        last_metrics = None

        queries_state = None
        start = 0
        last_video_res = None

        while start < total_frames:
            end = min(start + window, total_frames)
            chunk_len = int(end - start)
            if chunk_len < 2:
                break

            chunk_data = self._slice_tracking_window(data, start, end)
            if use_prev_queries and queries_state is not None:
                chunk_data["queries"] = queries_state
            elif "trajs" in chunk_data:
                chunk_data["queries"] = chunk_data["trajs"][:, 0]

            self._ensure_gt_cls_ids(chunk_data)

            # Reset memory per window to avoid cross-window leakage.
            self.matcher.mem_manager.reset_all_memory()
            video_res = self.matcher.joint_forward_sequence(
                chunk_data, mode="train", return_dense_flow=return_dense_flow
            )
            last_video_res = video_res

            video_res |= {"gt_cls_map_i_16x_j_8x": None}

            from einops import rearrange

            pred_cls_queries = video_res.get("pred_cls_queries")
            n_queries = int(pred_cls_queries.shape[2]) if pred_cls_queries is not None else None
            if "gt_cls_ids_S" in chunk_data and "gt_cls_ids_vis_S" in chunk_data:
                gt_cls_ids_src = chunk_data["gt_cls_ids_S"][:, 1:]
                gt_cls_ids_vis_src = chunk_data["gt_cls_ids_vis_S"][:, 1:]
                if n_queries is not None and int(gt_cls_ids_src.shape[-1]) != n_queries:
                    gt_cls_ids_src = gt_cls_ids_src[:, :, :n_queries]
                    gt_cls_ids_vis_src = gt_cls_ids_vis_src[:, :, :n_queries]

                gt_cls_ids = rearrange(gt_cls_ids_src, "B F N -> (B N) F")
                gt_cls_ids_vis = rearrange(gt_cls_ids_vis_src, "B F N -> (B N) F")
                video_res |= {"gt_cls_ids": gt_cls_ids, "gt_cls_ids_vis": gt_cls_ids_vis}
            else:
                video_res.pop("pred_cls_queries", None)
                video_res.pop("pred_certainty_queries", None)
                video_res.pop("b_ids", None)
                video_res.pop("i_ids", None)

            loss_dict = self.loss.causal_video_forward(chunk_data, video_res)
            loss_val = loss_dict["loss"]

            pred_len = int(video_res["mkpts1_f"].shape[1])
            weight = float(pred_len)
            loss_weight_sum += weight
            if loss_sum is None:
                loss_sum = loss_val * weight
            else:
                loss_sum = loss_sum + loss_val * weight
            for key, value in chunk_data.get("loss_scalars", {}).items():
                if isinstance(value, torch.Tensor):
                    loss_scalars_sum[key] = loss_scalars_sum.get(key, 0.0) + value.detach() * weight
            if "metrics" in chunk_data:
                last_metrics = chunk_data["metrics"]

            # Aggregate predictions for logging (frames 1..T-1).
            mkpts = video_res["mkpts1_f"]
            scores = video_res.get("visibility_scores")
            if scores is None:
                scores = video_res.get("pred_visibles", torch.ones_like(mkpts[..., :1])).to(
                    torch.float32
                )

            bn = int(mkpts.shape[0])
            if sum_mkpts is None:
                total_pred_frames = max(1, total_frames - 1)
                sum_mkpts = torch.zeros(
                    (bn, total_pred_frames, 2), device=mkpts.device, dtype=mkpts.dtype
                )
                sum_scores = torch.zeros(
                    (bn, total_pred_frames, 1), device=scores.device, dtype=torch.float32
                )
                sum_counts = torch.zeros(
                    (bn, total_pred_frames, 1), device=scores.device, dtype=torch.float32
                )

                if return_dense_flow and "updated_pos_nlvl" in video_res:
                    nlvl = int(video_res["updated_pos_nlvl"].shape[2])
                    sum_fine_occ = torch.zeros(
                        (bn, total_pred_frames, 1),
                        device=video_res["fine_occlusion_logits"].device,
                        dtype=video_res["fine_occlusion_logits"].dtype,
                    )
                    sum_fine_cert = torch.zeros(
                        (bn, total_pred_frames, 1),
                        device=video_res["fine_certainty_logits"].device,
                        dtype=video_res["fine_certainty_logits"].dtype,
                    )
                    sum_pos_nlvl = torch.zeros(
                        (bn, total_pred_frames, nlvl, 2),
                        device=video_res["updated_pos_nlvl"].device,
                        dtype=video_res["updated_pos_nlvl"].dtype,
                    )
                    sum_occ_nlvl = torch.zeros(
                        (bn, total_pred_frames, nlvl, 1),
                        device=video_res["updated_occ_nlvl"].device,
                        dtype=video_res["updated_occ_nlvl"].dtype,
                    )
                    sum_exp_nlvl = torch.zeros(
                        (bn, total_pred_frames, nlvl, 1),
                        device=video_res["updated_exp_nlvl"].device,
                        dtype=video_res["updated_exp_nlvl"].dtype,
                    )

                    if video_res.get("updated_pos_nlvl_flow") is not None:
                        ww = int(video_res["updated_pos_nlvl_flow"].shape[3])
                        sum_pos_flow = torch.zeros(
                            (bn, nlvl, total_pred_frames, ww, 2),
                            device=video_res["updated_pos_nlvl_flow"].device,
                            dtype=video_res["updated_pos_nlvl_flow"].dtype,
                        )
                        sum_occ_flow = torch.zeros(
                            (bn, nlvl, total_pred_frames, ww, 1),
                            device=video_res["updated_occ_nlvl_flow"].device,
                            dtype=video_res["updated_occ_nlvl_flow"].dtype,
                        )
                        sum_exp_flow = torch.zeros(
                            (bn, nlvl, total_pred_frames, ww, 1),
                            device=video_res["updated_exp_nlvl_flow"].device,
                            dtype=video_res["updated_exp_nlvl_flow"].dtype,
                        )

            global_slice = slice(start, start + pred_len)
            sum_mkpts[:, global_slice, :] += mkpts
            sum_scores[:, global_slice, :] += scores
            sum_counts[:, global_slice, :] += 1.0

            if return_dense_flow and sum_fine_occ is not None:
                sum_fine_occ[:, global_slice, :] += video_res["fine_occlusion_logits"]
                sum_fine_cert[:, global_slice, :] += video_res["fine_certainty_logits"]
                sum_pos_nlvl[:, global_slice, :, :] += video_res["updated_pos_nlvl"]
                sum_occ_nlvl[:, global_slice, :, :] += video_res["updated_occ_nlvl"]
                sum_exp_nlvl[:, global_slice, :, :] += video_res["updated_exp_nlvl"]

                if sum_pos_flow is not None and video_res.get("updated_pos_nlvl_flow") is not None:
                    sum_pos_flow[:, :, global_slice, :, :] += video_res["updated_pos_nlvl_flow"]
                    sum_occ_flow[:, :, global_slice, :, :] += video_res["updated_occ_nlvl_flow"]
                    sum_exp_flow[:, :, global_slice, :, :] += video_res["updated_exp_nlvl_flow"]

            if end >= total_frames:
                break

            next_start = min(start + stride, total_frames - 1)
            if use_prev_queries:
                local_idx = max(0, min(pred_len - 1, next_start - start - 1))
                n = int(mkpts.shape[0] // b)
                queries_state = mkpts[:, local_idx, :].reshape(b, n, 2).detach()
            start = next_start

        if loss_weight_sum == 0.0:
            loss_weight_sum = 1.0

        avg_loss_scalars = {
            k: v / loss_weight_sum for k, v in loss_scalars_sum.items() if isinstance(v, torch.Tensor)
        }
        if loss_sum is None:
            loss_sum = last_video_res["mkpts1_f"].sum() * 0.0 if last_video_res is not None else None
        avg_loss = loss_sum / loss_weight_sum if loss_sum is not None else None
        if avg_loss is None:
            avg_loss = torch.tensor(0.0, device=images.device)
        avg_loss_scalars["loss"] = avg_loss.detach()

        data.update({"loss": avg_loss, "loss_scalars": avg_loss_scalars})
        if last_metrics is not None:
            data["metrics"] = last_metrics

        if sum_mkpts is not None:
            denom = sum_counts.clamp_min(1.0)
            out_mkpts = sum_mkpts / denom
            out_scores = sum_scores / denom
            visibility_threshold = float(self.matcher._get_visibility_threshold())
            out_vis = out_scores > visibility_threshold

            video_res_full: Dict[str, Any] = {
                "mkpts1_f": out_mkpts,
                "pred_visibles": out_vis,
                "visibility_scores": out_scores,
            }

            if return_dense_flow and sum_fine_occ is not None:
                video_res_full.update(
                    {
                        "fine_occlusion_logits": sum_fine_occ / denom,
                        "fine_certainty_logits": sum_fine_cert / denom,
                        "updated_pos_nlvl": sum_pos_nlvl / denom.unsqueeze(2),
                        "updated_occ_nlvl": sum_occ_nlvl / denom.unsqueeze(2),
                        "updated_exp_nlvl": sum_exp_nlvl / denom.unsqueeze(2),
                    }
                )
                if sum_pos_flow is not None:
                    flow_denom = denom.unsqueeze(1).unsqueeze(-2)
                    video_res_full.update(
                        {
                            "updated_pos_nlvl_flow": sum_pos_flow / flow_denom,
                            "updated_occ_nlvl_flow": sum_occ_flow / flow_denom,
                            "updated_exp_nlvl_flow": sum_exp_flow / flow_denom,
                        }
                    )

            video_logs.update(
                {
                    "avg_loss_scalar": avg_loss_scalars.get("loss", avg_loss),
                    "avg_c_loss_scalar": avg_loss_scalars.get("loss_c", torch.tensor(0.0)),
                    "avg_f_loss_scalar": avg_loss_scalars.get("loss_f", torch.tensor(0.0)),
                    "video_trajs": video_res_full["mkpts1_f"],
                    "b_ids": video_res_full.get("b_ids"),
                    "fine_certainty_logits": video_res_full.get("fine_certainty_logits"),
                    "fine_occlusion_logits": video_res_full.get("fine_occlusion_logits"),
                    "video_occs": ~video_res_full["pred_visibles"],
                    "updated_pos_nlvl_flow": video_res_full.get("updated_pos_nlvl_flow"),
                }
            )

            return video_res_full, {"loss": avg_loss}

        return last_video_res, {"loss": avg_loss}

    def _ensure_batched_tracking(self, data: Dict[str, Any]) -> None:
        """Ensure tracking tensors include a batch dimension.

        Some datasets can yield unbatched tensors (T, ...) even when batch_size=1.
        This normalizes them to (B, T, ...) so downstream losses are consistent.
        """
        images = data.get("images")
        if not isinstance(images, torch.Tensor):
            return

        needs_batch = images.dim() == 4
        if needs_batch:
            data["images"] = images.unsqueeze(0)

        b = None
        if isinstance(data.get("images"), torch.Tensor) and data["images"].dim() == 5:
            b = int(data["images"].shape[0])

        def _maybe_unsqueeze_missing_batch(key: str, expected_dim: int) -> None:
            value = data.get(key)
            if not isinstance(value, torch.Tensor):
                return
            # Only add a batch dimension when it's missing.
            if value.dim() == expected_dim - 1:
                data[key] = value.unsqueeze(0)

        if needs_batch:
            _maybe_unsqueeze_missing_batch("trajs", 3)
            _maybe_unsqueeze_missing_batch("visibles", 2)
            _maybe_unsqueeze_missing_batch("valids", 2)
            _maybe_unsqueeze_missing_batch("occs", 2)
        else:
            _maybe_unsqueeze_missing_batch("trajs", 4)
            _maybe_unsqueeze_missing_batch("visibles", 3)
            _maybe_unsqueeze_missing_batch("valids", 3)
            _maybe_unsqueeze_missing_batch("occs", 3)

    def _ensure_gt_cls_ids(self, data: Dict[str, Any]) -> None:
        """Ensure tracking batches contain coarse class supervision.

        Some tracking datasets do not materialize `gt_cls_ids_S` / `gt_cls_ids_vis_S`.
        The causal video loss expects these to exist, so we synthesize them from
        trajectories when missing.
        """
        if "gt_cls_ids_S" in data and "gt_cls_ids_vis_S" in data:
            return
        if not all(key in data for key in ("images", "trajs", "valids")):
            return

        images = data["images"]
        trajs = data["trajs"]
        valids = data["valids"]
        if not (
            isinstance(images, torch.Tensor)
            and isinstance(trajs, torch.Tensor)
            and isinstance(valids, torch.Tensor)
        ):
            return

        if images.dim() == 5 and trajs.dim() == 4 and valids.dim() == 3:
            h, w = int(images.shape[-2]), int(images.shape[-1])
            gt_scale = 8
            try:
                gt_scale = int(self.config.retracker_config.conf_matrix_gt_scale)
            except Exception:
                try:
                    gt_scale = int(getattr(self.matcher, "config", {}).get("conf_matrix_gt_scale", 8))
                except Exception:
                    gt_scale = 8

            h8 = max(1, int(h // gt_scale))
            w8 = max(1, int(w // gt_scale))
            last_cls = int(h8 * w8)
            div = float(gt_scale)
            half = div / 2.0

            trajs_xy = trajs if trajs.dtype == torch.float32 else trajs.float()
            x_c = torch.div(trajs_xy[..., 0] + half, div, rounding_mode="trunc").to(
                torch.long
            )
            y_c = torch.div(trajs_xy[..., 1] + half, div, rounding_mode="trunc").to(
                torch.long
            )
            x_c.clamp_(0, w8 - 1)
            y_c.clamp_(0, h8 - 1)

            gt_cls_ids_S = (y_c * w8 + x_c).to(torch.long)
            valids_bool = valids if valids.dtype == torch.bool else valids > 0
            if valids_bool.dim() == 2 and gt_cls_ids_S.dim() == 3:
                valids_bool = valids_bool.unsqueeze(-1)
            if (
                valids_bool.dim() == 3
                and gt_cls_ids_S.dim() == 3
                and valids_bool.shape != gt_cls_ids_S.shape
                and valids_bool.shape[1] == gt_cls_ids_S.shape[2]
                and valids_bool.shape[2] == gt_cls_ids_S.shape[1]
            ):
                valids_bool = valids_bool.transpose(1, 2)
            gt_cls_ids_S = gt_cls_ids_S.clone()
            gt_cls_ids_S[~valids_bool] = last_cls

            data["gt_cls_ids_S"] = gt_cls_ids_S
            data["gt_cls_ids_vis_S"] = valids_bool

        elif images.dim() == 4 and trajs.dim() == 3 and valids.dim() == 2:
            # Handle unbatched samples (safety fallback).
            h, w = int(images.shape[-2]), int(images.shape[-1])
            gt_scale = 8
            try:
                gt_scale = int(self.config.retracker_config.conf_matrix_gt_scale)
            except Exception:
                gt_scale = 8

            h8 = max(1, int(h // gt_scale))
            w8 = max(1, int(w // gt_scale))
            last_cls = int(h8 * w8)
            div = float(gt_scale)
            half = div / 2.0

            trajs_xy = trajs if trajs.dtype == torch.float32 else trajs.float()
            x_c = torch.div(trajs_xy[..., 0] + half, div, rounding_mode="trunc").to(
                torch.long
            )
            y_c = torch.div(trajs_xy[..., 1] + half, div, rounding_mode="trunc").to(
                torch.long
            )
            x_c.clamp_(0, w8 - 1)
            y_c.clamp_(0, h8 - 1)

            gt_cls_ids_S = (y_c * w8 + x_c).to(torch.long)
            valids_bool = valids if valids.dtype == torch.bool else valids > 0
            if (
                valids_bool.dim() == 2
                and gt_cls_ids_S.dim() == 2
                and valids_bool.shape != gt_cls_ids_S.shape
                and valids_bool.shape[0] == gt_cls_ids_S.shape[1]
                and valids_bool.shape[1] == gt_cls_ids_S.shape[0]
            ):
                valids_bool = valids_bool.transpose(0, 1)
            gt_cls_ids_S = gt_cls_ids_S.clone()
            gt_cls_ids_S[~valids_bool] = last_cls

            data["gt_cls_ids_S"] = gt_cls_ids_S
            data["gt_cls_ids_vis_S"] = valids_bool

    def _prepare_data_for_viz_and_eval(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Prepares and gathers all necessary data for visualization and evaluation.
        This function is pure and has no side effects.
        """
        B = batch["images"].shape[0]

        from einops import rearrange

        pred_trajs = rearrange(batch["pred_trajs"].detach(), "(B N) F C -> B F N C", B=B)
        pred_occs = rearrange(batch["pred_occs"].detach(), "(B N) F C -> B F N C", B=B)[
            ..., 0
        ]  # C=1

        # Pad the query coords to pred_trajs to keep the same length
        pred_trajs = torch.cat([batch["trajs"][:, 0:1], pred_trajs], dim=1)
        pred_occs = torch.cat([~batch["valids"][:, 0:1], pred_occs], dim=1)

        return {
            "trajs": batch["trajs"],
            "pred_trajs": pred_trajs,
            "identifiers": batch["scene_name"],
            "images": batch["images"],
            "pred_occs": pred_occs,
            "valids": batch["valids"],
            # for matching plotting
            "is_matching_plotting": "T_0to1" in batch.keys(),
            "T_0to1": batch["T_0to1"] if "T_0to1" in batch.keys() else None,
            "K0": batch["K0"] if "K0" in batch.keys() else None,
            "K1": batch["K1"] if "K1" in batch.keys() else None,
            "scale0": batch["scale0"] if "scale0" in batch.keys() else None,
            "scale1": batch["scale1"] if "scale1" in batch.keys() else None,
            "dataset_name": batch["dataset_name"] if "dataset_name" in batch.keys() else None,
            "pair_names": batch["pair_names"] if "pair_names" in batch.keys() else None,
            "image0": batch["images"][:, 0],
            "image1": batch["images"][:, -1],
            "queries": batch["trajs"][:, 0],
            "b_ids": self.video_logs["b_ids"] if "b_ids" in self.video_logs.keys() else None,
            "fine_certainty_logits": self.video_logs["fine_certainty_logits"],
            "fine_occlusion_logits": self.video_logs["fine_occlusion_logits"],
            "updated_pos_nlvl_flow": self.video_logs["updated_pos_nlvl_flow"],
        }

    ############################################
    ############## debug logging ###############
    ############################################
    def debug_mode_init(self):
        # Debug configuration - check both top-level and model-level
        self.debug_mode = getattr(self.config.retracker_config, "debug_mode", False)
        self.debug_batches = getattr(self.config.retracker_config, "debug_batches", 5)

        # If not found at top-level, check in model config
        if not hasattr(self.config.retracker_config, "debug_mode"):
            self.debug_mode = getattr(self.config.retracker_config, "debug_mode", False)
        if not hasattr(self.config.retracker_config, "debug_batches"):
            self.debug_batches = getattr(self.config.retracker_config, "debug_batches", 5)

    def _log_debug_info(self, batch, batch_idx, mode="train"):
        """Comprehensive debug logging for distributed training verification"""
        rank = self.trainer.global_rank
        world_size = self.trainer.world_size
        step = self.global_step

        # Basic rank and batch info
        CONSOLE.print(
            f"[dim][Rank {rank}/{world_size}] {mode.upper()} Batch {batch_idx} (Step {step})[/dim]"
        )

        # Log basic info to tensorboard
        self.log(f"debug/{mode}/rank", rank, on_step=True)
        self.log(f"debug/{mode}/batch_idx", batch_idx, on_step=True)
        self.log(f"debug/{mode}/global_step", step, on_step=True)

        # Image data analysis
        if "images" in batch:
            images = batch["images"]
            img_shape = images.shape
            img_mean = images.mean().item()
            img_std = images.std().item()
            img_min = images.min().item()
            img_max = images.max().item()

            # Use first image's statistics as unique identifier
            first_img_mean = images[0, 0].mean().item()
            first_img_std = images[0, 0].std().item()

            CONSOLE.print(
                f"[dim][Rank {rank}] Images - Shape: {img_shape}, Mean: {img_mean:.6f}, Std: {img_std:.6f}[/dim]"
            )
            CONSOLE.print(
                f"[dim][Rank {rank}] First Image - Mean: {first_img_mean:.6f}, Std: {first_img_std:.6f}[/dim]"
            )

            # Log to tensorboard
            self.log(f"debug/{mode}/images/mean", img_mean, on_step=True)
            self.log(f"debug/{mode}/images/std", img_std, on_step=True)
            self.log(f"debug/{mode}/images/min", img_min, on_step=True)
            self.log(f"debug/{mode}/images/max", img_max, on_step=True)
            self.log(f"debug/{mode}/images/first_img_mean", first_img_mean, on_step=True)
            self.log(f"debug/{mode}/images/first_img_std", first_img_std, on_step=True)

            # Log image dimensions
            self.log(f"debug/{mode}/images/batch_size", img_shape[0], on_step=True)
            self.log(f"debug/{mode}/images/num_frames", img_shape[1], on_step=True)
            self.log(f"debug/{mode}/images/height", img_shape[2], on_step=True)
            self.log(f"debug/{mode}/images/width", img_shape[3], on_step=True)

        # Scene/sequence information
        if "scene_name" in batch:
            scene_name = (
                batch["scene_name"][0]
                if isinstance(batch["scene_name"], list)
                else batch["scene_name"]
            )
            CONSOLE.print(f"[dim][Rank {rank}] Scene: {scene_name}[/dim]")
            # Create a simple hash of scene name for tensorboard
            scene_hash = hash(scene_name) % 10000  # Keep it reasonable for tensorboard
            self.log(f"debug/{mode}/scene_hash", scene_hash, on_step=True)

        # Trajectory data analysis
        if "trajs" in batch:
            trajs = batch["trajs"]
            traj_shape = trajs.shape
            traj_mean = trajs.mean().item()
            traj_std = trajs.std().item()

            CONSOLE.print(
                f"[dim][Rank {rank}] Trajectories - Shape: {traj_shape}, Mean: {traj_mean:.6f}, Std: {traj_std:.6f}[/dim]"
            )

            self.log(f"debug/{mode}/trajs/mean", traj_mean, on_step=True)
            self.log(f"debug/{mode}/trajs/std", traj_std, on_step=True)
            self.log(f"debug/{mode}/trajs/num_points", traj_shape[2], on_step=True)

        # Validity mask analysis
        if "valids" in batch:
            valids = batch["valids"]
            valid_ratio = valids.float().mean().item()
            CONSOLE.print(f"[dim][Rank {rank}] Valid points ratio: {valid_ratio:.4f}[/dim]")

            self.log(f"debug/{mode}/valids/ratio", valid_ratio, on_step=True)

        # Loss information (if available)
        if "loss_scalars" in batch:
            loss_value = batch["loss_scalars"].get("loss", 0)
            if hasattr(loss_value, "item"):
                loss_value = loss_value.item()
            CONSOLE.print(f"[dim][Rank {rank}] Loss: {loss_value:.6f}[/dim]")

            self.log(f"debug/{mode}/loss", loss_value, on_step=True)

        # Dataset information
        if "dataset_name" in batch:
            dataset_name = (
                batch["dataset_name"][0]
                if isinstance(batch["dataset_name"], list)
                else batch["dataset_name"]
            )
            CONSOLE.print(f"[dim][Rank {rank}] Dataset: {dataset_name}[/dim]")
            dataset_hash = hash(dataset_name) % 1000
            self.log(f"debug/{mode}/dataset_hash", dataset_hash, on_step=True)

        # Create a unique data signature for this batch
        data_signature = self._create_data_signature(batch)
        CONSOLE.print(f"[dim][Rank {rank}] Data signature: {data_signature}[/dim]")

        # Convert data signature to a numeric hash for logging
        data_signature_hash = hash(data_signature) % 1000000  # Keep it reasonable for tensorboard
        self.log(f"debug/{mode}/data_signature_hash", data_signature_hash, on_step=True)

        # Log some sample images to tensorboard (only for first batch to avoid clutter)
        if batch_idx == 0 and "images" in batch and self.trainer.global_rank == 0:
            self._log_sample_images(batch, mode)

    def _create_data_signature(self, batch):
        """Create a unique signature for the batch data"""
        signature_parts = []

        if "images" in batch:
            # Use first image's statistics
            first_img = batch["images"][0, 0]
            signature_parts.append(f"img_mean_{first_img.mean().item():.6f}")
            signature_parts.append(f"img_std_{first_img.std().item():.6f}")

        if "scene_name" in batch:
            scene_name = (
                batch["scene_name"][0]
                if isinstance(batch["scene_name"], list)
                else batch["scene_name"]
            )
            signature_parts.append(f"scene_{scene_name}")

        if "trajs" in batch:
            traj_mean = batch["trajs"].mean().item()
            signature_parts.append(f"traj_mean_{traj_mean:.6f}")

        return "_".join(signature_parts)

    def _log_sample_images(self, batch, mode):
        """Log sample images to tensorboard for visual inspection"""
        if "images" not in batch:
            return

        images = batch["images"]
        # Log first frame of first batch
        first_frame = images[0, 0]  # [H, W, C] or [C, H, W]

        # Normalize to [0, 1] for tensorboard
        if first_frame.max() > 1.0:
            first_frame = first_frame / 255.0

        # Ensure the image is in [C, H, W] format for tensorboard
        if first_frame.dim() == 3:
            if first_frame.shape[0] == 3 or first_frame.shape[0] == 1:  # Already [C, H, W]
                pass  # No need to permute
            else:  # [H, W, C] format
                first_frame = first_frame.permute(2, 0, 1)  # [C, H, W]

        # TensorBoard expects [C, H, W] format, not [1, C, H, W]
        # Remove batch dimension if it exists
        if first_frame.dim() == 4 and first_frame.shape[0] == 1:
            first_frame = first_frame.squeeze(0)  # [C, H, W]

        if not self.loggers:
            return
        exp = getattr(self.loggers[0], "experiment", None)
        if exp is None or not hasattr(exp, "add_image"):
            return

        exp.add_image(
            f"debug/{mode}/sample_image_rank_{self.trainer.global_rank}",
            first_frame,
            global_step=self.global_step,
        )

    ############################################
    ############## log #########################
    ############################################
    def _log_visualization(
        self,
        prepared_data: Dict[str, Any],
        mode: str,
        task_group: Literal["matching", "tracking"] | None = None,
    ):
        """
        Generates and logs videos for visualization purposes.
        This function's only side effect is logging to the experiment tracker.
        """
        if not self.loggers:
            return
        exp = getattr(self.loggers[0], "experiment", None)
        if exp is None or not hasattr(exp, "add_video"):
            return

        # For matching dataset visualization
        if prepared_data["is_matching_plotting"]:
            self._log_matching_pairs(
                prepared_data, 0, self.config, mode=mode, has_gt_pos=True, plot_flow=False
            )
        else:
            # for tracking dataset:
            from retracker.training.utils.plotting import make_tracking_videos

            videos = make_tracking_videos(
                prepared_data, self.config, mode=self.config.viz_config.plot_mode
            )

            mode_ns = "val" if mode.lower().startswith("val") else mode.lower()
            group_ns = task_group or "tracking"
            for k, v in videos.items():
                for plot_idx, vid in enumerate(v):
                    exp.add_video(  # type: ignore[attr-defined]
                        f"vis/{mode_ns}/{group_ns}/{k}/pair-{plot_idx}",
                        torch.from_numpy(vid).permute(0, 3, 1, 2)[None],
                        fps=4,
                        global_step=self.global_step,
                    )

    ################################################
    ############## metrics #########################
    ################################################
    def _compute_metrics(self, batch, mode="Train"):
        # for matching dataset:
        identifiers = batch["identifiers"]
        if batch["is_matching_plotting"]:
            # for matching dataset:
            self.compute_metrics_for_matching_task(
                batch, 0, self.config, mode=mode, has_gt_pos=True
            )
            metrics = {"is_matching_plotting": batch["is_matching_plotting"]}

        else:
            # for tracking dataset:
            with self.profiler.profile("Copmute metrics"):
                from retracker.training.utils.metrics import compute_traj_errors_video

                compute_traj_errors_video(batch, self.config)

                metrics = {
                    # to filter duplicate pairs caused by DistributedSampler
                    "traj_errs": batch["traj_errs"],
                    "traj_errs_raw": batch["traj_errs_raw"],
                    "occ_errs": batch["occ_errs"],
                    "identifiers": identifiers,
                }
            metrics.update({"is_matching_plotting": batch["is_matching_plotting"]})
        ret_dict = {"metrics": metrics}
        return ret_dict, identifiers

    ###########################################################
    ################# matching metrics ########################
    ###########################################################
    def compute_metrics_for_matching_task(
        self, batch, batch_idx, config, mode="Train", has_gt_pos=False
    ):
        if mode.lower() == "train":
            plot_conf_thresh = -1
        else:
            plot_conf_thresh = 0.2

        if "mconf" not in batch.keys():  # tmp fix for matching task
            batch.update({"mconf": torch.sigmoid(batch["fine_certainty_logits"])})

        def _target_frame_idx(frame_dim: int, default: int = 1) -> int:
            if frame_dim <= 0:
                return 0
            if default < frame_dim:
                return default
            return frame_dim - 1

        # get valid mkpts0, mkpts1, mconf from batch
        B = batch["queries"].shape[0]  # batch size
        M = batch["queries"].shape[1]  # number of queries per sample
        mkpts0 = batch["queries"].reshape(-1, 2)  # [B, N, 2] -> [B*N, 2]
        pred_frame_idx = _target_frame_idx(batch["pred_trajs"].shape[1], default=1)
        mkpts1 = batch["pred_trajs"][:, pred_frame_idx].reshape(-1, 2)  # [B, F, N, 2] -> [B*N, 2]
        mconf = batch["mconf"].reshape(-1, 1)  # [B*N, 1]

        # Generate b_ids with correct shape [B*M] for multi-batch support
        # b_ids contains batch indices: [0,0,...,0, 1,1,...,1, ..., B-1,B-1,...,B-1]
        b_ids = torch.arange(B, device=batch["queries"].device)[:, None].expand(B, M).reshape(-1)

        # (Optional) remove invalid queries if has instruction(occlusion or invalid queries for example)
        mconf_mask = (batch["mconf"] > plot_conf_thresh).reshape(-1)
        if mode.lower() == "train":
            valid_frame_idx = _target_frame_idx(batch["valids"].shape[1], default=1)
            valid = batch["valids"][:, valid_frame_idx].reshape(-1).bool()
        else:
            valid = torch.ones_like(mconf_mask, dtype=torch.bool)

        #############
        # compute PCK if has gt position
        #  - keep skeptical matches as well
        #############
        if has_gt_pos:
            # plot M matches after refinement:
            gt_frame_idx = _target_frame_idx(batch["trajs"].shape[1], default=1)
            mkpts1_gt = batch["trajs"][:, gt_frame_idx, :M].reshape(-1, 2)
            mkpts1_err = torch.norm(mkpts1 - mkpts1_gt, dim=1)
            valid_frame_idx = _target_frame_idx(batch["valids"].shape[1], default=1)
            valid = batch["valids"][:, valid_frame_idx, :M].reshape(-1).bool()
            mkpts1_err = mkpts1_err[valid]  # keep skeptical queries
            batch.update({"mkpts1_err": mkpts1_err.detach()})

        ############
        # remove unreliable matches before compute pose metrics
        ############
        batch.update(
            {
                "mkpts0_f": mkpts0[valid & mconf_mask].detach(),
                "mkpts1_f": mkpts1[valid & mconf_mask].detach(),
                "mconf": mconf[valid & mconf_mask].detach(),
                "b_ids": b_ids[valid & mconf_mask],
                "m_bids": b_ids[valid & mconf_mask],
                "mkpts0_f_all": mkpts0[valid].detach(),
                "mkpts1_f_all": mkpts1[valid].detach(),
                "b_ids_all": b_ids[valid],
            }
        )

        ret_dict, _ = self._compute_matching_metrics(batch)
        batch.update({**ret_dict})
        return ret_dict, _

    def _compute_matching_metrics(self, batch):
        """Compute epipolar loss, pose error,"""
        from retracker.training.utils.metrics import (
            compute_pose_errors,
            compute_symmetrical_epipolar_errors,
        )

        compute_symmetrical_epipolar_errors(batch, self.config)  # compute epi_errs for each match
        compute_pose_errors(batch, self.config)  # compute R_errs, t_errs, pose_errs for each pair

        rel_pair_names = list(batch["pair_names"])
        bs = batch["image0"].size(0)

        # Compute num_matches and percent_inliers for all batches
        num_matches = []
        percent_inliers = []
        for b in range(bs):
            b_mask = batch["b_ids"] == b
            n_matches = batch["mconf"][b_mask].shape[0]
            num_matches.append(n_matches)
            if n_matches > 0:
                percent_inliers.append(batch["inliers"][b].sum() / n_matches)
            else:
                percent_inliers.append(1.0)

        metrics = {
            # to filter duplicate pairs caused by DistributedSampler
            "identifiers": ["#".join(rel_pair_names[b]) for b in range(bs)],
            "epi_errs": [
                batch["epi_errs"].detach().cpu().numpy() for b in range(bs)
            ],  # [batch['b_ids'] == b]
            "R_errs": batch["R_errs"],
            "t_errs": batch["t_errs"],
            "inliers": batch["inliers"],
            "num_matches": num_matches,
            "percent_inliers": percent_inliers,
        }
        ret_dict = {"metrics": metrics}
        return ret_dict, rel_pair_names

    def _log_matching_pairs(
        self, batch, batch_idx, config, mode="Train", has_gt_pos=False, plot_flow=False
    ):
        """log matches for matching task
        Input:
            batch: dict,
                'queries': torch.Tensor, [B, F=1, N, 2]
                'pred_trajs': torch.Tensor, [B, F=1, N, 2]
                'mconf': torch.Tensor, [B, F=1, N]
                'b_ids': torch.Tensor, [B, F=1, N]
        Output:
            updated batch: dict,
        """
        from retracker.training.utils.plotting import make_matching_figures

        if mode.lower() == "train":
            if has_gt_pos:
                figures = make_matching_figures(batch, config, mode="dist", plot_flow=plot_flow)
                for k, v in figures.items():
                    self.logger.experiment.add_figure(  # type: ignore
                        f"vis/train/matching/dist/{k}", v, self.global_step
                    )
        elif mode.lower() == "validation":
            figures = make_matching_figures(batch, config, mode="evaluation")
            for k, v in figures.items():
                self.logger.experiment.add_figure(  # type: ignore
                    f"vis/val/matching/pose/{k}", v, self.global_step
                )
