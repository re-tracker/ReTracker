from __future__ import annotations

"""Prettified LightningCLI entrypoint for ReTracker training.

Why this module exists:
- `retracker/training/cli.py` is a stable, low-level CLI that handles config
  merging and `${paths.*}` interpolation.
- For day-to-day experimentation we want friendlier, more compact console output
  plus quick "recommended settings" tips (especially for memory-heavy multi-frame
  training).

This wrapper keeps the exact semantics of `cli.py` but:
- prints a compact launch summary (configs, run dirs, devices, etc.),
- shows copy-pastable OOM mitigation suggestions at startup,
- formats the effective LightningCLI argv as a readable multi-line command.
"""

import argparse
import ast
import os
import shlex
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
from lightning.pytorch.cli import LightningCLI
from omegaconf import OmegaConf
from rich import box
from rich.panel import Panel
from rich.table import Table

from retracker.config_utils import merge_retracker_config_file
from retracker.training.lightning_module import PL_ReTracker
from retracker.utils.device import cuda_mem_info, format_cuda_mem_info
from retracker.utils.rich_utils import CONSOLE, configure_python_logging, enable_file_logging

enable_file_logging()
configure_python_logging()


def _disable_tensorboard_tensorflow_import() -> None:
    """Prevent TensorBoard from importing TensorFlow.

    Importing TensorFlow is slow and can eagerly initialize CUDA libraries.
    TensorBoard ships a lightweight TF stub that is sufficient for scalar logging,
    so we prefer that stub by default.
    """

    if bool(int(os.getenv("RETRACKER_TENSORBOARD_ALLOW_TF", "0") or 0)):
        return

    try:
        import types

        sys.modules.setdefault("tensorboard.compat.notf", types.ModuleType("tensorboard.compat.notf"))
    except Exception:
        return

_OMEGACONF_OVERRIDE_PREFIXES = ("--model.config", "--data.init_args")


def _looks_like_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _extract_omegaconf_overrides(argv: list[str]) -> tuple[list[str], list[str]]:
    """Extract CLI overrides better handled via OmegaConf."""

    overrides: list[str] = []
    filtered: list[str] = []

    i = 0
    while i < len(argv):
        arg = argv[i]
        if not arg.startswith("--") or not arg.startswith(_OMEGACONF_OVERRIDE_PREFIXES):
            filtered.append(arg)
            i += 1
            continue

        # Support both:
        #   --key=value
        #   --key value
        if "=" in arg:
            overrides.append(arg[2:])  # strip leading '--'
            i += 1
            continue

        if i + 1 >= len(argv):
            filtered.append(arg)
            i += 1
            continue

        val = argv[i + 1]
        if val.startswith("--") and not _looks_like_number(val):
            filtered.append(arg)
            i += 1
            continue

        overrides.append(f"{arg[2:]}={val}")
        i += 2

    return overrides, filtered


def get_project_root() -> Path:
    """Get the project root directory (where configs/ is located)."""
    current = Path(__file__).resolve()
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
        if (parent / "configs" / "paths.yaml").is_file():
            return parent
    return Path.cwd()


def load_paths_config() -> OmegaConf:
    """Load configs/paths.yaml + configs/paths_local.yaml (if present)."""
    project_root = get_project_root()
    configs_dir = project_root / "configs"

    paths_default = configs_dir / "paths.yaml"
    paths_local = configs_dir / "paths_local.yaml"

    paths_cfg = OmegaConf.create()
    if paths_default.exists():
        paths_cfg = OmegaConf.load(paths_default)
    if paths_local.exists():
        local_cfg = OmegaConf.load(paths_local)
        paths_cfg = OmegaConf.merge(paths_cfg, local_cfg)
    return paths_cfg


def resolve_paths_in_config(cfg: OmegaConf, paths_cfg: OmegaConf) -> OmegaConf:
    """Resolve `${paths.*}` interpolations and remove the `paths` key."""
    merged = OmegaConf.merge(paths_cfg, cfg)
    OmegaConf.resolve(merged)
    if "paths" in merged:
        del merged["paths"]
    return merged


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", 1)) > 1


def get_rank() -> int:
    return int(os.environ.get("RANK", 0))


def _argv_value(argv: list[str], key: str) -> str | None:
    """Return the value for an argparse-style key in argv.

    Supports both:
      --key value
      --key=value
    """
    for i, arg in enumerate(argv):
        if arg == key and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith(f"{key}="):
            return arg.split("=", 1)[1]
    return None


def _preflight_cuda_memory(argv: list[str]) -> None:
    accelerator = _argv_value(argv, "--trainer.accelerator")
    if accelerator is None:
        return
    accelerator = str(accelerator).lower()
    if accelerator not in {"cuda", "gpu"}:
        return

    infos = cuda_mem_info()
    if not infos:
        return

    min_free_gb = float(os.getenv("RETRACKER_MIN_CUDA_FREE_GB", "2.0"))
    devices_raw = _argv_value(argv, "--trainer.devices")

    selected = [d["index"] for d in infos]
    if devices_raw is not None:
        s = str(devices_raw).strip()
        if s.lower() == "auto":
            selected = [d["index"] for d in infos]
        elif s.startswith("[") and s.endswith("]"):
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, (list, tuple)):
                    selected = [int(x) for x in parsed]
            except Exception:
                selected = [d["index"] for d in infos]
        else:
            try:
                n = int(s)
                if n <= 0:
                    selected = [d["index"] for d in infos]
                else:
                    selected = list(range(min(n, len(infos))))
            except ValueError:
                selected = [d["index"] for d in infos]

    free_by_idx = {d["index"]: d["free_bytes"] / (1024**3) for d in infos}
    bad = [idx for idx in selected if free_by_idx.get(idx, 0.0) < min_free_gb]
    if not bad:
        return

    msg = (
        "ERROR: Insufficient free CUDA memory for the requested training run.\n"
        f"  trainer.accelerator={accelerator}\n"
        f"  trainer.devices={devices_raw!r}\n"
        f"  min_free_gb={min_free_gb:.2f}\n"
        "\n"
        "Visible CUDA memory:\n"
        f"{format_cuda_mem_info(infos)}\n"
        "\n"
        "Tip: free GPU memory, choose a different GPU (e.g. --trainer.devices='[1]'), "
        "or run on CPU (--trainer.accelerator=cpu)."
    )
    CONSOLE.print(msg, markup=False)
    raise SystemExit(2)


def _format_shell_command(argv: list[str]) -> str:
    args = list(argv[1:])
    tokens = ["python", "-m", "retracker.training.cli_pretty"] + args
    if len(tokens) <= 4:
        return " ".join(shlex.quote(t) for t in tokens)

    head = " ".join(shlex.quote(t) for t in tokens[:4])
    lines = [f"{head} \\"]

    i = 4
    while i < len(tokens):
        tok = tokens[i]
        if tok in {"--trainer", "--config", "-c"} and i + 1 < len(tokens):
            chunk = f"{shlex.quote(tok)} {shlex.quote(tokens[i + 1])}"
            i += 2
        else:
            chunk = shlex.quote(tok)
            i += 1
        lines.append(f"  {chunk} \\")

    lines[-1] = lines[-1].rstrip(" \\")
    return "\n".join(lines)


def _select(cfg: OmegaConf, key: str, default: Any = None) -> Any:
    value = OmegaConf.select(cfg, key, default=default)
    return value if value is not None else default


def _find_trainer_config_path(argv_after: list[str]) -> str | None:
    for i, arg in enumerate(argv_after):
        if arg != "--trainer":
            continue
        if i + 1 >= len(argv_after):
            continue
        cand = argv_after[i + 1]
        if cand.startswith("-"):
            continue
        if not cand.endswith((".yaml", ".yml")):
            continue
        if not os.path.exists(cand):
            continue
        return cand
    return None


def _maybe_load_trainer_cfg(argv_after: list[str]) -> OmegaConf | None:
    trainer_path = _find_trainer_config_path(argv_after)
    if not trainer_path:
        return None
    try:
        trainer_cfg = OmegaConf.load(trainer_path)
        paths_cfg = load_paths_config()
        return resolve_paths_in_config(trainer_cfg, paths_cfg)
    except Exception:
        # Best-effort: training should still run even if printing fails.
        return None


def _effective_trainer_value(
    argv_after: list[str],
    cfg: OmegaConf,
    trainer_cfg: OmegaConf | None,
    *,
    cli_key: str,
    cfg_key: str,
    trainer_key: str,
    default: Any = "?",
) -> Any:
    """Resolve a trainer value with precedence: CLI override > cfg.trainer > trainer yaml."""
    val = _argv_value(argv_after, cli_key)
    if val is not None:
        return val

    val = _select(cfg, cfg_key, None)
    if val is not None:
        return val

    if trainer_cfg is not None:
        val = _select(trainer_cfg, trainer_key, None)
        if val is not None:
            return val

    return default


def _print_launch_summary(
    *,
    mode: str,
    temp_config_path: str,
    defaults_config: str | None,
    exp_config: str | None,
    applied_overrides: int,
    cfg: OmegaConf,
    argv_after: list[str],
) -> None:
    table = Table(box=box.SIMPLE, show_header=False, pad_edge=False)
    table.add_column("Key", style="bold cyan", no_wrap=True)
    table.add_column("Value", style="white")

    run_name = _argv_value(argv_after, "--trainer.logger.init_args.name") or "<unknown>"
    run_dir = _argv_value(argv_after, "--trainer.default_root_dir") or "<unset>"
    accelerator = _argv_value(argv_after, "--trainer.accelerator") or str(_select(cfg, "trainer.accelerator", "?"))
    devices = _argv_value(argv_after, "--trainer.devices") or str(_select(cfg, "trainer.devices", "?"))
    precision = _argv_value(argv_after, "--trainer.precision") or str(_select(cfg, "trainer.precision", "?"))
    batch_size = str(_select(cfg, "data.init_args.unified_config.batch_size", "?"))
    tasks = _select(cfg, "data.init_args.unified_config.training_tasks", default=["tracking"])

    trainer_cfg_path = _find_trainer_config_path(argv_after)
    trainer_cfg = _maybe_load_trainer_cfg(argv_after)

    max_steps = _effective_trainer_value(
        argv_after,
        cfg,
        trainer_cfg,
        cli_key="--trainer.max_steps",
        cfg_key="trainer.max_steps",
        trainer_key="max_steps",
    )
    accumulate = _effective_trainer_value(
        argv_after,
        cfg,
        trainer_cfg,
        cli_key="--trainer.accumulate_grad_batches",
        cfg_key="trainer.accumulate_grad_batches",
        trainer_key="accumulate_grad_batches",
        default="1",
    )
    log_every = _effective_trainer_value(
        argv_after,
        cfg,
        trainer_cfg,
        cli_key="--trainer.log_every_n_steps",
        cfg_key="trainer.log_every_n_steps",
        trainer_key="log_every_n_steps",
    )
    sanity_val = _effective_trainer_value(
        argv_after,
        cfg,
        trainer_cfg,
        cli_key="--trainer.num_sanity_val_steps",
        cfg_key="trainer.num_sanity_val_steps",
        trainer_key="num_sanity_val_steps",
        default="0",
    )
    limit_val = _effective_trainer_value(
        argv_after,
        cfg,
        trainer_cfg,
        cli_key="--trainer.limit_val_batches",
        cfg_key="trainer.limit_val_batches",
        trainer_key="limit_val_batches",
        default="0",
    )

    num_workers = _select(cfg, "data.init_args.unified_config.num_workers", "?")
    pin_memory = _select(cfg, "data.init_args.unified_config.pin_memory", "?")
    try:
        default_persistent = int(num_workers) > 0
    except Exception:
        default_persistent = False
    persistent_workers = _select(
        cfg, "data.init_args.unified_config.persistent_workers", default=default_persistent
    )
    prefetch_factor = _select(cfg, "data.init_args.unified_config.prefetch_factor", default=2)

    model_task_type = _select(cfg, "model.config.retracker_config.model_task_type", "?")
    joint_enabled = bool(_select(cfg, "model.config.retracker_config.use_joint_video_forward", False))
    joint_frames = _select(cfg, "model.config.retracker_config.joint_video_forward_frames", "?")

    attn_cfg = _select(cfg, "model.config.retracker_config.joint_dino_global_attention", default=None)
    attn_enabled = False
    attn_layers: Any = "?"
    attn_heads: Any = "?"
    if attn_cfg is not None:
        try:
            attn_enabled = bool(attn_cfg.get("enabled", False))
            attn_layers = attn_cfg.get("layer_num", "?")
            attn_heads = attn_cfg.get("nhead", "?")
        except Exception:
            attn_enabled = False

    table.add_row("Mode", mode)
    table.add_row("Run", run_name)
    table.add_row("Run Dir", run_dir)
    if defaults_config:
        table.add_row("Defaults", defaults_config)
    if exp_config:
        table.add_row("Exp", exp_config)
    if trainer_cfg_path:
        table.add_row("TrainerCfg", trainer_cfg_path)
    table.add_row("Merged Config", temp_config_path)
    if applied_overrides:
        table.add_row("Overrides", str(applied_overrides))
    table.add_row("Accel", f"{accelerator}  devices={devices}  precision={precision}")
    table.add_row("Batch", f"batch_size={batch_size}  tasks={tasks}")
    table.add_row(
        "Trainer",
        f"max_steps={max_steps}  accumulate={accumulate}  log_every={log_every}  "
        f"sanity_val={sanity_val}  limit_val={limit_val}",
    )
    table.add_row(
        "Loader",
        f"workers={num_workers}  pin={pin_memory}  persistent={persistent_workers}  "
        f"prefetch={prefetch_factor}",
    )
    table.add_row(
        "Model",
        f"task={model_task_type}  joint={joint_enabled}({joint_frames})  "
        f"joint_attn={attn_enabled}(L{attn_layers},H{attn_heads})",
    )

    # Multi-view quick peek.
    if bool(_select(cfg, "data.init_args.matching_config.DATASET.MEGADEPTH_MULTIVIEW", False)):
        mv_t = _select(cfg, "data.init_args.matching_config.DATASET.MEGADEPTH_MULTIVIEW_NUM_FRAMES", "?")
        mv_n = _select(cfg, "data.init_args.matching_config.DATASET.MEGADEPTH_MULTIVIEW_NUM_POINTS", "?")
        mv_gt = _select(cfg, "data.init_args.matching_config.DATASET.MEGADEPTH_MULTIVIEW_GT_SCALE", default=8)
        joint_t = _select(cfg, "model.config.retracker_config.joint_video_forward_frames", "?")
        table.add_row(
            "Multi-view",
            f"T={mv_t}  points={mv_n}  gt_scale={mv_gt}  joint_T={joint_t}",
        )

    mg_resize = _select(cfg, "data.init_args.matching_config.DATASET.MGDPT_IMG_RESIZE", default=None)
    if mg_resize is not None:
        mg_pad = _select(cfg, "data.init_args.matching_config.DATASET.MGDPT_IMG_PAD", "?")
        mg_df = _select(cfg, "data.init_args.matching_config.DATASET.MGDPT_DF", "?")
        mg_fp16 = _select(cfg, "data.init_args.matching_config.DATASET.FP16", "?")
        mg_gray = _select(cfg, "data.init_args.matching_config.DATASET.READ_GRAY", "?")
        table.add_row(
            "MegaDepth",
            f"resize={mg_resize}  pad={mg_pad}  df={mg_df}  fp16={mg_fp16}  gray={mg_gray}",
        )

    cmd = _format_shell_command(argv_after)
    body = Table.grid(padding=(0, 1))
    body.add_row(table)
    body.add_row("")
    body.add_row("[bold]Effective command[/bold]")
    body.add_row(f"[dim]{cmd}[/dim]")

    CONSOLE.print(Panel(body, title="ReTracker Training", box=box.ROUNDED, expand=False))

    infos = cuda_mem_info()
    if infos and str(accelerator).lower() in {"gpu", "cuda"}:
        CONSOLE.print(Panel(format_cuda_mem_info(infos), title="CUDA Memory", box=box.SIMPLE, expand=False))


def _print_recommended_settings(cfg: OmegaConf) -> None:
    lines: list[str] = []
    lines.append("GPU : `--trainer.devices='[1]'`( `CUDA_VISIBLE_DEVICES=1`)")
    lines.append(
        "OOM :`RETRACKER_DINOV3_FORWARD_CHUNK_SIZE=4` + "
        "`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`"
    )
    chunk_env = os.getenv("RETRACKER_DINOV3_FORWARD_CHUNK_SIZE", "<unset>")
    alloc_env = os.getenv("PYTORCH_CUDA_ALLOC_CONF", "<unset>")
    lines.append(f"Env: RETRACKER_DINOV3_FORWARD_CHUNK_SIZE={chunk_env}  PYTORCH_CUDA_ALLOC_CONF={alloc_env}")

    if bool(_select(cfg, "data.init_args.matching_config.DATASET.MEGADEPTH_MULTIVIEW", False)):
        mv_t = int(_select(cfg, "data.init_args.matching_config.DATASET.MEGADEPTH_MULTIVIEW_NUM_FRAMES", 0) or 0)
        mv_points = int(_select(cfg, "data.init_args.matching_config.DATASET.MEGADEPTH_MULTIVIEW_NUM_POINTS", 0) or 0)

        if mv_t >= 12:
            lines.append("24G : 8 (T=8) 12 ,points  96  64.")
            lines.append(
                " overrides:"
                "`--data.init_args.matching_config.DATASET.MEGADEPTH_MULTIVIEW_NUM_FRAMES=8 "
                "--model.config.retracker_config.joint_video_forward_frames=8 "
                "--model.config.retracker_config.joint_dino_global_attention.max_frames=8`"
            )
        else:
            lines.append(f" multi-view: T={mv_t}, points={mv_points}( debug / )")

        if int(_select(cfg, "trainer.num_sanity_val_steps", 1) or 0) > 0:
            lines.append(" val  OOM: `--trainer.num_sanity_val_steps=0 --trainer.limit_val_batches=0`")

    CONSOLE.print(Panel("\n".join(lines), title=" / Tips", box=box.SIMPLE, expand=False))


def _merge_configs_and_update_argv() -> tuple[str, dict[str, Any]]:
    """Merge defaults+exp configs, write temp YAML, and rebuild sys.argv for LightningCLI."""
    original_argv = list(sys.argv)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--defaults_config", type=str, required=True)
    parser.add_argument("--exp_config", type=str, default=None)
    args, remaining_argv = parser.parse_known_args()

    omegaconf_overrides, remaining_argv = _extract_omegaconf_overrides(remaining_argv)

    distributed = is_distributed()
    rank = get_rank()

    defaults_config = args.defaults_config
    exp_config = args.exp_config

    # Determine merged config output location.
    if distributed:
        default_root_dir = _argv_value(remaining_argv, "--trainer.default_root_dir")
        save_dir = _argv_value(remaining_argv, "--trainer.logger.init_args.save_dir")
        shared_root = default_root_dir or save_dir or "./outputs"
        shared_config_dir = Path(shared_root) / ".tmp_configs"
        shared_config_dir.mkdir(parents=True, exist_ok=True)

        config_basename = Path(exp_config or defaults_config).stem
        run_name = _argv_value(remaining_argv, "--trainer.logger.init_args.name")
        if run_name:
            safe_run_name = str(run_name).replace(os.sep, "_")
            temp_config_path = str(shared_config_dir / f"merged_{config_basename}_{safe_run_name}.yaml")
        else:
            temp_config_path = str(shared_config_dir / f"merged_{config_basename}.yaml")
    else:
        temp_config_path = ""

    merged_cfg: OmegaConf | None = None

    if rank == 0:
        project_root = get_project_root()
        paths_cfg = load_paths_config()

        if not os.path.exists(defaults_config):
            raise FileNotFoundError(f"Default config file not found: {defaults_config}")
        merged_cfg = OmegaConf.load(defaults_config)

        if exp_config:
            if not os.path.exists(exp_config):
                raise FileNotFoundError(f"Experiment config file not found: {exp_config}")
            merged_cfg = OmegaConf.merge(merged_cfg, OmegaConf.load(exp_config))

        merged_cfg = merge_retracker_config_file(merged_cfg, project_root=project_root)

        if omegaconf_overrides:
            merged_cfg = OmegaConf.merge(merged_cfg, OmegaConf.from_dotlist(omegaconf_overrides))

        merged_cfg = resolve_paths_in_config(merged_cfg, paths_cfg)

        if distributed:
            with open(temp_config_path, "w") as f:
                OmegaConf.save(config=merged_cfg, f=f)
        else:
            with tempfile.NamedTemporaryFile(
                mode="w", prefix="training_", suffix=".yaml", delete=False
            ) as tmp:
                temp_config_path = tmp.name
                OmegaConf.save(config=merged_cfg, f=tmp.name)

    if distributed and rank != 0:
        max_wait = 300
        wait_interval = 1
        elapsed = 0
        while not os.path.exists(temp_config_path):
            time.sleep(wait_interval)
            elapsed += wait_interval
            if elapsed >= max_wait:
                raise TimeoutError(f"[Rank {rank}] Timeout waiting for config file: {temp_config_path}")

    # Rebuild sys.argv for LightningCLI.
    original_script_name = sys.argv[0]
    new_argv = [original_script_name]

    if remaining_argv and not remaining_argv[0].startswith("-"):
        subcommand = remaining_argv[0]
        rest = list(remaining_argv[1:])

        trainer_cfg_tokens: list[str] = []
        for i in range(len(rest) - 1):
            if rest[i] != "--trainer":
                continue
            cand = rest[i + 1]
            if cand.startswith("-"):
                continue
            if not cand.endswith((".yaml", ".yml")):
                continue
            trainer_cfg_tokens = [rest[i], cand]
            del rest[i : i + 2]
            break

        new_argv += [subcommand] + trainer_cfg_tokens + ["--config", temp_config_path] + rest
    else:
        new_argv += ["--config", temp_config_path] + remaining_argv

    sys.argv = new_argv

    meta = {
        "mode": "merge",
        "defaults_config": defaults_config,
        "exp_config": exp_config,
        "applied_overrides": len(omegaconf_overrides),
        "temp_config_path": temp_config_path,
        "original_argv": original_argv,
    }
    return temp_config_path, meta


def _preprocess_direct_config_and_update_argv() -> tuple[str | None, dict[str, Any]]:
    """Resolve `${paths.*}` interpolations for `--config` mode."""
    argv = list(sys.argv)
    script_name = argv[0] if argv else "retracker.training.cli_pretty"
    omegaconf_overrides, filtered_rest = _extract_omegaconf_overrides(argv[1:])
    argv = [script_name] + filtered_rest

    cfg_path = None
    cfg_idx = None
    for i, arg in enumerate(argv):
        if arg in {"--config", "-c"} and i + 1 < len(argv):
            cfg_path = argv[i + 1]
            cfg_idx = i + 1
            break
        if arg.startswith("--config="):
            cfg_path = arg.split("=", 1)[1]
            cfg_idx = i
            break

    if not cfg_path:
        return None, {"mode": "direct", "temp_config_path": None, "applied_overrides": 0}

    project_root = get_project_root()
    paths_cfg = load_paths_config()
    merged_cfg = OmegaConf.load(cfg_path)
    merged_cfg = merge_retracker_config_file(merged_cfg, project_root=project_root)
    if omegaconf_overrides:
        merged_cfg = OmegaConf.merge(merged_cfg, OmegaConf.from_dotlist(omegaconf_overrides))
    merged_cfg = resolve_paths_in_config(merged_cfg, paths_cfg)

    with tempfile.NamedTemporaryFile(
        mode="w", prefix="training_resolved_", suffix=".yaml", delete=False
    ) as tmp:
        OmegaConf.save(config=merged_cfg, f=tmp.name)
        resolved_path = tmp.name

    if cfg_idx is None:
        return None, {"mode": "direct", "temp_config_path": None, "applied_overrides": 0}

    if argv[cfg_idx - 1] in {"--config", "-c"}:
        argv[cfg_idx] = resolved_path
    else:
        argv[cfg_idx] = f"--config={resolved_path}"

    sys.argv = argv

    meta = {
        "mode": "direct",
        "defaults_config": None,
        "exp_config": None,
        "applied_overrides": len(omegaconf_overrides),
        "temp_config_path": resolved_path,
    }
    return resolved_path, meta


def cli_main() -> None:
    # Config merging mode (defaults+exp), or direct --config mode.
    if "--defaults_config" in sys.argv:
        temp_config_path, meta = _merge_configs_and_update_argv()
    else:
        temp_config_path, meta = _preprocess_direct_config_and_update_argv()

    _preflight_cuda_memory(sys.argv)
    _disable_tensorboard_tensorflow_import()

    rank = get_rank()
    cfg = OmegaConf.load(meta["temp_config_path"]) if meta.get("temp_config_path") else OmegaConf.create()

    if rank == 0:
        _print_launch_summary(
            mode=str(meta.get("mode", "?")),
            temp_config_path=str(meta.get("temp_config_path")),
            defaults_config=meta.get("defaults_config"),
            exp_config=meta.get("exp_config"),
            applied_overrides=int(meta.get("applied_overrides", 0)),
            cfg=cfg,
            argv_after=list(sys.argv),
        )
        _print_recommended_settings(cfg)

    try:
        LightningCLI(
            model_class=PL_ReTracker,
            datamodule_class=pl.LightningDataModule,
            subclass_mode_data=True,
            save_config_kwargs={"overwrite": True},
        )
    finally:
        # Cleanup temp file only for single-node runs.
        if (
            temp_config_path
            and not is_distributed()
            and os.path.exists(temp_config_path)
            and str(temp_config_path).startswith("/tmp/")
        ):
            try:
                os.unlink(temp_config_path)
                if rank == 0:
                    CONSOLE.print(f"[dim]Cleaned up temporary config: {temp_config_path}[/dim]")
            except Exception as exc:
                if rank == 0:
                    CONSOLE.print(f"[yellow]Failed to cleanup temp config {temp_config_path}: {exc}[/yellow]")


if __name__ == "__main__":
    enable_file_logging()
    configure_python_logging()
    CONSOLE.print("[dim]Starting ReTracker Training CLI (pretty mode).[/dim]")
    cli_main()
