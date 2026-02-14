#!/usr/bin/env python3
"""SAMv2 (SAM2) + ReTracker joint segmentation app.

Run a SAM2 baseline segmentation and enhance it using ReTracker point tracks.

Examples:
  # argparse mode (existing behavior)
  python -m retracker apps samv2_joint --config retracker/apps/configs/samv2_joint_example.yaml

  # Hydra config mode
  python -m retracker apps samv2_joint --config-name samv2_joint_example \
      video_path=path/to/video.mp4 retracker.ckpt_path=weights/retracker_b1.7_wo_dinov3.ckpt
"""

from __future__ import annotations

import argparse
import sys
from importlib.resources import as_file, files
from pathlib import Path

from retracker.utils.rich_utils import CONSOLE, enable_file_logging


_HYDRA_SIGNAL_PREFIXES = (
    "--config-name",
    "--config-path",
    "--print-config",
)

_HYDRA_SIGNAL_FLAGS = {
    "--hydra-help",
    "--multirun",
    "-m",
}


def _looks_like_hydra_mode(argv: list[str]) -> bool:
    """Detect opt-in Hydra-style invocation for app configs."""
    for arg in argv:
        if arg in _HYDRA_SIGNAL_FLAGS:
            return True
        if arg.startswith(_HYDRA_SIGNAL_PREFIXES):
            return True
        if arg.startswith(("hydra.", "+", "++", "~")):
            return True
        if "=" in arg and not arg.startswith("--"):
            key = arg.split("=", 1)[0]
            if "." in key or key.startswith("hydra"):
                return True
    return False


def _normalize_config_name(config_name: str) -> str:
    return config_name[:-5] if config_name.endswith(".yaml") else config_name


def _compose_joint_config(
    *,
    config_name: str,
    config_path: str | None,
    overrides: list[str],
) -> dict:
    """Compose SAMv2-joint config via Hydra, returning a resolved dict."""
    try:
        import hydra
    except ModuleNotFoundError as exc:
        missing = (exc.name or "").split(".")[0]
        if missing in {"hydra", "hydra_core"}:
            CONSOLE.print(
                "Hydra config mode requires `hydra-core`.\n"
                "Install with: pip install -e '.[eval]'",
                markup=False,
            )
            raise SystemExit(1) from exc
        raise

    from omegaconf import OmegaConf

    config_name = _normalize_config_name(config_name)

    try:
        if config_path:
            cfg_dir = Path(config_path).expanduser()
            if not cfg_dir.is_absolute():
                cfg_dir = (Path.cwd() / cfg_dir).resolve()
            with hydra.initialize_config_dir(config_dir=str(cfg_dir), version_base="1.1"):
                cfg = hydra.compose(config_name=config_name, overrides=overrides)
        else:
            packaged_dir = files("retracker.apps").joinpath("configs")
            with as_file(packaged_dir) as cfg_dir:
                with hydra.initialize_config_dir(config_dir=str(cfg_dir), version_base="1.1"):
                    cfg = hydra.compose(config_name=config_name, overrides=overrides)
    except Exception as exc:
        CONSOLE.print(f"[red]Hydra compose failed:[/] {exc}")
        raise SystemExit(1) from exc

    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        CONSOLE.print("[red]Hydra config must resolve to a mapping.[/red]")
        raise SystemExit(1)
    return resolved


def _parse_hydra_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="retracker apps samv2_joint",
        description="SAMv2-joint app Hydra config mode",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default="samv2_joint_example",
        help="Config name under retracker/apps/configs (with or without .yaml)",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default=None,
        help="Optional external Hydra config directory",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print resolved config and exit",
    )
    parser.add_argument(
        "--hydra-help",
        action="store_true",
        help="Show Hydra-mode help and exit",
    )
    parser.add_argument(
        "-m",
        "--multirun",
        action="store_true",
        help="Reserved for future sweep support (currently unsupported)",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Hydra-style overrides, e.g. video_path=... retracker.ckpt_path=...",
    )

    ns = parser.parse_args(argv)
    if ns.hydra_help:
        parser.print_help()
        raise SystemExit(0)
    if ns.multirun:
        parser.error("`--multirun` is not supported in app Hydra mode yet.")
    if ns.overrides and ns.overrides[0] == "--":
        ns.overrides = ns.overrides[1:]
    return ns


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SAMv2(SAM2) + ReTracker joint segmentation (offline)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    io = parser.add_argument_group("Input/Output")
    io.add_argument("--video_path", type=str, default=None, help="Path to input video (mp4)")
    io.add_argument("--output_dir", type=str, default=None, help="Output directory root")

    cfg = parser.add_argument_group("Config")
    cfg.add_argument("--config", type=str, default=None, help="YAML config path")

    video = parser.add_argument_group("Video")
    video.add_argument(
        "--resized_wh",
        type=int,
        nargs=2,
        metavar=("W", "H"),
        default=None,
        help="Resize video to (W,H)",
    )
    video.add_argument("--max_frames", type=int, default=None, help="Limit number of decoded frames")

    retr = parser.add_argument_group("ReTracker")
    retr.add_argument("--ckpt_path", type=str, default=None, help="ReTracker checkpoint path")
    retr.add_argument("--device", type=str, default=None, help="ReTracker device (auto/cpu/cuda:0)")
    retr.add_argument(
        "--gpu_idx",
        type=int,
        default=None,
        help="Convenience override for CUDA index (only when using CUDA).",
    )

    sam2 = parser.add_argument_group("SAM2")
    sam2.add_argument("--sam2_ckpt_path", type=str, default=None, help="SAM2 checkpoint path (.pt)")
    sam2.add_argument(
        "--sam2_model_cfg",
        type=str,
        default=None,
        help="SAM2 hydra config (e.g. configs/sam2.1/sam2.1_hiera_s.yaml)",
    )
    sam2.add_argument("--sam2_device", type=str, default=None, help="SAM2 device (cpu/cuda:0)")

    fusion = parser.add_argument_group("Fusion")
    fusion.add_argument(
        "--num_query_points",
        type=int,
        default=None,
        help="Number of query points sampled inside frame0 mask",
    )
    fusion.add_argument(
        "--vis_score_thr",
        type=float,
        default=None,
        help="Visibility score threshold for reliable points",
    )
    fusion.add_argument(
        "--support_thr",
        type=float,
        default=None,
        help="Support threshold to trigger SAM2 reseed",
    )
    fusion.add_argument("--max_refines", type=int, default=None, help="Max SAM2 reseed events per video")
    fusion.add_argument(
        "--disable_reseed",
        action="store_true",
        help="Disable reseed logic (only point-based fusion)",
    )

    vis = parser.add_argument_group("Visualization")
    vis.add_argument("--fps", type=int, default=None, help="Output video FPS")

    parser.add_argument("--demo", action="store_true", help="Use the built-in demo video")
    parser.add_argument("--log_file", type=str, default=None, help="Optional log file path")

    return parser.parse_args(argv)


def _run_pipeline(cfg) -> None:
    from retracker.apps.runtime.samv2_joint_pipeline import Samv2JointPipeline

    pipeline = Samv2JointPipeline(cfg)
    pipeline.run(video_path=cfg.video_path)


def _run_hydra_mode(argv: list[str]) -> None:
    from omegaconf import OmegaConf

    from retracker.apps.config.samv2_joint_config import Samv2JointConfig

    ns = _parse_hydra_args(argv)
    config_dict = _compose_joint_config(
        config_name=ns.config_name,
        config_path=ns.config_path,
        overrides=ns.overrides,
    )

    if ns.print_config:
        CONSOLE.print(OmegaConf.to_yaml(OmegaConf.create(config_dict)).rstrip())
        return

    cfg = Samv2JointConfig.from_dict(config_dict)
    if not cfg.video_path:
        raise SystemExit("video_path is required in Hydra config mode")

    CONSOLE.print("[bold cyan]SAMv2(SAM2)+ReTracker joint segmentation[/bold cyan]")
    CONSOLE.print(str(cfg))
    _run_pipeline(cfg)


def _run_argparse_mode(argv: list[str]) -> None:
    args = parse_args(argv)

    if args.log_file:
        enable_file_logging(args.log_file)

    # Lazy imports so `--help` stays fast and doesn't require torch/cv2 at import time.
    from retracker.apps.config.samv2_joint_config import Samv2JointConfig
    from retracker.apps.utils import prepare_demo_video

    cfg = Samv2JointConfig.from_yaml(args.config) if args.config else Samv2JointConfig()

    if args.demo:
        cfg.video_path = prepare_demo_video()
        CONSOLE.print(f"[yellow]Demo video:[/] {cfg.video_path}")

    if args.video_path:
        cfg.video_path = args.video_path
    if args.output_dir:
        cfg.output.output_dir = args.output_dir
    if args.resized_wh:
        cfg.video.resized_wh = (int(args.resized_wh[0]), int(args.resized_wh[1]))
    if args.max_frames is not None:
        cfg.video.max_frames = int(args.max_frames)

    if args.ckpt_path:
        cfg.retracker.ckpt_path = args.ckpt_path
    if args.device:
        cfg.retracker.device = args.device
    if args.gpu_idx is not None:
        # Respect explicit device if already cpu; otherwise map to cuda:<idx>.
        dev = str(cfg.retracker.device)
        if dev.startswith("cuda") or dev == "auto":
            cfg.retracker.device = f"cuda:{int(args.gpu_idx)}"

    if args.sam2_ckpt_path:
        cfg.sam2.ckpt_path = args.sam2_ckpt_path
    if args.sam2_model_cfg:
        cfg.sam2.model_cfg = args.sam2_model_cfg
    if args.sam2_device:
        cfg.sam2.device = args.sam2_device

    if args.num_query_points is not None:
        cfg.fusion.num_query_points = int(args.num_query_points)
    if args.vis_score_thr is not None:
        cfg.fusion.vis_score_thr = float(args.vis_score_thr)
    if args.support_thr is not None:
        cfg.fusion.support_thr = float(args.support_thr)
    if args.max_refines is not None:
        cfg.fusion.max_refines = int(args.max_refines)
    if args.disable_reseed:
        cfg.fusion.enable_reseed = False

    if args.fps is not None:
        cfg.visualization.fps = int(args.fps)

    if not cfg.video_path:
        raise SystemExit("--video_path is required (or use --demo)")

    CONSOLE.print("[bold cyan]SAMv2(SAM2)+ReTracker joint segmentation[/bold cyan]")
    CONSOLE.print(str(cfg))
    _run_pipeline(cfg)


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        argv = sys.argv[1:]

    enable_file_logging()

    if _looks_like_hydra_mode(argv):
        _run_hydra_mode(argv)
    else:
        _run_argparse_mode(argv)


if __name__ == "__main__":  # pragma: no cover
    main()
