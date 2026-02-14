#!/usr/bin/env python3
"""
Streaming Video Tracking (online)

Real-time tracking app with support for:
- Camera input (webcam, USB camera)
- Video file with real-time simulation
- RTSP network streams
- Image sequence (ordered images in a directory)

Usage examples:
    # Camera input (default camera)
    python -m retracker apps streaming --source camera

    # Camera with specific device ID
    python -m retracker apps streaming --source camera --camera_id 0

    # Video file with real-time simulation
    python -m retracker apps streaming --source video_file --video_path video.mp4

    # Video file without real-time simulation (process as fast as possible)
    python -m retracker apps streaming --source video_file --video_path video.mp4 --no_realtime

    # RTSP stream
    python -m retracker apps streaming --source rtsp --rtsp_url rtsp://camera_ip:554/stream

    # Image sequence (ordered images in a directory)
    python -m retracker apps streaming --source image_sequence --image_dir ./data/images

    # Image sequence with frame segments
    python -m retracker apps streaming --source image_sequence --image_dir ./data/images --frame_segments "0-10,20-30"

    # With config file
    python -m retracker apps streaming --config retracker/apps/configs/streaming_camera.yaml

    # Record output
    python -m retracker apps streaming --source camera --record --output_path output.mp4
"""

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


def _compose_streaming_config(
    *,
    config_name: str,
    config_path: str | None,
    overrides: list[str],
) -> dict:
    """Compose streaming config via Hydra, returning a resolved dict."""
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
        prog="retracker apps streaming",
        description="Streaming app Hydra config mode",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default="streaming_video",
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
        help="Hydra-style overrides, e.g. source.video_path=... model.ckpt_path=...",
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


def parse_frame_segments(segments_str: str) -> list:
    """
    Parse frame segments string into list of (start, end) tuples.

    Format: "start1-end1,start2-end2,..."
    Examples:
        "0-50" -> [(0, 50)]
        "0-50,100-150" -> [(0, 50), (100, 150)]
        "0-50,100-150,200-300" -> [(0, 50), (100, 150), (200, 300)]
        "50-" -> [(50, None)]  # From frame 50 to end
        "0-100,200-" -> [(0, 100), (200, None)]

    Args:
        segments_str: Frame segments string

    Returns:
        List of (start_frame, end_frame) tuples. end_frame can be None for "until end".
    """
    if not segments_str or segments_str.strip() == '':
        return None

    segments = []
    for part in segments_str.split(','):
        part = part.strip()
        if not part:
            continue

        if '-' not in part:
            raise ValueError(f"Invalid segment format: '{part}'. Expected 'start-end' format.")

        parts = part.split('-')
        if len(parts) != 2:
            raise ValueError(f"Invalid segment format: '{part}'. Expected 'start-end' format.")

        start_str, end_str = parts

        # Parse start frame
        start_str = start_str.strip()
        if not start_str:
            raise ValueError(f"Invalid segment format: '{part}'. Start frame is required.")
        start = int(start_str)

        # Parse end frame (can be empty for "until end")
        end_str = end_str.strip()
        end = int(end_str) if end_str else None

        # Validate
        if end is not None and end <= start:
            raise ValueError(f"Invalid segment: '{part}'. End frame must be greater than start frame.")

        segments.append((start, end))

    # Sort segments by start frame
    segments.sort(key=lambda x: x[0])

    return segments if segments else None


def parse_args(argv: list[str] | None = None):
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Streaming video tracking (online)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog='Press Q or ESC to quit during streaming.'
    )

    # Configuration
    config_group = parser.add_argument_group('Configuration')
    config_group.add_argument(
        '--config',
        type=str,
        help='Path to YAML configuration file'
    )

    # Source settings
    source_group = parser.add_argument_group('Source Settings')
    source_group.add_argument(
        '--source',
        type=str,
        choices=['camera', 'video_file', 'rtsp', 'image_sequence'],
        default=None,
        help='Video source type'
    )
    source_group.add_argument(
        '--camera_id',
        type=int,
        default=None,
        help='Camera device ID'
    )
    source_group.add_argument(
        '--video_path',
        type=str,
        help='Path to video file (for video_file source)'
    )
    source_group.add_argument(
        '--rtsp_url',
        type=str,
        help='RTSP stream URL (for rtsp source)'
    )
    source_group.add_argument(
        '--image_dir',
        type=str,
        help='Directory containing images (for image_sequence source)'
    )
    source_group.add_argument(
        '--sort_by',
        type=str,
        choices=['name', 'natural', 'mtime'],
        default=None,
        help='Sort order for images: name (alphabetical), natural (handles numbers correctly), mtime (modification time)'
    )

    # Real-time simulation toggle. Use tri-state so config files are not overridden
    # by argparse defaults.
    realtime_group = source_group.add_mutually_exclusive_group()
    realtime_group.add_argument(
        '--realtime',
        dest='simulate_realtime',
        action='store_const',
        const=True,
        default=None,
        help='Enable real-time simulation for video files'
    )
    realtime_group.add_argument(
        '--no_realtime',
        dest='simulate_realtime',
        action='store_const',
        const=False,
        default=None,
        help='Disable real-time simulation for video files'
    )
    source_group.add_argument(
        '--target_fps',
        type=float,
        default=None,
        help='Target FPS for real-time simulation'
    )
    source_group.add_argument(
        '--skip_frames',
        type=int,
        default=None,
        help='Skip N frames between processing'
    )
    source_group.add_argument(
        '--capture_buffer_size',
        type=int,
        default=None,
        help='Capture buffer size hint for live streams (smaller = lower latency)'
    )
    source_group.add_argument(
        '--drop_old_frames',
        dest='drop_old_frames',
        action='store_const',
        const=True,
        default=None,
        help='Drop stale frames to keep display close to latest frame'
    )
    source_group.add_argument(
        '--no_drop_old_frames',
        dest='drop_old_frames',
        action='store_const',
        const=False,
        default=None,
        help='Do not drop stale frames (higher completeness, higher latency)'
    )
    source_group.add_argument(
        '--max_stale_frames_to_drop',
        type=int,
        default=None,
        help='Max additional stale frames to discard per loop when dropping old frames'
    )
    source_group.add_argument(
        '--frame_segments',
        type=str,
        default=None,
        help='Frame segments to track. Format: "start1-end1,start2-end2,..." '
             'Example: "0-50,100-150,200-300" tracks frames 0-50, 100-150, 200-300. '
             'Use "start-" to track from start to end of video. '
             'If not specified, processes all frames.'
    )

    # Processing settings
    process_group = parser.add_argument_group('Processing Settings')
    process_group.add_argument(
        '--max_points',
        type=int,
        default=None,
        help='Maximum number of points to track'
    )

    # Model settings
    model_group = parser.add_argument_group('Model Settings')
    model_group.add_argument(
        '--ckpt_path',
        type=str,
        help='Path to model checkpoint'
    )
    model_group.add_argument(
        '--device',
        type=str,
        default=None,
        choices=['auto', 'cuda', 'cpu'],
        help='Device to run on (auto chooses cuda if available, else cpu)'
    )
    model_group.add_argument(
        '--dtype',
        type=str,
        choices=['fp32', 'fp16', 'bf16'],
        default=None,
        help='Data type for inference'
    )
    model_group.add_argument(
        '--fast_start',
        action='store_true',
        help=(
            'Faster cold-start by skipping DINOv3 hub weight loading (recommended when using a full '
            'ReTracker checkpoint).'
        ),
    )

    highres_group = model_group.add_mutually_exclusive_group()
    highres_group.add_argument(
        '--highres',
        dest='highres',
        action='store_const',
        const=True,
        default=None,
        help='Enable high-resolution inference. Coarse stage uses 512x512, refinement uses original resolution.'
    )
    highres_group.add_argument(
        '--no_highres',
        dest='highres',
        action='store_const',
        const=False,
        default=None,
        help='Disable high-resolution inference (overrides config file)'
    )
    model_group.add_argument(
        '--coarse_resolution',
        type=int,
        nargs=2,
        metavar=('H', 'W'),
        default=None,
        help='Resolution (H, W) for coarse/global stage when using --highres. Default: 512 512'
    )

    dense_group = model_group.add_mutually_exclusive_group()
    dense_group.add_argument(
        '--dense_matching',
        dest='dense_matching',
        action='store_const',
        const=True,
        default=None,
        help='Enable dense matching output. When enabled, outputs W*W (7*7=49) points per query '
             'representing the dense flow field around each query point.'
    )
    dense_group.add_argument(
        '--no_dense_matching',
        dest='dense_matching',
        action='store_const',
        const=False,
        default=None,
        help='Disable dense matching output (overrides config file)'
    )
    model_group.add_argument(
        '--dense_level',
        type=int,
        default=None,
        choices=[0, 1, 2],
        help='Refinement level for dense matching (0=coarsest, 2=finest). Default: 2'
    )

    # Query settings
    query_group = parser.add_argument_group('Query Settings')
    query_group.add_argument(
        '--grid_size',
        type=int,
        default=None,
        help='Grid size for query generation (used when query_strategy=grid)'
    )
    query_group.add_argument(
        '--query_strategy',
        type=str,
        choices=['grid', 'segmentation', 'detection', 'custom', 'sift'],
        default=None,
        help='Query generation strategy. Default: sift for image_sequence, grid for others'
    )

    # Visualization settings
    vis_group = parser.add_argument_group('Visualization Settings')

    display_group = vis_group.add_mutually_exclusive_group()
    display_group.add_argument(
        '--display',
        dest='show_live',
        action='store_const',
        const=True,
        default=None,
        help='Enable live display window'
    )
    display_group.add_argument(
        '--no_display',
        dest='show_live',
        action='store_const',
        const=False,
        default=None,
        help='Disable live display window'
    )

    record_group = vis_group.add_mutually_exclusive_group()
    record_group.add_argument(
        '--record',
        dest='record_output',
        action='store_const',
        const=True,
        default=None,
        help='Record output to video file'
    )
    record_group.add_argument(
        '--no_record',
        dest='record_output',
        action='store_const',
        const=False,
        default=None,
        help='Disable recording (overrides config file)'
    )
    vis_group.add_argument(
        '--output_path',
        type=str,
        help='Output video path (for recording)'
    )
    vis_group.add_argument(
        '--linewidth',
        type=int,
        default=None,
        help='Line width for trajectories'
    )
    vis_group.add_argument(
        '--trace_length',
        type=int,
        default=None,
        help='Number of frames to leave trace'
    )
    vis_group.add_argument(
        '--hide_low_confidence',
        action='store_true',
        help='Hide low confidence points (vis <= 0.5). Default: True for image_sequence, False for others'
    )
    vis_group.add_argument(
        '--show_low_confidence',
        action='store_true',
        help='Show low confidence points (overrides default hiding for image_sequence)'
    )
    vis_group.add_argument(
        '--plot_mode',
        type=str,
        choices=['tracks', 'pairs'],
        default=None,
        help='Visualization mode: tracks (trajectories over time), pairs (matching lines from first frame). '
             'Default: tracks for video, pairs for image_sequence'
    )
    vis_group.add_argument(
        '--no_matching_lines',
        action='store_true',
        help='Disable drawing matching lines between corresponding points in pairs mode. Only show points.'
    )
    vis_group.add_argument(
        '--max_motion',
        type=float,
        default=None,
        help='Maximum motion threshold in pixels. Skip drawing trajectory when motion exceeds this. '
             'Set to 0 to disable filtering. Default: 50.0'
    )

    # Frame preprocessing
    preprocess_group = parser.add_argument_group('Preprocessing')
    preprocess_group.add_argument(
        '--resized_wh',
        type=int,
        nargs=2,
        metavar=('W', 'H'),
        default=None,
        help='Resize frames to (Width, Height)'
    )

    # General settings
    parser.add_argument(
        '--max_duration',
        type=float,
        help='Maximum duration in seconds'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory'
    )
    verbosity_group = parser.add_mutually_exclusive_group()
    verbosity_group.add_argument(
        '--verbose',
        dest='verbose',
        action='store_const',
        const=True,
        default=None,
        help='Enable verbose output'
    )
    verbosity_group.add_argument(
        '--quiet',
        dest='verbose',
        action='store_const',
        const=False,
        default=None,
        help='Disable verbose output'
    )

    return parser.parse_args(argv)


def _validate_config(config) -> None:
    if config.source.source_type == "video_file" and config.source.video_path is None:
        CONSOLE.print("[red]Error: --video_path is required when using video_file source[/red]")
        raise SystemExit(1)

    if config.source.source_type == "rtsp" and config.source.rtsp_url is None:
        CONSOLE.print("[red]Error: --rtsp_url is required when using rtsp source[/red]")
        raise SystemExit(1)

    if config.source.source_type == "image_sequence" and config.source.image_dir is None:
        CONSOLE.print("[red]Error: --image_dir is required when using image_sequence source[/red]")
        raise SystemExit(1)


def _run_pipeline(config) -> None:
    from retracker.apps.runtime.streaming_pipeline import StreamingTrackingPipeline

    pipeline = StreamingTrackingPipeline(config)
    pipeline.run()


def _run_hydra_mode(argv: list[str]) -> None:
    from omegaconf import OmegaConf

    from retracker.apps.config.streaming_config import StreamingConfig

    ns = _parse_hydra_args(argv)
    config_dict = _compose_streaming_config(
        config_name=ns.config_name,
        config_path=ns.config_path,
        overrides=ns.overrides,
    )

    if ns.print_config:
        CONSOLE.print(OmegaConf.to_yaml(OmegaConf.create(config_dict)).rstrip())
        return

    config = StreamingConfig.from_dict(config_dict)
    _validate_config(config)

    try:
        _run_pipeline(config)
    except Exception as exc:
        CONSOLE.print(f"\n[red]Error: {exc}[/red]")
        import traceback

        traceback.print_exc()
        raise SystemExit(1) from exc


def _run_argparse_mode(argv: list[str]) -> None:
    args = parse_args(argv)

    # Import heavy modules lazily so `--help` stays fast and dependency-light.
    from retracker.apps.config.streaming_config import StreamingConfig

    # Load configuration
    if args.config:
        CONSOLE.print(f"[dim]Loading configuration from: {args.config}[/dim]")
        config = StreamingConfig.from_yaml(args.config)
    else:
        config = StreamingConfig()

    # Apply command-line overrides
    # Source settings
    if args.source is not None:
        config.source.source_type = args.source
    if args.camera_id is not None:
        config.source.camera_id = args.camera_id
    if args.video_path:
        config.source.video_path = args.video_path
    if args.rtsp_url:
        config.source.rtsp_url = args.rtsp_url
    if args.image_dir:
        config.source.image_dir = args.image_dir
    if args.sort_by is not None:
        config.source.sort_by = args.sort_by
    if args.simulate_realtime is not None:
        config.source.simulate_realtime = args.simulate_realtime
    if args.target_fps is not None:
        config.source.target_fps = args.target_fps
    if args.skip_frames is not None:
        config.source.skip_frames = args.skip_frames
    if args.capture_buffer_size is not None:
        config.source.capture_buffer_size = max(1, int(args.capture_buffer_size))
    if args.drop_old_frames is not None:
        config.source.drop_old_frames = bool(args.drop_old_frames)
    if args.max_stale_frames_to_drop is not None:
        config.source.max_stale_frames_to_drop = max(0, int(args.max_stale_frames_to_drop))
    if args.resized_wh is not None:
        config.source.resized_wh = tuple(args.resized_wh)

    # Parse frame segments
    if args.frame_segments:
        try:
            config.source.frame_segments = parse_frame_segments(args.frame_segments)
        except ValueError as exc:
            CONSOLE.print(f"[red]Error parsing --frame_segments: {exc}[/red]")
            raise SystemExit(1) from exc

    # Processing settings
    if args.max_points is not None:
        config.processing.max_points = args.max_points

    # Model settings
    if args.ckpt_path:
        config.model.ckpt_path = args.ckpt_path
    if args.device is not None:
        config.model.device = args.device
    if args.dtype is not None:
        config.model.dtype = args.dtype
    if args.fast_start:
        config.model.fast_start = True
    if args.highres is not None:
        config.model.enable_highres_inference = args.highres
    if args.coarse_resolution is not None:
        config.model.coarse_resolution = tuple(args.coarse_resolution)
    if args.dense_matching is not None:
        config.model.enable_dense_matching = args.dense_matching
    if args.dense_level is not None:
        config.model.dense_level = args.dense_level

    # When highres is enabled, set interp_shape to match input resolution
    # so the engine doesn't resize images before passing to model.
    if config.model.enable_highres_inference:
        # resized_wh is (W, H), interp_shape needs (H, W)
        config.model.interp_shape = (config.source.resized_wh[1], config.source.resized_wh[0])

    # Query settings
    if args.grid_size is not None:
        config.query.grid_size = args.grid_size

    # Set default query strategy based on source type.
    if args.query_strategy is not None:
        config.query.strategy = args.query_strategy
    elif not args.config:
        if config.source.source_type == "image_sequence":
            config.query.strategy = "sift"  # Default to SIFT for image sequence.
        else:
            config.query.strategy = "grid"  # Default to grid for video.

    # Visualization settings
    if args.show_live is not None:
        config.visualization.show_live = args.show_live
    if args.record_output is not None:
        config.visualization.record_output = args.record_output
    if args.output_path:
        config.visualization.output_path = args.output_path
    if args.linewidth is not None:
        config.visualization.linewidth = args.linewidth
    if args.trace_length is not None:
        config.visualization.tracks_leave_trace = args.trace_length
    if args.max_motion is not None:
        config.visualization.max_motion_threshold = args.max_motion
    if args.no_matching_lines:
        config.visualization.show_matching_lines = False

    # Set defaults based on source type for image_sequence.
    if args.plot_mode is not None:
        config.visualization.plot_mode = args.plot_mode
    elif not args.config:
        if config.source.source_type == "image_sequence":
            config.visualization.plot_mode = "pairs"
        else:
            config.visualization.plot_mode = "tracks"

    # Confidence filtering: only override when flags are explicitly provided.
    if args.hide_low_confidence:
        config.visualization.show_low_confidence = False
    elif args.show_low_confidence:
        config.visualization.show_low_confidence = True
    elif not args.config:
        if config.source.source_type == "image_sequence":
            config.visualization.show_low_confidence = False
        else:
            config.visualization.show_low_confidence = True

    # General settings
    if args.max_duration is not None:
        config.max_duration = args.max_duration
    if args.output_dir is not None:
        config.output.output_dir = args.output_dir
    if args.verbose is not None:
        config.verbose = args.verbose

    _validate_config(config)

    try:
        _run_pipeline(config)
    except Exception as exc:
        CONSOLE.print(f"\n[red]Error: {exc}[/red]")
        import traceback

        traceback.print_exc()
        raise SystemExit(1) from exc


def main(argv: list[str] | None = None) -> None:
    """Main entry point."""
    if argv is None:
        argv = sys.argv[1:]

    enable_file_logging()

    if _looks_like_hydra_mode(argv):
        _run_hydra_mode(argv)
    else:
        _run_argparse_mode(argv)


if __name__ == "__main__":
    main()
