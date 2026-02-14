"""SLAM-from-video entrypoint (placeholder).

This module is intentionally lightweight to import:
- Do not import OpenCV (`cv2`) or other heavy deps at import time.
- Keep CLI parsing and heavy components inside `main()`.
"""

from __future__ import annotations

import argparse

from retracker.utils.rich_utils import CONSOLE


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ReTracker SLAM video demo")
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs/slam")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to use (auto chooses cuda if available, else cpu)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_argparser()
    args = parser.parse_args(argv)

    # Heavy deps should be imported lazily.
    try:
        import cv2  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "OpenCV (cv2) is required for `retracker.apps.slam_video`. "
            "Install `opencv-python` or run apps that don't require cv2."
        ) from exc

    _ = cv2
    CONSOLE.print(
        "[yellow]`retracker.apps.slam_video` is a placeholder entrypoint in this open-source build.[/yellow]"
    )
    CONSOLE.print(
        f"[dim]video_path={args.video_path} output_dir={args.output_dir} device={args.device}[/dim]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

