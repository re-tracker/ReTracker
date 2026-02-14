#!/usr/bin/env python3
"""Profile ReTracker inference stage breakdown for one or more checkpoints.

This script reuses the built-in hierarchical profiler hooks in ReTracker and
produces:
- Per-checkpoint runtime stats (non-profiled wall time)
- Per-checkpoint profiler breakdown (CSV + JSON)
- Optional pairwise comparison (when exactly 2 checkpoints are provided)

Example:
  python scripts/tools/profile_inference_breakdown.py \
    --ckpt full=weights/retracker_b1.7_wo_dinov3.ckpt \
    --ckpt light=weights/retracker_light_b1.7_wo_dinov3.ckpt \
    --cache-root outputs/eval_repro_b17_full/tapvid_davis_first/cache \
    --sequences goat,horsejump-high \
    --gpu 1 \
    --warmup-iters 1 \
    --runtime-iters 1 \
    --profile-iters 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Support running as a script from repo root without editable install.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from retracker.inference.engine import ReTrackerEngine
from retracker.utils.profiler import global_profiler


@dataclass(frozen=True)
class SequenceInput:
    name: str
    video_btchw: torch.Tensor  # [1, T, 3, H, W], float32 CPU
    queries_bnd: torch.Tensor  # [1, N, 3], float32 CPU, (t, x, y)
    num_frames: int


def _parse_ckpt_args(ckpt_args: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for raw in ckpt_args:
        if "=" in raw:
            name, path_str = raw.split("=", 1)
            ckpt_name = name.strip()
            if not ckpt_name:
                raise ValueError(f"Invalid --ckpt entry (empty name): {raw!r}")
        else:
            path_str = raw
            ckpt_name = Path(path_str).stem

        path = Path(path_str).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        out.append((ckpt_name, path))
    return out


def _load_sequences(cache_root: Path, sequence_names: list[str]) -> list[SequenceInput]:
    seq_dir = cache_root / "sequences"
    if not seq_dir.exists():
        raise FileNotFoundError(f"Sequence cache dir not found: {seq_dir}")

    loaded: list[SequenceInput] = []
    for seq_name in sequence_names:
        seq_npz = seq_dir / f"{seq_name}.npz"
        if not seq_npz.exists():
            raise FileNotFoundError(f"Missing sequence cache file: {seq_npz}")

        with np.load(seq_npz, allow_pickle=False) as z:
            frames = np.asarray(z["frames"], dtype=np.uint8)  # [T, H, W, 3]
            queries_txy = np.asarray(z["queries_txy"], dtype=np.float32)  # [N, 3]

        video_tchw = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().float()
        queries = torch.from_numpy(queries_txy).contiguous().float()

        loaded.append(
            SequenceInput(
                name=seq_name,
                video_btchw=video_tchw.unsqueeze(0),
                queries_bnd=queries.unsqueeze(0),
                num_frames=int(frames.shape[0]),
            )
        )
    return loaded


def _parse_sequences_arg(cache_root: Path, raw: str) -> list[str]:
    if raw.strip():
        names = [x.strip() for x in raw.split(",") if x.strip()]
        if names:
            return names

    seq_dir = cache_root / "sequences"
    all_names = sorted(p.stem for p in seq_dir.glob("*.npz"))
    if not all_names:
        raise RuntimeError(f"No cached sequences found in: {seq_dir}")

    preferred = "goat"
    if preferred in all_names:
        return [preferred]
    return [all_names[0]]


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)


def _run_pass(
    engine: ReTrackerEngine,
    sequences: list[SequenceInput],
    device: torch.device,
    use_aug: bool,
) -> tuple[float, int]:
    start = time.perf_counter()
    total_frames = 0
    for sequence in sequences:
        _ = engine.video_forward(sequence.video_btchw, sequence.queries_bnd, use_aug=use_aug)
        total_frames += sequence.num_frames
    _sync_if_cuda(device)
    elapsed_sec = time.perf_counter() - start
    return elapsed_sec, total_frames


def _rows_for_parent(
    stats: dict[str, dict[str, float]],
    *,
    parent: str | None,
) -> list[dict[str, Any]]:
    if parent is None:
        rows = [
            {
                "name": name,
                **val,
            }
            for name, val in stats.items()
            if "/" not in name
        ]
        denom = float(sum(r["total_ms"] for r in rows))
    else:
        prefix = parent + "/"
        depth = parent.count("/") + 1
        rows = [
            {
                "name": name,
                **val,
            }
            for name, val in stats.items()
            if name.startswith(prefix) and name.count("/") == depth
        ]
        parent_stats = stats.get(parent)
        denom = float(parent_stats["total_ms"]) if parent_stats is not None else 0.0

    rows.sort(key=lambda x: float(x["total_ms"]), reverse=True)
    for row in rows:
        total = float(row["total_ms"])
        row["percent_of_parent"] = (total / denom * 100.0) if denom > 0 else 0.0
    return rows


def _build_breakdown(stats: dict[str, dict[str, float]]) -> dict[str, Any]:
    root_rows = _rows_for_parent(stats, parent=None)
    forward_rows = _rows_for_parent(stats, parent="forward")

    result: dict[str, Any] = {
        "root_sections": root_rows,
        "forward_children": forward_rows,
        "top_sections_overall": sorted(
            ({"name": k, **v} for k, v in stats.items()),
            key=lambda x: float(x["total_ms"]),
            reverse=True,
        )[:20],
        "forward_subtrees": {},
    }

    for forward_child in forward_rows:
        child_name = str(forward_child["name"])
        result["forward_subtrees"][child_name] = _rows_for_parent(stats, parent=child_name)
    return result


def _normalize_profiler_stats(raw: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    normalized: dict[str, dict[str, float]] = {}
    for name, info in raw.items():
        normalized[name] = {
            "count": float(info["count"]),
            "total_ms": float(info["total_ms"]),
            "mean_ms": float(info["mean_ms"]),
            "min_ms": float(info["min_ms"]),
            "max_ms": float(info["max_ms"]),
            "std_ms": float(info["std_ms"]),
        }
    return normalized


def _pairwise_compare(
    lhs_name: str,
    lhs_breakdown: dict[str, Any],
    rhs_name: str,
    rhs_breakdown: dict[str, Any],
) -> dict[str, Any]:
    def rows_to_map(rows: list[dict[str, Any]]) -> dict[str, float]:
        return {str(r["name"]): float(r["total_ms"]) for r in rows}

    lhs_map = rows_to_map(lhs_breakdown["forward_children"])
    rhs_map = rows_to_map(rhs_breakdown["forward_children"])
    names = sorted(set(lhs_map) | set(rhs_map))

    stage_rows = []
    for name in names:
        lhs_total = lhs_map.get(name, 0.0)
        rhs_total = rhs_map.get(name, 0.0)
        delta = rhs_total - lhs_total
        ratio = (rhs_total / lhs_total) if lhs_total > 0 else None
        stage_rows.append(
            {
                "stage": name,
                f"total_ms_{lhs_name}": lhs_total,
                f"total_ms_{rhs_name}": rhs_total,
                f"delta_ms_{rhs_name}_minus_{lhs_name}": delta,
                f"ratio_{rhs_name}_over_{lhs_name}": ratio,
            }
        )

    stage_rows.sort(
        key=lambda row: abs(float(row[f"delta_ms_{rhs_name}_minus_{lhs_name}"])),
        reverse=True,
    )
    return {
        "lhs": lhs_name,
        "rhs": rhs_name,
        "forward_stage_deltas": stage_rows,
    }


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile major inference hotspots for multiple checkpoints.",
    )
    parser.add_argument(
        "--ckpt",
        action="append",
        required=True,
        help="Checkpoint entry, format: name=/path/to/model.ckpt (or just /path/to/model.ckpt)",
    )
    parser.add_argument(
        "--cache-root",
        type=str,
        default="outputs/eval_repro_b17_full/tapvid_davis_first/cache",
        help="Cache root containing sequences/*.npz (from eval_benchmark suite cache)",
    )
    parser.add_argument(
        "--sequences",
        type=str,
        default="goat",
        help="Comma-separated cached sequence names, e.g. goat,horsejump-high",
    )
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index (ignored on CPU)")
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--runtime-iters", type=int, default=1)
    parser.add_argument("--profile-iters", type=int, default=1)
    parser.add_argument("--use-aug", action="store_true", help="Forward use_aug=True")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/eval_repro_profile",
        help="Output directory for JSON/CSV reports",
    )
    return parser


def main() -> None:
    args = _make_parser().parse_args()

    ckpts = _parse_ckpt_args(args.ckpt)
    if len(ckpts) < 1:
        raise ValueError("At least one --ckpt is required")

    cache_root = Path(args.cache_root).expanduser().resolve()
    seq_names = _parse_sequences_arg(cache_root, args.sequences)
    sequences = _load_sequences(cache_root, seq_names)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{int(args.gpu)}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "config": {
            "device": str(device),
            "cache_root": str(cache_root),
            "sequences": seq_names,
            "warmup_iters": int(args.warmup_iters),
            "runtime_iters": int(args.runtime_iters),
            "profile_iters": int(args.profile_iters),
            "use_aug": bool(args.use_aug),
        },
        "checkpoints": {},
    }

    for ckpt_name, ckpt_path in ckpts:
        ckpt_out = out_dir / ckpt_name
        ckpt_out.mkdir(parents=True, exist_ok=True)

        print(f"\n[Profile] ckpt={ckpt_name} path={ckpt_path}")
        engine = ReTrackerEngine(
            ckpt_path=str(ckpt_path),
            interp_shape=(512, 512),
            fast_start=True,
        )
        engine = engine.eval().to(device)
        engine.set_task_mode("tracking")
        engine.set_visibility_thresholds(tracking=0.1, matching=0.5)

        # Warmup (no profiling)
        engine.disable_profiling()
        for i in range(int(args.warmup_iters)):
            t_sec, frames = _run_pass(engine, sequences, device, bool(args.use_aug))
            print(f"  warmup[{i}] sec={t_sec:.4f} frames={frames}")

        # Runtime measurement (no profiling)
        runtime_secs: list[float] = []
        runtime_frames: list[int] = []
        engine.disable_profiling()
        for i in range(int(args.runtime_iters)):
            t_sec, frames = _run_pass(engine, sequences, device, bool(args.use_aug))
            runtime_secs.append(t_sec)
            runtime_frames.append(frames)
            print(f"  runtime[{i}] sec={t_sec:.4f} frames={frames}")

        runtime_total_sec = float(sum(runtime_secs))
        runtime_total_frames = int(sum(runtime_frames))
        runtime_fps = (
            float(runtime_total_frames / runtime_total_sec) if runtime_total_sec > 0 else 0.0
        )

        # Profiled runs
        global_profiler.reset()
        engine.enable_profiling()
        prof_secs: list[float] = []
        prof_frames: list[int] = []
        for i in range(int(args.profile_iters)):
            t_sec, frames = _run_pass(engine, sequences, device, bool(args.use_aug))
            prof_secs.append(t_sec)
            prof_frames.append(frames)
            print(f"  profile[{i}] sec={t_sec:.4f} frames={frames}")

        engine.disable_profiling()
        profiler_raw = _normalize_profiler_stats(global_profiler.get_summary_dict())
        profiler_breakdown = _build_breakdown(profiler_raw)

        profile_csv = ckpt_out / "profile_sections.csv"
        engine.export_profile_csv(str(profile_csv))

        ckpt_report = {
            "ckpt_path": str(ckpt_path),
            "runtime_unprofiled": {
                "secs_per_iter": runtime_secs,
                "frames_per_iter": runtime_frames,
                "total_sec": runtime_total_sec,
                "total_frames": runtime_total_frames,
                "fps": runtime_fps,
            },
            "runtime_profiled": {
                "secs_per_iter": prof_secs,
                "frames_per_iter": prof_frames,
                "total_sec": float(sum(prof_secs)),
                "total_frames": int(sum(prof_frames)),
            },
            "profiler_csv": str(profile_csv),
            "profiler_breakdown": profiler_breakdown,
            "profiler_raw": profiler_raw,
        }

        ckpt_json = ckpt_out / "profile_report.json"
        ckpt_json.write_text(json.dumps(ckpt_report, indent=2, ensure_ascii=False))
        report["checkpoints"][ckpt_name] = ckpt_report

        del engine
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Optional pairwise compare (exactly two checkpoints)
    if len(ckpts) == 2:
        lhs_name = ckpts[0][0]
        rhs_name = ckpts[1][0]
        lhs = report["checkpoints"][lhs_name]
        rhs = report["checkpoints"][rhs_name]

        compare = {
            "runtime": {
                "lhs": lhs_name,
                "rhs": rhs_name,
                f"fps_{lhs_name}": lhs["runtime_unprofiled"]["fps"],
                f"fps_{rhs_name}": rhs["runtime_unprofiled"]["fps"],
                f"speed_ratio_{rhs_name}_over_{lhs_name}": (
                    rhs["runtime_unprofiled"]["fps"] / lhs["runtime_unprofiled"]["fps"]
                    if lhs["runtime_unprofiled"]["fps"] > 0
                    else None
                ),
            },
            "profile": _pairwise_compare(
                lhs_name,
                lhs["profiler_breakdown"],
                rhs_name,
                rhs["profiler_breakdown"],
            ),
        }
        report["pairwise_compare"] = compare

    report_path = out_dir / "profile_compare_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("\n[Done] profile report:")
    print(f"  {report_path}")
    if len(ckpts) == 2 and "pairwise_compare" in report:
        cmp_rt = report["pairwise_compare"]["runtime"]
        lhs_name = cmp_rt["lhs"]
        rhs_name = cmp_rt["rhs"]
        print(
            "[Summary] FPS: "
            f"{lhs_name}={cmp_rt[f'fps_{lhs_name}']:.4f}, "
            f"{rhs_name}={cmp_rt[f'fps_{rhs_name}']:.4f}, "
            f"ratio={cmp_rt[f'speed_ratio_{rhs_name}_over_{lhs_name}']:.4f}"
        )


if __name__ == "__main__":
    main()
