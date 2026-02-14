from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


ALLOWED_RETRACKER_B17 = {
    "scripts/train/train_stage4_remote_offline24.sh",
    "scripts/evaluation/README.md",
}


def _scan_text_files() -> list[Path]:
    roots = [
        "README.md",
        "docs",
        "scripts",
        "retracker",
        "configs",
        "experiments",
        "tests",
    ]
    exts = {".md", ".txt", ".sh", ".py", ".yaml", ".yml", ".toml", ".json"}

    files: list[Path] = []
    for root in roots:
        path = REPO_ROOT / root
        if path.is_file() and path.suffix in exts:
            files.append(path)
            continue
        if not path.exists():
            continue
        for p in path.rglob("*"):
            if p.is_file() and p.suffix in exts and "third_party" not in p.parts:
                files.append(p)
    files = [
        p
        for p in files
        if _rel(p)
        not in {
            "scripts/tools/check_no_legacy_checkpoint_refs.sh",
            "tests/test_no_legacy_checkpoint_refs.py",
        }
    ]
    return files


def _rel(p: Path) -> str:
    return str(p.relative_to(REPO_ROOT))


def test_no_legacy_google_drive_ids() -> None:
    forbidden = (
        "1BfCBAwj_jJLdI4wwforleTXEUS5NsDOq",
        "1KxXcJeDw1O7FdbhVayXL_1ZKyodI0p7D",
    )

    hits: list[str] = []
    for p in _scan_text_files():
        text = p.read_text(encoding="utf-8", errors="ignore")
        for needle in forbidden:
            if needle in text:
                hits.append(f"{_rel(p)}: contains {needle}")

    assert not hits, "\n".join(hits)


def test_no_legacy_light_checkpoint_name() -> None:
    needle = "retracker_light_b1.7.ckpt"

    hits: list[str] = []
    for p in _scan_text_files():
        text = p.read_text(encoding="utf-8", errors="ignore")
        if needle in text:
            hits.append(f"{_rel(p)}: contains {needle}")

    assert not hits, "\n".join(hits)


def test_legacy_full_checkpoint_name_is_limited() -> None:
    needle = "retracker_b1.7.ckpt"

    hits: list[str] = []
    for p in _scan_text_files():
        rel = _rel(p)
        text = p.read_text(encoding="utf-8", errors="ignore")
        if needle in text and rel not in ALLOWED_RETRACKER_B17:
            hits.append(f"{rel}: contains {needle}")

    assert not hits, "\n".join(hits)
