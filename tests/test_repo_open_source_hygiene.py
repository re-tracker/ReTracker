from __future__ import annotations

import re
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

TEXT_EXTS = {
    ".py",
    ".sh",
    ".bash",
    ".zsh",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
    ".ini",
    ".cfg",
    ".md",
    ".txt",
}

EXCLUDED_FILES = {
    "tests/test_no_private_paths_in_eval_cli.py",
    "tests/test_repo_open_source_hygiene.py",
    "AGENTS.md",
    "CLAUDE.md",
    "docs/internal/PUBLIC_RELEASE_WORKFLOW.md",
    "scripts/release/public_exclude_paths.txt",
    "scripts/release/public_forbidden_patterns.txt",
}

PATTERNS: dict[str, re.Pattern[str]] = {
    "private_path": re.compile(r"/(?:nas\d*|home/[^/\s]+|Users/[^/\s]+|input/[^/\s]+)"),
    "private_ip": re.compile(
        r"\b(?:"
        r"10\.(?:\d{1,3}\.){2}\d{1,3}|"
        r"192\.168\.(?:\d{1,3})\.(?:\d{1,3})|"
        r"172\.(?:1[6-9]|2\d|3[0-1])\.(?:\d{1,3})\.(?:\d{1,3})"
        r")\b"
    ),
    "secret_token": re.compile(
        r"AKIA[0-9A-Z]{16}|"
        r"ASIA[0-9A-Z]{16}|"
        r"ghp_[A-Za-z0-9]{36}|"
        r"github_pat_[A-Za-z0-9_]{60,}|"
        r"sk-[A-Za-z0-9]{20,}|"
        r"xox[baprs]-[A-Za-z0-9-]{10,}|"
        r"AIza[0-9A-Za-z\-_]{35}"
    ),
    # Avoid shipping URLs that look like embedded plaintext credentials.
    "credential_like_url": re.compile(r"://[^/\s:@]+:[^/\s@]+@"),
    "agent_artifact": re.compile(
        r"(?i)\b(multi-agent|for claude|agents/main_agent\.md|agents\.md|claude\.md|codex)\b"
    ),
}

LOCAL_ONLY_DOC_PATTERNS = [
    "docs/plans/",
    "docs/ROADMAP.md",
    "docs/_local/",
]

TRAINING_DEBUG_SCAN_PREFIXES = (
    "retracker/training/",
    "scripts/train/",
)

# Guard against temporary debug instrumentation that is useful during incident
# triage but should not stay in long-term training code.
TRANSIENT_TRAINING_DEBUG_PATTERNS: dict[str, re.Pattern[str]] = {
    "epoch_end_probe": re.compile(r"\bEpochEndProbe\b"),
    "callback_dispatch_debug": re.compile(r"\bCallbackDispatchDBG\b"),
    "sync_point_probe": re.compile(r"(?i)\bsync[-_ ]point\b"),
    "monkey_patch_callback": re.compile(
        r"(?i)(?:callback.*monkey[-_ ]?patch|monkey[-_ ]?patch.*callback)"
    ),
    "trace_env_hook": re.compile(
        r"\bRETRACKER_(?:CALLBACK|DISPATCH|EPOCH_END)_[A-Z_]*TRACE\b"
    ),
}


def test_release_hygiene_forbidden_doc_paths_not_tracked() -> None:
    tracked = subprocess.check_output(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        text=True,
    ).splitlines()

    bad = [
        p
        for p in tracked
        if p.startswith("docs/plans/")
        or p == "docs/ROADMAP.md"
        or p.startswith("docs/_local/")
        or re.match(r"^docs/repo_bug_audit_.*\.md$", p)
    ]
    assert not bad, "\n".join(bad)


def test_release_hygiene_gitignore_contains_local_doc_rules() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    required = LOCAL_ONLY_DOC_PATTERNS + ["docs/repo_bug_audit_*.md"]
    missing = [line for line in required if line not in gitignore]
    assert not missing, "Missing .gitignore entries: " + ", ".join(missing)


def _tracked_text_files() -> list[Path]:
    rel_paths = subprocess.check_output(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        text=True,
    ).splitlines()

    files: list[Path] = []
    for rel in rel_paths:
        if rel in EXCLUDED_FILES:
            continue
        if rel.startswith("agents/"):
            continue
        if rel.startswith("docs/internal/"):
            continue
        p = REPO_ROOT / rel
        if p.suffix.lower() not in TEXT_EXTS:
            continue
        files.append(p)
    return files


def _tracked_text_files_under(prefixes: tuple[str, ...]) -> list[Path]:
    rel_paths = subprocess.check_output(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        text=True,
    ).splitlines()

    files: list[Path] = []
    for rel in rel_paths:
        if not rel.startswith(prefixes):
            continue
        p = REPO_ROOT / rel
        if p.suffix.lower() not in TEXT_EXTS:
            continue
        files.append(p)
    return files


def test_repo_open_source_hygiene() -> None:
    hits: list[str] = []

    for path in _tracked_text_files():
        rel = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8", errors="ignore")

        for lineno, line in enumerate(text.splitlines(), start=1):
            for name, pattern in PATTERNS.items():
                if pattern.search(line):
                    hits.append(f"{rel}:{lineno}: {name}: {line.strip()}")

    assert not hits, "\n".join(hits)


def test_training_code_has_no_transient_debug_artifacts() -> None:
    hits: list[str] = []

    for path in _tracked_text_files_under(TRAINING_DEBUG_SCAN_PREFIXES):
        rel = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8", errors="ignore")

        for lineno, line in enumerate(text.splitlines(), start=1):
            for name, pattern in TRANSIENT_TRAINING_DEBUG_PATTERNS.items():
                if pattern.search(line):
                    hits.append(f"{rel}:{lineno}: {name}: {line.strip()}")

    assert not hits, "\n".join(hits)
