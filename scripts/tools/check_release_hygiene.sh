#!/usr/bin/env bash
set -euo pipefail

# Release hygiene guard:
# - blocks local-only planning/audit docs from being tracked in release branches
# - provides a deterministic preflight command for CI and manual release checks

PUBLIC_RELEASE=false

while (($# > 0)); do
  case "$1" in
    --public-release)
      PUBLIC_RELEASE=true
      ;;
    -h|--help)
      cat <<'EOF'
Usage:
  bash scripts/tools/check_release_hygiene.sh [--public-release]

Options:
  --public-release  Strict mode for public release. Fails when tracked
                    test files are detected under tests/.
EOF
      exit 0
      ;;
    *)
      echo "[release-hygiene] ERROR: unknown arg: $1" >&2
      exit 2
      ;;
  esac
  shift
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

echo "[release-hygiene] Checking tracked files for local-only docs..."

forbidden_path_regex='^(docs/plans/|docs/ROADMAP\.md$|docs/repo_bug_audit_.*\.md$|docs/_local/)'

tracked_forbidden="$(git ls-files | grep -E "${forbidden_path_regex}" || true)"
if [[ -n "${tracked_forbidden}" ]]; then
  echo "[release-hygiene] ERROR: local-only planning/audit docs are tracked:" >&2
  echo "${tracked_forbidden}" >&2
  echo "[release-hygiene] Fix: remove them from git index and keep them local." >&2
  exit 1
fi

echo "[release-hygiene] Checking .gitignore guards..."

required_patterns=(
  "docs/plans/"
  "docs/ROADMAP.md"
  "docs/repo_bug_audit_*.md"
  "docs/_local/"
)

for pattern in "${required_patterns[@]}"; do
  if ! grep -Fqx "$pattern" .gitignore; then
    echo "[release-hygiene] ERROR: missing .gitignore pattern: $pattern" >&2
    exit 1
  fi
done

echo "[release-hygiene] Checking tracked tests for release visibility..."

tracked_tests="$(git ls-files | grep -E '^tests/(.*/)?test_.*\.py$' || true)"
if [[ -n "${tracked_tests}" ]]; then
  if [[ "${PUBLIC_RELEASE}" == "true" ]]; then
    echo "[release-hygiene] ERROR: tracked tests detected in strict public mode:" >&2
    echo "${tracked_tests}" >&2
    echo "[release-hygiene] Fix: remove tests from index for public release, or run without --public-release for internal builds." >&2
    exit 1
  fi

  test_count="$(printf '%s\n' "${tracked_tests}" | sed '/^$/d' | wc -l | tr -d ' ')"
  echo "[release-hygiene] WARN: ${test_count} tracked test file(s) found." >&2
  echo "[release-hygiene] For public release, run with --public-release to enforce" >&2
  echo "[release-hygiene] test removal and block accidental exposure." >&2
fi

if [[ -d tests ]]; then
  echo "[release-hygiene] Running release-hygiene pytest checks..."
  if ! python -c "import pytest" >/dev/null 2>&1; then
    echo "[release-hygiene] ERROR: pytest is required for hygiene checks." >&2
    echo "[release-hygiene] Install with: python -m pip install pytest" >&2
    exit 1
  fi

  python -m pytest \
    tests/test_repo_open_source_hygiene.py \
    tests/test_no_private_paths_in_eval_cli.py \
    -q
else
  echo "[release-hygiene] WARN: tests/ not present; skipping pytest hygiene tests." >&2
fi

echo "[release-hygiene] OK"
