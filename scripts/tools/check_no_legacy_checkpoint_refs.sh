#!/usr/bin/env bash
set -euo pipefail

# Guard script to prevent re-introducing legacy public checkpoint links/names
# in docs/examples. This script intentionally ignores a tiny allowlist for
# backward-compatibility paths.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

if ! command -v rg >/dev/null 2>&1; then
  echo "[Error] ripgrep (rg) is required." >&2
  exit 2
fi

scan_targets=(
  README.md
  docs
  scripts
  retracker
  configs
  experiments
  tests
)

common_globs=(
  "--glob=!third_party/**"
  "--glob=!scripts/tools/check_no_legacy_checkpoint_refs.sh"
  "--glob=!tests/test_no_legacy_checkpoint_refs.py"
)

patterns=(
  "1BfCBAwj_jJLdI4wwforleTXEUS5NsDOq"
  "1KxXcJeDw1O7FdbhVayXL_1ZKyodI0p7D"
  "retracker_light_b1\\.7\\.ckpt"
)

status=0

for pat in "${patterns[@]}"; do
  if rg -n "${pat}" "${common_globs[@]}" "${scan_targets[@]}"; then
    echo "[Fail] Found forbidden legacy checkpoint reference: ${pat}" >&2
    status=1
  fi
done

# For full-model legacy name, allow a tiny compatibility surface only.
allowed_retracker_b17=(
  "scripts/train/train_stage4_remote_offline24.sh"
  "scripts/evaluation/README.md"
)

tmp_hits="$(mktemp)"
trap 'rm -f "${tmp_hits}"' EXIT

rg -n "retracker_b1\\.7\\.ckpt" "${common_globs[@]}" "${scan_targets[@]}" >"${tmp_hits}" || true

while IFS= read -r line; do
  [[ -z "${line}" ]] && continue
  file="${line%%:*}"
  file="${file#./}"

  allowed=0
  for keep in "${allowed_retracker_b17[@]}"; do
    if [[ "${file}" == "${keep}" ]]; then
      allowed=1
      break
    fi
  done

  if [[ "${allowed}" != "1" ]]; then
    echo "${line}"
    status=1
  fi
done <"${tmp_hits}"

if [[ "${status}" != "0" ]]; then
  echo "[Fail] Found unexpected retracker_b1.7.ckpt references." >&2
  exit 1
fi

echo "[OK] No forbidden legacy checkpoint references found."
