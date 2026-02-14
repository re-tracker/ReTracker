#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

REF="HEAD"
OUT_DIR="${REPO_ROOT}/.release/public_snapshot"
EXCLUDE_FILE="${SCRIPT_DIR}/public_exclude_paths.txt"
FORBIDDEN_FILE="${SCRIPT_DIR}/public_forbidden_patterns.txt"
PUBLIC_GITIGNORE_TEMPLATE="${SCRIPT_DIR}/public_gitignore"
PUBLIC_CI_TEMPLATE="${SCRIPT_DIR}/public_ci.yml"
PUSH_REMOTE=""
PUSH_URL=""
PUSH_BRANCH="main"

usage() {
  cat <<'USAGE'
Build a sanitized public snapshot from the private repository.

Usage:
  bash scripts/release/build_public_snapshot.sh [options]

Options:
  --ref <git-ref>             Source git ref (default: HEAD)
  --out-dir <path>            Output directory (default: .release/public_snapshot)
  --exclude-file <path>       Path-exclude manifest
  --forbidden-file <path>     Forbidden-pattern manifest
  --push-remote <name>        Push snapshot to a remote from current repo
  --push-url <url>            Push snapshot to a specific remote URL
  --push-branch <branch>      Destination branch when pushing (default: main)
  -h, --help                  Show help

Notes:
  - Snapshot is built from git archive of <ref>, not working-tree files.
  - Pushing uses a fresh one-commit snapshot and force-pushes destination branch.
USAGE
}

while (($# > 0)); do
  case "$1" in
    --ref)
      REF="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --exclude-file)
      EXCLUDE_FILE="$2"
      shift 2
      ;;
    --forbidden-file)
      FORBIDDEN_FILE="$2"
      shift 2
      ;;
    --push-remote)
      PUSH_REMOTE="$2"
      shift 2
      ;;
    --push-url)
      PUSH_URL="$2"
      shift 2
      ;;
    --push-branch)
      PUSH_BRANCH="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[public-release] ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -n "${PUSH_REMOTE}" && -n "${PUSH_URL}" ]]; then
  echo "[public-release] ERROR: use either --push-remote or --push-url, not both." >&2
  exit 2
fi

if [[ ! -f "${EXCLUDE_FILE}" ]]; then
  echo "[public-release] ERROR: exclude manifest not found: ${EXCLUDE_FILE}" >&2
  exit 1
fi

if [[ ! -f "${FORBIDDEN_FILE}" ]]; then
  echo "[public-release] ERROR: forbidden-pattern manifest not found: ${FORBIDDEN_FILE}" >&2
  exit 1
fi

if ! command -v rg >/dev/null 2>&1; then
  echo "[public-release] ERROR: ripgrep (rg) is required." >&2
  exit 1
fi

cd "${REPO_ROOT}"

if [[ -n "$(git status --porcelain || true)" ]]; then
  echo "[public-release] WARN: working tree is dirty; snapshot still uses ref ${REF}." >&2
fi

mkdir -p "$(dirname "${OUT_DIR}")"
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

echo "[public-release] Exporting ref ${REF} to ${OUT_DIR}..."
git archive --format=tar "${REF}" | tar -xf - -C "${OUT_DIR}"

remove_pattern() {
  local pattern="$1"
  local matches=()

  shopt -s nullglob dotglob globstar
  matches=("${OUT_DIR}"/${pattern})
  shopt -u nullglob dotglob globstar

  for match in "${matches[@]}"; do
    rm -rf "${match}"
  done
}

echo "[public-release] Pruning internal-only paths..."
while IFS= read -r raw || [[ -n "${raw}" ]]; do
  [[ -z "${raw}" || "${raw}" == \#* ]] && continue
  remove_pattern "${raw}"
done < "${EXCLUDE_FILE}"

if [[ -f "${PUBLIC_GITIGNORE_TEMPLATE}" ]]; then
  echo "[public-release] Replacing .gitignore with public template..."
  cp "${PUBLIC_GITIGNORE_TEMPLATE}" "${OUT_DIR}/.gitignore"
fi

if [[ -f "${PUBLIC_CI_TEMPLATE}" ]]; then
  echo "[public-release] Replacing CI workflow with public template..."
  mkdir -p "${OUT_DIR}/.github/workflows"
  cp "${PUBLIC_CI_TEMPLATE}" "${OUT_DIR}/.github/workflows/ci.yml"
fi

strip_private_blocks_in_file() {
  local file="$1"
  local tmp="${file}.tmp.public"

  if ! rg -q "^[[:space:]]*(#|<!--)?[[:space:]]*PRIVATE-ONLY-(START|END)" "${file}"; then
    return 0
  fi

  awk '
    /^[[:space:]]*(#|<!--)?[[:space:]]*PRIVATE-ONLY-START([[:space:]]*-->)?[[:space:]]*$/ {depth += 1; next}
    /^[[:space:]]*(#|<!--)?[[:space:]]*PRIVATE-ONLY-END([[:space:]]*-->)?[[:space:]]*$/ {
      if (depth == 0) {
        print "Unbalanced PRIVATE-ONLY-END" > "/dev/stderr"
        exit 20
      }
      depth -= 1
      next
    }
    depth == 0 {print}
    END {
      if (depth > 0) {
        print "Unbalanced PRIVATE-ONLY-START" > "/dev/stderr"
        exit 21
      }
    }
  ' "${file}" > "${tmp}"

  mv "${tmp}" "${file}"
}

echo "[public-release] Stripping PRIVATE-ONLY blocks..."
while IFS= read -r -d '' file; do
  strip_private_blocks_in_file "${file}"
done < <(find "${OUT_DIR}" -type f \
  \( -name "*.md" -o -name "*.py" -o -name "*.sh" -o -name "*.bash" -o -name "*.zsh" \
     -o -name "*.yaml" -o -name "*.yml" -o -name "*.toml" -o -name "*.txt" -o -name ".gitignore" \) \
  -print0)

echo "[public-release] Verifying excluded paths are gone..."
while IFS= read -r raw || [[ -n "${raw}" ]]; do
  [[ -z "${raw}" || "${raw}" == \#* ]] && continue
  normalized="${raw%/}"
  if [[ "${normalized}" == *[\*\?\[]* ]]; then
    shopt -s nullglob dotglob globstar
    left=("${OUT_DIR}"/${normalized})
    shopt -u nullglob dotglob globstar
    if (( ${#left[@]} > 0 )); then
      echo "[public-release] ERROR: excluded path still exists: ${raw}" >&2
      exit 1
    fi
  else
    if [[ -e "${OUT_DIR}/${normalized}" ]]; then
      echo "[public-release] ERROR: excluded path still exists: ${raw}" >&2
      exit 1
    fi
  fi
done < "${EXCLUDE_FILE}"

echo "[public-release] Scanning forbidden tokens in README/.gitignore/tests..."
forbidden_hits=""
while IFS= read -r pattern || [[ -n "${pattern}" ]]; do
  [[ -z "${pattern}" || "${pattern}" == \#* ]] && continue
  current_hits="$(
    rg -n --pcre2 \
      --glob '**/README*.md' \
      --glob '**/.gitignore' \
      --glob 'tests/**' \
      -e "${pattern}" "${OUT_DIR}" || true
  )"
  if [[ -n "${current_hits}" ]]; then
    forbidden_hits+=$'\n'
    forbidden_hits+="pattern: ${pattern}"
    forbidden_hits+=$'\n'
    forbidden_hits+="${current_hits}"
    forbidden_hits+=$'\n'
  fi
done < "${FORBIDDEN_FILE}"

if [[ -n "${forbidden_hits}" ]]; then
  echo "[public-release] ERROR: forbidden tokens detected in public snapshot:" >&2
  echo "${forbidden_hits}" >&2
  exit 1
fi

echo "[public-release] Snapshot ready: ${OUT_DIR}"

if [[ -n "${PUSH_REMOTE}" || -n "${PUSH_URL}" ]]; then
  if [[ -n "${PUSH_REMOTE}" ]]; then
    PUSH_URL="$(git remote get-url "${PUSH_REMOTE}")"
  fi

  echo "[public-release] Initializing throwaway git repo for push..."
  git -C "${OUT_DIR}" init -q
  git -C "${OUT_DIR}" checkout -q -B "${PUSH_BRANCH}"
  git -C "${OUT_DIR}" add -A

  if git -C "${OUT_DIR}" diff --cached --quiet; then
    echo "[public-release] ERROR: snapshot has no tracked files to commit." >&2
    exit 1
  fi

  git -C "${OUT_DIR}" \
    -c user.name="${GIT_AUTHOR_NAME:-public-release-bot}" \
    -c user.email="${GIT_AUTHOR_EMAIL:-public-release-bot@localhost}" \
    commit -q -m "release: public snapshot from ${REF}"

  git -C "${OUT_DIR}" remote add origin "${PUSH_URL}"
  echo "[public-release] Force-pushing snapshot to ${PUSH_URL} (${PUSH_BRANCH})..."
  git -C "${OUT_DIR}" push --force origin "${PUSH_BRANCH}"
fi

echo "[public-release] Done."
