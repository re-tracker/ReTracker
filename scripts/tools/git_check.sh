#!/usr/bin/env bash
set -euo pipefail

# Fail fast when the repository has uncommitted changes.
# Useful in automation scripts that require a clean workspace.

current_sha="$(git rev-parse --short HEAD)"
uncommitted_changes="$(git status --porcelain)"

echo "SHA: ${current_sha}"
if [[ -n "${uncommitted_changes}" ]]; then
  echo "Error: uncommitted changes detected:" >&2
  echo "${uncommitted_changes}" >&2
  exit 1
fi

echo "Workspace is clean."
