# Private-to-Public Release Workflow

This repository is the **private development source of truth**.
You can keep internal documents, agent notes, and operational files here.

Public release is generated from a sanitized snapshot, not by directly pushing
private branches.

## Why this workflow

- Prevent private operational details from leaking in public history.
- Allow internal docs/scripts for agents and maintainers in private repo.
- Make release reproducible with one script and clear manifests.

## Internal-only conventions

- Internal docs: `docs/internal/`
- Agent coordination: `agents/`, `AGENTS.md`, `CLAUDE.md`
- Local runtime configs: `.claude/`, `local/`
- Private tests: `tests/` (for this workflow)
- Internal compatibility scaffolding: `retracker/contracts/` (if private-only)

These are removed by release script according to
`scripts/release/public_exclude_paths.txt`.

## Release command

```bash
# Build a sanitized snapshot from current HEAD
bash scripts/release/build_public_snapshot.sh --ref HEAD

# Optional: push directly to public remote branch
bash scripts/release/build_public_snapshot.sh \
  --ref HEAD \
  --push-remote public \
  --push-branch main
```

Output defaults to `.release/public_snapshot/`.

## What the script does

1. Exports tracked files from `git archive <ref>`.
2. Removes internal paths from `public_exclude_paths.txt`.
3. Replaces `.gitignore` and CI workflow with public templates.
4. Strips `PRIVATE-ONLY-START/END` blocks from text files.
5. Scans README/.gitignore/tests view for forbidden tokens from
   `public_forbidden_patterns.txt`.
6. Optionally force-pushes a one-commit public snapshot.

## Public safety checklist

- Confirm snapshot tree under `.release/public_snapshot/`.
- Ensure no `agent/claude/codex` terms remain in README/.gitignore/tests.
- Ensure internal docs and tests are absent.
- Tag/release from sanitized public repo only.

## Maintenance

When new private-only files are introduced, append path globs to:

- `scripts/release/public_exclude_paths.txt`

When new sensitive keywords appear, append PCRE patterns to:

- `scripts/release/public_forbidden_patterns.txt`
