# Extensions / Plugins

This directory contains optional extensions and third-party integrations for the ReTracker project.

## Structure

```
extensions/
├── README.md           # This file
└── .gitkeep
```

## Available Extensions

### samv2

Meta SAMv2 (SAM2) optional integration.

- Location: `third_party/extensions/samv2/`
- Setup:
  - `bash third_party/extensions/samv2/setup.sh`
  - `bash third_party/extensions/samv2/setup_env.sh`

---

## Adding New Extensions

To add a new extension:

1. Create a subdirectory: `extensions/<extension_name>/`
2. Add a `README.md` explaining the extension
3. Add a `setup.sh` script for installation
4. Update this file with the extension information
5. Add to `.gitignore` if it includes large files or cloned repos

---

## Best Practices

1. **Keep extensions independent**: Each extension should be self-contained
2. **Document dependencies**: Clearly state requirements in extension README
3. **Provide setup scripts**: Automate installation when possible
4. **Use .gitignore**: Don't commit large third-party code
5. **Version tracking**: Document which versions are tested/compatible

---

## Maintenance

Extensions are optional and maintained separately from the core codebase.
See individual extension READMEs for update instructions.

## Third-Party Versioning Policy

Use a **hybrid strategy**:

1. **Git submodule** (recommended) for dependencies that are imported directly by core code and must stay pinned in CI/release builds.
2. **Setup scripts + pinned commit** for optional integrations that are large or rarely used (for example `extensions/samv2`).

Current repository state:
- Core third-party submodule(s) are tracked in `.gitmodules`.
- Optional extensions under `third_party/extensions/` are installed on demand via their own `setup.sh` scripts.

This keeps the default clone lightweight while preserving reproducibility for critical dependencies.
