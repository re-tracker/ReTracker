# Tests

ReTracker uses `pytest`. Test configuration (markers, default options) lives in
`pyproject.toml` under `[tool.pytest.ini_options]`.

## Install

Install development dependencies (includes `pytest` and `ruff`):

```bash
python -m pip install -e ".[dev]"
```

## Run

Run the full suite:

```bash
pytest tests/
```

Common filters:

```bash
# Skip slow tests
pytest tests/ -m "not slow"

# Skip GPU-only tests
pytest tests/ -m "not gpu"

# Skip both
pytest tests/ -m "not slow and not gpu"
```

## Notes

- Some tests require core runtime deps (e.g. `torch`, `torchvision`, `einops`, `opencv-python`).
  If you see import errors, make sure you installed the package dependencies via
  `pip install -e .` (or a compatible wheel).
