# Contributing

Thanks for your interest in contributing to ReTracker!

Please follow our community standards in `CODE_OF_CONDUCT.md`.

## Development setup

```bash
git clone https://github.com/re-tracker/ReTracker.git
cd ReTracker

# Create/activate your environment (example: conda)
conda env create -f environment.yaml
conda activate retracker_env

# Editable install + dev tools
python -m pip install -e ".[dev]"
```

Optional:

```bash
# Optional: initialize git submodules (third-party integrations)
git submodule update --init --recursive

# Runnable apps (streaming UI / extra IO backends)
python -m pip install -e ".[apps]"

# Training / evaluation dependencies
python -m pip install -e ".[train]"
python -m pip install -e ".[eval]"
```

## Code style

We use Ruff for linting and formatting.

```bash
ruff format retracker tests
ruff check retracker tests
```

## Tests

```bash
pytest tests/ -q
```

## Pull requests

- Keep changes focused and easy to review.
- Add/adjust tests for behavior changes.
- Update documentation when you change user-facing CLI or scripts.
- Prefer backwards-compatible changes; if deprecating behavior, add clear warnings.
