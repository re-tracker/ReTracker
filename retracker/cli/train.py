from __future__ import annotations

import sys

from retracker.utils.rich_utils import CONSOLE


def main(argv: list[str] | None = None) -> int:
    """Entry point for `retracker train` (source checkout only)."""
    if argv is None:
        argv = sys.argv[1:]

    try:
        from retracker.training import cli as train_cli
    except ModuleNotFoundError as exc:
        # Provide a clear action for the most common case: missing optional deps.
        if exc.name and exc.name.split(".")[0] in {
            "albumentations",
            "h5py",
            "hydra",
            "hydra_core",
            "jsonargparse",
            "lightning",
            "matplotlib",
            "omegaconf",
            "pytorch_lightning",
            "tensorboard",
            "wandb",
        }:
            CONSOLE.print(
                "Missing optional dependencies for training.\n"
                "Install (from a source checkout) with: pip install -e '.[train]'",
                markup=False,
            )
            return 1
        raise

    # Delegate to the training CLI.
    #
    # IMPORTANT: keep a re-launchable sys.argv for Lightning strategies that spawn
    # subprocesses (e.g. DDP). Mutating argv[0] to include spaces breaks the
    # subprocess launcher because child ranks re-run the full command.
    old_argv = sys.argv
    try:
        # When invoked programmatically, reconstruct `retracker train ...`.
        if len(old_argv) < 2 or old_argv[1] != "train":
            script = old_argv[0] if old_argv else "retracker"
            sys.argv = [script, "train", *argv]

        train_cli.cli_main()
        return 0
    except SystemExit as exc:
        # Preserve exit code semantics from underlying CLI.
        return int(exc.code) if exc.code is not None else 0
    finally:
        sys.argv = old_argv

