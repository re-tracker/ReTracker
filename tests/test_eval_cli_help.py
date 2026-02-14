from __future__ import annotations

import subprocess
import sys


def test_eval_cli_help_works_from_source_checkout() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "retracker", "eval", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Powered by Hydra" in result.stdout
