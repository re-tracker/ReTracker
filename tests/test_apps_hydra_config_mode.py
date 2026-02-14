from __future__ import annotations

import importlib.util
import subprocess
import sys


def _hydra_installed() -> bool:
    return importlib.util.find_spec("hydra") is not None


def _run_apps_cmd(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "retracker", "apps", *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _assert_hydra_result(result: subprocess.CompletedProcess[str]) -> None:
    if _hydra_installed():
        assert result.returncode == 0, result.stderr or result.stdout
    else:
        combined = f"{result.stdout}\n{result.stderr}".lower()
        assert result.returncode == 1
        assert "hydra-core" in combined


def test_tracking_hydra_config_print_mode() -> None:
    result = _run_apps_cmd("tracking", "--config-name", "tracking_fast", "--print-config")
    _assert_hydra_result(result)

    if _hydra_installed():
        assert "video:" in result.stdout
        assert "model:" in result.stdout


def test_streaming_hydra_config_print_mode() -> None:
    result = _run_apps_cmd("streaming", "--config-name", "streaming_fast", "--print-config")
    _assert_hydra_result(result)

    if _hydra_installed():
        assert "source:" in result.stdout
        assert "processing:" in result.stdout


def test_samv2_joint_hydra_config_print_mode() -> None:
    result = _run_apps_cmd("samv2_joint", "--config-name", "samv2_joint_example", "--print-config")
    _assert_hydra_result(result)

    if _hydra_installed():
        assert "sam2:" in result.stdout
        assert "fusion:" in result.stdout
