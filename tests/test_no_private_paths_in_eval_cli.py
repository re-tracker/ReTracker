from pathlib import Path


def test_eval_cli_has_no_hardcoded_private_checkpoint_paths():
    # Open-source repos should not ship with checkpoint defaults pointing to a
    # developer's private filesystem.
    text = Path("retracker/evaluation/cli.py").read_text(encoding="utf-8")

    disallowed_substrings = (
        "/nas",
        "/home/",
        "/Users/",
        "/input/",
    )
    for token in disallowed_substrings:
        assert token not in text
