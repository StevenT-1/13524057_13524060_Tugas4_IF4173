"""Object recognition for gestures and playing cards."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def results_dir(task, method):
    """Location of the official test results for one recognition method."""
    return PROJECT_ROOT / "results" / task / method
