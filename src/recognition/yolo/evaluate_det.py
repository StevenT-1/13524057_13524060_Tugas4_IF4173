"""Standard Ultralytics box evaluation, independent of classification thresholds."""

from recognition import PROJECT_ROOT
from recognition.dataset import PER_CLASS

from .dataset import resolved_yaml


def evaluate_detection(model, task, split):
    settings = {
        "split": {"valid": "val", "test": "test"}[split],
        "device": "cpu",
        "imgsz": 640,
        "batch": 16,
        "conf": 0.001,
        "iou": 0.7,
        "max_det": 300,
    }
    result = model.val(
        data=str(resolved_yaml(task, include_test=split == "test")),
        project=str(PROJECT_ROOT / "runs"), name=f"{task}_{split}",
        plots=False, verbose=False, workers=0, exist_ok=True, **settings,
    )
    if not (result.nt_per_class == PER_CLASS[task][split]).all():
        raise ValueError("Unexpected detection target counts")
    return {
        "task": task, "split": split, "settings": settings,
        "map50": float(result.box.map50), "map50_95": float(result.box.map),
    }
