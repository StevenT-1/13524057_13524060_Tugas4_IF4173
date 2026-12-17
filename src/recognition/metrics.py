"""Section E classification and detection metrics."""

import numpy as np


def classification(results, labels):
    """Rows are true labels. The last column counts missing predictions."""
    class_count = len(labels)
    matrix = np.zeros((class_count, class_count + 1), dtype=int)
    for truth, prediction in results:
        row = labels.index(truth)
        column = class_count if prediction is None else labels.index(prediction)
        matrix[row, column] += 1

    correct = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted = matrix[:, :-1].sum(axis=0)
    # An absent class still contributes zero to the macro average.
    denominator = np.maximum(1, support + predicted)
    f1 = 2 * correct / denominator
    return matrix, f1


def detection_metrics(records, labels):
    """COCO bbox AP from saved pixel boxes, including images with no detections."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = []
    annotations = []
    detections = []

    for image_id, (name, record) in enumerate(records.items(), start=1):
        images.append({"id": image_id, "file_name": name})
        left, top, width, height = record["truth_xywh"]
        annotations.append(
            {
                "id": image_id,
                "image_id": image_id,
                "category_id": labels.index(record["truth"]),
                "bbox": [left, top, width, height],
                "area": width * height,
                "iscrowd": 0,
            }
        )
        for prediction in record["evaluation"]:
            x1, y1, x2, y2 = prediction["bbox"]
            detections.append(
                {
                    "image_id": image_id,
                    "category_id": labels.index(prediction["label"]),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": prediction["confidence"],
                }
            )

    # COCO.loadRes indexes the first detection even for an empty list.
    if not detections:
        return {"map50": 0.0, "map50_95": 0.0}

    truth = COCO()
    categories = [{"id": index, "name": name} for index, name in enumerate(labels)]
    truth.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    truth.createIndex()

    results = truth.loadRes(detections)
    evaluator = COCOeval(truth, results, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {"map50": float(evaluator.stats[1]), "map50_95": float(evaluator.stats[0])}
