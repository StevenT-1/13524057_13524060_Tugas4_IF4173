"""Inspect one image with a fitted classical model."""

import argparse
from pathlib import Path

import cv2 as cv

from recognition.classical.cards import CardRecognizer
from recognition.classical.rps import RPSRecognizer
from recognition.common import Recognizer
from recognition.dataset import read_image


def inspect_image(path, output, recognizer: Recognizer):
    """Export the input and only the views available for this prediction."""
    image = read_image(path)
    result = recognizer.predict(image, include_intermediates=output is not None)

    print(path.name, result.label)
    if output is None:
        return
    output.mkdir(parents=True)
    views = {"input": image, **result.intermediates}
    for name, view in views.items():
        destination = output / f"{name}.png"
        if not cv.imwrite(str(destination), view):
            raise OSError(f"Cannot write {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["rps", "cards"])
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, help="write views to a new folder")
    args = parser.parse_args()
    model = RPSRecognizer() if args.task == "rps" else CardRecognizer()
    inspect_image(args.image, args.output, model)
