import tkinter as tk
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns
from tkinter import filedialog, messagebox, ttk

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

from recognition.common import RecognitionResult, Recognizer
from recognition.dataset import read_image
from recognition.realtime import results_path, load_yolo, run_source

TASKS = {"Rock-paper-scissors": "rps", "Playing cards": "cards"}
METHODS = ("Classical", "YOLO")
PANEL_PX = 300
COLUMNS = 3

# Readable captions for the views the classical recognizers produce.
VIEW_TITLES = {
    "grayscale": "Grayscale",
    "hog": "HOG visualization",
    "paper": "Paper mask",
    "outline": "Card outline",
    "rectified": "Rectified card",
}


@dataclass
class Analysis:
    """What the window shows for one image."""

    result: RecognitionResult
    views: dict[str, np.ndarray] = field(default_factory=dict)
    milliseconds: float = 0.0


@lru_cache(maxsize=None)
def load_recognizer(task: str, method: str) -> Recognizer:
    """Load fitted artifacts once. Loading time is never part of the result."""
    if method == "Classical":
        from recognition.classical.cards import CardRecognizer
        from recognition.classical.rps import RPSRecognizer

        return RPSRecognizer() if task == "rps" else CardRecognizer()

    from recognition.dataset import LABELS
    from recognition.yolo.recognizer import YoloRecognizer

    return YoloRecognizer(task, LABELS[task])


_warmed: set[tuple[str, str]] = set()


def analyze(task: str, method: str, image: np.ndarray) -> Analysis:
    recognizer = load_recognizer(task, method)
    if (task, method) not in _warmed:
        recognizer.predict(image)  # Untimed warm-up, as in evaluate.py.
        _warmed.add((task, method))

    start = perf_counter_ns()
    result = recognizer.predict(image)
    milliseconds = (perf_counter_ns() - start) / 1_000_000

    shown = recognizer.predict(image, include_intermediates=True)
    return Analysis(result, shown.intermediates, milliseconds)


def draw_detections(image: np.ndarray, result: RecognitionResult) -> np.ndarray:
    out = image.copy()
    scale = max(image.shape[:2]) / 640
    thickness = max(2, round(2 * scale))
    for prediction in result.predictions:
        if prediction.bbox is None:
            continue
        x1, y1, x2, y2 = (round(v) for v in prediction.bbox)
        text = prediction.label
        if prediction.confidence is not None:
            text += f" {prediction.confidence:.2f}"
        cv.rectangle(out, (x1, y1), (x2, y2), (0, 160, 0), thickness)
        cv.putText(
            out,
            text,
            (x1, max(y1 - 6, 16)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.6 * max(scale, 1),
            (0, 160, 0),
            thickness,
        )
    return out


def summary(analysis: Analysis) -> str:
    predictions = analysis.result.predictions
    if not predictions:
        text = "No recognition"
    else:
        top = predictions[0]  # Highest confidence first.
        text = top.label
        if top.confidence is not None:
            text += f" ({top.confidence:.2f})"
        if len(predictions) > 1:
            text += f"  +{len(predictions) - 1} more boxes"
    return f"Result: {text}      Time: {analysis.milliseconds:.1f} ms"


def to_photo(image: np.ndarray) -> ImageTk.PhotoImage:
    if image.ndim == 2:
        rgb = cv.cvtColor(image, cv.COLOR_GRAY2RGB)
    else:
        rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    picture = Image.fromarray(rgb)
    picture.thumbnail((PANEL_PX, PANEL_PX))
    return ImageTk.PhotoImage(picture)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Object Recognition")
        self.image: np.ndarray | None = None
        self.photos: list[ImageTk.PhotoImage] = []  # Tk drops unreferenced images.

        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="Task").pack(side="left")
        self.task = ttk.Combobox(bar, values=list(TASKS), state="readonly", width=20)
        self.task.current(0)
        self.task.pack(side="left", padx=(4, 8))

        static_image = ttk.LabelFrame(bar, text="Static image", padding=4)
        static_image.pack(side="left", padx=(0, 8))
        ttk.Button(static_image, text="Open image", command=self.open_image).pack(side="left")
        self.method = ttk.Combobox(static_image, values=METHODS, state="readonly", width=10)
        self.method.current(0)
        self.method.pack(side="left", padx=4)
        ttk.Button(static_image, text="Recognize", command=self.recognize).pack(side="left")

        live = ttk.LabelFrame(bar, text="Real-time YOLO", padding=4)
        live.pack(side="left")
        ttk.Button(live, text="Live camera", command=self.live).pack(side="left")
        ttk.Button(live, text="Open video", command=self.open_video).pack(side="left", padx=4)
        self.save_results = tk.BooleanVar(value=False)
        ttk.Checkbutton(live, text="Save results", variable=self.save_results).pack(side="left")

        self.status = ttk.Label(self, padding=(8, 0), font=("TkDefaultFont", 11, "bold"),
                                wraplength=COLUMNS * PANEL_PX)
        self.status.pack(fill="x")
        self.panels = ttk.Frame(self, padding=8)
        self.panels.pack()

    def show_panels(self, views: dict[str, np.ndarray]):
        for child in self.panels.winfo_children():
            child.destroy()
        self.photos.clear()
        for index, (title, view) in enumerate(views.items()):
            cell = ttk.Frame(self.panels, padding=4)
            cell.grid(row=index // COLUMNS, column=index % COLUMNS)
            photo = to_photo(view)
            self.photos.append(photo)
            ttk.Label(cell, text=title).pack()
            ttk.Label(cell, image=photo).pack()

    def open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not path:
            return
        try:
            self.image = read_image(path)
        except ValueError as error:
            messagebox.showerror("Error", str(error))
            return
        self.status.configure(text="")
        self.show_panels({"Input": self.image})

    def recognize(self):
        if self.image is None:
            messagebox.showinfo("No image", "Open an image first.")
            return
        method = self.method.get()
        self.status.configure(text="Working...")
        self.update_idletasks()
        try:
            analysis = analyze(TASKS[self.task.get()], method, self.image)
        except Exception as error:  # Missing artifacts or bad input.
            self.status.configure(text="")
            messagebox.showerror("Error", f"{type(error).__name__}: {error}")
            return

        views = {"Input": self.image}
        if method == "YOLO":
            views["Detections"] = draw_detections(self.image, analysis.result)
        else:
            for name, view in analysis.views.items():
                views[VIEW_TITLES.get(name, name)] = view
        self.show_panels(views)
        self.status.configure(text=summary(analysis))

    def open_video(self):
        path = filedialog.askopenfilename(
            title="Open video for YOLO",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"), ("All files", "*.*")],
        )
        if path:
            self.live(Path(path))

    def live(self, source: int | Path = 0):
        task = TASKS[self.task.get()]
        output = results_path(task, source) if self.save_results.get() else None
        self.status.configure(text="Loading YOLO... Press Q or Esc in the preview to return.")
        self.update_idletasks()
        try:
            recognizer = load_yolo(task)
            run_source(recognizer, source, output=output)
        except Exception as error:  # No camera, missing weights, ...
            self.status.configure(text="")
            messagebox.showerror("Error", f"{type(error).__name__}: {error}")
        else:
            self.status.configure(text=f"Results saved in {output}" if output else "")


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
