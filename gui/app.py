import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from yolo_od.inference import draw, load_model, predict


def run_yolo(task, image):
    """Returns (output image, result text, time in ms)."""
    load_model(task)  # loading is not part of the measured time
    result = predict(task, image)
    found = result["detections"]
    text = ", ".join(f"{d['label']} ({d['confidence']:.2f})" for d in found)
    return draw(image, found), text or "No detection", result["time_ms"]


METHODS = {"YOLO": run_yolo}
TASKS = {"Rock-paper-scissors": "rps", "Playing cards": "cards"}


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Object Recognition")
        self.image = None
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="Open image", command=self.open_image).pack(side="left")
        self.task = ttk.Combobox(bar, values=list(TASKS), state="readonly")
        self.method = ttk.Combobox(bar, values=list(METHODS), state="readonly")
        for box in (self.task, self.method):
            box.current(0)
            box.pack(side="left", padx=4)
        ttk.Button(bar, text="Recognize", command=self.recognize).pack(side="left")
        self.status = ttk.Label(self, padding=8)
        self.status.pack(fill="x")
        panels = ttk.Frame(self, padding=8)
        panels.pack()
        self.input_view = ttk.Label(panels)
        self.output_view = ttk.Label(panels)
        self.input_view.pack(side="left", padx=4)
        self.output_view.pack(side="left", padx=4)

    def show(self, widget, image):
        picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        picture.thumbnail((480, 480))
        widget.photo = ImageTk.PhotoImage(picture)
        widget.configure(image=widget.photo)

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not path:
            return
        self.image = cv2.imread(path)
        if self.image is None:
            messagebox.showerror("Error", "Cannot read this image.")
            return
        self.show(self.input_view, self.image)
        self.output_view.configure(image="")
        self.status.configure(text="")

    def recognize(self):
        if self.image is None:
            messagebox.showinfo("No image", "Open an image first.")
            return
        try:
            output, text, ms = METHODS[self.method.get()](TASKS[self.task.get()], self.image)
        except Exception as error:
            messagebox.showerror("Error", str(error))
            return
        self.show(self.output_view, output)
        self.status.configure(text=f"Result: {text}    Time: {ms:.1f} ms")


if __name__ == "__main__":
    App().mainloop()
