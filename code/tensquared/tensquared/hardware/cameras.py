"""USB cameras through OpenCV, read on background threads so the control loop never waits.

On macOS the first use asks for camera permission for the app running Python
(Terminal, or the Claude app if the server was started from it).
"""
from __future__ import annotations

import threading
import time

import numpy as np


def _cv2():
    try:
        import cv2
    except ImportError as e:
        raise RuntimeError("OpenCV isn't installed. Run: uv pip install --python .venv/bin/python opencv-python") from e
    return cv2


def list_cameras(max_index: int = 6) -> list[dict]:
    cv2 = _cv2()
    out = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                out.append({"index": i, "width": int(frame.shape[1]), "height": int(frame.shape[0])})
        cap.release()
    return out


def square(frame_rgb: np.ndarray, size: int) -> np.ndarray:
    """Centre-crop to a square and resize (how real frames become policy inputs)."""
    from PIL import Image
    h, w = frame_rgb.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = frame_rgb[y0:y0 + s, x0:x0 + s]
    return np.asarray(Image.fromarray(crop).resize((size, size), Image.BILINEAR))


class Camera:
    def __init__(self, index: int, width: int = 640, height: int = 480):
        cv2 = _cv2()
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Camera {index} didn't open. Check it's plugged in and the app has camera permission.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.index = index
        self._frame: np.ndarray | None = None
        self._time = 0.0
        self._stop = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        t0 = time.time()
        while self._frame is None and time.time() - t0 < 5:
            time.sleep(0.02)
        if self._frame is None:
            self.close()
            raise RuntimeError(f"Camera {index} opened but sent no frames.")

    def _loop(self):
        cv2 = _cv2()
        while not self._stop:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    self._time = time.time()
            else:
                time.sleep(0.01)

    def latest(self) -> np.ndarray:
        with self._lock:
            if self._frame is None or time.time() - self._time > 1.0:
                raise RuntimeError(f"Camera {self.index} stopped sending frames")
            return self._frame.copy()

    def close(self):
        self._stop = True
        self._thread.join(timeout=1)
        self.cap.release()
