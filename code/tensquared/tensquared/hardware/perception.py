"""Camera perception for the real arm: where is the block, and where is the target, in the robot frame.

The LLM controller reads object and target positions as text (cm, robot base frame). In simulation
those come from privileged state; on the real arm they come from here:

  1. Colour segmentation (OpenCV HSV threshold, largest blob) finds the block and the target in a
     frame from one fixed camera that sees the table from above or at an angle.
  2. A homography maps the blob's pixel centre to table (x, y) in cm. It is fitted by placing the
     real block at 4+ known positions (`perception_tool calibrate`), so the parallax of a block with
     height is absorbed into the fit. z is then the block's half height (it rests on the table) and
     0 for the flat target.

Any small, solid, brightly coloured block works; its colour is sampled from the camera with
`perception_tool tune`, so it doesn't need to be the sim's 3 cm red cube. Avoid colours that also
appear on the arm or the table.

Settings live in workspace/robot/perception.json. Nothing here needs a GPU or a network.
"""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

# HSV ranges in OpenCV units (H 0..180, S and V 0..255). Red wraps around 0, so it has two ranges.
PRESETS: dict[str, list[list[list[int]]]] = {
    "red": [[[0, 120, 70], [8, 255, 255]], [[170, 120, 70], [180, 255, 255]]],
    "orange": [[[9, 130, 100], [20, 255, 255]]],
    "yellow": [[[21, 100, 100], [34, 255, 255]]],
    "green": [[[38, 70, 50], [85, 255, 255]]],
    "blue": [[[95, 120, 50], [128, 255, 255]]],
    "purple": [[[129, 70, 50], [160, 255, 255]]],
}

# Robot-frame positions (cm) of the crosshairs on the printable mat (`perception_tool mat`).
MAT_EDGE_X = 8.0                    # the mat's near edge sits this far in front of the pan axis
MAT_POINTS = [(12.0, -7.0), (12.0, 7.0), (20.0, -7.0), (20.0, 7.0), (28.0, -7.0), (28.0, 7.0),
              (16.0, 0.0), (24.0, 0.0)]


def _cv2():
    try:
        import cv2
    except ImportError as e:
        raise RuntimeError("OpenCV isn't installed. Run: .venv/bin/pip install opencv-python") from e
    return cv2


@dataclass
class PerceptionConfig:
    camera: int = 0
    size: list[int] = field(default_factory=lambda: [640, 480])
    object_color: list = field(default_factory=lambda: PRESETS["red"])
    target_color: list = field(default_factory=lambda: PRESETS["green"])
    object_height_cm: float = 3.0           # height of the block; reported z is half of it
    min_area_px: int = 120
    homography: list | None = None          # 3x3, pixel -> table (x, y) cm, fitted with the block
    target_homography: list | None = None   # optional, fitted with the flat target; else `homography`
    calib_points: list = field(default_factory=list)
    calib_rms_cm: float | None = None

    @staticmethod
    def path():
        from .. import paths
        return paths.robot_dir() / "perception.json"

    @classmethod
    def load(cls) -> "PerceptionConfig":
        p = cls.path()
        if not p.exists():
            return cls()
        raw = json.loads(p.read_text())
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    def save(self):
        self.path().write_text(json.dumps(asdict(self), indent=2))

    @property
    def calibrated(self) -> bool:
        return self.homography is not None


# ------------------------------------------------------------------ detection
def color_mask(frame_rgb: np.ndarray, ranges) -> np.ndarray:
    cv2 = _cv2()
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    k = np.ones((5, 5), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)


def find_blob(frame_rgb: np.ndarray, ranges, min_area: int = 120) -> dict | None:
    """Largest blob of this colour: pixel centre, area and bounding box, or None."""
    cv2 = _cv2()
    m = color_mask(frame_rgb, ranges)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = max(contours, key=cv2.contourArea, default=None)
    if best is None or cv2.contourArea(best) < min_area:
        return None
    mo = cv2.moments(best)
    return {"px": (mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]), "area": float(cv2.contourArea(best)),
            "bbox": [int(v) for v in cv2.boundingRect(best)]}


def sample_color(frame_rgb: np.ndarray, u: int, v: int, r: int = 6) -> list:
    """HSV ranges around the colour at pixel (u, v), for a block whose colour has no preset."""
    cv2 = _cv2()
    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    patch = hsv[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1].reshape(-1, 3).astype(int)
    h, s, val = (int(x) for x in np.median(patch, axis=0))
    dh = 9
    s_lo, v_lo = max(60, s - 70), max(40, val - 90)
    lo, hi = h - dh, h + dh
    if lo < 0:
        return [[[0, s_lo, v_lo], [hi, 255, 255]], [[180 + lo, s_lo, v_lo], [180, 255, 255]]]
    if hi > 180:
        return [[[lo, s_lo, v_lo], [180, 255, 255]], [[0, s_lo, v_lo], [hi - 180, 255, 255]]]
    return [[[lo, s_lo, v_lo], [hi, 255, 255]]]


# ------------------------------------------------------------------ pixel -> robot frame
def pixel_to_table(H, uv) -> np.ndarray:
    p = np.asarray(H, float) @ np.array([uv[0], uv[1], 1.0])
    return p[:2] / p[2]


def fit_homography(px, cm) -> tuple[np.ndarray, list[float], float]:
    """Fit pixel -> table cm from 4+ point pairs. Returns (H, per-point error cm, rms cm)."""
    cv2 = _cv2()
    px, cm = np.asarray(px, np.float64), np.asarray(cm, np.float64)
    if len(px) < 4:
        raise ValueError("need at least 4 calibration points")
    H, _ = cv2.findHomography(px, cm, 0)
    if H is None:
        raise ValueError("homography fit failed: are the points spread out (not all on one line)?")
    err = [float(np.linalg.norm(pixel_to_table(H, p) - c)) for p, c in zip(px, cm)]
    return H, err, float(np.sqrt(np.mean(np.square(err))))


# ------------------------------------------------------------------ tracking over frames
class Perceiver:
    """Detect the block and the target in each frame; report median positions over the last half second."""

    def __init__(self, cfg: PerceptionConfig, window_s: float = 0.5):
        if not cfg.calibrated:
            raise RuntimeError("Perception isn't calibrated. Run: python -m tensquared.hardware.perception_tool calibrate")
        self.cfg, self.window = cfg, window_s
        self.hist: dict[str, deque] = {"object": deque(maxlen=60), "target": deque(maxlen=60)}
        self.last: dict[str, dict | None] = {"object": None, "target": None}

    def detect(self, frame_rgb: np.ndarray) -> dict[str, dict | None]:
        c = self.cfg
        out = {}
        for name, ranges, H, z in (("object", c.object_color, c.homography, c.object_height_cm / 2),
                                   ("target", c.target_color, c.target_homography or c.homography, 0.0)):
            b = find_blob(frame_rgb, ranges, c.min_area_px)
            if b is not None:
                b["cm"] = [*pixel_to_table(H, b["px"]).tolist(), z]
            out[name] = b
        return out

    def update(self, frame_rgb: np.ndarray, now: float | None = None) -> dict[str, dict | None]:
        now = time.time() if now is None else now
        dets = self.detect(frame_rgb)
        for name, d in dets.items():
            self.last[name] = d
            if d is not None:
                self.hist[name].append((now, d["cm"]))
        return dets

    def estimate(self, name: str, now: float | None = None) -> np.ndarray | None:
        """Median position (cm) over the recent window, or None if not seen lately."""
        now = time.time() if now is None else now
        pts = [p for t, p in self.hist[name] if now - t <= self.window]
        return np.median(np.array(pts), axis=0) if pts else None

    def last_seen(self, name: str) -> np.ndarray | None:
        return np.array(self.hist[name][-1][1]) if self.hist[name] else None


def annotate(frame_rgb: np.ndarray, dets: dict, lines: list[str] | None = None) -> np.ndarray:
    """Draw detections and optional text lines (for the preview window and dry-run video)."""
    cv2 = _cv2()
    img = frame_rgb.copy()
    for name, col in (("object", (255, 60, 60)), ("target", (60, 220, 60))):
        d = dets.get(name)
        if d is None:
            continue
        x, y, w, h = d["bbox"]
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
        cv2.drawMarker(img, (int(d["px"][0]), int(d["px"][1])), col, cv2.MARKER_CROSS, 14, 2)
        if "cm" in d:
            cv2.putText(img, f"{name} ({d['cm'][0]:.1f}, {d['cm'][1]:.1f})", (x, max(12, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    for i, line in enumerate(lines or []):
        cv2.putText(img, line, (8, 18 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img
