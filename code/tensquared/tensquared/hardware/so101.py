"""SO-101 arm on real hardware: calibration, joint mapping and safe commanding.

The platform's convention (shared with the simulator and every dataset) is
    state/action = 5 joint angles in radians (sim zero = link pointing straight up)
                   + gripper opening 0 (closed) .. 1 (open)
Calibration maps raw servo ticks onto that:
    angle = reference + sign * (raw - zero) * 2*pi / 4096
where `zero` is the raw reading with the arm held in the reference pose
(straight up, see docs/so101.md), and `sign` is +1 or -1 depending on how the servo
is mounted (check it with the digital twin and flip it if a joint moves backwards).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import paths
from ..sim import robot
from . import feetech

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
DEFAULT_IDS = {m: i + 1 for i, m in enumerate(MOTORS)}
TICK = 2 * math.pi / feetech.RESOLUTION
REFERENCE_POSE = [0.0, 0.0, 0.0, 0.0, 0.0]      # every link straight up


@dataclass
class Calibration:
    role: str = "follower"                              # follower | leader
    ids: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_IDS))
    zero: dict[str, int] = field(default_factory=dict)     # raw ticks in the reference pose
    sign: dict[str, int] = field(default_factory=lambda: {m: 1 for m in MOTORS[:5]})
    range_min: dict[str, int] = field(default_factory=dict)
    range_max: dict[str, int] = field(default_factory=dict)
    gripper_closed: int | None = None
    gripper_open: int | None = None
    created: float = 0.0

    @property
    def complete(self) -> bool:
        return all(m in self.zero for m in MOTORS[:5]) and self.gripper_closed is not None and self.gripper_open is not None

    def missing(self) -> list[str]:
        out = [f"reference pose for {m}" for m in MOTORS[:5] if m not in self.zero]
        if self.gripper_closed is None:
            out.append("gripper closed position")
        if self.gripper_open is None:
            out.append("gripper open position")
        return out

    # raw <-> platform units
    def to_state(self, raw: dict[str, int]) -> np.ndarray:
        q = [REFERENCE_POSE[k] + self.sign[m] * (raw[m] - self.zero[m]) * TICK for k, m in enumerate(MOTORS[:5])]
        span = (self.gripper_open - self.gripper_closed) or 1
        g = float(np.clip((raw["gripper"] - self.gripper_closed) / span, 0.0, 1.0))
        return np.array([*q, g], dtype=np.float32)

    def to_raw(self, action: np.ndarray) -> dict[str, int]:
        out = {m: int(round(self.zero[m] + self.sign[m] * (float(action[k]) - REFERENCE_POSE[k]) / TICK))
               for k, m in enumerate(MOTORS[:5])}
        g = float(np.clip(action[5], 0.0, 1.0))
        out["gripper"] = int(round(self.gripper_closed + g * (self.gripper_open - self.gripper_closed)))
        return out

    def joint_limits(self) -> np.ndarray:
        """(5, 2) radian limits: the recorded range of motion, inside the simulator's limits."""
        lim = robot.JOINT_RANGE.copy()
        for k, m in enumerate(MOTORS[:5]):
            if m in self.range_min and m in self.range_max and m in self.zero:
                a = REFERENCE_POSE[k] + self.sign[m] * (self.range_min[m] - self.zero[m]) * TICK
                b = REFERENCE_POSE[k] + self.sign[m] * (self.range_max[m] - self.zero[m]) * TICK
                lo, hi = min(a, b) + 0.03, max(a, b) - 0.03          # stay a little inside the stops
                lim[k] = [max(lim[k][0], lo), min(lim[k][1], hi)]
        return lim

    # persistence
    @staticmethod
    def path(role: str) -> Path:
        return paths.robot_dir() / f"calibration_{role}.json"

    def save(self):
        self.created = time.time()
        self.path(self.role).write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls, role: str) -> "Calibration":
        p = cls.path(role)
        if not p.exists():
            return cls(role=role)
        return cls(**json.loads(p.read_text()))


def load_config() -> dict:
    p = paths.robot_dir() / "config.json"
    default = {"follower_port": "", "leader_port": "", "cameras": {"front": 0, "wrist": 1},
               "max_speed": 1.2, "control_hz": 20, "camera_size": [640, 480]}
    if p.exists():
        default.update(json.loads(p.read_text()))
    return default


def save_config(cfg: dict) -> dict:
    merged = {**load_config(), **cfg}
    (paths.robot_dir() / "config.json").write_text(json.dumps(merged, indent=2))
    return merged


def list_ports() -> list[dict]:
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    return [{"device": p.device, "description": p.description or "", "hwid": p.hwid or ""}
            for p in list_ports.comports() if "Bluetooth" not in (p.description or "") and "debug" not in p.device]


class SO101Arm:
    """One SO-101 arm (follower or leader) on a serial port."""

    def __init__(self, port: str | feetech.Port, calib: Calibration, max_speed: float = 1.2, hz: int = 20,
                 limits=None):
        from .safety import SafetyGuard, SafetyLimits
        self.calib = calib
        self.bus = feetech.Bus(port)
        self.ids = [calib.ids[m] for m in MOTORS]
        self.limits = calib.joint_limits()
        lim = limits or SafetyLimits()
        lim.max_joint_speed = min(lim.max_joint_speed, max_speed)
        self.guard = SafetyGuard(lim, self.limits, hz)
        self.max_step = lim.max_joint_speed / hz           # rad per control step
        self.last_target: np.ndarray | None = None
        self.last_grip: float | None = None
        found = self.bus.scan(self.ids)
        if sorted(found) != sorted(self.ids):
            self.bus.close()
            raise RuntimeError(f"Expected servos {self.ids} on the bus but found {found}. "
                               "Check the port, the power supply and the servo IDs.")

    def configure_follower(self):
        """Smoother position control (the gains LeRobot uses for SO-101) and a gentle gripper."""
        for i in self.ids:
            self.bus.write(i, feetech.LOCK, 0)
            self.bus.write(i, feetech.P_COEFFICIENT, 16)
            self.bus.write(i, feetech.I_COEFFICIENT, 0)
            self.bus.write(i, feetech.D_COEFFICIENT, 32)
        g = self.calib.ids["gripper"]
        self.bus.write(g, feetech.MAX_TORQUE_LIMIT, 500)
        self.bus.write(g, feetech.PROTECTION_CURRENT, 250)
        self.bus.write(g, feetech.OVERLOAD_TORQUE, 25)
        for i in self.ids:
            self.bus.write(i, feetech.LOCK, 1)

    def read_raw(self) -> dict[str, int]:
        pos = self.bus.positions(self.ids)
        return {m: pos[self.calib.ids[m]] for m in MOTORS}

    def read_state(self) -> np.ndarray:
        return self.calib.to_state(self.read_raw())

    def torque(self, on: bool):
        self.bus.torque(self.ids, on)
        if on:
            self.last_target = None
            self.last_grip = None

    def send(self, action: np.ndarray, write: bool = True) -> dict:
        """Command one action through the safety guard (joint limits, speed cap, workspace box, table,
        gripper range). Returns what was sent and why it changed. write=False is a dry run: the command
        is computed and tracked but nothing is written to the servos."""
        if self.last_target is None:
            now = self.read_state()
            self.last_target, self.last_grip = now[:5].astype(np.float64), float(now[5])
        a, notes = self.guard.filter(action, self.last_target, self.last_grip)
        self.last_target = a[:5].copy()
        self.last_grip = float(a[5])
        if write:
            self.bus.goto({self.calib.ids[m]: v for m, v in self.calib.to_raw(a).items()})
        return {"sent": a, "notes": notes}

    def close(self):
        self.bus.close()
