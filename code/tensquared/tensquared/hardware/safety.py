"""Safety limits for the real SO-101, applied before any command reaches the motors.

Two layers, so a bad model output or a bad trajectory point is caught either way:

1. `SafetyGuard.clamp_target(p_cm)`: every move_to the LLM asks for is clamped into the safe
   workspace box first (the model is told it was clamped, like the sim's workspace notes).
2. `SafetyGuard.filter(action, ref)`: every joint command the driver sends (each 20 Hz trajectory
   step, from any policy) is checked: joint limits, a joint speed cap, a gripper range, and the
   fingertip position (forward kinematics) must stay in the workspace box and above the table.
   A step that would leave the box is refused and the arm holds where it is.

The limits are in workspace/robot/safety.json (written with the defaults on first use), so they can
be tightened for a cluttered desk without touching code. Units: cm and rad/s.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

from ..sim import robot

FINGERTIP_BELOW_GRIP = robot.FINGER_TIP - robot.L_HAND      # fingertips sit 1 cm below the grip site


@dataclass
class SafetyLimits:
    # Workspace box for the fingertips, robot frame (cm): +x forward, +y left, z up from the table.
    x_cm: tuple[float, float] = (5.0, 32.0)
    y_cm: tuple[float, float] = (-25.0, 25.0)
    z_cm: tuple[float, float] = (0.3, 30.0)         # fingertip floor 3 mm above the table
    min_radius_cm: float = 8.0                       # keep out of the base column
    max_radius_cm: float = 32.0
    max_joint_speed: float = 1.0                     # rad/s for every arm joint
    max_gripper_speed: float = 2.0                   # opening units (0..1) per second
    gripper_range: tuple[float, float] = (0.0, 1.0)  # allowed command, 0 closed .. 1 open
    # Real arm vs the sim's kinematic model: the real fingertips sit this much higher than forward
    # kinematics says (shoulder height and jaw length differ a little between the sim, SO-100 and SO-101).
    # Measured with `cli robot-touch-table`; applied to every height on the real arm.
    z_offset_cm: float = 0.0
    max_tracking_error: float = 0.35                 # rad; measured vs commanded, sustained -> stop
    tracking_error_s: float = 1.0

    @staticmethod
    def path():
        from .. import paths
        return paths.robot_dir() / "safety.json"

    @classmethod
    def load(cls) -> "SafetyLimits":
        p = cls.path()
        if not p.exists():
            lim = cls()
            p.write_text(json.dumps(asdict(lim), indent=2))
            return lim
        raw = json.loads(p.read_text())
        known = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class SafetyGuard:
    limits: SafetyLimits = field(default_factory=SafetyLimits)
    joint_limits: np.ndarray = field(default_factory=lambda: robot.JOINT_RANGE.copy())   # (5, 2) rad
    hz: int = 20
    _err_since: float | None = None

    # ---------------------------------------------------------------- cartesian (move_to)
    def inside(self, p_cm) -> bool:
        p = np.asarray(p_cm, float)
        L = self.limits
        r = float(np.hypot(p[0], p[1]))
        return (L.x_cm[0] <= p[0] <= L.x_cm[1] and L.y_cm[0] <= p[1] <= L.y_cm[1]
                and L.z_cm[0] <= p[2] <= L.z_cm[1] and L.min_radius_cm <= r <= L.max_radius_cm)

    def clamp_target(self, p_cm) -> tuple[np.ndarray, list[str]]:
        """Clamp a requested grip-site position (cm, what move_to's IK targets) so the fingertips stay in
        the safe box. Returns (grip-site point, notes)."""
        off = np.array([0.0, 0.0, FINGERTIP_BELOW_GRIP * 100])
        req = np.asarray(p_cm, float) - off
        L = self.limits
        p = np.array([np.clip(req[0], *L.x_cm), np.clip(req[1], *L.y_cm), np.clip(req[2], *L.z_cm)])
        r = float(np.hypot(p[0], p[1]))
        if r > 1e-6 and not L.min_radius_cm <= r <= L.max_radius_cm:
            p[:2] *= np.clip(r, L.min_radius_cm, L.max_radius_cm) / r
        notes = []
        if not np.allclose(p, req, atol=1e-6):
            notes.append("safe workspace")
        return p + off, notes

    # ---------------------------------------------------------------- joint commands
    def fingertip_cm(self, q) -> np.ndarray:
        """Real fingertip point (cm) for 5 arm joint angles, assuming the hand points down."""
        g = robot.fk(q) * 100
        g[2] += self.limits.z_offset_cm - FINGERTIP_BELOW_GRIP * 100
        return g

    def grip_pos(self, q) -> np.ndarray:
        """Real grip-site position (m): the sim's forward kinematics plus the measured height offset."""
        return robot.fk(q) + np.array([0.0, 0.0, self.limits.z_offset_cm / 100])

    def ik_target(self, p_m) -> np.ndarray:
        """The point to give the sim's IK (m) so the real grip site ends up at p_m."""
        return np.asarray(p_m, float) - np.array([0.0, 0.0, self.limits.z_offset_cm / 100])

    def filter(self, action, ref: np.ndarray, ref_grip: float | None = None) -> tuple[np.ndarray, list[str]]:
        """Make one 6-number command safe to send. `ref` is the last commanded (or measured) arm pose."""
        a = np.asarray(action, dtype=np.float64).reshape(-1).copy()
        if a.shape[0] != 6 or not np.all(np.isfinite(a)):
            raise ValueError(f"unsafe action {action!r}: need 6 finite numbers")
        ref = np.asarray(ref, float)[:5]
        notes = []
        clipped = np.clip(a[:5], self.joint_limits[:, 0], self.joint_limits[:, 1])
        if np.any(np.abs(clipped - a[:5]) > 1e-6):
            notes.append("joint limit")
        a[:5] = clipped
        max_step = self.limits.max_joint_speed / self.hz
        step = np.clip(a[:5] - ref, -max_step, max_step)
        if np.any(np.abs(step - (a[:5] - ref)) > 1e-6):
            notes.append("speed limit")
        a[:5] = ref + step
        tip = self.fingertip_cm(a[:5])
        if tip[2] < self.limits.z_cm[0]:
            a[:5] = ref
            notes.append("table")
        elif not self.inside(tip) and self.inside(self.fingertip_cm(ref)):
            # Leaving the box is refused; if we're already outside (e.g. starting from rest), moving is
            # allowed so the arm can get back in.
            a[:5] = ref
            notes.append("workspace")
        g = float(np.clip(a[5], *self.limits.gripper_range))
        if abs(g - a[5]) > 1e-6:
            notes.append("gripper limit")
        if ref_grip is not None:
            gstep = self.limits.max_gripper_speed / self.hz
            g = float(np.clip(g, ref_grip - gstep, ref_grip + gstep))
        a[5] = g
        return a, notes

    def tracking_ok(self, commanded, measured, now: float) -> bool:
        """False once measured joints have lagged the command by too much for too long (stall or collision)."""
        err = float(np.max(np.abs(np.asarray(commanded, float)[:5] - np.asarray(measured, float)[:5])))
        if err <= self.limits.max_tracking_error:
            self._err_since = None
            return True
        if self._err_since is None:
            self._err_since = now
        return now - self._err_since < self.limits.tracking_error_s
