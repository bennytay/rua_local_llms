"""Building blocks for teachers.

A teacher reads privileged simulator state `s` (see TensquaredEnv.privileged) and returns one
action. Teachers must be REACTIVE: every call decides from the current state alone, so a
teacher can take over from whatever state the student got itself into (DAgger relies on
this). Each helper below follows that rule: call it every step and it does the next
sensible thing.

    from tensquared.sim import teach

    class Teacher:
        def reset(self): pass
        def act(self, s):
            g = s["goal"]
            if teach.goal_done(s): return teach.retreat(s)
            if not teach.holding(s, g["object"]): return teach.pick(s, g["object"])
            return teach.place_in(s, g["object"], g["fixture"])

All positions are metres in the robot frame (x forward, y left, z up from the table).
"""
from __future__ import annotations

import math

import numpy as np

from . import goals, robot
from .scene import object_half_height

MAX_STEP = 0.010        # metres the grip moves per control step (0.2 m/s at 20 Hz)
HOVER = 0.045           # approach height above an object's top
CARRY = 0.085           # carrying height above the table
OPEN, CLOSED = 1.0, 0.0

holding = goals.holding


def goal_done(s) -> bool:
    return bool(s.get("goal")) and goals.satisfied(s, s["goal"])


def over_fixture(s, name: str, fixture: str) -> bool:
    """Is the object's centre within the fixture's footprint (at any height)?"""
    o, f = s["objects"][name], s["fixtures"][fixture]
    return abs(o["pos"][0] - f["pos"][0]) < f["size"][0] and abs(o["pos"][1] - f["pos"][1]) < f["size"][1]


def over_object(s, name: str, base: str) -> bool:
    """Is the object above the base object's top face?"""
    o, b = s["objects"][name], s["objects"][base]
    near = math.hypot(o["pos"][0] - b["pos"][0], o["pos"][1] - b["pos"][1]) < min(b["size"][0], b["size"][1])
    return near and o["pos"][2] > b["pos"][2] + object_half_height(b)


def action(q, grip: float) -> np.ndarray:
    return np.concatenate([np.asarray(q, dtype=np.float64)[:5], [grip]])


def _toward(cur, target, step=MAX_STEP):
    cur, target = np.asarray(cur, float), np.asarray(target, float)
    d = target - cur
    n = np.linalg.norm(d)
    return target if n <= step else cur + d * (step / n)


def move_to(s, target, roll: float | None = None, grip: float = OPEN, step: float = MAX_STEP, pitch: float = 0.0) -> np.ndarray:
    """Move the grip site toward `target` in a straight line (at most `step` per call)."""
    nxt = _toward(s["grip_pos"], target, step)
    if roll is None:
        roll = float(s["arm_q"][4])
    q = robot.ik(nxt, roll, pitch)
    if q is None:                                   # out of reach: try the goal directly, else hold
        q = robot.ik(target, roll, pitch)
    if q is None:
        q = s["arm_q"]
    # Turn the wrist gradually too.
    dq = q[4] - s["arm_q"][4]
    q = q.copy()
    q[4] = s["arm_q"][4] + float(np.clip(dq, -0.25, 0.25))
    return action(q, grip)


def grasp_roll(s, name: str) -> float:
    """Wrist roll that closes the jaws across the object's narrow side."""
    o = s["objects"][name]
    pan = math.atan2(o["pos"][1], o["pos"][0])
    if o["shape"] != "box":
        return robot.roll_for_yaw(pan, pan + math.pi / 2, math.pi)  # any; keep the jaws sideways
    sx, sy = o["size"][0], o["size"][1]
    if abs(sx - sy) < 1e-4:
        return robot.roll_for_yaw(pan, o["yaw"], math.pi / 2)
    narrow_axis = o["yaw"] if sx < sy else o["yaw"] + math.pi / 2
    return robot.roll_for_yaw(pan, narrow_axis, math.pi)


def pick(s, name: str, lift_to: float = CARRY) -> np.ndarray:
    """Approach, grasp and lift an object. Keep calling it; it lifts once it's holding."""
    o = s["objects"][name]
    g = s["grip_pos"]
    p = o["pos"]
    hh = object_half_height(o)
    roll = grasp_roll(s, name)
    grasp_z = max(p[2] + 0.002, robot.FINGER_TIP - robot.L_HAND + 0.004)
    xy_err = math.hypot(p[0] - g[0], p[1] - g[1])
    roll_err = abs(robot.wrap(s["arm_q"][4] - roll))
    if holding(s, name):
        return move_to(s, [g[0], g[1], max(lift_to, g[2])], roll, CLOSED)
    at_grasp = xy_err < 0.007 and abs(g[2] - grasp_z) < 0.008 and roll_err < 0.12
    if at_grasp:
        return move_to(s, [p[0], p[1], grasp_z], roll, CLOSED, step=0.004)
    if s["gripper"] < 0.8:                          # closed on nothing: open and back off
        return move_to(s, [g[0], g[1], g[2] + 0.01], None, OPEN)
    top = p[2] + hh
    if xy_err < 0.007 and roll_err < 0.12:          # above it and aligned: descend
        return move_to(s, [p[0], p[1], grasp_z], roll, OPEN, step=MAX_STEP * 0.8)
    if g[2] < top + 0.02 and xy_err > 0.012:        # too low to move sideways: rise first
        return move_to(s, [g[0], g[1], top + HOVER], None, OPEN)
    return move_to(s, [p[0], p[1], top + HOVER], roll, OPEN)


def carry_and_release(s, name: str, xy, release_z: float) -> np.ndarray:
    """With the object held: carry it above `xy`, lower it to `release_z` (object centre), let go."""
    g = s["grip_pos"]
    o = s["objects"][name]
    offset = g[2] - o["pos"][2]                     # grip site vs object centre while held
    over = math.hypot(g[0] - xy[0], g[1] - xy[1])
    carry_z = max(CARRY, release_z + offset + 0.03)
    if over > 0.006:
        if g[2] < carry_z - 0.015 and over > 0.02:  # lift before travelling
            return move_to(s, [g[0], g[1], carry_z], None, CLOSED)
        return move_to(s, [xy[0], xy[1], carry_z], None, CLOSED)
    target_z = release_z + offset
    if g[2] > target_z + 0.004:
        return move_to(s, [xy[0], xy[1], target_z], None, CLOSED, step=MAX_STEP * 0.6)
    return move_to(s, [xy[0], xy[1], target_z], None, OPEN, step=0.0)


def place_in(s, name: str, fixture: str) -> np.ndarray:
    """Pick (if needed) and drop an object into a bin or onto a pad."""
    if not holding(s, name):
        return pick(s, name)
    f = s["fixtures"][fixture]
    hh = object_half_height(s["objects"][name])
    release_z = f["height"] + hh + (0.012 if f["type"] == "bin" else 0.004)
    return carry_and_release(s, name, f["pos"][:2], release_z)


def stack_on(s, name: str, base: str) -> np.ndarray:
    """Pick (if needed) and set an object down on top of another."""
    if not holding(s, name):
        return pick(s, name)
    b = s["objects"][base]
    release_z = b["pos"][2] + object_half_height(b) + object_half_height(s["objects"][name]) + 0.004
    return carry_and_release(s, name, b["pos"][:2], release_z)


def push_to(s, name: str, goal_xy, tip_z: float = 0.012) -> np.ndarray:
    """Push an object along the table toward `goal_xy` with the closed gripper."""
    o = s["objects"][name]
    g = s["grip_pos"]
    p = np.asarray(o["pos"][:2])
    d = np.asarray(goal_xy[:2]) - p
    dist = float(np.linalg.norm(d))
    u = d / max(dist, 1e-6)
    r = max(o["size"][0], o["size"][1] if len(o["size"]) > 1 else o["size"][0])
    behind = p - u * (r + 0.022)
    z = tip_z + (robot.L_HAND - robot.FINGER_TIP) + 0.02   # grip site height that puts the tips at tip_z
    roll = robot.roll_for_yaw(math.atan2(g[1], g[0]), math.atan2(u[1], u[0]) + math.pi / 2, math.pi)
    rel = np.asarray(g[:2]) - p
    along = float(rel @ u)
    lateral = float(rel @ np.array([-u[1], u[0]]))
    low = g[2] < z + 0.012
    if low and abs(lateral) < 0.008 and -(r + 0.035) < along < -(r - 0.004):
        tgt = p + u * min(dist, 0.03) - u * (r + 0.012)
        tgt = tgt - np.array([-u[1], u[0]]) * lateral * 0.5
        return move_to(s, [tgt[0], tgt[1], z], roll, CLOSED, step=MAX_STEP * 0.6)
    if low:
        return move_to(s, [g[0], g[1], z + 0.04], None, CLOSED)
    if math.hypot(g[0] - behind[0], g[1] - behind[1]) < 0.006:
        return move_to(s, [behind[0], behind[1], z], roll, CLOSED, step=MAX_STEP * 0.8)
    return move_to(s, [behind[0], behind[1], z + 0.04], roll, CLOSED)


def retreat(s, grip: float = OPEN) -> np.ndarray:
    """Move up and back toward the home pose, gripper open."""
    g = s["grip_pos"]
    home = robot.fk(robot.HOME)
    if g[2] < home[2] - 0.02:
        return move_to(s, [g[0], g[1], home[2]], None, grip)
    return move_to(s, home, float(robot.HOME[4]), grip)
