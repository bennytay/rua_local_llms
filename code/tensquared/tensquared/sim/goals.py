"""Task goals: when is an episode a success, and why did a failed one fail?

A goal is a small JSON dict in task.json (it may use {variables}, see env.py):
    {"type": "lift",       "object": "cube", "height": 0.05}
    {"type": "in_fixture", "object": "red_cube", "fixture": "bin"}         # bins and pads
    {"type": "on_top",     "object": "red_cube", "base": "blue_cube"}
Every goal must hold for `hold_steps` consecutive control steps (default 5).
Goals with "release": true (the default for bins and stacking) also need the gripper
to have let go, so "holding it above the bin" doesn't count.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import robot
from .scene import fixture_height, object_half_height

TYPES = {"lift", "in_fixture", "on_top"}


def validate(goal: Any, scene: dict) -> list[str]:
    if not isinstance(goal, dict) or goal.get("type") not in TYPES:
        return [f"goal.type must be one of {sorted(TYPES)}"]
    objs = {o["name"] for o in scene.get("objects", [])}
    fixtures = {f["name"] for f in scene.get("fixtures", [])}
    errs = []
    if goal.get("object") not in objs:
        errs.append(f"goal.object '{goal.get('object')}' is not an object in the scene")
    if goal["type"] == "in_fixture" and goal.get("fixture") not in fixtures:
        errs.append(f"goal.fixture '{goal.get('fixture')}' is not a fixture in the scene")
    if goal["type"] == "on_top" and goal.get("base") not in objs:
        errs.append(f"goal.base '{goal.get('base')}' is not an object in the scene")
    if goal["type"] == "lift" and not (0.01 <= float(goal.get("height", 0.05)) <= 0.15):
        errs.append("goal.height must be between 0.01 and 0.15 m")
    return errs


def holding(s: dict, name: str) -> bool:
    """Is the gripper squeezing this object?"""
    o = s["objects"][name]
    g = s["grip_pos"]
    w = grasp_half_width(o)
    fingers = s["fingers"]
    between = math.hypot(o["pos"][0] - g[0], o["pos"][1] - g[1]) < 0.014 and abs(o["pos"][2] - g[2]) < 0.025
    squeezed = all(w * 0.55 < f < w * 1.35 for f in fingers)
    return between and squeezed


def grasp_half_width(o: dict) -> float:
    s = o["size"]
    if o["shape"] == "box":
        return min(s[0], s[1])
    return s[0]


def inside_fixture(s: dict, name: str, fixture: str, margin: float = 0.004) -> bool:
    o, f = s["objects"][name], s["fixtures"][fixture]
    dx, dy = o["pos"][0] - f["pos"][0], o["pos"][1] - f["pos"][1]
    hx, hy = f["size"][0], f["size"][1]
    inner = margin + (0.004 if f["type"] == "bin" else 0.0)
    resting = o["pos"][2] < fixture_height(f) + object_half_height(o) + 0.012
    return abs(dx) < hx - inner and abs(dy) < hy - inner and resting


def on_top(s: dict, name: str, base: str) -> bool:
    o, b = s["objects"][name], s["objects"][base]
    dxy = math.hypot(o["pos"][0] - b["pos"][0], o["pos"][1] - b["pos"][1])
    top = b["pos"][2] + object_half_height(b) + object_half_height(o)
    return dxy < max(min(b["size"][0], b["size"][1]) * 0.8, 0.008) and abs(o["pos"][2] - top) < 0.008


def satisfied(s: dict, goal: dict) -> bool:
    t = goal["type"]
    name = goal["object"]
    released = not goal.get("release", t != "lift") or not holding(s, name)
    if t == "lift":
        return s["objects"][name]["pos"][2] - s["start_z"][name] > float(goal.get("height", 0.05))
    if t == "in_fixture":
        return inside_fixture(s, name, goal["fixture"]) and released
    if t == "on_top":
        return on_top(s, name, goal["base"]) and released
    raise ValueError(f"unknown goal type {t}")


def destination(s: dict, goal: dict) -> np.ndarray | None:
    """Where the goal wants the object (xy), if anywhere."""
    if goal["type"] == "in_fixture":
        return np.asarray(s["fixtures"][goal["fixture"]]["pos"][:2])
    if goal["type"] == "on_top":
        return np.asarray(s["objects"][goal["base"]]["pos"][:2])
    return None


def describe(goal: dict) -> str:
    t = goal["type"]
    if t == "lift":
        return f"lift {goal['object']} {float(goal.get('height', 0.05)) * 100:.0f} cm"
    if t == "in_fixture":
        return f"{goal['object']} in {goal['fixture']}"
    return f"{goal['object']} on top of {goal['base']}"


class Tracker:
    """Collects privileged facts during an episode to explain why it failed."""

    def __init__(self, goal: dict):
        self.goal = goal
        self.obj = goal["object"]
        self.min_xy = math.inf
        self.max_lift = 0.0
        self.closed_near = False
        self.grasped = False
        self.dropped_away = False
        self.min_dest = math.inf
        self.was_held = False
        self.knocked = False
        self._start_xy = None

    def update(self, s: dict):
        o = s["objects"][self.obj]
        g = s["grip_pos"]
        if self._start_xy is None:
            self._start_xy = np.asarray(o["pos"][:2]).copy()
        xy = math.hypot(o["pos"][0] - g[0], o["pos"][1] - g[1])
        self.min_xy = min(self.min_xy, xy)
        self.max_lift = max(self.max_lift, float(o["pos"][2] - s["start_z"][self.obj]))
        near = xy < 0.015 and abs(g[2] - o["pos"][2]) < 0.03
        if near and s["gripper"] < 0.5:
            self.closed_near = True
        held = holding(s, self.obj)
        if held:
            self.grasped = True
        if self.was_held and not held and s["gripper"] < 0.5:
            self.dropped_away = True            # slipped out while the gripper was still closed
        self.was_held = held
        dest = destination(s, self.goal)
        if dest is not None:
            self.min_dest = min(self.min_dest, float(np.linalg.norm(np.asarray(o["pos"][:2]) - dest)))
        if not self.grasped and np.linalg.norm(np.asarray(o["pos"][:2]) - self._start_xy) > 0.03:
            self.knocked = True

    def reason(self, success: bool, s: dict) -> str:
        if success:
            return "success"
        o = self.obj
        if self.knocked and not self.grasped:
            return f"knocked the {o} away before grasping it"
        if self.min_xy > 0.015:
            return f"never reached the {o}"
        if not self.closed_near:
            return f"reached the {o} but never closed the gripper"
        if not self.grasped:
            return f"closed the gripper but missed the {o}"
        if self.dropped_away:
            return f"grasped the {o} then dropped it"
        t = self.goal["type"]
        if t == "lift":
            return f"lifted only {self.max_lift * 100:.1f} cm (needs {float(self.goal.get('height', 0.05)) * 100:.0f} cm)"
        target = self.goal.get("fixture") or self.goal.get("base")
        if holding(s, o):
            return f"still holding the {o} at the end"
        if self.min_dest > 0.03:
            return f"never brought the {o} to the {target}"
        return f"released the {o} but it didn't end up {'in' if t == 'in_fixture' else 'on'} the {target}"

    def summary(self, success: bool, s: dict) -> dict:
        o = s["objects"][self.obj]
        return {"reason": self.reason(success, s), "min_xy_dist_cm": round(self.min_xy * 100, 2),
                "max_lift_cm": round(self.max_lift * 100, 2),
                "closest_to_destination_cm": None if self.min_dest == math.inf else round(self.min_dest * 100, 1),
                "final_object_pos": [round(float(v), 3) for v in o["pos"]],
                "final_grip_pos": [round(float(v), 3) for v in s["grip_pos"]],
                "final_gripper": round(float(s["gripper"]), 2)}


def reach_ok(xyz) -> bool:
    return robot.ik(xyz) is not None
