"""Scene spec (JSON) -> MuJoCo model.

The scene spec is the output of "real2sim": a plain JSON description of the table,
the movable objects and the fixed fixtures that the agent (or you) can edit. Example:

{
  "description": "Three cubes and a bin on a wooden table",
  "table": {"rgba": [0.62, 0.5, 0.38, 1]},
  "objects": [
    {"name": "red_cube", "shape": "box", "size": [0.015, 0.015, 0.015],
     "rgba": [0.85, 0.15, 0.12, 1], "mass": 0.03, "friction": 1.2,
     "spawn": {"x": [0.12, 0.22], "y": [-0.12, 0.12], "yaw": [-3.14, 3.14],
               "in_fixture": {"fixture": "bin", "p": 0.25}}}
  ],
  "fixtures": [
    {"name": "bin", "type": "bin", "size": [0.045, 0.045, 0.025], "rgba": [0.2, 0.3, 0.45, 1],
     "spawn": {"x": [0.08, 0.12], "y": [0.14, 0.18]}}
  ],
  "randomize": {"light": 0.25, "color": 0.05, "table": 0.06, "camera": 0.01}
}

Sizes are MuJoCo half-sizes: box [hx, hy, hz], cylinder [radius, half-height], sphere [radius].
Fixture types: "bin" (open box, size [hx, hy, wall height]) and "pad" (flat target area,
size [hx, hy]). `in_fixture` lets an object sometimes start inside a fixture (useful when a
task's skill must work after earlier steps already moved other objects).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import robot

SHAPES = {"box", "cylinder", "sphere"}
FIXTURES = {"bin", "pad"}
WALL = 0.004


def _fmt(v) -> str:
    return " ".join(f"{float(x):.5g}" for x in v)


def xyaxes(pos, lookat, up=(0, 0, 1)) -> str:
    pos, lookat, up = map(np.asarray, (pos, lookat, up))
    z = pos - lookat
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return _fmt([*x, *y])


def object_half_height(obj: dict) -> float:
    s = obj["size"]
    return {"box": s[2] if len(s) > 2 else s[0], "cylinder": s[1] if len(s) > 1 else s[0], "sphere": s[0]}[obj["shape"]]


def object_radius(obj: dict) -> float:
    s = obj["size"]
    return math.hypot(s[0], s[1]) if obj["shape"] == "box" and len(s) > 1 else s[0]


def fixture_height(fx: dict) -> float:
    return fx["size"][2] if fx["type"] == "bin" else 0.002


def _check_spawn(where: str, sp: dict, errs: list[str], margin: float = 0.0):
    for k in ("x", "y"):
        r = sp.get(k)
        if not (isinstance(r, list) and len(r) == 2 and all(isinstance(v, (int, float)) for v in r) and r[0] <= r[1]):
            errs.append(f"{where}.spawn.{k} must be [lo, hi]")
            return
    xs, ys = sp["x"], sp["y"]
    rs = [math.hypot(x, y) for x in xs for y in ys]
    if max(rs) + margin > robot.REACH_MAX + 0.02 or min(math.hypot(x, y) for x in np.linspace(*xs, 5) for y in np.linspace(*ys, 5)) - margin < robot.REACH_MIN - 0.01:
        errs.append(f"{where} spawn region reaches outside the arm's workspace "
                    f"({robot.REACH_MIN:.2f}-{robot.REACH_MAX:.2f} m from the base)")
    if min(xs) < 0.0:
        errs.append(f"{where} spawn region is behind the robot (x must be > 0)")


def validate(scene: dict[str, Any]) -> list[str]:
    """Return a list of problems (empty if the scene is valid)."""
    errs: list[str] = []
    objs = scene.get("objects")
    if not isinstance(objs, list) or not objs:
        return ["scene.objects must be a non-empty list"]
    fixtures = scene.get("fixtures", [])
    if not isinstance(fixtures, list):
        return ["scene.fixtures must be a list"]
    names: set[str] = set()
    for i, f in enumerate(fixtures):
        n = f.get("name")
        if not n or not str(n).replace("_", "").isalnum():
            errs.append(f"fixtures[{i}].name must be alphanumeric/underscore")
        if n in names:
            errs.append(f"duplicate name '{n}'")
        names.add(n)
        if f.get("type") not in FIXTURES:
            errs.append(f"fixtures[{i}].type must be one of {sorted(FIXTURES)}")
            continue
        size = f.get("size")
        need = 3 if f["type"] == "bin" else 2
        if not isinstance(size, list) or len(size) < need or any(not isinstance(v, (int, float)) or v <= 0 or v > 0.12 for v in size):
            errs.append(f"fixtures[{i}].size must be {need} positive half-sizes under 0.12 m")
            continue
        _check_spawn(f"fixtures[{i}]", f.get("spawn", {}), errs, margin=0.0)
    fixture_names = {f.get("name") for f in fixtures}
    for i, o in enumerate(objs):
        n = o.get("name")
        if not n or not str(n).replace("_", "").isalnum():
            errs.append(f"objects[{i}].name must be alphanumeric/underscore")
        if n in names:
            errs.append(f"duplicate name '{n}'")
        names.add(n)
        if o.get("shape") not in SHAPES:
            errs.append(f"objects[{i}].shape must be one of {sorted(SHAPES)}")
        size = o.get("size")
        if not isinstance(size, list) or not size or any((not isinstance(v, (int, float))) or v <= 0 or v > 0.08 for v in size):
            errs.append(f"objects[{i}].size must be positive half-sizes under 0.08 m")
        elif o.get("shape") == "box" and len(size) >= 2 and min(size[0], size[1]) > robot.FINGER_OPEN * 0.95:
            errs.append(f"objects[{i}] is wider than the gripper opens ({robot.FINGER_OPEN * 200:.1f} cm)")
        sp = o.get("spawn", {})
        _check_spawn(f"objects[{i}]", sp, errs)
        inf = sp.get("in_fixture")
        if inf is not None and (not isinstance(inf, dict) or inf.get("fixture") not in fixture_names):
            errs.append(f"objects[{i}].spawn.in_fixture must name a fixture")
    return errs


def _fixture_bodies(f: dict) -> str:
    rgba = _fmt(f.get("rgba", [0.25, 0.35, 0.5, 1]))
    n = f["name"]
    if f["type"] == "pad":
        hx, hy = f["size"][:2]
        return (f'<body name="{n}" mocap="true" pos="0.15 0 0">'
                f'<geom name="{n}" class="world" type="box" size="{hx} {hy} 0.001" pos="0 0 0.001" rgba="{rgba}" contype="0" conaffinity="0"/>'
                f'</body>')
    hx, hy, h = f["size"][:3]
    t = WALL
    geoms = [
        f'<geom name="{n}" class="world" type="box" size="{hx} {hy} {t / 2}" pos="0 0 {t / 2}" rgba="{rgba}"/>',
        f'<geom class="world" type="box" size="{t / 2} {hy} {h / 2}" pos="{hx - t / 2} 0 {h / 2}" rgba="{rgba}"/>',
        f'<geom class="world" type="box" size="{t / 2} {hy} {h / 2}" pos="{-hx + t / 2} 0 {h / 2}" rgba="{rgba}"/>',
        f'<geom class="world" type="box" size="{hx} {t / 2} {h / 2}" pos="0 {hy - t / 2} {h / 2}" rgba="{rgba}"/>',
        f'<geom class="world" type="box" size="{hx} {t / 2} {h / 2}" pos="0 {-hy + t / 2} {h / 2}" rgba="{rgba}"/>',
    ]
    return f'<body name="{n}" mocap="true" pos="0.15 0.15 0">{"".join(geoms)}</body>'


FRONT_CAM = ((0.42, 0.0, 0.34), (0.15, 0.0, 0.0))
VIEW_CAM = ((0.44, -0.40, 0.32), (0.14, 0.0, 0.04))
TOP_CAM = ((0.16, 0.0001, 0.62), (0.16, 0.0, 0.0))


def build_mjcf(scene: dict[str, Any], img_size: int = 96) -> str:
    table_rgba = scene.get("table", {}).get("rgba", [0.62, 0.52, 0.42, 1])
    bodies = []
    for o in scene["objects"]:
        hh = object_half_height(o)
        friction = o.get("friction", 1.2)
        bodies.append(
            f'<body name="{o["name"]}" pos="0.15 0 {hh:.4f}">'
            f'<freejoint name="{o["name"]}_free"/>'
            f'<geom name="{o["name"]}" class="world" type="{o["shape"]}" size="{_fmt(o["size"])}" rgba="{_fmt(o.get("rgba", [0.8, 0.2, 0.2, 1]))}" '
            f'mass="{o.get("mass", 0.03)}" friction="{friction} 0.01 0.001" condim="4"/>'
            f"</body>"
        )
    fixtures = [_fixture_bodies(f) for f in scene.get("fixtures", [])]
    (fp, fl), (vp, vl), (tp, tl) = FRONT_CAM, VIEW_CAM, TOP_CAM
    return f"""
<mujoco model="tensquared">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  {robot.DEFAULTS_XML}
  <visual>
    <global offwidth="960" offheight="720"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.35 0.35 0.35"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.86 0.87 0.89" rgb2="0.32 0.34 0.37" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="1 1 1" rgb2="0.93 0.93 0.93" width="256" height="256"/>
    <material name="table" texture="grid" texrepeat="12 12" rgba="{_fmt(table_rgba)}"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.2 -0.25 0.9" dir="-0.05 0.25 -1" diffuse="0.65 0.65 0.65" castshadow="true"/>
    <light name="fill" pos="-0.3 0.4 0.8" dir="0.4 -0.4 -1" diffuse="0.2 0.2 0.2" castshadow="false"/>
    <geom name="table" class="world" type="plane" size="0.6 0.6 0.05" material="table"/>
    <camera name="front" pos="{_fmt(fp)}" xyaxes="{xyaxes(fp, fl)}" fovy="52"/>
    <camera name="view" pos="{_fmt(vp)}" xyaxes="{xyaxes(vp, vl)}" fovy="48"/>
    <camera name="top" pos="{_fmt(tp)}" xyaxes="{xyaxes(tp, tl)}" fovy="55"/>
    {robot.ARM_XML}
    {''.join(fixtures)}
    {''.join(bodies)}
  </worldbody>
  {robot.ACTUATOR_XML}
</mujoco>
"""
