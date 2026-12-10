"""The simulation environment the teacher and student both run in."""
from __future__ import annotations

import math
import re
from typing import Any

import mujoco
import numpy as np

from . import goals, robot
from .scene import FRONT_CAM, build_mjcf, fixture_height, object_half_height, object_radius, xyaxes


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def fill(template: Any, variables: dict[str, str]) -> Any:
    """Substitute {variables} in strings inside a JSON-like value."""
    if isinstance(template, str):
        return re.sub(r"\{(\w+)\}", lambda m: str(variables.get(m.group(1), m.group(0))), template)
    if isinstance(template, dict):
        return {k: fill(v, variables) for k, v in template.items()}
    if isinstance(template, list):
        return [fill(v, variables) for v in template]
    return template


class TensquaredEnv:
    """A tabletop with the SO-101-style arm, objects and fixtures from a scene spec.

    Observations (what the student gets, and what the real robot has):
        {"images": {cam: HxWx3 uint8}, "state": (6,) float32, "instruction": str}
    Privileged state (teacher only): see `privileged()`.
    Actions: (6,) = 5 absolute arm joint targets (radians) + gripper (0 closed .. 1 open).
    """

    def __init__(self, task: dict[str, Any], scene: dict[str, Any], render: bool = True):
        self.task = task
        self.scene = scene
        self.img_size = int(task.get("image_size", 96))
        self.cameras = list(task.get("cameras", ["front", "wrist"]))
        self.control_hz = int(task.get("control_hz", 20))
        self.max_steps = int(task.get("episode_steps", 160))
        self.hold_steps = int(task.get("hold_steps", 5))

        self.model = mujoco.MjModel.from_xml_string(build_mjcf(scene, self.img_size))
        self.data = mujoco.MjData(self.model)
        self.n_sub = max(1, round(1.0 / (self.control_hz * self.model.opt.timestep)))
        self._renderer = mujoco.Renderer(self.model, self.img_size, self.img_size) if render else None
        self._view_renderers: dict[tuple[int, int], mujoco.Renderer] = {}

        m = self.model
        self._arm_qadr = [m.jnt_qposadr[m.joint(j).id] for j in robot.ARM_JOINTS]
        self._fin_qadr = [m.jnt_qposadr[m.joint(j).id] for j in robot.FINGER_JOINTS]
        self._grip_site = m.site("grip").id
        self._hand_body = m.body("hand").id
        self._objs = {o["name"]: o for o in scene["objects"]}
        self._fixtures = {f["name"]: f for f in scene.get("fixtures", [])}
        self._obj_qadr = {n: m.jnt_qposadr[m.joint(f"{n}_free").id] for n in self._objs}
        self._obj_geom = {n: m.geom(n).id for n in self._objs}
        self._fix_mocap = {n: m.body_mocapid[m.body(n).id] for n in self._fixtures}
        self._fix_pos = {n: np.zeros(3) for n in self._fixtures}
        self._base_rgba = m.geom_rgba.copy()
        self._light_diffuse = m.light_diffuse.copy()
        self._table_rgba = m.mat_rgba[m.material("table").id].copy()
        self._front_cam = m.camera("front").id
        self._front_pos = m.cam_pos[self._front_cam].copy()
        self._front_quat = m.cam_quat[self._front_cam].copy()
        self.rng = np.random.default_rng(0)
        self.t = 0
        self._held = 0
        self._start_z: dict[str, float] = {}
        self.variables: dict[str, str] = {}
        self.goal: dict = dict(task.get("goal", {}))
        self.instruction: str = task.get("instruction", "")

    # ------------------------------------------------------------------ reset
    def sample_variables(self) -> dict[str, str]:
        return {k: str(self.rng.choice(v)) for k, v in self.task.get("variables", {}).items()}

    def reset(self, seed: int | None = None, variables: dict[str, str] | None = None,
              allow_in_fixture: bool = True) -> dict:
        self.rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.variables = variables if variables is not None else self.sample_variables()
        self.goal = fill(self.task.get("goal", {}), self.variables)
        self.instruction = fill(self.task.get("instruction", ""), self.variables)

        q0 = robot.HOME + self.rng.uniform(-0.06, 0.06, size=5)
        for a, q in zip(self._arm_qadr, q0):
            d.qpos[a] = q
        for a in self._fin_qadr:
            d.qpos[a] = robot.FINGER_OPEN
        d.ctrl[:5] = q0
        d.ctrl[5:7] = robot.FINGER_OPEN

        self._place(allow_in_fixture)
        self._randomize_visuals()
        mujoco.mj_forward(m, d)
        for _ in range(60):              # let objects settle
            mujoco.mj_step(m, d)
        self.t = 0
        self._held = 0
        self._start_z = {n: float(d.qpos[a + 2]) for n, a in self._obj_qadr.items()}
        return self.observe()

    def _sample_xy(self, sp: dict, radius: float, placed: list[tuple[float, float, float]]) -> tuple[float, float]:
        x = y = 0.0
        for _ in range(300):
            x = self.rng.uniform(*sp.get("x", [0.15, 0.15]))
            y = self.rng.uniform(*sp.get("y", [0.0, 0.0]))
            if all(math.hypot(x - px, y - py) > radius + pr for px, py, pr in placed):
                break
        return x, y

    def _place(self, allow_in_fixture: bool = True):
        placed: list[tuple[float, float, float]] = []
        for name, f in self._fixtures.items():
            r = math.hypot(f["size"][0], f["size"][1]) + 0.005
            x, y = self._sample_xy(f.get("spawn", {}), r, placed)
            placed.append((x, y, r))
            self._fix_pos[name] = np.array([x, y, 0.0])
            self.data.mocap_pos[self._fix_mocap[name]] = [x, y, 0.0]
        target = self.goal.get("object")
        self.spawned_in_fixture: set[str] = set()     # objects whose roll says "start in a fixture"
        stacked: dict[str, float] = {}
        for name, o in self._objs.items():
            sp = o.get("spawn", {})
            yaw = self.rng.uniform(*sp.get("yaw", [0.0, 0.0]))
            hh = object_half_height(o)
            inf = sp.get("in_fixture")
            a = self._obj_qadr[name]
            # Always draw, so the layout from a seed doesn't depend on which object is the target
            # (paired demos rely on this). The target itself never starts in a fixture.
            roll = self.rng.random() if inf else 1.0
            if inf and roll < float(inf.get("p", 0.0)):
                self.spawned_in_fixture.add(name)
            if inf and allow_in_fixture and name != target and roll < float(inf.get("p", 0.0)):
                f = self._fixtures[inf["fixture"]]
                fx, fy, _ = self._fix_pos[inf["fixture"]]
                mx, my = max(f["size"][0] - 0.02, 0.0), max(f["size"][1] - 0.02, 0.0)
                x, y = fx + self.rng.uniform(-mx, mx), fy + self.rng.uniform(-my, my)
                z0 = stacked.get(inf["fixture"], fixture_height(f) if f["type"] == "pad" else 0.006)
                self.data.qpos[a:a + 3] = [x, y, z0 + hh + 0.002]
                stacked[inf["fixture"]] = z0 + 2 * hh + 0.004
            else:
                r = object_radius(o) + 0.012
                x, y = self._sample_xy(sp, r, placed)
                placed.append((x, y, r))
                self.data.qpos[a:a + 3] = [x, y, hh + 0.001]
            self.data.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    def _randomize_visuals(self):
        r = self.scene.get("randomize", {})
        m = self.model
        c = float(r.get("color", 0.0))
        m.geom_rgba[:] = self._base_rgba
        for g in self._obj_geom.values():
            m.geom_rgba[g, :3] = np.clip(self._base_rgba[g, :3] + self.rng.uniform(-c, c, 3), 0, 1)
        tc = float(r.get("table", 0.0))
        mid = m.material("table").id
        m.mat_rgba[mid, :3] = np.clip(self._table_rgba[:3] + self.rng.uniform(-tc, tc, 3), 0, 1)
        li = float(r.get("light", 0.0))
        m.light_diffuse[:] = np.clip(self._light_diffuse * (1 + self.rng.uniform(-li, li)), 0, 1)
        cam = float(r.get("camera", 0.0))
        if cam > 0:
            pos = np.asarray(FRONT_CAM[0]) + self.rng.uniform(-cam, cam, 3)
            look = np.asarray(FRONT_CAM[1]) + self.rng.uniform(-cam, cam, 3)
            ax = np.array([float(v) for v in xyaxes(pos, look).split()])
            x, y = ax[:3], ax[3:]
            z = np.cross(x, y)
            mat = np.stack([x, y, z], axis=1).reshape(-1)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, mat)
            m.cam_pos[self._front_cam] = pos
            m.cam_quat[self._front_cam] = quat

    def set_goal(self, goal: dict, instruction: str, max_steps: int | None = None):
        """Start a new segment from the current physical state (for multi-step missions)."""
        self.goal, self.instruction = goal, instruction
        self.t, self._held = 0, 0
        if max_steps:
            self.max_steps = max_steps
        self._start_z = {n: float(self.data.qpos[a + 2]) for n, a in self._obj_qadr.items()}

    # ------------------------------------------------------------------- step
    def apply(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        d = self.data
        d.ctrl[:5] = np.clip(action[:5], robot.JOINT_RANGE[:, 0], robot.JOINT_RANGE[:, 1])
        d.ctrl[5:7] = float(np.clip(action[5], 0, 1)) * robot.FINGER_OPEN
        for _ in range(self.n_sub):
            mujoco.mj_step(self.model, d)

    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:
        self.apply(action)
        self.t += 1
        ok = bool(self.goal) and goals.satisfied(self.privileged(), self.goal)
        self._held = self._held + 1 if ok else 0
        success = self._held >= self.hold_steps
        done = success or self.t >= self.max_steps
        return self.observe(), done, {"success": success, "t": self.t}

    # ------------------------------------------------------------ observation
    def gripper_opening(self) -> float:
        return float(np.mean([self.data.qpos[a] for a in self._fin_qadr]) / robot.FINGER_OPEN)

    def state_vector(self) -> np.ndarray:
        q = [self.data.qpos[a] for a in self._arm_qadr] + [self.gripper_opening()]
        return np.asarray(q, dtype=np.float32)

    def set_robot_state(self, state: np.ndarray):
        """Pose the simulated arm from a real robot's joint state (digital twin)."""
        for a, q in zip(self._arm_qadr, state[:5]):
            self.data.qpos[a] = q
        for a in self._fin_qadr:
            self.data.qpos[a] = float(np.clip(state[5], 0, 1)) * robot.FINGER_OPEN
        self.data.ctrl[:5] = state[:5]
        self.data.ctrl[5:7] = float(np.clip(state[5], 0, 1)) * robot.FINGER_OPEN
        mujoco.mj_forward(self.model, self.data)

    def render_cam(self, cam: str) -> np.ndarray:
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render().copy()

    def render_view(self, width: int = 320, height: int = 240, cam: str = "view") -> np.ndarray:
        key = (width, height)
        if key not in self._view_renderers:
            self._view_renderers[key] = mujoco.Renderer(self.model, height, width)
        r = self._view_renderers[key]
        r.update_scene(self.data, camera=cam)
        return r.render().copy()

    def observe(self) -> dict:
        images = {c: self.render_cam(c) for c in self.cameras} if self._renderer else {}
        return {"images": images, "state": self.state_vector(), "instruction": self.instruction}

    def privileged(self) -> dict:
        """Exact simulator state. Only the teacher may use this."""
        d = self.data
        objects = {}
        for n, o in self._objs.items():
            a = self._obj_qadr[n]
            objects[n] = {"pos": d.qpos[a:a + 3].copy(), "yaw": _quat_yaw(d.qpos[a + 3:a + 7]),
                          "quat": d.qpos[a + 3:a + 7].copy(), "size": list(o["size"]), "shape": o["shape"]}
        fixtures = {n: {"pos": self._fix_pos[n].copy(), "size": list(f["size"]), "type": f["type"],
                        "height": fixture_height(f)} for n, f in self._fixtures.items()}
        hand_x = d.xmat[self._hand_body].reshape(3, 3)[:, 0]
        fingers = np.array([d.qpos[a] for a in self._fin_qadr])
        return {
            "t": self.t,
            "arm_q": np.array([d.qpos[a] for a in self._arm_qadr]),
            "fingers": fingers,
            "gripper": float(fingers.mean() / robot.FINGER_OPEN),
            "grip_pos": d.site_xpos[self._grip_site].copy(),
            "finger_axis_angle": math.atan2(hand_x[1], hand_x[0]),
            "objects": objects,
            "fixtures": fixtures,
            "goal": self.goal,
            "variables": self.variables,
            "instruction": self.instruction,
            "start_z": dict(self._start_z),
        }

    def get_sim_state(self) -> np.ndarray:
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        s = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, s, spec)
        return s

    def set_sim_state(self, s: np.ndarray):
        mujoco.mj_setState(self.model, self.data, s, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)

    def close(self):
        for r in [self._renderer, *self._view_renderers.values()]:
            if r is not None:
                r.close()
