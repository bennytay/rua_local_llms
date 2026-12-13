"""RuaEnv: the SO-101 env for every registered task (rua.tasks).

It subclasses so101_rl's SO101Env and keeps its IK, trajectories, skills and text format, adding
scenes with several objects and other shapes. For the train tasks the scene, the sampled positions
and the state text are identical to SO101Env (tests/test_rua.py checks this).
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SO101_SRC = ROOT / "code" / "rl_training_so101" / "src"
if str(_SO101_SRC) not in sys.path:
    sys.path.insert(0, str(_SO101_SRC))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from so101_rl.sim import env as so101_env  # noqa: E402
from so101_rl.sim.env import GRIPPER_OPEN, LIFT_HEIGHT, TARGET_RADIUS, SO101Env, model_path  # noqa: E402

from .tasks import BLOCKS, TASKS, Obj, TaskSpec  # noqa: E402

STACK_XY_TOL = 0.015  # m
STACK_Z_TOL = 0.007  # m


def _geom_name(i: int) -> str:
    return "cube" if i == 0 else f"obj{i}"


def _body_name(i: int) -> str:
    return "cube" if i == 0 else f"obj{i}"


@lru_cache(maxsize=None)
def build_scene(objects: tuple[Obj, ...]) -> mujoco.MjModel:
    """Same scene as so101_rl.sim.env.build_model, with `objects` instead of the one cube.
    Compiled once per object set and shared (read-only outside render) by every env."""
    path = model_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run code/rl_training_so101/scripts/fetch_assets.sh first.")
    spec = mujoco.MjSpec.from_file(str(path))
    spec.option.timestep = 0.002
    world = spec.worldbody
    spec.add_texture(
        name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], width=300, height=300,
    )
    spec.add_material(name="grid", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.1)
    world.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05], material="grid")
    world.add_camera(name="front", pos=[0.75, -0.45, 0.55], xyaxes=[0.5, 0.86, 0, -0.4, 0.23, 0.89])
    for i, o in enumerate(objects):
        body = world.add_body(name=_body_name(i), pos=[0.25, 0.05 * i, o.half_height])
        body.add_freejoint(name=f"{_body_name(i)}_joint")
        if o.shape == "box":
            gtype, size = mujoco.mjtGeom.mjGEOM_BOX, list(o.size)
        else:
            gtype, size = mujoco.mjtGeom.mjGEOM_CYLINDER, [o.size[0], o.size[1], 0]
        body.add_geom(
            name=_geom_name(i), type=gtype, size=size, rgba=list(o.rgba), mass=o.mass,
            friction=[1.5, 0.01, 0.001], condim=4, solref=[0.01, 1],
        )
    world.add_site(
        name="target", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[TARGET_RADIUS, 0.0005, 0],
        pos=[0.25, 0.1, 0.0005], rgba=[0.1, 0.8, 0.2, 0.6],
    )
    return spec.compile()


class RuaEnv(SO101Env):
    """One episode of a registered task. Same skill API as SO101Env:
    move_to / open_gripper / close_gripper / invalid / describe / success / reward."""

    def __init__(self, task: str | TaskSpec, seed: int = 0, max_actions: int = 20):
        self.spec = TASKS[task] if isinstance(task, str) else task
        self.task = self.spec.name
        self.kind = self.spec.kind
        self.seed = seed
        self.max_actions = max_actions
        self.objects = self._draw_objects()
        self.model = build_scene(self.objects)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        m = self.model
        self._arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in so101_env.ARM_JOINTS])
        self._arm_dof = np.array([m.jnt_dofadr[m.joint(j).id] for j in so101_env.ARM_JOINTS])
        self._arm_act = np.array([m.actuator(j).id for j in so101_env.ARM_JOINTS])
        self._grip_act = m.actuator("gripper").id
        self._jnt_range = np.array([m.jnt_range[m.joint(j).id] for j in so101_env.ARM_JOINTS])
        self._tcp = m.site("gripperframe").id
        n = len(self.objects)
        self._obj_body = [m.body(_body_name(i)).id for i in range(n)]
        self._obj_qadr = [m.jnt_qposadr[m.joint(f"{_body_name(i)}_joint").id] for i in range(n)]
        self._obj_geom = [m.geom(_geom_name(i)).id for i in range(n)]
        self._cube_body, self._cube_qadr, self._cube_geom = self._obj_body[0], self._obj_qadr[0], self._obj_geom[0]
        self._floor_geom = m.geom("floor").id
        self._target_site = m.site("target").id
        self._gripper_bodies = {m.body("gripper").id, m.body("moving_jaw_so101_v1").id}
        self.reset()

    # ------------------------------------------------------------------ setup
    def _draw_objects(self) -> tuple[Obj, ...]:
        """The task's objects; for place_distractors the target block and 1-3 distractors, drawn
        from the seed with their own RNG stream (so the layout RNG matches the other tasks)."""
        colours = self.spec.meta.get("colours")
        if not colours:
            return self.spec.objects
        rng = np.random.default_rng([self.seed, 101])
        lo, hi = self.spec.meta["n_distractors"]
        picked = rng.choice(len(colours), size=1 + int(rng.integers(lo, hi + 1)), replace=False)
        self.target_colour = colours[picked[0]]
        return tuple(BLOCKS[colours[i]] for i in picked)

    def _sample_xy(self) -> np.ndarray:
        r = self.rng.uniform(*self.spec.spawn_r)
        th = self.rng.uniform(*self.spec.spawn_theta)
        if self.spec.spawn_theta[0] > 0:  # a band on either side
            th *= 1 if self.rng.random() < 0.5 else -1
        return np.array([r * np.cos(th), r * np.sin(th)])

    def reset(self) -> str:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        placed = []
        for i, o in enumerate(self.objects):
            while True:
                xy = self._sample_xy()
                if all(np.linalg.norm(xy - p) > 0.08 for p in placed):
                    break
            placed.append(xy)
            q = self._obj_qadr[i]
            d.qpos[q : q + 3] = [*xy, o.half_height]
            d.qpos[q + 3 : q + 7] = [1, 0, 0, 0]
        if self.spec.has_disc:  # same draw order as SO101Env: cube first, then the target
            while True:
                target_xy = self._sample_xy()
                if all(np.linalg.norm(target_xy - p) > 0.08 for p in placed):
                    break
        else:
            # SO101Env samples a (hidden) target for every task; keep the RNG stream identical.
            while True:
                target_xy = self._sample_xy()
                if np.linalg.norm(target_xy - placed[0]) > 0.08:
                    break
            if self.kind == "stack":
                target_xy = placed[1]
        self._target_xy = np.asarray(target_xy)
        home = np.array([0.0, -1.0, 1.0, 1.2, np.pi / 2])
        d.qpos[self._arm_qadr] = home
        d.ctrl[self._arm_act] = home
        d.ctrl[self._grip_act] = GRIPPER_OPEN
        mujoco.mj_forward(m, d)
        self._settle(200)
        self.num_actions = 0
        self.num_invalid = 0
        self.ever_grasped = False
        self.max_cube_height = self.cube_pos[2]
        self.min_reach_dist = self._reach_dist()
        self.initial_place_dist = self._place_dist()
        self.done = False
        self.recording = None
        self.action_log = []
        return self.describe()

    # ------------------------------------------------------------ properties
    @property
    def obj(self) -> Obj:
        return self.objects[0]

    def obj_pos(self, i: int) -> np.ndarray:
        return self.data.xpos[self._obj_body[i]].copy()

    @property
    def target_pos(self) -> np.ndarray:
        if self.kind == "stack":
            return self.obj_pos(1)
        return np.array([*self._target_xy, 0.0])

    def _contacts(self, i: int) -> tuple[set, set]:
        """(gripper bodies touching object i, other geoms touching it)."""
        jaws, others = set(), set()
        g = self._obj_geom[i]
        for k in range(self.data.ncon):
            c = self.data.contact[k]
            if g not in (c.geom1, c.geom2):
                continue
            other = c.geom2 if c.geom1 == g else c.geom1
            body = self.model.geom_bodyid[other]
            (jaws if body in self._gripper_bodies else others).add(body if body in self._gripper_bodies else other)
        return jaws, others

    def is_grasped(self, i: int = 0) -> bool:
        """Object touches both jaws and nothing else (not the table, not another object)."""
        jaws, others = self._contacts(i)
        return len(jaws) == 2 and not others

    def jaw_contact(self, i: int = 0) -> bool:
        return bool(self._contacts(i)[0])

    def _reach_dist(self) -> float:
        """TCP to a point 5 cm above the object's top face... for the train cube this is
        5 cm above its centre, matching SO101Env."""
        return float(np.linalg.norm(self.tcp_pos - (self.cube_pos + [0, 0, 0.05])))

    # ------------------------------------------------------------------ text
    def task_instruction(self) -> str:
        if hasattr(self, "target_colour"):
            return self.spec.instruction(self.seed, colour=self.target_colour)
        return self.spec.instruction(self.seed)

    def _obj_line(self, i: int) -> str:
        o = self.objects[i]
        line = f"{o.label} position: {self._fmt(self.obj_pos(i))} cm"
        if not o.is_train_cube and not (o.shape == "box" and o.size == (0.015,) * 3):
            h = 200 * o.half_height
            line += f", {o.width_cm:.1f} cm wide, {h:.1f} cm tall"
        return line

    def describe(self) -> str:
        lines = [
            f"gripper position: {self._fmt(self.tcp_pos)} cm",
            f"gripper: {'closed' if self.gripper_closed else 'open'}",
        ]
        lines += [self._obj_line(i) for i in self._list_order()]
        if self.spec.has_disc:
            lines.append(f"green target position: {self._fmt(self.target_pos)} cm")
        if len(self.objects) == 1 and self.obj.is_train_cube:
            lines.append(f"holding cube: {'yes' if self.is_grasped() else 'no'}")
        else:
            lines.append(f"holding {self.obj.label}: {'yes' if self.is_grasped() else 'no'}")
        lines.append(f"actions remaining: {self.max_actions - self.num_actions}")
        return "\n".join(lines)

    def _list_order(self) -> list[int]:
        """Objects in the state text. With distractors, sorted by colour name, so the target
        block's line is not always first (that would give the answer away)."""
        idx = list(range(len(self.objects)))
        if hasattr(self, "target_colour"):
            idx.sort(key=lambda i: self.objects[i].label)
        return idx

    def other_on_target(self) -> bool:
        """Any object other than object 0 with its centre inside the disc."""
        return any(np.linalg.norm(self.obj_pos(i)[:2] - self.target_pos[:2]) < TARGET_RADIUS
                   for i in range(1, len(self.objects)))

    # ---------------------------------------------------------------- reward
    def success(self) -> bool:
        if self.kind == "reach":
            return self._reach_dist() < 0.02
        if self.kind == "lift":
            return self.is_grasped() and self.cube_pos[2] > LIFT_HEIGHT
        released = not self.gripper_closed and not self.jaw_contact()
        if self.kind == "place":
            resting = self.cube_pos[2] < self.obj.half_height + 0.005
            return resting and released and self._place_dist() < TARGET_RADIUS and not self.other_on_target()
        # stack: object 0 rests on object 1, centred within 1.5 cm, released
        base = self.obj_pos(1)
        want_z = base[2] + self.objects[1].half_height + self.obj.half_height
        on_top = abs(self.cube_pos[2] - want_z) < STACK_Z_TOL and self._place_dist() < STACK_XY_TOL
        return on_top and released

    def reward(self) -> tuple[float, dict]:
        kind, task = self.kind, self.task
        self.task = kind if kind != "stack" else "place"  # SO101Env.reward branches on the task name
        try:
            score, info = super().reward()
        finally:
            self.task = task
        return score, info


def make_env(task: str, seed: int, max_actions: int = 20) -> RuaEnv:
    return RuaEnv(task, seed=seed, max_actions=max_actions)
