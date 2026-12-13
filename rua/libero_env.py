"""LiberoEnv: LIBERO tasks behind the same text + tool interface as the SO-101 sim.

The model sees privileged object poses as text (names, xyz in cm, size) and acts with the same
three tools: move_to(x, y, z), open_gripper, close_gripper. A Cartesian controller turns each call
into low-level OSC_POSE steps of LIBERO's Franka (gripper pointing down, fixed yaw). Success is
LIBERO's own `check_success()` (the BDDL goal), checked after every low-level step as LIBERO's
eval loop does.

Frame, as in SO-101: origin under the robot base, +x forward, +y left, +z up, z=0 at the surface
the objects stand on (table top, or floor in LIBERO-Object). Units: cm.

Start states: eval seeds (1_000_000 + k, as in the SO-101 harness) use LIBERO's official init
state k % 50 of the task, so `--seeds 50` is the official protocol (50 episodes per task). Seeds at
or above SFT_SEED_OFFSET (2_000_000) instead sample a fresh layout from the task's BDDL regions, so
SFT data never contains an eval start state.

Needs LIBERO-PRO (a superset of LIBERO) and robosuite 1.4: see scripts/setup_libero.sh. No GL, no
torch and no rendering are needed.
"""

from __future__ import annotations

import os
import sys
import threading
import types
import zipfile
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from .tasks import TASKS, TaskSpec

ROOT = Path(__file__).resolve().parents[1]
_SO101_SRC = ROOT / "code" / "rl_training_so101" / "src"
if str(_SO101_SRC) not in sys.path:
    sys.path.insert(0, str(_SO101_SRC))

LIBERO_ROOT = Path(os.environ.get("LIBERO_ROOT", ROOT / "external" / "LIBERO-PRO"))
SFT_SEED_OFFSET = 2_000_000
N_INIT = 50  # official init states (and eval episodes) per task

EMBODIMENT = "You control a Franka Emika Panda robot arm (7 joints, reach about 85 cm from its base) on a table through tool calls."
FINGER_OPEN_CM = 8.0

SYSTEM_PROMPT = f"""{EMBODIMENT}

Coordinate frame (all values in centimetres): the robot base is at the origin, +x points forward \
away from the robot, +y points to the robot's left, +z points up, and the surface the objects stand \
on is z=0. The gripper always points straight down; its reported position is the point between the \
fingertips. The fingers open to {FINGER_OPEN_CM:.0f} cm and close along the y axis (left-right).

Guidelines:
- Each object's position is the centre of its bounding box; its size is the box's extent along x, y and z. \
The fingers close along y, so grasp an object where it is narrower than 8 cm in y. To grasp an object, open the gripper, move above it, lower so the fingertips are about 2 cm below its top, then \
close the gripper. Objects wider than the open fingers (bowls) are grasped by the rim: move above the \
rim point on the bowl's centre line in x, about 0.8 cm inside its edge in y, and lower to about 1 cm below the top.
- Move in small vertical steps near objects: approach from above rather than sweeping sideways at table height.
- To put an object on or in another, carry it above the target, lower until it is just above, then open the gripper.
- After every action you receive the updated state. Check it before the next action.
- If something goes wrong (e.g. "holding: nothing" after closing, or the object was dropped), \
recover: open the gripper, move back above the object and try again.
- You may call up to 4 tools per turn; they run in the order written and you get the state after each.
- When the task is complete, reply with a short message and no tool call."""

# Readable names for LIBERO object categories (the rest: underscores to spaces).
NICE = {
    "akita_black_bowl": "black bowl",
    "glazed_rim_porcelain_ramekin": "ramekin",
    "cookies": "cookie box",
    "flat_stove": "stove",
    "wooden_cabinet": "wooden cabinet",
    "new_salad_dressing": "salad dressing",
}

# Controller
POS_SCALE = 0.05  # m per unit action (OSC_POSE output_max)
ROT_SCALE = 0.5  # rad per unit action
MAX_SPEED = 0.6  # fraction of the max delta per step
POS_TOL = 0.004  # m
MOVE_MAX_STEPS = 150
GRIP_STEPS = 15
WS_MIN = np.array([10.0, -60.0, -2.0])  # cm, clamp box in the base frame
WS_MAX = np.array([95.0, 60.0, 80.0])


def _install_torch_stub() -> None:
    """LIBERO's benchmark module imports torch only to torch.load the init states, which are plain
    pickled numpy arrays. Without torch, load them with pickle instead."""
    try:
        import torch  # noqa: F401
    except ImportError:
        m = types.ModuleType("torch")
        m.load = load_init_states
        sys.modules["torch"] = m


def load_init_states(path, *a, **k) -> np.ndarray:
    try:
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith("data.pkl"))
            return np.asarray(pickle.loads(z.read(name)))
    except zipfile.BadZipFile:
        with open(path, "rb") as f:
            return np.asarray(pickle.load(f))


def _setup_libero() -> None:
    os.environ.setdefault("MUJOCO_GL", "glx")  # robosuite forces EGL at import otherwise; we never render
    if not (LIBERO_ROOT / "libero" / "libero").exists():
        raise FileNotFoundError(f"{LIBERO_ROOT} not found. Run scripts/setup_libero.sh (or set LIBERO_ROOT).")
    if str(LIBERO_ROOT) not in sys.path:
        sys.path.insert(0, str(LIBERO_ROOT))
    cfg_dir = Path(os.environ.setdefault("LIBERO_CONFIG_PATH", str(ROOT / "outputs" / "libero_config")))
    cfg = cfg_dir / "config.yaml"
    if not cfg.exists():  # LIBERO asks on stdin otherwise
        cfg_dir.mkdir(parents=True, exist_ok=True)
        b = LIBERO_ROOT / "libero" / "libero"
        cfg.write_text("".join(f"{k}: {v}\n" for k, v in {
            "benchmark_root": b, "bddl_files": b / "bddl_files", "init_states": b / "init_files",
            "datasets": b.parent / "datasets", "assets": b / "assets"}.items()))
    _install_torch_stub()


def task_files(spec: TaskSpec) -> tuple[Path, Path]:
    b = LIBERO_ROOT / "libero" / "libero"
    folder, name = spec.meta["folder"], spec.meta["libero_name"]
    bddl, init = b / "bddl_files" / folder / f"{name}.bddl", b / "init_files" / folder / f"{name}.pruned_init"
    if not bddl.exists() or not init.exists():
        hint = " LIBERO-PRO perturbation files come from its HF dataset: run scripts/setup_libero.sh." if "swap" in folder else ""
        raise FileNotFoundError(f"missing {bddl if not bddl.exists() else init}.{hint}")
    return bddl, init


# ------------------------------------------------------------------ env cache
# Building a LIBERO env compiles the whole scene (~8 s), so each process keeps built envs per task
# and hands them out one episode at a time.
_POOL: dict[str, list] = defaultdict(list)
_POOL_LOCK = threading.Lock()
_BUILD_LOCK = threading.Lock()  # first-time imports and LIBERO's XML generation are not thread-safe


def _build(spec: TaskSpec):
    with _BUILD_LOCK:
        return _build_locked(spec)


def _build_locked(spec: TaskSpec):
    _setup_libero()
    from libero.libero.envs.env_wrapper import ControlEnv

    bddl, _ = task_files(spec)
    return ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_renderer=False,
                      has_offscreen_renderer=False, horizon=1_000_000, ignore_done=True)


def _acquire(spec: TaskSpec):
    with _POOL_LOCK:
        if _POOL[spec.name]:
            return _POOL[spec.name].pop()
    return _build(spec)


def _release(name: str, env) -> None:
    with _POOL_LOCK:
        _POOL[name].append(env)


def _axisangle(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> axis * angle."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    if ang < 1e-6:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
    return v * ang


class StepResult:
    __slots__ = ("observation", "info")

    def __init__(self, observation: str, info: dict | None = None):
        self.observation, self.info = observation, info or {}


class LiberoEnv:
    """One episode of a LIBERO task. Same skill API as SO101Env / RuaEnv:
    move_to / open_gripper / close_gripper / invalid / describe / success / reward / close."""

    system_prompt = SYSTEM_PROMPT

    def __init__(self, task: str | TaskSpec, seed: int = 0, max_actions: int = 20):
        self.spec = TASKS[task] if isinstance(task, str) else task
        self.task = self.spec.name
        self.kind = self.spec.kind
        self.seed = seed
        self.max_actions = max_actions
        self._env = _acquire(self.spec)
        self.e = self._env.env  # the robosuite env
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self) -> str:
        env, e = self._env, self._env.env
        if self.seed >= SFT_SEED_OFFSET:
            np.random.seed(self.seed % 2**32)
            env.seed(self.seed % 2**32)
            env.reset()
            for _ in range(5):  # settle like LIBERO's init-state generation does
                env.step(np.zeros(7))
            self.init_index = None
        else:
            _, init = task_files(self.spec)
            states = load_init_states(init)
            self.init_index = int(self.seed % len(states))
            env.reset()
            env.set_init_state(states[self.init_index])
        # LIBERO's eval runs 10 no-op steps after setting the init state so objects settle.
        for _ in range(10):
            env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
        m, d = e.sim.model, e.sim.data
        self._base = d.body_xpos[m.body_name2id("robot0_base")].copy()
        self._base_R = d.body_xmat[m.body_name2id("robot0_base")].reshape(3, 3).copy()
        self._surface_z = self._find_surface()
        self._grip_site = m.site_name2id("gripper0_grip_site")
        self._R_down = d.site_xmat[self._grip_site].reshape(3, 3).copy()
        self._R_down = self._level(self._R_down)
        self._grip_cmd = -1.0
        self._names = self._make_names()
        self._geoms = {k: self._collision_geoms(k) for k in self._names}
        self.num_actions = 0
        self.num_invalid = 0
        self.num_steps = 0
        self.ever_success = bool(env.check_success())
        self.ever_grasped = False
        self.done = False
        self.action_log = []
        self.target_obj, self.goal_obj = (list(env.obj_of_interest) + [None, None])[:2]
        self._start = {k: self.obj_pos(k) for k in self._names}
        return self.describe()

    def close(self) -> None:
        if self._env is not None:
            _release(self.spec.name, self._env)
            self._env = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _level(R: np.ndarray) -> np.ndarray:
        """Snap a near-down gripper orientation to exactly down, keeping its yaw."""
        x = R[:, 0].copy()
        x[2] = 0
        x /= np.linalg.norm(x)
        z = np.array([0, 0, -1.0])
        y = np.cross(z, x)
        return np.stack([x, y, z], axis=1)

    def _make_names(self) -> dict[str, str]:
        """LIBERO object id -> display name. Instances of a category are numbered by distance from
        the robot base, never by their BDDL id (the BDDL's _1 is always the target)."""
        e = self.e
        ids = list(e.objects_dict) + list(getattr(e, "fixtures_dict", {}))
        ids = [k for k in ids if k not in ("main_table", "kitchen_table", "floor", "table")]
        cats = defaultdict(list)
        for k in ids:
            base = k.rsplit("_", 1)[0] if k.rsplit("_", 1)[-1].isdigit() else k
            cats[NICE.get(base, base.replace("_", " "))].append(k)
        names = {}
        for cat, ks in cats.items():
            if len(ks) == 1:
                names[ks[0]] = cat
            else:
                ks = sorted(ks, key=lambda k: float(np.linalg.norm(self.to_base(self._body_pos(k))[:2])))
                for i, k in enumerate(ks, 1):
                    names[k] = f"{cat} {i}"
        return names

    def _body_pos(self, k: str) -> np.ndarray:
        return self.e.sim.data.body_xpos[self.e.obj_body_id[k]].copy()

    def _collision_geoms(self, k: str) -> list[int]:
        m = self.e.sim.model
        root = m.body_rootid[self.e.obj_body_id[k]]
        return [g for g in range(m.ngeom)
                if m.body_rootid[m.geom_bodyid[g]] == root and (m.geom_contype[g] or m.geom_conaffinity[g])]

    def _find_surface(self) -> float:
        e = self.e
        off = getattr(e, "workspace_offset", None)
        if "table" in type(e).__name__.lower() or (off is not None and off[2] > 0.3):
            return float(off[2])
        return 0.0  # floor scenes

    # ------------------------------------------------------------ geometry
    def to_base(self, p_world: np.ndarray) -> np.ndarray:
        """World (m) -> task frame (m): base xy origin, z from the surface."""
        q = self._base_R.T @ (np.asarray(p_world) - self._base)
        q[2] = p_world[2] - self._surface_z
        return q

    def to_world(self, p: np.ndarray) -> np.ndarray:
        w = self._base + self._base_R @ np.array([p[0], p[1], 0.0])
        w[2] = p[2] + self._surface_z
        return w

    def aabb(self, k: str) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned box of object k's collision geoms, task frame (m)."""
        m, d = self.e.sim.model, self.e.sim.data
        mm = getattr(m, "_model", m)
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        for g in self._geoms[k]:
            c, h = mm.geom_aabb[g, :3], mm.geom_aabb[g, 3:]
            R = d.geom_xmat[g].reshape(3, 3)
            pts = d.geom_xpos[g] + (c + signs * h) @ R.T
            lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
        if not np.isfinite(lo).all():
            p = self._body_pos(k)
            lo = hi = p
        return self.to_base(lo), self.to_base(hi)

    def obj_pos(self, k: str) -> np.ndarray:
        lo, hi = self.aabb(k)
        return (lo + hi) / 2

    @property
    def tcp_pos(self) -> np.ndarray:
        return self.to_base(self.e.sim.data.site_xpos[self._grip_site])

    @property
    def gripper_closed(self) -> bool:
        return self._grip_cmd > 0

    def held_object(self) -> str | None:
        e = self.e
        g = e.robots[0].gripper
        for k in self._names:
            obj = e.objects_dict.get(k)
            if obj is None:
                continue
            try:
                if e._check_grasp(gripper=g, object_geoms=obj):
                    return k
            except Exception:
                return None
        return None

    # ------------------------------------------------------------------ text
    @staticmethod
    def _fmt(p: np.ndarray) -> str:
        x, y, z = (np.asarray(p) * 100).round(1)
        return f"(x={x:.1f}, y={y:.1f}, z={z:.1f})"

    def task_instruction(self) -> str:
        return self.spec.instruction(self.seed)

    def describe(self) -> str:
        lines = [
            f"gripper position: {self._fmt(self.tcp_pos)} cm",
            f"gripper: {'closed' if self.gripper_closed else 'open'}",
        ]
        for k, name in sorted(self._names.items(), key=lambda kv: kv[1]):
            lo, hi = self.aabb(k)
            sx, sy, sz = 100 * (hi - lo)
            lines.append(f"{name} position: {self._fmt((lo + hi) / 2)} cm, size {sx:.1f} x {sy:.1f} x {sz:.1f} cm")
        held = self.held_object()
        lines.append(f"holding: {self._names[held] if held else 'nothing'}")
        lines.append(f"actions remaining: {self.max_actions - self.num_actions}")
        return "\n".join(lines)

    def initial_messages(self) -> list[dict]:
        user = f"Task: {self.task_instruction()}\n\nCurrent state:\n{self.describe()}"
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}]

    # ------------------------------------------------------------ simulation
    def _step(self, dpos: np.ndarray, drot: np.ndarray) -> None:
        a = np.concatenate([dpos, drot, [self._grip_cmd]])
        self._env.step(a)
        self.num_steps += 1
        if not self.ever_success and self._env.check_success():
            self.ever_success = True
        if not self.ever_grasped and self.target_obj and self.held_object() == self.target_obj:
            self.ever_grasped = True

    def _rot_action(self) -> np.ndarray:
        R = self.e.sim.data.site_xmat[self._grip_site].reshape(3, 3)
        return np.clip(_axisangle(self._R_down @ R.T) / ROT_SCALE, -1, 1)

    def _go(self, target_w: np.ndarray, max_steps: int = MOVE_MAX_STEPS) -> float:
        for i in range(max_steps):
            p = self.e.sim.data.site_xpos[self._grip_site]
            err = target_w - p
            if np.linalg.norm(err) < POS_TOL and i > 2:
                break
            step = err / POS_SCALE
            n = np.linalg.norm(step)
            if n > MAX_SPEED:
                step *= MAX_SPEED / n
            self._step(step, self._rot_action())
        for _ in range(3):  # let it settle
            self._step(np.zeros(3), self._rot_action())
        return float(np.linalg.norm(target_w - self.e.sim.data.site_xpos[self._grip_site]))

    def _grip(self, cmd: float) -> None:
        self._grip_cmd = cmd
        for _ in range(GRIP_STEPS):
            self._step(np.zeros(3), self._rot_action())

    # ---------------------------------------------------------- try/rewind
    _COUNTERS = ("num_actions", "num_invalid", "num_steps", "ever_success", "ever_grasped", "done", "_grip_cmd")

    def snapshot(self) -> tuple:
        """Full sim + episode state, for the scripted expert to try a plan and rewind."""
        return (self.e.sim.get_state().flatten().copy(), {k: getattr(self, k) for k in self._COUNTERS},
                list(self.action_log))

    def restore(self, snap: tuple) -> None:
        state, counters, log = snap
        self.e.sim.set_state_from_flattened(state)
        self.e.sim.forward()
        for k, v in counters.items():
            setattr(self, k, v)
        self.action_log = list(log)

    # --------------------------------------------------------------- skills
    def _pre_action(self) -> str | None:
        if self.done:
            return "The episode is over; no more actions are accepted."
        if self.num_actions >= self.max_actions:
            self.done = True
            return "Action budget exhausted. The episode is over."
        self.num_actions += 1
        return None

    def move_to(self, x: float, y: float, z: float) -> StepResult:
        if (msg := self._pre_action()) is not None:
            return StepResult(msg, {"valid": False})
        self.action_log.append(f"move_to({x:.1f}, {y:.1f}, {z:.1f})")
        req = np.array([x, y, z], dtype=float)
        tgt = np.clip(req, WS_MIN, WS_MAX)
        err = self._go(self.to_world(tgt / 100))
        notes = []
        if not np.allclose(req, tgt):
            notes.append(f"Requested point was outside the workspace and was clamped to {self._fmt(tgt / 100)} cm.")
        if err > 0.01:
            notes.append(f"Target not fully reachable; closest point is {err * 100:.1f} cm away.")
        return StepResult("\n".join(notes + [self.describe()]), {"valid": True, "ik_err": err})

    def open_gripper(self) -> StepResult:
        if (msg := self._pre_action()) is not None:
            return StepResult(msg, {"valid": False})
        self.action_log.append("open_gripper()")
        self._grip(-1.0)
        return StepResult(self.describe(), {"valid": True})

    def close_gripper(self) -> StepResult:
        if (msg := self._pre_action()) is not None:
            return StepResult(msg, {"valid": False})
        self.action_log.append("close_gripper()")
        self._grip(1.0)
        return StepResult(self.describe(), {"valid": True})

    def invalid(self, message: str) -> StepResult:
        self.num_invalid += 1
        return StepResult(message, {"valid": False})

    # --------------------------------------------------------------- reward
    def success(self) -> bool:
        """LIBERO's own goal check, at any low-level step of the episode (as LIBERO's eval)."""
        return self.ever_success or bool(self._env.check_success())

    def reward(self) -> tuple[float, dict]:
        success = self.success()
        t = self.target_obj
        lifted = 0.0
        place_progress = 0.0
        if t:
            lifted = float(np.clip((self.obj_pos(t)[2] - self._start[t][2]) / 0.05, 0, 1))
            if self.goal_obj in self._names:
                d0 = np.linalg.norm(self._start[t][:2] - self._start[self.goal_obj][:2])
                d1 = np.linalg.norm(self.obj_pos(t)[:2] - self.obj_pos(self.goal_obj)[:2])
                place_progress = float(np.clip(1 - d1 / max(d0, 1e-6), 0, 1))
        shaped = 0.15 * self.ever_grasped + 0.1 * lifted + 0.25 * place_progress
        score = (1.0 if success else shaped) - 0.05 * min(self.num_invalid, 4)
        info = {
            "success": float(success),
            "success_at_end": float(bool(self._env.check_success())),
            "ever_grasped": float(self.ever_grasped),
            "num_actions": float(self.num_actions),
            "num_invalid": float(self.num_invalid),
            "num_steps": float(self.num_steps),
            "place_progress": place_progress,
            "init_index": -1.0 if self.init_index is None else float(self.init_index),
        }
        return float(score), info
