"""tensquared: a Claude agent that teaches the robot new skills, using tools.

Claude never teleoperates the robot. It builds scenes, writes and debugs teachers, records
demos, trains and evaluates students, runs DAgger, promotes skills, chains them into
missions, and (only with your approval, per run) runs a skill on the real SO-101.

Conversations persist in workspace/agent/<session>/session.json, so you can follow up.
Each turn runs as a job; while it runs you can send more messages (they reach Claude
between tool calls) and approve or deny real-robot runs.

Messages API with a manual tool loop: every tool runs locally (MuJoCo, PyTorch, the serial
port), some for many minutes. Credentials: ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from . import data, missions, paths, pipeline, skills, tasks
from .inbox import Inbox
from .sim import goals as goals_mod

MODELS = {"claude-opus-5-5": "Claude Opus 5.5", "claude-sonnet-5-5": "Claude Sonnet 5.5"}
MODEL = "claude-opus-5-5"
Emit = Callable[[dict[str, Any]], None]

SYSTEM = """You are tensquared, an agent that teaches a robot arm new skills. You build and train skills; you never drive the robot by hand.

## The platform
- Robot: an SO-101-style arm (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll) with a
  gripper, on a tabletop. Simulated in MuJoCo; a real SO-101 may also be connected.
- state/action = 5 joint angles in radians + gripper (0 closed .. 1 open). Cameras: "front" and "wrist".
- A TASK is a folder: task.json (instruction, goal, episode length, optional {variables}),
  scene.json (objects, fixtures, spawn ranges, randomisation) and teacher.py.
- The TEACHER solves the task in simulation using privileged state (exact poses). The STUDENT (ACT by
  default) learns from teacher demos and sees only camera images, joint state and the instruction.
- A SKILL is a trained student version promoted to the library. MISSIONS chain skills.

## How to develop a skill
1. Understand the request. Use list_tasks / get_task. Reuse or adapt an existing task, or create_task
   from a template, then set_scene / update_task so the sim matches the request (and the photo, if any).
   render_scene to check it looks right.
2. Make the teacher reliable: check_teacher; on failures use inspect_episode to see what happened, fix
   teacher.py with write_teacher, re-check. Aim for >= 95% before recording demos.
3. record_demos (60-150 episodes; about 300 for language-conditioned tasks, which are recorded paired:
   each start state once per variable value, so only the instruction tells the demos apart),
   train_student (from_scratch with more steps when the dataset changed a lot), evaluate_student.
   For language-conditioned tasks, diagnose_student before DAgger: the student must go for the named
   object from the same start state, and open-loop error on unseen states should be close to seen ones.
4. Improve: read failure reasons and the per-instruction breakdown; run_dagger (the teacher labels the
   states the student reaches), retrain (fine-tunes the latest version), re-evaluate. If failures point
   at the scene or teacher, fix those instead. Stop when good enough or progress stalls.
5. promote_skill when a version is good. Use run_mission to check skills chain together.
6. End your turn with a short report: what you built, the numbers, what's left.

## Writing teacher.py
`class Teacher` with `reset()` and `act(s) -> np.ndarray` (6,). act() must be REACTIVE: decide from the
current state only, so it can take over from any state the student reaches (DAgger depends on it).
Use the helpers in tensquared.sim.teach (call them every step; each does the next sensible thing):
  teach.pick(s, obj, lift_to=0.085)        approach, grasp, lift
  teach.place_in(s, obj, fixture)          pick if needed, carry, drop into a bin / onto a pad
  teach.stack_on(s, obj, base)             pick if needed, set down on another object
  teach.push_to(s, obj, goal_xy)           push along the table with the closed gripper
  teach.retreat(s, grip=1.0)               back off toward the home pose
  teach.move_to(s, xyz, roll=None, grip=1.0, step=0.01)   straight-line move of the grip site
  teach.holding(s, obj), teach.goal_done(s), teach.over_fixture(s, obj, fixture), teach.over_object(s, obj, base)
  tensquared.sim.robot: ik(xyz, roll, pitch) -> 5 joints or None, fk(q), HOME, REACH_MIN/REACH_MAX (0.09-0.25 m)
State s: t, arm_q (5,), gripper (0..1), fingers (2,), grip_pos (3,), finger_axis_angle, objects {name:
{pos, yaw, quat, size, shape}}, fixtures {name: {pos, size, type, height}}, goal (filled), variables,
instruction, start_z {name: z}.

## Goals (task.json "goal", may use {variables})
{"type": "lift", "object": o, "height": 0.05} | {"type": "in_fixture", "object": o, "fixture": f,
"release": true} | {"type": "on_top", "object": o, "base": b}. Must hold for 5 steps.

## Scene (scene.json)
objects: [{name, shape: box|cylinder|sphere, size (half-sizes, m), rgba, mass, friction, spawn: {x: [lo,hi],
y: [lo,hi], yaw: [lo,hi], in_fixture: {fixture, p}}}]; fixtures: [{name, type: bin|pad, size: [hx, hy,
wall_h] or [hx, hy], rgba, spawn: {x, y}}]; randomize: {light, color, table, camera}. Spawn regions must stay
0.09-0.25 m from the base, x > 0. Objects must be narrower than the 5.6 cm gripper opening.

## Time and cost
Teacher checks take seconds. Recording 100 demos takes about a minute. Training takes about 10 minutes
per 4000 steps on this Mac; evaluation about a minute. Plan before running slow things.

## Real robot
run_on_robot moves the real arm. It always asks the user to approve first; say what you want to run and
why. Prefer dry_run (the policy runs, nothing moves) before a real run, and keep runs short. Never call it
unless the user asked for real-robot work. Sim success doesn't guarantee real success: sim-only training
usually transfers poorly; real teleoperated demos (recorded on the Robot page) help.

Keep messages short and concrete. Use numbers."""


def _tool(name: str, description: str, props: dict, required: list[str] | None = None) -> dict:
    return {"name": name, "description": description, "eager_input_streaming": True,
            "input_schema": {"type": "object", "properties": props, "required": required or [],
                             "additionalProperties": False}}


T = {"type": "string", "description": "Task name"}
TOOLS = [
    _tool("list_tasks", "All tasks with their instruction, goal, dataset size, best student and promoted skills.", {}),
    _tool("get_task", "task.json, scene.json, teacher.py, dataset summary and student versions for one task.", {"task": T}, ["task"]),
    _tool("create_task", "Create a task by copying a template (pick_cube, place_in_bin, stack_cubes, push_to_target, sort_cubes).",
          {"name": {"type": "string", "description": "lowercase_with_underscores"},
           "template": {"type": "string", "enum": sorted(tasks.TEMPLATES)},
           "title": {"type": "string"}, "instruction": {"type": "string"}}, ["name", "template"]),
    _tool("update_task", "Replace task.json (validated against the scene).",
          {"task": T, "task_json": {"type": "string", "description": "The full task.json document"}}, ["task", "task_json"]),
    _tool("set_scene", "Replace scene.json (validated).",
          {"task": T, "scene_json": {"type": "string", "description": "The full scene.json document"}}, ["task", "scene_json"]),
    _tool("write_teacher", "Replace teacher.py with new Python source.",
          {"task": T, "source": {"type": "string", "description": "Complete teacher.py source"}}, ["task", "source"]),
    _tool("render_scene", "Render a start state: overview, front camera, wrist camera.",
          {"task": T, "seed": {"type": "integer"},
           "variables": {"type": "object", "additionalProperties": {"type": "string"}}}, ["task"]),
    _tool("check_teacher", "Run the teacher on held-out start states. Returns success rate and failure diagnostics.",
          {"task": T, "episodes": {"type": "integer", "minimum": 1, "maximum": 200}}, ["task", "episodes"]),
    _tool("inspect_episode", "Replay one episode: step-by-step privileged trace plus snapshots. For debugging failures.",
          {"task": T, "seed": {"type": "integer"}, "controller": {"type": "string", "enum": ["teacher", "student"]},
           "stride": {"type": "integer", "minimum": 1, "maximum": 20}, "version": {"type": "integer"}},
          ["task", "seed", "controller"]),
    _tool("record_demos", "Record successful teacher demonstrations into the task's dataset.",
          {"task": T, "episodes": {"type": "integer", "minimum": 1, "maximum": 400}}, ["task", "episodes"]),
    _tool("clear_demos", "Delete recorded episodes: all of them, or only one source.",
          {"task": T, "source": {"type": "string", "enum": ["all", "teacher", "cross", "dagger", "real"]}}, ["task", "source"]),
    _tool("train_student", "Train a new student version on the task's dataset. Fine-tunes the latest version unless from_scratch.",
          {"task": T, "steps": {"type": "integer", "minimum": 100, "maximum": 20000}, "from_scratch": {"type": "boolean"}}, ["task"]),
    _tool("evaluate_student", "Evaluate a student version (default: latest) on held-out start states.",
          {"task": T, "episodes": {"type": "integer", "minimum": 1, "maximum": 100}, "version": {"type": "integer"}},
          ["task", "episodes"]),
    _tool("diagnose_student", "Check a student version (default: latest): from the same held-out start state, run every "
                              "instruction and report which object it went for; and compare open-loop action error on "
                              "training demos vs unseen start states (a big gap = memorising).",
          {"task": T, "states": {"type": "integer", "minimum": 1, "maximum": 30}, "version": {"type": "integer"}},
          ["task"]),
    _tool("run_dagger", "Run the latest student; the teacher labels every state it visits. Adds those episodes to the dataset.",
          {"task": T, "episodes": {"type": "integer", "minimum": 1, "maximum": 200},
           "beta": {"type": "number", "minimum": 0, "maximum": 1, "description": "Chance per step the teacher acts instead (default 0.2)"}},
          ["task", "episodes"]),
    _tool("promote_skill", "Add a trained version (default: the best evaluated one) to the skill library.",
          {"task": T, "version": {"type": "integer"}, "name": {"type": "string"}, "description": {"type": "string"}}, ["task"]),
    _tool("list_skills", "The skill library with each skill's instructions and success rate.", {}),
    _tool("run_mission", "In simulation, run a sequence of instructions in a task's scene, each handled by a matching skill. "
                         "The arm returns to its start pose between steps.",
          {"world": {"type": "string", "description": "Task whose scene to use"},
           "steps": {"type": "array", "items": {"type": "string"}, "description": "Instructions, in order"},
           "seed": {"type": "integer"}}, ["world", "steps"]),
    _tool("robot_status", "Whether a real SO-101 is configured and calibrated, and which ports and cameras are set.", {}),
    _tool("run_on_robot", "Run a trained skill on the REAL robot. The user must approve each run. dry_run computes actions "
                          "without moving anything.",
          {"task": T, "version": {"type": "integer"}, "seconds": {"type": "number", "minimum": 2, "maximum": 60},
           "instruction": {"type": "string"}, "dry_run": {"type": "boolean"},
           "reason": {"type": "string", "description": "One sentence for the user: what this run is for"}},
          ["task", "seconds", "dry_run", "reason"]),
]
_SCHEMAS = {t["name"]: t["input_schema"] for t in TOOLS}


def _validate(name: str, args: Any) -> str | None:
    """Tool inputs stream eagerly, so the API doesn't validate them; check them here."""
    if name not in _SCHEMAS:
        return f"Unknown tool {name}"
    if not isinstance(args, dict):
        return "Tool input must be a JSON object"
    schema = _SCHEMAS[name]
    for k in schema["required"]:
        if k not in args:
            return f"Missing required field '{k}'"
    for k, v in args.items():
        spec = schema["properties"].get(k)
        if spec is None:
            return f"Unexpected field '{k}'"
        typ = spec["type"]
        ok = {"string": isinstance(v, str), "integer": isinstance(v, int) and not isinstance(v, bool),
              "number": isinstance(v, (int, float)) and not isinstance(v, bool), "boolean": isinstance(v, bool),
              "array": isinstance(v, list) and all(isinstance(x, str) for x in v),
              "object": isinstance(v, dict) and all(isinstance(x, str) for x in v.values())}[typ]
        if not ok:
            return f"Field '{k}' must be {typ}"
        if ("minimum" in spec and v < spec["minimum"]) or ("maximum" in spec and v > spec["maximum"]):
            return f"Field '{k}' out of range [{spec.get('minimum')}, {spec.get('maximum')}]"
        if "enum" in spec and v not in spec["enum"]:
            return f"Field '{k}' must be one of {spec['enum']}"
    return None


# ------------------------------------------------------------------- sessions
def session_dir(sid: str) -> Path:
    d = paths.sessions_dir() / sid
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_session(sid: str) -> dict:
    f = paths.sessions_dir() / sid / "session.json"
    if not f.exists():
        raise KeyError(f"No session {sid}")
    return json.loads(f.read_text())


def save_session(s: dict):
    s["updated"] = time.time()
    d = session_dir(s["id"])
    tmp = d / "session.tmp.json"
    tmp.write_text(json.dumps(s))
    os.replace(tmp, d / "session.json")


def new_session(title: str, model: str = MODEL) -> dict:
    s = {"id": time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4], "title": title[:80], "created": time.time(),
         "updated": time.time(), "model": model, "messages": [], "jobs": [], "usage": {"input": 0, "output": 0, "cache_read": 0}}
    save_session(s)
    return s


def list_sessions() -> list[dict]:
    out = []
    for f in paths.sessions_dir().glob("*/session.json"):
        try:
            s = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        out.append({k: s.get(k) for k in ("id", "title", "created", "updated", "model", "jobs", "usage")})
    return sorted(out, key=lambda s: s["updated"], reverse=True)


# ------------------------------------------------------------------- tools
class Tools:
    """Implementations. Each returns tool_result content: a string or a list of blocks."""

    def __init__(self, sid: str, emit: Emit, inbox: Inbox):
        self.sid, self.emit, self.inbox = sid, emit, inbox
        self.pending_user: list[str] = []
        self._img_n = len(list(session_dir(sid).glob("img_*.png")))

    def _img(self, img: np.ndarray) -> tuple[dict, str]:
        """An image block for Claude, and a URL for the dashboard."""
        self._img_n += 1
        name = f"img_{self._img_n:04d}.png"
        Image.fromarray(img).save(session_dir(self.sid) / name)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        block = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.standard_b64encode(buf.getvalue()).decode()}}
        return block, f"/files/agent/{self.sid}/{name}"

    def _task(self, task: str):
        if task not in paths.list_tasks():
            raise ValueError(f"No task '{task}'. Existing: {paths.list_tasks()}")

    # ----- tasks
    def list_tasks(self):
        out = []
        promoted = {}
        for s in skills.list_skills():
            promoted.setdefault(s["task"], []).append(s["name"])
        for t in paths.list_tasks():
            spec = tasks.load_task(t)
            vs = pipeline.list_versions(t)
            best = max((v for v in vs if v.get("eval")), key=lambda v: v["eval"]["success_rate"], default=None)
            tev = paths.runs_dir(t) / "teacher" / "eval.json"
            out.append({"task": t, "title": spec.get("title"), "instruction": spec["instruction"],
                        "variables": spec.get("variables"), "goal": spec.get("goal"),
                        "teacher_success": json.loads(tev.read_text())["success_rate"] if tev.exists() else None,
                        "episodes": len(data.load_index(t)), "versions": len(vs),
                        "best_student": {"version": best["version"], "success_rate": best["eval"]["success_rate"]} if best else None,
                        "skills": promoted.get(t, [])})
        return json.dumps(out, indent=1)

    def get_task(self, task: str):
        self._task(task)
        versions = [{"version": v["version"], "policy": v["policy"], "status": v.get("status"), "episodes": v["episodes"],
                     "success_rate": (v["eval"] or {}).get("success_rate"),
                     "by_instruction": (v["eval"] or {}).get("by_instruction")} for v in pipeline.list_versions(task)]
        summ = data.summary(task)
        summ.pop("recent", None)
        return json.dumps({"task.json": tasks.load_task(task), "scene.json": tasks.load_scene(task),
                           "teacher.py": tasks.teacher_source(task), "dataset": summ, "student_versions": versions}, indent=1)

    def create_task(self, name: str, template: str, title: str | None = None, instruction: str | None = None):
        spec = tasks.create(name, template, title, instruction)
        return f"Created task '{name}' from '{template}'.\n" + json.dumps(spec, indent=1)

    def update_task(self, task: str, task_json: str):
        self._task(task)
        try:
            spec = json.loads(task_json)
        except json.JSONDecodeError as e:
            return f"Invalid JSON: {e}"
        spec["name"] = task
        errs = tasks.save_task(task, spec)
        return "Saved task.json" if not errs else "Not saved:\n- " + "\n- ".join(errs)

    def set_scene(self, task: str, scene_json: str):
        self._task(task)
        try:
            scene = json.loads(scene_json)
        except json.JSONDecodeError as e:
            return f"Invalid JSON: {e}"
        errs = tasks.save_scene(task, scene)
        return "Saved scene.json" if not errs else "Not saved:\n- " + "\n- ".join(errs)

    def write_teacher(self, task: str, source: str):
        self._task(task)
        errs = tasks.save_teacher(task, source)
        if errs:
            return "Not saved:\n- " + "\n- ".join(errs)
        try:
            tasks.load_teacher(task)
        except Exception as e:
            return f"Saved, but importing it failed: {type(e).__name__}: {e}"
        return "Saved teacher.py"

    def render_scene(self, task: str, seed: int = 0, variables: dict | None = None):
        self._task(task)
        imgs = pipeline.scene_preview(task, seed, variables=variables)
        view, u1 = self._img(imgs["view"])
        cams, u2 = self._img(np.concatenate([np.asarray(Image.fromarray(imgs["front"]).resize((192, 192))),
                                             np.asarray(Image.fromarray(imgs["wrist"]).resize((192, 192)))], axis=1))
        self.emit({"type": "agent", "kind": "images", "urls": [u1, u2]})
        return [{"type": "text", "text": f"Seed {seed}. Instruction: '{imgs['instruction']}'. Goal: {imgs['goal']}. "
                                         "Overview, then the front and wrist cameras (what the student sees, upscaled)."},
                view, cams]

    # ----- teacher / data
    def check_teacher(self, task: str, episodes: int):
        self._task(task)
        return json.dumps(pipeline.eval_teacher(task, episodes, self.emit), indent=1)

    def inspect_episode(self, task: str, seed: int, controller: str, stride: int = 5, version: int | None = None):
        self._task(task)
        env = pipeline.make_env(task)
        teacher = tasks.load_teacher(task)
        if controller == "student":
            _, _, policy = pipeline.load_policy(task, version)
            policy.reset()
            act = lambda o, s: policy.act(pipeline.policy_obs(policy, o, s))
        else:
            teacher.reset()
            act = lambda o, s: teacher.act(s)
        obs = env.reset(seed)
        rows, snaps, done, info = [], [], False, {"success": False}
        tracker = goals_mod.Tracker(env.goal)
        target = env.goal.get("object")
        while not done:
            s = env.privileged()
            tracker.update(s)
            a = act(obs, s)
            if env.t % stride == 0:
                o = s["objects"].get(target, {})
                rows.append({"t": env.t, "grip": np.round(s["grip_pos"], 3).tolist(),
                             "obj": np.round(o.get("pos", [0, 0, 0]), 3).tolist(), "obj_yaw": round(float(o.get("yaw", 0)), 2),
                             "gripper": round(s["gripper"], 2), "holding": goals_mod.holding(s, target) if target else None,
                             "action": np.round(a, 3).tolist(),
                             "teacher_action": np.round(teacher.act(s), 3).tolist() if controller == "student" else None})
            if env.t % 5 == 0:
                snaps.append((env.t, env.render_view(320, 240)))
            obs, done, info = env.step(a)
        s = env.privileged()
        tracker.update(s)
        snaps.append((env.t, env.render_view(320, 240)))
        env.close()
        blocks: list[dict] = [{"type": "text", "text": json.dumps({
            "seed": seed, "controller": controller, "instruction": env.instruction, "success": info["success"],
            "steps": info.get("t"), "diagnosis": tracker.summary(info["success"], s), "trace": rows})}]
        picks = sorted({round(i * (len(snaps) - 1) / 3) for i in range(4)})
        strip = np.concatenate([snaps[i][1] for i in picks], axis=1)
        blk, url = self._img(strip)
        self.emit({"type": "agent", "kind": "images", "urls": [url]})
        blocks += [{"type": "text", "text": "Overview at steps " + ", ".join(str(snaps[i][0]) for i in picks) + ":"}, blk]
        return blocks

    def record_demos(self, task: str, episodes: int):
        self._task(task)
        return json.dumps(pipeline.generate_demos(task, episodes, self.emit))

    def clear_demos(self, task: str, source: str):
        self._task(task)
        if source == "all":
            n = len(data.load_index(task))
            data.clear(task)
        else:
            n = data.delete_source(task, source)
        return f"Deleted {n} episode(s)."

    # ----- student
    def train_student(self, task: str, steps: int | None = None, from_scratch: bool = False):
        self._task(task)
        meta = pipeline.train(task, self.emit, steps=steps, from_scratch=from_scratch)
        return json.dumps({"version": meta["version"], "status": meta["status"], "metrics": meta.get("metrics"),
                           "episodes": meta["episodes"], "fine_tuned_from": meta.get("parent")})

    def evaluate_student(self, task: str, episodes: int, version: int | None = None):
        self._task(task)
        res = pipeline.evaluate(task, episodes, self.emit, version=version)
        d = paths.runs_dir(task) / f"v{res['version']}" / "videos"
        vids = sorted(p.name for p in d.glob("*.mp4")) if d.exists() else []
        self.emit({"type": "agent", "kind": "videos", "urls": [f"/files/runs/{task}/v{res['version']}/videos/{v}" for v in vids[:4]]})
        return json.dumps(res, indent=1)

    def diagnose_student(self, task: str, states: int = 8, version: int | None = None):
        self._task(task)
        return json.dumps(pipeline.diagnose(task, states, self.emit, version=version), indent=1)

    def run_dagger(self, task: str, episodes: int, beta: float = 0.2):
        self._task(task)
        return json.dumps(pipeline.dagger(task, episodes, self.emit, beta=beta))

    # ----- skills / missions
    def promote_skill(self, task: str, version: int | None = None, name: str | None = None, description: str | None = None):
        self._task(task)
        s = skills.promote(task, version, name, description)
        return json.dumps({k: s[k] for k in ("name", "task", "version", "instructions")})

    def list_skills(self):
        return json.dumps([{k: s.get(k) for k in ("name", "task", "version", "instructions", "success_rate", "by_instruction")}
                           for s in skills.list_skills()], indent=1)

    def run_mission(self, world: str, steps: list[str], seed: int = 0):
        self._task(world)
        res = missions.run_steps(world, steps, self.emit, "sim", seed)
        if res.get("video"):
            self.emit({"type": "agent", "kind": "videos", "urls": [f"/files/missions/{res['video']}"]})
        return json.dumps({k: res[k] for k in ("steps", "summary")}, indent=1)

    # ----- real robot
    def robot_status(self):
        from .hardware.so101 import Calibration, list_ports, load_config
        cfg = load_config()
        return json.dumps({"config": cfg, "ports_seen": [p["device"] for p in list_ports()],
                           "follower_calibrated": Calibration.load("follower").complete,
                           "leader_calibrated": Calibration.load("leader").complete})

    def run_on_robot(self, task: str, seconds: float, dry_run: bool, reason: str, version: int | None = None,
                     instruction: str | None = None):
        self._task(task)
        version = version or pipeline.best_version(task)
        if not version:
            return "No trained student for this task yet. Train one first."
        from .hardware.so101 import Calibration, load_config
        if not load_config().get("follower_port"):
            return "No follower arm is configured. Ask the user to connect the SO-101 on the Robot page first."
        if not Calibration.load("follower").complete:
            return "The follower arm isn't calibrated. Ask the user to calibrate it on the Robot page first."
        approval = self._ask_approval(
            f"{'Dry run' if dry_run else 'Run'} {task} v{version} on the real robot for {seconds:.0f} s",
            reason + ("" if dry_run else " The arm will move. Keep the area clear and a hand near the power switch."))
        if approval is not True:
            return "The user did not approve this run." + (f" They said: {approval}" if isinstance(approval, str) else "")
        from .hardware.runtime import deploy
        res = deploy(self.emit, task, version, seconds, dry_run, instruction, target="real")
        self.emit({"type": "agent", "kind": "videos", "urls": [f"/files/runs/{task}/{res['video']}"]})
        return json.dumps(res)

    def _ask_approval(self, title: str, detail: str) -> bool | str:
        aid = uuid.uuid4().hex[:8]
        self.emit({"type": "approval", "id": aid, "title": title, "detail": detail})
        t0 = time.time()
        while time.time() - t0 < 600:
            for msg in self.inbox.read():
                if msg.get("cmd") == "approval" and msg.get("id") == aid:
                    ok = bool(msg.get("approve"))
                    self.emit({"type": "approval_result", "id": aid, "approved": ok})
                    return True if ok else (msg.get("note") or False)
                if msg.get("cmd") == "message":
                    self.pending_user.append(msg.get("text", ""))
            if pipeline.should_stop():
                return False
            time.sleep(0.3)
        self.emit({"type": "approval_result", "id": aid, "approved": False, "timeout": True})
        return False


def execute(tools: Tools, name: str, args: Any) -> tuple[Any, bool]:
    err = _validate(name, args)
    if err:
        return f"INVALID_INPUT: {err}", True
    try:
        return getattr(tools, name)(**args), False
    except Exception as e:  # report tool failures to Claude so it can react
        return f"{type(e).__name__}: {e}", True


def _summarise(content: Any) -> str:
    if isinstance(content, str):
        return content[:6000]
    return "\n".join(b["text"][:3000] if b["type"] == "text" else "[image]" for b in content)


def _dump(block) -> dict:
    return block.model_dump(mode="json", exclude_none=True) if hasattr(block, "model_dump") else block


def _repair(messages: list[dict]) -> None:
    """If a previous run stopped mid-turn, close any unanswered tool calls."""
    if messages and messages[-1]["role"] == "assistant":
        uses = [b for b in messages[-1]["content"] if isinstance(b, dict) and b.get("type") == "tool_use"]
        if uses:
            messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": b["id"], "is_error": True,
                                                          "content": "Interrupted: the run was stopped before this finished."}
                                                         for b in uses]})


class _Deltas:
    """Batches streamed text so the dashboard shows Claude typing without flooding the event log."""

    def __init__(self, emit: Emit):
        self.emit, self.buf, self.t = emit, {}, time.time()

    def add(self, index: int, kind: str, text: str):
        key = (index, kind)
        self.buf[key] = self.buf.get(key, "") + text
        if time.time() - self.t > 0.15:
            self.flush()

    def flush(self):
        for (index, kind), text in self.buf.items():
            if text:
                self.emit({"type": "agent_delta", "index": index, "kind": kind, "text": text})
        self.buf, self.t = {}, time.time()


def run_agent(session_id: str, prompt: str, emit: Emit, image_path: str | None = None, max_turns: int = 80) -> None:
    import anthropic

    session = load_session(session_id)
    model = session.get("model") or MODEL
    client = anthropic.Anthropic()
    inbox = Inbox()
    tools = Tools(session_id, emit, inbox)
    messages: list[dict] = session["messages"]
    _repair(messages)

    content: list[dict] = []
    if image_path:
        img = Image.open(image_path).convert("RGB")
        img.thumbnail((1280, 1280))
        blk, url = tools._img(np.asarray(img))
        content += [blk, {"type": "text", "text": "(Photo attached by the user: a reference of the real scene.)"}]
        emit({"type": "agent", "kind": "user_image", "urls": [url]})
    content.append({"type": "text", "text": prompt})
    if messages and messages[-1]["role"] == "user":
        messages[-1]["content"] = list(messages[-1]["content"]) + content
    else:
        messages.append({"role": "user", "content": content})
    emit({"type": "agent", "kind": "user", "content": prompt})
    save_session(session)

    for turn in range(max_turns):
        if pipeline.should_stop():
            emit({"type": "log", "msg": "Stopped"})
            break
        deltas = _Deltas(emit)
        json_retries = 0
        while True:
            try:
                with client.beta.messages.stream(
                    model=model,
                    max_tokens=32000,
                    system=SYSTEM,
                    tools=TOOLS,
                    messages=messages,
                    thinking={"type": "adaptive", "display": "summarized"},
                    output_config={"effort": "high"},
                    cache_control={"type": "ephemeral"},
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                ) as stream:
                    emit({"type": "agent_status", "status": "thinking"})
                    for event in stream:
                        if event.type == "content_block_delta":
                            if event.delta.type == "text_delta":
                                deltas.add(event.index, "text", event.delta.text)
                            elif event.delta.type == "thinking_delta":
                                deltas.add(event.index, "thinking", event.delta.thinking)
                        elif event.type == "content_block_start" and event.content_block.type == "tool_use":
                            deltas.flush()
                            emit({"type": "agent_status", "status": "writing", "tool": event.content_block.name})
                    resp = stream.get_final_message()
                break
            except ValueError:
                # Tool input JSON the SDK couldn't parse at all: re-issue the turn (bounded).
                json_retries += 1
                if json_retries > 2:
                    raise
        deltas.flush()

        u = resp.usage
        session["usage"]["input"] += u.input_tokens + (getattr(u, "cache_creation_input_tokens", 0) or 0)
        session["usage"]["output"] += u.output_tokens
        session["usage"]["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
        emit({"type": "agent_usage", **session["usage"]})
        for i, b in enumerate(resp.content):
            if b.type == "thinking" and b.thinking:
                emit({"type": "agent", "kind": "thinking", "index": i, "content": b.thinking})
            elif b.type == "text" and b.text:
                emit({"type": "agent", "kind": "text", "index": i, "content": b.text})
            elif b.type == "tool_use":
                emit({"type": "agent", "kind": "tool_call", "id": b.id, "name": b.name,
                      "input": b.input if isinstance(b.input, dict) else {}})
        messages.append({"role": "assistant", "content": [_dump(b) for b in resp.content]})
        save_session(session)

        if resp.stop_reason == "refusal":
            emit({"type": "error", "msg": "Claude declined to continue this request."})
            break
        if resp.stop_reason == "pause_turn":
            continue
        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        if resp.stop_reason == "max_tokens":
            results = [{"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                        "content": "INVALID_INPUT: the response hit max_tokens before this tool input was complete. Retry more compactly."}
                       for b in tool_uses]
            messages.append({"role": "user", "content": results or [{"type": "text", "text": "Continue."}]})
            save_session(session)
            continue
        if not tool_uses:
            break

        results = []
        for b in tool_uses:
            emit({"type": "agent_status", "status": "running", "tool": b.name})
            out, is_err = execute(tools, b.name, b.input)
            emit({"type": "agent", "kind": "tool_result", "id": b.id, "name": b.name, "is_error": is_err,
                  "content": _summarise(out)})
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": is_err})
            if pipeline.should_stop():
                break
        # Answer any tool calls skipped by a stop, so the history stays valid.
        done_ids = {r["tool_use_id"] for r in results}
        results += [{"type": "tool_result", "tool_use_id": b.id, "is_error": True, "content": "Stopped by the user."}
                    for b in tool_uses if b.id not in done_ids]
        # Messages the user sent while tools ran reach Claude now.
        notes = tools.pending_user + [m.get("text", "") for m in inbox.read() if m.get("cmd") == "message"]
        tools.pending_user = []
        for text in notes:
            if text.strip():
                emit({"type": "agent", "kind": "user", "content": text})
                results.append({"type": "text", "text": f"[Message from the user while you were working]\n{text}"})
        messages.append({"role": "user", "content": results})
        save_session(session)
    else:
        emit({"type": "log", "msg": f"Reached the {max_turns}-turn limit for one run. Send a message to continue."})
    emit({"type": "agent_status", "status": "idle"})
