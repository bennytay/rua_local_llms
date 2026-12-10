"""Missions: chain skills to do something bigger ("clear the table").

Skills are trained one at a time; a mission uses them together. A
planner looks at the camera, picks the next skill, runs it, looks again, and repeats.
The planner is Claude (it needs an API key), or you can give the steps yourself.
Runs in the simulator, or on the real SO-101 with target="real".
"""
from __future__ import annotations

import base64
import io
import json
import time
from typing import Any, Callable

import numpy as np
from PIL import Image

from . import paths, pipeline, skills as skills_mod, tasks
from .sim import goals, robot
from .sim.env import fill

Emit = Callable[[dict[str, Any]], None]
MODEL = "claude-opus-5-5"

PLANNER_SYSTEM = """You are the task planner for a robot arm (an SO-101 with a gripper) on a tabletop.
You don't move the arm yourself. You call trained skills, each of which follows one instruction.

Work like this:
1. Call look to see the table.
2. Pick the next skill and the exact instruction for it (use run_skill), based on what you see.
3. After each skill, look again and check whether it worked. If it didn't, you may retry that step
   (at most twice) or try something else.
4. When the goal is done, or it can't be done with the available skills, call finish with a short
   summary of what happened.

Only use the skills and instructions listed. Keep your messages short."""


def _png(img: np.ndarray) -> dict:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


class Mission:
    def __init__(self, world: str, emit: Emit, target: str = "sim", seed: int = 0, max_skill_seconds: float = 12.0):
        self.world, self.emit, self.target = world, emit, target
        self.id = time.strftime("%Y%m%d-%H%M%S")
        self.dir = paths.missions_dir() / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.spec = tasks.load_task(world)
        self.hz = int(self.spec.get("control_hz", 20))
        self.max_steps = int(max_skill_seconds * self.hz)
        self.video: list[np.ndarray] = []
        self.log: list[dict] = []
        self._policies: dict[tuple[str, int], Any] = {}
        if target == "sim":
            self.env = pipeline.make_env(world)
            self.env.reset(seed, allow_in_fixture=False)
            self.env.set_goal({}, "")
            self.rb = None
        else:
            from .hardware.runtime import RealRobot
            self.env = None
            self.rb = RealRobot(world, self.spec.get("cameras", ["front", "wrist"]), int(self.spec.get("image_size", 96)))
        self.live_label = f"Mission in {world} ({'simulator' if target == 'sim' else 'real robot'})"

    # ------------------------------------------------------------ robot access
    def _observe(self) -> dict:
        return self.env.observe() if self.env else self.rb.observe()

    def _act(self, a):
        if self.env:
            self.env.apply(a)
        else:
            self.rb.act(a)

    def _frame(self) -> np.ndarray:
        return self.env.render_view(480, 360) if self.env else self.rb.overview()[:, :480]

    def _tick(self, step: int, label: str):
        img = self._frame()
        self.video.append(img)
        from .hardware.runtime import _live
        _live(img, {"label": self.live_label, "episode": len(self.log), "step": step, "instruction": label})

    def look(self) -> np.ndarray:
        if self.env:
            return self.env.render_view(640, 480, "front")
        self.rb.observe()
        return next(iter(self.rb.frames.values()))

    def go_home(self, seconds: float = 1.2):
        """Move to the start pose in joint space, so each skill starts where it was trained to."""
        start = self._observe()["state"].astype(np.float64)
        n = max(1, int(seconds * self.hz))
        for k in range(1, n + 1):
            a = np.concatenate([start[:5] + (robot.HOME - start[:5]) * k / n, [1.0]])
            self._act(a)
            self._tick(k, "returning to start pose")
            if self.rb:
                time.sleep(1 / self.hz)

    # ------------------------------------------------------------ skills
    def _policy(self, skill: dict):
        key = (skill["task"], skill["version"])
        if key not in self._policies:
            self._policies[key] = pipeline.load_policy(skill["task"], skill["version"])[2]
        return self._policies[key]

    def run_skill(self, name: str, variables: dict[str, str] | None = None) -> dict:
        skill = skills_mod.get(name)
        variables = variables or {}
        missing = [k for k in (skill.get("variables") or {}) if k not in variables]
        if missing:
            raise ValueError(f"Skill '{name}' needs values for {missing}: options {skill['variables']}")
        for k, v in variables.items():
            if v not in (skill.get("variables") or {}).get(k, []):
                raise ValueError(f"'{v}' isn't a valid {k} for '{name}'. Options: {skill['variables'].get(k)}")
        instruction = fill(skill["instruction"], variables)
        goal = fill(tasks.load_task(skill["task"]).get("goal", {}), variables)
        self.emit({"type": "mission", "kind": "skill_start", "skill": name, "instruction": instruction})
        self.go_home()
        policy = self._policy(skill)
        policy.reset()
        checkable = bool(self.env) and not goals.validate(goal, self.env.scene)
        if self.env:
            self.env.set_goal(goal if checkable else {}, instruction, self.max_steps)
        success, held, t = None, 0, 0
        for t in range(1, self.max_steps + 1):
            t0 = time.time()
            obs = self._observe()
            obs["instruction"] = instruction
            self._act(policy.act(pipeline.policy_obs(policy, obs, self.env.privileged() if self.env else None)))
            self._tick(t, instruction)
            if checkable:
                held = held + 1 if goals.satisfied(self.env.privileged(), goal) else 0
                if held >= 5:
                    success = True
                    break
            if self.rb:
                time.sleep(max(0.0, 1 / self.hz - (time.time() - t0)))
            if pipeline.should_stop():
                break
        if checkable and success is None:
            success = False
        entry = {"skill": name, "instruction": instruction, "steps": t,
                 "success": success, "checked_by": "simulator" if checkable else "planner (look again)"}
        self.log.append(entry)
        self.emit({"type": "mission", "kind": "skill_end", **entry})
        return entry

    def finish(self, summary: str) -> dict:
        name = "mission.mp4"
        if self.video:
            pipeline.save_video(self.video, self.dir / name, fps=self.hz)
        out = {"id": self.id, "world": self.world, "target": self.target, "steps": self.log, "summary": summary,
               "video": f"{self.id}/{name}" if self.video else None, "time": time.time()}
        (self.dir / "mission.json").write_text(json.dumps(out, indent=2))
        if self.env:
            self.env.close()
        if self.rb:
            self.rb.close()
        self.emit({"type": "result", "stage": "mission", **out})
        return out


def run_steps(world: str, steps: list[str], emit: Emit, target: str = "sim", seed: int = 0) -> dict:
    """Run a fixed list of instructions, each matched to a skill. No planner needed."""
    m = Mission(world, emit, target, seed)
    for i, text in enumerate(steps):
        found = skills_mod.match(text)
        if not found:
            m.log.append({"skill": None, "instruction": text, "success": False, "error": "no skill follows this instruction"})
            emit({"type": "mission", "kind": "error", "msg": f"No skill follows '{text}'"})
            continue
        skill, variables = found
        m.run_skill(skill["name"], variables)
        if pipeline.should_stop():
            break
    ok = sum(1 for e in m.log if e.get("success"))
    return m.finish(f"Ran {len(m.log)} step(s); {ok} succeeded.")


def run_planner(world: str, goal: str, emit: Emit, target: str = "sim", seed: int = 0, model: str = MODEL,
                max_turns: int = 30) -> dict:
    """Claude plans: look -> run_skill -> look ... -> finish."""
    import anthropic

    library = skills_mod.list_skills()
    if not library:
        raise RuntimeError("The skill library is empty. Promote a trained student to a skill first.")
    m = Mission(world, emit, target, seed)
    client = anthropic.Anthropic()
    catalogue = [{"skill": s["name"], "instruction": s["instruction"], "variables": s.get("variables") or {},
                  "sim_success_rate": s.get("success_rate")} for s in library]
    tools = [
        {"name": "look", "description": "Photo from the robot's front camera.", "eager_input_streaming": True,
         "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
        {"name": "run_skill", "description": "Run one skill until it succeeds or times out. Returns what happened.",
         "eager_input_streaming": True,
         "input_schema": {"type": "object", "properties": {
             "skill": {"type": "string", "enum": [s["name"] for s in library]},
             "variables": {"type": "object", "description": "Values for the skill's {variables}, e.g. {\"color\": \"red\"}",
                           "additionalProperties": {"type": "string"}}},
             "required": ["skill"], "additionalProperties": False}},
        {"name": "finish", "description": "End the mission with a short summary.", "eager_input_streaming": True,
         "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"],
                          "additionalProperties": False}},
    ]
    messages: list[dict] = [{"role": "user", "content": [
        {"type": "text", "text": f"Goal: {goal}\n\nAvailable skills:\n{json.dumps(catalogue, indent=1)}"}]}]
    emit({"type": "mission", "kind": "goal", "goal": goal})
    summary = None
    for _ in range(max_turns):
        if pipeline.should_stop():
            break
        with client.beta.messages.stream(model=model, max_tokens=16000, system=PLANNER_SYSTEM, tools=tools,
                                         messages=messages, thinking={"type": "adaptive", "display": "summarized"},
                                         output_config={"effort": "medium"}, cache_control={"type": "ephemeral"},
                                         betas=["server-side-fallback-2026-07-01"], fallbacks="default") as stream:
            resp = stream.get_final_message()
        messages.append({"role": "assistant", "content": resp.content})
        for b in resp.content:
            if b.type == "text" and b.text:
                emit({"type": "mission", "kind": "planner", "text": b.text})
        uses = [b for b in resp.content if b.type == "tool_use"]
        if resp.stop_reason in ("refusal", "max_tokens") or not uses:
            break
        results = []
        for b in uses:
            args = b.input if isinstance(b.input, dict) else {}
            try:
                if b.name == "look":
                    content: Any = [{"type": "text", "text": "Front camera:"}, _png(m.look())]
                elif b.name == "run_skill":
                    if not isinstance(args.get("skill"), str):
                        raise ValueError("skill must be a string")
                    vs = args.get("variables") or {}
                    if not isinstance(vs, dict) or not all(isinstance(v, str) for v in vs.values()):
                        raise ValueError("variables must map names to strings")
                    content = json.dumps(m.run_skill(args["skill"], vs))
                elif b.name == "finish":
                    if not isinstance(args.get("summary"), str):
                        raise ValueError("summary must be a string")
                    summary = args["summary"]
                    content = "Mission finished."
                else:
                    raise ValueError(f"Unknown tool {b.name}")
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": content})
            except Exception as e:
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": f"{type(e).__name__}: {e}", "is_error": True})
        messages.append({"role": "user", "content": results})
        if summary is not None:
            break
    return m.finish(summary or "The planner stopped before finishing.")


def list_missions() -> list[dict]:
    out = []
    for d in sorted(paths.missions_dir().glob("*"), reverse=True)[:30]:
        f = d / "mission.json"
        if f.exists():
            out.append(json.loads(f.read_text()))
    return out
