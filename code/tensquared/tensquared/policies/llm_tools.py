"""RL-trained LLM controller (external/RL_training_SO101) as a tensquared policy.

That repo fine-tunes a text LLM (Qwen2.5 with GRPO, via verl, on a CUDA cluster) to drive an
SO-101 through three tools: move_to(x, y, z) in cm, open_gripper(), close_gripper(). After each
call the model reads the new state as text (gripper and cube positions, "holding cube: yes/no").

This backend runs that model inside tensquared's simulator, so it can be evaluated, promoted to the
skill library and chained in missions like any other skill:

  * Prompts and tool schemas are imported from the submodule, so the model sees the same text
    it was trained on. The state text is rebuilt from tensquared's privileged state in the same format.
  * Each tool call becomes a smooth joint trajectory through tensquared's IK, played out one control
    step at a time; when a turn's calls are done the model is asked for the next turn.
  * The model needs object positions. In sim they come from privileged state. On the real arm,
    `hardware/real_llm.py` builds the same state dict from camera perception and the arm's joint
    readings (with "holding" measured from the gripper), and sets `safety` so every move_to is
    clamped into the safe workspace before it becomes a trajectory.

Where the model runs ("llm" in the task's task.json, or the env vars below):
  mode "openai":   any OpenAI-compatible chat endpoint, e.g. `vllm serve <merged ckpt>` on the GPU
                   box (TENSQUARED_LLM_URL, default http://localhost:8000/v1; TENSQUARED_LLM_MODEL).
  mode "local":    Hugging Face transformers on this Mac (pip install transformers; TENSQUARED_LLM_MODEL
                   = merged checkpoint folder or HF id). Slow but needs no server.
  mode "scripted": the submodule's scripted expert, through the same tool interface. No model;
                   used to check the bridge itself.
Training is not done here: see external/RL_training_SO101/README.md.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from .base import Policy, PolicyBackend

SUBMODULE = Path(__file__).resolve().parents[2] / "external" / "RL_training_SO101"
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

# The model's frame vs tensquared's robot frame.
# The model was trained in rl_training_so101's SO101Env (MuJoCo Menagerie `robotstudio_so101`, pinned in
# scripts/fetch_assets.sh). Its origin is the base mesh origin, 3.88 cm BEHIND the shoulder_pan axis
# (so101.xml: <body name="shoulder" pos="0.0388353 0 0.0624">), table at z = 0, and its "gripper position"
# is the `gripperframe` site, 0.41 cm above the fixed jaw's tip. tensquared's frame (its sim, the real-arm
# FK/IK and camera perception) has its origin ON the pan axis, table at z = 0, and its grip site 1.0 cm
# above the fingertips. So one physical point reads 3.88 cm further forward to the model, and the gripper
# reads 0.59 cm lower. Both axes point the same way (x forward, y left, z up); no rotation.
#   offset_cm       model point = robot point + offset (objects, targets, the gripper)
#   tcp_z_cm        model gripper point minus tensquared's grip site, same fingertip height
#   tcp_lateral_cm  sideways offset of the model's gripper point from the arm's radial plane, to the
#                   left of the arm's pointing direction. The Menagerie arm's gripperframe sits 1.18 cm
#                   off it (the jaws are asymmetric); tensquared's arm has centred jaws, so 0 here. On the
#                   real arm set it from a measured sideways miss (robot config.json "llm_frame").
MODEL_FRAME = {"offset_cm": [3.88, 0.0, 0.0], "tcp_z_cm": -0.59, "tcp_lateral_cm": 0.0}


class ModelFrame:
    """Converts between tensquared's robot frame (m) and the frame the model was trained in (m)."""

    def __init__(self, cfg: dict | None = None):
        cfg = {**MODEL_FRAME, **(cfg or {})}
        self.off = np.asarray(cfg["offset_cm"], float) / 100
        self.tcp = np.array([0.0, 0.0, float(cfg["tcp_z_cm"]) / 100])
        self.lat = float(cfg["tcp_lateral_cm"]) / 100

    def _side(self, g) -> np.ndarray:
        phi = math.atan2(g[1], g[0])
        return self.lat * np.array([-math.sin(phi), math.cos(phi), 0.0])

    def point(self, p) -> np.ndarray:
        """An object or target position, robot frame -> model frame."""
        return np.asarray(p, float) + self.off

    def gripper(self, g) -> np.ndarray:
        """tensquared's grip site (robot frame) -> the model's gripper point."""
        g = np.asarray(g, float)
        return g + self._side(g) + self.tcp + self.off

    def grip_target(self, p) -> np.ndarray:
        """A move_to point (model frame) -> the grip site to send to tensquared's IK (robot frame)."""
        q = np.asarray(p, float) - self.off - self.tcp
        g = q.copy()
        for _ in range(4):                     # the side offset depends on the direction; converges fast
            g = q - self._side(g)
        return g


DEFAULTS = {
    "mode": "openai",                 # openai | local | scripted
    "url": "http://localhost:8000/v1",
    "model": "",                      # served model name, or local checkpoint folder / HF id
    "llm_task": "place",              # which of the RL repo's tasks this is: reach | lift | place
    "max_actions": 20,                # tool-call budget per episode (as in training)
    "max_tokens": 256,
    "settle_s": 0.3,                  # hold after each motion before reporting the state
    "frame": dict(MODEL_FRAME),       # training frame vs robot frame, see MODEL_FRAME
}


def _prompts():
    """The RL repo's prompts module (system prompt, tool schemas, opening message)."""
    src = SUBMODULE / "src"
    if not (src / "so101_rl" / "prompts.py").exists():
        raise RuntimeError("external/RL_training_SO101 is missing. Run: git submodule update --init")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from so101_rl import prompts
    return prompts


def parse_tool_calls(text: str, limit: int) -> list[tuple[str, dict]]:
    """Hermes-style <tool_call> blocks, as in the RL repo's evaluate.py."""
    calls = []
    for body in TOOL_CALL_RE.findall(text or "")[:limit]:
        try:
            call = json.loads(body)
            calls.append((call["name"], call.get("arguments", {}) or {}))
        except (json.JSONDecodeError, KeyError, TypeError):
            calls.append(("__malformed__", {}))
    return calls


# ------------------------------------------------------------------ model clients
class OpenAIClient:
    def __init__(self, url: str, model: str, max_tokens: int):
        self.url, self.model, self.max_tokens = url.rstrip("/"), model, max_tokens

    def __call__(self, messages: list[dict], tools: list[dict]) -> str:
        model = self.model
        if not model:       # use whatever the server serves
            with urllib.request.urlopen(self.url + "/models", timeout=30) as r:
                model = self.model = json.loads(r.read())["data"][0]["id"]
        body = {"model": model, "messages": messages, "tools": tools, "temperature": 0.0,
                "max_tokens": self.max_tokens}
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            msg = json.loads(r.read())["choices"][0]["message"]
        text = msg.get("content") or ""
        # If the server parsed the calls out, put them back as text, as the model wrote them in training.
        for tc in msg.get("tool_calls") or []:
            f = tc["function"]
            args = f.get("arguments")
            args = json.loads(args) if isinstance(args, str) and args else (args or {})
            text += "\n<tool_call>\n" + json.dumps({"name": f["name"], "arguments": args}) + "\n</tool_call>"
        return text


class LocalClient:
    def __init__(self, model: str, max_tokens: int):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise RuntimeError("mode 'local' needs transformers: .venv/bin/pip install transformers") from e
        if not model:
            raise RuntimeError("Set the model (task.json llm.model or TENSQUARED_LLM_MODEL) to a merged checkpoint or HF id")
        from .act import pick_device
        self.torch, self.device, self.max_tokens = torch, pick_device(), max_tokens
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16).to(self.device).eval()

    def __call__(self, messages: list[dict], tools: list[dict]) -> str:
        ids = self.tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_tokens, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class ScriptedClient:
    """The RL repo's scripted expert (sim/scripted.py), replayed as tool calls one turn at a time."""

    HOVER, GRASP, LIFT = 6.0, 1.5, 8.0

    def __init__(self, policy: "LLMToolPolicy"):
        self.p = policy
        self.plan: list[tuple[str, dict]] | None = None

    def __call__(self, messages: list[dict], tools: list[dict]) -> str:
        if self.plan is None:
            cx, cy, cz = (self.p.frame.point(self.p.obj_pos()) * 100).tolist()
            call = lambda x, y, z: ("move_to", {"x": round(x, 1), "y": round(y, 1), "z": round(z, 1)})
            if self.p.cfg["llm_task"] == "reach":
                self.plan = [call(cx, cy, cz + 5)]
            else:
                self.plan = [call(cx, cy, self.HOVER), call(cx, cy, self.GRASP), ("close_gripper", {}), call(cx, cy, self.LIFT)]
                if self.p.cfg["llm_task"] == "place":
                    tx, ty, _ = (self.p.frame.point(self.p.target_pos()) * 100).tolist()
                    self.plan += [call(tx, ty, self.LIFT), call(tx, ty, self.GRASP + 1), ("open_gripper", {}),
                                  call(tx, ty, self.HOVER)]
        turn, self.plan = self.plan[:4], self.plan[4:]
        if not turn:
            return "Done."
        return "\n".join("<tool_call>\n" + json.dumps({"name": n, "arguments": a}) + "\n</tool_call>" for n, a in turn)


# ------------------------------------------------------------------ the policy
class LLMToolPolicy(Policy):
    needs_privileged = True           # act() reads obs["privileged"]; sim only

    def __init__(self, cfg: dict[str, Any], hz: int, safety=None):
        self.cfg, self.hz = cfg, hz
        self.safety = safety          # hardware.safety.SafetyGuard on the real arm, None in sim
        self.frame = ModelFrame(cfg.get("frame"))
        self.prompts = _prompts()
        mode = cfg["mode"]
        if mode == "openai":
            self.client = OpenAIClient(cfg["url"], cfg["model"], cfg["max_tokens"])
        elif mode == "local":
            self.client = LocalClient(cfg["model"], cfg["max_tokens"])
        elif mode == "scripted":
            self.client = None
        else:
            raise ValueError(f"Unknown llm mode '{mode}' (openai, local or scripted)")
        self.reset()

    def reset(self):
        self.messages: list[dict] = []
        self.pending: list[tuple[str, dict]] = []       # tool calls left in this turn
        self.traj: list[np.ndarray] = []                # joint targets still to play for the current call
        self.note = ""                                  # extra text for the current call's observation
        self.cmd: np.ndarray | None = None              # last commanded action
        self.n_actions = self.n_invalid = 0
        self.finished = False
        self._reporting = False
        self.s: dict = {}
        self.turn_times: list[float] = []               # seconds per model call (project metric)
        if self.cfg["mode"] == "scripted":
            self.client = ScriptedClient(self)

    # ----- what the model sees (same text as SO101Env.describe in the RL repo)
    def _goal_names(self) -> tuple[str, str | None]:
        g = self.s.get("goal") or {}
        obj = g.get("object") or next(iter(self.s["objects"]))
        return obj, g.get("fixture")

    def obj_pos(self) -> np.ndarray:
        return np.asarray(self.s["objects"][self._goal_names()[0]]["pos"], float)

    def target_pos(self) -> np.ndarray:
        fx = self._goal_names()[1]
        if not fx:
            raise RuntimeError("The 'place' task needs a goal fixture (a pad) in this scene")
        return np.array([*self.s["fixtures"][fx]["pos"][:2], 0.0])

    @staticmethod
    def _fmt(p) -> str:
        x, y, z = (np.asarray(p, float) * 100).round(1)
        return f"(x={x:.1f}, y={y:.1f}, z={z:.1f})"

    def task_instruction(self) -> str:
        t = self.cfg["llm_task"]
        if t == "reach":
            return "Move the gripper so it is 5 cm directly above the red cube, then say you are done."
        if t == "lift":
            return "Pick up the red cube and lift it until its z is at least 5 cm, then say you are done."
        return "Pick up the red cube and place it on the green target disc, release it, then say you are done."

    def describe(self) -> str:
        from ..sim.goals import holding
        closed = self.cmd is not None and self.cmd[5] < 0.5
        f = self.frame                  # every position in the frame the model was trained in
        lines = [f"gripper position: {self._fmt(f.gripper(self.s['grip_pos']))} cm",
                 f"gripper: {'closed' if closed else 'open'}",
                 f"red cube position: {self._fmt(f.point(self.obj_pos()))} cm"]
        if self.cfg["llm_task"] == "place":
            lines.append(f"green target position: {self._fmt(f.point(self.target_pos()))} cm")
        held = self.s["holding"] if "holding" in self.s else holding(self.s, self._goal_names()[0])
        lines.append(f"holding cube: {'yes' if held else 'no'}")
        lines.append(f"actions remaining: {self.cfg['max_actions'] - self.n_actions}")
        return "\n".join(lines)

    # ----- tools -> joint trajectories
    def _plan_motion(self, q_target: np.ndarray, grip: float, duration: float):
        q0 = self.cmd.copy()
        target = np.concatenate([q_target, [grip]])
        n = max(1, round(duration * self.hz))
        s = np.arange(1, n + 1) / n
        s = s * s * (3 - 2 * s)
        self.traj = [q0 + k * (target - q0) for k in s] + [target] * max(1, round(self.cfg["settle_s"] * self.hz))

    def _reachable(self, p: np.ndarray, roll: float) -> tuple[np.ndarray, float]:
        """IK for p, or for the nearest reachable point along the line from the shoulder (with the error)."""
        from ..sim import robot
        q = robot.ik(p, roll)
        if q is not None:
            return q, 0.0
        centre = np.array([0.0, 0.0, robot.BASE_Z])
        lo, hi, best = 0.0, 1.0, None
        for _ in range(20):
            mid = (lo + hi) / 2
            q = robot.ik(centre + mid * (p - centre), roll)
            if q is not None:
                lo, best = mid, q
            else:
                hi = mid
        if best is None:
            return self.cmd[:5].copy(), float(np.linalg.norm(p - self.s["grip_pos"]))
        return best, float(np.linalg.norm(p - (centre + lo * (p - centre))))

    def _start_call(self, name: str, args: dict) -> str | None:
        """Begin one tool call. Returns an observation now if nothing moves (invalid call / no budget)."""
        from ..sim import robot
        tools = [t["function"]["name"] for t in self.prompts.TOOL_SCHEMAS]
        if name == "__malformed__":
            self.n_invalid += 1
            return "Malformed tool call JSON."
        if name not in tools:
            self.n_invalid += 1
            return f"Unknown tool {name!r}. Available tools: {tools}"
        if self.n_actions >= self.cfg["max_actions"]:
            self.finished = True
            return "Action budget exhausted. The episode is over."
        if name == "move_to":
            missing = [k for k in ("x", "y", "z") if k not in args]
            if missing:
                self.n_invalid += 1
                return f"move_to is missing arguments: {missing}"
            try:
                req = np.array([float(args["x"]), float(args["y"]), float(args["z"])])
            except (TypeError, ValueError) as e:
                self.n_invalid += 1
                return f"Invalid arguments for {name}: {e}"
        self.n_actions += 1
        grip = float(self.cmd[5])
        if name == "move_to":
            cm = np.clip(req, [-10.0, -35.0, 0.0], [40.0, 35.0, 30.0])     # the RL env's workspace limits (model frame)
            p = self.frame.grip_target(cm / 100)                            # -> tensquared grip site, robot frame
            safe_note = False
            if self.safety is not None:                                     # real arm: safe workspace box
                pc, why = self.safety.clamp_target(p * 100)
                p, safe_note = pc / 100, bool(why)
            # The model doesn't control the wrist: keep the jaws square to a yaw-0 cube, as in training.
            roll = robot.roll_for_yaw(math.atan2(p[1], p[0]), 0.0, math.pi / 2)
            q, err = self._reachable(p if self.safety is None else self.safety.ik_target(p), roll)
            notes = []
            shown = self.frame.gripper(p)                                   # what was kept, in the model's frame
            if not np.allclose(req, cm) or safe_note:
                where = "the safe workspace" if safe_note else "the workspace"
                notes.append(f"Requested point was outside {where} and was clamped to {self._fmt(shown)} cm.")
            if err > 0.01:
                notes.append(f"Target not fully reachable; closest point is {err * 100:.1f} cm away.")
            self.note = "\n".join(notes)
            dist = float(np.linalg.norm(q - self.cmd[:5]))
            duration = float(np.clip(dist / 1.5, 0.4, 1.5))
            if self.safety is not None:
                # Slow enough that the joint speed cap never has to step in (smoothstep peaks at 1.5x the mean
                # speed), so the arm is where the plan says when the state is reported.
                worst = float(np.max(np.abs(q - self.cmd[:5])))
                duration = max(duration, 1.6 * worst / self.safety.limits.max_joint_speed)
            self._plan_motion(q, grip, duration)
        else:
            self.note = ""
            closing = name == "close_gripper"
            self._plan_motion(self.cmd[:5], 0.0 if closing else 1.0, 0.6 if closing else 0.4)
        return None

    def _assistant_turn(self):
        tools = self.prompts.TOOL_SCHEMAS
        import time
        t0 = time.time()
        text = self.client(self.messages, tools)
        self.turn_times.append(time.time() - t0)
        self.messages.append({"role": "assistant", "content": text})
        self.pending = parse_tool_calls(text, self.prompts.MAX_CALLS_PER_TURN)
        if not self.pending:
            self.finished = True        # the model says it's done

    def _advance(self):
        """Run tool calls until one needs motion, the model finishes, or the budget runs out."""
        while not self.traj and not self.finished:
            if not self.pending:
                if self.n_actions >= self.cfg["max_actions"]:
                    self.finished = True
                    break
                self._assistant_turn()
                continue
            name, args = self.pending.pop(0)
            obs = self._start_call(name, args)
            if obs is not None:
                self.messages.append({"role": "tool", "content": obs})

    def act(self, obs):
        if "privileged" not in obs:
            raise RuntimeError("The LLM controller needs object positions: from the simulator, or on the real arm "
                               "from camera perception (cli robot-llm).")
        self.s = obs["privileged"]
        if self.cmd is None:
            self.cmd = np.concatenate([np.asarray(self.s["arm_q"], float), [1.0 if self.s["gripper"] > 0.5 else 0.0]])
            self.messages[:] = self.prompts.initial_messages(self)     # uses task_instruction() and describe()
        if self._reporting and not self.traj:
            # The last call's motion and settle hold have now run: report the state it reached.
            self.messages.append({"role": "tool", "content": "\n".join(x for x in (self.note, self.describe()) if x)})
            self._reporting = False
        if not self.traj:
            self._advance()
        if self.traj:
            self.cmd = self.traj.pop(0)
            self._reporting = not self.traj
        return self.cmd.copy()


class LLMToolsBackend(PolicyBackend):
    name = "llm_tools"
    label = "LLM controller (RL)"
    description = ("A text LLM fine-tuned with RL (external/RL_training_SO101) that calls move_to / open / close. "
                   "Trained on a GPU cluster; runs here in simulation only.")
    trains_locally = False
    needs_demos = False

    def default_config(self) -> dict[str, Any]:
        return dict(DEFAULTS)

    def train(self, task, episodes, out_dir, config, init_from, emit, should_stop):
        from .. import tasks
        cfg = {**DEFAULTS, **(tasks.load_task(task).get("llm") or {}),
               **{k: v for k, v in config.items() if k in DEFAULTS}}
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "llm.json").write_text(json.dumps(cfg, indent=2))
        emit({"type": "log", "msg": "The LLM controller is trained with GRPO on a GPU machine "
                                     "(external/RL_training_SO101: scripts/train_grpo.sh, then merge the checkpoint). "
                                     f"Wrote llm.json (mode={cfg['mode']}); point it at the served or merged model."})
        return {"remote": True, "mode": cfg["mode"], "llm_task": cfg["llm_task"]}

    def load(self, ckpt_dir, task_spec):
        f = ckpt_dir / "llm.json"
        cfg = {**DEFAULTS, **(task_spec.get("llm") or {}), **(json.loads(f.read_text()) if f.exists() else {})}
        cfg["url"] = os.environ.get("TENSQUARED_LLM_URL", cfg["url"])
        cfg["model"] = os.environ.get("TENSQUARED_LLM_MODEL", cfg["model"])
        cfg["mode"] = os.environ.get("TENSQUARED_LLM_MODE", cfg["mode"])
        return LLMToolPolicy(cfg, int(task_spec.get("control_hz", 20)))
