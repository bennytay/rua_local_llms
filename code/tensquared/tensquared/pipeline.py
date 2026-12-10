"""The tensquared loop: teacher demos -> train student -> evaluate -> DAgger -> retrain.

Every function takes an `emit(event)` callback for progress, so the same code runs
from the CLI, the dashboard's job runner, or the Claude agent.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from . import data, paths, tasks
from .policies import get_backend
from .sim.env import TensquaredEnv
from .sim.goals import Tracker, describe

Emit = Callable[[dict[str, Any]], None]

EVAL_SEED0 = 1_000_000        # fixed held-out start states so versions are comparable
DEMO_SEED0 = 10_000
DAGGER_SEED0 = 500_000


def _noop(_e):
    pass


def should_stop() -> bool:
    f = os.environ.get("TENSQUARED_STOP_FILE")
    return bool(f) and Path(f).exists()


# ------------------------------------------------------------------ helpers
class LiveView:
    """Writes the latest overview frame to workspace/live/ for the dashboard."""

    def __init__(self, label: str, every: int = 2, task: str | None = None):
        self.label, self.every, self.task = label, every, task
        self.dir = paths.live_dir()

    def update(self, env: TensquaredEnv, episode: int, step: int, extra: dict | None = None, force: bool = False):
        if step % self.every and not force:
            return
        img = Image.fromarray(env.render_view(480, 360))
        tmp = self.dir / "frame.tmp.jpg"
        img.save(tmp, quality=82)
        os.replace(tmp, self.dir / "frame.jpg")
        meta = {"label": self.label, "task": self.task, "episode": episode, "step": step, "time": time.time(),
                "instruction": env.instruction, **(extra or {})}
        (self.dir / "meta.tmp.json").write_text(json.dumps(meta))
        os.replace(self.dir / "meta.tmp.json", self.dir / "meta.json")


def save_video(frames: list[np.ndarray], path: Path, fps: int = 20):
    import imageio.v2 as imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=16)


def rollout(env: TensquaredEnv, seed: int, act_fn, label_fn=None, record=False, video=False,
            live: LiveView | None = None, episode: int = 0, beta: float = 0.0,
            rng: np.random.Generator | None = None, variables: dict | None = None) -> dict:
    """Run one episode. `act_fn(obs, privileged) -> action` drives the robot.

    If `label_fn` is given, every visited state is labelled with label_fn(privileged)
    (DAgger); with probability `beta` per step the label is executed instead.
    """
    obs = env.reset(seed, variables)
    tracker = Tracker(env.goal)
    frames = {"images": {c: [] for c in env.cameras}, "state": [], "action": []}
    vid, done, info = [], False, {"success": False, "t": 0}
    while not done:
        s = env.privileged()
        tracker.update(s)
        a = act_fn(obs, s)
        label = label_fn(s) if label_fn else a
        if label_fn and rng is not None and rng.random() < beta:
            a = label
        if record:
            for c in env.cameras:
                frames["images"][c].append(obs["images"][c])
            frames["state"].append(obs["state"])
            frames["action"].append(label)
        if video:
            vid.append(env.render_view(320, 240))
        if live:
            live.update(env, episode, env.t)
        obs, done, info = env.step(a)
    s = env.privileged()
    tracker.update(s)
    if video:
        vid += [env.render_view(320, 240)] * 6
    return {"success": bool(info["success"]), "steps": info["t"], "frames": frames, "video": vid,
            "instruction": env.instruction, "variables": dict(env.variables),
            "diag": tracker.summary(info["success"], s)}


def make_env(task: str, render: bool = True) -> TensquaredEnv:
    return TensquaredEnv(tasks.load_task(task), tasks.load_scene(task), render=render)


def _reasons(results: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in results:
        if not r["success"]:
            out[r["diag"]["reason"]] = out.get(r["diag"]["reason"], 0) + 1
    return out


def _by_instruction(results: list[dict]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in results:
        b = out.setdefault(r["instruction"], {"episodes": 0, "success": 0})
        b["episodes"] += 1
        b["success"] += int(r["success"])
    return out


def _clear_videos(d: Path):
    if (d / "videos").exists():
        for old in (d / "videos").glob("*.mp4"):
            old.unlink()


def _summary(results: list[dict], seed0: int) -> dict:
    return {"success_rate": sum(r["success"] for r in results) / max(len(results), 1), "episodes": len(results),
            "mean_steps_success": float(np.mean([r["steps"] for r in results if r["success"]] or [0])),
            "failure_reasons": _reasons(results), "by_instruction": _by_instruction(results),
            "failures": [{"seed": seed0 + i, "instruction": r["instruction"], **r["diag"]}
                         for i, r in enumerate(results) if not r["success"]][:12]}


# --------------------------------------------------------------- teacher
def eval_teacher(task: str, n: int = 30, emit: Emit = _noop, videos: int = 3) -> dict:
    """Run the teacher with privileged state on the held-out start states."""
    env = make_env(task, render=False)
    teacher = tasks.load_teacher(task)
    live = LiveView("Checking the teacher", task=task)
    out_dir = paths.runs_dir(task) / "teacher"
    _clear_videos(out_dir)
    results = []
    for i in range(n):
        teacher.reset()
        r = rollout(env, EVAL_SEED0 + i, lambda o, s: teacher.act(s), video=i < videos, live=live, episode=i)
        results.append(r)
        if r["video"]:
            save_video(r["video"], out_dir / "videos" / f"teacher_{i:02d}_{'ok' if r['success'] else 'fail'}.mp4")
        emit({"type": "progress", "stage": "teacher check", "done": i + 1, "total": n,
              "success": sum(x["success"] for x in results)})
        if should_stop():
            break
    env.close()
    res = {**_summary(results, EVAL_SEED0), "time": time.time()}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps(res, indent=2))
    emit({"type": "result", "stage": "teacher check", **{k: res[k] for k in ("success_rate", "episodes", "failure_reasons")}})
    return res


def _target(spec: dict, v: dict) -> str | None:
    from .sim.env import fill
    return fill(spec.get("goal", {}), v).get("object")


def paired_variants(env: TensquaredEnv, spec: dict, seed: int, variants: list[dict]) -> list[dict]:
    """The variants that share one start layout for `seed`: all of them, except any whose
    target object rolled to start inside a fixture (the target never does, so its scene differs)."""
    env.reset(seed, variants[0])
    return [v for v in variants if _target(spec, v) not in env.spawned_in_fixture]


CROSS_CHUNK = 20      # lookahead length for cross-labels (ACT's chunk size)


def _relabel(s: dict, spec: dict, v: dict) -> dict:
    """Privileged state as the teacher would see it if the instruction were variant `v`."""
    from .sim.env import fill
    return {**s, "goal": fill(spec.get("goal", {}), v), "variables": dict(v),
            "instruction": fill(spec.get("instruction", ""), v)}


def _lookahead(env: TensquaredEnv, teacher, s_fn, steps: int) -> np.ndarray:
    """Let `teacher` act for `steps` control steps from the current sim state, then restore it."""
    saved = env.get_sim_state()
    out = []
    for _ in range(steps):
        a = teacher.act(s_fn(env.privileged()))
        out.append(a)
        env.apply(a)
    env.set_sim_state(saved)
    return np.stack(out)


def generate_demos(task: str, n: int = 50, emit: Emit = _noop, round_: int = 0, paired: bool = True,
                   cross_label: bool = True) -> dict:
    """Record `n` successful teacher demos (failed attempts are discarded).

    With task variables and `paired` (the default), every start seed is recorded once per
    variant (same scene, e.g. all three colours), so only the instruction tells the
    trajectories apart and the student has to read it. Unpaired, variants are cycled.

    `cross_label` (paired only): on every frame before the grasp, the teacher for each *other*
    variant is asked what it would do from that exact state, by simulating it for a chunk of
    steps and rewinding. Those frames are saved as extra "cross" episodes with the other
    instruction, so the student sees the same images and joints mapped to different actions
    by the instruction at every step, not only at the start. Without them it learns to keep
    going wherever the arm is already heading.
    """
    env = make_env(task)
    spec = tasks.load_task(task)
    teacher = tasks.load_teacher(task)
    live = LiveView("Recording teacher demos", task=task)
    teacher_eps = [e for e in data.load_index(task) if e["source"] == "teacher"]
    existing = len(teacher_eps)
    variants = tasks._variants(spec)
    cross_label = cross_label and paired and variants != [{}]
    others_t = {json.dumps(v, sort_keys=True): tasks.load_teacher(task) for v in variants} if cross_label else {}
    seed = max([DEMO_SEED0 - 1] + [e.get("seed", 0) for e in teacher_eps]) + 1
    saved, tried, seeds, crossed = 0, 0, 0, 0
    while saved < n and tried < n * 3:
        if variants == [{}]:
            batch = [None]
        elif paired:
            batch = paired_variants(env, spec, seed, variants)
        else:
            batch = [variants[(existing + saved) % len(variants)]]
        for v in batch:
            if saved >= n:
                break
            teacher.reset()
            others = [u for u in batch if u != v] if cross_label else []
            cross = {json.dumps(u, sort_keys=True): [] for u in others}
            pre_grasp = True

            def act(o, s):
                nonlocal pre_grasp
                a = teacher.act(s)
                if pre_grasp and (a[5] < 0.5 or s["gripper"] < 0.9):
                    pre_grasp = False           # cross-label only up to the grasp: never "drop it and go elsewhere"
                if pre_grasp:
                    for u in others:
                        k = json.dumps(u, sort_keys=True)
                        t_u = others_t[k]
                        t_u.reset()
                        cross[k].append(_lookahead(env, t_u, lambda p, u=u: _relabel(p, spec, u), CROSS_CHUNK))
                return a

            r = rollout(env, seed, act, record=True, live=live, episode=saved, variables=v)
            tried += 1
            if r["success"]:
                data.save_episode(task, r["frames"], {"source": "teacher", "round": round_, "seed": seed, "success": True,
                                                      "paired": bool(paired and v is not None),
                                                      "instruction": r["instruction"], "variables": r["variables"]})
                saved += 1
                f = r["frames"]
                for u in others:
                    chunks = cross[json.dumps(u, sort_keys=True)]
                    if len(chunks) < 3:
                        continue
                    k = len(chunks)
                    data.save_episode(task, {"images": {c: im[:k] for c, im in f["images"].items()}, "state": f["state"][:k],
                                             "action": [c[0] for c in chunks], "action_chunk": chunks},
                                      {"source": "cross", "round": round_, "seed": seed, "success": True,
                                       "instruction": fill_instruction(spec, u), "variables": dict(u),
                                       "states_from": r["instruction"]})
                    crossed += 1
            emit({"type": "progress", "stage": "demos", "done": saved, "total": n, "tried": tried})
            if should_stop():
                break
        seed += 1
        seeds += 1
        if should_stop():
            break
    env.close()
    res = {"saved": saved, "tried": tried, "start_states": seeds, "paired": paired, "cross_labelled": crossed,
           "teacher_success_rate": saved / max(tried, 1), "dataset_episodes": len(data.load_index(task))}
    emit({"type": "result", "stage": "demos", **res})
    return res


def fill_instruction(spec: dict, v: dict) -> str:
    from .sim.env import fill
    return fill(spec.get("instruction", ""), v)


# ----------------------------------------------------------------- student
def list_versions(task: str) -> list[dict]:
    out = []
    for d in sorted(paths.runs_dir(task).glob("v*"), key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else -1):
        if not d.name[1:].isdigit() or not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        ev = d / "eval.json"
        meta["eval"] = json.loads(ev.read_text()) if ev.exists() else None
        log = d / "train_log.json"
        meta["train_log"] = json.loads(log.read_text()) if log.exists() else []
        meta["videos"] = sorted(p.name for p in (d / "videos").glob("*.mp4")) if (d / "videos").exists() else []
        out.append(meta)
    return out


def latest_version(task: str) -> int | None:
    """Newest version that finished training. Stopped or failed runs are skipped
    (a stopped one can still be evaluated by asking for its number)."""
    vs = [v for v in list_versions(task) if v.get("status") == "trained"]
    return vs[-1]["version"] if vs else None


def best_version(task: str) -> int | None:
    vs = [v for v in list_versions(task) if v.get("status") == "trained" and v.get("eval")]
    if not vs:
        return latest_version(task)
    return max(vs, key=lambda v: (v["eval"]["success_rate"], v["version"]))["version"]


def train(task: str, emit: Emit = _noop, steps: int | None = None, policy: str | None = None,
          from_scratch: bool = False, config: dict | None = None) -> dict:
    spec = tasks.load_task(task)
    policy = policy or spec.get("policy", "act")
    backend = get_backend(policy)
    episodes = data.load_index(task)
    if not episodes and backend.needs_demos:
        raise RuntimeError("No demos yet. Record teacher demos first.")
    prev = latest_version(task)
    version = max((v["version"] for v in list_versions(task)), default=0) + 1
    out_dir = paths.runs_dir(task) / f"v{version}"
    init_from = None
    if prev and not from_scratch:
        prev_meta = json.loads((paths.runs_dir(task) / f"v{prev}" / "meta.json").read_text())
        if prev_meta["policy"] == policy:
            init_from = paths.runs_dir(task) / f"v{prev}"
    cfg = {**(config or {}), "cameras": spec.get("cameras", ["front", "wrist"])}
    if steps:
        cfg["steps"] = steps
    elif init_from:
        cfg["steps"] = 3000          # fine-tuning needs fewer steps
    elif spec.get("train_steps"):
        cfg["steps"] = int(spec["train_steps"])
    emit({"type": "log", "msg": f"Training {backend.label} v{version} on {len(episodes)} episodes"})
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"version": version, "policy": policy, "created": time.time(), "episodes": len(episodes),
            "by_source": data.summary(task)["by_source"], "parent": init_from.name if init_from else None,
            "status": "training", "steps_planned": cfg.get("steps", backend.default_config().get("steps"))}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    try:
        metrics = backend.train(task, episodes, out_dir, cfg, init_from, emit, should_stop)
    except BaseException:
        meta["status"] = "failed"
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        raise
    meta.update({"status": "stopped" if should_stop() else "trained", "metrics": metrics})
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    emit({"type": "result", "stage": "train", "version": version, **{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))}})
    return meta


def policy_obs(policy, obs: dict, privileged: dict | None) -> dict:
    """Add the simulator's privileged state for policies that need it (the LLM controller).
    Vision students never get it."""
    if not getattr(policy, "needs_privileged", False):
        return obs
    if privileged is None:
        raise RuntimeError("This policy needs object positions from the simulator; it can't run on the real arm.")
    return {**obs, "privileged": privileged}


def load_policy(task: str, version: int | None = None):
    version = version or latest_version(task)
    if not version:
        raise RuntimeError(f"No trained student for '{task}' yet.")
    d = paths.runs_dir(task) / f"v{version}"
    if not (d / "meta.json").exists():
        raise RuntimeError(f"'{task}' has no version v{version}")
    meta = json.loads((d / "meta.json").read_text())
    return version, d, get_backend(meta["policy"]).load(d, tasks.load_task(task))


_load_policy = load_policy


def evaluate(task: str, n: int = 30, emit: Emit = _noop, version: int | None = None, videos: int = 4) -> dict:
    version, d, policy = load_policy(task, version)
    env = make_env(task)
    live = LiveView(f"Evaluating student v{version}", task=task)
    _clear_videos(d)
    results = []
    t0 = time.time()
    act_time = 0.0
    for i in range(n):
        policy.reset()

        def act(o, s):
            nonlocal act_time
            t = time.perf_counter()
            a = policy.act(policy_obs(policy, o, s))
            act_time += time.perf_counter() - t
            return a

        r = rollout(env, EVAL_SEED0 + i, act, video=i < videos, live=live, episode=i)
        results.append(r)
        if r["video"]:
            save_video(r["video"], d / "videos" / f"eval_{i:02d}_{'ok' if r['success'] else 'fail'}.mp4")
        emit({"type": "progress", "stage": "evaluate", "done": i + 1, "total": n,
              "success": sum(x["success"] for x in results)})
        if should_stop():
            break
    env.close()
    total_steps = sum(r["steps"] for r in results)
    res = {"version": version, **_summary(results, EVAL_SEED0),
           "inference_ms": 1000 * act_time / max(total_steps, 1), "seconds": time.time() - t0, "time": time.time()}
    (d / "eval.json").write_text(json.dumps(res, indent=2))
    emit({"type": "result", "stage": "evaluate", **{k: res[k] for k in ("version", "success_rate", "episodes", "failure_reasons", "inference_ms")}})
    return res


def _went_for(s: dict, prev: str | None) -> str | None:
    """Which object the arm committed to: the one it holds, else the one under the closing gripper."""
    from .sim.goals import holding
    if prev:
        return prev
    for n in s["objects"]:
        if holding(s, n):
            return n
    if s["gripper"] < 0.5:
        g = s["grip_pos"]
        n, o = min(s["objects"].items(), key=lambda kv: np.linalg.norm(kv[1]["pos"] - g))
        if np.linalg.norm(o["pos"] - g) < 0.03:
            return n
    return None


def _open_loop(policy, task: str, eps: list[tuple[dict, str]], cams: list[str]) -> dict:
    """Mean |predicted first action - label| over recorded episodes, per joint and gripper."""
    errs = []
    for ep, instruction in eps:
        for t in range(len(ep["action"])):
            obs = {"images": {c: ep[f"images_{c}"][t] for c in cams}, "state": ep["state"][t], "instruction": instruction}
            errs.append(np.abs(policy.predict_chunk(obs)[0] - ep["action"][t]))
    e = np.mean(errs, 0) if errs else np.zeros(6)
    return {"episodes": len(eps), "arm_rad": float(e[:5].mean()), "gripper": float(e[5]), "per_dim": e.tolist()}


def diagnose(task: str, n: int = 8, emit: Emit = _noop, version: int | None = None, open_loop_n: int = 6) -> dict:
    """Does the student read the instruction, and does it generalise?

    1. Instruction check: on `n` held-out start states, run every instruction from the same
       state and record which object the arm went for. Reading the instruction means going
       for the named object, not the same one every time.
    2. Open-loop error: action error on training demos vs teacher demos from unseen start
       states. A large gap means the student memorised its demos.
    """
    version, d, policy = load_policy(task, version)
    if not hasattr(policy, "predict_chunk"):
        raise RuntimeError("diagnose needs a policy with predict_chunk (ACT)")
    spec = tasks.load_task(task)
    variants = tasks._variants(spec)
    env = make_env(task)
    teacher = tasks.load_teacher(task)
    live = LiveView(f"Diagnosing student v{version}", task=task)
    rows, unseen = [], []
    seed = EVAL_SEED0 + 5000
    while len(rows) < n and not should_stop():
        group = paired_variants(env, spec, seed, variants) if variants != [{}] else [None]
        if len(group) < 2 and variants != [{}]:
            seed += 1
            continue
        row = {"seed": seed, "runs": []}
        for v in group:
            policy.reset()
            went: str | None = None

            def act(o, s):
                nonlocal went
                went = _went_for(s, went)
                return policy.act(policy_obs(policy, o, s))

            r = rollout(env, seed, act, live=live, episode=len(rows), variables=v)
            target = _target(spec, v) if v else None
            row["runs"].append({"instruction": r["instruction"], "target": target, "went_for": went,
                                "right_object": went == target, "success": r["success"]})
            if len(unseen) < open_loop_n:       # a teacher demo from this unseen state, for the open-loop check
                teacher.reset()
                t = rollout(env, seed, lambda o, s: teacher.act(s), record=True, variables=v)
                if t["success"]:
                    ep = {f"images_{c}": np.stack(t["frames"]["images"][c]) for c in env.cameras}
                    ep.update(state=np.stack(t["frames"]["state"]), action=np.stack(t["frames"]["action"]))
                    unseen.append((ep, t["instruction"]))
        rows.append(row)
        runs = [x for rw in rows for x in rw["runs"]]
        emit({"type": "progress", "stage": "diagnose", "done": len(rows), "total": n,
              "right_object": sum(x["right_object"] for x in runs), "runs": len(runs)})
        seed += 1
    env.close()
    runs = [x for rw in rows for x in rw["runs"]]
    distinct = [len({x["went_for"] for x in rw["runs"]}) for rw in rows]
    seen_entries = [e for e in data.load_index(task) if e["source"] == "teacher"]
    rng = np.random.default_rng(0)
    picks = rng.choice(len(seen_entries), size=min(open_loop_n, len(seen_entries)), replace=False) if seen_entries else []
    seen = [(data.load_episode(task, seen_entries[i]), seen_entries[i].get("instruction", "")) for i in picks]
    res = {"version": version,
           "instruction_check": {"runs": len(runs), "right_object": sum(x["right_object"] for x in runs),
                                 "success": sum(x["success"] for x in runs),
                                 "right_object_rate": sum(x["right_object"] for x in runs) / max(len(runs), 1),
                                 "chance": 1 / max(len(variants), 1),
                                 "mean_distinct_objects_per_state": float(np.mean(distinct)) if distinct else 0.0,
                                 "states": rows},
           "open_loop": {"seen": _open_loop(policy, task, seen, policy.cams),
                         "unseen": _open_loop(policy, task, unseen, policy.cams)},
           "time": time.time()}
    (d / "diagnose.json").write_text(json.dumps(res, indent=2))
    ic, ol = res["instruction_check"], res["open_loop"]
    emit({"type": "result", "stage": "diagnose", "version": version,
          "right_object": f"{ic['right_object']}/{ic['runs']}", "success": f"{ic['success']}/{ic['runs']}",
          "distinct_objects_per_state": round(ic["mean_distinct_objects_per_state"], 2),
          "open_loop_seen": round(ol["seen"]["arm_rad"], 4), "open_loop_unseen": round(ol["unseen"]["arm_rad"], 4),
          "gripper_seen": round(ol["seen"]["gripper"], 4), "gripper_unseen": round(ol["unseen"]["gripper"], 4)})
    return res


def dagger(task: str, n: int = 20, emit: Emit = _noop, version: int | None = None, beta: float = 0.2) -> dict:
    """Run the student; the teacher labels every state it visits. Saves the labelled episodes."""
    version, _, policy = load_policy(task, version)
    env = make_env(task)
    teacher = tasks.load_teacher(task)
    live = LiveView(f"DAgger with student v{version}", task=task)
    rng = np.random.default_rng(version)
    existing = sum(1 for e in data.load_index(task) if e["source"] == "dagger")
    succ, i = 0, -1
    for i in range(n):
        policy.reset()
        teacher.reset()
        seed = DAGGER_SEED0 + existing + i
        r = rollout(env, seed, lambda o, s: policy.act(policy_obs(policy, o, s)), label_fn=teacher.act, record=True,
                    live=live, episode=i, beta=beta, rng=rng)
        succ += r["success"]
        data.save_episode(task, r["frames"], {"source": "dagger", "round": version, "seed": seed,
                                              "success": r["success"], "student_version": version,
                                              "instruction": r["instruction"], "variables": r["variables"]})
        emit({"type": "progress", "stage": "dagger", "done": i + 1, "total": n, "student_success": succ})
        if should_stop():
            break
    env.close()
    res = {"episodes": i + 1, "student_success_rate": succ / max(i + 1, 1), "student_version": version}
    emit({"type": "result", "stage": "dagger", **res})
    return res


def sim_loop(task: str, rounds: int = 2, demos: int = 60, dagger_n: int = 25, eval_n: int = 30,
             train_steps: int | None = None, emit: Emit = _noop, target: float = 0.95) -> dict:
    """The whole sim loop: demos (if none) -> train -> eval -> [DAgger -> retrain -> eval] x rounds.

    Stops early once the student reaches `target` success.
    """
    history = []
    if not any(e["source"] == "teacher" for e in data.load_index(task)):
        emit({"type": "stage", "stage": "demos"})
        generate_demos(task, demos, emit)
    if latest_version(task) is None:
        emit({"type": "stage", "stage": "train"})
        train(task, emit, steps=train_steps)
        emit({"type": "stage", "stage": "evaluate"})
        history.append(evaluate(task, eval_n, emit))
    for r in range(rounds):
        if should_stop() or (history and history[-1]["success_rate"] >= target):
            break
        emit({"type": "stage", "stage": "dagger", "round": r + 1})
        dagger(task, dagger_n, emit)
        emit({"type": "stage", "stage": "train", "round": r + 1})
        train(task, emit)
        emit({"type": "stage", "stage": "evaluate", "round": r + 1})
        history.append(evaluate(task, eval_n, emit))
    return {"history": [{"version": h["version"], "success_rate": h["success_rate"]} for h in history]}


def scene_preview(task: str, seed: int = 0, cams=("view", "front", "wrist"), variables: dict | None = None) -> dict[str, Any]:
    env = make_env(task)
    env.reset(seed, variables)
    out: dict[str, Any] = {c: (env.render_view(480, 360, c) if c in ("view", "top") else env.render_cam(c)) for c in cams}
    out["instruction"] = env.instruction
    out["goal"] = describe(env.goal) if env.goal else ""
    env.close()
    return out


def episode_frames(task: str, episode_id: int, every: int = 10) -> dict:
    """Frames from a recorded episode, for the dataset browser and the agent."""
    entry = next((e for e in data.load_index(task) if e["id"] == episode_id), None)
    if entry is None:
        raise KeyError(f"No episode {episode_id}")
    ep = data.load_episode(task, entry)
    return {"entry": entry, "ep": ep, "steps": list(range(0, entry["steps"], every))}
