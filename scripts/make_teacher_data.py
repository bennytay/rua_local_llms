"""Record teacher episodes in the SO-101 sim and keep the successful ones as SFT data.

Every model in the sweep is trained SFT then GRPO, and this script makes the SFT set. Episodes
are stored as OpenAI-style chat messages with `tool_calls`, so each model's own chat template
renders them in its native tool-call format (hermes, Qwen3.5 XML, LFM2 Pythonic, FunctionGemma).
The system prompt, opening message, tools and observations are exactly those used in GRPO and eval
(`so101_rl.prompts`).

Teachers:
  scripted  the hand-written expert, free and ~97-100% successful. `--recovery-frac` makes some
            episodes miss the first grasp on purpose and recover, so the data also shows what to
            do after "holding cube: no".
  claude    a frontier model through the Anthropic API (dev time only, never at runtime). Slower
            and paid, but varied; keeps only the episodes it solved. Needs `ant auth login` or
            ANTHROPIC_API_KEY.

    python scripts/make_teacher_data.py --teacher scripted --n 3000 --out data/sft/scripted
    python scripts/make_teacher_data.py --teacher scripted --tasks place_distractors --n 1000 --out data/sft/distractors
    python scripts/make_teacher_data.py --teacher claude --n 300 --out data/sft/claude
    python scripts/make_teacher_data.py --merge data/sft/scripted data/sft/claude --out data/sft/mix

Output in --out: episodes.jsonl (every episode, with outcome and teacher cost), train.parquet and
val.parquet (successful episodes only; columns `messages` and `tools` are JSON strings, read by
`so101_rl.sft_dataset.JsonMessagesSFTDataset`), summary.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "code" / "rl_training_so101" / "src")]

import pandas as pd  # noqa: E402

from so101_rl.prompts import MAX_CALLS_PER_TURN, SYSTEM_PROMPT, TOOL_SCHEMAS, execute_tool, initial_messages  # noqa: E402
from so101_rl.sim.env import TASKS, SO101Env, build_model  # noqa: E402

# Seeds for SFT episodes. RL training uses 0..n_train, RL validation 1_000_000+, so SFT data never
# repeats an episode that GRPO validates on. The eval harness's held-out tasks are separate tasks.
SFT_SEED_OFFSET = 2_000_000

# $ per million tokens (input, output, cache read), for the cost line in summary.json.
PRICES = {"claude-opus-5-5": (4.0, 20.0, 0.20), "claude-sonnet-5-5": (2.0, 10.0, 0.10), "claude-haiku-5-5": (0.10, 0.50, 0.01)}


def train_tasks() -> list[str]:
    """Training tasks of the registry (reach, lift, place, place_distractors), else SO101Env's."""
    try:
        from rua.tasks import is_libero, train_tasks as registry  # type: ignore

        return [t for t in registry() if not is_libero(t)] or list(TASKS)
    except Exception:
        return list(TASKS)


def make_env(task: str, seed: int, max_actions: int):
    """SO101Env for its own tasks (bit-identical to GRPO), RuaEnv for any other registry task."""
    global _MODEL_CACHE
    if task in TASKS:
        if _MODEL_CACHE is None:
            _MODEL_CACHE = build_model()
        return SO101Env(task=task, seed=seed, max_actions=max_actions, model=_MODEL_CACHE)
    from rua.env import RuaEnv

    return RuaEnv(task, seed=seed, max_actions=max_actions)


# ---- episode recording -------------------------------------------------------------------------


class Recorder:
    """Runs tool calls on one env and keeps the OpenAI-style transcript."""

    def __init__(self, env: SO101Env):
        self.env = env
        self.messages = env.initial_messages() if hasattr(env, "initial_messages") else initial_messages(env)
        self.n_calls = 0

    def turn(self, calls: list[tuple[str, dict]], text: str = "") -> list[str]:
        """One assistant turn with up to MAX_CALLS_PER_TURN calls; returns the observations."""
        self.messages.append(
            {
                "role": "assistant",
                "content": text,
                "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls],
            }
        )
        obs = []
        for name, args in calls:
            o = execute_tool(self.env, name, args)
            self.messages.append({"role": "tool", "name": name, "content": o})
            obs.append(o)
            self.n_calls += 1
        return obs

    def finish(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})


def _r(v: float) -> float:
    return round(float(v), 1)


def scripted_episode(env: SO101Env, rng: random.Random, recovery: bool) -> Recorder:
    rec = Recorder(env)
    thing = getattr(env, "obj", None)
    thing = "cube" if thing is None or thing.is_train_cube else thing.label
    cx, cy, cz = env.cube_pos * 100
    if env.task == "reach":
        rec.turn([("move_to", {"x": _r(cx), "y": _r(cy), "z": _r(cz + 5)})])
        rec.finish("The gripper is 5 cm above the cube.")
        return rec
    rec.turn([("open_gripper", {})])
    rec.turn([("move_to", {"x": _r(cx), "y": _r(cy), "z": 6.0})])
    if recovery:  # deliberately miss, then recover the way the system prompt describes
        dx, dy = rng.choice([(2.6, 0), (-2.6, 0), (0, 2.6), (0, -2.6)])
        rec.turn([("move_to", {"x": _r(cx + dx), "y": _r(cy + dy), "z": 1.5})])
        rec.turn([("close_gripper", {})])
        rec.turn([("open_gripper", {})])
        cx, cy, _ = env.cube_pos * 100  # the miss may have nudged the cube; re-read the state
        rec.turn([("move_to", {"x": _r(cx), "y": _r(cy), "z": 6.0})])
    rec.turn([("move_to", {"x": _r(cx), "y": _r(cy), "z": 1.5})])
    rec.turn([("close_gripper", {})])
    rec.turn([("move_to", {"x": _r(cx), "y": _r(cy), "z": 8.0})])
    if env.task == "lift":
        rec.finish(f"The {thing} is grasped and lifted.")
        return rec
    tx, ty, _ = env.target_pos * 100
    rec.turn([("move_to", {"x": _r(tx), "y": _r(ty), "z": 8.0})])
    rec.turn([("move_to", {"x": _r(tx), "y": _r(ty), "z": 2.5})])
    rec.turn([("open_gripper", {})])
    rec.turn([("move_to", {"x": _r(tx), "y": _r(ty), "z": 6.0})])
    rec.finish(f"The {thing} is on the target and released.")
    return rec


def _anthropic_tools() -> list[dict]:
    tools = []
    for s in TOOL_SCHEMAS:
        f = s["function"]
        schema = {**f["parameters"], "additionalProperties": False}
        tools.append({"name": f["name"], "description": f["description"], "input_schema": schema, "strict": True})
    return tools


def claude_episode(env: SO101Env, client, model: str, effort: str, usage: dict) -> Recorder:
    """Let Claude play the episode with the same prompt and tools the small models get."""
    rec = Recorder(env)
    msgs = [{"role": "user", "content": rec.messages[1]["content"]}]
    tools = _anthropic_tools()
    for _ in range(env.max_actions + 1):
        resp = client.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=tools,
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            cache_control={"type": "ephemeral"},
            messages=msgs,
        )
        u = resp.usage
        usage["input"] += u.input_tokens + (u.cache_creation_input_tokens or 0)
        usage["cache_read"] += u.cache_read_input_tokens or 0
        usage["output"] += u.output_tokens
        if resp.stop_reason in ("refusal", "max_tokens"):
            rec.finish("")
            rec.aborted = resp.stop_reason
            return rec
        msgs.append({"role": "assistant", "content": resp.content})  # thinking blocks kept for the API
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            rec.finish(text)
            return rec
        run, extra = uses[:MAX_CALLS_PER_TURN], uses[MAX_CALLS_PER_TURN:]
        obs = rec.turn([(b.name, dict(b.input)) for b in run], text=text)
        results = [{"type": "tool_result", "tool_use_id": b.id, "content": o} for b, o in zip(run, obs)]
        results += [
            {"type": "tool_result", "tool_use_id": b.id, "is_error": True, "content": f"Skipped: at most {MAX_CALLS_PER_TURN} tool calls per turn."}
            for b in extra
        ]
        msgs.append({"role": "user", "content": results})
    rec.finish("")
    return rec


# ---- driver ------------------------------------------------------------------------------------


_MODEL_CACHE = None  # one compiled MuJoCo model per process


def _episode(job: tuple) -> dict:
    """Record episode i. Module-level and seeded per episode, so it gives the same row in any process."""
    i, tasks, teacher, model_name, effort, seed0, max_actions, recovery_frac = job
    seed = SFT_SEED_OFFSET + seed0 + i
    rng = random.Random(seed)
    task = tasks[i % len(tasks)]
    env = make_env(task, seed, max_actions)
    usage = {"input": 0, "cache_read": 0, "output": 0}
    t0 = time.time()
    error = None
    try:
        if teacher == "scripted":
            rec = scripted_episode(env, rng, recovery=task != "reach" and rng.random() < recovery_frac)
        else:
            import anthropic

            rec = claude_episode(env, anthropic.Anthropic(), model_name, effort, usage)
    except Exception as e:  # keep going; the episode is recorded as failed
        rec, error = Recorder(env), f"{type(e).__name__}: {e}"
    score, info = env.reward()
    return {
        "teacher": teacher if teacher == "scripted" else model_name,
        "task": task,
        "seed": seed,
        "success": bool(env.success()),
        "score": score,
        "n_calls": rec.n_calls,
        "seconds": round(time.time() - t0, 2),
        "usage": usage,
        "error": error or getattr(rec, "aborted", None),
        "messages": rec.messages,
        "tools": TOOL_SCHEMAS,
    }


def scripted_workers(value: int | None) -> int:
    """Scripted episodes are pure CPU (MuJoCo), so they run in processes: one core each, capped at 32."""
    if value:
        return value
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    return max(1, min(32, cpus - 2))


def record(args) -> list[dict]:
    tasks = args.tasks.split(",") if args.tasks else train_tasks()
    jobs = [(i, tasks, args.teacher, args.model, args.effort, args.seed0, args.max_actions, args.recovery_frac) for i in range(args.n)]
    if args.teacher == "claude":  # waits on the API: threads
        pool, chunk = ThreadPoolExecutor(args.workers or 8), 1
    else:  # 3,000 episodes took 290 s in one process on the pod
        import multiprocessing as mp

        workers = scripted_workers(args.workers)
        pool, chunk = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")), max(1, min(16, args.n // (workers * 4) or 1))
    rows = []
    with pool:
        for k, row in enumerate(pool.map(_episode, jobs, chunksize=chunk), 1):
            rows.append(row)
            if k % 50 == 0 or k == args.n:
                ok = sum(r["success"] for r in rows)
                print(f"{k}/{args.n} episodes, {ok} successful", flush=True)
    return rows


def write(rows: list[dict], out: Path, val_frac: float, teacher_model: str | None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "episodes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    keep = [r for r in rows if r["success"]]
    random.Random(0).shuffle(keep)
    n_val = max(1, int(len(keep) * val_frac)) if len(keep) > 1 else 0
    for split, part in (("val", keep[:n_val]), ("train", keep[n_val:])):
        df = pd.DataFrame(
            {
                "messages": [json.dumps(r["messages"]) for r in part],
                "tools": [json.dumps(r["tools"]) for r in part],
                "task": [r["task"] for r in part],
                "seed": [r["seed"] for r in part],
                "teacher": [r["teacher"] for r in part],
            }
        )
        df.to_parquet(out / f"{split}.parquet")
    usage = {k: sum(r["usage"][k] for r in rows) for k in ("input", "cache_read", "output")}
    summary = {
        "episodes": len(rows),
        "successful": len(keep),
        "train": len(keep) - n_val,
        "val": n_val,
        "by_task": {
            t: {"episodes": sum(r["task"] == t for r in rows), "successful": sum(r["task"] == t and r["success"] for r in rows)}
            for t in sorted({r["task"] for r in rows})
        },
        "by_teacher": sorted({r["teacher"] for r in rows}),
        "usage_tokens": usage,
    }
    if teacher_model in PRICES:
        pi, po, pc = PRICES[teacher_model]
        summary["teacher_cost_usd"] = round((usage["input"] * pi + usage["output"] * po + usage["cache_read"] * pc) / 1e6, 2)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", choices=["scripted", "claude"], default="scripted")
    p.add_argument("--model", default="claude-opus-5-5", help="Claude model for --teacher claude")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--n", type=int, default=3000, help="episodes to record")
    p.add_argument("--tasks", default=None, help="comma-separated; default: training tasks of the registry")
    p.add_argument("--seed0", type=int, default=0, help="offset within the SFT seed range (use a new one per batch)")
    p.add_argument("--max-actions", type=int, default=20)
    p.add_argument("--recovery-frac", type=float, default=0.25, help="scripted: share of grasp episodes with a deliberate miss")
    p.add_argument("--workers", type=int, default=None, help="episodes in flight (default: claude 8 threads, scripted one process per core up to 32)")
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--merge", nargs="+", type=Path, help="merge earlier --out folders instead of recording")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.merge:
        rows = []
        for d in args.merge:
            rows += [json.loads(line) for line in open(d / "episodes.jsonl")]
        write(rows, args.out, args.val_frac, None)
        return
    rows = record(args)
    write(rows, args.out, args.val_frac, args.model if args.teacher == "claude" else None)


if __name__ == "__main__":
    main()
