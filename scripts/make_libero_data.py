#!/usr/bin/env python
"""Record scripted-expert episodes on the LIBERO tasks as SFT data, in the SO-101 SFT format.

Same output as scripts/make_teacher_data.py (episodes.jsonl, train.parquet / val.parquet with
`messages` and `tools` as JSON strings, summary.json), so the two sets can be merged with
`make_teacher_data.py --merge`. Messages are OpenAI-style chat with `tool_calls`; the system
prompt is the LIBERO one (rua.libero_env.SYSTEM_PROMPT: same text as SO-101 with a Franka line).

Start layouts are sampled fresh from each task's BDDL regions (seeds from 2_000_000), never
LIBERO's official init states, which stay for evaluation.

    python scripts/make_libero_data.py --tasks libero_spatial,libero_object --n 2000 --out data/sft/libero
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import json
import multiprocessing as mp
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "code" / "rl_training_so101" / "src"), str(REPO / "scripts")]

from rua.tasks import resolve  # noqa: E402

DONE_TEXT = "The task is complete."


def _episode(job: tuple) -> dict:
    i, task, seed, max_actions = job
    from make_teacher_data import Recorder  # noqa: E402
    from so101_rl.prompts import TOOL_SCHEMAS

    from rua.libero_env import LiberoEnv
    from rua.libero_expert import libero_expert_actions

    t0 = time.time()
    env = LiberoEnv(task, seed, max_actions)
    error = None
    try:
        plan = libero_expert_actions(env)
        rec = Recorder(env)
        for name, args in plan:
            rec.turn([(name, args)])
        rec.finish(DONE_TEXT)
    except Exception as e:  # recorded as failed
        rec, error = Recorder(env), f"{type(e).__name__}: {e}"
    score, info = env.reward()
    env.close()
    return {
        "teacher": "scripted",
        "task": task,
        "seed": seed,
        "success": bool(info["success"]),
        "score": score,
        "n_calls": rec.n_calls,
        "seconds": round(time.time() - t0, 2),
        "usage": {"input": 0, "cache_read": 0, "output": 0},
        "error": error,
        "messages": rec.messages,
        "tools": TOOL_SCHEMAS,
    }


def main() -> None:
    from make_teacher_data import write  # noqa: E402

    from rua.libero_env import SFT_SEED_OFFSET

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default="libero_spatial,libero_object", help="rua.tasks selection (LIBERO tasks only)")
    p.add_argument("--n", type=int, default=2000, help="episodes, spread evenly over the tasks")
    p.add_argument("--seed0", type=int, default=0, help="offset within the SFT seed range (use a new one per batch)")
    p.add_argument("--max-actions", type=int, default=20)
    p.add_argument("--workers", type=int, default=max(1, min(20, (os.cpu_count() or 2) - 1)))
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    tasks = resolve(args.tasks)
    per = -(-args.n // len(tasks))
    jobs = [(k, t, SFT_SEED_OFFSET + args.seed0 + k, args.max_actions)
            for j, t in enumerate(tasks) for k in range(j * per, (j + 1) * per)][: args.n]
    random.Random(0).shuffle(jobs)  # spread the slow, memory-hungry drawer task over the run
    args.out.mkdir(parents=True, exist_ok=True)
    part = args.out / "partial.jsonl"  # resume: episodes already recorded are kept
    rows = [json.loads(line) for line in open(part)] if part.exists() else []
    done = {(r["task"], r["seed"]) for r in rows}
    jobs = [j for j in jobs if (j[1], j[2]) not in done]
    total = len(jobs) + len(rows)
    # multiprocessing.Pool, not ProcessPoolExecutor: its max_tasks_per_child deadlocks on Python 3.11.
    # Recycling workers bounds robosuite's memory growth (32 long-lived workers hit a 125 GB limit).
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=2) as pool, open(part, "a") as f:
        for row in pool.imap_unordered(_episode, jobs):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if len(rows) % 20 == 0 or len(rows) == total:
                print(f"{len(rows)}/{total} episodes, {sum(r['success'] for r in rows)} successful", flush=True)
    write(rows, args.out, args.val_frac, None)


if __name__ == "__main__":
    main()
