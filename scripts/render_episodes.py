#!/usr/bin/env python
"""Render episodes from results JSONL to mp4 videos and keyframe sheets, for the write-up.

The sim is deterministic, so an episode is rebuilt from its (task, seed) and replayed from the
tool calls in its JSONL line. No model or server is needed: it works on the baselines and on
any model's eval results after the fact. Each replay is checked against the logged outcome.

    export MUJOCO_GL=egl      # headless GPU rendering on Linux (osmesa = CPU fallback; unset on a Mac)
    python scripts/render_episodes.py results/baselines_30seeds/scripted.jsonl --per-task 1
    python scripts/render_episodes.py results/eval_2026-12-11/*.jsonl --tasks place,stack --per-task 2 --failures

Writes <out>/<label>/<success|fail>/<task>_<seed>.mp4 (+ .json outcome sidecar)
and <task>_<seed>_keyframes.png (the scene after each tool call, captioned).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rua.env import RuaEnv  # noqa: E402
from rua.tasks import resolve  # noqa: E402
from so101_rl.prompts import execute_tool  # noqa: E402


def replay(rec: dict, record: bool = True) -> tuple[RuaEnv, list[int]]:
    """Rebuild the episode; returns the env and the recording index after each call."""
    env = RuaEnv(rec["task"], rec["seed"], rec.get("max_actions", 20))
    if record:
        env.start_recording()
    marks = []
    for c in rec["tool_calls"]:
        if c.get("malformed"):
            env.invalid("Malformed tool call.")
        else:
            execute_tool(env, c["name"], c["args"])
        if record:
            marks.append(len(env.recording) - 1)
    return env, marks


def keyframe_sheet(frames: list[np.ndarray], marks: list[int], calls: list[dict], cols: int = 4) -> np.ndarray:
    from PIL import Image, ImageDraw

    idx = [0] + marks
    labels = ["start"] + [f"{i + 1}. {c['name']}({', '.join(f'{v}' for v in c['args'].values())})"
                          for i, c in enumerate(calls)]
    h, w = frames[0].shape[:2]
    rows = (len(idx) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + 22)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (i, lab) in enumerate(zip(idx, labels)):
        x, y = (k % cols) * w, (k // cols) * (h + 22)
        sheet.paste(Image.fromarray(frames[i]), (x, y + 22))
        draw.text((x + 4, y + 5), lab[:60], fill=(25, 25, 25))
    return np.asarray(sheet)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jsonl", nargs="+", type=Path)
    p.add_argument("--labels", help="comma list of labels to render (default: all in the files)")
    p.add_argument("--tasks", default="all")
    p.add_argument("--per-task", type=int, default=1, help="episodes per (label, task)")
    p.add_argument("--failures", action="store_true", help="prefer failed episodes (for failure-mode figures)")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "media")
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--camera", default="front")
    p.add_argument("--no-video", action="store_true", help="keyframe sheets only")
    p.add_argument("--check-only", action="store_true", help="replay and compare outcomes, render nothing")
    args = p.parse_args()

    tasks = set(resolve(args.tasks))
    labels = set(args.labels.split(",")) if args.labels else None
    recs = [json.loads(line) for f in args.jsonl for line in f.read_text().splitlines() if line.strip()]
    recs = [r for r in recs if r["task"] in tasks and (labels is None or r["label"] in labels)]
    picked, count = [], {}
    for r in sorted(recs, key=lambda r: (r["success"] if args.failures else not r["success"], r["seed"])):
        key = (r["label"], r["task"])
        if count.get(key, 0) < args.per_task:
            count[key] = count.get(key, 0) + 1
            picked.append(r)
    print(f"{len(picked)} episodes to render from {len(recs)} records")

    mismatches = 0
    for r in picked:
        env, marks = replay(r, record=not args.check_only)
        ok = bool(env.success()) == bool(r["success"])
        mismatches += not ok
        tag = "success" if r["success"] else "fail"
        stem = args.out / r["label"].replace("/", "_") / tag / f"{r['task']}_{r['seed']}"
        print(f"{r['label']} {r['task']} seed={r['seed']} logged={tag} replay={'success' if env.success() else 'fail'}"
              f"{'' if ok else '  << MISMATCH (different MuJoCo build or harness version?)'}")
        if args.check_only:
            continue
        import imageio.v2 as imageio
        from so101_rl.media import save_episode_video

        stem.parent.mkdir(parents=True, exist_ok=True)
        if not args.no_video:
            save_episode_video(env, stem.with_suffix(".mp4"), r["instruction"])
        frames = env.render_recording(args.width, args.height, args.camera)
        imageio.imwrite(f"{stem}_keyframes.png", keyframe_sheet(frames, marks, r["tool_calls"]))
    print(f"replay mismatches: {mismatches}/{len(picked)}; media in {args.out}")


if __name__ == "__main__":
    main()
