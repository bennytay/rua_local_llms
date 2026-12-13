#!/usr/bin/env python
"""Evaluate models x tasks x seeds in the SO-101 sim; one JSONL line per episode.

Any OpenAI-compatible endpoint works. Examples:

  # floor and ceiling baselines (CPU only, no model)
  python scripts/eval_all.py --models scripted,random --tasks all --seeds 10

  # the whole lineup on an H100: starts `vllm serve` for each model in turn
  python scripts/eval_all.py --models all --serve vllm --tasks all --seeds 5

  # one model already being served (mlx_lm.server / llama-server / vLLM)
  python scripts/eval_all.py --models Qwen/Qwen2.5-1.5B-Instruct --base-url http://localhost:8080/v1

  # a checkpoint served under another name: give its family explicitly
  python scripts/eval_all.py --models /ckpt/qwen3.5-0.8b-step60 --family qwen3.5 --label q35-0.8b-grpo60 --serve vllm

  # frontier ceiling (paid API; needs the key in the environment)
  python scripts/eval_all.py --models claude-opus-5-5 --family api --base-url https://api.anthropic.com/v1/ \
      --api-key-env ANTHROPIC_API_KEY --tool-choice auto

  # LIBERO-Spatial, LIBERO-Object and LIBERO-PRO Position (official protocol: 50 init states per task)
  python scripts/eval_all.py --models scripted --tasks libero --seeds 50
  python scripts/eval_all.py --models Qwen/Qwen2.5-1.5B-Instruct --tasks libero_spatial,libero_object --seeds 50

  # zero-shot smoke run: 1 seed on 5 tasks, flags format breakage
  python scripts/eval_all.py --models all --serve vllm --smoke

Writes results/<run_id>/<label>.jsonl (resumes if re-run) and prints success and time per turn.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rua.families import get_family  # noqa: E402
from rua.lineup import select  # noqa: E402
from rua.runner import BASELINES, EVAL_SEED_OFFSET, OpenAIChatPolicy, model_info, run_many, summarize  # noqa: E402
from rua.tasks import resolve  # noqa: E402

SMOKE_TASKS = "reach,lift,place,stack,lift_cylinder"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(base_url: str, proc: subprocess.Popen | None, timeout: float) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=5):
                return
        except Exception:
            time.sleep(3)
    raise TimeoutError(f"{base_url} not ready after {timeout:.0f}s")


def start_vllm(model: str, port: int, args, log_path: Path) -> subprocess.Popen:
    if not shutil.which("vllm"):
        raise SystemExit("vllm not found; install it or use --serve none with --base-url")
    cmd = ["vllm", "serve", model, "--port", str(port), "--max-model-len", str(args.max_model_len),
           "--gpu-memory-utilization", str(args.gpu_mem), "--served-model-name", model]
    if args.tool_choice == "auto":
        fam = get_family(args.family or model)
        if fam.vllm_tool_parser:
            cmd += ["--enable-auto-tool-choice", "--tool-call-parser", fam.vllm_tool_parser]
    cmd += args.vllm_arg
    print("$", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="all", help="'all', lineup labels, HF ids / served names, or scripted,random")
    p.add_argument("--family", help="force a parser family (qwen2.5, qwen3.5, lfm2.5, functiongemma, api)")
    p.add_argument("--label", help="results label (single model only)")
    p.add_argument("--tasks", default="all", help="all (every SO-101 task) | train | held_out | libero | libero_spatial | libero_object | "
                        "libero_pro_position | group | comma list")
    p.add_argument("--seeds", type=int, default=5, help="episodes per task (seeds 1_000_000..; on LIBERO tasks seed k is official init state k)")
    p.add_argument("--smoke", action="store_true", help=f"1 seed on {SMOKE_TASKS}")
    p.add_argument("--serve", choices=["none", "vllm"], default="none")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--tool-choice", default=None,
                   help="sent as tool_choice. Default: 'none' for local families (the harness parses the raw text, "
                        "same on every server), 'auto' for --family api")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-actions", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--run-id", default=f"eval_{date.today().isoformat()}")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--vllm-arg", action="append", default=[], help="extra arg for vllm serve (repeatable)")
    p.add_argument("--ready-timeout", type=float, default=900)
    args = p.parse_args()

    tasks = resolve(SMOKE_TASKS if args.smoke else args.tasks)
    seeds = [EVAL_SEED_OFFSET + k for k in range(1 if args.smoke else args.seeds)]
    models = select(args.models)
    if args.label and len(models) != 1:
        p.error("--label needs exactly one model")
    out_dir = args.out / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get(args.api_key_env, "EMPTY")
    all_recs = []

    for m in models:
        model = m["model"]
        if model in BASELINES:
            info = model_info(model, label=args.label or m["label"])
            factory = lambda model=model: model  # noqa: E731
            proc, base_url = None, None
        else:
            proc, base_url = None, args.base_url
            if args.serve == "vllm":
                port = free_port()
                base_url = f"http://127.0.0.1:{port}/v1"
                proc = start_vllm(model, port, args, out_dir / f"{m['label']}.vllm.log")
            fam = args.family or get_family(model).name
            tool_choice = args.tool_choice or ("auto" if fam == "api" else "none")
            info = model_info(model, label=args.label or m["label"], family=fam, base_url=base_url, size_b=m["size_b"])
            info.extra = {"tool_choice": tool_choice, "temperature": args.temperature, "max_tokens": args.max_tokens}
            factory = lambda model=model, fam=fam, base_url=base_url, tc=tool_choice: OpenAIChatPolicy(  # noqa: E731
                model, base_url, api_key=api_key, family=fam, max_tokens=args.max_tokens,
                temperature=args.temperature, tool_choice=None if tc == "omit" else tc)
        try:
            if base_url:
                wait_ready(base_url, proc, args.ready_timeout)
            out = out_dir / f"{info.label.replace('/', '_')}.jsonl"
            print(f"== {info.label} ({info.model}, family {info.family}) -> {out}", flush=True)
            recs = asyncio.run(run_many(factory, info, tasks, seeds, out, args.run_id,
                                        concurrency=args.concurrency, max_actions=args.max_actions))
            all_recs += [json.loads(line) for line in out.read_text().splitlines()]
        finally:
            if proc is not None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)

    all_recs = [r for r in all_recs if r["task"] in tasks and r["seed"] in seeds]
    table = summarize(all_recs)
    (out_dir / "summary.json").write_text(json.dumps(table, indent=2))
    print("\n| model | split | episodes | success | time/turn p50 (s) | format errors/ep | native format | errors |")
    print("|---|---|---|---|---|---|---|---|")
    for label, by in table.items():
        recs = [r for r in all_recs if r["label"] == label]
        nat = [r["native_format"] for r in recs if r["native_format"] is not None]
        for split, s in by.items():
            tpt = "-" if s["time_per_turn_p50_s"] is None else f"{s['time_per_turn_p50_s']:.3f}"
            print(f"| {label} | {split} | {s['episodes']} | {s['success']:.0%} | {tpt} | {s['format_errors_per_ep']:.2f} "
                  f"| {sum(nat)}/{len(nat)} | {s['errors']} |")


if __name__ == "__main__":
    main()
