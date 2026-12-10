#!/usr/bin/env python
"""Time per turn for each model in the lineup on this Mac (made for an M2 MacBook Air).

For each model it starts a local OpenAI-compatible server (mlx_lm.server by default, or
llama-server), warms it up, then plays real sim episodes one at a time (concurrency 1, as on the
robot) and records every turn's latency. Episodes go through the same harness as eval_all.py, so
success is recorded too.

Setup (once):
    python3 -m venv .venv && source .venv/bin/activate
    pip install mlx-lm openai mujoco numpy
    bash code/rl_training_so101/scripts/fetch_assets.sh

Run:
    python scripts/latency_mac.py                         # whole lineup, MLX, bf16 weights from HF
    python scripts/latency_mac.py --models qwen2.5-1.5b,lfm2.5-1.2b --episodes 3
    python scripts/latency_mac.py --models mlx-community/Qwen2.5-1.5B-Instruct-4bit --family qwen2.5
    python scripts/latency_mac.py --backend llamacpp --models Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q8_0 --family qwen2.5

Close other heavy apps first; the Air throttles under sustained load, which the turn times show.
Writes results/latency_mac/<label>.jsonl (episodes) and results/latency_mac/summary.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import shutil
import signal
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_all import free_port, wait_ready  # noqa: E402
from rua.families import get_family  # noqa: E402
from rua.lineup import select  # noqa: E402
from rua.runner import EVAL_SEED_OFFSET, OpenAIChatPolicy, model_info, run_many  # noqa: E402
from rua.tasks import resolve  # noqa: E402


def machine() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine()}
    if sys.platform == "darwin":
        for key, name in (("machdep.cpu.brand_string", "chip"), ("hw.memsize", "mem_bytes")):
            try:
                info[name] = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
            except Exception:
                pass
    return info


def start_server(backend: str, model: str, family: str, port: int, log: Path) -> subprocess.Popen:
    if backend == "mlx":
        # our wrapper: the stock server loses badly formed tool calls
        cmd = [sys.executable, str(ROOT / "scripts" / "mlx_server.py"), "--model", model, "--port", str(port)]
        kwargs = get_family(family).extra_body.get("chat_template_kwargs")
        if kwargs:
            help_text = subprocess.run(cmd[:-4] + ["--help"], capture_output=True, text=True).stdout
            if "--chat-template-args" in help_text:
                cmd += ["--chat-template-args", json.dumps(kwargs)]
    else:
        exe = shutil.which("llama-server")
        if not exe:
            raise SystemExit("llama-server not found (brew install llama.cpp)")
        cmd = [exe, "-hf", model, "--port", str(port), "--jinja", "-c", "8192", "-ngl", "99"]
    print("$", " ".join(cmd), flush=True)
    return subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))] if xs else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="all")
    p.add_argument("--family", help="parser family when a model id doesn't show it")
    p.add_argument("--backend", choices=["mlx", "llamacpp"], default="mlx")
    p.add_argument("--base-url", help="use an already running server instead of starting one")
    p.add_argument("--tasks", default="reach,lift,place")
    p.add_argument("--episodes", type=int, default=2, help="seeds per task")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--tool-choice", default="none")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "latency_mac")
    p.add_argument("--ready-timeout", type=float, default=1800, help="first run downloads the weights")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    mach = machine()
    print(mach)
    tasks = resolve(args.tasks)
    seeds = [EVAL_SEED_OFFSET + k for k in range(args.episodes)]
    rows = []
    for m in select(args.models):
        fam = args.family or get_family(m["model"]).name
        label = f"{m['label']}@{args.backend}"
        proc = None
        base_url = args.base_url
        try:
            if not base_url:
                port = free_port()
                base_url = f"http://127.0.0.1:{port}/v1"
                proc = start_server(args.backend, m["model"], fam, port, args.out / f"{m['label']}.{args.backend}.log")
            wait_ready(base_url, proc, args.ready_timeout)
            info = model_info(m["model"], label=label, family=fam, base_url=base_url, size_b=m["size_b"])
            info.extra = {"backend": args.backend, "machine": mach, "tool_choice": args.tool_choice}
            factory = lambda: OpenAIChatPolicy(m["model"], base_url, family=fam, max_tokens=args.max_tokens,  # noqa: E731
                                               tool_choice=args.tool_choice)
            # warm-up: one throwaway episode so weights are loaded and kernels compiled
            asyncio.run(run_many(factory, info, tasks[:1], [0], args.out / "warmup.jsonl", "warmup",
                                 concurrency=1, resume=False, log=lambda *_: None))
            out = args.out / f"{m['label']}.jsonl"
            run_many_recs = asyncio.run(run_many(factory, info, tasks, seeds, out, "latency_mac", concurrency=1))
            recs = [json.loads(x) for x in out.read_text().splitlines() if json.loads(x)["label"] == label] or run_many_recs
            turns = [t for r in recs for t in r["turn_times_s"]]
            ttft = [t for r in recs for t in r["ttft_s"] if t is not None]
            tok = [(c, t) for r in recs for c, t in zip(r["completion_tokens"], r["turn_times_s"]) if c]
            rows.append({
                "label": label, "size_b": m["size_b"], "episodes": len(recs),
                "success": sum(r["success"] for r in recs) / max(1, len(recs)),
                "turn_p50_s": pct(turns, 50), "turn_p90_s": pct(turns, 90), "ttft_p50_s": pct(ttft, 50),
                "out_tok_per_turn": st.mean(c for c, _ in tok) if tok else None,
                "tok_per_s": sum(c for c, _ in tok) / sum(t for _, t in tok) if tok else None,
                "episode_s_mean": st.mean(r["episode_s"] for r in recs) if recs else None,
                "errors": sum(r["error"] is not None for r in recs),
                "native_format": sum(bool(r["native_format"]) for r in recs if r["native_format"] is not None),
                "with_calls": sum(r["native_format"] is not None for r in recs),
                "format_errors_per_ep": st.mean(r.get("n_format_errors", r["n_malformed"]) for r in recs) if recs else None,
            })
            print(rows[-1], flush=True)
        except Exception as e:
            print(f"!! {label}: {type(e).__name__}: {e}", flush=True)
            rows.append({"label": label, "size_b": m["size_b"], "error": f"{type(e).__name__}: {e}"})
        finally:
            if proc is not None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=60)
                time.sleep(5)  # let memory free before the next model

    f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    lines = [f"Machine: {mach.get('chip', mach['machine'])}, {int(mach.get('mem_bytes', 0)) / 2**30:.0f} GB, backend {args.backend}", "",
             "| model | size (B) | episodes | success | time/turn p50 (s) | p90 (s) | TTFT p50 (s) | out tok/turn | tok/s | s/episode | native format | format errors/ep |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['label']} | {r['size_b']} | error: {r['error'][:80]} |||||||||")
            continue
        lines.append(f"| {r['label']} | {r['size_b']} | {r['episodes']} | {r['success']:.0%} | {f(r['turn_p50_s'])} | "
                     f"{f(r['turn_p90_s'])} | {f(r['ttft_p50_s'])} | {f(r['out_tok_per_turn'], 0)} | {f(r['tok_per_s'], 1)} | "
                     f"{f(r['episode_s_mean'], 1)} | {r['native_format']}/{r['with_calls']} | {f(r['format_errors_per_ep'])} |")
    text = "\n".join(lines)
    (args.out / "summary.md").write_text(text + "\n")
    (args.out / "summary.json").write_text(json.dumps({"machine": mach, "rows": rows}, indent=2))
    print("\n" + text)


if __name__ == "__main__":
    main()
