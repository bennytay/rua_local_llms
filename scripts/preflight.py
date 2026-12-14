"""Check one model's chat template and tool-call parser against the SFT data, before paying for GPU time.

Runs on CPU in about a minute (it needs the model's tokenizer from Hugging Face, transformers and
verl, but no GPU). scripts/train_h100.sh runs it before SFT; you can also run it on a laptop:

    python scripts/preflight.py configs/lfm2.5-1.2b.yaml --data data/sft/mix

It checks, for a few SFT episodes:
  1. Round trip: the chat template renders each teacher tool call in the model's own format, and
     the verl parser that GRPO will use (`tool_format`) reads back the same name and arguments.
  2. verl's MultiTurnSFTDataset builds the example (it renders message by message and checks the
     result equals rendering the whole conversation; a template that breaks this fails here).
  3. Episode length in tokens fits sft.max_length and grpo.max_prompt/response_length.
Exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "code" / "rl_training_so101" / "src"), str(REPO / "scripts")]

import pandas as pd  # noqa: E402
from sweep import load  # noqa: E402


def _close(a, b) -> bool:
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(float(a) - float(b)) < 1e-6
    return a == b


def assistant_segments(tok, messages, tools, kw, warnings: list) -> list[tuple[dict, str]]:
    """(assistant message, the text the template renders for it) for each assistant turn."""
    import os

    out = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        before = tok.apply_chat_template(messages[:i], tools=tools, add_generation_prompt=True, tokenize=False, **kw)
        upto = tok.apply_chat_template(messages[: i + 1], tools=tools, tokenize=False, **kw)
        if not upto.startswith(before):
            # e.g. a template that adds an empty think block to the generation prompt but not to
            # past turns. GRPO still works (verl appends tokens and never re-renders), but SFT then
            # trains on a slightly different layout than the model sees in rollouts.
            warnings.append(f"turn {i}: rendering is not prefix-stable (SFT and GRPO token layouts differ)")
            before = os.path.commonprefix([before, upto])
        out.append((m, upto[len(before) :]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--data", type=Path, required=True, help="folder with train.parquet from make_teacher_data.py")
    p.add_argument("--n", type=int, default=6, help="episodes to check")
    a = p.parse_args()

    cfg = load(a.config)
    kw = cfg.get("chat_template_kwargs") or {}
    from transformers import AutoTokenizer
    from verl.experimental.agent_loop.tool_parser import ToolParser
    from verl.tools.schemas import OpenAIFunctionToolSchema

    import so101_rl.verl_parsers  # noqa: F401  registers rua_* parsers

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    parser = ToolParser.get_tool_parser(cfg["tool_format"], tok)
    df = pd.read_parquet(a.data / "train.parquet")
    # one episode of each task first, then the rest
    order = list(df.drop_duplicates("task").index) + list(df.index)
    rows = [df.loc[i] for i in dict.fromkeys(order)][: a.n]
    failures, warnings, lengths = [], [], []

    for r in rows:
        messages, tools = json.loads(r["messages"]), json.loads(r["tools"])
        # GRPO hands the parser the tool schemas, and some parsers need them: verl's qwen3_coder
        # (Qwen3.5) reads parameter types from them and returns every value as a string without.
        schemas = [OpenAIFunctionToolSchema.model_validate(t) for t in tools]
        full = tok.apply_chat_template(messages, tools=tools, tokenize=True, **kw)
        full = full["input_ids"] if hasattr(full, "keys") else full  # transformers 5: BatchEncoding (not a dict)
        lengths.append(len(full))
        for m, text in assistant_segments(tok, messages, tools, kw, warnings):
            ids = tok.encode(text, add_special_tokens=False)
            _, calls = asyncio.run(parser.extract_tool_calls(ids, schemas))
            want = [(c["function"]["name"], c["function"]["arguments"]) for c in m["tool_calls"]]
            got = [(c.name, json.loads(c.arguments)) for c in calls]
            ok = len(want) == len(got) and all(
                wn == gn and wa.keys() == ga.keys() and all(_close(wa[k], ga[k]) for k in wa) for (wn, wa), (gn, ga) in zip(want, got)
            )
            if not ok:
                failures.append(f"{r['task']} seed {r['seed']}: rendered {text!r} parsed as {got}, expected {want}")
                break

    # verl's own SFT dataset, including its whole-vs-per-message sanity check
    try:
        from omegaconf import OmegaConf

        from so101_rl.sft_dataset import JsonMessagesSFTDataset

        dcfg = OmegaConf.create(
            {
                "max_length": cfg["sft"]["max_length"],
                "truncation": "error",
                "pad_mode": "no_padding",
                "messages_key": "messages",
                "tools_key": "tools",
                "apply_chat_template_kwargs": kw,
                "enable_thinking_default": kw.get("enable_thinking"),
            }
        )
        ds = JsonMessagesSFTDataset(str(a.data / "train.parquet"), tok, dcfg, max_samples=a.n)
        for i in range(min(a.n, len(ds))):
            item = ds[i]
            assert int(item["loss_mask"].sum()) > 0, "no assistant tokens are trained on"
    except Exception as e:
        failures.append(f"verl MultiTurnSFTDataset: {type(e).__name__}: {e}")

    # every episode's length (tokenizing only, a few seconds): SFT truncates over-long ones on the
    # right, which is fine for a handful but not for a whole task
    all_len = []
    for m, t in zip(df["messages"], df["tools"]):
        ids = tok.apply_chat_template(json.loads(m), tools=json.loads(t), tokenize=True, **kw)
        all_len.append(len(ids["input_ids"] if hasattr(ids, "keys") else ids))
    over = [(task, n) for task, n in zip(df["task"], all_len) if n > cfg["sft"]["max_length"]]
    print(f"all {len(all_len)} episodes: tokens max {max(all_len)}, over sft.max_length: {len(over)}")
    if over:
        by_task = {}
        for task, _ in over:
            by_task[task] = by_task.get(task, 0) + 1
        msg = f"{len(over)} episodes > sft.max_length {cfg['sft']['max_length']} (truncated): {by_task}"
        (failures if len(over) > 0.01 * len(all_len) else warnings).append(msg)
    g = cfg["grpo"]
    longest = max(lengths) if lengths else 0
    if longest > g["max_prompt_length"] + g["max_response_length"]:
        warnings.append("longest sampled episode exceeds grpo.max_prompt_length + max_response_length (only matters for GRPO tasks)")

    print(f"{cfg['run_id']}: {len(rows)} episodes, tokens per episode {min(lengths)}-{longest}, parser {cfg['tool_format']}")
    for w in dict.fromkeys(warnings):
        print("WARN", w)
    for f in failures:
        print("FAIL", f)
    print("preflight", "FAILED" if failures else "passed")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
