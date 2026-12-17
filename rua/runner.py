"""Episode loop: one policy x one task x one seed -> one JSONL record.

A policy is either an LLM behind any OpenAI-compatible chat-completions endpoint (vLLM on an
H100, mlx_lm.server or llama-server on a Mac, a frontier API for the ceiling) or one of the
non-LLM baselines (scripted expert, random). All get the same system prompt, opening message and
tools (so101_rl.prompts), the same 20-action budget and at most 4 calls per turn, as in training.

Tool calls are read from the server's structured `tool_calls` when it returns them (servers
started with a tool parser, frontier APIs) and otherwise parsed from the raw text with the
model family's parser (rua.families), so the harness does not depend on server flags.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .env import RuaEnv
from .families import Family, ToolCall, get_family, model_size_b
from .policies import RandomPolicy, scripted_actions
from .tasks import TASKS, is_libero

from so101_rl.prompts import MAX_CALLS_PER_TURN, TOOL_SCHEMAS, execute_tool, initial_messages  # noqa: E402

HARNESS_VERSION = "rua-eval-1"
EVAL_SEED_OFFSET = 1_000_000  # same validation seeds as so101_rl (training uses 0..N)
NOT_EXECUTED = "Not executed: too many tool calls in one turn."


@dataclass
class Turn:
    raw: str
    calls: list[ToolCall]
    fmt: str | None  # parser that matched, "structured" for server tool_calls, None if no call
    turn_s: float = 0.0  # request sent -> response complete (the "time per turn")
    ttft_s: float | None = None  # request sent -> first token
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    structured: list[dict] | None = None  # server tool_calls, OpenAI format
    missing_args: int = 0  # calls the server passed on with no arguments (scripts/mlx_server.py)
    cut_off: bool = False  # the stream ended without a finish_reason, e.g. the server crashed

    @property
    def format_errors(self) -> int:
        return sum(c.malformed for c in self.calls) + self.missing_args + self.cut_off


# ---------------------------------------------------------------------------- policies
class OpenAIChatPolicy:
    def __init__(self, model: str, base_url: str, api_key: str = "EMPTY", family: str | None = None,
                 max_tokens: int = 512, temperature: float = 0.0, tool_choice: str | None = "auto",
                 timeout_s: float = 120.0):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=2, timeout=timeout_s)
        self.model = model
        self.family: Family = get_family(family or model)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.tool_choice = tool_choice
        self.compat = False  # set after a 400: drop tool_choice / extra_body

    def _kwargs(self, messages):
        kw = dict(model=self.model, messages=messages, tools=TOOL_SCHEMAS, max_tokens=self.max_tokens,
                  temperature=self.temperature, stream=True, stream_options={"include_usage": True})
        if not self.compat:
            if self.tool_choice:
                kw["tool_choice"] = self.tool_choice
            if self.family.extra_body:
                kw["extra_body"] = self.family.extra_body
        return kw

    async def step(self, messages: list[dict]) -> Turn:
        import openai

        try:
            return await self._step(messages)
        except openai.BadRequestError:
            if self.compat:
                raise
            self.compat = True  # e.g. vLLM without --enable-auto-tool-choice rejects tool_choice=auto
            return await self._step(messages)

    async def _step(self, messages: list[dict]) -> Turn:
        t0 = time.perf_counter()
        stream = await self.client.chat.completions.create(**self._kwargs(messages))
        text, ttft, usage, finish = [], None, None, None
        tc: dict[int, dict] = {}
        missing_args = 0
        async for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage
            if not chunk.choices:
                continue
            ch = chunk.choices[0]
            d = ch.delta
            content = getattr(d, "content", None) or ""
            reasoning = getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None) or ""
            if ttft is None and (content or reasoning or d.tool_calls):
                ttft = time.perf_counter() - t0
            if content:
                text.append(content)
            for t in d.tool_calls or []:
                slot = tc.setdefault(t.index or 0, {"id": None, "name": "", "arguments": ""})
                slot["id"] = t.id or slot["id"]
                if t.function and t.function.name:
                    slot["name"] += t.function.name
                if t.function and t.function.arguments:
                    slot["arguments"] += t.function.arguments
                if t.function and getattr(t.function, "format_error", None) == "missing_arguments":
                    missing_args += 1
            finish = ch.finish_reason or finish
        turn_s = time.perf_counter() - t0
        raw = "".join(text)
        if tc:
            calls, structured = [], []
            for i in sorted(tc):
                s = tc[i]
                arguments = s["arguments"] or "{}"
                try:
                    args = json.loads(arguments)
                    if s["name"] == "__malformed__":
                        raise ValueError
                    calls.append(ToolCall(s["name"], args if isinstance(args, dict) else {}))
                except ValueError:
                    calls.append(ToolCall("__malformed__", {}, malformed=True))
                    raw += f"\n[malformed call] {arguments}"
                    arguments = "{}"  # goes back to the server as history, so it must be valid JSON
                structured.append({"id": s["id"] or f"call_{i}", "type": "function",
                                   "function": {"name": s["name"], "arguments": arguments}})
            content, fmt = raw, "structured"
        else:
            content, calls, fmt = self.family.parse_with_content(raw)
            structured = None
        return Turn(raw=raw, calls=calls, fmt=fmt, turn_s=turn_s, ttft_s=ttft,
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                    finish_reason=finish, structured=structured,
                    missing_args=missing_args, cut_off=finish is None)


class PlanPolicy:
    """Replays a fixed plan, one call per turn, then says done. Used for the baselines."""

    family = get_family("api")

    def __init__(self, plan_fn):
        self.plan_fn = plan_fn
        self.plan = None

    async def step(self, messages):
        if self.plan is None:  # in a thread: the LIBERO expert simulates its candidates
            self.plan = await asyncio.to_thread(lambda: list(self.plan_fn()))
        t0 = time.perf_counter()
        if not self.plan:
            return Turn(raw="Done.", calls=[], fmt=None, turn_s=time.perf_counter() - t0)
        name, args = self.plan.pop(0)
        return Turn(raw=json.dumps({"name": name, "arguments": args}), calls=[ToolCall(name, args)],
                    fmt="scripted", turn_s=time.perf_counter() - t0)


BASELINES = ("scripted", "random")


def make_env(task: str, seed: int, max_actions: int = 20):
    """RuaEnv for the SO-101 tasks, LiberoEnv for the LIBERO ones (same tool API)."""
    if is_libero(task):
        from .libero_env import LiberoEnv

        return LiberoEnv(task, seed, max_actions)
    return RuaEnv(task, seed, max_actions)


def env_messages(env) -> list[dict]:
    """Opening messages: the env's own system prompt if it has one (LIBERO), else the SO-101 one."""
    return env.initial_messages() if hasattr(env, "initial_messages") else initial_messages(env)


def make_baseline(name: str, env, seed: int) -> PlanPolicy:
    if name == "scripted":
        if is_libero(env.task):
            from .libero_expert import libero_expert_actions

            # RUA_EXPERT_VERIFY=0: the expert's first candidate plan only, with no trial runs in the sim.
            import os

            verify = os.environ.get("RUA_EXPERT_VERIFY", "1") != "0"
            return PlanPolicy(lambda: libero_expert_actions(env, verify=verify))
        return PlanPolicy(lambda: scripted_actions(env))
    if name == "random":
        return PlanPolicy(lambda: RandomPolicy(seed).actions())
    raise KeyError(name)


# ------------------------------------------------------------------------- the loop
@dataclass
class ModelInfo:
    label: str  # name in the results table
    model: str  # id sent to the server (or baseline name)
    family: str
    size_b: float | None
    base_url: str | None = None
    extra: dict = field(default_factory=dict)


async def run_episode(policy, info: ModelInfo, task: str, seed: int, run_id: str,
                      max_actions: int = 20, max_turns: int | None = None) -> dict:
    env = await asyncio.to_thread(make_env, task, seed, max_actions)
    if isinstance(policy, str):
        policy = make_baseline(policy, env, seed)
    msgs = env_messages(env)
    native = getattr(policy, "family", None).parser if hasattr(policy, "family") else None
    turns: list[Turn] = []
    tool_calls: list[dict] = []
    end_reason, error = "turn_limit", None
    t_ep = time.perf_counter()
    sim_s = 0.0
    try:
        for t in range(max_turns or max_actions + 1):
            turn = await policy.step(msgs)
            turns.append(turn)
            if not turn.calls:
                end_reason = ("cut_off" if turn.cut_off else
                              "max_tokens" if turn.finish_reason == "length" else "said_done")
                break
            results = []
            for k, call in enumerate(turn.calls):
                if k >= MAX_CALLS_PER_TURN:
                    results.append(NOT_EXECUTED)
                    continue
                t_sim = time.perf_counter()
                if call.malformed:
                    obs = env.invalid("Malformed tool call.").observation
                else:
                    obs = await asyncio.to_thread(execute_tool, env, call.name, call.args)
                sim_s += time.perf_counter() - t_sim
                results.append(obs)
                tool_calls.append({"turn": t, "name": call.name, "args": call.args, "result": obs,
                                   "format": turn.fmt, "malformed": call.malformed})
            if turn.structured:
                msgs.append({"role": "assistant", "content": turn.raw or None, "tool_calls": turn.structured})
                ids = [s["id"] for s in turn.structured]
            else:
                msgs.append({"role": "assistant", "content": turn.raw})
                ids = [f"call_{t}_{k}" for k in range(len(turn.calls))]
            for k, (call, obs) in enumerate(zip(turn.calls, results)):
                tool_msg = {"role": "tool", "tool_call_id": ids[k], "content": obs}
                if not turn.structured or info.family == "functiongemma":
                    tool_msg["name"] = call.name  # some templates (FunctionGemma) render the function name
                msgs.append(tool_msg)
            if env.done or env.num_actions >= max_actions:
                end_reason = "action_budget"
                break
    except Exception as e:  # scored as it stands
        error, end_reason = f"{type(e).__name__}: {e}"[:500], "error"
    score, outcome = await asyncio.to_thread(env.reward)
    if is_libero(task):
        env.close()  # back to the per-task pool
    spec = TASKS[task]
    llm_turns = [x.turn_s for x in turns if x.fmt != "scripted"] if turns else []
    fmts = [x.fmt for x in turns if x.calls]
    rec = {
        "run_id": run_id,
        "label": info.label,
        "model": info.model,
        "family": info.family,
        "model_size_b": info.size_b,
        "base_url": info.base_url,
        "task": task,
        "kind": spec.kind,
        "split": spec.split,
        "group": spec.group,
        "seed": seed,
        "instruction": env.task_instruction(),
        "success": bool(outcome["success"]),
        "score": score,
        "turns": len(turns),
        "n_actions": env.num_actions,
        "n_invalid": env.num_invalid,
        "n_malformed": sum(c.malformed for x in turns for c in x.calls),
        "n_format_errors": sum(x.format_errors for x in turns),
        "formats": {f: fmts.count(f) for f in set(fmts)},
        "native_format": (all(f in (native, "structured", "scripted") for f in fmts)
                          and not any(x.format_errors for x in turns)
                          if fmts or any(x.format_errors for x in turns) else None),
        "time_per_turn_s": (sum(llm_turns) / len(llm_turns)) if llm_turns else None,
        "turn_times_s": [round(x.turn_s, 4) for x in turns],
        "ttft_s": [None if x.ttft_s is None else round(x.ttft_s, 4) for x in turns],
        "prompt_tokens": [x.prompt_tokens for x in turns],
        "completion_tokens": [x.completion_tokens for x in turns],
        "sim_s": round(sim_s, 3),
        "episode_s": round(time.perf_counter() - t_ep, 3),
        "end_reason": end_reason,
        "outcome": outcome,
        "tool_calls": tool_calls,
        "raw_outputs": [x.raw for x in turns],
        "error": error,
        "harness": HARNESS_VERSION,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **({"extra": info.extra} if info.extra else {}),
    }
    return rec


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
            keys.add((r["label"], r["task"], r["seed"]))
        except (json.JSONDecodeError, KeyError):
            pass
    return keys


async def run_many(policy_factory, info: ModelInfo, tasks: list[str], seeds: list[int], out: Path,
                   run_id: str, concurrency: int = 8, max_actions: int = 20, resume: bool = True,
                   log=print) -> list[dict]:
    """Run every (task, seed), appending one JSON line per finished episode to `out`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_keys(out) if resume else set()
    jobs = [(t, s) for t in tasks for s in seeds if (info.label, t, s) not in skip]
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    recs, n = [], 0

    async def one(task, seed):
        nonlocal n
        async with sem:
            rec = await run_episode(policy_factory(), info, task, seed, run_id, max_actions=max_actions)
        async with lock:
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            n += 1
            tpt = rec["time_per_turn_s"]
            log(f"[{n}/{len(jobs)}] {info.label} {task} seed={seed} success={int(rec['success'])} "
                f"turns={rec['turns']} end={rec['end_reason']} "
                f"t/turn={'-' if tpt is None else f'{tpt:.2f}s'}{' ERR ' + rec['error'] if rec['error'] else ''}")
        recs.append(rec)

    await asyncio.gather(*(one(t, s) for t, s in jobs))
    return recs


def model_info(model: str, label: str | None = None, family: str | None = None,
               base_url: str | None = None, size_b: float | None = None) -> ModelInfo:
    if model in BASELINES:
        return ModelInfo(label or model, model, "baseline", 0.0 if size_b is None else size_b)
    fam = get_family(family or model).name
    return ModelInfo(label or model.split("/")[-1], model, fam, size_b if size_b is not None else model_size_b(model),
                     base_url)


def summarize(recs: list[dict]) -> dict:
    """Success and time per turn by label and split, for console output."""
    import statistics as st

    out = {}
    for r in recs:
        out.setdefault(r["label"], {}).setdefault(r["split"], []).append(r)
    rows = {}
    for label, by in out.items():
        row = {}
        for split, rs in by.items():
            tpts = [t for r in rs for t in r["turn_times_s"]] if rs[0]["family"] != "baseline" else []
            row[split] = {
                "episodes": len(rs),
                "success": sum(r["success"] for r in rs) / len(rs),
                "time_per_turn_p50_s": st.median(tpts) if tpts else None,
                "format_errors_per_ep": sum(r.get("n_format_errors", r["n_malformed"]) for r in rs) / len(rs),
                "errors": sum(r["error"] is not None for r in rs),
            }
        rows[label] = row
    return rows
