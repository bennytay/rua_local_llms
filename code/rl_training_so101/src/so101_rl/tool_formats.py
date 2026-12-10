"""Tool-call text formats of the models in the sweep, as pure functions (no torch, no mujoco).

Each model family writes tool calls in its own format; its chat template renders the
OpenAI-style `tool_calls` of a training example into that format, and a parser turns the
generated text back into calls.

    hermes         Qwen2.5:   <tool_call>{"name": "move_to", "arguments": {"x": 20}}</tool_call>
    qwen3_coder    Qwen3.5:   <tool_call><function=move_to><parameter=x>20</parameter></function></tool_call>
    lfm2           LFM2.5:    <|tool_call_start|>[move_to(x=20, y=0, z=6)]<|tool_call_end|>
    functiongemma  FunctionGemma: <start_function_call>call:move_to{x:20,y:0,z:6}<end_function_call>

verl 0.9 ships parsers for hermes and qwen3_coder. `so101_rl.verl_parsers` registers the
other two with verl using the functions below (or `rua.families` when it is importable,
so eval and training share one parser).
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field


@dataclass
class ParsedCall:
    name: str
    args: dict = field(default_factory=dict)


# ---- LFM2 / LFM2.5: Pythonic list of calls ---------------------------------------------------

LFM2_START, LFM2_END = "<|tool_call_start|>", "<|tool_call_end|>"
_LFM2_RE = re.compile(re.escape(LFM2_START) + r"(.*?)" + re.escape(LFM2_END), re.DOTALL)


def _literal(node: ast.AST):
    return ast.literal_eval(node)


def parse_lfm2(text: str) -> tuple[str, list[ParsedCall], int]:
    """Returns (content without call spans, calls, number of malformed spans)."""
    calls, bad = [], 0
    for body in _LFM2_RE.findall(text):
        try:
            tree = ast.parse(body.strip(), mode="eval").body
            nodes = tree.elts if isinstance(tree, ast.List) else [tree]
            for node in nodes:
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                    raise ValueError("not a call")
                if node.args:
                    raise ValueError("positional arguments")
                calls.append(ParsedCall(node.func.id, {kw.arg: _literal(kw.value) for kw in node.keywords}))
        except (SyntaxError, ValueError):
            bad += 1
    return _LFM2_RE.sub("", text), calls, bad


def render_lfm2(calls: list[ParsedCall]) -> str:
    inner = ", ".join(f"{c.name}({', '.join(f'{k}={v!r}' for k, v in c.args.items())})" for c in calls)
    return f"{LFM2_START}[{inner}]{LFM2_END}"


# ---- FunctionGemma -----------------------------------------------------------------------------

FG_START, FG_END, FG_ESC = "<start_function_call>", "<end_function_call>", "<escape>"
_FG_RE = re.compile(re.escape(FG_START) + r"call:(\w+)\{(.*?)\}" + re.escape(FG_END), re.DOTALL)
_FG_ARG_RE = re.compile(r"(\w+):(?:" + re.escape(FG_ESC) + r"(.*?)" + re.escape(FG_ESC) + r"|([^,}]*))", re.DOTALL)


def _fg_value(raw: str):
    raw = raw.strip()
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    if low == "null":
        return None
    try:
        return int(raw)
    except ValueError:
        try:
            return float(raw)
        except ValueError:
            return raw


def parse_functiongemma(text: str) -> tuple[str, list[ParsedCall], int]:
    calls = []
    for name, body in _FG_RE.findall(text):
        args = {}
        for m in _FG_ARG_RE.finditer(body):
            args[m.group(1)] = m.group(2) if m.group(2) is not None else _fg_value(m.group(3))
        calls.append(ParsedCall(name, args))
    # a start tag with no well-formed call is a malformed call
    bad = max(0, text.count(FG_START) - len(calls))
    return _FG_RE.sub("", text), calls, bad


def render_functiongemma(calls: list[ParsedCall]) -> str:
    def val(v):
        return f"{FG_ESC}{v}{FG_ESC}" if isinstance(v, str) else json.dumps(v)

    return "".join(
        f"{FG_START}call:{c.name}{{{','.join(f'{k}:{val(v)}' for k, v in c.args.items())}}}{FG_END}" for c in calls
    )


PARSERS = {"lfm2": parse_lfm2, "functiongemma": parse_functiongemma}
RENDERERS = {"lfm2": render_lfm2, "functiongemma": render_functiongemma}
