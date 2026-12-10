"""Tool-call formats per model family.

Every model gets the same system prompt and the same three tools (so101_rl.prompts), passed as
OpenAI `tools` so each model's own chat template renders them natively. What differs is the
text the model writes back. Each family has a parser that turns that text into ToolCalls.

    fam = get_family("Qwen/Qwen3.5-0.8B")
    content, calls = fam.parse_with_content(text)

This module must stay importable without mujoco or torch (it runs inside vLLM / Ray workers).
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
OPEN_THINK_RE = re.compile(r"^.*?</think>\s*", re.DOTALL)  # template already opened <think>


@dataclass
class ToolCall:
    name: str
    args: dict = field(default_factory=dict)
    malformed: bool = False  # the span looked like a call but could not be parsed

    def to_dict(self) -> dict:
        return {"name": self.name, "args": dict(self.args), "malformed": self.malformed}


def _num(v: str):
    """Parameter values arrive as text in XML-style formats: '25' -> 25.0, 'abc' -> 'abc'."""
    v = v.strip()
    try:
        return json.loads(v)
    except (json.JSONDecodeError, ValueError):
        return v


def strip_think(text: str) -> str:
    text = THINK_RE.sub("", text)
    if "</think>" in text and "<think>" not in text:
        text = OPEN_THINK_RE.sub("", text)
    return text


# ----------------------------------------------------------------------------- parsers
# Each returns (content outside the call spans, [ToolCall]).

HERMES_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)


def parse_hermes(text: str) -> tuple[str, list[ToolCall]]:
    """Qwen2.5 / Qwen3: <tool_call>{"name": ..., "arguments": {...}}</tool_call>"""
    calls = []
    for body in HERMES_RE.findall(text):
        if body.lstrip().startswith("<function="):
            continue  # that's the Qwen3.5 XML format, handled by parse_qwen_xml
        try:
            obj = json.loads(body)
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(obj.get("name"), str) or not isinstance(args, dict):
                raise ValueError
            calls.append(ToolCall(obj["name"], args))
        except (json.JSONDecodeError, ValueError, AttributeError, TypeError):
            calls.append(ToolCall("__malformed__", {}, malformed=True))
    return HERMES_RE.sub("", text).strip(), calls


XML_CALL_RE = re.compile(r"<tool_call>\s*(<function=.*?)(?:</tool_call>|$)", re.DOTALL)
XML_FUNC_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)(?:</function>|$)", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.DOTALL)


def parse_qwen_xml(text: str) -> tuple[str, list[ToolCall]]:
    """Qwen3.5 / Qwen3-Coder:
    <tool_call>\\n<function=move_to>\\n<parameter=x>\\n25\\n</parameter>...</function>\\n</tool_call>
    """
    calls = []
    for body in XML_CALL_RE.findall(text):
        m = XML_FUNC_RE.search(body)
        if not m:
            calls.append(ToolCall("__malformed__", {}, malformed=True))
            continue
        args = {k: _num(v) for k, v in XML_PARAM_RE.findall(m.group(2))}
        calls.append(ToolCall(m.group(1).strip(), args))
    return XML_CALL_RE.sub("", text).strip(), calls


LFM_RE = re.compile(r"<\|tool_call_start\|>(.*?)(?:<\|tool_call_end\|>|$)", re.DOTALL)


def _pythonic_calls(src: str) -> list[ToolCall]:
    """'[move_to(x=1, y=2, z=3), open_gripper()]' -> ToolCalls. Also accepts a JSON list."""
    src = src.strip()
    try:
        obj = json.loads(src)
        items = obj if isinstance(obj, list) else [obj]
        return [ToolCall(o["name"], o.get("arguments") or {}) for o in items]
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    try:
        tree = ast.parse(src if src.startswith("[") else f"[{src}]", mode="eval")
        out = []
        for node in tree.body.elts:
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
                out.append(ToolCall("__malformed__", {}, malformed=True))
                continue
            out.append(ToolCall(node.func.id, {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}))
        return out
    except (SyntaxError, ValueError, AttributeError):
        return [ToolCall("__malformed__", {}, malformed=True)]


def parse_lfm(text: str) -> tuple[str, list[ToolCall]]:
    """LFM2 / LFM2.5: <|tool_call_start|>[move_to(x=25, y=0, z=6)]<|tool_call_end|>"""
    calls = []
    for body in LFM_RE.findall(text):
        calls.extend(_pythonic_calls(body))
    return LFM_RE.sub("", text).strip(), calls


FG_RE = re.compile(r"<start_function_call>(.*?)(?:<end_function_call>|$)", re.DOTALL)
FG_CALL_RE = re.compile(r"^\s*call:([A-Za-z_][\w.]*)\s*\{(.*)\}\s*$", re.DOTALL)
FG_ESC = "<escape>"


def _fg_args(body: str) -> dict:
    """'x:25,y:-3.5,label:<escape>a, b<escape>' -> {'x': 25, 'y': -3.5, 'label': 'a, b'}"""
    args, i, n = {}, 0, len(body)
    while i < n:
        while i < n and body[i] in " ,\n":
            i += 1
        if i >= n:
            break
        j = body.index(":", i)
        key = body[i:j].strip()
        i = j + 1
        if body.startswith(FG_ESC, i):
            end = body.index(FG_ESC, i + len(FG_ESC))
            args[key] = body[i + len(FG_ESC) : end]
            i = end + len(FG_ESC)
        else:
            j = body.find(",", i)
            j = n if j < 0 else j
            args[key] = _num(body[i:j])
            i = j
    return args


def parse_functiongemma(text: str) -> tuple[str, list[ToolCall]]:
    """FunctionGemma: <start_function_call>call:move_to{x:25,y:0,z:6}<end_function_call>"""
    calls = []
    for body in FG_RE.findall(text):
        m = FG_CALL_RE.match(body)
        try:
            if not m:
                raise ValueError
            calls.append(ToolCall(m.group(1), _fg_args(m.group(2))))
        except ValueError:
            calls.append(ToolCall("__malformed__", {}, malformed=True))
    return FG_RE.sub("", text).strip(), calls


PARSERS = {
    "hermes": parse_hermes,
    "qwen_xml": parse_qwen_xml,
    "lfm": parse_lfm,
    "functiongemma": parse_functiongemma,
}


# ---------------------------------------------------------------------------- families
@dataclass(frozen=True)
class Family:
    name: str
    parser: str  # native format, key of PARSERS
    # Extra fields for the chat-completions request (vLLM, llama.cpp and mlx_lm accept
    # chat_template_kwargs). Thinking is off for every family so turns are comparable.
    extra_body: dict = field(default_factory=dict)
    vllm_tool_parser: str | None = None  # --tool-call-parser for `vllm serve`, if server-side parsing is wanted
    notes: str = ""

    def parse_with_content(self, text: str) -> tuple[str, list[ToolCall], str | None]:
        """(content, calls, format). Tries the native format first, then the others, so a model
        that answers in a foreign format still acts; `format` records which one matched so
        format breakage shows up in the results instead of as silent failure."""
        text = strip_think(text or "")
        order = [self.parser] + [p for p in PARSERS if p != self.parser]
        for key in order:
            content, calls = PARSERS[key](text)
            if calls:
                return content, calls, key
        return text.strip(), [], None

    def parse(self, text: str) -> list[ToolCall]:
        return self.parse_with_content(text)[1]


FAMILIES = {
    "qwen2.5": Family("qwen2.5", "hermes", vllm_tool_parser="hermes"),
    "qwen3.5": Family(
        "qwen3.5", "qwen_xml", extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        vllm_tool_parser="qwen3_coder", notes="thinking disabled; <think> blocks stripped if present",
    ),
    "lfm2.5": Family("lfm2.5", "lfm", vllm_tool_parser="lfm2"),
    "functiongemma": Family("functiongemma", "functiongemma", vllm_tool_parser="functiongemma"),
    # Frontier APIs return structured tool_calls; text parsing is only a fallback.
    "api": Family("api", "hermes", notes="structured tool_calls from the server"),
}


def family_name(model_id: str) -> str:
    m = model_id.lower()
    if "functiongemma" in m:
        return "functiongemma"
    if "lfm" in m:
        return "lfm2.5"
    if "qwen3.5" in m or "qwen3_5" in m or "qwen3.6" in m:
        return "qwen3.5"
    if "qwen" in m:
        return "qwen2.5"  # Qwen2.5 and Qwen3 dense both use hermes JSON
    return "api"


def get_family(model_id_or_family: str) -> Family:
    if model_id_or_family in FAMILIES:
        return FAMILIES[model_id_or_family]
    return FAMILIES[family_name(model_id_or_family)]


SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([bm])(?![a-z])", re.IGNORECASE)


def model_size_b(model_id: str) -> float | None:
    """'Qwen/Qwen2.5-1.5B-Instruct' -> 1.5, 'google/functiongemma-270m-it' -> 0.27."""
    for num, unit in reversed(SIZE_RE.findall(model_id.split("/")[-1])):
        return float(num) / (1000 if unit.lower() == "m" else 1)
    return None
