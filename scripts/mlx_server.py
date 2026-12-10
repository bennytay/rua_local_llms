#!/usr/bin/env python
"""mlx_lm.server, but a bad tool call reaches the client instead of being lost.

mlx_lm parses tool calls itself. A call with no "arguments" raises KeyError halfway through the
stream, so the rest of the turn is cut off, and a call it cannot parse is only logged. Either way
the client sees a normal-looking turn with calls missing. Here:

  - a call without arguments goes out with `{}`, marked `format_error: "missing_arguments"`
  - a call that cannot be parsed goes out as `__malformed__` with its raw text as the arguments,
    marked `format_error: "unparseable"`

rua.runner counts both as format errors. Takes the same arguments as mlx_lm.server.
"""

from __future__ import annotations

import json
import logging
import uuid

MALFORMED = "__malformed__"


def tool_call_functions(text: str, parser, tools) -> list[dict]:
    """One tool-call span -> OpenAI `function` dicts; never raises."""
    try:
        parsed = parser(text, tools)
        parsed = parsed if isinstance(parsed, list) else [parsed]
        out = []
        for tc in parsed:
            if not isinstance(tc, dict) or not isinstance(tc.get("name"), str):
                raise ValueError(f"not a tool call: {tc!r}")
            fn = {"name": tc["name"]}
            args = tc.get("arguments")
            if args is None:
                args, fn["format_error"] = {}, "missing_arguments"
            fn["arguments"] = json.dumps(args, ensure_ascii=False)
            out.append(fn)
        return out
    except Exception as e:  # whatever the model wrote must not kill the stream
        logging.warning("Unparseable tool call (%s: %s): %r", type(e).__name__, e, text)
        return [{"name": MALFORMED, "arguments": text, "format_error": "unparseable"}]


class TolerantToolCallFormatter:
    """Drop-in for mlx_lm.server.ToolCallFormatter."""

    def __init__(self, tool_parser, tools, streaming=False):
        self._parser, self._tools, self._streaming = tool_parser, tools, streaming
        self._idx = 0

    def __call__(self, tool_calls):
        out = []
        for text in tool_calls or []:
            for fn in tool_call_functions(text, self._parser, self._tools):
                call = {"id": str(uuid.uuid4()), "type": "function", "function": fn}
                if self._streaming:
                    call["index"] = self._idx
                    self._idx += 1
                out.append(call)
        return out


def main() -> None:
    from mlx_lm import server

    if not hasattr(server, "ToolCallFormatter"):
        raise SystemExit("this mlx_lm has no server.ToolCallFormatter to replace; use mlx-lm 0.32")
    server.ToolCallFormatter = TolerantToolCallFormatter
    server.main()


if __name__ == "__main__":
    main()
