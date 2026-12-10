"""A fake OpenAI-compatible chat server that answers like a given model family.

It reads the red object's position from the opening message and plays a reach: one move_to
5 cm above it, then a short "done" reply. The call is written in the family's native text format
(or as structured tool_calls for family "structured"), streamed as SSE like vLLM / mlx_lm do.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

POS_RE = re.compile(r"red (?:cube|cylinder|block) position: \(x=([-\d.]+), y=([-\d.]+), z=([-\d.]+)\)")


def render_call(family: str, x: float, y: float, z: float) -> str:
    if family == "qwen2.5":
        return f'<tool_call>\n{{"name": "move_to", "arguments": {{"x": {x}, "y": {y}, "z": {z}}}}}\n</tool_call>'
    if family == "qwen3.5":
        return ("<think>\n\n</think>\n\n<tool_call>\n<function=move_to>\n"
                f"<parameter=x>\n{x}\n</parameter>\n<parameter=y>\n{y}\n</parameter>\n<parameter=z>\n{z}\n</parameter>\n"
                "</function>\n</tool_call>")
    if family == "lfm2.5":
        return f"<|tool_call_start|>[move_to(x={x}, y={y}, z={z})]<|tool_call_end|>"
    if family == "functiongemma":
        return f"<start_function_call>call:move_to{{x:{x},y:{y},z:{z}}}<end_function_call>"
    raise KeyError(family)


class Handler(BaseHTTPRequestHandler):
    family = "qwen2.5"
    requests: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):  # /v1/models, used as the readiness probe
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"object": "list", "data": [{"id": "fake", "object": "model"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        msgs = body["messages"]
        first = next(m["content"] for m in msgs if m["role"] == "user")
        x, y, z = map(float, POS_RE.search(first).groups())
        n_asst = sum(m["role"] == "assistant" for m in msgs)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())

        base = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": body["model"]}
        if n_asst == 0 and self.family == "structured":
            tc = {"index": 0, "id": "call_a", "type": "function",
                  "function": {"name": "move_to", "arguments": json.dumps({"x": x, "y": y, "z": z + 5})}}
            send({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [tc]}, "finish_reason": None}]})
            finish = "tool_calls"
        elif n_asst == 0 and self.family == "bad_calls":  # what scripts/mlx_server.py sends
            fns = [{"name": "open_gripper", "arguments": "{}", "format_error": "missing_arguments"},
                   {"name": "__malformed__", "arguments": '{"name": "move_to", ', "format_error": "unparseable"}]
            for i, fn in enumerate(fns):
                tc = {"index": i, "id": f"call_{i}", "type": "function", "function": fn}
                send({**base, "choices": [{"index": 0, "delta": {"tool_calls": [tc]}, "finish_reason": None}]})
            finish = "tool_calls"
        elif n_asst == 0 and self.family == "cut_off":  # the server dies mid-reply
            send({**base, "choices": [{"index": 0, "delta": {"content": "Moving."}, "finish_reason": None}]})
            return
        else:
            text = render_call(self.family, x, y, round(z + 5, 1)) if n_asst == 0 else "I am done."
            for i in range(0, len(text), 7):
                send({**base, "choices": [{"index": 0, "delta": {"content": text[i:i + 7]}, "finish_reason": None}]})
            finish = "stop"
        send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        send({**base, "choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})
        self.wfile.write(b"data: [DONE]\n\n")


def serve(family: str) -> tuple[ThreadingHTTPServer, str]:
    handler = type("H", (Handler,), {"family": family, "requests": []})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"
