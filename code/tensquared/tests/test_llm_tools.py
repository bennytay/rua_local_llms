"""The RL LLM controller bridge (tensquared/policies/llm_tools.py) against a fake OpenAI-compatible server.

The fake "model" only reads the text it is sent (cube and target positions from the state
description), so a pass means the prompts, the state text, tool-call parsing, the IK motions
and the turn loop all work together.

    .venv/bin/python tests/test_llm_tools.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["TENSQUARED_WORKSPACE"] = tempfile.mkdtemp(prefix="tensquared_llm_test_")

POS = re.compile(r"(red cube|green target) position: \(x=([-\d.]+), y=([-\d.]+), z=([-\d.]+)\)")
seen: list[dict] = []


def fake_model(messages: list[dict]) -> str:
    """Scripted expert that reads positions from the opening message only."""
    first = messages[1]["content"]
    pos = {name: (float(x), float(y)) for name, x, y, _ in POS.findall(first)}
    (cx, cy), (tx, ty) = pos["red cube"], pos["green target"]
    plan = [("move_to", {"x": cx, "y": cy, "z": 6}), ("move_to", {"x": cx, "y": cy, "z": 1.5}), ("close_gripper", {}),
            ("move_to", {"x": cx, "y": cy, "z": 8}), ("move_to", {"x": tx, "y": ty, "z": 8}),
            ("move_to", {"x": tx, "y": ty, "z": 2.5}), ("open_gripper", {}), ("move_to", {"x": tx, "y": ty, "z": 6})]
    done = sum(m["role"] == "tool" for m in messages)
    turn = plan[done:done + 3]
    if not turn:
        return "The cube is on the target. Done."
    return "".join(f"<tool_call>\n{json.dumps({'name': n, 'arguments': a})}\n</tool_call>\n" for n, a in turn)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"data": [{"id": "fake-qwen"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        seen.append(body)
        self._send({"choices": [{"message": {"role": "assistant", "content": fake_model(body["messages"])}}]})


def main():
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    os.environ["TENSQUARED_LLM_URL"] = f"http://127.0.0.1:{srv.server_port}/v1"
    os.environ["TENSQUARED_LLM_MODE"] = "openai"

    from tensquared import pipeline
    from tensquared.policies.llm_tools import _prompts

    pipeline.train("place_on_target")
    res = pipeline.evaluate("place_on_target", n=5, videos=0)
    assert res["success_rate"] >= 0.8, res
    req = seen[0]
    assert req["model"] == "fake-qwen" and req["temperature"] == 0.0
    assert req["messages"][0]["content"] == _prompts().SYSTEM_PROMPT
    assert [t["function"]["name"] for t in req["tools"]] == ["move_to", "open_gripper", "close_gripper"]
    tools = [m for m in seen[-1]["messages"] if m["role"] == "tool"]
    assert any("holding cube: yes" in m["content"] for m in tools), "the state text never reported a grasp"
    print(f"ok llm_tools bridge: {res['success_rate']:.0%} success over {res['episodes']} episodes, {len(seen)} model calls")

    # The controller must refuse the real arm.
    from tensquared.hardware import runtime
    try:
        runtime.deploy(lambda e: None, "place_on_target", target="real", seconds=1)
    except RuntimeError as e:
        assert "real arm" in str(e)
        print("ok refuses the real arm")
    else:
        raise AssertionError("deploy on the real arm should refuse")
    srv.shutdown()


if __name__ == "__main__":
    main()
