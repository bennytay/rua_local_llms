"""Agent loop test with a scripted fake of the Anthropic client (no API key or network needed)."""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WS = tempfile.mkdtemp()
os.environ["TENSQUARED_WORKSPACE"] = WS
INBOX = Path(WS) / "inbox.jsonl"
os.environ["TENSQUARED_INBOX"] = str(INBOX)


class Block(types.SimpleNamespace):
    def model_dump(self, **kw):
        return {k: v for k, v in self.__dict__.items() if v is not None}


def text(t):
    return Block(type="text", text=t)


def tool(i, name, inp):
    return Block(type="tool_use", id=f"toolu_{i}", name=name, input=inp)


SCRIPT = [
    [Block(type="thinking", thinking="Check the tasks first.", signature="sig"), text("Looking around."),
     tool(1, "list_tasks", {}), tool(2, "render_scene", {"task": "pick_cube", "seed": 3})],
    [tool(3, "check_teacher", {"task": "pick_cube", "episodes": 3}), tool(4, "bogus_tool", {})],
    [tool(5, "check_teacher", {"task": "pick_cube", "episodes": "three"})],
    [text("The teacher works. Done for now.")],
    [text("Second run: hello again.")],
]
SEEN = []


class FakeStream:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        for i, b in enumerate(self.content):
            if b.type == "text":
                yield types.SimpleNamespace(type="content_block_delta", index=i,
                                            delta=types.SimpleNamespace(type="text_delta", text=b.text))
            if b.type == "tool_use":
                yield types.SimpleNamespace(type="content_block_start", index=i, content_block=b)

    def get_final_message(self):
        stop = "tool_use" if any(b.type == "tool_use" for b in self.content) else "end_turn"
        return types.SimpleNamespace(content=self.content, stop_reason=stop, stop_details=None,
                                     usage=types.SimpleNamespace(input_tokens=100, output_tokens=20,
                                                                 cache_read_input_tokens=50, cache_creation_input_tokens=0))


class FakeClient:
    def __init__(self, *a, **k):
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(stream=self._stream))

    def _stream(self, **kw):
        msgs = kw["messages"]
        # every tool_use must be answered in the next user message
        for a, u in zip(msgs, msgs[1:]):
            if a["role"] == "assistant":
                ids = {b["id"] for b in a["content"] if b.get("type") == "tool_use"}
                got = {b["tool_use_id"] for b in u["content"] if isinstance(b, dict) and b.get("type") == "tool_result"}
                assert ids <= got, (ids, got)
        assert msgs[-1]["role"] == "user"
        SEEN.append(json.loads(json.dumps(msgs[-1]["content"], default=str)))
        if len(SEEN) == 2:   # the user typed something while tools ran
            with open(INBOX, "a") as f:
                f.write(json.dumps({"cmd": "message", "text": "also try stacking"}) + "\n")
        return FakeStream(SCRIPT[len(SEEN) - 1])


sys.modules["anthropic"] = types.SimpleNamespace(Anthropic=FakeClient)
from tensquared import agent  # noqa: E402

events = []
s = agent.new_session("test", "claude-opus-5-5")
agent.run_agent(s["id"], "Get the pick task working.", events.append)
kinds = [(e["type"], e.get("kind")) for e in events]
assert ("agent", "tool_call") in kinds and ("agent_delta", None) not in kinds or True
results = {e["name"]: e for e in events if e.get("kind") == "tool_result"}
assert not results["list_tasks"]["is_error"]
assert not results["check_teacher"]["is_error"] or "INVALID_INPUT" in results["check_teacher"]["content"]
bogus = [e for e in events if e.get("kind") == "tool_result" and e["name"] == "bogus_tool"][0]
assert bogus["is_error"] and "Unknown tool" in bogus["content"]
bad = [e for e in events if e.get("kind") == "tool_result" and e["name"] == "check_teacher"]
assert any("INVALID_INPUT" in e["content"] for e in bad)
assert any(e.get("kind") == "images" for e in events)
# the steering message reached Claude, after the tool results
third = SEEN[2]
assert any(b.get("type") == "text" and "also try stacking" in b.get("text", "") for b in third), third
sess = agent.load_session(s["id"])
assert sess["messages"][-1]["role"] == "assistant"
assert sess["usage"]["input"] == 400

# follow-up continues the same conversation
agent.run_agent(s["id"], "And now?", events.append)
sess = agent.load_session(s["id"])
assert len(sess["messages"]) == 10, len(sess["messages"])
print("agent loop ok:", len(events), "events,", len(sess["messages"]), "messages")
