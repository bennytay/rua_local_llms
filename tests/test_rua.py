"""CPU tests for the rua eval harness: tasks, the train/SO101Env equivalence, the place fix,
the parsers, and full episodes against a fake server in each family's format.

    PYTHONPATH=. python -m pytest -q tests/test_rua.py
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from rua.env import RuaEnv  # noqa: E402
from rua.families import FAMILIES, get_family, model_size_b  # noqa: E402
from rua.policies import scripted_actions  # noqa: E402
from rua.runner import OpenAIChatPolicy, model_info, run_episode, run_many  # noqa: E402
from rua.tasks import TASKS, held_out_tasks, resolve, train_tasks  # noqa: E402
from so101_rl.prompts import execute_tool, initial_messages  # noqa: E402
from so101_rl.sim.env import SO101Env  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import fake_openai  # noqa: E402
import mlx_server  # noqa: E402


def test_registry():
    assert train_tasks() == ["reach", "lift", "place", "place_distractors"]
    assert len(held_out_tasks()) >= 10
    assert set(resolve("shape")) == {"lift_cylinder", "place_cylinder", "lift_small_block", "place_small_block"}
    assert resolve("train,stack") == ["reach", "lift", "place", "place_distractors", "stack"]


def test_distractor_task_fails_on_wrong_block():
    """The expert's motions aimed at a distractor put it on the disc; that must not count."""
    for seed in (1_000_000, 1_000_001):
        env = RuaEnv("place_distractors", seed)
        assert 2 <= len(env.objects) <= 4 and env.target_colour in env.task_instruction()
        cube = env._cube_body
        env._cube_body = env._obj_body[1]
        plan = scripted_actions(env)
        env._cube_body = cube
        for name, args in plan:
            execute_tool(env, name, args)
        assert env.other_on_target() and not env.success()


@pytest.mark.parametrize("task", ["reach", "lift", "place"])
def test_train_tasks_match_so101env(task):
    """Same scene, same sampled positions, same prompt, same outcome as the env GRPO trains on."""
    for seed in (0, 1, 1_000_003):
        a, b = RuaEnv(task, seed), SO101Env(task, seed)
        assert initial_messages(a) == initial_messages(b)
        for name, args in scripted_actions(b):
            assert execute_tool(a, name, args) == execute_tool(b, name, args)
        assert a.success() == b.success()
        assert a.reward() == b.reward()


@pytest.mark.parametrize("task", list(TASKS))
def test_scripted_expert_solves_every_task(task):
    n, wins = 8, 0
    for s in range(n):
        env = RuaEnv(task, 1_000_000 + s)
        for name, args in scripted_actions(env):
            execute_tool(env, name, args)
        wins += env.success()
    assert wins / n >= 0.75, f"{task}: {wins}/{n}"


@pytest.mark.parametrize("task", ["place", "place_cylinder", "stack"])
def test_pressing_without_release_fails(task):
    """The loose place check: holding the object down on the goal with closed jaws is not success."""
    for seed in range(1_000_000, 1_000_006):
        env = RuaEnv(task, seed)
        plan = scripted_actions(env)
        i = [n for n, _ in plan].index("open_gripper", 1)
        for name, args in plan[:i]:
            execute_tool(env, name, args)
        assert env.gripper_closed and not env.success()
        for name, args in plan[i:]:
            execute_tool(env, name, args)
        if env.success():
            return
    pytest.fail("scripted plan never succeeded after releasing")


def test_doing_nothing_fails():
    for task in resolve("all"):  # SO-101 tasks; LIBERO tasks are not RuaEnv scenes
        assert not RuaEnv(task, 3).success()


def test_held_out_text():
    s = RuaEnv("stack", 0).describe()
    assert "blue cube position" in s and "holding red cube" in s and "green target" not in s
    s = RuaEnv("place_cylinder", 0).describe()
    assert "red cylinder position" in s and "cm tall" in s
    assert RuaEnv("lift_reworded", 1).task_instruction() != RuaEnv("lift", 1).task_instruction()


# ----------------------------------------------------------------------------- parsers
CASES = {
    "qwen2.5": '<tool_call>\n{"name": "move_to", "arguments": {"x": 20.5, "y": -3, "z": 6}}\n</tool_call>\n'
               '<tool_call>\n{"name": "close_gripper", "arguments": {}}\n</tool_call>',
    "qwen3.5": "<think>\nplan\n</think>\n\n<tool_call>\n<function=move_to>\n<parameter=x>\n20.5\n</parameter>\n"
               "<parameter=y>\n-3\n</parameter>\n<parameter=z>\n6\n</parameter>\n</function>\n</tool_call>\n"
               "<tool_call>\n<function=close_gripper>\n</function>\n</tool_call>",
    "lfm2.5": "<|tool_call_start|>[move_to(x=20.5, y=-3, z=6), close_gripper()]<|tool_call_end|>",
    "functiongemma": "<start_function_call>call:move_to{x:20.5,y:-3,z:6}<end_function_call>"
                     "<start_function_call>call:close_gripper{}<end_function_call>",
}


@pytest.mark.parametrize("fam", list(CASES))
def test_parsers(fam):
    content, calls, fmt = FAMILIES[fam].parse_with_content(CASES[fam])
    assert fmt == FAMILIES[fam].parser
    assert [(c.name, c.args) for c in calls] == [("move_to", {"x": 20.5, "y": -3, "z": 6}), ("close_gripper", {})]
    assert content == ""


def test_parser_edge_cases():
    q = get_family("Qwen/Qwen2.5-1.5B-Instruct")
    assert q.parse("I'm done.") == []
    assert q.parse("<tool_call>\n{bad json}\n</tool_call>")[0].malformed
    # foreign format still acts, and is reported
    _, calls, fmt = q.parse_with_content(CASES["lfm2.5"])
    assert fmt == "lfm" and calls[0].name == "move_to"
    assert get_family("google/functiongemma-270m-it").parse(
        "<start_function_call>call:say{text:<escape>a, b: {c}<escape>,n:2}<end_function_call>")[0].args == {"text": "a, b: {c}", "n": 2}
    assert get_family("LiquidAI/LFM2.5-1.2B-Instruct").parse("<|tool_call_start|>[move_to(1, 2)]<|tool_call_end|>")[0].malformed
    # truncated output (max_tokens) still yields the call
    assert get_family("Qwen/Qwen3.5-0.8B").parse("<tool_call>\n<function=open_gripper>\n")[0].name == "open_gripper"
    assert model_size_b("google/functiongemma-270m-it") == 0.27
    assert model_size_b("Qwen/Qwen3.5-0.8B") == 0.8


def test_families_import_without_mujoco():
    import subprocess
    code = "import sys; sys.modules['mujoco']=None; sys.modules['torch']=None; import rua.families"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


# ------------------------------------------------------------------ end to end, fake server
@pytest.mark.parametrize("fam", ["qwen2.5", "qwen3.5", "lfm2.5", "functiongemma", "structured"])
def test_episode_against_fake_server(fam):
    srv, url = fake_openai.serve(fam)
    try:
        model = {"qwen2.5": "Qwen/Qwen2.5-1.5B-Instruct", "qwen3.5": "Qwen/Qwen3.5-0.8B",
                 "lfm2.5": "LiquidAI/LFM2.5-1.2B-Instruct", "functiongemma": "google/functiongemma-270m-it",
                 "structured": "frontier-model"}[fam]
        info = model_info(model, base_url=url)
        rec = asyncio.run(run_episode(OpenAIChatPolicy(model, url), info, "reach", 1_000_000, "test"))
        assert rec["error"] is None, rec["error"]
        assert rec["success"] and rec["turns"] == 2 and rec["end_reason"] == "said_done"
        assert rec["native_format"] is True
        assert rec["tool_calls"][0]["name"] == "move_to"
        assert rec["time_per_turn_s"] > 0 and rec["completion_tokens"] == [20, 20]
        reqs = srv.RequestHandlerClass.requests
        assert reqs[0]["tools"][0]["function"]["name"] == "move_to"
        hist = reqs[1]["messages"]
        assert hist[-1]["role"] == "tool" and "gripper position" in hist[-1]["content"]
        if fam == "qwen3.5":
            assert reqs[0]["chat_template_kwargs"] == {"enable_thinking": False}
        json.dumps(rec)
    finally:
        srv.shutdown()


def run_fake(fam):
    srv, url = fake_openai.serve(fam)
    try:
        info = model_info("frontier-model", base_url=url)
        rec = asyncio.run(run_episode(OpenAIChatPolicy("frontier-model", url), info, "reach", 1_000_000, "test"))
        return rec, srv.RequestHandlerClass.requests
    finally:
        srv.shutdown()


def test_bad_structured_calls_count_as_format_errors():
    rec, reqs = run_fake("bad_calls")
    assert rec["error"] is None
    assert rec["n_format_errors"] == 2 and rec["n_malformed"] == 1 and rec["native_format"] is False
    assert [c["name"] for c in rec["tool_calls"]] == ["open_gripper", "__malformed__"]
    assert "gripper position" in rec["tool_calls"][0]["result"]  # a call with no arguments still runs
    sent = reqs[1]["messages"]
    history = next(m["tool_calls"] for m in sent if m["role"] == "assistant")
    assert all(isinstance(json.loads(c["function"]["arguments"]), dict) for c in history)


def test_cut_off_reply_is_a_format_error_not_done():
    rec, _ = run_fake("cut_off")
    assert rec["end_reason"] == "cut_off"
    assert rec["n_format_errors"] == 1 and rec["native_format"] is False


def test_clean_episode_has_no_format_errors():
    rec, _ = run_fake("structured")
    assert rec["n_format_errors"] == 0 and rec["native_format"] is True


def test_functiongemma_tool_results_name_the_tool():
    """Its chat template refuses a tool result without a name, also when the server parses the calls."""
    srv, url = fake_openai.serve("structured")
    try:
        model = "google/functiongemma-270m-it"
        rec = asyncio.run(run_episode(OpenAIChatPolicy(model, url), model_info(model, base_url=url), "reach", 1_000_000, "t"))
        assert rec["error"] is None
        results = [m for m in srv.RequestHandlerClass.requests[1]["messages"] if m["role"] == "tool"]
        assert [m["name"] for m in results] == ["move_to"]
    finally:
        srv.shutdown()


def test_mlx_server_keeps_bad_calls():
    f = mlx_server.TolerantToolCallFormatter(lambda text, tools: json.loads(text), None, streaming=True)
    calls = f(['{"name": "close_gripper"}', '{"name": "move_to", ', "[1]", '{"name": "move_to", "arguments": {"x": 1}}'])
    assert [c["function"]["name"] for c in calls] == ["close_gripper", "__malformed__", "__malformed__", "move_to"]
    assert [c["function"].get("format_error") for c in calls] == ["missing_arguments", "unparseable", "unparseable", None]
    assert calls[0]["function"]["arguments"] == "{}" and json.loads(calls[3]["function"]["arguments"]) == {"x": 1}
    assert [c["index"] for c in calls] == [0, 1, 2, 3]
    assert f([]) == [] and f(None) == []


def test_run_many_jsonl_and_resume(tmp_path):
    out = tmp_path / "r.jsonl"
    info = model_info("scripted")
    recs = asyncio.run(run_many(lambda: "scripted", info, ["reach", "stack"], [1_000_000, 1_000_001], out, "t",
                                log=lambda *_: None))
    assert len(recs) == 4 and len(out.read_text().splitlines()) == 4
    again = asyncio.run(run_many(lambda: "scripted", info, ["reach", "stack"], [1_000_000, 1_000_001], out, "t",
                                 log=lambda *_: None))
    assert again == []
    r = json.loads(out.read_text().splitlines()[0])
    for k in ("run_id", "model", "family", "model_size_b", "task", "split", "seed", "success", "turns",
              "time_per_turn_s", "tool_calls", "raw_outputs"):
        assert k in r
