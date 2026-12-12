"""CPU tests for the training pipeline: configs, teacher data, tool-call parsers, SFT dataset class.

    python -m pytest tests/test_training_pipeline.py -q

Tests that need verl are skipped when it is not installed. None needs a GPU or network.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "code/rl_training_so101/src"), str(REPO / "scripts")]

import sweep  # noqa: E402
from so101_rl.tool_formats import ParsedCall, parse_functiongemma, parse_lfm2, render_functiongemma, render_lfm2  # noqa: E402

RUNS = ["qwen2.5-1.5b", "qwen3.5-0.8b", "lfm2.5-1.2b", "functiongemma-270m", "qwen3-0.6b", "calib_qwen2.5-1.5b"]
CALLS = [ParsedCall("move_to", {"x": 21.5, "y": -3.0, "z": 6.0}), ParsedCall("close_gripper", {})]


# ---- configs -----------------------------------------------------------------------------------


@pytest.mark.parametrize("run", RUNS)
def test_config_resolves(run):
    cfg = sweep.load(REPO / f"configs/{run}.yaml")
    assert sweep.check(cfg) == []
    assert cfg["run_id"] == run


def test_runs_differ_only_in_model_fields():
    base = {k: v for k, v in sweep.load(REPO / "configs/qwen2.5-1.5b.yaml").items() if k in ("sft", "grpo", "tasks")}
    for run in RUNS[1:5]:
        cfg = sweep.load(REPO / f"configs/{run}.yaml")
        assert {k: cfg[k] for k in base} == base, run


def test_grpo_is_a_short_top_up_without_reference_or_old_log_prob_passes():
    cfg = sweep.load(REPO / "configs/qwen2.5-1.5b.yaml")
    g = cfg["grpo"]
    assert (g["steps"], g["batch_size"], g["group_size"], g["mini_batch_size"]) == (30, 32, 8, 16)
    args = sweep.grpo_args(cfg)
    for want in (
        "actor_rollout_ref.actor.use_kl_loss=False",  # no KL term -> verl builds no reference model
        "algorithm.rollout_correction.bypass_mode=True",
        "actor_rollout_ref.rollout.calculate_log_probs=True",
        "actor_rollout_ref.model.use_fused_kernels=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=False",
    ):
        assert want in args, want
    env = sweep.grpo_env(cfg, "M", "/d", "/o")
    assert env["MAX_TOKEN_LEN_PER_GPU"] == "16384" and env["KL_LOSS_COEF"] == "0"
    assert env["SO101_EARLY_STOP_SUCCESS"] == "0.93" and env["SO101_EARLY_STOP_PATIENCE"] == "2"
    assert "model.enable_gradient_checkpointing=False" in sweep.sft_args(cfg, "d", "o")


def test_kl_term_brings_the_reference_model_back():
    cfg = sweep.load(REPO / "configs/qwen2.5-1.5b.yaml")
    cfg["grpo"]["kl_coef"] = 0.001
    assert "actor_rollout_ref.actor.use_kl_loss=True" in sweep.grpo_args(cfg)


def test_sim_workers_follow_the_cpu_count(monkeypatch):
    for cpus, want in ((4, 8), (28, 24), (128, 32)):
        monkeypatch.setattr(sweep.os, "cpu_count", lambda cpus=cpus: cpus)
        assert sweep.sim_workers("auto") == want
    assert sweep.sim_workers(12) == 12


def test_rua_set_overrides_known_keys_only(monkeypatch):
    monkeypatch.setenv("RUA_SET", "grpo.speed.fused_kernels=false, grpo.steps=10")
    cfg = sweep.load_run(REPO / "configs/qwen2.5-1.5b.yaml")
    assert cfg["grpo"]["speed"]["fused_kernels"] is False and cfg["grpo"]["steps"] == 10
    assert "actor_rollout_ref.model.use_fused_kernels=False" in sweep.grpo_args(cfg)
    monkeypatch.setenv("RUA_SET", "grpo.speed.fused_kernel=false")
    with pytest.raises(SystemExit):
        sweep.load_run(REPO / "configs/qwen2.5-1.5b.yaml")


def test_micro_batch_must_hold_one_episode():
    cfg = sweep.load(REPO / "configs/qwen2.5-1.5b.yaml")
    cfg["grpo"]["speed"]["max_token_len"] = 4096
    assert any("max_token_len" in e for e in sweep.check(cfg))


def _dry_run(script, *configs, **env):
    import os

    full = {**os.environ, "DRY_RUN": "1", "ALLOW_DIRTY": "1", "WORK": env.pop("WORK"), "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", **env}
    full.pop("RUA_SET", None)
    r = subprocess.run(["bash", str(REPO / "scripts" / script), *configs], capture_output=True, text=True, env=full)
    return r.returncode, r.stdout + r.stderr


def test_sft_only_run_pushes_the_sft_model(tmp_path):
    rc, out = _dry_run("train_h100.sh", "configs/qwen3.5-0.8b.yaml", WORK=str(tmp_path), STAGES="sft,push", HF_TOKEN="x")
    assert rc == 0, out
    assert "verl.trainer.sft_trainer" in out and "<prefix>qwen3.5-0.8b-sft (private)" in out
    assert "train_grpo.sh" not in out and "model_merger" not in out


def test_grpo_can_start_from_a_pushed_sft_model(tmp_path):
    rc, out = _dry_run(
        "train_h100.sh", "configs/qwen3.5-0.8b.yaml", WORK=str(tmp_path), STAGES="grpo,merge,push", HF_TOKEN="x", SFT_FROM="me/rua-qwen3.5-0.8b-sft"
    )
    assert rc == 0, out
    assert "download me/rua-qwen3.5-0.8b-sft" in out and "train_grpo.sh" in out
    assert "<prefix>qwen3.5-0.8b (private)" in out and "-sft (private)" not in out


def test_venv_and_model_cache_leave_a_network_volume(tmp_path):
    """Imports from RunPod's network volume took over a minute per process; code goes to local disk."""
    import os

    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "df").write_text("#!/bin/sh\necho Type\necho fuse\n")
    (fake / "df").chmod(0o755)
    path = f"{fake}:{Path(sys.executable).parent}:{os.environ['PATH']}"
    code, out = _dry_run("train_h100.sh", "configs/calib_qwen2.5-1.5b.yaml", WORK=str(tmp_path / "w"), LOCAL=str(tmp_path / "local"), PATH=path)
    assert code == 0, out
    assert f"uv venv --python 3.12 {tmp_path}/local/venv" in out
    assert "network filesystem (fuse)" in out
    assert f"{tmp_path}/w/runs/calib_qwen2.5-1.5b" in out  # checkpoints stay on the volume
    code, out = _dry_run("train_h100.sh", "configs/calib_qwen2.5-1.5b.yaml", WORK=str(tmp_path / "w2"))
    assert code == 0 and f"uv venv --python 3.12 {tmp_path}/w2/venv" in out, out


def test_queue_sets_up_once_and_stops_the_pod(tmp_path):
    rc, out = _dry_run(
        "train_queue.sh", "configs/lfm2.5-1.2b.yaml", "configs/functiongemma-270m.yaml",
        WORK=str(tmp_path), STAGES="setup,sft,push", HF_TOKEN="x", RUNPOD_POD_ID="pod123", AUTO_STOP="terminate",
    )  # fmt: skip
    assert rc == 0, out
    logs = {n: (tmp_path / "queue" / f"{n}.log").read_text() for n in ("lfm2.5-1.2b", "functiongemma-270m")}
    assert "uv pip install" in logs["lfm2.5-1.2b"] and "uv pip install" not in logs["functiongemma-270m"]
    # a dry run pushes nothing, so "terminate" must fall back to "stop": never delete unpushed results
    assert "+ stop pod pod123" in out and "terminate pod" not in out
    assert (tmp_path / "queue" / "summary.txt").read_text().count("ok ") == 2


def test_queue_has_a_spend_guard(tmp_path):
    code, out = _dry_run("train_queue.sh", "configs/calib_qwen2.5-1.5b.yaml", WORK=str(tmp_path), MAX_MINUTES="90")
    assert code == 0, out
    assert "watchdog: stop pod" in out and "after 90 min" in out


def test_scripted_data_is_the_same_in_any_number_of_processes(tmp_path):
    import os

    env = {**os.environ, "PYTHONPATH": f"{REPO}:{REPO / 'code/rl_training_so101/src'}", "MUJOCO_GL": "disable"}
    rows = {}
    for w in (1, 3):
        r = subprocess.run([sys.executable, str(REPO / "scripts/make_teacher_data.py"), "--n", "12", "--workers", str(w), "--out", str(tmp_path / str(w))], capture_output=True, text=True, env=env)
        if "robotstudio_so101" in r.stderr and r.returncode:
            pytest.skip("SO-101 assets not fetched")
        assert r.returncode == 0, r.stderr[-800:]
        rows[w] = [{k: v for k, v in json.loads(line).items() if k != "seconds"} for line in open(tmp_path / str(w) / "episodes.jsonl")]
    assert rows[1] == rows[3]


def test_calibration_is_short():
    cfg = sweep.load(REPO / "configs/calib_qwen2.5-1.5b.yaml")
    assert cfg["grpo"]["steps"] == 3 and cfg["sft"]["max_steps"] == 10
    assert cfg["grpo"]["batch_size"] == sweep.load(REPO / "configs/qwen2.5-1.5b.yaml")["grpo"]["batch_size"]
    # every calibration step is measured: no early stop
    assert sweep.early_stop_env(cfg["grpo"]) == {}


def test_thinking_off_reaches_both_stages():
    cfg = sweep.load(REPO / "configs/qwen3.5-0.8b.yaml")
    assert "+data.apply_chat_template_kwargs.enable_thinking=false" in sweep.sft_args(cfg, "d", "o")
    assert "+data.apply_chat_template_kwargs.enable_thinking=false" in sweep.grpo_args(cfg)


def test_train_grpo_overrides_are_read_from_the_script():
    cfg = sweep.load(REPO / "configs/qwen2.5-1.5b.yaml")
    ov = sweep._train_grpo_overrides(sweep.grpo_env(cfg, "M", "/d", "/o"))
    assert "actor_rollout_ref.model.path=M" in ov
    assert "data.train_batch_size=32" in ov
    assert "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384" in ov
    assert any(o.startswith("actor_rollout_ref.rollout.multi_turn.format=") for o in ov)


@pytest.mark.parametrize("run", ["qwen2.5-1.5b", "lfm2.5-1.2b"])
def test_no_flash_attn_falls_back_to_sdpa(run):
    # verl loads models with flash_attention_2 by default; without flash_attn both stages must ask
    # for SDPA and stop packing sequences (later Hydra overrides win, so these come last).
    cfg = sweep.load(REPO / f"configs/{run}.yaml")
    for args, prefix in ((sweep.sft_args(cfg, "d", "o", flash_attn=False), "model"), (sweep.grpo_args(cfg, flash_attn=False), "actor_rollout_ref.model")):
        assert args[-2:] == [f"{prefix}.use_remove_padding=False", f"+{prefix}.override_config.attn_implementation=sdpa"]
    assert not any("attn_implementation" in a for a in sweep.sft_args(cfg, "d", "o") + sweep.grpo_args(cfg))


def test_train_grpo_uses_the_given_python():
    script = (REPO / "code/rl_training_so101/scripts/train_grpo.sh").read_text()
    assert '"$PYTHON" -m so101_rl.train' in script and "\npython " not in script
    h100 = (REPO / "scripts/train_h100.sh").read_text()
    assert 'PYTHON="$VENV/bin/python"' in h100 and 'vllm==$VLLM_VERSION' in h100


def test_sim_is_the_pinned_so101():
    # training and eval must use the SO-101 MJCF from one Menagerie commit (not an SO-100 model)
    fetch = (REPO / "code/rl_training_so101/scripts/fetch_assets.sh").read_text()
    assert "robotstudio_so101" in fetch and 'MENAGERIE_REF="${MENAGERIE_REF:-526cc497b73413ecd990200b926be9357c6e6b26}"' in fetch
    from so101_rl.sim.env import DEFAULT_MODEL_PATH

    assert DEFAULT_MODEL_PATH.parent.name == "robotstudio_so101" and DEFAULT_MODEL_PATH.name == "so101.xml"


def test_cost_table_without_calibration():
    table = sweep.cost_table(None, 2.69, 25, 2900)
    assert "ESTIMATE" in table and "all four" in table


def test_meta_records_commit(tmp_path):
    cfg = sweep.load(REPO / "configs/calib_qwen2.5-1.5b.yaml")
    meta = sweep.write_meta(cfg, tmp_path / "m.json", ["timing.grpo_step_s=12.5", 'hf_repo="me/x"'])
    assert len(meta["git"]["commit"]) == 40
    assert meta["timing"]["grpo_step_s"] == 12.5 and meta["hf_repo"] == "me/x"


def test_grpo_step_seconds(tmp_path):
    log = tmp_path / "g.log"
    log.write_text("step:1 - timing_s/step:100.0 - x\nstep:2 - timing_s/step:80.5\nstep:3 - timing_s/step:90\n")
    assert sweep.grpo_step_seconds(log) == 90.0


def test_grpo_phase_seconds(tmp_path):
    log = tmp_path / "g.log"
    log.write_text(
        "step:1 - timing_s/gen:30.9 - timing_s/old_log_prob:65.1 - timing_s/update_actor:170.0 - timing_s/step:342.1\n"
        "step:2 - timing_s/gen:24.5 - timing_s/update_actor:137.6 - timing_s/step:265.9\n"
    )
    assert sweep.grpo_phase_seconds(log) == {"gen": 30.9, "old_log_prob": 65.1, "update_actor": 170.0, "step": 342.1}


# ---- tool-call formats -------------------------------------------------------------------------


def test_lfm2_round_trip():
    text = "Moving.\n" + render_lfm2(CALLS)
    content, calls, bad = parse_lfm2(text)
    assert [(c.name, c.args) for c in calls] == [(c.name, c.args) for c in CALLS] and bad == 0
    assert content.strip() == "Moving."
    assert parse_lfm2("<|tool_call_start|>[move_to(1, 2)]<|tool_call_end|>")[2] == 1


def test_functiongemma_round_trip():
    content, calls, bad = parse_functiongemma(render_functiongemma(CALLS))
    assert [(c.name, c.args) for c in calls] == [(c.name, c.args) for c in CALLS] and bad == 0


# ---- FunctionGemma tool results (needs its gated tokenizer, e.g. after a Mac run) ---------------


@pytest.fixture(scope="module")
def fg_tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("google/functiongemma-270m-it", local_files_only=True)
    except Exception:
        pytest.skip("FunctionGemma tokenizer not downloaded")


def _fg_conversation():
    from make_teacher_data import Recorder
    from so101_rl.sim.env import SO101Env

    rec = Recorder(SO101Env("lift", 2_000_000))
    rec.turn([("open_gripper", {}), ("move_to", {"x": 20.0, "y": 1.5, "z": 6.0})])
    rec.turn([("close_gripper", {})])
    rec.finish("Done.")
    return rec.messages


def test_functiongemma_sft_example(fg_tok):
    from so101_rl.function_gemma import is_function_gemma, sft_example
    from so101_rl.prompts import TOOL_SCHEMAS

    assert is_function_gemma(fg_tok)
    msgs = _fg_conversation()
    ids, mask = sft_example(fg_tok, msgs, TOOL_SCHEMAS)
    assert len(ids) == len(mask)
    assert fg_tok.decode(ids) == fg_tok.apply_chat_template(msgs, tools=TOOL_SCHEMAS, tokenize=False)
    trained = fg_tok.decode([i for i, m in zip(ids, mask) if m])
    assert trained == (
        "<start_function_call>call:open_gripper{}<end_function_call>"
        "<start_function_call>call:move_to{x:20.0,y:1.5,z:6.0}<end_function_call><start_function_response>"
        "<start_function_call>call:close_gripper{}<end_function_call><start_function_response>"
        "Done.<end_of_turn>\n"
    )


def test_functiongemma_rollout_tokens_match_template(fg_tok):
    """GRPO appends tool results to the rollout; the result must equal rendering the conversation."""
    from so101_rl.function_gemma import tool_result_ids
    from so101_rl.prompts import TOOL_SCHEMAS

    msgs = _fg_conversation()

    def ids(n):
        text = fg_tok.apply_chat_template(msgs[:n], tools=TOOL_SCHEMAS, tokenize=False)
        return fg_tok.encode(text, add_special_tokens=False)

    names = [c["function"]["name"] for c in msgs[2]["tool_calls"]]
    contents = [m["content"] for m in msgs[3:5]]
    before = ids(3)  # ends with <start_function_response>, where the model stops
    assert before + tool_result_ids(fg_tok, names, contents, before[-1]) == ids(5)
    # without the stop token, the opening tag is added
    assert before[:-1] + tool_result_ids(fg_tok, names, contents, before[-2]) == ids(5)


# ---- teacher data ------------------------------------------------------------------------------


def test_teacher_data_scripted(tmp_path):
    out = tmp_path / "sft"
    subprocess.run(
        [sys.executable, str(REPO / "scripts/make_teacher_data.py"), "--teacher", "scripted", "--n", "12",
         "--recovery-frac", "0.5", "--out", str(out)],
        check=True, capture_output=True,
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["successful"] >= 10
    import pandas as pd

    df = pd.read_parquet(out / "train.parquet")
    msgs = json.loads(df.iloc[0]["messages"])
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    roles = {m["role"] for m in msgs}
    assert roles == {"system", "user", "assistant", "tool"}
    # arguments stay per-call dicts (no nulls for the other tools' keys)
    for m in msgs:
        for tc in m.get("tool_calls", []):
            if tc["function"]["name"] != "move_to":
                assert tc["function"]["arguments"] == {}
    # SFT seeds never overlap RL validation seeds
    assert df["seed"].min() >= 2_000_000


# ---- verl pieces (skipped without verl) --------------------------------------------------------


class _FakeTok:
    """decode() returns the text that was 'encoded' (ids index into a list of strings)."""

    unk_token_id = 0

    def __init__(self):
        self.texts = []

    def encode(self, text):
        self.texts.append(text)
        return [len(self.texts) - 1]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.texts[i] for i in ids)

    def convert_tokens_to_ids(self, t):
        return 0


@pytest.mark.parametrize("fmt,render", [("rua_lfm2", render_lfm2), ("rua_functiongemma", render_functiongemma)])
def test_verl_parser(fmt, render):
    pytest.importorskip("verl")
    from verl.experimental.agent_loop.tool_parser import ToolParser

    import so101_rl.verl_parsers  # noqa: F401

    tok = _FakeTok()
    parser = ToolParser.get_tool_parser(fmt, tok)
    content, calls = asyncio.run(parser.extract_tool_calls(tok.encode("ok " + render(CALLS))))
    assert [(c.name, json.loads(c.arguments)) for c in calls] == [(c.name, c.args) for c in CALLS]
    assert "ok" in content
    _, none = asyncio.run(parser.extract_tool_calls(tok.encode("Done, the cube is lifted.")))
    assert none == []


def test_qwen3_coder_needs_tool_schemas():
    # preflight must pass the schemas, as GRPO does: without them numbers come back as strings
    pytest.importorskip("verl")
    from verl.experimental.agent_loop.tool_parser import ToolParser
    from verl.tools.schemas import OpenAIFunctionToolSchema

    from so101_rl.prompts import TOOL_SCHEMAS

    tok = _FakeTok()
    parser = ToolParser.get_tool_parser("qwen3_coder", tok)
    text = "<tool_call>\n<function=move_to>\n<parameter=x>\n21.5\n</parameter>\n<parameter=y>\n-3.0\n</parameter>\n<parameter=z>\n6.0\n</parameter>\n</function>\n</tool_call>"
    schemas = [OpenAIFunctionToolSchema.model_validate(t) for t in TOOL_SCHEMAS]
    _, calls = asyncio.run(parser.extract_tool_calls(tok.encode(text), schemas))
    assert json.loads(calls[0].arguments) == {"x": 21.5, "y": -3.0, "z": 6.0}


def _hermes_tokenizer():
    """A word-level tokenizer with a Qwen2.5-style hermes chat template, built offline."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.model = models.WordLevel(vocab={**{chr(i): i for i in range(256)}, "[UNK]": 256}, unk_token="[UNK]")
    tok.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[UNK]", eos_token="[UNK]")
    fast.chat_template = (
        "{% for m in messages %}"
        "{% if m.role == 'system' %}<s>{{ m.content }}{% if tools %} T:{{ tools | length }}{% endif %}</s>"
        "{% elif m.role == 'user' %}<u>{{ m.content }}</u>"
        "{% elif m.role == 'tool' %}<t>{{ m.content }}</t>"
        "{% else %}<a>{{ m.content }}{% for tc in m.tool_calls or [] %}<tool_call>{\"name\": \"{{ tc.function.name }}\", "
        "\"arguments\": {{ tc.function.arguments | tojson }}}</tool_call>{% endfor %}</a>{% endif %}"
        "{% endfor %}{% if add_generation_prompt %}<a>{% endif %}"
    )
    return fast


def test_json_messages_sft_dataset(tmp_path):
    pytest.importorskip("verl")
    from omegaconf import OmegaConf

    from so101_rl.sft_dataset import JsonMessagesSFTDataset

    out = tmp_path / "sft"
    subprocess.run(
        [sys.executable, str(REPO / "scripts/make_teacher_data.py"), "--n", "6", "--tasks", "lift", "--out", str(out)],
        check=True, capture_output=True,
    )
    cfg = OmegaConf.create({"max_length": 20000, "truncation": "error", "pad_mode": "no_padding", "messages_key": "messages", "tools_key": "tools"})
    tok = _hermes_tokenizer()
    ds = JsonMessagesSFTDataset(str(out / "train.parquet"), tok, cfg)
    item = ds[0]
    trained = "".join(tok.convert_ids_to_tokens(item["input_ids"][item["loss_mask"].bool()].tolist()))
    assert '"name": "close_gripper", "arguments": {}' in trained  # no {"x": null, ...}
    assert "holding cube" not in trained  # observations are not trained on


def test_grpo_checkpoints_skip_the_optimizer_and_the_loader_runs_in_process():
    cfg = sweep.load(REPO / "configs/qwen2.5-1.5b.yaml")
    args = sweep.grpo_args(cfg)
    assert "data.dataloader_num_workers=0" in args
    assert "actor_rollout_ref.actor.checkpoint.save_contents=[model,extra]" in args
    cfg["grpo"]["speed"]["save_optimizer"] = True
    assert "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]" in sweep.grpo_args(cfg)
    # SFT keeps only the Hugging Face copy, which is what GRPO and the push read.
    assert "checkpoint.save_contents=[extra,hf_model]" in sweep.sft_args(cfg, "d", "o")


def test_a_shutdown_error_after_the_last_saved_step_counts_as_finished(tmp_path):
    log = tmp_path / "grpo.log"
    ckpt = tmp_path / "grpo"
    (ckpt / "global_step_3" / "actor").mkdir(parents=True)
    (ckpt / "latest_checkpointed_iteration.txt").write_text("3")
    line = "(SO101TaskRunner pid=1) step:{n} - global_seqlen/min:1 - timing_s/gen:5.0 - timing_s/step:{t} - x:1\n"
    log.write_text("".join(line.format(n=n, t=100 + n) for n in (1, 2, 3)) + "RuntimeError: DataLoader worker (pid 9) is killed by signal: Killed.\n")
    assert sweep.grpo_last_step(log) == 3
    assert sweep.grpo_finished(log, ckpt)
    # A crash two steps after the last save is a real failure.
    log.write_text("".join(line.format(n=n, t=100 + n) for n in (1, 2, 3, 4, 5)))
    assert not sweep.grpo_finished(log, ckpt)
    assert not sweep.grpo_finished(log, tmp_path / "missing")
