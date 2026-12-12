"""Resolve sweep configs and turn them into verl arguments, run metadata and cost estimates.

scripts/train_h100.sh calls this; you can also run it on a laptop (no GPU, no verl needed).

    python scripts/sweep.py show configs/qwen3.5-0.8b.yaml          # resolved config
    python scripts/sweep.py sft-args configs/X.yaml --data D --out O  # verl SFT overrides, one per line
    python scripts/sweep.py grpo-args configs/X.yaml --model M --data D --out O
    python scripts/sweep.py validate configs/*.yaml [--verl-config-dir DIR]  # compose with verl's Hydra configs
    python scripts/sweep.py meta configs/X.yaml --out run_meta.json --set key=value ...
    python scripts/sweep.py push runs/X/final_hf --repo you/rua-X --meta runs/X/run_meta.json
    python scripts/sweep.py cost --calib runs/calib_qwen2.5-1.5b/run_meta.json --rate 2.69
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
MODEL_CONFIGS = ["qwen2.5-1.5b", "qwen3.5-0.8b", "lfm2.5-1.2b", "functiongemma-270m"]
BUILTIN_FORMATS = {"hermes", "qwen3_coder"}
RUA_FORMATS = {"rua_lfm2", "rua_functiongemma"}

# Share of a GRPO step that does not scale with model size (env stepping, vLLM scheduling,
# weight sync). Used only to extrapolate the calibration run to other sizes; replace the estimate
# with each model's own measured step time once it has run.
FIXED_SHARE = 0.35


# ---- config ------------------------------------------------------------------------------------


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: str | Path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = _merge(load(path.parent / base), cfg)
    cfg["_config_file"] = str(path.resolve().relative_to(REPO)) if path.resolve().is_relative_to(REPO) else str(path)
    return cfg


def check(cfg: dict) -> list[str]:
    errors = []
    for key in ("run_id", "model", "tool_format", "sft", "grpo"):
        if key not in cfg:
            errors.append(f"missing {key}")
    fmt = cfg.get("tool_format")
    if fmt and fmt not in BUILTIN_FORMATS | RUA_FORMATS:
        errors.append(f"unknown tool_format {fmt}")
    g = cfg.get("grpo", {})
    if g and g["steps"] * g["batch_size"] > g["n_train"]:
        errors.append("grpo.n_train is smaller than steps * batch_size (episodes would repeat)")
    if g and g["max_turns"] < cfg.get("max_actions", 20) + 1:
        errors.append("grpo.max_turns must be >= max_actions + 1")
    return errors


# ---- verl arguments ----------------------------------------------------------------------------


def attn_args(prefix: str, flash_attn: bool) -> list[str]:
    """Overrides for a box without flash-attn.

    verl loads every model with `attn_implementation=flash_attention_2` unless told otherwise, so
    without the flash_attn package the model load fails. Fall back to PyTorch SDPA, and turn
    remove-padding off: packed sequences are only kept apart by flash-attn's varlen kernels.
    """
    if flash_attn:
        return []
    return [f"{prefix}.use_remove_padding=False", f"+{prefix}.override_config.attn_implementation=sdpa"]


def sft_args(
    cfg: dict, data: str, out: str, project: str = "rua_sweep", logger: str = "['console','wandb']", gpus: int = 1, flash_attn: bool = True
) -> list[str]:
    s = cfg["sft"]
    args = [
        f"data.train_files={data}/train.parquet",
        f"data.val_files={data}/val.parquet",
        "data.custom_cls.path=pkg://so101_rl.sft_dataset",
        "data.custom_cls.name=JsonMessagesSFTDataset",
        "data.messages_key=messages",
        "data.tools_key=tools",
        f"data.max_length={s['max_length']}",
        f"data.train_batch_size={s['batch_size']}",
        f"data.micro_batch_size_per_gpu={s['micro_batch_size']}",
        "data.truncation=error",
        f"model.path={cfg['model']}",
        f"model.use_remove_padding={cfg['use_remove_padding']}",
        "model.enable_gradient_checkpointing=True",
        f"optim.lr={s['lr']}",
        f"optim.lr_warmup_steps_ratio={s['warmup_ratio']}",
        f"optim.lr_scheduler_type={s['scheduler']}",
        f"trainer.total_epochs={s['epochs']}",
        f"trainer.project_name={project}",
        f"trainer.experiment_name={cfg['run_id']}_sft",
        f"trainer.default_local_dir={out}",
        f"trainer.logger={logger}",
        f"trainer.n_gpus_per_node={gpus}",
        "trainer.save_freq=-1",  # only the last step is saved (verl always saves the last step)
        "trainer.max_ckpt_to_keep=1",
        "trainer.resume_mode=disable",
        "checkpoint.save_contents=[model,extra,hf_model]",
    ]
    if s.get("max_steps"):
        args.append(f"trainer.total_training_steps={s['max_steps']}")
    kw = cfg.get("chat_template_kwargs") or {}
    if kw:
        args += [f"+data.apply_chat_template_kwargs.{k}={json.dumps(v)}" for k, v in kw.items()]
        if "enable_thinking" in kw:
            args.append(f"data.enable_thinking_default={kw['enable_thinking']}")
    return args + attn_args("model", flash_attn)


def grpo_env(cfg: dict, model: str, data: str, out: str) -> dict[str, str]:
    """Environment variables read by code/rl_training_so101/scripts/train_grpo.sh."""
    g = cfg["grpo"]
    return {
        "MODEL_PATH": model,
        "DATA_DIR": data,
        "OUTPUT_DIR": out,
        "EXPERIMENT_NAME": f"{cfg['run_id']}_grpo",
        "TRAIN_BATCH_SIZE": str(g["batch_size"]),
        "ROLLOUT_N": str(g["group_size"]),
        "PPO_MINI_BATCH_SIZE": str(g["mini_batch_size"]),
        "MAX_PROMPT_LENGTH": str(g["max_prompt_length"]),
        "MAX_RESPONSE_LENGTH": str(g["max_response_length"]),
        "MAX_TURNS": str(g["max_turns"]),
        "ACTOR_LR": str(g["lr"]),
        "KL_LOSS_COEF": str(g["kl_coef"]),
        "ROLLOUT_GPU_MEM_UTIL": str(g["rollout_gpu_mem_util"]),
        "SAVE_FREQ": str(g["save_freq"]),
        "TEST_FREQ": str(g["test_freq"]),
        "MAX_CKPT_TO_KEEP": "1",
    }


def grpo_args(cfg: dict, flash_attn: bool = True) -> list[str]:
    """Hydra overrides appended to train_grpo.sh's own."""
    g = cfg["grpo"]
    args = [
        "trainer.use_v1=False",  # so101_rl.train hooks the v0 trainer (still in verl 0.9)
        f"trainer.total_training_steps={g['steps']}",
        f"actor_rollout_ref.rollout.multi_turn.format={cfg['tool_format']}",
        f"actor_rollout_ref.model.use_remove_padding={cfg['use_remove_padding']}",
    ]
    kw = cfg.get("chat_template_kwargs") or {}
    args += [f"+data.apply_chat_template_kwargs.{k}={json.dumps(v)}" for k, v in kw.items()]
    return args + attn_args("actor_rollout_ref.model", flash_attn)


# ---- metadata ----------------------------------------------------------------------------------


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, cwd=REPO).stdout.strip()
    except Exception:
        return ""


def git_info() -> dict:
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_run(["git", "status", "--porcelain", "--untracked-files=no"])),
        "remote": _run(["git", "remote", "get-url", "origin"]),
    }


def versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in ("verl", "vllm", "torch", "transformers", "flash_attn", "mujoco"):
        try:
            mod = __import__(pkg)
            out[pkg] = getattr(mod, "__version__", "?")
        except Exception:
            out[pkg] = None
    gpu = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    out["gpu"] = gpu or None
    # which SO-101 model the sim used (MuJoCo Menagerie robotstudio_so101, pinned in fetch_assets.sh)
    pin = REPO / "code/rl_training_so101/assets/robotstudio_so101/MENAGERIE_COMMIT"
    out["so101_menagerie_commit"] = pin.read_text().strip() if pin.exists() else None
    return out


def _parse_value(v: str):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def write_meta(cfg: dict, out: Path, sets: list[str]) -> dict:
    meta = json.loads(out.read_text()) if out.exists() else {}
    meta.setdefault("run_id", cfg["run_id"])
    meta.setdefault("model", cfg["model"])
    meta.setdefault("config", cfg)
    meta.setdefault("git", git_info())
    meta.setdefault("started_at", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    meta["versions"] = versions()
    for s in sets:
        key, _, val = s.partition("=")
        node = meta
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = _parse_value(val)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2, default=str))
    return meta


def grpo_step_seconds(log: Path) -> float | None:
    """Median `timing_s/step` from a verl console log."""
    vals = [float(m) for m in re.findall(r"timing_s/step:([0-9.]+)", log.read_text(errors="ignore"))]
    if not vals:
        return None
    vals.sort()
    return vals[len(vals) // 2]


# ---- cost --------------------------------------------------------------------------------------


def sft_steps(cfg: dict, n_episodes: int) -> int:
    s = cfg["sft"]
    if s.get("max_steps"):
        return s["max_steps"]
    return math.ceil(n_episodes * (1 - 0.05) / s["batch_size"]) * s["epochs"]


def cost_table(calib: dict | None, rate: float, setup_min: float, sft_episodes: int) -> str:
    if calib and calib.get("timing", {}).get("grpo_step_s"):
        t_grpo = calib["timing"]["grpo_step_s"]
        t_sft = calib["timing"].get("sft_step_s") or 2.0
        p_cal = calib["config"].get("params_b", 1.54)
        src = f"measured on {calib.get('versions', {}).get('gpu') or 'the calibration box'}"
    else:
        # Prior guess for one H100 before calibration: ~1.3M tokens per step (512 episodes of
        # ~2.5k tokens), rollout ~30-40 s, actor + ref + old-logprob passes ~70 s for 1.5B.
        t_grpo, t_sft, p_cal = 110.0, 2.5, 1.54
        src = "ESTIMATE (no calibration run yet)"
    lines = [
        f"Cost per model on one H100 at ${rate:.2f}/h, {src}.",
        f"Assumes {setup_min:.0f} min setup per box, step time = calib x ({FIXED_SHARE} + {1 - FIXED_SHARE} x params / {p_cal}B).",
        "",
        "| model | SFT steps | GRPO steps | SFT min | GRPO h | total h | cost |",
        "|---|---|---|---|---|---|---|",
    ]
    total = 0.0
    for name in MODEL_CONFIGS:
        cfg = load(CONFIGS / f"{name}.yaml")
        scale = FIXED_SHARE + (1 - FIXED_SHARE) * cfg["params_b"] / p_cal
        n_sft = sft_steps(cfg, sft_episodes)
        sft_min = n_sft * t_sft * scale / 60
        # validation every test_freq steps costs about one rollout phase (~1/3 step)
        n_val = cfg["grpo"]["steps"] // cfg["grpo"]["test_freq"] + 1
        grpo_h = (cfg["grpo"]["steps"] + n_val / 3) * t_grpo * scale / 3600
        hours = sft_min / 60 + grpo_h + setup_min / 60
        total += hours * rate
        lines.append(f"| {cfg['run_id']} | {n_sft} | {cfg['grpo']['steps']} | {sft_min:.0f} | {grpo_h:.1f} | {hours:.1f} | ${hours * rate:.0f} |")
    lines.append(f"| **all four** | | | | | | **${total:.0f}** |")
    return "\n".join(lines)


# ---- validation against verl's Hydra configs ---------------------------------------------------


def validate(paths: list[str], verl_config_dir: str | None) -> int:
    bad = 0
    for p in paths:
        cfg = load(p)
        errs = check(cfg)
        if verl_config_dir:
            from hydra import compose, initialize_config_dir

            env = grpo_env(cfg, cfg["model"], "/data/rl", "/ckpt/grpo")
            try:
                with initialize_config_dir(config_dir=os.path.abspath(verl_config_dir), version_base=None):
                    for fa in (True, False):  # with and without flash-attn on the box
                        s = compose("sft_trainer_engine", overrides=sft_args(cfg, "/data/sft", "/ckpt/sft", flash_attn=fa))
                        c = compose("ppo_trainer", overrides=_train_grpo_overrides(env) + grpo_args(cfg, flash_attn=fa))
                        assert c.actor_rollout_ref.rollout.multi_turn.format == cfg["tool_format"]
                        assert c.trainer.total_training_steps == cfg["grpo"]["steps"]
                        rmpad = cfg["use_remove_padding"] and fa
                        assert s.model.use_remove_padding == rmpad and c.actor_rollout_ref.model.use_remove_padding == rmpad
                        if not fa:
                            assert s.model.override_config.attn_implementation == "sdpa"
                            assert c.actor_rollout_ref.model.override_config.attn_implementation == "sdpa"
            except Exception as e:
                errs.append(f"verl rejected the overrides: {type(e).__name__}: {e}")
        print(f"{'OK ' if not errs else 'BAD'} {p}" + "".join(f"\n    {e}" for e in errs))
        bad += bool(errs)
    return bad


def _train_grpo_overrides(env: dict[str, str]) -> list[str]:
    """The Hydra overrides train_grpo.sh builds, read from the script itself with env substituted."""
    script = (REPO / "code/rl_training_so101/scripts/train_grpo.sh").read_text()
    defaults = dict(re.findall(r"^(\w+)=\$\{\w+:-(.*?)\}\s*(?:#.*)?$", script, re.M))
    values = {**defaults, **env, "REPO_DIR": "/repo", "LOGGER": "['console']"}
    out = []
    for block in re.findall(r"^\w+=\(\n(.*?)\n\)", script, re.M | re.S):
        for line in block.splitlines():
            line = line.split("#")[0].strip()
            if not line:
                continue
            line = re.sub(r"\$(\w+)", lambda m: values.get(m.group(1), m.group(0)), line).replace('"', "")
            out.append(line)
    return out


# ---- Hugging Face upload -----------------------------------------------------------------------


def push(folder: Path, repo_id: str, meta_path: Path) -> str:
    """Upload a merged model folder plus run metadata to a private model repo."""
    from huggingface_hub import HfApi

    meta = json.loads(meta_path.read_text())
    api = HfApi()
    api.create_repo(repo_id, private=True, exist_ok=True, repo_type="model")
    commit = meta.get("git", {}).get("commit", "")[:12]
    msg = f"{meta['run_id']} from rua_local_llms@{commit}" + (" (dirty tree)" if meta.get("git", {}).get("dirty") else "")
    info = api.upload_folder(folder_path=str(folder), repo_id=repo_id, commit_message=msg)
    api.upload_file(path_or_fileobj=str(meta_path), path_in_repo="run_meta.json", repo_id=repo_id, commit_message=msg)
    return getattr(info, "commit_url", repo_id)


# ---- CLI ---------------------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show")
    s.add_argument("config")
    s.add_argument("--get", help="print one dotted key, e.g. grpo.steps")
    s = sub.add_parser("sft-args")
    s.add_argument("config")
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--project", default="rua_sweep")
    s.add_argument("--logger", default="['console','wandb']")
    s.add_argument("--gpus", type=int, default=1)
    s.add_argument("--no-flash-attn", action="store_true", help="box has no flash_attn: SDPA, remove-padding off")
    s = sub.add_parser("grpo-env")
    s.add_argument("config")
    s.add_argument("--model", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("grpo-args")
    s.add_argument("config")
    s.add_argument("--no-flash-attn", action="store_true", help="box has no flash_attn: SDPA, remove-padding off")
    s = sub.add_parser("validate")
    s.add_argument("configs", nargs="+")
    s.add_argument("--verl-config-dir", help="verl/trainer/config of the installed verl, to compose the overrides")
    s = sub.add_parser("meta")
    s.add_argument("config")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--set", nargs="*", default=[], help="dotted.key=value (JSON values allowed)")
    s = sub.add_parser("grpo-step-seconds")
    s.add_argument("log", type=Path)
    s = sub.add_parser("push")
    s.add_argument("folder", type=Path)
    s.add_argument("--repo", required=True)
    s.add_argument("--meta", type=Path, required=True)
    s = sub.add_parser("cost")
    s.add_argument("--calib", type=Path, help="run_meta.json of the calibration run")
    s.add_argument("--rate", type=float, default=2.69, help="$ per H100 hour")
    s.add_argument("--setup-min", type=float, default=25)
    s.add_argument("--sft-episodes", type=int, default=2900)
    a = p.parse_args()

    if a.cmd == "show":
        cfg = load(a.config)
        if a.get:
            v = cfg
            for k in a.get.split("."):
                v = v[k]
            print(v if not isinstance(v, dict | list) else json.dumps(v))
        else:
            print(json.dumps(cfg, indent=2))
    elif a.cmd == "sft-args":
        print("\n".join(sft_args(load(a.config), a.data, a.out, a.project, a.logger, a.gpus, flash_attn=not a.no_flash_attn)))
    elif a.cmd == "grpo-env":
        for k, v in grpo_env(load(a.config), a.model, a.data, a.out).items():
            print(f"export {k}={v!r}".replace("'", ""))
    elif a.cmd == "grpo-args":
        print("\n".join(grpo_args(load(a.config), flash_attn=not a.no_flash_attn)))
    elif a.cmd == "validate":
        sys.exit(validate(a.configs, a.verl_config_dir))
    elif a.cmd == "meta":
        write_meta(load(a.config), a.out, a.set)
    elif a.cmd == "grpo-step-seconds":
        v = grpo_step_seconds(a.log)
        print("" if v is None else f"{v:.2f}")
    elif a.cmd == "push":
        print(push(a.folder, a.repo, a.meta))
    elif a.cmd == "cost":
        calib = json.loads(a.calib.read_text()) if a.calib else None
        print(cost_table(calib, a.rate, a.setup_min, a.sft_episodes))


if __name__ == "__main__":
    main()
