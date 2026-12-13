#!/usr/bin/env bash
# One sweep run on a rented GPU box: setup, data, preflight, SFT, GRPO, merge, push to Hugging Face.
#
#   bash scripts/train_h100.sh configs/calib_qwen2.5-1.5b.yaml     # first: ~15 min, measures step times
#   bash scripts/train_h100.sh configs/qwen3.5-0.8b.yaml
#   STAGES=setup,data,preflight,sft,push bash scripts/train_h100.sh configs/X.yaml   # SFT only -> <user>/rua-<run_id>-sft
#   STAGES=setup,data,grpo,merge,push SFT_FROM=<user>/rua-X-sft bash scripts/train_h100.sh configs/X.yaml   # GRPO top-up later
#   STAGES=grpo,push bash scripts/train_h100.sh configs/X.yaml     # re-run some stages only
#   bash scripts/train_queue.sh configs/A.yaml configs/B.yaml      # several runs back to back, then stop the pod
#   DRY_RUN=1 bash scripts/train_h100.sh configs/X.yaml            # print what would run (works on a laptop)
#
# Environment:
#   HF_TOKEN          write token; needed to push and to download FunctionGemma (gated)
#   HF_REPO_PREFIX    where models go, default "<your HF user>/rua-" -> <user>/rua-<run_id> (private)
#   WANDB_API_KEY     optional; without it logs go to the console and log files only
#   ANTHROPIC_API_KEY optional; only if base.yaml asks for Claude teacher episodes
#   WORK              big disk for data, checkpoints, logs (default /workspace/rua, RunPod's volume)
#   LOCAL             local disk for the venv and HF cache when WORK is a network volume (default /opt/rua)
#   STAGES            comma list from: setup,data,preflight,sft,grpo,merge,push (default: all)
#   ALLOW_DIRTY=1     run with uncommitted changes (the run then can't be tied to one commit)
#   NGPUS             GPUs to use (default 1)
#   FLASH_ATTN_WHEEL  url of a flash-attn wheel matching the installed torch/CUDA/python. Default: a
#                     prebuilt wheel for torch 2.13 + cu130/cu132 + python 3.12 when that is the stack.
#                     "none" skips it. Without flash-attn the runs use PyTorch SDPA with
#                     remove-padding off (same results, slower)
#   SFT_FROM          start GRPO from this SFT model (Hugging Face repo id or local folder) when the
#                     box has no SFT checkpoint of its own
#   HOST_MAX_IMPORT_S warn when importing torch + verl takes longer than this many seconds (default 45);
#                     STRICT_HOST=1 stops the run there instead (swap the pod)
#   RUA_SET           config overrides for this run, e.g. "grpo.speed.fused_kernels=false,grpo.steps=10"
#   VLLM_VERSION, TRANSFORMERS_VERSION   pins installed with verl (defaults below)
#   KEEP_CKPT=1       keep the full SFT and GRPO checkpoints after a successful push (by default only
#                     the SFT model's huggingface/ folder is kept, so the four runs fit on 60 GB)
#   MUJOCO_GL         egl by default; the script falls back to "disable" (no validation videos)
#                     when EGL can't load
#
# Every run writes $WORK/runs/<run_id>/run_meta.json: git commit, resolved config, package
# versions, GPU, timings (seconds per SFT and GRPO step) and the Hugging Face commit. The same file
# is uploaded next to the model.
set -euo pipefail

CONFIG=${1:?usage: bash scripts/train_h100.sh configs/<run>.yaml}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RL="$REPO/code/rl_training_so101"
WORK=${WORK:-/workspace/rua}
STAGES=${STAGES:-setup,data,preflight,sft,grpo,merge,push}
NGPUS=${NGPUS:-1}
DRY_RUN=${DRY_RUN:-0}
# Code must not be imported from a network volume. On RunPod secure cloud /workspace is a FUSE
# network mount: `import torch, vllm, verl` from a venv there took over 70 s per process (12 Dec
# calibration), and SFT, vLLM, Ray and every sim worker each pay it, which turned GRPO startup
# into 14+ minutes. So when $WORK is on a network filesystem the venv and the HF cache default to
# the container's local disk ($LOCAL); data, checkpoints and logs stay under $WORK.
fs_type() { local d="$1"; while [[ ! -e "$d" && "$d" != / ]]; do d=$(dirname "$d"); done; df --output=fstype "$d" 2>/dev/null | tail -1; }
is_network_fs() { [[ "$(fs_type "$1")" =~ ^(fuse|nfs|ceph|cifs|smb|9p|lustre|glusterfs|mfs|beegfs) ]]; }
LOCAL=${LOCAL:-/opt/rua}
if is_network_fs "$WORK"; then FAST=$LOCAL; else FAST=$WORK; fi
VENV=${VENV:-$FAST/venv}
VERL_VERSION=${VERL_VERSION:-0.9.0}
# verl 0.9.0 only asks for vLLM >= 0.18, so an unpinned install takes the newest vLLM, which verl
# was never run with. 0.27.1 is the last vLLM before verl 0.9.0's release and needs torch 2.13
# (CUDA 13 wheels), the torch verl's install docs name; transformers 5.5.3 is verl's pin for vLLM.
VLLM_VERSION=${VLLM_VERSION:-0.27.1}
TRANSFORMERS_VERSION=${TRANSFORMERS_VERSION:-5.5.3}

has() { [[ ",$STAGES," == *",$1,"* ]]; }
run() { echo "+ $*"; [[ "$DRY_RUN" == 1 ]] || "$@"; }
now() { date +%s; }

PY=python3
# Every stage, and the scripts they call (train_grpo.sh runs a bare `python`), must use the venv.
use_venv() {
  [[ -x "$VENV/bin/python" ]] || return 0
  PY="$VENV/bin/python"
  export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH" PYTHON="$VENV/bin/python"
}
use_venv
SWEEP() { "$PY" "$REPO/scripts/sweep.py" "$@"; }

if [[ "$DRY_RUN" != 1 ]] && ! has setup; then
  [[ -x "$VENV/bin/python" ]] || { echo "no venv at $VENV; include the setup stage" >&2; exit 1; }
fi
if [[ "$DRY_RUN" == 1 && ! -x "$VENV/bin/python" ]]; then
  "$PY" -c "import yaml" 2>/dev/null || { echo "dry run needs python3 with pyyaml" >&2; exit 1; }
fi

RUN_ID=$(SWEEP show "$CONFIG" --get run_id)
OUT="$WORK/runs/$RUN_ID"
META="$OUT/run_meta.json"
SFT_DATA="$WORK/data/sft/mix"
RL_DATA="$WORK/data/rl/$(SWEEP show "$CONFIG" --get grpo.n_train)"
mkdir -p "$OUT" "$WORK/data" 2>/dev/null || true
export PYTHONPATH="$REPO:$RL/src:${PYTHONPATH:-}"   # rua (eval thread's package) + so101_rl
export MUJOCO_GL=${MUJOCO_GL:-egl}
export HF_HOME=${HF_HOME:-$FAST/hf}
if [[ -z "${WANDB_API_KEY:-}" ]]; then LOGGER="['console']"; else LOGGER="['console','wandb']"; fi
export LOGGER

echo "== $RUN_ID  ($(SWEEP show "$CONFIG" --get model))  stages: $STAGES  work: $WORK"
if [[ "$FAST" != "$WORK" ]]; then echo "   $WORK is a network filesystem ($(fs_type "$WORK")): venv and HF cache go to $FAST (local disk)"; fi
if is_network_fs "$VENV"; then echo "WARNING: venv $VENV is on a network filesystem; every process start will be slow (minutes of GRPO startup)" >&2; fi

# ---- tie the run to a commit -------------------------------------------------------------------
if [[ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" && "${ALLOW_DIRTY:-0}" != 1 ]]; then
  echo "Uncommitted changes in $REPO. Commit them (so the run is reproducible) or set ALLOW_DIRTY=1." >&2
  [[ "$DRY_RUN" == 1 ]] || exit 1
fi

# ---- setup -------------------------------------------------------------------------------------
if has setup; then
  t0=$(now)
  if [[ "$DRY_RUN" != 1 ]]; then
    command -v nvidia-smi >/dev/null || { echo "no NVIDIA GPU visible" >&2; exit 1; }
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    # vLLM >= 0.18 wheels need a recent driver; pick a box whose driver supports CUDA >= 12.9
    # (RunPod: filter "CUDA version" 12.9 or 13.x).
    # torch 2.13 / vLLM 0.27 wheels are built for CUDA 13: the driver must support CUDA >= 13.0
    # (RunPod: filter "CUDA version" 13.0).
    CUDA_DRV=$(nvidia-smi | grep -o "CUDA Version: [0-9.]*" | grep -o "[0-9][0-9.]*" || echo 0)
    echo "driver supports CUDA $CUDA_DRV"
    if [[ "${CUDA_DRV%%.*}" -lt 13 && "${ALLOW_OLD_DRIVER:-0}" != 1 ]]; then
      echo "This driver supports CUDA $CUDA_DRV; the pinned torch needs >= 13.0. Rent a box with a newer driver (or ALLOW_OLD_DRIVER=1)." >&2
      exit 1
    fi
    # MuJoCo loads the EGL backend on import when MUJOCO_GL=egl, so libEGL must be present.
    if ! ldconfig -p 2>/dev/null | grep -q "libEGL.so.1"; then
      if [[ $(id -u) == 0 ]] && command -v apt-get >/dev/null; then
        apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 >/dev/null || true
      else
        echo "libEGL not found and can't apt-get it; validation videos will be off" >&2
      fi
    fi
    FREE_GB=$(df -BG --output=avail "$(dirname "$WORK")" 2>/dev/null | tail -1 | tr -dc 0-9 || echo 0)
    [[ "${FREE_GB:-0}" -ge 60 ]] || echo "WARNING: ${FREE_GB} GB free under $WORK; one run peaks near 45 GB (1.5B) before its checkpoints are cleaned up, more with KEEP_CKPT=1" >&2
  fi
  command -v uv >/dev/null || run bash -c "curl -LsSf https://astral.sh/uv/install.sh | sh"
  export PATH="$HOME/.local/bin:$PATH"
  [[ -x "$VENV/bin/python" ]] || run uv venv --python 3.12 "$VENV"
  export UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1   # .pyc written once at install, not by every first import
  # datasets is pinned because so101-rl needs pyarrow<21, and without a floor uv backtracks to
  # datasets 1.1.1, which can't load parquet offline (verl's RL dataset then fails at GRPO start).
  # verl 0.9 is the first release whose vLLM (>= 0.18) serves Qwen3.5; one stack for every model.
  # flash-linear-attention: Triton kernels for Qwen3.5's Gated DeltaNet layers (else a slow torch loop).
  run env VIRTUAL_ENV="$VENV" uv pip install "verl[vllm]==$VERL_VERSION" "vllm==$VLLM_VERSION" \
    "transformers==$TRANSFORMERS_VERSION" flash-linear-attention "huggingface_hub>=0.30" hydra-core pyyaml wandb \
    "datasets>=4.0,<5" \
    -e "$RL[video,dev]"
  # flash-attn has no PyPI wheels. Use FLASH_ATTN_WHEEL if given, else the community prebuilt wheel
  # for the pinned stack (torch 2.13, CUDA 13.0/13.2 build, python 3.12). A wheel that doesn't
  # install or load is not fatal: the run falls back to SDPA with remove-padding off.
  if [[ -z "${FLASH_ATTN_WHEEL:-}" && "$DRY_RUN" != 1 ]]; then
    TAG=$("$VENV/bin/python" -c "import sys, torch; v = torch.__version__.split('+'); print('.'.join(v[0].split('.')[:2]), v[1] if len(v) > 1 else '', f'cp{sys.version_info.major}{sys.version_info.minor}')" 2>/dev/null || true)
    case "$TAG" in
      "2.13 cu130 cp312" | "2.13 cu132 cp312")
        FLASH_ATTN_WHEEL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.47/flash_attn-2.8.3+$(cut -d' ' -f2 <<<"$TAG")torch2.13-cp312-cp312-linux_x86_64.whl" ;;
      *) echo "no known flash-attn wheel for torch/CUDA/python '$TAG' (set FLASH_ATTN_WHEEL=url)" >&2 ;;
    esac
  fi
  if [[ -n "${FLASH_ATTN_WHEEL:-}" && "$FLASH_ATTN_WHEEL" != none ]]; then
    run env VIRTUAL_ENV="$VENV" uv pip install "flash-attn @ $FLASH_ATTN_WHEEL" \
      || echo "flash-attn wheel did not install: continuing without it" >&2
  fi
  run bash "$RL/scripts/fetch_assets.sh"
  use_venv
  [[ "$DRY_RUN" == 1 ]] || SWEEP meta "$CONFIG" --out "$META" --set "timing.setup_s=$(( $(now) - t0 ))"
fi

FLASH_OK=1
if [[ "$DRY_RUN" != 1 ]]; then
  # Import the compiled kernels too: a wheel built for another torch or CUDA fails here, not on `import flash_attn`.
  "$PY" -c "from flash_attn import flash_attn_func, flash_attn_varlen_func; from flash_attn.bert_padding import unpad_input" 2>/dev/null || FLASH_OK=0
  SWEEP meta "$CONFIG" --out "$META" --set "flash_attn_available=$FLASH_OK"
fi
# How slow is this host? Every training process (SFT, Ray actors, vLLM, 32 sim workers) starts with
# these imports, so a loaded or slow-disk host turns into minutes of billed start-up per stage
# (A100 calibration, 12 Dec: load average ~100, 16 min before the first GRPO rollout). Measured
# here, in the first minutes, so the pod can be swapped before the expensive stages.
if [[ "$DRY_RUN" != 1 ]]; then
  t_imp=$(date +%s.%N)
  "$PY" -c "import torch, transformers, verl" 2>/dev/null || true
  IMPORT_S=$(awk -v a="$t_imp" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')
  LOAD_1M=$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo null)
  SWEEP meta "$CONFIG" --out "$META" --set "host.import_s=$IMPORT_S" "host.load_1m=$LOAD_1M"
  echo "host check: importing torch + verl took ${IMPORT_S}s, load average $LOAD_1M"
  if awk -v v="$IMPORT_S" -v max="${HOST_MAX_IMPORT_S:-45}" 'BEGIN { exit !(v > max) }'; then
    echo "WARNING: slow host (imports took ${IMPORT_S}s > ${HOST_MAX_IMPORT_S:-45}s): every stage will start slowly; a new pod is likely cheaper" >&2
    [[ "${STRICT_HOST:-0}" != 1 ]] || { echo "STRICT_HOST=1: stopping here" >&2; exit 3; }
  fi
fi
FLASH_ARGS=()
if [[ "$FLASH_OK" == 0 ]]; then
  echo "flash-attn not installed: SDPA attention, remove-padding off (slower, same results; recorded in run_meta.json)"
  FLASH_ARGS=(--no-flash-attn)
fi

# MuJoCo with MUJOCO_GL=egl fails on import if EGL can't load; without rendering only the
# validation videos are lost.
if [[ "$DRY_RUN" != 1 && "$MUJOCO_GL" == egl ]] && ! "$PY" -c "import mujoco" 2>/dev/null; then
  echo "MuJoCo can't load EGL here: MUJOCO_GL=disable (no validation videos)" >&2
  export MUJOCO_GL=disable
fi

# ---- data --------------------------------------------------------------------------------------
if has data; then
  t0=$(now)
  if [[ ! -f "$SFT_DATA/train.parquet" ]]; then
    N_SCRIPTED=$(SWEEP show "$CONFIG" --get teacher_data.scripted_episodes)
    REC=$(SWEEP show "$CONFIG" --get teacher_data.recovery_frac)
    N_CLAUDE=$(SWEEP show "$CONFIG" --get teacher_data.claude_episodes)
    [[ -f "$WORK/data/sft/scripted/train.parquet" ]] || run "$PY" "$REPO/scripts/make_teacher_data.py" --teacher scripted --n "$N_SCRIPTED" --recovery-frac "$REC" --out "$WORK/data/sft/scripted"
    PARTS=("$WORK/data/sft/scripted")
    N_LIBERO=$(SWEEP show "$CONFIG" --get teacher_data.libero_episodes 2>/dev/null || echo 0)
    if [[ "${N_LIBERO:-0}" =~ ^[1-9] ]]; then
      # LIBERO pins robosuite 1.4 / numpy<2 / python 3.11, so it gets its own venv next to the main one.
      LVENV="$FAST/venv-libero"
      [[ -x "$LVENV/bin/python" ]] || run uv venv -q --python 3.11 "$LVENV"
      run env VIRTUAL_ENV="$LVENV" PATH="$LVENV/bin:$PATH" LIBERO_SKIP_PRO=1 bash "$REPO/scripts/setup_libero.sh"
      [[ -f "$WORK/data/sft/libero/train.parquet" ]] || run env MUJOCO_GL=glx "$LVENV/bin/python" "$REPO/scripts/make_libero_data.py" \
        --tasks "$(SWEEP show "$CONFIG" --get teacher_data.libero_tasks)" --n "$N_LIBERO" --out "$WORK/data/sft/libero"
      PARTS+=("$WORK/data/sft/libero")
    fi
    if [[ "$N_CLAUDE" -gt 0 ]]; then
      run "$PY" "$REPO/scripts/make_teacher_data.py" --teacher claude --n "$N_CLAUDE" --seed0 100000 \
        --model "$(SWEEP show "$CONFIG" --get teacher_data.claude_model)" --out "$WORK/data/sft/claude"
      PARTS+=("$WORK/data/sft/claude")
    fi
    run "$PY" "$REPO/scripts/make_teacher_data.py" --merge "${PARTS[@]}" --out "$SFT_DATA"
  fi
  if has grpo && [[ ! -f "$RL_DATA/train.parquet" ]]; then
    run "$PY" "$RL/scripts/make_dataset.py" --out "$RL_DATA" \
      --tasks "$(SWEEP show "$CONFIG" --get tasks | tr -d '[]" ' )" \
      --n-train "$(SWEEP show "$CONFIG" --get grpo.n_train)" --n-val "$(SWEEP show "$CONFIG" --get grpo.n_val)"
  fi
  [[ "$DRY_RUN" == 1 ]] || SWEEP meta "$CONFIG" --out "$META" --set "timing.data_s=$(( $(now) - t0 ))" \
    "data.sft=\"$SFT_DATA\"" "data.rl=\"$RL_DATA\""
fi

# ---- preflight: template + parser + verl SFT dataset on CPU --------------------------------------
if has preflight; then
  run "$PY" "$REPO/scripts/preflight.py" "$CONFIG" --data "$SFT_DATA" 2>&1 | tee "$OUT/preflight.log"
fi

# ---- push helper: one model folder -> one private Hugging Face repo ------------------------------
# push_model <folder> <repo suffix ("" or "-sft")> <run_meta key prefix>; prints nothing and returns 1
# when there is no token.
push_model() {
  local folder=$1 suffix=$2 key=$3 prefix repo url
  if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "HF_TOKEN not set: skipping the push. The model is at $folder" >&2
    return 1
  fi
  if [[ "$DRY_RUN" == 1 ]]; then
    echo "+ push $folder -> <prefix>${RUN_ID}${suffix} (private) with run_meta.json"
    return 0
  fi
  prefix=${HF_REPO_PREFIX:-$("$PY" -c "from huggingface_hub import whoami; print(whoami()['name'])" 2>/dev/null)/rua-}
  repo="${prefix}${RUN_ID}${suffix}"
  SWEEP meta "$CONFIG" --out "$META" --set "${key}hf_repo=\"$repo\""
  url=$(SWEEP push "$folder" --repo "$repo" --meta "$META") || { echo "push to $repo failed (does HF_TOKEN have write access?). The model is at $folder" >&2; return 1; }
  SWEEP meta "$CONFIG" --out "$META" --set "${key}hf_commit_url=\"$url\""
  echo "pushed: $url"
}

# ---- SFT ---------------------------------------------------------------------------------------
SFT_DIR="$OUT/sft"
if has sft; then
  t0=$(now)
  mapfile -t SFT_ARGS < <(SWEEP sft-args "$CONFIG" --data "$SFT_DATA" --out "$SFT_DIR" --logger "$LOGGER" --gpus "$NGPUS" "${FLASH_ARGS[@]}")
  run "$VENV/bin/torchrun" --standalone --nnodes=1 --nproc_per_node="$NGPUS" -m verl.trainer.sft_trainer \
    "${SFT_ARGS[@]}" 2>&1 | tee "$OUT/sft.log"
  if [[ "$DRY_RUN" != 1 ]]; then
    SFT_STEPS=$(cat "$SFT_DIR/latest_checkpointed_iteration.txt" 2>/dev/null || ls -d "$SFT_DIR"/global_step_* | sed 's/.*_//' | sort -n | tail -1)
    DT=$(( $(now) - t0 ))
    SWEEP meta "$CONFIG" --out "$META" --set "timing.sft_s=$DT" "timing.sft_steps=$SFT_STEPS" \
      "timing.sft_step_s=$("$PY" -c "print(round($DT/$SFT_STEPS, 2))")"
  fi
fi
SFT_HF=$(ls -d "$SFT_DIR"/global_step_*/huggingface 2>/dev/null | sort -V | tail -1 || true)
# The SFT model is pushed on its own (<run_id>-sft) as soon as it exists: it is evaluated before
# deciding whether the model needs GRPO at all, and a later box can start GRPO from it (SFT_FROM).
if has sft && has push && [[ -n "$SFT_HF" || "$DRY_RUN" == 1 ]]; then
  [[ "$DRY_RUN" == 1 ]] || cp "$OUT"/sft.log "$OUT"/preflight.log "$SFT_HF/" 2>/dev/null || true
  if push_model "${SFT_HF:-$SFT_DIR/global_step_N/huggingface}" "-sft" "sft_" && [[ "$DRY_RUN" != 1 && "${KEEP_CKPT:-0}" != 1 ]]; then
    find "$SFT_DIR" -mindepth 2 -maxdepth 2 ! -name huggingface -exec rm -rf {} + 2>/dev/null || true
  fi
fi
if [[ -z "$SFT_HF" && -n "${SFT_FROM:-}" ]] && has grpo; then
  if [[ -d "$SFT_FROM" ]]; then
    SFT_HF=$SFT_FROM
  elif [[ "$DRY_RUN" == 1 ]]; then
    echo "+ download $SFT_FROM -> $OUT/sft_from_hub"
    SFT_HF="$OUT/sft_from_hub"
  else
    SFT_HF=$("$PY" -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], local_dir=sys.argv[2]))" "$SFT_FROM" "$OUT/sft_from_hub")
    SWEEP meta "$CONFIG" --out "$META" --set "sft_from=\"$SFT_FROM\""
  fi
fi
[[ -n "$SFT_HF" || "$DRY_RUN" == 1 ]] || ! has grpo || { echo "no SFT model under $SFT_DIR (run the sft stage or set SFT_FROM)" >&2; exit 1; }
SFT_HF=${SFT_HF:-$SFT_DIR/global_step_N/huggingface}

# ---- GRPO --------------------------------------------------------------------------------------
GRPO_DIR="$OUT/grpo"
if has grpo; then
  t0=$(now)
  eval "$(SWEEP grpo-env "$CONFIG" --model "$SFT_HF" --data "$RL_DATA" --out "$GRPO_DIR")"
  export NGPUS LOGGER PROJECT_NAME=rua_sweep
  mapfile -t GRPO_ARGS < <(SWEEP grpo-args "$CONFIG" "${FLASH_ARGS[@]}")
  # verl 0.9's trainer unpads every batch with flash_attn.bert_padding, even with remove-padding off.
  [[ "$FLASH_OK" == 1 ]] || run "$PY" "$REPO/scripts/patch_verl.py"
  GRPO_RC=0
  run bash "$RL/scripts/train_grpo.sh" "${GRPO_ARGS[@]}" 2>&1 | tee "$OUT/grpo.log" || GRPO_RC=$?
  if [[ "$GRPO_RC" != 0 ]]; then
    # Ray can fail while shutting down after the last step. The model is then complete: carry on
    # to timings, merge and push instead of losing the run. Anything else stops here.
    SWEEP grpo-finished "$OUT/grpo.log" "$GRPO_DIR" || { echo "GRPO failed (exit $GRPO_RC), see $OUT/grpo.log" >&2; exit "$GRPO_RC"; }
    echo "WARNING: GRPO exited $GRPO_RC after its last step was saved; continuing" >&2
  fi
  if [[ "$DRY_RUN" != 1 ]]; then
    STEP_S=$(SWEEP grpo-step-seconds "$OUT/grpo.log")
    SWEEP meta "$CONFIG" --out "$META" --set "timing.grpo_s=$(( $(now) - t0 ))" "timing.grpo_step_s=${STEP_S:-null}" \
      "timing.grpo_phases_s=$(SWEEP grpo-step-seconds "$OUT/grpo.log" --phases)" \
      "timing.grpo_overhead_s=$(SWEEP grpo-step-seconds "$OUT/grpo.log" --overhead "$(( $(now) - t0 ))")"
  fi
fi

# ---- merge the last GRPO actor into a Hugging Face model -----------------------------------------
FINAL="$OUT/final_hf"
if has merge && { has grpo || [[ -d "$GRPO_DIR" ]]; }; then
  LAST=$(cat "$GRPO_DIR/latest_checkpointed_iteration.txt" 2>/dev/null || echo N)
  run "$VENV/bin/python" -m verl.model_merger merge --backend fsdp \
    --local_dir "$GRPO_DIR/global_step_$LAST/actor" --target_dir "$FINAL"
  [[ "$DRY_RUN" == 1 ]] || SWEEP meta "$CONFIG" --out "$META" --set "grpo_final_step=$LAST"
  cp "$OUT"/*.log "$FINAL/" 2>/dev/null || true
fi

# ---- push the GRPO model to a private Hugging Face repo -------------------------------------------
if has push && { [[ -d "$FINAL" ]] || { [[ "$DRY_RUN" == 1 ]] && has merge && has grpo; }; }; then
  # The merged model is on Hugging Face now. Drop the optimizer-state checkpoints (~40 GB for
  # 1.5B) but keep the SFT model.
  if push_model "$FINAL" "" "" && [[ "$DRY_RUN" != 1 && "${KEEP_CKPT:-0}" != 1 ]]; then
    rm -rf "$GRPO_DIR"
    echo "removed GRPO training checkpoints (KEEP_CKPT=1 keeps them); SFT model kept at $SFT_HF"
  fi
fi

if [[ "$DRY_RUN" != 1 && -f "$META" ]]; then
  echo "== run_meta: $META"
  "$PY" -c "import json;m=json.load(open('$META'));print(json.dumps({k:m.get(k) for k in ('run_id','git','timing','flash_attn_available','sft_hf_repo','hf_repo')},indent=1))"
  if [[ "$RUN_ID" == calib_* ]]; then SWEEP cost --calib "$META" || true; fi
fi
