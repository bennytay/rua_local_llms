#!/usr/bin/env bash
# Run the LIBERO + LIBERO-PRO Position eval for some models on a rented pod, unattended:
# build the two venvs, run scripts/run_libero_sharded.sh, upload results to a private Hugging Face
# dataset after every model, then delete the pod (or stop it if anything is missing).
#
#   HF_TOKEN=<write token> MAX_MINUTES=240 PROCS=10 nohup bash scripts/cloud_libero.sh \
#       bennytay07/rua-lfm2.5-1.2b-sft bennytay07/rua-qwen3.5-0.8b-sft ... > /workspace/cloud_libero.log 2>&1 &
#
# Time per turn from a pod is not comparable with the laptop's; success rates are.
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD
DATASET=${DATASET:-bennytay07/rua-evals-sft-libero}
export PATH="$HOME/.local/bin:$PATH" HF_TOKEN
# RunPod points the uv and Hugging Face caches at the small /workspace volume; a vLLM install fills it.
export UV_CACHE_DIR=/root/.cache/uv HF_HOME=/root/.cache/huggingface
# The container sees every host core; without this each sim process starts hundreds of BLAS threads.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=2
rm -rf /workspace/.cache
mkdir -p results/sft_libero_50 results/sft_libero_pro_pos_50 logs
pod() { [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null && { runpodctl pod "$1" "$RUNPOD_POD_ID" || runpodctl "${1/delete/remove}" pod "$RUNPOD_POD_ID"; }; }
upload() {
  mkdir -p /workspace/keep && cp -r results/sft_libero_50 results/sft_libero_pro_pos_50 logs /workspace/keep/ 2>/dev/null
  .venv/bin/python - "$DATASET" <<'PY'
import sys
from huggingface_hub import HfApi
api = HfApi(); repo = sys.argv[1]
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
import os
for d in ("results/sft_libero_50", "results/sft_libero_pro_pos_50", "logs"):
    if os.path.isdir(d) and os.listdir(d):
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=d)
print("uploaded to", repo)
PY
}
# Spend guard: whatever happens, save what exists and stop the pod after MAX_MINUTES.
( sleep $(( ${MAX_MINUTES:-240} * 60 )); echo "MAX_MINUTES reached"; upload; pod stop ) &
WD=$!
# SETUP_ONLY=1: build the venvs and run the sanity check, then exit without touching the pod.
[ "${SETUP_ONLY:-0}" = 1 ] && trap 'pkill -P $WD; kill $WD' EXIT

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p
ldconfig -p | grep -q "libEGL.so.1" || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 >/dev/null; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x .venv/bin/vllm ] || { uv venv -q -p 3.12 .venv && VIRTUAL_ENV=$ROOT/.venv uv pip install -q "vllm==0.35.0" safetensors huggingface_hub; }
[ -x .venv-libero/bin/python ] || uv venv -q -p 3.11 .venv-libero
VIRTUAL_ENV=$ROOT/.venv-libero PATH="$ROOT/.venv-libero/bin:$PATH" bash scripts/setup_libero.sh
# Refuse to start unless the scripted expert solves a standard and a PRO task here.
MUJOCO_GL=glx .venv-libero/bin/python scripts/eval_all.py --models scripted --tasks libero_spatial_0,libero_pro_pos_object_0 \
  --seeds 2 --run-id sanity_cloud | tail -4
if [ "$(grep -c '"success": true' results/sanity_cloud/scripted.jsonl)" != 4 ]; then
  echo "!! scripted sanity failed"; [ "${SETUP_ONLY:-0}" = 1 ] && exit 1
  upload; pod stop; exit 1
fi
[ "${SETUP_ONLY:-0}" = 1 ] && { echo SETUP_OK; exit 0; }

MODELS=()
for m in "$@"; do
  if [[ "$m" == *qwen3.5* ]]; then  # see fix_qwen35_keys.py
    .venv/bin/python scripts/fix_qwen35_keys.py "$m" "$ROOT/outputs/fixed/$(basename "$m")" && m="$ROOT/outputs/fixed/$(basename "$m")"
  fi
  MODELS+=("$m")
done
for m in "${MODELS[@]}"; do
  CAP=0 MIN_FREE_MB=0 PROCS=${PROCS:-8} CONC=${CONC:-4} bash scripts/run_libero_sharded.sh "$m"
  upload
done
ok=1
for m in "${MODELS[@]}"; do for r in sft_libero_50 sft_libero_pro_pos_50; do
  [ "$(wc -l < results/$r/$(basename "$m").jsonl)" = 1000 ] || { ok=0; echo "!! incomplete: $r $(basename "$m")"; }
done; done
upload && [ $ok = 1 ] && { echo "CLOUD_DONE: deleting pod"; pod delete; exit 0; }
echo "CLOUD_INCOMPLETE: stopping pod (results kept in /workspace/keep)"; pod stop
