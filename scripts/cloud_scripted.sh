#!/usr/bin/env bash
# Scripted LIBERO expert on all 40 LIBERO / LIBERO-PRO Position tasks x 50 official start states, on a
# rented CPU pod (no GPU, no model). Two variants:
#   scripted_single_*  RUA_EXPERT_VERIFY=0: the expert's first candidate plan, executed once
#   scripted_oracle_*  default: the expert tries up to 28 candidate grasps in the sim and rewinds
# Uploads to a private Hugging Face dataset after each variant, then deletes the pod.
#   HF_TOKEN=<write token> MAX_MINUTES=240 PROCS=14 nohup bash scripts/cloud_scripted.sh > /workspace/scripted.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
ROOT=$PWD
DATASET=${DATASET:-bennytay07/rua-evals-sft-libero}
export PATH="$HOME/.local/bin:$PATH" HF_TOKEN UV_CACHE_DIR=/root/.cache/uv HF_HOME=/root/.cache/huggingface
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=2 MALLOC_ARENA_MAX=1 MUJOCO_GL=glx
PY=$ROOT/.venv-libero/bin/python
pod() { [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null && { runpodctl pod "$1" "$RUNPOD_POD_ID" || runpodctl "${1/delete/remove}" pod "$RUNPOD_POD_ID"; }; }
upload() {
  for v in single oracle; do for r in libero_50 libero_pro_pos_50; do
    mkdir -p results/scripted_${v}_$r; cat results/_shards_scripted_$v/*/scripted_${v}_$r/scripted.jsonl > results/scripted_${v}_$r/scripted.jsonl 2>/dev/null
  done; done
  mkdir -p /workspace/keep && cp -r results/scripted_* /workspace/keep/ 2>/dev/null
  $PY - "$DATASET" <<'PY'
import glob, os, sys
from huggingface_hub import HfApi
api = HfApi(); repo = sys.argv[1]
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
for d in glob.glob("results/scripted_*"):
    if os.path.getsize(d + "/scripted.jsonl"):
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=d, path_in_repo=d)
print("uploaded to", repo)
PY
}
( sleep $(( ${MAX_MINUTES:-240} * 60 )); echo "MAX_MINUTES reached"; upload; pod stop ) &
WD=$!
[ "${SETUP_ONLY:-0}" = 1 ] && trap 'pkill -P $WD; kill $WD' EXIT

ldconfig -p | grep -q "libEGL.so.1" || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 git >/dev/null; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x .venv-libero/bin/python ] || uv venv -q -p 3.11 .venv-libero
VIRTUAL_ENV=$ROOT/.venv-libero PATH="$ROOT/.venv-libero/bin:$PATH" bash scripts/setup_libero.sh | tail -5
$PY scripts/eval_all.py --models scripted --tasks libero_spatial_0,libero_pro_pos_object_0 --seeds 2 --run-id sanity_cloud | tail -4
if [ "$(grep -c '"success": true' results/sanity_cloud/scripted.jsonl)" != 4 ]; then
  echo "!! scripted sanity failed"; [ "${SETUP_ONLY:-0}" = 1 ] && exit 1; upload; pod stop; exit 1
fi
[ "${SETUP_ONLY:-0}" = 1 ] && { echo SETUP_OK; exit 0; }

one() {  # variant run task
  local out=results/_shards_scripted_$1/$3 f=results/_shards_scripted_$1/$3/$2/scripted.jsonl
  [ "$(cat $f 2>/dev/null | wc -l)" -ge 50 ] && return 0
  [ "$1" = single ] && export RUA_EXPERT_VERIFY=0
  $PY scripts/eval_all.py --models scripted --tasks $3 --seeds 50 --concurrency ${CONC:-2} --run-id $2 --out $out > /dev/null 2>&1
  echo "[$(date +%H:%M:%S)] $1 $3 rc=$? ok=$(grep -c '"success": true' $f)/$(wc -l < $f)"
}
export -f one; export PY
tasks() { for s in pro_pos_spatial pro_pos_object spatial object; do for i in $(seq 0 9); do
  case $s in pro*) r=libero_pro_pos_50;; *) r=libero_50;; esac; echo "$1 scripted_$1_$r libero_${s}_$i"; done; done; }
for v in single oracle; do
  tasks $v | xargs -P ${PROCS:-14} -L 1 bash -c 'one "$0" "$1" "$2"'
  upload
done
n=$(cat results/scripted_*/scripted.jsonl | wc -l)
[ "$n" = 4000 ] && { echo "SCRIPTED_DONE: deleting pod"; pod delete; exit 0; }
echo "SCRIPTED_INCOMPLETE ($n/4000): stopping pod (results kept in /workspace/keep)"; pod stop
