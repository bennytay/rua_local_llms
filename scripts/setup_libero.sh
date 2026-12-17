#!/usr/bin/env bash
# Install LIBERO-PRO (a superset of LIBERO: same suites, plus the perturbed ones) for rua.libero_env.
# State-only: no GL, no GPU and no torch needed. LIBERO pins old deps, so use its own venv:
#
#   uv venv -p 3.11 .venv-libero && . .venv-libero/bin/activate && bash scripts/setup_libero.sh
#
# LIBERO-Spatial and LIBERO-Object (BDDL + official init states) ship in the git repo. The
# LIBERO-PRO perturbation files (Position = libero_*_swap) are on Hugging Face only, so this
# also downloads those when huggingface.co is reachable (it is not from Claude cloud sessions).
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=${LIBERO_ROOT:-external/LIBERO-PRO}
COMMIT=eafdb809426b13153aa1e4c42d6601844217dfec  # LIBERO-PRO main, 2025-11

if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git "$DEST"
fi
git -C "$DEST" checkout -q "$COMMIT"

PIP="pip"; command -v uv >/dev/null && PIP="uv pip"
$PIP install -r requirements-libero.txt

# LIBERO-PRO Position files (libero_spatial_swap, libero_object_swap) from its HF dataset.
B="$DEST/libero/libero"
# LIBERO_SKIP_PRO=1 skips them (only evaluation uses them; SFT data generation does not)
if [ "${LIBERO_SKIP_PRO:-0}" != 1 ] && { [ ! -d "$B/bddl_files/libero_spatial_swap" ] || [ ! -d "$B/init_files/libero_object_swap" ]; }; then
  TMP=$(mktemp -d)
  if python - "$TMP" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("zhouxueyang/LIBERO-Pro", repo_type="dataset", local_dir=sys.argv[1],
                  allow_patterns=["*libero_spatial_swap*", "*libero_object_swap*"])
PY
  then
    for kind in bddl_files init_files; do
      for suite in libero_spatial_swap libero_object_swap; do
        src=$(find "$TMP" -type d -path "*$kind/$suite" -not -path "*/.cache/*" | head -1)
        if [ -n "$src" ]; then mkdir -p "$B/$kind/$suite" && cp -r "$src"/. "$B/$kind/$suite/"; fi
      done
    done
    echo "LIBERO-PRO Position files installed."
  else
    echo "WARNING: could not download LIBERO-PRO Position files from huggingface.co; libero_pro_pos_* tasks will be unavailable." >&2
  fi
  rm -rf "$TMP"
fi
ls "$B/bddl_files" | grep -E "^libero_(spatial|object)(_swap)?$" || true
