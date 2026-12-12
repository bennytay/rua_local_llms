#!/usr/bin/env bash
# Sparse-checkout the SO-101 MJCF (Apache-2.0) from MuJoCo Menagerie into assets/.
#
# Pinned to one Menagerie commit so every training run and eval uses the same SO-101 model
# (robotstudio_so101, changelog 2026-09-27: wrist_roll range fix). MENAGERIE_REF=<sha|branch> overrides.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$REPO_DIR/assets/robotstudio_so101"
MENAGERIE_REF="${MENAGERIE_REF:-526cc497b73413ecd990200b926be9357c6e6b26}"

if [[ -f "$DEST/so101.xml" ]]; then
  echo "SO-101 model already present at $DEST ($(cat "$DEST/MENAGERIE_COMMIT" 2>/dev/null || echo 'commit unknown'))"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
git clone -q --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie "$TMP/menagerie"
git -C "$TMP/menagerie" sparse-checkout set robotstudio_so101
git -C "$TMP/menagerie" checkout -q "$MENAGERIE_REF"
mkdir -p "$REPO_DIR/assets"
rm -rf "$DEST"
cp -r "$TMP/menagerie/robotstudio_so101" "$DEST"
git -C "$TMP/menagerie" rev-parse HEAD > "$DEST/MENAGERIE_COMMIT"
echo "SO-101 model fetched to $DEST (menagerie $(cat "$DEST/MENAGERIE_COMMIT"))"
