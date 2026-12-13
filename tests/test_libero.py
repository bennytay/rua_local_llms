"""LIBERO wrapper smoke test; skipped unless LIBERO-PRO is installed (scripts/setup_libero.sh)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "code" / "rl_training_so101" / "src")]

pytest.importorskip("robosuite")
from rua.libero_env import LIBERO_ROOT  # noqa: E402

if not (LIBERO_ROOT / "libero").exists():
    pytest.skip("LIBERO-PRO not installed", allow_module_level=True)

from so101_rl.prompts import execute_tool  # noqa: E402

from rua.libero_env import LiberoEnv  # noqa: E402
from rua.libero_expert import libero_expert_actions  # noqa: E402
from rua.tasks import resolve  # noqa: E402


def test_registry():
    assert len(resolve("libero")) == 40
    assert not any(t.startswith("libero") for t in resolve("all"))


def test_expert_solves_spatial_0():
    env = LiberoEnv("libero_spatial_0", 1_000_000)
    text = env.describe()
    assert "black bowl 1 position" in text and "holding: nothing" in text
    assert "Franka" in env.initial_messages()[0]["content"]
    for name, args in libero_expert_actions(env):
        execute_tool(env, name, args)
    assert env.success()
    env.close()
