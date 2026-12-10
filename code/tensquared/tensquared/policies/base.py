"""The policy interface. Every student model (ACT, π0.5, ...) plugs in through this.

To add a new policy type:
  1. Subclass PolicyBackend and Policy (see act.py or pi05.py).
  2. Register it in policies/__init__.py.
  3. Set "policy": "<name>" in the task's task.json (or pick it in the dashboard).

The rest of the platform (demo recording, evaluation, DAgger, the agent, the
dashboard) only talks to these classes, so nothing else needs to change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import numpy as np

# Observation passed to Policy.act():
#   {"images": {"front": HxWx3 uint8, "wrist": HxWx3 uint8},
#    "state": (7,) float32, "instruction": "pick up the red cube"}
Observation = dict[str, Any]
Emit = Callable[[dict[str, Any]], None]


class Policy(ABC):
    """A trained student, ready to drive the robot."""

    @abstractmethod
    def reset(self) -> None:
        """Called at the start of every episode (clear action buffers etc.)."""

    @abstractmethod
    def act(self, obs: Observation) -> np.ndarray:
        """Return one action: (6,) = 5 joint targets (rad) + gripper (0 closed .. 1 open)."""


class PolicyBackend(ABC):
    name: str = ""
    label: str = ""
    description: str = ""
    trains_locally: bool = True          # False => training happens elsewhere (e.g. a GPU box)
    needs_demos: bool = True             # False => doesn't learn from this task's recorded episodes

    def default_config(self) -> dict[str, Any]:
        return {}

    @abstractmethod
    def train(self, task: str, episodes: list[dict[str, Any]], out_dir: Path, config: dict[str, Any],
              init_from: Path | None, emit: Emit, should_stop: Callable[[], bool]) -> dict[str, Any]:
        """Train on the given episodes, write a checkpoint into out_dir, return summary metrics."""

    @abstractmethod
    def load(self, ckpt_dir: Path, task_spec: dict[str, Any]) -> Policy:
        """Load a checkpoint written by train() (or connect to a remote server)."""

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "label": self.label, "description": self.description,
                "trains_locally": self.trains_locally, "default_config": self.default_config()}
