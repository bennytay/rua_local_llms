"""Where everything lives on disk."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = Path(os.environ.get("TENSQUARED_WORKSPACE", ROOT / "workspace"))
DEFAULT_TASKS = Path(__file__).resolve().parent / "default_tasks"


def task_dir(task: str) -> Path:
    """Directory holding a task's editable files (task.json, scene.json, teacher.py)."""
    d = WORKSPACE / "tasks" / task
    if not d.exists():
        src = DEFAULT_TASKS / task
        if not src.exists():
            raise FileNotFoundError(f"Unknown task '{task}'")
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, d, ignore=shutil.ignore_patterns("__pycache__"))
    return d


def data_dir(task: str) -> Path:
    d = WORKSPACE / "data" / task
    d.mkdir(parents=True, exist_ok=True)
    return d


def runs_dir(task: str) -> Path:
    d = WORKSPACE / "runs" / task
    d.mkdir(parents=True, exist_ok=True)
    return d


def jobs_dir() -> Path:
    d = WORKSPACE / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def live_dir() -> Path:
    d = WORKSPACE / "live"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sub(name: str) -> Path:
    d = WORKSPACE / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def skills_dir() -> Path:
    return _sub("skills")


def robot_dir() -> Path:
    """Real-robot settings and calibration."""
    return _sub("robot")


def sessions_dir() -> Path:
    """Claude agent conversations."""
    return _sub("agent")


def missions_dir() -> Path:
    return _sub("missions")


def list_tasks() -> list[str]:
    names = {p.name for p in DEFAULT_TASKS.iterdir() if p.is_dir() and (p / "task.json").exists()}
    tdir = WORKSPACE / "tasks"
    if tdir.exists():
        names |= {p.name for p in tdir.iterdir() if p.is_dir() and (p / "task.json").exists()}
    return sorted(names)
