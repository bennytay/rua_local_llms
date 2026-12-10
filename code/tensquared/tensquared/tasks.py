"""Load, save and create tasks. A task is a folder with task.json, scene.json and teacher.py."""
from __future__ import annotations

import importlib.util
import itertools
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from . import paths
from .sim import goals as goals_mod
from .sim import scene as scene_mod
from .sim.env import fill

TEMPLATES = {
    "pick_cube": "Pick up an object",
    "place_in_bin": "Put an object in a bin",
    "stack_cubes": "Stack one object on another",
    "push_to_target": "Push an object onto a target",
    "sort_cubes": "Put a named object in a bin (language-conditioned)",
    "place_on_target": "Place an object on a target pad (matches the RL LLM controller's task)",
}


def load_task(task: str) -> dict[str, Any]:
    return json.loads((paths.task_dir(task) / "task.json").read_text())


def load_scene(task: str) -> dict[str, Any]:
    return json.loads((paths.task_dir(task) / "scene.json").read_text())


def _variants(spec: dict) -> list[dict[str, str]]:
    vs = spec.get("variables") or {}
    keys = list(vs)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(vs[k] for k in keys))] or [{}]


def check(spec: dict[str, Any], scene: dict[str, Any]) -> list[str]:
    """Problems with a task + scene pair (empty list if fine)."""
    errs = scene_mod.validate(scene)
    if errs:
        return errs
    if not isinstance(spec.get("instruction"), str) or not spec["instruction"].strip():
        errs.append("task.instruction must be a non-empty string")
    vs = spec.get("variables", {})
    if not isinstance(vs, dict) or any(not isinstance(v, list) or not v for v in vs.values()):
        errs.append("task.variables must map names to non-empty lists")
        return errs
    for v in _variants(spec):
        for e in goals_mod.validate(fill(spec.get("goal"), v), scene):
            msg = f"{e} (with {v})" if v else e
            if msg not in errs:
                errs.append(msg)
    for k in ("episode_steps", "control_hz", "image_size"):
        if k in spec and (not isinstance(spec[k], int) or spec[k] <= 0):
            errs.append(f"task.{k} must be a positive integer")
    return errs


def save_task(task: str, spec: dict[str, Any]) -> list[str]:
    errs = check(spec, load_scene(task))
    if errs:
        return errs
    d = paths.task_dir(task)
    _backup(d / "task.json")
    (d / "task.json").write_text(json.dumps(spec, indent=2))
    return []


def save_scene(task: str, scene: dict[str, Any]) -> list[str]:
    """Validate and save. Returns a list of errors (nothing is saved if non-empty)."""
    errs = check(load_task(task), scene)
    if errs:
        return errs
    d = paths.task_dir(task)
    _backup(d / "scene.json")
    (d / "scene.json").write_text(json.dumps(scene, indent=2))
    return []


def teacher_source(task: str) -> str:
    return (paths.task_dir(task) / "teacher.py").read_text()


def save_teacher(task: str, source: str) -> list[str]:
    try:
        compile(source, "teacher.py", "exec")
    except SyntaxError as e:
        return [f"SyntaxError line {e.lineno}: {e.msg}"]
    if "class Teacher" not in source:
        return ["teacher.py must define `class Teacher` with reset() and act(s)"]
    d = paths.task_dir(task)
    _backup(d / "teacher.py")
    (d / "teacher.py").write_text(source)
    return []


def load_teacher(task: str):
    """Import teacher.py fresh (it may have just been edited) and return a Teacher instance."""
    path = paths.task_dir(task) / "teacher.py"
    spec = importlib.util.spec_from_file_location(f"tensquared_teacher_{task}_{time.time_ns()}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Teacher()


def create(name: str, template: str, title: str | None = None, instruction: str | None = None) -> dict[str, Any]:
    if not re.fullmatch(r"[a-z0-9_]{2,40}", name):
        raise ValueError("Name must be 2-40 lowercase letters, digits or underscores")
    if name in paths.list_tasks():
        raise ValueError(f"A task named '{name}' already exists")
    if template not in TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Options: {sorted(TEMPLATES)}")
    d = paths.WORKSPACE / "tasks" / name
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(paths.DEFAULT_TASKS / template, d, ignore=shutil.ignore_patterns("__pycache__", "history"))
    spec = load_task(name)
    spec["name"] = name
    if title:
        spec["title"] = title
    if instruction:
        spec["instruction"] = instruction
    (d / "task.json").write_text(json.dumps(spec, indent=2))
    return spec


def history(task: str) -> list[str]:
    h = paths.task_dir(task) / "history"
    return sorted(p.name for p in h.glob("*")) if h.exists() else []


def _backup(path: Path) -> None:
    if path.exists():
        hist = path.parent / "history"
        hist.mkdir(exist_ok=True)
        shutil.copy(path, hist / f"{time.strftime('%Y%m%d-%H%M%S')}-{path.name}")
