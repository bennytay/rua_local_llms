"""The skill library: trained student versions promoted for use in missions.

A skill is a pointer to one trained version of a task ("sort_cubes v3"), plus the
instruction it follows. Language-conditioned skills list every instruction they accept
(e.g. "put the {color} cube in the bin" for red, green and blue).
"""
from __future__ import annotations

import itertools
import json
import re
import time
from typing import Any

from . import paths, pipeline, tasks
from .sim.env import fill


def _file():
    return paths.skills_dir() / "skills.json"


def list_skills() -> list[dict[str, Any]]:
    f = _file()
    skills = json.loads(f.read_text()) if f.exists() else []
    for s in skills:
        ev = paths.runs_dir(s["task"]) / f"v{s['version']}" / "eval.json"
        if ev.exists():
            e = json.loads(ev.read_text())
            s["success_rate"] = e["success_rate"]
            s["by_instruction"] = e.get("by_instruction", {})
        vids = paths.runs_dir(s["task"]) / f"v{s['version']}" / "videos"
        s["videos"] = sorted(p.name for p in vids.glob("*.mp4")) if vids.exists() else []
    return skills


def _save(skills: list[dict]):
    keep = ("name", "task", "version", "policy", "instruction", "variables", "instructions", "description", "created")
    _file().write_text(json.dumps([{k: s.get(k) for k in keep} for s in skills], indent=2))


def instructions_for(spec: dict) -> list[str]:
    vs = spec.get("variables") or {}
    keys = list(vs)
    combos = [dict(zip(keys, c)) for c in itertools.product(*(vs[k] for k in keys))] or [{}]
    return [fill(spec["instruction"], c) for c in combos]


def promote(task: str, version: int | None = None, name: str | None = None, description: str | None = None) -> dict:
    version = version or pipeline.best_version(task)
    if not version:
        raise RuntimeError(f"'{task}' has no trained version to promote")
    meta_f = paths.runs_dir(task) / f"v{version}" / "meta.json"
    if not meta_f.exists():
        raise RuntimeError(f"'{task}' has no version v{version}")
    meta = json.loads(meta_f.read_text())
    if meta.get("status") != "trained":
        raise RuntimeError(f"v{version} didn't finish training ({meta.get('status')})")
    spec = tasks.load_task(task)
    name = name or task
    if not re.fullmatch(r"[a-z0-9_]{2,40}", name):
        raise ValueError("Skill names are 2-40 lowercase letters, digits or underscores")
    skills = [s for s in list_skills() if s["name"] != name]
    skill = {"name": name, "task": task, "version": version, "policy": meta["policy"],
             "instruction": spec["instruction"], "variables": spec.get("variables", {}),
             "instructions": instructions_for(spec),
             "description": description or spec.get("title", spec["instruction"]), "created": time.time()}
    skills.append(skill)
    _save(skills)
    return skill


def delete(name: str) -> bool:
    skills = list_skills()
    keep = [s for s in skills if s["name"] != name]
    _save(keep)
    return len(keep) != len(skills)


def get(name: str) -> dict:
    for s in list_skills():
        if s["name"] == name:
            return s
    raise KeyError(f"No skill named '{name}'")


def match(instruction: str) -> tuple[dict, dict[str, str]] | None:
    """Find the skill (and variables) whose instruction matches this text."""
    norm = lambda t: " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())
    want = norm(instruction)
    for s in list_skills():
        vs = s.get("variables") or {}
        keys = list(vs)
        for combo in [dict(zip(keys, c)) for c in itertools.product(*(vs[k] for k in keys))] or [{}]:
            if norm(fill(s["instruction"], combo)) == want:
                return s, combo
    return None
