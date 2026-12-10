"""Episode storage.

Each episode is one .npz file under workspace/data/<task>/:
    images_<cam>: (T, H, W, 3) uint8   what each camera saw
    state:        (T, 6) float32       5 arm joints (rad) + gripper opening (0..1)
    action:       (T, 6) float32       the LABEL: what the teacher (or operator) did / would have done
    action_chunk: (T, C, 6) float32    optional: the next C labels per frame, when they aren't simply the
                                       following frames' actions (cross-labelled episodes)
An index.json lists every episode with its source ("teacher", "cross", "dagger" or "real"),
its instruction, round and outcome.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from . import paths

_lock = threading.Lock()


def index_path(task: str) -> Path:
    return paths.data_dir(task) / "index.json"


def load_index(task: str) -> list[dict[str, Any]]:
    p = index_path(task)
    return json.loads(p.read_text()) if p.exists() else []


def save_episode(task: str, frames: dict[str, list], meta: dict[str, Any]) -> dict[str, Any]:
    with _lock:
        idx = load_index(task)
        n = (max((e["id"] for e in idx), default=-1) + 1)
        fname = f"ep_{n:05d}.npz"
        arrays = {f"images_{c}": np.stack(v).astype(np.uint8) for c, v in frames["images"].items()}
        arrays["state"] = np.stack(frames["state"]).astype(np.float32)
        arrays["action"] = np.stack(frames["action"]).astype(np.float32)
        if frames.get("action_chunk") is not None:      # (T, chunk, 6): explicit future actions per frame
            arrays["action_chunk"] = np.stack(frames["action_chunk"]).astype(np.float32)
        np.savez_compressed(paths.data_dir(task) / fname, **arrays)
        entry = {"id": n, "file": fname, "steps": int(len(arrays["state"])), **meta}
        idx.append(entry)
        index_path(task).write_text(json.dumps(idx, indent=1))
        return entry


def load_episode(task: str, entry: dict[str, Any]) -> dict[str, np.ndarray]:
    with np.load(paths.data_dir(task) / entry["file"]) as z:
        return {k: z[k] for k in z.files}


def summary(task: str) -> dict[str, Any]:
    idx = load_index(task)
    by_source: dict[str, dict[str, int]] = {}
    for e in idx:
        s = by_source.setdefault(e["source"], {"episodes": 0, "steps": 0})
        s["episodes"] += 1
        s["steps"] += e["steps"]
    by_instruction: dict[str, int] = {}
    for e in idx:
        k = e.get("instruction", "")
        by_instruction[k] = by_instruction.get(k, 0) + 1
    size = sum(p.stat().st_size for p in paths.data_dir(task).glob("*.npz"))
    return {"episodes": len(idx), "steps": sum(e["steps"] for e in idx), "by_source": by_source,
            "by_instruction": by_instruction, "bytes": size, "recent": idx[-20:][::-1]}


def delete_source(task: str, source: str) -> int:
    """Delete every episode from one source (e.g. all DAgger episodes). Returns how many."""
    with _lock:
        idx = load_index(task)
        keep = [e for e in idx if e["source"] != source]
        for e in idx:
            if e["source"] == source:
                (paths.data_dir(task) / e["file"]).unlink(missing_ok=True)
        index_path(task).write_text(json.dumps(keep, indent=1))
        return len(idx) - len(keep)


def clear(task: str) -> None:
    with _lock:
        for p in paths.data_dir(task).glob("*.npz"):
            p.unlink()
        index_path(task).unlink(missing_ok=True)
