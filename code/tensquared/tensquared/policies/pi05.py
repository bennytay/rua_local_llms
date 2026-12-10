"""π0.5 adapter (Physical Intelligence, via their open-source `openpi` code).

π0.5 can't be fine-tuned on a Mac: openpi needs an NVIDIA GPU (22.5 GB+ for LoRA).
So this backend splits the work:

  * Training happens on a GPU machine with openpi. `train()` here doesn't train; it
    writes a manifest pointing at this task's episodes (workspace/data/<task>) and
    the steps to run there. See docs/pi05.md.
  * Inference: run openpi's policy server on the GPU machine
    (`uv run scripts/serve_policy.py ...`) and this backend connects to it over a
    websocket using `openpi-client` (`pip install openpi-client`).

The observation key names below follow openpi's LIBERO example and can be changed
in the checkpoint's `remote.json` to match your openpi training config.

NOTE: this adapter has not been tested against a live openpi server.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .. import paths
from .base import Policy, PolicyBackend

DEFAULT_REMOTE = {
    "host": "localhost",
    "port": 8000,
    "image_keys": {"front": "observation/image", "wrist": "observation/wrist_image"},
    "state_key": "observation/state",
    "prompt_key": "prompt",
    "image_size": 224,
    "replan_every": 5,          # run this many actions from each predicted chunk before asking again
}


class Pi05Backend(PolicyBackend):
    name = "pi05"
    label = "π0.5 (remote)"
    description = "Physical Intelligence's VLA. Fine-tune on a GPU machine with openpi; this app connects to its policy server."
    trains_locally = False

    def default_config(self) -> dict[str, Any]:
        return dict(DEFAULT_REMOTE)

    def train(self, task, episodes, out_dir, config, init_from, emit, should_stop):
        out_dir.mkdir(parents=True, exist_ok=True)
        remote = {**DEFAULT_REMOTE, **{k: v for k, v in config.items() if k in DEFAULT_REMOTE}}
        (out_dir / "remote.json").write_text(json.dumps(remote, indent=2))
        manifest = {"task": task, "data_dir": str(paths.data_dir(task)),
                    "episodes": [e["file"] for e in episodes], "format": "tensquared npz, see tensquared/data.py"}
        (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2))
        emit({"type": "log", "msg": "π0.5 is trained on a GPU machine, not here. Wrote export_manifest.json and "
                                     "remote.json; see docs/pi05.md for the openpi steps, then start the policy "
                                     "server and set host/port in remote.json."})
        return {"remote": True, "episodes": len(episodes)}

    def load(self, ckpt_dir, task_spec):
        p = ckpt_dir / "remote.json"
        remote = {**DEFAULT_REMOTE, **(json.loads(p.read_text()) if p.exists() else {})}
        return Pi05RemotePolicy(remote)


class Pi05RemotePolicy(Policy):
    def __init__(self, remote: dict[str, Any]):
        try:
            from openpi_client import image_tools, websocket_client_policy
        except ImportError as e:
            raise RuntimeError("Install the openpi client to use π0.5: pip install openpi-client") from e
        self._image_tools = image_tools
        self.r = remote
        self.client = websocket_client_policy.WebsocketClientPolicy(host=remote["host"], port=remote["port"])
        self.reset()

    def reset(self):
        self.queue: list[np.ndarray] = []

    def act(self, obs):
        if not self.queue:
            size = self.r["image_size"]
            request = {self.r["state_key"]: np.asarray(obs["state"], dtype=np.float32),
                       self.r["prompt_key"]: obs["instruction"]}
            for cam, key in self.r["image_keys"].items():
                img = self._image_tools.resize_with_pad(obs["images"][cam], size, size)
                request[key] = self._image_tools.convert_to_uint8(img)
            actions = np.asarray(self.client.infer(request)["actions"])
            self.queue = list(actions[: self.r["replan_every"]])
        return np.asarray(self.queue.pop(0), dtype=np.float32)[:6]
