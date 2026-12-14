#!/usr/bin/env python
"""Make a servable copy of a Qwen3.5 SFT checkpoint whose vision weights were saved under the wrong
prefix (`model.language_model.visual.*` instead of `model.visual.*`; vLLM refuses to load it).
Only key names change. Usage: fix_qwen35_keys.py <hf_repo_or_dir> <out_dir>"""
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

src, dst = sys.argv[1], Path(sys.argv[2])
src = Path(src) if Path(src).is_dir() else Path(snapshot_download(src))
dst.mkdir(parents=True, exist_ok=True)
sd = load_file(src / "model.safetensors")
new = {k.replace("model.language_model.visual.", "model.visual."): v for k, v in sd.items()}
assert len(new) == len(sd)
save_file(new, dst / "model.safetensors", metadata={"format": "pt"})
for f in src.iterdir():
    if f.suffix in (".json", ".jinja"):
        shutil.copy(f, dst)
print(f"renamed {sum(k != n for k, n in zip(sd, new))} keys -> {dst}")
