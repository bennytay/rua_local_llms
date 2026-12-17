#!/usr/bin/env python
"""Copy eval results that a pod uploaded to the private Hugging Face dataset into results/.

  python scripts/fetch_cloud_results.py            # needs `hf auth login` as an account that can read it
Only .jsonl files under results/ are copied; existing local files are overwritten when the remote
copy has at least as many lines."""
import os
import shutil
import sys

from huggingface_hub import HfApi, hf_hub_download

repo = sys.argv[1] if len(sys.argv) > 1 else "bennytay07/rua-evals-sft-libero"
for f in HfApi().list_repo_files(repo, repo_type="dataset"):
    if not (f.startswith("results/") and f.endswith(".jsonl")):
        continue
    src = hf_hub_download(repo, f, repo_type="dataset", force_download=True)
    n = sum(1 for _ in open(src))
    old = sum(1 for _ in open(f)) if os.path.exists(f) else -1
    if n >= old:
        os.makedirs(os.path.dirname(f), exist_ok=True)
        shutil.copy(src, f)
    print(f"{f}: remote {n} lines, local was {old}")
