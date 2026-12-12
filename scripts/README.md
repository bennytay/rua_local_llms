# scripts

| script | what | where it runs |
|---|---|---|
| `eval_all.py` | models x tasks x seeds in the sim, one JSONL line per episode | anywhere; `--serve vllm` on a GPU box |
| `latency_mac.py` | time per turn per model on a Mac (mlx_lm.server or llama-server), plus success | M2 MacBook Air |
| `mlx_server.py` | mlx_lm.server that passes bad tool calls on instead of losing them; `latency_mac.py` starts it | Mac |
| `train_h100.sh` | setup, teacher data, preflight, SFT, GRPO, merge, push to a private HF repo for one config; `DRY_RUN=1` prints the commands (see `docs/training.md`) | GPU box |
| `train_queue.sh` | several configs back to back through `train_h100.sh`, setup once, then stops the pod (`AUTO_STOP`) | GPU box |
| `make_teacher_data.py` | scripted and Claude teacher episodes in the sim, successful ones kept as SFT data | anywhere (CPU) |
| `preflight.py` | chat template + tool parser + verl SFT dataset check for one config | anywhere with verl + HF access |
| `sweep.py` | resolves configs, emits verl arguments, run metadata, HF push, cost estimate | anywhere |

Setup (any machine):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-eval.txt            # + mlx-lm on a Mac, vllm on a GPU box
bash code/rl_training_so101/scripts/fetch_assets.sh
python -m pytest -q tests/test_rua.py           # 35 CPU tests, ~20 s
python -m pytest -q tests/test_training_pipeline.py   # training configs, teacher data, parsers
```

Common runs:

```bash
python scripts/eval_all.py --models scripted,random --tasks all --seeds 10   # floor and ceiling
python scripts/eval_all.py --models all --serve vllm --smoke                  # zero-shot format check
python scripts/eval_all.py --models all --serve vllm --tasks all --seeds 5    # main table
python scripts/latency_mac.py                                                 # on the Mac
jupyter nbconvert --to notebook --execute analysis/analysis.ipynb --inplace   # tables and plots
```

`eval_all.py --help` covers frontier-API ceilings and checkpoints served under other names.
Interfaces (task registry, parsers, JSONL fields) are in `docs/interfaces.md`.
