Episode logs, one JSON line per episode (fields in `docs/interfaces.md`).

- `results/<run_id>/<label>.jsonl`: `scripts/eval_all.py` (one file per model per eval run)
- `results/latency_mac/<label>.jsonl` + `summary.md`: `scripts/latency_mac.py`
- `results/baselines/`: scripted expert (ceiling) and random (floor), all 14 tasks x 10 seeds
