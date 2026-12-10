Episode logs, one JSON line per episode (fields in `docs/interfaces.md`).

- `results/<run_id>/<label>.jsonl`: `scripts/eval_all.py` (one file per model per eval run)
- `results/latency_mac/<label>.jsonl` + `summary.md`: `scripts/latency_mac.py`
- `results/baselines_30seeds/`: scripted expert (ceiling, 98%) and random (floor, 0%), all 14 tasks x 30 seeds
