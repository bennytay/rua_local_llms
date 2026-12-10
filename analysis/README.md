`analysis.ipynb` reads `results/**/*.jsonl` (written by `scripts/eval_all.py` and
`scripts/latency_mac.py`) and produces, in `analysis/figures/`:

- `main_table.csv`: per model, train and held-out success (with 95% Wilson interval), time per turn
  p50, turns per episode, malformed calls per episode, share of episodes in the model's native
  tool-call format, errors
- `success_vs_size.png`: train and held-out success against model size, with the scripted ceiling
  and random floor
- `success_by_group.png`: success on train tasks and each held-out group (position, wording, skill, shape)
- `time_per_turn_vs_size.png`: p50 to p90 time per turn, server vs Mac

Run: `jupyter nbconvert --to notebook --execute analysis/analysis.ipynb --inplace`.
Training curves live in W&B.
