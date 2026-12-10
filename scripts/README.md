Training (see `docs/training.md`):

- `train_h100.sh CONFIG`: setup, teacher data, preflight, SFT, GRPO, merge, push to a private HF
  repo, for one config on a rented H100. `DRY_RUN=1` prints the commands.
- `make_teacher_data.py`: scripted and Claude teacher episodes in the sim, successful ones kept as SFT data.
- `preflight.py CONFIG --data D`: chat template + tool parser + verl SFT dataset check (CPU).
- `sweep.py`: resolves configs, emits verl arguments, run metadata, HF push, cost estimate.

Planned (eval thread): `eval_all.py`, `latency_mac.py`.
