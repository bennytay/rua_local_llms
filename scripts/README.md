Planned scripts (not written yet):

- `train_h100.sh CONFIG`: SFT + GRPO for one config on a rented H100 (wraps `code/rl_training_so101/scripts`).
- `eval_all.py`: run every checkpoint on train and held-out tasks, write `results/<run_id>.jsonl`.
- `latency_mac.py`: time per turn on an M2 MacBook Air (llama.cpp / MLX) for each size.
