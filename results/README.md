One JSONL file per run: `results/<run_id>.jsonl`, one line per episode.

Fields: `run_id`, `model`, `model_size`, `task`, `split` (train / held_out), `seed`, `success`,
`turns`, `time_per_turn_s`, `tool_calls` (list of `{name, args, result}`).
