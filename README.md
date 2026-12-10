# rua_local_llms

What is the smallest language model that can act as a generalist robot-use agent on an SO-101 arm,
and which capabilities are lost as it shrinks?

The sweep trains Qwen2.5 models of several sizes with the same tool-call harness (`move_to`,
`open_gripper`, `close_gripper`) and a fixed RL budget, then compares success on training and
held-out tasks, time per turn, and failure modes.

## Layout

| Path | What |
|---|---|
| `configs/` | one file per run: model size, seed, tasks, RL steps |
| `rua/` | eval harness: task registry, held-out tasks, tool-call parsers per model family, episode runner |
| `scripts/` | `train_h100.sh`, `eval_all.py`, `latency_mac.py` |
| `docs/interfaces.md` | shared interfaces: tasks, parsers, episode JSONL |
| `results/` | JSONL episode logs per run |
| `analysis/` | notebook for tables and plots |
| `paper/` | write-up |
| `code/tensquared/` | sim, real-arm driver and dashboard (snapshot) |
| `code/rl_training_so101/` | GRPO training of the text LLM controller (snapshot) |

`code/tensquared/external/RL_training_SO101` is a symlink to `code/rl_training_so101`, replacing the
git submodule the original repo used.

## Reproduce

Training (CUDA GPU, e.g. one H100): see `code/rl_training_so101/README.md`.
Simulation, evaluation and the real arm: see `code/tensquared/README.md`.
Evaluation (any OpenAI-compatible server, or a Mac for latency): see `scripts/README.md`.

## Credit

`code/tensquared` comes from [IssyPro101/tensquared](https://github.com/IssyPro101/tensquared) and
`code/rl_training_so101` from [mhngu23/RL_training_SO101](https://github.com/mhngu23/RL_training_SO101),
written by the tensquared hackathon team. See `NOTICE` for the exact commits imported.
