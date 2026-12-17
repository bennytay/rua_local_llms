# rua_local_llms

What is the smallest language model that can act as a robot-use agent on an SO-101 arm, and which
capabilities are lost as it shrinks?

We fine-tune four small open models (270M to 1.5B parameters) to control a robot arm through tool
calls, then test them in simulation on SO-101 tasks, LIBERO and LIBERO-PRO. They are small enough to
run locally, with no API calls at runtime.

**Models:** [rua_local_llms collection on Hugging Face](https://huggingface.co/collections/bennytay07/rua-local-llms-6b23e0dbb0b5b510fa301d52)

## How it works

The model reads the scene as text (object positions in centimetres) and replies with tool calls:
`move_to(x, y, z)`, `open_gripper()` and `close_gripper()`. After each turn it gets the new state back
and continues until it says the task is done or reaches 20 actions. Every model gets the same system
prompt and tools, rendered in its own tool-call format.

The models do not see images. In simulation the positions are exact; on a real arm a separate
perception step supplies them.

## Results

Success rate after supervised fine-tuning (SFT), with no reinforcement learning:

| Model | SO-101 | SO-101 with distractors | LIBERO-Spatial | LIBERO-Object | PRO Position, Spatial | PRO Position, Object | Time per turn |
|---|---|---|---|---|---|---|---|
| [Qwen3.5 0.8B](https://huggingface.co/bennytay07/rua-qwen3.5-0.8b-sft) | 99.7% | 96% | 89.6% | 98.6% | 60.2% | 88.8% | 0.32 s |
| [Qwen2.5 1.5B](https://huggingface.co/bennytay07/rua-qwen2.5-1.5b-sft) | 98.0% | 96% | 81.4% | 98.6% | 25.4% | 88.6% | 0.47 s |
| [LFM2.5 1.2B](https://huggingface.co/bennytay07/rua-lfm2.5-1.2b-sft) | 98.0% | 96% | 74.6% | 98.6% | 28.6% | 98.8% | 0.20 s |
| [FunctionGemma 270M](https://huggingface.co/bennytay07/rua-functiongemma-270m-sft) | 98.3% | 90% | 50.8% | 98.6% | 10.2% | 79.6% | 0.07 s |
| Scripted expert, single plan | 95.3% | 94% | 87.0% | 98.6% | 83.4% | 98.8% | |

- **Simple tasks survive shrinking.** All four models solve at least 96% of each SO-101 reach, lift and
  place task. Before fine-tuning, the same base models solved 0 to 4 of 90 episodes.
- **Spatial reasoning does not.** LIBERO-Spatial and LIBERO-PRO Position separate the models, and the
  270M model falls furthest. Size is not the whole story: the 0.8B model beats both larger ones.

How to read the table:

- Everything is in simulation, with greedy decoding. SO-101 is 300 episodes per model (reach, lift, place),
  distractors 50, and each LIBERO column 500.
- The SO-101, LIBERO-Spatial and LIBERO-Object tasks are the ones used in training, with different
  starting layouts. LIBERO-PRO Position (objects trade places) was not in the training data.
- Time per turn is the median on an RTX 5070 laptop GPU, one request at a time, on SO-101 tasks.
- The scripted expert plans once from exact positions and does not react to what happens.

Episode logs for every run are in [`results/`](results/README.md).

## Layout

| Path | What |
|---|---|
| `rua/` | evaluation harness: tasks, tool-call parsers per model family, episode runner, LIBERO adapter |
| `scripts/` | training, evaluation, latency and data-generation scripts |
| `configs/` | one training config per model |
| `results/` | episode logs (JSONL) and summaries |
| `analysis/` | notebook for tables and plots |
| `docs/` | [training guide](docs/training.md) and [shared interfaces](docs/interfaces.md) |
| `code/rl_training_so101/` | SO-101 simulation environment, prompts and GRPO training |
| `code/tensquared/` | simulator, real-arm driver and dashboard |
| `tests/` | CPU tests |

## Reproduce

Evaluate the released models on the SO-101 tasks (needs an NVIDIA GPU and `vllm`):

```bash
pip install -r requirements-eval.txt
bash code/rl_training_so101/scripts/fetch_assets.sh   # SO-101 arm model
M=bennytay07/rua-qwen3.5-0.8b-sft,bennytay07/rua-qwen2.5-1.5b-sft,bennytay07/rua-lfm2.5-1.2b-sft,bennytay07/rua-functiongemma-270m-sft
python scripts/eval_all.py --models $M --serve vllm --tasks reach,lift,place --seeds 100 \
  --run-id my_so101 --vllm-arg=--language-model-only
```

Print the tables from the logs:

```bash
python scripts/summarize_evals.py
```

- **LIBERO:** uses its own Python 3.11 environment; see `scripts/setup_libero.sh`.
- **Training:** one epoch of SFT on scripted demonstrations (1,600 SO-101 and 2,000 LIBERO episodes);
  see [docs/training.md](docs/training.md).
- **Latency on a Mac:** `scripts/latency_mac.py`; see [scripts/README.md](scripts/README.md).
- **Real arm:** see [code/tensquared/README.md](code/tensquared/README.md).
