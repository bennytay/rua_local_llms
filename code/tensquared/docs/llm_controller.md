# The RL LLM controller

`external/RL_training_SO101` (a git submodule) trains a text LLM (Qwen2.5-1.5B-Instruct by
default) with GRPO, using verl, to drive an SO-101 through three tools: `move_to(x, y, z)` in cm,
`open_gripper()` and `close_gripper()`. After each call the model reads the new state as text.
Its tasks are `reach`, `lift` and `place` (red cube onto a green target).

tensquared runs that model as a policy type, `llm_tools` (`tensquared/policies/llm_tools.py`). It can then
be evaluated, promoted to the skill library and chained in missions like an ACT skill.

## What is shared, what isn't

| | RL repo | tensquared |
|---|---|---|
| Training | GRPO with verl + vLLM on a CUDA cluster (`scripts/train_grpo.sh`) | not done here |
| Prompts, tool schemas | `so101_rl/prompts.py` | imported from the submodule, so the text is identical |
| State text | `SO101Env.describe()` | rebuilt in the same format from tensquared's privileged state |
| Simulator and arm model | MuJoCo Menagerie SO-101, its own IK | tensquared's arm and IK (`tensquared/sim/robot.py`) |
| Real arm | motor traces for replay (`motor_trace.py`) | `cli robot-llm`: camera perception gives the positions, dry run by default (docs/real_arm_llm.md) |

The two simulators differ (arm geometry, home pose, cube spawn region), so expect some drop
from the RL repo's own evaluation numbers. `place_on_target` is set up to be close: one 3 cm
red cube that is never rotated (the model doesn't control the wrist), a green target pad, and
spawns within the reach of both arms. tensquared keeps the jaws square to the cube, as the RL env does.

The two codebases keep separate environments: the RL repo pins verl 0.8 / vLLM 0.12 / numpy < 2
for CUDA 12, which can't share tensquared's Mac venv. tensquared only imports the submodule's `prompts.py`,
which needs nothing beyond MuJoCo and NumPy.

## Running the trained model

1. Merge the FSDP checkpoint into a Hugging Face folder on the cluster (see the RL repo's README,
   `python -m verl.model_merger merge ...`).
2. Serve it, or run it locally:
   - **On a GPU box:** `vllm serve <merged folder> --port 8000`, then in tensquared
     `export TENSQUARED_LLM_URL=http://<gpu-box>:8000/v1` (an SSH tunnel works too).
   - **On this Mac:** `.venv/bin/pip install transformers`, copy the merged folder over, then
     `export TENSQUARED_LLM_MODE=local TENSQUARED_LLM_MODEL=/path/to/merged`. This path is untested; a 1.5B model
     should fit on the Apple GPU in float16.
3. Register a version and evaluate it:

```bash
.venv/bin/python -m tensquared.cli train --task place_on_target       # writes runs/place_on_target/vN/llm.json
.venv/bin/python -m tensquared.cli eval --task place_on_target --n 30
```

Settings live in `llm.json` in the version folder (and the `"llm"` block in task.json):
`mode` (`openai`, `local`, `scripted`), `url`, `model`, `llm_task` (`reach`, `lift`, `place`),
`max_actions` (20, as in training). The `TENSQUARED_LLM_URL`, `TENSQUARED_LLM_MODEL` and `TENSQUARED_LLM_MODE`
environment variables override them.

`TENSQUARED_LLM_MODE=scripted` swaps the model for the RL repo's scripted expert, sent through the same
tool interface. That checks the bridge without a model (20/20 on `place_on_target`).
`tests/test_llm_tools.py` checks it against a fake OpenAI-compatible server.

## Updating the submodule

```bash
git submodule update --remote external/RL_training_SO101   # pull the latest RL repo
git add external/RL_training_SO101 && git commit -m "Bump RL_training_SO101"
```
