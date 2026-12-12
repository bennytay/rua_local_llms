One YAML file per run. `base.yaml` holds everything the runs share (tasks, teacher data, SFT and
GRPO hyperparameters); a model file sets `base: base.yaml` and only what is about the model.

```yaml
base: base.yaml
run_id: qwen3.5-0.8b
model: Qwen/Qwen3.5-0.8B
params_b: 0.8
tool_format: qwen3_coder          # verl parser: hermes, qwen3_coder, rua_lfm2, rua_functiongemma
use_remove_padding: true
chat_template_kwargs: {enable_thinking: false}
```

Run one with `bash scripts/train_h100.sh configs/<run>.yaml`; see `docs/training.md`.
`python scripts/sweep.py show configs/<run>.yaml` prints the resolved config.

`RUA_SET="dotted.key=value,..."` overrides resolved values for one run (known keys only), e.g.
`RUA_SET="grpo.speed.fused_kernels=false"`. The speed settings under `grpo.speed` are explained in
`docs/training.md`.
