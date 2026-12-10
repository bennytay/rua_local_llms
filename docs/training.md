# Training the sweep on a rented H100

Every model gets the same recipe: SFT on teacher episodes, then GRPO in the MuJoCo sim, with the
same data, prompts, tools, rewards and hyperparameters. Only the model, its tool-call format and its
chat template differ (`configs/<model>.yaml`; shared settings in `configs/base.yaml`).

| run | model | tool-call format | verl parser | notes |
|---|---|---|---|---|
| `qwen2.5-1.5b` | Qwen/Qwen2.5-1.5B-Instruct | hermes JSON | `hermes` (built in) | baseline; the existing model was GRPO only |
| `qwen3.5-0.8b` | Qwen/Qwen3.5-0.8B | Qwen XML | `qwen3_coder` (built in) | thinking off; needs vLLM >= 0.17 |
| `lfm2.5-1.2b` | LiquidAI/LFM2.5-1.2B-Instruct | Pythonic list | `rua_lfm2` (ours) | remove-padding off; untested in verl |
| `functiongemma-270m` | google/functiongemma-270m-it | FunctionGemma | `rua_functiongemma` (ours) | gated: accept the licence on HF |
| `qwen3-0.6b` | Qwen/Qwen3-0.6B | hermes JSON | `hermes` | fallback if LFM2.5 fails |
| `calib_qwen2.5-1.5b` | Qwen2.5-1.5B | | | 20 SFT + 10 GRPO steps, to measure step times |

## Model support (checked 10 Dec 2026)

- **One stack for all four: verl 0.9.0 + vLLM >= 0.18 + transformers 5.5-5.10.** The snapshot was
  pinned to verl 0.8 / vLLM 0.12, which can't serve Qwen3.5 (vLLM's Qwen3.5 recipe needs >= 0.17;
  verl 0.8 caps vLLM at 0.12). verl 0.9 has Qwen3.5 GRPO examples and its own Qwen3.5 patches.
  verl 0.9 also needs a newer NVIDIA driver than the old cluster had: rent a box whose driver
  supports CUDA 12.9 or 13.
- **Qwen3.5-0.8B:** supported by verl 0.9 (FSDP, remove-padding patch for its Gated DeltaNet layers).
- **LFM2.5-1.2B:** vLLM serves it natively (`Lfm2ForCausalLM`). verl has no LFM2-specific code; it
  trains through the generic Hugging Face path. Remove-padding is turned off because packing
  sequences would let its short convolutions see across sequence borders. Not yet run; if it
  fails, run `configs/qwen3-0.6b.yaml` instead and say so in the results.
- **FunctionGemma 270M:** Gemma 3 architecture, supported by verl and vLLM. Its tool-call format
  has no verl parser, so `so101_rl.verl_parsers` adds one. Its chat template also needs the tool's
  name in every tool result, which verl leaves out; `so101_rl.function_gemma` adds it for SFT and
  GRPO. Not yet trained on a GPU: preflight checks the SFT side only, so do a short GRPO run first.
- verl 0.9 deprecated the v0 trainer that `so101_rl.train` hooks for per-task metrics and videos.
  It is still there, so GRPO runs with `trainer.use_v1=False`.

## Pipeline

`bash scripts/train_h100.sh configs/<run>.yaml` runs these stages (pick some with `STAGES=...`):

1. **setup:** venv with verl 0.9 + vLLM, the training package, the SO-101 MJCF.
2. **data:** teacher episodes for SFT (`scripts/make_teacher_data.py`, shared by every run) and the
   GRPO episode list (8192 train, 128 val).
3. **preflight:** with the real tokenizer, renders teacher episodes through the chat template,
   parses them back with the GRPO parser, and builds verl's SFT examples (verl's own check that
   per-message rendering equals whole-conversation rendering). Fails before any GPU work if a
   template or parser is wrong.
4. **sft:** `verl.trainer.sft_trainer`, 2 epochs, lr 1e-5, loss on assistant turns only.
5. **grpo:** `code/rl_training_so101/scripts/train_grpo.sh` from the SFT model, 100 steps of 64
   episodes x 8 rollouts.
6. **merge:** the last GRPO actor into a Hugging Face model.
7. **push:** a private HF repo `<you>/rua-<run_id>` with `run_meta.json`.

`run_meta.json` records the git commit (the script refuses to run on uncommitted changes unless
`ALLOW_DIRTY=1`), the resolved config, package versions, GPU, seconds per SFT and GRPO step, and
the HF commit URL. The HF commit message names the git commit too.

**Teacher data.** The scripted expert makes the bulk (3000 episodes, about 97% kept). A quarter of
its grasp episodes miss the cube on purpose and recover, so the data also shows what to do after
"holding cube: no". Claude episodes can be mixed in (`teacher_data.claude_episodes` in
`configs/base.yaml`), but they are off by default: zero-shot Claude solved only 27% of lift episodes
in the repo's benchmark at about $0.07 each, so scripted data is the cheaper start.

## Cost

Before calibration, the cost is estimated at about **$31 for all four models** on one H100 SXM at
$2.69/h (RunPod community cloud), roughly 2-4 hours a model. These numbers are a guess (about
110 s per GRPO step for 1.5B, from rollout and token counts); no step time has been measured yet.
Without flash-attn (see below) expect up to 1.5x more. The calibration run costs about $2.

| model | GRPO h | total h | cost at $2.69/h |
|---|---|---|---|
| qwen2.5-1.5b | 3.2 | 3.7 | $10 |
| qwen3.5-0.8b | 2.2 | 2.7 | $7 |
| lfm2.5-1.2b | 2.7 | 3.2 | $9 |
| functiongemma-270m | 1.5 | 1.9 | $5 |

After calibration, `python scripts/sweep.py cost --calib $WORK/runs/calib_qwen2.5-1.5b/run_meta.json --rate <your $/h>`
prints the same table from the measured step times (train_h100.sh prints it at the end of the
calibration run).

## Rent and launch

1. **Accounts.** A Hugging Face write token (`HF_TOKEN`); accept the licence on
   huggingface.co/google/functiongemma-270m-it with the same account. Optional: a W&B key.
2. **Rent one H100 80GB.** RunPod: Pods, H100 SXM (or PCIe, cheaper and a bit slower), template
   "RunPod PyTorch" (any CUDA 12.9+/13 image), filter CUDA version 12.9 or newer, 200 GB volume
   disk mounted at `/workspace`, expose SSH. Lambda or Vast work the same way: Ubuntu, a driver
   that supports CUDA >= 12.9, 200 GB disk (then set `WORK=` to a path on it).
3. **Launch the calibration run** (about 45 minutes, most of it setup and data):

   ```bash
   ssh root@<pod>          # or the web terminal
   cd /workspace
   git clone https://<github-token>@github.com/bennytay/rua_local_llms.git && cd rua_local_llms
   export HF_TOKEN=hf_...  WANDB_API_KEY=...   # W&B optional
   tmux new -s run         # so the run survives a dropped connection
   bash scripts/train_h100.sh configs/calib_qwen2.5-1.5b.yaml
   ```

   It ends with the measured seconds per step and the cost table.
4. **Run the four models** on the same box, one after another (setup and data are reused):

   ```bash
   for m in qwen2.5-1.5b qwen3.5-0.8b lfm2.5-1.2b functiongemma-270m; do
     bash scripts/train_h100.sh configs/$m.yaml || echo "$m failed" >> failed.txt
   done
   ```

   Each run lands in a private HF repo `<you>/rua-<model>` with `run_meta.json`. Then report
   success and time per turn with the eval harness (PR 3), on the same box:

   ```bash
   # family: qwen2.5 (also qwen3-0.6b), qwen3.5, lfm2.5, functiongemma
   python scripts/eval_all.py --models $WORK/runs/qwen3.5-0.8b/final_hf --family qwen3.5 \
     --label qwen3.5-0.8b-sft-grpo --serve vllm --tasks all --seeds 5
   ```

   Results land in `results/<run_id>/<label>.jsonl`, which the analysis notebook reads.
5. **Stop the pod** when the loop ends; the volume keeps checkpoints if you need them.

**flash-attn.** It has no PyPI wheels. Without it the runs use plain padding (same results,
slower). To use it, pass a prebuilt wheel that matches the installed torch, CUDA and Python:
`FLASH_ATTN_WHEEL=<url> bash scripts/train_h100.sh ...` (the script records which it used).

## Checking on a laptop

```bash
python -m pytest tests/test_training_pipeline.py -q              # configs, teacher data, parsers
DRY_RUN=1 bash scripts/train_h100.sh configs/qwen3.5-0.8b.yaml     # print every command
python scripts/sweep.py validate configs/q*.yaml configs/[lfc]*.yaml --verl-config-dir <site-packages>/verl/trainer/config
python scripts/preflight.py configs/lfm2.5-1.2b.yaml --data data/sft/mix   # needs transformers + verl + HF access
```
