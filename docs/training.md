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

- **One stack for all four: verl 0.9.0 + vLLM 0.27.1 + torch 2.13 (CUDA 13) + transformers 5.5.3.**
  The snapshot was pinned to verl 0.8 / vLLM 0.12, which can't serve Qwen3.5 (vLLM's Qwen3.5
  recipe needs >= 0.17; verl 0.8 caps vLLM at 0.12). verl 0.9 has Qwen3.5 GRPO examples and its own
  Qwen3.5 patches. verl 0.9.0 itself only asks for vLLM >= 0.18, so an unpinned install takes the
  newest vLLM (0.31 in December 2026), which verl never ran with. 0.27.1 is the last vLLM released
  before verl 0.9.0 and needs torch 2.13, the torch verl's install docs name; transformers 5.5.3 is
  verl's pin for vLLM. Override with `VLLM_VERSION=` / `TRANSFORMERS_VERSION=`.
- **Driver:** torch 2.13's wheels are built for CUDA 13, so the box's driver must support CUDA
  13.0 or newer (R580+). The setup stage checks and stops otherwise.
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

1. **setup:** venv with the pinned stack (plus flash-linear-attention for Qwen3.5), the training
   package and the SO-101 MJCF; checks the driver, installs libEGL if missing, warns on a small disk.
   Every later stage, including `train_grpo.sh`, runs on the venv's Python.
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
7. **push:** a private HF repo `<you>/rua-<run_id>` with `run_meta.json`. After a successful push
   the GRPO checkpoint and the SFT optimizer state are deleted (about 40 GB for 1.5B); the SFT
   model's `huggingface/` folder stays for SFT-only evals. `KEEP_CKPT=1` keeps everything.

`run_meta.json` records the git commit (the script refuses to run on uncommitted changes unless
`ALLOW_DIRTY=1`), the resolved config, package versions, GPU, seconds per SFT and GRPO step, and
the HF commit URL. The HF commit message names the git commit too.

**Teacher data.** The scripted expert makes the bulk (3000 episodes, about 95% kept: 2851 of 3000). A quarter of
its grasp episodes miss the cube on purpose and recover, so the data also shows what to do after
"holding cube: no". Claude episodes can be mixed in (`teacher_data.claude_episodes` in
`configs/base.yaml`), but they are off by default: zero-shot Claude solved only 27% of lift episodes
in the repo's benchmark at about $0.07 each, so scripted data is the cheaper start.

## Cost

Before calibration, the cost is estimated at about **$31 for all four models** on one H100 SXM at
$2.69/h (RunPod community cloud), roughly 2-4 hours a model. These numbers are a guess (about
110 s per GRPO step for 1.5B, from rollout and token counts); no step time has been measured yet.
Without flash-attn (see below) expect up to 1.5x more. The calibration run costs about $2-3
(about an hour including setup and data).

| model | GRPO h | total h | cost at $2.69/h |
|---|---|---|---|
| qwen2.5-1.5b | 3.2 | 3.7 | $10 |
| qwen3.5-0.8b | 2.2 | 2.7 | $7 |
| lfm2.5-1.2b | 2.7 | 3.2 | $9 |
| functiongemma-270m | 1.5 | 1.9 | $5 |

After calibration, `python scripts/sweep.py cost --calib $WORK/runs/calib_qwen2.5-1.5b/run_meta.json --rate <your $/h>`
prints the same table from the measured step times (train_h100.sh prints it at the end of the
calibration run).

## Rent and launch (RunPod)

**Which GPU.** An H100 SXM 80GB on Community Cloud ($2.69/h in December 2026) is the cheapest per
finished run: GRPO time is mostly rollout decoding, which scales with memory bandwidth. Fallback:
H100 NVL ($3.19/h). Avoid cards with 32 GB or less (1.5B training needs ~24 GB for fp32 weights,
gradients and Adam, plus vLLM's share).

1. **Accounts** (laptop). A Hugging Face **write** token (`HF_TOKEN`); accept the licence on
   huggingface.co/google/functiongemma-270m-it with the same account. Optional: a W&B key. The repo
   is private: a GitHub fine-grained token with read-only Contents access to it.
2. **Rent the pod.** Pods > H100 SXM, template "RunPod PyTorch" (the script builds its own venv),
   **filter CUDA version 13.0** (the pinned torch needs it; setup stops on an older driver),
   **300 GB** volume at `/workspace` (calibration + four models peak at about 250 GB with the
   default checkpoint cleanup), expose SSH. Other clouds work the same way: Ubuntu, a CUDA 13
   driver, 300 GB disk (set `WORK=` to a path on it).
3. **Calibration run** (about an hour, $2-3: ~20 min setup, ~5 min data, ~30 min training):

   ```bash
   ssh root@<pod>          # or the web terminal
   cd /workspace
   git clone https://<github-token>@github.com/bennytay/rua_local_llms.git && cd rua_local_llms
   export HF_TOKEN=hf_...  WANDB_API_KEY=...   # W&B optional
   tmux new -s run         # so the run survives a dropped connection
   bash scripts/train_h100.sh configs/calib_qwen2.5-1.5b.yaml
   ```

   It ends with the measured seconds per step and the cost table. Before going on, check:
   `timing.grpo_step_s` in `run_meta.json` (estimate: ~110 s); the step-0 validation in
   `grpo.log` (`val_before_train`: the 20-step SFT model on 128 held-out seeds, should be well above
   zero on reach); and `so101_train/*/success` moving over the 10 steps.
4. **Run the four models** on the same box, one after another (setup is a quick no-op the second
   time, data is reused):

   ```bash
   for m in qwen2.5-1.5b qwen3.5-0.8b lfm2.5-1.2b functiongemma-270m; do
     bash scripts/train_h100.sh configs/$m.yaml || echo "$m failed" >> failed.txt
   done
   ```

   Each run lands in a private HF repo `<you>/rua-<model>` with `run_meta.json`.
5. **Stop the pod** when the loop ends. Delete the volume once the models are on HF.
6. **Evaluate on the laptop** (100 seeds per task is the bar):

   ```bash
   hf download <you>/rua-qwen3.5-0.8b --local-dir models/qwen3.5-0.8b-sft-grpo
   # family: qwen2.5 (also qwen3-0.6b), qwen3.5, lfm2.5, functiongemma
   python scripts/eval_all.py --models models/qwen3.5-0.8b-sft-grpo --family qwen3.5 \
     --label qwen3.5-0.8b-sft-grpo --serve vllm --tasks all --seeds 100
   ```

   Results land in `results/<run_id>/<label>.jsonl`, which the analysis notebook reads.

**flash-attn.** It has no PyPI wheels, and verl loads models with flash-attention unless told
otherwise. Without it the script asks for PyTorch SDPA and turns remove-padding off (same results,
slower; `flash_attn_available` in `run_meta.json`). To use it, pass a prebuilt wheel built for
torch 2.13, CUDA 13 and Python 3.12: `FLASH_ATTN_WHEEL=<url> bash scripts/train_h100.sh ...`.
verl 0.9's trainer still imports flash-attn's padding helpers on every GRPO step, so without the
wheel the GRPO stage first runs `scripts/patch_verl.py`, which points verl at its own pure-PyTorch
copy of those helpers.

**GPU memory.** Log-prob and update passes use 8192 tokens per micro-batch
(`MAX_TOKEN_LEN_PER_GPU`) with chunked entropy; 16384 ran out of memory on an 80 GB H100 (full
152k-vocab logits, no remove-padding).

**MuJoCo rendering.** MuJoCo loads EGL on import. Setup installs `libegl1 libgl1` if they are
missing; if EGL still can't load, the script sets `MUJOCO_GL=disable` and only the validation videos
are lost.

## Checking on a laptop

```bash
python -m pytest tests/test_training_pipeline.py -q              # configs, teacher data, parsers
DRY_RUN=1 bash scripts/train_h100.sh configs/qwen3.5-0.8b.yaml     # print every command
python scripts/sweep.py validate configs/q*.yaml configs/[lfc]*.yaml --verl-config-dir <site-packages>/verl/trainer/config
python scripts/preflight.py configs/lfm2.5-1.2b.yaml --data data/sft/mix   # needs transformers + verl + HF access
```
