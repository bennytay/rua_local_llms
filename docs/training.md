# Training the sweep on a rented GPU

Every model gets the same recipe: SFT on teacher episodes, then a short GRPO top-up in the MuJoCo
sim for the models that need it, with the same data, prompts, tools, rewards and hyperparameters. Only the model, its tool-call format and its
chat template differ (`configs/<model>.yaml`; shared settings in `configs/base.yaml`).

| run | model | tool-call format | verl parser | notes |
|---|---|---|---|---|
| `qwen2.5-1.5b` | Qwen/Qwen2.5-1.5B-Instruct | hermes JSON | `hermes` (built in) | baseline; the existing model was GRPO only |
| `qwen3.5-0.8b` | Qwen/Qwen3.5-0.8B | Qwen XML | `qwen3_coder` (built in) | thinking off; needs vLLM >= 0.17 |
| `lfm2.5-1.2b` | LiquidAI/LFM2.5-1.2B-Instruct | Pythonic list | `rua_lfm2` (ours) | remove-padding off; untested in verl |
| `functiongemma-270m` | google/functiongemma-270m-it | FunctionGemma | `rua_functiongemma` (ours) | gated: accept the licence on HF |
| `qwen3-0.6b` | Qwen/Qwen3-0.6B | hermes JSON | `hermes` | fallback if LFM2.5 fails |
| `calib_qwen2.5-1.5b` | Qwen2.5-1.5B | | | 10 SFT + 3 GRPO steps, to measure step times |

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
   GRPO episode list (1024 train, 128 val).
3. **preflight:** with the real tokenizer, renders teacher episodes through the chat template,
   parses them back with the GRPO parser, and builds verl's SFT examples (verl's own check that
   per-message rendering equals whole-conversation rendering). Fails before any GPU work if a
   template or parser is wrong.
4. **sft:** `verl.trainer.sft_trainer`, 1 epoch, lr 1e-5, loss on assistant turns only. With the
   `push` stage the SFT model goes straight to `<you>/rua-<run_id>-sft`, so it can be evaluated
   before deciding whether the model needs GRPO.
5. **grpo:** `code/rl_training_so101/scripts/train_grpo.sh` from the SFT model: at most 30 steps of
   32 episodes x 8 rollouts, validation every 5 steps, and an early stop once every task's
   validation success is at least 93% twice in a row. On a box without the SFT checkpoint,
   `SFT_FROM=<you>/rua-<run_id>-sft` downloads it.
6. **merge:** the last GRPO actor into a Hugging Face model.
7. **push:** a private HF repo `<you>/rua-<run_id>` with `run_meta.json`. After each successful push
   the matching training checkpoints are deleted (about 40 GB for 1.5B); the SFT model's
   `huggingface/` folder stays. `KEEP_CKPT=1` keeps everything.

GRPO is a top-up, not the main course: train SFT for every model
(`STAGES=setup,data,preflight,sft,push`), evaluate, and run GRPO only where SFT misses the bar
(`STAGES=setup,data,grpo,merge,push SFT_FROM=...`).

`run_meta.json` records the git commit (the script refuses to run on uncommitted changes unless
`ALLOW_DIRTY=1`), the resolved config, package versions, GPU, seconds per SFT and GRPO step, and
the HF commit URL. The HF commit message names the git commit too.

**Teacher data.** The scripted expert makes the bulk (3000 episodes, about 95% kept: 2851 of 3000). A quarter of
its grasp episodes miss the cube on purpose and recover, so the data also shows what to do after
"holding cube: no". Claude episodes can be mixed in (`teacher_data.claude_episodes` in
`configs/base.yaml`), but they are off by default: zero-shot Claude solved only 27% of lift episodes
in the repo's benchmark at about $0.07 each, so scripted data is the cheaper start.

## Cost and speed

The 12 Dec 2026 calibration (1.5B, secure H100, no flash-attn, 64 x 8 rollouts) measured 9-10 s per
SFT step and 266-342 s per GRPO step: generation 25-31 s, old log-probs 52-65 s, reference model
50-74 s, actor update 138-170 s. The GPU was about 5% busy (MFU) in every training pass and memory
was at the 80 GB limit, so the time was overhead, not compute. The defaults now remove it; they
are in `configs/base.yaml` and none has been timed on a GPU yet:

| setting | what it does | calibration evidence |
|---|---|---|
| `grpo.kl_coef: 0` | no KL term, so verl builds no reference model | reference pass was 50-74 s per step |
| `grpo.speed.bypass_old_log_prob` | vLLM's rollout log-probs are the old log-probs | old-log-prob pass was 52-65 s; rollout and actor probabilities agreed (Pearson 0.998, KL < 1e-4) |
| `grpo.speed.fused_kernels` | lm_head, log-prob and entropy in 512-token chunks, never a full 152k-vocab logits tensor | 16384-token micro-batches ran out of memory on those logits |
| `grpo.speed.max_token_len: 16384` | larger micro-batches (was 8192) | about 100 micro-batches per pass at 8192 |
| `grpo.speed.gradient_checkpointing: false`, `sft.gradient_checkpointing: false` | no recompute in the backward pass | |
| `grpo.speed.sim_workers: auto` | one agent-loop process per spare CPU (8 to 32) | sim tool calls were 5-7 s of each episode, generation 2-4 s |
| flash-attn wheel (setup) | remove-padding and flash kernels | none was installed |
| `grpo.batch_size: 32`, `steps: 30`, `early_stop` | 256 rollouts per step, 2 optimizer updates per step, stop when the bar holds | 20 SFT steps already gave 100 / 100 / 98% on reach / lift / place |

To switch one back on the box without editing a file:
`RUA_SET="grpo.speed.fused_kernels=false,grpo.speed.max_token_len=8192" bash scripts/train_h100.sh ...`
(the override is recorded in `run_meta.json`). If GRPO runs out of memory, lower `max_token_len`
first, then turn `gradient_checkpointing` on. Fused kernels are marked experimental in verl; LFM2.5
and FunctionGemma go through verl's generic path, which is the first thing to switch off if their
GRPO fails to start.

The calibration run (10 SFT + 3 GRPO steps, early stop off) re-measures all of this in about 15
minutes; `run_meta.json` gets the seconds per step and per phase (`timing.grpo_phases_s`), and
`python scripts/sweep.py cost --calib $WORK/runs/calib_qwen2.5-1.5b/run_meta.json --rate <your $/h>`
turns them into a cost per model.

## Rent and launch (RunPod)

**Which GPU.** With GRPO cut to a short top-up, a run is an hour or less, so the cheapest card
that fits wins. 1.5B: an 80 GB card (A100 80 GB at $1.39/h or H100 at $2.69/h on Community Cloud,
December 2026). 1.2B and smaller: a 24 GB RTX 4090 ($0.34/h) should fit, but that is an estimate
until one run has been measured. Filter for CUDA 13.0 or newer.

1. **Accounts** (laptop). A Hugging Face **write** token (`HF_TOKEN`); accept the licence on
   huggingface.co/google/functiongemma-270m-it with the same account. Optional: a W&B key. The repo
   is private: a GitHub fine-grained token with read-only Contents access to it.
2. **Rent the pod.** Pods > the GPU above, template "RunPod PyTorch" (the script builds its own venv),
   **filter CUDA version 13.0** (the pinned torch needs it; setup stops on an older driver),
   **60 GB** volume at `/workspace` (one run peaks near 45 GB before its checkpoints are cleaned
   up), expose SSH. Other clouds work the same way: Ubuntu, a CUDA 13 driver, 60 GB disk (set
   `WORK=` to a path on it).
   The `/workspace` volume on secure-cloud pods is a network mount, and importing Python packages
   from it is very slow (over a minute per process), so the script puts the venv and the model
   cache on the container disk (`LOCAL=/opt/rua`) and keeps only data, checkpoints and logs on
   `/workspace`. Give the container disk at least 40 GB. For a one-shot run you can skip the
   volume entirely with `WORK=/root/rua` and a 120 GB container disk.
   Three things keep a pod from billing while it does nothing:
   - **Secrets.** Add two RunPod secrets before renting: a GitHub fine-grained token with
     read-only Contents access to this repo (the pod clones the code itself, in seconds), and a
     Hugging Face token with **write** scope (models are pushed, so the pod can terminate itself).
   - **One pod, every model.** `bash scripts/train_queue.sh configs/<a>.yaml configs/<b>.yaml ...`
     pays the install and the data once. Add `AUTO_STOP=terminate MAX_MINUTES=<cap>`.
   - **GPU size.** SFT of a model up to 1.5B used about a fifth of an A100 (3.3 s/step, 47 GB at
     micro-batch 4). A 48 GB card at a third of the price should do it with
     `RUA_SET=sft.micro_batch_size=2`; that is untested.
   - **Slow hosts.** After setup the script times `import torch, verl` and prints a warning above
     45 s (`HOST_MAX_IMPORT_S`). Every training process starts with those imports, so on a loaded
     host GRPO took 16 minutes to reach its first rollout. `STRICT_HOST=1` stops the run there;
     terminate that pod and rent another. `timing.grpo_overhead_s` in `run_meta.json` is the GRPO
     stage time outside its steps (start-up, first validation, shutdown).
   - **Checkpoints.** SFT saves only the Hugging Face copy and GRPO saves weights without the
     optimizer state (`grpo.speed.save_optimizer: true` brings it back for runs you plan to resume).
     With the optimizer a 1.5B GRPO save took 113 s.
3. **Calibration run** (about 15 minutes: ~5 min setup, ~4 min data, ~5 min training):

   ```bash
   ssh root@<pod>          # or the web terminal
   cd /workspace
   git clone https://<github-token>@github.com/bennytay/rua_local_llms.git && cd rua_local_llms
   export HF_TOKEN=hf_...  WANDB_API_KEY=...   # W&B optional
   tmux new -s run         # so the run survives a dropped connection
   bash scripts/train_h100.sh configs/calib_qwen2.5-1.5b.yaml
   ```

   It ends with the measured seconds per step and the cost table. Before going on, check:
   `timing.grpo_step_s` and `timing.grpo_phases_s` in `run_meta.json` (was 266-342 s at twice the
   rollouts), `flash_attn_available`, and the step-0 validation in `grpo.log`
   (`val_before_train`: the 10-step SFT model on 128 held-out seeds, should be well above zero on
   reach).
4. **Run the models** back to back with the queue. Setup runs once, a failed run doesn't stop the
   others, and the pod stops itself when the queue ends (`AUTO_STOP=stop`, the default;
   `terminate` deletes the pod and volume only if every run was pushed; `none` leaves it running):

   ```bash
   STAGES=setup,data,preflight,sft,push nohup bash scripts/train_queue.sh \
     configs/lfm2.5-1.2b.yaml configs/qwen3.5-0.8b.yaml configs/functiongemma-270m.yaml > /workspace/queue.log 2>&1 &
   ```

   Each SFT model lands in a private HF repo `<you>/rua-<model>-sft`, each GRPO model in
   `<you>/rua-<model>`, both with `run_meta.json`. Per-run logs are in `$WORK/queue/`.
5. **Check the pod stopped.** A stopped pod still bills its volume: terminate it once the models
   are on HF.
6. **Evaluate on the laptop** (100 seeds per task is the bar):

   ```bash
   hf download <you>/rua-qwen3.5-0.8b --local-dir models/qwen3.5-0.8b-sft-grpo
   # family: qwen2.5 (also qwen3-0.6b), qwen3.5, lfm2.5, functiongemma
   python scripts/eval_all.py --models models/qwen3.5-0.8b-sft-grpo --family qwen3.5 \
     --label qwen3.5-0.8b-sft-grpo --serve vllm --tasks all --seeds 100
   ```

   Results land in `results/<run_id>/<label>.jsonl`, which the analysis notebook reads.

**flash-attn.** It has no PyPI wheels, and verl loads models with flash-attention unless told
otherwise. Setup installs a community prebuilt wheel when the stack is torch 2.13 + cu130/cu132 +
Python 3.12 (`FLASH_ATTN_WHEEL=<url>` picks another, `FLASH_ATTN_WHEEL=none` skips it), then loads
its compiled kernels to check it. If that fails, the script asks for PyTorch SDPA, turns
remove-padding off (same results, slower; `flash_attn_available` in `run_meta.json`) and runs
`scripts/patch_verl.py`, which points verl's padding helpers at its own pure-PyTorch copy.

**GPU memory.** Log-prob and update passes take `grpo.speed.max_token_len` tokens per micro-batch
(16384). Before fused kernels, 16384 ran out of memory on an 80 GB H100 (full 152k-vocab logits),
and the calibration ran at 8192 with 68 GB allocated. vLLM takes `grpo.rollout_gpu_mem_util` of
the card (0.35).

**MuJoCo rendering.** MuJoCo loads EGL on import. Setup installs `libegl1 libgl1` if they are
missing; if EGL still can't load, the script sets `MUJOCO_GL=disable` and only the validation videos
are lost.

## Checking on a laptop

```bash
python -m pytest tests/test_training_pipeline.py -q              # configs, teacher data, parsers
DRY_RUN=1 bash scripts/train_h100.sh configs/qwen3.5-0.8b.yaml     # print every command
DRY_RUN=1 bash scripts/train_queue.sh configs/qwen3.5-0.8b.yaml configs/lfm2.5-1.2b.yaml
python scripts/sweep.py validate configs/q*.yaml configs/[lfc]*.yaml --verl-config-dir <site-packages>/verl/trainer/config
python scripts/preflight.py configs/lfm2.5-1.2b.yaml --data data/sft/mix   # needs transformers + verl + HF access
```
