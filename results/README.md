Episode logs, one JSON line per episode (fields in `docs/interfaces.md`).

- `results/<run_id>/<label>.jsonl`: `scripts/eval_all.py` (one file per model per eval run)
- `results/latency_mac/<label>.jsonl` + `summary.md`: `scripts/latency_mac.py`
- `results/baselines_30seeds/`: scripted expert (ceiling, 98%) and random (floor, 0%), all 14 tasks x 30 seeds
- `results/laptop_baselines_30seeds/`: the same scripted and random baselines re-run on the RTX 5070 laptop (98% and 0%)
- `results/laptop_smoke/`: zero-shot format check on the laptop, 5 models x 5 tasks x 1 seed
- `results/laptop_zeroshot_30seeds/`: zero-shot baselines on the laptop, 5 models x 14 tasks x 30 seeds, served by vLLM 0.35

The laptop runs (RTX 5070 Laptop, 8 GB, driver 580 / CUDA 13.0) pass two extra flags to `vllm serve`, because
vLLM's prebuilt FlashAttention kernel fails there with "PTX was compiled with an unsupported toolchain":

```bash
python scripts/eval_all.py --models all --serve vllm --tasks all --seeds 30 --run-id laptop_zeroshot_30seeds \
  --vllm-arg=--attention-backend --vllm-arg=TRITON_ATTN --vllm-arg=--language-model-only
```

Time per turn in these runs is measured with 16 episodes running at once (the `--concurrency` default).
