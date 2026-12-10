"""The models in the sweep. `label` is the name used in results and plots."""

LINEUP = [
    {"label": "functiongemma-270m", "model": "google/functiongemma-270m-it", "size_b": 0.27},
    {"label": "qwen3.5-0.8b", "model": "Qwen/Qwen3.5-0.8B", "size_b": 0.8},
    {"label": "lfm2.5-1.2b", "model": "LiquidAI/LFM2.5-1.2B-Instruct", "size_b": 1.2},
    {"label": "qwen2.5-1.5b", "model": "Qwen/Qwen2.5-1.5B-Instruct", "size_b": 1.5},
    # The team's GRPO checkpoint (Qwen2.5-1.5B, 60 steps on reach/lift/place): the trained reference point.
    {"label": "qwen2.5-1.5b-grpo", "model": "hoang-khora/so101-qwen2.5-1.5b-grpo", "size_b": 1.5},
]

BY_LABEL = {m["label"]: m for m in LINEUP}


def select(spec: str) -> list[dict]:
    if spec == "all":
        return list(LINEUP)
    out = []
    for s in spec.split(","):
        s = s.strip()
        if s in BY_LABEL:
            out.append(BY_LABEL[s])
        else:  # any HF id or served model name
            out.append({"label": s.split("/")[-1], "model": s, "size_b": None})
    return out
