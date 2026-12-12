"""Let verl 0.9 run without flash-attn.

verl's PPO trainer converts every batch to a padding-free layout (verl/workers/utils/padding.py),
and verl/utils/attention_utils.py imports the helpers for that from flash_attn.bert_padding on
CUDA, whatever use_remove_padding says. Without flash-attn GRPO dies at its first log-prob pass.
verl ships a pure-PyTorch copy of the same helpers (verl/utils/npu_flash_attn_utils.py); this
patch makes attention_utils fall back to it when flash_attn is missing. Idempotent.
"""

import importlib.metadata
import importlib.util
import sys
from pathlib import Path

MARK = "rua patch: flash-attn fallback"
OLD = "        from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input\n"
NEW = (
    "        try:\n"
    "            from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input\n"
    f"        except ImportError:  # {MARK}\n"
    "            from verl.utils.npu_flash_attn_utils import index_first_axis, pad_input, rearrange, unpad_input\n"
)


def main() -> int:
    version = importlib.metadata.version("verl")
    path = Path(importlib.util.find_spec("verl").origin).parent / "utils" / "attention_utils.py"
    src = path.read_text()
    if MARK in src:
        print(f"verl {version}: flash-attn fallback already patched")
        return 0
    if src.count(OLD) != 1:
        print(f"verl {version}: {path} changed; patch not applied (check whether it still needs flash-attn)", file=sys.stderr)
        return 1
    path.write_text(src.replace(OLD, NEW))
    print(f"verl {version}: patched {path} to fall back to verl.utils.npu_flash_attn_utils")
    return 0


if __name__ == "__main__":
    sys.exit(main())
