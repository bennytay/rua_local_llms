"""verl multi-turn SFT dataset whose `messages` and `tools` columns are JSON strings.

Parquet stores a list of chat messages as nested structs, and pyarrow unifies the struct of every
tool call's `arguments`: an `open_gripper` call with no arguments would come back as
`{"x": null, "y": null, "z": null}` and the chat template would render those nulls. Storing each
conversation as one JSON string avoids that. Select it with

    data.custom_cls.path=pkg://so101_rl.sft_dataset  data.custom_cls.name=JsonMessagesSFTDataset

(`scripts/sweep.py sft-args` adds both.)
"""

from __future__ import annotations

import json

import torch
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset

from .function_gemma import is_function_gemma, sft_example


def _decode(v):
    return json.loads(v) if isinstance(v, str | bytes) else v


def _whole_render(tokenizer) -> bool:
    """verl renders each message on its own and concatenates. FunctionGemma's template can't be
    split that way, and Qwen3.5's refuses a lone message ("No user query found in messages."):
    for those, render the whole conversation and mask the assistant turns (sft_example)."""
    return is_function_gemma(tokenizer) or "No user query found" in (getattr(tokenizer, "chat_template", None) or "")


class JsonMessagesSFTDataset(MultiTurnSFTDataset):
    def _read_files_and_process(self):
        super()._read_files_and_process()
        self.messages = [_decode(m) for m in self.messages]
        if self.tools is not None:
            self.tools = [_decode(t) for t in self.tools]

    def _build_messages(self, example: dict):
        example = dict(example)
        example[self.messages_key] = _decode(example[self.messages_key])
        return super()._build_messages(example)

    def __getitem__(self, item):
        if not _whole_render(self.tokenizer):
            return super().__getitem__(item)
        if self.pad_mode != "no_padding":
            raise ValueError("whole-conversation SFT (FunctionGemma, Qwen3.5) needs data.pad_mode=no_padding")
        messages = self._build_messages(self.dataframe.iloc[item].to_dict())
        tools = self.tools[item] if self.tools is not None else None
        ids, mask = sft_example(self.tokenizer, messages, tools, **self.apply_chat_template_kwargs)
        if len(ids) > self.max_length:
            if self.truncation == "error":
                raise ValueError(f"sequence_length={len(ids)} is larger than self.max_length={self.max_length}")
            ids, mask = ids[: self.max_length], mask[: self.max_length]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "position_ids": torch.arange(len(ids), dtype=torch.long),
            "loss_mask": torch.tensor(mask, dtype=torch.long),
        }
