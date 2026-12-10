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

from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset


def _decode(v):
    return json.loads(v) if isinstance(v, str | bytes) else v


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
