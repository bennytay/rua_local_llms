"""verl ToolParsers for the model families verl 0.9 does not ship a parser for.

Importing this module registers:

    rua_lfm2           LFM2 / LFM2.5 Pythonic calls
    rua_functiongemma  FunctionGemma calls

Use one with `actor_rollout_ref.rollout.multi_turn.format=<name>`. It is imported by
`so101_rl.agent_loop`, which every rollout worker loads through `configs/agent_loop.yaml`, so the
registration happens before verl looks the parser up.

When the sweep repo's `rua.families` package is importable, its parser is used so that eval and
training read model output the same way; otherwise the fallback in `so101_rl.tool_formats`.
"""

from __future__ import annotations

import json
import logging
import os

from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser

from .tool_formats import PARSERS

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# rua.families family names for each format (eval harness, docs/interfaces.md).
_RUA_FAMILY = {"lfm2": "lfm2.5", "functiongemma": "functiongemma"}


def _shared_parse(fmt: str):
    """Return text -> (content, [(name, args)]), using rua.families when it is importable.

    rua's parser tries the family's native format first, then the others (and strips <think>),
    exactly as the eval harness reads model output, so GRPO rewards what eval would score.
    A malformed call is passed on with empty arguments, so the env answers it as an invalid
    call (and the reward's invalid-call penalty applies), as in eval.
    """
    try:
        from rua.families import get_family  # type: ignore

        family = get_family(_RUA_FAMILY[fmt])

        def parse(text: str):
            content, calls, _ = family.parse_with_content(text)
            return content, [(c.name, {} if c.malformed else dict(c.args)) for c in calls]

        logger.info("using rua.families parser for %s", fmt)
        return parse
    except ImportError:  # rua is not on the path (e.g. the snapshot used on its own)
        fallback = PARSERS[fmt]

        def parse(text: str):
            content, calls, _ = fallback(text)
            return content, [(c.name, c.args) for c in calls]

        return parse


class _TextToolParser(ToolParser):
    fmt: str = ""

    def __init__(self, tokenizer) -> None:
        super().__init__(tokenizer)
        self._parse = _shared_parse(self.fmt)

    # No extra stop tokens: both templates end a call turn with the model's end-of-turn token, and
    # stopping early at the close tag would drop it and make the token sequence differ from what
    # the chat template (and SFT) produce for the same conversation.

    async def extract_tool_calls(self, responses_ids, tools=None):
        text = self.tokenizer.decode(responses_ids, skip_special_tokens=False)
        try:
            content, calls = self._parse(text)
        except Exception as e:  # never let a parser bug kill a rollout
            logger.error("tool-call parse failed (%s): %s", self.fmt, e)
            return text, []
        return content, [FunctionCall(name=n, arguments=json.dumps(a, ensure_ascii=False)) for n, a in calls]


@ToolParser.register("rua_lfm2")
class LFM2ToolParser(_TextToolParser):
    fmt = "lfm2"


@ToolParser.register("rua_functiongemma")
class FunctionGemmaToolParser(_TextToolParser):
    fmt = "functiongemma"
