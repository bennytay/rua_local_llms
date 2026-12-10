"""FunctionGemma's tool results, in the layout its chat template uses. No verl imports.

Two of verl's assumptions do not hold for this template:
  - each tool result must name its tool, and verl's agent loop leaves the name out, so the
    template raises on the first tool call of every rollout;
  - rendering messages one at a time is not the same as rendering the conversation (a tool-call
    turn rendered alone already opens the tool result), so verl's SFT dataset check fails.
"""

from __future__ import annotations

RESPONSE_START, RESPONSE_END, ESC = "<start_function_response>", "<end_function_response>", "<escape>"


def is_function_gemma(tokenizer) -> bool:
    return RESPONSE_START in (getattr(tokenizer, "chat_template", None) or "")


def tool_results(names: list[str], contents: list[str]) -> str:
    """What the chat template renders for a turn's tool results."""
    return "".join(
        f"{RESPONSE_START}response:{n.strip()}{{value:{ESC}{c}{ESC}}}{RESPONSE_END}"
        for n, c in zip(names, contents, strict=True)
    )


def tool_result_ids(tokenizer, names: list[str], contents: list[str], last_id: int | None) -> list[int]:
    """Tokens to append after a tool-call turn. The model stops on <start_function_response>, so
    when that is already the last token of the turn it is not repeated."""
    ids = tokenizer.encode(tool_results(names, contents), add_special_tokens=False)
    start = tokenizer.convert_tokens_to_ids(RESPONSE_START)
    return ids[1:] if last_id == start and ids[:1] == [start] else ids


def sft_example(tokenizer, messages: list[dict], tools, **kwargs) -> tuple[list[int], list[int]]:
    """(token ids of the whole conversation, loss mask that is 1 on what the model writes)."""

    def render(n: int, prompt: bool) -> str:
        return tokenizer.apply_chat_template(
            messages[:n], tools=tools, add_generation_prompt=prompt, tokenize=False, **kwargs
        )

    full = render(len(messages), False)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            before, after = render(i, True), render(i + 1, False)
            if not (after.startswith(before) and full.startswith(after)):
                raise ValueError(f"turn {i}: the chat template does not render turns in order")
            spans.append((len(before), len(after)))
    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    mask = [int(any(s <= a and b <= e for s, e in spans)) for a, b in enc["offset_mapping"]]
    return list(enc["input_ids"]), mask
