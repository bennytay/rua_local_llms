"""When to end a GRPO run early: validation success above the bar several times in a row."""

from __future__ import annotations

import re

VAL_SUCCESS_KEY = re.compile(r"^val-aux/(.+)/success/mean@\d+$")


def val_success_by_task(val_metrics: dict) -> dict[str, float]:
    """Greedy validation success per task from verl's validation metrics."""
    out = {}
    for key, value in (val_metrics or {}).items():
        m = VAL_SUCCESS_KEY.match(key)
        if m:
            out[m.group(1)] = float(value)
    return out


class EarlyStop:
    """Counts consecutive validations in which every task's success is at or above the bar."""

    def __init__(self, threshold: float, patience: int = 2):
        self.threshold, self.patience, self.streak = threshold, patience, 0

    def update(self, val_metrics: dict) -> bool:
        success = val_success_by_task(val_metrics)
        passed = bool(success) and min(success.values()) >= self.threshold
        self.streak = self.streak + 1 if passed else 0
        return self.streak >= self.patience
