"""Messages from the dashboard to a running job (chat messages for the agent, button presses
for interactive robot jobs). The server appends JSON lines to the job's inbox file; the
job polls it."""
from __future__ import annotations

import json
import os
from pathlib import Path


class Inbox:
    def __init__(self, path: str | None = None):
        p = path or os.environ.get("TENSQUARED_INBOX")
        self.path = Path(p) if p else None
        self.offset = 0

    def read(self) -> list[dict]:
        if not self.path or not self.path.exists():
            return []
        with open(self.path) as f:
            f.seek(self.offset)
            lines = f.readlines()
            self.offset = f.tell()
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out


def post(path: Path, message: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(message) + "\n")
