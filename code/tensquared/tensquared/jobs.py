"""Runs pipeline jobs as subprocesses (`python -m tensquared.cli ...`) and collects their events.

One job at a time: they all share the GPU and the live view.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import paths

KINDS = {
    "teacher-check": ["n"],
    "demos": ["n", "paired"],
    "diagnose": ["n", "version"],
    "train": ["steps", "policy", "from_scratch"],
    "eval": ["n", "version"],
    "dagger": ["n", "version", "beta"],
    "loop": ["rounds", "demos", "dagger_n", "eval_n", "train_steps"],
    "clear-data": [],
    "agent": ["session", "prompt", "image", "max_turns"],
    "mission": ["goal", "steps", "target", "seed"],
    "robot-mirror": ["role"],
    "robot-calibrate": ["role"],
    "robot-teleop": ["instruction", "max_seconds"],
    "robot-deploy": ["version", "seconds", "dry_run", "instruction", "target", "seed"],
}


@dataclass
class Job:
    id: str
    kind: str
    task: str
    args: dict[str, Any]
    status: str = "running"          # running | done | failed | cancelled
    started: float = field(default_factory=time.time)
    ended: float | None = None
    events: list[dict] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    proc: subprocess.Popen | None = None

    @property
    def dir(self) -> Path:
        d = paths.jobs_dir() / self.id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def summary(self) -> dict:
        prog = next((e for e in reversed(self.events) if e.get("type") == "progress"), None)
        err = next((e for e in reversed(self.events) if e.get("type") == "error"), None)
        return {"id": self.id, "kind": self.kind, "task": self.task, "args": self.args, "status": self.status,
                "started": self.started, "ended": self.ended, "progress": prog,
                "error": err["msg"] if err else None, "n_events": len(self.events)}


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.extra_env: dict[str, str] = {}
        self._load_history()

    def _load_history(self):
        for d in sorted(paths.jobs_dir().glob("*"))[-200:]:
            f = d / "job.json"
            if f.exists():
                try:
                    j = json.loads(f.read_text())
                    job = Job(**{k: j[k] for k in ("id", "kind", "task", "args", "status", "started", "ended")})
                    if job.status == "running":
                        job.status = "failed"       # the server restarted mid-job
                    ev = d / "events.jsonl"
                    if ev.exists():
                        job.events = [json.loads(l) for l in ev.read_text().splitlines() if l.strip()]
                    self.jobs[job.id] = job
                except Exception:
                    continue

    def active(self) -> Job | None:
        return next((j for j in self.jobs.values() if j.status == "running"), None)

    def start(self, kind: str, task: str, args: dict[str, Any]) -> Job:
        if kind not in KINDS:
            raise ValueError(f"Unknown job kind '{kind}'")
        with self.lock:
            if self.active():
                raise RuntimeError("Another job is running. Wait for it or stop it first.")
            job = Job(id=time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4], kind=kind, task=task,
                      args={k: v for k, v in args.items() if k in KINDS[kind] and v is not None and v != ""})
            cmd = [sys.executable, "-m", "tensquared.cli", kind] + (["--task", task] if task else [])
            for k, v in job.args.items():
                cmd += [f"--{k.replace('_', '-')}", str(int(v) if isinstance(v, bool) else v)]
            env = {**os.environ, **self.extra_env, "PYTHONUNBUFFERED": "1",
                   "TENSQUARED_STOP_FILE": str(job.dir / "stop"), "TENSQUARED_INBOX": str(job.dir / "inbox.jsonl"),
                   "TENSQUARED_WORKSPACE": str(paths.WORKSPACE)}
            job.proc = subprocess.Popen(cmd, cwd=paths.ROOT, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, bufsize=1)
            self.jobs[job.id] = job
            self._persist(job)
            threading.Thread(target=self._reader, args=(job,), daemon=True).start()
            return job

    def _reader(self, job: Job):
        ev_file = open(job.dir / "events.jsonl", "a")
        assert job.proc and job.proc.stdout
        for line in job.proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("@@event "):
                try:
                    e = json.loads(line[8:])
                except json.JSONDecodeError:
                    continue
                job.events.append(e)
                ev_file.write(json.dumps(e) + "\n")
                ev_file.flush()
            elif line.strip() and "UserWarning" not in line:
                job.log.append(line)
                job.log = job.log[-500:]
        code = job.proc.wait()
        ev_file.close()
        job.ended = time.time()
        if job.status == "running":
            job.status = "cancelled" if (job.dir / "stop").exists() else ("done" if code == 0 else "failed")
        self._persist(job)

    def cancel(self, job_id: str) -> Job:
        job = self.jobs[job_id]
        if job.status != "running":
            return job
        (job.dir / "stop").touch()

        def hard_stop():
            time.sleep(30)                 # give training a chance to save its checkpoint
            if job.proc and job.proc.poll() is None:
                job.proc.terminate()
        threading.Thread(target=hard_stop, daemon=True).start()
        return job

    def post(self, job_id: str, message: dict) -> None:
        """Send a message to a running job (chat text, approvals, robot button presses)."""
        from .inbox import post
        job = self.jobs[job_id]
        if job.status != "running":
            raise RuntimeError("That job isn't running")
        post(job.dir / "inbox.jsonl", message)

    def _persist(self, job: Job):
        (job.dir / "job.json").write_text(json.dumps({k: getattr(job, k) for k in
                                                      ("id", "kind", "task", "args", "status", "started", "ended")}))

    def list(self, task: str | None = None, limit: int = 60) -> list[dict]:
        js = [j for j in self.jobs.values() if task is None or j.task == task]
        return [j.summary() for j in sorted(js, key=lambda j: j.started, reverse=True)][:limit]
