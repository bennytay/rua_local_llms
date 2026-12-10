"""Dashboard backend. Run with:  .venv/bin/python -m tensquared.server   (then open http://localhost:8765)"""
from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from . import data, missions, paths, pipeline, skills, tasks
from .jobs import JobManager
from .policies import list_backends

app = FastAPI(title="tensquared")
jobs = JobManager()
paths.WORKSPACE.mkdir(parents=True, exist_ok=True)


def _task_or_404(task: str):
    if task not in paths.list_tasks():
        raise HTTPException(404, f"Unknown task '{task}'")


def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def _has_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or jobs.extra_env.get("ANTHROPIC_API_KEY")
                or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def _start(kind: str, task: str, args: dict) -> dict:
    try:
        return jobs.start(kind, task, args).summary()
    except (RuntimeError, ValueError) as e:
        raise HTTPException(409, str(e))


# ------------------------------------------------------------------ overview
def _task_card(t: str) -> dict:
    spec = tasks.load_task(t)
    vs = pipeline.list_versions(t)
    evals = [v for v in vs if v.get("eval")]
    best = max(evals, key=lambda v: (v["eval"]["success_rate"], v["version"]), default=None)
    tev = _json(paths.runs_dir(t) / "teacher" / "eval.json")
    idx = data.load_index(t)
    return {"name": t, "title": spec.get("title", t), "instruction": spec["instruction"],
            "variables": spec.get("variables") or {}, "goal": spec.get("goal"), "policy": spec.get("policy", "act"),
            "teacher_success": tev["success_rate"] if tev else None, "episodes": len(idx),
            "by_source": {s: sum(1 for e in idx if e["source"] == s) for s in {e["source"] for e in idx}},
            "versions": len(vs), "training": any(v.get("status") == "training" for v in vs),
            "best": {"version": best["version"], "success_rate": best["eval"]["success_rate"]} if best else None,
            "history": [{"version": v["version"], "success_rate": v["eval"]["success_rate"]} for v in evals]}


@app.get("/api/status")
def status():
    from .hardware.so101 import Calibration, load_config
    active = jobs.active()
    cfg = load_config()
    return {"tasks": [_task_card(t) for t in paths.list_tasks()], "active_job": active.summary() if active else None,
            "has_api_key": _has_key(), "policies": list_backends(), "templates": tasks.TEMPLATES,
            "skills": len(skills.list_skills()),
            "robot": {"follower_port": cfg["follower_port"], "leader_port": cfg["leader_port"],
                      "follower_calibrated": Calibration.load("follower").complete,
                      "leader_calibrated": Calibration.load("leader").complete}}


@app.get("/api/tasks/{task}")
def task_detail(task: str):
    _task_or_404(task)
    tdir = paths.runs_dir(task) / "teacher" / "videos"
    return {"card": _task_card(task), "task": tasks.load_task(task), "scene": tasks.load_scene(task),
            "teacher": tasks.teacher_source(task), "data": data.summary(task), "versions": pipeline.list_versions(task),
            "teacher_eval": _json(paths.runs_dir(task) / "teacher" / "eval.json"),
            "teacher_videos": sorted(p.name for p in tdir.glob("*.mp4")) if tdir.exists() else [],
            "history": tasks.history(task)}


class NewTask(BaseModel):
    name: str
    template: str
    title: str | None = None
    instruction: str | None = None


@app.post("/api/tasks")
def create_task(body: NewTask):
    try:
        spec = tasks.create(body.name, body.template, body.title, body.instruction)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "task": spec}


class DocBody(BaseModel):
    doc: dict


@app.put("/api/tasks/{task}/task")
def put_task(task: str, body: DocBody):
    _task_or_404(task)
    spec = {**body.doc, "name": task}
    errs = tasks.save_task(task, spec)
    if errs:
        raise HTTPException(400, "; ".join(errs))
    return spec


@app.put("/api/tasks/{task}/scene")
def put_scene(task: str, body: DocBody):
    _task_or_404(task)
    errs = tasks.save_scene(task, body.doc)
    if errs:
        raise HTTPException(400, "; ".join(errs))
    return {"ok": True}


class TeacherBody(BaseModel):
    source: str


@app.put("/api/tasks/{task}/teacher")
def put_teacher(task: str, body: TeacherBody):
    _task_or_404(task)
    errs = tasks.save_teacher(task, body.source)
    if errs:
        raise HTTPException(400, "; ".join(errs))
    return {"ok": True}


def _png(arr: np.ndarray) -> Response:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/tasks/{task}/preview.png")
def preview(task: str, seed: int = 0, cam: str = "view"):
    _task_or_404(task)
    try:
        imgs = pipeline.scene_preview(task, seed, cams=("view", "front", "wrist", "top"))
    except Exception as e:
        raise HTTPException(400, f"Scene failed to build: {e}")
    if cam in ("front", "wrist"):
        return _png(np.asarray(Image.fromarray(imgs[cam]).resize((288, 288), Image.NEAREST)))
    return _png(imgs.get(cam, imgs["view"]))


@app.get("/api/tasks/{task}/episodes/{eid}/strip.png")
def episode_strip(task: str, eid: int, cam: str = "front", n: int = 8):
    _task_or_404(task)
    try:
        ep = pipeline.episode_frames(task, eid)
    except KeyError as e:
        raise HTTPException(404, str(e))
    imgs = ep["ep"].get(f"images_{cam}")
    if imgs is None:
        raise HTTPException(404, f"No camera '{cam}' in this episode")
    picks = np.linspace(0, len(imgs) - 1, min(n, len(imgs))).astype(int)
    return _png(np.concatenate([imgs[i] for i in picks], axis=1))


class ClearBody(BaseModel):
    source: str = "all"


@app.post("/api/tasks/{task}/clear-data")
def clear_data(task: str, body: ClearBody):
    _task_or_404(task)
    if jobs.active():
        raise HTTPException(409, "Stop the running job first")
    if body.source == "all":
        data.clear(task)
    else:
        data.delete_source(task, body.source)
    return {"ok": True}


# ----------------------------------------------------------------------- jobs
class JobBody(BaseModel):
    kind: str
    args: dict[str, Any] = {}


@app.post("/api/tasks/{task}/jobs")
def start_job(task: str, body: JobBody):
    _task_or_404(task)
    if body.kind == "agent":
        raise HTTPException(400, "Use /api/agent")
    args = dict(body.args)
    if body.kind == "mission":
        if args.get("steps"):
            args["steps"] = json.dumps(args["steps"])
        elif not _has_key():
            raise HTTPException(400, "Planning a mission needs an Anthropic API key (or give the steps yourself)")
    return _start(body.kind, task, args)


@app.post("/api/robot/jobs")
def start_robot_job(body: JobBody):
    if not body.kind.startswith("robot-"):
        raise HTTPException(400, "Not a robot job")
    task = body.args.pop("task", "") if "task" in body.args else ""
    return _start(body.kind, task, body.args)


@app.get("/api/jobs")
def list_jobs(task: str | None = None, limit: int = 60):
    return jobs.list(task, limit)


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str, since: int = 0):
    j = jobs.jobs.get(job_id)
    if not j:
        raise HTTPException(404)
    return {**j.summary(), "events": j.events[since:], "log": j.log[-80:]}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    if job_id not in jobs.jobs:
        raise HTTPException(404)
    return jobs.cancel(job_id).summary()


@app.post("/api/jobs/{job_id}/inbox")
def job_inbox(job_id: str, body: dict):
    if job_id not in jobs.jobs:
        raise HTTPException(404)
    try:
        jobs.post(job_id, body)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"ok": True}


# ---------------------------------------------------------------------- agent
def _save_upload(raw: bytes) -> str:
    up = paths.WORKSPACE / "uploads"
    up.mkdir(exist_ok=True)
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "That file isn't an image")
    dest = up / f"{time.strftime('%Y%m%d-%H%M%S')}.jpg"
    img.save(dest, quality=90)
    return str(dest)


@app.get("/api/agent/sessions")
def agent_sessions():
    from . import agent
    out = agent.list_sessions()
    active = jobs.active()
    for s in out:
        s["running"] = bool(active and active.kind == "agent" and active.args.get("session") == s["id"])
    return out


@app.get("/api/agent/sessions/{sid}")
def agent_session(sid: str):
    from . import agent
    try:
        s = agent.load_session(sid)
    except KeyError:
        raise HTTPException(404)
    events = []
    for jid in s.get("jobs", []):
        j = jobs.jobs.get(jid)
        if j:
            events += [{**e, "job": jid} for e in j.events if e.get("type") in
                       ("agent", "approval", "approval_result", "error", "result", "log", "progress", "train", "mission")]
    active = jobs.active()
    running = active if active and active.kind == "agent" and active.args.get("session") == sid else None
    return {"id": s["id"], "title": s["title"], "model": s.get("model"), "usage": s.get("usage"), "created": s["created"],
            "jobs": s.get("jobs", []), "running_job": running.id if running else None, "events": events}


@app.post("/api/agent/sessions")
async def agent_new(prompt: str = Form(...), model: str = Form("claude-opus-5-5"), photo: UploadFile | None = File(None)):
    from . import agent
    if not _has_key():
        raise HTTPException(400, "Add an Anthropic API key first")
    if model not in agent.MODELS:
        raise HTTPException(400, f"Unknown model {model}")
    if jobs.active():
        raise HTTPException(409, "Another job is running. Stop it first or wait for it.")
    image = _save_upload(await photo.read()) if photo is not None else None
    s = agent.new_session(prompt.strip().split("\n")[0], model)
    job = _start("agent", "", {"session": s["id"], "prompt": prompt, "image": image})
    s["jobs"].append(job["id"])
    agent.save_session(s)
    return {"session": s["id"], "job": job}


@app.post("/api/agent/sessions/{sid}/message")
async def agent_message(sid: str, prompt: str = Form(...), photo: UploadFile | None = File(None)):
    from . import agent
    try:
        s = agent.load_session(sid)
    except KeyError:
        raise HTTPException(404)
    active = jobs.active()
    if active and active.kind == "agent" and active.args.get("session") == sid:
        jobs.post(active.id, {"cmd": "message", "text": prompt})
        return {"queued": True, "job": active.summary()}
    if not _has_key():
        raise HTTPException(400, "Add an Anthropic API key first")
    if active:
        raise HTTPException(409, "Another job is running. Stop it first or wait for it.")
    image = _save_upload(await photo.read()) if photo is not None else None
    job = _start("agent", "", {"session": sid, "prompt": prompt, "image": image})
    s = agent.load_session(sid)
    s["jobs"].append(job["id"])
    agent.save_session(s)
    return {"queued": False, "job": job}


class KeyBody(BaseModel):
    api_key: str


@app.post("/api/settings/api-key")
def set_key(body: KeyBody):
    """Kept in this server's memory only (passed to agent jobs); never written to disk."""
    k = body.api_key.strip()
    if not k.startswith("sk-ant-"):
        raise HTTPException(400, "That doesn't look like an Anthropic API key")
    jobs.extra_env["ANTHROPIC_API_KEY"] = k
    return {"ok": True}


# --------------------------------------------------------------------- skills
@app.get("/api/skills")
def list_skills():
    return skills.list_skills()


class PromoteBody(BaseModel):
    task: str
    version: int | None = None
    name: str | None = None
    description: str | None = None


@app.post("/api/skills")
def promote(body: PromoteBody):
    _task_or_404(body.task)
    try:
        return skills.promote(body.task, body.version, body.name, body.description)
    except (RuntimeError, ValueError) as e:
        raise HTTPException(400, str(e))


@app.delete("/api/skills/{name}")
def delete_skill(name: str):
    if not skills.delete(name):
        raise HTTPException(404)
    return {"ok": True}


@app.get("/api/missions")
def list_missions():
    return missions.list_missions()


# ---------------------------------------------------------------------- robot
@app.get("/api/robot")
def robot_info():
    from .hardware.so101 import Calibration, list_ports, load_config
    return {"config": load_config(), "ports": list_ports(),
            "calibration": {r: Calibration.load(r).__dict__ | {"complete": Calibration.load(r).complete,
                                                               "missing": Calibration.load(r).missing()}
                            for r in ("follower", "leader")}}


@app.get("/api/robot/cameras")
def robot_cameras():
    from .hardware.cameras import list_cameras
    if jobs.active() and jobs.active().kind.startswith("robot-"):
        raise HTTPException(409, "A robot job is using the cameras")
    try:
        return list_cameras()
    except RuntimeError as e:
        raise HTTPException(400, str(e))


@app.put("/api/robot/config")
def robot_config(body: dict):
    from .hardware.so101 import save_config
    allowed = {"follower_port", "leader_port", "cameras", "max_speed", "control_hz", "camera_size"}
    bad = set(body) - allowed
    if bad:
        raise HTTPException(400, f"Unknown settings: {sorted(bad)}")
    if "max_speed" in body and not (0.1 <= float(body["max_speed"]) <= 3.0):
        raise HTTPException(400, "max_speed must be between 0.1 and 3.0 rad/s")
    return save_config(body)


@app.put("/api/robot/calibration/{role}/sign")
def robot_sign(role: str, body: dict):
    from .hardware.so101 import MOTORS, Calibration
    c = Calibration.load(role)
    j = body.get("joint")
    if j not in MOTORS[:5]:
        raise HTTPException(400, "Unknown joint")
    c.sign[j] = -1 if int(body.get("sign", 1)) < 0 else 1
    c.save()
    return c.__dict__


# ----------------------------------------------------------------- live view
@app.get("/api/live/frame.jpg")
def live_frame():
    f = paths.live_dir() / "frame.jpg"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/live/meta")
def live_meta():
    m = _json(paths.live_dir() / "meta.json") or {}
    active = jobs.active()
    m["active"] = bool(active) and time.time() - m.get("time", 0) < 10
    return m


# ---------------------------------------------------------------- static files
for name in ("runs", "agent", "missions"):
    (paths.WORKSPACE / name).mkdir(parents=True, exist_ok=True)
app.mount("/files/runs", StaticFiles(directory=paths.WORKSPACE / "runs"), name="runs")
app.mount("/files/agent", StaticFiles(directory=paths.WORKSPACE / "agent"), name="agent")
app.mount("/files/missions", StaticFiles(directory=paths.WORKSPACE / "missions"), name="missions")
WEB = paths.ROOT / "web" / "dist"
if WEB.exists():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = WEB / path
        if path and f.is_file():
            return FileResponse(f)
        return FileResponse(WEB / "index.html")
else:
    @app.get("/")
    def no_build():
        return JSONResponse({"msg": "Frontend not built. Run: cd web && npm install && npm run build"})


def main():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("TENSQUARED_PORT", 8765)))


if __name__ == "__main__":
    main()
