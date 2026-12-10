"""Real-robot jobs: digital twin, calibration, leader-arm teleoperation, and deploying a policy.

Each runs as a dashboard job (a subprocess) so only one thing owns the serial port at a
time. Interactive steps (capture a pose, start/stop an episode) arrive through the job's
inbox. `target="sim"` swaps the real arm for the simulator, which is how this code is
exercised without hardware.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import numpy as np
from PIL import Image

from .. import data, paths, pipeline, tasks
from ..inbox import Inbox
from ..sim import robot
from .so101 import MOTORS, Calibration, SO101Arm, load_config

Emit = Callable[[dict[str, Any]], None]


def _live(frame: np.ndarray, meta: dict):
    d = paths.live_dir()
    Image.fromarray(frame).save(d / "frame.tmp.jpg", quality=82)
    os.replace(d / "frame.tmp.jpg", d / "frame.jpg")
    (d / "meta.tmp.json").write_text(json.dumps({**meta, "time": time.time()}))
    os.replace(d / "meta.tmp.json", d / "meta.json")


def _compose(main: np.ndarray, thumbs: list[np.ndarray]) -> np.ndarray:
    """Overview on the left, camera thumbnails stacked on the right."""
    h = main.shape[0]
    if not thumbs:
        return main
    th = h // max(len(thumbs), 2)
    col = [np.asarray(Image.fromarray(t).resize((int(t.shape[1] * th / t.shape[0]), th))) for t in thumbs]
    w = max(c.shape[1] for c in col)
    col = [np.pad(c, ((0, 0), (0, w - c.shape[1]), (0, 0))) for c in col]
    side = np.concatenate(col, 0)
    side = np.pad(side, ((0, h - side.shape[0]), (0, 0), (0, 0)))
    return np.concatenate([main, side], 1)


def _twin(task: str | None):
    """A simulator used only to draw the real arm's pose."""
    from ..sim.env import TensquaredEnv
    t = task or "pick_cube"
    env = TensquaredEnv(tasks.load_task(t), tasks.load_scene(t), render=True)
    env.reset(0)
    # Hide objects: the twin shows the arm, not where real objects are.
    for n, a in env._obj_qadr.items():
        env.data.qpos[a:a + 3] = [0, 0, -1]
    return env


class SimRobot:
    """The simulator behind the same interface as the real robot (for testing without hardware)."""

    is_real = False

    def __init__(self, task: str, seed: int = 0):
        self.env = pipeline.make_env(task)
        self.obs = self.env.reset(seed)
        self.task = task

    def observe(self) -> dict:
        self.obs = self.env.observe()
        return self.obs

    def act(self, a) -> dict:
        self.env.apply(a)
        return {"sent": np.asarray(a), "notes": []}

    def overview(self) -> np.ndarray:
        return _compose(self.env.render_view(480, 360), [self.obs["images"][c] for c in self.env.cameras])

    def close(self):
        self.env.close()


class RealRobot:
    """SO-101 follower + USB cameras, producing the same observations as the simulator."""

    is_real = True

    def __init__(self, task: str, cameras: list[str], image_size: int, instruction: str = "", dry_run: bool = False):
        from .cameras import Camera, square
        self._square = square
        cfg = load_config()
        calib = Calibration.load("follower")
        if not calib.complete:
            raise RuntimeError("The follower arm isn't calibrated: " + ", ".join(calib.missing()))
        if not cfg["follower_port"]:
            raise RuntimeError("Set the follower arm's serial port on the Robot page first")
        self.arm = SO101Arm(cfg["follower_port"], calib, cfg["max_speed"], cfg["control_hz"])
        self.cams = {}
        try:
            for c in cameras:
                if c not in cfg["cameras"]:
                    raise RuntimeError(f"No camera assigned to '{c}' on the Robot page")
                self.cams[c] = Camera(int(cfg["cameras"][c]), *cfg["camera_size"])
        except Exception:
            self.close()
            raise
        self.size = image_size
        self.instruction = instruction
        self.twin = _twin(task)
        if dry_run:
            self.arm.torque(False)          # motors stay limp; commands are computed and logged only
        else:
            self.arm.configure_follower()
            self.arm.torque(True)
        self.state = self.arm.read_state()
        self.frames: dict[str, np.ndarray] = {}

    def observe(self) -> dict:
        self.state = self.arm.read_state()
        self.frames = {c: cam.latest() for c, cam in self.cams.items()}
        return {"images": {c: self._square(f, self.size) for c, f in self.frames.items()},
                "state": self.state, "instruction": self.instruction}

    def act(self, a) -> dict:
        return self.arm.send(a)

    def overview(self) -> np.ndarray:
        self.twin.set_robot_state(self.state)
        thumbs = [np.asarray(Image.fromarray(f).resize((240, 180))) for f in self.frames.values()]
        return _compose(self.twin.render_view(480, 360), thumbs)

    def close(self):
        for cam in getattr(self, "cams", {}).values():
            cam.close()
        if hasattr(self, "arm"):
            self.arm.close()


# ------------------------------------------------------------------- jobs
def mirror(emit: Emit, role: str = "follower", task: str | None = None):
    """Show the arm's live pose on the simulated twin. Torque is off so you can move it by hand."""
    cfg = load_config()
    calib = Calibration.load(role)
    port = cfg[f"{role}_port"]
    if not port:
        raise RuntimeError(f"Set the {role} arm's serial port first")
    arm = SO101Arm(port, calib, cfg["max_speed"], cfg["control_hz"])
    arm.torque(False)
    twin = _twin(task)
    emit({"type": "log", "msg": f"Mirroring the {role} arm. Move it by hand; the twin should follow."})
    try:
        t_emit = 0.0
        while not pipeline.should_stop():
            raw = arm.read_raw()
            state = calib.to_state(raw) if calib.complete else None
            if state is not None:
                twin.set_robot_state(state)
            _live(twin.render_view(480, 360), {"label": f"Digital twin ({role})", "episode": 0, "step": 0})
            if time.time() - t_emit > 0.25:
                emit({"type": "robot", "raw": raw, "state": None if state is None else [round(float(v), 3) for v in state],
                      "grip_pos": None if state is None else [round(float(v), 3) for v in robot.fk(state)]})
                t_emit = time.time()
            time.sleep(1 / 30)
    finally:
        arm.close()
        twin.close()


def calibrate(emit: Emit, role: str = "follower"):
    """Interactive calibration. Commands (inbox): capture_zero, gripper_closed, gripper_open,
    set_sign {joint, sign}, reset_range, save."""
    cfg = load_config()
    port = cfg[f"{role}_port"]
    if not port:
        raise RuntimeError(f"Set the {role} arm's serial port first")
    calib = Calibration.load(role)
    calib.role = role
    arm = SO101Arm(port, calib)
    arm.torque(False)
    inbox = Inbox()
    lo: dict[str, int] = {}
    hi: dict[str, int] = {}
    emit({"type": "log", "msg": "Torque is off. Follow the steps on the Robot page."})
    try:
        t_emit = 0.0
        while not pipeline.should_stop():
            raw = arm.read_raw()
            for m, v in raw.items():
                lo[m] = min(lo.get(m, v), v)
                hi[m] = max(hi.get(m, v), v)
            for msg in inbox.read():
                cmd = msg.get("cmd")
                if cmd == "capture_zero":
                    calib.zero = {m: raw[m] for m in MOTORS[:5]}
                    emit({"type": "log", "msg": "Captured the reference pose"})
                elif cmd == "gripper_closed":
                    calib.gripper_closed = raw["gripper"]
                    emit({"type": "log", "msg": "Captured gripper closed"})
                elif cmd == "gripper_open":
                    calib.gripper_open = raw["gripper"]
                    emit({"type": "log", "msg": "Captured gripper open"})
                elif cmd == "set_sign" and msg.get("joint") in MOTORS[:5]:
                    calib.sign[msg["joint"]] = -1 if int(msg.get("sign", 1)) < 0 else 1
                elif cmd == "reset_range":
                    lo, hi = dict(raw), dict(raw)
                elif cmd == "save":
                    calib.range_min = {m: lo[m] for m in MOTORS[:5]}
                    calib.range_max = {m: hi[m] for m in MOTORS[:5]}
                    calib.save()
                    emit({"type": "result", "stage": "calibrate", "role": role, "complete": calib.complete,
                          "missing": calib.missing()})
            if time.time() - t_emit > 0.2:
                emit({"type": "calib", "raw": raw, "min": lo, "max": hi, "zero": calib.zero, "sign": calib.sign,
                      "gripper_closed": calib.gripper_closed, "gripper_open": calib.gripper_open,
                      "state": [round(float(v), 3) for v in calib.to_state(raw)] if calib.complete else None})
                t_emit = time.time()
            time.sleep(1 / 30)
    finally:
        arm.close()


def teleop(emit: Emit, task: str, instruction: str | None = None, max_seconds: float = 30.0):
    """Drive the follower with the leader arm and record episodes into the task's dataset.

    Commands (inbox): start, stop {success: bool}, discard.
    """
    spec = tasks.load_task(task)
    cfg = load_config()
    hz = int(spec.get("control_hz", 20))
    leader_cal = Calibration.load("leader")
    if not leader_cal.complete:
        raise RuntimeError("The leader arm isn't calibrated: " + ", ".join(leader_cal.missing()))
    if not cfg["leader_port"]:
        raise RuntimeError("Set the leader arm's serial port first")
    instr = instruction or spec["instruction"]
    if "{" in instr:
        raise RuntimeError("This task's instruction has variables; give the exact instruction for these episodes")
    robot_ = RealRobot(task, spec.get("cameras", ["front", "wrist"]), int(spec.get("image_size", 96)), instr)
    leader = SO101Arm(cfg["leader_port"], leader_cal)
    leader.torque(False)
    inbox = Inbox()
    recording, frames, t_start, saved = False, None, 0.0, 0
    emit({"type": "log", "msg": "Teleoperation running. Move the leader arm; press Start to record."})
    try:
        while not pipeline.should_stop():
            t0 = time.time()
            obs = robot_.observe()
            target = leader.read_state()
            msgs = inbox.read()
            if recording and time.time() - t_start > max_seconds:
                msgs.append({"cmd": "stop", "success": True})          # episode length limit
            for msg in msgs:
                if msg.get("cmd") == "start" and not recording:
                    recording, t_start = True, time.time()
                    frames = {"images": {c: [] for c in obs["images"]}, "state": [], "action": []}
                    emit({"type": "log", "msg": "Recording"})
                elif msg.get("cmd") in ("stop", "discard") and recording:
                    recording = False
                    if msg["cmd"] == "stop" and frames and frames["state"]:
                        data.save_episode(task, frames, {"source": "real", "round": 0, "seed": None,
                                                         "success": bool(msg.get("success", True)), "instruction": instr})
                        saved += 1
                        emit({"type": "progress", "stage": "real demos", "done": saved, "total": saved})
                    else:
                        emit({"type": "log", "msg": "Discarded"})
            if recording:
                for c, img in obs["images"].items():
                    frames["images"][c].append(img)
                frames["state"].append(obs["state"])
                frames["action"].append(target)
            robot_.act(target)
            _live(robot_.overview(), {"label": "Teleoperation" + (" · recording" if recording else ""), "episode": saved, "step": 0})
            time.sleep(max(0.0, 1 / hz - (time.time() - t0)))
    finally:
        leader.close()
        robot_.close()
    emit({"type": "result", "stage": "teleop", "saved": saved})


def deploy(emit: Emit, task: str, version: int | None = None, seconds: float = 20.0, dry_run: bool = False,
           instruction: str | None = None, target: str = "real", seed: int = 0) -> dict:
    """Run a trained policy on the robot (or the simulator with target='sim')."""
    spec = tasks.load_task(task)
    hz = int(spec.get("control_hz", 20))
    version, run_dir, policy = pipeline.load_policy(task, version)
    instr = instruction or spec["instruction"]
    if getattr(policy, "needs_privileged", False) and target != "sim":
        raise RuntimeError(f"{task} v{version} is the LLM controller: on the real arm it runs with camera perception "
                           "through `cli robot-llm` (dry run by default), not deploy. Use target 'sim' here.")
    if target == "sim":
        rb: Any = SimRobot(task, seed)
        if instruction:
            rb.env.instruction = instruction
    else:
        if "{" in instr:
            raise RuntimeError("This skill's instruction has variables; say which one to run (e.g. which colour)")
        rb = RealRobot(task, spec.get("cameras", ["front", "wrist"]), int(spec.get("image_size", 96)), instr, dry_run)
    label = f"{'Dry run' if dry_run else 'Running'} {task} v{version} on the {'real robot' if rb.is_real else 'simulator'}"
    emit({"type": "log", "msg": label + f" for up to {seconds:.0f} s"})
    video, notes_count, steps = [], {}, 0
    policy.reset()
    try:
        t_end = time.time() + seconds
        max_steps = int(seconds * hz)   # the simulator runs faster than real time, so budget it in control steps
        while not pipeline.should_stop() and (time.time() < t_end if rb.is_real else steps < max_steps):
            t0 = time.time()
            obs = rb.observe()
            a = policy.act(pipeline.policy_obs(policy, obs, None if rb.is_real else rb.env.privileged()))
            if dry_run:
                info = {"notes": ["dry run"]}
                if rb.is_real:   # same safety filtering as a live run, but nothing is written to the servos
                    info = rb.arm.send(a, write=False)
                    info["notes"] = info["notes"] + ["dry run"]
                    rb.twin.set_robot_state(np.asarray(info["sent"], dtype=np.float32))
            else:
                info = rb.act(a)
            for n in info["notes"]:
                notes_count[n] = notes_count.get(n, 0) + 1
            frame = rb.overview() if not (dry_run and rb.is_real) else _compose(rb.twin.render_view(480, 360), [])
            video.append(frame[:, :480])
            _live(frame, {"label": label, "episode": 0, "step": steps})
            steps += 1
            if steps % 10 == 0:
                done = seconds - max(0, t_end - time.time()) if rb.is_real else steps / hz
                emit({"type": "progress", "stage": "deploy", "done": int(done), "total": int(seconds)})
            if not rb.is_real:
                s = rb.env.privileged()
                from ..sim import goals
                if rb.env.goal and goals.satisfied(s, rb.env.goal):
                    emit({"type": "log", "msg": "Goal reached in simulation"})
                    break
            else:
                time.sleep(max(0.0, 1 / hz - (time.time() - t0)))
    finally:
        rb.close()
    out = paths.runs_dir(task) / f"v{version}" / "deployments"
    name = time.strftime("%Y%m%d-%H%M%S") + ("-dry" if dry_run else "") + ("-sim" if not rb.is_real else "") + ".mp4"
    if video:
        pipeline.save_video(video, out / name, fps=hz)
    res = {"version": version, "steps": steps, "safety_interventions": notes_count, "video": f"v{version}/deployments/{name}"}
    emit({"type": "result", "stage": "deploy", **res})
    return res
