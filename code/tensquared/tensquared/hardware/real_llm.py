"""The LLM controller (move_to / open_gripper / close_gripper) on the real SO-101, with camera perception.

    python -m tensquared.cli robot-llm --llm-task place --url http://localhost:11434/v1 --model <name>

Dry run is the default: the whole loop runs (camera, perception, model, IK, the safety guard and the
real servo driver reading joint angles) but torque stays OFF and no goal position is written. The
intended commands go to a JSONL log, and the arm's reported pose follows the commands virtually so
the model sees its moves "happen". Without a serial port (--no-arm 1) a virtual arm is used, so
perception and the model can be tested with only a camera.

A live run needs --real 1, a calibrated follower arm and calibrated perception, and the person's go
ahead: every real-arm run needs their approval.

The state dict handed to the policy has the same keys as the simulator's privileged state, so the
model reads exactly the text it reads in sim (LLMToolPolicy.describe). Everything here is in
tensquared's robot frame (origin on the pan axis); the policy converts to and from the frame the model
was trained in (llm_tools.MODEL_FRAME: 3.88 cm further forward), overridable with "llm_frame" in
workspace/robot/config.json:
  grip_pos   forward kinematics of the measured (or, in a dry run, commanded) joints
  objects    {"block": {"pos"}} from perception; while held, the point between the jaws
  fixtures   {"target": {"pos"}} from perception
  holding    real: commanded closed and the jaws stopped open (something between them);
             dry run: closed while the fingertips were at the block
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import numpy as np

from .. import paths, pipeline
from ..sim import robot
from .perception import PerceptionConfig, Perceiver, annotate
from .safety import FINGERTIP_BELOW_GRIP, SafetyGuard, SafetyLimits

Emit = Callable[[dict[str, Any]], None]
HOLD_MIN_OPENING = 0.08        # measured opening (0..1) above which a closed gripper is holding something
REST_POSE = robot.HOME         # where the virtual arm starts


class VirtualArm:
    """Stands in for SO101Arm in a dry run without a serial port: same safety guard, no hardware."""

    is_virtual = True

    def __init__(self, limits: SafetyLimits, hz: int):
        self.guard = SafetyGuard(limits, robot.JOINT_RANGE.copy(), hz)
        self.last_target = np.array(REST_POSE, float)
        self.last_grip = 1.0

    def read_state(self) -> np.ndarray:
        return np.array([*self.last_target, self.last_grip], np.float32)

    def send(self, action, write: bool = True) -> dict:
        a, notes = self.guard.filter(action, self.last_target, self.last_grip)
        self.last_target, self.last_grip = a[:5].copy(), float(a[5])
        return {"sent": a, "notes": notes}

    def torque(self, on: bool):
        pass

    def close(self):
        pass


class RealScene:
    """Builds the policy's state dict from perception and joint readings."""

    def __init__(self, perceiver: Perceiver, virtual: bool, guard: SafetyGuard):
        self.p, self.virtual, self.guard = perceiver, virtual, guard
        self.held = False
        self.obj_override: np.ndarray | None = None   # dry run: where the virtual block was put down

    def state(self, q6: np.ndarray, cmd_closed: bool, now: float) -> dict:
        grip = self.guard.grip_pos(q6[:5])                        # metres, grip site (real heights)
        tip_cm = grip * 100 - np.array([0, 0, FINGERTIP_BELOW_GRIP * 100])
        obj = self.obj_override if self.obj_override is not None else self.p.estimate("object", now)
        if obj is None:
            obj = self.p.last_seen("object")
        tgt = self.p.estimate("target", now)
        if tgt is None:
            tgt = self.p.last_seen("target")
        was_held = self.held
        if not cmd_closed:
            self.held = False
        elif self.virtual:
            if not was_held and obj is not None:
                self.held = bool(np.hypot(*(obj[:2] - tip_cm[:2])) < 2.0 and abs(obj[2] - tip_cm[2]) < 2.5)
        else:
            self.held = float(q6[5]) > HOLD_MIN_OPENING
        if self.held:
            obj = tip_cm + np.array([0, 0, 0.5])                 # the block sits between the jaws
        if self.virtual and was_held and not self.held:
            self.obj_override = np.array([tip_cm[0], tip_cm[1], self.p.cfg.object_height_cm / 2])
            obj = self.obj_override
        if obj is None:
            raise RuntimeError("The block isn't visible to the camera. Check `perception_tool check`.")
        s = {"arm_q": np.asarray(q6[:5], float), "gripper": float(q6[5]), "grip_pos": grip,
             "objects": {"block": {"pos": np.asarray(obj, float) / 100}}, "fixtures": {},
             "goal": {"object": "block", "fixture": "target" if tgt is not None else None},
             "holding": self.held}
        if tgt is not None:
            s["fixtures"]["target"] = {"pos": np.asarray(tgt, float) / 100}
        return s


def run(emit: Emit, llm_task: str = "place", seconds: float = 90.0, dry_run: bool = True, no_arm: bool = False,
        url: str | None = None, model: str | None = None, mode: str | None = None, hz: int = 20,
        camera=None, arm=None) -> dict:
    """Run the LLM controller on the real setup. `camera` / `arm` can be injected (tests)."""
    from ..policies.llm_tools import DEFAULTS, LLMToolPolicy
    from .so101 import Calibration, SO101Arm, load_config

    if not dry_run and no_arm:
        raise RuntimeError("A live run needs the arm (no_arm is for dry runs only)")
    pcfg = PerceptionConfig.load()
    perceiver = Perceiver(pcfg)
    limits = SafetyLimits.load()
    rcfg = load_config()
    if not dry_run and limits.z_offset_cm == 0.0:
        # tensquared's simplified arm puts the fingertips about 4 cm higher than an SO-101 really has them
        # (shoulder 10.0 vs 11.66 cm up, wrist-to-fingertip 10.5 vs 16.3 cm), so an unmeasured offset
        # drives the jaws into the table.
        raise RuntimeError("Measure the height offset first: cli robot-touch-table (expect about -4 cm on an SO-101)")

    if arm is None:
        if no_arm:
            arm = VirtualArm(limits, hz)
        else:
            calib = Calibration.load("follower")
            if not calib.complete:
                raise RuntimeError("The follower arm isn't calibrated: " + ", ".join(calib.missing()))
            if not rcfg["follower_port"]:
                raise RuntimeError("Set the follower arm's serial port first (Robot page)")
            arm = SO101Arm(rcfg["follower_port"], calib, rcfg["max_speed"], hz, limits)
    virtual = getattr(arm, "is_virtual", False)
    if camera is None:
        from .cameras import Camera
        camera = Camera(int(pcfg.camera), *pcfg.size)

    cfg = {**DEFAULTS, "llm_task": llm_task}
    cfg["url"] = url or os.environ.get("TENSQUARED_LLM_URL", cfg["url"])
    cfg["model"] = model or os.environ.get("TENSQUARED_LLM_MODEL", cfg["model"])
    cfg["mode"] = mode or os.environ.get("TENSQUARED_LLM_MODE", cfg["mode"])
    cfg["frame"] = {**cfg["frame"], **(rcfg.get("llm_frame") or {})}
    policy = LLMToolPolicy(cfg, hz, safety=arm.guard)
    scene = RealScene(perceiver, virtual or dry_run, arm.guard)

    stamp = time.strftime("%Y%m%d-%H%M%S") + ("-dry" if dry_run else "-live")
    out_dir = paths.robot_dir() / "llm_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{stamp}.jsonl"
    log = log_path.open("w")

    def write(rec):
        log.write(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)) + "\n")

    label = f"{'Dry run' if dry_run else 'LIVE'}: LLM controller ({llm_task}) on the {'virtual' if virtual else 'real'} arm"
    emit({"type": "log", "msg": label + (" · torque off, nothing is sent to the motors" if dry_run else "")})
    write({"event": "start", "dry_run": dry_run, "virtual_arm": virtual, "llm": {k: cfg[k] for k in ("mode", "url", "model", "llm_task", "frame")},
           "limits": limits.__dict__, "perception_rms_cm": pcfg.calib_rms_cm})

    if not virtual:
        if dry_run:
            arm.torque(False)
        else:
            arm.configure_follower()
            arm.torque(True)

    notes_count: dict[str, int] = {}
    video, steps, stop_reason = [], 0, "time limit"
    n_msgs = 0
    t_end = time.time() + seconds
    try:
        # Let perception see a few frames before the first model call.
        for _ in range(10):
            perceiver.update(camera.latest())
            time.sleep(1 / hz)
        while not pipeline.should_stop():
            t0 = time.time()
            if t0 > t_end:
                break
            frame = camera.latest()
            dets = perceiver.update(frame, t0)
            measured = arm.read_state()
            # In a dry run the arm doesn't move, so the commanded pose stands in for the measured one.
            q6 = np.array([*arm.last_target, arm.last_grip]) if dry_run and arm.last_target is not None else measured
            cmd_closed = policy.cmd is not None and policy.cmd[5] < 0.5
            s = scene.state(np.asarray(q6, float), cmd_closed, t0)
            a = policy.act({"privileged": s})
            for m in policy.messages[n_msgs:]:
                rec = {"event": "message", "role": m["role"], "content": m["content"]}
                if m["role"] == "assistant" and policy.turn_times:
                    rec["latency_s"] = round(policy.turn_times[-1], 3)
                    emit({"type": "log", "msg": f"model turn {len(policy.turn_times)}: {policy.turn_times[-1]:.2f} s"})
                write(rec)
            n_msgs = len(policy.messages)
            if policy.finished and not policy.traj:
                stop_reason = "model finished" if policy.n_actions < cfg["max_actions"] else "action budget"
                break
            info = arm.send(a, write=not dry_run)
            for n in info["notes"]:
                notes_count[n] = notes_count.get(n, 0) + 1
            write({"event": "step", "t": round(t0, 3), "step": steps, "requested": a, "sent": info["sent"],
                   "measured": measured, "notes": info["notes"],
                   "tip_cm": arm.guard.fingertip_cm(info["sent"][:5]).round(2),
                   "block_cm": None if dets["object"] is None else dets["object"]["cm"],
                   "target_cm": None if dets["target"] is None else dets["target"]["cm"], "holding": s["holding"]})
            if not (dry_run or virtual) and not arm.guard.tracking_ok(info["sent"], measured, t0):
                stop_reason = "tracking error: the arm isn't following (stall or collision); holding where it is"
                arm.last_target, arm.last_grip = np.asarray(measured[:5], float), float(measured[5])
                arm.send(measured)
                break
            img = annotate(frame, dets, [label, f"step {steps}  actions {policy.n_actions}  "
                                                f"holding {'yes' if s['holding'] else 'no'}"])
            video.append(img)
            from .runtime import _live
            _live(img, {"label": label, "episode": 0, "step": steps})
            steps += 1
            time.sleep(max(0.0, 1 / hz - (time.time() - t0)))
    finally:
        camera.close()
        arm.close()
        tt = policy.turn_times
        # Perceived outcome for 'place': block resting near the target and not held.
        perceived_success = None
        obj, tgt = perceiver.estimate("object"), perceiver.estimate("target")
        if llm_task == "place" and obj is not None and tgt is not None and not dry_run:
            perceived_success = bool(np.hypot(*(obj[:2] - tgt[:2])) < 3.0 and not scene.held)
        res = {"steps": steps, "stop_reason": stop_reason, "dry_run": dry_run, "virtual_arm": virtual,
               "model_turns": len(tt), "time_per_turn_s": round(float(np.mean(tt)), 3) if tt else None,
               "time_per_turn_median_s": round(float(np.median(tt)), 3) if tt else None,
               "tool_calls": policy.n_actions, "invalid_calls": policy.n_invalid,
               "safety_interventions": notes_count, "perceived_success": perceived_success,
               "log": str(log_path)}
        write({"event": "result", **res})
        log.close()
    if video:
        pipeline.save_video(video, log_path.with_suffix(".mp4"), fps=hz)
        res["video"] = str(log_path.with_suffix(".mp4"))
    emit({"type": "result", "stage": "robot-llm", **res})
    return res


def touch_table(emit: Emit, touches: int = 3, ask=input) -> float:
    """Measure the real arm's height offset against the sim model (SO-100 and SO-101 alike).

    Torque is off. Each time, lower the arm by hand until both fingertips rest on the table with the
    gripper pointing straight down, then press Enter. The sim's forward kinematics should put the
    fingertips at z = 0; whatever it says instead is the offset, saved to safety.json as z_offset_cm.
    """
    import json as _json
    from dataclasses import asdict
    from .so101 import Calibration, SO101Arm, load_config
    rcfg, calib = load_config(), Calibration.load("follower")
    if not calib.complete:
        raise RuntimeError("Calibrate the follower arm first: " + ", ".join(calib.missing()))
    if not rcfg["follower_port"]:
        raise RuntimeError("Set the follower arm's serial port first (Robot page)")
    arm = SO101Arm(rcfg["follower_port"], calib)
    arm.torque(False)
    zs = []
    try:
        for k in range(touches):
            ask(f"[{k + 1}/{touches}] Fingertips on the table, gripper straight down, at a different spot each time. "
                "Press Enter.")
            q = arm.read_state()
            tilt = float(np.sum(q[1:4]) - np.pi)            # 0 when the hand points straight down
            tip = robot.fk(q[:5])[2] * 100 - FINGERTIP_BELOW_GRIP * 100
            zs.append(tip)
            emit({"type": "log", "msg": f"model fingertip z {tip:.2f} cm (hand tilt {np.degrees(tilt):.0f} deg)"})
    finally:
        arm.close()
    offset = -float(np.mean(zs))
    spread = float(np.ptp(zs))
    if abs(offset) > 7 or spread > 1.5:            # an SO-101 should measure about -4.2 cm
        raise RuntimeError(f"Offset {offset:.2f} cm, spread {spread:.2f} cm between touches: too large. Check the "
                           "calibration's reference pose and joint signs (digital twin), then try again.")
    lim = SafetyLimits.load()
    lim.z_offset_cm = round(offset, 2)
    SafetyLimits.path().write_text(_json.dumps(asdict(lim), indent=2))
    emit({"type": "result", "stage": "robot-touch-table", "z_offset_cm": lim.z_offset_cm, "spread_cm": round(spread, 2)})
    return lim.z_offset_cm
