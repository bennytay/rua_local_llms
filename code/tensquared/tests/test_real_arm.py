"""Real-arm readiness without hardware: perception on synthetic frames, the safety guard, and dry runs
of the LLM controller through the real servo driver (fake bus) and a fake camera.

    .venv/bin/python tests/test_real_arm.py
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("TENSQUARED_WORKSPACE", tempfile.mkdtemp())
os.environ["TENSQUARED_LLM_MODE"] = "scripted"

import cv2                                                                  # noqa: E402

from tensquared.hardware import feetech                                     # noqa: E402
from tensquared.hardware.perception import (MAT_POINTS, PerceptionConfig, Perceiver,  # noqa: E402
                                            find_blob, fit_homography, pixel_to_table)
from tensquared.hardware.safety import SafetyGuard, SafetyLimits            # noqa: E402
from tensquared.hardware.so101 import MOTORS, Calibration, SO101Arm         # noqa: E402

# A camera looking at the table at an angle: table cm -> pixel.
H_TRUE = cv2.getPerspectiveTransform(np.float32([[8, 15], [8, -15], [35, 15], [35, -15]]),
                                     np.float32([[100, 460], [540, 460], [200, 40], [440, 40]])).astype(float)
OBJ, TGT = np.array([18.0, -5.0]), np.array([20.0, 8.0])


def to_px(xy):
    p = H_TRUE @ np.array([xy[0], xy[1], 1.0])
    return p[:2] / p[2]


def scene(obj=OBJ, tgt=TGT) -> np.ndarray:
    img = np.full((480, 640, 3), (170, 160, 150), np.uint8)               # grey-brown desk
    u, v = to_px(tgt)
    cv2.circle(img, (int(u), int(v)), 22, (40, 180, 60), -1)              # green paper target
    if obj is not None:
        u, v = to_px(obj)
        cv2.rectangle(img, (int(u) - 11, int(v) - 11), (int(u) + 11, int(v) + 11), (210, 30, 30), -1)   # red block
    return img


class FakeCamera:
    def __init__(self, frame):
        self.frame = frame

    def latest(self):
        return self.frame.copy()

    def close(self):
        pass


def _calibrate_perception() -> PerceptionConfig:
    cfg = PerceptionConfig()
    px = [find_blob(scene(np.array(p), tgt=np.array([60.0, 60.0])), cfg.object_color)["px"] for p in MAT_POINTS]
    H, err, rms = fit_homography(px, MAT_POINTS)
    cfg.homography, cfg.calib_rms_cm = H.tolist(), rms
    cfg.save()
    return cfg


def test_perception_calibration_and_text():
    cfg = _calibrate_perception()
    assert cfg.calib_rms_cm < 0.2, cfg.calib_rms_cm
    per = Perceiver(cfg)
    for _ in range(3):
        per.update(scene(), now=0.0)
    obj, tgt = per.estimate("object", now=0.1), per.estimate("target", now=0.1)
    assert np.linalg.norm(obj[:2] - OBJ) < 0.4, obj
    assert abs(obj[2] - 1.5) < 1e-6                                       # half the block height
    assert np.linalg.norm(tgt[:2] - TGT) < 0.4, tgt
    assert per.estimate("object", now=5.0) is None                         # stale -> not reported
    print(f"  block at {obj.round(2)}, target at {tgt.round(2)} (rms {cfg.calib_rms_cm:.3f} cm)")


def test_safety_guard():
    g = SafetyGuard(SafetyLimits(), hz=20)
    p, notes = g.clamp_target([60.0, 0.0, -5.0])
    assert notes and p[0] <= 32.0 + 1e-6 and p[2] >= 1.3 - 1e-6           # grip site >= floor + 1 cm
    p, notes = g.clamp_target([18.0, 0.0, 6.0])
    assert not notes and np.allclose(p, [18, 0, 6])
    from tensquared.sim import robot
    ref = robot.ik([0.18, 0.0, 0.0135])                                    # fingertips 3.5 mm up
    down = robot.ik([0.18, 0.0, 0.006])                                    # fingertips 4 mm under the table
    a, notes = g.filter([*down, 1.0], ref, 1.0)
    assert "table" in notes and np.allclose(a[:5], ref)
    a, notes = g.filter([*(ref + 0.5), 1.0], ref, 1.0)
    assert "speed limit" in notes and np.max(np.abs(a[:5] - ref)) <= 1.0 / 20 + 1e-9
    g2 = SafetyGuard(SafetyLimits(gripper_range=(0.0, 0.8)), hz=20)
    a, notes = g2.filter([*ref, 1.0], ref, 0.8)
    assert "gripper limit" in notes and a[5] == 0.8
    a, notes = g.filter([*ref, 0.0], ref, 1.0)
    assert abs(a[5] - 0.9) < 1e-9                                          # gripper speed cap
    out = robot.ik([0.05, 0.26, 0.08])                                     # y beyond the 25 cm box edge
    assert out is not None
    near = robot.ik([0.05, 0.248, 0.08])
    a, notes = g.filter([*out, 1.0], near, 1.0)
    assert "workspace" in notes
    assert g.tracking_ok(ref, ref, 0.0)
    assert g.tracking_ok(ref, ref + 0.5, 1.0) and not g.tracking_ok(ref, ref + 0.5, 2.5)
    try:
        g.filter([np.nan] * 6, ref)
    except ValueError:
        pass
    else:
        raise AssertionError("NaN must be refused")


def _wide_calibration():
    c = Calibration(role="follower")
    c.zero = {m: 2048 for m in MOTORS[:5]}
    c.gripper_closed, c.gripper_open = 2000, 2800
    c.range_min = {m: 0 for m in MOTORS[:5]}
    c.range_max = {m: 4095 for m in MOTORS[:5]}
    return c


def _run(arm):
    from tensquared.hardware import real_llm
    _calibrate_perception()
    events = []
    res = real_llm.run(events.append, "place", seconds=60, dry_run=True, camera=FakeCamera(scene()), arm=arm)
    rows = [json.loads(line) for line in open(res["log"])]
    return res, rows


def test_dry_run_real_driver_writes_nothing():
    port = feetech.FakeServoPort()
    arm = SO101Arm(port, _wide_calibration(), max_speed=1.2, hz=20)
    res, rows = _run(arm)
    assert res["stop_reason"] == "model finished", res
    assert all(s[feetech.TORQUE_ENABLE[0]] == 0 for s in port.servos.values()), "torque must stay off"
    assert all(s[feetech.GOAL_POSITION[0]] == 2048 for s in port.servos.values()), "no goal may be written"
    steps = [r for r in rows if r["event"] == "step"]
    tools = [r["content"] for r in rows if r["event"] == "message" and r["role"] == "tool"]
    first_user = next(r["content"] for r in rows if r["event"] == "message" and r["role"] == "user")
    # The block is 18 cm in front of the pan axis; the model's frame starts 3.88 cm behind it.
    assert "red cube position: (x=21.9" in first_user or "red cube position: (x=21.8" in first_user, first_user
    assert "green target position:" in first_user
    assert any("holding cube: yes" in t for t in tools)
    assert len(steps) > 50 and all(min(r["tip_cm"][2], 99) >= 0.3 - 1e-6 for r in steps)
    print(f"  {len(steps)} logged commands, {res['model_turns']} model turns, safety {res['safety_interventions']}")


def test_dry_run_without_arm():
    from tensquared.hardware.real_llm import VirtualArm
    res, rows = _run(VirtualArm(SafetyLimits.load(), 20))
    assert res["stop_reason"] == "model finished" and res["tool_calls"] == 8, res
    assert res["time_per_turn_s"] is not None
    assert not res["safety_interventions"].get("speed limit"), res   # plans respect the speed cap
    last = [r["content"] for r in rows if r["event"] == "message" and r["role"] == "tool"][-1]
    assert "holding cube: no" in last
    print("  final state:", last.replace("\n", " | "))


def test_height_offset_round_trip():
    """A real arm whose fingertips sit 1.8 cm higher than the sim model says (e.g. a taller shoulder)."""
    from tensquared.sim import robot
    g = SafetyGuard(SafetyLimits(z_offset_cm=1.8), hz=20)
    want = np.array([0.18, -0.05, 0.015])                                # grip site, real frame (m)
    q = robot.ik(g.ik_target(want))
    assert np.allclose(g.grip_pos(q), want, atol=1e-6)
    assert abs(g.fingertip_cm(q)[2] - 0.5) < 1e-6                        # fingertips 5 mm above the table
    # The same joint angles without the correction would put the real fingertips 1.8 cm higher than reported.
    assert abs(SafetyGuard(SafetyLimits(), hz=20).fingertip_cm(q)[2] - (0.5 - 1.8)) < 1e-6


def test_model_frame_round_trip():
    """move_to points (training frame) -> robot grip site -> the gripper position the model reads back."""
    from tensquared.policies.llm_tools import ModelFrame
    for lat in (0.0, 1.18):
        f = ModelFrame({"tcp_lateral_cm": lat})
        for t in ([0.25, 0.0, 0.015], [0.20, 0.10, 0.03], [0.16, -0.12, 0.08]):
            g = f.grip_target(t)
            assert np.allclose(f.gripper(g), t, atol=1e-6), (t, g, f.gripper(g))
    g = ModelFrame().grip_target([0.25, 0.0, 0.015])
    assert np.allclose(g, [0.2112, 0.0, 0.0209], atol=1e-6), g       # 3.88 cm forward, 0.59 cm up


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
