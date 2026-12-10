"""Hardware layer tests against an in-memory servo bus (no robot needed).

    .venv/bin/python -m pytest tests -q      (or: .venv/bin/python tests/test_hardware.py)
"""
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("TENSQUARED_WORKSPACE", tempfile.mkdtemp())

from tensquared.hardware import feetech                      # noqa: E402
from tensquared.hardware.so101 import MOTORS, Calibration, SO101Arm  # noqa: E402


def test_packet_roundtrip():
    p = feetech.packet(1, feetech.READ, bytes([56, 2]))
    assert p == bytes([0xFF, 0xFF, 1, 4, 2, 56, 2, (~(1 + 4 + 2 + 56 + 2)) & 0xFF])
    assert feetech.decode(feetech.encode(-300, 2)) == -300
    assert feetech.decode(feetech.encode(3000, 2)) == 3000


def test_bus_read_write_sync():
    port = feetech.FakeServoPort()
    bus = feetech.Bus(port)
    assert bus.scan(range(1, 9)) == [1, 2, 3, 4, 5, 6]
    port.servos[3][56] = 1234
    assert bus.read(3, feetech.PRESENT_POSITION) == 1234
    assert bus.positions([1, 3])[3] == 1234
    bus.torque([1, 2, 3, 4, 5, 6], True)
    bus.goto({1: 1000, 2: 3000})
    assert bus.positions([1, 2]) == {1: 1000, 2: 3000}


def _calibrated():
    c = Calibration(role="follower")
    c.zero = {m: 2048 for m in MOTORS[:5]}
    c.sign = {m: (-1 if m == "elbow_flex" else 1) for m in MOTORS[:5]}
    c.gripper_closed, c.gripper_open = 2000, 2800
    c.range_min = {m: 1000 for m in MOTORS[:5]}
    c.range_max = {m: 3100 for m in MOTORS[:5]}
    return c


def test_calibration_mapping_roundtrip():
    c = _calibrated()
    a = np.array([0.3, -0.5, 1.2, 0.8, -1.0, 0.25])
    raw = c.to_raw(a)
    assert raw["elbow_flex"] < 2048                     # sign -1 flips direction
    back = c.to_state(raw)
    assert np.allclose(back[:5], a[:5], atol=2 * math.pi / 4096)
    assert abs(back[5] - 0.25) < 0.01


def test_arm_send_is_rate_and_table_limited():
    port = feetech.FakeServoPort()
    c = _calibrated()
    arm = SO101Arm(port, c, max_speed=1.0, hz=20)
    arm.torque(True)
    start = arm.read_state()
    far = start.copy()
    far[0] += 1.0                                        # ask for a big jump
    out = arm.send(far)
    assert "speed limit" in out["notes"]
    assert abs(out["sent"][0] - start[0]) <= 0.05 + 1e-6
    # Pointing the gripper into the table is refused (arm holds still).
    from tensquared.sim import robot
    q = robot.ik([0.18, 0.0, 0.02])
    arm.last_target = q.copy()
    down = np.concatenate([q, [1.0]])
    down[1] += 0.04                                      # lean further forward and down
    out = arm.send(down)
    assert robot.fk(out["sent"][:5])[2] >= 0.004 or "table" in out["notes"]


def test_missing_servo_is_reported():
    port = feetech.FakeServoPort(ids=[1, 2, 3, 4, 5])
    try:
        SO101Arm(port, _calibrated())
    except RuntimeError as e:
        assert "found [1, 2, 3, 4, 5]" in str(e)
    else:
        raise AssertionError("expected a RuntimeError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
