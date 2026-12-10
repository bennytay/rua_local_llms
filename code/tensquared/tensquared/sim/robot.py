"""The arm: an SO-101-style 5-DoF arm with a gripper, its MJCF, and inverse kinematics.

Joint names and order match LeRobot's SO-101 follower, so simulated and real data line up:
    shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper

Conventions used everywhere (sim, datasets, policies, the real-robot driver):
    state  (6,) = 5 arm joint angles in radians + gripper opening (0 closed .. 1 open)
    action (6,) = 5 absolute joint targets in radians + gripper command (0 closed .. 1 open)

Sim joint zero is "link pointing straight up"; the real robot is mapped onto this
convention by its calibration (tensquared/hardware/calibration.py).

Link lengths approximate the SO-101. The gripper is modelled as two parallel jaws
(the real one has a fixed and a moving jaw); the gripper command means the same
thing on both: how far open the jaws are.
"""
from __future__ import annotations

import math

import numpy as np

# Geometry (metres)
BASE_Z = 0.100          # shoulder_lift axis height above the table
SHOULDER_OFF = 0.030    # shoulder_lift axis sits this far forward of the pan axis
L_UPPER = 0.116         # shoulder_lift -> elbow_flex
L_FORE = 0.135          # elbow_flex -> wrist_flex
L_HAND = 0.095          # wrist_flex -> grip site (1 cm above the fingertips)
FINGER_OPEN = 0.028     # per-jaw travel; fully open gap is 5.6 cm
FINGER_TIP = 0.105      # fingertip distance from wrist_flex

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
FINGER_JOINTS = ["jaw_l", "jaw_r"]
JOINT_NAMES = ARM_JOINTS + ["gripper"]
STATE_DIM = 6
ACTION_DIM = 6

JOINT_RANGE = np.array([[-1.92, 1.92], [-1.80, 1.80], [-0.30, 3.00], [-2.00, 2.30], [-2.90, 2.90]])

REACH_MIN, REACH_MAX = 0.09, 0.25   # comfortable top-down grasp radius on the table


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def ik(target, roll: float = 0.0, pitch: float = 0.0) -> np.ndarray | None:
    """Joint angles that put the grip site at `target` (x, y, z in metres).

    pitch: tilt of the hand away from vertical, outward from the base (0 = pointing
    straight down, which is what grasping from above uses). roll: wrist roll.
    Returns the 5 arm joint angles, or None if out of reach or outside joint limits.
    """
    x, y, z = float(target[0]), float(target[1]), float(target[2])
    pan = math.atan2(y, x)
    r = math.hypot(x, y)
    rw = r - SHOULDER_OFF - L_HAND * math.sin(pitch)
    hw = z + L_HAND * math.cos(pitch) - BASE_Z
    d2 = rw * rw + hw * hw
    c2 = (d2 - L_UPPER ** 2 - L_FORE ** 2) / (2 * L_UPPER * L_FORE)
    if not -1.0 <= c2 <= 1.0:
        return None
    q2 = math.acos(c2)                                          # elbow bends "forward"
    q1 = math.atan2(rw, hw) - math.atan2(L_FORE * math.sin(q2), L_UPPER + L_FORE * math.cos(q2))
    q3 = math.pi - pitch - q1 - q2                              # hand direction
    q = np.array([pan, q1, q2, q3, roll])
    if np.any(q < JOINT_RANGE[:, 0] - 1e-6) or np.any(q > JOINT_RANGE[:, 1] + 1e-6):
        return None
    return q


ik_topdown = ik      # backwards-compatible name


def fk(q) -> np.ndarray:
    """Grip-site position for the 5 arm joint angles (inverse of `ik`)."""
    pan, q1, q2, q3 = (float(v) for v in q[:4])
    a1, a2, a3 = q1, q1 + q2, q1 + q2 + q3
    r = SHOULDER_OFF + L_UPPER * math.sin(a1) + L_FORE * math.sin(a2) + L_HAND * math.sin(a3)
    z = BASE_Z + L_UPPER * math.cos(a1) + L_FORE * math.cos(a2) + L_HAND * math.cos(a3)
    return np.array([r * math.cos(pan), r * math.sin(pan), z])


def roll_for_yaw(pan: float, yaw: float, symmetry: float = math.pi / 2) -> float:
    """Wrist roll that points the jaw axis along world angle `yaw` (hand pointing down).

    With the hand straight down the jaw axis points at world angle pan + pi - roll.
    `symmetry` is the grasp's rotational symmetry; the smallest matching roll is returned.
    """
    r = pan + math.pi - yaw
    return (r + symmetry / 2) % symmetry - symmetry / 2


roll_for_object = roll_for_yaw   # backwards-compatible name

HOME = ik([0.14, 0.0, 0.13]) if ik([0.14, 0.0, 0.13]) is not None else np.zeros(5)

# Colours: printed parts, black servos, orange jaws
_PART = "0.93 0.90 0.83 1"
_SERVO = "0.12 0.12 0.13 1"
_JAW = "0.95 0.45 0.12 1"

ARM_XML = f"""
<body name="base" pos="0 0 0">
  <geom class="arm" type="box" size="0.05 0.045 0.006" pos="-0.01 0 0.006" rgba="{_SERVO}"/>
  <geom class="arm" type="cylinder" size="0.035 0.022" pos="0 0 0.034" rgba="{_PART}"/>
  <body name="pan" pos="0 0 0.056">
    <joint name="shoulder_pan" axis="0 0 1" range="{JOINT_RANGE[0][0]} {JOINT_RANGE[0][1]}" damping="1.5" armature="0.01"/>
    <geom class="arm" type="box" size="0.022 0.024 0.018" pos="0.01 0 0.012" rgba="{_SERVO}"/>
    <geom class="arm" type="box" size="0.012 0.03 0.022" pos="{SHOULDER_OFF} 0 {BASE_Z - 0.056 - 0.012}" rgba="{_PART}"/>
    <body name="upper" pos="{SHOULDER_OFF} 0 {BASE_Z - 0.056}">
      <joint name="shoulder_lift" axis="0 1 0" range="{JOINT_RANGE[1][0]} {JOINT_RANGE[1][1]}" damping="2" armature="0.01"/>
      <geom class="arm" type="box" size="0.017 0.021 0.017" rgba="{_SERVO}"/>
      <geom class="arm" type="box" size="0.014 0.016 {L_UPPER / 2}" pos="0 0 {L_UPPER / 2}" rgba="{_PART}"/>
      <body name="fore" pos="0 0 {L_UPPER}">
        <joint name="elbow_flex" axis="0 1 0" range="{JOINT_RANGE[2][0]} {JOINT_RANGE[2][1]}" damping="1.5" armature="0.01"/>
        <geom class="arm" type="box" size="0.017 0.021 0.017" rgba="{_SERVO}"/>
        <geom class="arm" type="box" size="0.012 0.014 {L_FORE / 2}" pos="0 0 {L_FORE / 2}" rgba="{_PART}"/>
        <body name="wrist" pos="0 0 {L_FORE}">
          <joint name="wrist_flex" axis="0 1 0" range="{JOINT_RANGE[3][0]} {JOINT_RANGE[3][1]}" damping="0.8" armature="0.005"/>
          <geom class="arm" type="box" size="0.015 0.019 0.015" rgba="{_SERVO}"/>
          <body name="hand" pos="0 0 0">
            <joint name="wrist_roll" axis="0 0 1" range="{JOINT_RANGE[4][0]} {JOINT_RANGE[4][1]}" damping="0.4" armature="0.005"/>
            <geom class="arm" type="box" size="0.034 0.016 0.016" pos="0 0 0.038" rgba="{_PART}"/>
            <geom class="arm" type="box" size="0.012 0.012 0.008" pos="0 0.026 0.03" rgba="{_SERVO}"/>
            <camera name="wrist" pos="0 0.042 0.036" xyaxes="1 0 0 0 -0.884 -0.468" fovy="85"/>
            <site name="grip" pos="0 0 {L_HAND}" size="0.003" rgba="1 0 0 0"/>
            <body name="jaw_l" pos="0 0 0.055">
              <joint name="jaw_l" type="slide" axis="1 0 0" range="0 {FINGER_OPEN}" damping="2" armature="0.03"/>
              <geom class="jaw" type="box" size="0.004 0.011 0.025" pos="0.004 0 0.025" rgba="{_JAW}"/>
            </body>
            <body name="jaw_r" pos="0 0 0.055">
              <joint name="jaw_r" type="slide" axis="-1 0 0" range="0 {FINGER_OPEN}" damping="2" armature="0.03"/>
              <geom class="jaw" type="box" size="0.004 0.011 0.025" pos="-0.004 0 0.025" rgba="{_JAW}"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </body>
</body>
"""

# Arm geoms (contype 2) collide with the world and objects (conaffinity includes 2) but not
# with each other, so the links never jam on themselves.
DEFAULTS_XML = """
<default>
  <default class="arm"><geom contype="2" conaffinity="1" density="1200"/></default>
  <default class="jaw"><geom contype="2" conaffinity="1" friction="1.6 0.01 0.001" condim="4" mass="0.03"/></default>
  <default class="world"><geom contype="1" conaffinity="3"/></default>
</default>
"""

ACTUATOR_XML = """
<actuator>
  <position name="shoulder_pan" joint="shoulder_pan" kp="60" forcerange="-6 6"/>
  <position name="shoulder_lift" joint="shoulder_lift" kp="90" forcerange="-8 8"/>
  <position name="elbow_flex" joint="elbow_flex" kp="70" forcerange="-7 7"/>
  <position name="wrist_flex" joint="wrist_flex" kp="30" forcerange="-3 3"/>
  <position name="wrist_roll" joint="wrist_roll" kp="12" forcerange="-1.5 1.5"/>
  <position name="jaw_l" joint="jaw_l" kp="200" forcerange="-5 5"/>
  <position name="jaw_r" joint="jaw_r" kp="200" forcerange="-5 5"/>
</actuator>
"""
