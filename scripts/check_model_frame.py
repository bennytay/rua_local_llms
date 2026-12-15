"""Check that llm_tools.MODEL_FRAME sends the model's move_to points to the same physical spot as in training.

The training env (rl_training_so101, Menagerie robotstudio_so101) is the reference: for each target T
(model frame) its own IK gives the physical fixed-jaw fingertip. The real-arm path is modelled as an arm
with the Menagerie link geometry, joint-calibrated so each link's axis-to-axis line is "straight up" at
zero, driven by tensquared's IK through ModelFrame + the touch-table height offset. Both should put the
point between the jaws, at fingertip height, in the same place.

    pip install mujoco numpy && bash code/rl_training_so101/scripts/fetch_assets.sh
    python scripts/check_model_frame.py
"""
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "code"
sys.path[:0] = [str(ROOT / "rl_training_so101" / "src"), str(ROOT / "tensquared")]
from so101_rl.sim.env import SO101Env, build_model          # noqa: E402
from tensquared.policies.llm_tools import ModelFrame        # noqa: E402
from tensquared.sim import robot                            # noqa: E402

m = build_model()
env = SO101Env("place", seed=0, model=m)
env.reset()
d = env.data
J = lambda j: d.xanchor[m.joint(j).id].copy()


def lowest_fixed_jaw() -> np.ndarray:
    best = None
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name != "gripper" or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        R, c, s = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
        for k in np.ndindex(2, 2, 2):
            p = c + R @ (s * (2 * np.array(k) - 1))
            if best is None or p[2] < best[2]:
                best = p
    return best


def train_pose(t_m):
    q, _ = env.solve_ik(np.asarray(t_m))
    d.qpos[env._arm_qadr] = q
    mujoco.mj_kinematics(m, d)
    return q


# Geometry of the training arm, in its arm plane (pan axis origin).
q = train_pose([0.25, 0.0, 0.015])
pan = J("shoulder_pan")
c, s = math.cos(q[0]), math.sin(q[0])
arm = lambda p: np.array([c * (p[0] - pan[0]) - s * (p[1] - pan[1]), s * (p[0] - pan[0]) + c * (p[1] - pan[1]), p[2]])
L, E, W, T = arm(J("shoulder_lift")), arm(J("elbow_flex")), arm(J("wrist_flex")), arm(d.site_xpos[env._tcp])
tip = arm(lowest_fixed_jaw())
geo = dict(pan_x=pan[0], lift_r=L[0], lift_z=L[2], upper=np.hypot(*(E - L)[[0, 2]]), fore=np.hypot(*(W - E)[[0, 2]]),
           hand_dr=T[0] - W[0], hand_dz=W[2] - T[2], tcp_lat=T[1], tcp_above_tip=T[2] - tip[2])
print("training arm (cm):  pan axis x %.2f | shoulder_lift r %.2f z %.2f | upper %.2f fore %.2f | wrist->tcp down %.2f fwd %.2f"
      " | tcp sideways %.2f | tcp above fingertip %.2f" % tuple(100 * geo[k] for k in
      ("pan_x", "lift_r", "lift_z", "upper", "fore", "hand_dz", "hand_dr", "tcp_lat", "tcp_above_tip")))
print("tensquared arm (cm): pan axis x 0.00 | shoulder_lift r %.2f z %.2f | upper %.2f fore %.2f | wrist->grip down %.2f fwd 0.00"
      " | grip sideways 0.00 | grip above fingertip %.2f" % (100 * robot.SHOULDER_OFF, 100 * robot.BASE_Z, 100 * robot.L_UPPER,
                                                              100 * robot.L_FORE, 100 * robot.L_HAND, 100 * (robot.FINGER_TIP - robot.L_HAND)))


def real_fingertip(qt) -> np.ndarray:
    """Fingertip of an arm with the training geometry at tensquared joint angles qt (robot frame)."""
    a1, a2 = qt[1], qt[1] + qt[2]
    r = geo["lift_r"] + geo["upper"] * math.sin(a1) + geo["fore"] * math.sin(a2) + geo["hand_dr"]
    z = geo["lift_z"] + geo["upper"] * math.cos(a1) + geo["fore"] * math.cos(a2) - geo["hand_dz"] - geo["tcp_above_tip"]
    side = geo["tcp_lat"]
    return np.array([r * math.cos(qt[0]) - side * math.sin(qt[0]), r * math.sin(qt[0]) + side * math.cos(qt[0]), z])


# What robot-touch-table would measure on that arm (hand straight down, fingertips on the table).
qt = robot.ik([0.20, 0.0, 0.0 + (robot.FINGER_TIP - robot.L_HAND)])
z_off = real_fingertip(qt)[2] - (robot.fk(qt)[2] - (robot.FINGER_TIP - robot.L_HAND))
print(f"predicted robot-touch-table z_offset_cm on an SO-101: {100 * z_off:.2f}")

targets = [[25, 0, 1.5], [20, 10, 1.5], [18, -8, 6], [28, 5, 8], [15, 12, 3], [30, -10, 4]]
for lat in (0.0, 100 * geo["tcp_lat"]):
    for name, frame in (("no transform", ModelFrame({"offset_cm": [0, 0, 0], "tcp_z_cm": 0, "tcp_lateral_cm": 0})),
                        ("MODEL_FRAME", ModelFrame({"tcp_lateral_cm": lat}))):
        if lat and name == "no transform":
            continue
        errs = []
        for t in targets:
            t_m = np.array(t, float) / 100
            train_pose(t_m)
            # physical point between the jaws (the tcp) at fingertip height, robot frame
            want = np.array([*(d.site_xpos[env._tcp][:2] - pan[:2]), lowest_fixed_jaw()[2]])
            t_m = d.site_xpos[env._tcp].copy()       # where the training arm really put its gripper point
            g = frame.grip_target(t_m)
            qt = robot.ik(g - np.array([0, 0, z_off]), robot.roll_for_yaw(math.atan2(g[1], g[0]), 0.0, math.pi / 2))
            if qt is None:
                print(f"  {t}: outside tensquared's IK range, skipped")
                continue
            got = real_fingertip(qt)
            errs.append(100 * (got - want))
            if name == "MODEL_FRAME" and lat:
                print(f"  move_to{tuple(t)}: training fingertip {np.round(100 * want, 2)}, real-arm path {np.round(100 * got, 2)} (robot frame cm)")
        e = np.array(errs)
        print(f"{name:13s} tcp_lateral_cm={lat:4.2f}: fingertip error cm  max |xy| {np.max(np.hypot(e[:, 0], e[:, 1])):.2f}"
              f"  max |z| {np.max(np.abs(e[:, 2])):.2f}  mean xyz {e.mean(0).round(2)}")
