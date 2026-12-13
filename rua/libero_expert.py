"""Scripted expert for the LIBERO tasks, through the same three tools an LLM gets.

It plans from the privileged state of a LiberoEnv (target object and goal from the BDDL's objects
of interest) and writes the same move_to / open_gripper / close_gripper calls an LLM would, in the
task frame (cm). Grasping with a fixed-yaw gripper sometimes needs a particular grasp point (a
bowl in a drawer, a flat box lying across the fingers), so it tries candidate plans in the sim,
rewinds after each, and returns the first that succeeds (or the first candidate if none does).
The rewind is the teacher's privilege; the returned plan is plain tool calls.
"""

from __future__ import annotations

import math

FINGER_OPEN_CM = 8.0
RIM_INSET_CM = 0.8  # bowls: grasp the wall this far inside the outer edge
CLEAR_CM = 6.0  # clearance above every object when carrying
MAX_TRIES = 28
PULL_CM = 10.0  # slide distance out of a drawer


def _mv(x, y, z):
    return ("move_to", {"x": round(float(x), 1), "y": round(float(y), 1), "z": round(float(z), 1)})


def _grasps(env, t):
    """Candidate (x, y, z) grasp points for target t, best first."""
    lo, hi = (v * 100 for v in env.aabb(t))
    cx, cy = (lo[:2] + hi[:2]) / 2
    sx, sy = hi[:2] - lo[:2]
    top, bottom = hi[2], lo[2]
    if min(sx, sy) > FINGER_OPEN_CM - 1:  # bowl: grasp its wall; rim angles, y sides first
        r = (sx + sy) / 4 - RIM_INSET_CM
        first = -90 if cy > 0 else 90  # the side nearer the robot's centre line
        angles = [first, -first, -45, 45, -135, 135, -60, -30, -120, -150, 60, 30, 120, 150]
        return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a)), top - dz)
                for dz in (1.0, 1.8) for a in angles]
    z = max(bottom + 1.0, top - 2.5)
    out = [(cx, cy, z), (cx, cy, max(bottom + 1.0, top - 1.2))]
    dy = max(0.0, (FINGER_OPEN_CM - sy) / 2 - 0.7)  # shift across the fingers, away from a neighbour
    if dy > 0.5:
        out += [(cx, cy + dy, z), (cx, cy - dy, z)]
    if sx > 4:  # nearer its ends in x
        out += [(cx - sx / 4, cy, z), (cx + sx / 4, cy, z)]
    return out


def _pull_out(env, t, lo, hi):
    """If something overhangs the target (a bowl in a drawer under the cabinet top), slide it out
    horizontally, away from that thing, before lifting. Returns (dx, dy) in cm or None."""
    c = (lo[:2] + hi[:2]) / 2
    for k in env._names:
        if k == t:
            continue
        olo, ohi = (v * 100 for v in env.aabb(k))
        overlaps = (olo[:2] < hi[:2]).all() and (ohi[:2] > lo[:2]).all()
        if overlaps and ohi[2] > hi[2] + 0.5 and olo[2] < lo[2]:  # it surrounds and rises above the target
            d = c - (olo[:2] + ohi[:2]) / 2
            n = math.hypot(*d)
            if n > 1e-6:
                return d / n * PULL_CM
    return None


def _plan(env, grasp):
    t, g = env.target_obj, env.goal_obj
    lo, hi = (v * 100 for v in env.aabb(t))
    glo, ghi = (v * 100 for v in env.aabb(g))
    cx, cy = (lo[:2] + hi[:2]) / 2
    gx, gy, gz = grasp
    below = gz - lo[2]  # gripper point above the object's bottom while it is held
    gcx, gcy = (glo[:2] + ghi[:2]) / 2
    tops = [env.aabb(k)[1][2] * 100 for k in env._names]
    carry = max(max(tops) + CLEAR_CM + below, hi[2] + 10)
    release = ghi[2] + 1.0 + below  # object bottom 1 cm above the plate / basket rim
    px, py = gcx + (gx - cx), gcy + (gy - cy)
    out = _pull_out(env, t, lo, hi)
    lift = [_mv(gx + out[0], gy + out[1], gz + 1.0)] if out is not None else []
    return [
        ("open_gripper", {}),
        _mv(gx, gy, hi[2] + 8),
        _mv(gx, gy, gz),
        ("close_gripper", {}),
        *lift,
        _mv(gx + (out[0] if out is not None else 0), gy + (out[1] if out is not None else 0), carry),
        _mv(px, py, carry),
        _mv(px, py, release),
        ("open_gripper", {}),
        _mv(px, py, release + 8),
    ]


def libero_expert_actions(env, verify: bool = True) -> list[tuple[str, dict]]:
    from so101_rl.prompts import execute_tool

    plans = [_plan(env, g) for g in _grasps(env, env.target_obj)][:MAX_TRIES]
    if not verify:
        return plans[0]
    snap = env.snapshot()
    try:
        for plan in plans:
            for name, args in plan:
                execute_tool(env, name, args)
                if name == "close_gripper" and env.held_object() != env.target_obj:
                    break  # grasp failed: next candidate
            ok = env.success()
            env.restore(snap)
            if ok:
                return plan
    finally:
        env.restore(snap)
    return plans[0]
