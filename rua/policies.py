"""Non-LLM policies: the scripted expert (ceiling, and SFT teacher) and a random floor.

Both return tool calls in the same (name, args) form an LLM's parsed output takes, so they run
through the same episode loop and land in the same JSONL.
"""

from __future__ import annotations

import numpy as np

GRASP_Z_CM = 1.5  # train cube; other objects grasp at their centre height
HOVER_ABOVE_CM = 4.5
LIFT_Z_CM = 8.0


def scripted_actions(env) -> list[tuple[str, dict]]:
    """Plan from the current privileged state of a RuaEnv (or SO101Env). Open-loop plan."""
    kind = getattr(env, "kind", env.task)
    p = env.cube_pos * 100
    half = getattr(getattr(env, "obj", None), "half_height", 0.015) * 100
    grasp_z = max(1.0, min(GRASP_Z_CM, half) if half <= 1.5 else half)
    cx, cy = round(float(p[0]), 1), round(float(p[1]), 1)
    hover = round(float(p[2]) + HOVER_ABOVE_CM + half, 1)
    mv = lambda x, y, z: ("move_to", {"x": round(float(x), 1), "y": round(float(y), 1), "z": round(float(z), 1)})  # noqa: E731
    if kind == "reach":
        return [mv(cx, cy, p[2] + 5)]
    plan = [("open_gripper", {})] if env.gripper_closed else []
    plan += [mv(cx, cy, max(hover, 6.0)), mv(cx, cy, grasp_z), ("close_gripper", {}), mv(cx, cy, LIFT_Z_CM + half)]
    if kind == "lift":
        return plan
    t = env.target_pos * 100
    if kind == "stack":
        base_top = t[2] + env.spec.objects[1].half_height * 100
        release_z = base_top + 2 * half - (half * 2 - grasp_z) + 0.5
        carry = max(LIFT_Z_CM + half, base_top + 2 * half + 3)
        plan[-1] = mv(cx, cy, carry)
    else:
        release_z = grasp_z + 1
        carry = LIFT_Z_CM + half
    plan += [mv(t[0], t[1], carry), mv(t[0], t[1], release_z), ("open_gripper", {}), mv(t[0], t[1], carry)]
    return plan


class RandomPolicy:
    """Uniform random tool calls; move_to targets uniform over the train spawn box. The floor."""

    def __init__(self, seed: int, n_actions: int = 8):
        self.rng = np.random.default_rng(seed)
        self.n = n_actions

    def actions(self) -> list[tuple[str, dict]]:
        out = []
        for _ in range(self.n):
            k = self.rng.integers(3)
            if k == 0:
                out.append(("move_to", {
                    "x": round(float(self.rng.uniform(5, 30)), 1),
                    "y": round(float(self.rng.uniform(-25, 25)), 1),
                    "z": round(float(self.rng.uniform(0, 15)), 1),
                }))
            else:
                out.append(("open_gripper" if k == 1 else "close_gripper", {}))
        return out
