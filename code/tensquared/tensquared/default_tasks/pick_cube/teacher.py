"""Teacher for pick_cube: grasp the cube and lift it."""
from tensquared.sim import teach


class Teacher:
    def reset(self):
        pass

    def act(self, s):
        g = s["goal"]
        name = g["object"]
        lift_to = s["start_z"][name] + g.get("height", 0.05) + 0.03
        return teach.pick(s, name, lift_to=lift_to)
