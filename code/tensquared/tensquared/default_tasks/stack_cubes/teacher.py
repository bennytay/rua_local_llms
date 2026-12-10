"""Teacher for stack_cubes: pick the top cube and set it down on the base cube."""
from tensquared.sim import teach


class Teacher:
    def reset(self):
        pass

    def act(self, s):
        g = s["goal"]
        name, base = g["object"], g["base"]
        if teach.over_object(s, name, base) and not teach.holding(s, name):
            return teach.retreat(s)
        return teach.stack_on(s, name, base)
