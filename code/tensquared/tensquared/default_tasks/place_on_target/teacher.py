"""Teacher for place_on_target: pick the cube, carry it over the pad, set it down and let go."""
from tensquared.sim import teach


class Teacher:
    def reset(self):
        pass

    def act(self, s):
        g = s["goal"]
        if teach.goal_done(s) or (teach.over_fixture(s, g["object"], g["fixture"]) and not teach.holding(s, g["object"])):
            return teach.retreat(s)
        return teach.place_in(s, g["object"], g["fixture"])
