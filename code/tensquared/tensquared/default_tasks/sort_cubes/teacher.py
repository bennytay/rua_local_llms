"""Teacher for sort_cubes: pick the named cube, carry it over the bin, let go."""
from tensquared.sim import teach


class Teacher:
    def reset(self):
        pass

    def act(self, s):
        g = s["goal"]
        name, bin_ = g["object"], g["fixture"]
        # Once it's over the bin and we've let go, back away (don't grab it again while it falls).
        if teach.over_fixture(s, name, bin_) and not teach.holding(s, name):
            return teach.retreat(s)
        return teach.place_in(s, name, bin_)
