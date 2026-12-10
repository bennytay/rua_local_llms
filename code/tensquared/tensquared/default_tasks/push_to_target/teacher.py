"""Teacher for push_to_target: push the block with the closed gripper until it sits on the target."""
from tensquared.sim import teach


class Teacher:
    def reset(self):
        pass

    def act(self, s):
        g = s["goal"]
        if teach.goal_done(s):
            return teach.retreat(s, grip=teach.CLOSED)
        target = s["fixtures"][g["fixture"]]["pos"]
        return teach.push_to(s, g["object"], target)
