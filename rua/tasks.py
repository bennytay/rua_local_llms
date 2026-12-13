"""Task registry: the train tasks the models are trained on and the held-out tasks that test
generalisation. No mujoco import here; rua.env builds the scenes.

Train tasks are exactly the SO101Env tasks (same spawn region, objects and instruction text), so
GRPO data from so101_rl and these evals agree. Held-out tasks change one thing each:

  group      what changes                             tasks
  position   objects at new angles to the side     reach_side, lift_side, place_side
  wording    instruction reworded, same scene          reach_reworded, lift_reworded, place_reworded
  skill      new skill composed of known motions       stack
  shape      object is not the 3 cm cube               lift_cylinder, place_cylinder,
                                                       lift_small_block, place_small_block

One more train task, not in SO101Env (split train, group distractor):

  place_distractors  pick the named coloured block and place it on the green disc, with 1 to 3
                     differently coloured blocks on the table. Colour and count are drawn per seed
                     (rua.env.RuaEnv), so the instruction is the only way to tell which block. It
                     fails if any other block ends up on the disc. Separates model sizes (the 1.5B
                     saturates place), mirrors LIBERO's multi-object pick-and-place, and matches the
                     real-arm demo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CUBE_HALF = 0.015  # m, the train cube

# Train spawn region, polar around the base (m, rad). Same as so101_rl.sim.env.
SPAWN_R = (0.16, 0.26)
SPAWN_THETA = (-0.9, 0.9)
# Held-out "side" region: same radius, but at angles never seen in training (|theta| 0.95-1.25 rad,
# i.e. 54-72 degrees to either side). Going further out than 26 cm instead is not reliably
# reachable top-down (scripted expert drops to ~70%), so new angles it is.
SIDE_R = SPAWN_R
SIDE_THETA = (0.95, 1.25)  # a positive low bound means "this magnitude, random side"


@dataclass(frozen=True)
class Obj:
    label: str  # "red cube": used in the state text and instructions
    shape: str = "box"  # box | cylinder
    size: tuple = (CUBE_HALF, CUBE_HALF, CUBE_HALF)  # box half sizes, or (radius, half height)
    rgba: tuple = (0.9, 0.15, 0.15, 1)
    mass: float = 0.03

    @property
    def half_height(self) -> float:
        return self.size[2] if self.shape == "box" else self.size[1]

    @property
    def width_cm(self) -> float:
        return 200 * self.size[0]

    @property
    def is_train_cube(self) -> bool:
        return self.label == "red cube" and self.shape == "box" and self.size == (CUBE_HALF,) * 3


RED_CUBE = Obj("red cube")
BLUE_CUBE = Obj("blue cube", rgba=(0.15, 0.3, 0.9, 1))
RED_CYLINDER = Obj("red cylinder", shape="cylinder", size=(0.013, 0.02), mass=0.03)
RED_SMALL_BLOCK = Obj("small red block", size=(0.01, 0.01, 0.01), mass=0.015)

# Blocks for place_distractors: 3 cm cubes like the train cube. No green: the target disc is green.
BLOCK_COLOURS = {
    "red": (0.9, 0.15, 0.15, 1),
    "blue": (0.15, 0.3, 0.9, 1),
    "yellow": (0.95, 0.85, 0.1, 1),
    "purple": (0.55, 0.2, 0.75, 1),
    "orange": (1.0, 0.5, 0.05, 1),
}
BLOCKS = {c: Obj(f"{c} block", rgba=rgba) for c, rgba in BLOCK_COLOURS.items()}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    kind: str  # reach | lift | place | stack
    split: str  # train | held_out
    group: str  # train | position | wording | skill | shape
    instructions: tuple[str, ...]  # picked by seed % len
    objects: tuple[Obj, ...] = (RED_CUBE,)  # objects[0] is the one to manipulate
    spawn_r: tuple = SPAWN_R
    spawn_theta: tuple = SPAWN_THETA
    meta: dict = field(default_factory=dict)

    def instruction(self, seed: int, **fmt) -> str:
        text = self.instructions[seed % len(self.instructions)]
        return text.format(**fmt) if fmt else text

    @property
    def has_disc(self) -> bool:
        return self.kind == "place"


LIFT_CM = 5

REACH = "Move the gripper so it is 5 cm directly above the red cube, then say you are done."
LIFT = f"Pick up the red cube and lift it until its z is at least {LIFT_CM} cm, then say you are done."
PLACE = "Pick up the red cube and place it on the green target disc, release it, then say you are done."


def _lift(obj: str) -> str:
    return f"Pick up the {obj} and lift it until its z is at least {LIFT_CM} cm, then say you are done."


def _place(obj: str) -> str:
    return f"Pick up the {obj} and place it on the green target disc, release it, then say you are done."


_TASKS = [
    # ---------------------------------------------------------------- train (== SO101Env)
    TaskSpec("reach", "reach", "train", "train", (REACH,)),
    TaskSpec("lift", "lift", "train", "train", (LIFT,)),
    TaskSpec("place", "place", "train", "train", (PLACE,)),
    # ------------------------------------------------- train: named block among distractors
    # objects are drawn per seed by RuaEnv (target block first); {colour} names the target block.
    TaskSpec("place_distractors", "place", "train", "distractor", (
        "Pick up the {colour} block and place it on the green target disc, release it, then say you are done.",
        "Put the {colour} block on the green target disc and release it. Leave the other blocks where they are. Say when you are done.",
        "Move the {colour} block onto the green disc, let go of it, then say you are done.",
    ), objects=(), meta={"colours": tuple(BLOCK_COLOURS), "n_distractors": (1, 3)}),
    # -------------------------------------------------------------- held out: position
    TaskSpec("reach_side", "reach", "held_out", "position", (REACH,), spawn_r=SIDE_R, spawn_theta=SIDE_THETA),
    TaskSpec("lift_side", "lift", "held_out", "position", (LIFT,), spawn_r=SIDE_R, spawn_theta=SIDE_THETA),
    TaskSpec("place_side", "place", "held_out", "position", (PLACE,), spawn_r=SIDE_R, spawn_theta=SIDE_THETA),
    # --------------------------------------------------------------- held out: wording
    TaskSpec("reach_reworded", "reach", "held_out", "wording", (
        "Hover the gripper 5 cm over the red cube and tell me when you're there.",
        "Position the fingertips directly above the red block, 5 cm higher than its centre. Reply when finished.",
        "I want the gripper parked right over the red cube with a 5 cm gap. Let me know once it is.",
    )),
    TaskSpec("lift_reworded", "lift", "held_out", "wording", (
        "Grab the red block and raise it so its centre is 5 cm or more above the table. Say when done.",
        "Lift the red cube off the table to a height of at least 5 cm and keep holding it. Report when finished.",
        "Can you pick the red cube up and hold it at z >= 5 cm? Tell me once it's up.",
    )),
    TaskSpec("place_reworded", "place", "held_out", "wording", (
        "Move the red block onto the green disc and let go of it. Say when you're done.",
        "Put the red cube down on the green target and open the gripper to release it. Report when finished.",
        "The red cube belongs on the green circle. Carry it there, drop it gently and tell me when it's done.",
    )),
    # ----------------------------------------------------------------- held out: skill
    TaskSpec("stack", "stack", "held_out", "skill", (
        "Stack the red cube on top of the blue cube, release it, then say you are done.",
    ), objects=(RED_CUBE, BLUE_CUBE)),
    # ----------------------------------------------------------------- held out: shape
    TaskSpec("lift_cylinder", "lift", "held_out", "shape", (_lift("red cylinder"),), objects=(RED_CYLINDER,)),
    TaskSpec("place_cylinder", "place", "held_out", "shape", (_place("red cylinder"),), objects=(RED_CYLINDER,)),
    TaskSpec("lift_small_block", "lift", "held_out", "shape", (_lift("small red block"),), objects=(RED_SMALL_BLOCK,)),
    TaskSpec("place_small_block", "place", "held_out", "shape", (_place("small red block"),), objects=(RED_SMALL_BLOCK,)),
]

# ------------------------------------------------------------------------------ LIBERO
# Same text + tool interface on LIBERO's Franka (rua.libero_env). Task order = LIBERO's suite order,
# so libero_spatial_3 is LIBERO-Spatial task 3. LIBERO-PRO "Position" is its swap perturbation of
# the same tasks (objects trade places), the "Pos" column of the LIBERO-PRO leaderboard.
LIBERO_SPATIAL = (
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
)
LIBERO_OBJECT = tuple(f"pick_up_the_{o}_and_place_it_in_the_basket" for o in (
    "alphabet_soup", "cream_cheese", "salad_dressing", "bbq_sauce", "ketchup",
    "tomato_sauce", "butter", "milk", "chocolate_pudding", "orange_juice"))
LIBERO_SUITES = {  # registry prefix -> (LIBERO folder, task names, split/group)
    "libero_spatial": ("libero_spatial", LIBERO_SPATIAL, "libero_spatial"),
    "libero_object": ("libero_object", LIBERO_OBJECT, "libero_object"),
    "libero_pro_pos_spatial": ("libero_spatial_swap", LIBERO_SPATIAL, "libero_pro_position"),
    "libero_pro_pos_object": ("libero_object_swap", LIBERO_OBJECT, "libero_pro_position"),
}


def _libero_language(name: str) -> str:
    s = name.replace("_", " ")
    return s[0].upper() + s[1:] + ", then say you are done."


for _prefix, (_folder, _names, _group) in LIBERO_SUITES.items():
    for _i, _n in enumerate(_names):
        _TASKS.append(TaskSpec(f"{_prefix}_{_i}", "libero", _group, _group, (_libero_language(_n),), objects=(),
                               meta={"folder": _folder, "libero_name": _n, "language": _n.replace("_", " ")}))

TASKS: dict[str, TaskSpec] = {t.name: t for t in _TASKS}


def is_libero(task: str) -> bool:
    return TASKS[task].kind == "libero"


def train_tasks() -> list[str]:
    return [n for n, t in TASKS.items() if t.split == "train"]


def held_out_tasks() -> list[str]:
    return [n for n, t in TASKS.items() if t.split == "held_out"]


def resolve(selection: str) -> list[str]:
    """'all' | 'train' | 'held_out' | comma list of task names / groups."""
    out = []
    for part in selection.split(","):
        part = part.strip()
        if part == "all":  # every SO-101 task; LIBERO is selected with "libero" or its groups
            out += [n for n in TASKS if not is_libero(n)]
        elif part == "libero":
            out += [n for n in TASKS if is_libero(n)]
        elif part == "train":
            out += train_tasks()
        elif part in ("held_out", "heldout"):
            out += held_out_tasks()
        elif part in TASKS:
            out.append(part)
        elif any(t.group == part for t in TASKS.values()):
            out += [n for n, t in TASKS.items() if t.group == part]
        else:
            raise KeyError(f"unknown task or group {part!r}; tasks: {list(TASKS)}")
    return list(dict.fromkeys(out))
