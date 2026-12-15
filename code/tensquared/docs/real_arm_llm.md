# The LLM controller on the real SO-101: perception, safety, dry runs

The RL-trained text model (`llm_tools`) needs the block and target positions as text, in cm, in the
robot frame. On the real arm they come from one fixed USB camera with colour segmentation and a
table calibration. Every command then passes through a safety guard before it can reach a motor,
and a dry run (the default) exercises the whole loop with torque off.

> **Untested on hardware.** Checked with synthetic camera frames and the fake servo bus
> (`tests/test_real_arm.py`). Every run that moves the real arm needs the owner's approval.

## What you need

- A USB camera on a stand or clamp, looking down at the table in front of the arm (straight down
  or at an angle). It must not move after calibration.
- A small, solid, brightly coloured block, 2 to 4 cm (a toy block, a wooden cube, an eraser). It
  doesn't have to be the sim's red cube: its colour is sampled from the camera and its height is a
  setting. Pick a colour that isn't on the arm, the desk or the cables.
- A flat target in another colour: a sticky note or a square of coloured paper.
- Even lighting (no strong shadows or glare on the block).

## SO-100 or SO-101

Both work with the same code. They use the same STS3215 servos, IDs 1 to 6, the same bus board
and the same link lengths: upper arm 11.6 cm and forearm 13.5 cm in both MuJoCo models, matching
the sim. What differs:

- **Wiring.** The SO-100's joint 3 cable can work loose. The tracking check stops a run if a joint
  stops following, but check that cable before a live run.
- **Height.** tensquared's simplified arm is shorter than the real one: shoulder_lift axis 10.0 cm
  up (SO-101 CAD: 11.66 cm) and 10.5 cm from wrist_flex to the fingertips (SO-101 CAD: 16.3 cm).
  Top-down, all of this shows up as one height error, about **-4.2 cm** on an SO-101 (the real
  fingertips sit lower than the model says). Measure it once after calibrating:
  `.venv/bin/python -m tensquared.cli robot-touch-table`. Torque goes off; rest the fingertips on
  the table three times, pressing Enter each time. The offset goes to `safety.json`
  (`z_offset_cm`) and corrects every height on the real arm. A live run refuses to start until
  it has been measured, since without it the jaws would go about 4 cm into the table.
- **Joint ranges.** The SO-100 has slightly less range on some joints. Calibration records the real
  range and commands are clamped to it.
- **Leader gearing.** Only the SO-101 leader arm has mixed gear ratios. It doesn't matter here.

The camera calibration measures from the pan axis, so it doesn't depend on which arm you have.

## The model's frame vs the robot frame

The model was trained in `rl_training_so101`'s simulator (MuJoCo Menagerie `robotstudio_so101`),
whose origin is **3.88 cm behind the shoulder_pan axis** (`so101.xml`: the shoulder body sits at
x = 0.0388353 m from the base origin), table at z = 0. Its "gripper position" is the
`gripperframe` site, 0.41 cm above the fixed jaw's tip. Everything on tensquared's side (its sim,
the real-arm FK/IK, the safety box and camera perception) measures from the pan axis, with a grip
site 1.0 cm above the fingertips.

`LLMToolPolicy` converts at the text boundary (`llm_tools.MODEL_FRAME`, class `ModelFrame`):

| | model frame = robot frame + |
|---|---|
| block, target | (3.88, 0, 0) cm |
| gripper position | (3.88, 0, 0) cm, and 0.59 cm lower (same fingertip height) |
| move_to(x, y, z) | the inverse: 3.88 cm back, 0.59 cm up, then the safety box, IK and height offset |

So "red cube at x = 21.9" means 18 cm in front of the pan axis, as in training. The same applies in
tensquared's sim. To override on the real arm, add `"llm_frame": {"offset_cm": [3.88, 0, 0],
"tcp_z_cm": -0.59, "tcp_lateral_cm": 0}` to `workspace/robot/config.json`. `perception_tool check`
still prints robot-frame positions (from the pan axis), for checking with a ruler.

`python scripts/check_model_frame.py` (repo root; needs mujoco and the fetched Menagerie model)
checks it: for training targets, the point between the jaws on an arm with the SO-101's CAD
geometry driven by this path lands within 0.13 cm of where the training arm puts it (with
`tcp_lateral_cm` 1.18), within 1.2 cm with the default 0, and 3.9 cm off with no transform.

## Mac steps: test perception with your camera (no arm needed)

From `code/tensquared`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt        # or, for perception only: numpy opencv-python pillow

# 1. Find the camera. Allow camera access for Terminal when macOS asks
#    (System Settings > Privacy & Security > Camera), then run again.
.venv/bin/python -m tensquared.hardware.perception_tool cameras

# 2. Print the calibration mat at 100% scale and check its 10 cm bar with a ruler.
.venv/bin/python -m tensquared.hardware.perception_tool mat --out calibration_mat.pdf
#    Lay it flat, near edge 8 cm in front of the arm's pan axis (the centre of the base's turning
#    servo), centred left-right on the arm. Tape it down.

# 3. Colours: click the block, then the target. Set your block's height in cm.
.venv/bin/python -m tensquared.hardware.perception_tool tune --camera 1 --height-cm 3
#    The mask window should show only the block and the target in white. If not, run tune again
#    and click a well-lit part of the block.

# 4. Calibrate: put the block on each cross the terminal names and press SPACE (s skips one).
.venv/bin/python -m tensquared.hardware.perception_tool calibrate
#    It prints the error per point and the RMS. Under 0.5 cm is good; above 1 cm, recalibrate.

# 5. Check: move the block around and compare the overlay with a ruler.
.venv/bin/python -m tensquared.hardware.perception_tool check
```

`check` prints the same lines the model reads (`red cube position: (x=.., y=.., z=..) cm`,
`green target position: ...`). The label stays "red cube" whatever your block's colour, because
that is the text the model was trained on.

If you'd rather not print the mat, measure positions with a ruler and pass them yourself:
`calibrate --points "12,-7;12,7;20,-7;20,7;28,0;16,0"` (x forward, y to the robot's left, cm).
A flat target is calibrated through the block's fit by default; for a few mm more accuracy, run
`calibrate --which target` with the target on the crosses.

## Dry runs of the whole loop

Serve the model locally with any OpenAI-compatible server (Ollama on `http://localhost:11434/v1`,
`mlx_lm.server` on `http://localhost:8080/v1`, llama.cpp's `llama-server`), then:

```bash
# Camera + model only, virtual arm (no USB needed). --mode scripted swaps the model for a scripted expert.
.venv/bin/python -m tensquared.cli robot-llm --llm-task place --no-arm 1 \
    --url http://localhost:11434/v1 --model <served model name>

# With the arm plugged in and calibrated (Robot page): the real driver reads the joints,
# torque stays OFF and nothing is written to the motors.
.venv/bin/python -m tensquared.cli robot-llm --llm-task place --url http://localhost:11434/v1 --model <name>
```

In a dry run the commanded pose stands in for the measured one, so the model sees its moves
"happen"; holding is simulated (closed while the fingertips are at the block), and a released block
is reported where it was put down. Each run writes `workspace/robot/llm_runs/<time>-dry.jsonl`
(every model message with its latency, then every 20 Hz command: requested, sent after the guard,
measured joints, guard notes, fingertip cm, perceived block and target) and an `.mp4` of the camera
with the detections drawn on. The result line gives time per model turn (mean and median), tool
calls, invalid calls and safety interventions.

A live run is `--real 1`. Don't start one without the owner's approval.

## Safety guard

Limits are in `workspace/robot/safety.json` (written with these defaults the first time):

| Check | Where | Default |
|---|---|---|
| Workspace box for the fingertips | every `move_to` is clamped into it (the model is told), and every 20 Hz command whose fingertips would leave it is refused (arm holds) | x 5 to 32 cm, y -25 to 25 cm, z 0.3 to 30 cm, 8 to 32 cm from the pan axis |
| Table | a command putting the fingertips below the floor is refused | 3 mm above the table |
| Joint limits | clamped | the range recorded at calibration, inside the sim's limits |
| Joint speed | each step is capped; `move_to` plans are slowed so the cap never has to cut in | 1.0 rad/s (and never above `max_speed` in config.json) |
| Gripper | command range and rate | 0 to 1, 2 per second; servo torque and current limits as set in `configure_follower` |
| Tracking | measured joints more than 0.35 rad off the command for 1 s (stall or collision): the run stops and the arm holds where it is | |
| Height correction | added to every FK height and subtracted from every IK target on the real arm | `z_offset_cm` from `robot-touch-table` |
| Bad output | non-finite or malformed commands raise before anything is sent | |

The guard sits in `SO101Arm.send`, so it applies to every policy on the real arm (ACT deploys and
teleop too), not only the LLM controller. It never applies in simulation, so sim evaluations match
training.

## Known gaps

- **Sideways jaw offset (up to 1.2 cm).** On the SO-101 the point between the jaws sits 1.2 cm off
  the wrist_roll axis (one jaw is fixed). tensquared's arm has centred jaws, so the real jaw centre
  misses sideways by up to 1.2 cm, in a direction set by the wrist roll. If a live move_to over a
  marked point shows a constant sideways miss, set `tcp_lateral_cm` (positive = to the arm's left).
- **Far, high targets.** The training IK tilts the hand when a strictly top-down pose can't reach
  (e.g. 24 cm out at 8 cm up); tensquared's IK only does top-down and stops short along the line
  from the shoulder (the model is told "not fully reachable").
- **Calibration pose.** tensquared's joint zero is "each link straight up". The SO-101's upper arm
  is bent, so its axis-to-axis line doesn't follow the part (14 degrees off the link's frame in
  the CAD). Calibrate with the shoulder_lift-to-elbow axis line vertical; a reference that is off
  by that much moves the reach by up to ~3 cm (`robot-touch-table` shows it as spread between
  touches at different distances).

- Positions assume the block rests on the table. A block on top of something reads low.
- While the block is held, it is reported between the jaws (the camera can't see it well then).
- On the real arm "holding" means the gripper stopped short of closing fully
  (`HOLD_MIN_OPENING` in `real_llm.py`); a very thin block may need a lower threshold.
- The gripper always points down and the wrist isn't controlled, as in training: blocks
  rotated far from square to the arm are harder to grasp.

## Files

```
tensquared/hardware/perception.py       colour segmentation, homography, Perceiver
tensquared/hardware/perception_tool.py  cameras / mat / tune / calibrate / check (OpenCV windows)
tensquared/hardware/safety.py           SafetyLimits, SafetyGuard
tensquared/hardware/real_llm.py         robot-llm: the loop, the state dict, VirtualArm, logs
tests/test_real_arm.py                  synthetic frames + fake servo bus
```
