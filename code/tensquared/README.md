# tensquared

tensquared teaches a robot arm new skills. Instead of an AI driving the robot step by step, the AI
develops the robot's skills and the robot runs them on its own. You tell tensquared (a Claude agent)
what the arm should learn. It builds the simulation, writes a teacher
that solves the task with perfect knowledge, records demos, trains a fast student policy that
only sees cameras and joints, fixes the student's failures with DAgger, and adds the result to
a skill library. Skills chain into missions, in simulation or on a real SO-101.

Everything trains on a Mac: MuJoCo for simulation, ACT (about 8M parameters) for the student.
π0.5 plugs in through the same interface but needs a GPU machine ([docs/pi05.md](docs/pi05.md)).

## Set up

Needs Python 3.12, Node 20+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone --recurse-submodules https://github.com/IssyPro101/tensquared.git   # or later: git submodule update --init
cd tensquared
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cd web && npm install && npm run build && cd ..
```

## Run it

```bash
.venv/bin/python -m tensquared.server
```

Open http://localhost:8765. Paste an Anthropic API key in the box on the home page (kept in the
server's memory only), or start the server with `ANTHROPIC_API_KEY` set. Everything the platform
generates (tasks, demos, models, videos, conversations) goes in `workspace/`, which git ignores.

## The dashboard

| Page | What it's for |
|---|---|
| **tensquared** | The agent. Type what the robot should learn, attach a photo of your table, watch it work on the bench (live simulator view on the right). Send notes while it works; it reads them between steps. Past conversations are in the left rail. |
| **Skills** | Trained students in the library, and missions that chain them (you list the steps, or Claude plans from a goal and checks the camera between steps). |
| **Tasks** | Every task's scene, teacher, data, training and evaluation, for doing by hand anything the agent does. |
| **Robot** | Real SO-101: ports, cameras, calibration, digital twin, teleoperated demos, running a skill. See [docs/so101.md](docs/so101.md). |
| **Activity** | Every job and its log. One job runs at a time. |

## The loop

| Step | What happens |
|---|---|
| Scene | `scene.json`: objects, fixtures (bins, target pads), colours, spawn ranges. Claude can rebuild it from a photo. |
| Teacher | `teacher.py` solves the task from exact object positions. It's reactive, so it can also say what the student should have done from any state. |
| Demos | Successful teacher runs, saved as two camera images + joint state + action per step. Tasks with variables are recorded paired: each start state once per value (same scene, every colour), so only the instruction tells the demos apart. Before each grasp, the teacher for every other value is also simulated from that exact state, so the student learns that the instruction decides the next moves at every step. |
| Train | ACT maps images + joints + the instruction (one token per word) to a chunk of future actions. |
| Evaluate | 30 fixed held-out start states; every failure gets a reason (missed, dropped, released outside the bin…). |
| Diagnose | Same start state × every instruction: does the student go for the named object? And open-loop action error on training vs unseen start states, to spot memorising. |
| DAgger | The student drives, the teacher labels each step, and those episodes join the data. Retrain, evaluate again. |
| Skill | When the student is good enough, it goes in the library with its instructions. |

From the terminal:

```bash
.venv/bin/python -m tensquared.cli loop --task sort_cubes --rounds 2
```

```bash
.venv/bin/python -m tensquared.cli mission --task sort_cubes --steps '["put the red cube in the bin", "put the blue cube in the bin"]'
```

## AI tools used

| Tool | Used for | Where it runs |
|---|---|---|
| **Claude Opus 5.5** (Anthropic API, default) | The tensquared agent: plans the work, writes scenes and teachers, reads camera images and photos of your table, decides what to train and fix. Also the mission planner that picks the next skill from the camera view. | Anthropic's API; needs an API key |
| **Claude Sonnet 5.5** (Anthropic API, optional) | A cheaper, faster choice for the same agent, picked from the prompt box. | Anthropic's API |
| **ACT** (Action Chunking with Transformers) | The student policy: camera images + joint angles + the instruction in, a chunk of future joint targets out. About 8M parameters, trained from scratch in PyTorch with a small convolutional image encoder (no pretrained weights). | This Mac (Apple GPU via MPS, or CPU) |
| **π0.5** (Physical Intelligence, via openpi) | Optional replacement for ACT, connected through the same policy interface. Untested. See [docs/pi05.md](docs/pi05.md). | A separate machine with an NVIDIA GPU |
| **RL LLM controller** (Qwen2.5 fine-tuned with GRPO, from `external/RL_training_SO101`) | A different kind of skill: a text LLM that calls `move_to` / `open_gripper` / `close_gripper` from object positions. Runs in tensquared's simulator as the `llm_tools` policy; sim only (it has no perception). See [docs/llm_controller.md](docs/llm_controller.md). | Trained on a CUDA cluster; served from a GPU box, or run locally with transformers |
| **Claude Code** | Writing this codebase. | Development only; not needed to run tensquared |

The agent calls Claude through the official `anthropic` Python SDK with streaming, tool use,
adaptive thinking and prompt caching. The API key stays in the server's memory and is never
written to disk.

## Built-in tasks

| Task | Instruction | Notes |
|---|---|---|
| `pick_cube` | pick up the red cube | Lift 5 cm |
| `place_in_bin` | put the red cube in the bin | |
| `stack_cubes` | stack the red cube on the blue cube | |
| `push_to_target` | push the green block onto the target | Non-prehensile |
| `sort_cubes` | put the {color} cube in the bin | One model, three instructions |
| `place_on_target` | place the red cube on the green target | Matches the RL LLM controller's `place` task; uses the `llm_tools` policy |

New tasks start from a template (`create_task`), and the agent edits the scene, goal and teacher.

## The arm

The simulated arm follows the SO-101's layout: shoulder pan, shoulder lift, elbow, wrist flex,
wrist roll and a parallel gripper, with position-controlled joints. State and actions are 5 joint
angles in radians (zero = every link straight up) plus the gripper opening (0 closed, 1 open).
Calibrating the real arm maps its servos onto exactly these values, which is what lets a policy
trained in simulation run on the real one.

## Layout

```
tensquared/
  sim/robot.py         SO-101-like arm (MJCF), forward and inverse kinematics
  sim/scene.py         scene.json -> MuJoCo model (objects, bins, pads, cameras)
  sim/env.py           environment: observations, actions, privileged state, randomization
  sim/goals.py         success checks and failure reasons
  sim/teach.py         building blocks for teachers (pick, place_in, stack_on, push_to…)
  default_tasks/       built-in tasks (copied into workspace/tasks/ on first use)
  policies/            policy interface, ACT, π0.5 adapter, RL LLM controller bridge (llm_tools.py)
  pipeline.py          demos, train, evaluate, DAgger, sim loop
  skills.py            skill library
  missions.py          chaining skills, with a Claude planner
  agent.py             tensquared: Claude agent loop, tools, sessions
  hardware/            SO-101 driver, calibration, cameras, real-robot jobs
  jobs.py, server.py   background jobs and the dashboard API
  cli.py               command line; the dashboard runs every job through it
external/RL_training_SO101/   git submodule: GRPO training of the LLM controller (runs on a CUDA cluster)
web/                   React dashboard
workspace/             everything generated: tasks, episodes, checkpoints, videos, sessions
tests/                 agent loop (scripted fake Claude), servo-bus and LLM-controller bridge tests
```

## Limits

- **Real arm untested.** The SO-101 driver has only run against a simulated servo bus.
- **Sim-to-real gap.** Students trained only in simulation will likely need real teleoperated
  demos before they work on a real table.
- **The agent runs code it writes.** Teachers are Python files executed on this machine.
- **One job at a time**, and training is CPU/MPS-bound: a round of the loop takes 10 to 30 minutes
  on an M1 Pro.
