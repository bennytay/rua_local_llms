# tensquared

tensquared teaches an SO-101 robot arm new skills. A Claude agent builds a MuJoCo scene, writes a
privileged teacher, records demos, trains an ACT student, improves it with DAgger, adds it to a
skill library, and chains skills into missions in simulation or on the real arm. README.md has
the full tour; this file is what you need to work on the code.

## Commands

```bash
.venv/bin/python -m tensquared.server                  # dashboard on http://localhost:8765 (TENSQUARED_PORT to change)
cd web && npm run build                          # rebuild the dashboard after editing web/src
.venv/bin/python tests/test_agent.py             # agent loop against a scripted fake Claude
.venv/bin/python tests/test_hardware.py          # SO-101 driver against a fake servo bus
.venv/bin/python tests/test_llm_tools.py         # RL LLM controller bridge against a fake OpenAI server
.venv/bin/python tests/test_real_arm.py          # perception, safety guard, robot-llm dry runs (fake camera + bus)
.venv/bin/python -m tensquared.cli diagnose --task sort_cubes --n 8   # same state x every instruction; seen vs unseen error
.venv/bin/python -m tensquared.cli --help              # every pipeline stage as a command
.venv/bin/python -m tensquared.cli teacher-check --task pick_cube --n 10
.venv/bin/python -m tensquared.cli loop --task sort_cubes --rounds 2
.venv/bin/python -m tensquared.cli robot-deploy --task sort_cubes --version 2 --seconds 6 --target sim --instruction "put the red cube in the bin"
```

Long jobs (demos, training, loops) take 10 to 30 minutes on an M1 Pro: run them in the background.
`TENSQUARED_WORKSPACE` points the platform at another workspace folder, which is useful for experiments.

## Conventions

- State and action are 6 numbers: 5 joint angles in radians (zero = every link straight up, the
  SO-101 calibration reference pose) and the gripper opening, 0 closed to 1 open.
- `workspace/` holds everything generated (tasks copied from `tensquared/default_tasks/`, episodes,
  checkpoints, videos, agent sessions, robot calibration). It is git-ignored. Delete it to start clean.
- One job runs at a time; the dashboard runs every job as a `tensquared.cli` subprocess (`tensquared/jobs.py`).
  Jobs read chat messages, approvals and button presses from a JSONL inbox (`TENSQUARED_INBOX`).
- Teachers are Python files built from helpers in `tensquared/sim/teach.py`; they must be reactive (act
  from the current privileged state only) so they can label DAgger states.
- Every run on the real arm needs the user's approval in the UI, and the agent refuses if no arm is
  configured and calibrated. Keep it that way.
- The Anthropic API key lives only in server memory. Never write it to disk.
- The agent uses `claude-opus-5-5` by default (`claude-sonnet-5-5` optional) via the `anthropic`
  SDK: streaming, adaptive thinking, eager tool input streaming with manual validation in
  `tensquared/agent.py`.
- Docs and code don't cite or link papers or articles.
- `external/RL_training_SO101` is a git submodule (`git submodule update --init`): GRPO training of a
  text LLM controller, run on a CUDA cluster with its own pinned deps. tensquared only imports its
  `so101_rl/prompts.py`; `tensquared/policies/llm_tools.py` runs the model as the `llm_tools` policy (in sim
  it reads privileged object positions via `pipeline.policy_obs`). On the real arm `cli robot-llm`
  (`hardware/real_llm.py`) feeds it camera perception instead, dry run by default. See docs/llm_controller.md
  and docs/real_arm_llm.md.

## Current state (2026-12-05)

- Everything is built and checked in the browser. The real SO-101 driver, the real Claude API (no
  key was available), π0.5 and a real RL LLM checkpoint through `llm_tools` are untested.
- `sort_cubes` ("put the {color} cube in the bin") now works in sim: **v2 reaches 80%** on the 30
  held-out start states (earlier attempts: 7%, 13%, and 7% after DAgger). From the same start state it
  goes for the named cube 19/21 times (v1: 7/21, chance). The 6 eval failures are all grasping (missed
  or dropped the right cube), none is the wrong cube.
- What fixed it, in `workspace/runs/sort_cubes/v2` (300 paired demos + 440 cross-labelled, 16k steps
  from scratch):
  1. Paired demos: each start seed recorded once per colour, same scene.
  2. One encoder token per instruction word (was a masked mean).
  3. Cross-labelled demos (the decisive one): with paired demos alone (v1) the instruction changed the
     prediction at t=0 but barely after it (by t=5: 0.002-0.016 rad between colours, teacher 0.14-0.33);
     it followed the arm's own motion. Now, on each pre-grasp frame the teacher for every other colour
     is simulated for a 20-step chunk from that exact state and rewound; saved as source "cross"
     episodes with an `action_chunk` array.
- Open-loop error: 0.010 rad on training demos vs 0.017 unseen (was 0.013 vs 0.03-0.05).
- The env fix that makes layouts independent of the target changed which scenes the eval seeds
  produce, so results from before it aren't directly comparable.

## Next step

DAgger rounds on v2 to fix the remaining grasp failures (the last attempt at DAgger made things worse
with 3000-step fine-tunes; compare against v2's 80% and keep v2 if it drops). Then promote the skill.
