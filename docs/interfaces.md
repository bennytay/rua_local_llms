# Shared interfaces

Agreed between the eval, training and real-arm workstreams. Change them here first.

## Task registry: `rua.tasks`

`TASKS[name] -> TaskSpec(name, kind, split, group, instructions, objects, spawn_r, spawn_theta)`.
`train_tasks()`, `held_out_tasks()`, `resolve("all" | "train" | "held_out" | group | names)`.

| split | group | tasks | what changes vs train |
|---|---|---|---|
| train | train | reach, lift, place | nothing: identical to `so101_rl.sim.env.SO101Env` (tested) |
| train | distractor | place_distractors | named coloured block (red/blue/yellow/purple/orange) onto the green disc with 1-3 other blocks; colour, count and one of 3 phrasings drawn per seed; fails if any other block is on the disc; same strict place check |
| held_out | position | reach_side, lift_side, place_side | objects at 54-72 degrees to the side (train: within 52) |
| held_out | wording | reach_reworded, lift_reworded, place_reworded | 3 paraphrases each, picked by seed |
| held_out | skill | stack | red cube onto blue cube, released |
| held_out | shape | lift/place_cylinder, lift/place_small_block | 2.6 x 4 cm cylinder, 2 cm block |

Scripted expert success, 30 seeds: 97-100% per task except stack (87%); place_distractors 100%
(60/60). Random: 0% everywhere. `train` now has 4 tasks; GRPO's SO101Env still has the first 3.

`rua.env.make_env(task, seed)` returns a `RuaEnv` (subclass of `SO101Env`): same `move_to`,
`open_gripper`, `close_gripper`, `describe`, `success`, `reward`. Eval seeds are
`1_000_000 + k`, disjoint from training seeds (0..N), as in `so101_rl`.

## Place check

`SO101Env.success()` for place now also requires the gripper to be open and no jaw touching the
cube. Pressing the cube onto the disc with closed jaws used to count. Training uses the fixed check.

## Prompts and tool-call parsers: `rua.families`

Same system prompt and tool schemas for every model (`so101_rl.prompts.SYSTEM_PROMPT`,
`TOOL_SCHEMAS`), passed as OpenAI `tools` so each chat template renders them natively.

| family | model | native output | vLLM `--tool-call-parser` |
|---|---|---|---|
| qwen2.5 | Qwen2.5-1.5B-Instruct, so101-qwen2.5-1.5b-grpo | `<tool_call>{"name":..,"arguments":{..}}</tool_call>` | hermes |
| qwen3.5 | Qwen3.5-0.8B (thinking off) | `<tool_call><function=move_to><parameter=x>25</parameter>..` | qwen3_coder |
| lfm2.5 | LFM2.5-1.2B-Instruct | `<\|tool_call_start\|>[move_to(x=25, y=0, z=6)]<\|tool_call_end\|>` | lfm2 |
| functiongemma | functiongemma-270m-it | `<start_function_call>call:move_to{x:25,y:0,z:6}<end_function_call>` | functiongemma |

`get_family(model_id).parse_with_content(text) -> (content, [ToolCall(name, args: dict, malformed)], format)`.
It strips `<think>` blocks, tries the native format first, then the others; `format` says which
matched, so a model answering in a foreign format still acts but is flagged. Importable without
mujoco or torch.

## Policies: `rua.policies`

`scripted_actions(env) -> [(name, args)]`: open-loop expert plan for any registered task (ceiling,
SFT teacher). `RandomPolicy(seed).actions()`: the floor.

## Episode JSONL: `results/<run_id>.jsonl`

One line per episode, appended as each finishes (re-running resumes):

| field | meaning |
|---|---|
| run_id, label, model, family, model_size_b, base_url | who ran |
| task, kind, split, group, seed, instruction | what was asked |
| success, score, outcome | sim result (`outcome` = `SO101Env.reward()` info) |
| turns, n_actions, n_invalid, n_malformed | episode shape |
| n_format_errors | malformed calls + calls with no arguments + replies cut off mid-stream |
| formats, native_format | which parser matched per turn; false = format breakage |
| time_per_turn_s | mean LLM request latency per turn (request sent -> response complete) |
| turn_times_s, ttft_s, prompt_tokens, completion_tokens | per turn |
| sim_s, episode_s | simulator time and wall time |
| end_reason | said_done, action_budget, max_tokens, turn_limit, error |
| tool_calls | `[{turn, name, args, result, format, malformed}]` |
| raw_outputs | model text per turn |
| error, harness, time | |

## LIBERO: `rua.libero_env`, `rua.libero_expert`

LIBERO-Spatial, LIBERO-Object and LIBERO-PRO Position behind the same text + tool interface.
Install with `scripts/setup_libero.sh` (own venv, Python 3.11, state only: no GL, GPU or torch).

| registry names | split / group | LIBERO source |
|---|---|---|
| libero_spatial_0..9 | libero_spatial | `libero_spatial`, LIBERO suite order |
| libero_object_0..9 | libero_object | `libero_object` |
| libero_pro_pos_spatial_0..9, libero_pro_pos_object_0..9 | libero_pro_position | LIBERO-PRO `libero_*_swap` (objects trade places; leaderboard "Pos"). Files are on HF only. |

`resolve("all")` stays SO-101 only; select these with `libero` or a group name.

- Observation: privileged poses as text, `<name> position: (x=.., y=.., z=..) cm, size X x Y x Z cm`
  (bounding-box centre and extent), then `holding: <name|nothing>` and `actions remaining`.
  Frame as SO-101: origin under the robot base, +x forward, +y left, z=0 on the surface the
  objects stand on, cm. Instances of a category are numbered by distance from the base, never by
  BDDL id (`_1` is always the target), and `holding` names whatever is held, so the text never
  says which object is the target.
- Prompt: `rua.libero_env.SYSTEM_PROMPT` = the SO-101 prompt with a Franka line (7 joints, reach
  about 85 cm, fingers open 8 cm and close along y) and object-generic grasp hints. Tools are the
  same `TOOL_SCHEMAS`; `env.initial_messages()` replaces `so101_rl.prompts.initial_messages`.
- Actions: `move_to` drives LIBERO's OSC_POSE controller in Cartesian steps (gripper down, fixed
  yaw) until within 4 mm or 150 steps (7.5 s), then reports an unreachable target like SO-101.
  Same 20-action budget and 4 calls per turn.
- Success: LIBERO's own `check_success()` (the BDDL goal), checked after every low-level step, as
  LIBERO's eval loop does. `outcome.success_at_end` also records the state at the end.
- Start states: eval seed `1_000_000 + k` uses official init state `k % 50`, so `--seeds 50` is the
  official protocol (50 episodes per task). Seeds from 2_000_000 (SFT) sample fresh layouts from the
  BDDL regions instead.
- Expert: `libero_expert_actions(env)` plans grasp, carry and release from privileged state, tries
  candidate grasp points in the sim and rewinds, and returns the first plan that succeeds.
  `scripts/make_libero_data.py` writes SFT data in the SO-101 format; `eval_all.py --models scripted --tasks libero` runs it.
