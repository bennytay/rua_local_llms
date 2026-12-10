# Shared interfaces

Agreed between the eval, training and real-arm workstreams. Change them here first.

## Task registry: `rua.tasks`

`TASKS[name] -> TaskSpec(name, kind, split, group, instructions, objects, spawn_r, spawn_theta)`.
`train_tasks()`, `held_out_tasks()`, `resolve("all" | "train" | "held_out" | group | names)`.

| split | group | tasks | what changes vs train |
|---|---|---|---|
| train | train | reach, lift, place | nothing: identical to `so101_rl.sim.env.SO101Env` (tested) |
| held_out | position | reach_side, lift_side, place_side | objects at 54-72 degrees to the side (train: within 52) |
| held_out | wording | reach_reworded, lift_reworded, place_reworded | 3 paraphrases each, picked by seed |
| held_out | skill | stack | red cube onto blue cube, released |
| held_out | shape | lift/place_cylinder, lift/place_small_block | 2.6 x 4 cm cylinder, 2 cm block |

Scripted expert success, 30 seeds: 97-100% per task except stack (87%). Random: 0% everywhere.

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
