"""rua: evaluation harness for small robot-use LLMs on the SO-101 sim.

Modules:
  families  prompt options and tool-call parsers per model family (no mujoco / torch imports)
  tasks     train and held-out task registry (no mujoco imports)
  env       RuaEnv, the multi-object SO-101 env behind every task
  policies  scripted expert and random floor policies
  libero_env, libero_expert
            LIBERO-Spatial / -Object / LIBERO-PRO Position behind the same text + tool interface
  runner    episode loop against any OpenAI-compatible endpoint, per-episode JSONL
  lineup    the models in the size sweep
"""
