"""Command line. The dashboard runs every job through this, as a subprocess.

    python -m tensquared.cli demos --task sort_cubes --n 120
    python -m tensquared.cli train --task sort_cubes --steps 8000
    python -m tensquared.cli eval --task sort_cubes --n 30
    python -m tensquared.cli diagnose --task sort_cubes --n 8
    python -m tensquared.cli dagger --task sort_cubes --n 30
    python -m tensquared.cli loop --task sort_cubes --rounds 2
    python -m tensquared.cli teacher-check --task sort_cubes
    python -m tensquared.cli mission --task sort_cubes --steps '["put the red cube in the bin"]'
    python -m tensquared.cli robot-deploy --task pick_cube --target sim --seconds 10
    python -m tensquared.cli robot-llm --llm-task place --no-arm 1      # LLM + camera, dry run, no arm
    python -m tensquared.cli agent --session <id> --prompt "..."

Progress events are printed as JSON lines prefixed with "@@event ".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback


def emit(event: dict) -> None:
    event.setdefault("ts", time.time())
    print("@@event " + json.dumps(event, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)), flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tensquared")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, **opts):
        sp = sub.add_parser(name)
        sp.add_argument("--task", default="")
        for k, (typ, default) in opts.items():
            sp.add_argument(f"--{k.replace('_', '-')}", type=typ, default=default)
        return sp

    add("teacher-check", n=(int, 30))
    add("demos", n=(int, 60), paired=(int, 1))
    add("diagnose", n=(int, 8), version=(int, None))
    add("train", steps=(int, None), policy=(str, None), from_scratch=(int, 0))
    add("eval", n=(int, 30), version=(int, None))
    add("dagger", n=(int, 25), version=(int, None), beta=(float, 0.2))
    add("loop", rounds=(int, 2), demos=(int, 60), dagger_n=(int, 25), eval_n=(int, 30), train_steps=(int, None))
    add("clear-data")
    add("agent", session=(str, ""), prompt=(str, ""), image=(str, None), max_turns=(int, 80))
    add("mission", goal=(str, ""), steps=(str, ""), target=(str, "sim"), seed=(int, 0))
    add("robot-mirror", role=(str, "follower"))
    add("robot-calibrate", role=(str, "follower"))
    add("robot-teleop", instruction=(str, None), max_seconds=(float, 30.0))
    add("robot-deploy", version=(int, None), seconds=(float, 20.0), dry_run=(int, 0), instruction=(str, None),
        target=(str, "real"), seed=(int, 0))
    add("robot-llm", llm_task=(str, "place"), seconds=(float, 90.0), real=(int, 0), no_arm=(int, 0),
        url=(str, None), model=(str, None), mode=(str, None))
    add("robot-touch-table", touches=(int, 3))
    a = p.parse_args(argv)

    from . import data, pipeline
    try:
        if a.cmd == "teacher-check":
            pipeline.eval_teacher(a.task, a.n, emit)
        elif a.cmd == "demos":
            pipeline.generate_demos(a.task, a.n, emit, paired=bool(a.paired))
        elif a.cmd == "diagnose":
            pipeline.diagnose(a.task, a.n, emit, version=a.version)
        elif a.cmd == "train":
            pipeline.train(a.task, emit, steps=a.steps, policy=a.policy, from_scratch=bool(a.from_scratch))
        elif a.cmd == "eval":
            pipeline.evaluate(a.task, a.n, emit, version=a.version)
        elif a.cmd == "dagger":
            pipeline.dagger(a.task, a.n, emit, version=a.version, beta=a.beta)
        elif a.cmd == "loop":
            pipeline.sim_loop(a.task, a.rounds, a.demos, a.dagger_n, a.eval_n, a.train_steps, emit)
        elif a.cmd == "clear-data":
            data.clear(a.task)
            emit({"type": "log", "msg": "Deleted all recorded episodes"})
        elif a.cmd == "agent":
            from .agent import run_agent
            run_agent(a.session, a.prompt, emit, image_path=a.image, max_turns=a.max_turns)
        elif a.cmd == "mission":
            from . import missions
            steps = json.loads(a.steps) if a.steps else None
            if steps:
                missions.run_steps(a.task, steps, emit, a.target, a.seed)
            else:
                missions.run_planner(a.task, a.goal, emit, a.target, a.seed)
        elif a.cmd == "robot-mirror":
            from .hardware import runtime
            runtime.mirror(emit, a.role, a.task or None)
        elif a.cmd == "robot-calibrate":
            from .hardware import runtime
            runtime.calibrate(emit, a.role)
        elif a.cmd == "robot-teleop":
            from .hardware import runtime
            runtime.teleop(emit, a.task, a.instruction, a.max_seconds)
        elif a.cmd == "robot-deploy":
            from .hardware import runtime
            runtime.deploy(emit, a.task, a.version, a.seconds, bool(a.dry_run), a.instruction, a.target, a.seed)
        elif a.cmd == "robot-llm":
            # Dry run unless --real 1: torque off, commands logged, nothing written to the motors.
            from .hardware import real_llm
            real_llm.run(emit, a.llm_task, a.seconds, dry_run=not a.real, no_arm=bool(a.no_arm),
                         url=a.url, model=a.model, mode=a.mode)
        elif a.cmd == "robot-touch-table":
            from .hardware import real_llm
            real_llm.touch_table(emit, a.touches)
    except Exception as e:
        emit({"type": "error", "msg": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]})
        return 1
    emit({"type": "done"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
