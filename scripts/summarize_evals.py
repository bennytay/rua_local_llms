#!/usr/bin/env python
"""Tables and integrity checks for the step 4 evals, from results/<run>/<label>.jsonl.

  python scripts/summarize_evals.py                 # every sft_* and scripted_* run
  python scripts/summarize_evals.py sft_libero_50   # chosen runs
Per run and label: success per task group, time per turn (median / p90), and the checks that
matter before quoting a number (episodes per task, duplicates, harness errors, malformed calls)."""
import collections
import glob
import json
import statistics as st
import sys

runs = sys.argv[1:] or sorted({p.split("/")[1] for p in glob.glob("results/sft_*/*.jsonl") + glob.glob("results/scripted_*/*.jsonl")})
for run in runs:
    print(f"\n== {run}")
    for f in sorted(glob.glob(f"results/{run}/*.jsonl")):
        r = [json.loads(line) for line in open(f)]
        if not r:
            continue
        group = lambda t: t.rsplit("_", 1)[0] if t.startswith("libero") else t  # noqa: E731
        n, c, per = collections.Counter(), collections.Counter(), collections.defaultdict(lambda: [0, 0])
        for d in r:
            n[group(d["task"])] += 1
            c[group(d["task"])] += bool(d["success"])
            per[d["task"]][0] += bool(d["success"])
            per[d["task"]][1] += 1
        t = sorted(x for d in r for x in d["turn_times_s"]) if r[0]["family"] != "baseline" else []
        timing = f"t/turn {st.median(t):.2f}/{t[int(.9 * (len(t) - 1))]:.2f} s" if t else "t/turn -"
        counts = set(v[1] for v in per.values())
        dups = len(r) - len({(d["task"], d["seed"]) for d in r})
        print(f"{f.split('/')[-1][:-6]}: " + ", ".join(f"{k} {c[k]}/{n[k]}" for k in n) + f" | {timing}")
        print(f"   check: {len(per)} tasks, episodes per task {sorted(counts)}, duplicates {dups}, "
              f"errors {sum(1 for d in r if d['error'])}, malformed-call episodes {sum(1 for d in r if d['n_malformed'])}, "
              f"failures ending 'said done' {sum(1 for d in r if not d['success'] and d['end_reason'] == 'said_done')}/{sum(1 for d in r if not d['success'])}")
        if any(k.startswith("libero") for k in per):
            print("   per task: " + " ".join(f"{k.replace('libero_', '')}={v[0]}" for k, v in per.items()))
