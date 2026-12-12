"""Six-seed summary of every arm on the city networks (fidings sec 116), in the paper's
metrics: `delay` (eval_paper_metrics, the delay used everywhere else in the paper) and
completion. |diff|/SE is unpaired (rule-based arms are deterministic, SE 0).

    python analyse/summarize_cities.py [cluj timisoara cluj_heavy timisoara_heavy]
"""
import glob
import json
import math
import statistics as st
import sys


def arm(files):
    out = []
    for f in sorted(files):
        e = json.load(open(f))["episodes"]
        out.append((st.mean(x["delay"] for x in e), 100 * st.mean(x["completion"] for x in e)))
    return out


def se(xs):
    return st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0


def z(a, b):
    s = math.sqrt(se(a) ** 2 + se(b) ** 2)
    return abs(st.mean(a) - st.mean(b)) / s if s else float("inf")


for city in sys.argv[1:] or ["cluj", "timisoara", "cluj_heavy", "timisoara_heavy"]:
    d = f"results/turnfix/eval/{city}"
    arms = {"phase": arm(glob.glob(f"{d}/ours_*_phase_*.json")),
            "indexed": arm(glob.glob(f"{d}/ours_*_indexed_*.json")),
            "frap": arm(glob.glob(f"{d}/ours_*_frap_*.json")),
            "braun_synthfb": arm(glob.glob(f"results/braun/eval_cities/braun_{city}_synthfb_s*_it0085_sample.json")),
            "braun_native": arm(glob.glob(f"results/braun/eval_cities/braun_{city}_native_s*_it0085_sample.json")),
            "max_pressure": arm(glob.glob(f"{d}/ours_*_max_pressure_*.json")),
            "fixed_time": arm(glob.glob(f"{d}/ours_*_fixed_time_*.json"))}
    print(f"== {city}")
    P = arms["phase"]
    for k, v in arms.items():
        if not v:
            print(f"  {k:14s} (no results)")
            continue
        dl, cp = [x[0] for x in v], [x[1] for x in v]
        line = (f"  {k:14s} n={len(v)} delay {st.mean(dl):6.1f}±{se(dl):4.1f}  compl {st.mean(cp):5.1f}±{se(cp):3.1f}"
                f"  [{min(cp):.1f}-{max(cp):.1f}]")
        if k != "phase" and P:
            pd, pc = [x[0] for x in P], [x[1] for x in P]
            line += f"  |d|/SE vs phase: delay {z(pd, dl):.2f} compl {z(pc, cp):.2f}"
            if len(v) == 1:
                line += f"  phase seeds lower delay {sum(x < dl[0] for x in pd)}/{len(pd)}"
        print(line)
