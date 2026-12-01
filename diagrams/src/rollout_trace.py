"""Record one evaluation episode on the grid4x4 holdout for the qualitative figure.

Same machinery as diagnostics/eval_paper_metrics.py (make_holdout_evaluator,
build_agent, the evaluator's own rule-based controllers), so the episode is the
one the paper's trip metrics are computed from (eval_sumo_seed 12345). Records
the number of halted vehicles in the network every decision step and the
position/speed of every vehicle at the requested snapshot times.

    PYTHONPATH=$SUMO_HOME/tools:. python diagrams/src/rollout_trace.py \
        CKPT|max_pressure|fixed_time --name phase --snap 1800
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from diagnostics.eval_paper_metrics import _RulePolicy, build_agent  # noqa: E402
from experiments.federated_training import (  # noqa: E402
    make_holdout_evaluator, maybe_pad_action_dim_to_true_holdout,
    resolve_city_configs_and_dims)

OUT = os.path.join(os.path.dirname(__file__), "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("controller")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base_dir", default="environments_rescofull")
    ap.add_argument("--snap", type=float, nargs="+", default=[1800.0])
    ap.add_argument("--eval_sumo_seed", type=int, default=12345)
    args = ap.parse_args()

    import traci
    _, (own_dim, nbr_dim, k_max), action_dim, _ = resolve_city_configs_and_dims(args.base_dir)
    action_dim = maybe_pad_action_dim_to_true_holdout(action_dim, args.base_dir)
    ev = make_holdout_evaluator(args.base_dir, (own_dim, nbr_dim, k_max), action_dim,
                                episodes=1, eval_sumo_seed=args.eval_sumo_seed)
    env = ev._get_env()
    if args.controller in ("max_pressure", "fixed_time"):
        if args.controller == "fixed_time" and hasattr(env, "fixed_ts"):
            env.fixed_ts = True
        policy = _RulePolicy(ev, args.controller)
    else:
        state = torch.load(args.controller, map_location="cpu")
        state = state.get("model", state) if isinstance(state, dict) and "model" in state else state
        policy, _ = build_agent(state, k_max, action_dim)

    reset = env.reset()
    obs = reset[0] if isinstance(reset, tuple) else reset
    t0 = float(traci.simulation.getTime())
    series, snaps, done = [], {}, False
    todo = sorted(args.snap)
    while not done:
        obs, _, dones, _ = env.step(policy.act_batch(obs, explore=False))
        t = float(traci.simulation.getTime()) - t0
        vids = traci.vehicle.getIDList()
        halted = sum(1 for v in vids if traci.vehicle.getSpeed(v) < 0.1)
        series.append([t, len(vids), halted])
        if todo and t >= todo[0]:
            snaps[str(todo.pop(0))] = [
                [round(c, 2) for c in traci.vehicle.getPosition(v)]
                + [round(traci.vehicle.getAngle(v), 1), round(traci.vehicle.getSpeed(v), 2)]
                for v in vids]
        done = dones.get("__all__", all(dones.values()) if dones else True)
    ev.close()
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f"rollout_{args.name}.json")
    json.dump({"controller": args.controller, "series": series, "snaps": snaps,
               "net_file": "sumo_rl/nets/RESCO/grid4x4/grid4x4.net.xml"}, open(out, "w"))
    print("saved", out, "steps", len(series), "max halted", max(s[2] for s in series))


if __name__ == "__main__":
    main()
