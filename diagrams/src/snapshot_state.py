"""Record one real decision of the trained phase-relational policy on grid4x4.

Runs the headline checkpoint greedily on the unseen grid4x4 network up to
SNAP_T seconds, then stores everything the figures draw for one intersection:
its observation tensors, phase descriptors, attention weights, Q-values and
chosen phase, plus the positions of every vehicle and every signal state.

    PYTHONPATH=$SUMO_HOME/tools:. python diagrams/src/snapshot_state.py
"""
import json
import os
import sys

import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from diagnostics.eval_paper_metrics import build_agent  # noqa: E402
from environments.federated_env import ActionMaskPadder, build_federated_env  # noqa: E402
from agents.dqn import _collate, _collate_phase_feats  # noqa: E402

# turn-flag re-run (fidings sec 115), seed 3; pre-fix: results/run_2026_09_09-01_29_50_1483406/global_fed.pth
CKPT = os.environ.get("CKPT", "results/run_2026_11_30-01_29_20_181713/global_round_005.pth")
CFG = "environments_rescofull/city_5_holdout/config.yaml"
SNAP_T = float(os.environ.get("SNAP_T", 600))
MIN_HALT = int(os.environ.get("MIN_HALT", 12))
OUT = os.path.join(os.path.dirname(__file__), "data", "snapshot_grid4x4.json")


def main():
    cfg = yaml.safe_load(open(CFG))
    env = ActionMaskPadder(build_federated_env(cfg), 8)
    state = torch.load(CKPT, map_location="cpu")
    state = state.get("model", state) if isinstance(state, dict) and "model" in state else state
    agent, _ = build_agent(state, 8, 8)
    net = agent.q

    attn_w = {}
    net.attn_layers[0].register_forward_hook(
        lambda m, i, o: attn_w.__setitem__("w", o[1].detach().clone()))

    import traci
    obs = env.reset()
    obs = obs[0] if isinstance(obs, tuple) else obs
    np.random.seed(0)
    t = 0.0
    def halting(ts):
        return sum(traci.lane.getLastStepHaltingNumber(l)
                   for l in set(traci.trafficlight.getControlledLanes(ts)))
    inner = env.env
    ts_ids = sorted(obs)
    target = None
    while t < 3600:
        obs, _, _, _ = env.step(agent.act_batch(obs, explore=False))
        t = float(traci.simulation.getTime())
        if t < SNAP_T:
            continue
        cand = max(ts_ids, key=halting)
        if os.environ.get("SCAN"):
            print("SCAN", t, cand, halting(cand), flush=True)
            continue
        if halting(cand) >= MIN_HALT and inner.neighbor_graph.neighbors_of(cand):
            target = cand
            break
    assert target is not None, "no congested moment found"
    o = obs[target]
    own, nbr, nmask, hop, _ = _collate([o], "cpu")
    pf = _collate_phase_feats([o], "cpu", 8, 10)
    with torch.no_grad():
        q = net.forward_phase(own, nbr, nmask, pf, hop)[0].numpy()
        h = net.head(net._combined_features(own, nbr, nmask, hop))[0].numpy()
    amask = np.asarray(o["action_mask"], dtype=float)
    qm = np.where(amask > 0.5, q, -np.inf)

    ts_obj = inner.env.traffic_signals[target] if hasattr(inner, "env") and hasattr(inner.env, "traffic_signals") else None
    green_states = [p.state for p in ts_obj.green_phases] if ts_obj else []

    veh = []
    for v in traci.vehicle.getIDList():
        x, y = traci.vehicle.getPosition(v)
        veh.append([round(x, 2), round(y, 2), round(traci.vehicle.getAngle(v), 1),
                    round(traci.vehicle.getSpeed(v), 2)])

    snap = {
        "checkpoint": CKPT, "net_file": cfg["net_file"], "time": t, "target": target,
        "neighbors": inner.neighbor_graph.neighbors_of(target)[:8],
        "own_obs": np.asarray(o["own"]).round(4).tolist(),
        "neighbor_obs": np.asarray(o["neighbors"]).round(4).tolist(),
        "neighbor_mask": np.asarray(o["neighbor_mask"]).tolist(),
        "hop_dist": np.asarray(o["hop_dist"]).tolist(),
        "phase_feats": np.asarray(o["phase_feats"]).round(4).tolist(),
        "action_mask": amask.tolist(),
        "q": q.round(4).tolist(),
        "chosen": int(np.argmax(qm)),
        "h": h.round(4).tolist(),
        "attention": attn_w["w"][0, 0].numpy().round(4).tolist() if "w" in attn_w else None,
        "green_states": green_states,
        "controlled_links": [[l[0][0], l[0][1]] if l else None
                             for l in traci.trafficlight.getControlledLinks(target)],
        "signal_state": {ts: traci.trafficlight.getRedYellowGreenState(ts) for ts in ts_ids},
        "current_phase": int(ts_obj.green_phase) if ts_obj else None,
        "vehicles": veh,
    }
    # re-run the forward for the attention of the target alone
    with open(OUT, "w") as fh:
        json.dump(snap, fh)
    print("target", target, "t", t, "chosen", snap["chosen"], "q", snap["q"])
    print("mask", amask, "nbrs", snap["neighbors"])
    env.close()


if __name__ == "__main__":
    main()
