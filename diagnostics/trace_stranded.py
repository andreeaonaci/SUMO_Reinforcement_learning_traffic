"""Trace where a controller strands vehicles (fidings sec 116e). Wraps eval_ours.py: samples per-edge
halting every 300 s and, at episode end, dumps every vehicle still in (or waiting to enter) the net.

    TRACE_OUT=out.json python diagnostics/trace_stranded.py max_pressure --base_dir environments_rescofull \\
        --pad_to_true_holdout --episodes 1 --config environments_unseen/timisoara_heavy/config.yaml --out_dir /tmp/x
"""
import collections, json, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'baselines/braun')); sys.path.insert(0, REPO)
import eval_ours
from diagnostics import eval_paper_metrics as epm
OUT = os.environ['TRACE_OUT']
orig = epm.run_episode

def traced(env, policy, traci):
    samples = []
    class P:
        def act_batch(self, obs, explore=False):
            t = traci.simulation.getTime()
            if int(t) % 300 < 5:
                halt = {e: traci.edge.getLastStepHaltingNumber(e) for e in traci.edge.getIDList() if not e.startswith(':')}
                top = sorted(halt.items(), key=lambda x: -x[1])[:8]
                samples.append({'t': t, 'vehicles': traci.vehicle.getIDCount(), 'halting_total': sum(halt.values()), 'top': top})
            return policy.act_batch(obs, explore=explore)
    m = orig(env, P(), traci)
    t = traci.simulation.getTime()
    left = []
    for v in traci.vehicle.getIDList():
        left.append({'id': v, 'edge': traci.vehicle.getRoadID(v), 'lane': traci.vehicle.getLaneID(v),
                     'speed': traci.vehicle.getSpeed(v), 'acc_wait': traci.vehicle.getAccumulatedWaitingTime(v),
                     'route': list(traci.vehicle.getRoute(v)), 'route_idx': traci.vehicle.getRouteIndex(v)})
    pending = list(traci.simulation.getPendingVehicles())
    json.dump({'end_t': t, 'samples': samples, 'left': left, 'pending': pending,
               'metrics': {k: m[k] for k in ('delay', 'arrived') if k in m}}, open(OUT, 'w'))
    return m

epm.run_episode = traced
sys.argv = ['eval_ours.py'] + sys.argv[1:]
eval_ours.main()
