"""Time-resolved gridlock trace for one controller (fidings sec 116f).

Wraps eval_ours.py like trace_stranded.py. Every decision step (5 s) it records
  * vehicles / halted vehicles on each LOOP edge and inside the loop signals' junction boxes;
  * network-wide "green into a full lane": signal links showing green whose outgoing lane is
    already full (no room for one more car: (vehicles + 1) x 7.5 m > lane length), counted per link-step, split into links of
    the loop signals and all others;
At the end it dumps every vehicle still in the net (as trace_stranded.py).

MP_VARIANT=guard swaps max pressure for a spillback-guarded variant: a link whose outgoing lane is
full contributes nothing to its phase's pressure. Used as the causal test of the mechanism.

    TRACE_OUT=out.json [MP_VARIANT=guard] python diagnostics/trace_gridlock.py CTRL \
        --base_dir environments_rescofull --pad_to_true_holdout --episodes 1 \
        --config environments_unseen/timisoara_heavy/config.yaml --out_dir /tmp/x
"""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'baselines/braun'))
sys.path.insert(0, REPO)
import eval_ours  # noqa: E402
from diagnostics import eval_paper_metrics as epm  # noqa: E402
from federated import evaluator as fev  # noqa: E402

OUT = os.environ['TRACE_OUT']
LOOP = os.environ.get('LOOP_EDGES', '427621919#0,427621922#0,231455200#0,197172651#0,186906801#0,718867556').split(',')
VEH_LEN = 7.5  # 5 m car + 2.5 m min gap (SUMO default passenger type)


def _full(sumo, lane, cache):
    if lane not in cache:
        cache[lane] = sumo.lane.getLength(lane)
    # no room for one more car: a 12 m lane holding one car counts as full
    return (sumo.lane.getLastStepVehicleNumber(lane) + 1) * VEH_LEN > cache[lane]


if os.environ.get('MP_VARIANT') == 'guard':
    _orig_mp = fev.HoldoutEvaluator._max_pressure_action
    _lens = {}

    def _guarded(self, ts_id, obs):
        valid = np.flatnonzero(obs["action_mask"] > 0.5)
        base = self._unwrap_base_env(self._get_env())
        ts_map, sumo = getattr(base, 'traffic_signals', None), getattr(base, 'sumo', None)
        if len(valid) == 0 or not isinstance(ts_map, dict) or sumo is None or ts_id not in ts_map:
            return _orig_mp(self, ts_id, obs)
        links = sumo.trafficlight.getControlledLinks(ts_id)
        phases = list(ts_map[ts_id].green_phases)
        best, best_p = int(valid[0]), None
        for a in valid:
            if a >= len(phases):
                continue
            p = 0.0
            for i, ch in enumerate(phases[a].state):
                if ch not in 'Gg' or i >= len(links):
                    continue
                for link in links[i] or []:
                    if not _full(sumo, link[1], _lens):  # the only change: skip movements into full lanes
                        p += sumo.lane.getLastStepVehicleNumber(link[0]) - sumo.lane.getLastStepVehicleNumber(link[1])
            if best_p is None or p > best_p:
                best, best_p = int(a), p
        return best

    fev.HoldoutEvaluator._max_pressure_action = _guarded

_orig_run = epm.run_episode


def traced(env, policy, traci):
    series, lens, links_by_tls = [], {}, {}
    loop_tls, loop_via = set(), set()

    class P:
        def act_batch(self, obs, explore=False):
            t = traci.simulation.getTime()
            if not links_by_tls:
                for tl in traci.trafficlight.getIDList():
                    links_by_tls[tl] = traci.trafficlight.getControlledLinks(tl)
                    for lk in links_by_tls[tl]:
                        for link in lk or []:
                            if link[0].rsplit('_', 1)[0] in LOOP or link[1].rsplit('_', 1)[0] in LOOP:
                                loop_tls.add(tl)
                for tl in loop_tls:
                    loop_via.update(link[2] for lk in links_by_tls[tl] for link in lk or [] if len(link) > 2)
            g_full = {'loop': 0, 'other': 0}
            g_total = {'loop': 0, 'other': 0}
            for tl, lk in links_by_tls.items():
                st = traci.trafficlight.getRedYellowGreenState(tl)
                k = 'loop' if tl in loop_tls else 'other'
                for i, ch in enumerate(st):
                    if ch not in 'Gg' or i >= len(lk):
                        continue
                    for link in lk[i] or []:
                        g_total[k] += 1
                        g_full[k] += _full(traci, link[1], lens)
            boxes = sum(traci.lane.getLastStepVehicleNumber(l) for l in loop_via)
            series.append({
                't': t, 'vehicles': traci.vehicle.getIDCount(),
                'loop_veh': sum(traci.edge.getLastStepVehicleNumber(e) for e in LOOP),
                'loop_halt': sum(traci.edge.getLastStepHaltingNumber(e) for e in LOOP),
                'loop_mean_speed': float(np.mean([traci.edge.getLastStepMeanSpeed(e) for e in LOOP])),
                'loop_boxes': boxes,
                'green_full': g_full, 'green_total': g_total,
                'loop_tls_state': {tl: traci.trafficlight.getRedYellowGreenState(tl) for tl in loop_tls},
            })
            return policy.act_batch(obs, explore=explore)

    m = _orig_run(env, P(), traci)
    def _foes(v):
        try:
            return [list(f)[:2] + [traci.vehicle.getRoadID(f[0]), traci.vehicle.getSpeed(f[0])]
                    for f in traci.vehicle.getJunctionFoes(v, 30.0)][:5]
        except Exception as e:  # older SUMO without getJunctionFoes
            return str(e)[:60]

    def _detail(v):
        lane = traci.vehicle.getLaneID(v)
        leader = traci.vehicle.getLeader(v, 50.0)
        tls = traci.vehicle.getNextTLS(v)
        return {'id': v, 'edge': traci.vehicle.getRoadID(v), 'lane': lane, 'speed': traci.vehicle.getSpeed(v),
                'pos': traci.vehicle.getLanePosition(v), 'lane_len': traci.lane.getLength(lane),
                'leader': [leader[0], traci.vehicle.getRoadID(leader[0]), leader[1]] if leader else None,
                'next_tls': [list(x) for x in tls[:1]],
                'foes': _foes(v),
                'route': list(traci.vehicle.getRoute(v)), 'route_idx': traci.vehicle.getRouteIndex(v)}
    left = [_detail(v) for v in traci.vehicle.getIDList()]
    controlled = {tl: traci.trafficlight.getControlledLinks(tl) for tl in loop_tls}
    json.dump({'loop_tls': sorted(loop_tls), 'loop_links': controlled, 'series': series, 'left': left,
               'pending': list(traci.simulation.getPendingVehicles()),
               'metrics': {k: m[k] for k in ('delay', 'arrived', 'completion') if k in m}}, open(OUT, 'w'))
    return m


epm.run_episode = traced
if __name__ == '__main__':
    sys.argv = ['eval_ours.py'] + sys.argv[1:]
    eval_ours.main()
