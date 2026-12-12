"""Automatic FRAP/MPLight movement tables for networks with no hand-written ones
(the OpenStreetMap city networks of fidings sec 116).

FRAP cannot run at a signal until someone writes, per signal, which lanes serve each
of RESCO's 12 compass movements and which local phase is which movement PAIR. RESCO
ships these by hand for its networks (diagnostics/build_frap_config.py copies them).
Cluj and Timisoara have 68 signals and no such tables, so this script DERIVES them --
an approximation of what a human would author, recorded as an adaptation:

  movement   : heading of the incoming lane's last segment and of the outgoing lane's
               first segment, each rounded to N/E/S/W (90-degree sectors). "S-W" =
               southbound in, westbound out (RESCO's convention). U-turns are skipped.
  lane_sets  : movement -> incoming lanes; lane_sets_outbound: movement -> outgoing lanes.
  act_to_union: each local green phase (sumo-rl order: no 'y', not all red) -> the union
               pair (the 11 pairs of the trained FRAP head) whose two movements the phase
               releases with the most links ('G' counts 2, 'g' 1). A phase releasing only
               one movement of every pair maps to the pair with the most overlap
               ("partial"); a phase releasing none of them is unmapped (FRAP cannot pick it).

    python diagnostics/build_frap_config_osm.py <net.xml> [...] --out configs/resco_frap/osm_cities.json
"""
import argparse
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.environ.get("SUMO_HOME", "/usr/share/sumo"), "tools"))
import sumolib  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = json.load(open(os.path.join(REPO, "configs", "resco_frap", "phase_pairs.json")))
DIRECTIONS, UNION = BASE["directions"], BASE["union_pairs"]
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}


def heading(p0, p1):
    a = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) % 360
    return "E" if a < 45 or a >= 315 else "N" if a < 135 else "W" if a < 225 else "S"


def build(net_path):
    net = sumolib.net.readNet(net_path, withPrograms=True)
    blk = {"act_to_union": {}, "lane_sets": {}, "lane_sets_outbound": {}, "mapping": {}}
    stats = collections.Counter()
    for tls in net.getTrafficLights():
        tid = tls.getID()
        links = {}                                   # link index -> movement
        ls = collections.defaultdict(list)
        lo = collections.defaultdict(list)
        for inl, outl, idx in tls.getConnections():
            si, so = inl.getShape(), outl.getShape()
            hi, ho = heading(si[-2], si[-1]), heading(so[0], so[1])
            if ho == OPP[hi]:
                continue                             # U-turn: not one of RESCO's 12
            m = f"{hi}-{ho}"
            links[idx] = m
            if inl.getID() not in ls[m]:
                ls[m].append(inl.getID())
            if outl.getID() not in lo[m]:
                lo[m].append(outl.getID())
        prog = list(tls.getPrograms().values())[0]
        greens = [p.state for p in prog.getPhases()
                  if "y" not in p.state and (p.state.count("r") + p.state.count("s") != len(p.state))]
        amap, kinds = {}, []
        for a, st in enumerate(greens):
            w = collections.Counter()
            for idx, m in links.items():
                if idx < len(st) and st[idx] in "Gg":
                    w[m] += 2 if st[idx] == "G" else 1
            full = [(w[x] + w[y], u) for u, (x, y) in enumerate(UNION) if w[x] and w[y]]
            part = [(w[x] + w[y], u) for u, (x, y) in enumerate(UNION) if w[x] or w[y]]
            if full:
                amap[a] = max(full)[1]; kinds.append("full")
            elif part:
                amap[a] = max(part)[1]; kinds.append("partial")
            else:
                kinds.append("unmapped")
        stats.update(kinds)
        stats["signals"] += 1
        if not amap:
            stats["signals_uncontrollable"] += 1
        dup = len(amap) - len(set(amap.values()))
        stats["phases_sharing_a_pair"] += dup
        blk["act_to_union"][tid] = {str(k): v for k, v in amap.items()}
        blk["lane_sets"][tid] = dict(ls)
        blk["lane_sets_outbound"][tid] = dict(lo)
        blk["mapping"][tid] = kinds
    return blk, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"directions": DIRECTIONS, "union_pairs": UNION, "derived_automatically": True,
           "training_scenarios": BASE["training_scenarios"], "scenarios": {}, "stats": {}}
    for n in a.nets:
        name = os.path.basename(n).split(".")[0]
        blk, st = build(n)
        out["scenarios"][name] = blk
        out["stats"][name] = dict(st)
        print(name, dict(st))
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
