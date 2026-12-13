# Romanian unseen-city test networks (evaluation only, never trained on)

Main-road extracts of two real city centres, built 2026-12-08/09 (fidings sec 116).
Configs: `environments_unseen/cluj/config.yaml`, `environments_unseen/timisoara/config.yaml`.

| city | bbox (S,W,N,E) | signals | green phases | departures | demand |
|---|---|---|---|---|---|
| Cluj-Napoca | 46.760,23.570,46.782,23.612 | 23 | 2-4 | 3174 | `make_routes.py cluj 0.7` |
| Timisoara | 45.738,21.205,45.768,21.250 | 45 | 2-4 | 1047 | `make_routes.py timisoara 2.5` |

Cluj: parallel WSW-ENE boulevards with cross streets (grid-like). Timisoara: ring
boulevards around the centre with radial roads (circular). `<city>.png` shows each network.
No signal has more green phases (4) than the training maximum (5, arterial4x4), so the
indexed head has no untrained rows here: these test the representation, not the dead-row defect.

## How they were built
1. Overpass query: highway = motorway|trunk|primary|secondary|tertiary (+ _link) in the bbox
   -> `<city>.osm.xml` (OpenStreetMap data, (c) OpenStreetMap contributors, ODbL).
2. netconvert --geometry.remove --roundabouts.guess --ramps.guess --junctions.join
   --junctions.join-dist 20 --tls.guess-signals --tls.join --tls.join-dist 30
   --tls.discard-simple --tls.default-type static --tls.yellow.time 3
   --remove-edges.isolated --keep-edges.components 1 --edges.join --no-turnarounds.tls
   --remove-edges.by-vclass pedestrian,bicycle,tram,rail_urban,rail
3. Signals with fewer than 2 green phases (pedestrian-only) unset with --tls.unset.
4. Layout repairs (`netcheck.py` finds them):
   - Timisoara: removed 3 entry edges that could reach only 2 of 25 exits and 1 edge that
     led nowhere (`--remove-edges.explicit -199886353#1,1138942353#0,274939806,1138959017#0`).
     Cluj: removed the stub `-464719212` (reachable only by a U-turn).
   - Both: netconvert left 129 (Timisoara) / 45 (Cluj) edges shorter than one car, many
     0.2 m. One of them (4-lane, 0 m, after a 3-lane boulevard split into three 1-lane
     edges) jammed max pressure permanently. The nodes at both ends of every such edge
     were joined (`mkjoin.py` -> `joinfix.py`, which round-trips through plain XML and
     skips join groups that crash netconvert 1.27; the joins used are in
     `<city>_joins.nod.xml`). Left 28 / 11 short edges. Signal programs were re-guessed
     by netconvert (static, 3 s yellow), then 1-phase signals unset again.
   - Final check: every entry reaches every exit, no trap edges.
5. Demand (`make_routes.py`): randomTrips --fringe-factor 10 --min-distance 300 --seed 42
   --validate, departures only in [0, 3000) s so the last 10 minutes are empty and
   vehicles can finish; routes longer than 2x the straight-line distance are dropped
   (they loop through the centre only because side streets were removed: 26% in Cluj,
   13% in Timisoara).

**Signal programs are netconvert's guesses, not the real city timings, and demand is
synthetic.** Disclose this beside any number.

## Calibration probe (eval_ours.py, 1 episode, 3600 s, no teleport)
| network | departures | max pressure delay / completion | fixed time delay / completion |
|---|---|---|---|
| Cluj (chosen) | 3174 | 68.5 s / 100.0% | 147.9 s / 98.3% |
| Cluj, lighter (p1.0) | 2197 | 56.9 s / 100.0% | 116.7 s / 100.0% |
| Timisoara (chosen) | 1047 | 73.4 s / 96.8% | 110.1 s / 100.0% |
| Timisoara, heavier (p1.5) | 1734 | 66.9 s / 92.8% | 113.4 s / 98.8% |

Before the layout repairs Timisoara stranded 21-34% of vehicles under max pressure at every
demand level, even 600 veh/h (queues waiting > 2000 s next to the 0 m edge above).
The heavier Timisoara level still strands 7% under max pressure, so the lighter one is used.

## Heavy versions (fidings §116d, §116e)

`cluj/cluj_heavy.rou.xml` (`make_routes.py cluj 0.5 3000 2.0 _heavy`, 4450 departures) and
`timisoara/timisoara_heavy.rou.xml` (`make_routes.py timisoara 1.2 3000 2.0 _heavy`, 2164),
configs `environments_unseen/{cluj,timisoara}_heavy/`. Heaviest level at which one rule-based
controller still completes almost everything (Cluj: max pressure 98.9%, fixed time 79.4%;
Timișoara: fixed time 100%, max pressure 90.2%).

Known layout weakness at heavy demand: in Timișoara two thirds of max pressure's unfinished
trips are in or behind a 160 m gridlock loop around one block
(`427621919#0 → 427621922#0 → 231455200#0 → 197172651#0 → 186906801#0 → 718867556`) between three
netconvert-merged signals. Cause (fidings §116f): at `cluster_1976530827_…` max pressure keeps
the green on `-427766421`, whose 11.7 m exit `718867556` holds one blocked car, so its pressure
stays highest. Trace with `diagnostics/trace_stranded.py` / `diagnostics/trace_gridlock.py`.
