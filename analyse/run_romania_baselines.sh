#!/bin/bash
# Zero-shot baselines on the OSM city networks (fidings sec 116c): FRAP and Braun.
# Evaluation only, no training on the cities.
#
#   bash analyse/run_romania_baselines.sh [cluj timisoara]
#
# FRAP : the six environments_rescofull 5-round FRAP checkpoints (sec 103b, 3 s), through
#        eval_ours.py like every other arm, with AUTOMATICALLY DERIVED movement tables
#        (configs/resco_frap/osm_cities.json, diagnostics/build_frap_config_osm.py) because
#        RESCO never authored any for these networks. 5 episodes. Out: results/turnfix/eval/<city>/.
# Braun: his six synthfb and six native iteration-85 snapshots (sec 110), his sampled
#        protocol (5 episodes), scenarios from build_resco_scenarios.py cluj timisoara,
#        SUMO seed 12345 = ours. Out: results/braun/eval_cities/.
# Skip-or-resume; safe to stop and relaunch.
set -u
cd "$(dirname "$0")/.."
export SUMO_HOME=${SUMO_HOME:-/usr/share/sumo}
export PYTHONPATH="$SUMO_HOME/tools:${PYTHONPATH:-}"
W=$PWD/.claude/worktrees/rescofull-writeup
CONC=${CONC:-10}
MIN_FREE_GB=${MIN_FREE_GB:-6}
nrun() { pgrep -f "eval_ours.py|eval_braun.py" | wc -l; }
free_gb() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
throttle() { while [ "$(nrun)" -ge "$CONC" ] || [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; do sleep 15; done; }
BE=results/braun/eval_cities
mkdir -p $BE

for city in ${*:-cluj timisoara}; do
  out=results/turnfix/eval/$city
  mkdir -p "$out"
  for s in 3 7 11 17 21 25; do
    ck=$W/$(cat $W/results/rescofull_frap_runs/frap_s$s.rundir)/global_round_005.pth
    name=frap_s$s
    [ -f "$out/done_$name" ] && continue
    throttle
    ( OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python baselines/braun/eval_ours.py "$ck" \
          --base_dir environments_rescofull --pad_to_true_holdout --episodes 5 \
          --config environments_unseen/$city/config.yaml \
          --frap_config configs/resco_frap/osm_cities.json --out_dir "$out" > "$out/job_$name.log" 2>&1
      rc=$?; [ $rc -eq 0 ] && touch "$out/done_$name"; echo "EVAL DONE rc=$rc" >> "$out/job_$name.log" ) &
    sleep 2
  done
  for arm in synthfb native; do
    for s in 3 7 11 17 21 25; do
      snap=$W/results/braun/train/${arm}_s$s/snapshots/movement_policy_iter_0085.pt
      f=$BE/braun_${city}_${arm}_s${s}_it0085_sample.json
      [ -f "$f" ] && continue
      throttle
      ( OMP_NUM_THREADS=1 baselines/braun/bpy.sh $PWD/baselines/braun/eval_braun.py --scenario $city --arm $arm \
            --policy learned-sample --checkpoint "$snap" --episodes 5 --sumo-seed 12345 \
            --tag "_${arm}_s${s}_it85" --out "$PWD/$f" > "$BE/job_${city}_${arm}_s$s.log" 2>&1
        echo "EVAL DONE rc=$?" >> "$BE/job_${city}_${arm}_s$s.log" ) &
      sleep 2
    done
  done
done
wait
echo "ROMANIA BASELINES ALL DONE"
