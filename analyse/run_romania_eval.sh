#!/bin/bash
# Zero-shot evaluation of the post-fix (sec 115) Benchmark checkpoints on the two
# OpenStreetMap city networks (sec 116): Cluj-Napoca and Timisoara. Evaluation only.
#
#   bash analyse/run_romania_eval.sh            # both cities
#   bash analyse/run_romania_eval.sh cluj       # one city
#
# Controllers: max pressure, fixed time, the six rf_phase and six rf_idx final-round
# checkpoints (results/turnfix/markers). Same pipeline as every unseen-network trip number:
# baselines/braun/eval_ours.py, 5 episodes. Out: results/turnfix/eval/<city>/.
# Skip-or-resume per controller (done_<name> flag); safe to stop and relaunch.
set -u
cd "$(dirname "$0")/.."
export SUMO_HOME=${SUMO_HOME:-/usr/share/sumo}
export PYTHONPATH="$SUMO_HOME/tools:${PYTHONPATH:-}"
TF=results/turnfix
EVAL_CONC=${EVAL_CONC:-10}
MIN_FREE_GB=${MIN_FREE_GB:-6}
neval() { pgrep -f "^python baselines/braun/eval_ours.py" | wc -l; }
free_gb() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
throttle() { while [ "$(neval)" -ge "$EVAL_CONC" ] || [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; do sleep 15; done; }

ckpts=""
for arm in rf_phase rf_idx; do
  for s in 3 7 11 17 21 25; do
    m=$TF/markers/${arm}_s$s.rundir
    [ -f "$m" ] && [ -f "$(cat "$m")/global_round_005.pth" ] && ckpts="$ckpts $(cat "$m")/global_round_005.pth"
  done
done

for city in ${*:-cluj timisoara}; do
  out=$TF/eval/$city
  mkdir -p "$out"
  for c in max_pressure fixed_time $ckpts; do
    if [ -f "$c" ]; then name=$(basename "$(dirname "$c")"); else name=$c; fi
    [ -f "$out/done_$name" ] && continue
    pgrep -f -- "eval_ours.py $c --base_dir .*--out_dir $out( |\$)" > /dev/null && continue
    throttle
    ( OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python baselines/braun/eval_ours.py "$c" \
          --base_dir environments_rescofull --pad_to_true_holdout --episodes 5 \
          --config environments_unseen/$city/config.yaml --out_dir "$out" > "$out/job_$name.log" 2>&1
      rc=$?
      [ $rc -eq 0 ] && touch "$out/done_$name"
      echo "EVAL DONE rc=$rc" >> "$out/job_$name.log" ) &
    sleep 2
  done
done
wait
echo "ROMANIA EVAL ALL DONE"
