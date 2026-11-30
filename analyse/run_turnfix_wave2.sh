#!/bin/bash
# Wave 2 of the turn-flag re-run (fidings sec 115): the 2 s (internal-comparison)
# learned results. Waits for wave 1 (analyse/run_turnfix.sh) to finish first.
# Every stage is skip-or-resume, so this is safe to kill and relaunch.
#
#   bash analyse/run_turnfix_wave2.sh
#   STAGES="ctrl c146" bash analyse/run_turnfix_wave2.sh
#
#   y3      environments_y3 (y3 roster, tab:indist), phase + indexed x 6  (moved here from wave 1)
#   ctrl    environments_ctrl_norows (4-phase holdout), phase + indexed x 6  (tab:control, sec 98)
#   c146    environments_c1_4_6 (8-phase grid4x4, 2 s), phase + indexed x 6 (matched comparator for ctrl)
#   dense   environments_dense (3x demand), phase + indexed x 6           (sec 97)
#   budget  20 rounds, c1_4_6, phase + indexed x 6 (FRAP unaffected)      (tab:budget, sec 103)
#   pcft    curriculum vs plain FedAvg, phase head x 6                    (tab:curriculum, sec 102)
#   div     7-city vs 3-city roster, eval on dense, phase head x 6        (sec 108b)
set -u
cd "$(dirname "$0")/.."
export SUMO_HOME=${SUMO_HOME:-/usr/share/sumo}
export PYTHONPATH="$SUMO_HOME/tools:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

TF=results/turnfix
mkdir -p $TF/markers $TF/logs
DRIVER=$TF/driver_wave2.log
SEEDS="3 7 11 17 21 25"
STAGES=${STAGES:-"ctrl c146 dense y3 budget pcft div"}
TRAIN_CONC=${TRAIN_CONC:-5}
MIN_FREE_GB=${MIN_FREE_GB:-6}   # launch a run only if this much RAM is still available
COMMON="--parallel --pad_to_true_holdout --rounds 5 --local_episodes 2 --eval_every 1 \
--eval_episodes 5 --lr 3e-4 --q_entropy_weight 0.05 --aggregation_strategy fedavg"

log() { echo "=== [$(date '+%F %T')] $* ===" >> $DRIVER; }
nrounds() {
  python3 - "$1" <<'PY'
import json, os, sys
f = os.path.join(sys.argv[1], "federated_history.json")
print(len(json.load(open(f))["round"]) if os.path.exists(f) else 0)
PY
}
memfree() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
ntrain() { pgrep -f "experiments.federated_training --parallel" | wc -l; }
drain_train() {
  wait 2>/dev/null || true
  while pgrep -f "experiments.federated_training" > /dev/null; do sleep 30; done
}

train_one() {   # tag base_dir extra_flags
  local tag=$1
  local base=$2
  local extra=$3
  local marker=$TF/markers/$tag.rundir
  local resume=""
  if [ -f "$marker" ]; then
    local rd
    rd=$(cat "$marker")
    local n
    n=$(nrounds "$rd")
    if [ "$n" -ge 5 ]; then log "SKIP $tag (done: $rd)"; return; fi
    if [ -d "$rd" ] && [ "$n" -gt 0 ]; then resume="--resume $rd"; log "$tag resuming $rd ($n rounds)"; fi
  fi
  while [ "$(ntrain)" -ge "$TRAIN_CONC" ] || [ "$(memfree)" -lt "$MIN_FREE_GB" ]; do sleep 20; done
  log "starting $tag"
  ( python -m experiments.federated_training $COMMON --base_dir "$base" $extra $resume \
        >> "$TF/logs/$tag.log" 2>&1
    local rc=$?
    grep -oE "results/run_[0-9_-]+_[0-9]+" "$TF/logs/$tag.log" | tail -1 > "$marker"
    log "finished $tag exit=$rc run_dir=$(cat "$marker")" ) &
  # record the run dir as soon as it exists, so a kill mid-run resumes it
  local d=""
  for _ in $(seq 60); do
    sleep 5
    d=$(grep -oE "results/run_[0-9_-]+_[0-9]+" "$TF/logs/$tag.log" 2>/dev/null | tail -1)
    [ -n "$d" ] && { echo "$d" > "$marker"; break; }
  done
}

stage_train() {   # prefix base_dir
  for s in $SEEDS; do
    train_one "${1}_phase_s$s" "$2" "--seed $s --phase_relational"
    train_one "${1}_idx_s$s"   "$2" "--seed $s"
  done
  # no drain: the next roster's runs fill slots as this one's finish
  log "TRAIN $1 ALL LAUNCHED"
}

# runs concurrently with wave 1 (wave 1 now only evaluates/fine-tunes); RAM guard above
log "wave 2 start, stages: $STAGES, commit $(git rev-parse --short HEAD)"
for st in $STAGES; do
  case $st in
    ctrl)   stage_train ctrl environments_ctrl_norows ;;
    c146)   stage_train c146 environments_c1_4_6 ;;
    y3)     stage_train y3 environments_y3 ;;
    dense)  stage_train dense environments_dense ;;
    budget) drain_train; log "TRAIN STAGES DONE"
            OUT=$TF/budget_sens RUNS=$TF/budget_runs ARMS="phase indexed" SEEDS="$SEEDS" \
              MAX_CONCURRENT=$TRAIN_CONC bash analyse/run_budget_sensitivity.sh
            log "BUDGET DONE" ;;
    pcft)   OUT=$TF/pcft_phase RUNS=$TF/pcft_runs SEEDS="$SEEDS" \
              MAX_CONCURRENT=$TRAIN_CONC bash analyse/run_pcft_phase6.sh
            log "PCFT DONE" ;;
    div)    OUT=$TF/diversity_dense RUNS=$TF/diversity_runs_dense EVAL_BASE=environments_dense \
              SEEDS="$SEEDS" bash analyse/run_diversity.sh
            log "DIV DONE" ;;
  esac
done
drain_train
log "TURNFIX WAVE 2 DONE"
