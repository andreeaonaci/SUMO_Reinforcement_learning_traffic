#!/bin/bash
# Re-run of every 3 s (benchmark-timed) learned result after the turn-flag fix
# (fidings sec 115). The bug: _infer_turn_direction read the link's signal-state
# character as a direction, so any lane with a red link was flagged "right".
# Affects own_obs lane flags (both heads) and phase features 7-9 (phase head).
# FRAP, max pressure, fixed time and Braun do not read these flags.
#
#   bash analyse/run_turnfix.sh            # all stages, skip-or-resume
#   STAGES="train eval" bash analyse/run_turnfix.sh
#
# Stages (in order):
#   train    rescofull, phase + indexed, seeds 3 7 11 17 21 25, 5 rounds   (sec 100)
#   eval     trip metrics of every final checkpoint on grid4x4 (holdout),
#            cologne3, ingolstadt7 and the seven unseen networks, plus max
#            pressure / fixed time on each, via eval_ours.py         (sec 103b/109/110/112b)
#   y3       environments_y3, phase + indexed, six seeds              (tab:zeroshot, y3 block)
#   ft       one-episode fine-tune on cologne1/cologne8/ingolstadt21, and
#            3 / 10 episodes on ingolstadt21                          (sec 113c/113e)
#   dose     holdout fine-tune, 1 and 2 rounds, six seeds             (sec 105b)
#   ens      majority vote / weight average of the six phase ckpts    (sec 106)
#
# Every stage is skip-or-resume: safe to kill and relaunch at any time.
set -u
cd "$(dirname "$0")/.."
export SUMO_HOME=${SUMO_HOME:-/usr/share/sumo}
export PYTHONPATH="$SUMO_HOME/tools:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

TF=results/turnfix
mkdir -p $TF/markers $TF/logs $TF/eval
DRIVER=$TF/driver.log
SEEDS="3 7 11 17 21 25"
STAGES=${STAGES:-"eval ft dose ens"}   # y3 now runs in wave 2, concurrently
TRAIN_CONC=${TRAIN_CONC:-4}
EVAL_CONC=${EVAL_CONC:-10}
FT_CONC=${FT_CONC:-4}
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
drain_train() {
  wait 2>/dev/null || true
  while pgrep -f "experiments.federated_training" > /dev/null; do sleep 30; done
}
throttle() { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do sleep 15; done; }
# global: counts eval workers from every driver, including ones a killed driver left running
neval() { pgrep -f "^python baselines/braun/eval_ours.py" | wc -l; }
eval_throttle() { while [ "$(neval)" -ge "$1" ]; do sleep 15; done; }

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
  log "starting $tag"
  ( python -m experiments.federated_training $COMMON --base_dir "$base" $extra $resume \
        >> "$TF/logs/$tag.log" 2>&1
    local rc=$?
    grep -oE "results/run_[0-9_-]+_[0-9]+" "$TF/logs/$tag.log" | tail -1 > "$marker"
    log "finished $tag exit=$rc run_dir=$(cat "$marker")" ) &
  # write the marker as soon as the run dir exists, so a kill mid-run resumes it
  ( for _ in $(seq 60); do
      sleep 10
      local d
      d=$(grep -oE "results/run_[0-9_-]+_[0-9]+" "$TF/logs/$tag.log" 2>/dev/null | tail -1)
      [ -n "$d" ] && { echo "$d" > "$marker"; break; }
    done ) &
}

ckmap() {   # arm (rf_phase | rf_idx | y3_phase | y3_idx) -> file of "seed ckpt"
  local f=$TF/ckpt_$1.txt
  : > "$f"
  for s in $SEEDS; do
    local m=$TF/markers/${1}_s$s.rundir
    [ -f "$m" ] && [ -f "$(cat "$m")/global_round_005.pth" ] && echo "$s $(cat "$m")/global_round_005.pth" >> "$f"
  done
  echo "$f"
}

stage_train() {   # prefix base_dir
  for s in $SEEDS; do
    throttle $TRAIN_CONC; train_one "${1}_phase_s$s" "$2" "--seed $s --phase_relational"
    throttle $TRAIN_CONC; train_one "${1}_idx_s$s"   "$2" "--seed $s"
  done
  drain_train
  log "TRAIN $1 DONE"
}

eval_one() {   # scenario ctrl extra_args
  local scen=$1
  local ctrl=$2
  local extra=$3
  local out=$TF/eval/$scen
  local name
  if [ -f "$ctrl" ]; then name=$(basename "$(dirname "$ctrl")"); else name=$ctrl; fi
  mkdir -p "$out"
  local done_flag=$out/done_$name
  [ -f "$done_flag" ] && return
  # already running (left over from a previous driver): its own subshell writes the flag
  pgrep -f -- "eval_ours.py $ctrl --base_dir .*--out_dir $out( |\$)" > /dev/null && return
  eval_throttle $EVAL_CONC
  ( OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python baselines/braun/eval_ours.py "$ctrl" \
        --base_dir environments_rescofull --pad_to_true_holdout --episodes 5 \
        --out_dir "$out" $extra > "$out/job_$name.log" 2>&1
    local rc=$?
    [ $rc -eq 0 ] && touch "$done_flag"
    echo "EVAL DONE rc=$rc" >> "$out/job_$name.log" ) &
}

stage_eval() {
  local P I
  P=$(ckmap rf_phase)
  I=$(ckmap rf_idx)
  log "eval: $(wc -l < "$P") phase + $(wc -l < "$I") indexed checkpoints"
  local scen
  for scen in holdout city_4 city_6 cologne1 cologne8 ingolstadt21 \
              grid_3x3_drop20 grid_4x4_drop30 grid_5x5_drop20 grid_6x6_drop20; do
    local extra=""
    case $scen in
      holdout) extra="" ;;
      city_*)  extra="--city $scen" ;;
      *)       extra="--config environments_unseen/$scen/config.yaml" ;;
    esac
    for c in max_pressure fixed_time $(awk '{print $2}' "$P" "$I"); do
      eval_one "$scen" "$c" "$extra"
    done
  done
  # no blocking wait: fine-tuning starts while the last evals finish
  log "EVAL ALL LAUNCHED"
}

stage_ft() {
  local P
  P=$(ckmap rf_phase)
  CKMAP=$P ROOT=$TF/unseen_ft MAX_CONCURRENT=$FT_CONC bash analyse/run_unseen_finetune.sh \
      ingolstadt21 cologne8 cologne1 >> $TF/logs/ft.log 2>&1
  for E in 3 10; do
    CKMAP=$P EPISODES=$E ROOT=$TF/unseen_ft_e$E MAX_CONCURRENT=$FT_CONC bash analyse/run_unseen_finetune.sh \
        ingolstadt21 >> $TF/logs/ft.log 2>&1
  done
  log "FT DONE"
}

stage_dose() {
  CKMAP=$(ckmap rf_phase) OUT=$TF/finetune_dose SEEDS="$SEEDS" bash analyse/run_finetune_dose.sh
  log "DOSE DONE"
}

stage_ens() {
  CKMAP=$(ckmap rf_phase) OUT=$TF/ensemble_phase bash analyse/run_ensemble_phase.sh
  log "ENS DONE"
}

log "turnfix driver start, stages: $STAGES, commit $(git rev-parse --short HEAD)"
for st in $STAGES; do
  case $st in
    train) stage_train rf environments_rescofull ;;
    eval)  stage_eval ;;
    y3)    stage_train y3 environments_y3 ;;
    ft)    stage_ft ;;
    dose)  stage_dose ;;
    ens)   stage_ens ;;
  esac
done
log "TURNFIX ALL STAGES DONE"
