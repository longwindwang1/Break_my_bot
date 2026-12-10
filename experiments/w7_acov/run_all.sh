#!/usr/bin/env bash
# W7, reduced (JEPA dropped 2026-12-10): does whitening the ensemble's residuals (A_cov) detect better than the
# deployed diagonal surprisal (A)? Plan, protocol and decision rule: experiments/w7_acov/README.md.
# Run from the repo root, one GPU job at a time (8 GB laptop):
#
#   experiments/w7_acov/run_all.sh                  # train report summary
#   experiments/w7_acov/run_all.sh summary          # tables + paired bootstrap only
#
# Stages
#   train    A seeds 1-2: the W4-5 ensemble retrained with the deployed run's settings (train.py defaults:
#            20 epochs, batch 1024, lr 1e-3, K 5, 5 members, 3 x 512) on w4_train_nominal, fall head refit on w4_train
#   report   models.world_model_jepa.compare select + report for A (deployed, seed 0), A@s1, A@s2. Every ensemble
#            gives two detectors: NAME (diagonal weightings, the W5 grid) and NAME_cov (maha_* weightings)
#   summary  tables, paired bootstrap of every group vs A, figures -> $OUT/results.json
# Every stage skips work whose output already exists, so the script can be re-run after an interruption.
set -euo pipefail

PY=${PY:-~/miniforge3/envs/env_isaaclab/bin/python}
DATA=${DATA:-logs/wm_data}
OUT=${OUT:-experiments/w7_acov}
A_RUN=${A_RUN:-logs/wm/2026-11-07_22-45-27_w4_wm_nominal}
RUNS=${RUNS:-logs/wm}
TRAIN=$DATA/w4_train_nominal  # normal physics only (dynamics); ice and pushes must stay surprising
FALL=$DATA/w4_train           # full randomization (fall heads)
LOGS=$OUT/logs
mkdir -p "$LOGS" "$OUT/models"
STAGES=${*:-train report summary}
PYR() { env -u PYTHONPATH -u AMENT_PREFIX_PATH $PY "$@"; }  # ROS Humble's PYTHONPATH must not leak in

rundir() { ls -d "$RUNS"/*_"$1" 2>/dev/null | tail -1 || true; }
has() { for s in $STAGES; do [ "$s" = "$1" ] && return 0; done; return 1; }
stamp() { echo "[w7_acov] $* ($(date +%H:%M))"; }

if has train; then
  for s in 1 2; do
    name=w7_A_s$s
    r=$(rundir "$name")
    if [ -n "$r" ] && [ -f "$r/model_fall.pt" ]; then stamp "$name done: $r"; continue; fi
    stamp "train $name"
    PYR -m models.world_model.train --data "$TRAIN" --name "$name" --seed "$s" --out_root "$RUNS" > "$LOGS/$name.log" 2>&1
    stamp "refit fall head $name"
    PYR -m models.world_model.refit_fall --run "$(rundir "$name")" --data "$FALL" >> "$LOGS/$name.log" 2>&1
  done
fi

if has report; then
  for spec in "A=$A_RUN" "A@s1=$(rundir w7_A_s1)" "A@s2=$(rundir w7_A_s2)"; do
    name=${spec%%=*}; run=${spec#*=}
    if [ -f "$OUT/models/$name/report.json" ]; then stamp "$name report done"; continue; fi
    if [ -z "$run" ] || [ ! -f "$run/model_fall.pt" ]; then echo "[w7_acov] missing checkpoint for $name; run the train stage" >&2; exit 1; fi
    stamp "select + report $name ($run)"
    PYR -m models.world_model_jepa.compare --stage select report --model "$name=ensemble:$run/model_fall.pt" \
      --data "$DATA" --train_split "$TRAIN" --out "$OUT" > "$LOGS/compare_$name.log" 2>&1
  done
fi

if has summary; then
  stamp summary
  PYR -m models.world_model_jepa.compare --stage summary --baseline A --out "$OUT" | tee "$LOGS/summary.log"
fi
