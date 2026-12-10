#!/usr/bin/env bash
# Experiment 1 (closed loop), Isaac side: every run of experiments/w8_closed_loop/README.md, one GPU job at a time.
# Resumable: a run whose per_env.csv.gz exists is skipped. Stages (default: all, in this order):
#   A  events_test: none, always, oracle-latch (seeds 0-2) + a repeat of none seed 0 (determinism check)
#   B  events_test: surprisal-hold, surprisal-latch, yoked-hold (replays surprisal-hold's alarms), surprisal-reset
#   S  events_test, seed 0: surprisal-hold with 1 s and 4 s holds, and with latency 0
#   C  ice_test: none, surprisal-hold, random (matched to surprisal-hold), always, oracle-hold, risk (deployed W6 rule),
#      risk+surprisal-hold
#   summary  isaac/closed_loop_summary.py -> summary_*.md, summary.json, figures
#
#   experiments/w8_closed_loop/run_all.sh [A] [B] [S] [C] [summary]
#   SEEDS="0" NE=252 NI=252 STEPS=400 OUT=/tmp/x experiments/w8_closed_loop/run_all.sh   # quick check
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniforge3/envs/env_isaaclab/bin/python}
OUT=${OUT:-experiments/w8_closed_loop/isaac}
SEEDS=${SEEDS:-"0 1 2"}
NE=${NE:-4095}      # events_test envs (multiple of 3 x 7: policy pattern x event types)
NI=${NI:-2046}      # ice_test envs
STEPS=${STEPS:-1000}
V2=${V2:-logs/rsl_rl/bmb_go2_v2/2026-11-06_16-34-51_v2_student/model_999.pt}
V1=${V1:-logs/rsl_rl/unitree_go2_rough/2026-10-12_21-27-17_w1_go2_rough_baseline/model_1499.pt}
WM=${WM:-logs/wm/2026-11-07_22-45-27_w4_wm_nominal}
RISK="--risk_run ${RISK_RUN:-logs/terrain_risk/2026-11-08_17-11-33_w6_ice_risk} --risk_eval ${RISK_EVAL:-experiments/w6_ice_risk/results.json}"
STAGES=${*:-A B S C summary}
mkdir -p "$OUT/logs"

run() {  # run <id> [args...]: one eval_risk_slowdown.py process; ROOT overrides the output root
  local id=$1 root=${ROOT:-$OUT}
  shift
  if [ -f "$root/runs/$id/per_env.csv.gz" ]; then echo "[run_all] skip $id"; return; fi
  mkdir -p "$root/logs"
  echo "[run_all] $id  ($(date +%H:%M))"
  if ! env -u PYTHONPATH "$PY" isaac/eval_risk_slowdown.py --run_id "$id" --out "$root/results.jsonl" --v2 "$V2" --v1 "$V1" \
      --wm_run "$WM" --fixed_command --steps "$STEPS" "$@" > "$root/logs/$id.log" 2>&1; then
    echo "[run_all] FAILED $id, see $root/logs/$id.log"; tail -20 "$root/logs/$id.log"; exit 1
  fi
  grep "^\[slowdown\]" "$root/logs/$id.log" | sed 's/^/    /'
}

frac() {  # per-policy cautious fraction of a finished run: v1=..,v2=..
  python3 - "$OUT/results.jsonl" "$1" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
f = {r["policy"]: r["cautious_frac"] for r in rows if r.get("run_id") == sys.argv[2]}
print(f"v1={f['v1']:.5f},v2={f['v2']:.5f}")
EOF
}

EV="--terrain events_test --num_envs $NE --event_step 250"
ICE="--terrain ice_test --num_envs $NI"
for stage in $STAGES; do
  case $stage in
    A)
      for s in $SEEDS; do
        run "ev_none_s$s" $EV --mode none --seed "$s"
        run "ev_always_s$s" $EV --mode always --seed "$s"
        run "ev_oracle-latch_s$s" $EV --mode oracle --response latch --seed "$s"
      done
      ROOT="$OUT/determinism" run "ev_none_s0_repeat" $EV --mode none --seed 0
      if cmp -s <(zcat "$OUT/runs/ev_none_s0/per_env.csv.gz" | cut -d, -f2-) \
                <(zcat "$OUT/determinism/runs/ev_none_s0_repeat/per_env.csv.gz" | cut -d, -f2-); then
        echo "[run_all] determinism: the repeated none run is identical"
      else
        echo "[run_all] determinism: the repeated none run DIFFERS (physics not bitwise deterministic)"
      fi
      ;;
    B)
      for s in $SEEDS; do
        run "ev_surprisal-hold_s$s" $EV --mode surprisal --response hold --seed "$s"
        run "ev_surprisal-latch_s$s" $EV --mode surprisal --response latch --seed "$s"
        run "ev_yoked-hold_s$s" $EV --mode yoked --response hold --seed "$s" --yoke_seed "$s" \
          --yoke_from "$OUT/runs/ev_surprisal-hold_s$s/alarms.csv.gz"
        run "ev_surprisal-reset_s$s" $EV --mode surprisal --response reset --seed "$s"
      done
      ;;
    S)
      run "ev_surprisal-hold-1s_s0" $EV --mode surprisal --response hold --hold_s 1 --seed 0
      run "ev_surprisal-hold-4s_s0" $EV --mode surprisal --response hold --hold_s 4 --seed 0
      run "ev_surprisal-hold-lat0_s0" $EV --mode surprisal --response hold --latency 0 --seed 0
      ;;
    C)
      for s in $SEEDS; do
        run "ice_none_s$s" $ICE --mode none --seed "$s"
        run "ice_surprisal-hold_s$s" $ICE --mode surprisal --response hold --seed "$s"
        run "ice_random_s$s" $ICE --mode random --cautious_frac "$(frac "ice_surprisal-hold_s$s")" --seed "$s"
        run "ice_always_s$s" $ICE --mode always --seed "$s"
        run "ice_oracle-hold_s$s" $ICE --mode oracle --response hold --seed "$s"
        run "ice_risk_s$s" $ICE --mode risk --risk_kind deployed --trigger 20pct --ice_view map $RISK --seed "$s"
        run "ice_risk+surprisal-hold_s$s" $ICE --mode risk+surprisal --response hold --risk_kind deployed --trigger 20pct \
          --ice_view map $RISK --seed "$s"
      done
      ;;
    summary)
      env -u PYTHONPATH "$PY" isaac/closed_loop_summary.py "$OUT" > "$OUT/logs/summary.log" 2>&1 && echo "[run_all] summary: $OUT/summary_*.md"
      ;;
    *) echo "unknown stage $stage"; exit 2 ;;
  esac
done
