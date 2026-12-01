#!/usr/bin/env bash
# B retraining comparison: same reward and PPO budget, only B's training start states change
# (control / +velocity noise / +real D0 switch states), 2 training seeds each, closed-loop D0 evaluation.
#   scripts/run_recovery_retrain.sh --dry-run          # CPU: check inputs and seeds, print the frozen protocol
#   scripts/run_recovery_retrain.sh --smoke            # GPU: 1 capture seed, 8+8 states, 2 PPO epochs, 1 eval seed
#   scripts/run_recovery_retrain.sh                    # GPU: main run, stops before 30 min; rerun to resume
#   scripts/run_recovery_retrain.sh --budget-minutes 0 # GPU: main run without the time limit
#   scripts/run_recovery_retrain.sh --report-only      # CPU: rebuild REPORT.md
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECOVERY_SWITCHING_CALLER="$PWD"
source "$root/repos/skillmimic-v2/environment_iteration/scripts/_env.sh"
entry="$SMV2_REPO/experiments/recovery_retrain/retrain_run.py"

for option in "$@"; do
  case "$option" in
    --dry-run|--report-only|-h|--help)
      export CUDA_VISIBLE_DEVICES=""
      exec "$PY" "$entry" "$@" ;;
  esac
done

smv2_require_setup
unset EI_FORCE_GPU
ei_gpu_free_or_exit
exec 9>>"$LOCK"
flock -n 9 || { echo "Another experiment holds the environment GPU lock." >&2; exit 4; }
smv2_gpu_check || true
exec "$PY" "$entry" "$@"
