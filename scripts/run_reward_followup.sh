#!/usr/bin/env bash
# Step 4 of NEW_PLAN.md: how far does C's reward change reach?
#   Q1 arm D = A's switch-state bank + C's reward (6 trainings, same seeds/budget as A-C) -> 2x2 with A/B/C.
#   Q2 does C still hold the book still at success?  Q3 C/D vs B0 and Fix6 alone, moderate push and no push.
#   scripts/run_reward_followup.sh --dry-run          # CPU: check inputs, print the job count
#   scripts/run_reward_followup.sh --smoke            # GPU: 1 tiny training, a few evals, 2 short clips (~15 min)
#   scripts/run_reward_followup.sh                    # GPU: 6 trainings, 480 evals, 4 clip jobs (~5 h); rerun to resume
#   scripts/run_reward_followup.sh --budget-minutes 30  # GPU: stop before 30 min (exit 75); rerun to resume
#   scripts/run_reward_followup.sh --report-only      # CPU: rebuild REPORT.md
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECOVERY_SWITCHING_CALLER="$PWD"
source "$root/repos/skillmimic-v2/environment_iteration/scripts/_env.sh"
entry="$SMV2_REPO/experiments/reward_followup/rf_run.py"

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
