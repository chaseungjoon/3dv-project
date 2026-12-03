#!/usr/bin/env bash
# Steps 2 and 3 of NEW_PLAN.md: train B from near-goal start states (H2) and add one reward change (H3).
#   Arms A (switch states), B (near-goal states), C (B + streak without the slow test); 6 new training seeds each.
#   scripts/run_terminal_start.sh --dry-run          # CPU: check inputs, print the job count
#   scripts/run_terminal_start.sh --smoke            # GPU: 1 capture, 3 tiny trainings, 4 evals (~15 min)
#   scripts/run_terminal_start.sh                    # GPU: 13 captures, 18 trainings, 456 evals (~8 h); rerun to resume
#   scripts/run_terminal_start.sh --budget-minutes 30  # GPU: stop before 30 min (exit 75); rerun to resume
#   scripts/run_terminal_start.sh --report-only      # CPU: rebuild REPORT.md
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECOVERY_SWITCHING_CALLER="$PWD"
source "$root/repos/skillmimic-v2/environment_iteration/scripts/_env.sh"
entry="$SMV2_REPO/experiments/terminal_start/ts_run.py"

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
