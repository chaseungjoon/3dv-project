#!/usr/bin/env bash
# Step 1 of NEW_PLAN.md: split the D0 closed-loop failures of B0 and the 12 retrained B policies into
# held -> position -> position+direction -> 10-step hold, per training seed, without new training.
#   scripts/run_terminal_diagnosis.sh --dry-run          # CPU: check inputs, print the job count
#   scripts/run_terminal_diagnosis.sh --smoke            # GPU: 2 replicate jobs (~1 min) + report
#   scripts/run_terminal_diagnosis.sh                    # GPU: 312 replicate jobs (~1.8 h) + report; rerun to resume
#   scripts/run_terminal_diagnosis.sh --budget-minutes 30  # GPU: stop before 30 min (exit 75); rerun to resume
#   scripts/run_terminal_diagnosis.sh --report-only      # CPU: rebuild the analysis, figures and REPORT.md
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECOVERY_SWITCHING_CALLER="$PWD"
source "$root/repos/skillmimic-v2/environment_iteration/scripts/_env.sh"
entry="$SMV2_REPO/experiments/terminal_diagnosis/diag_run.py"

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
