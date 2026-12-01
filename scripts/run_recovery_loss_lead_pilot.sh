#!/usr/bin/env bash
# T_loss early-switch pilot: replay original Fix6 failures and hand them to B 2/5/10/15 steps before hold loss.
#   scripts/run_recovery_loss_lead_pilot.sh --dry-run        # CPU: freeze check, print protocol
#   scripts/run_recovery_loss_lead_pilot.sh --smoke          # GPU: one unselected seed, 4 states, 4 arms
#   scripts/run_recovery_loss_lead_pilot.sh                  # GPU: main run (resumes completed jobs)
#   scripts/run_recovery_loss_lead_pilot.sh --report-only    # CPU: rebuild REPORT.md
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECOVERY_SWITCHING_CALLER="$PWD"
source "$root/repos/skillmimic-v2/environment_iteration/scripts/_env.sh"
entry="$SMV2_REPO/experiments/recovery_switching/loss_lead_run.py"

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
