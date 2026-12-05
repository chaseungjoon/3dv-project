#!/usr/bin/env bash
# H1 deep study (H1_deep_framework.md): exp 0 = switch states + new reward (A'), exp 1 = one round of restart
# selection by same-state branching vs uniform / failure / stage-rate baselines, exp 2 = unseen perturbations.
#   scripts/run_terminal_branch.sh --dry-run            # CPU: check inputs, print the job count
#   scripts/run_terminal_branch.sh --smoke              # GPU: 1 lineage, tiny trainings, 1 seed per evaluation (~25 min)
#   scripts/run_terminal_branch.sh                      # GPU: everything (~14 h); rerun to resume
#   scripts/run_terminal_branch.sh --through 0          # GPU: stop after experiment 0
#   scripts/run_terminal_branch.sh --budget-minutes 60  # GPU: stop before 60 min (exit 75); rerun to resume
#   scripts/run_terminal_branch.sh --report-only        # CPU: rebuild REPORT.md
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECOVERY_SWITCHING_CALLER="$PWD"
source "$root/repos/skillmimic-v2/environment_iteration/scripts/_env.sh"
entry="$SMV2_REPO/experiments/terminal_branch/tb_run.py"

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
