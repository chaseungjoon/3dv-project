#!/usr/bin/env bash
# Switching-interface check of the existing B (bank rerun + undisturbed Fix6 handoffs).
#   scripts/run_recovery_interface_check.sh --dry-run        # CPU: freeze check, print protocol
#   scripts/run_recovery_interface_check.sh --smoke          # GPU: one separate seed
#   scripts/run_recovery_interface_check.sh                  # GPU: main run (resumes completed jobs)
#   scripts/run_recovery_interface_check.sh --report-only    # CPU: rebuild REPORT.md
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECOVERY_SWITCHING_CALLER="$PWD"
source "$root/repos/skillmimic-v2/environment_iteration/scripts/_env.sh"
entry="$SMV2_REPO/experiments/recovery_switching/interface_run.py"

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
