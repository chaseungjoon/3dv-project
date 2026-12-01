#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECOVERY_SWITCHING_CALLER="$PWD"
source "$root/repos/skillmimic-v2/environment_iteration/scripts/_env.sh"
entry="$SMV2_REPO/experiments/recovery_switching/delay_run.py"
case "${1:-}" in
  --confirm) shift; entry="$SMV2_REPO/experiments/recovery_switching/confirm_run.py" ;;
  --followup) shift; entry="$SMV2_REPO/experiments/recovery_switching/followup_run.py" ;;
esac

for option in "$@"; do
  case "$option" in
    --dry-run|--report-only|--failure-only|-h|--help)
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
