#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECOVERABILITY_RUN_CWD="$PWD"
source "$project_root/repos/skillmimic-v2/environment_iteration/scripts/_env.sh"
entry="$SMV2_REPO/experiments/recoverability/mvp.py"

for option in "$@"; do
  case "$option" in
    -h|--help|--report-only) exec "$PY" "$entry" "$@" ;;
  esac
done

smv2_require_setup
unset EI_FORCE_GPU
ei_gpu_free_or_exit
exec 9>>"$LOCK"
flock -n 9 || { echo "Another experiment holds the environment GPU lock." >&2; exit 4; }
if command -v nvidia-smi >/dev/null; then
  compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
  if [[ "$compute_pids" =~ [0-9] ]]; then
    echo "GPU compute is already active (PID(s): $compute_pids)." >&2
    exit 4
  fi
fi
exec "$PY" "$entry" "$@"
