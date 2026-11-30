#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TERMINAL_REPLAY_CALLER="$PWD"
source "$root/repos/skillmimic-v2/environment_iteration/scripts/_env.sh"
entry="$SMV2_REPO/experiments/terminal_handoff_replay/replay_runner.py"

for option in "$@"; do
  case "$option" in
    --dry-run|--cpu-check|--report-only|-h|--help)
      export CUDA_VISIBLE_DEVICES=""
      exec "$PY" "$entry" "$@" ;;
  esac
done

smv2_require_setup
unset EI_FORCE_GPU
ei_gpu_free_or_exit
exec 9>>"$LOCK"
flock -n 9 || { echo "Another experiment holds the environment GPU lock." >&2; exit 4; }
if command -v nvidia-smi >/dev/null; then
  pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
  if [[ "$pids" =~ [0-9] ]]; then
    echo "GPU compute is active (PID(s): $pids)." >&2
    exit 4
  fi
fi

exec "$PY" "$entry" "$@"
