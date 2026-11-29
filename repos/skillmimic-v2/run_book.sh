#!/usr/bin/env bash
# Train and evaluate the project baseline. --legacy runs the October book reproduction.
REPO=$(dirname "${BASH_SOURCE[0]}")
if [[ "${1:-}" == --legacy && $# -eq 1 ]]; then
  exec bash "$REPO/experiments/scripts/run_baseline.sh" place_book
fi
exec bash "$REPO/environment_iteration/scripts/train.sh" "$@"
