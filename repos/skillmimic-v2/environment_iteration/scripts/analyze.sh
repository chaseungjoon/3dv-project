#!/usr/bin/env bash
# Failure analysis from stored evaluations (CPU, seconds) + STATUS.md refresh. Use after changing src/metrics.py.
#
#   bash environment_iteration/scripts/analyze.sh [fix-N] [--epoch E]
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"
ei_iteration "$@"
"$PY" "$EI_SRC/analyze.py" "$ITERATION" "${ITERATION_ARGS[@]}" && "$PY" "$EI_SRC/status.py"
