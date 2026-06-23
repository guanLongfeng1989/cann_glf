#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
SAMPLE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)

if [[ -z "${ASCEND_HOME_PATH:-}" || ! -f "${ASCEND_HOME_PATH}/set_env.sh" ]]; then
  echo "ERROR: please source /usr/local/Ascend/cann/set_env.sh first." >&2
  exit 1
fi

source "${ASCEND_HOME_PATH}/set_env.sh"

export ASCEND_SLOG_PRINT_TO_STDOUT="${ASCEND_SLOG_PRINT_TO_STDOUT:-1}"

"${SAMPLE_DIR}/out/input_h2d_overlap_rungraph_with_stream_async" \
  --dim "${H2D_OVERLAP_DIM:-2048}" \
  --overlap "${H2D_OVERLAP_OPTION:-auto}" \
  --profiling "${H2D_OVERLAP_PROFILING:-0}" \
  --iterations "${H2D_OVERLAP_ITERATIONS:-1}" \
  --warmup-iterations "${H2D_OVERLAP_WARMUP_ITERATIONS:-0}"
