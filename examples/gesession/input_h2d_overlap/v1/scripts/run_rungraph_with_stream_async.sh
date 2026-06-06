#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
SAMPLE_DIR=$(cd "${SCRIPT_DIR}/.." && pwd)

export ASCEND_SLOG_PRINT_TO_STDOUT="${ASCEND_SLOG_PRINT_TO_STDOUT:-1}"

"${SAMPLE_DIR}/out/input_h2d_overlap_rungraph_with_stream_async" \
  --dim "${H2D_OVERLAP_DIM:-2048}" \
  --overlap "${H2D_OVERLAP_OPTION:-auto}" \
  --profiling "${H2D_OVERLAP_PROFILING:-1}"
