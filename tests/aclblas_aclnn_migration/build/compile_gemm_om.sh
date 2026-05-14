#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
JSON_PATH="${SCRIPT_DIR}/gemm_acl_op.json"
OUT_DIR="${SCRIPT_DIR}/gemm_om_output"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

cd "$OUT_DIR"

atc --singleop="$JSON_PATH" --soc_version=Ascend910B3 --output=op_models

echo "GEMM OM model compiled at: ${OUT_DIR}/op_models"
