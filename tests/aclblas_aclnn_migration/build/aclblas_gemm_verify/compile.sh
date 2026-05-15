#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
JSON_PATH="${SCRIPT_DIR}/gemm_64x64_fp16.json"
OUT_DIR="${SCRIPT_DIR}/op_models"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== Compiling GEMM 64x64 FP16 OM model ==="
echo "JSON: $JSON_PATH"
echo "Output: $OUT_DIR"

atc --singleop="$JSON_PATH" --soc_version=Ascend910B3 --output="$OUT_DIR"

echo ""
echo "=== OM model compiled ==="
ls -la "$OUT_DIR"/*.om
echo "Done"
