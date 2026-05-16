#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
JSON_PATH="${SCRIPT_DIR}/acl_ops.json"
OUT_DIR="${SCRIPT_DIR}/om_output"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

cd "$OUT_DIR"

# 请根据实际芯片型号修改 soc_version
# 可选: Ascend910B3、Ascend910B、Ascend310P3 等
SOC_VERSION="Ascend910B3"

echo "Compiling OM models with SOC_VERSION: ${SOC_VERSION}"
atc --singleop="$JSON_PATH" --soc_version="${SOC_VERSION}" --output=op_models

echo "OM models compiled at: ${OUT_DIR}/op_models"
