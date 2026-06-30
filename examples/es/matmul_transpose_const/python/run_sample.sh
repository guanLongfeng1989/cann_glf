#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set -euo pipefail

usage() {
    cat <<EOF
Usage: $0 [OPTIONS]

Options:
  -t, --target TARGET       sample | sample_and_run_python | shape_sweep_python (default: sample)
  --repeat REPEAT           benchmark repeat count (default: 1000)
  --warmup WARMUP           benchmark warmup count (default: 5)
  -h, --help                show this help

Default behavior builds the generated ES Python package and dumps before-pass/after-pass graphs.

Shape can be overridden by environment variables:
  MATMUL_M=100 MATMUL_K=1033 MATMUL_N=6
Shape sweep can be overridden by:
  MATMUL_SWEEP_SHAPES="100,1033,6;256,2048,15"
or by preset:
  MATMUL_SWEEP_PRESET=n_sweep | k_sweep
EOF
}

TARGET="sample"
REPEAT="1000"
WARMUP="5"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -t|--target)
            TARGET="$2"
            shift 2
            ;;
        --repeat)
            REPEAT="$2"
            shift 2
            ;;
        --warmup)
            WARMUP="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
done

VALID_TARGETS=("sample" "sample_and_run_python" "shape_sweep_python")
if [[ ! " ${VALID_TARGETS[*]} " =~ " ${TARGET} " ]]; then
    echo "Invalid target: ${TARGET}. Valid targets: ${VALID_TARGETS[*]}" >&2
    exit 1
fi

set +u
if [[ -z "${ASCEND_HOME_PATH}" ]]; then
  echo "ERROR: ASCEND_HOME_PATH is not set" >&2
  echo "Please run: source /usr/local/Ascend/cann/set_env.sh" >&2
  exit 1
fi
set -u

ASCEND_LIB_DIR="${ASCEND_HOME_PATH}/lib64"
export LD_LIBRARY_PATH="${ASCEND_LIB_DIR}:${LD_LIBRARY_PATH:-}"

BUILD_DIR="build"
if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
  CACHE_SOURCE_DIR=$(awk -F= '/^samples_SOURCE_DIR:STATIC=/{print $2}' "${BUILD_DIR}/CMakeCache.txt" || true)
  CACHE_BINARY_DIR=$(awk -F= '/^samples_BINARY_DIR:STATIC=/{print $2}' "${BUILD_DIR}/CMakeCache.txt" || true)
  CURRENT_SOURCE_DIR=$(pwd)
  CURRENT_BINARY_DIR="${CURRENT_SOURCE_DIR}/${BUILD_DIR}"
  if [[ "${CACHE_SOURCE_DIR}" != "${CURRENT_SOURCE_DIR}" || "${CACHE_BINARY_DIR}" != "${CURRENT_BINARY_DIR}" ]]; then
    echo "[Info] 清理路径不匹配的旧构建目录: ${BUILD_DIR}"
    rm -rf "${BUILD_DIR}"
  fi
fi

mkdir -p "${BUILD_DIR}"
cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" --target build_es_all -j"$(nproc)"

WHL_PATH="${BUILD_DIR}/output/whl/es_all-1.0.0-py3-none-any.whl"
INSTALL_LIB_DIR="${BUILD_DIR}/whl_package"
python3 -m pip install --force-reinstall --upgrade --target "${INSTALL_LIB_DIR}" "${WHL_PATH}"
export PYTHONPATH="${PWD}/${INSTALL_LIB_DIR}:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${PWD}/${BUILD_DIR}/output/lib64:${LD_LIBRARY_PATH}"

case "${TARGET}" in
  sample)
    python3 src/make_matmul_transpose_const_graph.py dump \
      --m "${MATMUL_M:-100}" \
      --k "${MATMUL_K:-1033}" \
      --n "${MATMUL_N:-6}"
    echo "[Success] dump finished. Open ge_onnx_*_py.pbtxt with Netron."
    ;;
  sample_and_run_python)
    SETENV_FILE="${ASCEND_HOME_PATH}/set_env.sh"
    if [[ -f "${SETENV_FILE}" ]]; then
      set +u
      source "${SETENV_FILE}"
      set -u
    fi
    python3 src/make_matmul_transpose_const_graph.py run \
      --repeat "${REPEAT}" \
      --warmup "${WARMUP}" \
      --device-id "${ASCEND_DEVICE_ID:-0}" \
      --matmul-count "${MATMUL_BENCH_COUNT:-100}" \
      --m "${MATMUL_M:-100}" \
      --k "${MATMUL_K:-1033}" \
      --n "${MATMUL_N:-6}"
    echo "[Success] python benchmark finished. Dump files are generated in the current directory."
    ;;
  shape_sweep_python)
    SETENV_FILE="${ASCEND_HOME_PATH}/set_env.sh"
    if [[ -f "${SETENV_FILE}" ]]; then
      set +u
      source "${SETENV_FILE}"
      set -u
    fi
    python3 src/make_matmul_transpose_const_graph.py sweep \
      --repeat "${REPEAT}" \
      --warmup "${WARMUP}" \
      --device-id "${ASCEND_DEVICE_ID:-0}" \
      --matmul-count "${MATMUL_BENCH_COUNT:-100}" \
      --sweep-shapes "${MATMUL_SWEEP_SHAPES:-}" \
      --sweep-preset "${MATMUL_SWEEP_PRESET:-default}" \
      --csv "${MATMUL_SWEEP_CSV:-matmul_transpose_const_shape_sweep_py.csv}"
    echo "[Success] python shape sweep finished."
    ;;
esac
