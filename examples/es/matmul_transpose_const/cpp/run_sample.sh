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
  -t, --target TARGET       sample | sample_and_run (default: sample)
  --repeat REPEAT           benchmark repeat count (default: 1000)
  --warmup WARMUP           benchmark warmup count (default: 5)
  -h, --help                show this help

Default behavior builds the sample and dumps before-pass/after-pass graphs.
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

VALID_TARGETS=("sample" "sample_and_run")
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

ARCH=$(uname -m)
case "${ARCH}" in
  x86_64|amd64)
    ASCEND_ARCH="x86_64-linux"
    ;;
  aarch64|arm64)
    ASCEND_ARCH="aarch64-linux"
    ;;
  *)
    echo "WARNING: unknown arch ${ARCH}, use x86_64-linux" >&2
    ASCEND_ARCH="x86_64-linux"
    ;;
esac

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
cmake --build "${BUILD_DIR}" --target sample -j"$(nproc)"

case "${TARGET}" in
  sample)
    "${BUILD_DIR}/sample" dump
    echo "[Success] dump finished. Open ge_onnx_*before_pass*.pbtxt and ge_onnx_*after_pass*.pbtxt with Netron."
    ;;
  sample_and_run)
    SETENV_FILE="${ASCEND_HOME_PATH}/set_env.sh"
    if [[ -f "${SETENV_FILE}" ]]; then
      set +u
      source "${SETENV_FILE}"
      set -u
    fi
    "${BUILD_DIR}/sample" dump
    "${BUILD_DIR}/sample" bench "${REPEAT}" "${WARMUP}"
    echo "[Success] benchmark finished. Dump files are generated in the current directory."
    ;;
esac
