#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
PY_CUSTOM_OP_DIR="${SCRIPT_DIR}/ge"

info() {
  echo "[INFO] $*"
}

error() {
  echo "[ERROR] $*" >&2
}

detect_jobs() {
  if command -v nproc >/dev/null 2>&1; then
    nproc
    return
  fi
  echo 8
}

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  error "ASCEND_HOME_PATH is empty. Please source CANN set_env.sh first."
  exit 1
fi

SESSION_RUN_BIN="${BUILD_DIR}/args_refresh_add_python_custom_session_run"
KERNEL_LOADER_PATH="${BUILD_DIR}/libadd_python_custom_kernel_loader.so"
KERNEL_SOURCE_PATH="${SCRIPT_DIR}/../cpp/add_custom_kernel/add_custom.asc"

info "Step 1/2: configure and build C++ session runner and RTC kernel loader"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"$(detect_jobs)"

if [[ ! -x "${SESSION_RUN_BIN}" ]]; then
  error "Session runner was not generated: ${SESSION_RUN_BIN}"
  exit 1
fi
if [[ ! -f "${KERNEL_LOADER_PATH}" ]]; then
  error "Kernel loader was not generated: ${KERNEL_LOADER_PATH}"
  exit 1
fi
if [[ ! -f "${KERNEL_SOURCE_PATH}" ]]; then
  error "Kernel source was not found: ${KERNEL_SOURCE_PATH}"
  exit 1
fi

export ASCEND_CUSTOM_OPP_PATH="${PY_CUSTOM_OP_DIR}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
export ADD_CUSTOM_KERNEL_LOADER_PATH="${KERNEL_LOADER_PATH}"
export ADD_CUSTOM_KERNEL_SOURCE_PATH="${KERNEL_SOURCE_PATH}"
info "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"
info "ADD_CUSTOM_KERNEL_LOADER_PATH=${ADD_CUSTOM_KERNEL_LOADER_PATH}"
info "ADD_CUSTOM_KERNEL_SOURCE_PATH=${ADD_CUSTOM_KERNEL_SOURCE_PATH}"

info "Step 2/2: run C++ Session::RunGraph sample"
"${SESSION_RUN_BIN}"

info "C++ session sample finished."
