#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
OUTPUT_DIR="${PROJECT_DIR}/output"

info() { echo "[INFO] $*"; }
error() { echo "[ERROR] $*" >&2; }

# 检查 ASCEND_HOME_PATH
if [[ -z "${ASCEND_HOME_PATH}" ]]; then
  error "ASCEND_HOME_PATH is not set"
  exit 1
fi

# 编译 test_kernel
info "Compiling standalone test..."
g++ -std=c++17 \
  -o "${SCRIPT_DIR}/test_kernel" \
  "${SCRIPT_DIR}/main.cc" \
  -I"${ASCEND_HOME_PATH}/include" \
  -L"${ASCEND_HOME_PATH}/lib64" \
  -lascendcl -lacl_rt -lacl_rtc \
  -Wl,-rpath,"${ASCEND_HOME_PATH}/lib64"
info "Compiled: ${SCRIPT_DIR}/test_kernel"

# 检查 kernel 源码是否存在，不存在则先编译主项目（会拷贝源码到 output）
if [[ ! -f "${OUTPUT_DIR}/op_graph/lib/linux/aarch64/add_custom.asc" ]]; then
  info "kernel source not found, building main project first..."
  bash "${PROJECT_DIR}/run.sh"
fi

# 设置环境变量
export ASCEND_CUSTOM_OPP_PATH="${OUTPUT_DIR}:${ASCEND_CUSTOM_OPP_PATH:-}"

echo ""
echo "=== Standalone Kernel Test ==="
echo "ASCEND_CUSTOM_OPP_PATH: ${ASCEND_CUSTOM_OPP_PATH}"
echo ""

# 运行测试
"${SCRIPT_DIR}/test_kernel"
