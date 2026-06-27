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

选项:
  -t, --target TARGET   指定目标: sample_and_run_python
  -h, --help            显示帮助信息
EOF
  exit 0
}

TARGET="sample_and_run_python"
while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--target)
      TARGET="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "未知选项: $1" >&2
      usage
      ;;
  esac
done

if [[ "${TARGET}" != "sample_and_run_python" ]]; then
  echo "错误: 无效目标 '${TARGET}'。有效目标: sample_and_run_python" >&2
  exit 1
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  echo "ERROR 环境变量 ASCEND_HOME_PATH 未配置" >&2
  echo "ERROR 请先执行: source /usr/local/Ascend/cann/set_env.sh" >&2
  exit 1
fi

ASCEND_LIB_DIR="${ASCEND_HOME_PATH}/lib64"
export LD_LIBRARY_PATH="${ASCEND_LIB_DIR}:${LD_LIBRARY_PATH:-}"
# HostcpuEngineUpdatePass 受 RT2 环境开关约束，样例默认打开。
export ENABLE_RUNTIME_V2="${ENABLE_RUNTIME_V2:-1}"

BUILD_DIR="build"
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cmake -S . -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" --target build_es_all -j"${JOBS}"
python3 -m pip install --force-reinstall --upgrade --target "./${BUILD_DIR}/whl_package" \
  "./${BUILD_DIR}/output/whl/es_all-1.0.0-py3-none-any.whl"

export PYTHONPATH="${PWD}/${BUILD_DIR}/whl_package:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${PWD}/${BUILD_DIR}/output/lib64:${LD_LIBRARY_PATH}"

python3 src/make_host_cpu_shape_graph.py
echo "[Success] Python 样例执行成功，当前目录下会生成 ge_onnx_*.pbtxt"
