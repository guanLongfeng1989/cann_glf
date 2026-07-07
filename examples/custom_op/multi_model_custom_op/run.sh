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
PROJECT_DIR="${SCRIPT_DIR}"
BUILD_DIR="${PROJECT_DIR}/build"
OUTPUT_DIR="${PROJECT_DIR}/output"
ATC_BIN="atc"

info() {
  echo "[INFO] $*"
}

error() {
  echo "[ERROR] $*" >&2
}

detect_opp_os_dir() {
  local os_name
  os_name="$(uname -s | tr '[:upper:]' '[:lower:]')"
  case "${os_name}" in
    mingw*|msys*|cygwin*)
      echo "windows"
      ;;
    *)
      echo "linux"
      ;;
  esac
}

detect_opp_arch_dir() {
  local arch_name
  arch_name="$(uname -m | tr '[:upper:]' '[:lower:]')"
  case "${arch_name}" in
    aarch64|arm64)
      echo "aarch64"
      ;;
    x86_64|amd64)
      echo "x86_64"
      ;;
    *)
      echo "${arch_name}"
      ;;
  esac
}

get_custom_op_library_name() {
  if [[ "$(detect_opp_os_dir)" == "windows" ]]; then
    echo "cust_opapi.dll"
    return
  fi
  echo "libcust_opapi.so"
}

detect_jobs() {
  if command -v nproc >/dev/null 2>&1; then
    nproc
    return
  fi
  echo 8
}

run_atc() {
  local air_path="$1"
  local om_output="$2"
  local opp_path="$3"

  if [[ -n "${ASCEND_HOME_PATH:-}" && -x "${ASCEND_HOME_PATH}/bin/atc" ]]; then
    ATC_BIN="${ASCEND_HOME_PATH}/bin/atc"
  fi

  if [[ ! -f "${air_path}" ]]; then
    error "AIR file not found: ${air_path}"
    exit 1
  fi

  local saved_opp_path="${ASCEND_CUSTOM_OPP_PATH:-}"
  export ASCEND_CUSTOM_OPP_PATH="${opp_path}:${saved_opp_path}"
  info "ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH}"

  local atc_rc=0
  set +e
  "${ATC_BIN}" \
    --model="${air_path}" \
    --framework=1 \
    --output="${om_output}" \
    --soc_version=Ascend910B1
  atc_rc=$?
  set -e

  export ASCEND_CUSTOM_OPP_PATH="${saved_opp_path}"

  if [[ ${atc_rc} -ne 0 ]]; then
    if [[ -s "${om_output}.om" ]]; then
      echo "[WARN] atc exited with code ${atc_rc}, but OM was generated. Continue pipeline."
      return 0
    fi
    error "ATC failed with exit code ${atc_rc}, OM not generated: ${om_output}.om"
    exit "${atc_rc}"
  fi

  info "ATC done: ${om_output}.om"
}

usage() {
  cat <<'EOF'
Usage:
  bash run.sh

Options:
  -h, --help    显示帮助信息
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    *)
      error "Unknown option: $1"
      usage
      exit 1
      ;;
  esac
  shift
done

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  error "ASCEND_HOME_PATH is empty. Please source CANN set_env.sh first."
  exit 1
fi

OPP_OS_DIR="$(detect_opp_os_dir)"
OPP_ARCH_DIR="$(detect_opp_arch_dir)"
CUSTOM_OP_LIB_NAME="$(get_custom_op_library_name)"

VARIANT_A_OPP_DIR="${PROJECT_DIR}/output/variant_a"
VARIANT_B_OPP_DIR="${PROJECT_DIR}/output/variant_b"
VARIANT_A_LIB_DIR="${VARIANT_A_OPP_DIR}/op_graph/lib/${OPP_OS_DIR}/${OPP_ARCH_DIR}"
VARIANT_B_LIB_DIR="${VARIANT_B_OPP_DIR}/op_graph/lib/${OPP_OS_DIR}/${OPP_ARCH_DIR}"

AIR_PATH_A="${OUTPUT_DIR}/model_a.air"
AIR_PATH_B="${OUTPUT_DIR}/model_b.air"
OM_PATH_A="${OUTPUT_DIR}/model_a.om"
OM_PATH_B="${OUTPUT_DIR}/model_b.om"

mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}" "${VARIANT_A_LIB_DIR}" "${VARIANT_B_LIB_DIR}"

JOBS="$(detect_jobs)"

info "Step 1/5: configure and build all targets"
cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"${JOBS}"

if [[ ! -f "${VARIANT_A_LIB_DIR}/${CUSTOM_OP_LIB_NAME}" ]]; then
  error "Variant A library was not generated: ${VARIANT_A_LIB_DIR}/${CUSTOM_OP_LIB_NAME}"
  exit 1
fi
if [[ ! -f "${VARIANT_B_LIB_DIR}/${CUSTOM_OP_LIB_NAME}" ]]; then
  error "Variant B library was not generated: ${VARIANT_B_LIB_DIR}/${CUSTOM_OP_LIB_NAME}"
  exit 1
fi

info "Step 2/5: run graph_build exporter (generates model_a.air and model_b.air)"
rm -f "${AIR_PATH_A}" "${AIR_PATH_B}"
(
  cd "${OUTPUT_DIR}"
  "${BUILD_DIR}/multi_model_graph_build"
)

if [[ ! -f "${AIR_PATH_A}" ]]; then
  error "AIR file was not generated: ${AIR_PATH_A}"
  exit 1
fi
if [[ ! -f "${AIR_PATH_B}" ]]; then
  error "AIR file was not generated: ${AIR_PATH_B}"
  exit 1
fi

info "Step 3/5: convert model_a.air to model_a.om by ATC (using variant A custom op)"
rm -f "${OM_PATH_A}"
run_atc "${AIR_PATH_A}" "${OM_PATH_A%.*}" "${VARIANT_A_OPP_DIR}"

if [[ ! -f "${OM_PATH_A}" ]]; then
  error "OM file was not generated: ${OM_PATH_A}"
  exit 1
fi

info "Step 4/5: convert model_b.air to model_b.om by ATC (using variant B custom op)"
rm -f "${OM_PATH_B}"
run_atc "${AIR_PATH_B}" "${OM_PATH_B%.*}" "${VARIANT_B_OPP_DIR}"

if [[ ! -f "${OM_PATH_B}" ]]; then
  error "OM file was not generated: ${OM_PATH_B}"
  exit 1
fi

unset ASCEND_CUSTOM_OPP_PATH

info "Step 5/5: run multi_model_exec (loads both models in one process)"
(
  cd "${BUILD_DIR}"
  ./multi_model_exec "${OM_PATH_A}" "${OM_PATH_B}"
)

info "Sample pipeline finished."
