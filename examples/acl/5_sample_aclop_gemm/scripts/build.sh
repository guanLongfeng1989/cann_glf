#!/bin/bash
set -euo pipefail

script_path="$( cd "$(dirname "$BASH_SOURCE")" ; pwd -P )"

target_kernel=""
target_compiler=""

function detect_target_kernel()
{
  local arch
  arch="$(uname -m | tr '[:upper:]' '[:lower:]')"
  if [[ "${arch}" == "x86_64" || "${arch}" == "i686" || "${arch}" == "i386" ]]; then
    target_kernel="x86"
    target_compiler="g++"
  elif [[ "${arch}" == "aarch64" || "${arch}" == "arm64" ]]; then
    target_kernel="arm"
    target_compiler="g++"
  else
    target_kernel="arm"
    target_compiler="g++"
  fi
  echo "[INFO] target kernel: ${target_kernel}, compiler: ${target_compiler}"
}

function build_sample()
{
  rm -rf "${script_path}/../build/intermediates/host"
  mkdir -p "${script_path}/../build/intermediates/host"
  cmake -S "${script_path}/../src" -B "${script_path}/../build/intermediates/host" \
    -DCMAKE_CXX_COMPILER="${target_compiler}" -DCMAKE_SKIP_RPATH=TRUE
  cmake --build "${script_path}/../build/intermediates/host" -- -j"$(nproc)"
}

echo "[INFO] Sample preparation"
detect_target_kernel
build_sample
echo "[INFO] Sample preparation is complete"
