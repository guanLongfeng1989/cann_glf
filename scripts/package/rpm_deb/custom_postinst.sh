#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

sourcedir="${INSTALL_PATH}"
pkg_arch_name=$(uname -m)
unset PYTHONPATH
export PIP_BREAK_SYSTEM_PACKAGES=1

detect_whl_install_dir() {
    local py_ver
    local site_dir
    site_dir=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))" 2>/dev/null)
    if [ -n "${site_dir}" ]; then
        echo "${site_dir}"
        return 0
    fi
    py_ver=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)
    if [ -z "${py_ver}" ]; then
        return 1
    fi
    for dir in "/usr/local/lib/python${py_ver}/site-packages" "/usr/lib64/python${py_ver}/site-packages" "/usr/lib/python${py_ver}/site-packages"; do
        if [ -d "${dir}" ]; then
            echo "${dir}"
            return 0
        fi
    done
    echo "/usr/local/lib/python${py_ver}/site-packages"
    return 0
}

WHL_INSTALL_DIR_PATH=$(detect_whl_install_dir)
if [ -z "${WHL_INSTALL_DIR_PATH}" ]; then
    echo "[ge-compiler] ERROR: can not detect system python site-packages directory."
    exit 1
fi

has_python_installer() {
    if command -v python3 >/dev/null 2>&1 && python3 -m pip --version >/dev/null 2>&1; then
        return 0
    fi
    command -v pip3 >/dev/null 2>&1
}

run_pip() {
    if command -v python3 >/dev/null 2>&1 && python3 -m pip --version >/dev/null 2>&1; then
        python3 -m pip "$@"
    else
        pip3 "$@"
    fi
}

get_python_tag() {
    local _tag
    if command -v python3 >/dev/null 2>&1 && python3 -m pip --version >/dev/null 2>&1; then
        _tag=$(python3 -c 'import sys; print("cp%d%d" % sys.version_info[:2])' 2>/dev/null)
    fi
    if [ -z "${_tag}" ]; then
        _tag=$(pip3 --version 2>/dev/null | sed -n 's/.*(python \([0-9][0-9]*\)\.\([0-9][0-9]*\)).*/cp\1\2/p' | head -n 1)
    fi
    echo "${_tag}"
}

list_bridge_python_tags() {
    local _wheel_dir="$1"
    local _tags=""
    local _wheel
    local _base
    local _tag
    for _wheel in "${_wheel_dir}"/ge_py_pass_bridge-*.whl; do
        [ -f "${_wheel}" ] || continue
        _base=$(basename "${_wheel}")
        _tag=$(echo "${_base}" | sed -n 's/^ge_py_pass_bridge-[^-]*-\(cp[0-9][0-9]*\)-\1-.*/\1/p')
        if [ -n "${_tag}" ]; then
            case " ${_tags} " in
                *" ${_tag} "*) ;;
                *) _tags="${_tags} ${_tag}" ;;
            esac
        fi
    done
    if [ -z "${_tags# }" ]; then
        echo "none"
    else
        echo "${_tags# }"
    fi
}

find_bridge_wheel() {
    local _wheel_dir="$1"
    local _python_tag="$2"
    local _wheel
    [ -n "${_python_tag}" ] || return 1
    for _wheel in "${_wheel_dir}"/ge_py_pass_bridge-*-"${_python_tag}"-"${_python_tag}"-*.whl; do
        if [ -f "${_wheel}" ]; then
            echo "${_wheel}"
            return 0
        fi
    done
    return 1
}

PYTHON_LLM_DATADIST_WHL="${sourcedir}/${pkg_arch_name}-linux/lib64/llm_datadist_v1-0.0.1-py3-none-any.whl"
PYTHON_DATAFLOW_WHL="${sourcedir}/${pkg_arch_name}-linux/lib64/dataflow-0.0.1-py3-none-any.whl"
PYTHON_GE_WHL="${sourcedir}/${pkg_arch_name}-linux/lib64/ge_py-0.0.1-py3-none-any.whl"
PYTHON_GE_WHL_DIR="${sourcedir}/${pkg_arch_name}-linux/lib64"

install_whl_package() {
    local _package="$1"
    echo "[ge-compiler] install python module package: ${_package}"
    if ! has_python_installer; then
        echo "[ge-compiler] ERROR: install ${_package} failed, python3 -m pip or pip3 is not installed."
        exit 1
    fi
    if [ -f "${_package}" ]; then
        run_pip install --disable-pip-version-check --upgrade --no-deps --force-reinstall "${_package}" 1> /dev/null
        local ret=$?
        if [ $ret -ne 0 ]; then
            echo "[ge-compiler] WARNING: install ${_package} failed, error code: ${ret}."
            exit 1
        else
            echo "[ge-compiler] install ${_package} successfully!"
        fi
    else
        echo "[ge-compiler] ERROR: install ${_package} failed, can not find the matched package for this platform."
        exit 1
    fi
}

install_ge_package() {
    local _ge_package="$1"
    local _wheel_dir="$2"
    local _python_tag
    local _bridge_wheel
    echo "[ge-compiler] install python module packages: ${_ge_package} and ge-py-pass-bridge"
    if ! has_python_installer; then
        echo "[ge-compiler] ERROR: install ${_ge_package} failed, python3 -m pip or pip3 is not installed."
        exit 1
    fi
    if [ ! -f "${_ge_package}" ]; then
        echo "[ge-compiler] ERROR: install ${_ge_package} failed, can not find the matched package for this platform."
        exit 1
    fi
    if ! ls "${_wheel_dir}"/ge_py_pass_bridge-*.whl >/dev/null 2>&1; then
        echo "[ge-compiler] WARNING: can not find native wheel packages in ${_wheel_dir}, install ${_ge_package} only."
        install_whl_package "${_ge_package}"
        return 0
    fi
    _python_tag=$(get_python_tag)
    if [ -z "${_python_tag}" ]; then
        echo "[ge-compiler] WARNING: can not detect python tag, install ${_ge_package} only."
        install_whl_package "${_ge_package}"
        return 0
    fi
    _bridge_wheel=$(find_bridge_wheel "${_wheel_dir}" "${_python_tag}")
    if [ -z "${_bridge_wheel}" ]; then
        echo "[ge-compiler] WARNING: can not find native wheel package for ${_python_tag} in ${_wheel_dir}, install ${_ge_package} only."
        install_whl_package "${_ge_package}"
        return 0
    fi
    run_pip install --disable-pip-version-check --upgrade --no-index --no-deps \
        --force-reinstall "${_ge_package}" "${_bridge_wheel}" 1> /dev/null
    local ret=$?
    if [ $ret -ne 0 ]; then
        echo "[ge-compiler] WARNING: install ge_py and ge-py-pass-bridge failed, error code: ${ret}. Install ${_ge_package} only."
        install_whl_package "${_ge_package}"
        return 0
    else
        echo "[ge-compiler] install ${_ge_package} and ge-py-pass-bridge successfully!"
    fi
}

echo "[ge-compiler] install ge-compiler extension module begin..."
install_whl_package "${PYTHON_LLM_DATADIST_WHL}"
install_whl_package "${PYTHON_DATAFLOW_WHL}"
install_ge_package "${PYTHON_GE_WHL}" "${PYTHON_GE_WHL_DIR}"
echo "[ge-compiler] the ge-compiler extension module installed successfully!"

exit 0
