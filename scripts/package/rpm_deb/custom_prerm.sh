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
    echo "[ge-compiler] WARNING: can not detect system python site-packages directory, skip whl uninstall."
    exit 0
fi

DATAFLOW_NAME="dataflow"
LLM_DATADIST_NAME="llm_datadist_v1"
GE_PY_NAME="ge_py"
GE_PY_PASS_BRIDGE_NAME="ge-py-pass-bridge"

whl_uninstall_package() {
    local _module="$1"
    local _module_dist_name="${_module//-/_}"
    if [ -d "${WHL_INSTALL_DIR_PATH}/${_module}" ] ||
        ls "${WHL_INSTALL_DIR_PATH}/${_module_dist_name}-"*.dist-info >/dev/null 2>&1; then
        export PYTHONPATH="${WHL_INSTALL_DIR_PATH}"
        pip3 uninstall -y "${_module}" > /dev/null 2>&1
        local ret=$?
        if [ $ret -ne 0 ]; then
            echo "[ge-compiler] WARNING: uninstall ${_module} from ${WHL_INSTALL_DIR_PATH} failed, error code: ${ret}."
        else
            echo "[ge-compiler] ${_module} uninstalled successfully!"
        fi
    else
        pip3 show "${_module}" > /dev/null 2>&1
        if [ $? -ne 0 ]; then
            echo "[ge-compiler] ${_module} is not installed, skip uninstall."
        else
            pip3 uninstall -y "${_module}" 1> /dev/null
            local ret=$?
            if [ $ret -ne 0 ]; then
                echo "[ge-compiler] WARNING: uninstall ${_module} failed, error code: ${ret}."
            else
                echo "[ge-compiler] ${_module} uninstalled successfully!"
            fi
        fi
    fi
}

echo "[ge-compiler] uninstall ge-compiler extension module begin..."

chmod +w -R "${WHL_INSTALL_DIR_PATH}/llm_datadist_v1" 2> /dev/null
chmod +w -R "${WHL_INSTALL_DIR_PATH}/llm_datadist_v1-*.dist-info" 2> /dev/null
chmod +w -R "${WHL_INSTALL_DIR_PATH}/dataflow" 2> /dev/null
chmod +w -R "${WHL_INSTALL_DIR_PATH}/dataflow-*.dist-info" 2> /dev/null
chmod +w -R "${WHL_INSTALL_DIR_PATH}/ge" 2> /dev/null
chmod +w -R "${WHL_INSTALL_DIR_PATH}/ge_py" 2> /dev/null
chmod +w -R "${WHL_INSTALL_DIR_PATH}/ge_py-*.dist-info" 2> /dev/null
chmod +w -R "${WHL_INSTALL_DIR_PATH}/ge_py_pass_bridge-*.dist-info" 2> /dev/null

whl_uninstall_package "${GE_PY_PASS_BRIDGE_NAME}"
whl_uninstall_package "${DATAFLOW_NAME}"
whl_uninstall_package "${LLM_DATADIST_NAME}"
whl_uninstall_package "${GE_PY_NAME}"

rm -fr "${WHL_INSTALL_DIR_PATH}/llm_datadist_v1" 2> /dev/null
rm -fr "${WHL_INSTALL_DIR_PATH}/dataflow" 2> /dev/null
rm -fr "${WHL_INSTALL_DIR_PATH}/ge_py" 2> /dev/null
rm -fr "${WHL_INSTALL_DIR_PATH}/ge/passes/python_pass_artifacts" 2> /dev/null
rm -f "${WHL_INSTALL_DIR_PATH}/ge/passes/_ge_pass_native.so" 2> /dev/null
rm -fr "${WHL_INSTALL_DIR_PATH}/ge_py_pass_bridge-"*.dist-info 2> /dev/null

echo "[ge-compiler] ge-compiler extension module uninstalled successfully!"

exit 0
