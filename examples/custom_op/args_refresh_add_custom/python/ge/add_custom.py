#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import atexit
import ctypes
import os
from pathlib import Path
import struct
import threading

from ge.custom_op import EagerExecuteOp, register_custom_op


_KERNEL_NAME = "add_custom"
_KERNEL_BLOCK_SIZE = 1024
_KERNEL_SOURCE_ENV = "ADD_CUSTOM_KERNEL_SOURCE_PATH"
_KERNEL_LOADER_ENV = "ADD_CUSTOM_KERNEL_LOADER_PATH"
_KERNEL_LOCK = threading.Lock()
_KERNEL_LOADER = None
_FUNC_HANDLE = None


def _format_addr(addr: int) -> str:
    return "0x{:x}".format(addr)


def _shape_dims(tensor):
    return tensor.storage_shape.dims


def _check_ret(ret, action: str) -> None:
    if ret != 0:
        raise RuntimeError("{} failed, ret={}".format(action, ret))


def _get_kernel_source_path() -> Path:
    path = os.environ.get(_KERNEL_SOURCE_ENV)
    if not path:
        path = str(
            Path(__file__).resolve().parents[2]
            / "cpp"
            / "add_custom_kernel"
            / "add_custom.asc"
        )
    kernel_source_path = Path(path).resolve()
    if not kernel_source_path.is_file():
        raise RuntimeError("kernel source not found: {}".format(kernel_source_path))
    return kernel_source_path


def _get_kernel_loader_path() -> Path:
    path = os.environ.get(_KERNEL_LOADER_ENV)
    if not path:
        path = str(
            Path(__file__).resolve().parents[1]
            / "build"
            / "libadd_python_custom_kernel_loader.so"
        )
    kernel_loader_path = Path(path).resolve()
    if not kernel_loader_path.is_file():
        raise RuntimeError("kernel loader not found: {}".format(kernel_loader_path))
    return kernel_loader_path


def _cleanup_kernel():
    global _KERNEL_LOADER, _FUNC_HANDLE
    try:
        if _KERNEL_LOADER is not None:
            _KERNEL_LOADER.UnloadAddCustomKernel()
    except Exception:
        pass
    _FUNC_HANDLE = None
    _KERNEL_LOADER = None


def _ensure_func_handle() -> int:
    global _KERNEL_LOADER, _FUNC_HANDLE
    if _FUNC_HANDLE is not None:
        return _FUNC_HANDLE

    with _KERNEL_LOCK:
        if _FUNC_HANDLE is not None:
            return _FUNC_HANDLE

        kernel_source_path = _get_kernel_source_path()
        kernel_loader_path = _get_kernel_loader_path()
        _KERNEL_LOADER = ctypes.CDLL(str(kernel_loader_path))
        _KERNEL_LOADER.GetAddCustomFuncHandle.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        _KERNEL_LOADER.GetAddCustomFuncHandle.restype = ctypes.c_int
        _KERNEL_LOADER.UnloadAddCustomKernel.argtypes = []
        _KERNEL_LOADER.UnloadAddCustomKernel.restype = None

        func_handle = ctypes.c_void_p()
        ret = _KERNEL_LOADER.GetAddCustomFuncHandle(
            str(kernel_source_path).encode(), ctypes.byref(func_handle)
        )
        _check_ret(ret, "GetAddCustomFuncHandle")
        if not func_handle.value:
            raise RuntimeError("GetAddCustomFuncHandle returned null func handle")
        _FUNC_HANDLE = int(func_handle.value)
        atexit.register(_cleanup_kernel)
        print(
            "[PythonCustomOp] loaded kernel loader={}, source={}, kernel={}".format(
                kernel_loader_path, kernel_source_path, _KERNEL_NAME
            )
        )
        return _FUNC_HANDLE


@register_custom_op(op_type="AddPythonCustomOp")
class AddPythonCustomOp(EagerExecuteOp):
    def execute(self, ctx):
        input_x = ctx.get_input_tensor(0)
        input_y = ctx.get_input_tensor(1)
        output_z = ctx.malloc_output_tensor(
            0, input_x.shape, input_x.format, input_x.data_type
        )
        element_count = int(input_x.shape_size)
        if element_count % _KERNEL_BLOCK_SIZE != 0:
            raise RuntimeError(
                "reused add_custom kernel requires element count to be a multiple of {}, got {}".format(
                    _KERNEL_BLOCK_SIZE, element_count
                )
            )
        num_blocks = element_count // _KERNEL_BLOCK_SIZE
        host_args = struct.pack(
            "QQQ", int(input_x.addr), int(input_y.addr), int(output_z.addr)
        )
        kernel_args = ctx.malloc_read_only_dev_args(host_args)
        func_handle = _ensure_func_handle()

        print("[PythonCustomOp] AddPythonCustomOp.execute called")
        print(
            "[PythonCustomOp] x shape={}, dtype={}, addr={}".format(
                _shape_dims(input_x), input_x.data_type, _format_addr(input_x.addr)
            )
        )
        print(
            "[PythonCustomOp] y shape={}, dtype={}, addr={}".format(
                _shape_dims(input_y), input_y.data_type, _format_addr(input_y.addr)
            )
        )
        print(
            "[PythonCustomOp] z shape={}, dtype={}, addr={}".format(
                _shape_dims(output_z), output_z.data_type, _format_addr(output_z.addr)
            )
        )
        print("[PythonCustomOp] stream={}".format(_format_addr(ctx.get_stream())))
        print(
            "[PythonCustomOp] kernel args addr={}, size={}, num_blocks={}".format(
                _format_addr(kernel_args.args_data), kernel_args.args_size, num_blocks
            )
        )

        import acl  # pylint: disable=import-outside-toplevel

        ret = acl.rt.launch_kernel(
            func_handle,
            num_blocks,
            kernel_args.args_data,
            kernel_args.args_size,
            ctx.get_stream(),
        )
        print("[PythonCustomOp] acl.rt.launch_kernel ret={}".format(ret))
        return ret == 0
