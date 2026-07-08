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
_KERNEL_BINARY_ENV = "ADD_CUSTOM_KERNEL_BINARY_PATH"
_KERNEL_LOCK = threading.Lock()
_KERNEL_BINARY_BUFFER = None
_KERNEL_BINARY = None
_BIN_HANDLE = None
_FUNC_HANDLE = None


def _format_addr(addr: int) -> str:
    return "0x{:x}".format(addr)


def _shape_dims(tensor):
    return tensor.storage_shape.dims


def _check_ret(ret, action: str) -> None:
    if ret != 0:
        raise RuntimeError("{} failed, ret={}".format(action, ret))


def _get_kernel_binary_path() -> Path:
    path = os.environ.get(_KERNEL_BINARY_ENV)
    if not path:
        path = str(Path(__file__).resolve().parents[1] / "build" / "add_custom.o")
    kernel_binary_path = Path(path).resolve()
    if not kernel_binary_path.is_file():
        raise RuntimeError("kernel binary not found: {}".format(kernel_binary_path))
    return kernel_binary_path


def _parse_create_binary_result(result):
    if isinstance(result, tuple):
        if len(result) != 2:
            raise RuntimeError(
                "acl.rt.create_binary returned unexpected result: {}".format(result)
            )
        binary, ret = result
        _check_ret(ret, "acl.rt.create_binary")
        return binary
    return result


def _cleanup_kernel():
    global _KERNEL_BINARY_BUFFER, _KERNEL_BINARY, _BIN_HANDLE, _FUNC_HANDLE
    try:
        import acl  # pylint: disable=import-outside-toplevel

        if _BIN_HANDLE is not None:
            acl.rt.binary_unload(_BIN_HANDLE)
        if _KERNEL_BINARY is not None:
            acl.rt.destroy_binary(_KERNEL_BINARY)
    except Exception:
        pass
    _FUNC_HANDLE = None
    _BIN_HANDLE = None
    _KERNEL_BINARY = None
    _KERNEL_BINARY_BUFFER = None


def _ensure_func_handle() -> int:
    global _KERNEL_BINARY_BUFFER, _KERNEL_BINARY, _BIN_HANDLE, _FUNC_HANDLE
    if _FUNC_HANDLE is not None:
        return _FUNC_HANDLE

    with _KERNEL_LOCK:
        if _FUNC_HANDLE is not None:
            return _FUNC_HANDLE

        import acl  # pylint: disable=import-outside-toplevel

        kernel_binary_path = _get_kernel_binary_path()
        kernel_binary_data = kernel_binary_path.read_bytes()
        if not kernel_binary_data:
            raise RuntimeError("kernel binary is empty: {}".format(kernel_binary_path))

        _KERNEL_BINARY_BUFFER = ctypes.create_string_buffer(
            kernel_binary_data, len(kernel_binary_data)
        )
        _KERNEL_BINARY = _parse_create_binary_result(
            acl.rt.create_binary(
                ctypes.addressof(_KERNEL_BINARY_BUFFER), len(kernel_binary_data)
            )
        )
        _BIN_HANDLE, ret = acl.rt.binary_load(_KERNEL_BINARY)
        _check_ret(ret, "acl.rt.binary_load")
        _FUNC_HANDLE, ret = acl.rt.binary_get_function(_BIN_HANDLE, _KERNEL_NAME)
        _check_ret(ret, "acl.rt.binary_get_function")
        atexit.register(_cleanup_kernel)
        print(
            "[PythonCustomOp] loaded kernel binary={}, kernel={}".format(
                kernel_binary_path, _KERNEL_NAME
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
