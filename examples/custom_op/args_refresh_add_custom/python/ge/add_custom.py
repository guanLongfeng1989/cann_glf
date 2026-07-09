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
from pathlib import Path

from ge.custom_op import EagerExecuteOp, register_custom_op


_KERNEL_NAME = "add_custom"
_KERNEL_BLOCK_SIZE = 1024


def _format_addr(addr: int) -> str:
    return "0x{:x}".format(addr)


def _shape_dims(tensor):
    return tensor.storage_shape.dims


def _check_ret(ret, action: str) -> None:
    if ret != 0:
        raise RuntimeError("{} failed, ret={}".format(action, ret))


def _get_kernel_binary_path() -> Path:
    kernel_binary_path = Path(__file__).resolve().parents[1] / "build" / "add_custom.o"
    if not kernel_binary_path.is_file():
        raise RuntimeError("kernel binary not found: {}".format(kernel_binary_path))
    return kernel_binary_path


def _unload_binary(bin_handle) -> None:
    import acl  # pylint: disable=import-outside-toplevel

    print("[PythonCustomOp] unload kernel binary")
    acl.rt.binary_unload(bin_handle)


def _load_kernel():
    import acl  # pylint: disable=import-outside-toplevel

    kernel_binary_path = _get_kernel_binary_path()
    options = [{"type": 1, "value": 1}]  # RT_DEV_BINARY_MAGIC_ELF_AIVEC
    bin_handle, ret = acl.rt.binary_load_from_file(str(kernel_binary_path), options)
    _check_ret(ret, "acl.rt.binary_load_from_file")
    try:
        func_handle, ret = acl.rt.binary_get_function(bin_handle, _KERNEL_NAME)
        _check_ret(ret, "acl.rt.binary_get_function")
    except Exception:
        acl.rt.binary_unload(bin_handle)
        raise

    atexit.register(_unload_binary, bin_handle)
    print(
        "[PythonCustomOp] loaded kernel binary={}, kernel={}".format(
            kernel_binary_path, _KERNEL_NAME
        )
    )
    return int(func_handle)


def _append_kernel_arg(acl, args_handle, value: int, name: str):
    host_value = ctypes.c_uint64(int(value))
    param_handle, ret = acl.rt.kernel_args_append(
        args_handle, ctypes.addressof(host_value), ctypes.sizeof(host_value)
    )
    _check_ret(ret, "acl.rt.kernel_args_append({})".format(name))
    return host_value, param_handle


def _build_kernel_args(func_handle: int, x_addr: int, y_addr: int, z_addr: int):
    import acl  # pylint: disable=import-outside-toplevel

    args_handle, ret = acl.rt.kernel_args_init(func_handle)
    _check_ret(ret, "acl.rt.kernel_args_init")
    host_values = []
    param_handles = []
    for name, value in (("x", x_addr), ("y", y_addr), ("z", z_addr)):
        host_value, param_handle = _append_kernel_arg(acl, args_handle, value, name)
        host_values.append(host_value)
        param_handles.append(param_handle)
    ret = acl.rt.kernel_args_finalize(args_handle)
    _check_ret(ret, "acl.rt.kernel_args_finalize")
    return args_handle, host_values, param_handles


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
        func_handle = _load_kernel()
        args_handle, host_values, param_handles = _build_kernel_args(
            func_handle, int(input_x.addr), int(input_y.addr), int(output_z.addr)
        )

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
            "[PythonCustomOp] kernel args handle={}, params={}, num_blocks={}".format(
                _format_addr(args_handle), len(param_handles), num_blocks
            )
        )

        import acl  # pylint: disable=import-outside-toplevel

        ret = acl.rt.launch_kernel_with_config(
            func_handle,
            num_blocks,
            ctx.get_stream(),
            [],
            args_handle,
            0,
        )
        print("[PythonCustomOp] acl.rt.launch_kernel_with_config ret={}".format(ret))
        # Keep host-side scalar values alive until the async launch has been enqueued.
        _ = host_values
        if ret != 0:
            return False
        return True
