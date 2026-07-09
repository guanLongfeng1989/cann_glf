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
_ACL_MEM_MALLOC_NORMAL_ONLY = 2
_ACL_MEMCPY_HOST_TO_DEVICE = 1


class _AddKernelArgs(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_uint64),
        ("y", ctypes.c_uint64),
        ("z", ctypes.c_uint64),
    ]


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


def _destroy_binary(binary, bin_handle) -> None:
    import acl  # pylint: disable=import-outside-toplevel

    print("[PythonCustomOp] unload kernel binary")
    acl.rt.binary_unload(bin_handle)
    acl.rt.destroy_binary(binary)


def _load_kernel():
    import acl  # pylint: disable=import-outside-toplevel

    kernel_binary_path = _get_kernel_binary_path()
    kernel_binary = kernel_binary_path.read_bytes()
    kernel_buffer = ctypes.create_string_buffer(kernel_binary)
    binary = acl.rt.create_binary(ctypes.addressof(kernel_buffer), len(kernel_binary))
    if not binary:
        raise RuntimeError("acl.rt.create_binary returned null binary")

    bin_handle = None
    try:
        bin_handle, ret = acl.rt.binary_load(binary)
        _check_ret(ret, "acl.rt.binary_load")
        func_handle, ret = acl.rt.binary_get_function(bin_handle, _KERNEL_NAME)
        _check_ret(ret, "acl.rt.binary_get_function")
    except Exception:
        if bin_handle is not None:
            acl.rt.binary_unload(bin_handle)
        acl.rt.destroy_binary(binary)
        raise

    def unload_kernel():
        _destroy_binary(binary, bin_handle)
        # Keep the host-side kernel data alive until binary is destroyed.
        _ = kernel_buffer

    atexit.register(unload_kernel)
    print(
        "[PythonCustomOp] loaded kernel binary={}, kernel={}".format(
            kernel_binary_path, _KERNEL_NAME
        )
    )
    return int(func_handle)


def _malloc_device_args(host_args: _AddKernelArgs):
    import acl  # pylint: disable=import-outside-toplevel

    args_size = ctypes.sizeof(host_args)
    dev_args, ret = acl.rt.malloc(args_size, _ACL_MEM_MALLOC_NORMAL_ONLY)
    _check_ret(ret, "acl.rt.malloc(dev_args)")
    try:
        ret = acl.rt.memcpy(
            dev_args,
            args_size,
            ctypes.addressof(host_args),
            args_size,
            _ACL_MEMCPY_HOST_TO_DEVICE,
        )
        _check_ret(ret, "acl.rt.memcpy(dev_args)")
    except Exception:
        acl.rt.free(dev_args)
        raise
    return dev_args, args_size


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
        host_args = _AddKernelArgs(
            int(input_x.addr), int(input_y.addr), int(output_z.addr)
        )
        dev_args, args_size = _malloc_device_args(host_args)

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
                _format_addr(dev_args), args_size, num_blocks
            )
        )

        import acl

        ret = acl.rt.launch_kernel(
            func_handle,
            num_blocks,
            dev_args,
            args_size,
            ctx.get_stream(),
        )
        print("[PythonCustomOp] acl.rt.launch_kernel ret={}".format(ret))
        if ret != 0:
            acl.rt.free(dev_args)
            return False
        return True
