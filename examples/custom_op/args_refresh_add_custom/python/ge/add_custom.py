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

from ge.custom_op import EagerExecuteOp, register_op_impl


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


def _get_kernel_source_path() -> Path:
    kernel_source_path = (
        Path(__file__).resolve().parents[2]
        / "cpp"
        / "add_custom_kernel"
        / "add_custom.asc"
    )
    if not kernel_source_path.is_file():
        raise RuntimeError("kernel source not found: {}".format(kernel_source_path))
    return kernel_source_path


def _get_kernel_loader_path() -> Path:
    kernel_loader_path = (
        Path(__file__).resolve().parents[1]
        / "build"
        / "libadd_python_custom_kernel_loader.so"
    )
    if not kernel_loader_path.is_file():
        raise RuntimeError("kernel loader not found: {}".format(kernel_loader_path))
    return kernel_loader_path


def _load_kernel():
    kernel_source_path = _get_kernel_source_path()
    kernel_loader_path = _get_kernel_loader_path()
    kernel_loader = ctypes.CDLL(str(kernel_loader_path))
    kernel_loader.GetAddCustomFuncHandle.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    kernel_loader.GetAddCustomFuncHandle.restype = ctypes.c_int
    kernel_loader.UnloadAddCustomKernel.argtypes = []
    kernel_loader.UnloadAddCustomKernel.restype = None

    func_handle = ctypes.c_void_p()
    ret = kernel_loader.GetAddCustomFuncHandle(
        str(kernel_source_path).encode(), ctypes.byref(func_handle)
    )
    _check_ret(ret, "GetAddCustomFuncHandle")
    if not func_handle.value:
        raise RuntimeError("GetAddCustomFuncHandle returned null func handle")
    print(
        "[PythonCustomOp] loaded kernel loader={}, source={}, kernel={}".format(
            kernel_loader_path, kernel_source_path, _KERNEL_NAME
        )
    )

    def unload_kernel():
        print("[PythonCustomOp] unload kernel loader")
        kernel_loader.UnloadAddCustomKernel()

    atexit.register(unload_kernel)
    return int(func_handle.value)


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


@register_op_impl(op_type="AddPythonCustomOp")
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
            raise RuntimeError("acl.rt.launch_kernel failed, ret={}".format(ret))
