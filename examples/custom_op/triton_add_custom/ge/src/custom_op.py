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

"""Python implementation of Triton AddCustom op (equivalent to custom_op.cpp).

Unsupported C++ interfaces:
  - ShapeInferOp (InferShape / InferDataType): Python base.py 未暴露，无法在 Python 中实现形状推导
  - CompilableOp (Compile): JIT 编译接口，Python 不支持
  - PortableOp (Serialize / Deserialize): 序列化接口，Python 不支持
  - ArgsUpdater (UpdateHostArgs): 主机参数刷新接口，Python 不支持
  - REG_AUTO_MAPPING_OP: C++ 静态注册宏，Python 使用 @register_custom_op 装饰器替代

Supported:
  - EagerExecuteOp (execute): 通过 @register_custom_op 装饰器注册，实现 NPU 端 Triton 自定义算子的前向执行
"""

import ctypes
import math
import acl
from ge.custom_op import EagerExecuteOp, EagerOpExecutionContext, register_custom_op

ACL_ERROR_NONE = 0
ACL_RT_BINARY_LOAD_OPT_MAGIC = 0
ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE = 1

BLOCK_SIZE_VALUE = 1024
NPUBIN_PATH = "./add_kernel.npubin"
KERNEL_NAME = "add_kernel"


def _load_npubin(file_path):
    try:
        with open(file_path, "rb") as f:
            return f.read()
    except OSError:
        return b""


class _BinaryLoadOptionValue(ctypes.Union):
    _fields_ = [
        ("magic", ctypes.c_int),
        ("_pad", ctypes.c_uint64),
    ]


class _BinaryLoadOption(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("value", _BinaryLoadOptionValue),
    ]


class _BinaryLoadOptions(ctypes.Structure):
    _fields_ = [
        ("numOpt", ctypes.c_uint32),
        ("options", ctypes.POINTER(_BinaryLoadOption)),
    ]


class _KernelArgs(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("sync_block_lock", ctypes.c_void_p),
        ("workspace_addr", ctypes.c_void_p),
        ("arg0", ctypes.c_void_p),
        ("arg1", ctypes.c_void_p),
        ("arg2", ctypes.c_void_p),
        ("arg3", ctypes.c_int32),
        ("grid_x", ctypes.c_int32),
        ("grid_y", ctypes.c_int32),
        ("grid_z", ctypes.c_int32),
    ]


@register_custom_op(op_type="AddCustom")
class AddCustom(EagerExecuteOp):
    def execute(self, ctx: EagerOpExecutionContext):
        bin_data = _load_npubin(NPUBIN_PATH)
        if not bin_data:
            return False

        load_option = _BinaryLoadOption()
        load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC
        load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE

        load_options = _BinaryLoadOptions()
        load_options.numOpt = 1
        load_options.options = ctypes.pointer(load_option)

        bin_handle = ctypes.c_void_p()
        ret = acl.aclrtBinaryLoadFromData(
            bin_data, len(bin_data), ctypes.byref(load_options), ctypes.byref(bin_handle)
        )
        if ret != ACL_ERROR_NONE:
            return False

        func_handle = ctypes.c_void_p()
        ret = acl.aclrtBinaryGetFunction(bin_handle, KERNEL_NAME.encode(), ctypes.byref(func_handle))
        if ret != ACL_ERROR_NONE:
            return False

        input_x = ctx.get_input_tensor(0)
        input_y = ctx.get_input_tensor(1)

        output_z = ctx.malloc_output_tensor(0, input_x.shape, input_x.format, input_x.data_type)

        n_elements = input_x.storage_shape.size
        grid_x = math.ceil(n_elements / BLOCK_SIZE_VALUE)

        args = _KernelArgs(
            sync_block_lock=None,
            workspace_addr=None,
            arg0=input_x.addr,
            arg1=input_y.addr,
            arg2=output_z.addr,
            arg3=n_elements,
            grid_x=grid_x,
            grid_y=1,
            grid_z=1,
        )

        ret = acl.aclrtLaunchKernelWithHostArgs(
            func_handle, grid_x, ctx.stream, None, ctypes.byref(args), ctypes.sizeof(args), None, 0
        )
        if ret != ACL_ERROR_NONE:
            return False

        return True
