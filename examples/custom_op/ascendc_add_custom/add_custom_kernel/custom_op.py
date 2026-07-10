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

"""Python implementation of AddCustom op (equivalent to custom_op.cpp).

Unsupported C++ interfaces:
  - ShapeInferOp (InferShape / InferDataType): Python base.py 未暴露，无法在 Python 中实现形状推导
  - CompilableOp (Compile): JIT 编译接口，Python 不支持
  - PortableOp (Serialize / Deserialize): 序列化接口，Python 不支持
  - ArgsUpdater (UpdateHostArgs): 主机参数刷新接口，Python 不支持
  - REG_OP / IMPL_OP / REG_AUTO_MAPPING_OP: C++ 静态注册宏，Python 使用 @register_op_impl 装饰器替代

Supported:
  - EagerExecuteOp (execute): 通过 @register_op_impl 装饰器注册，实现 NPU 端自定义算子的前向执行
"""

import math

import acl
from ge.custom_op import EagerExecuteOp, register_op_impl

BLOCK_SIZE_VALUE = 1024


@register_op_impl(op_type="AddCustom")
class AddCustom(EagerExecuteOp):
    def execute(self, ctx):
        input_x = ctx.get_input_tensor(0)
        input_y = ctx.get_input_tensor(1)

        output_shape = input_x.shape
        tensor_size = input_x.size
        data_type = input_x.data_type
        fmt = input_x.format

        output_z = ctx.malloc_output_tensor(0, output_shape, fmt, data_type)

        n_elements = input_x.storage_shape.size
        grid_x = math.ceil(n_elements / BLOCK_SIZE_VALUE)
        num_block = grid_x
        acl.launch_kernel(
            input_x.addr,
            input_y.addr,
            output_z.addr,
            tensor_size,
            num_block,
            ctx.stream,
        )
        return True
