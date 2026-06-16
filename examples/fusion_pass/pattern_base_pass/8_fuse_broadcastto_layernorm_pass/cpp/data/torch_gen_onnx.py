#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import onnx
from onnx import helper, TensorProto


def convert():
    # 创建输入张量
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [2, 32, 128])
    gamma_small = helper.make_tensor_value_info('gamma_small', TensorProto.FLOAT, [128])
    beta_small = helper.make_tensor_value_info('beta_small', TensorProto.FLOAT, [128])

    # 创建 shape 常量（作为 initializer）
    shape_tensor = helper.make_tensor('shape', TensorProto.INT64, [3], [2, 32, 128])

    # 创建 Expand 节点（ATC 会将其转换为 BroadcastTo）
    gamma_big = helper.make_node('Expand', ['gamma_small', 'shape'], ['gamma_big'])
    beta_big = helper.make_node('Expand', ['beta_small', 'shape'], ['beta_big'])

    # 创建 LayerNormalization 节点
    layernorm = helper.make_node('LayerNormalization',
                                  ['x', 'gamma_big', 'beta_big'],
                                  ['y'],
                                  axis=-1,
                                  epsilon=1e-6)

    # 创建输出张量
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [2, 32, 128])

    # 创建图
    graph = helper.make_graph(
        [gamma_big, beta_big, layernorm],
        'broadcastto_layernorm_graph',
        [x, gamma_small, beta_small],
        [y],
        initializer=[shape_tensor]
    )

    # 创建模型
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid('', 17)]
    )

    # 保存模型
    onnx.save(model, 'model.onnx')
    print('ONNX model saved to model.onnx')


if __name__ == "__main__":
    convert()
