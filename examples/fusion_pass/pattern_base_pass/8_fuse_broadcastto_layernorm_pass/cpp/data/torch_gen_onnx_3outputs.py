#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
生成测试 ONNX 模型：LayerNormalization 的 y, mean, variance 都有消费者
"""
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

    # 创建 LayerNormalization 节点，输出 y, mean, variance
    layernorm = helper.make_node('LayerNormalization',
                                  ['x', 'gamma_big', 'beta_big'],
                                  ['y', 'mean', 'variance'],
                                  axis=-1,
                                  epsilon=1e-6)

    # 创建消费者节点，使用 mean 和 variance
    # mean + 1.0
    mean_add_const = helper.make_tensor('mean_add_const', TensorProto.FLOAT, [1], [1.0])
    mean_add = helper.make_node('Add', ['mean', 'mean_add_const'], ['mean_plus_1'])
    
    # variance * 2.0
    var_mul_const = helper.make_tensor('var_mul_const', TensorProto.FLOAT, [1], [2.0])
    var_mul = helper.make_node('Mul', ['variance', 'var_mul_const'], ['variance_times_2'])
    
    # y + mean_plus_1 + variance_times_2
    add1 = helper.make_node('Add', ['y', 'mean_plus_1'], ['temp'])
    add2 = helper.make_node('Add', ['temp', 'variance_times_2'], ['output'])

    # 创建输出张量
    output = helper.make_tensor_value_info('output', TensorProto.FLOAT, [2, 32, 128])

    # 创建图
    graph = helper.make_graph(
        [gamma_big, beta_big, layernorm, mean_add, var_mul, add1, add2],
        'broadcastto_layernorm_3outputs_graph',
        [x, gamma_small, beta_small],
        [output],
        initializer=[shape_tensor, mean_add_const, var_mul_const]
    )

    # 创建模型
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid('', 17)]
    )

    # 保存模型
    onnx.save(model, 'model_3outputs.onnx')
    print('ONNX model saved to model_3outputs.onnx')


if __name__ == "__main__":
    convert()
