#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import traceback

import numpy as np

from ge.es.graph_builder import GraphBuilder, attr_scope
from ge.graph import DumpFormat, Tensor
from ge.graph.types import DataType, Format
from ge.ge_global import GeApi
from ge.session import Session
from ge.es.all import ConcatV2, Gather, Reshape, Unsqueeze


HOST_TENSOR_ATTR = "_host_tensor"
DYNAMIC_SHAPE_PARTITIONED_ATTR = "_dynamic_shape_partitioned"


def build_host_cpu_shape_graph():
    builder = GraphBuilder("MakeHostCpuShapeGraph")
    # Python ES 暂未暴露 SetGraphUnknownFlag；HostcpuEngineUpdatePass 会读取该图属性判断动态图。
    # 样例显式设置，避免仅写 -1 shape 时仍被识别为静态图而跳过 Host CPU 调度优化。
    builder.set_graph_attr_bool(DYNAMIC_SHAPE_PARTITIONED_ATTR, True)

    # data 使用动态第一维，确保 HostcpuEngineUpdatePass 不因静态图直接跳过。
    data = builder.create_input(
        index=0,
        name="data",
        data_type=DataType.DT_FLOAT,
        format=Format.FORMAT_ND,
        shape=[-1, 4],
    )

    # host_shape 模拟前端对 shape / CPU placement 输入打标后的 Data 节点。
    with attr_scope({HOST_TENSOR_ATTR: True}):
        host_shape = builder.create_input(
            index=1,
            name="host_shape",
            data_type=DataType.DT_INT64,
            format=Format.FORMAT_ND,
            shape=[4],
        )

    # 对齐设计文档中的 Gather -> Unsqueeze -> Concat -> Reshape shape 链。
    gathered_dims = Gather(host_shape, builder.create_vector_int64([0, 1]))
    front_dims = Unsqueeze(gathered_dims, axes=[0])
    tail_dims = builder.create_const_int64([2, 1], shape=[1, 2])
    shape_rank2 = ConcatV2([front_dims, tail_dims], concat_dim=1, N=2)
    target_shape = Reshape(shape_rank2, builder.create_vector_int64([-1]))

    reshaped = Reshape(data, target_shape)
    return builder.build_and_reset([reshaped, target_shape])


def dump_graph(graph):
    graph.dump_to_file(format=DumpFormat.kOnnx, suffix="make_host_cpu_shape_graph")
    graph.dump_to_file(format=DumpFormat.kTxt, suffix="make_host_cpu_shape_graph")


def make_inputs():
    data = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
    # Gather 前两维得到 [2, 2]，拼接尾部 [2, 1] 后得到目标 shape [2, 2, 2, 1]。
    host_shape = np.array([2, 2, 2, 1], dtype=np.int64)
    return [
        Tensor(data.flatten().tolist(), None, DataType.DT_FLOAT, Format.FORMAT_ND, [2, 4]),
        Tensor(host_shape.flatten().tolist(), None, DataType.DT_INT64, Format.FORMAT_ND, [4]),
    ]


def run_graph(graph, device_id="0") -> int:
    os.environ.setdefault("ENABLE_RUNTIME_V2", "1")
    config = {
        "ge.exec.deviceId": str(device_id),
        "ge.graphRunMode": "0",
    }
    graph_options = {
        "ge.inputShape": "data:-1,4;host_shape:4",
        "input_shape_range": "data:[1~8,4];host_shape:[4]",
        "ge.optimizationSwitch": "HostShapeOptimizationPass:on",
    }

    ge_api = GeApi()
    ret = ge_api.ge_initialize(config)
    if ret != 0:
        print(f"[Error] GE 初始化失败，返回码: {ret}")
        return ret

    try:
        session = Session()
        graph_id = 1
        ret = session.add_graph(graph_id, graph, graph_options)
        if ret != 0:
            print(f"[Error] 添加图失败，返回码: {ret}")
            return ret

        outputs = session.run_graph(graph_id, make_inputs())
        print("[Info] 图运行成功")
        for idx, tensor in enumerate(outputs):
            print(f"Output[{idx}]详情：{tensor}")
        return 0
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[Error] 执行过程中出错: {exc}")
        traceback.print_exc()
        return -1
    finally:
        print("[Info] 清理 GE 环境")
        ge_api.ge_finalize()


if __name__ == "__main__":
    host_cpu_shape_graph = build_host_cpu_shape_graph()
    dump_graph(host_cpu_shape_graph)
    raise SystemExit(run_graph(host_cpu_shape_graph))
