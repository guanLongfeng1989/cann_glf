# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
目标3：使用 torch 图模式（torch.compile + torchair NPU backend）测试 cpu_add 算子

测试覆盖：
  1. Eager 模式：NPU tensor 调用 torch.ops.cpu_ops.cpu_add，触发 PrivateUse1 dispatch
  2. 图模式：torch.compile(fullgraph=True) + torchair，FX 节点经 converter 转为
            GE AddCustom，AddCustom::Execute 内部通过 libtorch Dispatcher(CPU key) 计算

dispatch 路径说明：
  Eager：torch.ops.cpu_ops.cpu_add(npu) -> PrivateUse1 key -> D2H + 计算 + H2D
  Graph：torchair 捕获完整 FX 图（fullgraph=True 保证无 graph break）
         -> converter -> GE AddCustom::Execute
         -> Dispatcher(CPU key) -> cpu_add_cpu -> cpu_add_host(循环计算)
"""

import os
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
import torchair
from torchair import register_fx_node_ge_converter
from torchair.ge import Tensor, TensorSpec

assert torch.npu.is_available(), "NPU is not available!"

# 加载自定义算子库（同时完成 TORCH_LIBRARY 注册和 GE 算子注册）
lib_path = os.path.join(os.path.dirname(__file__), "../build/libcust_opapi.so")
if not os.path.exists(lib_path):
    lib_path = "libcust_opapi.so"
torch.ops.load_library(lib_path)


# 注册 torchair FX converter：
# 图模式下 torchair 捕获 FX 图后，将 cpu_ops.cpu_add 节点转换为 GE AddCustom 算子
@register_fx_node_ge_converter(torch.ops.cpu_ops.cpu_add.default)
def convert_cpu_ops_cpu_add(x: Tensor, y: Tensor, meta_outputs: TensorSpec = None):
    return torchair.ge.custom_op(
        "AddCustom",
        inputs={"x": x, "y": y},
        outputs=["z"],
    )


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.ops.cpu_ops.cpu_add(x, y)


class TestCpuCustomAdd(TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.shape = [8, 2048]
        self.dtype = torch.float32
        self.rtol = 1e-4
        self.atol = 1e-4

    def test_eager_mode(self):
        """Eager 模式：NPU tensor 调用，触发 PrivateUse1 dispatch key"""
        x_cpu = torch.rand(self.shape, dtype=self.dtype)
        y_cpu = torch.rand(self.shape, dtype=self.dtype)

        z_npu = torch.ops.cpu_ops.cpu_add(x_cpu.npu(), y_cpu.npu())

        z_ref = torch.add(x_cpu, y_cpu)
        torch.testing.assert_close(z_npu.cpu(), z_ref, rtol=self.rtol, atol=self.atol,
                                   msg="[Eager] Numerical mismatch")

    def test_graph_mode(self):
        """图模式：torch.compile(fullgraph=True) + torchair NPU backend

        fullgraph=True：要求整个 forward 能被捕获为单一完整 FX 图，
        若存在 graph break 则报错，确保自定义算子的 Meta 实现和 converter 都正确注册。

        完整调用链：
          torch.compile(fullgraph=True) 捕获完整 FX 图
          -> torchair converter 将 cpu_ops.cpu_add 转为 GE AddCustom
          -> GE 执行 AddCustom::Execute
          -> Dispatcher(CPU key) 调用 cpu_ops::cpu_add_cpu
          -> cpu_add_host 循环计算
        """
        model = Model().npu()

        config = torchair.CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=config)
        compiled_model = torch.compile(model, backend=npu_backend, fullgraph=True)

        x_cpu = torch.rand(self.shape, dtype=self.dtype)
        y_cpu = torch.rand(self.shape, dtype=self.dtype)

        z_npu = compiled_model(x_cpu.npu(), y_cpu.npu())

        z_ref = torch.add(x_cpu, y_cpu)
        torch.testing.assert_close(z_npu.cpu(), z_ref, rtol=self.rtol, atol=self.atol,
                                   msg="[Graph] Numerical mismatch")


if __name__ == "__main__":
    run_tests()
