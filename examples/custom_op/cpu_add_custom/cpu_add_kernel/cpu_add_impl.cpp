/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 目标1：CPU 加法算子实现，注册两个 dispatch key：
 *
 *   CPU        —— 供 GE AddCustom::Execute 在 host 侧直接调用（输入已搬至 CPU）
 *   PrivateUse1 —— 供 Python eager 模式在 NPU tensor 上调用（内部 D2H -> 计算 -> H2D）
 *   Meta        —— 供 torchair / torch.compile 图模式形状推导
 */

#include <torch/extension.h>

namespace cpu_ops {

/**
 * 核心 CPU 计算：输入 x / y 必须已在 host CPU 内存
 * 使用 AT_DISPATCH_FLOATING_TYPES 支持 float32 / float64
 */
static at::Tensor cpu_add_host(const at::Tensor& x, const at::Tensor& y) {
    at::Tensor z = at::empty_like(x);
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "cpu_add_host", [&]() {
        const scalar_t* x_ptr = x.data_ptr<scalar_t>();
        const scalar_t* y_ptr = y.data_ptr<scalar_t>();
        scalar_t* z_ptr = z.data_ptr<scalar_t>();
        const int64_t n = x.numel();
        for (int64_t i = 0; i < n; i++) {
            z_ptr[i] = x_ptr[i] + y_ptr[i];
        }
    });
    return z;
}

/**
 * CPU dispatch 入口：输入已在 CPU，直接计算
 * 由 GE AddCustom::Execute 通过 Dispatcher 调用
 */
at::Tensor cpu_add_cpu(const at::Tensor& x, const at::Tensor& y) {
    TORCH_CHECK(x.device().is_cpu(), "cpu_ops::cpu_add (CPU key): x must be on CPU");
    TORCH_CHECK(y.device().is_cpu(), "cpu_ops::cpu_add (CPU key): y must be on CPU");
    TORCH_CHECK(x.dtype() == y.dtype(), "cpu_ops::cpu_add: inputs must have the same dtype");
    TORCH_CHECK(x.sizes() == y.sizes(), "cpu_ops::cpu_add: inputs must have the same shape");
    return cpu_add_host(x, y);
}

/**
 * PrivateUse1（昇腾）dispatch 入口：输入在 NPU 设备
 * 先搬至 host CPU 计算，再将结果搬回原设备
 * 供 Python eager 模式下 NPU tensor 直接调用
 */
at::Tensor cpu_add_npu(const at::Tensor& x, const at::Tensor& y) {
    TORCH_CHECK(x.dtype() == y.dtype(), "cpu_ops::cpu_add: inputs must have the same dtype");
    TORCH_CHECK(x.sizes() == y.sizes(), "cpu_ops::cpu_add: inputs must have the same shape");

    // NPU -> CPU
    at::Tensor x_host = x.to(at::kCPU);
    at::Tensor y_host = y.to(at::kCPU);

    at::Tensor z_host = cpu_add_host(x_host, y_host);

    // CPU -> 原设备（NPU）
    return z_host.to(x.device());
}

}  // namespace cpu_ops

// 定义算子 schema
TORCH_LIBRARY(cpu_ops, m) {
    m.def("cpu_add(Tensor x, Tensor y) -> Tensor");
}

// CPU key：供 GE AddCustom::Execute 在搬至 host 后调用
TORCH_LIBRARY_IMPL(cpu_ops, CPU, m) {
    m.impl("cpu_add", TORCH_FN(cpu_ops::cpu_add_cpu));
}

// PrivateUse1 key：供 Python eager 模式 NPU tensor 调用
TORCH_LIBRARY_IMPL(cpu_ops, PrivateUse1, m) {
    m.impl("cpu_add", TORCH_FN(cpu_ops::cpu_add_npu));
}

// Meta key：torchair / torch.compile 图模式形状推导
TORCH_LIBRARY_IMPL(cpu_ops, Meta, m) {
    m.impl("cpu_add", [](const at::Tensor& x, const at::Tensor& y) -> at::Tensor {
        return at::empty_like(x);
    });
}
