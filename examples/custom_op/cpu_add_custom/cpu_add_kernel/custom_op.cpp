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
 * 目标2：GE 自定义算子 AddCustom，通过 libtorch Dispatcher 调用 cpu_ops::cpu_add
 *
 * 执行流程（GE 图模式下）：
 *   1. GE Execute 获取 gert::Tensor（数据位于 NPU 设备）
 *   2. aclrtMemcpy(D2H) 将 NPU 数据搬至 host CPU 缓冲
 *   3. torch::from_blob 将 CPU 缓冲包装为 at::Tensor
 *   4. 通过 libtorch Dispatcher 调用 cpu_ops::cpu_add（CPU dispatch key 自动匹配）
 *   5. aclrtMemcpy(H2D) 将计算结果写入 GE 输出 Tensor
 *
 * 调用链说明：
 *   cpu tensor 传入 op.call() -> Dispatcher 根据 tensor device 选 CPU key
 *   -> cpu_ops::cpu_add_cpu -> cpu_add_host（循环计算）
 */

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>
#include <torch/torch.h>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "register/op_def_registry.h"
#include "graph/tensor.h"
#include "graph/custom_op.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_registry.h"

using namespace ge;

/**
 * 将 ge::DataType 映射为 at::ScalarType
 */
static at::ScalarType MapGeDtypeToTorch(DataType dtype) {
    switch (dtype) {
        case DT_FLOAT:   return at::kFloat;
        case DT_DOUBLE:  return at::kDouble;
        case DT_FLOAT16: return at::kHalf;
        case DT_BF16:    return at::kBFloat16;
        case DT_INT32:   return at::kInt;
        case DT_INT64:   return at::kLong;
        default:
            std::cerr << "[AddCustom] Unsupported dtype " << dtype << ", fallback to float32" << std::endl;
            return at::kFloat;
    }
}

/**
 * AddCustom：GE 自定义加法算子
 *
 * 核心设计：通过 libtorch Dispatcher 调用已注册的 cpu_ops::cpu_add（CPU key），
 * 而不是直接调用函数，保持与 PyTorch 算子体系的一致性。
 *
 * cpu_add_impl.cpp 注册了两个 key：
 *   - CPU key      <- Execute 里 CPU tensor 自动匹配此 key
 *   - PrivateUse1  <- Python eager 模式 NPU tensor 匹配此 key
 */
class AddCustom : public EagerExecuteOp {
public:
    graphStatus Execute(gert::EagerOpExecutionContext *ctx) {
        const gert::Tensor *input_x = ctx->GetInputTensor(0);
        const gert::Tensor *input_y = ctx->GetInputTensor(1);
        if (input_x == nullptr || input_y == nullptr) {
            std::cerr << "[AddCustom] Input tensor is null!" << std::endl;
            return GRAPH_FAILED;
        }

        // 获取形状和类型
        std::vector<int64_t> sizes;
        for (size_t i = 0; i < input_x->GetShape().GetDimNum(); i++) {
            sizes.push_back(input_x->GetShape().GetDim(i));
        }
        at::ScalarType torch_dtype = MapGeDtypeToTorch(input_x->GetDataType());
        const size_t tensor_bytes = input_x->GetSize();

        // Step 1: NPU -> CPU（D2H）
        std::vector<uint8_t> x_host(tensor_bytes);
        std::vector<uint8_t> y_host(tensor_bytes);
        if (aclrtMemcpy(x_host.data(), tensor_bytes,
                        input_x->GetAddr(), tensor_bytes,
                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
            aclrtMemcpy(y_host.data(), tensor_bytes,
                        input_y->GetAddr(), tensor_bytes,
                        ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
            std::cerr << "[AddCustom] aclrtMemcpy D2H failed!" << std::endl;
            return GRAPH_FAILED;
        }

        // Step 2: 包装为 CPU at::Tensor（不持有内存）
        at::Tensor torch_x = torch::from_blob(x_host.data(), sizes, torch_dtype);
        at::Tensor torch_y = torch::from_blob(y_host.data(), sizes, torch_dtype);

        // Step 3: 通过 libtorch Dispatcher 调用 cpu_ops::cpu_add
        // torch_x / torch_y 是 CPU tensor，op.call() 自动 dispatch 到 CPU key
        // 对应 cpu_add_impl.cpp 中 TORCH_LIBRARY_IMPL(cpu_ops, CPU, m) 的注册
        static const auto cpu_add_op =
            torch::Dispatcher::singleton()
                .findSchemaOrThrow("cpu_ops::cpu_add", "")
                .typed<at::Tensor(const at::Tensor&, const at::Tensor&)>();
        at::Tensor torch_z = cpu_add_op.call(torch_x, torch_y);

        // Step 4: 申请 GE 输出 Tensor
        const gert::StorageShape &output_shape = input_x->GetShape();
        DataType data_type = input_x->GetDataType();
        const gert::StorageFormat &format = input_x->GetFormat();
        gert::Tensor *output_z = ctx->MallocOutputTensor(0, output_shape, format, data_type);
        if (output_z == nullptr) {
            std::cerr << "[AddCustom] Failed to malloc output tensor!" << std::endl;
            return GRAPH_FAILED;
        }

        // Step 5: CPU -> NPU（H2D）
        if (aclrtMemcpy(output_z->GetAddr(), tensor_bytes,
                        torch_z.data_ptr(), tensor_bytes,
                        ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            std::cerr << "[AddCustom] aclrtMemcpy H2D failed!" << std::endl;
            return GRAPH_FAILED;
        }

        return GRAPH_SUCCESS;
    }
};

/**
 * 注册 GE 自定义算子
 */
REG_OP(AddCustom)
    .INPUT(x, "T")
    .INPUT(y, "T")
    .OUTPUT(z, "T")
    .DATATYPE(T, TensorType({DT_FLOAT, DT_DOUBLE, DT_FLOAT16, DT_BF16, DT_INT32, DT_INT64}))
    .OP_END_FACTORY_REG(AddCustom);

/**
 * 形状推导：输出与输入 x 形状相同
 */
graphStatus InferShapeForAdd(gert::InferShapeContext *context) {
    const auto *input_shape = context->GetInputShape(0);
    auto *output_shape = context->GetOutputShape(0);
    if (input_shape == nullptr || output_shape == nullptr) {
        return GRAPH_FAILED;
    }
    *output_shape = *input_shape;
    return GRAPH_SUCCESS;
}

IMPL_OP(AddCustom).InferShape(InferShapeForAdd);

REG_AUTO_MAPPING_OP(AddCustom);
