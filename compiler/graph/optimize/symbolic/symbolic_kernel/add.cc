/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/plugin/ge_make_unique_util.h"
#include "common/util/mem_utils.h"
#include "common/checker.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"
#include "graph/optimize/symbolic/symbol_compute_context.h"
#include "graph/optimize/symbolic/symbolic_kernel_factory.h"

namespace ge {
namespace {
constexpr size_t kX1InputIndex = 0UL;
constexpr size_t kX2InputIndex = 1UL;
constexpr size_t kOutputIndex = 0UL;
constexpr int64_t kMaxSupportOutputSize = 8L;

std::vector<int64_t> AlignShape(const std::vector<int64_t> &src, const std::vector<int64_t> &dst) {
  std::vector<int64_t> aligned = src;
  while (aligned.size() < dst.size()) {
    aligned.insert(aligned.begin(), 1);
  }
  return aligned;
}

std::vector<int64_t> ComputeStrides(const std::vector<int64_t> &shape) {
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return strides;
}

bool BroadcastValues(const std::vector<Expression> &src_data, const std::vector<int64_t> &src_shape,
                     const std::vector<int64_t> &dst_shape, std::vector<Expression> &dst_data) {
  std::vector<int64_t> aligned_src = AlignShape(src_shape, dst_shape);
  if (aligned_src.size() != dst_shape.size()) {
    GELOGW("[Add] Broadcast failed, aligned size %zu != dst size %zu", aligned_src.size(), dst_shape.size());
    return false;
  }
  for (size_t i = 0U; i < dst_shape.size(); ++i) {
    if (aligned_src[i] != 1 && aligned_src[i] != dst_shape[i]) {
      GELOGW("[Add] Broadcast failed, dim %zu: src=%lld, dst=%lld", i, aligned_src[i], dst_shape[i]);
      return false;
    }
  }

  int64_t total_elements = 1;
  for (auto dim : dst_shape) {
    total_elements *= dim;
  }

  if (static_cast<int64_t>(src_data.size()) == total_elements) {
    dst_data = src_data;
    return true;
  }

  std::vector<int64_t> src_strides = ComputeStrides(aligned_src);
  std::vector<int64_t> dst_strides = ComputeStrides(dst_shape);
  dst_data.reserve(total_elements);

  for (int64_t pos = 0; pos < total_elements; ++pos) {
    int64_t src_linear = 0;
    for (size_t i = 0U; i < dst_shape.size(); ++i) {
      int64_t dim = aligned_src[i];
      int64_t idx = (pos / dst_strides[i]) % dst_shape[i];
      src_linear += (idx % dim) * src_strides[i];
    }
    dst_data.push_back(src_data[src_linear]);
  }
  return true;
}
}  // namespace

static graphStatus AddSymbolicKernelCompute(gert::InferSymbolComputeContext *context) {
  GE_ASSERT_NOTNULL(context);
  GELOGI("[Add] Enter symbolic kernel, node %s[%s]", context->GetNodeName(), context->GetNodeType());

  // 1. Get input symbolic tensors
  auto x1_tensor = context->GetInputSymbolTensor(kX1InputIndex);
  auto x2_tensor = context->GetInputSymbolTensor(kX2InputIndex);
  GE_UNSUPPORTED_IF_NULL(x1_tensor);
  GE_UNSUPPORTED_IF_NULL(x2_tensor);

  // 2. Get symbolic values
  auto x1_values = x1_tensor->GetSymbolicValue();
  auto x2_values = x2_tensor->GetSymbolicValue();
  if (x1_values == nullptr || x1_values->empty() || x2_values == nullptr || x2_values->empty()) {
    GELOGI("[Add] Unsupported: input symbolic value is empty, node %s[%s]",
           context->GetNodeName(), context->GetNodeType());
    return UNSUPPORTED;
  }

  // 3. Get input shapes and compute broadcast output shape
  auto x1_shape = context->GetInputSymbolShape(kX1InputIndex);
  auto x2_shape = context->GetInputSymbolShape(kX2InputIndex);
  GE_UNSUPPORTED_IF_NULL(x1_shape);
  GE_UNSUPPORTED_IF_NULL(x2_shape);

  std::vector<Expression> out_dims;
  if (SymbolicInferUtil::Broadcast({x1_shape->GetDims(), x2_shape->GetDims()}, out_dims) != SUCCESS) {
    GELOGI("[Add] Unsupported: broadcast shape failed, node %s[%s]",
           context->GetNodeName(), context->GetNodeType());
    return UNSUPPORTED;
  }

  // 4. Get const input dims for broadcast value computation
  std::vector<int64_t> x1_shape_value;
  std::vector<int64_t> x2_shape_value;
  if (!context->GetConstInputDims(kX1InputIndex, x1_shape_value) ||
      !context->GetConstInputDims(kX2InputIndex, x2_shape_value)) {
    GELOGI("[Add] Unsupported: get const input dims failed, node %s[%s]",
           context->GetNodeName(), context->GetNodeType());
    return UNSUPPORTED;
  }

  std::vector<int64_t> out_shape_value;
  for (const auto &dim : out_dims) {
    int64_t value = 0;
    if (!dim.GetConstValue(value)) {
      GELOGI("[Add] Unsupported: output dim is not const, node %s[%s]",
             context->GetNodeName(), context->GetNodeType());
      return UNSUPPORTED;
    }
    out_shape_value.push_back(value);
  }

  // 5. Check total output elements < kMaxSupportOutputSize
  int64_t total_elements = 1;
  for (auto dim : out_shape_value) {
    total_elements *= dim;
  }
  if (total_elements > kMaxSupportOutputSize) {
    GELOGI("[Add] Unsupported: output elements %lld exceeds limit %lld, node %s[%s]",
           total_elements, kMaxSupportOutputSize, context->GetNodeName(), context->GetNodeType());
    return UNSUPPORTED;
  }

  // 6. Broadcast input values to output shape and add
  std::vector<Expression> x1_broadcasted;
  std::vector<Expression> x2_broadcasted;
  if (!BroadcastValues(*x1_values, x1_shape_value, out_shape_value, x1_broadcasted)) {
    GELOGI("[Add] Unsupported: broadcast x1 failed, node %s[%s]",
           context->GetNodeName(), context->GetNodeType());
    return UNSUPPORTED;
  }
  if (!BroadcastValues(*x2_values, x2_shape_value, out_shape_value, x2_broadcasted)) {
    GELOGI("[Add] Unsupported: broadcast x2 failed, node %s[%s]",
           context->GetNodeName(), context->GetNodeType());
    return UNSUPPORTED;
  }

  GE_ASSERT_EQ(x1_broadcasted.size(), x2_broadcasted.size());
  std::vector<Expression> output_values;
  output_values.reserve(x1_broadcasted.size());
  for (size_t i = 0U; i < x1_broadcasted.size(); ++i) {
    output_values.emplace_back(x1_broadcasted[i] + x2_broadcasted[i]);
  }

  // 7. Set output
  auto output_tensor = context->GetOutputSymbolTensor(kOutputIndex);
  GE_ASSERT_NOTNULL(output_tensor);
  output_tensor->SetSymbolicValue(MakeUnique<std::vector<Expression>>(output_values));
  output_tensor->MutableOriginSymbolShape().MutableDims() = out_dims;

  GELOGI("[Add] Kernel success, node %s[%s], %s", context->GetNodeName(), context->GetNodeType(),
         SymbolicInferUtil::DumpSymbolTensor(*output_tensor).c_str());
  return SUCCESS;
}

REGISTER_SYMBOLIC_KERNEL(Add, AddSymbolicKernelCompute);
REGISTER_SYMBOLIC_KERNEL(AddV2, AddSymbolicKernelCompute);
}  // namespace ge
