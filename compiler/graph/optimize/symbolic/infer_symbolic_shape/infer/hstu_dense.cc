/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include "graph/compute_graph.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"
#include "common/checker.h"
#include "common/types.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"

namespace ge {
namespace {
constexpr size_t kJaggedDimNum = 3U;
constexpr size_t kNormalDimNum = 4U;

graphStatus InferShape4HstuDenseForward(gert::InferSymbolShapeContext *context) {
  const auto q_shape = context->GetInputSymbolShape(0);
  GE_UNSUPPORTED_IF_NULL(q_shape);
  const auto q_dims = q_shape->GetDims();
  GE_ASSERT_TRUE(q_dims.size() == kJaggedDimNum || q_dims.size() == kNormalDimNum,
                 "Invalid q dim number %zu for op %s.", q_dims.size(), context->GetNodeName());

  const auto v_shape = context->GetInputSymbolShape(2);
  GE_UNSUPPORTED_IF_NULL(v_shape);
  const auto v_dims = v_shape->GetDims();
  GE_ASSERT_EQ(q_dims.size(), v_dims.size());

  auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);
  out_shape->Clear();
  for (size_t i = 0U; i < q_dims.size() - 1; ++i) {
    out_shape->AppendDim(q_dims[i]);
  }
  out_shape->AppendDim(v_dims[v_dims.size() - 1]);
  return ge::GRAPH_SUCCESS;
}

graphStatus InferShape4HstuDenseBackward(gert::InferSymbolShapeContext *context) {
  const auto q_shape = context->GetInputSymbolShape(1);
  GE_UNSUPPORTED_IF_NULL(q_shape);
  const auto q_dims = q_shape->GetDims();
  GE_ASSERT_TRUE(q_dims.size() == kJaggedDimNum || q_dims.size() == kNormalDimNum,
                 "Invalid q dim number %zu for op %s.", q_dims.size(), context->GetNodeName());

  auto q_grad_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(q_grad_shape);
  q_grad_shape->Clear();
  auto k_grad_shape = context->GetOutputSymbolShape(1);
  GE_ASSERT_NOTNULL(k_grad_shape);
  k_grad_shape->Clear();
  auto v_grad_shape = context->GetOutputSymbolShape(2);
  GE_ASSERT_NOTNULL(v_grad_shape);
  v_grad_shape->Clear();
  q_grad_shape->MutableDims() = k_grad_shape->MutableDims() = v_grad_shape->MutableDims() = q_dims;

  const auto attn_bias_shape = context->GetOptionalInputSymbolShape(5);
  if (attn_bias_shape != nullptr) {
    auto attn_bias_grad_shape = context->GetOutputSymbolShape(3);
    GE_ASSERT_NOTNULL(attn_bias_grad_shape);
    attn_bias_grad_shape->MutableDims() = attn_bias_shape->GetDims();
  } else {
    GELOGI("Op %s has no attn bias input, the bias grad shape will not be set.", context->GetNodeName());
  }

  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE_INNER(HstuDenseForward).InferSymbolShape(InferShape4HstuDenseForward);
IMPL_OP_INFER_SYMBOL_SHAPE_INNER(HstuDenseBackward).InferSymbolShape(InferShape4HstuDenseBackward);
}  // namespace
}  // namespace ge
