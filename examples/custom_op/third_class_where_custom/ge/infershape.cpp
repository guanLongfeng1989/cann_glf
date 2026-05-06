/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "where_like_custom.h"

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_shape_range_context.h"
#include "exe_graph/runtime/range.h"
#include "exe_graph/runtime/shape.h"
#include "register/op_impl_registry.h"

namespace ge {
namespace {
constexpr size_t kInputIndex = 0U;
constexpr size_t kOutputIndex = 0U;
constexpr int64_t kUnknownDim = -1;
constexpr int64_t kIndexRank = 1;

bool IsUnknownRank(const gert::Shape *shape) {
  return (shape == nullptr) || (shape->GetDimNum() == 0U);
}

int64_t GetIndexRank(const gert::Shape *shape) {
  if (IsUnknownRank(shape)) {
    return kUnknownDim;
  }
  return static_cast<int64_t>(shape->GetDimNum());
}

void SetWhereOutputShape(gert::Shape *shape, int64_t first_dim) {
  if (shape == nullptr) {
    return;
  }
  shape->SetDimNum(0U);
  shape->AppendDim(first_dim);
  shape->AppendDim(kIndexRank);
}
}  // namespace

graphStatus WhereLikeCustomShapeFn(gert::InferShapeContext *ctx) {
  const auto *const input_shape = ctx->GetInputShape(kInputIndex);
  auto *const output_shape = ctx->GetOutputShape(kOutputIndex);
  if (output_shape == nullptr) {
    return GRAPH_FAILED;
  }

  // The exact number of matched indices depends on runtime data, so dim[0] always stays unknown.
  SetWhereOutputShape(output_shape, kUnknownDim);
  output_shape->SetDim(1U, GetIndexRank(input_shape));
  return GRAPH_SUCCESS;
}

graphStatus WhereLikeCustomInferDataTypeFn(gert::InferDataTypeContext *ctx) {
  return ctx->SetOutputDataType(kOutputIndex, DT_INT64);
}

graphStatus WhereLikeCustomInferShapeRange(gert::InferShapeRangeContext *ctx) {
  auto *const input_shape_range = ctx->GetInputShapeRange(kInputIndex);
  auto *const output_shape_range = ctx->GetOutputShapeRange(kOutputIndex);
  if ((input_shape_range == nullptr) || (output_shape_range == nullptr)) {
    return GRAPH_FAILED;
  }

  auto *const min_shape = output_shape_range->GetMin();
  auto *const max_shape = output_shape_range->GetMax();
  if ((min_shape == nullptr) || (max_shape == nullptr)) {
    return GRAPH_FAILED;
  }

  const auto input_rank = GetIndexRank(input_shape_range->GetMax());
  SetWhereOutputShape(min_shape, 0);
  SetWhereOutputShape(max_shape, kUnknownDim);
  min_shape->SetDim(1U, input_rank);
  max_shape->SetDim(1U, input_rank);

  return GRAPH_SUCCESS;
}

IMPL_OP(WhereLikeCustom)
    .InferShape(WhereLikeCustomShapeFn)
    .InferDataType(WhereLikeCustomInferDataTypeFn)
    .InferShapeRange(WhereLikeCustomInferShapeRange)
    .OutputShapeDependOnCompute({0});
}  // namespace ge
