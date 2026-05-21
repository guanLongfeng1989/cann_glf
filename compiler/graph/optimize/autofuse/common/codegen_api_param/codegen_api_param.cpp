/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen_api_param.h"

#include <utility>

using namespace codegen;

const char *const kCodegenApiParam = "CodegenApiParam";

namespace {
ge::Expression AlignUp(const ge::Expression &value, uint32_t alignment) {
  return ge::sym::Ceiling(value / ge::Symbol(alignment)) * ge::Symbol(alignment);
}

std::vector<bool> BuildStrideZeroFlags(const std::vector<ge::Expression> &strides) {
  std::vector<bool> zero_flags;
  zero_flags.reserve(strides.size());
  for (const auto &stride : strides) {
    zero_flags.emplace_back(stride == ge::sym::kSymbolZero);
  }
  return zero_flags;
}

ge::Expression ProductAxes(const std::vector<ge::Expression> &values, const std::vector<size_t> &indices) {
  ge::Expression product = ge::Symbol(1U);
  for (const auto index : indices) {
    product = product * values[index];
  }
  return product;
}
}  // namespace

ReduceMergedAxisPlan codegen::BuildReduceMergedAxisPlan(const std::vector<bool> &src_stride_zero,
                                                        const std::vector<bool> &dst_stride_zero) {
  ReduceMergedAxisPlan plan;
  if (src_stride_zero.empty() || src_stride_zero.size() != dst_stride_zero.size()) {
    return plan;
  }
  size_t num_axes = src_stride_zero.size();
  for (; num_axes > 0U; --num_axes) {
    if (!src_stride_zero[num_axes - 1U] || !dst_stride_zero[num_axes - 1U]) {
      break;
    }
  }
  if (num_axes == 0U) {
    return plan;
  }
  plan.valid = true;
  plan.is_all_axis_reduce = true;
  bool is_first = true;
  size_t last_not_one_axis_index = num_axes;
  size_t last_non_zero_stride_index = num_axes;
  for (size_t i = 0U; i < num_axes; ++i) {
    plan.is_all_axis_reduce = plan.is_all_axis_reduce && dst_stride_zero[i];
    if (i == num_axes - 1U) {
      plan.align_last_axis = is_first;
      plan.use_last_non_zero_stride = !is_first;
      plan.aligned_axis_index = i;
      plan.last_non_zero_stride_index = last_non_zero_stride_index;
      break;
    }
    if (src_stride_zero[i] && dst_stride_zero[i]) {
      continue;
    }
    if (is_first && last_not_one_axis_index != num_axes) {
      is_first = !((dst_stride_zero[i] && !dst_stride_zero[last_not_one_axis_index]) ||
                   (!dst_stride_zero[i] && dst_stride_zero[last_not_one_axis_index]));
    }
    if (is_first) {
      plan.first_axis_indices.emplace_back(i);
      last_not_one_axis_index = i;
    } else {
      if (!src_stride_zero[i]) {
        last_non_zero_stride_index = i;
      }
      plan.last_axis_indices.emplace_back(i);
    }
  }
  return plan;
}

ReduceMergedShape codegen::BuildReduceMergedShape(const std::vector<ge::Expression> &src_repeats,
                                                  const std::vector<ge::Expression> &src_strides,
                                                  const std::vector<ge::Expression> &dst_strides,
                                                  uint32_t dtype_size) {
  ReduceMergedShape shape;
  if (src_repeats.empty() || src_repeats.size() != src_strides.size() || src_strides.size() != dst_strides.size() ||
      dtype_size == 0U || dtype_size > 32U) {
    return shape;
  }
  const auto plan = BuildReduceMergedAxisPlan(BuildStrideZeroFlags(src_strides), BuildStrideZeroFlags(dst_strides));
  if (!plan.valid) {
    return shape;
  }
  shape.first = ProductAxes(src_repeats, plan.first_axis_indices);
  shape.last = ProductAxes(src_repeats, plan.last_axis_indices);
  const uint32_t align_ele = 32U / dtype_size;
  if (plan.align_last_axis) {
    auto &target = plan.is_all_axis_reduce ? shape.first : shape.last;
    target = target * AlignUp(src_repeats[plan.aligned_axis_index], align_ele);
  }
  if (plan.use_last_non_zero_stride) {
    if (plan.last_non_zero_stride_index >= src_strides.size()) {
      return ReduceMergedShape{};
    }
    shape.last = shape.last * src_strides[plan.last_non_zero_stride_index];
  }
  if (plan.is_all_axis_reduce) {
    std::swap(shape.first, shape.last);
  }
  shape.valid = true;
  return shape;
}

ge::Status CodegenApiParam::Register(ge::AscNodePtr node, CodegenApiParamPtr api_param) {
  GE_ASSERT_NOTNULL(node);
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kCodegenApiParam, api_param), "Graph:%s, Node:%s SetExtAttr failed",
                 node->GetOwnerComputeGraph()->GetName().c_str(), node->GetNamePtr());
  return ge::SUCCESS;
}

CodegenApiParamPtr CodegenApiParam::GetNodeApiParam(ge::AscNodePtr node) {
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  CodegenApiParamPtr api_param = nullptr;
  api_param = op_desc->TryGetExtAttr(kCodegenApiParam, api_param);
  GE_ASSERT_NOTNULL(api_param, "Graph:%s, Node:%s api_param is null", node->GetOwnerComputeGraph()->GetName().c_str(),
                    node->GetNamePtr());
  return api_param;
}
