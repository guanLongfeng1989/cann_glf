/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_UT_GRAPH_BUILD_INPUT_H2D_OVERLAP_TEST_UTILS_H_
#define GE_UT_GRAPH_BUILD_INPUT_H2D_OVERLAP_TEST_UTILS_H_

#include <cstddef>
#include <cstdint>

#include "graph/build/input_h2d_overlap_plan_builder_internal.h"
#include "graph/buffer.h"
#include "graph/model.h"
#include "graph/utils/attr_utils.h"

namespace ge {
namespace input_h2d_overlap_test {
constexpr char kPlanAttrName[] = "_ge_input_h2d_overlap_plan";
constexpr uint32_t kPlanMagic = 0x44324849U;

inline bool ReadUint32(const Buffer &buffer, size_t &offset, uint32_t &value) {
  if ((buffer.GetData() == nullptr) || (offset > buffer.GetSize()) ||
      ((buffer.GetSize() - offset) < sizeof(uint32_t))) {
    return false;
  }
  value = 0U;
  for (size_t i = 0U; i < sizeof(uint32_t); ++i) {
    value |= static_cast<uint32_t>(buffer.GetData()[offset + i]) << (i * 8U);
  }
  offset += sizeof(uint32_t);
  return true;
}

inline bool ReadUint64(const Buffer &buffer, size_t &offset, uint64_t &value) {
  if ((buffer.GetData() == nullptr) || (offset > buffer.GetSize()) ||
      ((buffer.GetSize() - offset) < sizeof(uint64_t))) {
    return false;
  }
  value = 0U;
  for (size_t i = 0U; i < sizeof(uint64_t); ++i) {
    value |= static_cast<uint64_t>(buffer.GetData()[offset + i]) << (i * 8U);
  }
  offset += sizeof(uint64_t);
  return true;
}

inline bool DecodePlan(const Buffer &buffer, InputH2DOverlapFinalPlanDraft &plan) {
  plan = InputH2DOverlapFinalPlanDraft();
  size_t offset = 0U;
  uint32_t magic = 0U;
  uint32_t group_count = 0U;
  if (!ReadUint32(buffer, offset, magic) || (magic != kPlanMagic) ||
      !ReadUint32(buffer, offset, plan.version) ||
      !ReadUint32(buffer, offset, plan.copy_stream_id) ||
      !ReadUint32(buffer, offset, group_count)) {
    return false;
  }
  plan.groups.resize(group_count);
  for (auto &group : plan.groups) {
    uint32_t input_count = 0U;
    uint32_t wait_point_count = 0U;
    if (!ReadUint32(buffer, offset, input_count) || !ReadUint32(buffer, offset, wait_point_count)) {
      return false;
    }
    group.inputs.resize(input_count);
    for (auto &input : group.inputs) {
      if (!ReadUint32(buffer, offset, input.input_index) ||
          !ReadUint32(buffer, offset, input.allocation_id) ||
          !ReadUint64(buffer, offset, input.allocation_offset) ||
          !ReadUint64(buffer, offset, input.size)) {
        return false;
      }
    }
    group.wait_points.resize(wait_point_count);
    for (auto &wait_point : group.wait_points) {
      if (!ReadUint32(buffer, offset, wait_point.stream_id) ||
          !ReadUint32(buffer, offset, wait_point.event_id) ||
          !ReadUint32(buffer, offset, wait_point.wait_task_id)) {
        return false;
      }
    }
  }
  return offset == buffer.GetSize();
}

inline bool GetPlanAttr(const Model &model, InputH2DOverlapFinalPlanDraft &plan) {
  Buffer buffer;
  return AttrUtils::GetZeroCopyBytes(model, kPlanAttrName, buffer) && DecodePlan(buffer, plan);
}
}  // namespace input_h2d_overlap_test
}  // namespace ge

#endif  // GE_UT_GRAPH_BUILD_INPUT_H2D_OVERLAP_TEST_UTILS_H_
