/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_LOAD_NEW_MODEL_MANAGER_DAVINCI_MODEL_INPUT_H2D_OVERLAP_STATE_H_
#define GE_GRAPH_LOAD_NEW_MODEL_MANAGER_DAVINCI_MODEL_INPUT_H2D_OVERLAP_STATE_H_

#include <cstdint>
#include <set>
#include <vector>

namespace ge {
enum class InputH2DOverlapDestinationKind {
  kCopyOnly,
  kRefreshable
};

struct InputH2DOverlapCopyItem {
  uint32_t input_index = 0U;
  uint32_t allocation_id = 0U;
  uint64_t allocation_offset = 0U;
  uint64_t size = 0U;
  InputH2DOverlapDestinationKind destination_kind = InputH2DOverlapDestinationKind::kCopyOnly;
};

struct InputH2DOverlapWaitPoint {
  uint32_t stream_id = 0U;
  uint32_t event_id = 0U;
  uint32_t wait_task_id = 0U;
};

struct InputH2DOverlapCopyGroup {
  std::vector<InputH2DOverlapCopyItem> inputs;
  std::vector<InputH2DOverlapWaitPoint> wait_points;
};

struct InputH2DOverlapRuntimePlan {
  bool enabled = false;
  uint32_t copy_stream_id = 0U;
  std::vector<InputH2DOverlapCopyGroup> groups;
  std::set<uint32_t> input_indexes;
  std::set<uint32_t> event_ids;
};

struct InputH2DOverlapRuntimeState {
  InputH2DOverlapRuntimePlan plan;
  bool execute_failed = false;
};
}  // namespace ge

#endif  // GE_GRAPH_LOAD_NEW_MODEL_MANAGER_DAVINCI_MODEL_INPUT_H2D_OVERLAP_STATE_H_
