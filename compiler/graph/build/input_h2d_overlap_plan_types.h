/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_INPUT_H2D_OVERLAP_PLAN_TYPES_H_
#define GE_GRAPH_BUILD_INPUT_H2D_OVERLAP_PLAN_TYPES_H_

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

#include "graph/compute_graph.h"

namespace ge {
struct InputH2DOverlapWaitPointDraft {
  uint32_t input_index = 0U;
  std::string consumer_node_name;
  NodePtr consumer_node;
  int64_t logical_stream_id = -1;
  int64_t consumer_topo_index = -1;
};

struct InputH2DOverlapInputDraft {
  uint32_t input_index = 0U;
  std::string data_node_name;
  int64_t output_offset = 0;
  int64_t size = 0;
  std::vector<InputH2DOverlapWaitPointDraft> wait_points;
};

struct InputH2DOverlapPlanDraft {
  std::vector<InputH2DOverlapInputDraft> inputs;

  bool empty() const {
    return inputs.empty();
  }

  size_t WaitPointCount() const {
    size_t count = 0U;
    for (const auto &input : inputs) {
      count += input.wait_points.size();
    }
    return count;
  }
};

struct InputH2DOverlapCopyInfoDraft {
  uint32_t input_index = 0U;
  int64_t output_offset = -1;
  uint32_t allocation_id = 0U;
  uint64_t allocation_offset = 0U;
  uint64_t size = 0U;
};

struct InputH2DOverlapAdmittedInputDraft {
  uint32_t input_index = 0U;
  std::string data_node_name;
  uint32_t allocation_id = 0U;
  uint64_t allocation_offset = 0U;
  uint64_t size = 0U;
  std::vector<InputH2DOverlapWaitPointDraft> wait_points;
};

struct InputH2DOverlapAdmittedPlanDraft {
  std::vector<InputH2DOverlapAdmittedInputDraft> inputs;

  bool empty() const {
    return inputs.empty();
  }

  size_t WaitPointCount() const {
    size_t count = 0U;
    for (const auto &input : inputs) {
      count += input.wait_points.size();
    }
    return count;
  }
};

struct InputH2DOverlapCopyItemDraft {
  uint32_t input_index = 0U;
  std::string data_node_name;
  uint32_t allocation_id = 0U;
  uint64_t allocation_offset = 0U;
  uint64_t size = 0U;
};

struct InputH2DOverlapCopyGroupDraft {
  std::vector<InputH2DOverlapCopyItemDraft> inputs;
  std::vector<InputH2DOverlapWaitPointDraft> wait_points;
};

struct InputH2DOverlapCopyGroupPlanDraft {
  std::vector<InputH2DOverlapCopyGroupDraft> groups;

  bool empty() const {
    return groups.empty();
  }

  size_t InputCount() const {
    size_t count = 0U;
    for (const auto &group : groups) {
      count += group.inputs.size();
    }
    return count;
  }

  size_t WaitPointCount() const {
    size_t count = 0U;
    for (const auto &group : groups) {
      count += group.wait_points.size();
    }
    return count;
  }
};

struct InputH2DOverlapWaitRequestDraft {
  uint32_t copy_group_index = 0U;
  uint32_t input_index = 0U;
  std::string consumer_node_name;
  NodePtr consumer_node;
  int64_t logical_stream_id = -1;
  int64_t consumer_topo_index = -1;
};

struct InputH2DOverlapPreSerializePlanDraft {
  uint32_t version = 1U;
  uint32_t copy_stream_id = UINT32_MAX;
  InputH2DOverlapCopyGroupPlanDraft copy_group_plan;
  std::vector<InputH2DOverlapWaitRequestDraft> wait_requests;

  bool empty() const {
    return copy_group_plan.empty();
  }

  size_t InputCount() const {
    return copy_group_plan.InputCount();
  }

  size_t WaitRequestCount() const {
    return wait_requests.size();
  }
};

struct InputH2DOverlapWaitRequestRegistryDraft {
  size_t begin_index = 0U;
  size_t count = 0U;
};

struct InputH2DOverlapResolvedWaitRequestDraft {
  uint32_t copy_group_index = 0U;
  uint32_t input_index = 0U;
  std::string consumer_node_name;
  NodePtr consumer_node;
  int64_t logical_stream_id = -1;
  int64_t consumer_topo_index = -1;
  uint32_t event_id = UINT32_MAX;
};

struct InputH2DOverlapResolvedWaitPlanDraft {
  std::vector<InputH2DOverlapResolvedWaitRequestDraft> wait_requests;

  bool empty() const {
    return wait_requests.empty();
  }
};

struct InputH2DOverlapFinalWaitPointDraft {
  uint32_t stream_id = UINT32_MAX;
  uint32_t event_id = UINT32_MAX;
  uint32_t wait_task_id = UINT32_MAX;
};

struct InputH2DOverlapFinalCopyGroupDraft {
  std::vector<InputH2DOverlapCopyItemDraft> inputs;
  std::vector<InputH2DOverlapFinalWaitPointDraft> wait_points;
};

struct InputH2DOverlapFinalPlanDraft {
  uint32_t version = 1U;
  uint32_t copy_stream_id = UINT32_MAX;
  std::vector<InputH2DOverlapFinalCopyGroupDraft> groups;

  bool empty() const {
    return groups.empty();
  }
};
}  // namespace ge

#endif  // GE_GRAPH_BUILD_INPUT_H2D_OVERLAP_PLAN_TYPES_H_
