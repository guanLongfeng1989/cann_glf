/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_INPUT_H2D_OVERLAP_PLAN_BUILDER_H_
#define GE_GRAPH_BUILD_INPUT_H2D_OVERLAP_PLAN_BUILDER_H_

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

#include "ge/ge_api_types.h"
#include "graph/buffer.h"
#include "graph/compute_graph.h"

namespace domi {
class ModelTaskDef;
}

namespace ge {
class StreamAllocator;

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

Status BuildInputH2DOverlapPlanDraft(const ComputeGraphPtr &compute_graph, InputH2DOverlapPlanDraft &plan);
Status BuildInputH2DOverlapCopyInfosFromFeatureMap(const InputH2DOverlapPlanDraft &plan,
                                                   uint32_t feature_map_allocation_id,
                                                   uint64_t feature_map_size,
                                                   std::vector<InputH2DOverlapCopyInfoDraft> &copy_infos);
Status BuildInputH2DOverlapCopyInfosFromSubMemOffsets(
    const InputH2DOverlapPlanDraft &plan, uint32_t feature_map_allocation_base_id,
    const std::vector<std::vector<int64_t>> &sub_mem_offsets,
    std::vector<InputH2DOverlapCopyInfoDraft> &copy_infos);
Status BuildInputH2DOverlapAdmittedPlanDraft(const InputH2DOverlapPlanDraft &plan,
                                             const std::vector<InputH2DOverlapCopyInfoDraft> &copy_infos,
                                             InputH2DOverlapAdmittedPlanDraft &admitted_plan);
Status BuildInputH2DOverlapCopyGroupPlanDraft(const InputH2DOverlapAdmittedPlanDraft &admitted_plan,
                                              InputH2DOverlapCopyGroupPlanDraft &group_plan);
Status BuildInputH2DOverlapPreSerializePlanDraft(const InputH2DOverlapCopyGroupPlanDraft &group_plan,
                                                 InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan);
Status AppendInputH2DOverlapCopyStream(InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan,
                                       int64_t &stream_num);
Status RegisterInputH2DOverlapPreSerializeWaitRequests(
    const InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan, StreamAllocator &stream_allocator,
    InputH2DOverlapWaitRequestRegistryDraft &registry);
Status ResolveInputH2DOverlapWaitRequests(const InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan,
                                          const InputH2DOverlapWaitRequestRegistryDraft &registry,
                                          const StreamAllocator &stream_allocator,
                                          InputH2DOverlapResolvedWaitPlanDraft &resolved_wait_plan);
Status BuildInputH2DOverlapFinalPlanDraft(const InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan,
                                          const InputH2DOverlapResolvedWaitPlanDraft &resolved_wait_plan,
                                          uint32_t copy_stream_id, const domi::ModelTaskDef &model_task_def,
                                          InputH2DOverlapFinalPlanDraft &final_plan);
Status SerializeInputH2DOverlapFinalPlanDraft(const InputH2DOverlapFinalPlanDraft &final_plan,
                                              Buffer &plan_bytes);
Status RegisterInputH2DOverlapCopyGroupWaitRequests(const InputH2DOverlapCopyGroupPlanDraft &group_plan,
                                                    StreamAllocator &stream_allocator);
Status RegisterInputH2DOverlapWaitRequests(const InputH2DOverlapPlanDraft &plan, StreamAllocator &stream_allocator);
}  // namespace ge

#endif  // GE_GRAPH_BUILD_INPUT_H2D_OVERLAP_PLAN_BUILDER_H_
