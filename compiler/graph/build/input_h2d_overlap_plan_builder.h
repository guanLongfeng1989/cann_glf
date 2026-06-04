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
#include <vector>

#include "ge/ge_api_types.h"
#include "graph/compute_graph.h"

namespace domi {
class ModelTaskDef;
}

namespace ge {
class Buffer;
class StreamAllocator;
struct InputH2DOverlapAdmittedPlanDraft;
struct InputH2DOverlapCopyGroupPlanDraft;
struct InputH2DOverlapCopyInfoDraft;
struct InputH2DOverlapFinalPlanDraft;
struct InputH2DOverlapPlanDraft;
struct InputH2DOverlapPreSerializePlanDraft;
struct InputH2DOverlapResolvedWaitPlanDraft;
struct InputH2DOverlapWaitRequestRegistryDraft;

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
}  // namespace ge

#endif  // GE_GRAPH_BUILD_INPUT_H2D_OVERLAP_PLAN_BUILDER_H_
