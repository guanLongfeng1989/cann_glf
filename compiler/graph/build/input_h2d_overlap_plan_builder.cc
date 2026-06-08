/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/input_h2d_overlap_plan_builder_internal.h"

#include <algorithm>
#include <cinttypes>
#include <deque>
#include <limits>
#include <map>
#include <unordered_set>
#include <utility>

#include "common/checker.h"
#include "common/ge_common/ge_types.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/framework_types_internal.h"
#include "graph/build/input_h2d_overlap_constants.h"
#include "graph/build/stream/stream_allocator.h"
#include "graph/anchor.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/op_type_utils.h"
#include "graph/utils/tensor_utils.h"
#include "proto/task.pb.h"

namespace ge {
namespace {
constexpr uint32_t kDataOutputIndex = 0U;
constexpr int64_t kInvalidTopoIndex = -1;
constexpr int64_t kInputH2DOverlapInvalidStreamId = -1;
constexpr size_t kSubMemInfoTypeIndex = 0U;
constexpr size_t kSubMemInfoBaseIndex = 1U;
constexpr size_t kSubMemInfoSizeIndex = 2U;
constexpr size_t kSubMemInfoRequiredSize = 3U;
constexpr const char *kInputH2DOverlapPlanAttrVersion = "version";
constexpr const char *kInputH2DOverlapPlanAttrCopyStreamId = "copy_stream_id";
constexpr const char *kInputH2DOverlapPlanAttrGroups = "groups";
constexpr const char *kInputH2DOverlapPlanAttrInputs = "inputs";
constexpr const char *kInputH2DOverlapPlanAttrWaitPoints = "wait_points";
constexpr const char *kInputH2DOverlapPlanAttrInputIndex = "input_index";
constexpr const char *kInputH2DOverlapPlanAttrAllocationId = "allocation_id";
constexpr const char *kInputH2DOverlapPlanAttrAllocationOffset = "allocation_offset";
constexpr const char *kInputH2DOverlapPlanAttrSize = "size";
constexpr const char *kInputH2DOverlapPlanAttrStreamId = "stream_id";
constexpr const char *kInputH2DOverlapPlanAttrEventId = "event_id";
constexpr const char *kInputH2DOverlapPlanAttrWaitTaskId = "wait_task_id";

using NodeToTopoIndex = std::map<NodePtr, int64_t>;

NodeToTopoIndex BuildTopoIndex(const ComputeGraphPtr &compute_graph) {
  NodeToTopoIndex topo_index;
  int64_t index = 0;
  for (const auto &node : compute_graph->GetDirectNode()) {
    if (node == nullptr) {
      continue;
    }
    topo_index.emplace(node, index);
    ++index;
  }
  return topo_index;
}

bool IsWaitPointBefore(const InputH2DOverlapWaitPointDraft &lhs, const InputH2DOverlapWaitPointDraft &rhs) {
  if (lhs.consumer_topo_index != rhs.consumer_topo_index) {
    if (lhs.consumer_topo_index == kInvalidTopoIndex) {
      return false;
    }
    if (rhs.consumer_topo_index == kInvalidTopoIndex) {
      return true;
    }
    return lhs.consumer_topo_index < rhs.consumer_topo_index;
  }
  return lhs.consumer_node_name < rhs.consumer_node_name;
}

bool IsConsumerNode(const NodePtr &node) {
  if (node == nullptr) {
    return false;
  }
  const auto op_desc = node->GetOpDesc();
  if (op_desc == nullptr) {
    return false;
  }
  bool no_task = false;
  if ((AttrUtils::GetBool(op_desc, ATTR_NAME_NOTASK, no_task) && no_task) ||
      (op_desc->GetOpKernelLibName() == kEngineNameGeLocal)) {
    return false;
  }
  const auto &type = op_desc->GetType();
  return (!OpTypeUtils::IsDataNode(type)) && (type != NETOUTPUT) &&
         (op_desc->GetStreamId() != kInputH2DOverlapInvalidStreamId);
}

InputH2DOverlapWaitPointDraft BuildWaitPoint(const uint32_t input_index, const NodePtr &node,
                                             const NodeToTopoIndex &topo_index) {
  InputH2DOverlapWaitPointDraft wait_point;
  wait_point.input_index = input_index;
  wait_point.consumer_node_name = node->GetName();
  wait_point.consumer_node = node;
  wait_point.logical_stream_id = node->GetOpDesc()->GetStreamId();
  const auto iter = topo_index.find(node);
  wait_point.consumer_topo_index = (iter == topo_index.end()) ? kInvalidTopoIndex : iter->second;
  return wait_point;
}

void EnqueuePeerNodes(const OutDataAnchor *const out_anchor, std::deque<NodePtr> &pending_nodes) {
  if (out_anchor == nullptr) {
    return;
  }
  for (const auto &peer_in_anchor : out_anchor->GetPeerInDataAnchorsPtr()) {
    if (peer_in_anchor == nullptr) {
      continue;
    }
    const auto peer_node = peer_in_anchor->GetOwnerNode();
    if (peer_node == nullptr) {
      continue;
    }
    pending_nodes.emplace_back(peer_node);
  }
}

void EnqueuePeerNodes(const OutDataAnchorPtr &out_anchor, std::deque<NodePtr> &pending_nodes) {
  EnqueuePeerNodes(out_anchor.get(), pending_nodes);
}

std::vector<InputH2DOverlapWaitPointDraft> FindFirstConsumerWaitPoints(const NodePtr &data_node,
                                                                       const uint32_t input_index,
                                                                       const NodeToTopoIndex &topo_index) {
  std::map<int64_t, InputH2DOverlapWaitPointDraft> stream_to_wait_point;
  std::deque<NodePtr> pending_nodes;
  std::unordered_set<NodePtr> visited_nodes;

  EnqueuePeerNodes(data_node->GetOutDataAnchor(kDataOutputIndex), pending_nodes);
  while (!pending_nodes.empty()) {
    const auto node = pending_nodes.front();
    pending_nodes.pop_front();
    if ((node == nullptr) || (!visited_nodes.insert(node).second)) {
      continue;
    }
    if (IsConsumerNode(node)) {
      const auto wait_point = BuildWaitPoint(input_index, node, topo_index);
      const auto iter = stream_to_wait_point.find(wait_point.logical_stream_id);
      if ((iter == stream_to_wait_point.end()) || IsWaitPointBefore(wait_point, iter->second)) {
        stream_to_wait_point[wait_point.logical_stream_id] = wait_point;
      }
      continue;
    }
    for (const auto &out_anchor : node->GetAllOutDataAnchorsPtr()) {
      EnqueuePeerNodes(out_anchor, pending_nodes);
    }
  }

  std::vector<InputH2DOverlapWaitPointDraft> wait_points;
  for (const auto &stream_and_wait_point : stream_to_wait_point) {
    wait_points.emplace_back(stream_and_wait_point.second);
  }
  std::sort(wait_points.begin(), wait_points.end(),
            [](const InputH2DOverlapWaitPointDraft &lhs, const InputH2DOverlapWaitPointDraft &rhs) {
              return IsWaitPointBefore(lhs, rhs);
            });
  return wait_points;
}

bool GetDataInputIndex(const OpDescPtr &op_desc, const uint32_t data_op_index, uint32_t &input_index) {
  int64_t input_index_attr = static_cast<int64_t>(data_op_index);
  (void)AttrUtils::GetInt(op_desc, ATTR_NAME_INDEX, input_index_attr);
  if (input_index_attr < 0) {
    GELOGW("[InputH2DOverlap] skip data node:%s because input index:%ld is invalid.",
           op_desc->GetNamePtr(), input_index_attr);
    return false;
  }
  input_index = static_cast<uint32_t>(input_index_attr);
  return true;
}

bool GetDataOutputInfo(const OpDescPtr &op_desc, int64_t &output_offset, int64_t &size) {
  const auto output_offsets = op_desc->GetOutputOffset();
  if (output_offsets.empty()) {
    GELOGD("[InputH2DOverlap] skip data node:%s because output offset is empty.", op_desc->GetNamePtr());
    return false;
  }
  const auto output_desc = op_desc->GetOutputDescPtr(kDataOutputIndex);
  if (output_desc == nullptr) {
    GELOGD("[InputH2DOverlap] skip data node:%s because output0 desc is null.", op_desc->GetNamePtr());
    return false;
  }
  size = 0;
  if ((TensorUtils::GetSize(*output_desc, size) != GRAPH_SUCCESS) || (size <= 0)) {
    size = 0;
    (void)TensorUtils::GetTensorSizeInBytes(*output_desc, size);
  }
  if (size <= 0) {
    GELOGD("[InputH2DOverlap] skip data node:%s because output0 size:%ld is invalid.",
           op_desc->GetNamePtr(), size);
    return false;
  }
  output_offset = output_offsets[kDataOutputIndex];
  return true;
}

bool IsValidCopyInfo(const InputH2DOverlapCopyInfoDraft &copy_info) {
  return (copy_info.allocation_id != std::numeric_limits<uint32_t>::max()) && (copy_info.size > 0U);
}

Status BuildCopyInfoMap(const std::vector<InputH2DOverlapCopyInfoDraft> &copy_infos,
                        std::map<uint32_t, InputH2DOverlapCopyInfoDraft> &copy_info_map) {
  copy_info_map.clear();
  for (const auto &copy_info : copy_infos) {
    if (!IsValidCopyInfo(copy_info)) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid copy info, input:%u, allocation:%u, size:%" PRIu64 ".",
             copy_info.input_index, copy_info.allocation_id, copy_info.size);
      return PARAM_INVALID;
    }
    if (!copy_info_map.emplace(copy_info.input_index, copy_info).second) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated copy-only input index:%u.",
             copy_info.input_index);
      return PARAM_INVALID;
    }
  }
  return SUCCESS;
}

bool IsCopyInfoMatched(const InputH2DOverlapInputDraft &input, const InputH2DOverlapCopyInfoDraft &copy_info) {
  if ((input.output_offset < 0) || (input.size <= 0) || (static_cast<uint64_t>(input.size) != copy_info.size)) {
    return false;
  }
  if (copy_info.output_offset >= 0) {
    return input.output_offset == copy_info.output_offset;
  }
  if (copy_info.allocation_offset > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return false;
  }
  return input.output_offset == static_cast<int64_t>(copy_info.allocation_offset);
}

bool IsSameWaitPointPlacement(const InputH2DOverlapWaitPointDraft &lhs,
                              const InputH2DOverlapWaitPointDraft &rhs) {
  return (lhs.consumer_node == rhs.consumer_node) && (lhs.consumer_node_name == rhs.consumer_node_name) &&
         (lhs.logical_stream_id == rhs.logical_stream_id) && (lhs.consumer_topo_index == rhs.consumer_topo_index);
}

bool IsSameWaitPointSet(const std::vector<InputH2DOverlapWaitPointDraft> &lhs,
                        const std::vector<InputH2DOverlapWaitPointDraft> &rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (size_t i = 0U; i < lhs.size(); ++i) {
    if (!IsSameWaitPointPlacement(lhs[i], rhs[i])) {
      return false;
    }
  }
  return true;
}

bool IsTopoIndexBefore(const int64_t lhs, const int64_t rhs) {
  if (lhs == rhs) {
    return false;
  }
  if (lhs == kInvalidTopoIndex) {
    return false;
  }
  if (rhs == kInvalidTopoIndex) {
    return true;
  }
  return lhs < rhs;
}

int64_t GetEarliestConsumerTopoIndex(const InputH2DOverlapCopyGroupDraft &group) {
  int64_t earliest_topo_index = kInvalidTopoIndex;
  for (const auto &wait_point : group.wait_points) {
    if (IsTopoIndexBefore(wait_point.consumer_topo_index, earliest_topo_index)) {
      earliest_topo_index = wait_point.consumer_topo_index;
    }
  }
  return earliest_topo_index;
}

uint32_t GetFirstInputIndex(const InputH2DOverlapCopyGroupDraft &group) {
  uint32_t first_input_index = std::numeric_limits<uint32_t>::max();
  for (const auto &input : group.inputs) {
    first_input_index = std::min(first_input_index, input.input_index);
  }
  return first_input_index;
}

bool IsCopyGroupBefore(const InputH2DOverlapCopyGroupDraft &lhs, const InputH2DOverlapCopyGroupDraft &rhs) {
  const auto lhs_earliest_topo_index = GetEarliestConsumerTopoIndex(lhs);
  const auto rhs_earliest_topo_index = GetEarliestConsumerTopoIndex(rhs);
  if (IsTopoIndexBefore(lhs_earliest_topo_index, rhs_earliest_topo_index)) {
    return true;
  }
  if (IsTopoIndexBefore(rhs_earliest_topo_index, lhs_earliest_topo_index)) {
    return false;
  }
  const auto lhs_first_input_index = GetFirstInputIndex(lhs);
  const auto rhs_first_input_index = GetFirstInputIndex(rhs);
  if (lhs_first_input_index != rhs_first_input_index) {
    return lhs_first_input_index < rhs_first_input_index;
  }
  if (lhs.inputs.empty() || rhs.inputs.empty()) {
    return lhs.inputs.size() < rhs.inputs.size();
  }
  return lhs.inputs.front().data_node_name < rhs.inputs.front().data_node_name;
}

bool IsInsideFeatureMap(const InputH2DOverlapInputDraft &input, const uint64_t feature_map_size) {
  if ((input.output_offset < 0) || (input.size <= 0)) {
    return false;
  }
  const auto offset = static_cast<uint64_t>(input.output_offset);
  const auto size = static_cast<uint64_t>(input.size);
  return (offset <= feature_map_size) && (size <= (feature_map_size - offset));
}
}  // namespace

Status BuildInputH2DOverlapPlanDraft(const ComputeGraphPtr &compute_graph, InputH2DOverlapPlanDraft &plan) {
  plan.inputs.clear();
  GE_CHECK_NOTNULL(compute_graph);

  const auto topo_index = BuildTopoIndex(compute_graph);
  uint32_t data_op_index = 0U;
  for (const auto &node : compute_graph->GetDirectNode()) {
    if (node == nullptr) {
      continue;
    }
    const auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      GELOGW("[InputH2DOverlap] skip node:%s because op desc is null.", node->GetNamePtr());
      continue;
    }
    if (!OpTypeUtils::IsDataNode(op_desc->GetType())) {
      continue;
    }

    uint32_t input_index = 0U;
    const bool has_valid_index = GetDataInputIndex(op_desc, data_op_index, input_index);
    ++data_op_index;
    if (!has_valid_index) {
      continue;
    }

    int64_t output_offset = 0;
    int64_t size = 0;
    if (!GetDataOutputInfo(op_desc, output_offset, size)) {
      continue;
    }

    InputH2DOverlapInputDraft input_draft;
    input_draft.input_index = input_index;
    input_draft.data_node_name = node->GetName();
    input_draft.output_offset = output_offset;
    input_draft.size = size;
    input_draft.wait_points = FindFirstConsumerWaitPoints(node, input_index, topo_index);
    if (input_draft.wait_points.empty()) {
      GELOGD("[InputH2DOverlap] skip data node:%s because no consumer wait point is found.", op_desc->GetNamePtr());
      continue;
    }
    plan.inputs.emplace_back(input_draft);
  }

  std::sort(plan.inputs.begin(), plan.inputs.end(),
            [](const InputH2DOverlapInputDraft &lhs, const InputH2DOverlapInputDraft &rhs) {
              if (lhs.input_index != rhs.input_index) {
                return lhs.input_index < rhs.input_index;
              }
              return lhs.data_node_name < rhs.data_node_name;
            });
  return SUCCESS;
}

Status BuildInputH2DOverlapCopyInfosFromFeatureMap(const InputH2DOverlapPlanDraft &plan,
                                                   const uint32_t feature_map_allocation_id,
                                                   const uint64_t feature_map_size,
                                                   std::vector<InputH2DOverlapCopyInfoDraft> &copy_infos) {
  copy_infos.clear();
  if (feature_map_allocation_id == std::numeric_limits<uint32_t>::max()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid feature map allocation id:%u.",
           feature_map_allocation_id);
    return PARAM_INVALID;
  }
  if (feature_map_size == 0U) {
    GELOGI("[InputH2DOverlap] feature map size is zero, skip copy-only info build.");
    return SUCCESS;
  }

  std::unordered_set<uint32_t> copy_only_input_indexes;
  for (const auto &input : plan.inputs) {
    if (!IsInsideFeatureMap(input, feature_map_size)) {
      GELOGD("[InputH2DOverlap] skip input:%u, data:%s because slice is out of feature map size:%" PRIu64 ".",
             input.input_index, input.data_node_name.c_str(), feature_map_size);
      continue;
    }
    if (!copy_only_input_indexes.emplace(input.input_index).second) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated copy-only candidate input index:%u.",
             input.input_index);
      return PARAM_INVALID;
    }

    InputH2DOverlapCopyInfoDraft copy_info;
    copy_info.input_index = input.input_index;
    copy_info.output_offset = input.output_offset;
    copy_info.allocation_id = feature_map_allocation_id;
    copy_info.allocation_offset = static_cast<uint64_t>(input.output_offset);
    copy_info.size = static_cast<uint64_t>(input.size);
    copy_infos.emplace_back(copy_info);
  }
  return SUCCESS;
}

Status BuildInputH2DOverlapCopyInfosFromSubMemOffsets(
    const InputH2DOverlapPlanDraft &plan, const uint32_t feature_map_allocation_base_id,
    const std::vector<std::vector<int64_t>> &sub_mem_offsets,
    std::vector<InputH2DOverlapCopyInfoDraft> &copy_infos) {
  copy_infos.clear();
  if (feature_map_allocation_base_id == std::numeric_limits<uint32_t>::max()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid feature map allocation base id:%u.",
           feature_map_allocation_base_id);
    return PARAM_INVALID;
  }
  if (sub_mem_offsets.size() <= 1U) {
    GELOGI("[InputH2DOverlap] sub memory info has no feature map segment, skip copy-only info build.");
    return SUCCESS;
  }

  std::unordered_set<uint32_t> copy_only_input_indexes;
  const size_t feature_map_segment_count = sub_mem_offsets.size() - 1U;
  for (const auto &input : plan.inputs) {
    if ((input.output_offset < 0) || (input.size <= 0)) {
      continue;
    }

    bool matched = false;
    for (size_t segment_index = 0U; segment_index < feature_map_segment_count; ++segment_index) {
      const auto &sub_mem_info = sub_mem_offsets[segment_index];
      if (sub_mem_info.size() < kSubMemInfoRequiredSize) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid sub memory info field count:%zu.",
               sub_mem_info.size());
        return PARAM_INVALID;
      }
      if (sub_mem_info[kSubMemInfoTypeIndex] != static_cast<int64_t>(RT_MEMORY_HBM)) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] unsupported sub memory type:%ld.",
               sub_mem_info[kSubMemInfoTypeIndex]);
        return PARAM_INVALID;
      }

      const int64_t segment_base = sub_mem_info[kSubMemInfoBaseIndex];
      const int64_t segment_size = sub_mem_info[kSubMemInfoSizeIndex];
      if ((segment_base < 0) || (segment_size <= 0)) {
        continue;
      }
      if ((input.output_offset < segment_base) || (input.output_offset > (segment_base + segment_size))) {
        continue;
      }

      const uint64_t allocation_offset = static_cast<uint64_t>(input.output_offset - segment_base);
      const uint64_t input_size = static_cast<uint64_t>(input.size);
      if ((allocation_offset > static_cast<uint64_t>(segment_size)) ||
          (input_size > (static_cast<uint64_t>(segment_size) - allocation_offset))) {
        continue;
      }
      if (!copy_only_input_indexes.emplace(input.input_index).second) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated copy-only candidate input index:%u.",
               input.input_index);
        return PARAM_INVALID;
      }
      const uint64_t segment_index_u64 = static_cast<uint64_t>(segment_index);
      const uint64_t max_allocation_delta =
          static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - feature_map_allocation_base_id;
      if (segment_index_u64 > max_allocation_delta) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] feature map allocation id overflows, base:%u, index:%zu.",
               feature_map_allocation_base_id, segment_index);
        return PARAM_INVALID;
      }

      InputH2DOverlapCopyInfoDraft copy_info;
      copy_info.input_index = input.input_index;
      copy_info.output_offset = input.output_offset;
      copy_info.allocation_id = feature_map_allocation_base_id + static_cast<uint32_t>(segment_index_u64);
      copy_info.allocation_offset = allocation_offset;
      copy_info.size = input_size;
      copy_infos.emplace_back(copy_info);
      matched = true;
      break;
    }
    if (!matched) {
      GELOGD("[InputH2DOverlap] skip input:%u, data:%s because slice is out of sub feature map segments.",
             input.input_index, input.data_node_name.c_str());
    }
  }
  return SUCCESS;
}

Status BuildInputH2DOverlapAdmittedPlanDraft(const InputH2DOverlapPlanDraft &plan,
                                             const std::vector<InputH2DOverlapCopyInfoDraft> &copy_infos,
                                             InputH2DOverlapAdmittedPlanDraft &admitted_plan) {
  admitted_plan.inputs.clear();
  std::map<uint32_t, InputH2DOverlapCopyInfoDraft> copy_info_map;
  GE_CHK_STATUS_RET(BuildCopyInfoMap(copy_infos, copy_info_map), "[Build][InputH2DOverlapCopyInfoMap] failed.");

  std::unordered_set<uint32_t> admitted_input_indexes;
  for (const auto &input : plan.inputs) {
    if (!admitted_input_indexes.emplace(input.input_index).second) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated admitted input index:%u.", input.input_index);
      return PARAM_INVALID;
    }

    InputH2DOverlapAdmittedInputDraft admitted_input;
    admitted_input.input_index = input.input_index;
    admitted_input.data_node_name = input.data_node_name;
    admitted_input.size = static_cast<uint64_t>(input.size);
    admitted_input.wait_points = input.wait_points;

    const auto iter = copy_info_map.find(input.input_index);
    if (iter == copy_info_map.cend()) {
      GELOGD("[InputH2DOverlap] admit input:%u, data:%s as runtime-resolved refreshable input.",
             input.input_index, input.data_node_name.c_str());
      admitted_input.allocation_id = UINT32_MAX;
      admitted_input.allocation_offset = 0U;
      admitted_plan.inputs.emplace_back(admitted_input);
      continue;
    }
    if (!IsCopyInfoMatched(input, iter->second)) {
      GELOGW("[InputH2DOverlap] skip input:%u, data:%s because draft slice does not match copy-only info.",
             input.input_index, input.data_node_name.c_str());
      admitted_input_indexes.erase(input.input_index);
      continue;
    }

    admitted_input.allocation_id = iter->second.allocation_id;
    admitted_input.allocation_offset = iter->second.allocation_offset;
    admitted_input.size = iter->second.size;
    admitted_plan.inputs.emplace_back(admitted_input);
  }
  return SUCCESS;
}

Status BuildInputH2DOverlapCopyGroupPlanDraft(const InputH2DOverlapAdmittedPlanDraft &admitted_plan,
                                              InputH2DOverlapCopyGroupPlanDraft &group_plan) {
  group_plan.groups.clear();
  std::unordered_set<uint32_t> grouped_input_indexes;
  for (const auto &input : admitted_plan.inputs) {
    if (input.wait_points.empty()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] admitted input:%u has no wait point.", input.input_index);
      return PARAM_INVALID;
    }
    if (!grouped_input_indexes.emplace(input.input_index).second) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated grouped input index:%u.", input.input_index);
      return PARAM_INVALID;
    }

    InputH2DOverlapCopyItemDraft copy_item;
    copy_item.input_index = input.input_index;
    copy_item.data_node_name = input.data_node_name;
    copy_item.allocation_id = input.allocation_id;
    copy_item.allocation_offset = input.allocation_offset;
    copy_item.size = input.size;

    bool grouped = false;
    for (auto &group : group_plan.groups) {
      if (!IsSameWaitPointSet(group.wait_points, input.wait_points)) {
        continue;
      }
      group.inputs.emplace_back(copy_item);
      grouped = true;
      break;
    }
    if (!grouped) {
      InputH2DOverlapCopyGroupDraft group;
      group.inputs.emplace_back(copy_item);
      group.wait_points = input.wait_points;
      group_plan.groups.emplace_back(group);
    }
  }
  std::stable_sort(group_plan.groups.begin(), group_plan.groups.end(), IsCopyGroupBefore);
  return SUCCESS;
}

Status BuildInputH2DOverlapPreSerializePlanDraft(const InputH2DOverlapCopyGroupPlanDraft &group_plan,
                                                 InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan) {
  pre_serialize_plan = InputH2DOverlapPreSerializePlanDraft();
  pre_serialize_plan.copy_group_plan = group_plan;
  for (size_t group_index = 0U; group_index < group_plan.groups.size(); ++group_index) {
    const auto &group = group_plan.groups[group_index];
    if (group.inputs.empty()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy group:%zu has no input.", group_index);
      return PARAM_INVALID;
    }
    if (group.wait_points.empty()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy group:%zu has no wait point.", group_index);
      return PARAM_INVALID;
    }
    for (const auto &wait_point : group.wait_points) {
      GE_CHECK_NOTNULL(wait_point.consumer_node);
      InputH2DOverlapWaitRequestDraft wait_request;
      wait_request.copy_group_index = static_cast<uint32_t>(group_index);
      wait_request.input_index = wait_point.input_index;
      wait_request.consumer_node_name = wait_point.consumer_node_name;
      wait_request.consumer_node = wait_point.consumer_node;
      wait_request.logical_stream_id = wait_point.logical_stream_id;
      wait_request.consumer_topo_index = wait_point.consumer_topo_index;
      pre_serialize_plan.wait_requests.emplace_back(wait_request);
    }
  }
  return SUCCESS;
}

Status AppendInputH2DOverlapCopyStream(InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan,
                                       int64_t &stream_num) {
  if (pre_serialize_plan.empty()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] pre-serialize plan is empty.");
    return PARAM_INVALID;
  }
  if (pre_serialize_plan.copy_stream_id != UINT32_MAX) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy stream id is already assigned:%u.",
           pre_serialize_plan.copy_stream_id);
    return PARAM_INVALID;
  }
  if (stream_num <= 0) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid stream num:%" PRId64 ".", stream_num);
    return PARAM_INVALID;
  }
  if (stream_num >= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] stream num:%" PRId64 " exceeds uint32 range.", stream_num);
    return PARAM_INVALID;
  }

  pre_serialize_plan.copy_stream_id = static_cast<uint32_t>(stream_num);
  ++stream_num;
  GELOGI("[InputH2DOverlap] append copy stream:%u, stream num:%" PRId64 ".",
         pre_serialize_plan.copy_stream_id, stream_num);
  return SUCCESS;
}

Status RegisterInputH2DOverlapPreSerializeWaitRequests(
    const InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan, StreamAllocator &stream_allocator,
    InputH2DOverlapWaitRequestRegistryDraft &registry) {
  registry = InputH2DOverlapWaitRequestRegistryDraft();
  if ((!pre_serialize_plan.empty()) && pre_serialize_plan.wait_requests.empty()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] pre-serialize plan has no wait request.");
    return PARAM_INVALID;
  }
  registry.begin_index = stream_allocator.GetStandaloneWaitEvents().size();
  registry.count = pre_serialize_plan.wait_requests.size();
  for (const auto &wait_request : pre_serialize_plan.wait_requests) {
    GE_CHECK_NOTNULL(wait_request.consumer_node);
    GE_CHK_STATUS_RET(stream_allocator.AddExternalWaitRequest(wait_request.consumer_node),
                      "[Add][ExternalWaitRequest] failed, group:%u, input:%u, consumer:%s.",
                      wait_request.copy_group_index, wait_request.input_index,
                      wait_request.consumer_node_name.c_str());
  }
  const auto registered_count = stream_allocator.GetStandaloneWaitEvents().size() - registry.begin_index;
  if (registered_count != registry.count) {
    GELOGE(INTERNAL_ERROR, "[Check][InputH2DOverlap] registered wait request count:%zu does not match expected:%zu.",
           registered_count, registry.count);
    return INTERNAL_ERROR;
  }
  return SUCCESS;
}

Status ResolveInputH2DOverlapWaitRequests(const InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan,
                                          const InputH2DOverlapWaitRequestRegistryDraft &registry,
                                          const StreamAllocator &stream_allocator,
                                          InputH2DOverlapResolvedWaitPlanDraft &resolved_wait_plan) {
  resolved_wait_plan = InputH2DOverlapResolvedWaitPlanDraft();
  if (registry.count != pre_serialize_plan.wait_requests.size()) {
    GELOGE(PARAM_INVALID,
           "[Check][InputH2DOverlap] registry wait request count:%zu does not match pre-serialize count:%zu.",
           registry.count, pre_serialize_plan.wait_requests.size());
    return PARAM_INVALID;
  }
  const auto &wait_events = stream_allocator.GetStandaloneWaitEvents();
  if ((registry.begin_index > wait_events.size()) || (registry.count > (wait_events.size() - registry.begin_index))) {
    GELOGE(PARAM_INVALID,
           "[Check][InputH2DOverlap] registry range [%zu, %zu) exceeds registered wait event count:%zu.",
           registry.begin_index, registry.begin_index + registry.count, wait_events.size());
    return PARAM_INVALID;
  }

  for (size_t i = 0U; i < registry.count; ++i) {
    const auto &wait_request = pre_serialize_plan.wait_requests[i];
    const auto &wait_event = wait_events[registry.begin_index + i];
    GE_CHECK_NOTNULL(wait_request.consumer_node);
    GE_CHECK_NOTNULL(wait_event.consumer_node);
    if (wait_event.consumer_node != wait_request.consumer_node) {
      GELOGE(PARAM_INVALID,
             "[Check][InputH2DOverlap] registered wait event node:%s does not match request node:%s.",
             wait_event.consumer_node->GetNamePtr(), wait_request.consumer_node_name.c_str());
      return PARAM_INVALID;
    }
    if (wait_event.event_id == UINT32_MAX) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] wait event for node:%s is not assigned.",
             wait_request.consumer_node_name.c_str());
      return PARAM_INVALID;
    }

    InputH2DOverlapResolvedWaitRequestDraft resolved_wait_request;
    resolved_wait_request.copy_group_index = wait_request.copy_group_index;
    resolved_wait_request.input_index = wait_request.input_index;
    resolved_wait_request.consumer_node_name = wait_request.consumer_node_name;
    resolved_wait_request.consumer_node = wait_request.consumer_node;
    resolved_wait_request.logical_stream_id = wait_request.logical_stream_id;
    resolved_wait_request.consumer_topo_index = wait_request.consumer_topo_index;
    resolved_wait_request.event_id = wait_event.event_id;
    resolved_wait_plan.wait_requests.emplace_back(resolved_wait_request);
  }
  return SUCCESS;
}

Status BuildInputH2DOverlapFinalPlanDraft(const InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan,
                                          const InputH2DOverlapResolvedWaitPlanDraft &resolved_wait_plan,
                                          const uint32_t copy_stream_id,
                                          const domi::ModelTaskDef &model_task_def,
                                          InputH2DOverlapFinalPlanDraft &final_plan) {
  final_plan = InputH2DOverlapFinalPlanDraft();
  if (copy_stream_id == UINT32_MAX) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy stream id is not assigned.");
    return PARAM_INVALID;
  }
  if (copy_stream_id >= model_task_def.stream_num()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy stream id:%u exceeds stream num:%u.",
           copy_stream_id, model_task_def.stream_num());
    return PARAM_INVALID;
  }
  if (resolved_wait_plan.wait_requests.size() != pre_serialize_plan.wait_requests.size()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] resolved wait request count:%zu does not match "
           "pre-serialize count:%zu.", resolved_wait_plan.wait_requests.size(),
           pre_serialize_plan.wait_requests.size());
    return PARAM_INVALID;
  }

  final_plan.version = pre_serialize_plan.version;
  final_plan.copy_stream_id = copy_stream_id;
  final_plan.groups.resize(pre_serialize_plan.copy_group_plan.groups.size());
  for (size_t group_index = 0U; group_index < pre_serialize_plan.copy_group_plan.groups.size(); ++group_index) {
    final_plan.groups[group_index].inputs = pre_serialize_plan.copy_group_plan.groups[group_index].inputs;
  }

  for (const auto &resolved_wait_request : resolved_wait_plan.wait_requests) {
    if (resolved_wait_request.copy_group_index >= final_plan.groups.size()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] resolved wait copy group index:%u exceeds group count:%zu.",
             resolved_wait_request.copy_group_index, final_plan.groups.size());
      return PARAM_INVALID;
    }
    if (resolved_wait_request.event_id >= model_task_def.event_num()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] resolved wait event id:%u exceeds event num:%u.",
             resolved_wait_request.event_id, model_task_def.event_num());
      return PARAM_INVALID;
    }

    bool found_wait_task = false;
    InputH2DOverlapFinalWaitPointDraft final_wait_point;
    for (int32_t task_index = 0; task_index < model_task_def.task_size(); ++task_index) {
      const auto &task_def = model_task_def.task(task_index);
      if ((task_def.type() != static_cast<uint32_t>(ModelTaskType::MODEL_TASK_EVENT_WAIT)) ||
          (task_def.event_id() != resolved_wait_request.event_id)) {
        continue;
      }
      if (found_wait_task) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated wait task for event id:%u.",
               resolved_wait_request.event_id);
        return PARAM_INVALID;
      }
      if (task_def.stream_id() == copy_stream_id) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] wait task stream id:%u equals copy stream id.",
               task_def.stream_id());
        return PARAM_INVALID;
      }
      final_wait_point.stream_id = task_def.stream_id();
      final_wait_point.event_id = task_def.event_id();
      final_wait_point.wait_task_id = static_cast<uint32_t>(task_index);
      found_wait_task = true;
    }
    if (!found_wait_task) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] wait task for event id:%u is not found.",
             resolved_wait_request.event_id);
      return PARAM_INVALID;
    }

    final_plan.groups[resolved_wait_request.copy_group_index].wait_points.emplace_back(final_wait_point);
  }
  return SUCCESS;
}

Status SetInputH2DOverlapPlanIntAttr(NamedAttrs &attrs, const char *const name, const uint64_t value) {
  if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] attr:%s value:%" PRIu64 " exceeds int64 max.", name, value);
    return PARAM_INVALID;
  }
  if (!AttrUtils::SetInt(attrs, name, static_cast<int64_t>(value))) {
    GELOGE(INTERNAL_ERROR, "[Set][InputH2DOverlap] attr:%s failed.", name);
    return INTERNAL_ERROR;
  }
  return SUCCESS;
}

Status BuildInputH2DOverlapInputAttr(const InputH2DOverlapCopyItemDraft &input, NamedAttrs &input_attr) {
  input_attr.SetName("input");
  GE_CHK_STATUS_RET(SetInputH2DOverlapPlanIntAttr(input_attr, kInputH2DOverlapPlanAttrInputIndex,
                                                  input.input_index),
                    "[Set][InputH2DOverlapInputIndex] failed.");
  GE_CHK_STATUS_RET(SetInputH2DOverlapPlanIntAttr(input_attr, kInputH2DOverlapPlanAttrAllocationId,
                                                  input.allocation_id),
                    "[Set][InputH2DOverlapAllocationId] failed.");
  GE_CHK_STATUS_RET(SetInputH2DOverlapPlanIntAttr(input_attr, kInputH2DOverlapPlanAttrAllocationOffset,
                                                  input.allocation_offset),
                    "[Set][InputH2DOverlapAllocationOffset] failed.");
  GE_CHK_STATUS_RET(SetInputH2DOverlapPlanIntAttr(input_attr, kInputH2DOverlapPlanAttrSize, input.size),
                    "[Set][InputH2DOverlapInputSize] failed.");
  return SUCCESS;
}

Status BuildInputH2DOverlapWaitPointAttr(const InputH2DOverlapFinalWaitPointDraft &wait_point,
                                         NamedAttrs &wait_point_attr) {
  wait_point_attr.SetName("wait_point");
  GE_CHK_STATUS_RET(SetInputH2DOverlapPlanIntAttr(wait_point_attr, kInputH2DOverlapPlanAttrStreamId,
                                                  wait_point.stream_id),
                    "[Set][InputH2DOverlapWaitStreamId] failed.");
  GE_CHK_STATUS_RET(SetInputH2DOverlapPlanIntAttr(wait_point_attr, kInputH2DOverlapPlanAttrEventId,
                                                  wait_point.event_id),
                    "[Set][InputH2DOverlapWaitEventId] failed.");
  GE_CHK_STATUS_RET(SetInputH2DOverlapPlanIntAttr(wait_point_attr, kInputH2DOverlapPlanAttrWaitTaskId,
                                                  wait_point.wait_task_id),
                    "[Set][InputH2DOverlapWaitTaskId] failed.");
  return SUCCESS;
}

Status SerializeInputH2DOverlapFinalPlanDraft(const InputH2DOverlapFinalPlanDraft &final_plan,
                                              NamedAttrs &plan_attr) {
  plan_attr = NamedAttrs();
  if (final_plan.empty()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] final plan is empty.");
    return PARAM_INVALID;
  }
  if (final_plan.copy_stream_id == UINT32_MAX) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] final plan copy stream id is not assigned.");
    return PARAM_INVALID;
  }

  std::unordered_set<uint32_t> planned_input_indexes;
  std::unordered_set<uint32_t> planned_event_ids;
  for (size_t group_index = 0U; group_index < final_plan.groups.size(); ++group_index) {
    const auto &group = final_plan.groups[group_index];
    if (group.inputs.empty() || group.wait_points.empty()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] final copy group:%zu input or wait point is empty.",
             group_index);
      return PARAM_INVALID;
    }
    for (const auto &input : group.inputs) {
      if (input.size == 0U) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid final input, group:%zu, input:%u, "
               "allocation:%u, size:%" PRIu64 ".", group_index, input.input_index, input.allocation_id, input.size);
        return PARAM_INVALID;
      }
      if ((input.allocation_id == UINT32_MAX) && (input.allocation_offset != 0U)) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid runtime-resolved input, group:%zu, input:%u, "
               "offset:%" PRIu64 ", size:%" PRIu64 ".", group_index, input.input_index, input.allocation_offset,
               input.size);
        return PARAM_INVALID;
      }
      if (!planned_input_indexes.emplace(input.input_index).second) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated final input index:%u.", input.input_index);
        return PARAM_INVALID;
      }
    }
    for (const auto &wait_point : group.wait_points) {
      if ((wait_point.stream_id == UINT32_MAX) || (wait_point.event_id == UINT32_MAX) ||
          (wait_point.wait_task_id == UINT32_MAX)) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid final wait point, group:%zu, stream:%u, "
               "event:%u, task:%u.", group_index, wait_point.stream_id, wait_point.event_id,
               wait_point.wait_task_id);
        return PARAM_INVALID;
      }
      if (!planned_event_ids.emplace(wait_point.event_id).second) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated final wait event id:%u.", wait_point.event_id);
        return PARAM_INVALID;
      }
    }
  }

  plan_attr.SetName("input_h2d_overlap_plan");
  GE_CHK_STATUS_RET(SetInputH2DOverlapPlanIntAttr(plan_attr, kInputH2DOverlapPlanAttrVersion, final_plan.version),
                    "[Set][InputH2DOverlapPlanVersion] failed.");
  GE_CHK_STATUS_RET(SetInputH2DOverlapPlanIntAttr(plan_attr, kInputH2DOverlapPlanAttrCopyStreamId,
                                                  final_plan.copy_stream_id),
                    "[Set][InputH2DOverlapCopyStreamId] failed.");

  std::vector<NamedAttrs> group_attrs;
  group_attrs.reserve(final_plan.groups.size());
  for (const auto &group : final_plan.groups) {
    NamedAttrs group_attr;
    group_attr.SetName("copy_group");

    std::vector<NamedAttrs> input_attrs;
    input_attrs.reserve(group.inputs.size());
    for (const auto &input : group.inputs) {
      NamedAttrs input_attr;
      GE_CHK_STATUS_RET(BuildInputH2DOverlapInputAttr(input, input_attr),
                        "[Build][InputH2DOverlapInputAttr] failed.");
      input_attrs.emplace_back(std::move(input_attr));
    }
    if (!AttrUtils::SetListNamedAttrs(group_attr, kInputH2DOverlapPlanAttrInputs, input_attrs)) {
      GELOGE(INTERNAL_ERROR, "[Set][InputH2DOverlap] group inputs attr failed.");
      return INTERNAL_ERROR;
    }

    std::vector<NamedAttrs> wait_point_attrs;
    wait_point_attrs.reserve(group.wait_points.size());
    for (const auto &wait_point : group.wait_points) {
      NamedAttrs wait_point_attr;
      GE_CHK_STATUS_RET(BuildInputH2DOverlapWaitPointAttr(wait_point, wait_point_attr),
                        "[Build][InputH2DOverlapWaitPointAttr] failed.");
      wait_point_attrs.emplace_back(std::move(wait_point_attr));
    }
    if (!AttrUtils::SetListNamedAttrs(group_attr, kInputH2DOverlapPlanAttrWaitPoints, wait_point_attrs)) {
      GELOGE(INTERNAL_ERROR, "[Set][InputH2DOverlap] group wait points attr failed.");
      return INTERNAL_ERROR;
    }
    group_attrs.emplace_back(std::move(group_attr));
  }
  if (!AttrUtils::SetListNamedAttrs(plan_attr, kInputH2DOverlapPlanAttrGroups, group_attrs)) {
    GELOGE(INTERNAL_ERROR, "[Set][InputH2DOverlap] plan groups attr failed.");
    return INTERNAL_ERROR;
  }
  return SUCCESS;
}

}  // namespace ge
