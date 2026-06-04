/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/model_builder.h"

#include <algorithm>
#include <cinttypes>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>

#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>

#include "base/err_msg.h"
#include "common/checker.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "common/proto_util/proto_util.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/framework_types_internal.h"
#include "graph/build/input_h2d_overlap_build_state.h"
#include "graph/build/input_h2d_overlap_constants.h"
#include "graph/build/input_h2d_overlap_plan_builder.h"
#include "graph/build/input_h2d_overlap_plan_types.h"
#include "graph/build/stream/stream_allocator.h"
#include "graph/buffer.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "graph/utils/attr_utils.h"
#include "proto/task.pb.h"

namespace ge {
namespace {
enum class InputH2DOverlapOption {
  kDisabled,
  kAuto,
  kForce
};

const char *InputH2DOverlapOptionToString(const InputH2DOverlapOption option) {
  switch (option) {
    case InputH2DOverlapOption::kAuto:
      return "auto";
    case InputH2DOverlapOption::kForce:
      return "force";
    default:
      return "disabled";
  }
}

Status GetInputH2DOverlapOption(InputH2DOverlapOption &option) {
  option = InputH2DOverlapOption::kDisabled;
  std::string option_value;
  if (GetContext().GetOption(kInputH2DOverlapOptionName, option_value) != SUCCESS) {
    return SUCCESS;
  }
  if (option_value.empty() || (option_value == "0")) {
    return SUCCESS;
  }
  if ((option_value == "1") || (option_value == "auto")) {
    option = InputH2DOverlapOption::kAuto;
    return SUCCESS;
  }
  if (option_value == "force") {
    option = InputH2DOverlapOption::kForce;
    return SUCCESS;
  }
  GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] option %s=%s is invalid.",
         kInputH2DOverlapOptionName, option_value.c_str());
  return PARAM_INVALID;
}

uint64_t GetDefaultFeatureMapMemorySize(const std::map<uint64_t, size_t> &mem_type_to_mem_offset,
                                        const size_t zero_copy_mem_size) {
  const auto iter = mem_type_to_mem_offset.find(RT_MEMORY_HBM);
  if ((iter == mem_type_to_mem_offset.cend()) || (iter->second <= zero_copy_mem_size)) {
    return 0U;
  }
  return static_cast<uint64_t>(iter->second - zero_copy_mem_size);
}

uint32_t GetInputH2DOverlapFeatureMapAllocationBaseId(const ComputeGraphPtr &compute_graph,
                                                      const uint64_t feature_map_size) {
  if ((compute_graph == nullptr) || (feature_map_size == 0U)) {
    return kInputH2DOverlapDefaultFeatureMapAllocationId;
  }

  uint32_t output_slice_allocation_count = 0U;
  for (const auto &node : compute_graph->GetDirectNode()) {
    if ((node == nullptr) || (node->GetType() != NETOUTPUT)) {
      continue;
    }
    const auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      continue;
    }
    const auto input_offsets = op_desc->GetInputOffset();
    const auto input_count = node->GetAllInDataAnchorsSize();
    for (uint32_t input_index = 0U; input_index < input_count; ++input_index) {
      if (input_index >= input_offsets.size()) {
        continue;
      }
      const auto input_offset = input_offsets[input_index];
      if ((input_offset < 0) || (static_cast<uint64_t>(input_offset) >= feature_map_size)) {
        continue;
      }
      const auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(input_index));
      if ((in_anchor == nullptr) || (in_anchor->GetPeerOutAnchor() == nullptr)) {
        continue;
      }
      const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
      const auto peer_node = peer_out_anchor->GetOwnerNode();
      if ((peer_node == nullptr) || (peer_node->GetOpDesc() == nullptr)) {
        continue;
      }
      const auto output_desc =
          peer_node->GetOpDesc()->GetOutputDescPtr(static_cast<uint32_t>(peer_out_anchor->GetIdx()));
      bool is_zero_copy_block = false;
      if ((output_desc != nullptr) &&
          AttrUtils::GetBool(output_desc, ATTR_IS_ZERO_COPY_BLOCK, is_zero_copy_block) && is_zero_copy_block) {
        ++output_slice_allocation_count;
      }
    }
  }
  return kInputH2DOverlapDefaultFeatureMapAllocationId + output_slice_allocation_count;
}

uint64_t AccumulateInputH2DOverlapBytes(const uint64_t current_bytes, const uint64_t input_size) {
  const uint64_t max_bytes = std::numeric_limits<uint64_t>::max();
  if (input_size > (max_bytes - current_bytes)) {
    return max_bytes;
  }
  return current_bytes + input_size;
}

uint64_t GetInputH2DOverlapCopyGroupBytes(const InputH2DOverlapCopyGroupDraft &group) {
  uint64_t group_bytes = 0U;
  for (const auto &input : group.inputs) {
    group_bytes = AccumulateInputH2DOverlapBytes(group_bytes, input.size);
  }
  return group_bytes;
}

uint64_t GetInputH2DOverlapPlannedTotalBytes(const InputH2DOverlapCopyGroupPlanDraft &group_plan) {
  uint64_t planned_total_bytes = 0U;
  for (const auto &group : group_plan.groups) {
    planned_total_bytes = AccumulateInputH2DOverlapBytes(planned_total_bytes, GetInputH2DOverlapCopyGroupBytes(group));
  }
  return planned_total_bytes;
}

uint64_t GetInputH2DOverlapNonFirstGroupBytes(const InputH2DOverlapCopyGroupPlanDraft &group_plan) {
  uint64_t non_first_group_bytes = 0U;
  for (size_t group_index = 1U; group_index < group_plan.groups.size(); ++group_index) {
    non_first_group_bytes =
        AccumulateInputH2DOverlapBytes(non_first_group_bytes,
                                       GetInputH2DOverlapCopyGroupBytes(group_plan.groups[group_index]));
  }
  return non_first_group_bytes;
}

uint64_t GetInputH2DOverlapRatioLimitBytes(const uint64_t total_bytes, const uint64_t ratio_percent) {
  return ((total_bytes / 100U) * ratio_percent) + (((total_bytes % 100U) * ratio_percent) / 100U);
}

int64_t GetInputH2DOverlapFirstConsumerTopoIndex(const InputH2DOverlapCopyGroupPlanDraft &group_plan) {
  int64_t first_consumer_topo_index = -1;
  for (const auto &group : group_plan.groups) {
    for (const auto &wait_point : group.wait_points) {
      if ((first_consumer_topo_index < 0) || (wait_point.consumer_topo_index < first_consumer_topo_index)) {
        first_consumer_topo_index = wait_point.consumer_topo_index;
      }
    }
  }
  return first_consumer_topo_index;
}

int64_t GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(const InputH2DOverlapCopyGroupDraft &group) {
  int64_t first_consumer_topo_index = -1;
  for (const auto &wait_point : group.wait_points) {
    if ((first_consumer_topo_index < 0) || (wait_point.consumer_topo_index < first_consumer_topo_index)) {
      first_consumer_topo_index = wait_point.consumer_topo_index;
    }
  }
  return first_consumer_topo_index;
}

void AppendInputH2DOverlapItem(std::string &items, const std::string &item) {
  if (!items.empty()) {
    items += ",";
  }
  items += item;
}

std::string BuildInputH2DOverlapInputSummary(const InputH2DOverlapCopyGroupDraft &group) {
  std::string inputs;
  for (const auto &input : group.inputs) {
    AppendInputH2DOverlapItem(inputs, std::to_string(input.input_index) + "(" + input.data_node_name +
                                      ",bytes:" + std::to_string(input.size) + ")");
  }
  return inputs;
}

std::string BuildInputH2DOverlapWaitSummary(const InputH2DOverlapCopyGroupDraft &group) {
  std::string wait_points;
  for (const auto &wait_point : group.wait_points) {
    AppendInputH2DOverlapItem(wait_points, wait_point.consumer_node_name +
                                               "(stream:" + std::to_string(wait_point.logical_stream_id) +
                                               ",topo:" + std::to_string(wait_point.consumer_topo_index) + ")");
  }
  return wait_points;
}

void LogInputH2DOverlapPlanSummary(const InputH2DOverlapOption option,
                                   const InputH2DOverlapCopyGroupPlanDraft &group_plan,
                                   const std::string &graph_name) {
  const uint64_t planned_total_bytes = GetInputH2DOverlapPlannedTotalBytes(group_plan);
  const uint64_t non_first_group_bytes = GetInputH2DOverlapNonFirstGroupBytes(group_plan);
  const size_t copy_stream_enqueue_count = group_plan.InputCount() + group_plan.WaitPointCount();
  GELOGI("[InputH2DOverlap] plan admitted graph:%s, mode:%s, group_count:%zu, input_count:%zu, "
         "wait_point_count:%zu, planned_total_bytes:%" PRIu64 ", non_first_group_bytes:%" PRIu64
         ", copy_stream_enqueue_count:%zu.",
         graph_name.c_str(), InputH2DOverlapOptionToString(option), group_plan.groups.size(),
         group_plan.InputCount(), group_plan.WaitPointCount(), planned_total_bytes, non_first_group_bytes,
         copy_stream_enqueue_count);
  for (size_t group_index = 0U; group_index < group_plan.groups.size(); ++group_index) {
    const auto &group = group_plan.groups[group_index];
    const auto inputs = BuildInputH2DOverlapInputSummary(group);
    const auto wait_points = BuildInputH2DOverlapWaitSummary(group);
    GELOGI("[InputH2DOverlap] plan group[%zu], bytes:%" PRIu64 ", first_consumer_topo:%" PRId64
           ", inputs:%s, wait_points:%s.",
           group_index, GetInputH2DOverlapCopyGroupBytes(group),
           GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(group), inputs.c_str(), wait_points.c_str());
  }
}

bool IsInputH2DOverlapPlanAdmittedByPolicy(const InputH2DOverlapOption option,
                                           const InputH2DOverlapCopyGroupPlanDraft &group_plan,
                                           const std::string &graph_name) {
  const size_t copy_stream_enqueue_count = group_plan.InputCount() + group_plan.WaitPointCount();
  const size_t event_wait_count = group_plan.WaitPointCount();
  if (event_wait_count > kInputH2DOverlapMaxEventWaitCount) {
    GELOGI("[InputH2DOverlap] policy rejects graph:%s because event/wait count:%zu exceeds limit:%zu. "
           "Keep original input copy path.",
           graph_name.c_str(), event_wait_count, kInputH2DOverlapMaxEventWaitCount);
    return false;
  }
  if (copy_stream_enqueue_count > kInputH2DOverlapMaxCopyStreamEnqueueCount) {
    GELOGI("[InputH2DOverlap] policy rejects graph:%s because copy stream enqueue count:%zu exceeds limit:%zu. "
           "Keep original input copy path.",
           graph_name.c_str(), copy_stream_enqueue_count, kInputH2DOverlapMaxCopyStreamEnqueueCount);
    return false;
  }
  if (option == InputH2DOverlapOption::kForce) {
    return true;
  }
  if (group_plan.groups.size() < kInputH2DOverlapMinAutoCopyGroupCount) {
    GELOGI("[InputH2DOverlap] auto policy rejects graph:%s because copy group count:%zu is less than %zu. "
           "Keep original input copy path.",
           graph_name.c_str(), group_plan.groups.size(), kInputH2DOverlapMinAutoCopyGroupCount);
    return false;
  }
  const uint64_t planned_total_bytes = GetInputH2DOverlapPlannedTotalBytes(group_plan);
  if (planned_total_bytes < kInputH2DOverlapMinAutoPlannedBytes) {
    GELOGI("[InputH2DOverlap] auto policy rejects graph:%s because planned total bytes:%" PRIu64
           " is less than %" PRIu64 ". Keep original input copy path.",
           graph_name.c_str(), planned_total_bytes, kInputH2DOverlapMinAutoPlannedBytes);
    return false;
  }
  const uint64_t non_first_group_bytes = GetInputH2DOverlapNonFirstGroupBytes(group_plan);
  if (non_first_group_bytes < kInputH2DOverlapMinAutoNonFirstGroupBytes) {
    GELOGI("[InputH2DOverlap] auto policy rejects graph:%s because non-first group bytes:%" PRIu64
           " is less than %" PRIu64 ". Keep original input copy path.",
           graph_name.c_str(), non_first_group_bytes, kInputH2DOverlapMinAutoNonFirstGroupBytes);
    return false;
  }
  const uint64_t first_group_bytes = GetInputH2DOverlapCopyGroupBytes(group_plan.groups.front());
  const uint64_t max_first_group_bytes =
      GetInputH2DOverlapRatioLimitBytes(planned_total_bytes, kInputH2DOverlapMaxAutoFirstGroupBytesRatioPercent);
  if (first_group_bytes > max_first_group_bytes) {
    GELOGI("[InputH2DOverlap] auto policy rejects graph:%s because first group bytes:%" PRIu64
           " exceeds %" PRIu64 "%% of planned total bytes:%" PRIu64 ". Keep original input copy path.",
           graph_name.c_str(), first_group_bytes, kInputH2DOverlapMaxAutoFirstGroupBytesRatioPercent,
           planned_total_bytes);
    return false;
  }
  const int64_t first_consumer_topo_index = GetInputH2DOverlapFirstConsumerTopoIndex(group_plan);
  if (first_consumer_topo_index < kInputH2DOverlapMinAutoFirstConsumerTopoIndex) {
    GELOGI("[InputH2DOverlap] auto policy rejects graph:%s because first consumer topo index:%" PRId64
           " is less than %" PRId64 ". Keep original input copy path.",
           graph_name.c_str(), first_consumer_topo_index, kInputH2DOverlapMinAutoFirstConsumerTopoIndex);
    return false;
  }
  return true;
}

Status BuildInputH2DOverlapPreSerializePlanIfEnabled(
    const ComputeGraphPtr &compute_graph, const std::map<uint64_t, size_t> &mem_type_to_mem_offset,
    const size_t zero_copy_mem_size, const std::vector<std::vector<int64_t>> &sub_mem_offsets,
    InputH2DOverlapOption &selected_option, InputH2DOverlapPreSerializePlanDraft &pre_serialize_plan) {
  GE_CHECK_NOTNULL(compute_graph);
  pre_serialize_plan = InputH2DOverlapPreSerializePlanDraft();
  selected_option = InputH2DOverlapOption::kDisabled;
  GE_CHK_STATUS_RET(GetInputH2DOverlapOption(selected_option), "[Get][InputH2DOverlapOption] failed.");
  if (selected_option == InputH2DOverlapOption::kDisabled) {
    return SUCCESS;
  }
  InputH2DOverlapPlanDraft plan_draft;
  GE_CHK_STATUS_RET(BuildInputH2DOverlapPlanDraft(compute_graph, plan_draft),
                    "[Build][InputH2DOverlapPlanDraft] failed.");
  if (plan_draft.empty()) {
    GELOGI("[InputH2DOverlap] compiler feature gate is enabled in %s mode for graph:%s, "
           "but no eligible input candidate is found. Keep original input copy path.",
           InputH2DOverlapOptionToString(selected_option), compute_graph->GetName().c_str());
    return SUCCESS;
  }

  const auto feature_map_size = GetDefaultFeatureMapMemorySize(mem_type_to_mem_offset, zero_copy_mem_size);
  const auto feature_map_allocation_base_id =
      GetInputH2DOverlapFeatureMapAllocationBaseId(compute_graph, feature_map_size);
  std::vector<InputH2DOverlapCopyInfoDraft> copy_infos;
  if (sub_mem_offsets.empty()) {
    GE_CHK_STATUS_RET(BuildInputH2DOverlapCopyInfosFromFeatureMap(
        plan_draft, feature_map_allocation_base_id, feature_map_size, copy_infos),
        "[Build][InputH2DOverlapCopyInfos] failed.");
  } else {
    GE_CHK_STATUS_RET(BuildInputH2DOverlapCopyInfosFromSubMemOffsets(
        plan_draft, feature_map_allocation_base_id, sub_mem_offsets, copy_infos),
        "[Build][InputH2DOverlapCopyInfos] failed.");
  }
  InputH2DOverlapAdmittedPlanDraft admitted_plan;
  GE_CHK_STATUS_RET(BuildInputH2DOverlapAdmittedPlanDraft(plan_draft, copy_infos, admitted_plan),
                    "[Build][InputH2DOverlapAdmittedPlanDraft] failed.");
  if (admitted_plan.empty()) {
    GELOGI("[InputH2DOverlap] compiler feature gate is enabled in %s mode for graph:%s. "
           "Built draft candidates, input_count:%zu, wait_point_count:%zu, but no copy-only input is admitted. "
           "Keep original input copy path.",
           InputH2DOverlapOptionToString(selected_option), compute_graph->GetName().c_str(), plan_draft.inputs.size(),
           plan_draft.WaitPointCount());
    return SUCCESS;
  }
  InputH2DOverlapCopyGroupPlanDraft group_plan;
  GE_CHK_STATUS_RET(BuildInputH2DOverlapCopyGroupPlanDraft(admitted_plan, group_plan),
                    "[Build][InputH2DOverlapCopyGroupPlanDraft] failed.");
  if (!IsInputH2DOverlapPlanAdmittedByPolicy(selected_option, group_plan, compute_graph->GetName())) {
    return SUCCESS;
  }
  LogInputH2DOverlapPlanSummary(selected_option, group_plan, compute_graph->GetName());
  GE_CHK_STATUS_RET(BuildInputH2DOverlapPreSerializePlanDraft(group_plan, pre_serialize_plan),
                    "[Build][InputH2DOverlapPreSerializePlanDraft] failed.");
  GELOGI("[InputH2DOverlap] compiler feature gate is enabled in %s mode for graph:%s. "
         "Built pre-serialize plan draft, version:%u, copy_stream_id:%u, "
         "group_count:%zu, input_count:%zu, wait_request_count:%zu. "
         "Plan serialization and model wait insertion are not enabled in this slice.",
         InputH2DOverlapOptionToString(selected_option), compute_graph->GetName().c_str(), pre_serialize_plan.version,
         pre_serialize_plan.copy_stream_id, pre_serialize_plan.copy_group_plan.groups.size(),
         pre_serialize_plan.InputCount(), pre_serialize_plan.WaitRequestCount());
  return SUCCESS;
}

Status LoadModelTaskDefFromModel(const Model &model, domi::ModelTaskDef &model_task_def) {
  Buffer task_def_bytes;
  if (!AttrUtils::GetZeroCopyBytes(model, MODEL_ATTR_TASKS, task_def_bytes)) {
    REPORT_INNER_ERR_MSG("E19999", "Get attr:%s in model failed", MODEL_ATTR_TASKS.c_str());
    GELOGE(INTERNAL_ERROR, "[Get][Attr] %s in model failed.", MODEL_ATTR_TASKS.c_str());
    return INTERNAL_ERROR;
  }
  if (task_def_bytes.GetSize() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    REPORT_INNER_ERR_MSG("E19999", "ModelTaskDef attr:%s size:%zu exceeds protobuf array limit",
                         MODEL_ATTR_TASKS.c_str(), task_def_bytes.GetSize());
    GELOGE(INTERNAL_ERROR, "[Check][ModelTaskDef] attr:%s size:%zu exceeds protobuf array limit.",
           MODEL_ATTR_TASKS.c_str(), task_def_bytes.GetSize());
    return INTERNAL_ERROR;
  }
  if (!ReadProtoFromArray(task_def_bytes.GetData(), static_cast<int32_t>(task_def_bytes.GetSize()),
                          &model_task_def)) {
    REPORT_INNER_ERR_MSG("E19999", "Read ModelTaskDef from attr:%s failed", MODEL_ATTR_TASKS.c_str());
    GELOGE(INTERNAL_ERROR, "[Read][ModelTaskDef] from attr:%s failed.", MODEL_ATTR_TASKS.c_str());
    return INTERNAL_ERROR;
  }
  return SUCCESS;
}

Status SaveModelTaskDefToModel(const domi::ModelTaskDef &model_task_def, Model &model) {
  const size_t task_size = model_task_def.ByteSizeLong();
  if (task_size > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    REPORT_INNER_ERR_MSG("E19999", "ModelTaskDef attr:%s size:%zu exceeds protobuf array limit",
                         MODEL_ATTR_TASKS.c_str(), task_size);
    GELOGE(INTERNAL_ERROR, "[Check][ModelTaskDef] attr:%s size:%zu exceeds protobuf array limit.",
           MODEL_ATTR_TASKS.c_str(), task_size);
    return INTERNAL_ERROR;
  }
  Buffer serial_buff(task_size);
  google::protobuf::io::ArrayOutputStream array_stream(serial_buff.GetData(),
                                                       static_cast<int32_t>(serial_buff.GetSize()));
  google::protobuf::io::CodedOutputStream output_stream(&array_stream);
  output_stream.SetSerializationDeterministic(true);
  if (!model_task_def.SerializeToCodedStream(&output_stream)) {
    REPORT_INNER_ERR_MSG("E19999", "Serialize ModelTaskDef to attr:%s failed", MODEL_ATTR_TASKS.c_str());
    GELOGE(INTERNAL_ERROR, "[Serialize][ModelTaskDef] to attr:%s failed.", MODEL_ATTR_TASKS.c_str());
    return INTERNAL_ERROR;
  }
  if (!AttrUtils::SetZeroCopyBytes(model, MODEL_ATTR_TASKS, std::move(serial_buff))) {
    REPORT_INNER_ERR_MSG("E19999", "Set attr:%s in model failed", MODEL_ATTR_TASKS.c_str());
    GELOGE(INTERNAL_ERROR, "[Set][Attr] %s in model failed.", MODEL_ATTR_TASKS.c_str());
    return INTERNAL_ERROR;
  }
  return SUCCESS;
}

Status SetInputH2DOverlapModelTaskResourceCounts(const int64_t stream_num, const int64_t event_num,
                                                 domi::ModelTaskDef &model_task_def) {
  if ((stream_num < 0) || (event_num < 0) ||
      (stream_num > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) ||
      (event_num > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid stream/event num, stream:%" PRId64
           ", event:%" PRId64 ".", stream_num, event_num);
    return PARAM_INVALID;
  }
  model_task_def.set_stream_num(static_cast<uint32_t>(stream_num));
  model_task_def.set_event_num(static_cast<uint32_t>(event_num));
  return SUCCESS;
}

Status RollbackInputH2DOverlapAutoPlan(const InputH2DOverlapResolvedWaitPlanDraft &resolved_wait_plan,
                                       domi::ModelTaskDef &model_task_def, Model &model) {
  std::set<uint32_t> event_ids;
  for (const auto &wait_request : resolved_wait_plan.wait_requests) {
    event_ids.emplace(wait_request.event_id);
  }

  size_t removed_wait_task_count = 0U;
  auto *tasks = model_task_def.mutable_task();
  GE_CHECK_NOTNULL(tasks);
  for (int32_t task_index = tasks->size(); task_index > 0; --task_index) {
    const int32_t index = task_index - 1;
    const auto &task_def = tasks->Get(index);
    if ((task_def.type() == static_cast<uint32_t>(ModelTaskType::MODEL_TASK_EVENT_WAIT)) &&
        (event_ids.find(task_def.event_id()) != event_ids.end())) {
      tasks->DeleteSubrange(index, 1);
      ++removed_wait_task_count;
    }
  }

  (void)model.DelAttr(kInputH2DOverlapPlanAttrName);

  GE_CHK_STATUS_RET(SaveModelTaskDefToModel(model_task_def, model),
                    "[Save][InputH2DOverlapRollbackModelTaskDef] failed.");
  GELOGI("[InputH2DOverlap] auto policy rolls back feature plan, removed wait task count:%zu, "
         "resolved event count:%zu.",
         removed_wait_task_count, event_ids.size());
  return SUCCESS;
}
}  // namespace

Status ModelBuilder::BuildInputH2DOverlapPlan() {
  auto &state = *input_h2d_overlap_build_state_;
  state.wait_registry = InputH2DOverlapWaitRequestRegistryDraft();
  InputH2DOverlapOption selected_option = InputH2DOverlapOption::kDisabled;
  const auto ret = BuildInputH2DOverlapPreSerializePlanIfEnabled(compute_graph_, mem_type_to_mem_offset_,
                                                                 zero_copy_mem_size_, sub_mem_offsets_,
                                                                 selected_option,
                                                                 state.pre_serialize_plan);
  if (ret != SUCCESS) {
    state.force_finalize_required = false;
    return ret;
  }
  state.force_finalize_required =
      (!state.pre_serialize_plan.empty()) && (selected_option == InputH2DOverlapOption::kForce);
  return SUCCESS;
}

Status ModelBuilder::RegisterInputH2DOverlapPreSerializeWaitRequests() {
  auto &state = *input_h2d_overlap_build_state_;
  state.wait_registry = InputH2DOverlapWaitRequestRegistryDraft();
  if (state.pre_serialize_plan.empty()) {
    return SUCCESS;
  }
  return ge::RegisterInputH2DOverlapPreSerializeWaitRequests(state.pre_serialize_plan,
                                                             stream_allocator_,
                                                             state.wait_registry);
}

Status ModelBuilder::AppendInputH2DOverlapCopyStream() {
  auto &state = *input_h2d_overlap_build_state_;
  if (state.pre_serialize_plan.empty()) {
    return SUCCESS;
  }
  return ge::AppendInputH2DOverlapCopyStream(state.pre_serialize_plan, stream_num_);
}

void ModelBuilder::RollbackInputH2DOverlapAppendedCopyStream() {
  const auto &state = *input_h2d_overlap_build_state_;
  const uint32_t copy_stream_id = state.pre_serialize_plan.copy_stream_id;
  if (copy_stream_id == UINT32_MAX) {
    return;
  }
  if ((stream_num_ > 0) && (static_cast<int64_t>(copy_stream_id) == (stream_num_ - 1))) {
    --stream_num_;
    GELOGI("[InputH2DOverlap] auto policy rolls back appended copy stream:%u, stream num:%" PRId64 ".",
           copy_stream_id, stream_num_);
    return;
  }
  GELOGW("[InputH2DOverlap] skip copy stream rollback because copy stream:%u is not the last stream, "
         "stream num:%" PRId64 ".",
         copy_stream_id, stream_num_);
}

Status ModelBuilder::FinalizeInputH2DOverlapPlan(Model &model) {
  auto &state = *input_h2d_overlap_build_state_;
  if (state.pre_serialize_plan.empty()) {
    return SUCCESS;
  }

  InputH2DOverlapResolvedWaitPlanDraft resolved_wait_plan;
  GE_CHK_STATUS_RET(ResolveInputH2DOverlapWaitRequests(state.pre_serialize_plan,
                                                       state.wait_registry,
                                                       stream_allocator_,
                                                       resolved_wait_plan),
                    "[Resolve][InputH2DOverlapWaitRequests] failed.");
  domi::ModelTaskDef model_task_def;
  GE_CHK_STATUS_RET(LoadModelTaskDefFromModel(model, model_task_def),
                    "[Load][InputH2DOverlapModelTaskDef] failed.");
  domi::ModelTaskDef rollback_model_task_def = model_task_def;
  GE_CHK_STATUS_RET(SetInputH2DOverlapModelTaskResourceCounts(stream_num_, event_num_, model_task_def),
                    "[Set][InputH2DOverlapModelTaskResourceCounts] failed.");

  InputH2DOverlapFinalPlanDraft final_plan;
  auto ret = BuildInputH2DOverlapFinalPlanDraft(state.pre_serialize_plan,
                                                resolved_wait_plan,
                                                state.pre_serialize_plan.copy_stream_id,
                                                model_task_def,
                                                final_plan);
  if (ret != SUCCESS) {
    if (state.force_finalize_required) {
      return ret;
    }
    GELOGW("[InputH2DOverlap] auto policy final plan build failed, status:%u. "
           "Rollback to original input copy path.",
           static_cast<uint32_t>(ret));
    ret = RollbackInputH2DOverlapAutoPlan(resolved_wait_plan, rollback_model_task_def, model);
    if (ret == SUCCESS) {
      RollbackInputH2DOverlapAppendedCopyStream();
      state.ClearPlanAndRegistry();
    }
    return ret;
  }
  Buffer plan_bytes;
  ret = SerializeInputH2DOverlapFinalPlanDraft(final_plan, plan_bytes);
  if (ret != SUCCESS) {
    if (state.force_finalize_required) {
      return ret;
    }
    GELOGW("[InputH2DOverlap] auto policy final plan serialize failed, status:%u. "
           "Rollback to original input copy path.",
           static_cast<uint32_t>(ret));
    ret = RollbackInputH2DOverlapAutoPlan(resolved_wait_plan, rollback_model_task_def, model);
    if (ret == SUCCESS) {
      RollbackInputH2DOverlapAppendedCopyStream();
      state.ClearPlanAndRegistry();
    }
    return ret;
  }
  if (!AttrUtils::SetZeroCopyBytes(model, kInputH2DOverlapPlanAttrName, std::move(plan_bytes))) {
    REPORT_INNER_ERR_MSG("E19999", "Set attr:%s in model failed", kInputH2DOverlapPlanAttrName);
    GELOGE(INTERNAL_ERROR, "[Set][Attr] %s in model failed.", kInputH2DOverlapPlanAttrName);
    return INTERNAL_ERROR;
  }
  GE_CHK_STATUS_RET(SaveModelTaskDefToModel(model_task_def, model),
                    "[Save][InputH2DOverlapModelTaskDef] failed.");
  GELOGI("[InputH2DOverlap] finalize model plan, copy stream:%u, group count:%zu.",
         final_plan.copy_stream_id, final_plan.groups.size());
  return SUCCESS;
}

bool ModelBuilder::IsInputH2DOverlapPlanEmpty() const {
  return input_h2d_overlap_build_state_->pre_serialize_plan.empty();
}

bool ModelBuilder::IsInputH2DOverlapForceFinalizeRequired() const {
  return input_h2d_overlap_build_state_->force_finalize_required;
}

uint32_t ModelBuilder::GetInputH2DOverlapCopyStreamId() const {
  return input_h2d_overlap_build_state_->pre_serialize_plan.copy_stream_id;
}

size_t ModelBuilder::GetInputH2DOverlapPlanInputCount() const {
  return input_h2d_overlap_build_state_->pre_serialize_plan.InputCount();
}

size_t ModelBuilder::GetInputH2DOverlapPlanWaitRequestCount() const {
  return input_h2d_overlap_build_state_->pre_serialize_plan.WaitRequestCount();
}

size_t ModelBuilder::GetInputH2DOverlapWaitRegistryBeginIndex() const {
  return input_h2d_overlap_build_state_->wait_registry.begin_index;
}

size_t ModelBuilder::GetInputH2DOverlapWaitRegistryCount() const {
  return input_h2d_overlap_build_state_->wait_registry.count;
}
}  // namespace ge
