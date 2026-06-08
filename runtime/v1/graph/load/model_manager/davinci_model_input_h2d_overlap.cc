/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/load/model_manager/davinci_model.h"

#include <cinttypes>
#include <limits>
#include <string>
#include <utility>

#include "common/checker.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/util.h"
#include "graph/load/model_manager/davinci_model_input_h2d_overlap_state.h"
#include "rt_error_codes.h"

namespace ge {
namespace {
constexpr uint32_t kPlaceHostData = static_cast<uint32_t>(Placement::kPlacementHost);
constexpr uint32_t kInputH2DOverlapPlanVersion = 1U;
constexpr uint32_t kInvalidInputH2DOverlapAllocationId = 0xFFFFFFFFU;
constexpr const char *kInputH2DOverlapPlanAttrName = "_ge_input_h2d_overlap_plan";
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
constexpr const char *K_INPUT = "Input";

Status GetInputH2DOverlapPlanUint64Attr(const NamedAttrs &attrs, const char *const name, uint64_t &value) {
  int64_t raw_value = 0;
  if (!AttrUtils::GetInt(attrs, name, raw_value)) {
    GELOGE(PARAM_INVALID, "[Get][InputH2DOverlap] plan attr:%s failed.", name);
    return PARAM_INVALID;
  }
  if (raw_value < 0) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] plan attr:%s value:%" PRId64 " is negative.",
           name, raw_value);
    return PARAM_INVALID;
  }
  value = static_cast<uint64_t>(raw_value);
  return SUCCESS;
}

Status GetInputH2DOverlapPlanUint32Attr(const NamedAttrs &attrs, const char *const name, uint32_t &value) {
  uint64_t raw_value = 0U;
  GE_CHK_STATUS_RET(GetInputH2DOverlapPlanUint64Attr(attrs, name, raw_value),
                    "[Get][InputH2DOverlapPlanUint64Attr] failed, attr:%s.", name);
  if (raw_value > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] plan attr:%s value:%" PRIu64 " exceeds uint32 max.",
           name, raw_value);
    return PARAM_INVALID;
  }
  value = static_cast<uint32_t>(raw_value);
  return SUCCESS;
}

Status ParseInputH2DOverlapPlanAttr(const NamedAttrs &plan_attr, InputH2DOverlapRuntimePlan &plan) {
  InputH2DOverlapRuntimePlan parsed_plan;
  uint32_t version = 0U;
  GE_CHK_STATUS_RET(GetInputH2DOverlapPlanUint32Attr(plan_attr, kInputH2DOverlapPlanAttrVersion, version),
                    "[Get][InputH2DOverlapPlanVersion] failed.");
  if (version != kInputH2DOverlapPlanVersion) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid plan version:%u, supported:%u.",
           version, kInputH2DOverlapPlanVersion);
    return PARAM_INVALID;
  }
  GE_CHK_STATUS_RET(GetInputH2DOverlapPlanUint32Attr(plan_attr, kInputH2DOverlapPlanAttrCopyStreamId,
                                                     parsed_plan.copy_stream_id),
                    "[Get][InputH2DOverlapCopyStreamId] failed.");

  std::vector<NamedAttrs> group_attrs;
  if (!AttrUtils::GetListNamedAttrs(plan_attr, kInputH2DOverlapPlanAttrGroups, group_attrs)) {
    GELOGE(PARAM_INVALID, "[Get][InputH2DOverlap] plan copy groups attr failed.");
    return PARAM_INVALID;
  }
  parsed_plan.enabled = true;
  parsed_plan.groups.reserve(group_attrs.size());
  for (size_t group_index = 0U; group_index < group_attrs.size(); ++group_index) {
    const auto &group_attr = group_attrs[group_index];
    InputH2DOverlapCopyGroup group;
    std::vector<NamedAttrs> input_attrs;
    if (!AttrUtils::GetListNamedAttrs(group_attr, kInputH2DOverlapPlanAttrInputs, input_attrs)) {
      GELOGE(PARAM_INVALID, "[Get][InputH2DOverlap] group:%zu inputs attr failed.", group_index);
      return PARAM_INVALID;
    }
    group.inputs.reserve(input_attrs.size());
    for (size_t input_index = 0U; input_index < input_attrs.size(); ++input_index) {
      const auto &input_attr = input_attrs[input_index];
      InputH2DOverlapCopyItem input;
      GE_CHK_STATUS_RET(GetInputH2DOverlapPlanUint32Attr(input_attr, kInputH2DOverlapPlanAttrInputIndex,
                                                         input.input_index),
                        "[Get][InputH2DOverlapInputIndex] failed, group:%zu, input:%zu.",
                        group_index, input_index);
      GE_CHK_STATUS_RET(GetInputH2DOverlapPlanUint32Attr(input_attr, kInputH2DOverlapPlanAttrAllocationId,
                                                         input.allocation_id),
                        "[Get][InputH2DOverlapAllocationId] failed, group:%zu, input:%zu.",
                        group_index, input_index);
      GE_CHK_STATUS_RET(GetInputH2DOverlapPlanUint64Attr(input_attr, kInputH2DOverlapPlanAttrAllocationOffset,
                                                         input.allocation_offset),
                        "[Get][InputH2DOverlapAllocationOffset] failed, group:%zu, input:%zu.",
                        group_index, input_index);
      GE_CHK_STATUS_RET(GetInputH2DOverlapPlanUint64Attr(input_attr, kInputH2DOverlapPlanAttrSize, input.size),
                        "[Get][InputH2DOverlapInputSize] failed, group:%zu, input:%zu.",
                        group_index, input_index);
      group.inputs.emplace_back(input);
    }

    std::vector<NamedAttrs> wait_point_attrs;
    if (!AttrUtils::GetListNamedAttrs(group_attr, kInputH2DOverlapPlanAttrWaitPoints, wait_point_attrs)) {
      GELOGE(PARAM_INVALID, "[Get][InputH2DOverlap] group:%zu wait points attr failed.", group_index);
      return PARAM_INVALID;
    }
    group.wait_points.reserve(wait_point_attrs.size());
    for (size_t wait_index = 0U; wait_index < wait_point_attrs.size(); ++wait_index) {
      const auto &wait_point_attr = wait_point_attrs[wait_index];
      InputH2DOverlapWaitPoint wait_point;
      GE_CHK_STATUS_RET(GetInputH2DOverlapPlanUint32Attr(wait_point_attr, kInputH2DOverlapPlanAttrStreamId,
                                                         wait_point.stream_id),
                        "[Get][InputH2DOverlapWaitStreamId] failed, group:%zu, wait:%zu.",
                        group_index, wait_index);
      GE_CHK_STATUS_RET(GetInputH2DOverlapPlanUint32Attr(wait_point_attr, kInputH2DOverlapPlanAttrEventId,
                                                         wait_point.event_id),
                        "[Get][InputH2DOverlapWaitEventId] failed, group:%zu, wait:%zu.",
                        group_index, wait_index);
      GE_CHK_STATUS_RET(GetInputH2DOverlapPlanUint32Attr(wait_point_attr, kInputH2DOverlapPlanAttrWaitTaskId,
                                                         wait_point.wait_task_id),
                        "[Get][InputH2DOverlapWaitTaskId] failed, group:%zu, wait:%zu.",
                        group_index, wait_index);
      group.wait_points.emplace_back(wait_point);
    }
    parsed_plan.groups.emplace_back(std::move(group));
  }
  plan = std::move(parsed_plan);
  return SUCCESS;
}

template <typename GetSize, typename GetPlacement, typename GetData>
Status GetPlannedTensorInputBuffer(const uint32_t model_id, const uint32_t input_index, const size_t tensor_count,
                                   const GetSize &get_size, const GetPlacement &get_placement,
                                   const GetData &get_data, void *&data, uint64_t &buffer_length,
                                   uint32_t &buffer_placement) {
  const size_t input_idx = static_cast<size_t>(input_index);
  GE_ASSERT_TRUE(input_idx < tensor_count, "invalid planned input index:%zu, tensor size:%zu, model_id:%u",
                 input_idx, tensor_count, model_id);
  buffer_length = get_size(input_idx);
  buffer_placement = get_placement(input_idx);
  data = get_data(input_idx);
  return SUCCESS;
}

template <typename GetInputBuffer, typename CheckInputSize, typename RecoverCopyStream>
Status LaunchPlannedInputH2DWithGetter(InputH2DOverlapRuntimeState &state, const uint32_t model_id,
                                       const std::vector<aclrtStream> &stream_list,
                                       const std::vector<aclrtEvent> &event_list,
                                       const size_t logical_mem_allocation_count,
                                       const uint64_t *const allocation_ids_to_active_base_addr,
                                       const GetInputBuffer &get_input_buffer,
                                       const CheckInputSize &check_input_size,
                                       const RecoverCopyStream &recover_copy_stream) {
  auto &plan = state.plan;
  if (!plan.enabled) {
    return SUCCESS;
  }
  if (state.execute_failed) {
    GELOGE(FAILED, "[Launch][InputH2DOverlap] model instance is not reusable after previous failure, model_id:%u.",
           model_id);
    return FAILED;
  }
  GE_ASSERT_TRUE(plan.copy_stream_id < stream_list.size(),
                 "invalid copy stream id:%u, stream size:%zu, model_id:%u",
                 plan.copy_stream_id, stream_list.size(), model_id);
  aclrtStream copy_stream = stream_list[plan.copy_stream_id];
  GE_CHECK_NOTNULL(copy_stream);

  for (const auto &group : plan.groups) {
    for (const auto &item : group.inputs) {
      void *data = nullptr;
      uint64_t buffer_length = 0U;
      uint32_t buffer_placement = kPlaceHostData;
      GE_CHK_STATUS_RET(get_input_buffer(item.input_index, data, buffer_length, buffer_placement),
                        "[Get][InputH2DOverlapBuffer] failed, input_index:%u, model_id:%u.",
                        item.input_index, model_id);
      if ((data == nullptr) || (buffer_length == 0U) || (buffer_placement != kPlaceHostData)) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid user input, input:%u, data:%p, length:%" PRIu64
               ", placement:%u. Planned input H2D overlap only supports host placement, model_id:%u.",
               item.input_index, data, buffer_length, buffer_placement, model_id);
        return PARAM_INVALID;
      }
      GE_ASSERT_TRUE(check_input_size(buffer_length, item.size));
    }
  }

  for (const auto &group : plan.groups) {
    for (const auto &item : group.inputs) {
      void *data = nullptr;
      uint64_t buffer_length = 0U;
      uint32_t buffer_placement = kPlaceHostData;
      GE_CHK_STATUS_RET(get_input_buffer(item.input_index, data, buffer_length, buffer_placement),
                        "[Get][InputH2DOverlapBuffer] failed, input_index:%u, model_id:%u.",
                        item.input_index, model_id);
      GE_ASSERT_TRUE(buffer_placement == kPlaceHostData,
                     "planned input placement changed after precheck, input:%u, placement:%u, model_id:%u",
                     item.input_index, buffer_placement, model_id);
      GE_ASSERT_TRUE(item.allocation_id < logical_mem_allocation_count,
                     "invalid allocation id:%u, allocation size:%zu, model_id:%u",
                     item.allocation_id, logical_mem_allocation_count, model_id);
      void *const dst_addr = ValueToPtr(allocation_ids_to_active_base_addr[item.allocation_id] +
                                        item.allocation_offset);
      const uint64_t src_len = buffer_length > item.size ? item.size : buffer_length;
      const auto copy_ret = aclrtMemcpyAsync(dst_addr, item.size, data, src_len,
                                             ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE, copy_stream);
      if (copy_ret != ACL_SUCCESS) {
        GELOGE(RT_FAILED, "[Launch][InputH2DOverlap] H2D failed, input:%u, ret:%d, model_id:%u.",
               item.input_index, copy_ret, model_id);
        const Status recover_ret = recover_copy_stream(copy_stream);
        state.execute_failed = (recover_ret != SUCCESS);
        return RT_ERROR_TO_GE_STATUS(copy_ret);
      }
    }
    for (const auto &wait_point : group.wait_points) {
      GE_ASSERT_TRUE(wait_point.event_id < event_list.size(), "invalid event id:%u, event size:%zu, model_id:%u",
                     wait_point.event_id, event_list.size(), model_id);
      const auto record_ret = aclrtRecordEvent(event_list[wait_point.event_id], copy_stream);
      if (record_ret != ACL_SUCCESS) {
        GELOGE(RT_FAILED, "[Launch][InputH2DOverlap] Record event failed, event:%u, ret:%d, model_id:%u.",
               wait_point.event_id, record_ret, model_id);
        const Status recover_ret = recover_copy_stream(copy_stream);
        state.execute_failed = (recover_ret != SUCCESS);
        return RT_ERROR_TO_GE_STATUS(record_ret);
      }
    }
  }
  return SUCCESS;
}
}  // namespace

Status DavinciModel::InitInputH2DOverlapPlan(const domi::ModelTaskDef &model_task_def) {
  GE_CHECK_NOTNULL(input_h2d_overlap_state_);
  NamedAttrs plan_attr;
  if ((ge_model_ == nullptr) || !AttrUtils::GetNamedAttrs(ge_model_, kInputH2DOverlapPlanAttrName, plan_attr)) {
    return SUCCESS;
  }
  InputH2DOverlapRuntimePlan parsed_plan;
  GE_CHK_STATUS_RET(ParseInputH2DOverlapPlanAttr(plan_attr, parsed_plan),
                    "[Parse][InputH2DOverlapPlanAttr] failed, model_id:%u.", model_id_);
  if (is_online_infer_dynamic_ || has_no_tiling_input_) {
    GELOGE(UNSUPPORTED, "[Check][InputH2DOverlap] only static shape input with tiling is supported, "
           "dynamic:%d, no_tiling_input:%d, model_id:%u.",
           static_cast<int32_t>(is_online_infer_dynamic_), static_cast<int32_t>(has_no_tiling_input_), model_id_);
    return UNSUPPORTED;
  }

  if (parsed_plan.groups.empty()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy group is empty, model_id:%u.", model_id_);
    return PARAM_INVALID;
  }
  if (parsed_plan.copy_stream_id >= runtime_param_.stream_num) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy stream id:%u is out of stream num:%u, model_id:%u.",
           parsed_plan.copy_stream_id, runtime_param_.stream_num, model_id_);
    return PARAM_INVALID;
  }
  if (stream_to_first_task_id_.count(parsed_plan.copy_stream_id) > 0U) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy stream id:%u carries model task, model_id:%u.",
           parsed_plan.copy_stream_id, model_id_);
    return PARAM_INVALID;
  }

  InputH2DOverlapRuntimePlan runtime_plan;
  runtime_plan.enabled = true;
  runtime_plan.copy_stream_id = parsed_plan.copy_stream_id;
  for (const auto &group_def : parsed_plan.groups) {
    if (group_def.inputs.empty() || group_def.wait_points.empty()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy group input or wait point is empty, model_id:%u.",
             model_id_);
      return PARAM_INVALID;
    }

    InputH2DOverlapCopyGroup group;
    for (const auto &input_def : group_def.inputs) {
      const uint32_t input_index = input_def.input_index;
      if (!runtime_plan.input_indexes.emplace(input_index).second) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated planned input index:%u, model_id:%u.",
               input_index, model_id_);
        return PARAM_INVALID;
      }

      uint32_t allocation_id = input_def.allocation_id;
      uint64_t allocation_offset = input_def.allocation_offset;
      const uint64_t input_size = input_def.size;
      const auto copy_info_iter = input_indexes_to_copy_info_.find(input_index);
      const bool has_fixed_copy_only_slice = (allocation_id != kInvalidInputH2DOverlapAllocationId);
      if (allocation_id == kInvalidInputH2DOverlapAllocationId) {
        if (allocation_offset != 0U) {
          GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid runtime-resolved input offset, input:%u, "
                 "offset:%" PRIu64 ", model_id:%u.", input_index, allocation_offset, model_id_);
          return PARAM_INVALID;
        }
        if ((static_cast<size_t>(input_index) < input_index_to_allocation_ids_.size()) &&
            (input_index_to_allocation_ids_[static_cast<size_t>(input_index)] != UINT32_MAX)) {
          allocation_id = input_index_to_allocation_ids_[static_cast<size_t>(input_index)];
          allocation_offset = 0U;
        } else if (copy_info_iter != input_indexes_to_copy_info_.cend()) {
          allocation_id = copy_info_iter->second.id;
          allocation_offset = copy_info_iter->second.offset;
        } else {
          GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] input index:%u is neither refreshable nor copy-only, "
                 "model_id:%u.", input_index, model_id_);
          return PARAM_INVALID;
        }
      } else if (copy_info_iter == input_indexes_to_copy_info_.cend()) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] input index:%u is not a copy-only input, model_id:%u.",
               input_index, model_id_);
        return PARAM_INVALID;
      }

      if (allocation_id >= logical_mem_allocations_.size()) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid allocation id:%u, allocation size:%zu, model_id:%u.",
               allocation_id, logical_mem_allocations_.size(), model_id_);
        return PARAM_INVALID;
      }

      const auto &allocation = logical_mem_allocations_[allocation_id];
      if ((input_size == 0U) || (allocation_offset > allocation.data_size) ||
          (input_size > (allocation.data_size - allocation_offset))) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid input slice, input:%u, allocation:%u, "
               "offset:%" PRIu64 ", size:%" PRIu64 ", allocation_size:%" PRIu64 ", model_id:%u.",
               input_index, allocation_id, allocation_offset, input_size, allocation.data_size, model_id_);
        return PARAM_INVALID;
      }

      const auto copy_info_matches = (copy_info_iter == input_indexes_to_copy_info_.cend()) ||
          ((copy_info_iter->second.id == allocation_id) && (copy_info_iter->second.offset == allocation_offset) &&
           (copy_info_iter->second.data_size == input_size));
      if (has_fixed_copy_only_slice && (!copy_info_matches)) {
        const auto &copy_info = copy_info_iter->second;
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] input slice does not match copy-only info, input:%u, "
               "plan:[%u, %" PRIu64 ", %" PRIu64 "], copy_info:[%u, %" PRIu64 ", %" PRIu64 "], model_id:%u.",
               input_index, allocation_id, allocation_offset, input_size, copy_info.id, copy_info.offset,
               copy_info.data_size, model_id_);
        return PARAM_INVALID;
      }

      group.inputs.push_back({input_index, allocation_id, allocation_offset, input_size});
    }

    for (const auto &wait_def : group_def.wait_points) {
      const uint32_t stream_id = wait_def.stream_id;
      const uint32_t event_id = wait_def.event_id;
      const uint32_t wait_task_id = wait_def.wait_task_id;
      if ((stream_id >= runtime_param_.stream_num) || (stream_id == runtime_plan.copy_stream_id)) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid wait stream id:%u, copy stream id:%u, "
               "stream num:%u, model_id:%u.",
               stream_id, runtime_plan.copy_stream_id, runtime_param_.stream_num, model_id_);
        return PARAM_INVALID;
      }
      if (event_id >= runtime_param_.event_num) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid event id:%u, event num:%u, model_id:%u.",
               event_id, runtime_param_.event_num, model_id_);
        return PARAM_INVALID;
      }
      if (!runtime_plan.event_ids.emplace(event_id).second) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated event id:%u, model_id:%u.", event_id, model_id_);
        return PARAM_INVALID;
      }
      if (wait_task_id >= static_cast<uint32_t>(model_task_def.task_size())) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] wait task id:%u is out of task size:%d, model_id:%u.",
               wait_task_id, model_task_def.task_size(), model_id_);
        return PARAM_INVALID;
      }

      const auto &wait_task_def = model_task_def.task(static_cast<int32_t>(wait_task_id));
      if ((wait_task_def.type() != static_cast<uint32_t>(ModelTaskType::MODEL_TASK_EVENT_WAIT)) ||
          (wait_task_def.stream_id() != stream_id) || (wait_task_def.event_id() != event_id)) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] wait task does not match plan, task_id:%u, "
               "task_type:%u, task_stream:%u, task_event:%u, plan_stream:%u, plan_event:%u, model_id:%u.",
               wait_task_id, wait_task_def.type(), wait_task_def.stream_id(), wait_task_def.event_id(), stream_id,
               event_id, model_id_);
        return PARAM_INVALID;
      }
      group.wait_points.push_back({stream_id, event_id, wait_task_id});
    }
    runtime_plan.groups.emplace_back(std::move(group));
  }

  if (runtime_plan.input_indexes.empty()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] planned input is empty, model_id:%u.", model_id_);
    return PARAM_INVALID;
  }
  input_h2d_overlap_state_->plan = std::move(runtime_plan);
  const auto &runtime_state_plan = input_h2d_overlap_state_->plan;
  GELOGI("[InputH2DOverlap] Init runtime plan success, model_id:%u, planned_input_num:%zu, group_num:%zu, "
         "copy_stream_id:%u, event_num:%zu.",
         model_id_, runtime_state_plan.input_indexes.size(), runtime_state_plan.groups.size(),
         runtime_state_plan.copy_stream_id, runtime_state_plan.event_ids.size());
  return SUCCESS;
}

bool DavinciModel::IsInputH2DOverlapPlanned(const uint32_t input_index) const {
  return (input_h2d_overlap_state_ != nullptr) && input_h2d_overlap_state_->plan.enabled &&
         (input_h2d_overlap_state_->plan.input_indexes.count(input_index) > 0U);
}

bool DavinciModel::IsInputH2DOverlapPlanEnabled() const {
  return (input_h2d_overlap_state_ != nullptr) && input_h2d_overlap_state_->plan.enabled;
}

size_t DavinciModel::GetInputH2DOverlapInputIndexCount() const {
  return input_h2d_overlap_state_ == nullptr ? 0U : input_h2d_overlap_state_->plan.input_indexes.size();
}

size_t DavinciModel::GetInputH2DOverlapEventIdCount() const {
  return input_h2d_overlap_state_ == nullptr ? 0U : input_h2d_overlap_state_->plan.event_ids.size();
}

size_t DavinciModel::GetInputH2DOverlapGroupCount() const {
  return input_h2d_overlap_state_ == nullptr ? 0U : input_h2d_overlap_state_->plan.groups.size();
}

uint32_t DavinciModel::GetInputH2DOverlapCopyStreamId() const {
  return input_h2d_overlap_state_ == nullptr ? 0U : input_h2d_overlap_state_->plan.copy_stream_id;
}

bool DavinciModel::HasInputH2DOverlapInputIndex(const uint32_t input_index) const {
  return (input_h2d_overlap_state_ != nullptr) &&
         (input_h2d_overlap_state_->plan.input_indexes.count(input_index) > 0U);
}

bool DavinciModel::HasInputH2DOverlapEventId(const uint32_t event_id) const {
  return (input_h2d_overlap_state_ != nullptr) && (input_h2d_overlap_state_->plan.event_ids.count(event_id) > 0U);
}

size_t DavinciModel::GetInputH2DOverlapGroupInputCount(const size_t group_index) const {
  if ((input_h2d_overlap_state_ == nullptr) || (group_index >= input_h2d_overlap_state_->plan.groups.size())) {
    return 0U;
  }
  return input_h2d_overlap_state_->plan.groups[group_index].inputs.size();
}

uint32_t DavinciModel::GetInputH2DOverlapGroupInputIndex(const size_t group_index, const size_t input_index) const {
  if ((input_h2d_overlap_state_ == nullptr) || (group_index >= input_h2d_overlap_state_->plan.groups.size())) {
    return 0U;
  }
  const auto &inputs = input_h2d_overlap_state_->plan.groups[group_index].inputs;
  return input_index >= inputs.size() ? 0U : inputs[input_index].input_index;
}

size_t DavinciModel::GetInputH2DOverlapGroupWaitPointCount(const size_t group_index) const {
  if ((input_h2d_overlap_state_ == nullptr) || (group_index >= input_h2d_overlap_state_->plan.groups.size())) {
    return 0U;
  }
  return input_h2d_overlap_state_->plan.groups[group_index].wait_points.size();
}

uint32_t DavinciModel::GetInputH2DOverlapGroupWaitTaskId(const size_t group_index, const size_t wait_index) const {
  if ((input_h2d_overlap_state_ == nullptr) || (group_index >= input_h2d_overlap_state_->plan.groups.size())) {
    return 0U;
  }
  const auto &wait_points = input_h2d_overlap_state_->plan.groups[group_index].wait_points;
  return wait_index >= wait_points.size() ? 0U : wait_points[wait_index].wait_task_id;
}

Status DavinciModel::GetPlannedInputBuffer(const uint32_t input_index, const std::vector<gert::Tensor> &tensors,
                                           void *&data, uint64_t &buffer_length,
                                           uint32_t &buffer_placement) const {
  return GetPlannedTensorInputBuffer(
      model_id_, input_index, tensors.size(),
      [&tensors](const size_t input_idx) { return tensors[input_idx].GetSize(); },
      [&tensors](const size_t input_idx) {
        return static_cast<uint32_t>(tensors[input_idx].GetPlacement() == gert::kOnHost ?
            Placement::kPlacementHost : Placement::kPlacementDevice);
      },
      [&tensors](const size_t input_idx) { return ValueToPtr(PtrToValue(tensors[input_idx].GetAddr())); },
      data, buffer_length, buffer_placement);
}

Status DavinciModel::GetPlannedInputBuffer(const uint32_t input_index, const std::vector<DataBuffer> &blobs,
                                           const std::vector<GeTensor> &tensors,
                                           void *&data, uint64_t &buffer_length,
                                           uint32_t &buffer_placement) const {
  const size_t input_idx = static_cast<size_t>(input_index);
  if (!blobs.empty()) {
    GE_ASSERT_TRUE(input_idx < blobs.size(), "invalid planned input index:%zu, blob size:%zu, model_id:%u",
                   input_idx, blobs.size(), model_id_);
    buffer_length = blobs[input_idx].length;
    buffer_placement = blobs[input_idx].placement;
    data = blobs[input_idx].data;
    return SUCCESS;
  }

  return GetPlannedTensorInputBuffer(
      model_id_, input_index, tensors.size(),
      [&tensors](const size_t tensor_idx) { return tensors[tensor_idx].GetData().size(); },
      [this, &tensors](const size_t tensor_idx) {
        return !copy_host_input_indexes_.empty()
            ? static_cast<uint32_t>(tensors[tensor_idx].GetTensorDesc().GetPlacement())
            : static_cast<uint32_t>(Placement::kPlacementDevice);
      },
      [&tensors](const size_t tensor_idx) { return ValueToPtr(PtrToValue(tensors[tensor_idx].GetData().data())); },
      data, buffer_length, buffer_placement);
}

Status DavinciModel::RecoverInputH2DOverlapCopyStream(aclrtStream copy_stream) {
  GE_CHECK_NOTNULL(input_h2d_overlap_state_);
  const auto sync_ret = aclrtSynchronizeStream(copy_stream);
  if (sync_ret != ACL_SUCCESS) {
    GELOGE(RT_FAILED, "[Recover][InputH2DOverlap] Synchronize copy stream failed, ret:%d, model_id:%u.",
           sync_ret, model_id_);
    return RT_ERROR_TO_GE_STATUS(sync_ret);
  }
  for (const auto event_id : input_h2d_overlap_state_->plan.event_ids) {
    GE_ASSERT_TRUE(event_id < event_list_.size(), "invalid input h2d overlap event id:%u, event size:%zu, model_id:%u",
                   event_id, event_list_.size(), model_id_);
    const auto reset_ret = aclrtResetEvent(event_list_[event_id], copy_stream);
    if (reset_ret != ACL_SUCCESS) {
      GELOGE(RT_FAILED, "[Recover][InputH2DOverlap] Reset event failed, event_id:%u, ret:%d, model_id:%u.",
             event_id, reset_ret, model_id_);
      return RT_ERROR_TO_GE_STATUS(reset_ret);
    }
  }
  return SUCCESS;
}

Status DavinciModel::LaunchPlannedInputH2D(const std::vector<gert::Tensor> &tensors) {
  GE_CHECK_NOTNULL(input_h2d_overlap_state_);
  return LaunchPlannedInputH2DWithGetter(
      *input_h2d_overlap_state_, model_id_, stream_list_, event_list_, logical_mem_allocations_.size(),
      allocation_ids_to_active_base_addr_,
      [this, &tensors](const uint32_t input_index, void *&data, uint64_t &buffer_length,
                       uint32_t &buffer_placement) {
        return GetPlannedInputBuffer(input_index, tensors, data, buffer_length, buffer_placement);
      },
      [this](const uint64_t user_size, const uint64_t model_size) {
        return CheckUserAndModelSize(static_cast<int64_t>(user_size), static_cast<int64_t>(model_size), K_INPUT);
      },
      [this](aclrtStream copy_stream) { return RecoverInputH2DOverlapCopyStream(copy_stream); });
}

Status DavinciModel::LaunchPlannedInputH2D(const InputData &input_data, const std::vector<GeTensor> &tensors) {
  GE_CHECK_NOTNULL(input_h2d_overlap_state_);
  return LaunchPlannedInputH2DWithGetter(
      *input_h2d_overlap_state_, model_id_, stream_list_, event_list_, logical_mem_allocations_.size(),
      allocation_ids_to_active_base_addr_,
      [this, &input_data, &tensors](const uint32_t input_index, void *&data, uint64_t &buffer_length,
                                    uint32_t &buffer_placement) {
        return GetPlannedInputBuffer(input_index, input_data.blobs, tensors, data, buffer_length, buffer_placement);
      },
      [this](const uint64_t user_size, const uint64_t model_size) {
        return CheckUserAndModelSize(static_cast<int64_t>(user_size), static_cast<int64_t>(model_size), K_INPUT);
      },
      [this](aclrtStream copy_stream) { return RecoverInputH2DOverlapCopyStream(copy_stream); });
}
}  // namespace ge
