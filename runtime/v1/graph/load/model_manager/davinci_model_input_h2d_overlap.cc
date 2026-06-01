/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/load/model_manager/davinci_model.h"

#include <cinttypes>
#include <string>
#include <utility>

#include "common/checker.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/util.h"
#include "rt_error_codes.h"

namespace ge {
namespace {
constexpr uint32_t kPlaceHostData = 0U;
constexpr uint32_t kInputH2DOverlapPlanVersion = 1U;
constexpr uint32_t kInvalidInputH2DOverlapAllocationId = 0xFFFFFFFFU;
constexpr const char *K_INPUT = "Input";
const std::string kInputH2DOverlapRequiredFeature = "input_h2d_overlap";
}  // namespace

Status DavinciModel::InitInputH2DOverlapPlan(const domi::ModelTaskDef &model_task_def) {
  bool has_input_h2d_overlap_feature = false;
  for (const auto &required_feature : model_task_def.required_feature()) {
    if (required_feature == kInputH2DOverlapRequiredFeature) {
      has_input_h2d_overlap_feature = true;
      continue;
    }
    GELOGE(UNSUPPORTED, "[Check][ModelTaskDef] Unsupported required feature:%s, model_id:%u.",
           required_feature.c_str(), model_id_);
    return UNSUPPORTED;
  }

  const bool has_input_copy_plan = model_task_def.has_input_copy_plan();
  if (!has_input_h2d_overlap_feature && !has_input_copy_plan) {
    return SUCCESS;
  }
  if (!has_input_h2d_overlap_feature || !has_input_copy_plan) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] required feature and input_copy_plan must coexist, "
           "has_feature:%d, has_plan:%d, model_id:%u.",
           static_cast<int32_t>(has_input_h2d_overlap_feature), static_cast<int32_t>(has_input_copy_plan), model_id_);
    return PARAM_INVALID;
  }
  if (is_online_infer_dynamic_ || has_no_tiling_input_) {
    GELOGE(UNSUPPORTED, "[Check][InputH2DOverlap] only static shape input with tiling is supported, "
           "dynamic:%d, no_tiling_input:%d, model_id:%u.",
           static_cast<int32_t>(is_online_infer_dynamic_), static_cast<int32_t>(has_no_tiling_input_), model_id_);
    return UNSUPPORTED;
  }

  const auto &plan_def = model_task_def.input_copy_plan();
  if (plan_def.version() != kInputH2DOverlapPlanVersion) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid plan version:%u, supported:%u, model_id:%u.",
           plan_def.version(), kInputH2DOverlapPlanVersion, model_id_);
    return PARAM_INVALID;
  }
  if (plan_def.copy_group_size() == 0) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy group is empty, model_id:%u.", model_id_);
    return PARAM_INVALID;
  }
  if (plan_def.copy_stream_id() >= runtime_param_.stream_num) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy stream id:%u is out of stream num:%u, model_id:%u.",
           plan_def.copy_stream_id(), runtime_param_.stream_num, model_id_);
    return PARAM_INVALID;
  }
  if (stream_to_first_task_id_.count(plan_def.copy_stream_id()) > 0U) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy stream id:%u carries model task, model_id:%u.",
           plan_def.copy_stream_id(), model_id_);
    return PARAM_INVALID;
  }

  InputH2DOverlapRuntimePlan runtime_plan;
  runtime_plan.enabled = true;
  runtime_plan.copy_stream_id = plan_def.copy_stream_id();
  for (const auto &group_def : plan_def.copy_group()) {
    if ((group_def.input_size() == 0) || (group_def.wait_point_size() == 0)) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] copy group input or wait point is empty, model_id:%u.",
             model_id_);
      return PARAM_INVALID;
    }

    InputH2DOverlapCopyGroup group;
    for (const auto &input_def : group_def.input()) {
      const uint32_t input_index = input_def.input_index();
      if (!runtime_plan.input_indexes.emplace(input_index).second) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] duplicated planned input index:%u, model_id:%u.",
               input_index, model_id_);
        return PARAM_INVALID;
      }

      const uint32_t allocation_id = input_def.allocation_id();
      const auto copy_info_iter = input_indexes_to_copy_info_.find(input_index);
      if (copy_info_iter == input_indexes_to_copy_info_.cend()) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] input index:%u is not a copy-only input, model_id:%u.",
               input_index, model_id_);
        return PARAM_INVALID;
      }
      if ((allocation_id == kInvalidInputH2DOverlapAllocationId) ||
          (allocation_id >= logical_mem_allocations_.size())) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid allocation id:%u, allocation size:%zu, model_id:%u.",
               allocation_id, logical_mem_allocations_.size(), model_id_);
        return PARAM_INVALID;
      }

      const auto &allocation = logical_mem_allocations_[allocation_id];
      const uint64_t allocation_offset = input_def.allocation_offset();
      const uint64_t input_size = input_def.size();
      if ((input_size == 0U) || (allocation_offset > allocation.data_size) ||
          (input_size > (allocation.data_size - allocation_offset))) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid input slice, input:%u, allocation:%u, "
               "offset:%" PRIu64 ", size:%" PRIu64 ", allocation_size:%" PRIu64 ", model_id:%u.",
               input_index, allocation_id, allocation_offset, input_size, allocation.data_size, model_id_);
        return PARAM_INVALID;
      }

      const auto &copy_info = copy_info_iter->second;
      if ((copy_info.id != allocation_id) || (copy_info.offset != allocation_offset) ||
          (copy_info.data_size != input_size)) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] input slice does not match copy-only info, input:%u, "
               "plan:[%u, %" PRIu64 ", %" PRIu64 "], copy_info:[%u, %" PRIu64 ", %" PRIu64 "], model_id:%u.",
               input_index, allocation_id, allocation_offset, input_size, copy_info.id, copy_info.offset,
               copy_info.data_size, model_id_);
        return PARAM_INVALID;
      }

      group.inputs.push_back({input_index, allocation_id, allocation_offset, input_size});
    }

    for (const auto &wait_def : group_def.wait_point()) {
      const uint32_t stream_id = wait_def.stream_id();
      const uint32_t event_id = wait_def.event_id();
      const uint32_t wait_task_id = wait_def.wait_task_id();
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
  input_h2d_overlap_plan_ = std::move(runtime_plan);
  GELOGI("[InputH2DOverlap] Init runtime plan success, model_id:%u, planned_input_num:%zu, group_num:%zu, "
         "copy_stream_id:%u, event_num:%zu.",
         model_id_, input_h2d_overlap_plan_.input_indexes.size(), input_h2d_overlap_plan_.groups.size(),
         input_h2d_overlap_plan_.copy_stream_id, input_h2d_overlap_plan_.event_ids.size());
  return SUCCESS;
}

bool DavinciModel::IsInputH2DOverlapPlanned(const uint32_t input_index) const {
  return input_h2d_overlap_plan_.enabled && (input_h2d_overlap_plan_.input_indexes.count(input_index) > 0U);
}

template <typename GetSize, typename GetPlacement, typename GetData>
Status DavinciModel::GetPlannedTensorInputBuffer(const InputH2DOverlapCopyItem &item, const size_t tensor_count,
                                                 const GetSize &get_size, const GetPlacement &get_placement,
                                                 const GetData &get_data, void *&data, uint64_t &buffer_length,
                                                 uint32_t &buffer_placement) const {
  const size_t input_idx = static_cast<size_t>(item.input_index);
  GE_ASSERT_TRUE(input_idx < tensor_count, "invalid planned input index:%zu, tensor size:%zu, model_id:%u",
                 input_idx, tensor_count, model_id_);
  buffer_length = get_size(input_idx);
  buffer_placement = get_placement(input_idx);
  data = get_data(input_idx);
  return SUCCESS;
}

Status DavinciModel::GetPlannedInputBuffer(const InputH2DOverlapCopyItem &item,
                                           const std::vector<gert::Tensor> &tensors,
                                           void *&data, uint64_t &buffer_length,
                                           uint32_t &buffer_placement) const {
  return GetPlannedTensorInputBuffer(
      item, tensors.size(),
      [&tensors](const size_t input_idx) { return tensors[input_idx].GetSize(); },
      [&tensors](const size_t input_idx) {
        return static_cast<uint32_t>(tensors[input_idx].GetPlacement() == gert::kOnHost ?
            Placement::kPlacementHost : Placement::kPlacementDevice);
      },
      [&tensors](const size_t input_idx) { return ValueToPtr(PtrToValue(tensors[input_idx].GetAddr())); },
      data, buffer_length, buffer_placement);
}

Status DavinciModel::GetPlannedInputBuffer(const InputH2DOverlapCopyItem &item,
                                           const std::vector<DataBuffer> &blobs,
                                           const std::vector<GeTensor> &tensors,
                                           void *&data, uint64_t &buffer_length,
                                           uint32_t &buffer_placement) const {
  const size_t input_idx = static_cast<size_t>(item.input_index);
  if (!blobs.empty()) {
    GE_ASSERT_TRUE(input_idx < blobs.size(), "invalid planned input index:%zu, blob size:%zu, model_id:%u",
                   input_idx, blobs.size(), model_id_);
    buffer_length = blobs[input_idx].length;
    buffer_placement = blobs[input_idx].placement;
    data = blobs[input_idx].data;
    return SUCCESS;
  }

  return GetPlannedTensorInputBuffer(
      item, tensors.size(),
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
  const auto sync_ret = aclrtSynchronizeStream(copy_stream);
  if (sync_ret != ACL_SUCCESS) {
    GELOGE(RT_FAILED, "[Recover][InputH2DOverlap] Synchronize copy stream failed, ret:%d, model_id:%u.",
           sync_ret, model_id_);
    return RT_ERROR_TO_GE_STATUS(sync_ret);
  }
  for (const auto event_id : input_h2d_overlap_plan_.event_ids) {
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

template <typename GetInputBuffer>
Status DavinciModel::LaunchPlannedInputH2DWithGetter(const GetInputBuffer &get_input_buffer) {
  if (!input_h2d_overlap_plan_.enabled) {
    return SUCCESS;
  }
  if (input_h2d_overlap_execute_failed_) {
    GELOGE(FAILED, "[Launch][InputH2DOverlap] model instance is not reusable after previous failure, model_id:%u.",
           model_id_);
    return FAILED;
  }
  GE_ASSERT_TRUE(input_h2d_overlap_plan_.copy_stream_id < stream_list_.size(),
                 "invalid copy stream id:%u, stream size:%zu, model_id:%u",
                 input_h2d_overlap_plan_.copy_stream_id, stream_list_.size(), model_id_);
  aclrtStream copy_stream = stream_list_[input_h2d_overlap_plan_.copy_stream_id];
  GE_CHECK_NOTNULL(copy_stream);

  for (const auto &group : input_h2d_overlap_plan_.groups) {
    for (const auto &item : group.inputs) {
      void *data = nullptr;
      uint64_t buffer_length = 0U;
      uint32_t buffer_placement = kPlaceHostData;
      GE_CHK_STATUS_RET(get_input_buffer(item, data, buffer_length, buffer_placement),
                        "[Get][InputH2DOverlapBuffer] failed, input_index:%u, model_id:%u.",
                        item.input_index, model_id_);
      if ((data == nullptr) || (buffer_length == 0U) || (buffer_placement != kPlaceHostData)) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlap] invalid user input, input:%u, data:%p, length:%" PRIu64
               ", placement:%u, model_id:%u.",
               item.input_index, data, buffer_length, buffer_placement, model_id_);
        return PARAM_INVALID;
      }
      GE_ASSERT_TRUE(CheckUserAndModelSize(static_cast<int64_t>(buffer_length), static_cast<int64_t>(item.size),
                                           K_INPUT));
    }
  }

  for (const auto &group : input_h2d_overlap_plan_.groups) {
    for (const auto &item : group.inputs) {
      void *data = nullptr;
      uint64_t buffer_length = 0U;
      uint32_t buffer_placement = kPlaceHostData;
      GE_CHK_STATUS_RET(get_input_buffer(item, data, buffer_length, buffer_placement),
                        "[Get][InputH2DOverlapBuffer] failed, input_index:%u, model_id:%u.",
                        item.input_index, model_id_);
      GE_ASSERT_TRUE(item.allocation_id < logical_mem_allocations_.size(),
                     "invalid allocation id:%u, allocation size:%zu, model_id:%u",
                     item.allocation_id, logical_mem_allocations_.size(), model_id_);
      void *const dst_addr = ValueToPtr(allocation_ids_to_active_base_addr_[item.allocation_id] +
                                        item.allocation_offset);
      const uint64_t src_len = buffer_length > item.size ? item.size : buffer_length;
      const auto copy_ret = aclrtMemcpyAsync(dst_addr, item.size, data, src_len, ACL_MEMCPY_HOST_TO_DEVICE,
                                             copy_stream);
      if (copy_ret != ACL_SUCCESS) {
        GELOGE(RT_FAILED, "[Launch][InputH2DOverlap] H2D failed, input:%u, ret:%d, model_id:%u.",
               item.input_index, copy_ret, model_id_);
        const Status recover_ret = RecoverInputH2DOverlapCopyStream(copy_stream);
        input_h2d_overlap_execute_failed_ = (recover_ret != SUCCESS);
        return RT_ERROR_TO_GE_STATUS(copy_ret);
      }
    }
    for (const auto &wait_point : group.wait_points) {
      GE_ASSERT_TRUE(wait_point.event_id < event_list_.size(), "invalid event id:%u, event size:%zu, model_id:%u",
                     wait_point.event_id, event_list_.size(), model_id_);
      const auto record_ret = aclrtRecordEvent(event_list_[wait_point.event_id], copy_stream);
      if (record_ret != ACL_SUCCESS) {
        GELOGE(RT_FAILED, "[Launch][InputH2DOverlap] Record event failed, event:%u, ret:%d, model_id:%u.",
               wait_point.event_id, record_ret, model_id_);
        const Status recover_ret = RecoverInputH2DOverlapCopyStream(copy_stream);
        input_h2d_overlap_execute_failed_ = (recover_ret != SUCCESS);
        return RT_ERROR_TO_GE_STATUS(record_ret);
      }
    }
  }
  return SUCCESS;
}

Status DavinciModel::LaunchPlannedInputH2D(const std::vector<gert::Tensor> &tensors) {
  return LaunchPlannedInputH2DWithGetter(
      [this, &tensors](const InputH2DOverlapCopyItem &item, void *&data, uint64_t &buffer_length,
                       uint32_t &buffer_placement) {
        return GetPlannedInputBuffer(item, tensors, data, buffer_length, buffer_placement);
      });
}

Status DavinciModel::LaunchPlannedInputH2D(const InputData &input_data, const std::vector<GeTensor> &tensors) {
  return LaunchPlannedInputH2DWithGetter(
      [this, &input_data, &tensors](const InputH2DOverlapCopyItem &item, void *&data, uint64_t &buffer_length,
                                    uint32_t &buffer_placement) {
        return GetPlannedInputBuffer(item, input_data.blobs, tensors, data, buffer_length, buffer_placement);
      });
}
}  // namespace ge
