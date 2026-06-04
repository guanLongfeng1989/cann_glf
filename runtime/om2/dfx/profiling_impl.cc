/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "framework/runtime/dump/profiling_impl.h"

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "framework/common/debug/ge_log.h"
#include "framework/runtime/dump/profiling_config.h"
#include "graph_metadef/common/opskernel/ops_kernel_info_types.h"
#include "mmpa/mmpa_api.h"
#include "aprof_pub.h"

namespace ge {
namespace dump {
namespace {
constexpr uint32_t kDefaultBlockDim = 0U;
constexpr uint32_t kAgingFlag = 1U;

const std::map<ModelTaskType, MsprofGeTaskType> kModelTaskTypeToProfTaskType = {
    {ModelTaskType::MODEL_TASK_KERNEL, MSPROF_GE_TASK_TYPE_AI_CORE},
    {ModelTaskType::MODEL_TASK_VECTOR_KERNEL, MSPROF_GE_TASK_TYPE_AIV},
    {ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL, MSPROF_GE_TASK_TYPE_AIV},
    {ModelTaskType::MODEL_TASK_KERNEL_EX, MSPROF_GE_TASK_TYPE_AI_CPU},
    {ModelTaskType::MODEL_TASK_DSA, MSPROF_GE_TASK_TYPE_DSA},
    {ModelTaskType::MODEL_TASK_HCCL, MSPROF_GE_TASK_TYPE_HCCL},
    {ModelTaskType::MODEL_TASK_ALL_KERNEL, MSPROF_GE_TASK_TYPE_AI_CORE},
    {ModelTaskType::MODEL_TASK_SUPER_KERNEL, MSPROF_GE_TASK_TYPE_AI_CORE},
    {ModelTaskType::MODEL_TASK_FUSION_KERNEL, MSPROF_GE_TASK_TYPE_AI_CORE},
    {ModelTaskType::MODEL_TASK_KERNEL_LAUNCH_V2, MSPROF_GE_TASK_TYPE_AI_CORE},
    {ModelTaskType::MODEL_TASK_CUSTOM_KERNEL, MSPROF_GE_TASK_TYPE_AI_CORE},
};

void AppendTensorInfo(const Om2TaskIoEntry *entries, uint64_t entry_num, const char *op_name,
                      std::vector<Format> &formats, std::vector<DataType> &data_types,
                      std::vector<std::vector<int64_t>> &shapes) {
  if (entries == nullptr) {
    if (entry_num != 0U) {
      GELOGW("Task io entries is null, op_name=%s, entry_num=%llu", op_name,
             static_cast<unsigned long long>(entry_num));
    }
    return;
  }

  for (uint64_t i = 0U; i < entry_num; ++i) {
    const Om2Tensor *tensor = entries[i].tensor;
    if (tensor == nullptr) {
      GELOGW("Task io tensor is null, op_name=%s, index=%llu", op_name, static_cast<unsigned long long>(i));
      continue;
    }
    if ((tensor->shape_dims == nullptr) && (tensor->shape_dims_num != 0U)) {
      GELOGW("Task io tensor shape is null, op_name=%s, index=%llu, shape_dims_num=%llu", op_name,
             static_cast<unsigned long long>(i), static_cast<unsigned long long>(tensor->shape_dims_num));
      continue;
    }

    formats.emplace_back(static_cast<Format>(tensor->format));
    data_types.emplace_back(static_cast<DataType>(tensor->data_type));
    std::vector<int64_t> shape;
    if (tensor->shape_dims_num != 0U) {
      shape.assign(tensor->shape_dims, tensor->shape_dims + tensor->shape_dims_num);
    }
    shapes.emplace_back(std::move(shape));
  }
}
}  // namespace

Status ProfilingImpl::SaveTaskInfo(const Om2TaskInfo &task_info, const ModelDumpInfo &model_info) const {
  if (!IsProfilingEnabled()) {
    return SUCCESS;
  }

  TaskDescInfo task_desc_info{};
  uint32_t prof_task_type = static_cast<uint32_t>(MSPROF_GE_TASK_TYPE_INVALID);
  GE_CHK_STATUS_RET(BuildTaskDescInfo(task_info, model_info, task_desc_info, prof_task_type));
  if (prof_task_type == static_cast<uint32_t>(MSPROF_GE_TASK_TYPE_INVALID)) {
    return SUCCESS;
  }
  return ReportTaskDescInfo(task_desc_info, prof_task_type);
}

bool ProfilingImpl::IsProfilingEnabled() const {
  return ProfilingConfig::Instance().IsEnabled();
}

Status ProfilingImpl::BuildTaskDescInfo(const Om2TaskInfo &task_info, const ModelDumpInfo &model_info,
                                                TaskDescInfo &task_desc_info, uint32_t &prof_task_type) const {
  const auto model_task_type = static_cast<ModelTaskType>(task_info.task_type);
  const auto iter = kModelTaskTypeToProfTaskType.find(model_task_type);
  if (iter == kModelTaskTypeToProfTaskType.end()) {
    GELOGD("Skip unsupported profiling task type: %u", task_info.task_type);
    prof_task_type = static_cast<uint32_t>(MSPROF_GE_TASK_TYPE_INVALID);
    return SUCCESS;
  }

  const char *op_name = (task_info.op_name != nullptr) ? task_info.op_name : "";
  task_desc_info.prof_time = MsprofSysCycleTime();
  task_desc_info.model_name = (model_info.model_name != nullptr) ? model_info.model_name : "";
  task_desc_info.op_name = op_name;
  task_desc_info.op_type = (task_info.op_type != nullptr) ? task_info.op_type : "";
  task_desc_info.block_dim = kDefaultBlockDim;
  task_desc_info.task_id = task_info.task_id;
  task_desc_info.stream_id = task_info.stream_id;
  task_desc_info.cur_iter_num = 0;
  task_desc_info.task_type = std::to_string(static_cast<uint32_t>(iter->second));
  task_desc_info.context_id = task_info.context_id;
  prof_task_type = static_cast<uint32_t>(iter->second);

  AppendTensorInfo(task_info.inputs, task_info.input_num, op_name, task_desc_info.input_format,
                   task_desc_info.input_data_type, task_desc_info.input_shape);
  AppendTensorInfo(task_info.outputs, task_info.output_num, op_name, task_desc_info.output_format,
                   task_desc_info.output_data_type, task_desc_info.output_shape);
  return SUCCESS;
}

Status ProfilingImpl::ReportTaskDescInfo(const TaskDescInfo &task_desc_info, uint32_t prof_task_type) const {
  MsprofCompactInfo node_basic_info{};
  node_basic_info.level = static_cast<uint16_t>(MSPROF_REPORT_NODE_LEVEL);
  node_basic_info.type = MSPROF_REPORT_NODE_BASIC_INFO_TYPE;
  node_basic_info.timeStamp = task_desc_info.prof_time;
  node_basic_info.threadId = static_cast<uint32_t>(mmGetTid());
  auto &prof_node_basic_info = node_basic_info.data.nodeBasicInfo;
  prof_node_basic_info.opName = MsprofGetHashId(task_desc_info.op_name.c_str(), task_desc_info.op_name.length());
  prof_node_basic_info.opType = MsprofGetHashId(task_desc_info.op_type.c_str(), task_desc_info.op_type.length());
  prof_node_basic_info.taskType = prof_task_type;
  prof_node_basic_info.blockDim = task_desc_info.block_dim;
  const int32_t ret = MsprofReportCompactInfo(kAgingFlag, &node_basic_info,
                                              static_cast<uint32_t>(sizeof(MsprofCompactInfo)));
  if ((ret != MSPROF_ERROR_NONE) && (ret != MSPROF_ERROR_UNINITIALIZE)) {
    GELOGW("Report profiling compact info failed, op_name=%s, ret=%d", task_desc_info.op_name.c_str(), ret);
    return FAILED;
  }
  return SUCCESS;
}

}  // namespace dump
}  // namespace ge
