/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_INC_EXE_GRAPH_RUNTIME_OFFLINE_LAUNCH_CONTEXT_H_
#define METADEF_CXX_INC_EXE_GRAPH_RUNTIME_OFFLINE_LAUNCH_CONTEXT_H_

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "exe_graph/runtime/annotated_kernel_args.h"
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "exe_graph/runtime/offline_launch_task.h"

namespace gert {
class GertMemBlock;

enum class AttachStreamSyncMode : uint32_t {
  kSyncWithMainStream = 0U,
};

class OfflineLaunchContext : public ExtendedKernelContext {
 public:
  WorkspaceAddr MallocWorkSpace(size_t size);
  uint32_t GetStreamId() const;
  // Reserved for future multi-stream offline launch. Current OMC task generation rejects attached streams.
  uint32_t RequestAttachedStream(AttachStreamSyncMode sync_mode);
  size_t GetAttachedStreamNum() const;
  uint32_t GetAttachedStream(size_t index) const;
  ge::graphStatus AddLaunch(OfflineLaunchTask &&task);

  const Tensor *GetInputTensor(size_t index) const {
    const auto additional_input_start = GetAdditionalInputStartIndex();
    if ((additional_input_start < 0) || (index >= static_cast<size_t>(additional_input_start))) {
      return nullptr;
    }
    return GetInputPointer<Tensor>(index);
  }

  const Tensor *GetOutputTensor(size_t index) const {
    const auto compute_node_info = GetComputeNodeInfo();
    if (compute_node_info == nullptr) {
      return nullptr;
    }
    if (index >= compute_node_info->GetOutputsNum()) {
      return nullptr;
    }
    return GetOutputPointer<Tensor>(index);
  }

  const Tensor *GetRequiredInputTensor(size_t ir_index) const {
    return GetDynamicInputPointer<Tensor>(ir_index, 0);
  }

  const Tensor *GetOptionalInputTensor(size_t ir_index) const {
    return GetDynamicInputPointer<Tensor>(ir_index, 0);
  }

  const Tensor *GetDynamicInputTensor(size_t ir_index, size_t relative_index) const {
    return GetDynamicInputPointer<Tensor>(ir_index, relative_index);
  }

  const Tensor *GetRequiredOutputTensor(size_t ir_index) const {
    const auto ins_info = GetIrOutputInstanceInfo(ir_index);
    if (ins_info == nullptr) {
      return nullptr;
    }
    if (ins_info->GetInstanceNum() == 0U) {
      return nullptr;
    }
    return GetOutputPointer<Tensor>(ins_info->GetInstanceStart());
  }

  const Tensor *GetDynamicOutputTensor(size_t ir_index, size_t relative_index) const {
    const auto ins_info = GetIrOutputInstanceInfo(ir_index);
    if (ins_info == nullptr) {
      return nullptr;
    }
    if (ins_info->GetInstanceNum() <= relative_index) {
      return nullptr;
    }
    return GetOutputPointer<Tensor>(ins_info->GetInstanceStart() + relative_index);
  }

  enum class AdditionalInputIndex : uint32_t {
    kWorkspaceAllocator = 0U,
    kStreamId,
    kNum
  };

  enum class AdditionalOutputIndex : uint32_t {
    kWorkSpace = 0U,
    kLaunchTasks,
    kAttachedStreams,
    kNum
  };

 protected:
  int64_t GetAdditionalInputStartIndex() const {
    const auto compute_node_info = GetComputeNodeInfo();
    if (compute_node_info == nullptr) {
      return -1;
    }
    return compute_node_info->GetInputsNum();
  }

  int64_t GetAdditionalOutputStartIndex() const {
    const auto compute_node_info = GetComputeNodeInfo();
    if (compute_node_info == nullptr) {
      return -1;
    }
    return compute_node_info->GetOutputsNum();
  }
};

static_assert(std::is_standard_layout<OfflineLaunchContext>::value,
              "OfflineLaunchContext must be standard layout");
static_assert(sizeof(OfflineLaunchContext) == sizeof(ExtendedKernelContext),
              "OfflineLaunchContext must not add member variables");
}  // namespace gert

#endif  // METADEF_CXX_INC_EXE_GRAPH_RUNTIME_OFFLINE_LAUNCH_CONTEXT_H_
