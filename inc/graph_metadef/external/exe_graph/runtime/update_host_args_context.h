/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_
#define METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_

#include "exe_graph/runtime/eager_op_execution_context.h"
#include "exe_graph/runtime/kernel_launcher.h"

namespace gert {
/**
 * UpdateHostArgsContext: Context for Mode B operators' UpdateHostArgs callback
 * 
 * Inherits EagerOpExecutionContext, provides 6 new inline interfaces for operators to:
 * - Get updated I/O addresses
 * - Access host args buffer for writing refresh content
 * 
 * POD constraint: sizeof(UpdateHostArgsContext) == sizeof(EagerOpExecutionContext)
 * (no new member variables, all functionality via inheritance + inline methods)
 */
class UpdateHostArgsContext : public EagerOpExecutionContext {
 public:
  /**
   * GetInputTensorAddr: Get updated input tensor address
   * @param io_index Input index in operator's I/O layout
   * @return Address value (uintptr_t), returns 0 if out-of-bounds
   * 
   * Usage: Operator calls this to get the latest input address after framework refresh
   */
  inline uintptr_t GetInputTensorAddr(size_t io_index) const {
    auto* tensor = GetInputTensor(io_index);
    return tensor ? reinterpret_cast<uintptr_t>(tensor->GetAddr()) : 0;
  }
  
  /**
   * GetOutputTensorAddr: Get updated output tensor address
   * @param io_index Output index in operator's I/O layout
   * @return Address value (uintptr_t), returns 0 if out-of-bounds
   * 
   * Usage: Operator calls this to get the latest output address after framework refresh
   */
  inline uintptr_t GetOutputTensorAddr(size_t io_index) const {
    auto* tensor = GetOutputTensor(io_index);
    return tensor ? reinterpret_cast<uintptr_t>(tensor->GetAddr()) : 0;
  }
  
  /**
   * GetWorkspaceAddr: Get workspace address (fixed, not refreshed)
   * @return Address value (uintptr_t), returns 0 if unavailable
   * 
   * Note: Workspace address is fixed during execution, passed via AdditionalOutput::kWorkSpace
   */
  uintptr_t GetWorkspaceAddr() const;
  
  /**
   * GetHostArgsBuffer: Get host args buffer pointer for writing refresh content
   * @return Buffer pointer (void*), returns nullptr if out-of-bounds or unavailable
   * 
   * Usage: Operator writes refresh content (addresses, parameters, etc.) to this buffer
   * Lifecycle: Managed by VaPoolManager, operator should NOT save pointer across executions
   */
  inline void* GetHostArgsBuffer() const {
    auto additional_input_start = GetAdditionalInputStartIndex();
    if (additional_input_start < 0) {
      return nullptr;
    }
    auto *args_info = GetInputValue<ArgsMemoryInfo*>(static_cast<size_t>(additional_input_start) +
                                                       static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
    return args_info != nullptr ? args_info->host_addr : nullptr;
  }
  
  /**
   * GetHostArgsSize: Get host args buffer size
   * @return Buffer size (size_t), returns 0 if unavailable
   * 
   * Usage: Operator checks buffer size before writing to prevent overflow
   */
  inline size_t GetHostArgsSize() const {
    auto additional_input_start = GetAdditionalInputStartIndex();
    if (additional_input_start < 0) {
      return 0;
    }
    auto *args_info = GetInputValue<ArgsMemoryInfo*>(static_cast<size_t>(additional_input_start) +
                                                       static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
    return args_info != nullptr ? args_info->args_size : 0;
  }
  
  /**
   * GetDeviceArgs: Get device args pointer (destination of H2D copy)
   * @return Device pointer (void*), returns nullptr if unavailable
   * 
   * Note: Framework will perform H2D copy from host_args_buffer to device_args after UpdateHostArgs returns
   */
  inline void* GetDeviceArgs() const {
    auto additional_input_start = GetAdditionalInputStartIndex();
    if (additional_input_start < 0) {
      return nullptr;
    }
    auto *args_info = GetInputValue<ArgsMemoryInfo*>(static_cast<size_t>(additional_input_start) +
                                                       static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
    return args_info != nullptr ? args_info->device_addr : nullptr;
  }
};

// POD constraint: Ensure no new member variables
static_assert(std::is_standard_layout<UpdateHostArgsContext>::value,
              "UpdateHostArgsContext must be standard layout");
static_assert(sizeof(UpdateHostArgsContext) == sizeof(EagerOpExecutionContext),
              "POD constraint violated: UpdateHostArgsContext must not add member variables");
}  // namespace gert

#endif  // METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_