/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_ARGS_CONTEXT_H_
#define METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_ARGS_CONTEXT_H_

#include <deque>
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "exe_graph/runtime/kernel_args.h"

namespace gert {
/**
 * UpdateArgsContext: Context for Mode B operators' UpdateHostArgs callback
 * 
 * Inherits EagerOpExecutionContext, provides interfaces for operators to:
 * - Get input/output tensors (inherited from EagerOpExecutionContext)
 * - Get workspace addresses
 * - Get kernel args buffer for writing refresh content
 * 
 * POD constraint: sizeof(UpdateArgsContext) == sizeof(EagerOpExecutionContext)
 * (no new member variables, all functionality via inheritance + inline methods)
 */
class UpdateArgsContext : public EagerOpExecutionContext {
 public:
/**
    * GetKernelArgs: Get kernel args buffer for specified placement
    * @param placement Memory placement (kPlacementHost for host buffer, kPlacementDevice for device buffer)
    * @return Pointer to vector of KernelArgs, nullptr on failure
    * 
    * Usage: 
    * - Operator calls GetKernelArgs(kPlacementHost) to get host buffer for writing
    * - Operator calls GetKernelArgs(kPlacementDevice) to get device buffer address (H2D destination)
    * - host_args[i].args_data is host memory, device_args[i].args_data is device memory
    * - host_args[i].args_size == device_args[i].args_size
    */
  const std::deque<KernelArgs>* GetKernelArgs(Placement placement) const;
  
  /**
    * GetWorkspaceAddr: Get all workspace addresses
    * @return Pointer to vector of workspace addresses (uintptr_t), nullptr on failure
    * 
    * Note: Workspace addresses are fixed during execution, passed via AdditionalOutput::kWorkSpaceRawAddr
    */
  const std::vector<uintptr_t>* GetWorkspaceAddr() const;
};

// POD constraint: Ensure no new member variables
static_assert(std::is_standard_layout<UpdateArgsContext>::value,
              "UpdateArgsContext must be standard layout");
static_assert(sizeof(UpdateArgsContext) == sizeof(EagerOpExecutionContext),
              "POD constraint violated: UpdateArgsContext must not add member variables");
}  // namespace gert

#endif  // METADEF_CXX_INC_EXE_GRAPH_RUNTIME_UPDATE_ARGS_CONTEXT_H_
