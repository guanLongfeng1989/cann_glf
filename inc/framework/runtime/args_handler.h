/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may obtain a copy of the License at:
 * https://www.huawei.com/en/product/cann/open-source/license
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_INC_FRAMEWORK_RUNTIME_ARGS_HANDLER_H_
#define GE_INC_FRAMEWORK_RUNTIME_ARGS_HANDLER_H_

#include <vector>
#include "exe_graph/runtime/kernel_args.h"
#include "exe_graph/runtime/annotated_kernel_args.h"
#include "exe_graph/runtime/placement.h"

namespace gert {

/// Abstract interface for managing args memory (VA allocation + H2D copy)
/// Operator calls MallocAndSetDevArgs to get device args, then calls aclrtLaunchKernelV2 itself
class ArgsHandler {
 public:
  virtual ~ArgsHandler() = default;

  /// Mode A: Allocate args for AnnotatedKernelArgs (framework records slot info)
  /// @param args AnnotatedKernelArgs instance
  /// @return Reference to device KernelArgs (VA address)
  virtual KernelArgs& MallocAndSetDevArgs(AnnotatedKernelArgs &args) = 0;

  /// Mode B: Allocate args for void* buffer (operator manages args content)
  /// @param host_args Host args buffer pointer
  /// @param args_size Args buffer size in bytes
  /// @return Reference to device KernelArgs (VA address)
  virtual KernelArgs& MallocAndSetDevArgs(void *host_args, size_t args_size) = 0;

  /// Get all KernelArgs (for UpdateHostArgs)
  /// @param placement kPlacementHost or kPlacementDevice
  /// @return Reference to vector of KernelArgs (supports multiple malloc)
  virtual const std::vector<KernelArgs>& GetKernelArgs(Placement placement) const = 0;
};

}  // namespace gert

#endif  // GE_INC_FRAMEWORK_RUNTIME_ARGS_HANDLER_H_