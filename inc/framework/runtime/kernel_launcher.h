/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_INC_FRAMEWORK_RUNTIME_KERNEL_LAUNCHER_H_
#define GE_INC_FRAMEWORK_RUNTIME_KERNEL_LAUNCHER_H_

#include <cstdint>
#include "exe_graph/runtime/kernel_args.h"
#include "exe_graph/runtime/annotated_kernel_args.h"
#include "graph/ge_error_codes.h"

namespace gert {

using aclrtFuncHandle = void *;
using aclrtLaunchKernelCfg = void;
using rtStream = void *;

/// Abstract interface for launching compute kernels
class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;

  /// Launch kernel with AnnotatedKernelArgs (Mode A)
  virtual ge::graphStatus Launch(aclrtFuncHandle func_handle, uint32_t num_blocks,
                                  AnnotatedKernelArgs &args,
                                  aclrtLaunchKernelCfg *cfg, rtStream stream) = 0;

  /// Launch kernel with KernelArgs (Mode B)
  virtual ge::graphStatus Launch(aclrtFuncHandle func_handle, uint32_t num_blocks,
                                  const KernelArgs &args,
                                  aclrtLaunchKernelCfg *cfg, rtStream stream) = 0;
};

}  // namespace gert

#endif  // GE_INC_FRAMEWORK_RUNTIME_KERNEL_LAUNCHER_H_