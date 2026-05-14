/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_INC_EXE_GRAPH_RUNTIME_KERNEL_LAUNCHER_H_
#define METADEF_INC_EXE_GRAPH_RUNTIME_KERNEL_LAUNCHER_H_

#include <cstddef>
#include "graph/ge_error_codes.h"

namespace gert {

class AnnotatedKernelArgs;

/// Specifies memory placement for kernel arguments
enum class Placement {
  kPlacementHost = 0,
  kPlacementDevice = 1,
  kPlacementEnd,
};

/// Kernel launch arguments with memory placement info
struct KernelArgs {
  void *args_buf;       ///< Pointer to argument buffer
  size_t args_size;     ///< Size of argument buffer in bytes
  Placement placement;  ///< Memory placement (host or device)
};

/// Memory info for kernel arguments (host and device addresses)
struct ArgsMemoryInfo {
  void *host_addr;    ///< Host address of arguments
  size_t args_size;   ///< Size of arguments in bytes
  void *device_addr;  ///< Device address of arguments
};

/// Abstract interface for launching compute kernels
class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;

  /// Launch kernel with AnnotatedKernelArgs (Mode A)
  virtual ge::graphStatus Launch(void *func, uint32_t block_dim,
                                  AnnotatedKernelArgs &args, void *stream) = 0;

  /// Launch kernel with KernelArgs (Mode B)
  virtual ge::graphStatus Launch(void *func, uint32_t block_dim,
                                  const KernelArgs &args, void *stream) = 0;
};

}  // namespace gert

#endif  // METADEF_INC_EXE_GRAPH_RUNTIME_KERNEL_LAUNCHER_H_