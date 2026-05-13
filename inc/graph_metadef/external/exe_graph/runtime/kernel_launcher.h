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
using aclrtFuncHandle = void *;
using rtStream = void *;

enum Placement {
  kPlacementHost = 0,
  kPlacementDevice = 1,
  kPlacementEnd,
};

struct KernelArgs {
  void *args_buf;
  size_t args_size;
  Placement placement;
};

struct ArgsMemoryInfo {
  void *host_addr;
  size_t args_size;
  void *device_addr;
};

class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;

  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                                  const void *args_buffer, size_t args_size,
                                  rtStream stream) = 0;
};

}  // namespace gert

#endif  // METADEF_INC_EXE_GRAPH_RUNTIME_KERNEL_LAUNCHER_H_