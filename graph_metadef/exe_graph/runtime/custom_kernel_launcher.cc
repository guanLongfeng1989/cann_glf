/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/custom_kernel_launcher.h"
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "common/ge_common/util.h"

namespace ge {

SinkOpKernelLauncher::SinkOpKernelLauncher(CustomTaskInfo *task_info)
    : task_info_(task_info) {}

ge::graphStatus SinkOpKernelLauncher::Launch(void *func,
                                               uint32_t block_dim,
                                               const void *args_buffer,
                                               size_t args_size,
                                               void *stream) {
  if (task_info_ == nullptr) {
    return ge::PARAM_INVALID;
  }
  return task_info_->DoLaunchKernel(func, block_dim, args_buffer, args_size, stream);
}

}  // namespace ge