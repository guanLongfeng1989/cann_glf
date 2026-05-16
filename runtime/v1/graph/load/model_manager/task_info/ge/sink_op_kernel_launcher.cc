/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/load/model_manager/task_info/ge/sink_op_kernel_launcher.h"
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "common/ge_common/util.h"

namespace ge {

SinkOpKernelLauncher::SinkOpKernelLauncher(CustomTaskInfo *task_info)
    : task_info_(task_info) {}

ge::graphStatus SinkOpKernelLauncher::Launch(gert::aclrtFuncHandle func_handle,
                                                uint32_t num_blocks,
                                                gert::AnnotatedKernelArgs &args,
                                                gert::aclrtLaunchKernelCfg *cfg,
                                                gert::rtStream stream) {
  GE_ASSERT_NOTNULL(task_info_);
  return task_info_->DoLaunchKernel(func_handle, num_blocks, args, cfg, stream);
}

ge::graphStatus SinkOpKernelLauncher::Launch(gert::aclrtFuncHandle func_handle,
                                                uint32_t num_blocks,
                                                const gert::KernelArgs &args,
                                                gert::aclrtLaunchKernelCfg *cfg,
                                                gert::rtStream stream) {
  GE_ASSERT_NOTNULL(task_info_);
  GE_ASSERT_NOTNULL(args.args_data);
  GE_ASSERT_TRUE(args.args_size > 0U);
  return task_info_->DoLaunchKernel(func_handle, num_blocks, args, cfg, stream);
}

}  // namespace ge