/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/load/model_manager/task_info/ge/custom_kernel_launcher.h"
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "exe_graph/runtime/annotated_kernel_args_impl.h"
#include "common/ge_common/util.h"

namespace ge {

SinkOpKernelLauncher::SinkOpKernelLauncher(CustomTaskInfo *task_info)
    : task_info_(task_info) {}

ge::graphStatus SinkOpKernelLauncher::Launch(void *func,
                                               uint32_t block_dim,
                                               gert::AnnotatedKernelArgs &args,
                                               void *stream) {
  GE_ASSERT_NOTNULL(task_info_);
  GE_ASSERT_NOTNULL(args.impl_);
  auto *impl = reinterpret_cast<gert::AnnotatedKernelArgsImpl *>(args.impl_);
  GE_ASSERT_NOTNULL(impl);
  GE_ASSERT_NOTNULL(impl->buffer.data());
  GE_ASSERT_TRUE(impl->buffer.size() > 0U);
  return task_info_->DoLaunchKernel(func, block_dim, impl->buffer.data(),
                                    impl->buffer.size(), stream);
}

ge::graphStatus SinkOpKernelLauncher::Launch(void *func,
                                               uint32_t block_dim,
                                               const gert::KernelArgs &args,
                                               void *stream) {
  GE_ASSERT_NOTNULL(task_info_);
  GE_ASSERT_NOTNULL(args.args_buf);
  GE_ASSERT_TRUE(args.args_size > 0U);
  return task_info_->DoLaunchKernel(func, block_dim, args.args_buf,
                                    args.args_size, stream);
}

}  // namespace ge