/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_TASK_INFO_GE_SINK_OP_KERNEL_LAUNCHER_H_
#define GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_TASK_INFO_GE_SINK_OP_KERNEL_LAUNCHER_H_

#include "exe_graph/runtime/kernel_launcher.h"
#include "exe_graph/runtime/annotated_kernel_args.h"

namespace ge {
class CustomTaskInfo;

class SinkOpKernelLauncher : public gert::KernelLauncher {
 public:
  explicit SinkOpKernelLauncher(CustomTaskInfo *task_info);
  ~SinkOpKernelLauncher() override = default;

  ge::graphStatus Launch(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                           gert::AnnotatedKernelArgs &args,
                           gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream) override;

  ge::graphStatus Launch(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                           const gert::KernelArgs &args,
                           gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream) override;

 private:
  CustomTaskInfo *task_info_;
};

}  // namespace ge

#endif  // GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_TASK_INFO_GE_SINK_OP_KERNEL_LAUNCHER_H_