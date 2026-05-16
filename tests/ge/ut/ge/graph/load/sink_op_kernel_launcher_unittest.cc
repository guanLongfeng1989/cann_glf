/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You can not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "graph/load/model_manager/task_info/ge/sink_op_kernel_launcher.h"
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "exe_graph/runtime/annotated_kernel_args.h"
#include "exe_graph/runtime/kernel_args.h"
#include "ffts_plus_proto_tools.h"

namespace ge {

class UtestSinkOpKernelLauncher : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}
};

TEST_F(UtestSinkOpKernelLauncher, Constructor_Success) {
  CustomTaskInfo task_info;
  SinkOpKernelLauncher launcher(&task_info);
}

TEST_F(UtestSinkOpKernelLauncher, Launch_ModeA_NullTaskInfo_ReturnsError) {
  SinkOpKernelLauncher launcher(nullptr);
  
  gert::AnnotatedKernelArgs args;
  gert::aclrtFuncHandle func_handle = nullptr;
  uint32_t num_blocks = 1U;
  gert::aclrtLaunchKernelCfg *cfg = nullptr;
  gert::rtStream stream = nullptr;
  
  graphStatus ret = launcher.Launch(func_handle, num_blocks, args, cfg, stream);
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

TEST_F(UtestSinkOpKernelLauncher, Launch_ModeB_NullTaskInfo_ReturnsError) {
  SinkOpKernelLauncher launcher(nullptr);
  
  gert::KernelArgs args;
  gert::aclrtFuncHandle func_handle = nullptr;
  uint32_t num_blocks = 1U;
  gert::aclrtLaunchKernelCfg *cfg = nullptr;
  gert::rtStream stream = nullptr;
  
  graphStatus ret = launcher.Launch(func_handle, num_blocks, args, cfg, stream);
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

TEST_F(UtestSinkOpKernelLauncher, Launch_ModeB_NullArgsData_ReturnsError) {
  CustomTaskInfo task_info;
  SinkOpKernelLauncher launcher(&task_info);
  
  gert::KernelArgs args;
  args.args_data = nullptr;
  args.args_size = 0U;
  
  gert::aclrtFuncHandle func_handle = nullptr;
  uint32_t num_blocks = 1U;
  gert::aclrtLaunchKernelCfg *cfg = nullptr;
  gert::rtStream stream = nullptr;
  
  graphStatus ret = launcher.Launch(func_handle, num_blocks, args, cfg, stream);
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

TEST_F(UtestSinkOpKernelLauncher, Launch_ModeB_ZeroArgsSize_ReturnsError) {
  CustomTaskInfo task_info;
  SinkOpKernelLauncher launcher(&task_info);
  
  gert::KernelArgs args;
  args.args_data = reinterpret_cast<void*>(0x1234);
  args.args_size = 0U;
  
  gert::aclrtFuncHandle func_handle = nullptr;
  uint32_t num_blocks = 1U;
  gert::aclrtLaunchKernelCfg *cfg = nullptr;
  gert::rtStream stream = nullptr;
  
  graphStatus ret = launcher.Launch(func_handle, num_blocks, args, cfg, stream);
  EXPECT_NE(ret, GRAPH_SUCCESS);
}

}  // namespace ge