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
#include "graph/load/model_manager/task_info/ge/sink_op_args_handler.h"
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "exe_graph/runtime/annotated_kernel_args.h"
#include "exe_graph/runtime/kernel_args.h"
#include "ffts_plus_proto_tools.h"

namespace ge {

class UtestSinkOpArgsHandler : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}
};

TEST_F(UtestSinkOpArgsHandler, Constructor_Success) {
  CustomTaskInfo task_info;
  SinkOpArgsHandler handler(&task_info);
}

TEST_F(UtestSinkOpArgsHandler, GetKernelArgs_NullTaskInfo_ReturnsEmptyVector) {
  SinkOpArgsHandler handler(nullptr);
  
  const auto& host_args = handler.GetKernelArgs(gert::Placement::kPlacementHost);
  EXPECT_EQ(host_args.size(), 0U);
  
  const auto& device_args = handler.GetKernelArgs(gert::Placement::kPlacementDevice);
  EXPECT_EQ(device_args.size(), 0U);
}

}  // namespace ge