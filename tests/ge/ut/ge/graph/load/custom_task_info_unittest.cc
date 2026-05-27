/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "graph/load/model_manager/sink_only_allocator.h"
#include "graph/load/model_manager/memory_block_manager.h"
#include "depends/ascendcl/src/ascendcl_stub.h"

namespace ge {
class CustomTaskInfoUT : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() { AclRuntimeStub::GetInstance()->SetErrorResultApiName(""); }
};

TEST_F(CustomTaskInfoUT, Release_ResetSinkOnlyAllocator) {
  CustomTaskInfo task_info;
  auto allocator = std::make_shared<gert::memory::SinkOnlyAllocator>();
  auto mem_block_manager = std::make_shared<ge::MemoryBlockManager>(0);
  allocator->SetAllocator(mem_block_manager);
  task_info.sink_only_allocator_ = allocator;
  ASSERT_NE(task_info.sink_only_allocator_, nullptr);

  ASSERT_EQ(task_info.Release(), SUCCESS);
  ASSERT_EQ(task_info.sink_only_allocator_, nullptr);
  mem_block_manager->Release();
}

TEST_F(CustomTaskInfoUT, Release_NullSinkOnlyAllocator) {
  CustomTaskInfo task_info;
  ASSERT_EQ(task_info.sink_only_allocator_, nullptr);

  ASSERT_EQ(task_info.Release(), SUCCESS);
  ASSERT_EQ(task_info.sink_only_allocator_, nullptr);
}

TEST_F(CustomTaskInfoUT, Release_AclrtGetCurrentContextFailStillSuccess) {
  CustomTaskInfo task_info;
  auto allocator = std::make_shared<gert::memory::SinkOnlyAllocator>();
  auto mem_block_manager = std::make_shared<ge::MemoryBlockManager>(0);
  allocator->SetAllocator(mem_block_manager);
  task_info.sink_only_allocator_ = allocator;

  AclRuntimeStub::GetInstance()->SetErrorResultApiName("aclrtGetCurrentContext");
  ASSERT_EQ(task_info.Release(), SUCCESS);
  ASSERT_EQ(task_info.sink_only_allocator_, nullptr);
  mem_block_manager->Release();
}
}  // namespace ge