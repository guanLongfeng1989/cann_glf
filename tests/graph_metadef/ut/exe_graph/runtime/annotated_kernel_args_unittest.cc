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
#include "exe_graph/runtime/annotated_kernel_args.h"

namespace gert {
namespace {

class UtestAnnotatedKernelArgs : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(UtestAnnotatedKernelArgs, ConstructorWithInputAddr_Success) {
  void* input_addr = reinterpret_cast<void*>(0x12345678ULL);
  AnnotatedKernelArgs args(InputAddr{0, input_addr});
  
  const auto& slot_descs = args.GetSlotDescs();
  ASSERT_EQ(slot_descs.size(), 1UL);
  EXPECT_EQ(slot_descs[0].type, ArgSlotType::INPUT);
  EXPECT_EQ(slot_descs[0].io_index, 0UL);
  EXPECT_EQ(slot_descs[0].byte_offset, 0UL);
}

TEST_F(UtestAnnotatedKernelArgs, ConstructorWithOutputAddr_Success) {
  void* output_addr = reinterpret_cast<void*>(0x87654321ULL);
  AnnotatedKernelArgs args(OutputAddr{0, output_addr});
  
  const auto& slot_descs = args.GetSlotDescs();
  ASSERT_EQ(slot_descs.size(), 1UL);
  EXPECT_EQ(slot_descs[0].type, ArgSlotType::OUTPUT);
  EXPECT_EQ(slot_descs[0].io_index, 0UL);
  EXPECT_EQ(slot_descs[0].byte_offset, 0UL);
}

TEST_F(UtestAnnotatedKernelArgs, ConstructorWithWorkspaceAddr_Success) {
  void* workspace_addr = reinterpret_cast<void*>(0xAAAA0000ULL);
  AnnotatedKernelArgs args(WorkspaceAddr{0, workspace_addr});
  
  const auto& slot_descs = args.GetSlotDescs();
  ASSERT_EQ(slot_descs.size(), 1UL);
  EXPECT_EQ(slot_descs[0].type, ArgSlotType::WORKSPACE);
  EXPECT_EQ(slot_descs[0].io_index, 0UL);
  EXPECT_EQ(slot_descs[0].byte_offset, 0UL);
}

TEST_F(UtestAnnotatedKernelArgs, ConstructorWithMixedTypes_Success) {
  void* input_addr0 = reinterpret_cast<void*>(0x11111111ULL);
  void* input_addr1 = reinterpret_cast<void*>(0x22222222ULL);
  void* output_addr0 = reinterpret_cast<void*>(0x33333333ULL);
  void* workspace_addr0 = reinterpret_cast<void*>(0x44444444ULL);
  int32_t param = 100;
  
  AnnotatedKernelArgs args(InputAddr{0, input_addr0},
                            InputAddr{1, input_addr1},
                            OutputAddr{0, output_addr0},
                            WorkspaceAddr{0, workspace_addr0},
                            param);
  
  const auto& slot_descs = args.GetSlotDescs();
  ASSERT_EQ(slot_descs.size(), 4UL);
  
  EXPECT_EQ(slot_descs[0].type, ArgSlotType::INPUT);
  EXPECT_EQ(slot_descs[0].io_index, 0UL);
  EXPECT_EQ(slot_descs[0].byte_offset, 0UL);
  
  EXPECT_EQ(slot_descs[1].type, ArgSlotType::INPUT);
  EXPECT_EQ(slot_descs[1].io_index, 1UL);
  EXPECT_EQ(slot_descs[1].byte_offset, sizeof(void*));
  
  EXPECT_EQ(slot_descs[2].type, ArgSlotType::OUTPUT);
  EXPECT_EQ(slot_descs[2].io_index, 0UL);
  EXPECT_EQ(slot_descs[2].byte_offset, 2UL * sizeof(void*));
  
  EXPECT_EQ(slot_descs[3].type, ArgSlotType::WORKSPACE);
  EXPECT_EQ(slot_descs[3].io_index, 0UL);
  EXPECT_EQ(slot_descs[3].byte_offset, 3UL * sizeof(void*));
}

TEST_F(UtestAnnotatedKernelArgs, MoveConstructor_Success) {
  void* input_addr = reinterpret_cast<void*>(0x12345678ULL);
  AnnotatedKernelArgs original(InputAddr{0, input_addr});
  
  AnnotatedKernelArgs moved(std::move(original));
  
  const auto& slot_descs = moved.GetSlotDescs();
  ASSERT_EQ(slot_descs.size(), 1UL);
  EXPECT_EQ(slot_descs[0].type, ArgSlotType::INPUT);
  EXPECT_EQ(slot_descs[0].io_index, 0UL);
}

TEST_F(UtestAnnotatedKernelArgs, MoveAssignment_Success) {
  void* input_addr1 = reinterpret_cast<void*>(0x12345678ULL);
  AnnotatedKernelArgs args1(InputAddr{0, input_addr1});
  
  void* input_addr2 = reinterpret_cast<void*>(0x87654321ULL);
  AnnotatedKernelArgs args2(InputAddr{1, input_addr2});
  
  args2 = std::move(args1);
  
  const auto& slot_descs = args2.GetSlotDescs();
  ASSERT_EQ(slot_descs.size(), 1UL);
  EXPECT_EQ(slot_descs[0].type, ArgSlotType::INPUT);
  EXPECT_EQ(slot_descs[0].io_index, 0UL);
}

TEST_F(UtestAnnotatedKernelArgs, EmptyConstructor_NoSlots) {
  AnnotatedKernelArgs args;
  
  const auto& slot_descs = args.GetSlotDescs();
  EXPECT_EQ(slot_descs.size(), 0UL);
}

TEST_F(UtestAnnotatedKernelArgs, ByteOffsetAccumulation) {
  void* addr1 = reinterpret_cast<void*>(0x11111111ULL);
  void* addr2 = reinterpret_cast<void*>(0x22222222ULL);
  void* addr3 = reinterpret_cast<void*>(0x33333333ULL);
  int32_t param1 = 100;
  int64_t param2 = 200;
  
  AnnotatedKernelArgs args(InputAddr{0, addr1},
                            param1,
                            OutputAddr{0, addr2},
                            param2,
                            WorkspaceAddr{0, addr3});
  
  const auto& slot_descs = args.GetSlotDescs();
  ASSERT_EQ(slot_descs.size(), 3UL);
  
  EXPECT_EQ(slot_descs[0].byte_offset, 0UL);
  EXPECT_EQ(slot_descs[1].byte_offset, sizeof(void*) + sizeof(int32_t));
  EXPECT_EQ(slot_descs[2].byte_offset, 2UL * sizeof(void*) + sizeof(int32_t) + sizeof(int64_t));
}

}  // namespace
}  // namespace gert