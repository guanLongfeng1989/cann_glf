/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/annotated_kernel_args.h"
#include "exe_graph/runtime/offline_launch_task.h"

#include <cstring>
#include <limits>
#include <gtest/gtest.h>
#include "graph/utils/args_format_desc_utils.h"

namespace gert {
namespace {
AnnotatedKernelArgs MakeValidArgs() {
  return AnnotatedKernelArgs(InputAddr{0U, reinterpret_cast<void *>(0x1000U)});
}

TEST(OfflineLaunchTaskUT, BuilderBuildsValidTaskAndCopiesKernelBin) {
  const uint8_t bin[] = {0x11U, 0x22U, 0x33U, 0x44U};
  AnnotatedKernelArgs args(InputAddr{0U, reinterpret_cast<void *>(0x1000U)}, OutputAddr{0U, reinterpret_cast<void *>(0x2000U)},
                           uint64_t{7U});

  auto task = OfflineLaunchTask::CreateBuilder()
                  .SetKernel("offline_kernel", bin, sizeof(bin))
                  .SetBlockDim(8U)
                  .SetStreamId(3U)
                  .SetArgs(std::move(args))
                  .Build();

  EXPECT_EQ(task.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_STREQ(task.GetKernelName(), "offline_kernel");
  EXPECT_EQ(task.GetBlockDim(), 8U);
  EXPECT_EQ(task.GetStreamId(), 3U);
  ASSERT_EQ(task.GetKernelBinSize(), sizeof(bin));
  ASSERT_NE(task.GetKernelBinData(), nullptr);
  EXPECT_EQ(std::memcmp(task.GetKernelBinData(), bin, sizeof(bin)), 0);

  ASSERT_EQ(task.GetArgsSize(), 24U);
  ASSERT_NE(task.GetArgsData(), nullptr);
  ASSERT_EQ(task.GetArgDescCount(), 3U);
  ASSERT_NE(task.GetArgDescs(), nullptr);
  EXPECT_EQ(task.GetArgDescs()[0].addr_type, ge::AddrType::INPUT);
  EXPECT_EQ(task.GetArgDescs()[1].addr_type, ge::AddrType::OUTPUT);
  EXPECT_EQ(task.GetArgDescs()[2].addr_type, ge::AddrType::CUSTOM_VALUE);
}

TEST(OfflineLaunchTaskUT, BuilderRejectsInvalidTask) {
  const uint8_t bin[] = {0x11U};
  AnnotatedKernelArgs empty_args;

  auto no_kernel = OfflineLaunchTask::CreateBuilder().SetBlockDim(8U).SetArgs(MakeValidArgs()).Build();
  EXPECT_NE(no_kernel.GetStatus(), ge::GRAPH_SUCCESS);

  auto empty_kernel_name = OfflineLaunchTask::CreateBuilder()
                               .SetKernel("", bin, sizeof(bin))
                               .SetBlockDim(8U)
                               .SetArgs(MakeValidArgs())
                               .Build();
  EXPECT_NE(empty_kernel_name.GetStatus(), ge::GRAPH_SUCCESS);

  auto zero_block = OfflineLaunchTask::CreateBuilder()
                        .SetKernel("offline_kernel", bin, sizeof(bin))
                        .SetBlockDim(0U)
                        .SetArgs(MakeValidArgs())
                        .Build();
  EXPECT_NE(zero_block.GetStatus(), ge::GRAPH_SUCCESS);

  auto empty_args_task = OfflineLaunchTask::CreateBuilder()
                             .SetKernel("offline_kernel", bin, sizeof(bin))
                             .SetBlockDim(8U)
                             .SetArgs(std::move(empty_args))
                             .Build();
  EXPECT_NE(empty_args_task.GetStatus(), ge::GRAPH_SUCCESS);
}

TEST(OfflineLaunchTaskUT, BuilderAcceptsMultipleWorkspaceIndexes) {
  const uint8_t bin[] = {0x11U};
  AnnotatedKernelArgs args(WorkspaceAddr{0U, reinterpret_cast<void *>(0x1000U)},
                           WorkspaceAddr{1U, reinterpret_cast<void *>(0x2000U)});

  auto task = OfflineLaunchTask::CreateBuilder()
                  .SetKernel("offline_kernel", bin, sizeof(bin))
                  .SetBlockDim(8U)
                  .SetArgs(std::move(args))
                  .Build();

  EXPECT_EQ(task.GetStatus(), ge::GRAPH_SUCCESS);
  ASSERT_EQ(task.GetArgDescCount(), 2U);
  ASSERT_NE(task.GetArgDescs(), nullptr);
  EXPECT_EQ(task.GetArgDescs()[0].addr_type, ge::AddrType::WORKSPACE);
  EXPECT_EQ(task.GetArgDescs()[0].ir_idx, 0);
  EXPECT_EQ(task.GetArgDescs()[1].addr_type, ge::AddrType::WORKSPACE);
  EXPECT_EQ(task.GetArgDescs()[1].ir_idx, 1);
}

TEST(OfflineLaunchTaskUT, AnnotatedKernelArgsCopiesAndMovesArgDescriptors) {
  const uint8_t bin[] = {0x11U};
  constexpr uint64_t kCustomValue = 0x1122334455667788UL;
  AnnotatedKernelArgs base_args(InputAddr{0U, reinterpret_cast<void *>(0x1000U)}, kCustomValue);
  AnnotatedKernelArgs copied_args(base_args);
  AnnotatedKernelArgs moved_args(std::move(copied_args));

  auto task = OfflineLaunchTask::CreateBuilder()
                  .SetKernel("offline_kernel", bin, sizeof(bin))
                  .SetBlockDim(8U)
                  .SetArgs(std::move(moved_args))
                  .Build();

  EXPECT_EQ(task.GetStatus(), ge::GRAPH_SUCCESS);
  ASSERT_EQ(task.GetArgDescCount(), 2U);
  ASSERT_NE(task.GetArgDescs(), nullptr);
  EXPECT_EQ(task.GetArgDescs()[0].addr_type, ge::AddrType::INPUT);
  EXPECT_EQ(task.GetArgDescs()[0].ir_idx, 0);
  EXPECT_EQ(task.GetArgDescs()[1].addr_type, ge::AddrType::CUSTOM_VALUE);
  uint64_t custom_value = 0U;
  (void)std::memcpy(&custom_value, task.GetArgDescs()[1].reserved, sizeof(custom_value));
  EXPECT_EQ(custom_value, kCustomValue);
  ASSERT_EQ(task.GetArgsSize(), 16U);
  ASSERT_NE(task.GetArgsData(), nullptr);
  uint64_t args_value = 0U;
  (void)std::memcpy(&args_value, task.GetArgsData() + sizeof(uint64_t), sizeof(args_value));
  EXPECT_EQ(args_value, kCustomValue);
}

TEST(OfflineLaunchTaskUT, AnnotatedKernelArgsRejectsInvalidIrIndex) {
  const uint8_t bin[] = {0x11U};
  AnnotatedKernelArgs args(InputAddr{static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1U,
                                    reinterpret_cast<void *>(0x1000U)});

  auto task = OfflineLaunchTask::CreateBuilder()
                  .SetKernel("offline_kernel", bin, sizeof(bin))
                  .SetBlockDim(8U)
                  .SetArgs(std::move(args))
                  .Build();

  EXPECT_NE(task.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_EQ(task.GetArgDescCount(), 0U);
}
}  // namespace
}  // namespace gert
