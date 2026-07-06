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
#include "securec.h"

namespace gert {
namespace {
AnnotatedKernelArgs MakeValidArgs() {
  return AnnotatedKernelArgs(InputAddr{0U, reinterpret_cast<void *>(0x1000U)});
}

TEST(OfflineLaunchTaskUT, BuilderBuildsValidTaskAndCopiesKernelBin) {
  const uint8_t bin[] = {0x11U, 0x22U, 0x33U, 0x44U};
  AnnotatedKernelArgs args(InputAddr{0U, reinterpret_cast<void *>(0x1000U)},
                           OutputAddr{0U, reinterpret_cast<void *>(0x2000U)}, uint64_t{7U});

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

TEST(OfflineLaunchTaskUT, BuilderAcceptsIncompleteLaunchParameters) {
  const uint8_t bin[] = {0x11U};

  auto empty_kernel_name = OfflineLaunchTask::CreateBuilder()
                               .SetKernel("", bin, sizeof(bin))
                               .SetBlockDim(8U)
                               .SetArgs(MakeValidArgs())
                               .Build();
  EXPECT_EQ(empty_kernel_name.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_STREQ(empty_kernel_name.GetKernelName(), "");
  EXPECT_NE(empty_kernel_name.GetKernelBinData(), nullptr);

  auto empty_kernel_bin = OfflineLaunchTask::CreateBuilder()
                              .SetKernel("offline_kernel", bin, 0U)
                              .SetBlockDim(8U)
                              .SetArgs(MakeValidArgs())
                              .Build();
  EXPECT_EQ(empty_kernel_bin.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_STREQ(empty_kernel_bin.GetKernelName(), "offline_kernel");
  EXPECT_EQ(empty_kernel_bin.GetKernelBinData(), nullptr);
  EXPECT_EQ(empty_kernel_bin.GetKernelBinSize(), 0U);

  auto zero_block = OfflineLaunchTask::CreateBuilder()
                        .SetKernel("offline_kernel", bin, sizeof(bin))
                        .SetBlockDim(0U)
                        .SetArgs(MakeValidArgs())
                        .Build();
  EXPECT_EQ(zero_block.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_STREQ(zero_block.GetKernelName(), "offline_kernel");
  EXPECT_EQ(zero_block.GetBlockDim(), 0U);
}

TEST(OfflineLaunchTaskUT, BuilderRejectsEmptyArgs) {
  const uint8_t bin[] = {0x11U};
  AnnotatedKernelArgs empty_args;

  auto empty_args_task = OfflineLaunchTask::CreateBuilder()
                             .SetKernel("offline_kernel", bin, sizeof(bin))
                             .SetBlockDim(8U)
                             .SetArgs(std::move(empty_args))
                             .Build();
  EXPECT_NE(empty_args_task.GetStatus(), ge::GRAPH_SUCCESS);
}

TEST(OfflineLaunchTaskUT, BuilderAcceptsArgsOnlyTask) {
  auto task = OfflineLaunchTask::CreateBuilder().SetArgs(MakeValidArgs()).Build();

  EXPECT_EQ(task.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_STREQ(task.GetKernelName(), "");
  EXPECT_EQ(task.GetKernelBinData(), nullptr);
  EXPECT_EQ(task.GetKernelBinSize(), 0U);
  EXPECT_EQ(task.GetBlockDim(), 0U);
  ASSERT_NE(task.GetArgsData(), nullptr);
  EXPECT_EQ(task.GetArgsSize(), sizeof(uint64_t));
  ASSERT_NE(task.GetArgDescs(), nullptr);
  EXPECT_EQ(task.GetArgDescCount(), 1U);
  EXPECT_EQ(task.GetArgDescs()[0].addr_type, ge::AddrType::INPUT);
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
  ASSERT_EQ(memcpy_s(&custom_value, sizeof(custom_value), task.GetArgDescs()[1].reserved, sizeof(custom_value)), EOK);
  EXPECT_EQ(custom_value, kCustomValue);
  ASSERT_EQ(task.GetArgsSize(), 16U);
  ASSERT_NE(task.GetArgsData(), nullptr);
  uint64_t args_value = 0U;
  ASSERT_EQ(memcpy_s(&args_value, sizeof(args_value), task.GetArgsData() + sizeof(uint64_t), sizeof(args_value)), EOK);
  EXPECT_EQ(args_value, kCustomValue);
}

TEST(OfflineLaunchTaskUT, AnnotatedKernelArgsRejectsInvalidIrIndex) {
  const uint8_t bin[] = {0x11U};
  AnnotatedKernelArgs args(
      InputAddr{static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1U, reinterpret_cast<void *>(0x1000U)});

  auto task = OfflineLaunchTask::CreateBuilder()
                  .SetKernel("offline_kernel", bin, sizeof(bin))
                  .SetBlockDim(8U)
                  .SetArgs(std::move(args))
                  .Build();

  EXPECT_NE(task.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_EQ(task.GetArgDescCount(), 0U);
}

TEST(OfflineLaunchTaskUT, AnnotatedKernelArgsAssignmentsPreserveStatusAndRejectMovedFromObject) {
  constexpr uint32_t kInvalidIndex = static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) + 1U;
  AnnotatedKernelArgs source(InputAddr{0U, reinterpret_cast<void *>(0x1000U)},
                             WorkspaceAddr{0U, reinterpret_cast<void *>(0x3000U)});
  AnnotatedKernelArgs copied;
  copied = source;
  EXPECT_EQ(copied.GetStatus(), ge::GRAPH_SUCCESS);

  copied = copied;
  EXPECT_EQ(copied.GetStatus(), ge::GRAPH_SUCCESS);

  AnnotatedKernelArgs move_target(OutputAddr{0U, reinterpret_cast<void *>(0x2000U)});
  move_target = std::move(copied);
  EXPECT_EQ(move_target.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_NE(copied.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_NE(copied.AppendArg(InputAddr{0U, reinterpret_cast<void *>(0x1000U)}), ge::GRAPH_SUCCESS);
  EXPECT_NE(copied.AppendArg(OutputAddr{0U, reinterpret_cast<void *>(0x2000U)}), ge::GRAPH_SUCCESS);
  EXPECT_NE(copied.AppendArg(WorkspaceAddr{0U, reinterpret_cast<void *>(0x3000U)}), ge::GRAPH_SUCCESS);
  EXPECT_NE(copied.AppendArg(uint64_t{1U}), ge::GRAPH_SUCCESS);

  AnnotatedKernelArgs copied_from_moved(copied);
  EXPECT_NE(copied_from_moved.GetStatus(), ge::GRAPH_SUCCESS);
  AnnotatedKernelArgs assigned_from_moved(InputAddr{0U, reinterpret_cast<void *>(0x1000U)});
  assigned_from_moved = copied;
  EXPECT_NE(assigned_from_moved.GetStatus(), ge::GRAPH_SUCCESS);

  AnnotatedKernelArgs invalid_output(OutputAddr{kInvalidIndex, reinterpret_cast<void *>(0x2000U)});
  EXPECT_NE(invalid_output.GetStatus(), ge::GRAPH_SUCCESS);
  AnnotatedKernelArgs invalid_workspace(WorkspaceAddr{kInvalidIndex, reinterpret_cast<void *>(0x3000U)});
  EXPECT_NE(invalid_workspace.GetStatus(), ge::GRAPH_SUCCESS);

  AnnotatedKernelArgs self_move(InputAddr{0U, reinterpret_cast<void *>(0x1000U)});
  self_move = std::move(self_move);
  EXPECT_EQ(self_move.GetStatus(), ge::GRAPH_SUCCESS);
}

TEST(OfflineLaunchTaskUT, OfflineLaunchTaskCopiesAssignsAndHandlesMovedFromObject) {
  const uint8_t bin[] = {0x11U, 0x22U};
  auto task = OfflineLaunchTask::CreateBuilder()
                  .SetKernel("copyable_kernel", bin, sizeof(bin))
                  .SetBlockDim(2U)
                  .SetStreamId(5U)
                  .SetArgs(MakeValidArgs())
                  .Build();
  ASSERT_EQ(task.GetStatus(), ge::GRAPH_SUCCESS);
  ASSERT_TRUE(task.HasStreamId());

  OfflineLaunchTask copied(task);
  EXPECT_EQ(copied.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_STREQ(copied.GetKernelName(), "copyable_kernel");
  EXPECT_EQ(copied.GetStreamId(), 5U);

  OfflineLaunchTask assigned;
  assigned = copied;
  EXPECT_EQ(assigned.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_EQ(assigned.GetBlockDim(), 2U);
  assigned = assigned;
  EXPECT_EQ(assigned.GetStatus(), ge::GRAPH_SUCCESS);

  OfflineLaunchTask moved;
  moved = std::move(assigned);
  EXPECT_EQ(moved.GetStatus(), ge::GRAPH_SUCCESS);
  moved = std::move(moved);
  EXPECT_EQ(moved.GetStatus(), ge::GRAPH_SUCCESS);

  EXPECT_NE(assigned.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_STREQ(assigned.GetKernelName(), "");
  EXPECT_EQ(assigned.GetKernelBinData(), nullptr);
  EXPECT_EQ(assigned.GetKernelBinSize(), 0U);
  EXPECT_EQ(assigned.GetArgsData(), nullptr);
  EXPECT_EQ(assigned.GetArgsSize(), 0U);
  EXPECT_EQ(assigned.GetArgDescs(), nullptr);
  EXPECT_EQ(assigned.GetArgDescCount(), 0U);
  EXPECT_EQ(assigned.GetBlockDim(), 0U);
  EXPECT_EQ(assigned.GetStreamId(), 0U);
  EXPECT_FALSE(assigned.HasStreamId());
}

TEST(OfflineLaunchTaskUT, BuilderIgnoresSettersAfterTaskWasBuiltAndMovedOut) {
  const uint8_t bin[] = {0x11U};
  auto builder = OfflineLaunchTask::CreateBuilder();
  auto task = builder.SetKernel("offline_kernel", bin, sizeof(bin)).SetBlockDim(8U).SetArgs(MakeValidArgs()).Build();
  ASSERT_EQ(task.GetStatus(), ge::GRAPH_SUCCESS);

  auto &same_builder =
      builder.SetKernel("ignored_kernel", bin, sizeof(bin)).SetBlockDim(16U).SetStreamId(7U).SetArgs(MakeValidArgs());
  EXPECT_EQ(&same_builder, &builder);
}
}  // namespace
}  // namespace gert
