/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/offline_launch_context.h"

#include <limits>

#include <gtest/gtest.h>
#include "exe_graph/lowering/kernel_run_context_builder.h"
#include "faker/allocator_faker.h"
#include "graph/op_desc.h"

namespace gert {
namespace {
ge::OpDescPtr MakeOpDesc() {
  auto op_desc = std::make_shared<ge::OpDesc>("offline_launch_context_op", "OfflineLaunchContextOp");
  const ge::GeTensorDesc tensor_desc(ge::GeShape({2, 2}), ge::FORMAT_ND, ge::DT_FLOAT16);
  (void)op_desc->AddInputDesc("x", tensor_desc);
  (void)op_desc->AddOutputDesc("y", tensor_desc);
  return op_desc;
}

OfflineLaunchTask MakeValidTask() {
  const uint8_t bin[] = {0x11U};
  AnnotatedKernelArgs args(InputAddr{0U, reinterpret_cast<void *>(0x1000U)});
  return OfflineLaunchTask::CreateBuilder()
      .SetKernel("offline_launch_context_kernel", bin, sizeof(bin))
      .SetBlockDim(8U)
      .SetArgs(std::move(args))
      .Build();
}

TEST(OfflineLaunchContextUT, AllocatesWorkspaceAndRecordsLaunchTask) {
  AllocatorFaker allocator;
  uint32_t stream_id = 3U;
  Tensor input_tensor({{2, 2}, {2, 2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, kOnDeviceHbm, ge::DT_FLOAT16,
                      reinterpret_cast<void *>(0x1000U));
  Tensor output_tensor({{2, 2}, {2, 2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, kOnDeviceHbm, ge::DT_FLOAT16,
                       reinterpret_cast<void *>(0x2000U));
  std::vector<GertMemBlock *> workspace_mems;
  std::vector<OfflineLaunchTask> launch_tasks;
  std::vector<uint32_t> attached_streams;

  auto holder = KernelRunContextBuilder()
                    .Inputs({&input_tensor, &allocator, ge::ValueToPtr(stream_id)})
                    .Outputs({&output_tensor, &workspace_mems, &launch_tasks, &attached_streams})
                    .Build(MakeOpDesc());
  auto *context = reinterpret_cast<OfflineLaunchContext *>(holder.GetKernelContext());
  ASSERT_NE(context, nullptr);

  EXPECT_EQ(context->GetInputTensor(0U), &input_tensor);
  EXPECT_EQ(context->GetInputTensor(1U), nullptr);
  EXPECT_EQ(context->GetInputTensor(std::numeric_limits<size_t>::max()), nullptr);
  EXPECT_EQ(context->GetOutputTensor(0U), &output_tensor);
  EXPECT_EQ(context->GetOutputTensor(1U), nullptr);
  EXPECT_EQ(context->GetStreamId(), stream_id);

  const auto workspace = context->MallocWorkSpace(64U);
  ASSERT_NE(workspace.addr, nullptr);
  EXPECT_EQ(workspace.index, 0U);
  ASSERT_EQ(workspace_mems.size(), 1U);
  EXPECT_EQ(workspace_mems[0]->GetAddr(), workspace.addr);

  auto task = MakeValidTask();
  ASSERT_EQ(task.GetStatus(), ge::GRAPH_SUCCESS);
  EXPECT_EQ(context->AddLaunch(std::move(task)), ge::GRAPH_SUCCESS);
  ASSERT_EQ(launch_tasks.size(), 1U);
  EXPECT_EQ(launch_tasks[0].GetStreamId(), stream_id);

  for (auto *mem_block : workspace_mems) {
    mem_block->Free(0);
  }
  workspace_mems.clear();
}

TEST(OfflineLaunchContextUT, RecordsAttachedStreams) {
  AllocatorFaker allocator;
  uint32_t stream_id = 3U;
  Tensor input_tensor({{2, 2}, {2, 2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, kOnDeviceHbm, ge::DT_FLOAT16,
                      reinterpret_cast<void *>(0x1000U));
  Tensor output_tensor({{2, 2}, {2, 2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, kOnDeviceHbm, ge::DT_FLOAT16,
                       reinterpret_cast<void *>(0x2000U));
  std::vector<GertMemBlock *> workspace_mems;
  std::vector<OfflineLaunchTask> launch_tasks;
  std::vector<uint32_t> attached_streams;

  auto holder = KernelRunContextBuilder()
                    .Inputs({&input_tensor, &allocator, ge::ValueToPtr(stream_id)})
                    .Outputs({&output_tensor, &workspace_mems, &launch_tasks, &attached_streams})
                    .Build(MakeOpDesc());
  auto *context = reinterpret_cast<OfflineLaunchContext *>(holder.GetKernelContext());
  ASSERT_NE(context, nullptr);

  EXPECT_EQ(context->GetAttachedStreamNum(), 0U);
  EXPECT_EQ(context->RequestAttachedStream(AttachStreamSyncMode::kSyncWithMainStream), stream_id + 1U);
  EXPECT_EQ(context->RequestAttachedStream(AttachStreamSyncMode::kSyncWithMainStream), stream_id + 2U);
  EXPECT_EQ(context->GetAttachedStreamNum(), 2U);
  EXPECT_EQ(context->GetAttachedStream(0U), stream_id + 1U);
  EXPECT_EQ(context->GetAttachedStream(1U), stream_id + 2U);
  EXPECT_EQ(context->GetAttachedStream(2U), 0U);
}

TEST(OfflineLaunchContextUT, RejectsInvalidLaunchTask) {
  AllocatorFaker allocator;
  uint32_t stream_id = 3U;
  Tensor input_tensor({{2, 2}, {2, 2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, kOnDeviceHbm, ge::DT_FLOAT16,
                      reinterpret_cast<void *>(0x1000U));
  Tensor output_tensor({{2, 2}, {2, 2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, kOnDeviceHbm, ge::DT_FLOAT16,
                       reinterpret_cast<void *>(0x2000U));
  std::vector<GertMemBlock *> workspace_mems;
  std::vector<OfflineLaunchTask> launch_tasks;
  std::vector<uint32_t> attached_streams;

  auto holder = KernelRunContextBuilder()
                    .Inputs({&input_tensor, &allocator, ge::ValueToPtr(stream_id)})
                    .Outputs({&output_tensor, &workspace_mems, &launch_tasks, &attached_streams})
                    .Build(MakeOpDesc());
  auto *context = reinterpret_cast<OfflineLaunchContext *>(holder.GetKernelContext());
  ASSERT_NE(context, nullptr);

  OfflineLaunchTask task;
  EXPECT_NE(context->AddLaunch(std::move(task)), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(launch_tasks.empty());
}

TEST(OfflineLaunchContextUT, ReturnsDefaultValuesWhenComputeNodeInfoIsMissing) {
  OfflineLaunchContext context{};

  EXPECT_EQ(context.GetStreamId(), 0U);
  EXPECT_EQ(context.GetAttachedStreamNum(), 0U);
  EXPECT_EQ(context.GetAttachedStream(0U), 0U);
  EXPECT_EQ(context.GetInputTensor(0U), nullptr);
  EXPECT_EQ(context.GetOutputTensor(0U), nullptr);
}

TEST(OfflineLaunchContextUT, ReturnsDefaultValuesWhenAttachedStreamOutputIsMissing) {
  AllocatorFaker allocator;
  uint32_t stream_id = 3U;
  Tensor input_tensor({{2, 2}, {2, 2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, kOnDeviceHbm, ge::DT_FLOAT16,
                      reinterpret_cast<void *>(0x1000U));
  Tensor output_tensor({{2, 2}, {2, 2}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, kOnDeviceHbm, ge::DT_FLOAT16,
                       reinterpret_cast<void *>(0x2000U));

  auto holder = KernelRunContextBuilder()
                    .Inputs({&input_tensor, &allocator, ge::ValueToPtr(stream_id)})
                    .Outputs({&output_tensor})
                    .Build(MakeOpDesc());
  auto *context = reinterpret_cast<OfflineLaunchContext *>(holder.GetKernelContext());
  ASSERT_NE(context, nullptr);

  EXPECT_EQ(context->GetAttachedStreamNum(), 0U);
  EXPECT_EQ(context->GetAttachedStream(0U), 0U);
}
}  // namespace
}  // namespace gert
