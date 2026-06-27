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

#include <string>
#include <vector>

#include "core/executor/multi_thread_topological/executor/schedule/producer/producers/kernel_tags/critical_section_config.h"
#include "core/executor/multi_thread_topological/executor/schedule/producer/producers/kernel_tags/kernel_tags.h"
#include "faker/kernel_run_context_facker.h"
#include "register/kernel_registry.h"

namespace gert {
namespace {
constexpr const char *kLaunchCriticalKernel = "LaunchCriticalKernelForKernelTagsUT";

UINT32 DoNothing(KernelContext *) {
  return ge::GRAPH_SUCCESS;
}

REGISTER_KERNEL(LaunchCriticalKernelForKernelTagsUT)
    .RunFunc(DoNothing)
    .ConcurrentCriticalSectionKey(kKernelLaunch);

Node BuildNode(const size_t node_id, KernelRunContextHolder &context_holder, const char *const kernel_type) {
  Node node{};
  node.node_id = node_id;
  context_holder = KernelRunContextFaker().KernelType(kernel_type).Build();
  node.context = *context_holder.GetContext<KernelRunContext>();
  return node;
}
}  // namespace

class KernelTagsUT : public testing::Test {};

TEST_F(KernelTagsUT, KernelWithLaunchCriticalSectionTaggedAsLaunch) {
  KernelRunContextHolder context_holder;
  auto node = BuildNode(1U, context_holder, kLaunchCriticalKernel);

  KernelTags tags;
  tags.Reset(1U, 3U);

  EXPECT_EQ(tags.GetByNode(&node), ExecTaskType::LAUNCH);
}

TEST_F(KernelTagsUT, SyncStreamTaggedAsNormal) {
  KernelRunContextHolder context_holder;
  auto node = BuildNode(1U, context_holder, "SyncStream");

  KernelTags tags;
  tags.Reset(1U, 3U);

  EXPECT_EQ(tags.GetByNode(&node), ExecTaskType::NORMAL);
}

TEST_F(KernelTagsUT, LaunchKernelsRegisterLaunchCriticalSection) {
  const std::vector<std::string> launch_kernels = {
      "LaunchKernelWithHandle", "LaunchMixKernelWithHandle", "LaunchKernelWithFlag",
      "LaunchMixKernelWithFlag", "AtomicLaunchKernelWithHandle", "AtomicLaunchKernelWithFlag",
      "LaunchFFTSPlusTask", "LaunchFFTSPlusTaskNoCopy", "StarsTaskLaunchKernel",
      "AicpuLaunchTfKernel", "AicpuLaunchCCKernel", "ExecuteOpLaunch", "DavinciModelExecute"};

  for (const auto &kernel_type : launch_kernels) {
    const auto kernel_info = KernelRegistry::GetInstance().FindKernelInfo(kernel_type.c_str());
    ASSERT_NE(kernel_info, nullptr) << kernel_type;
    EXPECT_EQ(kernel_info->critical_section, kKernelLaunch) << kernel_type;
  }
}

TEST_F(KernelTagsUT, LastSendEventsTaggedAsLaunch) {
  KernelRunContextHolder context_holder;
  auto node = BuildNode(1U, context_holder, "LastSendEvents");

  KernelTags tags;
  tags.Reset(1U, 3U);

  EXPECT_EQ(tags.GetByNode(&node), ExecTaskType::LAUNCH);
}

TEST_F(KernelTagsUT, SplitSendEventKernelsTaggedBySideEffect) {
  KernelRunContextHolder prepare_context_holder;
  auto prepare_node = BuildNode(1U, prepare_context_holder, "PrepareSendEventMemoryState");
  KernelRunContextHolder record_context_holder;
  auto record_node = BuildNode(2U, record_context_holder, "RecordEvent");

  KernelTags tags;
  tags.Reset(2U, 3U);

  EXPECT_EQ(tags.GetByNode(&prepare_node), ExecTaskType::MEMORY);
  EXPECT_EQ(tags.GetByNode(&record_node), ExecTaskType::LAUNCH);
}

TEST_F(KernelTagsUT, SplitWaitEventKernelsTaggedBySideEffect) {
  KernelRunContextHolder wait_context_holder;
  auto wait_node = BuildNode(1U, wait_context_holder, "WaitEvent");
  KernelRunContextHolder apply_context_holder;
  auto apply_node = BuildNode(2U, apply_context_holder, "ApplyWaitEventMemoryState");

  KernelTags tags;
  tags.Reset(2U, 3U);

  EXPECT_EQ(tags.GetByNode(&wait_node), ExecTaskType::LAUNCH);
  EXPECT_EQ(tags.GetByNode(&apply_node), ExecTaskType::MEMORY);
}

TEST_F(KernelTagsUT, SplitLastWaitEventKernelsTaggedBySideEffect) {
  KernelRunContextHolder wait_context_holder;
  auto wait_node = BuildNode(1U, wait_context_holder, "LastWaitEvent");
  KernelRunContextHolder finalize_context_holder;
  auto finalize_node = BuildNode(2U, finalize_context_holder, "FinalizeEventMemoryState");

  KernelTags tags;
  tags.Reset(2U, 3U);

  EXPECT_EQ(tags.GetByNode(&wait_node), ExecTaskType::LAUNCH);
  EXPECT_EQ(tags.GetByNode(&finalize_node), ExecTaskType::MEMORY);
}

TEST_F(KernelTagsUT, LaunchH2DCopyTaggedAsLaunch) {
  KernelRunContextHolder context_holder;
  auto node = BuildNode(1U, context_holder, "LaunchH2DCopy");

  KernelTags tags;
  tags.Reset(1U, 3U);

  EXPECT_EQ(tags.GetByNode(&node), ExecTaskType::LAUNCH);
}

TEST_F(KernelTagsUT, UpdateLaunchArgsAndCopyTaggedAsLaunch) {
  KernelRunContextHolder context_holder;
  auto node = BuildNode(1U, context_holder, "UpdateLaunchArgsAndCopy");

  KernelTags tags;
  tags.Reset(1U, 3U);

  EXPECT_EQ(tags.GetByNode(&node), ExecTaskType::LAUNCH);
}

TEST_F(KernelTagsUT, AsyncStreamSubmitKernelsTaggedAsLaunch) {
  const std::vector<std::string> launch_kernels = {
      "LaunchCmoTask", "GenerateSqeAndLaunchTask", "NpuGetFloatStatus", "NpuClearFloatStatus",
      "NpuGetFloatDebugStatus", "NpuClearFloatDebugStatus", "CopyD2D", "CalcStringTensorSize",
      "CalcDeviceCopySizes"};

  KernelTags tags;
  tags.Reset(1U, 3U);

  for (const auto &kernel_type : launch_kernels) {
    KernelRunContextHolder context_holder;
    auto node = BuildNode(1U, context_holder, kernel_type.c_str());
    EXPECT_EQ(tags.GetByNode(&node), ExecTaskType::LAUNCH) << kernel_type;
  }
}
}  // namespace gert
