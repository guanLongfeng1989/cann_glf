/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "common/bg_test.h"
#include "common/topo_checker.h"
#include "exe_graph/lowering/value_holder.h"
#include "exe_graph/runtime/tiling_context.h"
#include "graph/utils/execute_graph_utils.h"
#include "kernel/common_kernel_impl/memory_copy.h"
#include "kernel/common_kernel_impl/tiling.h"
#include "lowering/pass/split_mixed_launch_memory.h"

namespace gert {
namespace bg {
namespace {
class SplitMixedLaunchMemoryST : public BgTestAutoCreateFrame {};

std::vector<ValueHolderPtr> CreateTiling() {
  std::vector<ValueHolderPtr> inputs = {
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
  };
  return ValueHolder::CreateDataOutput("Tiling", inputs, static_cast<size_t>(kernel::TilingExOutputIndex::kNum));
}

std::vector<ValueHolderPtr> CreateLaunchKernelWithFlagCommonInputs() {
  auto tiling_out = CreateTiling();
  std::vector<ValueHolderPtr> inputs = {
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      tiling_out[TilingContext::kOutputBlockDim],
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      tiling_out[TilingContext::kOutputScheduleMode],
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
      tiling_out[static_cast<size_t>(kernel::TilingExOutputIndex::kRtArg)],
      ValueHolder::CreateFeed(0),
      ValueHolder::CreateSingleDataOutput("InnerData", {}),
  };
  return inputs;
}

ValueHolderPtr CreateCopyH2D() {
  auto data = ValueHolder::CreateFeed(0);
  auto dt_holder = ValueHolder::CreateConst("Hello", 5, true);
  auto tensor_size = ValueHolder::CreateSingleDataOutput("CalcTensorSizeFromStorage", {dt_holder, data});
  auto split_outputs = ValueHolder::CreateDataOutput("SplitTensor", {}, 2);
  std::vector<ValueHolderPtr> copy_inputs = {
      ValueHolder::CreateFeed(0), ValueHolder::CreateSingleDataOutput("InnerData", {}), split_outputs[1], tensor_size,
      split_outputs[0],           ValueHolder::CreateSingleDataOutput("InnerData", {})};
  auto copy_h2d = ValueHolder::CreateSingleDataOutput("CopyH2D", copy_inputs);
  ValueHolder::CreateVoidGuarder("FreeMemory", copy_h2d, {});
  return copy_h2d;
}

ge::ExecuteGraphPtr BuildCopyToLaunchGraph() {
  auto launch_inputs = CreateLaunchKernelWithFlagCommonInputs();
  launch_inputs.emplace_back(CreateCopyH2D());
  launch_inputs.emplace_back(
      ValueHolder::CreateSingleDataOutput("AllocBatchHbm", {ValueHolder::CreateFeed(0), ValueHolder::CreateFeed(0)}));
  auto launch = ValueHolder::CreateSingleDataOutput("LaunchKernelWithFlag", launch_inputs);
  auto frame = ValueHolder::PopGraphFrame({launch}, {});
  EXPECT_NE(frame, nullptr);
  return frame->GetExecuteGraph();
}
}  // namespace

/**
 * 用例描述：测试多线程场景下 SplitMixedLaunchMemory 将 CopyH2D 直接拆分为计算大小、分配内存和异步拷贝更新节点。
 * 预置条件：构造 CopyH2D 连接到 LaunchKernelWithFlag 的执行图。
 * 测试步骤：执行 SplitMixedLaunchMemory pass，检查图中节点类型和关键连边。
 * 预期结果：CopyH2D 被移除，生成 CalcCopyFlowAllocSizes、AllocBatchHbm、UpdateLaunchArgsAndCopy，
 *           UpdateLaunchArgsAndCopy 连接到 LaunchKernelWithFlag。
 */
TEST_F(SplitMixedLaunchMemoryST, SplitCopyH2DToLaunchKernelWithoutLegacyCopyFlow) {
  auto graph = BuildCopyToLaunchGraph();
  ASSERT_NE(graph, nullptr);

  bool changed = false;
  ASSERT_EQ(SplitMixedLaunchMemory().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(changed);

  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyH2D").size(), 0UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch").size(), 0UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CalcCopyFlowAllocSizes").size(), 1UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "AllocBatchHbm").size(), 2UL);
  auto update_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "UpdateLaunchArgsAndCopy");
  ASSERT_EQ(update_nodes.size(), 1UL);
  EXPECT_EQ(FastNodeTopoChecker(update_nodes[0]).OutChecker().DataToByType("LaunchKernelWithFlag").Result(), "success");
}
}  // namespace bg
}  // namespace gert
