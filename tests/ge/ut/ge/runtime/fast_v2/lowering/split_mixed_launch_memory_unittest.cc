/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "lowering/pass/split_mixed_launch_memory.h"

#include "lowering/pass/aclnn_prepare_copy_decouple.h"

#include <gtest/gtest.h>
#include "common/bg_test.h"
#include "common/summary_checker.h"
#include "common/topo_checker.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/lowering/value_holder.h"
#include "graph/utils/execute_graph_utils.h"
#include "kernel/common_kernel_impl/memory_copy.h"
#include "kernel/tensor_attr.h"
#include "kernel/common_kernel_impl/tiling.h"
#include "lowering/pass/copy_flow_launch_fuse.h"
#include "lowering/pass/remove_launch_free_edge.h"
#include "mmpa/mmpa_api.h"
#include "runtime/v2/utils/utils.h"

namespace gert {
namespace bg {
namespace {
class SplitMixedLaunchMemoryUT : public BgTestAutoCreateFrame {
 protected:
  void TearDown() override {
    int32_t mm_ret = 0;
    MM_SYS_UNSET_ENV(MM_ENV_MAX_RUNTIME_CORE_NUMBER, mm_ret);
    MM_SYS_UNSET_ENV(MM_ENV_ENABLE_DYNAMIC_SHAPE_MULTI_STREAM, mm_ret);
    (void)mm_ret;
    BgTestAutoCreateFrame::TearDown();
  }
};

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

ge::ExecuteGraphPtr BuildCopyToConsumerGraph() {
  auto copy_h2d = CreateCopyH2D();
  auto consumer = ValueHolder::CreateSingleDataOutput("Consumer", {copy_h2d});
  auto frame = ValueHolder::PopGraphFrame({consumer}, {});
  EXPECT_NE(frame, nullptr);
  return frame->GetExecuteGraph();
}

ge::ExecuteGraphPtr BuildAclnnPrepareCopyGraph() {
  auto stream = ValueHolder::CreateFeed(0);
  auto allocator = ValueHolder::CreateFeed(1);
  auto src_addr = ValueHolder::CreateFeed(2);
  auto tensor_size = ValueHolder::CreateFeed(3);
  auto storage_shape = ValueHolder::CreateFeed(4);
  auto data_type = ValueHolder::CreateFeed(5);
  auto copy = ValueHolder::CreateSingleDataOutput("MakeSureTensorAtDevice",
                                                  {stream, allocator, src_addr, tensor_size, storage_shape, data_type});
  ValueHolder::CreateVoidGuarder("FreeMemory", copy, {});

  kernel::BuildTensorAttr tensor_attr{};
  tensor_attr.placement = kOnDeviceHbm;
  tensor_attr.data_type = ge::DT_FLOAT;
  auto tensor_attr_holder = ValueHolder::CreateConst(&tensor_attr, sizeof(tensor_attr));
  auto build_ref_tensor =
      ValueHolder::CreateSingleDataOutput("BuildRefTensor", {storage_shape, copy, tensor_attr_holder});

  auto execute_option = ValueHolder::CreateFeed(6);
  auto fwk_data = ValueHolder::CreateFeed(7);
  auto execute_op_prepare =
      ValueHolder::CreateDataOutput("ExecuteOpPrepare", {build_ref_tensor, execute_option, fwk_data, stream}, 2U);
  auto workspace = ValueHolder::CreateSingleDataOutput("AllocBatchHbm", {allocator, execute_op_prepare[1U]});
  auto execute_op_launch = ValueHolder::CreateVoid<bg::ValueHolder>(
      "ExecuteOpLaunch",
      {build_ref_tensor, execute_op_prepare[0U], workspace, execute_op_prepare[1U], stream, fwk_data});

  auto frame = ValueHolder::PopGraphFrame({execute_op_prepare[0U]}, {});
  EXPECT_NE(frame, nullptr);
  return frame == nullptr ? nullptr : frame->GetExecuteGraph();
}

ge::ExecuteGraphPtr BuildRootGraphWithAclnnPrepareCopySubgraph() {
  auto sub_graph = BuildAclnnPrepareCopyGraph();
  GE_ASSERT_NOTNULL(sub_graph);

  ValueHolder::PushGraphFrame();
  auto call_node = ValueHolder::CreateVoid<bg::ValueHolder>("PartitionedCall", {});
  auto root_frame = ValueHolder::PopGraphFrame({}, {call_node});
  GE_ASSERT_NOTNULL(root_frame);
  auto root_graph = root_frame->GetExecuteGraph();
  GE_ASSERT_NOTNULL(root_graph);

  root_graph->AddSubGraph(sub_graph);
  sub_graph->SetParentGraph(root_graph.get());
  sub_graph->SetParentNode(call_node->GetFastNode());
  call_node->GetFastNode()->GetOpDescPtr()->AddSubgraphName("body");
  call_node->GetFastNode()->GetOpDescPtr()->SetSubgraphInstanceName(0U, sub_graph->GetName());
  return root_graph;
}

void SetRt2MultiThreadEnabled() {
  constexpr int32_t kEnvNoOverwrite = 0;
  int32_t mm_ret = 0;
  MM_SYS_SET_ENV(MM_ENV_MAX_RUNTIME_CORE_NUMBER, "3", kEnvNoOverwrite, mm_ret);
  (void)mm_ret;
}

void SetDynamicShapeMultiStreamEnabled() {
  constexpr int32_t kEnvNoOverwrite = 0;
  int32_t mm_ret = 0;
  MM_SYS_SET_ENV(MM_ENV_ENABLE_DYNAMIC_SHAPE_MULTI_STREAM, "1", kEnvNoOverwrite, mm_ret);
  (void)mm_ret;
}
}  // namespace

TEST_F(SplitMixedLaunchMemoryUT, IsEnableRt2MultiThreadFollowsMaxRuntimeCoreNumber) {
  EXPECT_FALSE(IsEnableRt2MultiThread());

  SetRt2MultiThreadEnabled();
  EXPECT_TRUE(IsEnableRt2MultiThread());
}

TEST_F(SplitMixedLaunchMemoryUT, IsEnableRt2MultiThreadDisabledByDynamicShapeMultiStream) {
  SetRt2MultiThreadEnabled();
  SetDynamicShapeMultiStreamEnabled();
  EXPECT_FALSE(IsEnableRt2MultiThread());
}

TEST_F(SplitMixedLaunchMemoryUT, SplitLegacyCopyFlowLaunchWhenPassRuns) {
  auto graph = BuildCopyToLaunchGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyH2D").size(), 1UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch").size(), 0UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "UpdateLaunchArgsAndCopy").size(), 0UL);

  bool changed = false;
  ASSERT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(changed);

  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyH2D").size(), 0UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch").size(), 1UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "UpdateLaunchArgsAndCopy").size(), 0UL);

  changed = false;
  ASSERT_EQ(SplitMixedLaunchMemory().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(changed);

  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyH2D").size(), 0UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch").size(), 0UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CalcCopyFlowAllocSizes").size(), 1UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "AllocBatchHbm").size(), 2UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "UpdateLaunchArgsAndCopy").size(), 1UL);
}

TEST_F(SplitMixedLaunchMemoryUT, CopyFlowLaunchFuseKeepsLegacyCopyFlowLaunchForSingleThread) {
  auto graph = BuildCopyToLaunchGraph();
  ASSERT_NE(graph, nullptr);

  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyH2D").size(), 1UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch").size(), 0UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "UpdateLaunchArgsAndCopy").size(), 0UL);

  bool changed = false;
  ASSERT_EQ(CopyFlowLaunchFuse().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(changed);

  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyH2D").size(), 0UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyFlowLaunch").size(), 1UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "UpdateLaunchArgsAndCopy").size(), 0UL);
}

TEST_F(SplitMixedLaunchMemoryUT, SplitCopyH2DToSeparateMemoryAndLaunchKernels) {
  SetRt2MultiThreadEnabled();
  auto graph = BuildCopyToConsumerGraph();
  ASSERT_NE(graph, nullptr);

  bool changed = false;
  ASSERT_EQ(SplitMixedLaunchMemory().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(changed);

  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CopyH2D").size(), 0UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "CalcDeviceCopySizes").size(), 1UL);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "AllocMemHbm").size(), 1UL);
  auto launch_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "LaunchH2DCopy");
  ASSERT_EQ(launch_nodes.size(), 1UL);
  EXPECT_EQ(FastNodeTopoChecker(launch_nodes[0]).OutChecker().DataToByType("Consumer").Result(), "success");
  auto free_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "FreeMemory");
  ASSERT_EQ(free_nodes.size(), 1UL);
  EXPECT_EQ(FastNodeTopoChecker(free_nodes[0]).StrictConnectFrom({{"LaunchH2DCopy", 0}, {"Consumer", -1}}), "success");
}

TEST_F(SplitMixedLaunchMemoryUT, SplitCopyH2DToLaunchKernelWithoutLegacyCopyFlow) {
  SetRt2MultiThreadEnabled();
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

TEST_F(SplitMixedLaunchMemoryUT, DecoupleAclnnPrepareCopyAddressFromLaunchCopy) {
  SetRt2MultiThreadEnabled();
  auto graph = BuildAclnnPrepareCopyGraph();
  ASSERT_NE(graph, nullptr);

  bool changed = false;
  ASSERT_EQ(SplitMixedLaunchMemory().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(changed);

  changed = false;
  ASSERT_EQ(AclnnPrepareCopyDecouple().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(changed);

  auto launch_copy_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "LaunchH2DCopy");
  ASSERT_EQ(launch_copy_nodes.size(), 1UL);
  EXPECT_EQ(FastNodeTopoChecker(launch_copy_nodes[0]).OutChecker().CtrlToByType("ExecuteOpLaunch").Result(), "success");
  EXPECT_NE(FastNodeTopoChecker(launch_copy_nodes[0]).OutChecker().DataToByType("BuildRefTensor").Result(), "success");

  auto share_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "ShareH2DCopyResult");
  ASSERT_EQ(share_nodes.size(), 1UL);
  EXPECT_EQ(FastNodeTopoChecker(share_nodes[0]).OutChecker().DataToByType("BuildRefTensor").Result(), "success");

  auto free_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "FreeMemory");
  ASSERT_EQ(free_nodes.size(), 1UL);
  EXPECT_EQ(FastNodeTopoChecker(free_nodes[0]).InChecker().CtrlFromByType("ExecuteOpLaunch").Result(), "success");

  changed = false;
  ASSERT_EQ(RemoveLaunchFreeEdge().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(changed);

  auto free_hold_addr_nodes = ge::ExecuteGraphUtils::FindNodesByTypeFromAllNodes(graph.get(), "FreeMemoryHoldAddr");
  ASSERT_EQ(free_hold_addr_nodes.size(), 1UL);
  EXPECT_NE(FastNodeTopoChecker(free_hold_addr_nodes[0]).InChecker().CtrlFromByType("ExecuteOpLaunch").Result(),
            "success");
}

TEST_F(SplitMixedLaunchMemoryUT, DecoupleAclnnPrepareCopyAddressInSubgraph) {
  SetRt2MultiThreadEnabled();
  auto graph = BuildRootGraphWithAclnnPrepareCopySubgraph();
  ASSERT_NE(graph, nullptr);

  bool changed = false;
  ASSERT_EQ(SplitMixedLaunchMemory().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(changed);

  changed = false;
  ASSERT_EQ(AclnnPrepareCopyDecouple().Run(graph.get(), changed), ge::GRAPH_SUCCESS);
  EXPECT_TRUE(changed);
}
}  // namespace bg
}  // namespace gert
