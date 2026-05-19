/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <vector>
#include "ge/fusion/pass/fusion_pass_utils.h"
#include "graph/op_desc.h"
#include "graph/utils/node_adapter.h"
#include "graph_builder_utils.h"
#include "graph/fusion/fusion_utils.h"

#define private public
#include "graph/utils/cycle_detector.h"
#include "graph/utils/connection_matrix.h"
#include "graph/utils/connection_matrix_impl.h"
#undef private

namespace ge {
namespace fusion {
namespace {
ComputeGraphPtr BuildGraphMayCauseCycleWhenFusion() {
  ut::GraphBuilder builder("cycle_graph");
  const auto data = builder.AddNode("data", "Data", 0, 1);
  const auto cast1 = builder.AddNode("cast1", "Cast", 1, 1);
  const auto cast2 = builder.AddNode("cast2", "Cast", 1, 1);
  const auto transdata = builder.AddNode("transdata", "TransData", 1, 1);

  builder.AddDataEdge(data, 0, cast1, 0);
  builder.AddDataEdge(data, 0, cast2, 0);
  builder.AddDataEdge(cast1, 0, transdata, 0);
  builder.AddControlEdge(transdata, cast2);
  return builder.GetGraph();
}

ComputeGraphPtr BuildLinearGraph(std::vector<NodePtr> &before_nodes) {
  ut::GraphBuilder builder("linear_graph");
  const auto data = builder.AddNode("data", "Data", 0, 1);
  const auto add1 = builder.AddNode("add1", "Add", 1, 1);
  const auto add2 = builder.AddNode("add2", "Add", 1, 1);
  const auto netoutput = builder.AddNode("netoutput", "NetOutput", 1, 0);

  builder.AddDataEdge(data, 0, add1, 0);
  builder.AddDataEdge(add1, 0, add2, 0);
  builder.AddDataEdge(add2, 0, netoutput, 0);
  auto graph = builder.GetGraph();
  before_nodes = {add1, add2};
  return graph;
}

std::vector<GNode> ToGNodes(const std::vector<NodePtr> &nodes) {
  std::vector<GNode> g_nodes;
  for (const auto &node : nodes) {
    g_nodes.emplace_back(NodeAdapter::Node2GNode(node));
  }
  return g_nodes;
}
}  // namespace

class UtestFusionPassUtils : public testing::Test {
 protected:
  void SetUp() override {
    FusionUtils::ResetCycleDetectors();
  }

  void TearDown() override {
    FusionUtils::ResetCycleDetectors();
  }
};

TEST_F(UtestFusionPassUtils, CanFuseFailedWhenWillCauseCycle) {
  const auto graph = BuildGraphMayCauseCycleWhenFusion();
  ASSERT_NE(graph, nullptr);
  const std::vector<NodePtr> nodes = {graph->FindNode("cast1"), graph->FindNode("cast2")};
  ASSERT_NE(nodes[0], nullptr);
  ASSERT_NE(nodes[1], nullptr);

  AscendString failed_reason;
  EXPECT_FALSE(FusionPassUtils::CanFuse(ToGNodes(nodes), failed_reason));
  const auto *reason = failed_reason.GetString();
  ASSERT_NE(reason, nullptr);
  EXPECT_THAT(std::string(reason), testing::HasSubstr("cycle"));
}

TEST_F(UtestFusionPassUtils, ReportFuseWithoutAfterFuseUseUpdate) {
  std::vector<NodePtr> before_nodes;
  const auto graph = BuildLinearGraph(before_nodes);
  ASSERT_NE(graph, nullptr);
  const auto detector = FusionUtils::GetOrCreateCycleDetector(graph);
  ASSERT_NE(detector, nullptr);
  const auto used_before = detector->connectivity_->impl_->used_;

  EXPECT_TRUE(FusionPassUtils::ReportFuse(ToGNodes(before_nodes), AscendString("ut_pass")));
  EXPECT_EQ(detector->connectivity_->impl_->used_, used_before);
}

TEST_F(UtestFusionPassUtils, ReportFuseWithAfterFuseUseExpandAndUpdate) {
  std::vector<NodePtr> before_nodes;
  const auto graph = BuildLinearGraph(before_nodes);
  ASSERT_NE(graph, nullptr);
  const auto detector = FusionUtils::GetOrCreateCycleDetector(graph);
  ASSERT_NE(detector, nullptr);
  const auto used_before = detector->connectivity_->impl_->used_;

  auto fused_desc = std::make_shared<OpDesc>("fused_add", "Add");
  ASSERT_NE(fused_desc, nullptr);
  const auto fused_node = graph->AddNode(fused_desc);
  ASSERT_NE(fused_node, nullptr);
  const std::vector<GNode> after_fuse = {NodeAdapter::Node2GNode(fused_node)};

  EXPECT_TRUE(FusionPassUtils::ReportFuse(ToGNodes(before_nodes), after_fuse, AscendString("ut_pass")));
  EXPECT_EQ(detector->connectivity_->impl_->used_, used_before + 1U);
}
}  // namespace fusion
}  // namespace ge
