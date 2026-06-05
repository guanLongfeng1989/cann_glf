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
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/passes/standard_optimize/dead_control_edge_remove_pass.h"

using namespace ge;

class UtestDeadControlEdgeRemovePass : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}
};

/**
 * graph:
 *   noop1 -> ctrl_edge -> netoutput
 *   noop2 -> ctrl_edge -> noop1
 *   noop3 -> ctrl_edge -> noop2
 *
 * 预期：迭代删除 noop3 -> noop2 -> noop1
 */
TEST_F(UtestDeadControlEdgeRemovePass, RemoveMultiLayerDeadControlNodes) {
  DEF_GRAPH(g1) {
    CTRL_CHAIN(NODE("noop3", NOOP)->NODE("noop2", NOOP)->NODE("noop1", NOOP)->NODE("netoutput", NETOUTPUT));
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 4);

  DeadControlEdgeRemovePass pass;
  ASSERT_EQ(pass.Run(compute_graph), SUCCESS);

  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 1);
  EXPECT_EQ(compute_graph->FindNode("noop1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("noop2"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("noop3"), nullptr);
  EXPECT_NE(compute_graph->FindNode("netoutput"), nullptr);
}

/**
 * graph:
 *   noop1 -> ctrl_edge -> netoutput
 *   relu -> data_edge -> netoutput
 *
 * 预期：只删除 noop1，保留 relu
 */
TEST_F(UtestDeadControlEdgeRemovePass, RemoveOnlyDeadControlNode) {
  DEF_GRAPH(g1) {
    CTRL_CHAIN(NODE("noop1", NOOP)->NODE("netoutput", NETOUTPUT));
    CHAIN(NODE("data1", DATA)->NODE("relu", RELU)->NODE("netoutput", NETOUTPUT));
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 4);

  DeadControlEdgeRemovePass pass;
  ASSERT_EQ(pass.Run(compute_graph), SUCCESS);

  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 3);
  EXPECT_EQ(compute_graph->FindNode("noop1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("relu"), nullptr);
  EXPECT_NE(compute_graph->FindNode("data1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("netoutput"), nullptr);
}

/**
 * graph:
 *   noop1 -> ctrl_edge -> relu (not netoutput)
 *   relu -> data_edge -> netoutput
 *
 * 预期：不删除 noop1（控制输出不指向 NetOutput）
 */
TEST_F(UtestDeadControlEdgeRemovePass, NotRemoveNodeWithControlOutputToNonNetOutput) {
  DEF_GRAPH(g1) {
    CTRL_CHAIN(NODE("noop1", NOOP)->NODE("relu", RELU));
    CHAIN(NODE("data1", DATA)->NODE("relu", RELU)->NODE("netoutput", NETOUTPUT));
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 4);

  DeadControlEdgeRemovePass pass;
  ASSERT_EQ(pass.Run(compute_graph), SUCCESS);

  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 4);
  EXPECT_NE(compute_graph->FindNode("noop1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("relu"), nullptr);
  EXPECT_NE(compute_graph->FindNode("data1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("netoutput"), nullptr);
}

/**
 * graph:
 *   relu -> data_edge -> netoutput
 *
 * 预期：不删除任何节点（relu 有数据输出）
 */
TEST_F(UtestDeadControlEdgeRemovePass, NotRemoveNodeWithDataOutput) {
  DEF_GRAPH(g1) {
    CHAIN(NODE("data1", DATA)->NODE("relu", RELU)->NODE("netoutput", NETOUTPUT));
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 3);

  DeadControlEdgeRemovePass pass;
  ASSERT_EQ(pass.Run(compute_graph), SUCCESS);

  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 3);
  EXPECT_NE(compute_graph->FindNode("relu"), nullptr);
  EXPECT_NE(compute_graph->FindNode("data1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("netoutput"), nullptr);
}

/**
 * graph:
 *   noop1 -> ctrl_edge -> netoutput
 *   noop1 -> ctrl_edge -> relu (mixed output)
 *   relu -> data_edge -> netoutput
 *
 * 预期：不删除 noop1（控制输出不全都指向 NetOutput）
 */
TEST_F(UtestDeadControlEdgeRemovePass, NotRemoveNodeWithMixedControlOutputs) {
  DEF_GRAPH(g1) {
    CTRL_CHAIN(NODE("noop1", NOOP)->NODE("netoutput", NETOUTPUT));
    CTRL_CHAIN(NODE("noop1", NOOP)->NODE("relu", RELU));
    CHAIN(NODE("data1", DATA)->NODE("relu", RELU)->NODE("netoutput", NETOUTPUT));
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 4);

  DeadControlEdgeRemovePass pass;
  ASSERT_EQ(pass.Run(compute_graph), SUCCESS);

  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 4);
  EXPECT_NE(compute_graph->FindNode("noop1"), nullptr);
}

/**
 * graph: no netoutput node
 *
 * 预期：返回 SUCCESS，不做任何操作
 */
TEST_F(UtestDeadControlEdgeRemovePass, GraphWithoutNetOutput) {
  DEF_GRAPH(g1) {
    CHAIN(NODE("data1", DATA)->NODE("relu", RELU));
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 2);

  DeadControlEdgeRemovePass pass;
  ASSERT_EQ(pass.Run(compute_graph), SUCCESS);

  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 2);
}

/**
 * graph: nullptr
 *
 * 预期：返回错误
 */
TEST_F(UtestDeadControlEdgeRemovePass, GraphIsNullptr) {
  DeadControlEdgeRemovePass pass;
  ASSERT_NE(pass.Run(nullptr), SUCCESS);
}

/**
 * graph:
 *   relu -> data_edge -> noop2
 *   noop2 -> ctrl_edge -> netoutput
 *
 * 预期：迭代删除 noop2 -> relu
 * （noop2删除后relu没有任何输出边，变悬空）
 */
TEST_F(UtestDeadControlEdgeRemovePass, RemoveDeadNodeWithDataEdgeToDeadNode) {
  DEF_GRAPH(g1) {
    CHAIN(NODE("data1", DATA)->NODE("relu", RELU)->NODE("noop2", NOOP));
    CTRL_CHAIN(NODE("noop2", NOOP)->NODE("netoutput", NETOUTPUT));
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 4);

  DeadControlEdgeRemovePass pass;
  ASSERT_EQ(pass.Run(compute_graph), SUCCESS);

  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 2);
  EXPECT_EQ(compute_graph->FindNode("noop2"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("relu"), nullptr);
  EXPECT_NE(compute_graph->FindNode("data1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("netoutput"), nullptr);
}

/**
 * graph:
 *   noop1 -> ctrl_edge -> netoutput
 *   noop2 -> ctrl_edge -> noop1
 *   relu -> ctrl_edge -> noop2 (break chain)
 *   relu -> data_edge -> netoutput
 *
 * 预期：迭代删除 noop1 -> noop2（noop1删除后noop2没有控制输出变成悬空）
 */
TEST_F(UtestDeadControlEdgeRemovePass, RemoveIterativelyAfterControlEdgeRemoved) {
  DEF_GRAPH(g1) {
    CTRL_CHAIN(NODE("noop2", NOOP)->NODE("noop1", NOOP)->NODE("netoutput", NETOUTPUT));
    CTRL_CHAIN(NODE("relu", RELU)->NODE("noop2", NOOP));
    CHAIN(NODE("data1", DATA)->NODE("relu", RELU)->NODE("netoutput", NETOUTPUT));
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 5);

  DeadControlEdgeRemovePass pass;
  ASSERT_EQ(pass.Run(compute_graph), SUCCESS);

  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 3);
  EXPECT_EQ(compute_graph->FindNode("noop1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("noop2"), nullptr);
  EXPECT_NE(compute_graph->FindNode("relu"), nullptr);
  EXPECT_NE(compute_graph->FindNode("data1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("netoutput"), nullptr);
}

/**
 * graph:
 *   split (multi-output node)
 *     ├─ out0 -> data -> relu0 -> data -> netoutput
 *     ├─ out1 -> data -> cast0 -> ctrl -> netoutput
 *     └─ out2 -> data -> cast1 -> data -> relu1 -> ctrl -> netoutput
 *
 * 预期：迭代删除 relu1, cast0, cast1
 * - relu1: 控制输出指向netoutput，无数据输出
 * - cast0: 控制输出指向netoutput，无数据输出
 * - cast1: relu1删除后，cast1数据边消失，变悬空
 * 保留：split, relu0, data, netoutput
 */
TEST_F(UtestDeadControlEdgeRemovePass, RemoveMultiOutputDeadNodes) {
  DEF_GRAPH(g1) {
    auto split_cfg = OP_CFG(SPLIT)
                         .TensorDesc(FORMAT_ND, DT_FLOAT, {3, 2})
                         .InCnt(1)
                         .OutCnt(3)
                         .InNames({"x"})
                         .OutNames({"y0", "y1", "y2"})
                         .Build("split");
    CHAIN(NODE("data1", DATA)->NODE(split_cfg)->EDGE(0, 0)->NODE("relu0", RELU)->NODE("netoutput", NETOUTPUT));
    CHAIN(NODE(split_cfg)->EDGE(1, 0)->NODE("cast0", CAST));
    CHAIN(NODE(split_cfg)->EDGE(2, 0)->NODE("cast1", CAST)->NODE("relu1", RELU));
    CTRL_CHAIN(NODE("cast0", CAST)->NODE("netoutput", NETOUTPUT));
    CTRL_CHAIN(NODE("relu1", RELU)->NODE("netoutput", NETOUTPUT));
  };
  auto compute_graph = ToComputeGraph(g1);
  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 7);

  DeadControlEdgeRemovePass pass;
  ASSERT_EQ(pass.Run(compute_graph), SUCCESS);

  EXPECT_EQ(compute_graph->GetDirectNodesSize(), 4);
  EXPECT_EQ(compute_graph->FindNode("relu1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("cast0"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("cast1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("split"), nullptr);
  EXPECT_NE(compute_graph->FindNode("relu0"), nullptr);
  EXPECT_NE(compute_graph->FindNode("data1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("netoutput"), nullptr);
}