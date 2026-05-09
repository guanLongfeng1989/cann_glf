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

#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_types.h"
#include "framework/common/ge_inner_error_codes.h"
#include "external/graph/graph.h"
#include "external/graph/operator.h"

namespace minidag {

// 测试辅助：构建简单的 Graph（仅包含节点和控制边）
// 注意：数据边需要算子原型注册，在集成测试中使用 ge_running_env_faker
namespace {
ge::ConstGraphPtr BuildGraphWithNodes() {
  auto graph = std::make_shared<ge::Graph>("test_graph");

  // 创建节点（不带数据边）
  ge::Operator data1_op("data1", "Data");
  ge::Operator add1_op("add1", "Add");
  ge::Operator netoutput_op("NetOutput", "NetOutput");

  (void)graph->AddNodeByOp(data1_op);
  (void)graph->AddNodeByOp(add1_op);
  (void)graph->AddNodeByOp(netoutput_op);

  return graph;
}

ge::ConstGraphPtr BuildGraphWithControlEdge() {
  auto graph = std::make_shared<ge::Graph>("control_edge_graph");

  ge::Operator data1_op("data1", "Data");
  ge::Operator add1_op("add1", "Add");
  ge::Operator relu1_op("relu1", "Relu");
  ge::Operator netoutput_op("NetOutput", "NetOutput");

  auto data1 = graph->AddNodeByOp(data1_op);
  auto add1 = graph->AddNodeByOp(add1_op);
  auto relu1 = graph->AddNodeByOp(relu1_op);
  auto netoutput = graph->AddNodeByOp(netoutput_op);

  // 控制边不需要端口描述，可以直接添加
  graph->AddControlEdge(data1, relu1);
  graph->AddControlEdge(add1, netoutput);

  return graph;
}

ge::ConstGraphPtr BuildEmptyGraph() {
  auto graph = std::make_shared<ge::Graph>("empty_graph");
  return graph;
}
}  // namespace

class DAGAdapterToGEStatusTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

// --------------------
// 场景 A：ToGEStatus 状态映射测试
// --------------------

/**
 * 场景 A1: SUCCESS 映射
 * 验证 graphStatus::SUCCESS 正确映射为 ge::GRAPH_SUCCESS
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusSuccess) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::SUCCESS), ge::GRAPH_SUCCESS);
}

/**
 * 场景 A2: FAILED 映射
 * 验证 graphStatus::FAILED 正确映射为 ge::GRAPH_FAILED
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusFailed) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::FAILED), ge::GRAPH_FAILED);
}

/**
 * 场景 A3: INVALID_NODE 映射
 * 验证 graphStatus::INVALID_NODE 正确映射为 ge::GRAPH_FAILED
 * （GE 无专门的"节点无效"错误码，使用通用失败码）
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusInvalidNode) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_NODE), ge::GRAPH_FAILED);
}

/**
 * 场景 A4: INVALID_EDGE 映射
 * 验证 graphStatus::INVALID_EDGE 正确映射为 ge::GRAPH_FAILED
 * （GE 无专门的"边无效"错误码，使用通用失败码）
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusInvalidEdge) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_EDGE), ge::GRAPH_FAILED);
}

/**
 * 场景 A5: DUPLICATE_NODE 映射
 * 验证 graphStatus::DUPLICATE_NODE 正确映射为 ge::GRAPH_FAILED
 * （GE 无专门的"节点已存在"错误码，使用通用失败码）
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusDuplicateNode) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::DUPLICATE_NODE), ge::GRAPH_FAILED);
}

/**
 * 场景 A6: NODE_NOT_FOUND 映射
 * 验证 graphStatus::NODE_NOT_FOUND 正确映射为 ge::GE_GRAPH_GRAPH_NODE_NULL
 * （表示节点相关失败，语义最接近）
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusNodeNotFound) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::NODE_NOT_FOUND), ge::GE_GRAPH_GRAPH_NODE_NULL);
}

/**
 * 场景 A7: 未知错误码映射
 * 验证未知错误码正确映射为 ge::GRAPH_FAILED
 */
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusUnknown) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(static_cast<graphStatus>(999)), ge::GRAPH_FAILED);
}

// ============================================================================
// DAGAdapter 与 GE 联动测试（单元测试 - 不依赖算子原型注册）
// ============================================================================

class DAGAdapterGEIntegrationTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

// --------------------
// 场景 A：FromGEGraph 正确性
// --------------------

// A1: 节点数量正确
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NodeCount) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetNodeCount(), 3);  // data1, add1, NetOutput
}

// A2: 控制边转换正确（数据边需要算子原型，在集成测试中验证）
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_ControlEdgeCount) {
  auto ge_graph = BuildGraphWithControlEdge();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetEdgeCount(), 2);  // 2 控制边
}

// A3: 拓扑序正确（与 GE 拓扑序一致）
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_TopoOrder) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto nodes = dag->GetAllNodes();
  EXPECT_EQ(nodes.size(), 3);
  // GE 拓扑序：data1 -> add1 -> NetOutput
  EXPECT_EQ(nodes[0]->GetTopoId(), 0);  // data1
  EXPECT_EQ(nodes[1]->GetTopoId(), 1);  // add1
  EXPECT_EQ(nodes[2]->GetTopoId(), 2);  // NetOutput
}

// A4: 节点类型正确
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NodeTypes) {
  auto ge_graph = BuildGraphWithNodes();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  auto data1 = dag->FindNode("data1");
  ASSERT_NE(data1, nullptr);
  EXPECT_EQ(data1->GetType(), "Data");

  auto add1 = dag->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  EXPECT_EQ(add1->GetType(), "Add");

  auto netoutput = dag->FindNode("NetOutput");
  ASSERT_NE(netoutput, nullptr);
  EXPECT_EQ(netoutput->GetType(), "NetOutput");
}

// --------------------
// 场景 D：边界/异常场景
// --------------------

// D1: 空图转换
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_EmptyGraph) {
  auto ge_graph = BuildEmptyGraph();
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetNodeCount(), 0);
  EXPECT_EQ(dag->GetEdgeCount(), 0);
}

// D2: null 输入
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NullInput) {
  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(nullptr, dag);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

// D3: DAGGraph 同名节点报错（ConvertNodes 严格报错验证）
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_DuplicateNode) {
  auto dag = std::make_shared<DAGGraph>("test_dag");

  auto node1 = dag->AddNode("node1", "Conv");
  ASSERT_NE(node1, nullptr);

  // 添加同名节点应返回 nullptr
  auto node2 = dag->AddNode("node1", "Relu");
  EXPECT_EQ(node2, nullptr);  // DAGGraph 拒绝同名节点
}

// D4: DAGGraph 边添加失败（nullptr 节点）
TEST_F(DAGAdapterGEIntegrationTest, DAGGraph_AddEdge_NullNode) {
  auto dag = std::make_shared<DAGGraph>("test_dag");

  auto node1 = dag->AddNode("node1", "Conv");
  auto node2 = dag->AddNode("node2", "Relu");

  // 尝试添加 nullptr 节点的边
  graphStatus ret = dag->AddEdge(nullptr, 0, node2, 0);
  EXPECT_EQ(ret, graphStatus::INVALID_NODE);

  ret = dag->AddEdge(node1, 0, nullptr, 0);
  EXPECT_EQ(ret, graphStatus::INVALID_NODE);
}

}  // namespace minidag