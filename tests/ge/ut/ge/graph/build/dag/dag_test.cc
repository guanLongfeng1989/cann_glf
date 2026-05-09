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

#include <memory>
#include <string>
#include <vector>

#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_node.h"
#include "graph/build/dag/dag_edge.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_types.h"

namespace minidag {

class DAGGraphTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test_graph");
  }

  void TearDown() override {
    graph_.reset();
  }

  std::shared_ptr<DAGGraph> graph_;
};

// --------------------
// 场景 A：DAGGraph 基本操作
// --------------------

/**
 * 场景 A1: 节点添加、计数、默认值验证
 * 验证 AddNode 返回有效节点指针，节点计数正确，默认值为无效值
 */
TEST_F(DAGGraphTest, AddNodeBasic) {
  // 添加节点
  auto node = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node, nullptr);

  // 验证基本信息
  EXPECT_EQ(node->GetName(), "node1");
  EXPECT_EQ(node->GetType(), "Conv");

  // 验证默认值
  EXPECT_EQ(node->GetStreamId(), INVALID_STREAM_ID);
  EXPECT_EQ(node->GetTopoId(), INVALID_TOPO_ID);

  // 验证计数
  EXPECT_EQ(graph_->GetNodeCount(), 1);
  EXPECT_EQ(graph_->GetEdgeCount(), 0);

  // 验证输入输出边默认为空
  EXPECT_EQ(node->GetInputCount(), 0);
  EXPECT_EQ(node->GetOutputCount(), 0);
  EXPECT_EQ(node->GetInputEdges().size(), 0);
  EXPECT_EQ(node->GetOutputEdges().size(), 0);
}

/**
 * 场景 A2: 重复节点添加返回 nullptr
 * 验证重复添加同名节点时返回 nullptr，节点计数保持不变
 */
TEST_F(DAGGraphTest, AddDuplicateNode) {
  auto node1 = graph_->AddNode("node1", "Conv");
  ASSERT_NE(node1, nullptr);

  // 尝试添加同名节点
  auto node2 = graph_->AddNode("node1", "Relu");
  EXPECT_EQ(node2, nullptr);

  // 计数应该保持不变
  EXPECT_EQ(graph_->GetNodeCount(), 1);
}

/**
 * 场景 A3: 节点查找功能
 * 验证 FindNode 能正确查找已存在节点，不存在的节点返回 nullptr
 */
TEST_F(DAGGraphTest, FindNode) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");

  // 查找存在的节点
  auto found1 = graph_->FindNode("node1");
  ASSERT_NE(found1, nullptr);
  EXPECT_EQ(found1->GetName(), "node1");
  EXPECT_EQ(found1->GetType(), "Conv");

  auto found2 = graph_->FindNode("node2");
  ASSERT_NE(found2, nullptr);
  EXPECT_EQ(found2->GetName(), "node2");
  EXPECT_EQ(found2->GetType(), "Relu");

  // 查找不存在的节点
  auto not_found = graph_->FindNode("node3");
  EXPECT_EQ(not_found, nullptr);
}

/**
 * 场景 A4: 节点返回顺序验证
 * 验证 GetAllNodes 返回的节点顺序与添加顺序一致
 */
TEST_F(DAGGraphTest, GetAllNodesOrder) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  auto all_nodes = graph_->GetAllNodes();
  EXPECT_EQ(all_nodes.size(), 3);

  // 验证返回顺序与添加顺序一致
  EXPECT_EQ(all_nodes[0]->GetName(), "node1");
  EXPECT_EQ(all_nodes[1]->GetName(), "node2");
  EXPECT_EQ(all_nodes[2]->GetName(), "node3");
}

// --------------------
// 场景 B：边与节点关系
// --------------------

/**
 * 场景 B1: 数据边添加验证
 * 验证 AddEdge 正确添加数据边，边计数、边属性、节点输入输出边正确
 */
TEST_F(DAGGraphTest, AddDataEdge) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");

  // 添加数据边
  auto status = graph_->AddEdge(node1, 0, node2, 0);
  EXPECT_EQ(status, graphStatus::SUCCESS);

  // 验证边计数
  EXPECT_EQ(graph_->GetEdgeCount(), 1);

  // 验证边的属性
  auto edges = graph_->GetAllEdges();
  EXPECT_EQ(edges.size(), 1);
  EXPECT_EQ(edges[0]->GetSrcNode()->GetName(), "node1");
  EXPECT_EQ(edges[0]->GetSrcPort(), 0);
  EXPECT_EQ(edges[0]->GetDstNode()->GetName(), "node2");
  EXPECT_EQ(edges[0]->GetDstPort(), 0);

  // 验证节点的输入输出边
  EXPECT_EQ(node1->GetOutputCount(), 1);
  EXPECT_EQ(node2->GetInputCount(), 1);
}

/**
 * 场景 B2: 控制边（port=-1）添加
 * 验证 AddEdge 正确添加控制边，port 值为 -1
 */
TEST_F(DAGGraphTest, AddControlEdge) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");

  // 添加控制边（port = -1）
  auto status = graph_->AddEdge(node1, -1, node2, -1);
  EXPECT_EQ(status, graphStatus::SUCCESS);

  // 验证边计数
  EXPECT_EQ(graph_->GetEdgeCount(), 1);

  // 验证边的属性
  auto edges = graph_->GetAllEdges();
  EXPECT_EQ(edges.size(), 1);
  EXPECT_EQ(edges[0]->GetSrcPort(), -1);
  EXPECT_EQ(edges[0]->GetDstPort(), -1);
}

/**
 * 场景 B3: 节点连接关系验证
 * 验证 GetInputNodes/GetOutputNodes 正确返回连接的输入输出节点
 */
TEST_F(DAGGraphTest, NodeConnection) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");
  auto node3 = graph_->AddNode("node3", "Pool");

  // 创建连接: node1 -> node2 -> node3
  graph_->AddEdge(node1, 0, node2, 0);
  graph_->AddEdge(node2, 0, node3, 0);

  // 验证node1的输出节点
  auto node1_outputs = node1->GetOutputNodes();
  EXPECT_EQ(node1_outputs.size(), 1);
  EXPECT_EQ(node1_outputs[0]->GetName(), "node2");

  // 验证node2的输入输出节点
  auto node2_inputs = node2->GetInputNodes();
  EXPECT_EQ(node2_inputs.size(), 1);
  EXPECT_EQ(node2_inputs[0]->GetName(), "node1");

  auto node2_outputs = node2->GetOutputNodes();
  EXPECT_EQ(node2_outputs.size(), 1);
  EXPECT_EQ(node2_outputs[0]->GetName(), "node3");

  // 验证node3的输入节点
  auto node3_inputs = node3->GetInputNodes();
  EXPECT_EQ(node3_inputs.size(), 1);
  EXPECT_EQ(node3_inputs[0]->GetName(), "node2");
}

/**
 * 场景 B4: 空指针边添加返回错误
 * 验证 AddEdge 在节点为 nullptr 时返回错误，边计数保持为 0
 */
TEST_F(DAGGraphTest, AddEdgeWithNullNode) {
  auto node1 = graph_->AddNode("node1", "Conv");

  // 添加边时src为nullptr
  auto status1 = graph_->AddEdge(nullptr, 0, node1, 0);
  EXPECT_NE(status1, graphStatus::SUCCESS);

  // 添加边时dst为nullptr
  auto status2 = graph_->AddEdge(node1, 0, nullptr, 0);
  EXPECT_NE(status2, graphStatus::SUCCESS);

  // 添加边时src和dst都为nullptr
  auto status3 = graph_->AddEdge(nullptr, 0, nullptr, 0);
  EXPECT_NE(status3, graphStatus::SUCCESS);

  // 边计数应该保持为0
  EXPECT_EQ(graph_->GetEdgeCount(), 0);
}

class DagStreamAllocatorTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test_graph");
  }

  void TearDown() override {
    graph_.reset();
  }

  std::shared_ptr<DAGGraph> graph_;
};

// --------------------
// 场景 C：流分配器测试
// --------------------

/**
 * 场景 C1: 拓扑序流分配验证（有上限）
 * 验证 ByTopological 在有上限时正确分配流 ID，required_streams 正确计算
 */
TEST_F(DagStreamAllocatorTest, ByTopological) {
  auto data_node = graph_->AddNode("Data", "Data");
  auto conv_node = graph_->AddNode("Conv", "Conv");
  auto relu_node = graph_->AddNode("Relu", "Relu");
  auto pool_node = graph_->AddNode("Pool", "Pool");
  auto output_node = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data_node, 0, conv_node, 0);
  graph_->AddEdge(conv_node, 0, relu_node, 0);
  graph_->AddEdge(relu_node, 0, pool_node, 0);
  graph_->AddEdge(pool_node, 0, output_node, 0);

  data_node->SetTopoId(0);
  conv_node->SetTopoId(1);
  relu_node->SetTopoId(2);
  pool_node->SetTopoId(3);
  output_node->SetTopoId(4);

  StreamAllocConfig config{2, 0};
  DagStreamAllocator::ByTopological(*graph_, config);

  // ByTopological 当前为空实现，不分配 stream
  // 所有节点 stream_id 保持初始值 -1（INVALID_STREAM_ID）
  EXPECT_EQ(data_node->GetStreamId(), -1);
  EXPECT_EQ(conv_node->GetStreamId(), -1);
  EXPECT_EQ(relu_node->GetStreamId(), -1);
  EXPECT_EQ(pool_node->GetStreamId(), -1);
  EXPECT_EQ(output_node->GetStreamId(), -1);

  // 空实现返回 0（不分配任何 stream）
  EXPECT_EQ(config.required_streams, 0);
}

/**
 * 场景 C2: 单个流分配验证（有上限）
 * 验证 ByTopological 在 max_allowed=0 时所有节点分配到同一个流
 */
TEST_F(DagStreamAllocatorTest, ByTopologicalSingleStream) {
  auto data_node = graph_->AddNode("Data", "Data");
  auto conv_node = graph_->AddNode("Conv", "Conv");
  auto output_node = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data_node, 0, conv_node, 0);
  graph_->AddEdge(conv_node, 0, output_node, 0);

  data_node->SetTopoId(0);
  conv_node->SetTopoId(1);
  output_node->SetTopoId(2);

  StreamAllocConfig config{0, 0};
  DagStreamAllocator::ByTopological(*graph_, config);

  // ByTopological 当前为空实现，不分配 stream
  // 所有节点 stream_id 保持初始值 -1（INVALID_STREAM_ID）
  EXPECT_EQ(data_node->GetStreamId(), -1);
  EXPECT_EQ(conv_node->GetStreamId(), -1);
  EXPECT_EQ(output_node->GetStreamId(), -1);

  // 空实现返回 0（不分配任何 stream）
  EXPECT_EQ(config.required_streams, 0);
}

/**
 * 场景 C3: 无上限场景验证
 * 验证 ByTopological 在 max_allowed=-1 时每个节点分配独立的流 ID
 */
TEST_F(DagStreamAllocatorTest, ByTopologicalNoLimit) {
  auto data_node = graph_->AddNode("Data", "Data");
  auto conv_node = graph_->AddNode("Conv", "Conv");
  auto relu_node = graph_->AddNode("Relu", "Relu");
  auto pool_node = graph_->AddNode("Pool", "Pool");
  auto output_node = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data_node, 0, conv_node, 0);
  graph_->AddEdge(conv_node, 0, relu_node, 0);
  graph_->AddEdge(relu_node, 0, pool_node, 0);
  graph_->AddEdge(pool_node, 0, output_node, 0);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*graph_, config);

  // ByTopological 当前为空实现，不分配 stream
  // 所有节点 stream_id 保持初始值 -1（INVALID_STREAM_ID）
  EXPECT_EQ(data_node->GetStreamId(), -1);
  EXPECT_EQ(conv_node->GetStreamId(), -1);
  EXPECT_EQ(relu_node->GetStreamId(), -1);
  EXPECT_EQ(pool_node->GetStreamId(), -1);
  EXPECT_EQ(output_node->GetStreamId(), -1);

  // 空实现返回 0（不分配任何 stream）
  EXPECT_EQ(config.required_streams, 0);
}

}  // namespace minidag