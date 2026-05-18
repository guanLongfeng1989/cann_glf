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
#include "faker/space_registry_faker.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "es_ge_test_ops.h"
#include "graph/utils/graph_utils_ex.h"
#include "framework/common/types.h"
#include "jit_execution/exe_points/execution_order.h"
#include "jit_execution/exe_points/execution_point.h"
#include "api/session/jit_execution/utils/jit_infer_utils.h"
#include "framework/ge_runtime_stub/include/common/compliant_share_graph.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"
#include "tests/framework/ge_runtime_stub/include/common/summary_checker.h"
#include "tests/framework/ge_runtime_stub/include/faker/space_registry_faker.h"
#include "jit_execution/utils/partitioner/binary_partitioner.h"
#include "graph/passes/graph_builder_utils.h"
#include "graph/utils/graph_dump_utils.h"
#include "graph/attribute_group/attr_group_symbolic_desc.h"
#include "common/plugin/ge_make_unique_util.h"
#include "graph/ge_local_context.h"
#include "ge/ge_api_types.h"
#include "opt_info/ge_opt_info.h"
#include <vector>
#include <stack>
using namespace std;
using namespace testing;
using namespace ge;

std::vector<NodePtr> getPreviousNodes(ComputeGraphPtr graph, size_t nodeNum);

class JitFullPartitionUT : public testing::Test {
 protected:
  void SetUp() override {
    gert::SpaceRegistryFaker::CreateDefaultSpaceRegistryImpl2();
    // 设置 SOC_VERSION，让 GeOptInfo::SetOptInfo() 成功
    std::map<std::string, std::string> options = {{ge::SOC_VERSION, "Ascend910"}};
    GetThreadLocalContext().SetGlobalOption(options);
  }
  void TearDown() override {
  }
};

ComputeGraphPtr BuildAddAbsReLuReshapeAbsGraph(const vector<int64_t> &shape) {
  auto graph = std::unique_ptr<EsCGraphBuilder, void (*)(EsCGraphBuilder *)>(EsCreateGraphBuilder("graph"), EsDestroyGraphBuilder);

  const auto data0 = EsCreateGraphInput(graph.get(), 0);
  EsSetShape(data0, shape.data(), static_cast<int64_t>(shape.size()));
  const auto abs0 = EsAbs(data0);
  const auto add = EsAdd(abs0, abs0);
  const auto abs = EsAbs(add);
  const auto relu = EsRelu(abs);
  const auto reshape = EsReshape(relu, relu, 3, 3);
  const auto abs1 = EsAbs(reshape);
  EsSetGraphOutput(abs1, 0);

  const auto ge_graph = std::unique_ptr<Graph>(static_cast<Graph *>(static_cast<void *>(EsBuildGraphAndReset(graph.get()))));
  GE_ASSERT_NOTNULL(ge_graph);
  return GraphUtilsEx::GetComputeGraph(*ge_graph);
}

/**
 * 包含可推导的二类算子的图推导前置, 推导时到该节点断图
 * 输入8个节点的图，二类算子为reshape，断图在输出节点，输出7个节点的sliced图,输出3个节点的remaining图
 * 分别对sliced图与remaining图再做推导，保证推导结果符合预期
 *       data
 *        |
 *       abs0
 *        ||
 *       add
 *        |
 *       abs
 *        |
 *       reLu
 *        ||
 *      reshape
 *        |
 *       abs
 *        |
 *      netoutput
 *
 */
TEST_F(JitFullPartitionUT, return_partition_two_graph_can_infer_success_when_origin_graph_infered_not_full) {
  const auto graph = BuildAddAbsReLuReshapeAbsGraph({-1, -1, -1});
  ASSERT_NE(graph, nullptr);
  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({4, 5, 6})));
  td.SetOriginShape((GeShape({4, 5, 6})));
  inputs.emplace_back(td);
  auto abs5 = graph->FindNode("Abs_5");
  abs5->GetOpDesc()->MutableInputDesc(0)->SetOriginShape(GeShape({-1,-1,-1}));
  abs5->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape({-1,-1,-1}));
  
  std::vector<NodePtr> nodes = getPreviousNodes(graph, 6);
  
  std::vector<NodePtr> infered_nodes;
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(graph, inputs, infered_nodes), SUCCESS);
  ASSERT_EQ(infered_nodes, nodes);  

  PartionResult partition_result;
  ASSERT_EQ(BinaryPartitioner::Partition(graph, infered_nodes, partition_result), SUCCESS);

  // check sliced graph
  EXPECT_EQ(partition_result.sliced_graph->GetAllNodes().size(), 7);
  // check remaining graph
  EXPECT_EQ(partition_result.remaining_graph->GetAllNodes().size(), 3);
  // check io
  EXPECT_EQ(partition_result.out_idx_2_in_idxs.size(), 1);

  // infer sliced_graph
  infered_nodes.clear();
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(partition_result.sliced_graph, inputs, infered_nodes), SUCCESS);
  for (size_t i = 0; i < nodes.size(); ++i) {
    ASSERT_EQ(infered_nodes.at(i)->GetName(), nodes.at(i)->GetName());
  }

  // infer remaining_graph
  infered_nodes.clear();
  std::vector<NodePtr> uninfered_nodes;
  for (auto it : partition_result.remaining_graph->GetAllNodes()) {
    uninfered_nodes.push_back(it);
  }
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(partition_result.remaining_graph, inputs, infered_nodes), SUCCESS);
  for (size_t i = 0; i < infered_nodes.size(); ++i) {
    ASSERT_EQ(infered_nodes.at(i)->GetName(), uninfered_nodes.at(i)->GetName());
  }
}

/**
 *           data
 *            |
 *           abs0
 *            ||
 *           add
 *          /   \
 *       relu0  relu1
 *        |       |
 *       abs1   abs2
 *        |       |
 *    output0  output1
 */
TEST_F(JitFullPartitionUT, return_partition_one_graph) {
  const auto graph = cg::BuildAbsAddReluReluGraph({-1, -1, -1});
  ASSERT_NE(graph, nullptr);
  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({4, 5, 6})));
  td.SetOriginShape((GeShape({4, 5, 6})));
  inputs.emplace_back(td);

  std::vector<NodePtr> nodes;
  for (const auto &node : graph->GetDirectNode()) {
    nodes.push_back(node);
  }
  std::sort(nodes.begin(), nodes.end());

  std::vector<NodePtr> infered_nodes;
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(graph, inputs, infered_nodes), SUCCESS);
  std::sort(infered_nodes.begin(), infered_nodes.end());
  ASSERT_EQ(infered_nodes, nodes);

  PartionResult partition_result;
  ASSERT_EQ(BinaryPartitioner::Partition(graph, infered_nodes, partition_result), SUCCESS);

  // check sliced graph
  EXPECT_EQ(partition_result.sliced_graph->GetAllNodes().size(), 8);
  // check remaining graph
  EXPECT_EQ(partition_result.remaining_graph, nullptr);

  // infer sliced_graph again
  infered_nodes.clear();
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(partition_result.sliced_graph, inputs, infered_nodes), SUCCESS);
  std::sort(infered_nodes.begin(), infered_nodes.end());
  ASSERT_EQ(infered_nodes, nodes);
  for (size_t i = 0; i < infered_nodes.size(); ++i) {
    ASSERT_EQ(infered_nodes.at(i)->GetName(), nodes.at(i)->GetName());
  }
}

/**
 * 包含可推导的二类算子的图推导前置, 推导时到该节点不断图，继续向后推导
 * 输入7个节点的图，二类算子为reshape，断图在输出节点，输出7个节点的子图
 *       data
 *        |
 *       abs0
 *        ||
 *       add
 *        |
 *       abs
 *        |
 *       reLu
 *        ||
 *      reshape
 *        |
 *      netoutput
 *
 */
ComputeGraphPtr BuildAddAbsReLuReshapeGraph2(const vector<int64_t> &shape) {
  auto graph = std::unique_ptr<EsCGraphBuilder, void (*)(EsCGraphBuilder *)>(EsCreateGraphBuilder("graph"), EsDestroyGraphBuilder);

  const auto data0 = EsCreateGraphInput(graph.get(), 0);
  EsSetShape(data0, shape.data(), static_cast<int64_t>(shape.size()));
  const auto abs0 = EsAbs(data0);
  const auto add = EsAdd(abs0, abs0);
  const auto abs = EsAbs(add);
  const auto relu = EsRelu(abs);
  const auto reshape = EsReshape(relu, data0, 3, 3);
  EsSetGraphOutput(reshape, 0);

  const auto ge_graph = std::unique_ptr<Graph>(static_cast<Graph *>(static_cast<void *>(EsBuildGraphAndReset(graph.get()))));
  GE_ASSERT_NOTNULL(ge_graph);
  return GraphUtilsEx::GetComputeGraph(*ge_graph);
}
TEST_F(JitFullPartitionUT, return_partition_two_graph_conatins_uninferable_reshape) {
  const auto graph = BuildAddAbsReLuReshapeGraph2({-1, -1, -1});
  ASSERT_NE(graph, nullptr);
  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({4, 5, 6})));
  td.SetOriginShape((GeShape({4, 5, 6})));
  inputs.emplace_back(td);
  auto output = graph->GetOrUpdateNetOutputNode();
  ASSERT_NE(output, nullptr);
  output->GetOpDesc()->MutableInputDesc(0)->SetOriginShape(GeShape({-1, -1, -1}));
  output->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape({-1, -1, -1}));

  std::vector<NodePtr> nodes = getPreviousNodes(graph, 7);
  std::sort(nodes.begin(), nodes.end());

  std::vector<NodePtr> infered_nodes;
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(graph, inputs, infered_nodes), SUCCESS);
  std::sort(infered_nodes.begin(), infered_nodes.end());
  ASSERT_EQ(infered_nodes, nodes);

  PartionResult partition_result;
  ASSERT_EQ(BinaryPartitioner::Partition(graph, infered_nodes, partition_result), SUCCESS);

  // check sliced graph
  EXPECT_EQ(partition_result.sliced_graph->GetAllNodes().size(), 7);
  // check remaining graph
  EXPECT_EQ(partition_result.remaining_graph, nullptr);

  // infer sliced_graph again
  infered_nodes.clear();
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(partition_result.sliced_graph, inputs, infered_nodes), SUCCESS);
  std::sort(infered_nodes.begin(), infered_nodes.end());
  for (size_t i = 0; i < infered_nodes.size(); ++i) {
    ASSERT_EQ(infered_nodes.at(i)->GetName(), nodes.at(i)->GetName());
  }
}

/**
 * 包含可推导的二类算子的图推导前置, 推导时到该节点不断图，继续向后推导
 * 输入8个节点的图，二类算子为reshape，且value参数是常量const，断图在输出节点，输出8个节点的sliced图,输出0个节点的remaining图
 * 对sliced图再做推导，保证推导结果符合预期
 *       data
 *        |
 *       abs0
 *        ||
 *       add
 *        |
 *       abs
 *        |
 *       reLu  const
 *        |    /
 *      reshape
 *        |
 *      netoutput
 *
 */
TEST_F(JitFullPartitionUT, return_partition_one_graph_can_infer_success_when_origin_graph_infered_full) {
  auto graph = std::unique_ptr<EsCGraphBuilder, void (*)(EsCGraphBuilder *)>(EsCreateGraphBuilder("graph"), EsDestroyGraphBuilder);
  auto data0 = EsCreateGraphInputWithDetails(graph.get(), 0, "data0", nullptr, C_DT_FLOAT, C_FORMAT_ND, nullptr, 0);
  std::vector<int64_t> shape = {-1, -1, -1, -1, -1};
  EsSetShape(data0, shape.data(), static_cast<int64_t>(shape.size()));
  es::EsTensorHolder data0_holder(data0);
  const auto abs0 = es::Abs(data0_holder);
  const auto add = es::Add(abs0, abs0);
  const auto abs = es::Abs(add);
  const auto relu = es::Relu(abs);

  std::vector<int64_t> dims_data{1, 1, 3, 3, -1};
  int64_t dims_size = 5;
  es::EsTensorHolder const_0(EsCreateConstInt64(graph.get(), dims_data.data(), &dims_size, 1));

  auto reshape = es::Reshape(relu, const_0, 0, -1);
  EsSetGraphOutput(reshape.GetCTensorHolder(), 0);

  auto ge_graph = std::unique_ptr<Graph>(static_cast<Graph *>(static_cast<void *>(EsBuildGraphAndReset(graph.get()))));
  ASSERT_NE(ge_graph, nullptr);
  const auto computerGraph = GraphUtilsEx::GetComputeGraph(*ge_graph);
  ASSERT_NE(computerGraph, nullptr);

  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({4, 5, 5, 5, 6})));
  td.SetOriginShape((GeShape({4, 5, 5, 5, 6})));
  inputs.emplace_back(td);

  auto reshape_op_0 = computerGraph->FindFirstNodeMatchType("Reshape");
  ASSERT_NE(reshape_op_0, nullptr);
  auto reshape_op_desc0 = reshape_op_0->GetOpDesc();
  reshape_op_desc0->MutableInputDesc(0)->SetDataType(DT_INT64);
  reshape_op_desc0->MutableInputDesc(1)->SetDataType(DT_INT64);

  std::vector<NodePtr> nodes;
  for (const auto &node : computerGraph->GetDirectNode()) {
    nodes.push_back(node);
  }

  std::vector<NodePtr> infered_nodes;
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(computerGraph, inputs, infered_nodes), SUCCESS);
  ASSERT_EQ(infered_nodes, nodes);

  PartionResult partition_result;
  ASSERT_EQ(BinaryPartitioner::Partition(computerGraph, infered_nodes, partition_result), SUCCESS);
  // check sliced graph
  EXPECT_EQ(partition_result.sliced_graph->GetAllNodes().size(), 8);
  // check remaining graph
  EXPECT_EQ(partition_result.remaining_graph, nullptr);
  // check io
  EXPECT_EQ(partition_result.out_idx_2_in_idxs.size(), 0);

  // infer sliced_graph
  infered_nodes.clear();
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(partition_result.sliced_graph, inputs, infered_nodes), SUCCESS);
  ASSERT_EQ(infered_nodes, nodes);
}

/**
 * 包含不可推导的二类算子的图推导前置, 推导时到该节点断图
 * 剩余节点存在继续推导的情况（手动构造abs输出有符号），inferednode与uninfernode存在成环情况
 * 输入8个节点的图，二类算子为reshape
 * 输出切图失败，因为存在成环
 *       data0
 *        |
 *       reLu
 *        ||
 *      reshape
 *        |
 *       reLu
 *        |
 *       abs   data1
 *          \   /
 *           add
 *            |
 *          netout
 */
TEST_F(JitFullPartitionUT, return_partition_two_graph_can_infer_success_when_origin_graph_uninfernode_output_has_symbol) {
  auto graph = std::unique_ptr<EsCGraphBuilder, void (*)(EsCGraphBuilder *)>(EsCreateGraphBuilder("graph"), EsDestroyGraphBuilder);

  const auto data0 = EsCreateGraphInput(graph.get(), 0);
  const auto data1 = EsCreateGraphInput(graph.get(), 1);
  std::vector<int64_t> shape = {-1, -1, -1};
  EsSetShape(data0, shape.data(), static_cast<int64_t>(shape.size()));
  EsSetShape(data1, shape.data(), static_cast<int64_t>(shape.size()));
  const auto relu = EsRelu(data0);
  const auto reshape = EsReshape(relu, relu, 3, 3);
  const auto relu1 = EsRelu(reshape);
  const auto abs = EsAbs(relu1);
  const auto add = EsAdd(abs, data1);

  EsSetGraphOutput(add, 0);

  const auto ge_graph = std::unique_ptr<Graph>(static_cast<Graph *>(static_cast<void *>(EsBuildGraphAndReset(graph.get()))));
  ASSERT_NE(ge_graph, nullptr);
  const auto computerGraph = GraphUtilsEx::GetComputeGraph(*ge_graph);
  ASSERT_NE(computerGraph, nullptr);

  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({4, 5, 6})));
  td.SetOriginShape((GeShape({4, 5, 6})));
  inputs.emplace_back(td);
  inputs.emplace_back(td);
  auto abs5 = computerGraph->FindNode("Abs_3");
  abs5->GetOpDesc()->MutableInputDesc(0)->SetOriginShape(GeShape({-1,-1,-1}));
  abs5->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape({-1,-1,-1}));
  auto attr = abs5->GetOpDesc()->MutableOutputDesc(0)->GetOrCreateAttrsGroup<SymbolicDescAttr>(); // 模拟构造abs节点不依赖输入能继续推导
  ASSERT_NE(attr, nullptr);
  auto add3 = computerGraph->FindNode("Add_4");
  add3->GetOpDesc()->MutableInputDesc(1)->SetOriginShape(GeShape({-1,-1,-1}));
  add3->GetOpDesc()->MutableInputDesc(1)->SetShape(GeShape({-1,-1,-1}));
  
  
  std::vector<NodePtr> infered_nodes;
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(computerGraph, inputs, infered_nodes), SUCCESS);

  PartionResult partition_result;
  ASSERT_EQ(BinaryPartitioner::Partition(computerGraph, infered_nodes, partition_result), SUCCESS);
}

/**
 * 包含不可推导的二类算子的图推导前置, 推导时到该节点断图，const节点断在上一张图中
 * 剩余节点仍然存在二类算子继续推导的情况，期望剩余节点能完成推导，const继承到下一张图的输入
 *       data0
 *        |
 *       reLu
 *        ||
 *      reshape    const
 *          \      /
 *          reshape
 *             |
 *            relu
 *             |
 *           netout
 */
TEST_F(JitFullPartitionUT, return_partition_second_graph_can_infer_success_when_origin_graph_second_reshape_has_const_input) {
  auto graph = std::unique_ptr<EsCGraphBuilder, void (*)(EsCGraphBuilder *)>(EsCreateGraphBuilder("graph"), EsDestroyGraphBuilder);

  const auto data0 = EsCreateGraphInput(graph.get(), 0);
  std::vector<int64_t> shape = {-1, -1, -1, -1, -1};
  EsSetShape(data0, shape.data(), static_cast<int64_t>(shape.size()));
  es::EsTensorHolder data0_holder(data0);
  const auto relu = es::Relu(data0_holder);
  const auto reshape = es::Reshape(relu, relu, 0, -1);
  std::vector<int64_t> dims_data{1, 1, 3, 3, -1};
  int64_t dims_size = 5;
  es::EsTensorHolder const_0(EsCreateConstInt64(graph.get(), dims_data.data(), &dims_size, 1));

  auto reshape1 = es::Reshape(reshape, const_0, 0, -1);
  const auto relu1 = es::Relu(reshape1);
  EsSetGraphOutput(relu1.GetCTensorHolder(), 0);

  const auto ge_graph = std::unique_ptr<Graph>(static_cast<Graph *>(static_cast<void *>(EsBuildGraphAndReset(graph.get()))));
  ASSERT_NE(ge_graph, nullptr);
  const auto computerGraph = GraphUtilsEx::GetComputeGraph(*ge_graph);
  ASSERT_NE(computerGraph, nullptr);

  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({4, 5, 5, 5, 6})));
  td.SetOriginShape((GeShape({4, 5, 5, 5, 6})));
  inputs.emplace_back(td);
  auto reshape2 = computerGraph->FindNode("Reshape_3");
  reshape2->GetOpDesc()->MutableInputDesc(0)->SetOriginShape(GeShape({-1,-1,-1,-1,-1}));
  reshape2->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape({-1,-1,-1,-1,-1}));
  auto reshape_op_desc0 = reshape2->GetOpDesc();
  reshape_op_desc0->MutableInputDesc(0)->SetDataType(DT_INT64);
  reshape_op_desc0->MutableInputDesc(1)->SetDataType(DT_INT64);
  
  std::vector<NodePtr> nodes = getPreviousNodes(computerGraph, 4);
  std::vector<NodePtr> infered_nodes;
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(computerGraph, inputs, infered_nodes), SUCCESS);

  PartionResult partition_result;
  ASSERT_EQ(BinaryPartitioner::Partition(computerGraph, infered_nodes, partition_result), SUCCESS);

  // check sliced graph
  EXPECT_EQ(partition_result.sliced_graph->GetAllNodes().size(), 5);
  // check remaining graph
  EXPECT_EQ(partition_result.remaining_graph->GetAllNodes().size(), 5);
  // check io
  EXPECT_EQ(partition_result.out_idx_2_in_idxs.size(), 1);

  // infer sliced_graph
  infered_nodes.clear();
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(partition_result.sliced_graph, inputs, infered_nodes), SUCCESS);
  for (size_t i = 0; i < nodes.size(); ++i) {
    ASSERT_EQ(infered_nodes.at(i)->GetName(), nodes.at(i)->GetName());
  }

  // infer remaining_graph
  infered_nodes.clear();
  std::vector<NodePtr> uninfered_nodes;
  for (auto it : partition_result.remaining_graph->GetAllNodes()) {
    uninfered_nodes.push_back(it);
  }
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(partition_result.remaining_graph, inputs, infered_nodes), SUCCESS);
  ASSERT_EQ(infered_nodes.size(), 5);
  for (size_t i = 0; i < infered_nodes.size(); ++i) {
    ASSERT_EQ(infered_nodes.at(i)->GetName(), uninfered_nodes.at(i)->GetName());
  }
}

/**
 * 场景：reshape处于边界，shape输入来自data（非const）
 * 测试目标：验证完整切图流程（推导 + 切图结构 + ExecutionPoint）
 *
 * ==================== 原始模型结构 ====================
 *
 *       data0        data1
 *       (输入0)      (输入1)
 *         |             |
 *         |             |
 *        abs            |
 *         |             |
 *         +-----+-------+
 *               |
 *           reshape(abs, data1)
 *           (shape参数来自data1，无法符号化)
 *               |
 *              relu
 *               |
 *           netoutput
 *
 * ==================== 推导结果 ====================
 * infered_nodes = [data0, data1, abs, reshape] (4个节点)
 * uninfered_nodes = [relu, netoutput] (2个节点)
 *
 * ==================== 切图结果 ====================
 *
 * sliced_graph (EP0 - 第一张子图):
 * ┌─────────────────────────────────┐
 * │   data0      data1              │
 * │     |          |                │
 * │    abs         |                │
 * │     |          |                │
 * │     +----+-----+                │
 * │          |                      │
 * │      reshape                    │
 * │          |                      │
 * │      netoutput (临时)           │
 * └─────────────────────────────────┘
 * 输出: reshape输出 (1个输出端口)
 * 节点数: 5
 *
 * remaining_graph (EP1 - 第二张子图):
 * ┌─────────────────────────────────┐
 * │   Data (来自sliced_graph输出)   │
 * │          |                      │
 * │         relu                    │
 * │          |                      │
 * │      netoutput                  │
 * └─────────────────────────────────┘
 * 输入: 1个Data节点
 * 节点数: 3
 *
 * ==================== ExecutionPoint流程 ====================
 * EP0: IsLast=false, has remaining_graph
 *   └─> EP1: IsLast=true, no remaining_graph
 *         └─> nullptr (结束)
 */
TEST_F(JitFullPartitionUT, ReshapeAtBoundaryShouldSliceAndCreateTwoExecutionPoints) {
  // ========== 1. 构造模型 ==========
  auto graph = std::unique_ptr<EsCGraphBuilder, void (*)(EsCGraphBuilder *)>(EsCreateGraphBuilder("graph"), EsDestroyGraphBuilder);

  const auto data0 = EsCreateGraphInput(graph.get(), 0);
  const auto data1 = EsCreateGraphInput(graph.get(), 1);
  std::vector<int64_t> shape = {-1, -1, -1};
  EsSetShape(data0, shape.data(), static_cast<int64_t>(shape.size()));
  EsSetShape(data1, shape.data(), static_cast<int64_t>(shape.size()));

  const auto abs = EsAbs(data0);
  const auto reshape = EsReshape(abs, data1, 0, -1);
  const auto relu = EsRelu(reshape);
  EsSetGraphOutput(relu, 0);

  const auto ge_graph = std::unique_ptr<Graph>(static_cast<Graph *>(static_cast<void *>(EsBuildGraphAndReset(graph.get()))));
  ASSERT_NE(ge_graph, nullptr);
  const auto computerGraph = GraphUtilsEx::GetComputeGraph(*ge_graph);
  ASSERT_NE(computerGraph, nullptr);

  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({4, 5, 6})));
  td.SetOriginShape((GeShape({4, 5, 6})));
  inputs.emplace_back(td);
  inputs.emplace_back(td);

  // ========== 2. 验证推导结果 ==========
//  dlog_setlevel(-1, 0, 0);
  std::vector<NodePtr> infered_nodes;
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(computerGraph, inputs, infered_nodes), SUCCESS);
  ASSERT_EQ(infered_nodes.size(), 4);  // data0, data1, abs, reshape

  // ========== 3. 验证切图结构 ==========
  PartionResult partition_result;
  ASSERT_EQ(BinaryPartitioner::Partition(computerGraph, infered_nodes, partition_result), SUCCESS);

  EXPECT_EQ(partition_result.sliced_graph->GetAllNodes().size(), 5);
  EXPECT_EQ(partition_result.remaining_graph->GetAllNodes().size(), 3);
  EXPECT_EQ(partition_result.out_idx_2_in_idxs.size(), 1);

  // 验证sliced_graph可推导
  infered_nodes.clear();
  ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(partition_result.sliced_graph, inputs, infered_nodes), SUCCESS);
  ASSERT_EQ(infered_nodes.size(), 5);

  // ========== 4. 验证切图后的图结构 ==========
  // 验证remaining_graph的Data节点数量
  auto remaining_data_nodes = partition_result.remaining_graph->GetInputNodes();
  EXPECT_EQ(remaining_data_nodes.size(), 1);  // 只有1个Data输入（来自sliced_graph输出）
  
  // 验证remaining_graph的节点拓扑（relu + netoutput）
  auto relu_node = partition_result.remaining_graph->FindFirstNodeMatchType("Relu");
  ASSERT_NE(relu_node, nullptr);
  EXPECT_EQ(relu_node->GetInDataNodes().size(), 1);  // relu只有1个输入（来自Data）
  
  auto netoutput_node = partition_result.remaining_graph->GetOrUpdateNetOutputNode();
  ASSERT_NE(netoutput_node, nullptr);
  EXPECT_EQ(netoutput_node->GetInDataNodes().size(), 1);  // netoutput只有1个输入（来自relu）
  
  // 验证IO mapping正确性：sliced_graph的输出连接到remaining_graph的输入
  EXPECT_EQ(partition_result.out_idx_2_in_idxs.size(), 1);  // 只有1个连接
  auto io_mapping = partition_result.out_idx_2_in_idxs[0];
  EXPECT_EQ(io_mapping.first, 0);   // sliced_graph的第0个输出（reshape输出）
  EXPECT_EQ(io_mapping.second, 0);  // 连接到remaining_graph的第0个输入（Data节点）
}

/**
 * 辅助函数：将图的所有 Data 输入节点设置为 UnknownDimNum
 */
static void SetDataNodesToUnknownDimNum(const ComputeGraphPtr &graph) {
  for (const auto &node : graph->GetInputNodes()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc != nullptr) {
      auto output_desc = op_desc->MutableOutputDesc(0);
      output_desc->SetShape(GeShape({UNKNOWN_DIM_NUM}));
      output_desc->SetOriginShape(GeShape({UNKNOWN_DIM_NUM}));
    }
  }
}

/**
 * 辅助函数：构造指定数量的 inputs tensor
 */
static std::vector<GeTensor> CreateInputTensors(const std::vector<int64_t> &shape, size_t count) {
  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape(GeShape(shape));
  td.SetOriginShape(GeShape(shape));
  for (size_t i = 0; i < count; i++) {
    inputs.emplace_back(td);
  }
  return inputs;
}

/**
 * 测试递归切图到不能再切为止（循环形式，统一处理第一次和后续切图）
 * 
 * **注意：测试与真实业务流程的区别**
 * 
 * 真实业务流程（JitExecutor::Execute → ExecutionOrder::AddNewSlice）：
 * - 所有切图统一使用 InferSymbolForGraph
 * - InferSymbolForGraph 包含 PrepareBeforeInferSymbol → NormalizeGraph
 * - NormalizeGraph 会根据 inputs 更新 Data 节点 shape
 * 
 * 测试流程（简化版）：
 * - 第一次切图：使用 InferGraphAndGetInferredNodes（原始图 Data shape 已是 {-1,-1,-1}，不需要 NormalizeGraph）
 * - 后续切图：使用 InferSymbolForGraph（remaining_graph Data shape 是 dims=0，需要手动设置为 UnknownDimNum）
 * 
 * 为什么有区别？
 * - 测试环境中，切图后 remaining_graph 的 Data 节点继承的是 dims=0，不是动态 shape
 * - 需要手动设置为 UnknownDimNum 后才能进行 InferSymbolForGraph
 * - 真实环境中，Data 节点应该保持 UnknownDimNum 或被 NormalizeGraph 正确处理
 * 
 * 场景：2 个连续 reshape，每个都依赖动态 shape 输入
 * 期望：每次切图只切一个 reshape，直到只剩 Relu（可以推导）
 */
TEST_F(JitFullPartitionUT, MultipleContinuousReshapeShouldSliceRecursivelyWithDeterministicResult) {
  auto graph = std::unique_ptr<EsCGraphBuilder, void (*)(EsCGraphBuilder *)>(EsCreateGraphBuilder("graph"), EsDestroyGraphBuilder);

  const auto data0 = EsCreateGraphInput(graph.get(), 0);
  const auto data1 = EsCreateGraphInput(graph.get(), 1);
  const auto data2 = EsCreateGraphInput(graph.get(), 2);

  std::vector<int64_t> shape = {-1, -1, -1};
  EsSetShape(data0, shape.data(), static_cast<int64_t>(shape.size()));
  EsSetShape(data1, shape.data(), static_cast<int64_t>(shape.size()));
  EsSetShape(data2, shape.data(), static_cast<int64_t>(shape.size()));

  const auto abs = EsAbs(data0);
  const auto reshape1 = EsReshape(abs, data1, 0, -1);
  const auto reshape2 = EsReshape(reshape1, data2, 0, -1);
  const auto relu = EsRelu(reshape2);

  EsSetGraphOutput(relu, 0);

  const auto ge_graph = std::unique_ptr<Graph>(static_cast<Graph *>(static_cast<void *>(EsBuildGraphAndReset(graph.get()))));
  ASSERT_NE(ge_graph, nullptr);
  const auto compute_graph = GraphUtilsEx::GetComputeGraph(*ge_graph);
  ASSERT_NE(compute_graph, nullptr);

  // 切图参数配置（包括第一次和后续切图）
  struct PartitionConfig {
    std::vector<int64_t> input_shape;    // 输入 shape
    size_t input_count;                   // 输入数量
    bool is_first;                        // 是否是第一次切图
    size_t expected_sliced_nodes;         // 期望的 sliced_graph 节点数
    size_t expected_remaining_nodes;      // 期望的 remaining_graph 节点数（0 表示 nullptr）
  };

  std::vector<PartitionConfig> configs = {
    {{4, 5, 6}, 3, true,  6, 5},   // 第1次：原始图，3个输入，sliced=6, remaining=5
    {{120},    2, false, 4, 3},   // 第2次：2个输入，sliced=4, remaining=3
    {{10},     1, false, 3, 0}    // 第3次：1个输入，sliced=3, remaining=nullptr (切图结束)
  };

  ComputeGraphPtr current_graph = compute_graph;
  PartionResult current_partition;

  for (const auto &config : configs) {
    // 1. 第一次切图不需要设置 UnknownDimNum，后续切图需要
    if (!config.is_first) {
      SetDataNodesToUnknownDimNum(current_graph);
    }

    // 2. 构造 inputs
    auto inputs = CreateInputTensors(config.input_shape, config.input_count);

    // 3. 执行推导和切图（第一次用 InferGraphAndGetInferredNodes，后续用 InferSymbolForGraph）
    std::vector<NodePtr> infered_nodes;
    if (config.is_first) {
      ASSERT_EQ(JitInferUtils::InferGraphAndGetInferredNodes(current_graph, inputs, infered_nodes), SUCCESS);
    } else {
      ASSERT_EQ(JitInferUtils::InferSymbolForGraph(current_graph, inputs, infered_nodes), SUCCESS);
    }
    
    PartionResult next_partition;
    ASSERT_EQ(BinaryPartitioner::Partition(current_graph, infered_nodes, next_partition), SUCCESS);

    // 4. 验证切图结果
    EXPECT_EQ(next_partition.sliced_graph->GetAllNodes().size(), config.expected_sliced_nodes);
    
    if (config.expected_remaining_nodes == 0) {
      EXPECT_EQ(next_partition.remaining_graph, nullptr);
    } else {
      EXPECT_EQ(next_partition.remaining_graph->GetAllNodes().size(), config.expected_remaining_nodes);
    }

    // 5. 更新状态，继续下一轮循环
    current_graph = next_partition.remaining_graph;
    current_partition = next_partition;

    // 6. 如果 remaining_graph 为 nullptr，切图结束
    if (current_partition.remaining_graph == nullptr) {
      break;
    }
  }
}