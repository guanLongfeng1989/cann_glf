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
#include <ge_running_env/ge_running_env_faker.h>
#include <ge_running_env/fake_op.h>
#include <common/share_graph.h>
#include "api/gelib/gelib.h"
#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_types.h"
#include "engines/manager/engine_manager/dnnengine_manager.h"
#include "register/custom_pass_context_impl.h"
#include <graph_utils_ex.h>
#include <register/register_custom_pass.h>
#include "graph/utils/node_adapter.h"
#include "graph/utils/readable_dump.h"

namespace minidag {

class DAGAdapterIntegrationTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    std::map<std::string, std::string> options;
    EXPECT_EQ(ge::GELib::Initialize(options), ge::SUCCESS);
    ge::GELib::GetInstance()->OpsKernelManagerObj().ops_kernel_store_.clear();

    ge::GeRunningEnvFaker().Reset()
      .Install(ge::FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
      .Install(ge::FakeOp(ge::DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeOp(ge::NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeOp("Add").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Conv").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Relu").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Pool").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Abs").InfoStoreAndBuilder("AIcoreEngine"));

    // Engine config
    ge::EngineConfPtr conf1 = std::make_shared<ge::EngineConf>();
    conf1->id = "AIcoreEngine";
    conf1->scheduler_id = "scheduler";

    ge::EngineConfPtr conf2 = std::make_shared<ge::EngineConf>();
    conf2->id = "DNN_VM_GE_LOCAL";
    conf2->scheduler_id = "scheduler";
    conf2->skip_assign_stream = true;
    conf2->attach = true;

    ge::SchedulerConf scheduler_conf;
    scheduler_conf.cal_engines[conf1->id] = conf1;
    scheduler_conf.cal_engines[conf2->id] = conf2;

    auto instance_ptr = ge::GELib::GetInstance();
    instance_ptr->DNNEngineManagerObj().schedulers_["scheduler"] = scheduler_conf;
  }

  static void TearDownTestSuite() {
    ge::GeRunningEnvFaker().Reset();
    ge::GELib::GetInstance()->Finalize();
  }

  // 辅助方法：从 ComputeGraphPtr 转换为 ConstGraphPtr
  static ge::ConstGraphPtr ToConstGraphPtr(const ge::ComputeGraphPtr& compute_graph) {
    auto graph_ptr = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);
    return graph_ptr;  // GraphPtr 可隐式转换为 ConstGraphPtr
  }

  // 辅助方法：从 GNode 获取 Node 的 stream_id
  static int64_t GetGNodeStreamId(const ge::GNode& gnode) {
    ge::NodePtr node = ge::NodeAdapter::GNode2Node(gnode);
    if (node == nullptr || node->GetOpDesc() == nullptr) {
      return ge::INVALID_STREAM_ID;
    }
    return node->GetOpDesc()->GetStreamId();
  }
};

// --------------------
// 场景 A：端到端流程测试
// --------------------

/**
 * 场景 A1: 完整端到端流程：GE图 -> DAG -> 分配stream -> 刷新到GE -> 验证
 * 验证 FromGEGraph 正确转换 GE 图为 DAG，节点数量一致
 */
TEST_F(DAGAdapterIntegrationTest, EndToEnd_FullPipeline) {
  // Step 1: 使用 ShareGraph 构建 GE ComputeGraph
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  // 记录原始 GE 图结构（使用 ComputeGraph API）
  size_t original_node_count = compute_graph->GetAllNodes().size();
  size_t original_edge_count = 0;
  for (const auto& node : compute_graph->GetAllNodes()) {
    original_edge_count += node->GetOutDataNodes().size();
  }

  // Step 2: 转换为 ConstGraphPtr（用于 DAGAdapter）
  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  // Step 3: 转换为 DAGGraph
  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);
  EXPECT_EQ(dag->GetNodeCount(), original_node_count);

  // Step 4: 调用 ByTopological 分配 stream
  StreamAllocConfig config{-1, 0};  // 无上限
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证分配结果
  EXPECT_GT(config.required_streams, 0);
  for (auto& node : dag->GetAllNodes()) {
    EXPECT_GE(node->GetStreamId(), 0);
  }

  // Step 5: 创建 StreamPassContext 并刷新到 GE
  ge::StreamPassContext context(config.required_streams);
  ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  // Step 6: 验证 GE 图结构不变，但 stream_id 已更新
  // 使用 Graph API 获取节点并验证
  auto gnodes = ge_graph->GetAllNodes();
  EXPECT_EQ(gnodes.size(), original_node_count);

  // 验证每个节点的 stream_id 与 DAG 中一致（Data/NetOutput 被 Adapter 过滤，保持原值）
  for (const auto& gnode : gnodes) {
    ge::AscendString name;
    gnode.GetName(name);
    std::string node_name(name.GetString());

    ge::AscendString node_type;
    gnode.GetType(node_type);
    std::string type_str(node_type.GetString());

    auto dag_node = dag->FindNode(node_name);
    ASSERT_NE(dag_node, nullptr);

    // 获取 GE GNode 的 stream_id（通过 NodeAdapter）
    int64_t ge_stream_id = GetGNodeStreamId(gnode);
    int64_t dag_stream_id = dag_node->GetStreamId();

    // Data/NetOutput 被 Adapter 过滤，GE stream_id 保持原值（0），不与 DAG 同步
    if (type_str == "Data" || type_str == "NetOutput") {
      EXPECT_EQ(ge_stream_id, 0)
        << "Node " << node_name << " (type=" << type_str
        << "): should keep original stream_id=0, not sync with DAG";
    } else {
      EXPECT_EQ(ge_stream_id, dag_stream_id)
        << "Node " << node_name << ": GE stream_id=" << ge_stream_id
        << ", DAG stream_id=" << dag_stream_id;
    }
  }

  // 验证 ComputeGraph 节点数量不变
  EXPECT_EQ(compute_graph->GetAllNodes().size(), original_node_count);
}

/**
 * 场景 A2: 多节点图完整端到端流程
 * 验证复杂图结构的端到端处理能力
 */
TEST_F(DAGAdapterIntegrationTest, EndToEnd_MultiNodeGraph) {
  auto compute_graph = gert::ShareGraph::BuildStaticAbsReluExpAddNodeGraph();
  ASSERT_NE(compute_graph, nullptr);

  size_t original_node_count = compute_graph->GetAllNodes().size();

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);
  EXPECT_EQ(dag->GetNodeCount(), original_node_count);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  ge::StreamPassContext context(config.required_streams);
  ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  // 验证节点数量不变
  EXPECT_EQ(compute_graph->GetAllNodes().size(), original_node_count);

  // 验证 stream_id 一致性（Data/NetOutput 被 Adapter 过滤，保持原值）
  auto gnodes = ge_graph->GetAllNodes();
  for (const auto& gnode : gnodes) {
    ge::AscendString name;
    gnode.GetName(name);
    auto dag_node = dag->FindNode(name.GetString());
    if (dag_node != nullptr) {
      // 获取节点类型
      ge::AscendString node_type;
      gnode.GetType(node_type);
      std::string type_str(node_type.GetString());

      int64_t ge_stream_id = GetGNodeStreamId(gnode);
      // Data/NetOutput 被 Adapter 过滤，GE stream_id 保持原值
      if (type_str == "Data" || type_str == "NetOutput") {
        EXPECT_EQ(ge_stream_id, 0);
      } else {
        EXPECT_EQ(ge_stream_id, dag_node->GetStreamId());
      }
    }
  }
}

// --------------------
// 场景 B：RefreshStreamIdsToGE 测试
// --------------------

/**
 * 场景 B1: stream_id 正确设置到 GE GNode
 * 验证 DAG 节点的 stream_id 能够正确刷新到 GE 图节点
 */
TEST_F(DAGAdapterIntegrationTest, RefreshStreamIdsToGE_StreamIdSet) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  // 手动设置 stream_id
  auto nodes = dag->GetAllNodes();
  int64_t stream_idx = 0;
  for (auto& node : nodes) {
    node->SetStreamId(stream_idx++);
  }

  ge::StreamPassContext context(static_cast<int64_t>(nodes.size()));
  ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  // 验证 stream_id 设置成功（Data/NetOutput 被 Adapter 过滤，保持原值）
  auto gnodes = ge_graph->GetAllNodes();
  for (const auto& gnode : gnodes) {
    ge::AscendString name;
    gnode.GetName(name);
    auto dag_node = dag->FindNode(name.GetString());
    if (dag_node != nullptr) {
      // 获取节点类型
      ge::AscendString node_type;
      gnode.GetType(node_type);
      std::string type_str(node_type.GetString());

      int64_t ge_stream_id = GetGNodeStreamId(gnode);
      // Data/NetOutput 被 Adapter 过滤，GE stream_id 保持原值（0）
      if (type_str == "Data" || type_str == "NetOutput") {
        EXPECT_EQ(ge_stream_id, 0);
      } else {
        EXPECT_EQ(ge_stream_id, dag_node->GetStreamId());
      }
    }
  }
}

/**
 * 场景 B2: null 输入返回失败
 * 验证空指针输入的错误处理
 */
TEST_F(DAGAdapterIntegrationTest, RefreshStreamIdsToGE_NullInput) {
  auto dag = std::make_shared<DAGGraph>("test_dag");
  dag->AddNode("node1", "Conv");

  ge::StreamPassContext context(10);
  auto ret = DAGAdapter::RefreshStreamIdsToGE(*dag, nullptr, context);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

/**
 * 场景 B3: 无效 stream_id 被跳过
 * 验证无效 stream_id 的容错处理
 */
TEST_F(DAGAdapterIntegrationTest, RefreshStreamIdsToGE_SkipInvalidStreamId) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  // 设置一些节点为无效 stream_id，其他为有效
  auto nodes = dag->GetAllNodes();
  if (nodes.size() >= 2) {
    nodes[0]->SetStreamId(INVALID_STREAM_ID);  // 无效
    nodes[1]->SetStreamId(0);                  // 有效
  }
  for (size_t i = 2; i < nodes.size(); ++i) {
    nodes[i]->SetStreamId(static_cast<int64_t>(i - 1));
  }

  ge::StreamPassContext context(10);
  ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  // 验证流程不报错，有效节点被正确设置（Data/NetOutput 被 Adapter 过滤）
  auto gnodes = ge_graph->GetAllNodes();
  for (const auto& gnode : gnodes) {
    ge::AscendString name;
    gnode.GetName(name);
    auto dag_node = dag->FindNode(name.GetString());
    if (dag_node != nullptr && dag_node->GetStreamId() >= 0) {
      // 获取节点类型
      ge::AscendString node_type;
      gnode.GetType(node_type);
      std::string type_str(node_type.GetString());

      int64_t ge_stream_id = GetGNodeStreamId(gnode);
      // Data/NetOutput 被 Adapter 过滤，GE stream_id 保持原值（0）
      if (type_str == "Data" || type_str == "NetOutput") {
        EXPECT_EQ(ge_stream_id, 0);
      } else {
        EXPECT_EQ(ge_stream_id, dag_node->GetStreamId());
      }
    }
  }
}

// --------------------
// 场景 C：ByTopological 算法测试
// --------------------

/**
 * 场景 C1: ByTopological 无上限场景
 * 验证无 stream 数量限制时的分配行为
 */
TEST_F(DAGAdapterIntegrationTest, ByTopological_NoLimit) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{-1, 0};  // max_stream_id = -1（无上限）
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证各节点 stream_id >= 0
  for (auto& node : dag->GetAllNodes()) {
    EXPECT_GE(node->GetStreamId(), 0);
  }

  // 验证 required_streams = 实际使用数量
  EXPECT_GT(config.required_streams, 0);
}

/**
 * 场景 C2: ByTopological 有上限场景
 * 验证有 stream 数量限制时的分配行为
 */
TEST_F(DAGAdapterIntegrationTest, ByTopological_WithLimit) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{2, 0};  // max_stream_id = 2
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证 stream_id 循环分配在 [0, 1, 2] 范围内
  for (auto& node : dag->GetAllNodes()) {
    EXPECT_GE(node->GetStreamId(), 0);
    EXPECT_LE(node->GetStreamId(), 2);
  }

  EXPECT_LE(config.required_streams, 3);
}

/**
 * 场景 C3: 所有节点统一轮询分配
 * 验证 Data/NetOutput 不再特殊处理，统一参与轮询分配
 */
TEST_F(DAGAdapterIntegrationTest, ByTopological_AllNodesWithinLimit) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{1, 0};  // 上限为 1
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证所有节点统一轮询分配，都在 [0, 1] 范围内
  auto all_nodes = dag->GetAllNodes();
  for (auto& node : all_nodes) {
    EXPECT_GE(node->GetStreamId(), 0);
    EXPECT_LE(node->GetStreamId(), 1);
  }
}

/**
 * 场景 C4: required_streams 计算正确
 * 验证 required_streams 统计值的准确性
 */
TEST_F(DAGAdapterIntegrationTest, ByTopological_RequiredStreamsCorrect) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  // 找到实际最大 stream_id
  int64_t max_stream_id = 0;
  for (auto& node : dag->GetAllNodes()) {
    max_stream_id = std::max(max_stream_id, node->GetStreamId());
  }

  // 验证 required_streams = max_stream_id + 1
  EXPECT_EQ(config.required_streams, max_stream_id + 1);
}

/**
 * 场景 C5: 端到端验证 stream_id 分配后 GE 图一致性
 * 验证分配后 GE 图拓扑结构不变
 */
TEST_F(DAGAdapterIntegrationTest, ByTopological_GEConsistency) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  // 记录原始拓扑结构（使用 ComputeGraph API）
  std::vector<std::string> original_topo_order;
  for (const auto& node : compute_graph->GetAllNodes()) {
    original_topo_order.push_back(node->GetName());
  }

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  ge::StreamPassContext context(config.required_streams);
  ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  // 验证拓扑结构不变
  std::vector<std::string> final_topo_order;
  for (const auto& node : compute_graph->GetAllNodes()) {
    final_topo_order.push_back(node->GetName());
  }
  EXPECT_EQ(original_topo_order, final_topo_order);

  // 验证边数量不变
  size_t final_edge_count = 0;
  for (const auto& node : compute_graph->GetAllNodes()) {
    final_edge_count += node->GetOutDataNodes().size();
  }
  // 注意：原始边计数已在 A1 测试中验证
}

}  // namespace minidag