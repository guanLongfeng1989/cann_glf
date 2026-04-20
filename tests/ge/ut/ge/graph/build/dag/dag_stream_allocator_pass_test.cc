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
#include "graph/build/stream/stream_utils.h"
#include "graph/build/stream/logical_stream_allocator.h"
#include "graph/partition/engine_partitioner.h"
#include <graph_utils_ex.h>
#include <debug/ge_attr_define.h>
#include "graph/ge_local_context.h"
#include "graph/ge_context.h"
#include "register/custom_pass_helper.h"
#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"

namespace ge {

namespace {

// 注册 MiniDAGStreamPass 到 CustomPassHelper
void RegisterMiniDAGStreamPass() {
    PassRegistrationData reg_data("MiniDAGStreamPass");
    reg_data.CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                            ge::StreamPassContext& context) -> ge::Status {
        std::string multi_stream_mode;
        if (ge::GetContext().GetOption("ge.autoMultistreamParallelMode", multi_stream_mode) != ge::GRAPH_SUCCESS ||
            multi_stream_mode != "dag_multi_stream") {
            GELOGI("MiniDAGStreamPass skipped: ge.autoMultistreamParallelMode=%s (require dag_multi_stream)",
                   multi_stream_mode.empty() ? "not set" : multi_stream_mode.c_str());
            return ge::SUCCESS;
        }

        std::shared_ptr<minidag::DAGGraph> dag;
        auto ret = minidag::DAGAdapter::FromGEGraph(graph, dag);
        if (ret != ge::GRAPH_SUCCESS || dag == nullptr) {
            GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph failed, ret=%d", ret);
            return ge::FAILED;
        }

        minidag::StreamAllocConfig config{-1, 0};
        minidag::DagStreamAllocator::ByTopological(*dag, config);

        for (int64_t i = 0; i < config.required_streams; ++i) {
            (void)context.AllocateNextStreamId();
        }

        ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
        return (ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
    }).Stage(ge::CustomPassStage::kAfterAssignLogicStream);

    CustomPassHelper::Instance().Insert(reg_data);
}
}  // namespace

class MiniDAGStreamPassTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    std::map<std::string, std::string> options;
    EXPECT_EQ(GELib::Initialize(options), SUCCESS);
    GELib::GetInstance()->OpsKernelManagerObj().ops_kernel_store_.clear();

    // 重新注册 MiniDAGStreamPass（因为之前的测试可能通过 Finalize 清空了注册）
    RegisterMiniDAGStreamPass();

    GeRunningEnvFaker().Reset()
      .Install(FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
      .Install(FakeOp(DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(ADD).InfoStoreAndBuilder("AIcoreEngine"));

    // Engine config
    EngineConfPtr conf1 = std::make_shared<EngineConf>();
    conf1->id = "AIcoreEngine";
    conf1->scheduler_id = "scheduler";

    EngineConfPtr conf2 = std::make_shared<EngineConf>();
    conf2->id = "DNN_VM_GE_LOCAL";
    conf2->scheduler_id = "scheduler";
    conf2->skip_assign_stream = true;
    conf2->attach = true;

    SchedulerConf scheduler_conf;
    scheduler_conf.cal_engines[conf1->id] = conf1;
    scheduler_conf.cal_engines[conf2->id] = conf2;

    auto instance_ptr = GELib::GetInstance();
    instance_ptr->DNNEngineManagerObj().schedulers_["scheduler"] = scheduler_conf;
  }

  static void TearDownTestSuite() {
    GeRunningEnvFaker().Reset();
    GELib::GetInstance()->Finalize();
  }

  void SetUp() override {
    // 每个测试前清空 options
    GetThreadLocalContext().SetGraphOption({});
  }

  void TearDown() override {
    GetThreadLocalContext().SetGraphOption({});
  }
};

// --------------------
// 场景 A：Pass 注册与执行测试
// --------------------

/**
 * 场景 A1: 设置 dag_multi_stream，pass 执行
 * 验证 ge.autoMultistreamParallelMode=dag_multi_stream 时 pass 正确执行
 */
TEST_F(MiniDAGStreamPassTest, Enable_WithDagMultiStream) {
  // 设置 option
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "dag_multi_stream";
  GetThreadLocalContext().SetGraphOption(options);

  // 构建测试图
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  // 执行 stream 分配
  std::map<std::string, int32_t> max_parallel_num;
  LogicalStreamAllocator allocator(max_parallel_num);
  int64_t total_stream_num = 0;
  int64_t main_stream_num = 0;

  EnginePartitioner partitioner;
  AttrUtils::SetStr(compute_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  EXPECT_EQ(partitioner.Partition(compute_graph, EnginePartitioner::Mode::kSecondPartitioning), SUCCESS);

  const auto &graph_2_subgraphlist = partitioner.GetSubGraphMap();
  EXPECT_EQ(allocator.Assign(compute_graph, graph_2_subgraphlist, total_stream_num, main_stream_num), SUCCESS);

  // 验证：计算节点 stream_id 被按拓扑序分配
  // Data/NetOutput 被 Adapter 过滤，保持原有分配
  int64_t max_stream_id = 0;
  int64_t min_stream_id = INT64_MAX;
  int64_t compute_node_count = 0;

  for (const auto &node : compute_graph->GetAllNodes()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      continue;
    }
    std::string type = op_desc->GetType();
    int64_t stream_id = op_desc->GetStreamId();

    if (type != "Data" && type != "NetOutput") {
      max_stream_id = std::max(max_stream_id, stream_id);
      min_stream_id = std::min(min_stream_id, stream_id);
      ++compute_node_count;
    }
  }

  EXPECT_GT(compute_node_count, 0);
  EXPECT_GE(min_stream_id, 0);
  EXPECT_GT(total_stream_num, 1);
}

/**
 * 场景 A2: 设置其他值，pass 跳过
 * 验证 ge.autoMultistreamParallelMode 设置为其他值时 pass 跳过
 */
TEST_F(MiniDAGStreamPassTest, Skip_WithOtherValue) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "other_value";
  GetThreadLocalContext().SetGraphOption(options);

  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  std::map<std::string, int32_t> max_parallel_num;
  LogicalStreamAllocator allocator(max_parallel_num);
  int64_t total_stream_num = 0;
  int64_t main_stream_num = 0;

  EnginePartitioner partitioner;
  AttrUtils::SetStr(compute_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  EXPECT_EQ(partitioner.Partition(compute_graph, EnginePartitioner::Mode::kSecondPartitioning), SUCCESS);

  const auto &graph_2_subgraphlist = partitioner.GetSubGraphMap();
  EXPECT_EQ(allocator.Assign(compute_graph, graph_2_subgraphlist, total_stream_num, main_stream_num), SUCCESS);

  // 验证：MiniDAGStreamPass 跳过，使用默认 stream 分配
  // 默认分配会将所有节点放在 stream 0 或 stream 1
  EXPECT_LE(total_stream_num, 2);
}

/**
 * 场景 A3: 不设置 option，pass 跳过
 * 验证未设置 ge.autoMultistreamParallelMode 时 pass 跳过
 */
TEST_F(MiniDAGStreamPassTest, Skip_WithoutOption) {
  // 不设置 option（SetUp 中已清空）

  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  std::map<std::string, int32_t> max_parallel_num;
  LogicalStreamAllocator allocator(max_parallel_num);
  int64_t total_stream_num = 0;
  int64_t main_stream_num = 0;

  EnginePartitioner partitioner;
  AttrUtils::SetStr(compute_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  EXPECT_EQ(partitioner.Partition(compute_graph, EnginePartitioner::Mode::kSecondPartitioning), SUCCESS);

  const auto &graph_2_subgraphlist = partitioner.GetSubGraphMap();
  EXPECT_EQ(allocator.Assign(compute_graph, graph_2_subgraphlist, total_stream_num, main_stream_num), SUCCESS);

  // 验证：MiniDAGStreamPass 跳过
  EXPECT_LE(total_stream_num, 2);
}

}  // namespace ge