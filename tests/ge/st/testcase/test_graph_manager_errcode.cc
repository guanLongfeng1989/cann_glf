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

#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

// Keep the private/public test macro local to GraphManager by including its direct dependencies first.
#include "base/err_mgr.h"
#include "base/err_msg.h"
#include "common/blocking_queue.h"
#include "common/model/executor.h"
#include "common/model/ge_model.h"
#include "common/model/ge_root_model.h"
#include "exe_graph/runtime/tensor.h"
#include "framework/common/ge_inner_error_codes.h"
#include "ge/ge_allocator.h"
#include "ge/ge_api_types.h"
#include "graph/build/graph_builder.h"
#include "graph/ge_local_context.h"
#include "graph/graph.h"
#include "graph/manager/graph_manager_utils.h"
#include "graph/manager/util/graph_rebuild_state_ctrl.h"
#include "graph/optimize/graph_optimize.h"
#include "graph/ops_stub.h"
#include "graph/partition/engine_partitioner.h"
#include "graph/preprocess/graph_prepare.h"
#include "graph/resource_context_mgr.h"
#include "graph/tuning_utils.h"
#include "graph/utils/graph_utils_ex.h"

#define private public
#include "graph/manager/graph_manager.h"
#undef private

namespace ge {
namespace {
constexpr GraphId kGraphId = 1U;
constexpr GraphId kForkedGraphId = 2U;
constexpr uint64_t kSessionId = 0U;
const char *const kResourceName = "resource";

void CreateGraph(Graph &graph) {
  TensorDesc desc(Shape({1, 3, 224, 224}));
  const auto size = static_cast<uint32_t>(desc.GetShape().GetShapeSize());
  desc.SetSize(size);
  auto data = op::Data("Data").set_attr_index(0);
  data.update_input_desc_data(desc);
  data.update_output_desc_out(desc);

  auto flatten = op::Flatten("Flatten").set_input_x(data, data.name_out_out());

  std::vector<Operator> inputs{data};
  std::vector<Operator> outputs{flatten};
  std::vector<Operator> targets{flatten};
  graph.SetInputs(inputs).SetOutputs(outputs).SetTargets(targets);
}

GraphNodePtr MakeGraphNodeWithModel(const GraphId graph_id) {
  Graph graph("test_graph");
  CreateGraph(graph);
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  EXPECT_NE(compute_graph, nullptr);

  auto ge_root_model = MakeShared<GeRootModel>();
  EXPECT_NE(ge_root_model, nullptr);
  if ((compute_graph != nullptr) && (ge_root_model != nullptr)) {
    EXPECT_EQ(ge_root_model->Initialize(compute_graph), SUCCESS);
    ge_root_model->SetModelId(1U);
  }

  auto graph_node = MakeShared<GraphNode>(graph_id);
  EXPECT_NE(graph_node, nullptr);
  if (graph_node != nullptr) {
    graph_node->SetGraph(MakeShared<Graph>(graph));
    graph_node->SetComputeGraph(compute_graph);
    graph_node->SetGeRootModel(ge_root_model);
  }
  return graph_node;
}

std::shared_ptr<GraphRebuildStateCtrl> MakeGraphNeedRebuild(const GraphId graph_id) {
  auto rebuild_ctrl = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_NE(rebuild_ctrl, nullptr);
  if (rebuild_ctrl != nullptr) {
    rebuild_ctrl->AddResourceName(graph_id, kResourceName);
    rebuild_ctrl->SetStateChanged(kResourceName);
  }
  return rebuild_ctrl;
}

TEST(GraphManagerErrcodeSt, BuildGraphWithoutLoadReportsInvalidGraphState) {
  GraphManager graph_manager;
  std::vector<GeTensor> inputs;
  GeRootModelPtr ge_root_model = nullptr;
  EXPECT_EQ(graph_manager.BuildGraphWithoutLoad(kGraphId, inputs, ge_root_model, kSessionId, false),
            GE_GRAPH_GRAPH_NOT_EXIST);

  auto running_graph_node = MakeGraphNodeWithModel(kGraphId);
  ASSERT_NE(running_graph_node, nullptr);
  running_graph_node->SetRunFlag(true);
  graph_manager.AddGraphNode(kGraphId, running_graph_node);
  EXPECT_EQ(graph_manager.BuildGraphWithoutLoad(kGraphId, inputs, ge_root_model, kSessionId, false),
            GE_GRAPH_ALREADY_RUNNING);

  GraphManager rebuild_graph_manager;
  auto rebuild_graph_node = MakeGraphNodeWithModel(kGraphId);
  ASSERT_NE(rebuild_graph_node, nullptr);
  rebuild_graph_node->SetBuildFlag(true);
  auto rebuild_ctrl = MakeGraphNeedRebuild(kGraphId);
  ASSERT_NE(rebuild_ctrl, nullptr);
  rebuild_graph_manager.SetExternalGraphRebuildStateCtrl(rebuild_ctrl);
  rebuild_graph_manager.AddGraphNode(kGraphId, rebuild_graph_node);
  EXPECT_EQ(rebuild_graph_manager.BuildGraphWithoutLoad(kGraphId, inputs, ge_root_model, kSessionId, false),
            PARAM_INVALID);
}

TEST(GraphManagerErrcodeSt, StartForRunGraphAndCompileGraphReportRebuildState) {
  GraphManager graph_manager;
  auto graph_node = MakeGraphNodeWithModel(kGraphId);
  ASSERT_NE(graph_node, nullptr);
  graph_node->SetBuildFlag(true);
  auto rebuild_ctrl = MakeGraphNeedRebuild(kGraphId);
  ASSERT_NE(rebuild_ctrl, nullptr);
  graph_manager.SetExternalGraphRebuildStateCtrl(rebuild_ctrl);
  graph_manager.AddGraphNode(kGraphId, graph_node);

  std::vector<GeTensor> ge_inputs;
  GeRootModelPtr ge_root_model = nullptr;
  EXPECT_EQ(graph_manager.StartForRunGraph(graph_node, ge_inputs, ge_root_model, kSessionId, nullptr), PARAM_INVALID);

  std::vector<Tensor> api_inputs;
  EXPECT_EQ(graph_manager.CompileGraph(kGraphId, kSessionId, api_inputs), PARAM_INVALID);
}

TEST(GraphManagerErrcodeSt, LoadGraphReportsRunningAndLoadedState) {
  std::map<AscendString, AscendString> options;

  GraphManager running_graph_manager;
  auto running_graph_node = MakeGraphNodeWithModel(kGraphId);
  ASSERT_NE(running_graph_node, nullptr);
  running_graph_node->SetRunFlag(true);
  running_graph_manager.AddGraphNode(kGraphId, running_graph_node);
  EXPECT_EQ(running_graph_manager.LoadGraph(kGraphId, options, nullptr), GE_GRAPH_ALREADY_RUNNING);

  GraphManager loaded_graph_manager;
  auto loaded_graph_node = MakeGraphNodeWithModel(kGraphId);
  ASSERT_NE(loaded_graph_node, nullptr);
  loaded_graph_node->SetLoadFlag(true);
  loaded_graph_manager.AddGraphNode(kGraphId, loaded_graph_node);
  EXPECT_EQ(loaded_graph_manager.LoadGraph(kGraphId, options, nullptr), GE_GRAPH_REPEAT_OPERATION);
}

TEST(GraphManagerErrcodeSt, RunGraphApisReportRunningState) {
  GraphManager graph_manager;
  auto graph_node = MakeGraphNodeWithModel(kGraphId);
  ASSERT_NE(graph_node, nullptr);
  graph_node->SetRunFlag(true);
  graph_manager.AddGraphNode(kGraphId, graph_node);

  std::vector<GeTensor> ge_inputs;
  std::vector<GeTensor> ge_outputs;
  EXPECT_EQ(graph_manager.RunGraphWithStreamAsync(kGraphId, nullptr, kSessionId, ge_inputs, ge_outputs),
            GE_GRAPH_ALREADY_RUNNING);

  std::vector<gert::Tensor> gert_inputs;
  std::vector<gert::Tensor> gert_outputs;
  EXPECT_EQ(graph_manager.RunGraph(kGraphId, gert_inputs, gert_outputs), GE_GRAPH_ALREADY_RUNNING);
}

TEST(GraphManagerErrcodeSt, RemoveGraphReportsNullGraphNode) {
  GraphManager inner_graph_manager;
  inner_graph_manager.AddGraphNode(kGraphId, nullptr);
  EXPECT_EQ(inner_graph_manager.InnerRemoveGraph(kGraphId), GE_GRAPH_GRAPH_NODE_NULL);

  GraphManager graph_manager;
  graph_manager.AddGraphNode(kGraphId, nullptr);
  EXPECT_EQ(graph_manager.RemoveGraph(kGraphId), GE_GRAPH_GRAPH_NODE_NULL);
}

TEST(GraphManagerErrcodeSt, CompileGraphAndForkGraphReportInvalidState) {
  GraphManager running_graph_manager;
  auto running_graph_node = MakeGraphNodeWithModel(kGraphId);
  ASSERT_NE(running_graph_node, nullptr);
  running_graph_node->SetRunFlag(true);
  running_graph_manager.AddGraphNode(kGraphId, running_graph_node);
  std::vector<Tensor> api_inputs;
  EXPECT_EQ(running_graph_manager.CompileGraph(kGraphId, kSessionId, api_inputs), GE_GRAPH_ALREADY_RUNNING);

  GraphManager fork_graph_manager;
  auto origin_graph_node = MakeGraphNodeWithModel(kGraphId);
  ASSERT_NE(origin_graph_node, nullptr);
  fork_graph_manager.AddGraphNode(kGraphId, origin_graph_node);
  EXPECT_EQ(fork_graph_manager.ForkGraph(kGraphId, kForkedGraphId), GRAPH_FAILED);
}
}  // namespace
}  // namespace ge
