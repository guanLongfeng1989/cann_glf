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
#include "es_ge_test_ops.h"
#include "graph/utils/graph_utils_ex.h"
#include "framework/common/framework_types_internal.h"
#include "jit_execution/exe_points/execution_order.h"
#include <vector>
using namespace std;
using namespace testing;
using namespace ge;

class ExecutionOrderUT : public testing::Test {
 protected:
  void SetUp() override {
    es_graph_ = std::unique_ptr<es::EsGraphBuilder>(new es::EsGraphBuilder("Hi Lowering graph"));
  }
  void TearDown() override {}
  std::unique_ptr<es::EsGraphBuilder> es_graph_;
};

/**
 *      data
 *        |
 *       relu
 *        |
 *       relu1
 *        |
 *    netoutput
 *    该图没有切分机会，进入EO以后，不发生切分，first ep就是last ep。
 */
TEST_F(ExecutionOrderUT, no_slice_tests) {
  [this]() {
    auto data = es_graph_->CreateInput(0, "data", DATA);
    data.SetShape({-1,-1,-1,-1});
    auto relu = es::Relu(data);
    auto relu1 = es::Relu(relu);
    es::EsGraphBuilder::SetOutput(relu1, 0);
  }();
  auto graph = es_graph_->BuildAndReset();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());

  compute_graph->SetOutputSize(2); // make a wrong output size

  UserGraph user_graph {0, compute_graph};
  ExecutionOrder eo(user_graph);

  std::vector<GeTensor> input_tensors(1);
  GeTensorDesc td;
  td.SetShape((GeShape({-1, -1, -1, -1})));
  td.SetOriginShape((GeShape({-1, -1, -1, -1})));
  td.SetFormat(FORMAT_ND);
  td.SetOriginFormat(FORMAT_ND);
  td.SetPlacement(Placement::kPlacementDevice);
  td.SetDataType(DT_FLOAT16);

  input_tensors[0] = GeTensor(td);
  ExecutionPoint *first_ep = nullptr;
  EXPECT_EQ(eo.FirstPoint(input_tensors, first_ep), SUCCESS);
  EXPECT_NE(first_ep, nullptr);
  EXPECT_TRUE(first_ep->IsLast());
  EXPECT_EQ(first_ep->GetEpOutNum(), 1);

  ExecutionPoint *next_ep = nullptr;
  EXPECT_EQ(eo.NextPoint(*first_ep, input_tensors, next_ep), SUCCESS);
  EXPECT_EQ(next_ep, nullptr);
}

TEST_F(ExecutionOrderUT, test_has_next_ep) {
  // prepare graph
  [this]() {
    auto data = es_graph_->CreateInput(0, "data", DATA);
    data.SetShape({-1,-1,-1,-1});
    auto relu = es::Relu(data);
    auto relu1 = es::Relu(relu);
    es::EsGraphBuilder::SetOutput(relu1, 0);
  }();
  auto graph = es_graph_->BuildAndReset();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());
  compute_graph->SetOutputSize(1);

  // fake eo with 3 ep
  UserGraph user_graph {0, compute_graph};
  ExecutionOrder eo(user_graph);

  std::map<std::string, std::string> graph_options;
  auto ep0 = MakeUnique<ExecutionPoint>(0, compute_graph, compute_graph, graph_options);
  auto ep1 = MakeUnique<ExecutionPoint>(1, compute_graph, compute_graph, graph_options);
  auto ep2 = MakeUnique<ExecutionPoint>(2, compute_graph, nullptr, graph_options);

  eo.slice_graphs_.emplace_back(std::move(ep0));
  eo.slice_graphs_.emplace_back(std::move(ep1));
  eo.slice_graphs_.emplace_back(std::move(ep2));

  // fake input tensor
  std::vector<GeTensor> input_tensors(1);
  GeTensorDesc td;
  td.SetShape((GeShape({-1, -1, -1, -1})));
  td.SetOriginShape((GeShape({-1, -1, -1, -1})));
  td.SetFormat(FORMAT_ND);
  td.SetOriginFormat(FORMAT_ND);
  td.SetPlacement(Placement::kPlacementDevice);
  td.SetDataType(DT_FLOAT16);
  input_tensors[0] = GeTensor(td);

  // check get first,next,last
  ExecutionPoint *first_ep = nullptr;
  EXPECT_EQ(eo.FirstPoint(input_tensors, first_ep), SUCCESS);
  EXPECT_NE(first_ep, nullptr);
  EXPECT_FALSE(first_ep->IsLast());

  ExecutionPoint *next_ep = nullptr;
  EXPECT_EQ(eo.NextPoint(*first_ep, input_tensors, next_ep), SUCCESS);
  EXPECT_NE(next_ep, nullptr);
  EXPECT_FALSE(next_ep->IsLast());

  ExecutionPoint *last_ep = nullptr;
  EXPECT_EQ(eo.NextPoint(*next_ep, input_tensors, last_ep), SUCCESS);
  EXPECT_NE(last_ep, nullptr);
  EXPECT_TRUE(last_ep->IsLast());

  ExecutionPoint *try_last_ep = nullptr;
  EXPECT_EQ(eo.NextPoint(*last_ep, input_tensors, try_last_ep), SUCCESS);
  EXPECT_EQ(try_last_ep, nullptr);
}

/**
 * 测试graph_options的分类逻辑:
 * kFirstEPOptions: INPUT_SHAPE, INPUT_HINT_SHAPE, INPUT_SHAPE_RANGE, INPUT_FORMAT,
 *                  OPTION_INPUT_REUSE_MEM_INDEXES, OPTION_EXEC_HOST_INPUT_INDEXES, INPUT_FP16_NODES
 * kLastEPOptions: OUTPUT_DATATYPE, OPTION_OUTPUT_REUSE_MEM_INDEXES, OUTPUT_NODE_NAME, OUTPUT_MAX_SIZE
 * 其余option归入middle_ep_options_，同时last_ep_options_也包含非first的option
 */
TEST_F(ExecutionOrderUT, test_graph_options_separate) {
  [this]() {
    auto data = es_graph_->CreateInput(0, "data", DATA);
    data.SetShape({-1,-1,-1,-1});
    auto relu = es::Relu(data);
    es::EsGraphBuilder::SetOutput(relu, 0);
  }();
  auto graph = es_graph_->BuildAndReset();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());

  std::map<std::string, std::string> graph_options;
  graph_options["ge.inputShape"] = "1,2,3,4";           // kFirstEPOptions
  graph_options["ge.outputDatatype"] = "float16";        // kLastEPOptions
  graph_options["ge.exec.outputReuseMemIndexes"] = "0";  // kLastEPOptions
  graph_options["custom.middle.option"] = "myvalue";     // middle (neither first nor last)
  graph_options["another.middle"] = "another_value";     // middle (neither first nor last)

  UserGraph user_graph{0, compute_graph, graph_options};
  ExecutionOrder eo(user_graph);

  // first_ep_options_ should include all options
  EXPECT_EQ(eo.first_ep_options_.size(), 5u);

  // last_ep_options_ should include ge.outputDatatype, ge.exec.outputReuseMemIndexes (kLastEPOptions)
  // plus custom.middle.option, another.middle (non-first)
  EXPECT_EQ(eo.last_ep_options_.size(), 4u);

  // middle_ep_options_ should include custom.middle.option, another.middle
  // (neither in kFirstEPOptions nor in kLastEPOptions)
  EXPECT_EQ(eo.middle_ep_options_.size(), 2u);
  EXPECT_TRUE(eo.middle_ep_options_.count("custom.middle.option") > 0);
  EXPECT_TRUE(eo.middle_ep_options_.count("another.middle") > 0);
}

/**
 * 测试非首EP的SelectEpOption分支:
 * 构造多个EP的场景，最后一个EP (remaining_graph==nullptr) 触发last_ep_options_分支
 * 中间EP触发middle_ep_options_分支
 * 通过NextPoint触发AddNewSlice -> SelectEpOption
 */
TEST_F(ExecutionOrderUT, test_multi_slice_select_ep_option) {
  [this]() {
    auto data = es_graph_->CreateInput(0, "data", DATA);
    data.SetShape({-1,-1,-1,-1});
    auto relu = es::Relu(data);
    auto relu1 = es::Relu(relu);
    es::EsGraphBuilder::SetOutput(relu1, 0);
  }();
  auto graph = es_graph_->BuildAndReset();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());

  std::map<std::string, std::string> graph_options;
  graph_options["ge.inputShape"] = "1,2,3,4";
  graph_options["ge.outputDatatype"] = "float16";
  graph_options["custom.middle.option"] = "mid_value";

  UserGraph user_graph{0, compute_graph, graph_options};
  ExecutionOrder eo(user_graph);

  // Inject one EP that is NOT the last (remaining_graph = compute_graph, not nullptr)
  auto ep_not_last = MakeUnique<ExecutionPoint>(0, compute_graph, compute_graph, graph_options);
  eo.slice_graphs_.emplace_back(std::move(ep_not_last));

  // Fake input tensor
  std::vector<GeTensor> input_tensors(1);
  GeTensorDesc td;
  td.SetShape((GeShape({-1, -1, -1, -1})));
  td.SetOriginShape((GeShape({-1, -1, -1, -1})));
  td.SetFormat(FORMAT_ND);
  td.SetOriginFormat(FORMAT_ND);
  td.SetPlacement(Placement::kPlacementDevice);
  td.SetDataType(DT_FLOAT16);
  input_tensors[0] = GeTensor(td);

  // Get the first point (already injected)
  ExecutionPoint *ep_not_last_ptr = nullptr;
  EXPECT_EQ(eo.FirstPoint(input_tensors, ep_not_last_ptr), SUCCESS);
  EXPECT_NE(ep_not_last_ptr, nullptr);
  EXPECT_FALSE(ep_not_last_ptr->IsLast());

  // Call NextPoint to trigger AddNewSlice with non-empty slice_graphs_
  // This will call SelectEpOption with partition_ret.remaining_graph possibly null
  // covering the last_ep_options_ or middle_ep_options_ branch
  ExecutionPoint *next_ep = nullptr;
  EXPECT_EQ(eo.NextPoint(*ep_not_last_ptr, input_tensors, next_ep), SUCCESS);
}