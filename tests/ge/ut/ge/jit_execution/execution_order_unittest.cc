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
#include "framework/common/types.h"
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

// ===== graph_options 分区与传递测试 =====

// SeperateGraphOptions: 空选项
TEST_F(ExecutionOrderUT, test_seperate_graph_options_empty) {
  std::map<std::string, std::string> graph_options;
  UserGraph user_graph {0, nullptr, graph_options};
  ExecutionOrder eo(user_graph);

  EXPECT_TRUE(eo.first_ep_options_.empty());
  EXPECT_TRUE(eo.middle_ep_options_.empty());
  EXPECT_TRUE(eo.last_ep_options_.empty());
}

// SeperateGraphOptions: 仅 kFirstEPOptions 中的选项（如 INPUT_HINT_SHAPE），只保留在 first
TEST_F(ExecutionOrderUT, test_seperate_graph_options_first_only) {
  std::map<std::string, std::string> graph_options = {
      {"ge.inputHintShape", "0:[2,3,4,5]"},
      {"ge.inputShape", "0:[2,3,4,5]"},
  };
  UserGraph user_graph {0, nullptr, graph_options};
  ExecutionOrder eo(user_graph);

  EXPECT_EQ(eo.first_ep_options_.size(), 2U);
  EXPECT_NE(eo.first_ep_options_.find("ge.inputHintShape"), eo.first_ep_options_.end());
  EXPECT_NE(eo.first_ep_options_.find("ge.inputShape"), eo.first_ep_options_.end());
  EXPECT_TRUE(eo.middle_ep_options_.empty());
  EXPECT_TRUE(eo.last_ep_options_.empty());
}

// SeperateGraphOptions: 仅 kLastEPOptions 中的选项（如 OUTPUT_MAX_SIZE），在 first 和 last 中出现
TEST_F(ExecutionOrderUT, test_seperate_graph_options_last_only) {
  std::map<std::string, std::string> graph_options = {
      {"ge.outputMaxSize", "100"},
      {"ge.outputDatatype", "DT_FLOAT"},
  };
  UserGraph user_graph {0, nullptr, graph_options};
  ExecutionOrder eo(user_graph);

  EXPECT_EQ(eo.first_ep_options_.size(), 2U);
  EXPECT_TRUE(eo.middle_ep_options_.empty());
  EXPECT_EQ(eo.last_ep_options_.size(), 2U);
  EXPECT_NE(eo.last_ep_options_.find("ge.outputMaxSize"), eo.last_ep_options_.end());
  EXPECT_NE(eo.last_ep_options_.find("ge.outputDatatype"), eo.last_ep_options_.end());
}

// SeperateGraphOptions: 混合选项（first-only + last-only + 通用选项）
TEST_F(ExecutionOrderUT, test_seperate_graph_options_mixed) {
  std::map<std::string, std::string> graph_options = {
      {"ge.inputHintShape", "0:[2,3,4,5]"},  // kFirstEPOptions
      {"ge.outputMaxSize", "100"},            // kLastEPOptions
      {"custom.option", "value"},             // 通用选项，既不在 first 也不在 last
  };
  UserGraph user_graph {0, nullptr, graph_options};
  ExecutionOrder eo(user_graph);

  EXPECT_EQ(eo.first_ep_options_.size(), 3U);
  EXPECT_EQ(eo.middle_ep_options_.size(), 1U);
  EXPECT_NE(eo.middle_ep_options_.find("custom.option"), eo.middle_ep_options_.end());
  EXPECT_FALSE(eo.middle_ep_options_.count("ge.inputHintShape"));
  EXPECT_FALSE(eo.middle_ep_options_.count("ge.outputMaxSize"));
  EXPECT_EQ(eo.last_ep_options_.size(), 2U);
  EXPECT_NE(eo.last_ep_options_.find("ge.outputMaxSize"), eo.last_ep_options_.end());
  EXPECT_NE(eo.last_ep_options_.find("custom.option"), eo.last_ep_options_.end());
  EXPECT_FALSE(eo.last_ep_options_.count("ge.inputHintShape"));
}

// SelectEpOption: slice_graphs_ 为空 → first_ep_options_
TEST_F(ExecutionOrderUT, test_select_ep_option_first) {
  std::map<std::string, std::string> graph_options = {
      {"ge.inputHintShape", "0:[2]"},
      {"ge.outputMaxSize", "100"},
      {"custom.option", "val"},
  };
  UserGraph user_graph {0, nullptr, graph_options};
  ExecutionOrder eo(user_graph);

  PartionResult ret;
  const auto &opts = eo.SelectEpOption(ret);
  EXPECT_EQ(opts.size(), 3U);
  EXPECT_TRUE(opts.count("ge.inputHintShape"));
  EXPECT_TRUE(opts.count("ge.outputMaxSize"));
  EXPECT_TRUE(opts.count("custom.option"));
}

// SelectEpOption: remaining_graph == nullptr → last_ep_options_
TEST_F(ExecutionOrderUT, test_select_ep_option_last) {
  std::map<std::string, std::string> graph_options = {
      {"ge.inputHintShape", "0:[2]"},
      {"ge.outputMaxSize", "100"},
      {"custom.option", "val"},
  };
  UserGraph user_graph {0, nullptr, graph_options};
  ExecutionOrder eo(user_graph);

  std::map<std::string, std::string> empty_opts;
  auto dummy_ep = MakeUnique<ExecutionPoint>(0, nullptr, nullptr, empty_opts);
  eo.slice_graphs_.emplace_back(std::move(dummy_ep));

  PartionResult ret;
  ret.remaining_graph = nullptr;
  const auto &opts = eo.SelectEpOption(ret);
  EXPECT_EQ(opts.size(), 2U);
  EXPECT_TRUE(opts.count("ge.outputMaxSize"));
  EXPECT_TRUE(opts.count("custom.option"));
  EXPECT_FALSE(opts.count("ge.inputHintShape"));
}

// SelectEpOption: remaining_graph != nullptr → middle_ep_options_
TEST_F(ExecutionOrderUT, test_select_ep_option_middle) {
  std::map<std::string, std::string> graph_options = {
      {"ge.inputHintShape", "0:[2]"},
      {"ge.outputMaxSize", "100"},
      {"custom.option", "val"},
  };
  UserGraph user_graph {0, nullptr, graph_options};
  ExecutionOrder eo(user_graph);

  std::map<std::string, std::string> empty_opts;
  auto dummy_ep = MakeUnique<ExecutionPoint>(0, nullptr, nullptr, empty_opts);
  eo.slice_graphs_.emplace_back(std::move(dummy_ep));

  auto remaining = MakeShared<ComputeGraph>("rem");
  PartionResult ret;
  ret.remaining_graph = remaining;
  const auto &opts = eo.SelectEpOption(ret);
  EXPECT_EQ(opts.size(), 1U);
  EXPECT_TRUE(opts.count("custom.option"));
  EXPECT_FALSE(opts.count("ge.inputHintShape"));
  EXPECT_FALSE(opts.count("ge.outputMaxSize"));
}

// ExecutionPoint 构造和 GetEpGraphOptions: 验证选项存入 EP 并能取回
TEST_F(ExecutionOrderUT, test_ep_stores_and_returns_options) {
  std::map<std::string, std::string> graph_options = {
      {"ge.inputHintShape", "0:[2]"},
      {"custom.option", "val"},
  };
  auto compute_graph = MakeShared<ComputeGraph>("test");
  auto ep = MakeUnique<ExecutionPoint>(0, compute_graph, nullptr, graph_options);

  ASSERT_NE(ep, nullptr);
  EXPECT_TRUE(ep->IsLast());
  EXPECT_EQ(ep->GetId(), 0);

  const auto &opts = ep->GetEpGraphOptions();
  EXPECT_EQ(opts.size(), 2U);
  EXPECT_TRUE(opts.count("ge.inputHintShape"));
  EXPECT_TRUE(opts.count("custom.option"));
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