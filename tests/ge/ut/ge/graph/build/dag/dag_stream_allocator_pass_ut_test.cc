/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "graph/build/stream/dag_stream_allocator_pass.h"
#include "graph/build/stream/dag_adapter.h"
#include "framework/common/ge_inner_error_codes.h"
#include "external/graph/graph.h"
#include "external/graph/operator.h"
#include "register/custom_pass_context_impl.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"

namespace minidag {

namespace {
// 测试辅助：构建简单的 Graph（仅包含节点和控制边）
ge::ConstGraphPtr BuildGraphWithNodes() {
  auto graph = std::make_shared<ge::Graph>("test_graph");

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

  graph->AddControlEdge(data1, relu1);
  graph->AddControlEdge(add1, netoutput);

  return graph;
}
}  // namespace

// --------------------
// 场景 A：RunMiniDAGStreamPass 正常执行
// --------------------

/**
 * 场景 A1: 正常图执行返回 SUCCESS
 */
TEST(DagStreamAllocatorPassTest, RunPass_Success) {
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);  // current_max_stream_id = 0
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

/**
 * 场景 A2: 空图（nullptr）返回 FAILED
 */
TEST(DagStreamAllocatorPassTest, RunPass_NullGraph) {
  ge::StreamPassContext context(0);  // current_max_stream_id = 0
  auto ret = RunMiniDAGStreamPass(nullptr, context);
  EXPECT_EQ(ret, ge::FAILED);
}

/**
 * 场景 A3: 多次执行均返回 SUCCESS
 */
TEST(DagStreamAllocatorPassTest, RunPass_MultipleExecution) {
  auto graph1 = BuildGraphWithNodes();
  auto graph2 = BuildGraphWithControlEdge();
  ASSERT_NE(graph1, nullptr);
  ASSERT_NE(graph2, nullptr);

  ge::StreamPassContext context1(0), context2(0);

  auto ret1 = RunMiniDAGStreamPass(graph1, context1);
  auto ret2 = RunMiniDAGStreamPass(graph2, context2);

  EXPECT_EQ(ret1, ge::SUCCESS);
  EXPECT_EQ(ret2, ge::SUCCESS);
}

/**
 * 场景 A4: 仅包含 Data/NetOutput 的图返回 SUCCESS（空 DAG）
 */
TEST(DagStreamAllocatorPassTest, RunPass_EmptyDAG) {
  auto graph = BuildGraphWithNodes();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);  // current_max_stream_id = 0
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

// --------------------
// 场景 B：环境变量配置测试
// --------------------

/**
 * 场景 B1: MINIDAG_STREAM_LIMIT 环境变量覆写流数上限
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithMINIDAG_STREAM_LIMIT_Override) {
  setenv("MINIDAG_STREAM_LIMIT", "4", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
}

/**
 * 场景 B2: MINIDAG_STREAM_LIMIT 非法值使用默认值
 */
TEST(DagStreamAllocatorPassTest, RunPass_InvalidMINIDAG_STREAM_LIMIT) {
  setenv("MINIDAG_STREAM_LIMIT", "invalid", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
}

/**
 * 场景 B3: MINIDAG_MERGE_STRATEGY 设置 MainStream
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_MERGE_STRATEGY_MainStream) {
  setenv("MINIDAG_MERGE_STRATEGY", "MainStream", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_MERGE_STRATEGY");
}

/**
 * 场景 B4: MINIDAG_MERGE_STRATEGY 设置 LoadBalance
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_MERGE_STRATEGY_LoadBalance) {
  setenv("MINIDAG_MERGE_STRATEGY", "LoadBalance", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_MERGE_STRATEGY");
}

/**
 * 场景 B5: MINIDAG_STREAM_LIMIT 零值
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_STREAM_LIMIT_Zero) {
  setenv("MINIDAG_STREAM_LIMIT", "0", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
}

/**
 * 场景 B6: MINIDAG_STREAM_LIMIT 超大值
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_STREAM_LIMIT_LargeValue) {
  setenv("MINIDAG_STREAM_LIMIT", "99999999999999999999", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
}

/**
 * 场景 B7: MINIDAG_MERGE_STRATEGY 未知策略使用默认 LoadBalance
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_MERGE_STRATEGY_Unknown) {
  setenv("MINIDAG_MERGE_STRATEGY", "UnknownStrategy", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_MERGE_STRATEGY");
}

// --------------------
// 场景 C：配置解析测试
// --------------------

/**
 * 场景 C1: MINIDAG_STREAM_LIMIT 负值
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_STREAM_LIMIT_Negative) {
  setenv("MINIDAG_STREAM_LIMIT", "-1", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
}

/**
 * 场景 C2: MINIDAG_STREAM_LIMIT 合理值
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_STREAM_LIMIT_ValidValue) {
  setenv("MINIDAG_STREAM_LIMIT", "16", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
}

/**
 * 场景 C3: MINIDAG_STREAM_LIMIT 空字符串
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_STREAM_LIMIT_EmptyString) {
  setenv("MINIDAG_STREAM_LIMIT", "", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
}

/**
 * 场景 C4: 同时设置多个环境变量
 */
TEST(DagStreamAllocatorPassTest, RunPass_MultipleEnvVars) {
  setenv("MINIDAG_STREAM_LIMIT", "4", 1);
  setenv("MINIDAG_MERGE_STRATEGY", "LoadBalance", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
  unsetenv("MINIDAG_MERGE_STRATEGY");
}

/**
 * 场景 C5: 空图多次执行
 */
TEST(DagStreamAllocatorPassTest, RunPass_EmptyGraphMultipleTimes) {
  auto graph = BuildGraphWithNodes();
  ASSERT_NE(graph, nullptr);

  for (int i = 0; i < 3; ++i) {
    ge::StreamPassContext context(i);
    auto ret = RunMiniDAGStreamPass(graph, context);
    EXPECT_EQ(ret, ge::SUCCESS);
  }
}

/**
 * 场景 C6: 带 Data 节点的图
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithDataNode) {
  auto graph = std::make_shared<ge::Graph>("data_test_graph");
  ge::Operator data_op("data1", "Data");
  ge::Operator add_op("add1", "Add");
  (void)graph->AddNodeByOp(data_op);
  (void)graph->AddNodeByOp(add_op);
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

/**
 * 场景 C7: 仅 NetOutput 节点
 */
TEST(DagStreamAllocatorPassTest, RunPass_OnlyNetOutput) {
  auto graph = std::make_shared<ge::Graph>("netoutput_only_graph");
  ge::Operator netoutput_op("NetOutput", "NetOutput");
  (void)graph->AddNodeByOp(netoutput_op);
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

/**
 * 场景 C8: MINIDAG_STREAM_LIMIT 极小值
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_STREAM_LIMIT_MinValue) {
  setenv("MINIDAG_STREAM_LIMIT", "1", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
}

/**
 * 场景 C9: MINIDAG_MERGE_STRATEGY 空字符串
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_MERGE_STRATEGY_Empty) {
  setenv("MINIDAG_MERGE_STRATEGY", "", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_MERGE_STRATEGY");
}

/**
 * 场景 C10: 多节点复杂图
 */
TEST(DagStreamAllocatorPassTest, RunPass_ComplexMultiNodeGraph) {
  auto graph = std::make_shared<ge::Graph>("complex_graph");

  ge::Operator data1("data1", "Data");
  ge::Operator data2("data2", "Data");
  ge::Operator add1("add1", "Add");
  ge::Operator add2("add2", "Add");
  ge::Operator mul1("mul1", "Mul");
  ge::Operator netoutput("NetOutput", "NetOutput");

  (void)graph->AddNodeByOp(data1);
  (void)graph->AddNodeByOp(data2);
  (void)graph->AddNodeByOp(add1);
  (void)graph->AddNodeByOp(add2);
  (void)graph->AddNodeByOp(mul1);
  (void)graph->AddNodeByOp(netoutput);

  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

/**
 * 场景 C11: 带 Relu 节点的图
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithReluNode) {
  auto graph = std::make_shared<ge::Graph>("relu_graph");

  ge::Operator data("data", "Data");
  ge::Operator relu("relu", "Relu");
  ge::Operator netoutput("NetOutput", "NetOutput");

  (void)graph->AddNodeByOp(data);
  (void)graph->AddNodeByOp(relu);
  (void)graph->AddNodeByOp(netoutput);

  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

/**
 * 场景 C12: 不同 context stream id
 */
TEST(DagStreamAllocatorPassTest, RunPass_DifferentStreamId) {
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  for (int stream_id = 0; stream_id < 5; ++stream_id) {
    ge::StreamPassContext context(stream_id);
    auto ret = RunMiniDAGStreamPass(graph, context);
    EXPECT_EQ(ret, ge::SUCCESS);
  }
}

/**
 * 场景 C13: 带 Sigmoid 节点的图
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithSigmoidNode) {
  auto graph = std::make_shared<ge::Graph>("sigmoid_graph");

  ge::Operator data("data", "Data");
  ge::Operator sigmoid("sigmoid", "Sigmoid");
  ge::Operator netoutput("NetOutput", "NetOutput");

  (void)graph->AddNodeByOp(data);
  (void)graph->AddNodeByOp(sigmoid);
  (void)graph->AddNodeByOp(netoutput);

  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

/**
 * 场景 C14: MINIDAG_STREAM_LIMIT 超大整数
 */
TEST(DagStreamAllocatorPassTest, RunPass_MINIDAG_STREAM_LIMIT_HugeInt) {
  setenv("MINIDAG_STREAM_LIMIT", "2147483647", 1);
  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
}

/**
 * 场景 C15: 仅 Data 节点
 */
TEST(DagStreamAllocatorPassTest, RunPass_OnlyDataNode) {
  auto graph = std::make_shared<ge::Graph>("data_only_graph");
  ge::Operator data_op("data_only", "Data");
  (void)graph->AddNodeByOp(data_op);
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

// --------------------
// 场景 D：ge.autoMultistreamParallelMode 解析测试
// --------------------

/**
 * 场景 D1: 设置 ge.autoMultistreamParallelMode="LoadBalance:8" - 解析冒号格式
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithAutoMultistreamMode_LoadBalance) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "LoadBalance:8";
  ge::GetThreadLocalContext().SetGraphOption(options);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  ge::GetThreadLocalContext().SetGraphOption({});
}

/**
 * 场景 D2: 设置 ge.autoMultistreamParallelMode="MainStream:6" - 解析冒号格式+MainStream策略
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithAutoMultistreamMode_MainStream) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "MainStream:6";
  ge::GetThreadLocalContext().SetGraphOption(options);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  ge::GetThreadLocalContext().SetGraphOption({});
}

/**
 * 场景 D3: 设置 ge.autoMultistreamParallelMode="LoadBalance:invalid" - 无效max_stream值
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithAutoMultistreamMode_InvalidMax) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "LoadBalance:invalid";
  ge::GetThreadLocalContext().SetGraphOption(options);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  ge::GetThreadLocalContext().SetGraphOption({});
}

/**
 * 场景 D4: 设置 ge.autoMultistreamParallelMode="LoadBalance" - legacy格式（无冒号）
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithAutoMultistreamMode_LegacyFormat) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "LoadBalance";
  ge::GetThreadLocalContext().SetGraphOption(options);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  ge::GetThreadLocalContext().SetGraphOption({});
}

/**
 * 场景 D5: 设置 ge.autoMultistreamParallelMode="LoadBalance:0" - max_val <= 0
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithAutoMultistreamMode_ZeroMax) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "LoadBalance:0";
  ge::GetThreadLocalContext().SetGraphOption(options);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  ge::GetThreadLocalContext().SetGraphOption({});
}

/**
 * 场景 D6: 设置 ge.autoMultistreamMode="LoadBalance:-5" - max_val为负数
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithAutoMultistreamMode_NegativeMax) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "LoadBalance:-5";
  ge::GetThreadLocalContext().SetGraphOption(options);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  ge::GetThreadLocalContext().SetGraphOption({});
}

/**
 * 场景 D7: 环境变量覆盖 ge.autoMultistreamParallelMode 策略
 * 设置 ge.autoMultistreamParallelMode="LoadBalance:8"，但环境变量 MINIDAG_MERGE_STRATEGY=MainStream
 */
TEST(DagStreamAllocatorPassTest, RunPass_EnvOverrideStrategy) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "LoadBalance:8";
  ge::GetThreadLocalContext().SetGraphOption(options);

  setenv("MINIDAG_MERGE_STRATEGY", "MainStream", 1);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_MERGE_STRATEGY");
  ge::GetThreadLocalContext().SetGraphOption({});
}

/**
 * 场景 D8: ge.autoMultistreamParallelMode="LoadBalance:8" + MINIDAG_STREAM_LIMIT=4
 * 环境变量同时覆盖流数上限
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithAutoMultistreamModeAndEnvOverride) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "LoadBalance:8";
  ge::GetThreadLocalContext().SetGraphOption(options);

  setenv("MINIDAG_STREAM_LIMIT", "4", 1);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
  ge::GetThreadLocalContext().SetGraphOption({});
}

/**
 * 场景 D9: ge.autoMultistreamParallelMode="MainStream:16" + MINIDAG_STREAM_LIMIT=4
 */
TEST(DagStreamAllocatorPassTest, RunPass_MainStreamWithStreamLimit) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "MainStream:16";
  ge::GetThreadLocalContext().SetGraphOption(options);

  setenv("MINIDAG_STREAM_LIMIT", "4", 1);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  unsetenv("MINIDAG_STREAM_LIMIT");
  ge::GetThreadLocalContext().SetGraphOption({});
}

/**
 * 场景 D10: ge.autoMultistreamParallelMode 超大 max_stream 值
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithAutoMultistreamMode_HugeMax) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "LoadBalance:99999999999999999999";
  ge::GetThreadLocalContext().SetGraphOption(options);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  ge::GetThreadLocalContext().SetGraphOption({});
}

/**
 * 场景 D11: ge.autoMultistreamParallelMode 合法值边界测试
 */
TEST(DagStreamAllocatorPassTest, RunPass_WithAutoMultistreamMode_ValidBoundary) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "LoadBalance:1";
  ge::GetThreadLocalContext().SetGraphOption(options);

  auto graph = BuildGraphWithControlEdge();
  ASSERT_NE(graph, nullptr);

  ge::StreamPassContext context(0);
  auto ret = RunMiniDAGStreamPass(graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);

  ge::GetThreadLocalContext().SetGraphOption({});
}

}  // namespace minidag