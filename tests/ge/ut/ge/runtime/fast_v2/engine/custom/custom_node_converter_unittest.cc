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
#include "engine/custom/converter/custom_node_converter.h"
#include "engine/node_converter_utils.h"
#include "common/share_graph.h"
#include "common/summary_checker.h"
#include "ge/ut/ge/runtime/fast_v2/common/const_data_helper.h"
#include "engine/gelocal/inputs_converter.h"
#include "common/bg_test.h"
#include "common/topo_checker.h"
#include "lowering/placement/placed_lowering_result.h"
#include "graph/utils/inference_rule.h"
#include "graph/debug/ge_attr_define.h"

namespace gert {
using namespace ge;
using namespace bg;
class CustomNodeConverterUT : public bg::BgTestAutoCreate3StageFrame {
 protected:
  void SetUp() override {
    BgTestAutoCreate3StageFrame::SetUp();
  }
  void TearDown() override {
    BgTestAutoCreate3StageFrame::TearDown();
  }

  void LowerCustomOpAndGetExeGraph(const ge::ComputeGraphPtr &graph, ge::ExecuteGraph *&exe_graph) {
    auto root_model = GeModelBuilder(graph).BuildGeRootModel();
    auto global_data = GlobalDataFaker(root_model).Build();
    global_data.SetExternalAllocator(nullptr, ExecuteGraphType::kInit);
    global_data.SetExternalAllocator(nullptr, ExecuteGraphType::kMain);
    bg::LowerConstDataNode(global_data);

    LowerInput data_input = {{}, {}, &global_data};
    auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
    auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
    auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);
    ASSERT_TRUE(data0_ret.result.IsSuccess());
    ASSERT_TRUE(data1_ret.result.IsSuccess());
    ASSERT_TRUE(data2_ret.result.IsSuccess());
    LowerInput custom_op_input = {{data0_ret.out_shapes[0], data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                                  {data0_ret.out_addrs[0], data1_ret.out_addrs[0], data2_ret.out_addrs[0]},
                                  &global_data};
    graph->FindNode("data0")->GetOpDesc()->SetExtAttr("_lowering_result",
        gert::PlacedLoweringResult(graph->FindNode("data0"), std::move(data0_ret)));
    graph->FindNode("data1")->GetOpDesc()->SetExtAttr("_lowering_result",
        gert::PlacedLoweringResult(graph->FindNode("data1"), std::move(data1_ret)));
    graph->FindNode("data2")->GetOpDesc()->SetExtAttr("_lowering_result",
        gert::PlacedLoweringResult(graph->FindNode("data2"), std::move(data2_ret)));

    auto ret = LoweringCustomNode(graph->FindNode("custom_op"), custom_op_input);
    ASSERT_TRUE(ret.result.IsSuccess());
    ASSERT_EQ(ret.out_addrs.size(), 1);
    ASSERT_EQ(ret.out_shapes.size(), 1);
    auto frame = bg::ValueHolder::PopGraphFrame();
    ASSERT_NE(frame, nullptr);
    exe_graph = frame->GetExecuteGraph().get();
  }
};

/**
 * 验证普通非三类 CustomOp 的 lowering 基线拓扑。
 * 防止已有 CustomOp 被误插入三类算子的 shape update 后处理链。
 */
TEST_F(CustomNodeConverterUT, custom_op_convert_test) {
  auto graph = ShareGraph::BuildCustomOpGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).Build();
  global_data.SetExternalAllocator(nullptr, ExecuteGraphType::kInit);
  global_data.SetExternalAllocator(nullptr, ExecuteGraphType::kMain);
  bg::LowerConstDataNode(global_data);

  // Lower custom_op 的输入前，需要先把三个 Data 前驱节点 lowering 出 shape/data holder。
  LowerInput data_input = {{}, {}, &global_data};
  auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);
  ASSERT_TRUE(data0_ret.result.IsSuccess());
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  LowerInput add_input = {
      {data0_ret.out_shapes[0], data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
      {data0_ret.out_addrs[0], data1_ret.out_addrs[0], data2_ret.out_addrs[0]},
      &global_data};
  graph->FindNode("data0")->GetOpDesc()->SetExtAttr("_lowering_result",
      gert::PlacedLoweringResult(graph->FindNode("data0"), std::move(data0_ret)));
  graph->FindNode("data1")->GetOpDesc()->SetExtAttr("_lowering_result",
      gert::PlacedLoweringResult(graph->FindNode("data1"), std::move(data1_ret)));
  graph->FindNode("data2")->GetOpDesc()->SetExtAttr("_lowering_result",
      gert::PlacedLoweringResult(graph->FindNode("data2"), std::move(data2_ret)));

  // 这里不设置 _unknown_shape_type=DEPEND_SHAPE_RANGE，验证普通 CustomOp 仍走基线拓扑。
  auto custom_op = graph->FindNode("custom_op");
  auto ret = LoweringCustomNode(custom_op, add_input);
  ASSERT_TRUE(ret.result.IsSuccess());
  ASSERT_EQ(ret.out_addrs.size(), 1);
  ASSERT_EQ(ret.out_shapes.size(), 1);
  ASSERT_EQ(ret.order_holders.size(), 0);
  auto frame = bg::ValueHolder::PopGraphFrame();
  ASSERT_NE(frame, nullptr);
  auto exe_graph = frame->GetExecuteGraph().get();
  ASSERT_NE(exe_graph, nullptr);
  ASSERT_EQ(ExeGraphSummaryChecker(exe_graph).StrictAllNodeTypes({{"Data", 5},
                                                                  {"Const", 8},
                                                                  {"BuildRefTensor", 3},
                                                                  {"CalcTensorSizeFromStorage", 3},
                                                                  {"ExecuteCustomOp", 1},
                                                                  {"FreeCustomOpWorkspaces", 1},
                                                                  {"FreeMemory", 4},
                                                                  {"SelectL2Allocator", 1},
                                                                  {"SplitRtStreams", 1},
                                                                  {"InnerData", 4},
                                                                  {"MakeSureTensorAtDevice", 3},
                                                                  {"SplitDataTensor", 4}}), "success");
  // 非三类 CustomOp 不能插入 shape buffer 后处理链路，避免影响已有普通自定义算子。
  EXPECT_EQ(ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "UpdateCustomOpOutputShape"), nullptr);
  EXPECT_EQ(ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "SyncStream"), nullptr);
}

TEST_F(CustomNodeConverterUT, custom_op_convert_with_inference_rule_test) {
  const std::string rule = R"({"shape":{"inputs":[["s0"],["s1"],["s2"]],"outputs":[["s0","s1","s2"]]}})";
  auto graph = ShareGraph::BuildCustomOpGraph();
  auto custom_op = graph->FindNode("custom_op");
  AttrUtils::SetStr(custom_op->GetOpDesc(), ge::ATTR_NAME_INFER_RULE, rule);

  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).Build();
  global_data.SetExternalAllocator(nullptr, ExecuteGraphType::kInit);
  global_data.SetExternalAllocator(nullptr, ExecuteGraphType::kMain);
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};
  auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);
  ASSERT_TRUE(data0_ret.result.IsSuccess());
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  LowerInput add_input = {
      {data0_ret.out_shapes[0], data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
      {data0_ret.out_addrs[0], data1_ret.out_addrs[0], data2_ret.out_addrs[0]},
      &global_data};
  graph->FindNode("data0")->GetOpDesc()->SetExtAttr("_lowering_result",
      gert::PlacedLoweringResult(graph->FindNode("data0"), std::move(data0_ret)));
  graph->FindNode("data1")->GetOpDesc()->SetExtAttr("_lowering_result",
      gert::PlacedLoweringResult(graph->FindNode("data1"), std::move(data1_ret)));
  graph->FindNode("data2")->GetOpDesc()->SetExtAttr("_lowering_result",
      gert::PlacedLoweringResult(graph->FindNode("data2"), std::move(data2_ret)));

  auto ret = LoweringCustomNode(custom_op, add_input);
  ASSERT_TRUE(ret.result.IsSuccess());
  ASSERT_EQ(ret.out_addrs.size(), 1);
  ASSERT_EQ(ret.out_shapes.size(), 1);

  auto frame = bg::ValueHolder::PopGraphFrame();
  ASSERT_NE(frame, nullptr);
  auto exe_graph = frame->GetExecuteGraph().get();
  ASSERT_NE(exe_graph, nullptr);

  auto infer_shape_node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "InferShapeByRule");
  ASSERT_NE(infer_shape_node, nullptr);

  auto execute_node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "ExecuteCustomOpWithInferShape");
  ASSERT_NE(execute_node, nullptr);
  EXPECT_EQ(execute_node->GetOpDescPtr()->GetInputsSize(), 7U);
}

/**
 * 验证三类 CustomOp lowering 会创建 workspace 语义下的 shape update 后处理链。
 * 同时校验这些节点正确连接在 ExecuteCustomOp 之后。
 */
TEST_F(CustomNodeConverterUT, third_class_custom_op_convert_adds_shape_update_chain) {
  auto graph = ShareGraph::BuildCustomOpGraph();
  AttrUtils::SetInt(graph->FindNode("custom_op")->GetOpDesc(), ge::ATTR_NAME_UNKNOWN_SHAPE_TYPE, ge::DEPEND_SHAPE_RANGE);
  ge::ExecuteGraph *exe_graph = nullptr;
  LowerCustomOpAndGetExeGraph(graph, exe_graph);
  ASSERT_NE(exe_graph, nullptr);
  ASSERT_EQ(ExeGraphSummaryChecker(exe_graph).DirectNodeTypesOnlyCareAbout({{"ExecuteCustomOp", 1},
                                                                            {"FreeCustomOpWorkspaces", 1},
                                                                            {"FreeMemory", 4},
                                                                            {"SplitDataTensor", 4},
                                                                            {"SyncStream", 1},
                                                                            {"UpdateCustomOpOutputShape", 1}}),
            "success");

  auto execute_node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "ExecuteCustomOp");
  auto sync_node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "SyncStream");
  auto update_shape_node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "UpdateCustomOpOutputShape");
  ASSERT_NE(execute_node, nullptr);
  ASSERT_NE(sync_node, nullptr);
  ASSERT_NE(update_shape_node, nullptr);
  EXPECT_EQ(FastNodeTopoChecker(sync_node).StrictConnectFrom({{"SplitRtStreams", 0}, {"ExecuteCustomOp"}}), "success");
  EXPECT_EQ(FastNodeTopoChecker(update_shape_node)
                .StrictConnectFrom({{"ExecuteCustomOp", 1}, {"ExecuteCustomOp", 0}, {"SyncStream"}}),
            "success");
}

/**
 * 验证 CustomOp 带 inference rule 并走 ExecuteCustomOpWithInferShape 时，
 * 三类算子的 shape update 后处理链仍然保留。
 */
TEST_F(CustomNodeConverterUT, third_class_custom_op_with_inference_rule_keeps_shape_update_chain) {
  const std::string rule = R"({"shape":{"inputs":[["s0"],["s1"],["s2"]],"outputs":[["s0","s1","s2"]]}})";
  auto graph = ShareGraph::BuildCustomOpGraph();
  auto custom_op = graph->FindNode("custom_op");
  AttrUtils::SetInt(custom_op->GetOpDesc(), ge::ATTR_NAME_UNKNOWN_SHAPE_TYPE, ge::DEPEND_SHAPE_RANGE);
  AttrUtils::SetStr(custom_op->GetOpDesc(), ge::ATTR_NAME_INFER_RULE, rule);

  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).Build();
  global_data.SetExternalAllocator(nullptr, ExecuteGraphType::kInit);
  global_data.SetExternalAllocator(nullptr, ExecuteGraphType::kMain);
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};
  auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);
  ASSERT_TRUE(data0_ret.result.IsSuccess());
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  LowerInput add_input = {
      {data0_ret.out_shapes[0], data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
      {data0_ret.out_addrs[0], data1_ret.out_addrs[0], data2_ret.out_addrs[0]},
      &global_data};
  graph->FindNode("data0")->GetOpDesc()->SetExtAttr("_lowering_result",
      gert::PlacedLoweringResult(graph->FindNode("data0"), std::move(data0_ret)));
  graph->FindNode("data1")->GetOpDesc()->SetExtAttr("_lowering_result",
      gert::PlacedLoweringResult(graph->FindNode("data1"), std::move(data1_ret)));
  graph->FindNode("data2")->GetOpDesc()->SetExtAttr("_lowering_result",
      gert::PlacedLoweringResult(graph->FindNode("data2"), std::move(data2_ret)));

  auto ret = LoweringCustomNode(custom_op, add_input);
  ASSERT_TRUE(ret.result.IsSuccess());
  ASSERT_EQ(ret.out_addrs.size(), 1);
  ASSERT_EQ(ret.out_shapes.size(), 1);
  auto frame = bg::ValueHolder::PopGraphFrame();
  ASSERT_NE(frame, nullptr);
  auto exe_graph = frame->GetExecuteGraph().get();
  ASSERT_NE(exe_graph, nullptr);
  ASSERT_EQ(ExeGraphSummaryChecker(exe_graph).DirectNodeTypesOnlyCareAbout({{"ExecuteCustomOpWithInferShape", 1},
                                                                            {"FreeCustomOpWorkspaces", 1},
                                                                            {"InferShapeByRule", 1},
                                                                            {"SyncStream", 1},
                                                                            {"UpdateCustomOpOutputShape", 1}}),
            "success");
}
}
