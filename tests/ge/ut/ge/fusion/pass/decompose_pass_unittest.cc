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
#include <gmock/gmock.h>
#include "common/share_graph.h"
#include "es_ge_test_ops.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"

#include "stub/gert_runtime_stub.h"

#include "ge/fusion/pass/decompose_pass.h"
#include "ge/fusion/pattern.h"
#include "ge/fusion/infer_shape_util.h"
#include "graph/passes/base_pass.h"
#include "graph/shape_refiner.h"

#include "common/topo_checker.h"
#include "register/custom_pass_context_impl.h"

namespace ge {
namespace fusion {
using namespace ge::es;
class UtestDecomposePass : public testing::Test {
public:
  static void SetUpTestSuite() {
  }
  static void TearDownTestSuite() {}
};
/**
 * single node match
 *      data
 *        |
 *     transdata
 *        |
 *       out
 */
TEST_F(UtestDecomposePass, SingleNode_1Input_1Output) {
  // define pass
  class TransDataToReluPass : public DecomposePass {
  TransDataToReluPass(const std::vector<AscendString> &op_types): DecomposePass(op_types) {}
  protected:
    std::unique_ptr<Graph> Replacement(const GNode &matched_node) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      return replace_graph.BuildAndReset();
    }
  };

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  CustomPassContext context;
  context.SetPassName("TransDataToReluPass");
  TransDataToReluPass transdata_2_relu_pass({TRANSDATA});
  EXPECT_EQ(transdata_2_relu_pass.Run(target_graph, context), SUCCESS);

  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "DynamicRNNV3") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}, {CONSTANT}, {"Relu"}, {"Relu"}, {CONSTANT}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(1, {{"Relu"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(2, {{"Relu"}}), "success");
    }
    if (node->GetName() == "x_reshape") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
    }
    if (node->GetName() == "y_reshape") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}}), "success");
    }
    if (node->GetType() == "Relu") {
      std::cout << node->GetName() << std::endl;
      // check origin dump op attr
      std::vector<std::string> origin_types;
      const bool has_origin_op_attr =
          ge::AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES, origin_types);
      EXPECT_TRUE(has_origin_op_attr);
      EXPECT_TRUE(origin_types.size() == 1);
      EXPECT_STREQ(origin_types[0].c_str(), TRANSDATA);
      // check pass_name attr
      const std::string kPassName = "pass_name";
      std::vector<std::string> pass_names;
      const bool has_pass_name_attr =
          ge::AttrUtils::GetListStr(node->GetOpDesc(), kPassName, pass_names);
      EXPECT_TRUE(has_pass_name_attr);
      EXPECT_TRUE(pass_names.size() == 1);
      EXPECT_STREQ(pass_names[0].c_str(), "TransDataToReluPass");
    }
  }
  EXPECT_EQ(transdata_2_relu_pass.Run(target_graph, context), NOT_CHANGED);
}

TEST_F(UtestDecomposePass, NotMeetRequirement_NOT_CHANGE) {
  // define pass
  class TransDataToReluPass : public DecomposePass {
   public:
    TransDataToReluPass(const std::vector<AscendString> &op_type) : DecomposePass(op_type) {}
   protected:
    bool MeetRequirements(const GNode &matched_node) override {
      return false;
    }
    std::unique_ptr<Graph> Replacement(const GNode &matched_node) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      return replace_graph.BuildAndReset();
    }
  };

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  std::vector<GNode> target_nodes;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == TRANSDATA) {
      target_nodes.emplace_back(NodeAdapter::Node2GNode(node));
    }
  }
  CustomPassContext context;
  TransDataToReluPass transdata_2_relu_pass({TRANSDATA});
  EXPECT_EQ(transdata_2_relu_pass.Run(target_graph, context), NOT_CHANGED);
}
TEST_F(UtestDecomposePass, ReplacementInvalid_Failed) {
  // define pass
  class TransDataToReluPass : public DecomposePass {
    TransDataToReluPass(const std::vector<AscendString> &op_types): DecomposePass(op_types) {}
   protected:
    bool MeetRequirements(const GNode &matched_node) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const GNode &matched_node) override { // WRONG REPLACEMENT
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto data1 = EsCreateGraphInput(esb_graph, 1);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      esb_graph->SetGraphOutput(data1, 1);
      return replace_graph.BuildAndReset();
    }
  };

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  CustomPassContext context;
  TransDataToReluPass transdata_2_relu_pass({TRANSDATA});
  auto ret = transdata_2_relu_pass.Run(target_graph, context);
  EXPECT_NE(ret, NOT_CHANGED);
  EXPECT_NE(ret, SUCCESS);
}

namespace {
graphStatus StubPropagateInferFunc(Operator &op) {
  if (op.GetInputsSize() == 0U || op.GetOutputsSize() == 0U) {
    return GRAPH_SUCCESS;
  }
  auto in_desc = op.GetInputDesc(0U);
  auto out_desc = op.GetOutputDesc(0U);
  out_desc.SetShape(in_desc.GetShape());
  out_desc.SetDataType(in_desc.GetDataType());
  (void) op.UpdateOutputDesc(0U, out_desc);
  return GRAPH_SUCCESS;
}

// UT 环境下 Space_registry 未初始化，给 replacement 内仍未挂 InferFunc 的节点补一个 V1 stub，
// 使 InferShape 走 V1 路径，避免在 Data/Relu 等节点上调用 V2 时因 Space_registry 为空而失败。
void AttachStubInferFuncIfMissing(const std::unique_ptr<Graph> &replacement) {
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*replacement);
  ASSERT_NE(compute_graph, nullptr);
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      continue;
    }
    if (op_desc->GetInferFunc() == nullptr) {
      op_desc->AddInferFunc(StubPropagateInferFunc);
    }
  }
}
}  // namespace

TEST_F(UtestDecomposePass, InferShapeForReplacementGraph_BasicShapeDtypeInfer) {
  class CastInferShapePass : public DecomposePass {
   public:
    CastInferShapePass(const std::vector<AscendString> &op_types) : DecomposePass(op_types) {}
   protected:
    std::unique_ptr<Graph> Replacement(const GNode &matched_node) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      auto replacement = replace_graph.BuildAndReset();
      AttachStubInferFuncIfMissing(replacement);
      EXPECT_EQ(InferShapeUtil::InferShape(*replacement, matched_node), SUCCESS);
      return replacement;
    }
  };

  auto target_compute_graph = gert::ShareGraph::SingleInputAicoreGraph();
  auto data = target_compute_graph->FindNode("data");
  ASSERT_NE(data, nullptr);
  // 同步设置 current 与 origin 的 shape/format/dtype，避免 V1 InferShape 流程中
  // NodeShapeTransUtils 因 current 与 origin 不一致而把 shape 还原为 origin shape。
  auto data_out_desc = data->GetOpDesc()->MutableOutputDesc(0);
  data_out_desc->SetShape(GeShape({1, 2, 3}));
  data_out_desc->SetOriginShape(GeShape({1, 2, 3}));
  data_out_desc->SetDataType(DT_FLOAT16);
  data_out_desc->SetOriginDataType(DT_FLOAT16);
  data_out_desc->SetFormat(FORMAT_ND);
  data_out_desc->SetOriginFormat(FORMAT_ND);

  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  CustomPassContext context;
  context.SetPassName("CastInferShapePass");
  CastInferShapePass pass({"Cast"});
  EXPECT_EQ(pass.Run(target_graph, context), SUCCESS);

  NodePtr relu_node_after_replace = nullptr;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Relu") {
      relu_node_after_replace = node;
      break;
    }
  }
  ASSERT_NE(relu_node_after_replace, nullptr);

  auto relu_out_desc = relu_node_after_replace->GetOpDesc()->GetOutputDesc(0);
  auto relu_shape = relu_out_desc.GetShape();
  EXPECT_EQ(relu_shape.GetDimNum(), 3U);
  EXPECT_EQ(relu_shape.GetDim(0), 1);
  EXPECT_EQ(relu_shape.GetDim(1), 2);
  EXPECT_EQ(relu_shape.GetDim(2), 3);
  EXPECT_EQ(relu_out_desc.GetDataType(), DT_FLOAT16);
}
} // namespace fusion
} // namespace ge