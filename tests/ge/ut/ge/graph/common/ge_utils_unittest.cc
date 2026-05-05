/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <gtest/gtest.h>
#include "common/ge_inner_error_codes.h"
#include "framework/common/framework_types_internal.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/node_adapter.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_tensor.h"
#include "api/gelib/gelib.h"
#include "ge/ge_api.h"

#include "common/env_path.h"
#include "common/share_graph.h"
#include "ge/ge_utils.h"
#include "ge/fusion/subgraph_boundary.h"

namespace ge {
namespace {
const std::string kAicoreEngineName = "AIcoreEngine";

graphStatus StubInferFunc(Operator &op) {
  auto in = op.GetInputDesc(0);
  auto out = op.GetOutputDesc(0);
  out.SetShape(in.GetShape());
  out.SetDataType(in.GetDataType());
  op.UpdateOutputDesc((int)0, out);
  return GRAPH_SUCCESS;
}

// Data/Const 节点的 output desc 已由 RefreshReplacementInputDescs 正确设置，
// InferShapePass 不会从 peer 刷新其 input desc（无前驱），直接读 input 会拿到旧值。
// 因此 Data/Const 节点挂 no-op stub，保持 output desc 不变。
graphStatus NoOpInferFunc(Operator &) {
  return GRAPH_SUCCESS;
}

// 值依赖算子的 InferFunc：读 input[0] 的常量值（int64 数组）作为 output 的 dims。
graphStatus VDepInferFunc(Operator &op) {
  const auto *const_data = OpDescUtils::GetInputConstData(op, 0U);
  if (const_data == nullptr) {
    return GRAPH_FAILED;
  }
  const auto *dims = reinterpret_cast<const int64_t *>(const_data->GetData().GetData());
  const size_t dim_count = const_data->GetData().GetSize() / sizeof(int64_t);
  auto out_desc = op.GetOutputDesc(0U);
  out_desc.SetShape(ge::Shape(std::vector<int64_t>(dims, dims + dim_count)));
  (void) op.UpdateOutputDesc((int) 0, out_desc);
  return GRAPH_SUCCESS;
}

// 构造一个挂 NoOp infer 的 Data 节点（以及 ATTR_NAME_INDEX）。
NodePtr AddDataNode(const ComputeGraphPtr &graph, const std::string &name, int64_t index,
                    const GeTensorDesc &desc) {
  auto op = std::make_shared<OpDesc>(name, DATA);
  op->AddInputDesc(desc);
  op->AddOutputDesc(desc);
  AttrUtils::SetInt(op, ATTR_NAME_INDEX, index);
  op->AddInferFunc(NoOpInferFunc);
  return graph->AddNode(op);
}

// 构造一个挂 StubInferFunc 的 Relu 节点（input/output 同 desc）。
NodePtr AddReluNode(const ComputeGraphPtr &graph, const std::string &name, const GeTensorDesc &desc) {
  auto op = std::make_shared<OpDesc>(name, "Relu");
  op->AddInputDesc(desc);
  op->AddOutputDesc(desc);
  op->AddInferFunc(StubInferFunc);
  return graph->AddNode(op);
}

struct DataReluChain {
  NodePtr data;
  NodePtr relu;
};
// Data(index)->Relu，input/output 同 desc，挂 NoOp/Stub。
DataReluChain AddDataReluChain(const ComputeGraphPtr &graph, const std::string &suffix, int64_t index,
                               const GeTensorDesc &desc) {
  auto data = AddDataNode(graph, "data_r" + suffix, index, desc);
  auto relu = AddReluNode(graph, "relu_r" + suffix, desc);
  GraphUtils::AddEdge(data->GetOutDataAnchor(0), relu->GetInDataAnchor(0));
  return {data, relu};
}

// 构造一个 int64 类型的常量节点，desc.shape={vals.size()}，weight 由 vals 提供。
NodePtr AddInt64ConstNode(const ComputeGraphPtr &graph, const std::string &name,
                          const std::vector<int64_t> &vals) {
  GeTensorDesc desc(GeShape({static_cast<int64_t>(vals.size())}), FORMAT_ND, DT_INT64);
  auto op = std::make_shared<OpDesc>(name, CONSTANT);
  op->AddOutputDesc(desc);
  op->AddInferFunc(NoOpInferFunc);
  auto node = graph->AddNode(op);
  auto tensor = std::make_shared<GeTensor>(
      desc, reinterpret_cast<const uint8_t *>(vals.data()), vals.size() * sizeof(int64_t));
  (void) OpDescUtils::SetWeights(*node, {tensor});
  return node;
}

// 构造值依赖算子节点：input desc = in_desc，output desc = out_desc，infer=VDepInferFunc。
NodePtr AddVDepNode(const ComputeGraphPtr &graph, const std::string &name, const GeTensorDesc &in_desc,
                    const GeTensorDesc &out_desc) {
  auto op = std::make_shared<OpDesc>(name, "VDep");
  op->AddInputDesc(in_desc);
  op->AddOutputDesc(out_desc);
  op->AddInferFunc(VDepInferFunc);
  return graph->AddNode(op);
}

// 把 boundary 第 boundary_idx 个输入连到 consumer 节点的 consumer_input_idx 输入。
void AddBoundaryInput(fusion::SubgraphBoundary &boundary, int64_t boundary_idx, const NodePtr &consumer,
                      int32_t consumer_input_idx) {
  fusion::SubgraphInput si;
  (void) si.AddInput({NodeAdapter::Node2GNode(consumer), consumer_input_idx});
  (void) boundary.AddInput(boundary_idx, si);
}

// 断言节点 output[0] 的 shape 与 dtype。
void ExpectOutputShapeDtype(const NodePtr &node, const std::vector<int64_t> &expected_dims,
                            DataType expected_dtype) {
  const auto out_desc = node->GetOpDesc()->GetOutputDesc(0);
  const auto shape = out_desc.GetShape();
  EXPECT_EQ(shape.GetDimNum(), expected_dims.size());
  for (size_t i = 0; i < expected_dims.size(); ++i) {
    EXPECT_EQ(shape.GetDim(i), expected_dims[i]);
  }
  EXPECT_EQ(out_desc.GetDataType(), expected_dtype);
}
}
class UtestGeUtils : public testing::Test {
 public:
 static void SetUpTestSuite() {
   std::map<string, string> options;
   EXPECT_EQ(GELib::Initialize(options), SUCCESS);
   auto instance = GELib::GetInstance();
   EXPECT_NE(instance, nullptr);
 }
 static void TearDownTestSuite() {
   GELib::GetInstance()->Finalize();
 }
};

TEST_F(UtestGeUtils, CheckNodeSupportOnAicore_NotSupport) {
  // make node
  OpDescPtr add_op = std::make_shared<OpDesc>("add", "Fool");
  AttrUtils::SetBool(add_op, "is_supported", false);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("default");
  auto add_node = graph->AddNode(add_op);
  auto add_gnode = NodeAdapter::Node2GNode(add_node);

  bool is_support = false;
  AscendString unsupported_reason;
  EXPECT_NE(GeUtils::CheckNodeSupportOnAicore(add_gnode, is_support, unsupported_reason), SUCCESS);
  EXPECT_TRUE(!is_support);
  EXPECT_STREQ(unsupported_reason.GetString(), "Cannot get op info by op type Add");
}

TEST_F(UtestGeUtils, InferShape_SUCCESS) {
  auto compute_graph = gert::ShareGraph::AicoreGraph();
  auto graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);

  const auto stub_infer_func = StubInferFunc;
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto output_shape_before_infer = node->GetOpDesc()->GetOutputDesc(0).GetShape();
    node->GetOpDesc()->AddInferFunc(stub_infer_func);
  }

  std::vector<Shape> input_shapes = {Shape({1,2,3,4}), Shape({1,2,3,4})};
  EXPECT_EQ(GeUtils::InferShape(*graph, input_shapes), SUCCESS);
  auto add = compute_graph->FindFirstNodeMatchType(ADD);
  auto output_shape_after_infer = add->GetOpDesc()->GetOutputDesc(0).GetShape();
  EXPECT_EQ(output_shape_after_infer.ToString(), "1,2,3,4");
}

TEST_F(UtestGeUtils, InferShape_input_shape_count_not_match) {
  auto compute_graph = gert::ShareGraph::AicoreGraph();
  auto graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);

  std::vector<Shape> input_shapes = {Shape({1,2,3,4})};
  EXPECT_NE(GeUtils::InferShape(*graph, input_shapes), SUCCESS);
}

// Helper: build a simple replacement ComputeGraph:
//   Data(index=data_index, shape=data_shape, dtype=data_dtype) -> Relu
// All nodes get a stub infer func that propagates input[0] shape/dtype to output[0].
static ComputeGraphPtr BuildReplacementGraphWithRelu(int64_t data_index,
                                                     const GeShape &data_shape,
                                                     DataType data_dtype) {
  auto replacement_compute_graph = std::make_shared<ComputeGraph>("replacement");

  // Data node
  auto data_op = std::make_shared<OpDesc>("data_r", DATA);
  GeTensorDesc data_desc(data_shape, FORMAT_ND, data_dtype);
  data_op->AddInputDesc(data_desc);
  data_op->AddOutputDesc(data_desc);
  AttrUtils::SetInt(data_op, ATTR_NAME_INDEX, data_index);
  data_op->AddInferFunc(NoOpInferFunc);
  auto data_node = replacement_compute_graph->AddNode(data_op);

  // Relu node
  auto relu_op = std::make_shared<OpDesc>("relu_r", "Relu");
  relu_op->AddInputDesc(GeTensorDesc(data_shape, FORMAT_ND, data_dtype));
  relu_op->AddOutputDesc(GeTensorDesc(data_shape, FORMAT_ND, data_dtype));
  relu_op->AddInferFunc(StubInferFunc);
  auto relu_node = replacement_compute_graph->AddNode(relu_op);

  GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
  return replacement_compute_graph;
}

/**
 * target graph:  data1(shape={1,2,3}, DT_FLOAT16) -> add1 -> NetOutput
 *                data2(shape={1,2,3}, DT_FLOAT16) --^
 *
 * boundary input[0]: add1 input[0] (producer: data1, shape={1,2,3}, DT_FLOAT16)
 *
 * replacement: data_r(index=0, shape={-1}, DT_FLOAT32) -> relu_r
 *
 * After InferShape: relu_r input/output shape should become {1,2,3} with DT_FLOAT16
 * (shape/dtype/format propagated from boundary producer desc to replacement Data node)
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_BasicShapeDtypeInfer) {
  // Build target graph with known shapes for data nodes
  auto target_compute_graph = gert::ShareGraph::AicoreGraph();
  // Set concrete shapes on data1 so boundary provides a known shape
  auto data1 = target_compute_graph->FindNode("data1");
  ASSERT_NE(data1, nullptr);
  GeTensorDesc data1_desc(GeShape({1, 2, 3}), FORMAT_ND, DT_FLOAT16);
  data1->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape({1, 2, 3}));
  data1->GetOpDesc()->MutableOutputDesc(0)->SetDataType(DT_FLOAT16);
  data1->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_ND);

  auto add1 = target_compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);

  // Build replacement graph: data_r(index=0, shape={-1}, DT_FLOAT32) -> relu_r
  auto replacement_compute_graph = BuildReplacementGraphWithRelu(0, GeShape({-1}), DT_FLOAT);
  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement_compute_graph);

  // Build SubgraphBoundary: boundary input[0] = add1 input[0] (producer is data1)
  fusion::SubgraphBoundary boundary;
  fusion::SubgraphInput subgraph_input;
  ASSERT_EQ(subgraph_input.AddInput({NodeAdapter::Node2GNode(add1), 0}), SUCCESS);
  ASSERT_EQ(boundary.AddInput(0, subgraph_input), SUCCESS);

  dlog_setlevel(GE_MODULE_NAME_U16, 0, 1);
  EXPECT_EQ(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);

  // Verify relu_r output shape and dtype were inferred from data1's output desc
  auto relu_r = replacement_compute_graph->FindNode("relu_r");
  ASSERT_NE(relu_r, nullptr);
  const auto output_shape = relu_r->GetOpDesc()->GetOutputDesc(0).GetShape();
  EXPECT_EQ(output_shape.GetDimNum(), 3U);
  EXPECT_EQ(output_shape.GetDim(0), 1);
  EXPECT_EQ(output_shape.GetDim(1), 2);
  EXPECT_EQ(output_shape.GetDim(2), 3);
  EXPECT_EQ(relu_r->GetOpDesc()->GetOutputDesc(0).GetDataType(), DT_FLOAT16);
}

/**
 * target graph:  const1(weight={4,5}, DT_INT64, shape={2}) -> consumer1
 *
 * boundary input[0]: consumer1 input[0] (producer: const1)
 *
 * replacement: Data(index=0, DT_INT64, shape={2}) -> ValueDepOp -> output(shape={-1,-1})
 * ValueDepOp's InferFunc reads GetInputConstData(op, 0) and uses the values as output dims.
 *
 * After InferShape: ValueDepOp output shape should be {4, 5}
 * (const weight propagated via ATTR_NAME_VALUE to consumer input desc,
 *  then correctly read by GetInputConstData in InferFunc)
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_ConstProducerPropagatesValue) {
  // Target: const1(weight={4,5}, int64) -> consumer1
  auto target = std::make_shared<ComputeGraph>("target_const");
  GeTensorDesc const_desc(GeShape({2}), FORMAT_ND, DT_INT64);
  auto const_node = AddInt64ConstNode(target, "const1", {4L, 5L});

  auto consumer_op = std::make_shared<OpDesc>("consumer1", "Consumer");
  consumer_op->AddInputDesc(const_desc);
  consumer_op->AddOutputDesc(GeTensorDesc(GeShape({-1, -1}), FORMAT_ND, DT_FLOAT));
  auto consumer_node = target->AddNode(consumer_op);
  GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), consumer_node->GetInDataAnchor(0));

  // Replacement: Data(index=0, int64) -> VDep
  auto replacement = std::make_shared<ComputeGraph>("replacement_vdep");
  auto data_node = AddDataNode(replacement, "data_r", 0, const_desc);
  auto vdep_node = AddVDepNode(replacement, "vdep", const_desc,
                               GeTensorDesc(GeShape({-1, -1}), FORMAT_ND, DT_FLOAT));
  GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), vdep_node->GetInDataAnchor(0));

  fusion::SubgraphBoundary boundary;
  AddBoundaryInput(boundary, 0, consumer_node, 0);

  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement);
  EXPECT_EQ(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);

  // VDep 输出 shape 应由 const weight 推出 {4, 5}
  ExpectOutputShapeDtype(vdep_node, {4, 5}, DT_FLOAT);
}

/**
 * target graph:  data1(non-const) -> add1
 *
 * boundary input[0]: add1 input[0] (producer: data1, non-const)
 *
 * replacement: data_r(index=0) -> relu_r
 *
 * InferShape should succeed, and relu_r input[0] desc should NOT have ATTR_NAME_VALUE
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_NonConstProducerNoValueSet) {
  auto target_compute_graph = gert::ShareGraph::AicoreGraph();
  auto add1 = target_compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);

  auto replacement_compute_graph = BuildReplacementGraphWithRelu(0, GeShape({-1, -1, -1}), DT_FLOAT);
  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement_compute_graph);

  // boundary input[0] = add1 input[0] (producer is data1, non-const)
  fusion::SubgraphBoundary boundary;
  fusion::SubgraphInput subgraph_input;
  ASSERT_EQ(subgraph_input.AddInput({NodeAdapter::Node2GNode(add1), 0}), SUCCESS);
  ASSERT_EQ(boundary.AddInput(0, subgraph_input), SUCCESS);

  EXPECT_EQ(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);

  // Verify ATTR_NAME_VALUE was NOT set on relu_r input[0] desc
  auto relu_r = replacement_compute_graph->FindNode("relu_r");
  ASSERT_NE(relu_r, nullptr);
  ConstGeTensorPtr value_tensor;
  EXPECT_FALSE(AttrUtils::GetTensor(relu_r->GetOpDesc()->MutableInputDesc(0), ATTR_NAME_VALUE, value_tensor));
}

/**
 * boundary has 1 input (index=0), but replacement has 2 Data nodes (index=0 and index=1).
 * RefreshReplacementInputDescs will fail when it tries to look up index=1 in the boundary map.
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_BoundaryInputCountMismatch) {
  auto target_compute_graph = gert::ShareGraph::AicoreGraph();
  auto add1 = target_compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);

  // Build replacement graph with 2 Data nodes (index=0 and index=1) -> add_r -> NetOutput
  auto replacement_compute_graph = std::make_shared<ComputeGraph>("replacement_mismatch");
  auto data_op0 = std::make_shared<OpDesc>("data_r0", DATA);
  GeTensorDesc desc0(GeShape({-1}), FORMAT_ND, DT_FLOAT);
  data_op0->AddInputDesc(desc0);
  data_op0->AddOutputDesc(desc0);
  AttrUtils::SetInt(data_op0, ATTR_NAME_INDEX, static_cast<int64_t>(0));
  auto data_node0 = replacement_compute_graph->AddNode(data_op0);

  auto data_op1 = std::make_shared<OpDesc>("data_r1", DATA);
  GeTensorDesc desc1(GeShape({-1}), FORMAT_ND, DT_FLOAT);
  data_op1->AddInputDesc(desc1);
  data_op1->AddOutputDesc(desc1);
  AttrUtils::SetInt(data_op1, ATTR_NAME_INDEX, static_cast<int64_t>(1));
  auto data_node1 = replacement_compute_graph->AddNode(data_op1);

  auto add_op = std::make_shared<OpDesc>("add_r", ADD);
  add_op->AddInputDesc(desc0);
  add_op->AddInputDesc(desc1);
  add_op->AddOutputDesc(desc0);
  auto add_r_node = replacement_compute_graph->AddNode(add_op);

  GraphUtils::AddEdge(data_node0->GetOutDataAnchor(0), add_r_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0), add_r_node->GetInDataAnchor(1));
  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement_compute_graph);

  // boundary has only 1 input (index=0); replacement needs index=0 and index=1
  fusion::SubgraphBoundary boundary;
  fusion::SubgraphInput subgraph_input;
  ASSERT_EQ(subgraph_input.AddInput({NodeAdapter::Node2GNode(add1), 0}), SUCCESS);
  ASSERT_EQ(boundary.AddInput(0, subgraph_input), SUCCESS);

  EXPECT_NE(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);
}

/**
 * 边界有 2 个输入，分别来自 2 个不同 tensor producer（data1 和 data2），shape/dtype 各不相同。
 * 验证两路 shape/dtype 均被正确传播到各自的 replacement Data 节点。
 *
 * target graph:  data1(shape={2,3}, DT_FLOAT16) -> add1
 *                data2(shape={4,5}, DT_FLOAT)   --^
 *
 * boundary input[0]: add1 input[0] (producer: data1)
 * boundary input[1]: add1 input[1] (producer: data2)
 *
 * replacement: data_r0(index=0)->relu_r0, data_r1(index=1)->relu_r1
 *
 * After InferShape: relu_r0 output = {2,3}/DT_FLOAT16, relu_r1 output = {4,5}/DT_FLOAT
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_MultipleInputsDifferentProducers) {
  // Target: data1({2,3}, FLOAT16) + data2({4,5}, FLOAT) -> add1
  auto target = std::make_shared<ComputeGraph>("target_multi_diff");
  GeTensorDesc desc1(GeShape({2, 3}), FORMAT_ND, DT_FLOAT16);
  GeTensorDesc desc2(GeShape({4, 5}), FORMAT_ND, DT_FLOAT);
  auto data1_node = AddDataNode(target, "data1", 0, desc1);
  auto data2_node = AddDataNode(target, "data2", 1, desc2);

  auto add_op = std::make_shared<OpDesc>("add1", ADD);
  add_op->AddInputDesc(desc1);
  add_op->AddInputDesc(desc2);
  add_op->AddOutputDesc(desc1);
  add_op->AddInferFunc(StubInferFunc);
  auto add_node = target->AddNode(add_op);
  GraphUtils::AddEdge(data1_node->GetOutDataAnchor(0), add_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(data2_node->GetOutDataAnchor(0), add_node->GetInDataAnchor(1));

  // Replacement: two independent Data->Relu chains，初始 shape/dtype 故意写成与目标不同。
  auto replacement = std::make_shared<ComputeGraph>("replacement_multi_diff");
  GeTensorDesc wild_desc(GeShape({-1}), FORMAT_ND, DT_FLOAT);
  auto chain0 = AddDataReluChain(replacement, "0", 0, wild_desc);
  auto chain1 = AddDataReluChain(replacement, "1", 1, wild_desc);

  fusion::SubgraphBoundary boundary;
  AddBoundaryInput(boundary, 0, add_node, 0);
  AddBoundaryInput(boundary, 1, add_node, 1);

  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement);
  EXPECT_EQ(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);

  ExpectOutputShapeDtype(chain0.relu, {2, 3}, DT_FLOAT16);
  ExpectOutputShapeDtype(chain1.relu, {4, 5}, DT_FLOAT);
}

/**
 * 边界有 2 个输入，均来自同一个 producer 的同一个输出（data1 output[0] 同时连接 add1 的两个输入边）。
 * 验证两个 replacement Data 节点都能正确拿到相同的 shape/dtype，不会因共用同一 producer 而互相干扰。
 *
 * target graph:  data1(shape={3,4}, DT_FLOAT) -> add1 input[0]
 *                                             -> add1 input[1]  (同一 tensor，两条边)
 *
 * boundary input[0]: add1 input[0] (producer: data1)
 * boundary input[1]: add1 input[1] (producer: data1，同一节点同一输出)
 *
 * replacement: data_r0(index=0)->relu_r0, data_r1(index=1)->relu_r1
 *
 * After InferShape: relu_r0 和 relu_r1 输出均为 {3,4}/DT_FLOAT
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_MultipleInputsSameProducer) {
  // Target: data1({3,4}, FLOAT) 同时连到 add1 的 input[0] 与 input[1]
  auto target = std::make_shared<ComputeGraph>("target_same_producer");
  GeTensorDesc data_desc(GeShape({3, 4}), FORMAT_ND, DT_FLOAT);
  auto data_node = AddDataNode(target, "data1", 0, data_desc);

  auto add_op = std::make_shared<OpDesc>("add1", ADD);
  add_op->AddInputDesc(data_desc);
  add_op->AddInputDesc(data_desc);
  add_op->AddOutputDesc(data_desc);
  add_op->AddInferFunc(StubInferFunc);
  auto add_node = target->AddNode(add_op);
  GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), add_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), add_node->GetInDataAnchor(1));

  auto replacement = std::make_shared<ComputeGraph>("replacement_same_producer");
  GeTensorDesc wild_desc(GeShape({-1}), FORMAT_ND, DT_FLOAT16);
  auto chain0 = AddDataReluChain(replacement, "0", 0, wild_desc);
  auto chain1 = AddDataReluChain(replacement, "1", 1, wild_desc);

  fusion::SubgraphBoundary boundary;
  AddBoundaryInput(boundary, 0, add_node, 0);
  AddBoundaryInput(boundary, 1, add_node, 1);

  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement);
  EXPECT_EQ(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);

  // 两路均应反映同一 producer：{3,4}/DT_FLOAT
  ExpectOutputShapeDtype(chain0.relu, {3, 4}, DT_FLOAT);
  ExpectOutputShapeDtype(chain1.relu, {3, 4}, DT_FLOAT);
}

/**
 * 边界 producer 含动态维（-1），验证未知维度在传播到 replacement 后被原样保留，
 * 不会被 replacement Data 节点的初始静态 shape 覆盖，也不会被 InferShapePass 折叠为具体值。
 *
 * target graph:  data1(shape={-1,4}, DT_FLOAT) -> relu1
 *
 * boundary input[0]: relu1 input[0] (producer: data1, shape={-1,4}, DT_FLOAT)
 *
 * replacement: data_r(index=0, 初始 shape={2,3}, DT_FLOAT16) -> relu_r
 *
 * After InferShape: relu_r output shape = {-1,4}，dtype = DT_FLOAT（均来自边界 producer）
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_DynamicShapePropagated) {
  // Target: data1(shape={-1,4}, DT_FLOAT) -> relu1
  auto target_compute_graph = std::make_shared<ComputeGraph>("target_dynamic");
  GeTensorDesc data_desc(GeShape({-1, 4}), FORMAT_ND, DT_FLOAT);
  auto data_op = std::make_shared<OpDesc>("data1", DATA);
  data_op->AddInputDesc(data_desc);
  data_op->AddOutputDesc(data_desc);
  AttrUtils::SetInt(data_op, ATTR_NAME_INDEX, static_cast<int64_t>(0));
  data_op->AddInferFunc(NoOpInferFunc);
  auto data_node = target_compute_graph->AddNode(data_op);

  auto relu_op = std::make_shared<OpDesc>("relu1", "Relu");
  relu_op->AddInputDesc(data_desc);
  relu_op->AddOutputDesc(data_desc);
  relu_op->AddInferFunc(StubInferFunc);
  auto relu_node = target_compute_graph->AddNode(relu_op);
  ASSERT_EQ(GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0)), GRAPH_SUCCESS);

  // Replacement starts with a static placeholder shape that will be overwritten by the boundary
  auto replacement_compute_graph = BuildReplacementGraphWithRelu(0, GeShape({2, 3}), DT_FLOAT16);
  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement_compute_graph);

  fusion::SubgraphBoundary boundary;
  fusion::SubgraphInput si;
  ASSERT_EQ(si.AddInput({NodeAdapter::Node2GNode(relu_node), 0}), SUCCESS);
  ASSERT_EQ(boundary.AddInput(0, si), SUCCESS);

  EXPECT_EQ(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);

  auto relu_r = replacement_compute_graph->FindNode("relu_r");
  ASSERT_NE(relu_r, nullptr);
  const auto shape = relu_r->GetOpDesc()->GetOutputDesc(0).GetShape();
  EXPECT_EQ(shape.GetDimNum(), 2U);
  EXPECT_EQ(shape.GetDim(0), -1);  // dynamic dim preserved
  EXPECT_EQ(shape.GetDim(1), 4);
  EXPECT_EQ(relu_r->GetOpDesc()->GetOutputDesc(0).GetDataType(), DT_FLOAT);
}

/**
 * 边界同时含 const 和非 const 两路输入，验证二者互不干扰：
 *   - const 路：常量值通过 ATTR_NAME_VALUE 传播，值依赖算子能正确推导输出 shape；
 *   - 非 const 路：仅传播 shape/dtype，不写入 ATTR_NAME_VALUE。
 *
 * target graph:  const1(weight={6,7}, DT_INT64, shape={2}) -> consumer1 input[0]
 *                data1(shape={3,4}, DT_FLOAT)              -> consumer1 input[1]
 *
 * boundary input[0]: consumer1 input[0] (producer: const1，有常量值)
 * boundary input[1]: consumer1 input[1] (producer: data1，非 const)
 *
 * replacement: data_r0(index=0) -> vdep（读 ATTR_NAME_VALUE，输出 shape={6,7}）
 *              data_r1(index=1) -> relu_r（传播 shape={3,4}，无 ATTR_NAME_VALUE）
 *
 * After InferShape: vdep output = {6,7}，relu_r output = {3,4}，
 *                  relu_r input[0] 上无 ATTR_NAME_VALUE
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_MixedConstAndNonConstInputs) {
  // Target: const1(weight={6,7}) + data1({3,4}, FLOAT) -> consumer1
  auto target = std::make_shared<ComputeGraph>("target_mixed");
  GeTensorDesc const_desc(GeShape({2}), FORMAT_ND, DT_INT64);
  GeTensorDesc data_desc(GeShape({3, 4}), FORMAT_ND, DT_FLOAT);
  auto const_node = AddInt64ConstNode(target, "const1", {6L, 7L});
  auto data_node = AddDataNode(target, "data1", 0, data_desc);

  auto consumer_op = std::make_shared<OpDesc>("consumer1", "Consumer");
  consumer_op->AddInputDesc(const_desc);
  consumer_op->AddInputDesc(data_desc);
  consumer_op->AddOutputDesc(GeTensorDesc(GeShape({-1}), FORMAT_ND, DT_FLOAT));
  consumer_op->AddInferFunc(StubInferFunc);
  auto consumer_node = target->AddNode(consumer_op);
  GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), consumer_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), consumer_node->GetInDataAnchor(1));

  // Replacement: data_r0->vdep（const 路径）+ data_r1->relu_r（非 const 路径）
  auto replacement = std::make_shared<ComputeGraph>("replacement_mixed");
  auto dr0_node = AddDataNode(replacement, "data_r0", 0, const_desc);
  auto vdep_node = AddVDepNode(replacement, "vdep", const_desc,
                               GeTensorDesc(GeShape({-1, -1}), FORMAT_ND, DT_FLOAT));
  GraphUtils::AddEdge(dr0_node->GetOutDataAnchor(0), vdep_node->GetInDataAnchor(0));

  GeTensorDesc wild_desc(GeShape({-1}), FORMAT_ND, DT_FLOAT);
  auto chain1 = AddDataReluChain(replacement, "1", 1, wild_desc);

  fusion::SubgraphBoundary boundary;
  AddBoundaryInput(boundary, 0, consumer_node, 0);
  AddBoundaryInput(boundary, 1, consumer_node, 1);

  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement);
  EXPECT_EQ(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);

  ExpectOutputShapeDtype(vdep_node, {6, 7}, DT_FLOAT);          // const 路径：值依赖推得
  ExpectOutputShapeDtype(chain1.relu, {3, 4}, DT_FLOAT);        // 非 const 路径：shape/dtype 传播

  // 非 const 路径 input 上不应有 ATTR_NAME_VALUE
  ConstGeTensorPtr value_tensor;
  EXPECT_FALSE(AttrUtils::GetTensor(chain1.relu->GetOpDesc()->MutableInputDesc(0), ATTR_NAME_VALUE, value_tensor));
}
}  // namespace ge
