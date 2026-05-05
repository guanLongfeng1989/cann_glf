/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ge/ge_utils.h"
#include "trans_op_creator.h"
#include "graph/utils/node_adapter.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_type_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "common/checker.h"
#include "graph/shape_refiner.h"
#include "graph/passes/base_pass.h"
#include "graph/ir_definitions_recover.h"
#include "graph/passes/shape_optimize/infershape_pass.h"
#include "graph/utils/op_desc_utils.h"
namespace ge {
namespace {
const std::string kAicoreEngineName = "AIcoreEngine";
bool IsGraphInput(const NodePtr &node, int64_t &input_index) {
  if (!OpTypeUtils::IsDataNode(node->GetType())) {
    return false;
  }
  if (!AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INDEX, input_index)) {
    return false;
  }
  return true;
}

Status RefreshGraphInputShapes(ComputeGraphPtr &graph, const std::vector<Shape> &input_shape) {
  std::map<int64_t, NodePtr> index_2_input_node;
  for (const auto &node : graph->GetDirectNode()) {
    int64_t input_index = 0;
    if (IsGraphInput(node, input_index)) {
      GE_ASSERT_TRUE(input_index >= 0 && static_cast<size_t>(input_index) < input_shape.size(),
                     "Data node[%s][%s] index[%ld] is out of range of given input_shape size[%zu]", node->GetNamePtr(),
                     node->GetTypePtr(), input_index, input_shape.size());
      index_2_input_node[input_index] = node;
    }
  }
  GE_ASSERT_TRUE(index_2_input_node.size() == input_shape.size(),
                 "Input shape size %zu, not equal with input nodes count %zu", input_shape.size(),
                 index_2_input_node.size());

  for (const auto &idx_2_node : index_2_input_node) {
    const auto data_node = idx_2_node.second;
    const auto input_index = idx_2_node.first;
    auto input_desc = data_node->GetOpDesc()->MutableInputDesc(0);
    auto output_desc = data_node->GetOpDesc()->MutableOutputDesc(0);
    const auto origin_shape = input_desc->GetShape();
    const auto ge_shape = GeShape(input_shape[input_index].GetDims());
    input_desc->SetShape(ge_shape);
    input_desc->SetOriginShape(ge_shape);
    output_desc->SetShape(ge_shape);
    output_desc->SetOriginShape(ge_shape);
    GELOGI("Update Graph[%s] Data node [%s][%s] input index[%ld] shape from [%s] to [%s]", graph->GetName().c_str(),
           data_node->GetNamePtr(), data_node->GetTypePtr(), input_index, origin_shape.ToString().c_str(),
           ge_shape.ToString().c_str());
  }
  return SUCCESS;
}

Status RunInferShapePass(ComputeGraphPtr &compute_graph) {
  GEPass ge_passes(compute_graph);
  NamesToPass names_to_passes;
  InferShapePass infer_shape_pass(nullptr, nullptr);
  names_to_passes.emplace_back("InferShapePass", &infer_shape_pass);
  const Status ret = ge_passes.Run(names_to_passes, false);
  ShapeRefiner::ClearContextMap();
  return ret;
}

void CopyTensorDescMeta(const GeTensorDesc &src, GeTensorDescPtr &dst) {
  dst->SetShape(src.GetShape());
  dst->SetOriginShape(src.GetOriginShape());
  dst->SetDataType(src.GetDataType());
  dst->SetOriginDataType(src.GetOriginDataType());
  dst->SetFormat(src.GetFormat());
  dst->SetOriginFormat(src.GetOriginFormat());
}

// 将边界 const value 写入 Data 节点所有消费者的 input desc（ATTR_NAME_VALUE），
// 以便值依赖算子能在 InferShape 时通过 OpDescUtils::GetInputConstData 的 GetFromInputDesc
// 路径正确取到常量值。InferShapePass 的 UpdateTensorDesc 只传播 shape/dtype，不传播
// ATTR_NAME_VALUE，因此需要在 InferShapePass 运行前提前写入每个消费者的 input desc。
Status PropagateConstValueToPeers(const NodePtr &node, const GeTensor &weight) {
  for (const auto &out_anchor : node->GetAllOutDataAnchors()) {
    for (const auto &peer_in_anchor : out_anchor->GetPeerInDataAnchors()) {
      const auto peer_node = peer_in_anchor->GetOwnerNode();
      auto peer_input_desc = peer_node->GetOpDesc()->MutableInputDesc(
          static_cast<uint32_t>(peer_in_anchor->GetIdx()));
      if (peer_input_desc == nullptr) {
        continue;
      }
      GE_ASSERT_TRUE(AttrUtils::SetShareTensor(peer_input_desc, ATTR_NAME_VALUE, weight),
                     "Failed to set ATTR_NAME_VALUE on node[%s][%s] input[%d]",
                     peer_node->GetNamePtr(), peer_node->GetTypePtr(), peer_in_anchor->GetIdx());
      GELOGI("Set ATTR_NAME_VALUE on node[%s][%s] input[%d] for value-dependent infershape",
             peer_node->GetNamePtr(), peer_node->GetTypePtr(), peer_in_anchor->GetIdx());
    }
  }
  return SUCCESS;
}

Status RefreshReplacementInputDescs(ComputeGraphPtr &compute_graph,
                                    const std::map<int64_t, GeTensorDesc> &index_2_input_desc,
                                    const std::map<int64_t, const GeTensor *> &index_2_const_weight) {
  for (const auto &node : compute_graph->GetDirectNode()) {
    if (!OpTypeUtils::IsDataNode(node->GetType())) {
      continue;
    }
    int64_t input_index = 0;
    GE_ASSERT_TRUE(IsGraphInput(node, input_index),
                   "Data node[%s][%s] missing index attr", node->GetNamePtr(), node->GetTypePtr());
    const auto iter = index_2_input_desc.find(input_index);
    GE_ASSERT_TRUE(iter != index_2_input_desc.cend(),
                   "Data node[%s][%s] index[%ld] not found in boundary inputs",
                   node->GetNamePtr(), node->GetTypePtr(), input_index);
    const auto &tensor_desc = iter->second;
    auto input_desc = node->GetOpDesc()->MutableInputDesc(0U);
    auto output_desc = node->GetOpDesc()->MutableOutputDesc(0U);
    GE_ASSERT_NOTNULL(input_desc);
    GE_ASSERT_NOTNULL(output_desc);
    CopyTensorDescMeta(tensor_desc, input_desc);
    CopyTensorDescMeta(tensor_desc, output_desc);
    GELOGI("Update replacement Data node[%s][%s] index[%ld]: shape[%s] dtype[%d] format[%d]",
           node->GetNamePtr(), node->GetTypePtr(), input_index,
           tensor_desc.GetShape().ToString().c_str(),
           static_cast<int32_t>(tensor_desc.GetDataType()),
           static_cast<int32_t>(tensor_desc.GetFormat()));

    const auto weight_iter = index_2_const_weight.find(input_index);
    if (weight_iter == index_2_const_weight.cend() || weight_iter->second == nullptr) {
      continue;
    }
    GE_ASSERT_SUCCESS(PropagateConstValueToPeers(node, *weight_iter->second));
  }
  return SUCCESS;
}
} // namespace

Status GeUtils::InferShape(const Graph &graph, const std::vector<Shape> &input_shape) {
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  GE_ASSERT_SUCCESS(RefreshGraphInputShapes(compute_graph, input_shape));
  GE_ASSERT_GRAPH_SUCCESS(ge::RecoverIrDefinitions(compute_graph), "Failed to recover ir definitions");
  return RunInferShapePass(compute_graph);
}

Status GeUtils::InferShape(const Graph &graph, const fusion::SubgraphBoundary &subgraph_boundary) {
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  GE_ASSERT_GRAPH_SUCCESS(ge::RecoverIrDefinitions(compute_graph), "Failed to recover ir definitions");

  std::vector<fusion::SubgraphInput> all_inputs;
  GE_ASSERT_SUCCESS(subgraph_boundary.GetAllInputs(all_inputs));

  // GetAllInputs returns inputs sorted by their boundary index (std::map order),
  // so vector position i corresponds to boundary input index i, which maps to
  // the Data node in replacement graph whose ATTR_NAME_INDEX == i.
  std::map<int64_t, GeTensorDesc> index_2_input_desc;
  std::map<int64_t, const GeTensor *> index_2_const_weight;
  for (int64_t i = 0; i < static_cast<int64_t>(all_inputs.size()); ++i) {
    const auto node_inputs = all_inputs[static_cast<size_t>(i)].GetAllInputs();
    GE_ASSERT_TRUE(!node_inputs.empty(), "Boundary input[%ld] has no associated node inputs", i);
    const auto node_ptr = NodeAdapter::GNode2Node(node_inputs[0U].node);
    GE_ASSERT_NOTNULL(node_ptr);
    const auto in_anchor = node_ptr->GetInDataAnchor(static_cast<int32_t>(node_inputs[0U].index));
    GE_ASSERT_NOTNULL(in_anchor);
    const auto producer_anchor = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(producer_anchor, "Boundary input[%ld] has no tensor producer", i);
    const auto producer_node = producer_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(producer_node);
    index_2_input_desc[i] = producer_node->GetOpDesc()->GetOutputDesc(
        static_cast<uint32_t>(producer_anchor->GetIdx()));
    // 复用 OpDescUtils::GetInputConstData 能力获取边界输入的常量值（含跨子图等场景）。
    // 注意：此处在边界消费节点上查询，与 replacement 图中 Data 节点的消费者无关。
    Operator boundary_op = OpDescUtils::CreateOperatorFromNode(node_ptr);
    const auto weight = OpDescUtils::GetInputConstData(
        boundary_op, static_cast<uint32_t>(node_inputs[0U].index));
    if (weight != nullptr) {
      index_2_const_weight[i] = weight;
    }
  }

  GE_ASSERT_SUCCESS(RefreshReplacementInputDescs(compute_graph, index_2_input_desc, index_2_const_weight));
  return RunInferShapePass(compute_graph);
}

Status GeUtils::CheckNodeSupportOnAicore(const GNode &node, bool &is_supported, AscendString &unsupported_reason) {
  const auto node_ptr = NodeAdapter::GNode2Node(node);
  GE_ASSERT_NOTNULL(node_ptr);
  std::string reason;
  auto ret = TransOpCreator::CheckAccuracySupported(node_ptr->GetOpDesc(), kAicoreEngineName, is_supported, reason);
  unsupported_reason = AscendString(reason.c_str());
  return ret;
}
} // namespace ge