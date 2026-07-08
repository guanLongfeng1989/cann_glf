/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <iostream>
#include <vector>
#include "ge/fusion/pass/pattern_fusion_pass.h"

using namespace ge;
using namespace fusion;

namespace {
constexpr int64_t kTransposeDataInput = 0;
constexpr int64_t kTransposePermInput = 1;
constexpr int64_t kTransposeOutput = 0;

template <typename T>
bool IsPermNchwToNhwc(const uint8_t *data) {
  if (data == nullptr) {
    return false;
  }
  const auto *perm = reinterpret_cast<const T *>(data);
  return perm[0] == 0 && perm[1] == 2 && perm[2] == 3 && perm[3] == 1;
}

bool IsNchwToNhwcPerm(const Tensor &perm_tensor) {
  auto desc = perm_tensor.GetTensorDesc();
  auto shape = desc.GetShape();
  if (shape.GetDimNum() != 1 || shape.GetDim(0) != 4) {
    return false;
  }
  auto dtype = desc.GetDataType();
  if (dtype == DT_INT64) {
    return IsPermNchwToNhwc<int64_t>(perm_tensor.GetData());
  }
  if (dtype == DT_INT32) {
    return IsPermNchwToNhwc<int32_t>(perm_tensor.GetData());
  }
  return false;
}

bool FindNchwDataNodes(const GraphPtr &graph, std::vector<GNode> &data_nodes) {
  for (auto &node : graph->GetDirectNode()) {
    AscendString node_type;
    if (node.GetType(node_type) != GRAPH_SUCCESS || node_type != "Data") {
      continue;
    }
    TensorDesc output_desc;
    if (node.GetOutputDesc(0, output_desc) != GRAPH_SUCCESS) {
      continue;
    }
    auto shape = output_desc.GetShape();
    if (shape.GetDimNum() != 4) {
      continue;
    }
    if (output_desc.GetFormat() != FORMAT_NCHW) {
      continue;
    }
    data_nodes.emplace_back(node);
  }
  return !data_nodes.empty();
}

bool FindNchwToNhwcTransposeConsumer(const GNode &data_node, GNodePtr &transpose_node) {
  auto consumers = data_node.GetOutDataNodesAndPortIndexs(0);
  for (auto &[consumer, port] : consumers) {
    if (consumer == nullptr || port != kTransposeDataInput) {
      continue;
    }
    AscendString type;
    if (consumer->GetType(type) != GRAPH_SUCCESS || type != "Transpose") {
      continue;
    }
    Tensor perm_tensor;
    if (consumer->GetInputConstData(kTransposePermInput, perm_tensor) != GRAPH_SUCCESS) {
      continue;
    }
    if (IsNchwToNhwcPerm(perm_tensor)) {
      transpose_node = consumer;
      return true;
    }
  }
  return false;
}

bool UpdateDataFormatToNHWC(GNode &data_node) {
  TensorDesc input_desc;
  TensorDesc output_desc;
  if (data_node.GetInputDesc(0, input_desc) != GRAPH_SUCCESS ||
      data_node.GetOutputDesc(0, output_desc) != GRAPH_SUCCESS) {
    std::cout << "Failed to get Data tensor desc" << std::endl;
    return false;
  }
  auto shape = output_desc.GetShape();
  std::vector<int64_t> nhwc_dims = {shape.GetDim(0), shape.GetDim(2), shape.GetDim(3), shape.GetDim(1)};
  Shape nhwc_shape(nhwc_dims);
  input_desc.SetFormat(FORMAT_NHWC);
  input_desc.SetOriginFormat(FORMAT_NHWC);
  input_desc.SetShape(nhwc_shape);
  input_desc.SetOriginShape(nhwc_shape);
  output_desc.SetFormat(FORMAT_NHWC);
  output_desc.SetOriginFormat(FORMAT_NHWC);
  output_desc.SetShape(nhwc_shape);
  output_desc.SetOriginShape(nhwc_shape);
  if (data_node.UpdateInputDesc(0, input_desc) != GRAPH_SUCCESS ||
      data_node.UpdateOutputDesc(0, output_desc) != GRAPH_SUCCESS) {
    std::cout << "Failed to update Data tensor desc" << std::endl;
    return false;
  }
  std::cout << "Data node updated to NHWC format and shape" << std::endl;
  return true;
}

bool DeleteTransposeAndRelink(const GraphPtr &graph, const GNodePtr &transpose_node) {
  auto [data_node, data_output_index] = transpose_node->GetInDataNodesAndPortIndexs(kTransposeDataInput);
  auto [perm_node, perm_output_index] = transpose_node->GetInDataNodesAndPortIndexs(kTransposePermInput);
  if (graph->RemoveEdge(*data_node, data_output_index, *transpose_node, kTransposeDataInput) != GRAPH_SUCCESS ||
      graph->RemoveEdge(*perm_node, perm_output_index, *transpose_node, kTransposePermInput) != GRAPH_SUCCESS) {
    std::cout << "Remove input edges failed" << std::endl;
    return false;
  }
  for (auto &[out_node, out_input_index] : transpose_node->GetOutDataNodesAndPortIndexs(kTransposeOutput)) {
    if (out_node != nullptr) {
      if (graph->RemoveEdge(*transpose_node, kTransposeOutput, *out_node, out_input_index) != GRAPH_SUCCESS ||
          graph->AddDataEdge(*data_node, data_output_index, *out_node, out_input_index) != GRAPH_SUCCESS) {
        std::cout << "Relink edges failed" << std::endl;
        return false;
      }
    }
  }
  if (graph->RemoveNode(*transpose_node) != GRAPH_SUCCESS) {
    std::cout << "Remove transpose node failed" << std::endl;
    return false;
  }
  if (perm_node->GetOutDataNodesAndPortIndexs(0).empty()) {
    if (graph->RemoveNode(*perm_node) != GRAPH_SUCCESS) {
      std::cout << "Remove perm node failed" << std::endl;
      return false;
    }
  }
  return true;
}

}  // namespace

/*
|o>-----------------------------------------------
|o>  Before:                    After:
|o>
|o>  Data(NCHW)    Const        Data(NHWC)
|o>  shape=[N,C,H,W]            shape=[N,H,W,C]
|o>      \          /               |
|o>       Transpose                NextOp
|o>   (perm=[0,2,3,1])
|o>   shape=[N,H,W,C]
|o>          |
|o>       NextOp(NHWC)
|o>-----------------------------------------------
融合说明：若输入Data是NCHW格式，且后面直连算子是Transpose(perm=[0,2,3,1])，
则删除Transpose，并将Data的格式和shape改为NHWC，使Data与下游算子直连。
实现逻辑：
1. 遍历图节点查找NCHW格式的4D Data节点。
2. 判断Data节点的直接消费者是否为Transpose，且perm=[0,2,3,1]。
3. 使用UpdateOutputDesc/UpdateInputDesc修改Data的format/shape为NHWC。
4. 使用RemoveEdge/AddDataEdge删除Transpose并重连边。
5. 删除Transpose的perm Const节点。
*/
class DataTransposeFusionPass : public FusionBasePass {
 public:
  Status Run(GraphPtr &graph, CustomPassContext &pass_context) override {
    std::cout << "DataTransposeFusionPass is starting" << std::endl;
    Graph origin_graph = *graph;
    std::vector<GNode> data_nodes;
    if (!FindNchwDataNodes(graph, data_nodes)) {
      std::cout << "Graph has no Data node in NCHW format" << std::endl;
      return SUCCESS;
    }
    for (auto &data_node : data_nodes) {
      GNodePtr transpose_node;
      if (!FindNchwToNhwcTransposeConsumer(data_node, transpose_node)) {
        continue;
      }
      if (!UpdateDataFormatToNHWC(data_node)) {
        std::cout << "UpdateDataFormatToNHWC failed" << std::endl;
        *graph = origin_graph;
        return FAILED;
      }
      if (!DeleteTransposeAndRelink(graph, transpose_node)) {
        std::cout << "DeleteTransposeAndRelink failed" << std::endl;
        *graph = origin_graph;
        return FAILED;
      }
    }
    std::cout << "DataTransposeFusionPass completed" << std::endl;
    return SUCCESS;
  }
};

REG_FUSION_PASS(DataTransposeFusionPass).Stage(CustomPassStage::kAfterInferShape);
