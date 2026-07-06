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

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include "ge/fusion/pass/pattern_fusion_pass.h"

using namespace ge;
using namespace fusion;

namespace {
constexpr int64_t kExtendConvOut0 = 0;
constexpr int64_t kExtendConvOut1 = 1;
constexpr int64_t kExtendConvIn0 = 0;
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

bool IsExtendConv2D(const GNode &node) {
  AscendString type;
  return node.GetType(type) == GRAPH_SUCCESS && type == "ExtendConv2D";
}

bool IsTranspose(const GNode &node) {
  AscendString type;
  return node.GetType(type) == GRAPH_SUCCESS && type == "Transpose";
}

bool HasSingleConsumer(const GNode &node, int64_t output_idx) {
  return node.GetOutDataNodesAndPortIndexs(output_idx).size() == 1U;
}

bool HasSingleNchwToNhwcTransposeConsumer(const GNode &conv_node, GNodePtr &transpose_node) {
  if (!HasSingleConsumer(conv_node, kExtendConvOut0)) {
    return false;
  }
  auto consumers = conv_node.GetOutDataNodesAndPortIndexs(kExtendConvOut0);
  auto &[consumer, port] = consumers[0];
  if (consumer == nullptr || port != kTransposeDataInput || !IsTranspose(*consumer)) {
    return false;
  }
  Tensor perm_tensor;
  if (consumer->GetInputConstData(kTransposePermInput, perm_tensor) != GRAPH_SUCCESS) {
    return false;
  }
  if (!IsNchwToNhwcPerm(perm_tensor)) {
    return false;
  }
  transpose_node = consumer;
  return true;
}

bool HasSingleExtendConvConsumer(const GNode &conv_node, GNodePtr &conv2_node) {
  if (!HasSingleConsumer(conv_node, kExtendConvOut1)) {
    return false;
  }
  auto consumers = conv_node.GetOutDataNodesAndPortIndexs(kExtendConvOut1);
  auto &[consumer, port] = consumers[0];
  if (consumer == nullptr || port != kExtendConvIn0 || !IsExtendConv2D(*consumer)) {
    return false;
  }
  conv2_node = consumer;
  return true;
}

bool FindMatchingConv1Nodes(const GraphPtr &graph, std::vector<GNode> &conv1_nodes) {
  for (auto &node : graph->GetDirectNode()) {
    if (!IsExtendConv2D(node)) {
      continue;
    }
    GNodePtr transpose_node;
    if (!HasSingleNchwToNhwcTransposeConsumer(node, transpose_node)) {
      continue;
    }
    GNodePtr conv2_node;
    if (!HasSingleExtendConvConsumer(node, conv2_node)) {
      continue;
    }
    TensorDesc output_desc0;
    TensorDesc output_desc1;
    if (node.GetOutputDesc(kExtendConvOut0, output_desc0) != GRAPH_SUCCESS ||
        node.GetOutputDesc(kExtendConvOut1, output_desc1) != GRAPH_SUCCESS) {
      continue;
    }
    if (output_desc0.GetShape().GetDimNum() != 4 || output_desc1.GetShape().GetDimNum() != 4) {
      continue;
    }
    if (output_desc0.GetFormat() != FORMAT_NCHW || output_desc1.GetFormat() != FORMAT_NCHW) {
      continue;
    }
    conv1_nodes.emplace_back(node);
  }
  return !conv1_nodes.empty();
}

void SetFormatAndShapeNchwToNhwc(TensorDesc &desc) {
  auto shape = desc.GetShape();
  std::vector<int64_t> nhwc_dims = {shape.GetDim(0), shape.GetDim(2), shape.GetDim(3), shape.GetDim(1)};
  desc.SetFormat(FORMAT_NHWC);
  desc.SetShape(Shape(nhwc_dims));
}

bool UpdateConvFormatsAndShapes(GNode &conv1_node, const GNodePtr &conv2_node) {
  TensorDesc conv1_out0_desc;
  TensorDesc conv1_out1_desc;
  TensorDesc conv2_in0_desc;
  if (conv1_node.GetOutputDesc(kExtendConvOut0, conv1_out0_desc) != GRAPH_SUCCESS ||
      conv1_node.GetOutputDesc(kExtendConvOut1, conv1_out1_desc) != GRAPH_SUCCESS ||
      conv2_node->GetInputDesc(kExtendConvIn0, conv2_in0_desc) != GRAPH_SUCCESS) {
    std::cout << "Failed to get tensor desc" << std::endl;
    return false;
  }
  SetFormatAndShapeNchwToNhwc(conv1_out0_desc);
  SetFormatAndShapeNchwToNhwc(conv1_out1_desc);
  SetFormatAndShapeNchwToNhwc(conv2_in0_desc);
  if (conv1_node.UpdateOutputDesc(kExtendConvOut0, conv1_out0_desc) != GRAPH_SUCCESS ||
      conv1_node.UpdateOutputDesc(kExtendConvOut1, conv1_out1_desc) != GRAPH_SUCCESS ||
      conv2_node->UpdateInputDesc(kExtendConvIn0, conv2_in0_desc) != GRAPH_SUCCESS) {
    std::cout << "Failed to update tensor desc" << std::endl;
    return false;
  }
  std::cout << "Conv1 outputs and Conv2 input0 updated to NHWC" << std::endl;
  return true;
}

bool SetDataFormatAttr(const GNodePtr &conv2_node) {
  AscendString nhwc = "NHWC";
  if (conv2_node->SetAttr("data_format", nhwc) != GRAPH_SUCCESS) {
    std::cout << "Failed to set data_format attr" << std::endl;
    return false;
  }
  std::cout << "conv2 data_format attr set to NHWC" << std::endl;
  return true;
}

bool DeleteTransposeAndRelink(const GraphPtr &graph, const GNode &conv1_node, const GNodePtr &transpose_node) {
  auto [perm_node, perm_output_index] = transpose_node->GetInDataNodesAndPortIndexs(kTransposePermInput);
  auto [data_node, data_output_index] = transpose_node->GetInDataNodesAndPortIndexs(kTransposeDataInput);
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
|o>--------------------------------------------------------------------
|o> Target topology (extracted from Conv_1752 in conv_transpose2.pbtxt):
|o>
|o>   conv1.y0(ExtendConv2D, NCHW) -> Transpose([0,2,3,1]) -> consumers
|o>   conv1.y1(ExtendConv2D, NCHW) -> ExtendConv2D(conv2).input0
|o>
|o> After:
|o>   conv1.y0(ExtendConv2D, NHWC) ----------> consumers
|o>   conv1.y1(ExtendConv2D, NHWC) ----------> ExtendConv2D(conv2, NHWC).input0
|o>
|o> 实现逻辑：
|o> 1. 遍历图节点查找ExtendConv2D，要求output[0]唯一消费者是Transpose(perm=[0,2,3,1])，
|o>    output[1]唯一消费者是另一个ExtendConv2D的input[0]。
|o> 2. 确认两个output均为4D NCHW格式。
|o> 3. 修改conv1的output[0]和output[1]的format/shape为NHWC（不动Origin格式/shape）。
|o> 4. 修改conv2的input[0]的format/shape为NHWC（不动Origin格式/shape）。
|o> 5. 设置conv2的data_format属性为"NHWC"。
|o> 6. 删除Transpose节点，将conv1的output[0]直接连到Transpose的原消费者。
|o> 7. 删除Transpose的perm Const节点。
|o> 8. 操作前备份原图，失败时回滚。
|o>--------------------------------------------------------------------
*/
class ExtendConvTransposeFusionPass : public FusionBasePass {
 public:
  Status Run(GraphPtr &graph, CustomPassContext &pass_context) override {
    std::cout << "ExtendConvTransposeFusionPass is starting" << std::endl;
    Graph origin_graph = *graph;
    std::vector<GNode> conv1_nodes;
    if (!FindMatchingConv1Nodes(graph, conv1_nodes)) {
      std::cout << "No matching ExtendConv2D+Transpose+ExtendConv2D pattern found" << std::endl;
      return SUCCESS;
    }
    for (auto &conv1_node : conv1_nodes) {
      GNodePtr transpose_node;
      if (!HasSingleNchwToNhwcTransposeConsumer(conv1_node, transpose_node)) {
        continue;
      }
      GNodePtr conv2_node;
      if (!HasSingleExtendConvConsumer(conv1_node, conv2_node)) {
        continue;
      }
      if (!UpdateConvFormatsAndShapes(conv1_node, conv2_node)) {
        std::cout << "UpdateConvFormatsAndShapes failed" << std::endl;
        *graph = origin_graph;
        return FAILED;
      }
      if (!SetDataFormatAttr(conv2_node)) {
        std::cout << "SetDataFormatAttr failed" << std::endl;
        *graph = origin_graph;
        return FAILED;
      }
      if (!DeleteTransposeAndRelink(graph, conv1_node, transpose_node)) {
        std::cout << "DeleteTransposeAndRelink failed" << std::endl;
        *graph = origin_graph;
        return FAILED;
      }
    }
    std::cout << "ExtendConvTransposeFusionPass completed" << std::endl;
    return SUCCESS;
  }
};

REG_FUSION_PASS(ExtendConvTransposeFusionPass).Stage(CustomPassStage::kAfterOriginGraphOptimize);
