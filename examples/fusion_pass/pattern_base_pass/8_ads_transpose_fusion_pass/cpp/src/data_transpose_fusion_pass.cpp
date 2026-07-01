/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "es_all_ops.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"

using namespace ge;
using namespace fusion;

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
具体做法是读取Data原始的NCHW TensorDesc，计算NHWC对应的shape
[N,C,H,W]→[N,H,W,C]，同时将format改为NHWC。
*/

class DataTransposeFusionPass : public PatternFusionPass {
 protected:
  /*
  |o>--------------------
  |o>  Data    Const
  |o>     \     /
  |o>   Transpose
  |o>--------------------
  上图为Patterns定义的pattern结构。
  使用CaptureTensor捕获Transpose的输出，用于在Replacement中通过Transpose反向找到Data节点。
  */
  std::vector<PatternUniqPtr> Patterns() override {
    std::cout << "Define pattern for DataTransposeFusionPass" << std::endl;
    std::vector<PatternUniqPtr> patterns;

    auto graph_builder = es::EsGraphBuilder("pattern");
    auto data = graph_builder.CreateInput(0);
    auto perm = es::Const(graph_builder);
    auto transpose = es::Transpose(data, perm);
    auto graph = graph_builder.BuildAndReset({transpose});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*transpose.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern));

    return patterns;
  }

  /*
  校验Const节点中perm的值是否为[0,2,3,1]（NCHW→NHWC的4D张量转换），
  同时校验Data输出为4D，非4D场景不做替换。
  perm支持DT_INT64和DT_INT32两种数据类型。
  */
  bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define MeetRequirements for DataTransposeFusionPass" << std::endl;

    GNodePtr data_node;
    TensorDesc output_desc;
    if (!Get4DDataNodeAndOutputDesc(match_result, data_node, output_desc)) {
      return false;
    }

    auto matched_nodes = match_result->GetMatchedNodes();
    for (size_t i = 0; i < matched_nodes.size(); i++) {
      AscendString type;
      matched_nodes[i].GetType(type);
      if (type == "Const") {
        Tensor const_tensor;
        if (matched_nodes[i].GetAttr("value", const_tensor) != SUCCESS) {
          std::cout << "Failed to get Const value attr" << std::endl;
          return false;
        }
        if (!IsPermNchwToNhwc(const_tensor)) {
          return false;
        }
      }
    }
    return true;
  }

  /*
  |o>--------------------
  |o>      Data
  |o>       |
  |o>--------------------
  上图为Replacement定义的replacement结构：删除Transpose，Data直接输出。
  同时将Data的格式从NCHW改为NHWC，shape从[N,C,H,W]改为[N,H,W,C]。
  */
  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define replacement for DataTransposeFusionPass" << std::endl;

    GNodePtr data_node;
    TensorDesc output_desc;
    if (!Get4DDataNodeAndOutputDesc(match_result, data_node, output_desc)) {
      return nullptr;
    }

    // Data节点的输入输出TensorDesc在ONNX解析时已完整设置（NCHW格式和shape）
    // 融合后需要将format/shape/originFormat/originShape全部改为NHWC
    // 先读取原有的TensorDesc保留其他属性，再修改格式相关的字段后写回
    TensorDesc input_desc;
    if (data_node->GetInputDesc(0, input_desc) != SUCCESS) {
      std::cout << "Failed to get Data input tensor desc" << std::endl;
      return nullptr;
    }
    auto shape = output_desc.GetShape();
    std::vector<int64_t> nhwc_dims = {shape.GetDim(0), shape.GetDim(2), shape.GetDim(3), shape.GetDim(1)};
    Shape nhwc_shape(nhwc_dims);
    UpdateTensorDescToNhwc(input_desc, nhwc_shape);
    UpdateTensorDescToNhwc(output_desc, nhwc_shape);
    if (data_node->UpdateInputDesc(0, input_desc) != SUCCESS ||
        data_node->UpdateOutputDesc(0, output_desc) != SUCCESS) {
      std::cout << "Failed to update Data tensor desc" << std::endl;
      return nullptr;
    }
    std::cout << "Data node updated to NHWC format and shape" << std::endl;

    // Replacement: 只有Data节点，没有Transpose
    auto replacement_graph_builder = es::EsGraphBuilder("replacement");
    auto r_data = replacement_graph_builder.CreateInput(0);
    auto replace_graph = replacement_graph_builder.BuildAndReset({r_data});
    if (replace_graph == nullptr) {
      std::cout << "Failed to build replacement graph" << std::endl;
      return nullptr;
    }
    return replace_graph;
  }

 private:
  bool Get4DDataNodeAndOutputDesc(const std::unique_ptr<MatchResult> &match_result, GNodePtr &data_node,
                                  TensorDesc &output_desc) const {
    NodeIo transpose_output;
    if (match_result->GetCapturedTensor(0, transpose_output) != SUCCESS) {
      std::cout << "Failed to get captured tensor" << std::endl;
      return false;
    }
    auto data_node_and_port = transpose_output.node.GetInDataNodesAndPortIndexs(0);
    data_node = data_node_and_port.first;
    if (data_node == nullptr) {
      std::cout << "Failed to get Data node from Transpose input" << std::endl;
      return false;
    }
    if (data_node->GetOutputDesc(0, output_desc) != SUCCESS) {
      std::cout << "Failed to get Data output tensor desc" << std::endl;
      return false;
    }
    auto shape = output_desc.GetShape();
    if (shape.GetDimNum() != 4) {
      std::cout << "Data shape dim=" << shape.GetDimNum() << " is not 4D, skip fusion" << std::endl;
      return false;
    }
    return true;
  }

  void UpdateTensorDescToNhwc(TensorDesc &desc, const Shape &shape) const {
    desc.SetFormat(FORMAT_NHWC);
    desc.SetOriginFormat(FORMAT_NHWC);
    desc.SetShape(shape);
    desc.SetOriginShape(shape);
  }

  /*
  校验Const张量的值是否为[0, 2, 3, 1]（NCHW→NHWC的perm）
  支持DT_INT64和DT_INT32两种数据类型
  */
  bool IsPermNchwToNhwc(const Tensor &tensor) {
    auto desc = tensor.GetTensorDesc();
    auto dtype = desc.GetDataType();
    auto shape = desc.GetShape();
    if (shape.GetDimNum() != 1 || shape.GetDim(0) != 4) {
      std::cout << "Const perm shape is not [4], skip" << std::endl;
      return false;
    }
    const uint8_t *raw = tensor.GetData();
    if (raw == nullptr) {
      std::cout << "Const perm data is null, skip" << std::endl;
      return false;
    }
    if (dtype == DT_INT64) {
      const int64_t *data = reinterpret_cast<const int64_t *>(raw);
      return (data[0] == 0 && data[1] == 2 && data[2] == 3 && data[3] == 1);
    }
    if (dtype == DT_INT32) {
      const int32_t *data = reinterpret_cast<const int32_t *>(raw);
      return (data[0] == 0 && data[1] == 2 && data[2] == 3 && data[3] == 1);
    }
    std::cout << "Const perm dtype=" << static_cast<int>(dtype) << " not supported, skip" << std::endl;
    return false;
  }
};

REG_FUSION_PASS(DataTransposeFusionPass).Stage(CustomPassStage::kBeforeInferShape);
