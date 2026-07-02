/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include "es_all_ops.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace fusion;

namespace {
constexpr int32_t kTotalPatternInputNum = 8;
constexpr int32_t kConvOut0 = 0;
constexpr int32_t kConvOut1 = 1;
constexpr int32_t kConv2LinkedInput = 0;
constexpr int32_t kTransposeDataInput = 0;
constexpr int32_t kTransposePermInput = 1;
constexpr int32_t kTransposeOutput = 0;

struct ConvAttrs {
  std::vector<int64_t> strides = {1, 1, 1, 1};
  std::vector<int64_t> pads = {1, 1, 1, 1};
  std::vector<int64_t> dilations = {1, 1, 1, 1};
  int64_t groups = 1;
  std::string data_format = "NCHW";
  int64_t offset_x = 0;
  std::string round_mode = "rint";
  std::string pad_mode = "SPECIFIC";
  bool enable_hf32 = false;
  bool enable_relu0 = false;
  bool enable_relu1 = false;
  bool dual_output = false;
  int64_t dtype0 = -1;
  int64_t dtype1 = -1;
};

bool IsExtendConv2D(const GNode &node) {
  AscendString type;
  return node.GetType(type) == SUCCESS && type == "ExtendConv2D";
}

bool IsTranspose(const GNode &node) {
  AscendString type;
  return node.GetType(type) == SUCCESS && type == "Transpose";
}

template <typename T>
bool IsPermNchwToNhwc(const Tensor &tensor) {
  const uint8_t *raw = tensor.GetData();
  if (raw == nullptr) {
    return false;
  }
  const T *data = reinterpret_cast<const T *>(raw);
  return data[0] == 0 && data[1] == 2 && data[2] == 3 && data[3] == 1;
}

bool IsPermNchwToNhwc(const Tensor &tensor) {
  const auto desc = tensor.GetTensorDesc();
  const auto shape = desc.GetShape();
  if (shape.GetDimNum() != 1 || shape.GetDim(0) != 4) {
    return false;
  }
  if (desc.GetDataType() == DT_INT64) {
    return IsPermNchwToNhwc<int64_t>(tensor);
  }
  if (desc.GetDataType() == DT_INT32) {
    return IsPermNchwToNhwc<int32_t>(tensor);
  }
  return false;
}

bool GetOptionalAttr(const GNode &node, const char *name, std::vector<int64_t> &value) {
  std::vector<int64_t> tmp;
  if (node.GetAttr(AscendString(name), tmp) == SUCCESS) {
    value = tmp;
  }
  return true;
}

bool GetOptionalAttr(const GNode &node, const char *name, int64_t &value) {
  int64_t tmp = 0;
  if (node.GetAttr(AscendString(name), tmp) == SUCCESS) {
    value = tmp;
  }
  return true;
}

bool GetOptionalAttr(const GNode &node, const char *name, bool &value) {
  bool tmp = false;
  if (node.GetAttr(AscendString(name), tmp) == SUCCESS) {
    value = tmp;
  }
  return true;
}

bool GetOptionalAttr(const GNode &node, const char *name, std::string &value) {
  AscendString tmp;
  if (node.GetAttr(AscendString(name), tmp) == SUCCESS && tmp.GetString() != nullptr) {
    value = tmp.GetString();
  }
  return true;
}

bool ReadConvAttrs(const GNode &node, ConvAttrs &attrs) {
  (void)GetOptionalAttr(node, "strides", attrs.strides);
  (void)GetOptionalAttr(node, "pads", attrs.pads);
  (void)GetOptionalAttr(node, "dilations", attrs.dilations);
  (void)GetOptionalAttr(node, "groups", attrs.groups);
  (void)GetOptionalAttr(node, "data_format", attrs.data_format);
  (void)GetOptionalAttr(node, "offset_x", attrs.offset_x);
  (void)GetOptionalAttr(node, "round_mode", attrs.round_mode);
  (void)GetOptionalAttr(node, "pad_mode", attrs.pad_mode);
  (void)GetOptionalAttr(node, "enable_hf32", attrs.enable_hf32);
  (void)GetOptionalAttr(node, "enable_relu0", attrs.enable_relu0);
  (void)GetOptionalAttr(node, "enable_relu1", attrs.enable_relu1);
  (void)GetOptionalAttr(node, "dual_output", attrs.dual_output);
  (void)GetOptionalAttr(node, "dtype0", attrs.dtype0);
  (void)GetOptionalAttr(node, "dtype1", attrs.dtype1);
  attrs.data_format = "NHWC";
  return true;
}

bool Is4D(const TensorDesc &desc) {
  return desc.GetShape().GetDimNum() == 4;
}

bool IsSupportedOnAicore(const GNode &node) {
  bool is_supported = false;
  AscendString reason;
  if (GeUtils::CheckNodeSupportOnAicore(node, is_supported, reason) != SUCCESS) {
    std::cout << "CheckNodeSupportOnAicore failed: "
              << (reason.GetString() == nullptr ? "" : reason.GetString()) << std::endl;
    return false;
  }
  if (!is_supported) {
    std::cout << "Node is not supported on AICore: "
              << (reason.GetString() == nullptr ? "" : reason.GetString()) << std::endl;
    return false;
  }
  return true;
}
}  // namespace

/*
|o>--------------------------------------------------------------------
|o> Target topology (extracted from Conv_1752 in conv_transpose2.pbtxt):
|o>
|o>   conv1 inputs:  x(input0)  filter(input1)  bias(input2)  scale0(input4)  scale1(input7)
|o>   conv2 inputs:  conv1.y1(input0)  filter(input1)  bias(input2)  scale0(input4)
|o>
|o>   conv1.y0 -> Transpose([0,2,3,1]) -> consumers
|o>   conv1.y1 -----------------------> conv2.input0
|o>
|o> After:
|o>   new_conv1(NHWC).y0 ----------> consumers
|o>   new_conv1(NHWC).y1 ----------> new_conv2(NHWC).input0
|o>
|o> Pattern outputs:     {transpose, conv2.y0}
|o> Replacement outputs: {new_conv1.y0, new_conv2.y0}
|o>--------------------------------------------------------------------
*/
class FuseTransposeIntoExtendConv2DPass : public PatternFusionPass {
 protected:
  std::vector<PatternUniqPtr> Patterns() override {
    std::cout << "Define pattern for FuseTransposeIntoExtendConv2DPass" << std::endl;
    std::vector<PatternUniqPtr> patterns;
    auto builder = es::EsGraphBuilder("extend_conv2d_transpose_pattern");

    auto conv1_x = builder.CreateInput(0);
    auto conv1_filter = builder.CreateInput(1);
    auto conv1_bias = builder.CreateInput(2);
    auto conv1_scale0 = builder.CreateInput(3);
    auto conv1_scale1 = builder.CreateInput(4);
    auto conv2_filter = builder.CreateInput(5);
    auto conv2_bias = builder.CreateInput(6);
    auto conv2_scale0 = builder.CreateInput(7);

    auto conv1 = es::ExtendConv2D(conv1_x, conv1_filter, conv1_bias, es::EsTensorLike(nullptr), conv1_scale0,
                                  es::EsTensorLike(nullptr), es::EsTensorLike(nullptr), conv1_scale1,
                                  es::EsTensorLike(nullptr), es::EsTensorLike(nullptr), {1, 1, 1, 1});
    auto perm = es::Const(builder);
    auto transpose = es::Transpose(conv1.y0, perm);
    auto conv2 = es::ExtendConv2D(conv1.y1, conv2_filter, conv2_bias, es::EsTensorLike(nullptr), conv2_scale0,
                                  es::EsTensorLike(nullptr), es::EsTensorLike(nullptr), es::EsTensorLike(nullptr),
                                  es::EsTensorLike(nullptr), es::EsTensorLike(nullptr), {1, 1, 1, 1});

    auto graph = builder.BuildAndReset(std::vector<es::EsTensorHolder>{transpose, conv2.y0});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*conv1.y0.GetProducer(), kConvOut0});
    pattern->CaptureTensor({*conv1.y1.GetProducer(), kConvOut1});
    pattern->CaptureTensor({*transpose.GetProducer(), kTransposeOutput});
    pattern->CaptureTensor({*conv2.y0.GetProducer(), kConvOut0});
    patterns.emplace_back(std::move(pattern));
    return patterns;
  }

  bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define MeetRequirements for FuseTransposeIntoExtendConv2DPass" << std::endl;
    NodeIo conv1_y0;
    NodeIo conv1_y1;
    NodeIo transpose_output;
    NodeIo conv2_y0;
    if (!GetCapturedTensors(match_result, conv1_y0, conv1_y1, transpose_output, conv2_y0)) {
      return false;
    }
    if (!IsExtendConv2D(conv1_y0.node) || !IsExtendConv2D(conv2_y0.node) || !IsTranspose(transpose_output.node)) {
      return false;
    }
    if (!CheckTransposePerm(transpose_output.node)) {
      return false;
    }
    if (!CheckFixedTopology(conv1_y0.node, transpose_output.node, conv2_y0.node)) {
      return false;
    }
    return CheckDesc(conv1_y0.node, conv2_y0.node);
  }

  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define replacement for FuseTransposeIntoExtendConv2DPass" << std::endl;
    NodeIo conv1_y0;
    NodeIo conv1_y1;
    NodeIo transpose_output;
    NodeIo conv2_y0;
    if (!GetCapturedTensors(match_result, conv1_y0, conv1_y1, transpose_output, conv2_y0)) {
      return nullptr;
    }
    ConvAttrs conv1_attrs;
    ConvAttrs conv2_attrs;
    if (!ReadConvAttrs(conv1_y0.node, conv1_attrs) || !ReadConvAttrs(conv2_y0.node, conv2_attrs)) {
      return nullptr;
    }

    std::vector<Shape> input_shapes;
    if (!CollectInputShapes(conv1_y0.node, conv2_y0.node, input_shapes)) {
      return nullptr;
    }

    auto replace_graph = BuildReplacement(conv1_attrs, conv2_attrs);
    if (replace_graph == nullptr) {
      return nullptr;
    }
    if (!InferShapeAndCheckSupport(*replace_graph, input_shapes)) {
      return nullptr;
    }
    return replace_graph;
  }

 private:
  bool GetCapturedTensors(const std::unique_ptr<MatchResult> &match_result, NodeIo &conv1_y0, NodeIo &conv1_y1,
                          NodeIo &transpose_output, NodeIo &conv2_y0) const {
    if (match_result->GetCapturedTensor(0, conv1_y0) != SUCCESS ||
        match_result->GetCapturedTensor(1, conv1_y1) != SUCCESS ||
        match_result->GetCapturedTensor(2, transpose_output) != SUCCESS ||
        match_result->GetCapturedTensor(3, conv2_y0) != SUCCESS) {
      std::cout << "Failed to get captured tensors" << std::endl;
      return false;
    }
    return conv1_y0.index == kConvOut0 && conv1_y1.index == kConvOut1 &&
           transpose_output.index == kTransposeOutput && conv2_y0.index == kConvOut0;
  }

  bool CheckTransposePerm(const GNode &transpose_node) const {
    Tensor perm_tensor;
    if (transpose_node.GetInputConstData(kTransposePermInput, perm_tensor) != SUCCESS) {
      std::cout << "Transpose perm is not const" << std::endl;
      return false;
    }
    if (!IsPermNchwToNhwc(perm_tensor)) {
      std::cout << "Transpose perm is not [0,2,3,1]" << std::endl;
      return false;
    }
    return true;
  }

  bool CheckFixedTopology(const GNode &conv1_node, const GNode &transpose_node, const GNode &conv2_node) const {
    const auto conv1_y0_consumers = conv1_node.GetOutDataNodesAndPortIndexs(kConvOut0);
    if (conv1_y0_consumers.size() != 1U || conv1_y0_consumers[0].first == nullptr ||
        !IsTranspose(*conv1_y0_consumers[0].first) || conv1_y0_consumers[0].second != kTransposeDataInput) {
      std::cout << "conv1.y0 is not only consumed by Transpose input0" << std::endl;
      return false;
    }
    const auto conv1_y1_consumers = conv1_node.GetOutDataNodesAndPortIndexs(kConvOut1);
    if (conv1_y1_consumers.size() != 1U || conv1_y1_consumers[0].first == nullptr ||
        !IsExtendConv2D(*conv1_y1_consumers[0].first) || conv1_y1_consumers[0].second != kConv2LinkedInput) {
      std::cout << "conv1.y1 is not only consumed by conv2.input0" << std::endl;
      return false;
    }
    AscendString transpose_name;
    AscendString matched_transpose_name;
    (void)conv1_y0_consumers[0].first->GetName(transpose_name);
    (void)transpose_node.GetName(matched_transpose_name);
    AscendString conv2_name;
    AscendString matched_conv2_name;
    (void)conv1_y1_consumers[0].first->GetName(conv2_name);
    (void)conv2_node.GetName(matched_conv2_name);
    return transpose_name == matched_transpose_name && conv2_name == matched_conv2_name;
  }

  bool CheckDesc(const GNode &conv1_node, const GNode &conv2_node) const {
    TensorDesc conv1_out0;
    TensorDesc conv1_out1;
    TensorDesc conv2_input0;
    if (conv1_node.GetOutputDesc(kConvOut0, conv1_out0) != SUCCESS ||
        conv1_node.GetOutputDesc(kConvOut1, conv1_out1) != SUCCESS ||
        conv2_node.GetInputDesc(kConv2LinkedInput, conv2_input0) != SUCCESS) {
      std::cout << "Failed to get ExtendConv2D desc" << std::endl;
      return false;
    }
    if (!Is4D(conv1_out0) || !Is4D(conv1_out1) || !Is4D(conv2_input0)) {
      std::cout << "Only 4D tensor is supported" << std::endl;
      return false;
    }
    if (conv1_out0.GetFormat() != conv1_out1.GetFormat()) {
      std::cout << "conv1 two outputs have inconsistent format" << std::endl;
      return false;
    }
    return true;
  }

  bool CollectInputShapes(const GNode &conv1_node, const GNode &conv2_node, std::vector<Shape> &input_shapes) const {
    input_shapes.clear();
    TensorDesc desc;
    static const int32_t kConv1ConnectedInputs[] = {0, 1, 2, 4, 7};
    static const int32_t kConv2ConnectedExternalInputs[] = {1, 2, 4};
    for (const auto idx : kConv1ConnectedInputs) {
      if (conv1_node.GetInputDesc(idx, desc) != SUCCESS) {
        return false;
      }
      input_shapes.emplace_back(desc.GetShape());
    }
    for (const auto idx : kConv2ConnectedExternalInputs) {
      if (conv2_node.GetInputDesc(idx, desc) != SUCCESS) {
        return false;
      }
      input_shapes.emplace_back(desc.GetShape());
    }
    return input_shapes.size() == static_cast<size_t>(kTotalPatternInputNum);
  }

  GraphUniqPtr BuildReplacement(const ConvAttrs &conv1_attrs, const ConvAttrs &conv2_attrs) const {
    auto builder = es::EsGraphBuilder("extend_conv2d_transpose_replacement");
    auto conv1_x = builder.CreateInput(0);
    auto conv1_filter = builder.CreateInput(1);
    auto conv1_bias = builder.CreateInput(2);
    auto conv1_scale0 = builder.CreateInput(3);
    auto conv1_scale1 = builder.CreateInput(4);
    auto conv2_filter = builder.CreateInput(5);
    auto conv2_bias = builder.CreateInput(6);
    auto conv2_scale0 = builder.CreateInput(7);

    auto conv1 = es::ExtendConv2D(
        conv1_x, conv1_filter, conv1_bias, es::EsTensorLike(nullptr), conv1_scale0, es::EsTensorLike(nullptr),
        es::EsTensorLike(nullptr), conv1_scale1, es::EsTensorLike(nullptr), es::EsTensorLike(nullptr),
        conv1_attrs.strides, conv1_attrs.pads, conv1_attrs.dilations, conv1_attrs.groups,
        conv1_attrs.data_format.c_str(), conv1_attrs.offset_x, conv1_attrs.round_mode.c_str(),
        conv1_attrs.pad_mode.c_str(), conv1_attrs.enable_hf32, conv1_attrs.enable_relu0, conv1_attrs.enable_relu1,
        conv1_attrs.dual_output, conv1_attrs.dtype0, conv1_attrs.dtype1);
    auto conv2 = es::ExtendConv2D(
        conv1.y1, conv2_filter, conv2_bias, es::EsTensorLike(nullptr), conv2_scale0, es::EsTensorLike(nullptr),
        es::EsTensorLike(nullptr), es::EsTensorLike(nullptr), es::EsTensorLike(nullptr), es::EsTensorLike(nullptr),
        conv2_attrs.strides, conv2_attrs.pads, conv2_attrs.dilations, conv2_attrs.groups,
        conv2_attrs.data_format.c_str(), conv2_attrs.offset_x, conv2_attrs.round_mode.c_str(),
        conv2_attrs.pad_mode.c_str(), conv2_attrs.enable_hf32, conv2_attrs.enable_relu0, conv2_attrs.enable_relu1,
        conv2_attrs.dual_output, conv2_attrs.dtype0, conv2_attrs.dtype1);
    return builder.BuildAndReset(std::vector<es::EsTensorHolder>{conv1.y0, conv2.y0});
  }

  bool InferShapeAndCheckSupport(const Graph &graph, const std::vector<Shape> &input_shapes) const {
    if (GeUtils::InferShape(graph, input_shapes) != SUCCESS) {
      std::cout << "GeUtils::InferShape failed" << std::endl;
      return false;
    }
    for (const auto &node : graph.GetAllNodes()) {
      if (IsExtendConv2D(node) && !IsSupportedOnAicore(node)) {
        return false;
      }
    }
    return true;
  }
};

REG_FUSION_PASS(FuseTransposeIntoExtendConv2DPass).Stage(CustomPassStage::kAfterOriginGraphOptimize);
