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
#include <limits>
#include "es_all_ops.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace fusion;
using namespace ge::es;

namespace {
constexpr int64_t kInputADimNum = 3;  // input A dimension count: 3D tensor [b, m, k]
constexpr int64_t kInputBDimNum = 2;  // input B dimension count: 2D tensor [k, n]
constexpr size_t kSupportedInputNum = 2;  // only x1 and x2 are supported in this sample
constexpr int64_t kDefaultOffsetX = 0;
constexpr int64_t kBiasCaptureIdx = 1;
constexpr int64_t kBmmCaptureIdx = 0;

bool IsDynamicDim(int64_t dim) {
  return dim < 0;
}

bool IsSupportedDataType(DataType data_type) {
  return data_type == DT_FLOAT || data_type == DT_FLOAT16 || data_type == DT_BF16;
}

bool GetBoolAttrOrDefault(const GNode &node, const char *attr_name, bool default_value) {
  bool attr_value = default_value;
  if (node.GetAttr(attr_name, attr_value) != SUCCESS) {
    return default_value;
  }
  return attr_value;
}

bool HasTransposeAttr(const GNode &node,
                      const char *transpose_attr_name,
                      const char *adj_attr_name) {
  return GetBoolAttrOrDefault(node, transpose_attr_name, false) ||
         GetBoolAttrOrDefault(node, adj_attr_name, false);
}

int64_t GetIntAttrOrDefault(const GNode &node, const char *attr_name, int64_t default_value) {
  int64_t attr_value = default_value;
  if (node.GetAttr(attr_name, attr_value) != SUCCESS) {
    return default_value;
  }
  return attr_value;
}
}

// |o>-----------------------------------------------------------
// |o>  Case 1 (no bias):
// |o>  Before:                    After:
// |o>
// |o>  A[b,m,k]  B[k,n]           A[b,m,k]       B[k,n]
// |o>      \      /                 |              |
// |o>   BatchMatMulV2[b,m,n]      Reshape[b*m,k]  /
// |o>        |                        |          /
// |o>      y[b,m,n]                 MatMulV2[b*m,n]
// |o>                                      |
// |o>                               Reshape[b,m,n]
// |o>                                      |
// |o>                                   y[b,m,n]
// |o>
// |o>  Case 2 (with bias):
// |o>  Before:                          After:
// |o>
// |o>  A[b,m,k]  B[k,n]  bias          A[b,m,k]    B[k,n]   bias
// |o>      \      /        |             |            |        |
// |o>   BatchMatMulV2   BiasAdd/Add    Reshape       /       /
// |o>        \          /              [b*m,k]      /      /
// |o>         \        /                  |        /      /
// |o>          BiasAdd/Add            MatMulV2[b*m,n] (has_bias)
// |o>              |                        |
// |o>           y[b,m,n]              Reshape[b,m,n]
// |o>                                       |
// |o>                                    y[b,m,n]
// |o>-----------------------------------------------------------
// 融合说明：本例识别BatchMatMulV2/BatchMatMul结构，将A[b,m,k]@B[k,n]展平为[b*m,k]@[k,n]再reshape回[b,m,n]
// 同时叠加BiasAdd/Add融合：若BatchMatMul后接BiasAdd或Add，将bias吸收进MatMulV2的第3输入
// 等价条件：offset_x=0、transpose_a=false且transpose_b=false时融合
// 控制边等价：PatternFusionPass框架自动迁移原节点控制边到替换子图，保证控制边等价
class BatchMatmulFlattenPass : public PatternFusionPass {
 protected:
  std::vector<PatternUniqPtr> Patterns() override {
    std::cout << "Define pattern for BatchMatmulFlattenPass" << std::endl;
    std::vector<PatternUniqPtr> patterns;

    auto builder_v2 = es::EsGraphBuilder("pattern_batchmatmul_v2");
    auto [input_a_v2, input_b_v2] = builder_v2.CreateInputs<2>();
    auto batch_matmul_v2 = es::BatchMatMulV2(input_a_v2, input_b_v2);
    auto graph_v2 = builder_v2.BuildAndReset({batch_matmul_v2});
    auto pattern_v2 = std::make_unique<Pattern>(std::move(*graph_v2));
    pattern_v2->CaptureTensor({*batch_matmul_v2.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern_v2));

    auto builder = es::EsGraphBuilder("pattern_batchmatmul");
    auto [input_a, input_b] = builder.CreateInputs<2>();
    auto batch_matmul = es::BatchMatMul(input_a, input_b);
    auto graph = builder.BuildAndReset({batch_matmul});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*batch_matmul.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern));

    AddBiasPatterns(patterns, "batchmatmul_v2_biasadd", true, false);
    AddBiasPatterns(patterns, "batchmatmul_v2_add", true, true);
    AddBiasPatterns(patterns, "batchmatmul_biasadd", false, false);
    AddBiasPatterns(patterns, "batchmatmul_add", false, true);

    return patterns;
  }

  void AddBiasPatterns(std::vector<PatternUniqPtr> &patterns,
                       const char *name_prefix,
                       bool use_v2, bool use_add) {
    auto builder = es::EsGraphBuilder(name_prefix);
    auto [ia, ib, ibias] = builder.CreateInputs<3>();
    es::EsTensorHolder bmm;
    if (use_v2) {
      bmm = es::BatchMatMulV2(ia, ib);
    } else {
      bmm = es::BatchMatMul(ia, ib);
    }
    es::EsTensorHolder bias_node;
    if (use_add) {
      bias_node = es::Add(bmm, ibias);
    } else {
      bias_node = es::BiasAdd(bmm, ibias);
    }
    auto g = builder.BuildAndReset({bias_node});
    auto p = std::make_unique<Pattern>(std::move(*g));
    p->CaptureTensor({*bmm.GetProducer(), 0})
     .CaptureTensor({*bias_node.GetProducer(), 0});
    patterns.emplace_back(std::move(p));

    if (use_add) {
      std::string rev_name = std::string(name_prefix) + "_rev";
      auto builder2 = es::EsGraphBuilder(rev_name.c_str());
      auto [ia2, ib2, ibias2] = builder2.CreateInputs<3>();
      es::EsTensorHolder bmm2;
      if (use_v2) {
        bmm2 = es::BatchMatMulV2(ia2, ib2);
      } else {
        bmm2 = es::BatchMatMul(ia2, ib2);
      }
      auto bias_node2 = es::Add(ibias2, bmm2);
      auto g2 = builder2.BuildAndReset({bias_node2});
      auto p2 = std::make_unique<Pattern>(std::move(*g2));
      p2->CaptureTensor({*bmm2.GetProducer(), 0})
        .CaptureTensor({*bias_node2.GetProducer(), 0});
      patterns.emplace_back(std::move(p2));
    }
  }

  bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define MeetRequirements for BatchMatmulFlattenPass" << std::endl;

    NodeIo bmm_node_io;
    if (match_result->GetCapturedTensor(kBmmCaptureIdx, bmm_node_io) != SUCCESS) {
      return false;
    }
    GNode bmm_node = bmm_node_io.node;

    if (bmm_node.GetInputsSize() != kSupportedInputNum) {
      std::cout << "Only x1 and x2 inputs are supported, skip" << std::endl;
      return false;
    }

    TensorDesc input0_desc;
    TensorDesc input1_desc;
    if (bmm_node.GetInputDesc(0, input0_desc) != SUCCESS ||
        bmm_node.GetInputDesc(1, input1_desc) != SUCCESS) {
      return false;
    }

    ge::Shape shape0 = input0_desc.GetShape();
    ge::Shape shape1 = input1_desc.GetShape();

    if (input0_desc.GetDataType() != input1_desc.GetDataType() || !IsSupportedDataType(input0_desc.GetDataType())) {
      std::cout << "Only same float dtype inputs are supported, skip" << std::endl;
      return false;
    }

    if (shape0.GetDimNum() != kInputADimNum) {
      std::cout << "A is not 3D, skip" << std::endl;
      return false;
    }

    if (shape1.GetDimNum() != kInputBDimNum) {
      std::cout << "B is not 2D, skip" << std::endl;
      return false;
    }

    bool transpose_a = HasTransposeAttr(bmm_node, "transpose_x1", "adj_x1");
    bool transpose_b = HasTransposeAttr(bmm_node, "transpose_x2", "adj_x2");
    if (transpose_a || transpose_b) {
      std::cout << "Has transpose attribute, skip" << std::endl;
      return false;
    }

    int64_t offset_x = GetIntAttrOrDefault(bmm_node, "offset_x", kDefaultOffsetX);
    if (offset_x != kDefaultOffsetX) {
      std::cout << "offset_x is not 0, skip" << std::endl;
      return false;
    }
    for (size_t i = 0UL; i < shape0.GetDimNum(); i++) {
      if (IsDynamicDim(shape0.GetDim(i))) {
         return false;
      }   
    }

    NodeIo bias_node_io;
    if (match_result->GetCapturedTensor(kBiasCaptureIdx, bias_node_io) == SUCCESS) {
      AscendString bias_type;
      bias_node_io.node.GetType(bias_type);
      std::cout << "Matched with bias node: " << bias_type.GetString() << std::endl;
      if (!CheckBiasDim(bmm_node, bias_node_io.node)) {
        return false;
      }
      std::cout << "Bias dim check passed" << std::endl;
    } else {
      auto out_nodes = bmm_node.GetOutDataNodesAndPortIndexs(0);
      for (auto &pair : out_nodes) {
        if (pair.first == nullptr) {
          continue;
        }
        AscendString out_type;
        pair.first->GetType(out_type);
        std::string out_type_str(out_type.GetString());
        if (out_type_str == "Add" || out_type_str == "BiasAdd") {
          std::cout << "Downstream has " << out_type_str << ", skip no-bias pattern" << std::endl;
          return false;
        }
      }
      std::cout << "Matched no-bias pattern" << std::endl;
    }

    return true;
  }

  bool CheckBiasDim(const GNode &bmm_node, const GNode &bias_node) {
    AscendString bias_type;
    bias_node.GetType(bias_type);
    std::string bias_type_str(bias_type.GetString());

    TensorDesc bmm_out_desc;
    if (bmm_node.GetOutputDesc(0, bmm_out_desc) != SUCCESS) {
      return false;
    }
    auto bmm_out_dims = bmm_out_desc.GetShape().GetDims();
    if (bmm_out_dims.empty()) {
      std::cout << "BMM output shape is empty, skip" << std::endl;
      return false;
    }
    int64_t n_dim = bmm_out_dims.back();

    size_t bias_input_idx = 1;
    if (bias_type_str == "Add") {
      TensorDesc add_in0_desc;
      TensorDesc add_in1_desc;
      if (bias_node.GetInputDesc(0, add_in0_desc) != SUCCESS ||
          bias_node.GetInputDesc(1, add_in1_desc) != SUCCESS) {
        return false;
      }
      auto dims0 = add_in0_desc.GetShape().GetDims();
      auto dims1 = add_in1_desc.GetShape().GetDims();
      if (dims0.size() == 1 && dims1.size() != 1) {
        bias_input_idx = 0;
      } else if (dims1.size() == 1 && dims0.size() != 1) {
        bias_input_idx = 1;
      } else if (dims0.size() == 1 && dims1.size() == 1) {
        bias_input_idx = 1;
      } else {
        std::cout << "Add: neither input is 1D bias, skip" << std::endl;
        return false;
      }
    }

    TensorDesc bias_desc;
    if (bias_node.GetInputDesc(bias_input_idx, bias_desc) != SUCCESS) {
      return false;
    }
    auto bias_dims = bias_desc.GetShape().GetDims();
    if (bias_dims.size() != 1) {
      std::cout << "Bias is not 1D, skip" << std::endl;
      return false;
    }
    int64_t bias_dim = bias_dims[0];
    if (bias_dim > 0 && n_dim > 0 && bias_dim != n_dim) {
      std::cout << "Bias dim " << bias_dim << " != BMM output last dim " << n_dim << ", skip" << std::endl;
      return false;
    }
    return true;
  }

  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define replacement for BatchMatmulFlattenPass" << std::endl;

    NodeIo bmm_node_io;
    if (match_result->GetCapturedTensor(kBmmCaptureIdx, bmm_node_io) != SUCCESS) {
      return nullptr;
    }
    GNode bmm_node = bmm_node_io.node;

    TensorDesc input0_desc;
    TensorDesc input1_desc;
    if (bmm_node.GetInputDesc(0, input0_desc) != SUCCESS ||
        bmm_node.GetInputDesc(1, input1_desc) != SUCCESS) {
      return nullptr;
    }

    ge::Shape shape0 = input0_desc.GetShape();
    ge::Shape shape1 = input1_desc.GetShape();

    int64_t batch_size = shape0.GetDim(0);
    int64_t m_size = shape0.GetDim(1);
    int64_t k_size = shape0.GetDim(2);
    int64_t n_size = shape1.GetDim(1);

    if (m_size > 0 && batch_size > std::numeric_limits<int64_t>::max() / m_size) {
        std::cout << "batch_size * m_size overflow" << std::endl;
        return nullptr;
    }

    NodeIo bias_node_io;
    bool has_bias = (match_result->GetCapturedTensor(kBiasCaptureIdx, bias_node_io) == SUCCESS);
    std::cout << "Building replacement " << (has_bias ? "with bias" : "without bias")
              << ", shape: [" << batch_size << "," << m_size << "," << k_size << "]x["
              << k_size << "," << n_size << "]" << std::endl;

    auto replace_graph_builder = es::EsGraphBuilder("replacement_flatten");
    if (has_bias) {
      auto [input_a, input_b, input_bias] = replace_graph_builder.CreateInputs<3>();
      return BuildReplacement(replace_graph_builder, input_a, input_b,
                              batch_size, m_size, k_size, n_size, bmm_node,
                              &input_bias);
    } else {
      auto [input_a, input_b] = replace_graph_builder.CreateInputs<2>();
      return BuildReplacement(replace_graph_builder, input_a, input_b,
                              batch_size, m_size, k_size, n_size, bmm_node,
                              nullptr);
    }
  }

  es::EsTensorHolder GetDimValue(es::EsGraphBuilder &builder,
                                  int dim_index,
                                  int64_t static_value,
                                  es::EsTensorHolder &shape_tensor) {
    if (IsDynamicDim(static_value)) {
      auto offset = builder.CreateConst(std::vector<int64_t>{dim_index}, std::vector<int64_t>{1});  // {1}: 1-element shape
      auto size = builder.CreateConst(std::vector<int64_t>{1}, std::vector<int64_t>{1});              // {1}: 1-element shape for slice size
      return es::Slice(shape_tensor, offset, size);
    } else {
      return builder.CreateConst(std::vector<int64_t>{static_value}, std::vector<int64_t>{1});  // {1}: 1-element shape
    }
  }

  GraphUniqPtr BuildReplacement(es::EsGraphBuilder &builder,
                                es::EsTensorHolder &input_a,
                                es::EsTensorHolder &input_b,
                                int64_t batch_size, int64_t m_size,
                                int64_t k_size, int64_t n_size,
                                const GNode &matched_node,
                                es::EsTensorHolder *input_bias) {
    bool b_static = !IsDynamicDim(batch_size);
    bool m_static = !IsDynamicDim(m_size);
    bool k_static = !IsDynamicDim(k_size);
    bool n_static = !IsDynamicDim(n_size);

    bool reshape1_static = b_static && m_static && k_static;
    bool reshape2_static = b_static && m_static && n_static;

    auto concat_axis = builder.CreateScalar(0);  // axis 0: concatenate shape dimensions along first axis
    es::EsTensorHolder reshape1_shape_tensor;
    es::EsTensorHolder reshape2_shape_tensor;
    es::EsTensorHolder b_dim;
    es::EsTensorHolder m_dim;
    es::EsTensorHolder k_dim;
    es::EsTensorHolder n_dim;

    if (reshape1_static) {
      reshape1_shape_tensor = builder.CreateConst(
          std::vector<int64_t>{batch_size * m_size, k_size},
          std::vector<int64_t>{2}  // {2}: reshape1 target shape has 2 dims: [b*m, k]
      );
      b_dim = builder.CreateConst(std::vector<int64_t>{batch_size}, std::vector<int64_t>{1});  // {1}: 1-element shape for batch dim
      m_dim = builder.CreateConst(std::vector<int64_t>{m_size}, std::vector<int64_t>{1});      // {1}: 1-element shape for m dim
    } else {
      auto shape_a = es::Shape(input_a, ge::DT_INT64);
      b_dim = GetDimValue(builder, 0, batch_size, shape_a);  // dim 0: batch dimension of A
      m_dim = GetDimValue(builder, 1, m_size, shape_a);    // dim 1: m dimension of A
      k_dim = GetDimValue(builder, 2, k_size, shape_a);    // dim 2: k dimension of A

      auto batch_m = es::Mul(b_dim, m_dim);
      reshape1_shape_tensor = es::Concat(concat_axis, {batch_m, k_dim}, 2);  // 2: concat 2 dims for 2D reshape target [b*m, k]
    }

    if (reshape2_static) {
      reshape2_shape_tensor = builder.CreateConst(
          std::vector<int64_t>{batch_size, m_size, n_size},
          std::vector<int64_t>{3}  // {3}: reshape2 target shape has 3 dims: [b, m, n]
      );
    } else {
      auto shape_b = es::Shape(input_b, ge::DT_INT64);
      n_dim = GetDimValue(builder, 1, n_size, shape_b);  // dim 1: n dimension of B
      reshape2_shape_tensor = es::Concat(concat_axis, {b_dim, m_dim, n_dim}, 3);  // 3: concat 3 dims for 3D reshape target [b, m, n]
    }

    auto reshape1 = es::Reshape(input_a, reshape1_shape_tensor);
    es::EsTensorHolder matmul;
    if (input_bias != nullptr) {
      matmul = es::MatMulV2(reshape1, input_b, *input_bias);
    } else {
      matmul = es::MatMulV2(reshape1, input_b);
    }
    auto reshape2 = es::Reshape(matmul, reshape2_shape_tensor);

    std::vector<ge::Shape> input_shapes;
    TensorDesc desc0;
    TensorDesc desc1;
    if (matched_node.GetInputDesc(0, desc0) != SUCCESS ||
        matched_node.GetInputDesc(1, desc1) != SUCCESS) {
      return nullptr;
    }
    input_shapes.emplace_back(desc0.GetShape());
    input_shapes.emplace_back(desc1.GetShape());
    if (input_bias != nullptr) {
      if (!IsDynamicDim(n_size)) {
        input_shapes.emplace_back(ge::Shape({n_size}));
      } else {
        input_shapes.emplace_back(ge::Shape({-1}));
      }
    }

    auto replace_graph = builder.BuildAndReset({reshape2});
    if (!InferShapeAndCheckSupport(input_shapes, *replace_graph)) {
      std::cout << "InferShapeAndCheckSupport failed" << std::endl;
      return nullptr;
    }

    return replace_graph;
  }

  bool InferShapeAndCheckSupport(const std::vector<ge::Shape> &input_shapes, const Graph &graph) {
    if (GeUtils::InferShape(graph, input_shapes) != SUCCESS) {
      std::cout << "InferShape failed" << std::endl;
      return false;
    }

    auto nodes = graph.GetAllNodes();
    for (GNode node : nodes) {
      AscendString node_type;
      node.GetType(node_type);
      std::string type_str(node_type.GetString());
      if (type_str == "Const" || type_str == "Data") {
        continue;
      }
      std::cout << "Created node: " << type_str << std::endl;
    }

    std::cout << "InferShapeAndCheckSupport success" << std::endl;
    return true;
  }
};

REG_FUSION_PASS(BatchMatmulFlattenPass).Stage(CustomPassStage::kAfterInferShape);
