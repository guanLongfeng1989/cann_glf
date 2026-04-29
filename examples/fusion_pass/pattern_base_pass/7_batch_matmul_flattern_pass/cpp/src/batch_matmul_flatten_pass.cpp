/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include "es_all_ops.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace fusion;
using namespace ge::es;

namespace {
bool IsDynamicDim(int64_t dim) {
    return dim < 0;
}
}

class BatchMatmulFlattenPass : public PatternFusionPass {
 public:
  explicit BatchMatmulFlattenPass() : PatternFusionPass() {}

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

    return patterns;
  }

  bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
    // 检查环境变量控制Pass开关
    const char* env_enable = std::getenv("BATCH_MATMUL_FUSION_ENABLE");
    if (env_enable != nullptr) {
      std::string enable_str(env_enable);
      if (enable_str == "0" || enable_str == "false" || enable_str == "disable") {
        std::cout << "BATCH_MATMUL_FUSION_ENABLE=" << enable_str 
                  << ", fusion DISABLED by environment variable" << std::endl;
        return false;
      } else if (enable_str == "1" || enable_str == "true" || enable_str == "enable") {
        std::cout << "BATCH_MATMUL_FUSION_ENABLE=" << enable_str 
                  << ", fusion ENABLED by environment variable" << std::endl;
      }
    }
    
    NodeIo bmm_node_io;
    if (match_result->GetCapturedTensor(0, bmm_node_io) != SUCCESS) {
      std::cout << "GetCapturedTensor failed" << std::endl;
      return false;
    }
    GNode bmm_node = bmm_node_io.node;

    TensorDesc input0_desc, input1_desc;
    if (bmm_node.GetInputDesc(0, input0_desc) != SUCCESS ||
        bmm_node.GetInputDesc(1, input1_desc) != SUCCESS) {
      std::cout << "GetInputDesc failed" << std::endl;
      return false;
    }

    ge::Shape shape0 = input0_desc.GetShape();
    ge::Shape shape1 = input1_desc.GetShape();

    if (shape0.GetDimNum() != 3) {
      std::cout << "A is not 3D, skip" << std::endl;
      return false;
    }

    if (shape1.GetDimNum() != 2) {
      std::cout << "B is not 2D, skip" << std::endl;
      return false;
    }

    bool transpose_a = false, transpose_b = false;
    if (bmm_node.GetAttr("adj_x1", transpose_a) != SUCCESS) {
      transpose_a = false;
    }
    if (bmm_node.GetAttr("adj_x2", transpose_b) != SUCCESS) {
      transpose_b = false;
    }

    if (transpose_a || transpose_b) {
      std::cout << "Has transpose attribute (adj_x1=" << transpose_a 
                << ", adj_x2=" << transpose_b << "), skip" << std::endl;
      return false;
    }

    int64_t batch_size = shape0.GetDim(0);
    int64_t m_size = shape0.GetDim(1);
    int64_t k_size = shape0.GetDim(2);
    int64_t n_size = shape1.GetDim(1);

    bool is_batch_dynamic = IsDynamicDim(batch_size);
    bool is_m_dynamic = IsDynamicDim(m_size);
    bool is_k_dynamic = IsDynamicDim(k_size);
    bool is_n_dynamic = IsDynamicDim(n_size);

    bool reshape1_static = !is_batch_dynamic && !is_m_dynamic && !is_k_dynamic;
    bool reshape2_static = !is_batch_dynamic && !is_m_dynamic && !is_n_dynamic;

    std::cout << "Dimension analysis:" << std::endl;
    std::cout << "  batch: " << batch_size << " (dynamic=" << is_batch_dynamic << ")" << std::endl;
    std::cout << "  m: " << m_size << " (dynamic=" << is_m_dynamic << ")" << std::endl;
    std::cout << "  k: " << k_size << " (dynamic=" << is_k_dynamic << ")" << std::endl;
    std::cout << "  n: " << n_size << " (dynamic=" << is_n_dynamic << ")" << std::endl;
    std::cout << "  reshape1_static=" << reshape1_static 
              << ", reshape2_static=" << reshape2_static << std::endl;

    if (is_k_dynamic) {
      std::cout << "Warning: k is dynamic, will verify at runtime" << std::endl;
    }

    int estimated_nodes = 0;

    if (!reshape1_static) {
      estimated_nodes += 1;  // Shape(input_a) if batch||m||k dynamic
      if (is_batch_dynamic) estimated_nodes += 1;  // Slice(batch)
      if (is_m_dynamic) estimated_nodes += 1;      // Slice(m)
      if (is_k_dynamic) estimated_nodes += 1;      // Slice(k)
      if (is_batch_dynamic || is_m_dynamic) estimated_nodes += 1;  // Mul(batch*m)
      estimated_nodes += 1;  // Concat([batch_m, k])
    }
    estimated_nodes += 1;  // Reshape(input_a -> [b*m, k])

    estimated_nodes += 1;  // MatMul([b*m, k] @ [k, n] -> [b*m, n])

    if (!reshape2_static) {
      if (reshape1_static) {
        estimated_nodes += 1;  // Shape(input_a) if needed
        if (is_batch_dynamic) estimated_nodes += 1;  // Slice(batch)
        if (is_m_dynamic) estimated_nodes += 1;      // Slice(m)
      }
      if (is_n_dynamic) {
        estimated_nodes += 1;  // Shape(input_b)
        estimated_nodes += 1;  // Slice(n)
      }
      estimated_nodes += 1;  // Concat([b, m, n])
    }
    estimated_nodes += 1;  // Reshape([b*m, n] -> [b, m, n])

    std::cout << "Estimated nodes: " << estimated_nodes << std::endl;
    std::cout << "Conditions OK, allow fusion" << std::endl;
    return true;
  }

GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define replacement for BatchMatmulFlattenPass" << std::endl;

    NodeIo bmm_node_io;
    match_result->GetCapturedTensor(0, bmm_node_io);
    GNode bmm_node = bmm_node_io.node;

    TensorDesc input0_desc, input1_desc;
    if (bmm_node.GetInputDesc(0, input0_desc) != SUCCESS ||
        bmm_node.GetInputDesc(1, input1_desc) != SUCCESS) {
      std::cout << "GetInputDesc failed in Replacement" << std::endl;
      return nullptr;
    }

    ge::Shape shape0 = input0_desc.GetShape();
    ge::Shape shape1 = input1_desc.GetShape();

    int64_t batch_size = shape0.GetDim(0);
    int64_t m_size = shape0.GetDim(1);
    int64_t k_size = shape0.GetDim(2);
    int64_t n_size = shape1.GetDim(1);

    auto replace_graph_builder = es::EsGraphBuilder("replacement_flatten");
    auto [input_a, input_b] = replace_graph_builder.CreateInputs<2>();

    return BuildReplacement(replace_graph_builder, input_a, input_b,
                            batch_size, m_size, k_size, n_size, bmm_node);
  }

/**
   * @brief 获取维度值（动态时从shape tensor切片，静态时直接创建Const）
   * @param builder ES图构建器
   * @param input 输入tensor（用于获取shape）
   * @param dim_index 维度索引（0=batch, 1=m/k, 2=k/n）
   * @param static_value 静态维度值（动态时为-1）
   * @param shape_tensor shape tensor（Shape算子的输出）
   * @return 维度值tensor（动态时为Slice输出，静态时为Const）
   */
  es::EsTensorHolder GetDimValue(es::EsGraphBuilder &builder,
                                  es::EsTensorHolder &input,
                                  int dim_index,
                                  int64_t static_value,
                                  es::EsTensorHolder &shape_tensor) {
    if (IsDynamicDim(static_value)) {
      auto offset = builder.CreateConst(std::vector<int64_t>{dim_index}, std::vector<int64_t>{1});
      auto size = builder.CreateConst(std::vector<int64_t>{1}, std::vector<int64_t>{1});
      return es::Slice(shape_tensor, offset, size);
    } else {
      return builder.CreateConst(std::vector<int64_t>{static_value}, std::vector<int64_t>{1});
    }
  }

/**
   * @brief 构建替换图：BatchMatMul展平融合
   * @details 融合原理：将[b, m, k] @ [k, n]转换为reshape([b*m, k]) @ [k, n]再reshape回[b, m, n]
   * @param builder ES图构建器
   * @param input_a 输入tensor A [batch, m, k]
   * @param input_b 输入tensor B [k, n]
   * @param batch_size batch维度（动态时为-1）
   * @param m_size m维度（动态时为-1）
   * @param k_size k维度（动态时为-1）
   * @param n_size n维度（动态时为-1）
   * @param matched_node 匹配的BatchMatMul节点
   * @return 替换图（失败时返回nullptr）
   */
  GraphUniqPtr BuildReplacement(es::EsGraphBuilder &builder,
                               es::EsTensorHolder &input_a,
                               es::EsTensorHolder &input_b,
                               int64_t batch_size, int64_t m_size,
                               int64_t k_size, int64_t n_size,
                               const GNode &matched_node) {
    std::cout << "BuildReplacement: batch=" << batch_size 
              << ", m=" << m_size 
              << ", k=" << k_size 
              << ", n=" << n_size << std::endl;

    bool b_static = !IsDynamicDim(batch_size);
    bool m_static = !IsDynamicDim(m_size);
    bool k_static = !IsDynamicDim(k_size);
    bool n_static = !IsDynamicDim(n_size);

    bool reshape1_static = b_static && m_static && k_static;
    bool reshape2_static = b_static && m_static && n_static;

    std::cout << "reshape1_static=" << reshape1_static 
              << ", reshape2_static=" << reshape2_static << std::endl;

    auto concat_axis = builder.CreateScalar(0);
    es::EsTensorHolder reshape1_shape_tensor, reshape2_shape_tensor;
    es::EsTensorHolder b_dim, m_dim, k_dim, n_dim;

    if (reshape1_static) {
      reshape1_shape_tensor = builder.CreateConst(
          std::vector<int64_t>{batch_size * m_size, k_size},
          std::vector<int64_t>{2}
      );
      std::cout << "reshape1_shape: Const([" << batch_size * m_size << ", " << k_size << "])" << std::endl;
      
      b_dim = builder.CreateConst(std::vector<int64_t>{batch_size}, std::vector<int64_t>{1});
      m_dim = builder.CreateConst(std::vector<int64_t>{m_size}, std::vector<int64_t>{1});
    } else {
      auto shape_a = es::Shape(input_a, ge::DT_INT64);
      b_dim = GetDimValue(builder, input_a, 0, batch_size, shape_a);
      m_dim = GetDimValue(builder, input_a, 1, m_size, shape_a);
      k_dim = GetDimValue(builder, input_a, 2, k_size, shape_a);
      
      auto batch_m = es::Mul(b_dim, m_dim);
      reshape1_shape_tensor = es::Concat(concat_axis, {batch_m, k_dim}, 2);
      std::cout << "reshape1_shape: Mul + Concat" << std::endl;
    }

    if (reshape2_static) {
      reshape2_shape_tensor = builder.CreateConst(
          std::vector<int64_t>{batch_size, m_size, n_size},
          std::vector<int64_t>{3}
      );
      std::cout << "reshape2_shape: Const([" << batch_size << ", " << m_size << ", " << n_size << "])" << std::endl;
    } else {
      auto shape_b = es::Shape(input_b, ge::DT_INT64);
      n_dim = GetDimValue(builder, input_b, 1, n_size, shape_b);
      reshape2_shape_tensor = es::Concat(concat_axis, {b_dim, m_dim, n_dim}, 3);
      std::cout << "reshape2_shape: Concat" << std::endl;
    }

    auto reshape1 = es::Reshape(input_a, reshape1_shape_tensor);
    auto matmul = es::MatMulV2(reshape1, input_b);
    auto reshape2 = es::Reshape(matmul, reshape2_shape_tensor);

    auto replace_graph = builder.BuildAndReset({reshape2});

    if (!InferShapeAndCheckSupport(matched_node, *replace_graph)) {
      std::cout << "InferShapeAndCheckSupport failed" << std::endl;
      return nullptr;
    }

    return replace_graph;
  }

  bool InferShapeAndCheckSupport(const GNode &matched_node, const Graph &graph) {
    std::vector<ge::Shape> input_shapes;
    auto input_size = matched_node.GetInputsSize();
    for (size_t i = 0; i < input_size; i++) {
      TensorDesc tensor_desc;
      if (matched_node.GetInputDesc(i, tensor_desc) != SUCCESS) {
        std::cout << "GetInputDesc failed for index " << i << std::endl;
        return false;
      }
      input_shapes.emplace_back(tensor_desc.GetShape());
    }

    if (GeUtils::InferShape(graph, input_shapes) != SUCCESS) {
      std::cout << "InferShape failed" << std::endl;
      return false;
    }
    std::cout << "InferShape success" << std::endl;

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