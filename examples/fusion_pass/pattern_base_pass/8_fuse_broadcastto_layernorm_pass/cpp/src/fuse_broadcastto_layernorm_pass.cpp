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
#include "es_all_ops.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"

using namespace ge;
using namespace fusion;

// |o>-----------------------------------
// |o>  x  gamma_small  shape1  beta_small  shape2
// |o>   \    \          /        \          /
// |o>    \   BroadcastTo          BroadcastTo
// |o>     \      |                    |
// |o>      \  gamma_big           beta_big
// |o>       \     |                  /
// |o>        \    |                 /
// |o>              LayerNorm
// |o>          (y, mean, variance)
// |o>
// |o>  ==>
// |o>
// |o>  x  gamma_small  beta_small
// |o>   \      |           /
// |o>         LayerNormV3
// |o>      (y, mean, rstd)
// |o>-----------------------------------
class FuseBroadcastToLayerNormPass : public PatternFusionPass {
 protected:
  const int64_t kLayerNormCaptureIdx = 0;

  std::vector<PatternUniqPtr> Patterns() override {
    std::cout << "Define patterns for FuseBroadcastToLayerNormPass" << std::endl;
    std::vector<PatternUniqPtr> patterns;

    // Pattern 0: 只有 y 输出有消费者
    {
      auto graph_builder = es::EsGraphBuilder("pattern_y_only");
      auto [x, gamma_small, shape1, beta_small, shape2] = graph_builder.CreateInputs<5>();
      auto gamma_big = es::BroadcastTo(gamma_small, shape1);
      auto beta_big = es::BroadcastTo(beta_small, shape2);
      auto layernorm = es::LayerNorm(x, gamma_big, beta_big, 0, 0, 0.0000001f);
      auto graph = graph_builder.BuildAndReset({layernorm.y});
      auto pattern = std::make_unique<Pattern>(std::move(*graph));
      pattern->CaptureTensor({*layernorm.y.GetProducer(), 0});
      patterns.emplace_back(std::move(pattern));
    }

    // Pattern 1: y、mean、variance 都有消费者
    {
      auto graph_builder = es::EsGraphBuilder("pattern_all_outputs");
      auto [x, gamma_small, shape1, beta_small, shape2] = graph_builder.CreateInputs<5>();
      auto gamma_big = es::BroadcastTo(gamma_small, shape1);
      auto beta_big = es::BroadcastTo(beta_small, shape2);
      auto layernorm = es::LayerNorm(x, gamma_big, beta_big, 0, 0, 0.0000001f);
      auto graph = graph_builder.BuildAndReset({layernorm.y, layernorm.mean, layernorm.variance});
      auto pattern = std::make_unique<Pattern>(std::move(*graph));
      pattern->CaptureTensor({*layernorm.y.GetProducer(), 0});
      patterns.emplace_back(std::move(pattern));
    }

    return patterns;
  }

  bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "MeetRequirements for FuseBroadcastToLayerNormPass" << std::endl;
    
    // 检查 boundary 的输出数量
    auto boundary = match_result->ToSubgraphBoundary();
    if (!boundary) {
      std::cout << "Failed to get boundary" << std::endl;
      return false;
    }
    
    std::vector<SubgraphOutput> all_outputs;
    if (boundary->GetAllOutputs(all_outputs) != SUCCESS) {
      std::cout << "Failed to get boundary outputs" << std::endl;
      return false;
    }
    
    std::cout << "Boundary output num: " << all_outputs.size() << std::endl;
    
    // 支持两种场景：
    // 1. 只有 y 有消费者（1个输出）
    // 2. y、mean、variance 都有消费者（3个输出）
    if (all_outputs.size() != 1 && all_outputs.size() != 3) {
      std::cout << "Only support 1 output (y only) or 3 outputs (y, mean, variance), but got " 
                << all_outputs.size() << " outputs" << std::endl;
      return false;
    }
    
    std::cout << "MeetRequirements passed" << std::endl;
    return true;
  }

  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    std::cout << "Define replacement for FuseBroadcastToLayerNormPass" << std::endl;

    NodeIo layernorm_node;
    auto ret = match_result->GetCapturedTensor(kLayerNormCaptureIdx, layernorm_node);
    std::cout << "GetCapturedTensor ret: " << ret << std::endl;
    if (ret != 0) {
      std::cout << "Failed to get captured tensor" << std::endl;
      return nullptr;
    }
    
    float epsilon = 0.0000001f;
    layernorm_node.node.GetAttr("epsilon", epsilon);
    std::cout << "epsilon: " << epsilon << std::endl;

    // 通过检查 boundary 的输出数量来判断应该返回几个输出
    auto boundary = match_result->ToSubgraphBoundary();
    size_t num_outputs = 0;
    if (boundary) {
      std::vector<SubgraphOutput> all_outputs;
      if (boundary->GetAllOutputs(all_outputs) == SUCCESS) {
        num_outputs = all_outputs.size();
      }
    }
    std::cout << "Boundary output num: " << num_outputs << std::endl;

    auto replace_graph_builder = es::EsGraphBuilder("replacement");
    auto [r_x, r_gamma, r_shape1, r_beta, r_shape2] = replace_graph_builder.CreateInputs<5>();
    std::cout << "Creating LayerNormV3 with begin_norm_axis=-1, begin_params_axis=-1" << std::endl;
    auto layernormv3 = es::LayerNormV3(r_x, r_gamma, r_beta, -1, -1, epsilon);
    std::cout << "LayerNormV3 created successfully" << std::endl;
    
    // 根据 boundary 输出数量返回对应数量的输出
    if (num_outputs == 1) {
      std::cout << "Returning 1 output (y only)" << std::endl;
      return replace_graph_builder.BuildAndReset({layernormv3.y});
    } else {
      std::cout << "Returning 3 outputs (y, mean, rstd)" << std::endl;
      return replace_graph_builder.BuildAndReset({layernormv3.y, layernormv3.mean, layernormv3.rstd});
    }
  }
};

REG_FUSION_PASS(FuseBroadcastToLayerNormPass).Stage(CustomPassStage::kBeforeInferShape);
