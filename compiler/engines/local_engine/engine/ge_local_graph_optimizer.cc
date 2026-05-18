/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ge_local_graph_optimizer.h"
#include "common/checker.h"
#include "graph/debug/ge_op_types.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/debug/ge_log.h"
#include "graph/utils/tensor_utils.h"
#include <set>

namespace {
const std::set<std::string> kReuseInputOps = {
  "Bitcast", "Flatten", "FlattenV2", "ExpandDims", "ReFormat",
  "Squeeze", "Unsqueeze", "SqueezeV2", "UnsqueezeV2",
  "SqueezeV3", "UnsqueezeV3"
};
}  // namespace

namespace ge {

GeLocalGraphOptimizer::~GeLocalGraphOptimizer() {}

ge::Status GeLocalGraphOptimizer::Initialize(const std::map<std::string, std::string>& options,
  ge::OptimizeUtility* const optimize_utility) {
  (void)options;
  (void)optimize_utility;
  return SUCCESS;
}

ge::Status GeLocalGraphOptimizer::Finalize() {
  return SUCCESS;
}

ge::Status GeLocalGraphOptimizer::OptimizeOriginalGraph(ge::ComputeGraph& graph) {
  (void)graph;
  return SUCCESS;
}

ge::Status GeLocalGraphOptimizer::OptimizeOriginalGraphJudgeInsert(ge::ComputeGraph& graph) {
  GELOGD("GeLocalGraphOptimizer OptimizeOriginalGraphJudgeInsert in.");

  for (auto &node : graph.GetAllNodes()) {
    // 为形状变换的GeLocal算子设置输出引用输入，内存读写冲突和内存排布冲突或其他pass会判断算子是否输出引用输入
    // 之前这个设置在OpsKernelBuilderManager::CalcOpRunningParam中，有些晚了，移动到和PHONYCONCAT/PHONYSPLIT同样的位置
    auto owner_graph = node->GetOwnerComputeGraphBarePtr();
    GE_ASSERT_NOTNULL(owner_graph);
    if (!owner_graph->GetGraphUnknownFlag() && kReuseInputOps.count(node->GetType()) > 0) {
      ge::OpDescPtr op_desc = node->GetOpDesc();
      if ((op_desc != nullptr) && (op_desc->GetOutputsSize() > 0)) {
        auto output_desc = op_desc->MutableOutputDesc(0);
        if (output_desc != nullptr) {
          ge::TensorUtils::SetReuseInput(*output_desc, true);
          ge::TensorUtils::SetReuseInputIndex(*output_desc, 0);
          GELOGI("GeLocal Op %s type %s set reuse input in GraphOptimizer.",
            node->GetName().c_str(), node->GetType().c_str());
        }
      }
    }

    if (node->GetType() == PHONYCONCAT) {
      ge::OpDescPtr op_desc = node->GetOpDesc();
      (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOTASK, true);
      (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, true);
      (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_OUTPUT_REUSE_INPUT, true);
      (void)ge::AttrUtils::SetInt(op_desc, ge::ATTR_NAME_REUSE_INPUT_ON_DIM_INDEX, 0);
    }

    if (node->GetType() == PHONYSPLIT) {
      ge::OpDescPtr op_desc = node->GetOpDesc();
      (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOTASK, true);
      (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOPADDING_CONTINUOUS_OUTPUT, true);
      (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_OUTPUT_REUSE_INPUT, true);
      (void)ge::AttrUtils::SetInt(op_desc, ge::ATTR_NAME_REUSE_INPUT_ON_DIM_INDEX, 0);
    }
  }

  return SUCCESS;
}

ge::Status GeLocalGraphOptimizer::OptimizeFusedGraph(ge::ComputeGraph& graph) {
  (void)graph;
  return SUCCESS;
}

ge::Status GeLocalGraphOptimizer::OptimizeWholeGraph(ge::ComputeGraph& graph) {
  (void)graph;
  return SUCCESS;
}

ge::Status GeLocalGraphOptimizer::GetAttributes(ge::GraphOptimizerAttribute& attrs) const {
  attrs.engineName = "DNN_VM_GE_LOCAL";
  return SUCCESS;
}

} // namespace ge
