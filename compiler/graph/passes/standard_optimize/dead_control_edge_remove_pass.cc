/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/passes/standard_optimize/dead_control_edge_remove_pass.h"

#include <vector>
#include "framework/common/debug/ge_log.h"
#include "framework/common/framework_types_internal.h"
#include "graph/utils/node_utils.h"

namespace ge {
namespace {
bool IsDeadControlNode(const NodePtr &node, const NodePtr &net_output_node) {
  GE_CHECK_NOTNULL(node);
  GE_CHECK_NOTNULL(net_output_node);
  
  if (node == net_output_node) {
    return false;
  }
  
  if (!node->GetOutDataNodes().empty()) {
    return false;
  }
  
  const auto &out_control_nodes = node->GetOutControlNodes();
  if (out_control_nodes.size() != 1U) {
    return false;
  }
  
  return out_control_nodes.at(0) == net_output_node;
}
}  // namespace

Status DeadControlEdgeRemovePass::Run(ge::ComputeGraphPtr graph) {
  if (graph == nullptr) {
    REPORT_INNER_ERR_MSG("E19999", "Param graph is nullptr, check invalid");
    GELOGE(GE_GRAPH_ISNULL, "[Check][Param] input compute graph is NULL.");
    return GE_GRAPH_ISNULL;
  }
  
  GELOGD("DeadControlEdgeRemovePass Start, graph is [%s]", graph->GetName().c_str());
  
  NodePtr net_output_node = graph->FindFirstNodeMatchType(NETOUTPUT);
  if (net_output_node == nullptr) {
    GELOGW("graph [%s] does not contain NETOUTPUT type node. Do nothing!", graph->GetName().c_str());
    return ge::SUCCESS;
  }
  
  const auto &in_control_nodes = net_output_node->GetInControlNodes();
  std::vector<NodePtr> dead_nodes;
  
  for (const auto &ctrl_node : in_control_nodes) {
    if (IsDeadControlNode(ctrl_node, net_output_node)) {
      dead_nodes.emplace_back(ctrl_node);
      GELOGI("Found dead control node [%s] that only connects to NetOutput control edge.",
             ctrl_node->GetNamePtr());
    }
  }
  
  for (const auto &dead_node : dead_nodes) {
    (void)NodeUtils::RemoveSubgraphsOnNode(dead_node);
    graphStatus ret = graph->RemoveNode(dead_node);
    if (ret != GRAPH_SUCCESS) {
      REPORT_INNER_ERR_MSG("E19999", "Remove node %s from graph %s failed",
                           dead_node->GetName().c_str(), graph->GetName().c_str());
      GELOGE(INTERNAL_ERROR, "[Remove][Node] [%s] from graph [%s] failed.",
             dead_node->GetName().c_str(), graph->GetName().c_str());
      return INTERNAL_ERROR;
    }
    GELOGI("DeadControlEdgeRemovePass removed dead control node [%s] from graph.",
           dead_node->GetNamePtr());
  }
  
  GELOGD("DeadControlEdgeRemovePass finished, removed %zu dead control nodes.", dead_nodes.size());
  return ge::SUCCESS;
}

REG_PASS_OPTION("DeadControlEdgeRemovePass").LEVELS(OoLevel::kO3);
}  // namespace ge