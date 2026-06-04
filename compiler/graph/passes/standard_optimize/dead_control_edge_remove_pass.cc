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

#include <deque>
#include <unordered_set>
#include <vector>
#include "framework/common/debug/ge_log.h"
#include "framework/common/framework_types_internal.h"
#include "graph/utils/node_utils.h"
#include "common/checker.h"

namespace ge {
namespace {
bool IsDeadControlNode(const NodePtr &node, const NodePtr &net_output_node) {
  GE_ASSERT_NOTNULL(node);
  GE_ASSERT_NOTNULL(net_output_node);
  
  if (node == net_output_node) {
    return false;
  }
  
  if (!node->GetOutDataNodes().empty()) {
    return false;
  }
  
  const auto &out_control_nodes = node->GetOutControlNodes();
  if (out_control_nodes.empty()) {
    return false;
  }
  
  for (const auto &out_ctrl_node : out_control_nodes) {
    if (out_ctrl_node != net_output_node) {
      return false;
    }
  }
  
  return true;
}

std::unordered_set<NodePtr> CollectDeadNodes(const NodePtr &net_output_node) {
  std::unordered_set<NodePtr> dead_nodes;
  const auto &in_control_nodes = net_output_node->GetInControlNodes();
  
  for (const auto &ctrl_node : in_control_nodes) {
    if (IsDeadControlNode(ctrl_node, net_output_node)) {
      dead_nodes.insert(ctrl_node);
    }
  }
  
  return dead_nodes;
}
}  // namespace

Status DeadControlEdgeRemovePass::Run(ge::ComputeGraphPtr graph) {
  GE_ASSERT_NOTNULL(graph);
  GELOGD("DeadControlEdgeRemovePass Start, graph is [%s]", graph->GetName().c_str());

  NodePtr net_output_node = graph->FindFirstNodeMatchType(NETOUTPUT);
  if (net_output_node == nullptr) {
    GELOGW("graph [%s] does not contain NETOUTPUT type node. Do nothing!", graph->GetName().c_str());
    return ge::SUCCESS;
  }

  size_t total_removed = 0U;
  
  while (true) {
    std::unordered_set<NodePtr> nodes_to_remove = CollectDeadNodes(net_output_node);
    
    if (nodes_to_remove.empty()) {
      break;
    }
    
    for (const auto &dead_node : nodes_to_remove) {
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
    
    total_removed += nodes_to_remove.size();
  }
  
  if (total_removed == 0U) {
    GELOGD("DeadControlEdgeRemovePass found no dead control nodes.");
  } else {
    GELOGI("DeadControlEdgeRemovePass finished, removed %zu dead control nodes.", total_removed);
  }
  
  return ge::SUCCESS;
}

REG_PASS_OPTION("DeadControlEdgeRemovePass").LEVELS(OoLevel::kO3);
}  // namespace ge