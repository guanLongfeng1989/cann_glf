/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "binary_partitioner.h"
#include "framework/common/debug/ge_log.h"
#include "common/checker.h"
#include "graph/utils/op_type_utils.h"

namespace ge {
BinaryGraphBuilder BinaryPartitioner::graph_builder_;

Status BinaryPartitioner::Partition(const ComputeGraphPtr &graph, const std::vector<NodePtr> &inferred_nodes,
                                    PartitionResult &p_ret) {
  GE_ASSERT_NOTNULL(graph);
  if (inferred_nodes.empty()) {
    GELOGE(ge::FAILED, "Partition failed! param is invalid. graph name:%s", graph->GetName().c_str());
    return GRAPH_FAILED;
  }

  auto uninferred_nodes = GetRemainingNodes(graph, inferred_nodes);
  if (uninferred_nodes.empty()) {
    GELOGI("Partition completed! remaining nodes is empty. graph name:%s", graph->GetName().c_str());
    p_ret.sliced_graph = graph;
    return GRAPH_SUCCESS;
  }

  if (CheckNodesContainsCycle(inferred_nodes, uninferred_nodes)) {
    GELOGE(ge::FAILED, "Partition failed! nodes contain cycle. graph name:%s", graph->GetName().c_str());
    return GRAPH_PARAM_INVALID;
  }

  auto compute_graph = graph_builder_.BuildGraph(inferred_nodes, SLICED_GRAPH_NAME);
  GE_ASSERT_NOTNULL(compute_graph, "BuildGraph failed! graph name:%s", graph->GetName().c_str());
  p_ret.sliced_graph = compute_graph;

  compute_graph = graph_builder_.BuildGraph(uninferred_nodes, REMAINING_GRAPH_NAME);
  GE_ASSERT_NOTNULL(compute_graph, "BuildGraph failed! graph name:%s", graph->GetName().c_str());
  p_ret.remaining_graph = compute_graph;

  BinaryGraphIOLinkage io_link;
  io_link.sliced_graph = p_ret.sliced_graph;
  io_link.remaining_graph = p_ret.remaining_graph;
  io_link.inferred_nodes = inferred_nodes;
  io_link.uninferred_nodes = uninferred_nodes;

  GE_ASSERT_SUCCESS(graph_builder_.GetIOMapping(io_link));
  GE_ASSERT_SUCCESS(graph_builder_.ReplaceInputNode(io_link));
  GE_ASSERT_SUCCESS(graph_builder_.MergeSameInputNode(io_link));
  const auto ret = graph_builder_.SetInputNodeDesc(io_link);
  p_ret.out_idx_2_in_idxs = io_link.out_idx_2_in_idxs;
  return ret;
}

std::vector<NodePtr> BinaryPartitioner::GetRemainingNodes(const ComputeGraphPtr &graph,
                                                          const std::vector<NodePtr> &inferred_nodes) {
  std::vector<NodePtr> uninferred_nodes;
  for (const auto &node : graph->GetDirectNode()) {
    if (std::find(inferred_nodes.begin(), inferred_nodes.end(), node) == inferred_nodes.end()) {
      GE_ASSERT_TRUE(!ge::OpTypeUtils::IsDataNode(node->GetType()), "graph:%s data node:%s is not symbolize",
                     graph->GetName().c_str(), node->GetName().c_str());
      uninferred_nodes.push_back(node);
      GELOGD("uninferred node:%s", node->GetName().c_str());
    }
  }
  GELOGI("GetRemainingNodes completed. infer size:%zu, uninferred size:%zu ",
         inferred_nodes.size(), uninferred_nodes.size());
  return uninferred_nodes;
}

bool BinaryPartitioner::CheckNodesContainsCycle(const std::vector<NodePtr> &inferred_nodes,
                                                const std::vector<NodePtr> &uninferred_nodes) {
  const auto in_uninferred = [&uninferred_nodes](const NodePtr &n) {
    return std::find(uninferred_nodes.begin(), uninferred_nodes.end(), n) != uninferred_nodes.end();
  };
  for (const auto &node : inferred_nodes) {
    const auto &data_nodes = node->GetInDataNodes();
    const auto &ctrl_nodes = node->GetInControlNodes();
    const auto data_it = std::find_if(data_nodes.begin(), data_nodes.end(), in_uninferred);
    if (data_it != data_nodes.end()) {
      GELOGE(ge::FAILED, "CheckNodesContainsCycle node:%s is uninferred, but it is inferred node:%s input",
             (*data_it)->GetName().c_str(), node->GetName().c_str());
      return true;
    }
    const auto ctrl_it = std::find_if(ctrl_nodes.begin(), ctrl_nodes.end(), in_uninferred);
    if (ctrl_it != ctrl_nodes.end()) {
      GELOGE(ge::FAILED, "CheckNodesContainsCycle node:%s is uninferred, but it is inferred node:%s input",
             (*ctrl_it)->GetName().c_str(), node->GetName().c_str());
      return true;
    }
  }
  return false;
}
}  // namespace ge
