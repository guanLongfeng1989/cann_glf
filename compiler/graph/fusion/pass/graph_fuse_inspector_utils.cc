/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>
#include "common/ge_common/debug/ge_log.h"
#include "graph/fusion/fusion_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"
#include "graph/utils/op_type_utils.h"
#include "ge/fusion/pass/graph_fuse_inspector_utils.h"

namespace ge {
namespace fusion {
namespace {
constexpr const char *kPassNameAttr = "pass_name";

bool ConvertGNodes(const std::vector<GNode> &gnodes, std::vector<NodePtr> &nodes, std::string &error_msg) {
  nodes.clear();
  if (gnodes.empty()) {
    error_msg = "nodes_before_fuse is empty";
    return false;
  }
  for (const auto &g_node : gnodes) {
    auto node = NodeAdapter::GNode2Node(g_node);
    if (node == nullptr) {
      error_msg = "failed to convert GNode to NodePtr";
      return false;
    }
    nodes.emplace_back(node);
  }
  return true;
}

bool CheckOwnerGraph(const std::vector<NodePtr> &nodes, ComputeGraphPtr &owner_graph, std::string &error_msg) {
  owner_graph = nodes.at(0)->GetOwnerComputeGraph();
  if (owner_graph == nullptr) {
    error_msg = "owner graph is null";
    return false;
  }
  for (const auto &node : nodes) {
    GE_ASSERT_NOTNULL(node);
    if (node->GetOwnerComputeGraph() != owner_graph) {
      error_msg = "nodes belong to different graphs, node: " + node->GetName();
      return false;
    }
  }
  return true;
}

std::vector<NodePtr> FilterDetectorNodes(const std::vector<NodePtr> &nodes) {
  std::vector<NodePtr> filtered_nodes;
  for (const auto &node : nodes) {
    if (!OpTypeUtils::IsDataNode(node->GetType()) && !OpTypeUtils::IsGraphOutputNode(node->GetType())) {
      filtered_nodes.emplace_back(node);
    }
  }
  return filtered_nodes;
}

bool CollectHistoryPassNames(const std::vector<NodePtr> &nodes_before_fuse,
                             std::vector<std::string> &history_pass_names,
                             std::string &error_msg) {
  history_pass_names.clear();
  std::vector<std::string> pass_names_tmp;
  for (const auto &node : nodes_before_fuse) {
    GE_ASSERT_NOTNULL(node);
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      error_msg = "op desc is null, node: " + node->GetName();
      return false;
    }
    pass_names_tmp.clear();
    if (!AttrUtils::GetListStr(op_desc, kPassNameAttr, pass_names_tmp)) {
      continue;
    }
    history_pass_names.insert(history_pass_names.end(), pass_names_tmp.begin(), pass_names_tmp.end());
  }
  return true;
}

bool RecordPassName(const std::vector<std::string> &history_pass_names,
                    const std::vector<NodePtr> &after_fuse,
                    const std::string &pass_name) {
  std::vector<std::string> pass_names = history_pass_names;
  pass_names.push_back(pass_name);
  for (const auto &node : after_fuse) {
    GE_ASSERT_NOTNULL(node);
    GE_ASSERT_NOTNULL(node->GetOpDesc());
    if (!AttrUtils::SetListStr(node->GetOpDesc(), kPassNameAttr, pass_names)) {
      GELOGW("failed to mark pass name on node %s", node->GetName().c_str());
      return false;
    }
  }
  return true;
}
}  // namespace

bool GraphFuseInspectorUtils::CanFuse(const std::vector<GNode> &nodes_before_fuse,
                                      AscendString &failed_reason,
                                      std::vector<std::string> &history_pass_names) {
  history_pass_names.clear();
  std::vector<NodePtr> nodes;
  std::string reason;
  if (!ConvertGNodes(nodes_before_fuse, nodes, reason)) {
    failed_reason = reason.c_str();
    return false;
  }

  ComputeGraphPtr owner_graph = nullptr;
  if (!CheckOwnerGraph(nodes, owner_graph, reason)) {
    failed_reason = reason.c_str();
    return false;
  }

  std::string reason_not_support;
  if (!owner_graph->IsSupportFuse(nodes, reason_not_support)) {
    failed_reason = reason_not_support.c_str();
    return false;
  }

  auto detector = FusionUtils::GetOrCreateCycleDetector(owner_graph);
  GE_ASSERT_NOTNULL(detector);
  if (detector->HasDetectedCycle({nodes})) {
    failed_reason = "it will create cycle after fuse";
    return false;
  }
  if (!CollectHistoryPassNames(nodes, history_pass_names, reason)) {
    failed_reason = reason.c_str();
    return false;
  }
  return true;
}

bool GraphFuseInspectorUtils::ReportFuse(const std::vector<GNode> &after_fuse,
                                         const AscendString &pass_name,
                                         const GraphPtr &owner_graph,
                                         const std::vector<std::string> &history_pass_names) {
  std::string error_msg;
  ComputeGraphPtr owner_compute_graph = nullptr;
  if (owner_graph != nullptr) {
    owner_compute_graph = GraphUtilsEx::GetComputeGraph(*owner_graph);
    if (owner_compute_graph == nullptr) {
      GELOGW("owner_graph is invalid");
      return false;
    }
  }

  std::vector<NodePtr> after_nodes;
  if (!after_fuse.empty() && !ConvertGNodes(after_fuse, after_nodes, error_msg)) {
    GELOGW("%s", error_msg.c_str());
    return false;
  }
  if (!after_nodes.empty()) {
    ComputeGraphPtr after_owner_graph = nullptr;
    if (!CheckOwnerGraph(after_nodes, after_owner_graph, error_msg)) {
      GELOGW("%s", error_msg.c_str());
      return false;
    }
    if ((owner_compute_graph != nullptr) && (owner_compute_graph != after_owner_graph)) {
      GELOGW("after_fuse nodes and owner_graph belong to different graphs");
      return false;
    }
    owner_compute_graph = after_owner_graph;
  }
  if (owner_compute_graph == nullptr) {
    GELOGW("failed to infer owner graph from after_fuse and owner_graph is empty");
    return false;
  }

  const auto *pass_name_cstr = pass_name.GetString();
  const std::string pass_name_str = (pass_name_cstr == nullptr) ? "" : pass_name_cstr;
  if (!RecordPassName(history_pass_names, after_nodes, pass_name_str)) {
    return false;
  }

  auto detector = FusionUtils::GetOrCreateCycleDetector(owner_compute_graph);
  GE_ASSERT_NOTNULL(detector);
  const auto filtered_after_nodes = FilterDetectorNodes(after_nodes);
  if (filtered_after_nodes.size() == 1) {
    auto new_node_name = filtered_after_nodes[0]->GetName();
    detector->ExpandAndUpdate(filtered_after_nodes, new_node_name);
  } else if (filtered_after_nodes.size() == 0) {
    detector->Update(owner_compute_graph, filtered_after_nodes);
  } else {
    return FusionUtils::ReCreateCycleDetector(owner_compute_graph);
  }

  FusionUtils::RecordFusionStatistic(owner_compute_graph->GetSessionID(),
                                     std::to_string(owner_compute_graph->GetGraphID()),
                                     pass_name_str,
                                     1,
                                     1);
  return true;
}
}  // namespace fusion
}  // namespace ge
