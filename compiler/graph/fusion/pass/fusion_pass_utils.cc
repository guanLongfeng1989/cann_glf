/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ge/fusion/pass/fusion_pass_utils.h"
#include <string>
#include <vector>
#include "common/ge_common/debug/ge_log.h"
#include "graph/fusion/fusion_utils.h"
#include "graph/utils/node_adapter.h"
#include "graph/utils/op_type_utils.h"
#include "register/graph_optimizer/fusion_common/graph_pass_util.h"

namespace ge {
namespace fusion {
namespace {
bool ConvertGNodes(const std::vector<GNode> &g_nodes, std::vector<NodePtr> &nodes, std::string &error_msg) {
  nodes.clear();
  if (g_nodes.empty()) {
    error_msg = "nodes_before_fuse is empty";
    return false;
  }
  for (const auto &g_node : g_nodes) {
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
    if (node == nullptr) {
      error_msg = "node is null";
      return false;
    }
    if (node->GetOwnerComputeGraph() != owner_graph) {
      error_msg = "nodes belong to different graphs";
      return false;
    }
  }
  return true;
}

std::vector<NodePtr> FilterDetectorNodes(const std::vector<NodePtr> &nodes) {
  std::vector<NodePtr> filtered_nodes;
  for (const auto &node : nodes) {
    if (node == nullptr) {
      continue;
    }
    if (OpTypeUtils::IsDataNode(node->GetType()) || OpTypeUtils::IsGraphOutputNode(node->GetType())) {
      continue;
    }
    filtered_nodes.emplace_back(node);
  }
  return filtered_nodes;
}

bool RecordPassName(const std::vector<NodePtr> &nodes_before_fuse,
                    const std::vector<NodePtr> &after_fuse,
                    const std::string &pass_name) {
  for (const auto &node : after_fuse) {
    if (node == nullptr || node->GetOpDesc() == nullptr) {
      GELOGW("failed to mark pass name because node/op_desc is null");
      return false;
    }
    const auto ret =
        fe::GraphPassUtil::StoreAndUpdataOriginFusionPassName(node->GetOpDesc(), nodes_before_fuse, pass_name);
    if (ret != ge::SUCCESS) {
      GELOGW("failed to mark pass name on node %s", node->GetName().c_str());
      return false;
    }
  }
  return true;
}
}  // namespace

bool FusionPassUtils::CanFuse(const std::vector<GNode> &nodes_before_fuse, AscendString &failed_reason) {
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
  if (detector == nullptr) {
    failed_reason = "failed to get cycle detector";
    return false;
  }
  if (detector->HasDetectedCycle({nodes})) {
    failed_reason = "it will create cycle after fuse";
    return false;
  }
  return true;
}

bool FusionPassUtils::ReportFuse(const std::vector<GNode> &nodes_before_fuse, const AscendString &pass_name) {
  std::vector<NodePtr> before_nodes;
  std::string error_msg;
  if (!ConvertGNodes(nodes_before_fuse, before_nodes, error_msg)) {
    GELOGW("%s", error_msg.c_str());
    return false;
  }

  ComputeGraphPtr owner_graph = nullptr;
  if (!CheckOwnerGraph(before_nodes, owner_graph, error_msg)) {
    GELOGW("%s", error_msg.c_str());
    return false;
  }

  auto detector = FusionUtils::GetOrCreateCycleDetector(owner_graph);
  if (detector == nullptr) {
    GELOGW("failed to get cycle detector");
    return false;
  }
  const auto filtered_before_nodes = FilterDetectorNodes(before_nodes);
  detector->Update(owner_graph, filtered_before_nodes);

  const auto *pass_name_cstr = pass_name.GetString();
  const std::string pass_name_str = (pass_name_cstr == nullptr) ? "" : pass_name_cstr;
  FusionUtils::RecordFusionStatistic(owner_graph->GetSessionID(),
                                     std::to_string(owner_graph->GetGraphID()),
                                     pass_name_str,
                                     1,
                                     1);
  return true;
}

bool FusionPassUtils::ReportFuse(const std::vector<GNode> &nodes_before_fuse,
                                 const std::vector<GNode> &after_fuse,
                                 const AscendString &pass_name) {
  std::vector<NodePtr> before_nodes;
  std::string error_msg;
  if (!ConvertGNodes(nodes_before_fuse, before_nodes, error_msg)) {
    GELOGW("%s", error_msg.c_str());
    return false;
  }

  ComputeGraphPtr owner_graph = nullptr;
  if (!CheckOwnerGraph(before_nodes, owner_graph, error_msg)) {
    GELOGW("%s", error_msg.c_str());
    return false;
  }

  std::vector<NodePtr> after_nodes;
  if (!ConvertGNodes(after_fuse, after_nodes, error_msg)) {
    GELOGW("%s", error_msg.c_str());
    return false;
  }
  ComputeGraphPtr after_owner_graph = nullptr;
  if (!CheckOwnerGraph(after_nodes, after_owner_graph, error_msg)) {
    GELOGW("%s", error_msg.c_str());
    return false;
  }
  if (after_owner_graph != owner_graph) {
    GELOGW("after_fuse nodes and nodes_before_fuse nodes belong to different graphs");
    return false;
  }

  const auto *pass_name_cstr = pass_name.GetString();
  const std::string pass_name_str = (pass_name_cstr == nullptr) ? "" : pass_name_cstr;
  if (!RecordPassName(before_nodes, after_nodes, pass_name_str)) {
    return false;
  }

  auto detector = FusionUtils::GetOrCreateCycleDetector(owner_graph);
  if (detector == nullptr) {
    GELOGW("failed to get cycle detector");
    return false;
  }
  const auto filtered_before_nodes = FilterDetectorNodes(before_nodes);
  const auto filtered_after_nodes = FilterDetectorNodes(after_nodes);
  for (const auto &node : filtered_after_nodes) {
    detector->ExpandAndUpdate(filtered_before_nodes, node->GetName());
  }

  FusionUtils::RecordFusionStatistic(owner_graph->GetSessionID(),
                                     std::to_string(owner_graph->GetGraphID()),
                                     pass_name_str,
                                     1,
                                     1);
  return true;
}
}  // namespace fusion
}  // namespace ge
