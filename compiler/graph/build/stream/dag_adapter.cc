/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/stream/dag_adapter.h"
#include "framework/common/debug/ge_log.h"
#include "common/checker.h"
#include "graph/utils/node_adapter.h"
#include "graph/debug/ge_attr_define.h"
#include "common/ge_common/ge_types.h"
#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <vector>

namespace ge {
namespace {

bool IsAivNode(const NodePtr &node) {
  std::string core_type;
  const auto op_desc = node->GetOpDesc();
  bool is_aiv = false;
  if (AttrUtils::GetStr(op_desc, ATTR_NAME_CUBE_VECTOR_CORE_TYPE, core_type)) {
    if ((core_type == kTaskTypeAiv) || (core_type == kTaskTypeMixAiv)) {
      is_aiv = true;
    } else {
      if ((core_type == "MIX")) {
        (void)AttrUtils::GetBool(op_desc, "_mix_is_aiv", is_aiv);
      }
    }
  }
  return is_aiv;
}

bool IsAicNode(const NodePtr &node) {
  std::string core_type;
  const auto op_desc = node->GetOpDesc();
  if (AttrUtils::GetStr(op_desc, ATTR_NAME_CUBE_VECTOR_CORE_TYPE, core_type)) {
    return !IsAivNode(node);
  }
  return false;
}

std::vector<std::string> ParseFilterKeywords() {
  const char *env = std::getenv("MINIDAG_STREAM_FILTER_KEYWORDS");
  if (env == nullptr || env[0] == '\0') {
    return {};
  }

  std::vector<std::string> keywords;
  std::stringstream ss(env);
  std::string token;
  while (std::getline(ss, token, ',')) {
    size_t start = token.find_first_not_of(" \t\r\n");
    size_t end = token.find_last_not_of(" \t\r\n");
    if (start != std::string::npos) {
      std::string trimmed = token.substr(start, end - start + 1);
      std::transform(trimmed.begin(), trimmed.end(), trimmed.begin(), ::tolower);
      if (!trimmed.empty()) {
        keywords.push_back(std::move(trimmed));
      }
    }
  }

  if (!keywords.empty()) {
    GELOGI("MINIDAG_STREAM_FILTER_KEYWORDS parsed, keywords count=%zu", keywords.size());
  }
  return keywords;
}

bool MatchesFilterKeywords(const std::string &node_name,
                          const std::vector<std::string> &keywords) {
  if (keywords.empty()) {
    return false;
  }
  std::string name_lower = node_name;
  std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
  for (const auto &kw : keywords) {
    if (name_lower.find(kw) != std::string::npos) {
      return true;
    }
  }
  return false;
}
}  // namespace

graphStatus DAGAdapter::ToGEStatus(minidag::graphStatus status) {
  switch (status) {
    case minidag::graphStatus::SUCCESS:
      return GRAPH_SUCCESS;
    case minidag::graphStatus::FAILED:
      return GRAPH_FAILED;
    case minidag::graphStatus::INVALID_NODE:
    case minidag::graphStatus::INVALID_EDGE:
      return GRAPH_FAILED;
    case minidag::graphStatus::NODE_NOT_FOUND:
      return GE_GRAPH_GRAPH_NODE_NULL;
    default:
      return GRAPH_FAILED;
  }
}

graphStatus DAGAdapter::FromGEGraph(const ConstGraphPtr &ge_graph,
                                    std::shared_ptr<minidag::DAGGraph> &dag) {
  if (ge_graph == nullptr) {
    GELOGE(GRAPH_FAILED, "FromGEGraph failed: ge_graph is null");
    return GRAPH_FAILED;
  }

  AscendString name;
  GE_ASSERT_SUCCESS(ge_graph->GetName(name), "FromGEGraph failed: GetName returned error");
  GELOGI("FromGEGraph start: graph name=%s", name.GetString());
  dag = std::make_shared<minidag::DAGGraph>(name.GetString());
  GE_ASSERT_NOTNULL(dag, "FromGEGraph failed: create DAGGraph failed");

  auto nodes_ret = ConvertNodes(ge_graph, *dag);
  if (nodes_ret != GRAPH_SUCCESS) {
    GELOGE(GRAPH_FAILED, "FromGEGraph failed: ConvertNodes returned %d",
           static_cast<int>(nodes_ret));
    return nodes_ret;
  }

  auto edges_ret = ConvertEdges(ge_graph, *dag);
  if (edges_ret != GRAPH_SUCCESS) {
    GELOGE(GRAPH_FAILED, "FromGEGraph failed: ConvertEdges returned %d",
           static_cast<int>(edges_ret));
    return edges_ret;
  }

  GELOGI("FromGEGraph done: nodes=%zu, edges=%zu",
          dag->GetNodeCount(), dag->GetEdgeCount());
  return GRAPH_SUCCESS;
}

graphStatus DAGAdapter::ConvertNodes(const ConstGraphPtr &ge_graph, minidag::DAGGraph &dag) {
  auto gnodes = ge_graph->GetDirectNode();
  int64_t topo_id = 0;

  for (const auto& gnode : gnodes) {
    AscendString name, type;
    GE_ASSERT_SUCCESS(gnode.GetName(name), "ConvertNodes failed: GetName failed for gnode");
    GE_ASSERT_SUCCESS(gnode.GetType(type), "ConvertNodes failed: GetType failed for gnode %s", name.GetString());

    auto dag_node = dag.AddNode(name.GetString(), type.GetString());
    if (dag_node == nullptr) {
      GELOGE(GRAPH_FAILED, "ConvertNodes failed: duplicate node name %s, type %s",
              name.GetString(), type.GetString());
      return GRAPH_FAILED;
    }

    auto node = NodeAdapter::GNode2Node(gnode);
    GE_ASSERT_NOTNULL(node);
    auto op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    int32_t block_dim = -1;
    minidag::NodeCost cost;
    (void)AttrUtils::GetInt(op_desc, TVM_ATTR_NAME_BLOCKDIM, block_dim);
    if (block_dim != -1) {
      if (IsAicNode(node)) {
        cost.cube_block_num = block_dim;
      }
      if (IsAivNode(node)) {
        cost.vec_block_num = block_dim;
      }
    }
    if (IsAicNode(node)) {
      dag_node->SetSerialFlag("aic_node");
    }
    dag_node->SetCost(cost);
    dag_node->SetTopoId(topo_id++);
  }

  GELOGI("ConvertNodes done: total=%zu", gnodes.size());
  return GRAPH_SUCCESS;
}

graphStatus DAGAdapter::ConvertEdges(const ConstGraphPtr &ge_graph, minidag::DAGGraph &dag) {
  int64_t data_edge_count = 0;
  int64_t control_edge_count = 0;

  for (const auto &gnode : ge_graph->GetDirectNode()) {
    AscendString src_name;
    GE_ASSERT_SUCCESS(gnode.GetName(src_name), "ConvertEdges failed: GetName failed for src gnode");
    auto src_node = dag.FindNode(src_name.GetString());
    if (src_node == nullptr) {
      GELOGE(GRAPH_FAILED, "ConvertEdges failed: src_node not found in dag: %s", src_name.GetString());
      return GRAPH_FAILED;
    }

    auto data_ret = ConvertDataEdgesForNode(gnode, src_node, dag, data_edge_count);
    if (data_ret != GRAPH_SUCCESS) {
      return data_ret;
    }

    auto control_ret = ConvertControlEdgesForNode(gnode, src_node, dag, control_edge_count);
    if (control_ret != GRAPH_SUCCESS) {
      return control_ret;
    }
  }

  GELOGI("ConvertEdges done: data_edges=%ld, control_edges=%ld",
          data_edge_count, control_edge_count);
  return GRAPH_SUCCESS;
}

graphStatus DAGAdapter::ConvertDataEdgesForNode(
    const GNode &gnode,
    const std::shared_ptr<minidag::DAGNode> &src_node,
    minidag::DAGGraph &dag,
    int64_t &edge_count) {
  for (size_t i = 0; i < gnode.GetOutputsSize(); ++i) {
    auto dst_pairs = gnode.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
    for (const auto& [dst_gnode, dst_port] : dst_pairs) {
      if (dst_gnode == nullptr) {
        continue;
      }
      AscendString dst_name;
      if (dst_gnode->GetName(dst_name) != GRAPH_SUCCESS) {
        GELOGE(GRAPH_FAILED, "ConvertDataEdgesForNode failed: GetName failed for dst gnode");
        return GRAPH_FAILED;
      }
      auto dst_node = dag.FindNode(dst_name.GetString());
      if (dst_node == nullptr) {
        GELOGE(GRAPH_FAILED, "ConvertDataEdgesForNode failed: dst_node not found: %s", dst_name.GetString());
        return GRAPH_FAILED;
      }

      minidag::graphStatus ret = dag.AddEdge(src_node, static_cast<int32_t>(i), dst_node, dst_port);
      if (ret != minidag::graphStatus::SUCCESS) {
        GELOGE(GRAPH_FAILED, "ConvertDataEdgesForNode failed: AddEdge failed");
        return ToGEStatus(ret);
      }
      ++edge_count;
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus DAGAdapter::ConvertControlEdgesForNode(
    const GNode &gnode,
    const std::shared_ptr<minidag::DAGNode> &src_node,
    minidag::DAGGraph &dag,
    int64_t &edge_count) {
  for (const auto &dst_gnode : gnode.GetOutControlNodes()) {
    if (dst_gnode == nullptr) {
      continue;
    }
    AscendString dst_name;
    GE_ASSERT_SUCCESS(dst_gnode->GetName(dst_name),
                       "ConvertControlEdgesForNode failed: GetName failed for dst gnode");
    auto dst_node = dag.FindNode(dst_name.GetString());
    if (dst_node == nullptr) {
      GELOGE(GRAPH_FAILED, "ConvertControlEdgesForNode failed: dst_node not found: %s", dst_name.GetString());
      return GRAPH_FAILED;
    }

    minidag::graphStatus ret = dag.AddEdge(src_node, -1, dst_node, -1);
    if (ret != minidag::graphStatus::SUCCESS) {
      GELOGE(GRAPH_FAILED, "ConvertControlEdgesForNode failed: AddEdge failed");
      return ToGEStatus(ret);
    }
    ++edge_count;
  }
  return GRAPH_SUCCESS;
}

graphStatus DAGAdapter::RefreshStreamIdsToGE(
    const minidag::DAGGraph &dag,
    const ConstGraphPtr &ge_graph,
    StreamPassContext &context) {
  if (ge_graph == nullptr) {
    GE_LOGE("RefreshStreamIdsToGE failed: ge_graph is null");
    return GRAPH_FAILED;
  }

  int64_t success_count = 0;
  int64_t skip_count = 0;
  int64_t filtered_count = 0;

  static const auto filter_keywords = ParseFilterKeywords();

  for (const auto &dag_node : dag.GetAllNodes()) {
    AscendString node_name(dag_node->GetName().c_str());
    auto gnode = ge_graph->FindNodeByName(node_name);
    if (gnode == nullptr) {
      GELOGD("Node not found in GE graph: %s", dag_node->GetName().c_str());
      ++skip_count;
      continue;
    }

    AscendString node_type;
    if (gnode->GetType(node_type) != GRAPH_SUCCESS) {
      GELOGW("GetType failed for node %s, treat as unknown type and skip",
             dag_node->GetName().c_str());
      ++skip_count;
      continue;
    }
    std::string type_str(node_type.GetString());
    if (type_str == "Data" || type_str == "NetOutput") {
      GELOGD("Skip Data/NetOutput node: %s", dag_node->GetName().c_str());
      ++filtered_count;
      continue;
    }

    std::string node_name_str(dag_node->GetName().c_str());
    if (MatchesFilterKeywords(node_name_str, filter_keywords)) {
      GELOGD("Skip node by env filter keywords: %s", dag_node->GetName().c_str());
      ++filtered_count;
      continue;
    }

    int64_t stream_id = dag_node->GetStreamId();
    if (stream_id == INVALID_STREAM_ID) {
      GELOGD("Node %s has invalid stream_id, skip", dag_node->GetName().c_str());
      ++skip_count;
      continue;
    }

    auto ret = context.SetStreamId(*gnode, stream_id);
    if (ret != GRAPH_SUCCESS) {
      GE_LOGE("SetStreamId failed for node %s, stream_id=%ld, ret=%d",
              dag_node->GetName().c_str(), stream_id, ret);
      return ret;
    }
    ++success_count;
  }

  GELOGI("RefreshStreamIdsToGE done: success=%ld, skip=%ld, filtered=%ld",
          success_count, skip_count, filtered_count);
  return GRAPH_SUCCESS;
}
}  // namespace ge