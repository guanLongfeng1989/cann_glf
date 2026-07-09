/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_prepare_copy_decouple.h"

#include <unordered_set>
#include "common/compile_profiling/ge_call_wrapper.h"
#include "graph/utils/execute_graph_utils.h"
#include "graph/utils/fast_node_utils.h"
#include "graph/utils/graph_dump_utils.h"
#include "kernel/common_kernel_impl/memory_copy.h"

namespace gert {
namespace bg {
namespace {
constexpr const char *kLaunchH2DCopy = "LaunchH2DCopy";
constexpr const char *kBuildRefTensor = "BuildRefTensor";
constexpr const char *kExecuteOpPrepare = "ExecuteOpPrepare";
constexpr const char *kExecuteOpLaunch = "ExecuteOpLaunch";
constexpr const char *kFreeMemory = "FreeMemory";
constexpr const char *kShareH2DCopyResult = "ShareH2DCopyResult";

bool HasOutDataNodeByType(const ge::FastNode *const node, const char *const node_type) {
  for (const auto out_node : node->GetOutDataNodes()) {
    if ((out_node != nullptr) && (strcmp(out_node->GetTypePtr(), node_type) == 0)) {
      return true;
    }
  }
  return false;
}

std::vector<ge::FastNode *> GetOutDataNodesByType(const ge::FastNode *const node, const char *const node_type) {
  std::vector<ge::FastNode *> nodes;
  for (const auto out_node : node->GetOutDataNodes()) {
    if ((out_node != nullptr) && (strcmp(out_node->GetTypePtr(), node_type) == 0)) {
      nodes.emplace_back(out_node);
    }
  }
  return nodes;
}

bool HasControlEdge(const ge::FastNode *const src_node, const ge::FastNode *const dst_node) {
  for (const auto edge : src_node->GetAllOutControlEdges()) {
    if ((edge != nullptr) && (edge->dst == dst_node)) {
      return true;
    }
  }
  return false;
}

bool IsAclnnPrepareRefTensor(const ge::FastNode *const build_ref_tensor) {
  return HasOutDataNodeByType(build_ref_tensor, kExecuteOpPrepare) &&
         HasOutDataNodeByType(build_ref_tensor, kExecuteOpLaunch);
}

ge::graphStatus AddShareH2DCopyResultInputDesc(const ge::OpDescPtr &op_desc,
                                               const ge::FastNode *const launch_copy_node) {
  const auto launch_op_desc = launch_copy_node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(launch_op_desc);
  for (uint32_t i = 0U; i < static_cast<uint32_t>(kernel::LaunchH2DCopyInputs::kNum); ++i) {
    GE_ASSERT_SUCCESS(op_desc->AddInputDesc(launch_op_desc->GetInputDesc(i)));
  }
  GE_ASSERT_SUCCESS(op_desc->AddOutputDesc(launch_op_desc->GetOutputDesc(0U)));
  return ge::GRAPH_SUCCESS;
}

ge::FastNode *CreateShareH2DCopyResultNode(ge::ExecuteGraph *const graph, ge::FastNode *const launch_copy_node) {
  auto op_desc = ge::MakeShared<ge::OpDesc>(launch_copy_node->GetName() + "_ShareH2DCopyResult", kShareH2DCopyResult);
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_SUCCESS(AddShareH2DCopyResultInputDesc(op_desc, launch_copy_node));
  auto share_node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(share_node);
  return share_node;
}

ge::graphStatus CopyLaunchCopyInputEdges(ge::ExecuteGraph *const graph, ge::FastNode *const launch_copy_node,
                                         ge::FastNode *const share_node) {
  for (int32_t i = 0; i < static_cast<int32_t>(kernel::LaunchH2DCopyInputs::kNum); ++i) {
    const auto edge = launch_copy_node->GetInDataEdgeByIndex(i);
    GE_ASSERT_NOTNULL(edge);
    GE_ASSERT_NOTNULL(graph->AddEdge(edge->src, edge->src_output, share_node, i));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus RedirectBuildRefTensorEdges(ge::ExecuteGraph *const graph, ge::FastNode *const share_node,
                                            const std::vector<ge::Edge<ge::FastNode> *> &edges) {
  for (const auto edge : edges) {
    const auto dst_endpoint = ge::FastNodeUtils::GetDstEndpoint(edge);
    GE_ASSERT_GRAPH_SUCCESS(graph->RemoveEdge(edge));
    GE_ASSERT_NOTNULL(graph->AddEdge(share_node, 0, dst_endpoint.node, dst_endpoint.index));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddLaunchCopyToExecuteLaunchCtrlEdges(ge::ExecuteGraph *const graph,
                                                      ge::FastNode *const launch_copy_node,
                                                      const std::vector<ge::FastNode *> &build_ref_tensors) {
  std::unordered_set<ge::FastNode *> execute_launch_nodes;
  for (const auto build_ref_tensor : build_ref_tensors) {
    const auto launch_nodes = GetOutDataNodesByType(build_ref_tensor, kExecuteOpLaunch);
    execute_launch_nodes.insert(launch_nodes.begin(), launch_nodes.end());
  }
  for (const auto execute_launch_node : execute_launch_nodes) {
    if (HasControlEdge(launch_copy_node, execute_launch_node)) {
      continue;
    }
    GE_ASSERT_NOTNULL(
        graph->AddEdge(launch_copy_node, ge::kControlEdgeIndex, execute_launch_node, ge::kControlEdgeIndex));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddExecuteLaunchToFreeCtrlEdges(ge::ExecuteGraph *const graph, ge::FastNode *const launch_copy_node,
                                                const std::vector<ge::FastNode *> &build_ref_tensors) {
  std::unordered_set<ge::FastNode *> execute_launch_nodes;
  for (const auto build_ref_tensor : build_ref_tensors) {
    const auto launch_nodes = GetOutDataNodesByType(build_ref_tensor, kExecuteOpLaunch);
    execute_launch_nodes.insert(launch_nodes.begin(), launch_nodes.end());
  }
  const auto free_nodes = GetOutDataNodesByType(launch_copy_node, kFreeMemory);
  for (const auto execute_launch_node : execute_launch_nodes) {
    for (const auto free_node : free_nodes) {
      if (HasControlEdge(execute_launch_node, free_node)) {
        continue;
      }
      GE_ASSERT_NOTNULL(graph->AddEdge(execute_launch_node, ge::kControlEdgeIndex, free_node, ge::kControlEdgeIndex));
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus DecoupleLaunchCopyNode(ge::FastNode *const launch_copy_node, bool &changed) {
  auto owner_graph = launch_copy_node->GetExtendInfo()->GetOwnerGraphBarePtr();
  GE_ASSERT_NOTNULL(owner_graph);
  std::vector<ge::Edge<ge::FastNode> *> build_ref_edges;
  std::vector<ge::FastNode *> build_ref_tensors;
  const auto &all_out_edges = launch_copy_node->GetAllOutDataEdgesRef();
  if (all_out_edges.empty()) {
    return ge::GRAPH_SUCCESS;
  }
  for (const auto edge : all_out_edges[0U]) {
    if ((edge == nullptr) || (strcmp(edge->dst->GetTypePtr(), kBuildRefTensor) != 0)) {
      continue;
    }
    if (!IsAclnnPrepareRefTensor(edge->dst)) {
      continue;
    }
    build_ref_edges.emplace_back(edge);
    build_ref_tensors.emplace_back(edge->dst);
  }
  if (build_ref_edges.empty()) {
    return ge::GRAPH_SUCCESS;
  }
  auto share_node = CreateShareH2DCopyResultNode(owner_graph, launch_copy_node);
  GE_ASSERT_SUCCESS(CopyLaunchCopyInputEdges(owner_graph, launch_copy_node, share_node));
  GE_ASSERT_SUCCESS(RedirectBuildRefTensorEdges(owner_graph, share_node, build_ref_edges));
  GE_ASSERT_SUCCESS(AddLaunchCopyToExecuteLaunchCtrlEdges(owner_graph, launch_copy_node, build_ref_tensors));
  GE_ASSERT_SUCCESS(AddExecuteLaunchToFreeCtrlEdges(owner_graph, launch_copy_node, build_ref_tensors));
  changed = true;
  return ge::GRAPH_SUCCESS;
}
}  // namespace

ge::graphStatus AclnnPrepareCopyDecouple::Run(ge::ExecuteGraph *const graph, bool &changed) {
  GE_TIMESTAMP_START(AclnnPrepareCopyDecouple);
  const auto launch_copy_nodes = graph->GetAllNodes(
      [](const ge::FastNode *const node) { return strcmp(node->GetTypePtr(), kLaunchH2DCopy) == 0; });
  for (const auto launch_copy_node : launch_copy_nodes) {
    GE_ASSERT_SUCCESS(DecoupleLaunchCopyNode(launch_copy_node, changed));
  }
  if (changed) {
    ge::DumpGraph(graph, "AfterAclnnPrepareCopyDecouple");
    GE_TIMESTAMP_EVENT_END(AclnnPrepareCopyDecouple, "Pass::AclnnPrepareCopyDecouple");
  }
  return ge::GRAPH_SUCCESS;
}
}  // namespace bg
}  // namespace gert
