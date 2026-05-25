/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "jit_infer_utils.h"
#include "common/memory/tensor_trans_utils.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_info_pre_processor.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"
#include "graph/utils/op_type_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "opt_info/ge_opt_info.h"

#include <stdbool.h>
#include <algorithm>
#include <deque>
#include <unordered_set>

namespace ge {
namespace {
/**
 * 判断node是否为uninfered node, uninfered node会被切到下一张图
 *
 * 1、if/case节点, 符号化暂不支持对子图的推导, 因此if和case的输出必没有符号, 切到下一张图后可以根据上一张图的输出把cond构造成const,
 *    然后对if/case做剪枝, 消除if/case节点, 把子图展平到根图上, 达成对if/case做符号化推导的目的
 * 2、存在没有符号的输入且所有输出都没符号
 *
 * @param node
 * @return
 */
bool IsUnInferedNode(const NodePtr &node) {
  auto op_desc = node->GetOpDesc();
  size_t empty_input_count = 0u;
  for (size_t i = 0U; i < op_desc->GetAllInputsDescPtr().size(); ++i) {
    auto attr = op_desc->GetInputDesc(i).GetAttrsGroup<SymbolicDescAttr>();
    if (attr == nullptr) {
      empty_input_count++;
    }
  }
  size_t empty_output_count = 0;
  for (size_t i = 0U; i < op_desc->GetAllOutputsDescPtr().size(); ++i) {
    auto attr = op_desc->GetOutputDesc(i).GetAttrsGroup<SymbolicDescAttr>();
    if (attr == nullptr) {
      empty_output_count++;
    }
  }
  // 算子的输出都没有符号
  if (empty_output_count == op_desc->GetAllOutputsDescPtr().size()) {
    // 算子的输入也没符号切到下一张图
    if (empty_input_count != 0) {
      return true;
    }
    // 算子的输入有符号，是if/case节点，且条件输入不是data，切到下一张图
    auto cond_input = SymbolicInferUtil::GetCondInput(node);
    if (cond_input != nullptr && !OpTypeUtils::IsDataNode(cond_input->GetType())) {
      return true;
    }
  }
  return false;
}
}

Status JitInferUtils::InferSymbolForGraph(const ComputeGraphPtr &graph, const std::vector<GeTensor> &inputs,
                                          std::vector<NodePtr> &infered_nodes) {
  PrepareBeforeInferSymbol(graph, inputs);
  InferGraphAndGetInferredNodes(graph, inputs, infered_nodes);
  return SUCCESS;
}

Status JitInferUtils::PrepareBeforeInferSymbol(const ComputeGraphPtr &graph, const std::vector<GeTensor> &inputs) {
  GE_ASSERT_SUCCESS(GeOptInfo::SetOptInfo());

  GraphNodePtr graph_node = make_shared<GraphNode>(0);
  graph_node->SetComputeGraph(graph);
  GraphPtr graph_ptr = std::make_shared<Graph>(GraphUtilsEx::CreateGraphFromComputeGraph(graph));
  graph_node->SetGraph(graph_ptr);

  GraphPrepare graph_prepare;
  GraphOptimize graph_optimize;
  GE_ASSERT_SUCCESS(graph_prepare.PrepareInit(graph_node, graph->GetSessionID()));
  GE_ASSERT_SUCCESS(graph_optimize.HandleSummaryOp(graph));
  graph_prepare.SetGraphNormalized(true);  // to skip GraphOptimize::OptimizeAfterGraphNormalization
  GE_ASSERT_SUCCESS(graph_prepare.NormalizeGraph(graph, graph_node->GetOptions(), inputs));
  GE_ASSERT_SUCCESS(graph_prepare.PrepareDynShape());

  return SUCCESS;
}

static void ClearInferedNodesWithAllDataNodes(std::vector<NodePtr> &infered_nodes) {
  size_t data_node_num = 0;
  for (auto &node : infered_nodes) {
    auto node_type = node->GetType();
    if (OpTypeUtils::IsVariableNode(node_type) || OpTypeUtils::IsConstNode(node_type) ||
         OpTypeUtils::IsDataNode(node_type)) {
      data_node_num++;
    }
  }
  // avoid all infer nodes are data node
  if (data_node_num == infered_nodes.size()) {
    infered_nodes.clear();
  }
}

static void DeleteNodesWithoutParentNode(std::vector<NodePtr> &infered_nodes) {
  std::unordered_set<NodePtr> infered_set(infered_nodes.begin(), infered_nodes.end());
  for (auto it = infered_nodes.begin(); it != infered_nodes.end();) {
    bool parent_infered = true;
    for (auto &in_data : (*it)->GetInDataNodes()) {
      if (infered_set.find(in_data) == infered_set.end()) {
        parent_infered = false;
        break;
      }
    }
    if (parent_infered) {
      for (auto &in_ctrl : (*it)->GetInControlNodes()) {
        if (infered_set.find(in_ctrl) == infered_set.end()) {
          parent_infered = false;
          break;
        }
      }
    }
    if (!parent_infered) {
      GELOGD("Infer node:%s. Parent node uninfered", (*it)->GetName().c_str());
      infered_set.erase(*it);
      it = infered_nodes.erase(it);
    } else {
      ++it;
    }
  }
}

Status JitInferUtils::InferGraphAndGetInferredNodes(const ComputeGraphPtr &graph, const std::vector<GeTensor> &inputs,
                                                    std::vector<NodePtr> &infered_nodes) {
  bool is_single_op_scene = false;
  ge::AttrUtils::GetBool(graph, ge::ATTR_SINGLE_OP_SCENE, is_single_op_scene);
  if (is_single_op_scene) {
    GELOGI("Skip auto fuse for single op scene.");
    return SUCCESS;
  }
  GE_ASSERT_GRAPH_SUCCESS(SymbolicShapeSymbolizer::Symbolize(graph, inputs), "Symbolize graph input failed, graph %s",
                          graph->GetName().c_str());
  SymbolicShapeInference symbolic_shape_inference;
  GE_ASSERT_SUCCESS(symbolic_shape_inference.Infer(graph));
  std::vector<NodePtr> uninfered_nodes;
  std::map<std::string, size_t> uninfer_type_cnt;
  for (auto &node : graph->GetDirectNode()) {
    if (IsUnInferedNode(node)) {
      GELOGD("[%s][%s] add to uninfered_nodes.", node->GetNamePtr(), node->GetTypePtr());
      uninfered_nodes.push_back(node);
      uninfer_type_cnt[node->GetType()]++;
      continue;
    }
    infered_nodes.push_back(node);
  }
  if (!uninfer_type_cnt.empty()) {
    std::string type_str;
    for (auto &p : uninfer_type_cnt) {
      type_str += p.first + ":" + std::to_string(p.second) + " ";
    }
    GELOGW("Blocking diagnosis: total_uninfer=%zu by_type=[%s]",
           uninfered_nodes.size(), type_str.c_str());
  }

  // === Root-cause analysis for minimizing slice count ===
  // Classify each uninferred node as "root cause" (all inputs inferred, own inference
  // failed) vs "cascading" (failed because upstream node failed). For each root cause,
  // BFS downstream to measure how many nodes it drags into the uninferred set.
  if (!uninfered_nodes.empty()) {
    std::unordered_set<NodePtr> infered_set(infered_nodes.begin(), infered_nodes.end());
    std::unordered_set<NodePtr> uninfered_set(uninfered_nodes.begin(), uninfered_nodes.end());

    struct RootCauseInfo {
      NodePtr node;
      size_t cascade_count;
      bool is_if_case;
    };
    std::vector<RootCauseInfo> root_causes;
    std::unordered_set<NodePtr> all_cascade_nodes;

    for (auto &node : uninfered_nodes) {
      bool all_inputs_inferred = true;
      for (auto &in_data : node->GetInDataNodes()) {
        if (infered_set.find(in_data) == infered_set.end()) {
          all_inputs_inferred = false;
          break;
        }
      }
      if (all_inputs_inferred) {
        for (auto &in_ctrl : node->GetInControlNodes()) {
          if (infered_set.find(in_ctrl) == infered_set.end()) {
            all_inputs_inferred = false;
            break;
          }
        }
      }

      if (all_inputs_inferred) {
        // BFS downstream through uninferred subgraph to measure blast radius
        size_t cascade = 0;
        std::unordered_set<NodePtr> visited;
        std::deque<NodePtr> queue;
        queue.push_back(node);
        visited.insert(node);
        while (!queue.empty()) {
          auto cur = queue.front();
          queue.pop_front();
          for (auto &out_data : cur->GetOutDataNodes()) {
            if (uninfered_set.count(out_data) && visited.insert(out_data).second) {
              ++cascade;
              all_cascade_nodes.insert(out_data);
              queue.push_back(out_data);
            }
          }
          for (auto &out_ctrl : cur->GetOutControlNodes()) {
            if (uninfered_set.count(out_ctrl) && visited.insert(out_ctrl).second) {
              ++cascade;
              all_cascade_nodes.insert(out_ctrl);
              queue.push_back(out_ctrl);
            }
          }
        }

        bool is_if_case = (node->GetType() == "If" || node->GetType() == "Case");
        root_causes.push_back({node, cascade, is_if_case});
      }
    }

    if (!root_causes.empty()) {
      std::sort(root_causes.begin(), root_causes.end(),
                [](const RootCauseInfo &a, const RootCauseInfo &b) {
                  return a.cascade_count > b.cascade_count;
                });

      GELOGW("=== Slice root-cause analysis: %zu root causes, %zu total uninferred ===",
             root_causes.size(), uninfered_nodes.size());

      size_t show_count = std::min(root_causes.size(), size_t(10));
      for (size_t i = 0; i < show_count; ++i) {
        auto &rc = root_causes[i];
        const char *reason = rc.is_if_case ? "If/Case-pruning" : "no-kernel/dynamic-shape";
        GELOGW("  #%zu [%s] %s | reason=%s | cascade=%zu downstream",
               i + 1, rc.node->GetTypePtr(), rc.node->GetNamePtr(), reason, rc.cascade_count);
      }

      size_t explained = root_causes.size() + all_cascade_nodes.size();
      if (explained < uninfered_nodes.size()) {
        GELOGW("  Note: %zu/%zu uninferred not reachable from root causes (multi-source or cycle)",
               uninfered_nodes.size() - explained, uninfered_nodes.size());
      }
    }
  }

  if (uninfered_nodes.size() == 1 && uninfered_nodes[0]->GetType() == "NetOutput") {
    infered_nodes.push_back(uninfered_nodes[0]);
  }

  // 如果全是data/variable/const节点，清除vector
  ClearInferedNodesWithAllDataNodes(infered_nodes);

  size_t before_cascade = infered_nodes.size();
  DeleteNodesWithoutParentNode(infered_nodes);
  size_t cascade_removed = before_cascade - infered_nodes.size();
  if (cascade_removed > 0) {
    GELOGW("Cascade removal: %zu nodes removed because parent not inferred, remaining inferred=%zu",
           cascade_removed, infered_nodes.size());
  }

  GELOGD("Infer node size: %d", infered_nodes.size());
  return SUCCESS;
}
}  // namespace ge