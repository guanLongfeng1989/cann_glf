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
#include "graph/optimize/symbolic/symbolic_kernel_factory.h"
#include "graph/utils/op_type_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/constant_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "opt_info/ge_opt_info.h"

#include <stdbool.h>
#include <deque>
#include <stack>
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
bool IsUnInferredNode(const NodePtr &node) {
  const auto op_desc = node->GetOpDesc();
  if (OpTypeUtils::IsGraphInputNode(op_desc->GetType())) {
    return false;
  }
  bool valid_output = false;
  for (size_t i = 0U; i < op_desc->GetAllOutputsDescPtr().size(); ++i) {
    if (op_desc->GetOutputDesc(i).GetAttrsGroup<SymbolicDescAttr>() != nullptr) {
      valid_output = true;
    }
  }
  // 算子的任何一个输出有符号，说明推导成功，需要切到ep中执行
  if (valid_output) {
    GELOGD("[%s][%s] is inferred successfully.", op_desc->GetNamePtr(), op_desc->GetTypePtr());
    return false;
  }
  for (size_t i = 0U; i < op_desc->GetAllInputsDescPtr().size(); ++i) {
    // 存在空输入，说明是受上游算子影响，切到下一张图
    if (op_desc->GetInputDesc(i).GetAttrsGroup<SymbolicDescAttr>() == nullptr) {
      return true;
    }
  }
  // 所有输入都有符号，但是所有输出都没有符号
  // if/case节点，且条件输入不是data，切到下一张图
  auto cond_input = SymbolicInferUtil::GetCondInput(node);
  if (cond_input != nullptr && !OpTypeUtils::IsDataNode(cond_input->GetType())) {
    GELOGD("[%s][%s] is cond type without data input.", node->GetNamePtr(), node->GetTypePtr());
    return true;
  }
  // 可能就是断点，需要放在ep中执行
  GELOGI("[%s][%s] may be the breakpoint.", node->GetNamePtr(), node->GetTypePtr());
  return false;
}

void ClearInferedNodesWithAllDataNodes(std::vector<NodePtr> &infered_nodes) {
  for (const auto &node : infered_nodes) {
    if (!OpTypeUtils::IsGraphInputNode(node->GetType())) {
      return;
    }
  }
  infered_nodes.clear();
}

bool ParentNodeInfered(const NodePtr &node, std::vector<NodePtr> &infered_nodes) {
  if (!node->GetInDataNodes().empty()) {
    for (auto &in_data_node : node->GetInDataNodes()) {
      // check parents data nodes
      if (std::find(infered_nodes.begin(), infered_nodes.end(),in_data_node) == infered_nodes.end()) {
          return false;
      }
    }
  }
  if (!node->GetInControlNodes().empty()) {
    for (auto &in_control_node : node->GetInControlNodes()) {
      // check parents control nodes
      if (std::find(infered_nodes.begin(), infered_nodes.end(),in_control_node) == infered_nodes.end()) {
          return false;
      }
    }
  }
  return true;
}

void DeleteNodesWithoutParentNode(std::vector<NodePtr> &infered_nodes) {
  // delete nodes whose parents node not infered
  for (auto it = infered_nodes.begin(); it != infered_nodes.end();) {
    if (!ParentNodeInfered(*it, infered_nodes)) {
      GELOGD("Infer node:%s. Parent node uninfered", (*it)->GetName().c_str());
      it = infered_nodes.erase(it);
    } else {
      ++it;
    }
  }
}

// 检查单个输入：若为值依赖且源节点无法提供 SymbolicValue，返回 true。
// 值依赖输入需要 SymbolicValue，能提供的源节点只有：
//   a. Const/Constant — GetInputConstData 获取常量值
//   b. 注册了 REGISTER_SYMBOLIC_KERNEL 的计算算子 — 内核可产出 SymbolicValue
bool IsValueDepOnGapSource(const OpDescPtr &op_desc,
                           const gert::OpImplKernelRegistry::OpImplFunctionsV2 &func,
                           const InDataAnchorPtr &in_anchor, size_t instance_index) {
  size_t ir_index = 0;
  bool has_ir = (OpDescUtils::GetInputIrIndexByInstanceIndex(op_desc, instance_index, ir_index) == SUCCESS);
  if (!has_ir || !func.IsInputDataDependency(ir_index)) {
    return false;
  }
  auto source_node = in_anchor->GetPeerOutAnchor()->GetOwnerNode();
  if (source_node == nullptr) {
    return false;
  }
  if (ConstantUtils::IsConstant(source_node)) {
    return false;
  }
  if (SymbolicKernelFactory::GetInstance().Create(source_node->GetType()) != nullptr) {
    return false;
  }
  return true;
}

// 检查是否存在值依赖输入，其源节点无法提供 SymbolicValue
bool HasUnsuppliableInput(const NodePtr &node, const OpDescPtr &op_desc,
                          const gert::OpImplKernelRegistry::OpImplFunctionsV2 &func) {
  size_t invalid_index_num = 0UL;
  for (size_t i = 0UL; i < op_desc->GetAllInputsSize(); ++i) {
    auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(i));
    if (in_anchor == nullptr || in_anchor->GetPeerOutAnchor() == nullptr) {
      invalid_index_num++;
      continue;
    }
    if (IsValueDepOnGapSource(op_desc, func, in_anchor, i - invalid_index_num)) {
      GELOGD("[%s][%s] value-dep input[%zu] will be gap after split.",
             node->GetName().c_str(), node->GetType().c_str(), i);
      return true;
    }
  }
  return false;
}

// 检查条件2: 无计算/符号推导内核 且 所有输出 OriginShape 未知（{-2}）。
// 此类算子走 UseStaticShapeIfWeCan 兜底必然失败 → 断图也无法推导。
bool NoKernelAndAllOutputsUnknown(const NodePtr &node, const OpDescPtr &op_desc) {
  bool has_compute = (SymbolicKernelFactory::GetInstance().Create(op_desc->GetType()) != nullptr);
  auto infer_funcs = gert::OpImplInferSymbolShapeRegistry::GetInstance()
                         .GetOpImpl(op_desc->GetType().c_str());
  bool has_infer = (infer_funcs != nullptr && infer_funcs->infer_symbol_shape != nullptr);
  if (!has_compute && !has_infer) {
    for (size_t i = 0; i < op_desc->GetAllOutputsDescPtr().size(); ++i) {
      if (!op_desc->GetOutputDesc(i).GetOriginShape().IsUnknownShape()) {
        return false;
      }
    }
    GELOGD("[%s][%s] no kernel + all outputs unknown, will be gap after split.",
           node->GetName().c_str(), node->GetType().c_str());
    return true;
  }
  return false;
}

// 判断节点在断图后是否仍然无法推导。两个条件任一满足即为 true：
//   1. 存在值依赖输入，其源节点无法提供 SymbolicValue
//   2. 无计算/符号推导内核 且 所有输出 OriginShape 未知
bool WillBeGapAfterSplit(const NodePtr &node) {
  auto op_desc = node->GetOpDesc();
  if (op_desc == nullptr || OpTypeUtils::IsGraphOutputNode(op_desc->GetType())) {
    return false;
  }

  auto space_registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
  if (space_registry != nullptr) {
    const auto *func = space_registry->GetOpImpl(op_desc->GetType().c_str());
    if (func != nullptr && HasUnsuppliableInput(node, op_desc, *func)) {
      return true;
    }
  }

  return NoKernelAndAllOutputsUnknown(node, op_desc);
}

void ClassifyNodes(const ComputeGraphPtr &graph, std::vector<NodePtr> &infered_nodes,
                   std::vector<NodePtr> &uninfered_nodes, std::unordered_set<NodePtr> &gap_set,
                   std::vector<NodePtr> &net_output_nodes) {
  for (auto &node : graph->GetDirectNode()) {
    if (OpTypeUtils::IsGraphOutputNode(node->GetType())) {
      net_output_nodes.push_back(node);
      continue;
    }
    if (IsUnInferredNode(node)) {
      uninfered_nodes.push_back(node);
      if (WillBeGapAfterSplit(node)) {
        gap_set.insert(node);
      }
    } else {
      infered_nodes.push_back(node);
    }
  }
}

void AssignNetOutputNodes(std::vector<NodePtr> &net_output_nodes, std::vector<NodePtr> &infered_nodes,
                          std::vector<NodePtr> &uninfered_nodes) {
  // NetOutput 本身不做计算，跟随父节点归属
  for (auto &node : net_output_nodes) {
    if (ParentNodeInfered(node, infered_nodes)) {
      GELOGD("NetOutput %s moved to inferred nodes.", node->GetName().c_str());
      infered_nodes.push_back(node);
    } else {
      uninfered_nodes.push_back(node);
    }
  }
}

bool IsControlFlowNode(const NodePtr &node) {
  const char *type = node->GetTypePtr();
  return strcmp(type, "If") == 0 || strcmp(type, "Case") == 0 || strcmp(type, "While") == 0;
}

// 0-1 BFS: 计算从 start 到任一可达 gap 节点路径上最少需要经过多少个 frontier 节点。
// gap 节点在 Phase A 无条件拉入（代价 0），frontier 节点需要消耗投机预算（代价 1）。
// remaining_budget: 剩余可用预算，cost 超过此值时剪枝，避免遍历过深。
// 返回值：路径上 frontier 节点总数（含 start 自身），-1 表示无可达 gap 或超出预算。
int MinFrontiersToReachGap(const NodePtr &start, const std::vector<NodePtr> &uninfered_nodes,
                           const std::unordered_set<NodePtr> &gap_set, int64_t remaining_budget) {
  if (remaining_budget <= 0) { return -1; }
  std::unordered_set<NodePtr> visited;
  std::deque<std::pair<NodePtr, int>> dq;
  int start_cost = (gap_set.count(start) > 0) ? 0 : 1;
  if (start_cost > remaining_budget) { return -1; }
  dq.push_back({start, start_cost});
  while (!dq.empty()) {
    auto [node, cost] = dq.front();
    dq.pop_front();
    if (visited.count(node) > 0) { continue; }
    visited.insert(node);
    if (std::find(uninfered_nodes.begin(), uninfered_nodes.end(), node) == uninfered_nodes.end()) { continue; }
    if (gap_set.count(node) > 0) {
      GELOGI("[%s][%s] can unlock gap [%s][%s], %d frontiers needed.",
             start->GetNamePtr(), start->GetTypePtr(),
             node->GetNamePtr(), node->GetTypePtr(), cost);
      return cost;
    }
    for (const auto &out_node : node->GetOutDataNodes()) {
      if (visited.count(out_node) > 0) { continue; }
      int edge_cost = (gap_set.count(out_node) > 0) ? 0 : 1;
      int new_cost = cost + edge_cost;
      if (new_cost > remaining_budget) { continue; }
      if (edge_cost == 0) {
        dq.push_front({out_node, new_cost});
      } else {
        dq.push_back({out_node, new_cost});
      }
    }
  }
  return -1;
}

// ============================================================================
// PropagateGapAndSpeculate — 将 uninferred 节点尽可能合并到当前 EP，减少 EP 数量
// ============================================================================
//
// 背景：JIT 增量编译的"剥洋葱"模型
//   GE JIT 每轮对图做符号推导，将已推导成功的节点切为 sliced_graph（EP），
//   未推导的留在 remaining_graph 等待下一轮。每多一个 EP 就多一次编译-执行往返。
//   因此目标是让每轮尽可能多地拉入节点，减少 EP 数量。
//
// 两类 uninferred 节点
//   gap 节点：无论多少轮、无论上游给什么符号，永远无法推导成功。
//            例如无 kernel 注册且所有输出 shape 未知的自定义算子。
//            这类节点留在 uninferred 中毫无意义，应当无条件拉入当前 EP。
//            （由 gap_set 标识，在分类阶段通过 WillBeGapAfterSplit 预计算）
//
//   frontier 节点：本可以推导成功，但因上游 gap 节点阻断了符号传播而暂时失败。
//                  例如 Abs 算子有推导内核，但其输入来自 gap 节点导致缺少符号。
//                  拉入当前 EP 的代价是失去符号优化机会（微秒级），
//                  收益是可能解锁下游 gap 节点，减少 EP 数。
//                  因此需要"投机"——在已推导节点足够多时才拉入。
//
// 示意拓扑（线性链）
//   inferred:  Data → Abs×N → XopZ_0(breakpoint)
//   uninferred: Abs_A(frontier) → XopZ_B(gap) → XopZ_C(gap) → output
//
//   Abs_A 是 frontier：它本可推导但因 XopZ_0 是 breakpoint 缺少符号。
//   如果拉入 Abs_A，XopZ_B/C 的父节点就都在 inferred 中，可以被级联拉入。
//   这样一轮就完成全部节点，不用等到下一轮。
//
// 算法：Phase A（gap 传播） + Phase B（投机拉入）交替迭代直到收敛
//
//   while (本轮有变化):
//     遍历 uninfered_nodes（拓扑序）:
//
//       Phase A — 传播 gap 节点（无条件，无预算限制）
//         如果 node 是 gap 节点 且 所有父节点已在 inferred 中
//           → 拉入 inferred
//         gap 之间的级联：gap_A → gap_B，拉入 gap_A 后 gap_B 随即满足父节点条件，
//         在同一轮遍历中被级联拉入（拓扑序保证 gap_A 先于 gap_B 被访问）。
//
//       Phase B — 投机拉入 frontier 节点（有预算限制）
//         如果 node 不是 gap 且 不是控制流节点:
//           计算剩余预算: remaining = effective_size / ratio - speculative_count
//           条件 1: remaining > 0（还有可用预算）
//           条件 2: MinFrontiersToReachGap(node, remaining) > 0
//                   0-1 BFS 搜索可达 gap，frontier 代价 1、gap 代价 0，
//                   cost 超过 remaining 时剪枝，避免遍历过深。
//                   返回路径上最少 frontier 数，保证预算够覆盖整条路径。
//           → 拉入 inferred, spec_count++
//
// 预算设计
//   ratio=10 意味着：inferred 节点每多 10 个，才允许多投机拉入 1 个 frontier。
//   图越大、已推导节点越多 → 越有底气投机 → 自动缩放，无需手动调参。
//   极端场景：ratio=∞ 时 Phase B 永不触发，退化为纯 gap 传播。
//
// 复杂度
//   - uninfered_nodes 远小于全图（大部分节点已推导成功）
//   - gap_set 为 unordered_set，O(1) 查表
//   - MinFrontiersToReachGap 使用 0-1 BFS + 预算剪枝，实际遍历节点数极少
//   - 每轮遍历 O(|uninferred|)，通常 1-3 轮收敛
// 统计 infered_nodes 中有效计算节点的数量，排除 data/const/variable/netoutput
// 这类非计算节点不影响符号推导质量，不应参与投机预算评估
size_t CountEffectiveNodes(const std::vector<NodePtr> &infered_nodes) {
  size_t count = 0;
  for (const auto &node : infered_nodes) {
    const auto &type = node->GetType();
    if (!OpTypeUtils::IsGraphInputNode(type) && !OpTypeUtils::IsGraphOutputNode(type)) {
      count++;
    }
  }
  return count;
}

void PropagateGapAndSpeculate(std::vector<NodePtr> &uninfered_nodes,
                              std::vector<NodePtr> &infered_nodes,
                              const std::unordered_set<NodePtr> &gap_set) {
  constexpr int64_t kSpeculativeMaxRatio = 10;
  size_t speculative_count = 0;
  while (true) {
    bool changed = false;
    for (auto it = uninfered_nodes.begin(); it != uninfered_nodes.end();) {
      auto &node = *it;
      if (!ParentNodeInfered(node, infered_nodes)) { ++it; continue; }

      // Phase A: 传播确定 gap 节点（无预算限制，级联传播）
      if (gap_set.count(node) > 0) {
        GELOGD("[%s][%s] is gap-dependent, moved to inferred nodes.",
               node->GetNamePtr(), node->GetTypePtr());
        infered_nodes.push_back(node);
        it = uninfered_nodes.erase(it);
        changed = true;
        continue;
      }

      // Phase B: 投机拉入 frontier 节点以解锁下游 gap（精确预算检查）
      if (!IsControlFlowNode(node)) {
        auto effective_size = CountEffectiveNodes(infered_nodes);
        int64_t total_budget = static_cast<int64_t>(effective_size) / kSpeculativeMaxRatio;
        int64_t remaining_budget = total_budget - static_cast<int64_t>(speculative_count);
        int min_frontiers = MinFrontiersToReachGap(node, uninfered_nodes, gap_set, remaining_budget);
        if (min_frontiers > 0) {
          GELOGI("[%s][%s] speculatively pulled to inferred, min_frontiers=%d to reach gap.",
                 node->GetNamePtr(), node->GetTypePtr(), min_frontiers);
          infered_nodes.push_back(node);
          it = uninfered_nodes.erase(it);
          speculative_count++;
          changed = true;
          continue;
        }
      }
      ++it;
    }
    if (!changed) { break; }
  }
}
}  // namespace

Status JitInferUtils::InferSymbolForGraph(const ComputeGraphPtr &graph, const std::vector<GeTensor> &inputs,
                                          std::vector<NodePtr> &infered_nodes) {
  GE_ASSERT_SUCCESS(PrepareBeforeInferSymbol(graph, inputs));
  GE_ASSERT_SUCCESS(InferGraphAndGetInferredNodes(graph, inputs, infered_nodes));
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
  std::unordered_set<NodePtr> gap_set;
  std::vector<NodePtr> net_output_nodes;
  ClassifyNodes(graph, infered_nodes, uninfered_nodes, gap_set, net_output_nodes);

  PropagateGapAndSpeculate(uninfered_nodes, infered_nodes, gap_set);

  AssignNetOutputNodes(net_output_nodes, infered_nodes, uninfered_nodes);

  // 如果全是data/variable/const节点，清除vector
  ClearInferedNodesWithAllDataNodes(infered_nodes);

  DeleteNodesWithoutParentNode(infered_nodes);

  GELOGD("Infer node size: %d", infered_nodes.size());
  return SUCCESS;
}
}  // namespace ge