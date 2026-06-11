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

#include <cinttypes>
#include <queue>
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
  // 算子的任何一个输出有符号，说明推导成功，需要切到ep中执行
  const auto &outputs = op_desc->GetAllOutputsDescPtr();
  const bool has_valid_output = std::any_of(outputs.begin(), outputs.end(),
      [](const GeTensorDescPtr &desc) { return desc->GetAttrsGroup<SymbolicDescAttr>() != nullptr; });
  if (has_valid_output) {
    GELOGD("[%s][%s] is inferred successfully.", op_desc->GetNamePtr(), op_desc->GetTypePtr());
    return false;
  }
  // 存在空输入，说明是受上游算子影响，切到下一张图
  const auto &inputs = op_desc->GetAllInputsDescPtr();
  const bool has_empty_input = std::any_of(inputs.begin(), inputs.end(),
      [](const GeTensorDescPtr &desc) { return desc->GetAttrsGroup<SymbolicDescAttr>() == nullptr; });
  if (has_empty_input) {
    return true;
  }
  // 所有输入都有符号，但是所有输出都没有符号
  // if/case节点，且条件输入不是data，切到下一张图
  const auto cond_input = SymbolicInferUtil::GetCondInput(node);
  if (cond_input != nullptr && !OpTypeUtils::IsDataNode(cond_input->GetType())) {
    GELOGD("[%s][%s] is cond type without data input.", node->GetNamePtr(), node->GetTypePtr());
    return true;
  }
  // 可能就是断点，需要放在ep中执行
  GELOGI("[%s][%s] may be the breakpoint.", node->GetNamePtr(), node->GetTypePtr());
  return false;
}

void ClearInferredNodesWithAllDataNodes(std::vector<NodePtr> &inferred_nodes) {
  for (const auto &node : inferred_nodes) {
    if (!OpTypeUtils::IsGraphInputNode(node->GetType())) {
      return;
    }
  }
  inferred_nodes.clear();
}

bool ParentNodeInferred(const NodePtr &node, std::vector<NodePtr> &inferred_nodes) {
  // check parents data nodes
  const auto in_inferred = [&inferred_nodes](const NodePtr &n) {
    return std::find(inferred_nodes.begin(), inferred_nodes.end(), n) != inferred_nodes.end();
  };
  const auto &data_nodes = node->GetInDataNodes();
  // check parents control nodes
  const auto &ctrl_nodes = node->GetInControlNodes();
  return std::all_of(data_nodes.begin(), data_nodes.end(), in_inferred) &&
         std::all_of(ctrl_nodes.begin(), ctrl_nodes.end(), in_inferred);
}

void DeleteNodesWithoutParentNode(std::vector<NodePtr> &inferred_nodes) {
  // delete nodes whose parents node not infered
  for (auto it = inferred_nodes.begin(); it != inferred_nodes.end();) {
    if (!ParentNodeInferred(*it, inferred_nodes)) {
      GELOGD("Infer node:%s. Parent node uninfered", (*it)->GetName().c_str());
      it = inferred_nodes.erase(it);
    } else {
      ++it;
    }
  }
}

// 检查单个输入：若为值依赖且源节点无法提供 SymbolicValue，返回 true。
// 值依赖输入需要 SymbolicValue，能提供的源节点只有：
//   a. Const/Constant — GetInputConstData 获取常量值
//   b. 注册了 REGISTER_SYMBOLIC_KERNEL 的计算算子 — 内核可产出 SymbolicValue
bool IsValueDepOnDeadendSource(const OpDescPtr &op_desc, const gert::OpImplKernelRegistry::OpImplFunctionsV2 &func,
                               const InDataAnchorPtr &in_anchor, size_t instance_index) {
  size_t ir_index = 0;
  const bool has_ir = (OpDescUtils::GetInputIrIndexByInstanceIndex(op_desc, instance_index, ir_index) == SUCCESS);
  if (!has_ir || !func.IsInputDataDependency(ir_index)) {
    return false;
  }
  const auto source_node = in_anchor->GetPeerOutAnchor()->GetOwnerNode();
  if (source_node == nullptr || ConstantUtils::IsConstant(source_node) ||
      SymbolicKernelFactory::GetInstance().Create(source_node->GetType()) != nullptr) {
    return false;
  }
  return true;
}

// 检查是否存在值依赖输入，其源节点无法提供 SymbolicValue
bool HasUnsuppliableInput(const NodePtr &node, const OpDescPtr &op_desc,
                          const gert::OpImplKernelRegistry::OpImplFunctionsV2 &func) {
  size_t invalid_index_num = 0UL;
  for (size_t i = 0UL; i < op_desc->GetAllInputsSize(); ++i) {
    const auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(i));
    if (in_anchor == nullptr || in_anchor->GetPeerOutAnchor() == nullptr) {
      invalid_index_num++;
      continue;
    }
    if (IsValueDepOnDeadendSource(op_desc, func, in_anchor, i - invalid_index_num)) {
      GELOGD("[%s][%s] value-dep input[%zu] will be deadend after split.",
             node->GetName().c_str(), node->GetType().c_str(), i);
      return true;
    }
  }
  return false;
}

// 检查: 无符号化计算/推导回调。
// 调用方已确保所有输出都是动态 shape，此处只需判断是否无回调。
bool HasNoSymbolicCallback(const OpDescPtr &op_desc) {
  const bool has_compute = (SymbolicKernelFactory::GetInstance().Create(op_desc->GetType()) != nullptr);
  const auto infer_funcs = gert::OpImplInferSymbolShapeRegistry::GetInstance()
                               .GetOpImpl(op_desc->GetType().c_str());
  const bool has_infer = (infer_funcs != nullptr && infer_funcs->infer_symbol_shape != nullptr);
  if (!has_compute && !has_infer) {
    GELOGD("[%s][%s] no kernel + all outputs dynamic, will be deadend after split.",
           op_desc->GetName().c_str(), op_desc->GetType().c_str());
    return true;
  }
  return false;
}

// 判断节点在断图后是否仍然无法推导。
// 优先检查：如果有任意输出是静态 shape（已初始化且非未知），则不是 deadend。
// 否则检查：
//   1. 无计算/符号推导内核 且 所有输出 OriginShape 未初始化或未知（动态shape）
//   2. 存在值依赖输入，其源节点无法提供 SymbolicValue
bool WillBeDeadendAfterSplit(const NodePtr &node) {
  const auto op_desc = node->GetOpDesc();
  if (op_desc == nullptr || OpTypeUtils::IsGraphOutputNode(op_desc->GetType())) {
    return false;
  }
  const auto &outputs = op_desc->GetAllOutputsDescPtr();
  // 优先判断：有静态 shape 输出的算子不是 deadend
  const bool has_static_output = std::any_of(outputs.begin(), outputs.end(),
      [](const GeTensorDescPtr &desc) {
        return desc->IsOriginShapeInitialized() && !desc->GetOriginShape().IsUnknownShape();
      });
  if (has_static_output) {
    return false;
  }
  if (HasNoSymbolicCallback(op_desc)) {
    return true;
  }
  const auto space_registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
  if (space_registry != nullptr) {
    const auto *func = space_registry->GetOpImpl(op_desc->GetType().c_str());
    if (func != nullptr && HasUnsuppliableInput(node, op_desc, *func)) {
      return true;
    }
  }
  return false;
}

void ClassifyNodes(const ComputeGraphPtr &graph, std::vector<NodePtr> &inferred_nodes,
                   std::vector<NodePtr> &uninferred_nodes, std::unordered_set<NodePtr> &deadend_set,
                   std::vector<NodePtr> &net_output_nodes) {
  for (const auto &node : graph->GetDirectNode()) {
    if (OpTypeUtils::IsGraphOutputNode(node->GetType())) {
      net_output_nodes.push_back(node);
      continue;
    }
    if (IsUnInferredNode(node)) {
      uninferred_nodes.push_back(node);
      if (WillBeDeadendAfterSplit(node)) {
        deadend_set.insert(node);
      }
    } else {
      inferred_nodes.push_back(node);
    }
  }
}

void AssignNetOutputNodes(std::vector<NodePtr> &net_output_nodes, std::vector<NodePtr> &inferred_nodes,
                          std::vector<NodePtr> &uninferred_nodes) {
  // NetOutput 本身不做计算，跟随父节点归属
  for (const auto &node : net_output_nodes) {
    if (ParentNodeInferred(node, inferred_nodes)) {
      GELOGD("NetOutput %s moved to inferred nodes.", node->GetName().c_str());
      inferred_nodes.push_back(node);
    } else {
      uninferred_nodes.push_back(node);
    }
  }
}

bool IsControlFlowNode(const NodePtr &node) {
  const char *type = node->GetTypePtr();
  return strcmp(type, "If") == 0 || strcmp(type, "Case") == 0 || strcmp(type, "While") == 0;
}

// 收集从 start 出发通过 blocked-only 路径可达的所有 blocked 节点（整段）。
// 通过不动点迭代过滤掉父节点不满足条件的节点，确保拉入后所有父节点都在 inferred 中。
// 最终检查：拉入段后必须至少解锁一个 deadend，否则无收益，返回空。
// max_chain_length: 允许的 blocked 链最大长度，超出时提前剪枝。
// 返回值：可拉入的 blocked 节点列表，空表示无可拉入段或无收益。
std::vector<NodePtr> CollectBlockedSegment(const NodePtr &start, const std::vector<NodePtr> &uninferred_nodes,
                                           const std::unordered_set<NodePtr> &deadend_set,
                                           int64_t max_chain_length) {
  if (max_chain_length <= 0) { return {}; }
  std::unordered_set<NodePtr> segment;
  std::queue<NodePtr> q;
  q.push(start);
  while (!q.empty() && static_cast<int64_t>(segment.size()) < max_chain_length) {
    const auto node = q.front();
    q.pop();
    if (segment.count(node) > 0) { continue; }
    if (std::find(uninferred_nodes.begin(), uninferred_nodes.end(), node) == uninferred_nodes.end()) { continue; }
    if (deadend_set.count(node) > 0) { continue; }
    segment.insert(node);
    for (const auto &out_node : node->GetOutDataNodes()) {
      if (segment.count(out_node) == 0) { q.push(out_node); }
    }
  }
  // 不动点迭代：移除父节点不在 inferred 且不在 segment 中的节点
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto it = segment.begin(); it != segment.end();) {
      bool parents_ok = true;
      for (const auto &parent : (*it)->GetInDataNodes()) {
        if (std::find(uninferred_nodes.begin(), uninferred_nodes.end(), parent) != uninferred_nodes.end() &&
            segment.count(parent) == 0) {
          parents_ok = false;
          break;
        }
      }
      if (!parents_ok) {
        it = segment.erase(it);
        changed = true;
      } else {
        ++it;
      }
    }
  }
  // 收益检查：拉入段后必须至少解锁一个 deadend（所有父节点都在 inferred 或段内）
  bool unlocks_deadend = false;
  for (const auto &seg_node : segment) {
    for (const auto &out_node : seg_node->GetOutDataNodes()) {
      if (deadend_set.count(out_node) == 0) { continue; }
      bool all_parents_ready = true;
      for (const auto &parent : out_node->GetInDataNodes()) {
        if (std::find(uninferred_nodes.begin(), uninferred_nodes.end(), parent) != uninferred_nodes.end() &&
            segment.count(parent) == 0) {
          all_parents_ready = false;
          break;
        }
      }
      if (all_parents_ready) {
        unlocks_deadend = true;
        break;
      }
    }
    if (unlocks_deadend) { break; }
  }
  if (!unlocks_deadend) { return {}; }
  return std::vector<NodePtr>(segment.begin(), segment.end());
}

// ============================================================================
// PropagateDeadendAndPullBlocked — 将 uninferred 节点尽可能合并到当前 EP，减少 EP 数量
// ============================================================================
//
// 背景：JIT 增量编译的"剥洋葱"模型
//   GE JIT 每轮对图做符号推导，将已推导成功的节点切为 sliced_graph（EP），
//   未推导的留在 remaining_graph 等待下一轮。每多一个 EP 就多一次编译-执行往返。
//   因此目标是让每轮尽可能多地拉入节点，减少 EP 数量。
//
// 两类 uninferred 节点
//   deadend 节点：无论多少轮、无论上游给什么符号，永远无法推导成功。
//                例如无 kernel 注册且所有输出 shape 未知的自定义算子。
//                这类节点留在 uninferred 中毫无意义，应当无条件拉入当前 EP。
//                （由 deadend_set 标识，在分类阶段通过 WillBeDeadendAfterSplit 预计算）
//
//   blocked 节点：本可以推导成功，但因上游 deadend 节点阻断了符号传播而暂时失败。
//                 例如 Abs 算子有推导内核，但其输入来自 deadend 节点导致缺少符号。
//                 拉入当前 EP 的代价是失去符号优化机会（微秒级），
//                 收益是可能解锁下游 deadend 节点，减少 EP 数。
//
// 段（Segment）模型
//   uninferred 节点按 "blocked 链 + deadend 链" 分成独立的段：
//     inferred: op1 → op2 → ... → opN
//     uninferred: b1→b2→b3→d1 | b4→b5→d2→d3→d4 | b6→b7→...
//                 ── 段 1 ──   ──── 段 2 ──────   ── 段 3 ──
//   每段独立评估，不跨段累计。Phase B 一次拉入整段 blocked 节点，
//   随后 Phase A 级联传播该段下游的 deadend 节点。
//
// 切片比例约束
//   每段 blocked 链长度不得超过 inferred 有效节点数的 1/kMinInferredRatio。
//   即：blocked_chain_length <= effective_inferred / kMinInferredRatio
//   目的是避免拉入过多 blocked 节点导致切出的 EP 太小、失去符号优化收益。
//   effective_inferred 在传播前固定，传播过程中不变化。
//
// 算法：Phase A（deadend 传播） + Phase B（blocked 整段拉入）交替迭代直到收敛
//
//   max_chain_length = CountEffectiveNodes(infered) / kMinInferredRatio
//
//   while (本轮有变化):
//     遍历 uninferred_nodes（拓扑序）:
//
//       Phase A — deadend 无条件传播
//         如果 node 是 deadend 且所有父节点已在 inferred 中 → 拉入
//         deadend 之间级联传播（拓扑序保证先访问的 deadend 先被拉入）。
//
//       Phase B — blocked 整段拉入（切片比例约束）
//         如果 node 不是 deadend 且不是控制流节点:
//           CollectBlockedSegment: 收集从 node 出发通过 blocked-only 路径
//           可达的所有 blocked 节点，通过不动点迭代确保段内所有节点的
//           父节点都在 inferred 或段内。
//           如果段大小 <= max_chain_length → 整段拉入 inferred
//           下一轮 Phase A 自动级联传播段下游的 deadend。
//
// 复杂度
//   - uninferred_nodes 远小于全图（大部分节点已推导成功）
//   - deadend_set 为 unordered_set，O(1) 查表
//   - CollectBlockedSegment 使用 BFS + 不动点迭代，受 max_chain_length 剪枝
//   - 每轮遍历 O(|uninferred|)，通常 1-3 轮收敛

size_t CountEffectiveNodes(const std::vector<NodePtr> &inferred_nodes) {
  size_t count = 0;
  for (const auto &node : inferred_nodes) {
    const auto &type = node->GetType();
    if (!OpTypeUtils::IsGraphInputNode(type) && !OpTypeUtils::IsGraphOutputNode(type)) {
      count++;
    }
  }
  return count;
}

void PropagateDeadendAndPullBlocked(std::vector<NodePtr> &uninferred_nodes,
                                    std::vector<NodePtr> &inferred_nodes,
                                    const std::unordered_set<NodePtr> &deadend_set) {
  constexpr int64_t kMinInferredRatio = 10;
  const int64_t max_chain_length = static_cast<int64_t>(CountEffectiveNodes(inferred_nodes)) / kMinInferredRatio;
  while (true) {
    bool changed = false;
    for (auto it = uninferred_nodes.begin(); it != uninferred_nodes.end();) {
      auto &node = *it;
      if (IsControlFlowNode(node) || !ParentNodeInferred(node, inferred_nodes)) { ++it; continue; }

      // Phase A: deadend 无条件传播（级联传播）
      if (deadend_set.count(node) > 0) {
        GELOGD("[%s][%s] is deadend, moved to inferred nodes.", node->GetNamePtr(), node->GetTypePtr());
        inferred_nodes.push_back(node);
        it = uninferred_nodes.erase(it);
        changed = true;
        continue;
      }

      // Phase B: blocked 整段拉入（切片比例约束）
      const auto segment = CollectBlockedSegment(node, uninferred_nodes, deadend_set, max_chain_length);
      if (!segment.empty()) {
        std::unordered_set<NodePtr> segment_set(segment.begin(), segment.end());
        GELOGI("[%s][%s] blocked segment pulled to inferred, %" PRIu64 " blocked nodes in segment.",
               node->GetNamePtr(), node->GetTypePtr(), static_cast<uint64_t>(segment.size()));
        for (auto seg_it = uninferred_nodes.begin(); seg_it != uninferred_nodes.end();) {
          if (segment_set.count(*seg_it) > 0) {
            inferred_nodes.push_back(*seg_it);
            seg_it = uninferred_nodes.erase(seg_it);
          } else {
            ++seg_it;
          }
        }
        changed = true;
        it = uninferred_nodes.begin();
        continue;
      }
      ++it;
    }
    if (!changed) { break; }
  }
}
}  // namespace

Status JitInferUtils::InferSymbolForGraph(const ComputeGraphPtr &graph, const std::vector<GeTensor> &inputs,
                                          std::vector<NodePtr> &inferred_nodes) {
  GE_ASSERT_SUCCESS(PrepareBeforeInferSymbol(graph, inputs));
  GE_ASSERT_SUCCESS(InferGraphAndGetInferredNodes(graph, inputs, inferred_nodes));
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
                                                    std::vector<NodePtr> &inferred_nodes) {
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
  std::vector<NodePtr> uninferred_nodes;
  std::unordered_set<NodePtr> deadend_set;
  std::vector<NodePtr> net_output_nodes;
  ClassifyNodes(graph, inferred_nodes, uninferred_nodes, deadend_set, net_output_nodes);

  PropagateDeadendAndPullBlocked(uninferred_nodes, inferred_nodes, deadend_set);

  AssignNetOutputNodes(net_output_nodes, inferred_nodes, uninferred_nodes);

  // 如果全是data/variable/const节点，清除vector
  ClearInferredNodesWithAllDataNodes(inferred_nodes);

  DeleteNodesWithoutParentNode(inferred_nodes);

  GELOGD("Infer node size: %zu", inferred_nodes.size());
  return SUCCESS;
}
}  // namespace ge