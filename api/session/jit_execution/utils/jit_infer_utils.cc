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
#include "graph/debug/ge_attr_define.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "opt_info/ge_opt_info.h"

#include <stdbool.h>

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
      GELOGD("[%s][%s] is added to un-inferred nodes.", node->GetNamePtr(), node->GetTypePtr());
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

static bool ParentNodeInfered(const NodePtr &node, std::vector<NodePtr> &infered_nodes) {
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

static void DeleteNodesWithoutParentNode(std::vector<NodePtr> &infered_nodes) {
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

static bool IsGapNode(const NodePtr &node, const std::vector<NodePtr> &infered_nodes) {
  if (std::find(infered_nodes.begin(), infered_nodes.end(), node) == infered_nodes.end()) {
    return false;
  }
  auto op_desc = node->GetOpDesc();
  if (op_desc == nullptr) {
    return false;
  }
  for (size_t i = 0; i < op_desc->GetAllOutputsDescPtr().size(); ++i) {
    if (op_desc->GetOutputDesc(i).GetAttrsGroup<SymbolicDescAttr>() != nullptr) {
      return false;
    }
  }
  return true;
}

static bool WillBeGapAfterSplit(const NodePtr &node, const std::vector<NodePtr> &infered_nodes) {
  auto op_desc = node->GetOpDesc();
  if (op_desc == nullptr) {
    return false;
  }

  // 检查1: 值依赖输入是否来自 gap 节点
  // IsInputDataDependency 是判断值依赖的唯一标准，与算子是否有注册内核无关
  auto space_registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
  if (space_registry != nullptr) {
    const auto *func = space_registry->GetOpImpl(op_desc->GetType().c_str());
    if (func != nullptr) {
      size_t invalid_index_num = 0UL;
      for (size_t i = 0UL; i < op_desc->GetAllInputsSize(); ++i) {
        auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(i));
        if (in_anchor == nullptr || in_anchor->GetPeerOutAnchor() == nullptr) {
          invalid_index_num++;
          continue;
        }

        size_t instance_index = i - invalid_index_num;
        size_t ir_index = 0;
        if (OpDescUtils::GetInputIrIndexByInstanceIndex(op_desc, instance_index, ir_index) != SUCCESS) {
          continue;
        }

        if (!func->IsInputDataDependency(ir_index)) {
          continue;
        }

        auto source_node = in_anchor->GetPeerOutAnchor()->GetOwnerNode();
        if (source_node == nullptr) {
          continue;
        }

        const auto &src_type = source_node->GetType();
        if (src_type == "Const" || src_type == "Constant") {
          continue;
        }

        if (IsGapNode(source_node, infered_nodes)) {
          GELOGD("[%s][%s] value-dep input[%zu] from gap node[%s], will be gap after split.",
                 node->GetName().c_str(), node->GetType().c_str(), instance_index,
                 source_node->GetName().c_str());
          return true;
        }
      }
    }
  }

  // 检查2: 无计算内核 + 无符号推导内核 + 所有输出OriginShape未知
  // 此类算子走 UseStaticShapeIfWeCan 兜底，OriginShape为{-2}时永远失败
  auto compute_kernel = SymbolicKernelFactory::GetInstance().Create(op_desc->GetType());
  bool has_compute = (compute_kernel != nullptr);

  auto infer_funcs = gert::OpImplInferSymbolShapeRegistry::GetInstance()
                         .GetOpImpl(op_desc->GetType().c_str());
  bool has_infer = (infer_funcs != nullptr && infer_funcs->infer_symbol_shape != nullptr);

  if (!has_compute && !has_infer) {
    bool all_unknown = true;
    for (size_t i = 0; i < op_desc->GetAllOutputsDescPtr().size(); ++i) {
      if (!op_desc->GetOutputDesc(i).GetOriginShape().IsUnknownShape()) {
        all_unknown = false;
        break;
      }
    }
    if (all_unknown) {
      GELOGD("[%s][%s] no kernel + all outputs unknown, will be gap after split.",
             node->GetName().c_str(), node->GetType().c_str());
      return true;
    }
  }

  return false;
}

// 将断图后依然无法推导的连续节点前向传播到infered_nodes中，
// 避免每轮递归只剥离一个gap节点的碎片化问题。
// GetDirectNode()按拓扑序返回节点，单次遍历即可完成连锁传播。
static void PropagateGapNodes(const ComputeGraphPtr &graph,
                              std::vector<NodePtr> &uninfered_nodes,
                              std::vector<NodePtr> &infered_nodes) {
  for (auto &node : graph->GetDirectNode()) {
    auto it = std::find(uninfered_nodes.begin(), uninfered_nodes.end(), node);
    if (it == uninfered_nodes.end()) {
      continue;
    }

    if (!ParentNodeInfered(node, infered_nodes)) {
      continue;
    }

    if (WillBeGapAfterSplit(node, infered_nodes)) {
      GELOGD("[%s][%s] is gap-dependent, moved to inferred nodes.",
             node->GetName().c_str(), node->GetType().c_str());
      infered_nodes.push_back(node);
      uninfered_nodes.erase(it);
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
  for (auto &node : graph->GetDirectNode()) {
    if (IsUnInferredNode(node)) {
      uninfered_nodes.push_back(node);
    } else {
      infered_nodes.push_back(node);
    }
  }

  PropagateGapNodes(graph, uninfered_nodes, infered_nodes);

  // NetOutput 作为图的输出节点，本身不做计算，只要其父节点已归入 infered 就应当跟随归入。
  // 传播前只有一个 NetOutput 的情况也由此覆盖，无需单独处理。
  for (auto it = uninfered_nodes.begin(); it != uninfered_nodes.end();) {
    if ((*it)->GetType() == "NetOutput" && ParentNodeInfered(*it, infered_nodes)) {
      GELOGD("NetOutput %s moved to inferred nodes.", (*it)->GetName().c_str());
      infered_nodes.push_back(*it);
      it = uninfered_nodes.erase(it);
    } else {
      ++it;
    }
  }

  // 如果全是data/variable/const节点，清除vector
  ClearInferedNodesWithAllDataNodes(infered_nodes);

  DeleteNodesWithoutParentNode(infered_nodes);

  GELOGD("Infer node size: %d", infered_nodes.size());
  return SUCCESS;
}
}  // namespace ge