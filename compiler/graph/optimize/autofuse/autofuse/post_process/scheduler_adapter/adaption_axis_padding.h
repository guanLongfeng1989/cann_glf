/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_AXIS_PADDING_H
#define AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_AXIS_PADDING_H
#include "common/checker.h"
#include "post_process/post_process_util.h"

namespace ge {
namespace asc_adapt {

inline Status PadNodeAxisByTransposeInfo(AscGraph &asc_graph, const NodePtr &node,
                                         const std::vector<std::pair<int64_t, int64_t>> &transpose_info) {
  TensorAttrInfo graph_attr;
  GE_ASSERT_SUCCESS(BackendUtils::GetGraphAttrInfo(asc_graph, graph_attr));

  std::unordered_map<int64_t, size_t> sched_axis_to_pos;
  for (size_t i = 0U; i < graph_attr.axis.size(); ++i) {
    sched_axis_to_pos[graph_attr.axis[i]] = i;
  }

  std::unordered_set<int64_t> swapped_axis_ids;
  for (const auto &swap_pair : transpose_info) {
    swapped_axis_ids.insert(swap_pair.first);
    swapped_axis_ids.insert(swap_pair.second);
  }

  const auto &op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  for (size_t out_idx = 0U; out_idx < node->GetAllOutDataAnchorsSize(); ++out_idx) {
    const auto output_tensor_desc = op_desc->MutableOutputDesc(out_idx);
    GE_ASSERT_NOTNULL(output_tensor_desc);
    auto tensor_attr = output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
    GE_ASSERT_NOTNULL(tensor_attr);

    std::vector<size_t> dummy_indices;
    for (size_t i = 0U; i < tensor_attr->axis.size(); ++i) {
      int64_t cur_axis_id = tensor_attr->axis[i];
      if (swapped_axis_ids.find(cur_axis_id) == swapped_axis_ids.end()) {
        continue;
      }
      auto it = sched_axis_to_pos.find(cur_axis_id);
      if (it == sched_axis_to_pos.end()) {
        GELOGW("axis id %" PRId64 " in node %s(%s) not found in sched_axis, skip.",
               cur_axis_id, node->GetName().c_str(), node->GetType().c_str());
        continue;
      }
      if (i != it->second) {
        GELOGI("node %s(%s) axis %" PRId64 " at pos %zu should be at pos %zu (sched_axis), mark as dummy.",
               node->GetName().c_str(), node->GetType().c_str(), cur_axis_id, i, it->second);
        dummy_indices.push_back(i);
      }
    }

    if (dummy_indices.empty()) {
      continue;
    }

    for (const auto idx : dummy_indices) {
      tensor_attr->repeats[idx] = kSymbolOne;
      tensor_attr->strides[idx] = kSymbolZero;
    }

    if ((node->GetType() != kLoadType) && (node->GetType() != kGatherType)) {
      const auto axis_size = tensor_attr->strides.size();
      GE_ASSERT_TRUE(axis_size > 0U);
      tensor_attr->strides[axis_size - 1U] = kSymbolOne;
      for (size_t i = axis_size - 1U; i > 0U; i--) {
        tensor_attr->strides[i - 1U] = tensor_attr->strides[i] * tensor_attr->repeats[i];
      }
      for (const auto idx : dummy_indices) {
        tensor_attr->strides[idx] = kSymbolZero;
      }
    }

    GELOGI("after axis padding: node %s(%s), axis:%s, repeats:%s, strides:%s.",
           node->GetName().c_str(), node->GetType().c_str(),
           AutofuseUtils::VectorToStr(tensor_attr->axis).c_str(),
           AutofuseUtils::VectorToStr(tensor_attr->repeats).c_str(),
           AutofuseUtils::VectorToStr(tensor_attr->strides).c_str());
  }
  return SUCCESS;
}

inline Status AxisPaddingPro(AscGraph &asc_graph, [[maybe_unused]] const NodePtr &asc_node) {
  if (BackendUtils::IsCubeAscNode(asc_node)) {
    GELOGI("graph %s fuse type is cube, don't need axis padding.", asc_graph.GetName().c_str());
    return SUCCESS;
  }

  auto autofuse_attr = BackendUtils::GetNodeAutoFuseAttr(asc_node);
  GE_ASSERT_NOTNULL(autofuse_attr);
  if (autofuse_attr->HasFuseType(loop::FuseType::kTranspose)) {
    GELOGI("graph %s fuse type has transpose, skip axis padding (handled by TransposeBackward).",
           asc_graph.GetName().c_str());
    return SUCCESS;
  }
  if (autofuse_attr->HasFuseType(loop::FuseType::kConcat)) {
    GELOGI("graph %s fuse type is concat, skip axis padding.", asc_graph.GetName().c_str());
    return SUCCESS;
  }

  std::vector<std::pair<int64_t, int64_t>> all_transpose_info;
  for (const auto &node : asc_graph.GetAllNodes()) {
    if (node->GetType() != kLoadType) {
      continue;
    }
    NodePtr peer_out_node;
    GE_ASSERT_SUCCESS(asc_adapt::GetPeerOutNode(node, peer_out_node, 0));
    if (peer_out_node->GetType() == kScalarType) {
      continue;
    }
    ViewOpAttrInfo attr_info;
    GE_ASSERT_SUCCESS(BackendUtils::BackSteppingViewOp(peer_out_node, node, attr_info));
    if (!attr_info.transpose_info.empty()) {
      GELOGI("graph %s load %s has implicit transpose_info with %zu swaps.",
             asc_graph.GetName().c_str(), node->GetName().c_str(), attr_info.transpose_info.size());
      for (const auto &swap : attr_info.transpose_info) {
        all_transpose_info.push_back(swap);
      }
    }
  }

  if (all_transpose_info.empty()) {
    GELOGI("graph %s no implicit transpose detected, no axis padding needed.", asc_graph.GetName().c_str());
    return SUCCESS;
  }

  std::vector<std::pair<int64_t, int64_t>> unique_transpose_info;
  for (const auto &swap : all_transpose_info) {
    bool is_dup = false;
    for (const auto &existing : unique_transpose_info) {
      if ((swap.first == existing.first && swap.second == existing.second) ||
          (swap.first == existing.second && swap.second == existing.first)) {
        is_dup = true;
        break;
      }
    }
    if (!is_dup) {
      unique_transpose_info.push_back(swap);
    }
  }
  all_transpose_info = unique_transpose_info;

  GELOGI("graph %s detected %zu unique implicit transpose swaps, start axis padding for all nodes.",
         asc_graph.GetName().c_str(), all_transpose_info.size());

  for (const auto &node : asc_graph.GetAllNodes()) {
    if (node->GetType() == kDataType || node->GetType() == kScalarType ||
        node->GetType() == kOutputType || node->GetType() == kNetOutputType) {
      continue;
    }
    if (node->GetType() == kLoadType || node->GetType() == kGatherType) {
      continue;
    }
    GE_ASSERT_SUCCESS(PadNodeAxisByTransposeInfo(asc_graph, node, all_transpose_info));
  }

  asc_adapt::TopologicalSorting(AscGraphUtils::GetComputeGraph(asc_graph));
  return SUCCESS;
}

inline Status AxisPadding(const ComputeGraphPtr &graph) {
  GE_ASSERT_SUCCESS(ProcessAscBackendNodes(graph, AxisPaddingPro, "axis_padding"));
  return SUCCESS;
}
}  // namespace asc_adapt
}  // namespace ge
#endif  // AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_AXIS_PADDING_H