/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_log.h"
#include "graph/build/dag/dag_stream_divide.h"
#include "graph/build/dag/dag_stream_merger.h"
#include "graph/build/dag/dag_weighted_stream_merger.h"
#include <algorithm>
#include <map>
#include <queue>
#include <set>
#include <vector>

namespace minidag {
namespace {
constexpr double maxStreamRollbackThreashold = 0.1;    // 最大流回退到cv/单流状态的阈值
constexpr double mergeStreamRollbackThreashold = 0.5;  // 合并流回退到cv/单流状态的阈值
constexpr int32_t kDefaultMaxPhysicalStreams = 8;

bool IsAicOp(std::shared_ptr<DAGNode> node) {
  if (node->GetSerialFlag() == "aic_node") {
    return true;
  } else {
    return false;
  }
}

void BuildNodeIdMaps(DAGGraph &graph,
                      std::map<int32_t, std::shared_ptr<DAGNode>> &id_to_node,
                      std::map<std::shared_ptr<DAGNode>, int32_t> &node_to_id) {
  auto all_nodes = graph.GetAllNodes();
  int32_t id = 1;
  // 构建所有非aic节点的id和node间的map关系
  for (auto &node : all_nodes) {
    if (IsAicOp(node)) {
      continue;
    }
    id_to_node[id] = node;
    node_to_id[node] = id++;
  }
}

// 提取算子非aic输出
std::set<std::shared_ptr<DAGNode>> ExtractNonAicNodeOutputs(std::shared_ptr<DAGNode> node) {
  std::set<std::shared_ptr<DAGNode>> non_aic_outputs;
  std::queue<std::shared_ptr<DAGNode>> Q;
  // 首先，将该算子的所有输出节点加入队列
  for (auto output : node->GetOutputNodes()) {
    Q.push(output);
  }
  // 每次从队列中取出一个输出节点，若该输出节点不是aic，则加入到结果中，否则将该输出节点的输出节点加入队列。
  // 如此迭代，直到队列为空。
  while (!Q.empty()) {
    auto head = Q.front();
    Q.pop();
    if (IsAicOp(head)) {
      for (auto head_output : head->GetOutputNodes()) {
        Q.push(head_output);
      }
    } else {
      non_aic_outputs.insert(head);
    }
  }
  return non_aic_outputs;
}

void BuildHopcroftKarpGraph(const std::map<std::shared_ptr<DAGNode>, int32_t> &node_to_id,
                             HopcroftKarp &hk, int32_t node_num) {
  for (const auto &entry : node_to_id) {
    const auto &src = entry.first;
    int32_t u = entry.second;
    for (const auto &dst : ExtractNonAicNodeOutputs(src)) {
      auto it = node_to_id.find(dst);
      if (it != node_to_id.end()) {
        int32_t v = it->second;
        hk.AddEdge(u, v + node_num, 1);
      }
    }
  }
}

std::vector<std::vector<int32_t>> ConvertRoutesToTopoIndexRoutes(
    DAGGraph &graph,
    const std::vector<std::vector<int32_t>> &routes,
    const std::map<int32_t, std::shared_ptr<DAGNode>> &id_to_node) {
  auto topo_nodes = graph.GetAllNodes();
  std::stable_sort(topo_nodes.begin(), topo_nodes.end(),
      [](const std::shared_ptr<DAGNode> &lhs, const std::shared_ptr<DAGNode> &rhs) {
        return lhs->GetTopoId() < rhs->GetTopoId();
      });
  std::map<std::shared_ptr<DAGNode>, int32_t> node_to_topo_index;
  for (size_t idx = 0UL; idx < topo_nodes.size(); ++idx) {
    node_to_topo_index[topo_nodes[idx]] = static_cast<int32_t>(idx);
  }

  std::vector<std::vector<int32_t>> index_routes;
  for (auto &route : routes) {
    std::vector<int32_t> converted_route;
    for (auto &node_id : route) {
      auto it = id_to_node.find(node_id);
      if (it == id_to_node.end()) {
        MINIDAG_LOG_WARN("Route node id %d is not found when converting route.", node_id);
        continue;
      }
      auto topo_iter = node_to_topo_index.find(it->second);
      if (topo_iter == node_to_topo_index.end()) {
        MINIDAG_LOG_WARN("Route node id %d is not found in topo nodes when converting route.", node_id);
        continue;
      }
      converted_route.push_back(topo_iter->second);
    }
    index_routes.push_back(converted_route);
  }
  return index_routes;
}

// 所有aic节点设置为同一stream
void AssignAicStreamIds(DAGGraph &graph, int64_t stream_id) {
  auto all_nodes = graph.GetAllNodes();
  MINIDAG_LOG_INFO("aic node set as %ld.", stream_id);
  for (auto &node : all_nodes) {
    if (IsAicOp(node)) {
      node->SetStreamId(stream_id);
    }
  }
}

void AssignStreamIds(const std::vector<std::vector<int32_t>> &routes,
                     const std::vector<int32_t> &logical_to_physical,
                     const std::map<int32_t, std::shared_ptr<DAGNode>> &id_to_node,
                     StreamAllocConfig &config) {
  for (size_t logical_stream_idx = 0; logical_stream_idx < routes.size(); ++logical_stream_idx) {
    int32_t physical_stream_idx = logical_to_physical[logical_stream_idx];
    int64_t new_stream_id = config.base_stream_id + physical_stream_idx;

    std::string node_ids_str;
    for (const auto node_id : routes[logical_stream_idx]) {
      auto it = id_to_node.find(node_id);
      if (it != id_to_node.end()) {
        const auto &node = it->second;
        node_ids_str += (std::to_string(node->GetTopoId()) + " ");
        node->SetStreamId(new_stream_id);
      }
    }
    MINIDAG_LOG_DEBUG("logical stream %zu merged to physical stream %d, set as %ld, nodes: %s",
           logical_stream_idx, physical_stream_idx, new_stream_id, node_ids_str.c_str());
  }

  int32_t max_stream = 0;
  for (const auto stream : logical_to_physical) {
    max_stream = std::max(max_stream, stream + 1);
  }
  config.required_streams = max_stream;
}
}  // namespace

void DagStreamAllocator::ByPathCover(DAGGraph &graph, StreamAllocConfig &config) {
  MINIDAG_LOG_INFO("ByPathCover start: graph=%s, nodes=%zu, max_stream_id=%ld, base_stream_id=%ld",
                   graph.GetName().c_str(), graph.GetNodeCount(),
                   config.max_stream_id, config.base_stream_id);

  auto all_nodes = graph.GetAllNodes();
  // int32_t node_num = static_cast<int32_t>(all_nodes.size());

  std::map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
  std::map<std::shared_ptr<DAGNode>, int32_t> node_to_id;
  BuildNodeIdMaps(graph, id_to_node, node_to_id);
  
  int32_t non_aic_node_num = (int32_t)id_to_node.size();
  if (non_aic_node_num == 0) {
    if (all_nodes.empty()) {
      config.required_streams = 0;
      MINIDAG_LOG_INFO("ByPathCover found empty graph, no stream is required.");
      return;
    }
    AssignAicStreamIds(graph, config.base_stream_id);
    config.required_streams = 0;
    MINIDAG_LOG_INFO("ByPathCover found no non-aic nodes, assign aic nodes to stream %ld.", config.base_stream_id);
    return;
  }
  HopcroftKarp hk(non_aic_node_num);
  BuildHopcroftKarpGraph(node_to_id, hk, non_aic_node_num);

  hk.MinStreamCover();
  auto routes = hk.GetRoutes();
  MINIDAG_LOG_INFO("max streams num: %d", (int32_t)routes.size());
  int32_t max_route_node_num = 0;
  int32_t stream_idx = 0;
  for (auto &route : routes) {
    int32_t lenth = (int32_t)route.size();
    MINIDAG_LOG_INFO("stream %d node num: %d", stream_idx++, lenth);
    if (lenth > max_route_node_num) {
      max_route_node_num = (int32_t)route.size();
    }
  }
  double ratio = (double)max_route_node_num / non_aic_node_num;
  MINIDAG_LOG_WARN("max stream node: %d, node num: %d, ratio: %lf.", max_route_node_num, non_aic_node_num, ratio);
  // if (ratio > maxStreamRollbackThreashold) {
  //   MINIDAG_LOG_WARN("Some stream nodes num exceed the threashold. Rollball to origin stream strategy.");
  //   return; 
  // }
  auto index_routes = ConvertRoutesToTopoIndexRoutes(graph, routes, id_to_node);

  std::vector<int32_t> logical_to_physical;
  const int32_t physical_stream_limit =
      (config.max_stream_id >= 0) ? static_cast<int32_t>(config.max_stream_id + 1) : kDefaultMaxPhysicalStreams;
  if (config.merge_strategy == StreamMergeStrategy::kWeightedLoadBalance) {
    if (config.runtime_json_path.empty()) {
      MINIDAG_LOG_ERROR("WeightedLoadBalance requires runtime_json_path, but it is empty.");
      return;
    }
    WeightedStreamMergeOptions options;
    options.runtime_json_path = config.runtime_json_path;
    options.physical_stream_limit = physical_stream_limit;
    options.allow_partial_routes = true;
    WeightedStreamMerger merger(options);
    if (merger.Merge(graph, index_routes, logical_to_physical) != graphStatus::SUCCESS) {
      MINIDAG_LOG_ERROR("WeightedStreamMerger failed, ByPathCover abort");
      return;
    }
  } else {
    StreamMergeOptions options;
    options.physical_stream_limit = physical_stream_limit;
    options.strategy = config.merge_strategy;
    options.allow_partial_routes = true;
    StreamMerger merger(options);
    if (merger.Merge(graph, index_routes, logical_to_physical) != graphStatus::SUCCESS) {
      MINIDAG_LOG_ERROR("StreamMerger failed, ByPathCover abort");
      return;
    }
  }
  if (logical_to_physical.size() != routes.size()) {
    MINIDAG_LOG_ERROR("Merged stream assignment size %zu does not match logical route size %zu, ByPathCover abort.",
                      logical_to_physical.size(), routes.size());
    return;
  }
  std::map<int32_t, int32_t> stream_node_nums;
  for (size_t logical_stream_idx = 0; logical_stream_idx < logical_to_physical.size(); ++logical_stream_idx) {
    const auto physical_stream_id = logical_to_physical[logical_stream_idx];
    const auto stream_node_num = static_cast<int32_t>(routes[logical_stream_idx].size());
    if (stream_node_nums.count(physical_stream_id) > 0) {
      stream_node_nums[physical_stream_id] += stream_node_num;
    } else {
      stream_node_nums[physical_stream_id] = stream_node_num;
    }
  }
  for (auto pair : stream_node_nums) {
    MINIDAG_LOG_INFO("merged stream %d node num: %d", pair.first, pair.second);
  }
  int32_t max_merge_stream_node_num = 0;
  for (auto &num : stream_node_nums) {
    if (num.second > max_merge_stream_node_num) {
      max_merge_stream_node_num = num.second;
    }
  }
  ratio = (double)max_merge_stream_node_num / non_aic_node_num;
  MINIDAG_LOG_WARN("max merge stream node: %d, node num: %d, ratio: %lf.", max_merge_stream_node_num, non_aic_node_num, ratio);
  // if (ratio > mergeStreamRollbackThreashold) {
  //   MINIDAG_LOG_WARN("Some merged stream nodes num exceed the threashold. Rollball to origin stream strategy.");
  //   return;
  // }
  AssignAicStreamIds(graph, config.base_stream_id);
  config.base_stream_id++;
  AssignStreamIds(routes, logical_to_physical, id_to_node, config);
  MINIDAG_LOG_INFO("cv logical stream num:%zu, merged physical stream num:%ld",
         routes.size(), config.required_streams);
}
}  // namespace minidag
