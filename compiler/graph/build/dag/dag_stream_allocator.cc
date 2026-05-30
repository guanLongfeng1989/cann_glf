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
#include <utility>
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

std::vector<std::vector<int32_t>> ConvertRoutesToIndexRoutes(
    const std::vector<std::vector<int32_t>> &routes) {
  std::vector<std::vector<int32_t>> index_routes;
  for (auto &route : routes) {
    std::vector<int32_t> converted_route;
    for (auto &node_id : route) {
      converted_route.push_back(node_id - 1);
    }
    index_routes.push_back(converted_route);
  }
  return index_routes;
}

std::shared_ptr<DAGGraph> BuildNonAicGraph(
    DAGGraph &graph,
    const std::map<int32_t, std::shared_ptr<DAGNode>> &id_to_node,
    const std::map<std::shared_ptr<DAGNode>, int32_t> &node_to_id,
    std::map<int32_t, std::shared_ptr<DAGNode>> &id_to_merge_node,
    std::map<std::shared_ptr<DAGNode>, int32_t> &merge_node_to_id) {
  auto merge_graph = std::make_shared<DAGGraph>(graph.GetName() + "_non_aic");
  if (merge_graph == nullptr) {
    MINIDAG_LOG_ERROR("Create non-aic graph failed.");
    return nullptr;
  }

  for (const auto &id_and_node : id_to_node) {
    const auto node_id = id_and_node.first;
    const auto &origin_node = id_and_node.second;
    auto merge_node = merge_graph->AddNode(origin_node->GetName(), origin_node->GetType());
    if (merge_node == nullptr) {
      MINIDAG_LOG_ERROR("Add node %s to non-aic graph failed.", origin_node->GetName().c_str());
      return nullptr;
    }
    merge_node->SetTopoId(static_cast<int64_t>(node_id - 1));
    merge_node->SetCost(origin_node->GetCost());
    id_to_merge_node[node_id] = merge_node;
    merge_node_to_id[merge_node] = node_id;
  }

  std::set<std::pair<int32_t, int32_t>> added_edges;
  for (const auto &id_and_node : id_to_node) {
    const auto src_id = id_and_node.first;
    const auto &src_origin_node = id_and_node.second;
    const auto src_merge_node = id_to_merge_node[src_id];
    for (const auto &dst_origin_node : ExtractNonAicNodeOutputs(src_origin_node)) {
      const auto dst_iter = node_to_id.find(dst_origin_node);
      if (dst_iter == node_to_id.end()) {
        continue;
      }
      const auto dst_id = dst_iter->second;
      if (src_id == dst_id) {
        continue;
      }
      if (!added_edges.emplace(src_id, dst_id).second) {
        continue;
      }
      auto ret = merge_graph->AddEdge(src_merge_node, 0, id_to_merge_node[dst_id], 0);
      if (ret != graphStatus::SUCCESS) {
        MINIDAG_LOG_ERROR("Add edge %d -> %d to non-aic graph failed.", src_id, dst_id);
        return nullptr;
      }
    }
  }
  return merge_graph;
}

// 所有aic节点设置为同一stream
void AssignAicStreamIds(DAGGraph &graph, int64_t stream_id) {
  auto all_nodes = graph.GetAllNodes();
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

void AssignStreamIdsAndAic(const std::vector<std::vector<int32_t>> &routes,
                     const std::vector<int32_t> &logical_to_physical,
                     const std::map<int32_t, std::shared_ptr<DAGNode>> &id_to_node,
                     StreamAllocConfig &config) {
  int64_t aic_single_stream_id = config.base_stream_id + config.max_stream_id + 1;
  int32_t aic_stream_used = 0;
  MINIDAG_LOG_INFO("base stream: %ld, max stream id: %ld, aic stream id: %ld",
                    config.base_stream_id, config.max_stream_id, aic_single_stream_id);
  for (size_t logical_stream_idx = 0; logical_stream_idx < routes.size(); ++logical_stream_idx) {
    int32_t physical_stream_idx = logical_to_physical[logical_stream_idx];
    int64_t new_stream_id = config.base_stream_id + physical_stream_idx;

    std::string node_ids_str;
    for (const auto node_id : routes[logical_stream_idx]) {
      auto it = id_to_node.find(node_id);
      if (it != id_to_node.end()) {
        const auto &node = it->second;
        node_ids_str += (std::to_string(node->GetTopoId()) + " ");
        // aic节点全部放到一条流中，其余节点按照合并结果设置
        if (node->GetSerialFlag() == "aic_node") {
          node->SetStreamId(aic_single_stream_id);
          aic_stream_used = 1;
        } else {
          node->SetStreamId(new_stream_id);
        }
      }
    }
    MINIDAG_LOG_INFO("logical stream %zu merged to physical stream %d, set as %ld, nodes: %s",
           logical_stream_idx, physical_stream_idx, new_stream_id, node_ids_str.c_str());
  }

  int32_t max_stream = 0;
  for (const auto stream : logical_to_physical) {
    max_stream = std::max(max_stream, stream + 1);
  }
  config.required_streams = max_stream + aic_stream_used;
  MINIDAG_LOG_INFO("merge required streams: %d", config.required_streams);
}

}  // namespace

void DagStreamAllocator::ByPathCoverSetAicBeforeMerge(DAGGraph &graph, StreamAllocConfig &config) {
  MINIDAG_LOG_INFO("ByPathCoverSetAicBeforeMerge start: graph=%s, nodes=%zu, max_stream_id=%ld, base_stream_id=%ld",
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
  std::map<int32_t, std::shared_ptr<DAGNode>> id_to_merge_node;
  std::map<std::shared_ptr<DAGNode>, int32_t> merge_node_to_id;
  auto merge_graph = BuildNonAicGraph(graph, id_to_node, node_to_id, id_to_merge_node, merge_node_to_id);
  if (merge_graph == nullptr) {
    MINIDAG_LOG_ERROR("Build non-aic graph failed, ByPathCover abort.");
    return;
  }
  MINIDAG_LOG_INFO("Build non-aic graph done: nodes=%zu, edges=%zu.",
                   merge_graph->GetNodeCount(), merge_graph->GetEdgeCount());

  HopcroftKarp hk(non_aic_node_num);
  BuildHopcroftKarpGraph(merge_node_to_id, hk, non_aic_node_num);

  hk.MinStreamCover();
  auto routes = hk.GetRoutes();
  int32_t max_route_node_num = 0;
  for (auto &route : routes) {
    if ((int32_t)route.size() > max_route_node_num) {
      max_route_node_num = (int32_t)route.size();
    }
  }
  double ratio = (double)max_route_node_num / non_aic_node_num;
  MINIDAG_LOG_WARN("max stream node: %d, node num: %d, ratio: %lf.", max_route_node_num, non_aic_node_num, ratio);
  // if (ratio > maxStreamRollbackThreashold) {
  //   MINIDAG_LOG_WARN("Some stream nodes num exceed the threashold. Rollball to origin stream strategy.");
  //   return; 
  // }
  auto index_routes = ConvertRoutesToIndexRoutes(routes);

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
    WeightedStreamMerger merger(options);
    if (merger.Merge(*merge_graph, index_routes, logical_to_physical) != graphStatus::SUCCESS) {
      MINIDAG_LOG_ERROR("WeightedStreamMerger failed, ByPathCover abort");
      return;
    }
  } else {
    StreamMergeOptions options;
    options.physical_stream_limit = physical_stream_limit;
    options.strategy = config.merge_strategy;
    StreamMerger merger(options);
    if (merger.Merge(*merge_graph, index_routes, logical_to_physical) != graphStatus::SUCCESS) {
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

void DagStreamAllocator::ByPathCoverSetAicAfterMerge(DAGGraph& graph, StreamAllocConfig& config) {
  MINIDAG_LOG_INFO("ByPathCoverSetAicAfterMerge start: graph=%s, nodes=%zu, max_stream_id=%ld, base_stream_id=%ld",
                   graph.GetName().c_str(), graph.GetNodeCount(),
                   config.max_stream_id, config.base_stream_id);

  auto all_nodes = graph.GetAllNodes();
  int32_t node_num = static_cast<int32_t>(all_nodes.size());

  std::map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
  std::map<std::shared_ptr<DAGNode>, int32_t> node_to_id;
  BuildNodeIdMaps(graph, id_to_node, node_to_id);

  HopcroftKarp hk(node_num);
  BuildHopcroftKarpGraph(node_to_id, hk, node_num);

  hk.MinStreamCover();
  auto routes = hk.GetRoutes();
  int32_t max_route_node_num = 0;
  for (auto &route : routes) {
    if ((int32_t)route.size() > max_route_node_num) {
      max_route_node_num = (int32_t)route.size();
    }
  }
  double ratio = (double)max_route_node_num / node_num;
  MINIDAG_LOG_WARN("max stream node: %d, node num: %d, ratio: %lf.", max_route_node_num, node_num, ratio);
  if (ratio > maxStreamRollbackThreashold) {
    MINIDAG_LOG_WARN("Some stream nodes num exceed the threashold. Rollball to origin stream strategy.");
    //return; 
  }
  auto index_routes = ConvertRoutesToIndexRoutes(routes);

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
    WeightedStreamMerger merger(options);
    if (merger.Merge(graph, index_routes, logical_to_physical) != graphStatus::SUCCESS) {
      MINIDAG_LOG_ERROR("WeightedStreamMerger failed, ByPathCover abort");
      return;
    }
  } else {
    StreamMergeOptions options;
    options.physical_stream_limit = physical_stream_limit;
    options.strategy = config.merge_strategy;
    StreamMerger merger(options);
    if (merger.Merge(graph, index_routes, logical_to_physical) != graphStatus::SUCCESS) {
      MINIDAG_LOG_ERROR("StreamMerger failed, ByPathCover abort");
      return;
    }
  }
  std::map<int32_t, int32_t> stream_node_nums;
  for (auto stream_id : logical_to_physical) {
    int32_t stream_node_num = (int32_t)routes[stream_id].size();
    if (stream_node_nums.count(stream_id) > 0) {
      stream_node_nums[stream_id] += stream_node_num;
    } else {
      stream_node_nums[stream_id] = 0;
    }
  }
  int32_t max_merge_stream_node_num = 0;
  for (auto &num : stream_node_nums) {
    if (num.second > max_merge_stream_node_num) {
      max_merge_stream_node_num = num.second;
    }
  }
  ratio = (double)max_merge_stream_node_num / node_num;
  MINIDAG_LOG_WARN("max merge stream node: %d, node num: %d, ratio: %lf.", max_merge_stream_node_num, node_num, ratio);
  if (ratio > mergeStreamRollbackThreashold) {
    MINIDAG_LOG_WARN("Some merged stream nodes num exceed the threashold. Rollball to origin stream strategy.");
    //return;
  }
  AssignStreamIdsAndAic(routes, logical_to_physical, id_to_node, config);
  MINIDAG_LOG_INFO("cv logical stream num:%zu, merged physical stream num:%ld",
         routes.size(), config.required_streams);
}

void DagStreamAllocator::ByPathCover(DAGGraph& graph, StreamAllocConfig& config) {
  MINIDAG_LOG_INFO("ByPathCover start: graph=%s, nodes=%zu, max_stream_id=%ld, base_stream_id=%ld",
                   graph.GetName().c_str(), graph.GetNodeCount(),
                   config.max_stream_id, config.base_stream_id);

  auto all_nodes = graph.GetAllNodes();
  int32_t node_num = static_cast<int32_t>(all_nodes.size());

  std::map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
  std::map<std::shared_ptr<DAGNode>, int32_t> node_to_id;
  BuildNodeIdMaps(graph, id_to_node, node_to_id);

  HopcroftKarp hk(node_num);
  BuildHopcroftKarpGraph(node_to_id, hk, node_num);

  hk.MinStreamCover();
  auto routes = hk.GetRoutes();
  int32_t max_route_node_num = 0;
  for (auto &route : routes) {
    if ((int32_t)route.size() > max_route_node_num) {
      max_route_node_num = (int32_t)route.size();
    }
  }
  double ratio = (double)max_route_node_num / node_num;
  MINIDAG_LOG_WARN("max stream node: %d, node num: %d, ratio: %lf.", max_route_node_num, node_num, ratio);
  if (ratio > maxStreamRollbackThreashold) {
    MINIDAG_LOG_WARN("Some stream nodes num exceed the threashold. Rollball to origin stream strategy.");
    // return; 
  }
  auto index_routes = ConvertRoutesToIndexRoutes(routes);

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
    WeightedStreamMerger merger(options);
    if (merger.Merge(graph, index_routes, logical_to_physical) != graphStatus::SUCCESS) {
      MINIDAG_LOG_ERROR("WeightedStreamMerger failed, ByPathCover abort");
      return;
    }
  } else {
    StreamMergeOptions options;
    options.physical_stream_limit = physical_stream_limit;
    options.strategy = config.merge_strategy;
    StreamMerger merger(options);
    if (merger.Merge(graph, index_routes, logical_to_physical) != graphStatus::SUCCESS) {
      MINIDAG_LOG_ERROR("StreamMerger failed, ByPathCover abort");
      return;
    }
  }
  std::map<int32_t, int32_t> stream_node_nums;
  for (auto stream_id : logical_to_physical) {
    int32_t stream_node_num = (int32_t)routes[stream_id].size();
    if (stream_node_nums.count(stream_id) > 0) {
      stream_node_nums[stream_id] += stream_node_num;
    } else {
      stream_node_nums[stream_id] = 0;
    }
  }
  int32_t max_merge_stream_node_num = 0;
  for (auto &num : stream_node_nums) {
    if (num.second > max_merge_stream_node_num) {
      max_merge_stream_node_num = num.second;
    }
  }
  ratio = (double)max_merge_stream_node_num / node_num;
  MINIDAG_LOG_WARN("max merge stream node: %d, node num: %d, ratio: %lf.", max_merge_stream_node_num, node_num, ratio);
  if (ratio > mergeStreamRollbackThreashold) {
    MINIDAG_LOG_WARN("Some merged stream nodes num exceed the threashold. Rollball to origin stream strategy.");
    // return;
  }
  AssignStreamIds(routes, logical_to_physical, id_to_node, config);
  MINIDAG_LOG_INFO("cv logical stream num:%zu, merged physical stream num:%ld",
         routes.size(), config.required_streams);
}

}  // namespace minidag
