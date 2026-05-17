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
#include "graph/build/dag/dag_stream_divide.h"     // HopcroftKarp
#include "graph/build/dag/dag_cv_stream_merger.h"  // CvStreamMerger
#include <map>                                     // std::map

namespace minidag {
void DagStreamAllocator::ByPathCover(DAGGraph& graph, StreamAllocConfig& config) {
  MINIDAG_LOG_INFO("ByPathCover start: graph=%s, nodes=%zu, max_stream_id=%ld, base_stream_id=%ld",
                   graph.GetName().c_str(), graph.GetNodeCount(),
                   config.max_stream_id, config.base_stream_id);
  // 1. 构建节点ID映射（1-based索引，适配HopcroftKarp）
  auto all_nodes = graph.GetAllNodes();
  int32_t node_num = static_cast<int32_t>(all_nodes.size());
  std::map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
  std::map<std::shared_ptr<DAGNode>, int32_t> node_to_id;
  int32_t id = 1;  // HopcroftKarp使用1-based索引
  for (auto& node : all_nodes) {
    id_to_node[id] = node;
    node_to_id[node] = id++;
  }

  // 2. 构建HopcroftKarp算法并添加边
  HopcroftKarp hk(node_num);
  for (auto& src : all_nodes) {
    int32_t u = node_to_id[src];
    for (auto& dst : src->GetOutputNodes()) {
      int32_t v = node_to_id[dst];
      // HopcroftKarp内部使用 u -> v+node_num 的拆点表示
      hk.AddEdge(u, v + node_num, 1);
    }
  }

  // 3. 计算最小路径覆盖
  hk.MinStreamCover();
  auto routes = hk.GetRoutes();  // 返回1-based节点索引路由

  // 4. 转换为0-based节点索引路由（适配CvStreamMerger）
  std::vector<std::vector<int32_t>> index_routes;
  for (auto& route : routes) {
    std::vector<int32_t> converted_route;
    for (auto& node_id : route) {
      // HopcroftKarp返回1-based索引，转换为0-based
      converted_route.push_back(node_id - 1);
    }
    index_routes.push_back(converted_route);
  }

  // 5. 配置并运行CvStreamMerger
  CvStreamMergeOptions options;
  options.physical_stream_limit = (config.max_stream_id >= 0)
                                   ? static_cast<int32_t>(config.max_stream_id + 1)
                                   : 8;  // 默认8个物理流
  options.strategy = config.merge_strategy;
  CvStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  auto status = merger.Merge(graph, index_routes, logical_to_physical);
  if (status != graphStatus::SUCCESS) {
    MINIDAG_LOG_ERROR("CvStreamMerger failed, ByPathCover abort");
    return;
  }

  // 6. 分配stream_id（base_stream_id + physical_stream_idx）+ 详细日志
  for (size_t logical_stream_idx = 0; logical_stream_idx < routes.size(); ++logical_stream_idx) {
    int32_t physical_stream_idx = logical_to_physical[logical_stream_idx];
    int64_t new_stream_id = config.base_stream_id + physical_stream_idx;

    std::string node_ids_str = "";
    for (auto& node_id : routes[logical_stream_idx]) {
      auto node = id_to_node[node_id];
      node_ids_str += (std::to_string(node->GetTopoId()) + " ");
      // 所有节点（包括Data/NetOutput）都按路径覆盖算法分配
      node->SetStreamId(new_stream_id);
    }
    MINIDAG_LOG_INFO("logical stream %zu merged to physical stream %d, set as %ld, nodes: %s",
           logical_stream_idx, physical_stream_idx, new_stream_id, node_ids_str.c_str());
  }

  // 7. 计算required_streams
  int32_t max_stream = 0;
  for (auto stream : logical_to_physical) {
    max_stream = std::max(max_stream, stream + 1);
  }
  config.required_streams = max_stream;
  MINIDAG_LOG_INFO("cv logical stream num:%zu, merged physical stream num:%ld",
         routes.size(), config.required_streams);
}
}  // namespace minidag