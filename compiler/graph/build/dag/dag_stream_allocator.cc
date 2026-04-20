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

namespace minidag {
void DagStreamAllocator::ByTopological(DAGGraph &graph, StreamAllocConfig &config) {
  auto all_nodes = graph.GetAllNodes();
  MINIDAG_LOG_INFO("ByTopological start: graph=%s, nodes=%zu, max_stream_id=%ld",
                   graph.GetName().c_str(), all_nodes.size(), config.max_stream_id);

  int64_t max_allowed = config.max_stream_id;
  int64_t stream_counter = 0;
  int64_t max_used = 0;

  for (auto &node : all_nodes) {
    int64_t stream_id;
    if (max_allowed < 0) {
      stream_id = stream_counter;
    } else {
      stream_id = (stream_counter % (max_allowed + 1));
    }
    node->SetStreamId(stream_id);
    max_used = std::max(max_used, stream_id);
    stream_counter++;
    MINIDAG_LOG_DEBUG("Node %s -> stream %ld", node->GetName().c_str(), stream_id);
  }

  config.required_streams = all_nodes.empty() ? 0 : (max_used + 1);
  MINIDAG_LOG_INFO("ByTopological done: required_streams=%ld", config.required_streams);
}
}  // namespace minidag