/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_DAG_MINIDAG_DAG_STREAM_ALLOCATOR_H_
#define GE_GRAPH_BUILD_DAG_MINIDAG_DAG_STREAM_ALLOCATOR_H_

#include <cstdint>
#include <memory>
#include <string>

#include "graph/build/dag/dag_cv_stream_merger.h"  // CvStreamMergeStrategy
#include "graph/build/dag/dag_graph.h"

namespace minidag {
struct StreamAllocConfig {
    int64_t max_stream_id = -1;      // 入参：-1 表示无上限，>=0 表示上限（环境变量MINIDAG_STREAM_LIMIT可覆盖）
    int64_t required_streams = 0;    // 出参：策略实际使用的 stream 数量
    int64_t base_stream_id = 0;      // 入参：基准流ID（新增，默认0保持向后兼容）
    CvStreamMergeStrategy merge_strategy = CvStreamMergeStrategy::kLoadBalance;  // 策略选择，默认LoadBalance
    std::string runtime_json_path;   // 方案五新增画像 JSON 路径，仅 kWeightedLoadBalance 使用
};

class DagStreamAllocator {
 public:
  // 内置策略：路径覆盖分配
  static void ByPathCover(DAGGraph& graph, StreamAllocConfig& config);
  DagStreamAllocator() = delete;
};
}  // namespace minidag
#endif  // GE_GRAPH_BUILD_DAG_MINIDAG_DAG_STREAM_ALLOCATOR_H_
