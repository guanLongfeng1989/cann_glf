/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <set>

#include "graph/build/stream/dag_stream_allocator_pass.h"
#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "register/register_custom_pass.h"
#include "graph/ge_context.h"
#include "framework/common/debug/ge_log.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/node_adapter.h"

namespace ge {

namespace {
int64_t ParseMaxStreamFromConfig(const std::string &multi_stream_mode) {
    int64_t effective_max_stream_id = -1;
    auto colon_pos = multi_stream_mode.find(':');
    if (colon_pos == std::string::npos) {
        GELOGI("%s=%s (legacy format, use defaults)", GetContext().GetReadableName("ge.autoMultistreamParallelMode").c_str(), multi_stream_mode.c_str());
        return effective_max_stream_id;
    }

    std::string algo = multi_stream_mode.substr(0, colon_pos);
    std::string max_str = multi_stream_mode.substr(colon_pos + 1);
    GELOGI("Parse %s: algo=%s, max=%s", GetContext().GetReadableName("ge.autoMultistreamParallelMode").c_str(), algo.c_str(), max_str.c_str());

    long max_val = std::strtol(max_str.c_str(), nullptr, 10);
    if (max_val > 0) {
        effective_max_stream_id = max_val - 1;
        GELOGI("Parsed max_stream_id=%ld from %s", effective_max_stream_id, GetContext().GetReadableName("ge.autoMultistreamParallelMode").c_str());
    } else {
        GELOGW("Invalid max_stream value in %s: %s", GetContext().GetReadableName("ge.autoMultistreamParallelMode").c_str(), max_str.c_str());
    }
    return effective_max_stream_id;
}

minidag::StreamMergeStrategy ParseMergeStrategy(const std::string &multi_stream_mode) {
    auto colon_pos = multi_stream_mode.find(':');
    std::string algo_name = (colon_pos != std::string::npos)
        ? multi_stream_mode.substr(0UL, colon_pos) : "";
    if (algo_name == "MainStream") {
        GELOGI("Use MainStream merge strategy (from '" + GetContext().GetReadableName("ge.autoMultistreamParallelMode") + "')");
        return minidag::StreamMergeStrategy::kMainStream;
    }
    if (algo_name == "LoadBalance") {
        GELOGI("Use LoadBalance merge strategy (from '" + GetContext().GetReadableName("ge.autoMultistreamParallelMode") + "')");
        return minidag::StreamMergeStrategy::kLoadBalance;
    }

    GELOGI("Use default LoadBalance merge strategy (algo_name=%s)",
           algo_name.empty() ? "not set" : algo_name.c_str());
    return minidag::StreamMergeStrategy::kLoadBalance;
}
}  // namespace

/**
 * MiniDAG Stream Pass 核心逻辑
 */
Status RunMiniDAGStreamPass(const ConstGraphPtr &graph, StreamPassContext &context) {
    // 1. 空图检查
    if (graph == nullptr) {
        GELOGE(FAILED, "RunMiniDAGStreamPass failed: graph is nullptr");
        return FAILED;
    }

    // 2. 读取 ge.autoMultistreamParallelMode（主配置）
    std::string multi_stream_mode;
    int64_t effective_max_stream_id = -1;
    if (GetContext().GetOption("ge.autoMultistreamParallelMode", multi_stream_mode) == GRAPH_SUCCESS) {
        effective_max_stream_id = ParseMaxStreamFromConfig(multi_stream_mode);
    }

    // 3. 获取base_stream_id
    const int64_t base_stream_id = context.AllocateNextStreamId();

    // 5. 构建DAG
    std::shared_ptr<minidag::DAGGraph> dag;
    auto ret = minidag::DAGAdapter::FromGEGraph(graph, dag);
    if (ret != GRAPH_SUCCESS || dag == nullptr) {
        GELOGE(FAILED, "MiniDAGStreamPass failed: FromGEGraph returned error");
        return FAILED;
    }

    // 6. 执行ByPathCover
    minidag::StreamAllocConfig config{effective_max_stream_id, 0, base_stream_id};
    config.merge_strategy = ParseMergeStrategy(multi_stream_mode);
    minidag::DagStreamAllocator::ByPathCover(*dag, config);

    // 7. 分配物理流并更新context
    for (int64_t i = 0; i < config.required_streams; ++i) {
        (void)context.AllocateNextStreamId();
    }

    // 8. 写回GE图
    ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
    if (ret != GRAPH_SUCCESS) {
        GELOGE(FAILED, "RefreshStreamIdsToGE failed: ret=%d", ret);
        return FAILED;
    }

    return SUCCESS;
}

}  // namespace ge

REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr &graph,
                                    ge::StreamPassContext &context) -> ge::Status {
        return ge::RunMiniDAGStreamPass(graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);