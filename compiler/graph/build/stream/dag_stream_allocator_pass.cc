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

namespace {

// 判断是否是动态while body的NetOutput节点
// 动态图上的while算子的静态body子图的NetOutput需要在stream id 0上
bool IsDynamicWhileBodyNetOutput(const ge::GNode& node) {
    ge::AscendString type;
    if (node.GetType(type) != ge::GRAPH_SUCCESS || type != "NetOutput") {
        return false;
    }

    // 转换GNode为NodePtr以使用ComputeGraph API
    ge::NodePtr node_ptr = ge::NodeAdapter::GNode2Node(node);
    if (node_ptr == nullptr) {
        return false;
    }

    const auto owner_graph = node_ptr->GetOwnerComputeGraph();
    if (owner_graph == nullptr) {
        return false;
    }

    const auto parent_node = owner_graph->GetParentNode();
    if (parent_node == nullptr || parent_node->GetType() != "While") {
        return false;
    }

    // index of body_subgraph is 1
    constexpr uint32_t kWhileBodyIndex = 1;
    auto body_graph = ge::NodeUtils::GetSubgraph(*parent_node, kWhileBodyIndex);
    ge::ComputeGraphPtr origin_owner_graph = owner_graph->TryGetExtAttr("part_src_graph", ge::ComputeGraphPtr());
    auto while_owner_graph = parent_node->GetOwnerComputeGraph();
    if (while_owner_graph == nullptr) {
        return false;
    }

    // 动态图且来源是body子图
    return while_owner_graph->GetGraphUnknownFlag() && (origin_owner_graph == body_graph);
}

}  // namespace

namespace ge {

/**
 * MiniDAG Stream Pass 核心逻辑（独立函数，可供 UT 直接调用）
 */
Status RunMiniDAGStreamPass(const ConstGraphPtr &graph, StreamPassContext &context) {
    // 1. 空图检查
    if (graph == nullptr) {
        GELOGE(FAILED, "RunMiniDAGStreamPass failed: graph is nullptr");
        return FAILED;
    }

    // 2. 读取 ge.autoMultistreamParallelMode（主配置）
    // 格式: 算法名:最大流数，如 "LoadBalance:8"、"MainStream:6"
    int64_t effective_max_stream_id = -1;  // 默认无上限
    std::string multi_stream_mode;
    if (GetContext().GetOption("ge.autoMultistreamParallelMode", multi_stream_mode) == GRAPH_SUCCESS) {
        auto colon_pos = multi_stream_mode.find(':');
        if (colon_pos != std::string::npos) {
            // 格式: 算法名:最大流数
            std::string algo = multi_stream_mode.substr(0, colon_pos);
            std::string max_str = multi_stream_mode.substr(colon_pos + 1);
            GELOGI("Parse ge.autoMultistreamParallelMode: algo=%s, max=%s",
                   algo.c_str(), max_str.c_str());

            char *endptr = nullptr;
            long max_val = std::strtol(max_str.c_str(), &endptr, 10);
            if (endptr != max_str.c_str() && *endptr == '\0' && max_val > 0) {
                effective_max_stream_id = max_val - 1;
                GELOGI("Parsed max_stream_id=%ld from ge.autoMultistreamParallelMode", effective_max_stream_id);
            } else {
                GELOGW("Invalid max_stream value in ge.autoMultistreamParallelMode: %s", max_str.c_str());
            }
        } else {
            GELOGI("ge.autoMultistreamParallelMode=%s (legacy format, use defaults)", multi_stream_mode.c_str());
        }
    }

    // 环境变量 MINIDAG_STREAM_LIMIT 覆写流数上限（UT 使用）
    const char* stream_limit_str = std::getenv("MINIDAG_STREAM_LIMIT");
    if (stream_limit_str != nullptr) {
        // MINIDAG_STREAM_LIMIT=8 表示8个物理流，对应max_stream_id=7（0-based）
        char *endptr = nullptr;
        errno = 0;
        long stream_limit_val = std::strtol(stream_limit_str, &endptr, 10);
        if (errno != 0 || endptr == stream_limit_str || *endptr != '\0') {
            GELOGW("Invalid MINIDAG_STREAM_LIMIT value: %s, using default (no limit)", stream_limit_str);
            stream_limit_val = 0;
        } else if (stream_limit_val <= 0 || stream_limit_val > INT_MAX) {
            GELOGW("MINIDAG_STREAM_LIMIT out of range: %ld, using default (no limit)", stream_limit_val);
            stream_limit_val = 0;
        }
        effective_max_stream_id = stream_limit_val - 1;
        GELOGI("Environment variable MINIDAG_STREAM_LIMIT=%ld detected, override max_stream_id to %ld",
               stream_limit_val, effective_max_stream_id);
    }

    // 3. 获取base_stream_id
    const int64_t base_stream_id = context.AllocateNextStreamId();

    // 4. 构建DAG
    std::shared_ptr<minidag::DAGGraph> dag;
    auto ret = minidag::DAGAdapter::FromGEGraph(graph, dag);
    if (ret != GRAPH_SUCCESS || dag == nullptr) {
        GELOGE(FAILED, "MiniDAGStreamPass failed: FromGEGraph returned error");
        return FAILED;
    }

    // 5. 执行ByPathCover
    minidag::StreamAllocConfig config;
    config.max_stream_id = effective_max_stream_id;
    config.required_streams = 0;
    config.base_stream_id = base_stream_id;

    // 从 ge.autoMultistreamParallelMode 解析算法名
    auto colon_pos = multi_stream_mode.find(':');
    std::string algo_name = (colon_pos != std::string::npos)
        ? multi_stream_mode.substr(0UL, colon_pos)
        : "";

    // 环境变量 MINIDAG_MERGE_STRATEGY 覆写策略（UT 使用）
    const char* strategy_str = std::getenv("MINIDAG_MERGE_STRATEGY");
    std::string effective_strategy = (strategy_str != nullptr) ? std::string(strategy_str) : algo_name;
    if (effective_strategy == "WeightedLoadBalance") {
        config.merge_strategy = minidag::CvStreamMergeStrategy::kWeightedLoadBalance;
        GELOGI("Use WeightedLoadBalance merge strategy (from %s)",
               (strategy_str != nullptr) ? "MINIDAG_MERGE_STRATEGY" : "ge.autoMultistreamParallelMode");
    } else if (effective_strategy == "MainStream") {
        config.merge_strategy = minidag::CvStreamMergeStrategy::kMainStream;
        GELOGI("Use MainStream merge strategy (from %s)",
               (strategy_str != nullptr) ? "MINIDAG_MERGE_STRATEGY" : "ge.autoMultistreamParallelMode");
    } else if (effective_strategy == "LoadBalance") {
        config.merge_strategy = minidag::CvStreamMergeStrategy::kLoadBalance;
        GELOGI("Use LoadBalance merge strategy (from %s)",
               (strategy_str != nullptr) ? "MINIDAG_MERGE_STRATEGY" : "ge.autoMultistreamParallelMode");
    } else {
        config.merge_strategy = minidag::CvStreamMergeStrategy::kLoadBalance;
        GELOGI("Use default LoadBalance merge strategy (effective_strategy=%s)",
               effective_strategy.empty() ? "not set" : effective_strategy.c_str());
    }

    // 环境变量 MINIDAG_RUNTIME_JSON 提供方案五新增的运行时画像 JSON 路径
    const char *runtime_json_str = std::getenv("MINIDAG_RUNTIME_JSON");
    if (runtime_json_str != nullptr) {
        config.runtime_json_path = runtime_json_str;
        GELOGI("Use weighted runtime json from MINIDAG_RUNTIME_JSON: %s", config.runtime_json_path.c_str());
    }

    minidag::DagStreamAllocator::ByPathCover(*dag, config);

    // 6. 分配物理流并更新context
    for (int64_t i = 0; i < config.required_streams; ++i) {
        (void)context.AllocateNextStreamId();
    }

    // 7. 写回GE图
    ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
    if (ret != GRAPH_SUCCESS) {
        GELOGE(FAILED, "RefreshStreamIdsToGE failed: ret=%d", ret);
        return FAILED;
    }

    // 8. 处理动态while body的NetOutput节点（强制stream 0）
    // 动态图上的while算子的静态body子图的NetOutput需要在stream id 0上
    for (const auto& node : graph->GetDirectNode()) {
        if (IsDynamicWhileBodyNetOutput(node)) {
            int64_t old_stream_id = context.GetStreamId(node);
            context.SetStreamId(node, 0);  // 强制设置到main stream (stream 0)
            GELOGI("Dynamic while body NetOutput node: stream_id changed from %ld to 0", old_stream_id);
        }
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
