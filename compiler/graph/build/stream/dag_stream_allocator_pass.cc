/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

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
#include "graph/utils/graph_utils_ex.h"
#include "common/checker.h"

namespace ge {
namespace {
constexpr int32_t kMaxStreamLimit = 64;
constexpr int32_t kDefaultMaxPhysicalStreams = 8;
constexpr const char *kAutoMultistreamParallelMode = "ge.autoMultistreamParallelMode";
constexpr const char *kMinidagRuntimeJsonEnv = "MINIDAG_RUNTIME_JSON";
constexpr const char *kMinidagEnableCoreControlEnv = "MINIDAG_ENABLE_CORE_CONTROL";

const char *StreamMergeStrategyName(const minidag::StreamMergeStrategy strategy) {
  switch (strategy) {
    case minidag::StreamMergeStrategy::kMainStream:
      return "MainStream";
    case minidag::StreamMergeStrategy::kLoadBalance:
      return "LoadBalance";
    case minidag::StreamMergeStrategy::kWeightedLoadBalance:
      return "WeightedLoadBalance";
    default:
      return "Unknown";
  }
}

bool ParseStreamStrategy(const std::string &algo, minidag::StreamMergeStrategy &out_strategy) {
  if (algo == "MainStream") {
    out_strategy = minidag::StreamMergeStrategy::kMainStream;
    return true;
  }
  if (algo == "LoadBalance") {
    out_strategy = minidag::StreamMergeStrategy::kLoadBalance;
    return true;
  }
  if ((algo == "WeightedLoadBalance") || (algo == "WeightedBalance")) {
    out_strategy = minidag::StreamMergeStrategy::kWeightedLoadBalance;
    return true;
  }
  return false;
}

bool ParseBoolEnv(const char *env_name, bool &value) {
  const auto env_value = std::getenv(env_name);
  if (env_value == nullptr) {
    return true;
  }
  const std::string value_str(env_value);
  if ((value_str == "1") || (value_str == "true") || (value_str == "TRUE") || (value_str == "on") ||
      (value_str == "ON")) {
    value = true;
    return true;
  }
  if ((value_str == "0") || (value_str == "false") || (value_str == "FALSE") || (value_str == "off") ||
      (value_str == "OFF")) {
    value = false;
    return true;
  }
  GELOGE(FAILED, "%s value %s is invalid, expected 0/1/true/false/on/off.", env_name, value_str.c_str());
  return false;
}

bool ParseStreamConfig(const std::string &multi_stream_mode, int64_t &out_max_stream_id,
                       minidag::StreamMergeStrategy &out_strategy) {
  auto readable = GetContext().GetReadableName(kAutoMultistreamParallelMode);

  auto colon_pos = multi_stream_mode.find(':');
  if (colon_pos == std::string::npos) {
    (void)REPORT_PREDEFINED_ERR_MSG("E10001", std::vector<const char_t *>({"value", "parameter", "reason"}),
                                    std::vector<const char_t *>({multi_stream_mode.c_str(), readable.c_str(),
                                      "Format error: missing colon separator."}));
    GELOGE(FAILED, "%s format error: missing colon separator, value=%s.", readable.c_str(), multi_stream_mode.c_str());
    return false;
  }

  std::string algo = multi_stream_mode.substr(0, colon_pos);
  if (algo.empty()) {
    (void)REPORT_PREDEFINED_ERR_MSG("E10001", std::vector<const char_t *>({"value", "parameter", "reason"}),
                                    std::vector<const char_t *>({multi_stream_mode.c_str(), readable.c_str(),
                                      "Format error: algo name is empty."}));
    GELOGE(FAILED, "%s format error: algo name is empty.", readable.c_str());
    return false;
  }

  if (!ParseStreamStrategy(algo, out_strategy)) {
    (void)REPORT_PREDEFINED_ERR_MSG("E10001", std::vector<const char_t *>({"value", "parameter", "reason"}),
                                    std::vector<const char_t *>({algo.c_str(), readable.c_str(),
                                      "Unknown merge strategy, expected LoadBalance, MainStream or WeightedLoadBalance."}));
    GELOGE(FAILED, "Unknown merge strategy in %s: algo=%s (expected LoadBalance, MainStream or WeightedLoadBalance).",
           readable.c_str(), algo.c_str());
    return false;
  }

  std::string max_str = multi_stream_mode.substr(colon_pos + 1);
  int32_t max_val_int32 = 0;
  std::string range_msg = "Invalid max_stream value, must be in range [1, " + std::to_string(kMaxStreamLimit) + "].";
  if (ge::ConvertToInt32(max_str, max_val_int32) != SUCCESS || max_val_int32 <= 0 || max_val_int32 > kMaxStreamLimit) {
    (void)REPORT_PREDEFINED_ERR_MSG("E10001", std::vector<const char_t *>({"value", "parameter", "reason"}),
                                    std::vector<const char_t *>({max_str.c_str(), readable.c_str(), range_msg.c_str()}
                                    ));
    GELOGE(FAILED, "Invalid max_stream value in %s: %s (must be in range [1, %d]).", readable.c_str(), max_str.c_str(),
           kMaxStreamLimit);
    return false;
  }

  out_max_stream_id = static_cast<int64_t>(max_val_int32) - 1;
  GELOGI("Parsed config: strategy=%s, max_stream_id=%ld.",
         StreamMergeStrategyName(out_strategy), out_max_stream_id);
  return true;
}

Status RunMiniDAGStreamPassForComputGraph(const ConstGraphPtr &graph, StreamPassContext &context,
                                          int64_t effective_max_stream_id, minidag::StreamMergeStrategy strategy,
                                          const std::string &weighted_runtime_json_path,
                                          const bool weighted_enable_core_control) {
  GE_ASSERT_NOTNULL(graph);
  // 1. 获取base_stream_id
  const int64_t base_stream_id = context.AllocateNextStreamId();

  // 2. 构建DAG
  std::shared_ptr<minidag::DAGGraph> dag;
  GE_ASSERT_GRAPH_SUCCESS(DAGAdapter::FromGEGraph(graph, dag), "MiniDAGStreamPass failed: FromGEGraph returned error");

  // 3. 执行ByPathCover
  minidag::StreamAllocConfig config{effective_max_stream_id, 0, base_stream_id};
  config.merge_strategy = strategy;
  config.weighted_runtime_json_path = weighted_runtime_json_path;
  config.weighted_enable_core_control = weighted_enable_core_control;
  minidag::DagStreamAllocator::ByPathCover(*dag, config);

  // 4. 分配物理流并更新context
  for (int64_t i = 0; i < config.required_streams; ++i) {
    (void)context.AllocateNextStreamId();
  }

  // 5. 写回GE图
  GE_ASSERT_GRAPH_SUCCESS(DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context),  "RefreshStreamIdsToGE failed");
  return SUCCESS;
}
} // namespace

/**
 * MiniDAG Stream Pass 核心逻辑
 */
Status RunMiniDAGStreamPass(const ConstGraphPtr &graph, StreamPassContext &context) {
  // 1. 空图检查
  GE_ASSERT_NOTNULL(graph);

  // 2. 读取 ge.autoMultistreamParallelMode（主配置）
  std::string multi_stream_mode;
  GE_ASSERT_SUCCESS(GetContext().GetOption(kAutoMultistreamParallelMode, multi_stream_mode),
                    "Failed to get ge.autoMultistreamParallelMode option");

  // 3. 特殊场景：LoadBalance 不带数字，使用默认 8 条流
  int64_t effective_max_stream_id = -1;
  minidag::StreamMergeStrategy strategy;
  if ((multi_stream_mode == "LoadBalance") || (multi_stream_mode == "WeightedLoadBalance") ||
      (multi_stream_mode == "WeightedBalance")) {
    (void)ParseStreamStrategy(multi_stream_mode, strategy);
    effective_max_stream_id = kDefaultMaxPhysicalStreams - 1;
    GELOGI("%s without stream count, using default 8 streams.", StreamMergeStrategyName(strategy));
  } else if (!ParseStreamConfig(multi_stream_mode, effective_max_stream_id, strategy)) {
    return FAILED;
  }

  std::string weighted_runtime_json_path;
  bool weighted_enable_core_control = true;
  if (strategy == minidag::StreamMergeStrategy::kWeightedLoadBalance) {
    const auto runtime_json_env = std::getenv(kMinidagRuntimeJsonEnv);
    if (runtime_json_env != nullptr) {
      weighted_runtime_json_path = runtime_json_env;
    }
    if (weighted_runtime_json_path.empty()) {
      (void)REPORT_PREDEFINED_ERR_MSG("E10001", std::vector<const char_t *>({"value", "parameter", "reason"}),
                                      std::vector<const char_t *>({"", kMinidagRuntimeJsonEnv,
                                        "WeightedLoadBalance requires a runtime json path from environment."}));
      GELOGE(FAILED, "%s is empty, WeightedLoadBalance requires a runtime json path.", kMinidagRuntimeJsonEnv);
      return FAILED;
    }
    if (!ParseBoolEnv(kMinidagEnableCoreControlEnv, weighted_enable_core_control)) {
      return FAILED;
    }
  }

  GE_ASSERT_SUCCESS(RunMiniDAGStreamPassForComputGraph(graph, context, effective_max_stream_id, strategy,
                                                       weighted_runtime_json_path, weighted_enable_core_control),
                    "root graph RunMiniDAGStreamPass failed");
  for (const auto &sub_graph : graph->GetAllSubgraphs()) {
    GE_ASSERT_SUCCESS(RunMiniDAGStreamPassForComputGraph(sub_graph, context, effective_max_stream_id, strategy,
                                                         weighted_runtime_json_path, weighted_enable_core_control),
                      "sub graph RunMiniDAGStreamPass failed");
  }

  return SUCCESS;
}
} // namespace ge

REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr &graph,
                                   ge::StreamPassContext &context) -> ge::Status {
      return ge::RunMiniDAGStreamPass(graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
