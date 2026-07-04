/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/input_h2d_overlap_planner.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>

#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <nlohmann/json.hpp>

#include "common/checker.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "common/proto_util/proto_util.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/framework_types_internal.h"
#include "graph/build/input_h2d_overlap_constants.h"
#include "graph/build/input_h2d_overlap_plan.h"
#include "graph/build/stream/stream_allocator.h"
#include "graph/buffer.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "graph/model.h"
#include "graph/utils/attr_utils.h"
#include "proto/task.pb.h"

namespace ge {
using namespace input_h2d_overlap;

namespace {
enum class InputH2DOverlapOption {
  kDisabled,
  kEnabled
};

constexpr const char *kInputH2DOverlapEnvName = "INPUTH2D_OVERLAP";
constexpr const char *kInputH2DOverlapErrorSummaryEnv = "INPUTH2D_OVERLAP_ERROR_SUMMARY";
constexpr int64_t kInputH2DOverlapConfigUnsetInt = -1;
constexpr double kInputH2DOverlapDefaultComputeOpUs = 2.0;
constexpr double kInputH2DOverlapDefaultH2DPeakBandwidthGbps = 32.0;
constexpr double kInputH2DOverlapDefaultH2DLargeAlpha = 0.31;
constexpr double kInputH2DOverlapDefaultH2DMidAlpha = 0.15;
constexpr double kInputH2DOverlapDefaultH2DSmallUs = 6.0;
constexpr uint64_t kInputH2DOverlapDefaultH2DSmallThreshold = 64U * 1024U;
constexpr uint64_t kInputH2DOverlapDefaultH2DLargeThreshold = 8U * 1024U * 1024U;
constexpr double kInputH2DOverlapDefaultBatchCopyBaseUs = 0.0;
constexpr double kInputH2DOverlapDefaultH2DItemUs = 16.0;
constexpr double kInputH2DOverlapDefaultEventUs = 1.0;
constexpr size_t kInputH2DOverlapDpMaxStateCount = 512U;

struct InputH2DOverlapDpEstimation {
  double compute_op_us = kInputH2DOverlapDefaultComputeOpUs;
  double h2d_peak_bandwidth_gbps = kInputH2DOverlapDefaultH2DPeakBandwidthGbps;
  double h2d_large_alpha = kInputH2DOverlapDefaultH2DLargeAlpha;
  double h2d_mid_alpha = kInputH2DOverlapDefaultH2DMidAlpha;
  double h2d_small_us = kInputH2DOverlapDefaultH2DSmallUs;
  uint64_t h2d_small_threshold = kInputH2DOverlapDefaultH2DSmallThreshold;
  uint64_t h2d_large_threshold = kInputH2DOverlapDefaultH2DLargeThreshold;
  double batch_copy_base_us = kInputH2DOverlapDefaultBatchCopyBaseUs;
  double h2d_item_us = kInputH2DOverlapDefaultH2DItemUs;
  double event_us = kInputH2DOverlapDefaultEventUs;
};

struct InputH2DOverlapConfig {
  bool enabled = false;
  bool has_plan_filter = false;
  bool has_manual_plan = false;
  int64_t min_first_consumer_topo = kInputH2DOverlapConfigUnsetInt;
  int64_t max_first_consumer_topo = kInputH2DOverlapConfigUnsetInt;
  uint64_t min_group_bytes = 0U;
  uint64_t max_group_bytes = 0U;
  std::unordered_set<uint32_t> include_input_indexes;
  std::unordered_set<uint32_t> exclude_input_indexes;
  std::unordered_set<std::string> include_input_names;
  std::unordered_set<std::string> exclude_input_names;
  std::unordered_set<std::string> include_wait_points;
  std::unordered_set<std::string> exclude_wait_points;
  std::vector<std::pair<size_t, size_t>> manual_planned_ranges;
  InputH2DOverlapDpEstimation dp_estimation;
};

struct InputH2DOverlapDpState {
  double sync_us = 0.0;
  double worker_us = 0.0;
  double max_delay_us = 0.0;
  std::vector<std::pair<size_t, size_t>> planned_group_ranges;
};

struct InputH2DOverlapDpGroupEstimate {
  double legacy_us = 0.0;
  double planned_us = 0.0;
  double event_us = 0.0;
  double cover_us = 0.0;
  int64_t first_consumer_topo = -1;
};

int64_t GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(const InputH2DOverlapCopyGroup &group);
std::string BuildInputH2DOverlapInputSummary(const InputH2DOverlapCopyGroup &group);
std::string BuildInputH2DOverlapWaitSummary(const InputH2DOverlapCopyGroup &group);

const char *InputH2DOverlapOptionToString(const InputH2DOverlapOption option) {
  switch (option) {
    case InputH2DOverlapOption::kEnabled:
      return "enabled";
    default:
      return "disabled";
  }
}

bool IsInputH2DOverlapErrorSummaryEnabled() {
  const char *const env_value = std::getenv(kInputH2DOverlapErrorSummaryEnv);
  return (env_value != nullptr) && (env_value[0] != '\0') && (env_value[0] != '0');
}

Status ParseInputH2DOverlapOptionValue(const std::string &option_value, InputH2DOverlapOption &option,
                                       std::string &config_path) {
  option = InputH2DOverlapOption::kDisabled;
  config_path.clear();
  if (option_value.empty() || (option_value == "0")) {
    return SUCCESS;
  }
  option = InputH2DOverlapOption::kEnabled;
  if (option_value != "1") {
    config_path = option_value;
  }
  return SUCCESS;
}

Status GetInputH2DOverlapOption(InputH2DOverlapOption &option, std::string &config_path) {
  option = InputH2DOverlapOption::kDisabled;
  config_path.clear();
  std::string option_value;
  const char *const env_value = std::getenv(kInputH2DOverlapEnvName);
  if ((env_value != nullptr) && (env_value[0] != '\0')) {
    option_value = env_value;
    GELOGI("[InputH2DOverlap] temporary env %s=%s overrides option %s.",
           kInputH2DOverlapEnvName, option_value.c_str(), kInputH2DOverlapOptionName);
    return ParseInputH2DOverlapOptionValue(option_value, option, config_path);
  }

  if (GetContext().GetOption(kInputH2DOverlapOptionName, option_value) != SUCCESS) {
    return SUCCESS;
  }
  return ParseInputH2DOverlapOptionValue(option_value, option, config_path);
}

bool IsInputH2DOverlapDynamicShapeGraph(const ComputeGraphPtr &compute_graph, std::string &dynamic_graph_name) {
  dynamic_graph_name.clear();
  std::unordered_set<const ComputeGraph *> visited_graphs;
  for (auto graph = compute_graph; graph != nullptr; graph = graph->GetParentGraph()) {
    if (!visited_graphs.insert(graph.get()).second) {
      break;
    }
    bool is_dynamic_shape_partitioned = false;
    (void)AttrUtils::GetBool(graph, ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, is_dynamic_shape_partitioned);
    if (is_dynamic_shape_partitioned || graph->GetGraphUnknownFlag()) {
      dynamic_graph_name = graph->GetName();
      return true;
    }
  }
  return false;
}

uint64_t GetDefaultFeatureMapMemorySize(const std::map<uint64_t, size_t> &mem_type_to_mem_offset,
                                        const size_t zero_copy_mem_size) {
  const auto iter = mem_type_to_mem_offset.find(RT_MEMORY_HBM);
  if ((iter == mem_type_to_mem_offset.cend()) || (iter->second <= zero_copy_mem_size)) {
    return 0U;
  }
  return static_cast<uint64_t>(iter->second - zero_copy_mem_size);
}

uint32_t GetInputH2DOverlapFeatureMapAllocationBaseId(const ComputeGraphPtr &compute_graph,
                                                      const uint64_t feature_map_size) {
  if ((compute_graph == nullptr) || (feature_map_size == 0U)) {
    return kInputH2DOverlapDefaultFeatureMapAllocationId;
  }

  uint32_t output_slice_allocation_count = 0U;
  for (const auto &node : compute_graph->GetDirectNode()) {
    if ((node == nullptr) || (node->GetType() != NETOUTPUT)) {
      continue;
    }
    const auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      continue;
    }
    const auto input_offsets = op_desc->GetInputOffset();
    const auto input_count = node->GetAllInDataAnchorsSize();
    for (uint32_t input_index = 0U; input_index < input_count; ++input_index) {
      if (input_index >= input_offsets.size()) {
        continue;
      }
      const auto input_offset = input_offsets[input_index];
      if ((input_offset < 0) || (static_cast<uint64_t>(input_offset) >= feature_map_size)) {
        continue;
      }
      const auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(input_index));
      if ((in_anchor == nullptr) || (in_anchor->GetPeerOutAnchor() == nullptr)) {
        continue;
      }
      const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
      const auto peer_node = peer_out_anchor->GetOwnerNode();
      if ((peer_node == nullptr) || (peer_node->GetOpDesc() == nullptr)) {
        continue;
      }
      const auto output_desc =
          peer_node->GetOpDesc()->GetOutputDescPtr(static_cast<uint32_t>(peer_out_anchor->GetIdx()));
      bool is_zero_copy_block = false;
      if ((output_desc != nullptr) &&
          AttrUtils::GetBool(output_desc, ATTR_IS_ZERO_COPY_BLOCK, is_zero_copy_block) && is_zero_copy_block) {
        ++output_slice_allocation_count;
      }
    }
  }
  return kInputH2DOverlapDefaultFeatureMapAllocationId + output_slice_allocation_count;
}

uint64_t AccumulateInputH2DOverlapBytes(const uint64_t current_bytes, const uint64_t input_size) {
  const uint64_t max_bytes = std::numeric_limits<uint64_t>::max();
  if (input_size > (max_bytes - current_bytes)) {
    return max_bytes;
  }
  return current_bytes + input_size;
}

uint64_t GetInputH2DOverlapCopyGroupBytes(const InputH2DOverlapCopyGroup &group) {
  uint64_t group_bytes = 0U;
  for (const auto &input : group.inputs) {
    group_bytes = AccumulateInputH2DOverlapBytes(group_bytes, input.size);
  }
  return group_bytes;
}

uint64_t GetInputH2DOverlapPlannedTotalBytes(const InputH2DOverlapCopyGroupPlan &group_plan) {
  uint64_t planned_total_bytes = 0U;
  for (const auto &group : group_plan.groups) {
    planned_total_bytes = AccumulateInputH2DOverlapBytes(planned_total_bytes, GetInputH2DOverlapCopyGroupBytes(group));
  }
  return planned_total_bytes;
}

uint64_t GetInputH2DOverlapNonFirstGroupBytes(const InputH2DOverlapCopyGroupPlan &group_plan) {
  uint64_t non_first_group_bytes = 0U;
  for (size_t group_index = 1U; group_index < group_plan.groups.size(); ++group_index) {
    non_first_group_bytes =
        AccumulateInputH2DOverlapBytes(non_first_group_bytes,
                                       GetInputH2DOverlapCopyGroupBytes(group_plan.groups[group_index]));
  }
  return non_first_group_bytes;
}

Status ReadInputH2DOverlapConfigJson(const std::string &config_path, nlohmann::json &json_obj) {
  std::ifstream config_stream(config_path);
  if (!config_stream.is_open()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] open config file failed, path:%s.",
           config_path.c_str());
    return PARAM_INVALID;
  }
  try {
    config_stream >> json_obj;
  } catch (const std::exception &e) {
    GELOGE(PARAM_INVALID, "[Parse][InputH2DOverlapConfig] invalid json, path:%s, reason:%s.",
           config_path.c_str(), e.what());
    return PARAM_INVALID;
  }
  if (!json_obj.is_object()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] root must be an object, path:%s.", config_path.c_str());
    return PARAM_INVALID;
  }
  return SUCCESS;
}

Status CheckInputH2DOverlapConfigKeys(const nlohmann::json &json_obj) {
  static const std::unordered_set<std::string> kSupportedConfigKeys = {
      "min_first_consumer_topo",
      "max_first_consumer_topo",
      "min_group_bytes",
      "max_group_bytes",
      "include_input_indexes",
      "exclude_input_indexes",
      "include_input_names",
      "exclude_input_names",
      "include_wait_points",
      "exclude_wait_points",
      "manual_plan",
      "dp_estimation",
  };
  for (auto iter = json_obj.begin(); iter != json_obj.end(); ++iter) {
    if (kSupportedConfigKeys.find(iter.key()) == kSupportedConfigKeys.end()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] unsupported key:%s.", iter.key().c_str());
      return PARAM_INVALID;
    }
  }
  return SUCCESS;
}

Status CheckInputH2DOverlapManualPlanKeys(const nlohmann::json &json_obj) {
  static const std::unordered_set<std::string> kSupportedConfigKeys = {
      "planned_ranges",
  };
  for (auto iter = json_obj.begin(); iter != json_obj.end(); ++iter) {
    if (kSupportedConfigKeys.find(iter.key()) == kSupportedConfigKeys.end()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapManualPlan] unsupported key:%s.", iter.key().c_str());
      return PARAM_INVALID;
    }
  }
  return SUCCESS;
}

Status CheckInputH2DOverlapDpEstimationKeys(const nlohmann::json &json_obj) {
  static const std::unordered_set<std::string> kSupportedConfigKeys = {
      "compute_op_us",
      "h2d_peak_bandwidth_gbps",
      "h2d_large_alpha",
      "h2d_mid_alpha",
      "h2d_small_us",
      "h2d_small_threshold",
      "h2d_large_threshold",
      "batch_copy_base_us",
      "h2d_item_us",
      "event_us",
  };
  for (auto iter = json_obj.begin(); iter != json_obj.end(); ++iter) {
    if (kSupportedConfigKeys.find(iter.key()) == kSupportedConfigKeys.end()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapDpEstimation] unsupported key:%s.", iter.key().c_str());
      return PARAM_INVALID;
    }
  }
  return SUCCESS;
}

Status GetConfigInt64(const nlohmann::json &json_obj, const char *const key, int64_t &value) {
  if (!json_obj.contains(key)) {
    return SUCCESS;
  }
  if (!json_obj.at(key).is_number_integer()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s must be an integer.", key);
    return PARAM_INVALID;
  }
  value = json_obj.at(key).get<int64_t>();
  if (value < 0) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s:%" PRId64 " must be non-negative.", key, value);
    return PARAM_INVALID;
  }
  return SUCCESS;
}

Status GetConfigUint64(const nlohmann::json &json_obj, const char *const key, uint64_t &value) {
  int64_t int_value = 0;
  if (!json_obj.contains(key)) {
    return SUCCESS;
  }
  GE_CHK_STATUS_RET(GetConfigInt64(json_obj, key, int_value), "[Get][InputH2DOverlapConfigInt] failed.");
  value = static_cast<uint64_t>(int_value);
  return SUCCESS;
}

Status GetConfigDouble(const nlohmann::json &json_obj, const char *const key, double &value) {
  if (!json_obj.contains(key)) {
    return SUCCESS;
  }
  if (!json_obj.at(key).is_number()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s must be a number.", key);
    return PARAM_INVALID;
  }
  value = json_obj.at(key).get<double>();
  if (value < 0.0) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s:%f must be non-negative.", key, value);
    return PARAM_INVALID;
  }
  return SUCCESS;
}

Status GetConfigSizeT(const nlohmann::json &json_obj, const char *const key, size_t &value) {
  int64_t int_value = 0;
  if (!json_obj.contains(key)) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] manual range misses %s.", key);
    return PARAM_INVALID;
  }
  GE_CHK_STATUS_RET(GetConfigInt64(json_obj, key, int_value), "[Get][InputH2DOverlapConfigSizeT] failed.");
  value = static_cast<size_t>(int_value);
  if (static_cast<int64_t>(value) != int_value) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s:%" PRId64 " is out of size_t range.",
           key, int_value);
    return PARAM_INVALID;
  }
  return SUCCESS;
}

Status GetConfigUint32Set(const nlohmann::json &json_obj, const char *const key, std::unordered_set<uint32_t> &values) {
  values.clear();
  if (!json_obj.contains(key)) {
    return SUCCESS;
  }
  const auto &array = json_obj.at(key);
  if (!array.is_array()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s must be an integer array.", key);
    return PARAM_INVALID;
  }
  for (const auto &item : array) {
    if (!item.is_number_integer()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s has non-integer item.", key);
      return PARAM_INVALID;
    }
    const int64_t value = item.get<int64_t>();
    if ((value < 0) || (value > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s item:%" PRId64 " is out of uint32 range.",
             key, value);
      return PARAM_INVALID;
    }
    (void)values.emplace(static_cast<uint32_t>(value));
  }
  return SUCCESS;
}

Status GetConfigStringSet(const nlohmann::json &json_obj, const char *const key,
                          std::unordered_set<std::string> &values) {
  values.clear();
  if (!json_obj.contains(key)) {
    return SUCCESS;
  }
  const auto &array = json_obj.at(key);
  if (!array.is_array()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s must be a string array.", key);
    return PARAM_INVALID;
  }
  for (const auto &item : array) {
    if (!item.is_string()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s has non-string item.", key);
      return PARAM_INVALID;
    }
    const auto value = item.get<std::string>();
    if (value.empty()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] %s has empty string item.", key);
      return PARAM_INVALID;
    }
    (void)values.emplace(value);
  }
  return SUCCESS;
}

Status LoadInputH2DOverlapManualPlan(const nlohmann::json &json_obj, InputH2DOverlapConfig &config) {
  if (!json_obj.contains("manual_plan")) {
    return SUCCESS;
  }
  const auto &manual_json = json_obj.at("manual_plan");
  if (!manual_json.is_object()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] manual_plan must be an object.");
    return PARAM_INVALID;
  }
  GE_CHK_STATUS_RET(CheckInputH2DOverlapManualPlanKeys(manual_json),
                    "[Check][InputH2DOverlapManualPlanKeys] failed.");
  if (!manual_json.contains("planned_ranges")) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] manual_plan misses planned_ranges.");
    return PARAM_INVALID;
  }
  const auto &ranges_json = manual_json.at("planned_ranges");
  if (!ranges_json.is_array()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] manual_plan.planned_ranges must be an array.");
    return PARAM_INVALID;
  }
  config.manual_planned_ranges.clear();
  for (const auto &range_json : ranges_json) {
    if (!range_json.is_object()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] manual planned range must be an object.");
      return PARAM_INVALID;
    }
    for (auto iter = range_json.begin(); iter != range_json.end(); ++iter) {
      if ((iter.key() != "begin") && (iter.key() != "end")) {
        GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] manual planned range has unsupported key:%s.",
               iter.key().c_str());
        return PARAM_INVALID;
      }
    }
    size_t begin = 0U;
    size_t end = 0U;
    GE_CHK_STATUS_RET(GetConfigSizeT(range_json, "begin", begin),
                      "[Get][InputH2DOverlapManualPlan] begin failed.");
    GE_CHK_STATUS_RET(GetConfigSizeT(range_json, "end", end),
                      "[Get][InputH2DOverlapManualPlan] end failed.");
    if (begin >= end) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] invalid manual planned range:[%zu,%zu).",
             begin, end);
      return PARAM_INVALID;
    }
    config.manual_planned_ranges.emplace_back(begin, end);
  }
  config.has_manual_plan = true;
  return SUCCESS;
}

Status LoadInputH2DOverlapDpEstimation(const nlohmann::json &json_obj, InputH2DOverlapDpEstimation &estimation) {
  if (!json_obj.contains("dp_estimation")) {
    return SUCCESS;
  }
  const auto &dp_json = json_obj.at("dp_estimation");
  if (!dp_json.is_object()) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] dp_estimation must be an object.");
    return PARAM_INVALID;
  }
  GE_CHK_STATUS_RET(CheckInputH2DOverlapDpEstimationKeys(dp_json),
                    "[Check][InputH2DOverlapDpEstimationKeys] failed.");
  GE_CHK_STATUS_RET(GetConfigDouble(dp_json, "compute_op_us", estimation.compute_op_us),
                    "[Get][InputH2DOverlapDpEstimation] compute_op_us failed.");
  GE_CHK_STATUS_RET(GetConfigDouble(dp_json, "h2d_peak_bandwidth_gbps", estimation.h2d_peak_bandwidth_gbps),
                    "[Get][InputH2DOverlapDpEstimation] h2d_peak_bandwidth_gbps failed.");
  GE_CHK_STATUS_RET(GetConfigDouble(dp_json, "h2d_large_alpha", estimation.h2d_large_alpha),
                    "[Get][InputH2DOverlapDpEstimation] h2d_large_alpha failed.");
  GE_CHK_STATUS_RET(GetConfigDouble(dp_json, "h2d_mid_alpha", estimation.h2d_mid_alpha),
                    "[Get][InputH2DOverlapDpEstimation] h2d_mid_alpha failed.");
  GE_CHK_STATUS_RET(GetConfigDouble(dp_json, "h2d_small_us", estimation.h2d_small_us),
                    "[Get][InputH2DOverlapDpEstimation] h2d_small_us failed.");
  GE_CHK_STATUS_RET(GetConfigUint64(dp_json, "h2d_small_threshold", estimation.h2d_small_threshold),
                    "[Get][InputH2DOverlapDpEstimation] h2d_small_threshold failed.");
  GE_CHK_STATUS_RET(GetConfigUint64(dp_json, "h2d_large_threshold", estimation.h2d_large_threshold),
                    "[Get][InputH2DOverlapDpEstimation] h2d_large_threshold failed.");
  GE_CHK_STATUS_RET(GetConfigDouble(dp_json, "batch_copy_base_us", estimation.batch_copy_base_us),
                    "[Get][InputH2DOverlapDpEstimation] batch_copy_base_us failed.");
  GE_CHK_STATUS_RET(GetConfigDouble(dp_json, "h2d_item_us", estimation.h2d_item_us),
                    "[Get][InputH2DOverlapDpEstimation] h2d_item_us failed.");
  GE_CHK_STATUS_RET(GetConfigDouble(dp_json, "event_us", estimation.event_us),
                    "[Get][InputH2DOverlapDpEstimation] event_us failed.");
  if ((estimation.h2d_peak_bandwidth_gbps <= 0.0) ||
      (estimation.h2d_large_alpha <= 0.0) ||
      (estimation.h2d_mid_alpha <= 0.0) ||
      (estimation.h2d_large_threshold < estimation.h2d_small_threshold)) {
    GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapDpEstimation] invalid h2d estimation values.");
    return PARAM_INVALID;
  }
  return SUCCESS;
}

bool HasInputH2DOverlapPlanFilter(const InputH2DOverlapConfig &config) {
  return (config.min_first_consumer_topo >= 0) || (config.max_first_consumer_topo >= 0) ||
         (config.min_group_bytes > 0U) || (config.max_group_bytes > 0U) ||
         !config.include_input_indexes.empty() || !config.exclude_input_indexes.empty() ||
         !config.include_input_names.empty() || !config.exclude_input_names.empty() ||
         !config.include_wait_points.empty() || !config.exclude_wait_points.empty();
}

Status LoadInputH2DOverlapConfig(const std::string &config_path, InputH2DOverlapConfig &config) {
  config = InputH2DOverlapConfig();
  if (config_path.empty()) {
    return SUCCESS;
  }
  GELOGI("[InputH2DOverlap] use config %s=%s.", kInputH2DOverlapOptionName, config_path.c_str());

  nlohmann::json json_obj;
  GE_CHK_STATUS_RET(ReadInputH2DOverlapConfigJson(config_path, json_obj), "[Read][InputH2DOverlapConfig] failed.");
  GE_CHK_STATUS_RET(CheckInputH2DOverlapConfigKeys(json_obj), "[Check][InputH2DOverlapConfigKeys] failed.");
  GE_CHK_STATUS_RET(GetConfigInt64(json_obj, "min_first_consumer_topo", config.min_first_consumer_topo),
                    "[Get][InputH2DOverlapConfig] min_first_consumer_topo failed.");
  GE_CHK_STATUS_RET(GetConfigInt64(json_obj, "max_first_consumer_topo", config.max_first_consumer_topo),
                    "[Get][InputH2DOverlapConfig] max_first_consumer_topo failed.");
  GE_CHK_STATUS_RET(GetConfigUint64(json_obj, "min_group_bytes", config.min_group_bytes),
                    "[Get][InputH2DOverlapConfig] min_group_bytes failed.");
  GE_CHK_STATUS_RET(GetConfigUint64(json_obj, "max_group_bytes", config.max_group_bytes),
                    "[Get][InputH2DOverlapConfig] max_group_bytes failed.");
  GE_CHK_STATUS_RET(GetConfigUint32Set(json_obj, "include_input_indexes", config.include_input_indexes),
                    "[Get][InputH2DOverlapConfig] include_input_indexes failed.");
  GE_CHK_STATUS_RET(GetConfigUint32Set(json_obj, "exclude_input_indexes", config.exclude_input_indexes),
                    "[Get][InputH2DOverlapConfig] exclude_input_indexes failed.");
  GE_CHK_STATUS_RET(GetConfigStringSet(json_obj, "include_input_names", config.include_input_names),
                    "[Get][InputH2DOverlapConfig] include_input_names failed.");
  GE_CHK_STATUS_RET(GetConfigStringSet(json_obj, "exclude_input_names", config.exclude_input_names),
                    "[Get][InputH2DOverlapConfig] exclude_input_names failed.");
  GE_CHK_STATUS_RET(GetConfigStringSet(json_obj, "include_wait_points", config.include_wait_points),
                    "[Get][InputH2DOverlapConfig] include_wait_points failed.");
  GE_CHK_STATUS_RET(GetConfigStringSet(json_obj, "exclude_wait_points", config.exclude_wait_points),
                    "[Get][InputH2DOverlapConfig] exclude_wait_points failed.");
  GE_CHK_STATUS_RET(LoadInputH2DOverlapManualPlan(json_obj, config), "[Load][InputH2DOverlapManualPlan] failed.");
  GE_CHK_STATUS_RET(LoadInputH2DOverlapDpEstimation(json_obj, config.dp_estimation),
                    "[Load][InputH2DOverlapDpEstimation] failed.");
  config.enabled = true;
  config.has_plan_filter = HasInputH2DOverlapPlanFilter(config);
  GELOGI("[InputH2DOverlap] loaded config:%s, include_input_index:%zu, exclude_input_index:%zu, "
         "include_input_name:%zu, exclude_input_name:%zu, include_wait:%zu, exclude_wait:%zu, manual_range:%zu, "
         "min_topo:%" PRId64 ", max_topo:%" PRId64 ", min_bytes:%" PRIu64
         ", max_bytes:%" PRIu64 ".",
         config_path.c_str(), config.include_input_indexes.size(), config.exclude_input_indexes.size(),
         config.include_input_names.size(), config.exclude_input_names.size(), config.include_wait_points.size(),
         config.exclude_wait_points.size(), config.manual_planned_ranges.size(), config.min_first_consumer_topo,
         config.max_first_consumer_topo, config.min_group_bytes, config.max_group_bytes);
  return SUCCESS;
}

bool IsInputMatchedByIndexOrName(const uint32_t input_index, const std::string &input_name,
                                 const std::unordered_set<uint32_t> &input_indexes,
                                 const std::unordered_set<std::string> &input_names) {
  return (input_indexes.find(input_index) != input_indexes.end()) || (input_names.find(input_name) != input_names.end());
}

bool HasInputIncludeFilter(const InputH2DOverlapConfig &config) {
  return !config.include_input_indexes.empty() || !config.include_input_names.empty();
}

bool IsInputIncludedByConfig(const uint32_t input_index, const std::string &input_name,
                             const InputH2DOverlapConfig &config) {
  if (!HasInputIncludeFilter(config)) {
    return true;
  }
  return IsInputMatchedByIndexOrName(input_index, input_name, config.include_input_indexes, config.include_input_names);
}

bool IsInputExcludedByConfig(const uint32_t input_index, const std::string &input_name,
                             const InputH2DOverlapConfig &config) {
  return IsInputMatchedByIndexOrName(input_index, input_name, config.exclude_input_indexes, config.exclude_input_names);
}

bool IsWaitPointExcludedByConfig(const InputH2DOverlapWaitPoint &wait_point, const InputH2DOverlapConfig &config) {
  return config.exclude_wait_points.find(wait_point.consumer_node_name) != config.exclude_wait_points.end();
}

bool HasExcludedWaitPoint(const InputH2DOverlapCandidateInput &input, const InputH2DOverlapConfig &config) {
  for (const auto &wait_point : input.wait_points) {
    if (IsWaitPointExcludedByConfig(wait_point, config)) {
      return true;
    }
  }
  return false;
}

bool IsWaitPointSetIncludedByConfig(const InputH2DOverlapCandidateInput &input,
                                    const InputH2DOverlapConfig &config) {
  if (config.include_wait_points.empty()) {
    return true;
  }
  for (const auto &wait_point : input.wait_points) {
    if (config.include_wait_points.find(wait_point.consumer_node_name) != config.include_wait_points.end()) {
      return true;
    }
  }
  return false;
}

void ApplyInputH2DOverlapCandidateConfig(const InputH2DOverlapConfig &config,
                                         InputH2DOverlapCandidatePlan &candidate_plan) {
  if (!config.has_plan_filter || candidate_plan.inputs.empty()) {
    return;
  }
  const size_t before_input_count = candidate_plan.inputs.size();
  const size_t before_wait_point_count = candidate_plan.WaitPointCount();
  std::vector<InputH2DOverlapCandidateInput> filtered_inputs;
  filtered_inputs.reserve(candidate_plan.inputs.size());
  for (auto &input : candidate_plan.inputs) {
    if (IsInputExcludedByConfig(input.input_index, input.data_node_name, config) ||
        !IsInputIncludedByConfig(input.input_index, input.data_node_name, config) ||
        HasExcludedWaitPoint(input, config) || !IsWaitPointSetIncludedByConfig(input, config)) {
      GELOGD("[InputH2DOverlap] config filters input:%u, data:%s.", input.input_index, input.data_node_name.c_str());
      continue;
    }
    filtered_inputs.emplace_back(std::move(input));
  }
  candidate_plan.inputs = std::move(filtered_inputs);
  GELOGI("[InputH2DOverlap] config filters candidates, input_count:%zu->%zu, wait_point_count:%zu->%zu.",
         before_input_count, candidate_plan.inputs.size(), before_wait_point_count, candidate_plan.WaitPointCount());
}

bool IsCopyGroupMatchedByConfig(const InputH2DOverlapCopyGroup &group, const InputH2DOverlapConfig &config) {
  if (!config.has_plan_filter) {
    return true;
  }
  const int64_t first_consumer_topo = GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(group);
  if ((config.min_first_consumer_topo >= 0) && (first_consumer_topo < config.min_first_consumer_topo)) {
    return false;
  }
  if ((config.max_first_consumer_topo >= 0) && (first_consumer_topo > config.max_first_consumer_topo)) {
    return false;
  }

  const uint64_t group_bytes = GetInputH2DOverlapCopyGroupBytes(group);
  if ((config.min_group_bytes > 0U) && (group_bytes < config.min_group_bytes)) {
    return false;
  }
  return (config.max_group_bytes == 0U) || (group_bytes <= config.max_group_bytes);
}

void ApplyInputH2DOverlapConfig(const InputH2DOverlapConfig &config,
                                InputH2DOverlapCopyGroupPlan &group_plan) {
  if (!config.has_plan_filter || group_plan.groups.empty()) {
    return;
  }
  const size_t before_group_count = group_plan.groups.size();
  const size_t before_input_count = group_plan.InputCount();
  const size_t before_wait_point_count = group_plan.WaitPointCount();
  std::vector<InputH2DOverlapCopyGroup> filtered_groups;
  filtered_groups.reserve(group_plan.groups.size());
  for (size_t group_index = 0U; group_index < group_plan.groups.size(); ++group_index) {
    auto &group = group_plan.groups[group_index];
    if (!IsCopyGroupMatchedByConfig(group, config)) {
      const auto inputs = BuildInputH2DOverlapInputSummary(group);
      const auto wait_points = BuildInputH2DOverlapWaitSummary(group);
      GELOGD("[InputH2DOverlap] config filters group:%zu, bytes:%" PRIu64 ", first_consumer_topo:%" PRId64
             ", inputs:%s, wait_points:%s.",
             group_index, GetInputH2DOverlapCopyGroupBytes(group),
             GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(group),
             inputs.c_str(), wait_points.c_str());
      continue;
    }
    filtered_groups.emplace_back(std::move(group));
  }
  group_plan.groups = std::move(filtered_groups);
  GELOGI("[InputH2DOverlap] config filters copy groups, group_count:%zu->%zu, input_count:%zu->%zu, "
         "wait_point_count:%zu->%zu.",
         before_group_count, group_plan.groups.size(), before_input_count, group_plan.InputCount(),
         before_wait_point_count, group_plan.WaitPointCount());
}

double EstimateInputH2DOverlapH2DUs(const uint64_t bytes, const InputH2DOverlapDpEstimation &estimation) {
  if (bytes < estimation.h2d_small_threshold) {
    return estimation.h2d_small_us;
  }
  const double alpha = (bytes > estimation.h2d_large_threshold) ? estimation.h2d_large_alpha :
                                                            estimation.h2d_mid_alpha;
  return static_cast<double>(bytes) / (estimation.h2d_peak_bandwidth_gbps * 1000.0 * alpha);
}

double EstimateInputH2DOverlapLegacyGroupUs(const InputH2DOverlapCopyGroup &group,
                                            const InputH2DOverlapDpEstimation &estimation) {
  double estimate_us = 0.0;
  for (const auto &input : group.inputs) {
    estimate_us += EstimateInputH2DOverlapH2DUs(input.size, estimation);
  }
  return estimate_us;
}

double EstimateInputH2DOverlapPlannedGroupUs(const InputH2DOverlapCopyGroup &group,
                                             const InputH2DOverlapDpEstimation &estimation) {
  return estimation.batch_copy_base_us + EstimateInputH2DOverlapLegacyGroupUs(group, estimation) +
         (static_cast<double>(group.inputs.size()) * estimation.h2d_item_us);
}

double EstimateInputH2DOverlapEventUs(const InputH2DOverlapCopyGroup &group,
                                      const InputH2DOverlapDpEstimation &estimation) {
  return static_cast<double>(group.wait_points.size()) * estimation.event_us;
}

double EstimateInputH2DOverlapComputeCoverUs(const int64_t current_topo,
                                             const int64_t previous_topo,
                                             const InputH2DOverlapDpEstimation &estimation) {
  if ((current_topo < 0) || (previous_topo < 0) || (current_topo <= previous_topo)) {
    return 0.0;
  }
  return static_cast<double>(current_topo - previous_topo) * estimation.compute_op_us;
}

bool IsInputH2DOverlapSingleLogicalStreamPlan(const InputH2DOverlapCopyGroupPlan &group_plan) {
  int64_t logical_stream_id = -1;
  for (const auto &group : group_plan.groups) {
    if (group.wait_points.size() != 1U) {
      return false;
    }
    const auto group_stream_id = group.wait_points[0].logical_stream_id;
    if (group_stream_id < 0) {
      return false;
    }
    if (logical_stream_id < 0) {
      logical_stream_id = group_stream_id;
      continue;
    }
    if (logical_stream_id != group_stream_id) {
      return false;
    }
  }
  return true;
}

bool IsInputH2DOverlapDominated(const InputH2DOverlapDpState &lhs, const InputH2DOverlapDpState &rhs) {
  return (lhs.sync_us >= rhs.sync_us) && (lhs.worker_us >= rhs.worker_us) &&
         (lhs.max_delay_us >= rhs.max_delay_us);
}

double GetInputH2DOverlapDpStateCost(const InputH2DOverlapDpState &state) {
  return state.sync_us + state.max_delay_us;
}

bool IsInputH2DOverlapWaitPointBefore(const InputH2DOverlapWaitPoint &lhs,
                                      const InputH2DOverlapWaitPoint &rhs) {
  if (lhs.consumer_topo_index != rhs.consumer_topo_index) {
    if (lhs.consumer_topo_index < 0) {
      return false;
    }
    if (rhs.consumer_topo_index < 0) {
      return true;
    }
    return lhs.consumer_topo_index < rhs.consumer_topo_index;
  }
  return lhs.consumer_node_name < rhs.consumer_node_name;
}

void AddEarliestInputH2DOverlapWaitPoint(const InputH2DOverlapWaitPoint &wait_point,
                                         std::map<int64_t, InputH2DOverlapWaitPoint> &stream_to_wait_point) {
  const auto iter = stream_to_wait_point.find(wait_point.logical_stream_id);
  if ((iter == stream_to_wait_point.end()) || IsInputH2DOverlapWaitPointBefore(wait_point, iter->second)) {
    stream_to_wait_point[wait_point.logical_stream_id] = wait_point;
  }
}

void AddInputH2DOverlapDpState(std::vector<InputH2DOverlapDpState> &states, InputH2DOverlapDpState &&new_state) {
  for (const auto &state : states) {
    if (IsInputH2DOverlapDominated(new_state, state)) {
      return;
    }
  }
  states.erase(std::remove_if(states.begin(), states.end(),
                              [&new_state](const InputH2DOverlapDpState &state) {
                                return IsInputH2DOverlapDominated(state, new_state);
                              }),
               states.end());
  states.emplace_back(std::move(new_state));
  if (states.size() <= kInputH2DOverlapDpMaxStateCount) {
    return;
  }
  std::stable_sort(states.begin(), states.end(),
                   [](const InputH2DOverlapDpState &lhs, const InputH2DOverlapDpState &rhs) {
                     return GetInputH2DOverlapDpStateCost(lhs) < GetInputH2DOverlapDpStateCost(rhs);
                   });
  states.resize(kInputH2DOverlapDpMaxStateCount);
}

InputH2DOverlapCopyGroup MergeInputH2DOverlapCopyGroupRange(const InputH2DOverlapCopyGroupPlan &group_plan,
                                                            const size_t begin,
                                                            const size_t end) {
  InputH2DOverlapCopyGroup merged_group;
  std::map<int64_t, InputH2DOverlapWaitPoint> stream_to_wait_point;
  for (size_t group_index = begin; group_index < end; ++group_index) {
    const auto &group = group_plan.groups[group_index];
    merged_group.inputs.insert(merged_group.inputs.end(), group.inputs.begin(), group.inputs.end());
    for (const auto &wait_point : group.wait_points) {
      AddEarliestInputH2DOverlapWaitPoint(wait_point, stream_to_wait_point);
    }
  }
  for (const auto &stream_and_wait_point : stream_to_wait_point) {
    merged_group.wait_points.emplace_back(stream_and_wait_point.second);
  }
  return merged_group;
}

Status ApplyInputH2DOverlapManualPlan(const std::string &graph_name,
                                      const InputH2DOverlapConfig &config,
                                      InputH2DOverlapCopyGroupPlan &group_plan) {
  if (!config.has_manual_plan) {
    return SUCCESS;
  }
  const size_t before_group_count = group_plan.groups.size();
  const size_t before_input_count = group_plan.InputCount();
  const size_t before_wait_point_count = group_plan.WaitPointCount();
  auto planned_ranges = config.manual_planned_ranges;
  std::sort(planned_ranges.begin(), planned_ranges.end());

  size_t previous_end = 0U;
  std::vector<InputH2DOverlapCopyGroup> planned_groups;
  planned_groups.reserve(planned_ranges.size());
  for (const auto &range : planned_ranges) {
    if ((range.first >= range.second) || (range.second > group_plan.groups.size())) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapManualPlan] invalid planned range:[%zu,%zu), "
             "base_group_count:%zu, graph:%s.",
             range.first, range.second, group_plan.groups.size(), graph_name.c_str());
      return PARAM_INVALID;
    }
    if (range.first < previous_end) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapManualPlan] overlapped planned range:[%zu,%zu), "
             "previous_end:%zu, graph:%s.",
             range.first, range.second, previous_end, graph_name.c_str());
      return PARAM_INVALID;
    }
    auto merged_group = MergeInputH2DOverlapCopyGroupRange(group_plan, range.first, range.second);
    const auto inputs = BuildInputH2DOverlapInputSummary(merged_group);
    const auto wait_points = BuildInputH2DOverlapWaitSummary(merged_group);
    GELOGI("[InputH2DOverlap] manual plan range wait, range:[%zu,%zu), wait_point_count:%zu, "
           "first_consumer_topo:%" PRId64 ", wait_points:%s.",
           range.first, range.second, merged_group.wait_points.size(),
           GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(merged_group), wait_points.c_str());
    GELOGI("[InputH2DOverlap] manual plan range:[%zu,%zu), input_count:%zu, wait_point_count:%zu, "
           "bytes:%" PRIu64 ", wait_points:%s, inputs:%s.",
           range.first, range.second, merged_group.inputs.size(), merged_group.wait_points.size(),
           GetInputH2DOverlapCopyGroupBytes(merged_group), wait_points.c_str(), inputs.c_str());
    planned_groups.emplace_back(std::move(merged_group));
    previous_end = range.second;
  }

  group_plan.groups = std::move(planned_groups);
  GELOGI("[InputH2DOverlap] manual plan admits copy groups, graph:%s, group_count:%zu->%zu, "
         "input_count:%zu->%zu, wait_point_count:%zu->%zu.",
         graph_name.c_str(), before_group_count, group_plan.groups.size(), before_input_count,
         group_plan.InputCount(), before_wait_point_count, group_plan.WaitPointCount());
  return SUCCESS;
}

std::unordered_set<size_t> GetPlannedGroupIndexes(const InputH2DOverlapDpState &state) {
  std::unordered_set<size_t> planned_group_indexes;
  for (const auto &range : state.planned_group_ranges) {
    for (size_t group_index = range.first; group_index < range.second; ++group_index) {
      (void)planned_group_indexes.emplace(group_index);
    }
  }
  return planned_group_indexes;
}

void LogInputH2DOverlapDpErrorSummary(const std::string &graph_name,
                                      const InputH2DOverlapDpEstimation &estimation,
                                      const InputH2DOverlapCopyGroupPlan &group_plan,
                                      const std::vector<InputH2DOverlapDpGroupEstimate> &group_estimates,
                                      const std::vector<std::vector<double>> &planned_interval_us,
                                      const std::vector<std::vector<double>> &event_interval_us,
                                      const std::vector<double> &compute_cover_to_group,
                                      const std::unordered_set<size_t> &planned_group_indexes,
                                      const InputH2DOverlapDpState &best_state) {
  if (!IsInputH2DOverlapErrorSummaryEnabled()) {
    return;
  }
  size_t legacy_group_count = 0U;
  size_t legacy_input_count = 0U;
  uint64_t legacy_bytes = 0U;
  uint64_t planned_bytes = 0U;
  for (size_t group_index = 0U; group_index < group_plan.groups.size(); ++group_index) {
    const auto &group = group_plan.groups[group_index];
    const uint64_t group_bytes = GetInputH2DOverlapCopyGroupBytes(group);
    if (planned_group_indexes.find(group_index) != planned_group_indexes.end()) {
      planned_bytes = AccumulateInputH2DOverlapBytes(planned_bytes, group_bytes);
    } else {
      ++legacy_group_count;
      legacy_input_count += group.inputs.size();
      legacy_bytes = AccumulateInputH2DOverlapBytes(legacy_bytes, group_bytes);
    }
  }
  GELOGE(FAILED, "[InputH2DOverlap][TEMP_DFX] default dp summary, graph:%s, base_group_count:%zu, input_count:%zu, "
         "planned_group_count:%zu, planned_base_group_count:%zu, planned_bytes:%" PRIu64
         ", legacy_group_count:%zu, legacy_input_count:%zu, legacy_bytes:%" PRIu64
         ", estimate_sync_us:%f, estimate_worker_us:%f, "
         "estimate_max_delay_us:%f, "
         "estimate_total_us:%f, compute_op_us:%f, h2d_peak_bandwidth_gbps:%f, "
         "h2d_large_alpha:%f, h2d_mid_alpha:%f, h2d_small_us:%f, h2d_small_threshold:%" PRIu64
         ", h2d_large_threshold:%" PRIu64 ", batch_copy_base_us:%f, h2d_item_us:%f, event_us:%f.",
         graph_name.c_str(), group_plan.groups.size(), group_plan.InputCount(),
         best_state.planned_group_ranges.size(), planned_group_indexes.size(), planned_bytes,
         legacy_group_count, legacy_input_count, legacy_bytes,
         best_state.sync_us, best_state.worker_us, best_state.max_delay_us,
         GetInputH2DOverlapDpStateCost(best_state), estimation.compute_op_us, estimation.h2d_peak_bandwidth_gbps,
         estimation.h2d_large_alpha, estimation.h2d_mid_alpha, estimation.h2d_small_us,
         estimation.h2d_small_threshold, estimation.h2d_large_threshold, estimation.batch_copy_base_us,
         estimation.h2d_item_us, estimation.event_us);
  for (size_t group_index = 0U; group_index < group_plan.groups.size(); ++group_index) {
    const auto &group = group_plan.groups[group_index];
    const auto &estimate = group_estimates[group_index];
    const auto inputs = BuildInputH2DOverlapInputSummary(group);
    const auto wait_points = BuildInputH2DOverlapWaitSummary(group);
    const bool planned = (planned_group_indexes.find(group_index) != planned_group_indexes.end());
    GELOGE(FAILED, "[InputH2DOverlap][TEMP_DFX] default dp group[%zu], decision:%s, bytes:%" PRIu64
           ", input_count:%zu, wait_point_count:%zu, first_consumer_topo:%" PRId64
           ", estimate_legacy_us:%f, estimate_planned_us:%f"
           ", estimate_event_us:%f, estimate_cover_us:%f, inputs:%s, wait_points:%s.",
           group_index, planned ? "planned" : "legacy", GetInputH2DOverlapCopyGroupBytes(group),
           group.inputs.size(), group.wait_points.size(), GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(group),
           estimate.legacy_us, estimate.planned_us, estimate.event_us, estimate.cover_us,
           inputs.c_str(), wait_points.c_str());
  }

  size_t planned_range_index = 0U;
  size_t group_index = 0U;
  double sync_us = 0.0;
  double worker_us = 0.0;
  double max_delay_us = 0.0;
  while (group_index < group_plan.groups.size()) {
    if ((planned_range_index < best_state.planned_group_ranges.size()) &&
        (best_state.planned_group_ranges[planned_range_index].first == group_index)) {
      const auto &range = best_state.planned_group_ranges[planned_range_index];
      const auto merged_group = MergeInputH2DOverlapCopyGroupRange(group_plan, range.first, range.second);
      const double range_planned_us = planned_interval_us[range.first][range.second];
      const double range_event_us = event_interval_us[range.first][range.second];
      const double worker_before_us = worker_us;
      worker_us += range_planned_us + range_event_us;
      const double cover_to_first_wait_us = compute_cover_to_group[range.first];
      const double exposed_delay_us = std::max(0.0, worker_us - sync_us - cover_to_first_wait_us);
      max_delay_us = std::max(max_delay_us, exposed_delay_us);
      const auto inputs = BuildInputH2DOverlapInputSummary(merged_group);
      const auto wait_points = BuildInputH2DOverlapWaitSummary(merged_group);
      GELOGE(FAILED, "[InputH2DOverlap][TEMP_DFX] default dp planned range wait[%zu], "
             "base_group_range:[%zu,%zu), final_wait_point_count:%zu, first_consumer_topo:%" PRId64
             ", wait_points:%s.",
             planned_range_index, range.first, range.second, merged_group.wait_points.size(),
             GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(merged_group), wait_points.c_str());
      GELOGE(FAILED, "[InputH2DOverlap][TEMP_DFX] default dp planned range[%zu], base_group_range:[%zu,%zu), "
             "base_group_count:%zu, input_count:%zu, bytes:%" PRIu64 ", final_wait_point_count:%zu, "
             "first_consumer_topo:%" PRId64 ", estimate_h2d_us:%f, estimate_event_us:%f, "
             "estimate_worker_before_us:%f, estimate_worker_after_us:%f, estimate_sync_before_us:%f, "
             "estimate_cover_to_first_wait_us:%f, estimate_exposed_delay_us:%f, estimate_max_delay_us:%f, "
             "wait_points:%s, inputs:%s.",
             planned_range_index, range.first, range.second, range.second - range.first, merged_group.inputs.size(),
             GetInputH2DOverlapCopyGroupBytes(merged_group), merged_group.wait_points.size(),
             GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(merged_group), range_planned_us, range_event_us,
             worker_before_us, worker_us, sync_us, cover_to_first_wait_us, exposed_delay_us, max_delay_us,
             wait_points.c_str(), inputs.c_str());
      group_index = range.second;
      ++planned_range_index;
      continue;
    }
    sync_us += group_estimates[group_index].legacy_us;
    ++group_index;
  }
}

void ApplyInputH2DOverlapDefaultDp(const std::string &graph_name,
                                   const InputH2DOverlapDpEstimation &estimation,
                                   const int64_t stream_num,
                                   InputH2DOverlapCopyGroupPlan &group_plan) {
  if (group_plan.groups.empty()) {
    return;
  }
  if (stream_num > 1) {
    GELOGW("[InputH2DOverlap] default dp skips graph:%s because graph has multiple allocated streams, "
           "stream_num:%" PRId64 ". Current cost model assumes single logical stream and cannot guarantee "
           "no-regression on multi-stream graphs. Keep original input copy path.",
           graph_name.c_str(), stream_num);
    group_plan.groups.clear();
    return;
  }
  if (!IsInputH2DOverlapSingleLogicalStreamPlan(group_plan)) {
    GELOGI("[InputH2DOverlap] default dp skips graph:%s because planned wait points are not single logical stream. "
           "Keep original input copy path.",
           graph_name.c_str());
    group_plan.groups.clear();
    return;
  }

  std::vector<InputH2DOverlapDpGroupEstimate> group_estimates;
  group_estimates.reserve(group_plan.groups.size());
  std::vector<double> legacy_prefix(group_plan.groups.size() + 1U, 0.0);
  std::vector<size_t> input_count_prefix(group_plan.groups.size() + 1U, 0U);
  std::vector<double> compute_cover_to_group(group_plan.groups.size(), 0.0);
  double cumulative_compute_cover_us = 0.0;
  for (size_t group_index = 0U; group_index < group_plan.groups.size(); ++group_index) {
    const auto &group = group_plan.groups[group_index];
    const double legacy_us = EstimateInputH2DOverlapLegacyGroupUs(group, estimation);
    const double planned_us = EstimateInputH2DOverlapPlannedGroupUs(group, estimation);
    const double event_us = EstimateInputH2DOverlapEventUs(group, estimation);
    const int64_t current_topo = GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(group);
    const int64_t previous_topo = (group_index == 0U) ? current_topo :
        GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(group_plan.groups[group_index - 1U]);
    const double cover_us = EstimateInputH2DOverlapComputeCoverUs(current_topo, previous_topo, estimation);
    cumulative_compute_cover_us += cover_us;
    compute_cover_to_group[group_index] = cumulative_compute_cover_us;
    legacy_prefix[group_index + 1U] = legacy_prefix[group_index] + legacy_us;
    input_count_prefix[group_index + 1U] = input_count_prefix[group_index] + group.inputs.size();
    group_estimates.push_back({legacy_us, planned_us, event_us, cover_us, current_topo});
  }
  std::vector<std::vector<double>> planned_interval_us(group_plan.groups.size(),
                                                       std::vector<double>(group_plan.groups.size() + 1U, 0.0));
  std::vector<std::vector<double>> event_interval_us(group_plan.groups.size(),
                                                     std::vector<double>(group_plan.groups.size() + 1U, 0.0));
  for (size_t begin = 0U; begin < group_plan.groups.size(); ++begin) {
    std::map<int64_t, InputH2DOverlapWaitPoint> stream_to_wait_point;
    for (size_t end = begin + 1U; end <= group_plan.groups.size(); ++end) {
      for (const auto &wait_point : group_plan.groups[end - 1U].wait_points) {
        AddEarliestInputH2DOverlapWaitPoint(wait_point, stream_to_wait_point);
      }
      const size_t input_count = input_count_prefix[end] - input_count_prefix[begin];
      planned_interval_us[begin][end] =
          estimation.batch_copy_base_us + legacy_prefix[end] - legacy_prefix[begin] +
          (static_cast<double>(input_count) * estimation.h2d_item_us);
      event_interval_us[begin][end] = static_cast<double>(stream_to_wait_point.size()) * estimation.event_us;
    }
  }

  std::vector<std::vector<InputH2DOverlapDpState>> dp(group_plan.groups.size() + 1U);
  dp[0].emplace_back();
  for (size_t group_index = 0U; group_index < group_plan.groups.size(); ++group_index) {
    for (const auto &state : dp[group_index]) {
      auto legacy_state = state;
      legacy_state.sync_us += group_estimates[group_index].legacy_us;
      AddInputH2DOverlapDpState(dp[group_index + 1U], std::move(legacy_state));

      for (size_t end = group_index + 1U; end <= group_plan.groups.size(); ++end) {
        auto planned_state = state;
        const double range_planned_us = planned_interval_us[group_index][end];
        const double range_event_us = event_interval_us[group_index][end];
        planned_state.worker_us += range_planned_us + range_event_us;
        const double exposed_delay_us =
            std::max(0.0, planned_state.worker_us - planned_state.sync_us - compute_cover_to_group[group_index]);
        planned_state.max_delay_us = std::max(planned_state.max_delay_us, exposed_delay_us);
        planned_state.planned_group_ranges.emplace_back(group_index, end);
        AddInputH2DOverlapDpState(dp[end], std::move(planned_state));
      }
    }
  }

  auto &final_states = dp[group_plan.groups.size()];
  auto best_iter = std::min_element(final_states.begin(), final_states.end(),
                                    [](const InputH2DOverlapDpState &lhs, const InputH2DOverlapDpState &rhs) {
                                      return GetInputH2DOverlapDpStateCost(lhs) <
                                             GetInputH2DOverlapDpStateCost(rhs);
                                    });
  if (best_iter == final_states.end() || best_iter->planned_group_ranges.empty()) {
    GELOGI("[InputH2DOverlap] default dp filters all copy groups, graph:%s. Keep original input copy path.",
           graph_name.c_str());
    group_plan.groups.clear();
    return;
  }

  const size_t before_group_count = group_plan.groups.size();
  const size_t before_input_count = group_plan.InputCount();
  const size_t before_wait_point_count = group_plan.WaitPointCount();
  const uint64_t before_total_bytes = GetInputH2DOverlapPlannedTotalBytes(group_plan);
  const auto planned_group_indexes = GetPlannedGroupIndexes(*best_iter);
  uint64_t planned_bytes = 0U;
  uint64_t legacy_bytes = 0U;
  size_t legacy_group_count = 0U;
  size_t legacy_input_count = 0U;
  for (size_t group_index = 0U; group_index < group_plan.groups.size(); ++group_index) {
    const auto &group = group_plan.groups[group_index];
    const uint64_t group_bytes = GetInputH2DOverlapCopyGroupBytes(group);
    if (planned_group_indexes.find(group_index) != planned_group_indexes.end()) {
      planned_bytes = AccumulateInputH2DOverlapBytes(planned_bytes, group_bytes);
    } else {
      ++legacy_group_count;
      legacy_input_count += group.inputs.size();
      legacy_bytes = AccumulateInputH2DOverlapBytes(legacy_bytes, group_bytes);
    }
  }
  LogInputH2DOverlapDpErrorSummary(graph_name, estimation, group_plan, group_estimates, planned_interval_us,
                                   event_interval_us, compute_cover_to_group, planned_group_indexes, *best_iter);
  std::vector<InputH2DOverlapCopyGroup> planned_groups;
  planned_groups.reserve(best_iter->planned_group_ranges.size());
  for (const auto &range : best_iter->planned_group_ranges) {
    planned_groups.emplace_back(MergeInputH2DOverlapCopyGroupRange(group_plan, range.first, range.second));
  }
  group_plan.groups = std::move(planned_groups);
  GELOGI("[InputH2DOverlap] default dp admits copy groups, graph:%s, group_count:%zu->%zu, "
         "input_count:%zu->%zu, wait_point_count:%zu->%zu, planned_total_bytes:%" PRIu64 "->%" PRIu64
         ", planned_bytes:%" PRIu64 ", legacy_group_count:%zu, legacy_input_count:%zu, legacy_bytes:%" PRIu64
         ", estimate_sync_us:%f, estimate_worker_us:%f, estimate_max_delay_us:%f, estimate_total_us:%f.",
         graph_name.c_str(), before_group_count, group_plan.groups.size(), before_input_count,
         group_plan.InputCount(), before_wait_point_count, group_plan.WaitPointCount(), before_total_bytes,
         GetInputH2DOverlapPlannedTotalBytes(group_plan), planned_bytes, legacy_group_count, legacy_input_count,
         legacy_bytes, best_iter->sync_us, best_iter->worker_us,
         best_iter->max_delay_us, GetInputH2DOverlapDpStateCost(*best_iter));
}

int64_t GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(const InputH2DOverlapCopyGroup &group) {
  int64_t first_consumer_topo_index = -1;
  for (const auto &wait_point : group.wait_points) {
    if ((first_consumer_topo_index < 0) || (wait_point.consumer_topo_index < first_consumer_topo_index)) {
      first_consumer_topo_index = wait_point.consumer_topo_index;
    }
  }
  return first_consumer_topo_index;
}

void AppendInputH2DOverlapItem(std::string &items, const std::string &item) {
  if (!items.empty()) {
    items += ",";
  }
  items += item;
}

std::string BuildInputH2DOverlapInputSummary(const InputH2DOverlapCopyGroup &group) {
  std::string inputs;
  for (const auto &input : group.inputs) {
    AppendInputH2DOverlapItem(inputs, std::to_string(input.input_index) + "(" + input.data_node_name +
                                      ",bytes:" + std::to_string(input.size) + ")");
  }
  return inputs;
}

std::string BuildInputH2DOverlapWaitSummary(const InputH2DOverlapCopyGroup &group) {
  std::string wait_points;
  for (const auto &wait_point : group.wait_points) {
    AppendInputH2DOverlapItem(wait_points, wait_point.consumer_node_name +
                                               "(stream:" + std::to_string(wait_point.logical_stream_id) +
                                               ",topo:" + std::to_string(wait_point.consumer_topo_index) + ")");
  }
  return wait_points;
}

void LogInputH2DOverlapPlanSummary(const InputH2DOverlapOption option,
                                   const InputH2DOverlapCopyGroupPlan &group_plan,
                                   const std::string &graph_name) {
  const uint64_t planned_total_bytes = GetInputH2DOverlapPlannedTotalBytes(group_plan);
  const uint64_t non_first_group_bytes = GetInputH2DOverlapNonFirstGroupBytes(group_plan);
  GELOGI("[InputH2DOverlap] plan admitted graph:%s, mode:%s, group_count:%zu, input_count:%zu, "
         "wait_point_count:%zu, planned_total_bytes:%" PRIu64 ", non_first_group_bytes:%" PRIu64
         ", copy_stream_record_count:%zu.",
         graph_name.c_str(), InputH2DOverlapOptionToString(option), group_plan.groups.size(),
         group_plan.InputCount(), group_plan.WaitPointCount(), planned_total_bytes, non_first_group_bytes,
         group_plan.WaitPointCount());
  for (size_t group_index = 0U; group_index < group_plan.groups.size(); ++group_index) {
    const auto &group = group_plan.groups[group_index];
    const auto inputs = BuildInputH2DOverlapInputSummary(group);
    const auto wait_points = BuildInputH2DOverlapWaitSummary(group);
    GELOGI("[InputH2DOverlap] plan group[%zu], bytes:%" PRIu64 ", first_consumer_topo:%" PRId64
           ", inputs:%s, wait_points:%s.",
           group_index, GetInputH2DOverlapCopyGroupBytes(group),
           GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(group), inputs.c_str(), wait_points.c_str());
  }
}

Status CheckInputH2DOverlapHardwareLimit(const InputH2DOverlapCopyGroupPlan &group_plan,
                                         const StreamAllocator &stream_allocator,
                                         const std::string &graph_name,
                                         bool &admitted) {
  admitted = false;
  const size_t copy_stream_record_count = group_plan.WaitPointCount();
  uint32_t max_normal_stream_count = 0U;
  uint32_t max_normal_task_count = 0U;
  GE_CHK_STATUS_RET(stream_allocator.GetMaxStreamAndTask(false, max_normal_stream_count, max_normal_task_count),
                    "[Get][MaxStreamAndTask] failed, graph:%s.", graph_name.c_str());
  if (copy_stream_record_count > static_cast<size_t>(max_normal_task_count)) {
    GELOGI("[InputH2DOverlap] hardware rejects graph:%s because copy stream record count:%zu exceeds "
           "normal stream task limit:%u. Keep original input copy path.",
           graph_name.c_str(), copy_stream_record_count, max_normal_task_count);
    return SUCCESS;
  }
  admitted = true;
  return SUCCESS;
}

Status BuildPendingPlanIfEnabled(
    const ComputeGraphPtr &compute_graph, const std::map<uint64_t, size_t> &mem_type_to_mem_offset,
    const size_t zero_copy_mem_size, const std::vector<std::vector<int64_t>> &sub_mem_offsets,
    const StreamAllocator &stream_allocator, InputH2DOverlapPendingPlan &pending_plan) {
  GE_CHECK_NOTNULL(compute_graph);
  pending_plan = InputH2DOverlapPendingPlan();
  InputH2DOverlapOption selected_option = InputH2DOverlapOption::kDisabled;
  std::string config_path;
  GE_CHK_STATUS_RET(GetInputH2DOverlapOption(selected_option, config_path), "[Get][InputH2DOverlapOption] failed.");
  if (selected_option == InputH2DOverlapOption::kDisabled) {
    return SUCCESS;
  }
  std::string dynamic_graph_name;
  if (IsInputH2DOverlapDynamicShapeGraph(compute_graph, dynamic_graph_name)) {
    GELOGE(UNSUPPORTED, "[Check][InputH2DOverlap] dynamic shape is not supported, graph:%s, dynamic graph:%s, mode:%s.",
           compute_graph->GetName().c_str(), dynamic_graph_name.c_str(),
           InputH2DOverlapOptionToString(selected_option));
    return UNSUPPORTED;
  }
  InputH2DOverlapCandidatePlan candidate_plan;
  GE_ASSERT_SUCCESS(AnalyzeInputs(compute_graph, candidate_plan), "[Analyze][InputH2DOverlapInputs] failed.");
  InputH2DOverlapConfig overlap_config;
  GE_CHK_STATUS_RET(LoadInputH2DOverlapConfig(config_path, overlap_config), "[Load][InputH2DOverlapConfig] failed.");
  ApplyInputH2DOverlapCandidateConfig(overlap_config, candidate_plan);
  if (candidate_plan.empty()) {
    GELOGI("[InputH2DOverlap] compiler feature gate is enabled in %s mode for graph:%s, "
           "but no eligible input candidate is found. Keep original input copy path.",
           InputH2DOverlapOptionToString(selected_option), compute_graph->GetName().c_str());
    return SUCCESS;
  }

  std::vector<InputH2DOverlapCopyInfo> copy_infos;
  if (sub_mem_offsets.empty()) {
    const auto feature_map_size = GetDefaultFeatureMapMemorySize(mem_type_to_mem_offset, zero_copy_mem_size);
    const auto feature_map_allocation_base_id =
        GetInputH2DOverlapFeatureMapAllocationBaseId(compute_graph, feature_map_size);
    GE_CHK_STATUS_RET(BuildCopyInfosFromFeatureMap(
        candidate_plan, feature_map_allocation_base_id, feature_map_size, copy_infos),
        "[Build][InputH2DOverlapCopyInfos] failed.");
  } else {
    GELOGD("[InputH2DOverlap] sub memory info is present. Use runtime-resolved copy info for planned inputs.");
  }
  InputH2DOverlapCopyGroupPlan group_plan;
  GE_ASSERT_SUCCESS(SelectInputs(candidate_plan, copy_infos, group_plan),
                    "[Select][InputH2DOverlapInputs] failed.");
  ApplyInputH2DOverlapConfig(overlap_config, group_plan);
  if (overlap_config.has_manual_plan) {
    GE_CHK_STATUS_RET(ApplyInputH2DOverlapManualPlan(compute_graph->GetName(), overlap_config, group_plan),
                      "[Apply][InputH2DOverlapManualPlan] failed.");
  } else if (!overlap_config.has_plan_filter) {
    ApplyInputH2DOverlapDefaultDp(compute_graph->GetName(), overlap_config.dp_estimation,
                                  stream_allocator.GetStreamNum(), group_plan);
  }
  if (group_plan.empty()) {
    GELOGI("[InputH2DOverlap] compiler feature gate is enabled in %s mode for graph:%s. "
           "Built candidates, input_count:%zu, wait_point_count:%zu, but no input is admitted. "
           "Keep original input copy path.",
           InputH2DOverlapOptionToString(selected_option), compute_graph->GetName().c_str(),
           candidate_plan.inputs.size(), candidate_plan.WaitPointCount());
    return SUCCESS;
  }
  bool hardware_admitted = false;
  GE_CHK_STATUS_RET(CheckInputH2DOverlapHardwareLimit(group_plan, stream_allocator,
                                                      compute_graph->GetName(), hardware_admitted),
                    "[Check][InputH2DOverlapHardwareLimit] failed.");
  if (!hardware_admitted) {
    return SUCCESS;
  }
  LogInputH2DOverlapPlanSummary(selected_option, group_plan, compute_graph->GetName());
  GE_ASSERT_SUCCESS(BuildPendingPlan(group_plan, pending_plan), "[Build][InputH2DOverlapPendingPlan] failed.");
  GELOGI("[InputH2DOverlap] compiler feature gate is enabled in %s mode for graph:%s. "
         "Built pending plan, version:%u, copy_stream_id:%u, "
         "group_count:%zu, input_count:%zu, wait_request_count:%zu. "
         "Plan finalization and serialization will continue after stream and task refresh.",
         InputH2DOverlapOptionToString(selected_option), compute_graph->GetName().c_str(), pending_plan.version,
         pending_plan.copy_stream_id, pending_plan.copy_group_plan.groups.size(),
         pending_plan.InputCount(), pending_plan.WaitRequestCount());
  return SUCCESS;
}

Status LoadModelTaskDefFromModel(const Model &model, domi::ModelTaskDef &model_task_def) {
  Buffer task_def_bytes;
  GE_ASSERT_TRUE(AttrUtils::GetZeroCopyBytes(model, MODEL_ATTR_TASKS, task_def_bytes),
                 "[Get][Attr] %s failed.", MODEL_ATTR_TASKS.c_str());
  GE_ASSERT_TRUE(task_def_bytes.GetSize() <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                 "ModelTaskDef attr:%s size:%zu exceeds protobuf array limit.",
                 MODEL_ATTR_TASKS.c_str(), task_def_bytes.GetSize());
  GE_ASSERT_TRUE(ReadProtoFromArray(task_def_bytes.GetData(), static_cast<int32_t>(task_def_bytes.GetSize()),
                                    &model_task_def),
                 "[Read][ModelTaskDef] from attr:%s failed.", MODEL_ATTR_TASKS.c_str());
  return SUCCESS;
}

Status SaveModelTaskDefToModel(const domi::ModelTaskDef &model_task_def, Model &model) {
  const size_t task_size = model_task_def.ByteSizeLong();
  GE_ASSERT_TRUE(task_size <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                 "ModelTaskDef attr:%s size:%zu exceeds protobuf array limit.",
                 MODEL_ATTR_TASKS.c_str(), task_size);
  Buffer serial_buff(task_size);
  google::protobuf::io::ArrayOutputStream array_stream(serial_buff.GetData(),
                                                       static_cast<int32_t>(serial_buff.GetSize()));
  google::protobuf::io::CodedOutputStream output_stream(&array_stream);
  output_stream.SetSerializationDeterministic(true);
  GE_ASSERT_TRUE(model_task_def.SerializeToCodedStream(&output_stream),
                 "[Serialize][ModelTaskDef] to attr:%s failed.", MODEL_ATTR_TASKS.c_str());
  GE_ASSERT_TRUE(AttrUtils::SetZeroCopyBytes(model, MODEL_ATTR_TASKS, std::move(serial_buff)),
                 "[Set][Attr] %s failed.", MODEL_ATTR_TASKS.c_str());
  return SUCCESS;
}

Status SetInputH2DOverlapModelTaskResourceCounts(const int64_t stream_num, const int64_t event_num,
                                                 domi::ModelTaskDef &model_task_def) {
  GE_ASSERT_TRUE((stream_num >= 0) && (event_num >= 0) &&
                 (stream_num <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) &&
                 (event_num <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())),
                 "invalid stream/event num, stream:%" PRId64 ", event:%" PRId64 ".", stream_num, event_num);
  model_task_def.set_stream_num(static_cast<uint32_t>(stream_num));
  model_task_def.set_event_num(static_cast<uint32_t>(event_num));
  return SUCCESS;
}

}  // namespace

Status IsInputH2DOverlapEnabled(bool &enabled) {
  enabled = false;
  InputH2DOverlapOption selected_option = InputH2DOverlapOption::kDisabled;
  std::string config_path;
  GE_CHK_STATUS_RET(GetInputH2DOverlapOption(selected_option, config_path), "[Get][InputH2DOverlapOption] failed.");
  enabled = (selected_option != InputH2DOverlapOption::kDisabled);
  return SUCCESS;
}

Status InputH2DOverlapPlanner::Prepare(const ComputeGraphPtr &compute_graph,
                                        const std::map<uint64_t, size_t> &mem_type_to_mem_offset,
                                        const size_t zero_copy_mem_size,
                                        const std::vector<std::vector<int64_t>> &sub_mem_offsets,
                                        StreamAllocator &stream_allocator) {
  plan_ = InputH2DOverlapPendingPlan();

  InputH2DOverlapPendingPlan pending_plan;
  GE_CHK_STATUS_RET(BuildPendingPlanIfEnabled(compute_graph, mem_type_to_mem_offset, zero_copy_mem_size,
                                              sub_mem_offsets, stream_allocator, pending_plan),
                    "[Build][InputH2DOverlapPendingPlan] failed.");
  if (pending_plan.empty()) {
    return SUCCESS;
  }

  GE_ASSERT_SUCCESS(input_h2d_overlap::RegisterWaits(pending_plan, stream_allocator),
                    "[Register][InputH2DOverlapWaits] failed.");
  plan_ = std::move(pending_plan);
  return SUCCESS;
}

Status InputH2DOverlapPlanner::AddCopyStream(int64_t &stream_num) {
  if (plan_.empty()) {
    return SUCCESS;
  }
  return input_h2d_overlap::AddCopyStream(plan_, stream_num);
}

Status InputH2DOverlapPlanner::SaveToModel(const StreamAllocator &stream_allocator,
                                           const int64_t stream_num,
                                           const int64_t event_num,
                                           Model &model) {
  if (plan_.empty()) {
    return SUCCESS;
  }

  domi::ModelTaskDef model_task_def;
  GE_ASSERT_SUCCESS(LoadModelTaskDefFromModel(model, model_task_def), "[Load][InputH2DOverlapModelTaskDef] failed.");
  GE_ASSERT_SUCCESS(SetInputH2DOverlapModelTaskResourceCounts(stream_num, event_num, model_task_def),
                    "[Set][InputH2DOverlapModelTaskResourceCounts] failed.");

  InputH2DOverlapFinalPlan final_plan;
  GE_ASSERT_SUCCESS(input_h2d_overlap::BuildFinalPlan(plan_, stream_allocator, plan_.copy_stream_id,
                                                      model_task_def, final_plan),
                    "[Build][InputH2DOverlapFinalPlan] failed.");
  NamedAttrs plan_attr;
  GE_ASSERT_SUCCESS(input_h2d_overlap::SerializePlan(final_plan, plan_attr),
                    "[Serialize][InputH2DOverlapPlan] failed.");
  GE_ASSERT_TRUE(AttrUtils::SetNamedAttrs(model, kInputH2DOverlapPlanAttrName, plan_attr),
                 "[Set][InputH2DOverlapPlanAttr] %s failed.", kInputH2DOverlapPlanAttrName);
  GE_ASSERT_SUCCESS(SaveModelTaskDefToModel(model_task_def, model), "[Save][InputH2DOverlapModelTaskDef] failed.");
  GELOGI("[InputH2DOverlap] save model plan, copy stream:%u, group count:%zu.",
         final_plan.copy_stream_id, final_plan.groups.size());
  return SUCCESS;
}

}  // namespace ge
