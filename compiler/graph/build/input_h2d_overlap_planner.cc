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
#include <unordered_map>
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
constexpr int64_t kInputH2DOverlapConfigUnsetInt = -1;
constexpr uint64_t kInputH2DOverlapScorePerInputCost = 64U;
constexpr uint64_t kInputH2DOverlapScorePerWaitCost = 48U;
constexpr uint64_t kInputH2DOverlapScoreMultiWaitPenalty = 96U;
constexpr uint64_t kInputH2DOverlapScoreEarlyWaitPenalty = 256U;
constexpr uint32_t kInputH2DOverlapScoreByteShift = 16U;
constexpr uint64_t kInputH2DOverlapScoreTopoDivisor = 2U;
constexpr uint64_t kInputH2DOverlapScoreLevelWeight = 64U;
constexpr uint64_t kInputH2DOverlapScoreEarlyLevelPenalty = 128U;
constexpr int64_t kInputH2DOverlapScoreEarlyTopoThreshold = 128;
constexpr int64_t kInputH2DOverlapScoreEarlyLevelThreshold = 4;

struct InputH2DOverlapConfig {
  bool enabled = false;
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
};

struct InputH2DOverlapGroupScore {
  uint64_t cover_score = 0U;
  uint64_t cost_score = 0U;
  uint64_t risk_score = 0U;
  bool admitted = false;
};

using InputH2DOverlapNodeLevelMap = std::unordered_map<const Node *, int64_t>;

int64_t GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(const InputH2DOverlapCopyGroup &group);
int64_t GetInputH2DOverlapCopyGroupFirstConsumerLevel(const InputH2DOverlapCopyGroup &group,
                                                      const InputH2DOverlapNodeLevelMap &node_levels);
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
  };
  for (auto iter = json_obj.begin(); iter != json_obj.end(); ++iter) {
    if (kSupportedConfigKeys.find(iter.key()) == kSupportedConfigKeys.end()) {
      GELOGE(PARAM_INVALID, "[Check][InputH2DOverlapConfig] unsupported key:%s.", iter.key().c_str());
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
  config.enabled = true;
  GELOGI("[InputH2DOverlap] loaded config:%s, include_input_index:%zu, exclude_input_index:%zu, "
         "include_input_name:%zu, exclude_input_name:%zu, include_wait:%zu, exclude_wait:%zu, "
         "min_topo:%" PRId64 ", max_topo:%" PRId64 ", min_bytes:%" PRIu64
         ", max_bytes:%" PRIu64 ".",
         config_path.c_str(), config.include_input_indexes.size(), config.exclude_input_indexes.size(),
         config.include_input_names.size(), config.exclude_input_names.size(), config.include_wait_points.size(),
         config.exclude_wait_points.size(), config.min_first_consumer_topo, config.max_first_consumer_topo,
         config.min_group_bytes, config.max_group_bytes);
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
  if (!config.enabled || candidate_plan.inputs.empty()) {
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
  if (!config.enabled) {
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
  if (!config.enabled || group_plan.groups.empty()) {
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

InputH2DOverlapNodeLevelMap BuildInputH2DOverlapNodeLevels(const ComputeGraphPtr &compute_graph) {
  InputH2DOverlapNodeLevelMap node_levels;
  if (compute_graph == nullptr) {
    return node_levels;
  }
  for (const auto &node : compute_graph->GetDirectNode()) {
    if (node == nullptr) {
      continue;
    }
    int64_t level = 0;
    for (const auto &in_node : node->GetInAllNodes()) {
      if (in_node == nullptr) {
        continue;
      }
      const auto iter = node_levels.find(in_node.get());
      if (iter != node_levels.end()) {
        level = std::max(level, iter->second + 1);
      }
    }
    node_levels[node.get()] = level;
  }
  return node_levels;
}

InputH2DOverlapGroupScore ScoreInputH2DOverlapCopyGroup(const InputH2DOverlapCopyGroup &group,
                                                        const InputH2DOverlapNodeLevelMap &node_levels) {
  InputH2DOverlapGroupScore score;
  const int64_t first_consumer_topo = GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(group);
  const int64_t first_consumer_level = GetInputH2DOverlapCopyGroupFirstConsumerLevel(group, node_levels);
  if (first_consumer_topo > 0) {
    score.cover_score += (static_cast<uint64_t>(first_consumer_topo) / kInputH2DOverlapScoreTopoDivisor);
  }
  if (first_consumer_level > 0) {
    score.cover_score += (static_cast<uint64_t>(first_consumer_level) * kInputH2DOverlapScoreLevelWeight);
  }

  const uint64_t group_bytes = GetInputH2DOverlapCopyGroupBytes(group);
  score.cost_score = (static_cast<uint64_t>(group.inputs.size()) * kInputH2DOverlapScorePerInputCost) +
                     (static_cast<uint64_t>(group.wait_points.size()) * kInputH2DOverlapScorePerWaitCost) +
                     (group_bytes >> kInputH2DOverlapScoreByteShift);
  if (group.wait_points.size() > 1U) {
    score.risk_score +=
        (static_cast<uint64_t>(group.wait_points.size() - 1U) * kInputH2DOverlapScoreMultiWaitPenalty);
  }
  if ((first_consumer_topo >= 0) && (first_consumer_topo < kInputH2DOverlapScoreEarlyTopoThreshold)) {
    score.risk_score += kInputH2DOverlapScoreEarlyWaitPenalty;
  }
  if ((first_consumer_level >= 0) && (first_consumer_level < kInputH2DOverlapScoreEarlyLevelThreshold)) {
    score.risk_score += kInputH2DOverlapScoreEarlyLevelPenalty;
  }
  score.admitted = (score.cover_score > (score.cost_score + score.risk_score));
  return score;
}

void ApplyInputH2DOverlapDefaultScore(const std::string &graph_name,
                                      const InputH2DOverlapNodeLevelMap &node_levels,
                                      InputH2DOverlapCopyGroupPlan &group_plan) {
  if (group_plan.groups.empty()) {
    return;
  }

  const size_t before_group_count = group_plan.groups.size();
  const size_t before_input_count = group_plan.InputCount();
  const size_t before_wait_point_count = group_plan.WaitPointCount();
  const uint64_t before_total_bytes = GetInputH2DOverlapPlannedTotalBytes(group_plan);
  std::vector<InputH2DOverlapCopyGroup> admitted_groups;
  admitted_groups.reserve(group_plan.groups.size());
  for (size_t group_index = 0U; group_index < group_plan.groups.size(); ++group_index) {
    auto &group = group_plan.groups[group_index];
    const auto score = ScoreInputH2DOverlapCopyGroup(group, node_levels);
    if (!score.admitted) {
      const auto inputs = BuildInputH2DOverlapInputSummary(group);
      const auto wait_points = BuildInputH2DOverlapWaitSummary(group);
      GELOGD("[InputH2DOverlap] default score filters group:%zu, bytes:%" PRIu64
             ", first_consumer_topo:%" PRId64 ", first_consumer_level:%" PRId64
             ", cover:%" PRIu64 ", cost:%" PRIu64 ", risk:%" PRIu64 ", inputs:%s, wait_points:%s.",
             group_index, GetInputH2DOverlapCopyGroupBytes(group),
             GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(group),
             GetInputH2DOverlapCopyGroupFirstConsumerLevel(group, node_levels), score.cover_score,
             score.cost_score, score.risk_score, inputs.c_str(), wait_points.c_str());
      continue;
    }
    admitted_groups.emplace_back(std::move(group));
  }
  group_plan.groups = std::move(admitted_groups);
  GELOGI("[InputH2DOverlap] default score filters copy groups, graph:%s, group_count:%zu->%zu, "
         "input_count:%zu->%zu, wait_point_count:%zu->%zu, planned_total_bytes:%" PRIu64 "->%" PRIu64 ".",
         graph_name.c_str(), before_group_count, group_plan.groups.size(), before_input_count,
         group_plan.InputCount(), before_wait_point_count, group_plan.WaitPointCount(), before_total_bytes,
         GetInputH2DOverlapPlannedTotalBytes(group_plan));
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

int64_t GetInputH2DOverlapCopyGroupFirstConsumerLevel(const InputH2DOverlapCopyGroup &group,
                                                      const InputH2DOverlapNodeLevelMap &node_levels) {
  int64_t first_consumer_level = -1;
  for (const auto &wait_point : group.wait_points) {
    if (wait_point.consumer_node == nullptr) {
      continue;
    }
    const auto iter = node_levels.find(wait_point.consumer_node.get());
    if (iter == node_levels.end()) {
      continue;
    }
    if ((first_consumer_level < 0) || (iter->second < first_consumer_level)) {
      first_consumer_level = iter->second;
    }
  }
  return first_consumer_level;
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
                                   const InputH2DOverlapNodeLevelMap &node_levels,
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
           ", first_consumer_level:%" PRId64 ", inputs:%s, wait_points:%s.",
           group_index, GetInputH2DOverlapCopyGroupBytes(group),
           GetInputH2DOverlapCopyGroupFirstConsumerTopoIndex(group),
           GetInputH2DOverlapCopyGroupFirstConsumerLevel(group, node_levels), inputs.c_str(), wait_points.c_str());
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
  const auto node_levels = BuildInputH2DOverlapNodeLevels(compute_graph);
  if (!overlap_config.enabled) {
    ApplyInputH2DOverlapDefaultScore(compute_graph->GetName(), node_levels, group_plan);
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
  LogInputH2DOverlapPlanSummary(selected_option, node_levels, group_plan, compute_graph->GetName());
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
