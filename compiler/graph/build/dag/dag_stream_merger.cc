/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/dag/dag_stream_merger.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <queue>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "graph/build/dag/dag_log.h"

namespace minidag {
namespace {
constexpr double kMergeImproveEps = 1e-9;
constexpr const char *kRuntimeJsonEnv = "MINIDAG_RUNTIME_JSON";

struct TaskResource {
  double duration = 0.0;
  int32_t aiv_blocks = 0;
  int32_t aic_blocks = 0;
  int32_t current_stream_id = -1;
};

bool UsesTaskResourceProfile(const StreamMergeStrategy strategy) {
  return (strategy == StreamMergeStrategy::kWeightedCoreMainStream) ||
         (strategy == StreamMergeStrategy::kWeightLoadBalance);
}

int32_t CompareDouble(const double lhs, const double rhs) {
  const auto diff = lhs - rhs;
  if (std::fabs(diff) <= kMergeImproveEps) {
    return 0;
  }
  return (diff < 0.0) ? -1 : 1;
}

struct UnitProfile {
  int32_t unit_id = -1;
  std::vector<int32_t> node_indices;
  int32_t size = 0;
  int32_t earliest_level = 0;
  int32_t latest_level = 0;
  int32_t peak_level_load = 0;
  std::vector<int32_t> level_hist;
  std::vector<double> time_hist;
  std::vector<int32_t> aiv_peak_hist;
  std::vector<int32_t> aic_peak_hist;
  double total_duration = 0.0;
  double aiv_core_time = 0.0;
  double aic_core_time = 0.0;
  int32_t origin_stream_hint = -1;
  int32_t interaction = 0;
};

struct WeightedCoreScore {
  double total = 0.0;
  int32_t event_local = 0;
  double weighted_conflict = 0.0;
  double core_overflow_delta = 0.0;
  int32_t new_flow_penalty = 0;
  double main_stream_bonus = 0.0;
  int32_t candidate_stream = 0;
};

struct WeightLoadBalanceScore {
  double total = 0.0;
  int32_t event_local = 0;
  double time_conflict = 0.0;
  double core_cap_delta = 0.0;
  double time_load = 0.0;
  double local_resource_span = 0.0;
  int32_t new_flow_penalty = 0;
  int32_t origin_stream_match = 0;
  int32_t candidate_stream = 0;
};

bool operator<(const WeightedCoreScore &lhs, const WeightedCoreScore &rhs) {
  const auto total_cmp = CompareDouble(lhs.total, rhs.total);
  if (total_cmp != 0) {
    return lhs.total < rhs.total;
  }
  if (lhs.event_local != rhs.event_local) {
    return lhs.event_local < rhs.event_local;
  }
  const auto overflow_cmp = CompareDouble(lhs.core_overflow_delta, rhs.core_overflow_delta);
  if (overflow_cmp != 0) {
    return lhs.core_overflow_delta < rhs.core_overflow_delta;
  }
  const auto conflict_cmp = CompareDouble(lhs.weighted_conflict, rhs.weighted_conflict);
  if (conflict_cmp != 0) {
    return lhs.weighted_conflict < rhs.weighted_conflict;
  }
  if (lhs.new_flow_penalty != rhs.new_flow_penalty) {
    return lhs.new_flow_penalty < rhs.new_flow_penalty;
  }
  const auto bonus_cmp = CompareDouble(lhs.main_stream_bonus, rhs.main_stream_bonus);
  if (bonus_cmp != 0) {
    return lhs.main_stream_bonus > rhs.main_stream_bonus;
  }
  return lhs.candidate_stream < rhs.candidate_stream;
}

bool operator<(const WeightLoadBalanceScore &lhs, const WeightLoadBalanceScore &rhs) {
  const auto total_cmp = CompareDouble(lhs.total, rhs.total);
  if (total_cmp != 0) {
    return lhs.total < rhs.total;
  }
  if (lhs.event_local != rhs.event_local) {
    return lhs.event_local < rhs.event_local;
  }
  const auto core_cmp = CompareDouble(lhs.core_cap_delta, rhs.core_cap_delta);
  if (core_cmp != 0) {
    return lhs.core_cap_delta < rhs.core_cap_delta;
  }
  const auto conflict_cmp = CompareDouble(lhs.time_conflict, rhs.time_conflict);
  if (conflict_cmp != 0) {
    return lhs.time_conflict < rhs.time_conflict;
  }
  const auto load_cmp = CompareDouble(lhs.time_load, rhs.time_load);
  if (load_cmp != 0) {
    return lhs.time_load < rhs.time_load;
  }
  const auto span_cmp = CompareDouble(lhs.local_resource_span, rhs.local_resource_span);
  if (span_cmp != 0) {
    return lhs.local_resource_span < rhs.local_resource_span;
  }
  if (lhs.new_flow_penalty != rhs.new_flow_penalty) {
    return lhs.new_flow_penalty < rhs.new_flow_penalty;
  }
  if (lhs.origin_stream_match != rhs.origin_stream_match) {
    return lhs.origin_stream_match > rhs.origin_stream_match;
  }
  return lhs.candidate_stream < rhs.candidate_stream;
}

struct ConcurrentScore {
  double total = 0.0;
  int32_t event_local = 0;
  int32_t parallel_conflict = 0;
  int32_t new_flow_penalty = 0;
  int32_t main_stream_bonus = 0;
};

bool operator<(const ConcurrentScore &lhs, const ConcurrentScore &rhs) {
  const auto total_cmp = CompareDouble(lhs.total, rhs.total);
  if (total_cmp != 0) {
    return lhs.total < rhs.total;
  }
  if (lhs.event_local != rhs.event_local) {
    return lhs.event_local < rhs.event_local;
  }
  if (lhs.parallel_conflict != rhs.parallel_conflict) {
    return lhs.parallel_conflict < rhs.parallel_conflict;
  }
  if (lhs.new_flow_penalty != rhs.new_flow_penalty) {
    return lhs.new_flow_penalty < rhs.new_flow_penalty;
  }
  return lhs.main_stream_bonus < rhs.main_stream_bonus;
}

struct LiteScore {
  double total = 0.0;
  int32_t event_local = 0;
  double window_balance = 0.0;
  int32_t total_load = 0;
  int32_t candidate_stream = 0;
};

bool operator<(const LiteScore &lhs, const LiteScore &rhs) {
  const auto total_cmp = CompareDouble(lhs.total, rhs.total);
  if (total_cmp != 0) {
    return lhs.total < rhs.total;
  }
  if (lhs.event_local != rhs.event_local) {
    return lhs.event_local < rhs.event_local;
  }
  const auto window_balance_cmp = CompareDouble(lhs.window_balance, rhs.window_balance);
  if (window_balance_cmp != 0) {
    return lhs.window_balance < rhs.window_balance;
  }
  if (lhs.total_load != rhs.total_load) {
    return lhs.total_load < rhs.total_load;
  }
  return lhs.candidate_stream < rhs.candidate_stream;
}

bool ParseDoubleString(const std::string &text, double &value) {
  try {
    size_t end_pos = 0UL;
    value = std::stod(text, &end_pos);
    return end_pos == text.size();
  } catch (const std::exception &) {
    return false;
  }
}

std::string EscapeRegex(const std::string &text) {
  std::string escaped;
  escaped.reserve(text.size() * 2U);
  for (const auto ch : text) {
    if ((ch == '\\') || (ch == '.') || (ch == '^') || (ch == '$') || (ch == '|') || (ch == '(') ||
        (ch == ')') || (ch == '[') || (ch == ']') || (ch == '*') || (ch == '+') || (ch == '?') ||
        (ch == '{') || (ch == '}')) {
      escaped.push_back('\\');
    }
    escaped.push_back(ch);
  }
  return escaped;
}

bool GetJsonString(const std::string &object, const std::vector<std::string> &keys, std::string &value) {
  for (const auto &key : keys) {
    const std::regex pattern("\"" + EscapeRegex(key) + "\"\\s*:\\s*\"([^\"]*)\"");
    std::smatch match;
    if (std::regex_search(object, match, pattern) && (match.size() > 1U)) {
      value = match[1].str();
      return true;
    }
  }
  return false;
}

bool GetJsonDouble(const std::string &object, const std::vector<std::string> &keys, double &value) {
  for (const auto &key : keys) {
    const std::regex pattern("\"" + EscapeRegex(key) + "\"\\s*:\\s*(?:\"([-+0-9.eE]+)\"|([-+0-9.eE]+))");
    std::smatch match;
    if (!std::regex_search(object, match, pattern)) {
      continue;
    }
    const std::string number_text = match[1].matched ? match[1].str() : match[2].str();
    if (ParseDoubleString(number_text, value)) {
      return true;
    }
  }
  return false;
}

bool GetJsonInt(const std::string &object, const std::vector<std::string> &keys, int32_t &value) {
  double double_value = 0.0;
  if (!GetJsonDouble(object, keys, double_value)) {
    return false;
  }
  value = static_cast<int32_t>(double_value);
  return true;
}

size_t FindMatchingJsonDelimiter(const std::string &json_text, const size_t open_pos,
                                 const char open_ch, const char close_ch) {
  bool in_string = false;
  bool escaped = false;
  int32_t depth = 0;
  for (size_t idx = open_pos; idx < json_text.size(); ++idx) {
    const char ch = json_text[idx];
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (ch == '\\') {
        escaped = true;
      } else if (ch == '"') {
        in_string = false;
      }
      continue;
    }
    if (ch == '"') {
      in_string = true;
      continue;
    }
    if (ch == open_ch) {
      ++depth;
      continue;
    }
    if (ch != close_ch) {
      continue;
    }
    --depth;
    if (depth == 0) {
      return idx;
    }
  }
  return std::string::npos;
}

std::string ExtractRootArrayText(const std::string &json_text) {
  const auto first_non_space =
      std::find_if_not(json_text.begin(), json_text.end(), [](const char ch) {
        return std::isspace(static_cast<unsigned char>(ch)) != 0;
      });
  if ((first_non_space == json_text.end()) || (*first_non_space != '[')) {
    return "";
  }
  const auto open_pos = static_cast<size_t>(std::distance(json_text.begin(), first_non_space));
  const auto close_pos = FindMatchingJsonDelimiter(json_text, open_pos, '[', ']');
  if (close_pos == std::string::npos) {
    return "";
  }
  return json_text.substr(open_pos, close_pos - open_pos + 1U);
}

std::string ExtractTasksArrayText(const std::string &json_text) {
  const std::regex tasks_key_pattern("\"tasks\"\\s*:\\s*\\[");
  std::smatch match;
  if (!std::regex_search(json_text, match, tasks_key_pattern)) {
    return "";
  }
  const auto array_open_pos = json_text.find('[', static_cast<size_t>(match.position(0)));
  if (array_open_pos == std::string::npos) {
    return "";
  }
  const auto array_close_pos = FindMatchingJsonDelimiter(json_text, array_open_pos, '[', ']');
  if (array_close_pos == std::string::npos) {
    return "";
  }
  return json_text.substr(array_open_pos, array_close_pos - array_open_pos + 1U);
}

std::vector<std::string> ExtractObjectsFromArray(const std::string &array_text) {
  std::vector<std::string> objects;
  bool in_string = false;
  bool escaped = false;
  int32_t object_depth = 0;
  size_t object_start = std::string::npos;
  for (size_t idx = 0UL; idx < array_text.size(); ++idx) {
    const char ch = array_text[idx];
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (ch == '\\') {
        escaped = true;
      } else if (ch == '"') {
        in_string = false;
      }
      continue;
    }
    if (ch == '"') {
      in_string = true;
      continue;
    }
    if (ch == '{') {
      if (object_depth == 0) {
        object_start = idx;
      }
      ++object_depth;
      continue;
    }
    if ((ch != '}') || (object_depth <= 0)) {
      continue;
    }
    --object_depth;
    if (object_depth != 0) {
      continue;
    }
    const auto object = array_text.substr(object_start, idx - object_start + 1U);
    std::string task_name;
    if (GetJsonString(object, {"name", "Name", "op_name", "Op Name"}, task_name) && (!task_name.empty())) {
      objects.emplace_back(object);
    }
    object_start = std::string::npos;
  }
  return objects;
}

std::vector<std::string> ExtractTaskObjects(const std::string &json_text) {
  auto array_text = ExtractRootArrayText(json_text);
  if (array_text.empty()) {
    array_text = ExtractTasksArrayText(json_text);
  }
  if (array_text.empty()) {
    return {};
  }
  return ExtractObjectsFromArray(array_text);
}

class StreamMergeSolver {
 public:
  // 构造流合并求解器，按逻辑流路由将节点分配到物理流
  StreamMergeSolver(const DAGGraph& dag, const std::vector<std::vector<int32_t>> &logical_stream_routes,
                      const StreamMergeOptions &options)
      : dag_(dag), logical_stream_routes_(logical_stream_routes), options_(options) {}

	  graphStatus Solve(std::vector<int32_t> &logical_to_physical_stream) {
	    if (BuildNodeOrder() != graphStatus::SUCCESS) return graphStatus::FAILED;
	    if (BuildEdges() != graphStatus::SUCCESS) return graphStatus::FAILED;
	    if (BuildLevels() != graphStatus::SUCCESS) return graphStatus::FAILED;
	    if (UsesTaskResourceProfile(options_.strategy) &&
	        (LoadTaskResourceProfiles() != graphStatus::SUCCESS)) {
	      return graphStatus::FAILED;
	    }
	    if (BuildUnits() != graphStatus::SUCCESS) return graphStatus::FAILED;
	    if (unit_count_ == 0) {
	      logical_to_physical_stream.clear();
	      return graphStatus::SUCCESS;
	    }
    BuildUnitDependencyGraph();
    BuildUnitsByEarliestLevel();
    if (options_.strategy == StreamMergeStrategy::kLoadBalance) {
      MINIDAG_LOG_INFO("Use kLoadBalance strategy.");
      return SolveLoadBalance(logical_to_physical_stream);
	    }
	    BuildGlobalLevelLoads();
	    BuildUnitSoloMass();
	    if (UsesTaskResourceProfile(options_.strategy)) {
	      BuildUnitWeightedSoloMass();
	    }
	    if (options_.strategy == StreamMergeStrategy::kWeightLoadBalance) {
	      MINIDAG_LOG_INFO("Use kWeightLoadBalance strategy.");
	      return SolveWeightLoadBalance(logical_to_physical_stream);
	    }
	    if (options_.strategy == StreamMergeStrategy::kWeightedCoreMainStream) {
	      MINIDAG_LOG_INFO("Use kWeightedCoreMainStream strategy.");
	      return SolveWeightedCoreMainStream(logical_to_physical_stream);
	    }
	    MINIDAG_LOG_INFO("Use kMainStream strategy.");
	    return SolveMainStream(logical_to_physical_stream);
	  }

 private:
	  struct BestRepairMove {
	    int32_t unit_id = -1;
	    int32_t from_stream = -1;
	    int32_t to_stream = -1;
	    double improvement = 0.0;
	  };

	  int32_t ClampCoreBlockNum(const int32_t block_num, const int32_t limit) const {
	    if (block_num <= 0) {
	      return 0;
	    }
	    return std::min(block_num, limit);
	  }

	  TaskResource BuildTaskResourceFromJson(const std::string &task) const {
	    TaskResource resource;
	    double duration = 0.0;
	    int32_t block_num = 0;
	    int32_t mix_block_num = 0;
	    std::string task_type;
	    (void)GetJsonDouble(task, {"dur", "duration", "Duration"}, duration);
	    (void)GetJsonInt(task, {"Block Num", "block_num", "blockNum", "BlockNum"}, block_num);
	    (void)GetJsonString(task, {"Task Type", "task_type", "taskType", "TaskType"}, task_type);
	    (void)GetJsonInt(task, {"Mix Block Num", "mix_block_num", "mixBlockNum", "MixBlockNum"}, mix_block_num);
	    (void)GetJsonInt(task, {"Current Stream ID", "current_stream_id", "currentStreamId", "CurrentStreamId"},
	                     resource.current_stream_id);

	    resource.duration = std::max(0.0, duration);
	    if (task_type == "AI_CORE") {
	      resource.aic_blocks = ClampCoreBlockNum(block_num, options_.aic_core_limit);
	    } else if (task_type == "AI_VECTOR_CORE") {
	      resource.aiv_blocks = ClampCoreBlockNum(block_num, options_.aiv_core_limit);
	    } else if (task_type == "MIX_AIC") {
	      resource.aic_blocks = ClampCoreBlockNum(block_num, options_.aic_core_limit);
	      resource.aiv_blocks = ClampCoreBlockNum(mix_block_num, options_.aiv_core_limit);
	    } else if (task_type == "MIX_AIV") {
	      resource.aiv_blocks = ClampCoreBlockNum(block_num, options_.aiv_core_limit);
	      resource.aic_blocks = ClampCoreBlockNum(mix_block_num, options_.aic_core_limit);
	    } else if (!task_type.empty()) {
	      MINIDAG_LOG_WARN("Unknown task type %s in %s, treat task as resource-free.",
	                       task_type.c_str(), kRuntimeJsonEnv);
	    }
	    return resource;
	  }

	  graphStatus LoadTaskResourceProfiles() {
	    task_resources_.clear();
	    const char *runtime_json_path = std::getenv(kRuntimeJsonEnv);
	    if ((runtime_json_path == nullptr) || (runtime_json_path[0] == '\0')) {
	      MINIDAG_LOG_ERROR("Runtime-profile stream merge requires env %s to point to runtime json.", kRuntimeJsonEnv);
	      return graphStatus::FAILED;
	    }

	    std::ifstream json_file(runtime_json_path);
	    if (!json_file.is_open()) {
	      MINIDAG_LOG_ERROR("Open runtime json failed: %s.", runtime_json_path);
	      return graphStatus::FAILED;
	    }

	    std::stringstream buffer;
	    buffer << json_file.rdbuf();
	    const auto task_objects = ExtractTaskObjects(buffer.str());
	    if (task_objects.empty()) {
	      MINIDAG_LOG_ERROR("Runtime json %s should contain at least one task object.", runtime_json_path);
	      return graphStatus::FAILED;
	    }

	    for (const auto &task : task_objects) {
	      std::string task_name;
	      if (!GetJsonString(task, {"name", "Name", "op_name", "Op Name"}, task_name) || task_name.empty()) {
	        MINIDAG_LOG_WARN("Skip runtime json task without valid name.");
	        continue;
	      }
	      task_resources_[task_name] = BuildTaskResourceFromJson(task);
	    }

	    MINIDAG_LOG_INFO("Loaded %zu task resource records from %s.", task_resources_.size(), runtime_json_path);
	    return graphStatus::SUCCESS;
	  }

	  TaskResource GetTaskResource(const int32_t node_index) const {
	    if (!UsesTaskResourceProfile(options_.strategy)) {
	      return {};
	    }
	    const auto iter = task_resources_.find(topo_nodes_[node_index]->GetName());
	    if (iter == task_resources_.end()) {
	      return {};
	    }
	    return iter->second;
	  }

  graphStatus SolveLoadBalance(std::vector<int32_t> &logical_to_physical_stream) const {
    std::vector<int32_t> assignment(static_cast<size_t>(unit_count_), -1);
    std::vector<int32_t> stream_sizes;
    std::vector<std::vector<int32_t>> stream_level_loads;
    int32_t active_stream_count = 0;
    for (int32_t level = 0; level <= max_level_; ++level) {
      const auto level_iter = units_by_earliest_level_.find(level);
      if (level_iter == units_by_earliest_level_.end()) {
        continue;
      }

      std::vector<int32_t> recent_unit_ids;
      for (const auto unit_id : level_iter->second) {
        const auto candidate_flows = LoadBalanceCandidateFlows(unit_id, level, assignment, stream_sizes,
                                                             stream_level_loads, active_stream_count, true);
        if (candidate_flows.empty()) {
          MINIDAG_LOG_ERROR("No candidate physical stream for unit %d.", unit_id);
          return graphStatus::FAILED;
        }

        int32_t best_stream = candidate_flows.front();
        auto best_score = EvaluateLiteScore(unit_id, best_stream, level, assignment, stream_sizes, stream_level_loads,
                                            active_stream_count);
        for (size_t idx = 1UL; idx < candidate_flows.size(); ++idx) {
          const auto candidate_stream = candidate_flows[idx];
          const auto score = EvaluateLiteScore(unit_id, candidate_stream, level, assignment, stream_sizes,
                                               stream_level_loads, active_stream_count);
          if (score < best_score) {
            best_score = score;
            best_stream = candidate_stream;
          }
        }
        active_stream_count = ApplyUnitToLoadBalanceStream(unit_id, best_stream, assignment, stream_sizes,
                                                         stream_level_loads, active_stream_count);
        recent_unit_ids.emplace_back(unit_id);
      }

      if ((options_.repair_moves > 0) && (!recent_unit_ids.empty())) {
        RepairLoadBalanceRecentUnits(level, recent_unit_ids, assignment, stream_sizes, stream_level_loads,
                                   active_stream_count);
      }
    }

    logical_to_physical_stream = CompactAssignment(assignment);
    return logical_to_physical_stream.empty() ? graphStatus::FAILED : graphStatus::SUCCESS;
  }

	  graphStatus SolveMainStream(std::vector<int32_t> &logical_to_physical_stream) const {
	    std::vector<int32_t> assignment(static_cast<size_t>(unit_count_), -1);
	    std::vector<std::vector<int32_t>> stream_level_loads;
    int32_t active_stream_count = 0;
    for (int32_t level = 0; level <= max_level_; ++level) {
      const auto level_iter = units_by_earliest_level_.find(level);
      if (level_iter == units_by_earliest_level_.end()) {
        continue;
      }

      std::vector<int32_t> recent_unit_ids;
      for (const auto unit_id : level_iter->second) {
        const auto candidate_flows =
            MainStreamCandidateFlows(unit_id, level, assignment, stream_level_loads, active_stream_count, true);
        if (candidate_flows.empty()) {
          MINIDAG_LOG_ERROR("No candidate physical stream for unit %d.", unit_id);
          return graphStatus::FAILED;
        }

        int32_t best_stream = candidate_flows.front();
        auto best_score = EvaluateConcurrentScore(unit_id, best_stream, level, assignment, stream_level_loads,
                                                  active_stream_count);
        for (size_t idx = 1UL; idx < candidate_flows.size(); ++idx) {
          const auto candidate_stream = candidate_flows[idx];
          const auto score =
              EvaluateConcurrentScore(unit_id, candidate_stream, level, assignment, stream_level_loads,
                                      active_stream_count);
          if (score < best_score) {
            best_score = score;
            best_stream = candidate_stream;
          }
        }
        active_stream_count = ApplyUnitToMainStream(unit_id, best_stream, assignment, stream_level_loads,
                                                         active_stream_count);
        recent_unit_ids.emplace_back(unit_id);
      }

      if ((options_.repair_moves > 0) && (!recent_unit_ids.empty())) {
        RepairMainStreamRecentUnits(level, recent_unit_ids, assignment, stream_level_loads, active_stream_count);
      }
    }

	    logical_to_physical_stream = CompactAssignment(assignment);
	    return logical_to_physical_stream.empty() ? graphStatus::FAILED : graphStatus::SUCCESS;
	  }

	  graphStatus SolveWeightedCoreMainStream(std::vector<int32_t> &logical_to_physical_stream) const {
	    std::vector<int32_t> assignment(static_cast<size_t>(unit_count_), -1);
	    std::vector<std::vector<double>> stream_time_loads;
	    std::vector<std::vector<int32_t>> stream_aiv_peaks;
	    std::vector<std::vector<int32_t>> stream_aic_peaks;
	    std::vector<int32_t> global_aiv_loads(static_cast<size_t>(max_level_ + 1), 0);
	    std::vector<int32_t> global_aic_loads(static_cast<size_t>(max_level_ + 1), 0);
	    int32_t active_stream_count = 0;
	    if (options_.repair_moves > 0) {
	      MINIDAG_LOG_WARN("WeightedCoreMainStream does not support repair moves in this version, ignore repair_moves=%d.",
	                       options_.repair_moves);
	    }

	    for (int32_t level = 0; level <= max_level_; ++level) {
	      const auto level_iter = units_by_earliest_level_.find(level);
	      if (level_iter == units_by_earliest_level_.end()) {
	        continue;
	      }

	      for (const auto unit_id : level_iter->second) {
	        const auto candidate_flows =
	            WeightedCoreCandidateFlows(unit_id, level, assignment, stream_time_loads, stream_aiv_peaks,
	                                       stream_aic_peaks, global_aiv_loads, global_aic_loads,
	                                       active_stream_count, true);
	        if (candidate_flows.empty()) {
	          MINIDAG_LOG_ERROR("No candidate physical stream for unit %d.", unit_id);
	          return graphStatus::FAILED;
	        }

	        std::vector<WeightedCoreScore> scores;
	        scores.reserve(candidate_flows.size());
	        bool has_core_safe_candidate = false;
	        for (const auto candidate_stream : candidate_flows) {
	          auto score = EvaluateWeightedCoreScore(unit_id, candidate_stream, level, assignment, stream_time_loads,
	                                                 stream_aiv_peaks, stream_aic_peaks, global_aiv_loads,
	                                                 global_aic_loads, active_stream_count);
	          if (CompareDouble(score.core_overflow_delta, 0.0) == 0) {
	            has_core_safe_candidate = true;
	          }
	          scores.emplace_back(score);
	        }

	        bool has_best = false;
	        int32_t best_stream = -1;
	        WeightedCoreScore best_score;
	        for (const auto &score : scores) {
	          if (has_core_safe_candidate && (CompareDouble(score.core_overflow_delta, 0.0) > 0)) {
	            continue;
	          }
	          if ((!has_best) || (score < best_score)) {
	            has_best = true;
	            best_score = score;
	            best_stream = score.candidate_stream;
	          }
	        }
	        if (!has_best) {
	          MINIDAG_LOG_ERROR("No usable weighted-core candidate for unit %d.", unit_id);
	          return graphStatus::FAILED;
	        }

	        active_stream_count = ApplyUnitToWeightedCoreStream(unit_id, best_stream, assignment, stream_time_loads,
	                                                           stream_aiv_peaks, stream_aic_peaks,
	                                                           global_aiv_loads, global_aic_loads,
	                                                           active_stream_count);
	      }
	    }

	    logical_to_physical_stream = CompactAssignment(assignment);
	    return logical_to_physical_stream.empty() ? graphStatus::FAILED : graphStatus::SUCCESS;
	  }

	  graphStatus SolveWeightLoadBalance(std::vector<int32_t> &logical_to_physical_stream) const {
	    std::vector<int32_t> assignment(static_cast<size_t>(unit_count_), -1);
	    std::vector<double> stream_total_times;
	    std::vector<std::vector<double>> stream_time_loads;
	    std::vector<std::vector<int32_t>> stream_aiv_peaks;
	    std::vector<std::vector<int32_t>> stream_aic_peaks;
	    std::vector<int32_t> global_aiv_loads(static_cast<size_t>(max_level_ + 1), 0);
	    std::vector<int32_t> global_aic_loads(static_cast<size_t>(max_level_ + 1), 0);
	    std::unordered_map<int32_t, int32_t> origin_stream_to_physical;
	    int32_t active_stream_count = 0;

	    for (int32_t level = 0; level <= max_level_; ++level) {
	      const auto level_iter = units_by_earliest_level_.find(level);
	      if (level_iter == units_by_earliest_level_.end()) {
	        continue;
	      }

	      std::vector<int32_t> recent_unit_ids;
	      for (const auto unit_id : level_iter->second) {
	        const auto candidate_flows =
	            WeightLoadBalanceCandidateFlows(unit_id, level, assignment, stream_total_times, stream_time_loads,
	                                        stream_aiv_peaks, stream_aic_peaks, global_aiv_loads,
	                                        global_aic_loads, origin_stream_to_physical, active_stream_count, true);
	        if (candidate_flows.empty()) {
	          MINIDAG_LOG_ERROR("No weight-load-balance candidate physical stream for unit %d.", unit_id);
	          return graphStatus::FAILED;
	        }

	        std::vector<WeightLoadBalanceScore> scores;
	        scores.reserve(candidate_flows.size());
	        bool has_core_safe_candidate = false;
	        for (const auto candidate_stream : candidate_flows) {
	          auto score = EvaluateWeightLoadBalanceScore(unit_id, candidate_stream, level, assignment, stream_total_times,
	                                                  stream_time_loads, stream_aiv_peaks, stream_aic_peaks,
	                                                  global_aiv_loads, global_aic_loads,
	                                                  origin_stream_to_physical, active_stream_count);
	          if (CompareDouble(score.core_cap_delta, 0.0) == 0) {
	            has_core_safe_candidate = true;
	          }
	          scores.emplace_back(score);
	        }

	        bool has_best = false;
	        int32_t best_stream = -1;
	        WeightLoadBalanceScore best_score;
	        for (const auto &score : scores) {
	          if (has_core_safe_candidate && (CompareDouble(score.core_cap_delta, 0.0) > 0)) {
	            continue;
	          }
	          if ((!has_best) || (score < best_score)) {
	            has_best = true;
	            best_score = score;
	            best_stream = score.candidate_stream;
	          }
	        }
	        if (!has_best) {
	          MINIDAG_LOG_ERROR("No usable weight-load-balance candidate for unit %d.", unit_id);
	          return graphStatus::FAILED;
	        }

	        active_stream_count = ApplyUnitToWeightLoadBalanceStream(unit_id, best_stream, assignment, stream_total_times,
	                                                            stream_time_loads, stream_aiv_peaks, stream_aic_peaks,
	                                                            global_aiv_loads, global_aic_loads,
	                                                            active_stream_count);
	        RebuildOriginStreamToPhysical(assignment, origin_stream_to_physical);
	        recent_unit_ids.emplace_back(unit_id);
	      }

	      if ((options_.repair_moves > 0) && (!recent_unit_ids.empty())) {
	        RepairWeightLoadBalanceRecentUnits(level, recent_unit_ids, assignment, stream_total_times,
	                                           stream_time_loads, stream_aiv_peaks, stream_aic_peaks,
	                                           global_aiv_loads, global_aic_loads, origin_stream_to_physical,
	                                           active_stream_count);
	      }
	    }

	    logical_to_physical_stream = CompactAssignment(assignment);
	    return logical_to_physical_stream.empty() ? graphStatus::FAILED : graphStatus::SUCCESS;
	  }

	  // 建立拓扑序：按 topo id 升序排列所有节点
  graphStatus BuildNodeOrder() {
    topo_nodes_.clear();
    auto all_nodes = dag_.GetAllNodes();
    for (size_t idx = 0UL; idx < all_nodes.size(); ++idx) {
      if (all_nodes[idx] == nullptr) {
        MINIDAG_LOG_ERROR("Node at index %zu is nullptr.", idx);
        return graphStatus::FAILED;
      }
      topo_nodes_.emplace_back(all_nodes[idx]);
    }
    std::stable_sort(topo_nodes_.begin(), topo_nodes_.end(),
      [](const std::shared_ptr<DAGNode> &lhs, const std::shared_ptr<DAGNode> &rhs) {
        return lhs->GetTopoId() < rhs->GetTopoId();
      });

    // 建立节点名称到索引的映射，用于快速查找前驱/后继
    node_name_to_index_.clear();
    node_name_to_index_.reserve(topo_nodes_.size());
    for (size_t idx = 0UL; idx < topo_nodes_.size(); ++idx) {
      node_name_to_index_[topo_nodes_[idx]->GetName()] = static_cast<int32_t>(idx);
    }
    return graphStatus::SUCCESS;
  }

  // 构建前驱/后继边表，用于拓扑排序和依赖分析
  graphStatus BuildEdges() {
    preds_.assign(topo_nodes_.size(), {});
    succs_.assign(topo_nodes_.size(), {});
    edge_pairs_.clear();

    for (size_t node_index = 0UL; node_index < topo_nodes_.size(); ++node_index) {
      const auto &node = topo_nodes_[node_index];
      std::set<int32_t> unique_pred_indices;
      for (const auto &pred_node : node->GetInputNodes()) {
        const auto pred_iter = node_name_to_index_.find(pred_node->GetName());
        if (pred_iter == node_name_to_index_.end()) {
          continue;
        }
        unique_pred_indices.insert(pred_iter->second);
      }
      preds_[node_index].assign(unique_pred_indices.begin(), unique_pred_indices.end());
      for (const auto pred_index : preds_[node_index]) {
        succs_[pred_index].emplace_back(static_cast<int32_t>(node_index));
        edge_pairs_.emplace_back(pred_index, static_cast<int32_t>(node_index));
      }
    }
    return graphStatus::SUCCESS;
  }

  graphStatus BuildLevels() {
    std::vector<int32_t> indegree(topo_nodes_.size(), 0);
    for (size_t idx = 0UL; idx < preds_.size(); ++idx) {
      indegree[idx] = static_cast<int32_t>(preds_[idx].size());
    }

    std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>> ready_nodes;
    for (size_t idx = 0UL; idx < indegree.size(); ++idx) {
      if (indegree[idx] == 0) {
        ready_nodes.push(static_cast<int32_t>(idx));
      }
    }

    topo_order_.clear();
    topo_order_.reserve(topo_nodes_.size());
    while (!ready_nodes.empty()) {
      const int32_t node_index = ready_nodes.top();
      ready_nodes.pop();
      topo_order_.emplace_back(node_index);
      for (const auto succ_index : succs_[node_index]) {
        --indegree[succ_index];
        if (indegree[succ_index] == 0) {
          ready_nodes.push(succ_index);
        }
      }
    }
    if (topo_order_.size() != topo_nodes_.size()) {
      MINIDAG_LOG_ERROR("Merge only supports DAG graphs.");
      return graphStatus::FAILED;
    }

    topo_position_.assign(topo_nodes_.size(), -1);
    levels_.assign(topo_nodes_.size(), 0);
    max_level_ = 0;
    for (size_t pos = 0UL; pos < topo_order_.size(); ++pos) {
      const int32_t node_index = topo_order_[pos];
      topo_position_[node_index] = static_cast<int32_t>(pos);
      int32_t level = 0;
      for (const auto pred_index : preds_[node_index]) {
        level = std::max(level, levels_[pred_index] + 1);
      }
      levels_[node_index] = level;
      max_level_ = std::max(max_level_, level);
    }
    return graphStatus::SUCCESS;
  }

  graphStatus BuildUnitProfile(const size_t route_id, std::vector<int32_t> &node_indices) {
    node_indices.reserve(logical_stream_routes_[route_id].size());
    for (const auto node_index : logical_stream_routes_[route_id]) {
      if (node_index < 0 || node_index >= static_cast<int32_t>(topo_nodes_.size())) {
        MINIDAG_LOG_ERROR("Node index %d is out of range [0, %zu).", node_index, topo_nodes_.size());
        return graphStatus::FAILED;
      }
      if (node_to_unit_[node_index] != -1) {
        MINIDAG_LOG_ERROR("Node %s appears in more than one logical stream.",
                         topo_nodes_[node_index]->GetName().c_str());
        return graphStatus::FAILED;
      }
      node_to_unit_[node_index] = static_cast<int32_t>(route_id);
      node_indices.emplace_back(node_index);
    }

    if (node_indices.empty()) {
      MINIDAG_LOG_ERROR("Logical stream %zu should not be empty.", route_id);
      return graphStatus::FAILED;
    }
    std::sort(node_indices.begin(), node_indices.end(), [this](const int32_t lhs, const int32_t rhs) {
      return topo_position_[lhs] < topo_position_[rhs];
    });

	    std::vector<int32_t> level_hist(static_cast<size_t>(max_level_ + 1), 0);
	    std::vector<double> time_hist(static_cast<size_t>(max_level_ + 1), 0.0);
	    std::vector<int32_t> aiv_peak_hist(static_cast<size_t>(max_level_ + 1), 0);
	    std::vector<int32_t> aic_peak_hist(static_cast<size_t>(max_level_ + 1), 0);
	    std::map<int32_t, double> origin_stream_weights;
	    double total_duration = 0.0;
	    double aiv_core_time = 0.0;
	    double aic_core_time = 0.0;
	    int32_t earliest_level = max_level_;
	    int32_t latest_level = 0;
	    for (const auto node_index : node_indices) {
	      const auto level = levels_[node_index];
	      ++level_hist[level];
	      const auto resource = GetTaskResource(node_index);
	      time_hist[level] += resource.duration;
	      aiv_peak_hist[level] = std::max(aiv_peak_hist[level], resource.aiv_blocks);
	      aic_peak_hist[level] = std::max(aic_peak_hist[level], resource.aic_blocks);
	      total_duration += resource.duration;
	      aiv_core_time += resource.duration * static_cast<double>(resource.aiv_blocks);
	      aic_core_time += resource.duration * static_cast<double>(resource.aic_blocks);
	      if (resource.current_stream_id >= 0) {
	        origin_stream_weights[resource.current_stream_id] +=
	            (CompareDouble(resource.duration, 0.0) > 0) ? resource.duration : 1.0;
	      }
	      earliest_level = std::min(earliest_level, level);
	      latest_level = std::max(latest_level, level);
	    }

    int32_t peak_level_load = 0;
    for (const auto load : level_hist) {
      peak_level_load = std::max(peak_level_load, load);
	    }
	    int32_t origin_stream_hint = -1;
	    double origin_stream_weight = -1.0;
	    for (const auto &stream_weight : origin_stream_weights) {
	      const auto weight_cmp = CompareDouble(stream_weight.second, origin_stream_weight);
	      if ((weight_cmp > 0) || ((weight_cmp == 0) && (stream_weight.first < origin_stream_hint))) {
	        origin_stream_hint = stream_weight.first;
	        origin_stream_weight = stream_weight.second;
	      }
	    }
	    const auto node_count = static_cast<int32_t>(node_indices.size());
	    unit_profiles_.push_back({static_cast<int32_t>(route_id), std::move(node_indices), node_count, earliest_level,
	                              latest_level, peak_level_load, std::move(level_hist), std::move(time_hist),
	                              std::move(aiv_peak_hist), std::move(aic_peak_hist), total_duration, aiv_core_time,
	                              aic_core_time, origin_stream_hint, 0});
	    return graphStatus::SUCCESS;
	  }

  graphStatus ValidateAllNodesAssigned() const {
    for (size_t node_index = 0UL; node_index < node_to_unit_.size(); ++node_index) {
      if (node_to_unit_[node_index] < 0) {
        MINIDAG_LOG_ERROR("Node %s is not assigned to any logical stream.",
                         topo_nodes_[node_index]->GetName().c_str());
        return graphStatus::FAILED;
      }
    }
    return graphStatus::SUCCESS;
  }

  // 构建logical stream routes，记录每个单元包含的节点和各层级分布
  graphStatus BuildUnits() {
    unit_count_ = static_cast<int32_t>(logical_stream_routes_.size());
    unit_profiles_.clear();
    unit_profiles_.reserve(logical_stream_routes_.size());
    node_to_unit_.assign(topo_nodes_.size(), -1);

    for (size_t route_id = 0UL; route_id < logical_stream_routes_.size(); ++route_id) {
      std::vector<int32_t> node_indices;
      if (BuildUnitProfile(route_id, node_indices) != graphStatus::SUCCESS) {
        return graphStatus::FAILED;
      }
    }

    return ValidateAllNodesAssigned();
  }

  void BuildGlobalLevelLoads() {
    global_level_loads_.assign(static_cast<size_t>(max_level_ + 1), 0);
    for (const auto level : levels_) {
      ++global_level_loads_[level];
    }
  }

	  void BuildUnitSoloMass() {
	    unit_solo_mass_.assign(static_cast<size_t>(unit_count_), 0);
	    for (const auto &unit : unit_profiles_) {
      int32_t solo_mass = 0;
      for (size_t level = 0UL; level < unit.level_hist.size(); ++level) {
        if (global_level_loads_[level] == 1) {
          solo_mass += unit.level_hist[level];
        }
      }
	      unit_solo_mass_[unit.unit_id] = solo_mass;
	    }
	  }

	  void BuildUnitWeightedSoloMass() {
	    unit_weighted_solo_mass_.assign(static_cast<size_t>(unit_count_), 0.0);
	    for (const auto &unit : unit_profiles_) {
	      double solo_mass = 0.0;
	      for (size_t level = 0UL; level < unit.time_hist.size(); ++level) {
	        if (global_level_loads_[level] == 1) {
	          solo_mass += unit.time_hist[level];
	        }
	      }
	      unit_weighted_solo_mass_[unit.unit_id] = solo_mass;
	    }
	  }

  void BuildUnitDependencyGraph() {
    unit_pred_edges_.assign(static_cast<size_t>(unit_count_), {});
    unit_succ_edges_.assign(static_cast<size_t>(unit_count_), {});
    std::vector<int32_t> interactions(static_cast<size_t>(unit_count_), 0);

    for (const auto &edge_pair : edge_pairs_) {
      const auto src_unit = node_to_unit_[edge_pair.first];
      const auto dst_unit = node_to_unit_[edge_pair.second];
      if (src_unit == dst_unit) {
        continue;
      }
      ++unit_succ_edges_[src_unit][dst_unit];
      ++unit_pred_edges_[dst_unit][src_unit];
      ++interactions[src_unit];
      ++interactions[dst_unit];
    }

    for (auto &unit : unit_profiles_) {
      unit.interaction = interactions[unit.unit_id];
    }
  }

  void BuildUnitsByEarliestLevel() {
    units_by_earliest_level_.clear();
    for (const auto &unit : unit_profiles_) {
      units_by_earliest_level_[unit.earliest_level].emplace_back(unit.unit_id);
    }
    for (auto &level_to_units : units_by_earliest_level_) {
      auto &unit_ids = level_to_units.second;
      std::sort(unit_ids.begin(), unit_ids.end(), [this](const int32_t lhs, const int32_t rhs) {
        const auto &left = unit_profiles_[lhs];
        const auto &right = unit_profiles_[rhs];
        if (left.size != right.size) {
          return left.size > right.size;
        }
        if (left.interaction != right.interaction) {
          return left.interaction > right.interaction;
        }
        if (left.peak_level_load != right.peak_level_load) {
          return left.peak_level_load > right.peak_level_load;
        }
        if (left.earliest_level != right.earliest_level) {
          return left.earliest_level < right.earliest_level;
        }
        return left.unit_id < right.unit_id;
      });
    }
  }

  int32_t WindowEnd(const int32_t start_level) const {
    return std::min(max_level_, start_level + options_.window_width - 1);
  }

  int32_t WindowMass(const std::vector<int32_t> &hist, const int32_t start_level) const {
    int32_t mass = 0;
    const auto end_level = WindowEnd(start_level);
    for (int32_t level = start_level; level <= end_level; ++level) {
      mass += hist[level];
    }
    return mass;
  }

  double WindowTimeMass(const std::vector<double> &hist, const int32_t start_level) const {
    double mass = 0.0;
    const auto end_level = WindowEnd(start_level);
    for (int32_t level = start_level; level <= end_level; ++level) {
      mass += hist[level];
    }
    return mass;
  }

  int32_t StreamWindowLoad(const std::vector<std::vector<int32_t>> &stream_level_loads, const int32_t physical_stream,
                           const int32_t start_level) const {
    return WindowMass(stream_level_loads[physical_stream], start_level);
  }

  double StreamWindowTimeLoad(const std::vector<std::vector<double>> &stream_time_loads,
                              const int32_t physical_stream,
                              const int32_t start_level) const {
    return WindowTimeMass(stream_time_loads[physical_stream], start_level);
  }

  bool MustAssignToMainStream(const int32_t unit_id, const int32_t level) const {
    return (global_level_loads_[level] == 1) || (unit_solo_mass_[unit_id] == unit_profiles_[unit_id].size);
  }

  std::map<int32_t, int32_t> AdjacentAssignedFlows(const int32_t unit_id,
                                                   const std::vector<int32_t> &assignment) const {
    std::map<int32_t, int32_t> flow_weights;
    for (const auto &pred_flow : unit_pred_edges_[unit_id]) {
      const auto flow = assignment[pred_flow.first];
      if (flow >= 0) {
        flow_weights[flow] += pred_flow.second;
      }
    }
    for (const auto &succ_flow : unit_succ_edges_[unit_id]) {
      const auto flow = assignment[succ_flow.first];
      if (flow >= 0) {
        flow_weights[flow] += succ_flow.second;
      }
    }
    return flow_weights;
  }

	  int32_t ParallelConflictValue(const std::vector<int32_t> &unit_hist, const std::vector<int32_t> &stream_hist,
	                                 const int32_t start_level) const {
	    int32_t conflict = 0;
	    const auto end_level = WindowEnd(start_level);
	    for (int32_t level = start_level; level <= end_level; ++level) {
	      conflict += unit_hist[level] * stream_hist[level];
	    }
	    return conflict;
	  }

	  double WeightedConflictValue(const std::vector<double> &unit_hist, const std::vector<double> &stream_hist,
	                               const int32_t start_level) const {
	    double conflict = 0.0;
	    const auto end_level = WindowEnd(start_level);
	    for (int32_t level = start_level; level <= end_level; ++level) {
	      conflict += unit_hist[level] * stream_hist[level];
	    }
	    return conflict;
	  }

	  double CoreOverflowDelta(const int32_t unit_id, const int32_t candidate_stream, const int32_t start_level,
	                           const std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	                           const std::vector<std::vector<int32_t>> &stream_aic_peaks,
	                           const std::vector<int32_t> &global_aiv_loads,
	                           const std::vector<int32_t> &global_aic_loads,
	                           const int32_t active_stream_count) const {
	    const auto &unit = unit_profiles_[unit_id];
	    double aiv_delta = 0.0;
	    double aic_delta = 0.0;
	    const auto end_level = WindowEnd(start_level);
	    const bool opens_new_stream = (candidate_stream == active_stream_count);
	    for (int32_t level = start_level; level <= end_level; ++level) {
	      const int32_t old_stream_aiv = opens_new_stream ? 0 : stream_aiv_peaks[candidate_stream][level];
	      const int32_t old_stream_aic = opens_new_stream ? 0 : stream_aic_peaks[candidate_stream][level];
	      const int32_t new_stream_aiv = std::max(old_stream_aiv, unit.aiv_peak_hist[level]);
	      const int32_t new_stream_aic = std::max(old_stream_aic, unit.aic_peak_hist[level]);
	      const int32_t new_global_aiv = global_aiv_loads[level] - old_stream_aiv + new_stream_aiv;
	      const int32_t new_global_aic = global_aic_loads[level] - old_stream_aic + new_stream_aic;
	      const int32_t old_aiv_overflow = std::max(0, global_aiv_loads[level] - options_.aiv_core_limit);
	      const int32_t old_aic_overflow = std::max(0, global_aic_loads[level] - options_.aic_core_limit);
	      const int32_t new_aiv_overflow = std::max(0, new_global_aiv - options_.aiv_core_limit);
	      const int32_t new_aic_overflow = std::max(0, new_global_aic - options_.aic_core_limit);
	      aiv_delta += static_cast<double>(new_aiv_overflow - old_aiv_overflow);
	      aic_delta += static_cast<double>(new_aic_overflow - old_aic_overflow);
	    }
	    return options_.aiv_overflow_weight * aiv_delta + options_.aic_overflow_weight * aic_delta;
	  }

	  double WeightedCoreCapDelta(const int32_t unit_id, const int32_t candidate_stream, const int32_t start_level,
	                              const std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	                              const std::vector<std::vector<int32_t>> &stream_aic_peaks,
	                              const std::vector<int32_t> &global_aiv_loads,
	                              const std::vector<int32_t> &global_aic_loads,
	                              const int32_t active_stream_count) const {
	    const auto &unit = unit_profiles_[unit_id];
	    double aiv_delta = 0.0;
	    double aic_delta = 0.0;
	    const auto end_level = WindowEnd(start_level);
	    const bool opens_new_stream = (candidate_stream == active_stream_count);
	    for (int32_t level = start_level; level <= end_level; ++level) {
	      const int32_t old_stream_aiv = opens_new_stream ? 0 : stream_aiv_peaks[candidate_stream][level];
	      const int32_t old_stream_aic = opens_new_stream ? 0 : stream_aic_peaks[candidate_stream][level];
	      const int32_t new_stream_aiv = std::max(old_stream_aiv, unit.aiv_peak_hist[level]);
	      const int32_t new_stream_aic = std::max(old_stream_aic, unit.aic_peak_hist[level]);
	      const int32_t new_global_aiv = global_aiv_loads[level] - old_stream_aiv + new_stream_aiv;
	      const int32_t new_global_aic = global_aic_loads[level] - old_stream_aic + new_stream_aic;
	      const int32_t old_aiv_overflow = std::max(0, global_aiv_loads[level] - options_.aiv_core_limit);
	      const int32_t old_aic_overflow = std::max(0, global_aic_loads[level] - options_.aic_core_limit);
	      const int32_t new_aiv_overflow = std::max(0, new_global_aiv - options_.aiv_core_limit);
	      const int32_t new_aic_overflow = std::max(0, new_global_aic - options_.aic_core_limit);
	      aiv_delta += static_cast<double>(new_aiv_overflow - old_aiv_overflow) * unit.time_hist[level];
	      aic_delta += static_cast<double>(new_aic_overflow - old_aic_overflow) * unit.time_hist[level];
	    }
	    return options_.aiv_overflow_weight * aiv_delta + options_.aic_overflow_weight * aic_delta;
	  }

	  double PositiveDenominator(const double value) const {
	    return (CompareDouble(value, kMergeImproveEps) > 0) ? value : kMergeImproveEps;
	  }

	  double LocalResourceSpanEstimate(
	      const int32_t unit_id, const int32_t candidate_stream, const int32_t start_level,
	      const std::vector<std::vector<double>> &stream_time_loads,
	      const std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	      const std::vector<std::vector<int32_t>> &stream_aic_peaks,
	      const std::vector<int32_t> &global_aiv_loads,
	      const std::vector<int32_t> &global_aic_loads,
	      const int32_t active_stream_count) const {
	    const auto &unit = unit_profiles_[unit_id];
	    const bool opens_new_stream = (candidate_stream == active_stream_count);
	    const auto end_level = WindowEnd(start_level);
	    double span = 0.0;
	    for (int32_t level = start_level; level <= end_level; ++level) {
	      const double old_stream_time = opens_new_stream ? 0.0 : stream_time_loads[candidate_stream][level];
	      const double candidate_time = old_stream_time + unit.time_hist[level];
	      double level_peak_time = candidate_time;
	      for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
	        if (physical_stream == candidate_stream) {
	          continue;
	        }
	        level_peak_time = std::max(level_peak_time, stream_time_loads[physical_stream][level]);
	      }

	      const int32_t old_stream_aiv = opens_new_stream ? 0 : stream_aiv_peaks[candidate_stream][level];
	      const int32_t old_stream_aic = opens_new_stream ? 0 : stream_aic_peaks[candidate_stream][level];
	      const int32_t new_stream_aiv = std::max(old_stream_aiv, unit.aiv_peak_hist[level]);
	      const int32_t new_stream_aic = std::max(old_stream_aic, unit.aic_peak_hist[level]);
	      const int32_t new_global_aiv = global_aiv_loads[level] - old_stream_aiv + new_stream_aiv;
	      const int32_t new_global_aic = global_aic_loads[level] - old_stream_aic + new_stream_aic;
	      const double aiv_stretch =
	          static_cast<double>(new_global_aiv) / static_cast<double>(options_.aiv_core_limit);
	      const double aic_stretch =
	          static_cast<double>(new_global_aic) / static_cast<double>(options_.aic_core_limit);
	      const double resource_stretch = std::max(1.0, std::max(aiv_stretch, aic_stretch));
	      span += level_peak_time * resource_stretch;
	    }
	    return span;
	  }

	  std::vector<int32_t> DeduplicateAllCandidates(std::vector<int32_t> &candidates,
	                                                const int32_t active_stream_count,
	                                                const bool include_new_flow) const {
	    if (include_new_flow && (active_stream_count < options_.physical_stream_limit)) {
	      candidates.emplace_back(active_stream_count);
	    }

	    std::vector<int32_t> unique_candidates;
	    unique_candidates.reserve(candidates.size());
	    std::set<int32_t> seen;
	    for (const auto candidate_stream : candidates) {
	      const bool is_existing_stream = (candidate_stream >= 0) && (candidate_stream < active_stream_count);
	      const bool is_new_stream = include_new_flow && (candidate_stream == active_stream_count) &&
	                                 (active_stream_count < options_.physical_stream_limit);
	      if ((!is_existing_stream) && (!is_new_stream)) {
	        continue;
	      }
	      if (seen.insert(candidate_stream).second) {
	        unique_candidates.emplace_back(candidate_stream);
	      }
	    }

	    if (!unique_candidates.empty()) {
	      return unique_candidates;
	    }
	    if (include_new_flow && (active_stream_count < options_.physical_stream_limit)) {
	      return {active_stream_count};
	    }

	    std::vector<int32_t> fallback_candidates;
	    for (int32_t stream = 0; (stream < active_stream_count) && (stream < options_.candidate_limit); ++stream) {
	      fallback_candidates.emplace_back(stream);
	    }
	    return fallback_candidates;
	  }

	  std::vector<int32_t> RankWeightLoadBalanceCandidates(
	      std::vector<int32_t> &candidates, const int32_t unit_id, const int32_t level,
	      const std::vector<int32_t> &assignment,
	      const std::vector<double> &stream_total_times,
	      const std::vector<std::vector<double>> &stream_time_loads,
	      const std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	      const std::vector<std::vector<int32_t>> &stream_aic_peaks,
	      const std::vector<int32_t> &global_aiv_loads,
	      const std::vector<int32_t> &global_aic_loads,
	      const std::unordered_map<int32_t, int32_t> &origin_stream_to_physical,
	      const int32_t active_stream_count,
	      const bool include_new_flow) const {
	    const auto unique_candidates = DeduplicateAllCandidates(candidates, active_stream_count, include_new_flow);
	    std::vector<WeightLoadBalanceScore> scores;
	    scores.reserve(unique_candidates.size());
	    bool has_core_safe_candidate = false;
	    for (const auto candidate_stream : unique_candidates) {
	      auto score = EvaluateWeightLoadBalanceScore(unit_id, candidate_stream, level, assignment, stream_total_times,
	                                                  stream_time_loads, stream_aiv_peaks, stream_aic_peaks,
	                                                  global_aiv_loads, global_aic_loads,
	                                                  origin_stream_to_physical, active_stream_count);
	      if (CompareDouble(score.core_cap_delta, 0.0) == 0) {
	        has_core_safe_candidate = true;
	      }
	      scores.emplace_back(score);
	    }
	    std::sort(scores.begin(), scores.end());

	    std::vector<int32_t> ranked_candidates;
	    ranked_candidates.reserve(scores.size());
	    for (const auto &score : scores) {
	      if (has_core_safe_candidate && (CompareDouble(score.core_cap_delta, 0.0) > 0)) {
	        continue;
	      }
	      ranked_candidates.emplace_back(score.candidate_stream);
	      if (static_cast<int32_t>(ranked_candidates.size()) >= options_.candidate_limit) {
	        break;
	      }
	    }
	    if (!ranked_candidates.empty()) {
	      return ranked_candidates;
	    }
	    for (const auto candidate_stream : unique_candidates) {
	      ranked_candidates.emplace_back(candidate_stream);
	      if (static_cast<int32_t>(ranked_candidates.size()) >= options_.candidate_limit) {
	        break;
	      }
	    }
	    return ranked_candidates;
	  }

  std::vector<int32_t> DeduplicateCandidates(std::vector<int32_t> &candidates,
                                              const int32_t active_stream_count,
                                              const bool include_new_flow) const {
    if (include_new_flow && (active_stream_count < options_.physical_stream_limit)) {
      candidates.emplace_back(active_stream_count);
    }

    std::vector<int32_t> unique_candidates;
    unique_candidates.reserve(candidates.size());
    std::set<int32_t> seen;
    for (const auto candidate_stream : candidates) {
      if (seen.insert(candidate_stream).second) {
        unique_candidates.emplace_back(candidate_stream);
      }
      if (static_cast<int32_t>(unique_candidates.size()) >= options_.candidate_limit) {
        break;
      }
    }

    if (!unique_candidates.empty()) {
      return unique_candidates;
    }
    if (include_new_flow && (active_stream_count < options_.physical_stream_limit)) {
      return {active_stream_count};
    }

    std::vector<int32_t> fallback_candidates;
    for (int32_t stream = 0; (stream < active_stream_count) && (stream < options_.candidate_limit); ++stream) {
      fallback_candidates.emplace_back(stream);
    }
    return fallback_candidates;
  }

  std::vector<int32_t> LoadBalanceCandidateFlows(const int32_t unit_id, const int32_t level,
                                                const std::vector<int32_t> &assignment,
                                                const std::vector<int32_t> &stream_sizes,
                                                const std::vector<std::vector<int32_t>> &stream_level_loads,
                                                const int32_t active_stream_count,
                                                const bool include_new_flow) const {
    std::vector<int32_t> candidates;
    AddAdjacentFlowCandidatesWithSize(candidates, unit_id, assignment, stream_sizes);
    AddLightStreamCandidates(candidates, level, stream_sizes, stream_level_loads, active_stream_count);
    return DeduplicateCandidates(candidates, active_stream_count, include_new_flow);
  }

  int32_t CalcEventLocal(const int32_t unit_id, const int32_t candidate_stream,
                          const std::vector<int32_t> &assignment) const {
    int32_t event_local = 0;
    for (const auto &pred_edge : unit_pred_edges_[unit_id]) {
      const auto neighbor_stream = assignment[pred_edge.first];
      if ((neighbor_stream >= 0) && (neighbor_stream != candidate_stream)) {
        event_local += pred_edge.second;
      }
    }
    for (const auto &succ_edge : unit_succ_edges_[unit_id]) {
      const auto neighbor_stream = assignment[succ_edge.first];
      if ((neighbor_stream >= 0) && (neighbor_stream != candidate_stream)) {
        event_local += succ_edge.second;
      }
    }
    return event_local;
  }

  void AddMainStreamCandidate(std::vector<int32_t> &candidates,
                               const int32_t active_stream_count,
                               const bool include_new_flow) const {
	    if (active_stream_count > options_.main_stream) {
	      candidates.emplace_back(options_.main_stream);
	    } else if (include_new_flow && (active_stream_count == options_.main_stream)) {
	      candidates.emplace_back(options_.main_stream);
	    }
	  }

  void AddAdjacentFlowCandidates(std::vector<int32_t> &candidates,
                                  const int32_t unit_id,
                                  const std::vector<int32_t> &assignment) const {
    const auto adjacent_flow_weights = AdjacentAssignedFlows(unit_id, assignment);
    std::vector<std::pair<int32_t, int32_t>> weighted_flows(adjacent_flow_weights.begin(), adjacent_flow_weights.end());
    std::sort(weighted_flows.begin(), weighted_flows.end(), [](const auto &lhs, const auto &rhs) {
      if (lhs.second != rhs.second) { return lhs.second > rhs.second; }
      return lhs.first < rhs.first;
    });
    for (const auto &flow_and_weight : weighted_flows) {
      candidates.emplace_back(flow_and_weight.first);
    }
  }

	  void AddLowConflictCandidates(std::vector<int32_t> &candidates,
	                                 const int32_t unit_id,
	                                 const int32_t level,
                                 const std::vector<std::vector<int32_t>> &stream_level_loads,
                                 const int32_t active_stream_count) const {
    std::vector<std::pair<int32_t, int32_t>> low_conflict_flows;
    low_conflict_flows.reserve(static_cast<size_t>(active_stream_count));
    const auto &unit_hist = unit_profiles_[unit_id].level_hist;
    for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
      low_conflict_flows.emplace_back(
          ParallelConflictValue(unit_hist, stream_level_loads[physical_stream], level), physical_stream);
    }
    std::sort(low_conflict_flows.begin(), low_conflict_flows.end(), [](const auto &lhs, const auto &rhs) {
      if (lhs.first != rhs.first) { return lhs.first < rhs.first; }
      return lhs.second < rhs.second;
    });
    for (int32_t idx = 0; (idx < options_.low_conflict_limit) && (idx < static_cast<int32_t>(low_conflict_flows.size()));
         ++idx) {
	      candidates.emplace_back(low_conflict_flows[idx].second);
	    }
	  }

	  void AddLowWeightedConflictCandidates(std::vector<int32_t> &candidates,
	                                        const int32_t unit_id,
	                                        const int32_t level,
	                                        const std::vector<std::vector<double>> &stream_time_loads,
	                                        const int32_t active_stream_count) const {
	    std::vector<std::pair<double, int32_t>> low_conflict_flows;
	    low_conflict_flows.reserve(static_cast<size_t>(active_stream_count));
	    const auto &unit_hist = unit_profiles_[unit_id].time_hist;
	    for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
	      low_conflict_flows.emplace_back(
	          WeightedConflictValue(unit_hist, stream_time_loads[physical_stream], level), physical_stream);
	    }
	    std::sort(low_conflict_flows.begin(), low_conflict_flows.end(), [](const auto &lhs, const auto &rhs) {
	      const auto conflict_cmp = CompareDouble(lhs.first, rhs.first);
	      if (conflict_cmp != 0) {
	        return lhs.first < rhs.first;
	      }
	      return lhs.second < rhs.second;
	    });
	    for (int32_t idx = 0; (idx < options_.low_conflict_limit) &&
	                          (idx < static_cast<int32_t>(low_conflict_flows.size())); ++idx) {
	      candidates.emplace_back(low_conflict_flows[idx].second);
	    }
	  }

	  void AddLowCoreDeltaCandidates(std::vector<int32_t> &candidates,
	                                 const int32_t unit_id,
	                                 const int32_t level,
	                                 const std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	                                 const std::vector<std::vector<int32_t>> &stream_aic_peaks,
	                                 const std::vector<int32_t> &global_aiv_loads,
	                                 const std::vector<int32_t> &global_aic_loads,
	                                 const int32_t active_stream_count,
	                                 const bool include_new_flow) const {
	    std::vector<std::pair<double, int32_t>> low_core_delta_flows;
	    low_core_delta_flows.reserve(static_cast<size_t>(active_stream_count + 1));
	    for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
	      low_core_delta_flows.emplace_back(
	          CoreOverflowDelta(unit_id, physical_stream, level, stream_aiv_peaks, stream_aic_peaks,
	                            global_aiv_loads, global_aic_loads, active_stream_count),
	          physical_stream);
	    }
	    if (include_new_flow && (active_stream_count < options_.physical_stream_limit)) {
	      low_core_delta_flows.emplace_back(
	          CoreOverflowDelta(unit_id, active_stream_count, level, stream_aiv_peaks, stream_aic_peaks,
	                            global_aiv_loads, global_aic_loads, active_stream_count),
	          active_stream_count);
	    }
	    std::sort(low_core_delta_flows.begin(), low_core_delta_flows.end(), [](const auto &lhs, const auto &rhs) {
	      const auto delta_cmp = CompareDouble(lhs.first, rhs.first);
	      if (delta_cmp != 0) {
	        return lhs.first < rhs.first;
	      }
	      return lhs.second < rhs.second;
	    });
	    for (int32_t idx = 0; (idx < options_.low_core_delta_limit) &&
	                          (idx < static_cast<int32_t>(low_core_delta_flows.size())); ++idx) {
	      candidates.emplace_back(low_core_delta_flows[idx].second);
	    }
	  }

	  void AddLowWeightedCoreCapCandidates(std::vector<int32_t> &candidates,
	                                       const int32_t unit_id,
	                                       const int32_t level,
	                                       const std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	                                       const std::vector<std::vector<int32_t>> &stream_aic_peaks,
	                                       const std::vector<int32_t> &global_aiv_loads,
	                                       const std::vector<int32_t> &global_aic_loads,
	                                       const int32_t active_stream_count,
	                                       const bool include_new_flow) const {
	    std::vector<std::pair<double, int32_t>> low_core_delta_flows;
	    low_core_delta_flows.reserve(static_cast<size_t>(active_stream_count + 1));
	    for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
	      low_core_delta_flows.emplace_back(
	          WeightedCoreCapDelta(unit_id, physical_stream, level, stream_aiv_peaks, stream_aic_peaks,
	                               global_aiv_loads, global_aic_loads, active_stream_count),
	          physical_stream);
	    }
	    if (include_new_flow && (active_stream_count < options_.physical_stream_limit)) {
	      low_core_delta_flows.emplace_back(
	          WeightedCoreCapDelta(unit_id, active_stream_count, level, stream_aiv_peaks, stream_aic_peaks,
	                               global_aiv_loads, global_aic_loads, active_stream_count),
	          active_stream_count);
	    }
	    std::sort(low_core_delta_flows.begin(), low_core_delta_flows.end(), [](const auto &lhs, const auto &rhs) {
	      const auto delta_cmp = CompareDouble(lhs.first, rhs.first);
	      if (delta_cmp != 0) {
	        return lhs.first < rhs.first;
	      }
	      return lhs.second < rhs.second;
	    });
	    for (int32_t idx = 0; (idx < options_.low_core_delta_limit) &&
	                          (idx < static_cast<int32_t>(low_core_delta_flows.size())); ++idx) {
	      candidates.emplace_back(low_core_delta_flows[idx].second);
	    }
	  }

  void AddAdjacentFlowCandidatesWithSize(std::vector<int32_t> &candidates,
                                          const int32_t unit_id,
                                          const std::vector<int32_t> &assignment,
                                          const std::vector<int32_t> &stream_sizes) const {
    const auto adjacent_flow_weights = AdjacentAssignedFlows(unit_id, assignment);
    std::vector<std::pair<int32_t, int32_t>> weighted_flows(adjacent_flow_weights.begin(), adjacent_flow_weights.end());
    std::sort(weighted_flows.begin(), weighted_flows.end(),
              [&stream_sizes](const auto &lhs, const auto &rhs) {
                if (lhs.second != rhs.second) { return lhs.second > rhs.second; }
                const auto lhs_size = stream_sizes[lhs.first];
                const auto rhs_size = stream_sizes[rhs.first];
                if (lhs_size != rhs_size) { return lhs_size < rhs_size; }
                return lhs.first < rhs.first;
              });
    for (const auto &flow_and_weight : weighted_flows) {
      candidates.emplace_back(flow_and_weight.first);
    }
  }

  void AddLightStreamCandidates(std::vector<int32_t> &candidates,
                                 const int32_t level,
                                 const std::vector<int32_t> &stream_sizes,
                                 const std::vector<std::vector<int32_t>> &stream_level_loads,
                                 const int32_t active_stream_count) const {
    std::vector<std::pair<std::pair<int32_t, int32_t>, int32_t>> light_flows;
    light_flows.reserve(static_cast<size_t>(active_stream_count));
    for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
      light_flows.emplace_back(std::make_pair(StreamWindowLoad(stream_level_loads, physical_stream, level),
                                               stream_sizes[physical_stream]),
                               physical_stream);
    }
    std::sort(light_flows.begin(), light_flows.end(), [](const auto &lhs, const auto &rhs) {
      if (lhs.first.first != rhs.first.first) { return lhs.first.first < rhs.first.first; }
      if (lhs.first.second != rhs.first.second) { return lhs.first.second < rhs.first.second; }
      return lhs.second < rhs.second;
    });
    for (int32_t idx = 0; (idx < options_.light_stream_limit) && (idx < static_cast<int32_t>(light_flows.size()));
         ++idx) {
      candidates.emplace_back(light_flows[idx].second);
    }
  }

	  void AddLightTimeStreamCandidates(std::vector<int32_t> &candidates,
	                                    const int32_t level,
	                                    const std::vector<double> &stream_total_times,
	                                    const std::vector<std::vector<double>> &stream_time_loads,
	                                    const int32_t active_stream_count) const {
	    std::vector<std::pair<std::pair<double, double>, int32_t>> light_flows;
	    light_flows.reserve(static_cast<size_t>(active_stream_count));
	    for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
	      light_flows.emplace_back(std::make_pair(StreamWindowTimeLoad(stream_time_loads, physical_stream, level),
	                                               stream_total_times[physical_stream]),
	                               physical_stream);
	    }
	    std::sort(light_flows.begin(), light_flows.end(), [](const auto &lhs, const auto &rhs) {
	      const auto window_cmp = CompareDouble(lhs.first.first, rhs.first.first);
	      if (window_cmp != 0) {
	        return lhs.first.first < rhs.first.first;
	      }
	      const auto total_cmp = CompareDouble(lhs.first.second, rhs.first.second);
	      if (total_cmp != 0) {
	        return lhs.first.second < rhs.first.second;
	      }
	      return lhs.second < rhs.second;
	    });
	    for (int32_t idx = 0; (idx < options_.light_stream_limit) &&
	                          (idx < static_cast<int32_t>(light_flows.size())); ++idx) {
	      candidates.emplace_back(light_flows[idx].second);
	    }
	  }

	  void AddOriginStreamHintCandidate(std::vector<int32_t> &candidates,
	                                    const int32_t unit_id,
	                                    const std::unordered_map<int32_t, int32_t> &origin_stream_to_physical,
	                                    const int32_t active_stream_count,
	                                    const bool include_new_flow) const {
	    const auto origin_stream_hint = unit_profiles_[unit_id].origin_stream_hint;
	    if (origin_stream_hint < 0) {
	      return;
	    }
	    const auto mapped_iter = origin_stream_to_physical.find(origin_stream_hint);
	    if (mapped_iter != origin_stream_to_physical.end()) {
	      if ((mapped_iter->second >= 0) && (mapped_iter->second < active_stream_count)) {
	        candidates.emplace_back(mapped_iter->second);
	      }
	      return;
	    }
	    if (include_new_flow && (active_stream_count < options_.physical_stream_limit)) {
	      candidates.emplace_back(active_stream_count);
	    }
	  }

	  std::vector<int32_t> MainStreamCandidateFlows(const int32_t unit_id, const int32_t level,
	                                                const std::vector<int32_t> &assignment,
	                                                const std::vector<std::vector<int32_t>> &stream_level_loads,
	                                                const int32_t active_stream_count,
	                                                const bool include_new_flow) const {
	    const bool can_use_main_stream = (options_.main_stream < active_stream_count) ||
	        (include_new_flow && (options_.main_stream == active_stream_count) &&
	         (active_stream_count < options_.physical_stream_limit));
	    if (MustAssignToMainStream(unit_id, level) && can_use_main_stream) {
	      return {options_.main_stream};
	    }
    std::vector<int32_t> candidates;
    AddMainStreamCandidate(candidates, active_stream_count, include_new_flow);
    AddAdjacentFlowCandidates(candidates, unit_id, assignment);
	    AddLowConflictCandidates(candidates, unit_id, level, stream_level_loads, active_stream_count);
	    return DeduplicateCandidates(candidates, active_stream_count, include_new_flow);
	  }

	  std::vector<int32_t> WeightedCoreCandidateFlows(
	      const int32_t unit_id, const int32_t level, const std::vector<int32_t> &assignment,
	      const std::vector<std::vector<double>> &stream_time_loads,
	      const std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	      const std::vector<std::vector<int32_t>> &stream_aic_peaks,
	      const std::vector<int32_t> &global_aiv_loads,
	      const std::vector<int32_t> &global_aic_loads,
	      const int32_t active_stream_count,
	      const bool include_new_flow) const {
	    const bool can_use_main_stream = (options_.main_stream < active_stream_count) ||
	        (include_new_flow && (options_.main_stream == active_stream_count) &&
	         (active_stream_count < options_.physical_stream_limit));
	    if (MustAssignToMainStream(unit_id, level) && can_use_main_stream) {
	      const auto main_delta = CoreOverflowDelta(unit_id, options_.main_stream, level, stream_aiv_peaks,
	                                                stream_aic_peaks, global_aiv_loads, global_aic_loads,
	                                                active_stream_count);
	      if (CompareDouble(main_delta, 0.0) == 0) {
	        return {options_.main_stream};
	      }
	    }

	    std::vector<int32_t> candidates;
	    AddMainStreamCandidate(candidates, active_stream_count, include_new_flow);
	    AddLowCoreDeltaCandidates(candidates, unit_id, level, stream_aiv_peaks, stream_aic_peaks,
	                              global_aiv_loads, global_aic_loads, active_stream_count, include_new_flow);
	    AddAdjacentFlowCandidates(candidates, unit_id, assignment);
	    AddLowWeightedConflictCandidates(candidates, unit_id, level, stream_time_loads, active_stream_count);
	    return DeduplicateCandidates(candidates, active_stream_count, include_new_flow);
	  }

	  std::vector<int32_t> WeightLoadBalanceCandidateFlows(
	      const int32_t unit_id, const int32_t level, const std::vector<int32_t> &assignment,
	      const std::vector<double> &stream_total_times,
	      const std::vector<std::vector<double>> &stream_time_loads,
	      const std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	      const std::vector<std::vector<int32_t>> &stream_aic_peaks,
	      const std::vector<int32_t> &global_aiv_loads,
	      const std::vector<int32_t> &global_aic_loads,
	      const std::unordered_map<int32_t, int32_t> &origin_stream_to_physical,
	      const int32_t active_stream_count,
	      const bool include_new_flow) const {
	    const bool can_use_main_stream = (options_.main_stream < active_stream_count) ||
	        (include_new_flow && (options_.main_stream == active_stream_count) &&
	         (active_stream_count < options_.physical_stream_limit));
	    if ((unit_solo_mass_[unit_id] == unit_profiles_[unit_id].size) && can_use_main_stream) {
	      const auto main_delta = WeightedCoreCapDelta(unit_id, options_.main_stream, level, stream_aiv_peaks,
	                                                   stream_aic_peaks, global_aiv_loads, global_aic_loads,
	                                                   active_stream_count);
	      if (CompareDouble(main_delta, 0.0) == 0) {
	        return {options_.main_stream};
	      }
	    }

	    std::vector<int32_t> candidates;
	    AddOriginStreamHintCandidate(candidates, unit_id, origin_stream_to_physical, active_stream_count,
	                                 include_new_flow);
	    AddMainStreamCandidate(candidates, active_stream_count, include_new_flow);
	    AddAdjacentFlowCandidates(candidates, unit_id, assignment);
	    AddLightTimeStreamCandidates(candidates, level, stream_total_times, stream_time_loads, active_stream_count);
	    AddLowWeightedCoreCapCandidates(candidates, unit_id, level, stream_aiv_peaks, stream_aic_peaks,
	                                    global_aiv_loads, global_aic_loads, active_stream_count, include_new_flow);
	    AddLowWeightedConflictCandidates(candidates, unit_id, level, stream_time_loads, active_stream_count);
	    return RankWeightLoadBalanceCandidates(candidates, unit_id, level, assignment, stream_total_times,
	                                           stream_time_loads, stream_aiv_peaks, stream_aic_peaks,
	                                           global_aiv_loads, global_aic_loads, origin_stream_to_physical,
	                                           active_stream_count, include_new_flow);
	  }

	LiteScore EvaluateLiteScore(const int32_t unit_id, const int32_t candidate_stream, const int32_t level,
                                 const std::vector<int32_t> &assignment, const std::vector<int32_t> &stream_sizes,
                                 const std::vector<std::vector<int32_t>> &stream_level_loads,
                                 const int32_t active_stream_count) const {
    LiteScore score;
    const auto &unit = unit_profiles_[unit_id];
    const bool opens_new_stream = (candidate_stream == active_stream_count);
    const auto projected_stream_count = active_stream_count + (opens_new_stream ? 1 : 0);

    score.event_local = CalcEventLocal(unit_id, candidate_stream, assignment);

    std::vector<int32_t> window_loads;
    window_loads.reserve(static_cast<size_t>(projected_stream_count));
    for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
      window_loads.emplace_back(StreamWindowLoad(stream_level_loads, physical_stream, level));
    }
    if (opens_new_stream) {
      window_loads.emplace_back(0);
    }
    window_loads[candidate_stream] += WindowMass(unit.level_hist, level);

    double window_mean = 0.0;
    int32_t window_peak = 0;
    for (const auto load : window_loads) {
      window_mean += static_cast<double>(load);
      window_peak = std::max(window_peak, load);
    }
    window_mean /= static_cast<double>(projected_stream_count);

    double window_var = 0.0;
    for (const auto load : window_loads) {
      const auto diff = static_cast<double>(load) - window_mean;
      window_var += diff * diff;
    }
    window_var /= static_cast<double>(projected_stream_count);

    score.window_balance = static_cast<double>(window_peak) + window_var;
    score.total_load = (opens_new_stream ? 0 : stream_sizes[candidate_stream]) + unit.size;
    score.candidate_stream = candidate_stream;
    score.total = options_.event_local_weight * static_cast<double>(score.event_local) +
                  options_.window_balance_weight * score.window_balance +
                  options_.total_load_weight * static_cast<double>(score.total_load) +
                  options_.new_flow_penalty_weight * static_cast<double>(opens_new_stream ? 1 : 0);
    return score;
  }

	  ConcurrentScore EvaluateConcurrentScore(const int32_t unit_id, const int32_t candidate_stream,
	                                            const int32_t level, const std::vector<int32_t> &assignment,
	                                            const std::vector<std::vector<int32_t>> &stream_level_loads,
                                            const int32_t active_stream_count) const {
    ConcurrentScore score;
    const bool opens_new_stream = (candidate_stream == active_stream_count);
    score.event_local = CalcEventLocal(unit_id, candidate_stream, assignment);
    if (!opens_new_stream) {
      score.parallel_conflict =
          ParallelConflictValue(unit_profiles_[unit_id].level_hist, stream_level_loads[candidate_stream], level);
    }
    score.new_flow_penalty = opens_new_stream ? 1 : 0;
    score.main_stream_bonus = (candidate_stream == options_.main_stream) ? unit_solo_mass_[unit_id] : 0;
    score.total = options_.event_local_weight * static_cast<double>(score.event_local) +
                  options_.parallel_conflict_weight * static_cast<double>(score.parallel_conflict) +
                  options_.new_flow_penalty_weight * static_cast<double>(score.new_flow_penalty) -
	                  options_.main_stream_bonus_weight * static_cast<double>(score.main_stream_bonus);
	    return score;
	  }

	  WeightedCoreScore EvaluateWeightedCoreScore(
	      const int32_t unit_id, const int32_t candidate_stream, const int32_t level,
	      const std::vector<int32_t> &assignment,
	      const std::vector<std::vector<double>> &stream_time_loads,
	      const std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	      const std::vector<std::vector<int32_t>> &stream_aic_peaks,
	      const std::vector<int32_t> &global_aiv_loads,
	      const std::vector<int32_t> &global_aic_loads,
	      const int32_t active_stream_count) const {
	    WeightedCoreScore score;
	    const bool opens_new_stream = (candidate_stream == active_stream_count);
	    score.event_local = CalcEventLocal(unit_id, candidate_stream, assignment);
	    if (!opens_new_stream) {
	      score.weighted_conflict = WeightedConflictValue(unit_profiles_[unit_id].time_hist,
	                                                      stream_time_loads[candidate_stream], level);
	    }
	    score.core_overflow_delta = CoreOverflowDelta(unit_id, candidate_stream, level, stream_aiv_peaks,
	                                                  stream_aic_peaks, global_aiv_loads, global_aic_loads,
	                                                  active_stream_count);
	    score.new_flow_penalty = opens_new_stream ? 1 : 0;
	    score.main_stream_bonus = (candidate_stream == options_.main_stream) ? unit_weighted_solo_mass_[unit_id] : 0.0;
	    score.candidate_stream = candidate_stream;
	    score.total = options_.event_local_weight * static_cast<double>(score.event_local) +
	                  options_.weighted_conflict_weight * score.weighted_conflict +
	                  options_.core_overflow_weight * score.core_overflow_delta +
	                  options_.new_flow_penalty_weight * static_cast<double>(score.new_flow_penalty) -
	                  options_.main_stream_bonus_weight * score.main_stream_bonus;
	    return score;
	  }

	  WeightLoadBalanceScore EvaluateWeightLoadBalanceScore(
	      const int32_t unit_id, const int32_t candidate_stream, const int32_t level,
	      const std::vector<int32_t> &assignment,
	      const std::vector<double> &stream_total_times,
	      const std::vector<std::vector<double>> &stream_time_loads,
	      const std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	      const std::vector<std::vector<int32_t>> &stream_aic_peaks,
	      const std::vector<int32_t> &global_aiv_loads,
	      const std::vector<int32_t> &global_aic_loads,
	      const std::unordered_map<int32_t, int32_t> &origin_stream_to_physical,
	      const int32_t active_stream_count) const {
	    WeightLoadBalanceScore score;
	    const auto &unit = unit_profiles_[unit_id];
	    const bool opens_new_stream = (candidate_stream == active_stream_count);
	    const auto projected_stream_count = active_stream_count + (opens_new_stream ? 1 : 0);
	    score.event_local = CalcEventLocal(unit_id, candidate_stream, assignment);
	    if (!opens_new_stream) {
	      score.time_conflict = WeightedConflictValue(unit.time_hist, stream_time_loads[candidate_stream], level);
	    }
	    score.core_cap_delta = WeightedCoreCapDelta(unit_id, candidate_stream, level, stream_aiv_peaks,
	                                                stream_aic_peaks, global_aiv_loads, global_aic_loads,
	                                                active_stream_count);
	    score.time_load = (opens_new_stream ? 0.0 : stream_total_times[candidate_stream]) + unit.total_duration;
	    score.local_resource_span =
	        LocalResourceSpanEstimate(unit_id, candidate_stream, level, stream_time_loads, stream_aiv_peaks,
	                                  stream_aic_peaks, global_aiv_loads, global_aic_loads, active_stream_count);
	    score.new_flow_penalty = opens_new_stream ? 1 : 0;
	    const auto origin_stream_hint = unit.origin_stream_hint;
	    if (origin_stream_hint >= 0) {
	      const auto mapped_iter = origin_stream_to_physical.find(origin_stream_hint);
	      if (((mapped_iter != origin_stream_to_physical.end()) && (mapped_iter->second == candidate_stream)) ||
	          ((mapped_iter == origin_stream_to_physical.end()) && opens_new_stream)) {
	        score.origin_stream_match = 1;
	      }
	    }
	    score.candidate_stream = candidate_stream;

	    double assigned_total_time = 0.0;
	    double window_total_time = WindowTimeMass(unit.time_hist, level);
	    for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
	      assigned_total_time += stream_total_times[physical_stream];
	      window_total_time += StreamWindowTimeLoad(stream_time_loads, physical_stream, level);
	    }
	    const double unit_window_time = WindowTimeMass(unit.time_hist, level);
	    const double avg_projected_total_time =
	        (projected_stream_count > 0)
	            ? ((assigned_total_time + unit.total_duration) / static_cast<double>(projected_stream_count))
	            : unit.total_duration;
	    const double avg_projected_window_time =
	        (projected_stream_count > 0)
	            ? (window_total_time / static_cast<double>(projected_stream_count))
	            : unit_window_time;
	    const double time_conflict_norm =
	        score.time_conflict / PositiveDenominator(unit_window_time * avg_projected_window_time);
	    const double core_cap_norm =
	        score.core_cap_delta /
	        PositiveDenominator(unit_window_time *
	                            static_cast<double>(std::max(options_.aiv_core_limit, options_.aic_core_limit)));
	    const double time_load_norm = score.time_load / PositiveDenominator(avg_projected_total_time);
	    const double local_resource_span_norm =
	        score.local_resource_span / PositiveDenominator(avg_projected_window_time);
	    score.total = options_.event_local_weight * static_cast<double>(score.event_local) +
	                  options_.weighted_conflict_weight * time_conflict_norm +
	                  options_.core_overflow_weight * core_cap_norm +
	                  options_.resource_time_load_weight * time_load_norm +
	                  options_.resource_time_load_weight * local_resource_span_norm +
	                  options_.new_flow_penalty_weight * static_cast<double>(score.new_flow_penalty) -
	                  options_.origin_stream_hint_bonus_weight * static_cast<double>(score.origin_stream_match);
	    return score;
	  }

	  int32_t ApplyUnitToLoadBalanceStream(const int32_t unit_id, const int32_t candidate_stream,
	                                     std::vector<int32_t> &assignment, std::vector<int32_t> &stream_sizes,
                                     std::vector<std::vector<int32_t>> &stream_level_loads,
                                     int32_t active_stream_count) const {
    if (candidate_stream == active_stream_count) {
      stream_sizes.emplace_back(0);
      stream_level_loads.emplace_back(static_cast<size_t>(max_level_ + 1), 0);
      ++active_stream_count;
    }
    assignment[unit_id] = candidate_stream;
    const auto &unit = unit_profiles_[unit_id];
    stream_sizes[candidate_stream] += unit.size;
    for (size_t level = 0UL; level < unit.level_hist.size(); ++level) {
      if (unit.level_hist[level] != 0) {
        stream_level_loads[candidate_stream][level] += unit.level_hist[level];
      }
    }
    return active_stream_count;
  }

	  int32_t ApplyUnitToMainStream(const int32_t unit_id, const int32_t candidate_stream,
	                                     std::vector<int32_t> &assignment,
	                                     std::vector<std::vector<int32_t>> &stream_level_loads,
                                     int32_t active_stream_count) const {
    if (candidate_stream == active_stream_count) {
      stream_level_loads.emplace_back(static_cast<size_t>(max_level_ + 1), 0);
      ++active_stream_count;
    }
    assignment[unit_id] = candidate_stream;
    const auto &unit = unit_profiles_[unit_id];
    for (size_t level = 0UL; level < unit.level_hist.size(); ++level) {
      if (unit.level_hist[level] != 0) {
        stream_level_loads[candidate_stream][level] += unit.level_hist[level];
      }
	    }
	    return active_stream_count;
	  }

	  int32_t ApplyUnitToWeightedCoreStream(const int32_t unit_id, const int32_t candidate_stream,
	                                        std::vector<int32_t> &assignment,
	                                        std::vector<std::vector<double>> &stream_time_loads,
	                                        std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	                                        std::vector<std::vector<int32_t>> &stream_aic_peaks,
	                                        std::vector<int32_t> &global_aiv_loads,
	                                        std::vector<int32_t> &global_aic_loads,
	                                        int32_t active_stream_count) const {
	    if (candidate_stream == active_stream_count) {
	      stream_time_loads.emplace_back(static_cast<size_t>(max_level_ + 1), 0.0);
	      stream_aiv_peaks.emplace_back(static_cast<size_t>(max_level_ + 1), 0);
	      stream_aic_peaks.emplace_back(static_cast<size_t>(max_level_ + 1), 0);
	      ++active_stream_count;
	    }
	    assignment[unit_id] = candidate_stream;
	    const auto &unit = unit_profiles_[unit_id];
	    for (size_t level = 0UL; level < unit.time_hist.size(); ++level) {
	      stream_time_loads[candidate_stream][level] += unit.time_hist[level];

	      const auto old_aiv_peak = stream_aiv_peaks[candidate_stream][level];
	      const auto new_aiv_peak = std::max(old_aiv_peak, unit.aiv_peak_hist[level]);
	      if (new_aiv_peak != old_aiv_peak) {
	        stream_aiv_peaks[candidate_stream][level] = new_aiv_peak;
	        global_aiv_loads[level] += new_aiv_peak - old_aiv_peak;
	      }

	      const auto old_aic_peak = stream_aic_peaks[candidate_stream][level];
	      const auto new_aic_peak = std::max(old_aic_peak, unit.aic_peak_hist[level]);
	      if (new_aic_peak != old_aic_peak) {
	        stream_aic_peaks[candidate_stream][level] = new_aic_peak;
	        global_aic_loads[level] += new_aic_peak - old_aic_peak;
	      }
	    }
	    return active_stream_count;
	  }

	  int32_t ApplyUnitToWeightLoadBalanceStream(const int32_t unit_id, const int32_t candidate_stream,
	                                         std::vector<int32_t> &assignment,
	                                         std::vector<double> &stream_total_times,
	                                         std::vector<std::vector<double>> &stream_time_loads,
	                                         std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	                                         std::vector<std::vector<int32_t>> &stream_aic_peaks,
	                                         std::vector<int32_t> &global_aiv_loads,
	                                         std::vector<int32_t> &global_aic_loads,
	                                         int32_t active_stream_count) const {
	    if (candidate_stream == active_stream_count) {
	      stream_total_times.emplace_back(0.0);
	      stream_time_loads.emplace_back(static_cast<size_t>(max_level_ + 1), 0.0);
	      stream_aiv_peaks.emplace_back(static_cast<size_t>(max_level_ + 1), 0);
	      stream_aic_peaks.emplace_back(static_cast<size_t>(max_level_ + 1), 0);
	      ++active_stream_count;
	    }
	    assignment[unit_id] = candidate_stream;
	    const auto &unit = unit_profiles_[unit_id];
	    stream_total_times[candidate_stream] += unit.total_duration;
	    for (size_t level = 0UL; level < unit.time_hist.size(); ++level) {
	      stream_time_loads[candidate_stream][level] += unit.time_hist[level];

	      const auto old_aiv_peak = stream_aiv_peaks[candidate_stream][level];
	      const auto new_aiv_peak = std::max(old_aiv_peak, unit.aiv_peak_hist[level]);
	      if (new_aiv_peak != old_aiv_peak) {
	        stream_aiv_peaks[candidate_stream][level] = new_aiv_peak;
	        global_aiv_loads[level] += new_aiv_peak - old_aiv_peak;
	      }

	      const auto old_aic_peak = stream_aic_peaks[candidate_stream][level];
	      const auto new_aic_peak = std::max(old_aic_peak, unit.aic_peak_hist[level]);
	      if (new_aic_peak != old_aic_peak) {
	        stream_aic_peaks[candidate_stream][level] = new_aic_peak;
	        global_aic_loads[level] += new_aic_peak - old_aic_peak;
	      }
	    }
	    return active_stream_count;
	  }

	  void RebuildWeightLoadBalanceCorePeaks(const std::vector<int32_t> &assignment,
	                                         std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	                                         std::vector<std::vector<int32_t>> &stream_aic_peaks,
	                                         std::vector<int32_t> &global_aiv_loads,
	                                         std::vector<int32_t> &global_aic_loads,
	                                         const int32_t active_stream_count) const {
	    stream_aiv_peaks.assign(static_cast<size_t>(active_stream_count),
	                            std::vector<int32_t>(static_cast<size_t>(max_level_ + 1), 0));
	    stream_aic_peaks.assign(static_cast<size_t>(active_stream_count),
	                            std::vector<int32_t>(static_cast<size_t>(max_level_ + 1), 0));
	    global_aiv_loads.assign(static_cast<size_t>(max_level_ + 1), 0);
	    global_aic_loads.assign(static_cast<size_t>(max_level_ + 1), 0);

	    for (int32_t assigned_unit_id = 0; assigned_unit_id < static_cast<int32_t>(assignment.size());
	         ++assigned_unit_id) {
	      const auto physical_stream = assignment[assigned_unit_id];
	      if ((physical_stream < 0) || (physical_stream >= active_stream_count)) {
	        continue;
	      }
	      const auto &unit = unit_profiles_[assigned_unit_id];
	      for (size_t level = 0UL; level < unit.time_hist.size(); ++level) {
	        stream_aiv_peaks[physical_stream][level] =
	            std::max(stream_aiv_peaks[physical_stream][level], unit.aiv_peak_hist[level]);
	        stream_aic_peaks[physical_stream][level] =
	            std::max(stream_aic_peaks[physical_stream][level], unit.aic_peak_hist[level]);
	      }
	    }

	    for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
	      for (int32_t level = 0; level <= max_level_; ++level) {
	        global_aiv_loads[level] += stream_aiv_peaks[physical_stream][level];
	        global_aic_loads[level] += stream_aic_peaks[physical_stream][level];
	      }
	    }
	  }

	  void RebuildOriginStreamToPhysical(const std::vector<int32_t> &assignment,
	                                     std::unordered_map<int32_t, int32_t> &origin_stream_to_physical) const {
	    origin_stream_to_physical.clear();
	    for (int32_t unit_id = 0; unit_id < static_cast<int32_t>(assignment.size()); ++unit_id) {
	      const auto physical_stream = assignment[unit_id];
	      const auto origin_stream_hint = unit_profiles_[unit_id].origin_stream_hint;
	      if ((physical_stream >= 0) && (origin_stream_hint >= 0) &&
	          (origin_stream_to_physical.find(origin_stream_hint) == origin_stream_to_physical.end())) {
	        origin_stream_to_physical.emplace(origin_stream_hint, physical_stream);
	      }
	    }
	  }

	  int32_t RemoveUnitFromLoadBalanceStream(const int32_t unit_id, std::vector<int32_t> &assignment,
                                        std::vector<int32_t> &stream_sizes,
                                        std::vector<std::vector<int32_t>> &stream_level_loads) const {
    const auto physical_stream = assignment[unit_id];
    if (physical_stream < 0) {
      MINIDAG_LOG_ERROR("Try to remove unassigned unit %d.", unit_id);
      return -1;
    }

    assignment[unit_id] = -1;
    const auto &unit = unit_profiles_[unit_id];
    stream_sizes[physical_stream] -= unit.size;
    for (size_t level = 0UL; level < unit.level_hist.size(); ++level) {
      if (unit.level_hist[level] != 0) {
        stream_level_loads[physical_stream][level] -= unit.level_hist[level];
      }
    }
    return physical_stream;
  }

	  int32_t RemoveUnitFromWeightLoadBalanceStream(const int32_t unit_id,
	                                                std::vector<int32_t> &assignment,
	                                                std::vector<double> &stream_total_times,
	                                                std::vector<std::vector<double>> &stream_time_loads,
	                                                std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	                                                std::vector<std::vector<int32_t>> &stream_aic_peaks,
	                                                std::vector<int32_t> &global_aiv_loads,
	                                                std::vector<int32_t> &global_aic_loads,
	                                                const int32_t active_stream_count) const {
	    const auto physical_stream = assignment[unit_id];
	    if (physical_stream < 0) {
	      MINIDAG_LOG_ERROR("Try to remove unassigned weight-load-balance unit %d.", unit_id);
	      return -1;
	    }

	    assignment[unit_id] = -1;
	    const auto &unit = unit_profiles_[unit_id];
	    stream_total_times[physical_stream] -= unit.total_duration;
	    for (size_t level = 0UL; level < unit.time_hist.size(); ++level) {
	      stream_time_loads[physical_stream][level] -= unit.time_hist[level];
	    }
	    RebuildWeightLoadBalanceCorePeaks(assignment, stream_aiv_peaks, stream_aic_peaks,
	                                      global_aiv_loads, global_aic_loads, active_stream_count);
	    return physical_stream;
	  }

  int32_t RemoveUnitFromMainStream(const int32_t unit_id, std::vector<int32_t> &assignment,
                                        std::vector<std::vector<int32_t>> &stream_level_loads) const {
    const auto physical_stream = assignment[unit_id];
    if (physical_stream < 0) {
      MINIDAG_LOG_ERROR("Try to remove unassigned unit %d.", unit_id);
      return -1;
    }

    assignment[unit_id] = -1;
    const auto &unit = unit_profiles_[unit_id];
    for (size_t level = 0UL; level < unit.level_hist.size(); ++level) {
      if (unit.level_hist[level] != 0) {
        stream_level_loads[physical_stream][level] -= unit.level_hist[level];
      }
    }
    return physical_stream;
  }

  void RepairLoadBalanceRecentUnits(const int32_t level, const std::vector<int32_t> &recent_unit_ids,
                                  std::vector<int32_t> &assignment, std::vector<int32_t> &stream_sizes,
                                  std::vector<std::vector<int32_t>> &stream_level_loads,
                                  const int32_t active_stream_count) const {
    int32_t move_count = 0;
    while (move_count < options_.repair_moves) {
      BestRepairMove best_move;
      for (const auto unit_id : recent_unit_ids) {
        const auto current_stream =
            RemoveUnitFromLoadBalanceStream(unit_id, assignment, stream_sizes, stream_level_loads);
        const auto current_score = EvaluateLiteScore(unit_id, current_stream, level, assignment, stream_sizes,
                                                     stream_level_loads, active_stream_count);

        auto candidate_flows = LoadBalanceCandidateFlows(unit_id, level, assignment, stream_sizes, stream_level_loads,
                                                       active_stream_count, false);
        if (std::find(candidate_flows.begin(), candidate_flows.end(), current_stream) == candidate_flows.end()) {
          candidate_flows.emplace_back(current_stream);
        }

        int32_t best_candidate = current_stream;
        auto best_score = EvaluateLiteScore(unit_id, current_stream, level, assignment, stream_sizes,
                                            stream_level_loads, active_stream_count);
        for (const auto candidate_stream : candidate_flows) {
          const auto score = EvaluateLiteScore(unit_id, candidate_stream, level, assignment, stream_sizes,
                                               stream_level_loads, active_stream_count);
          if (score < best_score) {
            best_score = score;
            best_candidate = candidate_stream;
          }
        }
        (void)ApplyUnitToLoadBalanceStream(unit_id, current_stream, assignment, stream_sizes, stream_level_loads,
                                         active_stream_count);

        const auto improvement = current_score.total - best_score.total;
        if ((best_candidate != current_stream) && (improvement > kMergeImproveEps) &&
            (improvement > best_move.improvement)) {
          best_move = {unit_id, current_stream, best_candidate, improvement};
        }
      }

      if (best_move.unit_id < 0) {
        return;
      }
      (void)RemoveUnitFromLoadBalanceStream(best_move.unit_id, assignment, stream_sizes, stream_level_loads);
      (void)ApplyUnitToLoadBalanceStream(best_move.unit_id, best_move.to_stream, assignment, stream_sizes,
                                       stream_level_loads, active_stream_count);
      ++move_count;
    }
  }

	  void RepairWeightLoadBalanceRecentUnits(
	      const int32_t level, const std::vector<int32_t> &recent_unit_ids,
	      std::vector<int32_t> &assignment,
	      std::vector<double> &stream_total_times,
	      std::vector<std::vector<double>> &stream_time_loads,
	      std::vector<std::vector<int32_t>> &stream_aiv_peaks,
	      std::vector<std::vector<int32_t>> &stream_aic_peaks,
	      std::vector<int32_t> &global_aiv_loads,
	      std::vector<int32_t> &global_aic_loads,
	      std::unordered_map<int32_t, int32_t> &origin_stream_to_physical,
	      const int32_t active_stream_count) const {
	    int32_t move_count = 0;
	    while (move_count < options_.repair_moves) {
	      BestRepairMove best_move;
	      for (const auto unit_id : recent_unit_ids) {
	        const auto current_stream =
	            RemoveUnitFromWeightLoadBalanceStream(unit_id, assignment, stream_total_times, stream_time_loads,
	                                                  stream_aiv_peaks, stream_aic_peaks, global_aiv_loads,
	                                                  global_aic_loads, active_stream_count);
	        if (current_stream < 0) {
	          continue;
	        }
	        const auto current_score =
	            EvaluateWeightLoadBalanceScore(unit_id, current_stream, level, assignment, stream_total_times,
	                                           stream_time_loads, stream_aiv_peaks, stream_aic_peaks,
	                                           global_aiv_loads, global_aic_loads, origin_stream_to_physical,
	                                           active_stream_count);

	        auto candidate_flows =
	            WeightLoadBalanceCandidateFlows(unit_id, level, assignment, stream_total_times, stream_time_loads,
	                                            stream_aiv_peaks, stream_aic_peaks, global_aiv_loads,
	                                            global_aic_loads, origin_stream_to_physical, active_stream_count,
	                                            false);
	        if (std::find(candidate_flows.begin(), candidate_flows.end(), current_stream) == candidate_flows.end()) {
	          candidate_flows.emplace_back(current_stream);
	        }

	        int32_t best_candidate = current_stream;
	        auto best_score =
	            EvaluateWeightLoadBalanceScore(unit_id, current_stream, level, assignment, stream_total_times,
	                                           stream_time_loads, stream_aiv_peaks, stream_aic_peaks,
	                                           global_aiv_loads, global_aic_loads, origin_stream_to_physical,
	                                           active_stream_count);
	        for (const auto candidate_stream : candidate_flows) {
	          const auto score =
	              EvaluateWeightLoadBalanceScore(unit_id, candidate_stream, level, assignment, stream_total_times,
	                                             stream_time_loads, stream_aiv_peaks, stream_aic_peaks,
	                                             global_aiv_loads, global_aic_loads, origin_stream_to_physical,
	                                             active_stream_count);
	          if (score < best_score) {
	            best_score = score;
	            best_candidate = candidate_stream;
	          }
	        }
	        (void)ApplyUnitToWeightLoadBalanceStream(unit_id, current_stream, assignment, stream_total_times,
	                                                 stream_time_loads, stream_aiv_peaks, stream_aic_peaks,
	                                                 global_aiv_loads, global_aic_loads, active_stream_count);

	        const auto improvement = current_score.total - best_score.total;
	        if ((best_candidate != current_stream) && (improvement > kMergeImproveEps) &&
	            (improvement > best_move.improvement)) {
	          best_move.unit_id = unit_id;
	          best_move.from_stream = current_stream;
	          best_move.to_stream = best_candidate;
	          best_move.improvement = improvement;
	        }
	      }

	      if (best_move.unit_id < 0) {
	        return;
	      }
	      (void)RemoveUnitFromWeightLoadBalanceStream(best_move.unit_id, assignment, stream_total_times,
	                                                  stream_time_loads, stream_aiv_peaks, stream_aic_peaks,
	                                                  global_aiv_loads, global_aic_loads, active_stream_count);
	      (void)ApplyUnitToWeightLoadBalanceStream(best_move.unit_id, best_move.to_stream, assignment,
	                                               stream_total_times, stream_time_loads, stream_aiv_peaks,
	                                               stream_aic_peaks, global_aiv_loads, global_aic_loads,
	                                               active_stream_count);
	      RebuildOriginStreamToPhysical(assignment, origin_stream_to_physical);
	      ++move_count;
	    }
	  }

  void RepairMainStreamRecentUnits(const int32_t level, const std::vector<int32_t> &recent_unit_ids,
                                  std::vector<int32_t> &assignment,
                                  std::vector<std::vector<int32_t>> &stream_level_loads,
                                  const int32_t active_stream_count) const {
    int32_t move_count = 0;
    while (move_count < options_.repair_moves) {
      BestRepairMove best_move;
      for (const auto unit_id : recent_unit_ids) {
        if (MustAssignToMainStream(unit_id, level)) {
          continue;
        }
        const auto current_stream = RemoveUnitFromMainStream(unit_id, assignment, stream_level_loads);
        const auto current_score =
            EvaluateConcurrentScore(unit_id, current_stream, level, assignment, stream_level_loads, active_stream_count);

        auto candidate_flows =
            MainStreamCandidateFlows(unit_id, level, assignment, stream_level_loads, active_stream_count, false);
        if (std::find(candidate_flows.begin(), candidate_flows.end(), current_stream) == candidate_flows.end()) {
          candidate_flows.emplace_back(current_stream);
        }

        int32_t best_candidate = current_stream;
        auto best_score =
            EvaluateConcurrentScore(unit_id, current_stream, level, assignment, stream_level_loads, active_stream_count);
        for (const auto candidate_stream : candidate_flows) {
          const auto score =
              EvaluateConcurrentScore(unit_id, candidate_stream, level, assignment, stream_level_loads,
                                      active_stream_count);
          if (score < best_score) {
            best_score = score;
            best_candidate = candidate_stream;
          }
        }
        (void)ApplyUnitToMainStream(unit_id, current_stream, assignment, stream_level_loads, active_stream_count);

        const auto improvement = current_score.total - best_score.total;
        if ((best_candidate != current_stream) && (improvement > kMergeImproveEps) &&
            (improvement > best_move.improvement)) {
          best_move = {unit_id, current_stream, best_candidate, improvement};
        }
      }

      if (best_move.unit_id < 0) {
        return;
      }
      (void)RemoveUnitFromMainStream(best_move.unit_id, assignment, stream_level_loads);
      (void)ApplyUnitToMainStream(best_move.unit_id, best_move.to_stream, assignment, stream_level_loads,
                                       active_stream_count);
      ++move_count;
    }
  }

  std::vector<int32_t> CompactAssignment(const std::vector<int32_t> &assignment) const {
    std::set<int32_t> used_streams;
    for (const auto stream : assignment) {
      if (stream < 0) {
        MINIDAG_LOG_ERROR("There is still an unassigned unit when compacting assignment.");
        return {};
      }
      used_streams.insert(stream);
    }
    if (used_streams.empty()) {
      MINIDAG_LOG_ERROR("Merge should produce at least one physical stream.");
      return {};
    }

    std::map<int32_t, int32_t> stream_remap;
    int32_t next_stream = 0;
    for (const auto stream : used_streams) {
      stream_remap.emplace(stream, next_stream++);
    }

    std::vector<int32_t> compact_assignment;
    compact_assignment.reserve(assignment.size());
    for (const auto stream : assignment) {
      compact_assignment.emplace_back(stream_remap.at(stream));
    }
    return compact_assignment;
  }

  const DAGGraph& dag_;
  const std::vector<std::vector<int32_t>> &logical_stream_routes_;
  const StreamMergeOptions &options_;

  std::vector<std::shared_ptr<DAGNode>> topo_nodes_;
  std::unordered_map<std::string, int32_t> node_name_to_index_;
  std::vector<std::vector<int32_t>> preds_;
  std::vector<std::vector<int32_t>> succs_;
  std::vector<int32_t> topo_order_;
  std::vector<int32_t> topo_position_;
  std::vector<int32_t> levels_;
  int32_t max_level_ = 0;
  std::vector<std::pair<int32_t, int32_t>> edge_pairs_;

  std::vector<UnitProfile> unit_profiles_;
  std::vector<int32_t> node_to_unit_;
  int32_t unit_count_ = 0;
	  std::vector<int32_t> global_level_loads_;
	  std::vector<int32_t> unit_solo_mass_;
	  std::vector<double> unit_weighted_solo_mass_;
	  std::unordered_map<std::string, TaskResource> task_resources_;
	  std::vector<std::map<int32_t, int32_t>> unit_pred_edges_;
  std::vector<std::map<int32_t, int32_t>> unit_succ_edges_;
  std::map<int32_t, std::vector<int32_t>> units_by_earliest_level_;
};
}  // namespace

StreamMerger::StreamMerger(const StreamMergeOptions &options) : options_(options) {}

graphStatus StreamMerger::Merge(const DAGGraph& dag,
                                   const std::vector<std::vector<int32_t>> &logical_stream_routes,
                                   std::vector<int32_t> &logical_to_physical_stream) const {
  logical_to_physical_stream.clear();
  if (options_.physical_stream_limit <= 0) {
    MINIDAG_LOG_ERROR("Merge physical stream limit must be greater than 0.");
    return graphStatus::FAILED;
  }
  if (options_.window_width <= 0) {
    MINIDAG_LOG_ERROR("Merge window width must be greater than 0.");
    return graphStatus::FAILED;
  }
  if (options_.candidate_limit <= 0) {
    MINIDAG_LOG_ERROR("Merge candidate limit must be greater than 0.");
    return graphStatus::FAILED;
  }
  if (options_.repair_moves < 0) {
    MINIDAG_LOG_ERROR("Merge repair moves must be greater than or equal to 0.");
    return graphStatus::FAILED;
  }
	  if (options_.strategy == StreamMergeStrategy::kLoadBalance) {
	    if (options_.light_stream_limit <= 0) {
	      MINIDAG_LOG_ERROR("LoadBalance light stream limit must be greater than 0.");
	      return graphStatus::FAILED;
	    }
	  } else if ((options_.strategy == StreamMergeStrategy::kMainStream) ||
	             (options_.strategy == StreamMergeStrategy::kWeightedCoreMainStream) ||
	             (options_.strategy == StreamMergeStrategy::kWeightLoadBalance)) {
	    if (options_.low_conflict_limit <= 0) {
	      MINIDAG_LOG_ERROR("MainStream low conflict limit must be greater than 0.");
	      return graphStatus::FAILED;
	    }
	    if (options_.main_stream < 0) {
	      MINIDAG_LOG_ERROR("MainStream main stream must be greater than or equal to 0.");
	      return graphStatus::FAILED;
	    }
	    if (options_.main_stream >= options_.physical_stream_limit) {
	      MINIDAG_LOG_ERROR("MainStream main stream must be less than physical stream limit.");
	      return graphStatus::FAILED;
	    }
	    if (UsesTaskResourceProfile(options_.strategy)) {
	      if (options_.aiv_core_limit <= 0 || options_.aic_core_limit <= 0) {
	        MINIDAG_LOG_ERROR("Runtime-profile stream merge core limits must be greater than 0.");
	        return graphStatus::FAILED;
	      }
	      if (options_.low_core_delta_limit <= 0) {
	        MINIDAG_LOG_ERROR("Runtime-profile stream merge low core delta limit must be greater than 0.");
	        return graphStatus::FAILED;
	      }
	    }
	  } else {
	    MINIDAG_LOG_ERROR("Unknown stream merge strategy.");
	    return graphStatus::FAILED;
	  }
  if (logical_stream_routes.empty()) {
    return graphStatus::SUCCESS;
  }

  StreamMergeSolver solver(dag, logical_stream_routes, options_);
  return solver.Solve(logical_to_physical_stream);
}
}  // namespace minidag
