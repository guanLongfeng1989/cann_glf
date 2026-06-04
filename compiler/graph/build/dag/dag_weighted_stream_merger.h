/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS DISTRIBUTED IN THE HOPE THAT IT WILL BE USEFUL, BUT WITHOUT ANY WARRANTY; WITHOUT EVEN THE
 * IMPLIED WARRANTY OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_DAG_DAG_WEIGHTED_STREAM_MERGER_H_
#define GE_GRAPH_BUILD_DAG_DAG_WEIGHTED_STREAM_MERGER_H_

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_log.h"
#include "graph/build/dag/dag_types.h"

namespace minidag {

struct WeightedStreamMergeOptions {
  std::string runtime_json_path;
  int32_t physical_stream_limit = 8;
  int32_t window_width = 6;
  int32_t candidate_limit = 8;
  int32_t light_stream_limit = 3;
  int32_t low_core_candidate_limit = 3;
  int32_t repair_moves = 0;
  int32_t resim_candidate_limit = 3;
  int32_t aiv_limit = 48;
  int32_t aic_limit = 24;
  bool use_weighted_core_main_stream = false;
  int32_t low_weighted_conflict_limit = 3;
  int32_t main_stream = 0;

  double ressimspan_weight = 8.0;
  double stage_var_weight = 3.0;
  double event_weight = 3.0;
  double core_overflow_weight = 5.0;
  double time_imbalance_weight = 2.0;
  double stream_count_weight = 2.0;
  double aiv_overflow_weight = 1.0;
  double aic_overflow_weight = 1.0;

  double event_local_weight = 3.0;
  double time_conflict_weight = 4.0;
  double core_cap_delta_weight = 5.0;
  double time_load_weight = 2.0;
  double new_flow_penalty_weight = 2.0;
  double weighted_conflict_weight = 5.0;
  double weighted_core_overflow_weight = 8.0;
  double main_stream_bonus_weight = 4.0;
};

class WeightedStreamMerger {
 public:
  explicit WeightedStreamMerger(const WeightedStreamMergeOptions &options = WeightedStreamMergeOptions())
      : options_(options) {}
  ~WeightedStreamMerger() = default;

  graphStatus Merge(const DAGGraph &dag, const std::vector<std::vector<int32_t>> &logical_stream_routes,
                    std::vector<int32_t> &logical_to_physical_stream) const {
    logical_to_physical_stream.clear();
    if (options_.runtime_json_path.empty()) {
      MINIDAG_LOG_ERROR("Weighted stream merge runtime_json_path is empty.");
      return graphStatus::FAILED;
    }
    if (options_.physical_stream_limit <= 0) {
      MINIDAG_LOG_ERROR("Weighted stream merge physical stream limit must be greater than 0.");
      return graphStatus::FAILED;
    }
    if (options_.window_width <= 0) {
      MINIDAG_LOG_ERROR("Weighted stream merge window width must be greater than 0.");
      return graphStatus::FAILED;
    }
    if (options_.candidate_limit <= 0) {
      MINIDAG_LOG_ERROR("Weighted stream merge candidate limit must be greater than 0.");
      return graphStatus::FAILED;
    }
    if (options_.light_stream_limit <= 0) {
      MINIDAG_LOG_ERROR("Weighted stream merge light_stream_limit must be greater than 0.");
      return graphStatus::FAILED;
    }
    if (options_.low_core_candidate_limit <= 0) {
      MINIDAG_LOG_ERROR("Weighted stream merge low_core_candidate_limit must be greater than 0.");
      return graphStatus::FAILED;
    }
    if (options_.use_weighted_core_main_stream && (options_.low_weighted_conflict_limit <= 0)) {
      MINIDAG_LOG_ERROR("Weighted core main stream low_weighted_conflict_limit must be greater than 0.");
      return graphStatus::FAILED;
    }
    if (options_.use_weighted_core_main_stream &&
        ((options_.main_stream < 0) || (options_.main_stream >= options_.physical_stream_limit))) {
      MINIDAG_LOG_ERROR("Weighted core main stream main stream must be in [0, physical_stream_limit).");
      return graphStatus::FAILED;
    }
    if (options_.repair_moves < 0) {
      MINIDAG_LOG_ERROR("Weighted stream merge repair_moves must be greater than or equal to 0.");
      return graphStatus::FAILED;
    }
    if (options_.resim_candidate_limit < 0) {
      MINIDAG_LOG_ERROR("Weighted stream merge resim_candidate_limit must be greater than or equal to 0.");
      return graphStatus::FAILED;
    }
    if ((options_.aiv_limit <= 0) || (options_.aic_limit <= 0)) {
      MINIDAG_LOG_ERROR("Weighted stream merge AIV/AIC limit must be greater than 0.");
      return graphStatus::FAILED;
    }
    if (logical_stream_routes.empty()) {
      return graphStatus::SUCCESS;
    }

    WeightedStreamMergeSolver solver(dag, logical_stream_routes, options_);
    return solver.Solve(logical_to_physical_stream);
  }

 private:
  static constexpr double kImproveEps = 1e-9;

  struct UnitProfile {
    int32_t unit_id = -1;
    std::vector<int32_t> node_indices;
    int32_t size = 0;
    int32_t earliest_level = 0;
    int32_t latest_level = 0;
    int32_t peak_level_load = 0;
    std::vector<int32_t> level_hist;
    int32_t interaction = 0;
  };

  struct WeightedRuntimeInfo {
    double duration = 0.0;
    int32_t current_stream_id = -1;
    int32_t block_num = 0;
    int32_t mix_block_num = 0;
    std::string task_type;
    int32_t aiv_cores = 0;
    int32_t aic_cores = 0;
    bool force_serial = false;
  };

  struct LiteScore {
    double total = 0.0;
    double core_cap_delta = 0.0;
    double time_conflict = 0.0;
    int32_t event_local = 0;
    double main_stream_bonus = 0.0;
    double time_load = 0.0;
    int32_t candidate_stream = 0;
  };

  struct ResourceScheduleResult {
    bool feasible = false;
    double makespan = 0.0;
  };

  struct StreamingState {
    std::vector<int32_t> assignment;
    std::vector<double> stream_total_durations;
    std::vector<std::vector<double>> stream_duration_hists;
    std::vector<std::vector<int32_t>> stream_peak_aiv_hists;
    std::vector<std::vector<int32_t>> stream_peak_aic_hists;
    std::vector<int32_t> global_aiv_levels;
    std::vector<int32_t> global_aic_levels;
    std::vector<std::vector<std::map<int32_t, int32_t>>> stream_aiv_level_counts;
    std::vector<std::vector<std::map<int32_t, int32_t>>> stream_aic_level_counts;
    std::map<int32_t, std::map<int32_t, int32_t>> origin_stream_to_flow_counts;
    int32_t active_stream_count = 0;
  };

  struct BestRepairMove {
    int32_t unit_id = -1;
    int32_t from_stream = -1;
    int32_t to_stream = -1;
    double improvement = 0.0;
  };

  class WeightedStreamMergeSolver {
   public:
    WeightedStreamMergeSolver(const DAGGraph &dag, const std::vector<std::vector<int32_t>> &logical_stream_routes,
                              const WeightedStreamMergeOptions &options)
        : dag_(dag), logical_stream_routes_(logical_stream_routes), options_(options) {}

    graphStatus Solve(std::vector<int32_t> &logical_to_physical_stream) {
      if (BuildNodeOrder() != graphStatus::SUCCESS) {
        return graphStatus::FAILED;
      }
      if (BuildEdges() != graphStatus::SUCCESS) {
        return graphStatus::FAILED;
      }
      if (BuildLevels() != graphStatus::SUCCESS) {
        return graphStatus::FAILED;
      }
      if (BuildUnits() != graphStatus::SUCCESS) {
        return graphStatus::FAILED;
      }
      if (unit_count_ == 0) {
        logical_to_physical_stream.clear();
        return graphStatus::SUCCESS;
      }
      if (LoadRuntimeProfiles() != graphStatus::SUCCESS) {
        return graphStatus::FAILED;
      }
      BuildUnitDependencyGraph();
      BuildUnitsByEarliestLevel();
      auto state = NewStreamingState();
      if (options_.use_weighted_core_main_stream) {
        BuildGlobalLevelLoads();
        BuildUnitWeightedSoloMass();
        return SolveWeightedCoreMainStream(logical_to_physical_stream, state);
      }
      return SolveWeightedLoadBalance(logical_to_physical_stream, state);
    }

   private:
    graphStatus SolveWeightedLoadBalance(std::vector<int32_t> &logical_to_physical_stream,
                                         StreamingState &state) const {
      for (int32_t level = 0; level <= max_level_; ++level) {
        const auto level_iter = units_by_earliest_level_.find(level);
        if (level_iter == units_by_earliest_level_.end()) {
          continue;
        }
        std::vector<int32_t> recent_units;
        for (const auto unit_id : level_iter->second) {
          const auto candidate_flows = CandidateFlows(unit_id, level, state, true);
          if (candidate_flows.empty()) {
            MINIDAG_LOG_ERROR("No candidate physical stream for weighted unit %d.", unit_id);
            return graphStatus::FAILED;
          }
          const auto best_stream = SelectBestStream(unit_id, level, candidate_flows, state);
          ApplyUnitToStream(unit_id, best_stream, state);
          recent_units.emplace_back(unit_id);
        }
        if ((options_.repair_moves > 0) && (!recent_units.empty())) {
          RepairRecentUnits(level, recent_units, state);
        }
      }

      logical_to_physical_stream = CompactAssignment(state.assignment);
      if (logical_to_physical_stream.empty()) {
        return graphStatus::FAILED;
      }
      return graphStatus::SUCCESS;
    }

    struct RunningNode {
      double finish_time = 0.0;
      int32_t topo_pos = 0;
      int32_t node_index = 0;
    };

    struct RunningNodeGreater {
      bool operator()(const RunningNode &lhs, const RunningNode &rhs) const {
        const auto finish_cmp = CompareDouble(lhs.finish_time, rhs.finish_time);
        if (finish_cmp != 0) {
          return finish_cmp > 0;
        }
        if (lhs.topo_pos != rhs.topo_pos) {
          return lhs.topo_pos > rhs.topo_pos;
        }
        return lhs.node_index > rhs.node_index;
      }
    };

    static int32_t CompareDouble(const double lhs, const double rhs) {
      const auto diff = lhs - rhs;
      if (std::fabs(diff) <= kImproveEps) {
        return 0;
      }
      return (diff < 0.0) ? -1 : 1;
    }

    static bool LiteScoreLess(const LiteScore &lhs, const LiteScore &rhs) {
      const auto total_cmp = CompareDouble(lhs.total, rhs.total);
      if (total_cmp != 0) {
        return lhs.total < rhs.total;
      }
      const auto core_cap_cmp = CompareDouble(lhs.core_cap_delta, rhs.core_cap_delta);
      if (core_cap_cmp != 0) {
        return lhs.core_cap_delta < rhs.core_cap_delta;
      }
      const auto conflict_cmp = CompareDouble(lhs.time_conflict, rhs.time_conflict);
      if (conflict_cmp != 0) {
        return lhs.time_conflict < rhs.time_conflict;
      }
      if (lhs.event_local != rhs.event_local) {
        return lhs.event_local < rhs.event_local;
      }
      const auto main_bonus_cmp = CompareDouble(lhs.main_stream_bonus, rhs.main_stream_bonus);
      if (main_bonus_cmp != 0) {
        return lhs.main_stream_bonus > rhs.main_stream_bonus;
      }
      const auto load_cmp = CompareDouble(lhs.time_load, rhs.time_load);
      if (load_cmp != 0) {
        return lhs.time_load < rhs.time_load;
      }
      return lhs.candidate_stream < rhs.candidate_stream;
    }

    static bool WeightedCoreScoreLess(const LiteScore &lhs, const LiteScore &rhs) {
      const auto total_cmp = CompareDouble(lhs.total, rhs.total);
      if (total_cmp != 0) {
        return lhs.total < rhs.total;
      }
      const auto core_cap_cmp = CompareDouble(lhs.core_cap_delta, rhs.core_cap_delta);
      if (core_cap_cmp != 0) {
        return lhs.core_cap_delta < rhs.core_cap_delta;
      }
      const auto conflict_cmp = CompareDouble(lhs.time_conflict, rhs.time_conflict);
      if (conflict_cmp != 0) {
        return lhs.time_conflict < rhs.time_conflict;
      }
      if (lhs.event_local != rhs.event_local) {
        return lhs.event_local < rhs.event_local;
      }
      const auto main_bonus_cmp = CompareDouble(lhs.main_stream_bonus, rhs.main_stream_bonus);
      if (main_bonus_cmp != 0) {
        return lhs.main_stream_bonus > rhs.main_stream_bonus;
      }
      return lhs.candidate_stream < rhs.candidate_stream;
    }

    static std::string UpperString(std::string value) {
      for (auto &ch : value) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      }
      return value;
    }

    static bool JsonGetString(const nlohmann::json &entry, const std::vector<std::string> &keys, std::string &value) {
      for (const auto &key : keys) {
        const auto iter = entry.find(key);
        if ((iter == entry.end()) || iter->is_null()) {
          continue;
        }
        if (iter->is_string()) {
          value = iter->get<std::string>();
          return true;
        }
      }
      return false;
    }

    static bool JsonGetDouble(const nlohmann::json &entry, const std::vector<std::string> &keys, double &value) {
      for (const auto &key : keys) {
        const auto iter = entry.find(key);
        if ((iter == entry.end()) || iter->is_null()) {
          continue;
        }
        if (iter->is_number()) {
          value = iter->get<double>();
          return true;
        }
        if (iter->is_string()) {
          try {
            value = std::stod(iter->get<std::string>());
            return true;
          } catch (...) {
            return false;
          }
        }
      }
      return false;
    }

    static bool JsonGetInt(const nlohmann::json &entry, const std::vector<std::string> &keys, int32_t &value) {
      double number = 0.0;
      if (!JsonGetDouble(entry, keys, number)) {
        return false;
      }
      const auto rounded = static_cast<int64_t>(std::llround(number));
      if (std::fabs(number - static_cast<double>(rounded)) > kImproveEps) {
        return false;
      }
      value = static_cast<int32_t>(rounded);
      return true;
    }

    graphStatus BuildNodeOrder() {
      topo_nodes_.clear();
      const auto all_nodes = dag_.GetAllNodes();
      topo_nodes_.reserve(all_nodes.size());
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
      node_name_to_index_.clear();
      for (size_t idx = 0UL; idx < topo_nodes_.size(); ++idx) {
        node_name_to_index_[topo_nodes_[idx]->GetName()] = static_cast<int32_t>(idx);
      }
      return graphStatus::SUCCESS;
    }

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
        const auto node_index = ready_nodes.top();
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
        MINIDAG_LOG_ERROR("Weighted merge only supports DAG graphs.");
        return graphStatus::FAILED;
      }

      topo_position_.assign(topo_nodes_.size(), -1);
      levels_.assign(topo_nodes_.size(), 0);
      max_level_ = 0;
      for (size_t pos = 0UL; pos < topo_order_.size(); ++pos) {
        const auto node_index = topo_order_[pos];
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

    graphStatus BuildUnits() {
      unit_count_ = static_cast<int32_t>(logical_stream_routes_.size());
      unit_profiles_.clear();
      unit_profiles_.reserve(logical_stream_routes_.size());
      node_to_unit_.assign(topo_nodes_.size(), -1);

      for (size_t route_id = 0UL; route_id < logical_stream_routes_.size(); ++route_id) {
        std::vector<int32_t> node_indices;
        node_indices.reserve(logical_stream_routes_[route_id].size());
        for (const auto node_index : logical_stream_routes_[route_id]) {
          if ((node_index < 0) || (node_index >= static_cast<int32_t>(topo_nodes_.size()))) {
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
          MINIDAG_LOG_ERROR("Weighted logical stream %zu should not be empty.", route_id);
          return graphStatus::FAILED;
        }
        std::sort(node_indices.begin(), node_indices.end(), [this](const int32_t lhs, const int32_t rhs) {
          return topo_position_[lhs] < topo_position_[rhs];
        });

        std::vector<int32_t> level_hist(static_cast<size_t>(max_level_ + 1), 0);
        int32_t earliest_level = max_level_;
        int32_t latest_level = 0;
        for (const auto node_index : node_indices) {
          const auto level = levels_[node_index];
          ++level_hist[level];
          earliest_level = std::min(earliest_level, level);
          latest_level = std::max(latest_level, level);
        }
        int32_t peak_level_load = 0;
        for (const auto load : level_hist) {
          peak_level_load = std::max(peak_level_load, load);
        }
        unit_profiles_.push_back({static_cast<int32_t>(route_id), std::move(node_indices),
                                  static_cast<int32_t>(logical_stream_routes_[route_id].size()), earliest_level,
                                  latest_level, peak_level_load, std::move(level_hist), 0});
      }

      for (size_t node_index = 0UL; node_index < node_to_unit_.size(); ++node_index) {
        if (node_to_unit_[node_index] < 0) {
          MINIDAG_LOG_ERROR("Node %s is not assigned to any logical stream.",
                            topo_nodes_[node_index]->GetName().c_str());
          return graphStatus::FAILED;
        }
      }
      return graphStatus::SUCCESS;
    }

    graphStatus LoadRuntimeProfiles() {
      std::ifstream input(options_.runtime_json_path);
      if (!input.is_open()) {
        MINIDAG_LOG_ERROR("Failed to open weighted runtime json: %s", options_.runtime_json_path.c_str());
        return graphStatus::FAILED;
      }
      nlohmann::json data;
      try {
        input >> data;
      } catch (const std::exception &e) {
        MINIDAG_LOG_ERROR("Failed to parse weighted runtime json %s, reason: %s",
                          options_.runtime_json_path.c_str(), e.what());
        return graphStatus::FAILED;
      }

      std::vector<nlohmann::json> entries;
      if (!ExtractNamedEntries(data, entries)) {
        MINIDAG_LOG_ERROR("Weighted runtime json top-level must be an array or object.");
        return graphStatus::FAILED;
      }

      std::unordered_map<std::string, WeightedRuntimeInfo> runtime_map;
      runtime_map.reserve(entries.size());
      for (const auto &entry : entries) {
        WeightedRuntimeInfo info;
        std::string name;
        if (!JsonGetString(entry, {"name", "op_name", "Op Name", "Name"}, name) || name.empty()) {
          MINIDAG_LOG_ERROR("A weighted runtime json entry misses valid name.");
          return graphStatus::FAILED;
        }
        if (!JsonGetDouble(entry, {"dur", "duration", "Duration", "estimated_duration", "estimated_time", "time"},
                           info.duration) ||
            (info.duration <= 0.0)) {
          MINIDAG_LOG_ERROR("Weighted runtime entry %s misses valid dur/duration.", name.c_str());
          return graphStatus::FAILED;
        }
        if (!JsonGetInt(entry, {"current_stream_id", "Current Stream ID", "stream_id", "stream"},
                        info.current_stream_id)) {
          info.current_stream_id = -1;
        }
        if (!JsonGetInt(entry, {"block_num", "Block Num", "blocks", "block"}, info.block_num) ||
            (info.block_num < 0)) {
          MINIDAG_LOG_ERROR("Weighted runtime entry %s misses valid Block Num.", name.c_str());
          return graphStatus::FAILED;
        }
        if (!JsonGetInt(entry, {"mix_block_num", "Mix Block Num", "mix_blocks", "mix_block"}, info.mix_block_num)) {
          info.mix_block_num = 0;
        }
        if (info.mix_block_num < 0) {
          MINIDAG_LOG_ERROR("Weighted runtime entry %s has negative Mix Block Num.", name.c_str());
          return graphStatus::FAILED;
        }
        if (!JsonGetString(entry, {"task_type", "Task Type"}, info.task_type)) {
          MINIDAG_LOG_ERROR("Weighted runtime entry %s misses Task Type.", name.c_str());
          return graphStatus::FAILED;
        }
        info.task_type = UpperString(info.task_type);
        if (!FillResourceFromTaskType(info, name)) {
          return graphStatus::FAILED;
        }
        NormalizeOversizeRuntimeInfo(info, name);
        runtime_map[name] = info;
      }

      node_durations_.assign(topo_nodes_.size(), 0.0);
      node_origin_stream_hints_.assign(topo_nodes_.size(), 0);
      node_aiv_cores_.assign(topo_nodes_.size(), 0);
      node_aic_cores_.assign(topo_nodes_.size(), 0);
      node_force_serial_.assign(topo_nodes_.size(), false);
      node_bottom_ranks_.assign(topo_nodes_.size(), 0.0);

      for (size_t node_index = 0UL; node_index < topo_nodes_.size(); ++node_index) {
        const auto &node = topo_nodes_[node_index];
        const auto iter = runtime_map.find(node->GetName());
        if (iter == runtime_map.end()) {
          const auto fallback_info = DefaultMissingRuntimeInfo();
          node_durations_[node_index] = 0.0;
          node_origin_stream_hints_[node_index] =
              (fallback_info.current_stream_id >= 0) ? fallback_info.current_stream_id : node_to_unit_[node_index];
          node_aiv_cores_[node_index] = fallback_info.aiv_cores;
          node_aic_cores_[node_index] = fallback_info.aic_cores;
          node_force_serial_[node_index] = fallback_info.force_serial;
          MINIDAG_LOG_WARN(
              "Weighted runtime json misses node: %s, fallback task_type=%s, duration=0, AIV=0, AIC=0.",
              node->GetName().c_str(), fallback_info.task_type.c_str());
          continue;
        }
        node_durations_[node_index] = iter->second.duration;
        node_origin_stream_hints_[node_index] =
            (iter->second.current_stream_id >= 0) ? iter->second.current_stream_id : node_to_unit_[node_index];
        node_aiv_cores_[node_index] = iter->second.aiv_cores;
        node_aic_cores_[node_index] = iter->second.aic_cores;
        node_force_serial_[node_index] = iter->second.force_serial;
      }

      ComputeBottomRanks();
      BuildResourceUnitProfiles();
      return graphStatus::SUCCESS;
    }

    bool ExtractNamedEntries(const nlohmann::json &data, std::vector<nlohmann::json> &entries) const {
      entries.clear();
      if (data.is_array()) {
        for (const auto &entry : data) {
          entries.emplace_back(entry);
        }
        return true;
      }
      if (!data.is_object()) {
        return false;
      }

      for (const auto &key : {"tasks", "nodes", "runtime", "profiles", "data"}) {
        const auto iter = data.find(key);
        if ((iter != data.end()) && iter->is_array()) {
          for (const auto &entry : *iter) {
            entries.emplace_back(entry);
          }
          return true;
        }
      }

      for (auto iter = data.begin(); iter != data.end(); ++iter) {
        if (!iter.value().is_object()) {
          return false;
        }
        auto entry = iter.value();
        if (entry.find("name") == entry.end()) {
          entry["name"] = iter.key();
        }
        entries.emplace_back(std::move(entry));
      }
      return true;
    }

    WeightedRuntimeInfo DefaultMissingRuntimeInfo() const {
      WeightedRuntimeInfo info;
      info.duration = 0.0;
      info.current_stream_id = -1;
      info.block_num = 0;
      info.mix_block_num = 0;
      info.task_type = "MISSING_JSON_TASK";
      info.aiv_cores = 0;
      info.aic_cores = 0;
      info.force_serial = false;
      return info;
    }

    bool FillResourceFromTaskType(WeightedRuntimeInfo &info, const std::string &name) const {
      info.aiv_cores = 0;
      info.aic_cores = 0;
      info.force_serial = false;
      if (info.task_type == "AI_CORE") {
        info.aic_cores = info.block_num;
        return true;
      }
      if (info.task_type == "AI_VECTOR_CORE") {
        info.aiv_cores = info.block_num;
        return true;
      }
      if (info.task_type == "MIX_AIC") {
        info.aic_cores = info.block_num;
        info.aiv_cores = info.mix_block_num;
        return true;
      }
      if (info.task_type == "MIX_AIV") {
        info.aiv_cores = info.block_num;
        info.aic_cores = info.mix_block_num;
        return true;
      }
      info.block_num = 0;
      info.mix_block_num = 0;
      info.aiv_cores = 0;
      info.aic_cores = 0;
      MINIDAG_LOG_WARN("Weighted runtime entry %s has unsupported Task Type: %s, fallback to zero resource usage.",
                       name.c_str(), info.task_type.c_str());
      return true;
    }

    void NormalizeOversizeRuntimeInfo(WeightedRuntimeInfo &info, const std::string &name) const {
      const bool aiv_oversize = info.aiv_cores >= options_.aiv_limit;
      const bool aic_oversize = info.aic_cores >= options_.aic_limit;
      if (!aiv_oversize && !aic_oversize) {
        return;
      }
      info.force_serial = true;
      if (aiv_oversize) {
        info.aiv_cores = std::min(info.aiv_cores, options_.aiv_limit);
      }
      if (aic_oversize) {
        info.aic_cores = std::min(info.aic_cores, options_.aic_limit);
      }
      MINIDAG_LOG_WARN(
          "Weighted runtime entry %s reaches/exceeds resource limit, force serial execution. normalized AIV=%d, AIC=%d, limit=%d/%d.",
          name.c_str(), info.aiv_cores, info.aic_cores, options_.aiv_limit, options_.aic_limit);
    }

    void ComputeBottomRanks() {
      for (auto iter = topo_order_.rbegin(); iter != topo_order_.rend(); ++iter) {
        const auto node_index = *iter;
        double succ_rank = 0.0;
        for (const auto succ_index : succs_[node_index]) {
          succ_rank = std::max(succ_rank, node_bottom_ranks_[succ_index]);
        }
        node_bottom_ranks_[node_index] = node_durations_[node_index] + succ_rank;
      }
    }

    void BuildResourceUnitProfiles() {
      const auto level_count = static_cast<size_t>(max_level_ + 1);
      unit_total_duration_.assign(static_cast<size_t>(unit_count_), 0.0);
      unit_total_aiv_time_.assign(static_cast<size_t>(unit_count_), 0.0);
      unit_total_aic_time_.assign(static_cast<size_t>(unit_count_), 0.0);
      unit_duration_hist_.assign(static_cast<size_t>(unit_count_), std::vector<double>(level_count, 0.0));
      unit_peak_aiv_hist_.assign(static_cast<size_t>(unit_count_), std::vector<int32_t>(level_count, 0));
      unit_peak_aic_hist_.assign(static_cast<size_t>(unit_count_), std::vector<int32_t>(level_count, 0));
      unit_peak_aiv_.assign(static_cast<size_t>(unit_count_), 0);
      unit_peak_aic_.assign(static_cast<size_t>(unit_count_), 0);
      unit_rank_.assign(static_cast<size_t>(unit_count_), 0.0);
      unit_origin_stream_hint_.assign(static_cast<size_t>(unit_count_), -1);
      unit_active_levels_.assign(static_cast<size_t>(unit_count_), {});

      for (const auto &unit : unit_profiles_) {
        std::map<int32_t, int32_t> origin_counter;
        const auto unit_id = unit.unit_id;
        for (const auto node_index : unit.node_indices) {
          const auto level = levels_[node_index];
          const auto duration = node_durations_[node_index];
          const auto aiv = node_aiv_cores_[node_index];
          const auto aic = node_aic_cores_[node_index];
          ++origin_counter[node_origin_stream_hints_[node_index]];
          unit_total_duration_[unit_id] += duration;
          unit_total_aiv_time_[unit_id] += duration * static_cast<double>(aiv);
          unit_total_aic_time_[unit_id] += duration * static_cast<double>(aic);
          unit_duration_hist_[unit_id][level] += duration;
          unit_peak_aiv_hist_[unit_id][level] = std::max(unit_peak_aiv_hist_[unit_id][level], aiv);
          unit_peak_aic_hist_[unit_id][level] = std::max(unit_peak_aic_hist_[unit_id][level], aic);
          unit_rank_[unit_id] = std::max(unit_rank_[unit_id], node_bottom_ranks_[node_index]);
        }
        unit_peak_aiv_[unit_id] =
            *std::max_element(unit_peak_aiv_hist_[unit_id].begin(), unit_peak_aiv_hist_[unit_id].end());
        unit_peak_aic_[unit_id] =
            *std::max_element(unit_peak_aic_hist_[unit_id].begin(), unit_peak_aic_hist_[unit_id].end());

        if (!origin_counter.empty()) {
          int32_t best_count = -1;
          int32_t best_stream = -1;
          for (const auto &origin_and_count : origin_counter) {
            if ((origin_and_count.second > best_count) ||
                ((origin_and_count.second == best_count) && (origin_and_count.first < best_stream))) {
              best_count = origin_and_count.second;
              best_stream = origin_and_count.first;
            }
          }
          unit_origin_stream_hint_[unit_id] = best_stream;
        }

        for (int32_t level = 0; level <= max_level_; ++level) {
          if ((unit_duration_hist_[unit_id][level] > kImproveEps) || (unit_peak_aiv_hist_[unit_id][level] > 0) ||
              (unit_peak_aic_hist_[unit_id][level] > 0)) {
            unit_active_levels_[unit_id].emplace_back(level);
          }
        }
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
      for (auto &level_units : units_by_earliest_level_) {
        auto &unit_ids = level_units.second;
        std::sort(unit_ids.begin(), unit_ids.end(), [this](const int32_t lhs, const int32_t rhs) {
          if (CompareDouble(unit_total_duration_[lhs], unit_total_duration_[rhs]) != 0) {
            return unit_total_duration_[lhs] > unit_total_duration_[rhs];
          }
          const auto lhs_resource_time = unit_total_aiv_time_[lhs] + unit_total_aic_time_[lhs];
          const auto rhs_resource_time = unit_total_aiv_time_[rhs] + unit_total_aic_time_[rhs];
          if (CompareDouble(lhs_resource_time, rhs_resource_time) != 0) {
            return lhs_resource_time > rhs_resource_time;
          }
          const auto lhs_peak = std::max(unit_peak_aiv_[lhs], unit_peak_aic_[lhs]);
          const auto rhs_peak = std::max(unit_peak_aiv_[rhs], unit_peak_aic_[rhs]);
          if (lhs_peak != rhs_peak) {
            return lhs_peak > rhs_peak;
          }
          if (unit_profiles_[lhs].interaction != unit_profiles_[rhs].interaction) {
            return unit_profiles_[lhs].interaction > unit_profiles_[rhs].interaction;
          }
          if (unit_profiles_[lhs].earliest_level != unit_profiles_[rhs].earliest_level) {
            return unit_profiles_[lhs].earliest_level < unit_profiles_[rhs].earliest_level;
          }
          return lhs < rhs;
        });
      }
    }

    void BuildGlobalLevelLoads() {
      global_level_loads_.assign(static_cast<size_t>(max_level_ + 1), 0);
      for (const auto level : levels_) {
        ++global_level_loads_[level];
      }
    }

    void BuildUnitWeightedSoloMass() {
      unit_weighted_solo_mass_.assign(static_cast<size_t>(unit_count_), 0.0);
      for (const auto &unit : unit_profiles_) {
        double solo_mass = 0.0;
        for (int32_t level = 0; level <= max_level_; ++level) {
          if (global_level_loads_[level] == 1) {
            solo_mass += unit_duration_hist_[unit.unit_id][level];
          }
        }
        unit_weighted_solo_mass_[unit.unit_id] = solo_mass;
      }
    }

    bool MustAssignToMainStream(const int32_t unit_id) const {
      const auto entry_level = unit_profiles_[unit_id].earliest_level;
      const bool entry_is_solo = global_level_loads_[entry_level] == 1;
      const bool all_weighted_work_is_solo = (unit_total_duration_[unit_id] > kImproveEps) &&
          (CompareDouble(unit_weighted_solo_mass_[unit_id], unit_total_duration_[unit_id]) == 0);
      return entry_is_solo || all_weighted_work_is_solo;
    }

    bool MainStreamCanBeCandidate(const StreamingState &state, const bool include_new_flow) const {
      if (options_.main_stream < state.active_stream_count) {
        return true;
      }
      return include_new_flow && (options_.main_stream == state.active_stream_count) &&
          (state.active_stream_count < options_.physical_stream_limit);
    }

    bool MainStreamIsCoreSafe(const int32_t unit_id, const int32_t level, const StreamingState &state) const {
      if (!MainStreamCanBeCandidate(state, true)) {
        return false;
      }
      return CompareDouble(CoreCapDelta(unit_id, options_.main_stream, level, state), 0.0) <= 0;
    }

    StreamingState NewStreamingState() const {
      const auto level_count = static_cast<size_t>(max_level_ + 1);
      StreamingState state;
      state.assignment.assign(static_cast<size_t>(unit_count_), -1);
      state.stream_total_durations.assign(static_cast<size_t>(options_.physical_stream_limit), 0.0);
      state.stream_duration_hists.assign(static_cast<size_t>(options_.physical_stream_limit),
                                         std::vector<double>(level_count, 0.0));
      state.stream_peak_aiv_hists.assign(static_cast<size_t>(options_.physical_stream_limit),
                                         std::vector<int32_t>(level_count, 0));
      state.stream_peak_aic_hists.assign(static_cast<size_t>(options_.physical_stream_limit),
                                         std::vector<int32_t>(level_count, 0));
      state.global_aiv_levels.assign(level_count, 0);
      state.global_aic_levels.assign(level_count, 0);
      state.stream_aiv_level_counts.assign(static_cast<size_t>(options_.physical_stream_limit),
                                           std::vector<std::map<int32_t, int32_t>>(level_count));
      state.stream_aic_level_counts.assign(static_cast<size_t>(options_.physical_stream_limit),
                                           std::vector<std::map<int32_t, int32_t>>(level_count));
      state.active_stream_count = 0;
      return state;
    }

    int32_t WindowEnd(const int32_t start_level) const {
      return std::min(max_level_, start_level + options_.window_width - 1);
    }

    double WindowMass(const std::vector<double> &hist, const int32_t start_level) const {
      double mass = 0.0;
      const auto end_level = WindowEnd(start_level);
      for (int32_t level = start_level; level <= end_level; ++level) {
        mass += hist[level];
      }
      return mass;
    }

    double StreamWindowDurationLoad(const StreamingState &state, const int32_t physical_stream,
                                    const int32_t start_level) const {
      return WindowMass(state.stream_duration_hists[physical_stream], start_level);
    }

    std::vector<int32_t> WindowActiveLevels(const int32_t unit_id, const int32_t start_level) const {
      const auto end_level = WindowEnd(start_level);
      std::vector<int32_t> levels;
      for (const auto level : unit_active_levels_[unit_id]) {
        if ((level >= start_level) && (level <= end_level)) {
          levels.emplace_back(level);
        }
      }
      return levels.empty() ? unit_active_levels_[unit_id] : levels;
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

    std::vector<int32_t> OriginHintFlows(const int32_t unit_id, const StreamingState &state) const {
      std::vector<int32_t> flows;
      const auto hint_stream_id = unit_origin_stream_hint_[unit_id];
      if (hint_stream_id < 0) {
        return flows;
      }
      const auto hint_iter = state.origin_stream_to_flow_counts.find(hint_stream_id);
      if (hint_iter == state.origin_stream_to_flow_counts.end()) {
        return flows;
      }
      std::vector<std::pair<int32_t, int32_t>> flow_counts(hint_iter->second.begin(), hint_iter->second.end());
      std::sort(flow_counts.begin(), flow_counts.end(), [&state](const std::pair<int32_t, int32_t> &lhs,
                                                                 const std::pair<int32_t, int32_t> &rhs) {
        if (lhs.second != rhs.second) {
          return lhs.second > rhs.second;
        }
        if (CompareDouble(state.stream_total_durations[lhs.first], state.stream_total_durations[rhs.first]) != 0) {
          return state.stream_total_durations[lhs.first] < state.stream_total_durations[rhs.first];
        }
        return lhs.first < rhs.first;
      });
      for (const auto &flow_and_count : flow_counts) {
        flows.emplace_back(flow_and_count.first);
      }
      return flows;
    }

    double CoreCapDelta(const int32_t unit_id, const int32_t candidate_stream, const int32_t level,
                        const StreamingState &state) const {
      double aiv_delta = 0.0;
      double aic_delta = 0.0;
      for (const auto current_level : WindowActiveLevels(unit_id, level)) {
        const auto unit_duration = unit_duration_hist_[unit_id][current_level];
        const auto current_aiv = state.global_aiv_levels[current_level];
        const auto current_aic = state.global_aic_levels[current_level];
        const auto old_stream_aiv = state.stream_peak_aiv_hists[candidate_stream][current_level];
        const auto old_stream_aic = state.stream_peak_aic_hists[candidate_stream][current_level];
        const auto new_stream_aiv = std::max(old_stream_aiv, unit_peak_aiv_hist_[unit_id][current_level]);
        const auto new_stream_aic = std::max(old_stream_aic, unit_peak_aic_hist_[unit_id][current_level]);
        const auto next_aiv = current_aiv - old_stream_aiv + new_stream_aiv;
        const auto next_aic = current_aic - old_stream_aic + new_stream_aic;
        aiv_delta += (std::max(0, next_aiv - options_.aiv_limit) - std::max(0, current_aiv - options_.aiv_limit)) *
                     unit_duration;
        aic_delta += (std::max(0, next_aic - options_.aic_limit) - std::max(0, current_aic - options_.aic_limit)) *
                     unit_duration;
      }
      return options_.aiv_overflow_weight * aiv_delta + options_.aic_overflow_weight * aic_delta;
    }

    double WeightedConflictValue(const int32_t unit_id, const int32_t candidate_stream, const int32_t level,
                                 const StreamingState &state) const {
      double conflict = 0.0;
      for (const auto current_level : WindowActiveLevels(unit_id, level)) {
        conflict += unit_duration_hist_[unit_id][current_level] *
                    state.stream_duration_hists[candidate_stream][current_level];
      }
      return conflict;
    }

    void AddMainStreamCandidate(std::vector<int32_t> &candidates, const StreamingState &state,
                                const bool include_new_flow) const {
      if (MainStreamCanBeCandidate(state, include_new_flow)) {
        candidates.emplace_back(options_.main_stream);
      }
    }

    void AddWeightedCoreAdjacentCandidates(std::vector<int32_t> &candidates, const int32_t unit_id,
                                           const int32_t level, const StreamingState &state) const {
      const auto adjacent_flow_weights = AdjacentAssignedFlows(unit_id, state.assignment);
      std::vector<std::pair<int32_t, int32_t>> weighted_flows(adjacent_flow_weights.begin(), adjacent_flow_weights.end());
      std::sort(weighted_flows.begin(), weighted_flows.end(),
                [this, &state, unit_id, level](const std::pair<int32_t, int32_t> &lhs,
                                               const std::pair<int32_t, int32_t> &rhs) {
                  if (lhs.second != rhs.second) {
                    return lhs.second > rhs.second;
                  }
                  const auto lhs_delta = CoreCapDelta(unit_id, lhs.first, level, state);
                  const auto rhs_delta = CoreCapDelta(unit_id, rhs.first, level, state);
                  if (CompareDouble(lhs_delta, rhs_delta) != 0) {
                    return lhs_delta < rhs_delta;
                  }
                  const auto lhs_conflict = WeightedConflictValue(unit_id, lhs.first, level, state);
                  const auto rhs_conflict = WeightedConflictValue(unit_id, rhs.first, level, state);
                  if (CompareDouble(lhs_conflict, rhs_conflict) != 0) {
                    return lhs_conflict < rhs_conflict;
                  }
                  return lhs.first < rhs.first;
                });
      for (const auto &flow_and_weight : weighted_flows) {
        candidates.emplace_back(flow_and_weight.first);
      }
    }

    void AddCoreSafeCandidates(std::vector<int32_t> &candidates, const int32_t unit_id, const int32_t level,
                               const StreamingState &state) const {
      std::vector<int32_t> flows;
      for (int32_t stream = 0; stream < state.active_stream_count; ++stream) {
        flows.emplace_back(stream);
      }
      std::sort(flows.begin(), flows.end(), [this, &state, unit_id, level](const int32_t lhs, const int32_t rhs) {
        const auto lhs_delta = CoreCapDelta(unit_id, lhs, level, state);
        const auto rhs_delta = CoreCapDelta(unit_id, rhs, level, state);
        if (CompareDouble(lhs_delta, rhs_delta) != 0) {
          return lhs_delta < rhs_delta;
        }
        const auto lhs_conflict = WeightedConflictValue(unit_id, lhs, level, state);
        const auto rhs_conflict = WeightedConflictValue(unit_id, rhs, level, state);
        if (CompareDouble(lhs_conflict, rhs_conflict) != 0) {
          return lhs_conflict < rhs_conflict;
        }
        return lhs < rhs;
      });
      for (int32_t idx = 0; (idx < options_.low_core_candidate_limit) && (idx < static_cast<int32_t>(flows.size()));
           ++idx) {
        candidates.emplace_back(flows[idx]);
      }
    }

    void AddLowWeightedConflictCandidates(std::vector<int32_t> &candidates, const int32_t unit_id,
                                          const int32_t level, const StreamingState &state) const {
      std::vector<int32_t> flows;
      for (int32_t stream = 0; stream < state.active_stream_count; ++stream) {
        flows.emplace_back(stream);
      }
      std::sort(flows.begin(), flows.end(), [this, &state, unit_id, level](const int32_t lhs, const int32_t rhs) {
        const auto lhs_conflict = WeightedConflictValue(unit_id, lhs, level, state);
        const auto rhs_conflict = WeightedConflictValue(unit_id, rhs, level, state);
        if (CompareDouble(lhs_conflict, rhs_conflict) != 0) {
          return lhs_conflict < rhs_conflict;
        }
        const auto lhs_delta = CoreCapDelta(unit_id, lhs, level, state);
        const auto rhs_delta = CoreCapDelta(unit_id, rhs, level, state);
        if (CompareDouble(lhs_delta, rhs_delta) != 0) {
          return lhs_delta < rhs_delta;
        }
        return lhs < rhs;
      });
      for (int32_t idx = 0;
           (idx < options_.low_weighted_conflict_limit) && (idx < static_cast<int32_t>(flows.size())); ++idx) {
        candidates.emplace_back(flows[idx]);
      }
    }

    std::vector<int32_t> DeduplicateWeightedCoreCandidates(std::vector<int32_t> &candidates,
                                                           const StreamingState &state,
                                                           const bool include_new_flow) const {
      if (include_new_flow && (state.active_stream_count < options_.physical_stream_limit)) {
        candidates.emplace_back(state.active_stream_count);
      }

      std::vector<int32_t> unique_candidates;
      std::set<int32_t> seen;
      for (const auto candidate : candidates) {
        const bool is_existing_stream = (candidate >= 0) && (candidate < state.active_stream_count);
        const bool is_new_stream = include_new_flow && (candidate == state.active_stream_count) &&
            (state.active_stream_count < options_.physical_stream_limit);
        if (!is_existing_stream && !is_new_stream) {
          continue;
        }
        if (seen.insert(candidate).second) {
          unique_candidates.emplace_back(candidate);
        }
        if (static_cast<int32_t>(unique_candidates.size()) >= options_.candidate_limit) {
          break;
        }
      }

      if (!unique_candidates.empty()) {
        return unique_candidates;
      }
      if (include_new_flow && (state.active_stream_count < options_.physical_stream_limit)) {
        return {state.active_stream_count};
      }
      std::vector<int32_t> fallback_candidates;
      for (int32_t stream = 0; (stream < state.active_stream_count) && (stream < options_.candidate_limit); ++stream) {
        fallback_candidates.emplace_back(stream);
      }
      return fallback_candidates;
    }

    std::vector<int32_t> WeightedCoreCandidateFlows(const int32_t unit_id, const int32_t level,
                                                    const StreamingState &state,
                                                    const bool include_new_flow) const {
      std::vector<int32_t> candidates;
      AddMainStreamCandidate(candidates, state, include_new_flow);
      AddWeightedCoreAdjacentCandidates(candidates, unit_id, level, state);
      AddCoreSafeCandidates(candidates, unit_id, level, state);
      AddLowWeightedConflictCandidates(candidates, unit_id, level, state);
      return DeduplicateWeightedCoreCandidates(candidates, state, include_new_flow);
    }

    LiteScore EvaluateWeightedCoreScore(const int32_t unit_id, const int32_t candidate_stream, const int32_t level,
                                        const StreamingState &state) const {
      LiteScore score;
      const auto opens_new_stream = (candidate_stream == state.active_stream_count);
      score.event_local = CalcEventLocal(unit_id, candidate_stream, state.assignment);
      score.time_conflict = WeightedConflictValue(unit_id, candidate_stream, level, state);
      score.core_cap_delta = CoreCapDelta(unit_id, candidate_stream, level, state);
      score.main_stream_bonus =
          (candidate_stream == options_.main_stream) ? unit_weighted_solo_mass_[unit_id] : 0.0;
      score.candidate_stream = candidate_stream;
      score.total = options_.event_local_weight * static_cast<double>(score.event_local) +
                    options_.weighted_conflict_weight * score.time_conflict +
                    options_.weighted_core_overflow_weight * score.core_cap_delta +
                    options_.new_flow_penalty_weight * static_cast<double>(opens_new_stream ? 1 : 0) -
                    options_.main_stream_bonus_weight * score.main_stream_bonus;
      return score;
    }

    int32_t SelectBestWeightedCoreStream(const int32_t unit_id, const int32_t level,
                                         const std::vector<int32_t> &candidate_flows,
                                         const StreamingState &state) const {
      std::vector<LiteScore> scored_candidates;
      scored_candidates.reserve(candidate_flows.size());
      bool has_core_safe_candidate = false;
      for (const auto candidate_stream : candidate_flows) {
        auto score = EvaluateWeightedCoreScore(unit_id, candidate_stream, level, state);
        if (CompareDouble(score.core_cap_delta, 0.0) <= 0) {
          has_core_safe_candidate = true;
        }
        scored_candidates.emplace_back(score);
      }
      if (has_core_safe_candidate) {
        scored_candidates.erase(std::remove_if(scored_candidates.begin(), scored_candidates.end(),
                                               [this](const LiteScore &score) {
                                                 return CompareDouble(score.core_cap_delta, 0.0) > 0;
                                               }),
                                scored_candidates.end());
      }
      if (scored_candidates.empty()) {
        return candidate_flows.front();
      }
      std::sort(scored_candidates.begin(), scored_candidates.end(), WeightedCoreScoreLess);
      return scored_candidates.front().candidate_stream;
    }

    std::vector<int32_t> CandidateFlows(const int32_t unit_id, const int32_t level, const StreamingState &state,
                                        const bool include_new_flow) const {
      std::vector<int32_t> candidates;
      const auto adjacent_flow_weights = AdjacentAssignedFlows(unit_id, state.assignment);
      std::vector<std::pair<int32_t, int32_t>> weighted_flows(adjacent_flow_weights.begin(), adjacent_flow_weights.end());
      std::sort(weighted_flows.begin(), weighted_flows.end(),
                [&state](const std::pair<int32_t, int32_t> &lhs, const std::pair<int32_t, int32_t> &rhs) {
                  if (lhs.second != rhs.second) {
                    return lhs.second > rhs.second;
                  }
                  if (CompareDouble(state.stream_total_durations[lhs.first], state.stream_total_durations[rhs.first]) !=
                      0) {
                    return state.stream_total_durations[lhs.first] < state.stream_total_durations[rhs.first];
                  }
                  return lhs.first < rhs.first;
                });
      for (const auto &flow_and_weight : weighted_flows) {
        candidates.emplace_back(flow_and_weight.first);
      }

      const auto hint_flows = OriginHintFlows(unit_id, state);
      candidates.insert(candidates.end(), hint_flows.begin(), hint_flows.end());

      std::vector<int32_t> light_flows;
      for (int32_t stream = 0; stream < state.active_stream_count; ++stream) {
        light_flows.emplace_back(stream);
      }
      std::sort(light_flows.begin(), light_flows.end(), [this, &state, level](const int32_t lhs, const int32_t rhs) {
        const auto lhs_load = StreamWindowDurationLoad(state, lhs, level);
        const auto rhs_load = StreamWindowDurationLoad(state, rhs, level);
        if (CompareDouble(lhs_load, rhs_load) != 0) {
          return lhs_load < rhs_load;
        }
        if (CompareDouble(state.stream_total_durations[lhs], state.stream_total_durations[rhs]) != 0) {
          return state.stream_total_durations[lhs] < state.stream_total_durations[rhs];
        }
        return lhs < rhs;
      });
      for (int32_t idx = 0; (idx < options_.light_stream_limit) && (idx < static_cast<int32_t>(light_flows.size()));
           ++idx) {
        candidates.emplace_back(light_flows[idx]);
      }

      std::vector<int32_t> low_core_delta_flows;
      for (int32_t stream = 0; stream < state.active_stream_count; ++stream) {
        low_core_delta_flows.emplace_back(stream);
      }
      std::sort(low_core_delta_flows.begin(), low_core_delta_flows.end(),
                [this, &state, unit_id, level](const int32_t lhs, const int32_t rhs) {
                  const auto lhs_delta = CoreCapDelta(unit_id, lhs, level, state);
                  const auto rhs_delta = CoreCapDelta(unit_id, rhs, level, state);
                  if (CompareDouble(lhs_delta, rhs_delta) != 0) {
                    return lhs_delta < rhs_delta;
                  }
                  const auto lhs_load = StreamWindowDurationLoad(state, lhs, level);
                  const auto rhs_load = StreamWindowDurationLoad(state, rhs, level);
                  if (CompareDouble(lhs_load, rhs_load) != 0) {
                    return lhs_load < rhs_load;
                  }
                  if (CompareDouble(state.stream_total_durations[lhs], state.stream_total_durations[rhs]) != 0) {
                    return state.stream_total_durations[lhs] < state.stream_total_durations[rhs];
                  }
                  return lhs < rhs;
                });
      for (int32_t idx = 0;
           (idx < options_.low_core_candidate_limit) && (idx < static_cast<int32_t>(low_core_delta_flows.size()));
           ++idx) {
        candidates.emplace_back(low_core_delta_flows[idx]);
      }

      if (include_new_flow && (state.active_stream_count < options_.physical_stream_limit)) {
        candidates.emplace_back(state.active_stream_count);
      }

      std::vector<int32_t> unique_candidates;
      std::set<int32_t> seen;
      for (const auto candidate : candidates) {
        if (seen.insert(candidate).second) {
          unique_candidates.emplace_back(candidate);
        }
        if (static_cast<int32_t>(unique_candidates.size()) >= options_.candidate_limit) {
          break;
        }
      }

      if (!unique_candidates.empty()) {
        return unique_candidates;
      }
      if (include_new_flow && (state.active_stream_count < options_.physical_stream_limit)) {
        return {state.active_stream_count};
      }
      std::vector<int32_t> fallback_candidates;
      for (int32_t stream = 0; (stream < state.active_stream_count) && (stream < options_.candidate_limit); ++stream) {
        fallback_candidates.emplace_back(stream);
      }
      return fallback_candidates;
    }

    LiteScore EvaluateLiteScore(const int32_t unit_id, const int32_t candidate_stream, const int32_t level,
                                const StreamingState &state) const {
      LiteScore score;
      const auto opens_new_stream = (candidate_stream == state.active_stream_count);
      for (const auto &pred_edge : unit_pred_edges_[unit_id]) {
        const auto neighbor_stream = state.assignment[pred_edge.first];
        if ((neighbor_stream >= 0) && (neighbor_stream != candidate_stream)) {
          score.event_local += pred_edge.second;
        }
      }
      for (const auto &succ_edge : unit_succ_edges_[unit_id]) {
        const auto neighbor_stream = state.assignment[succ_edge.first];
        if ((neighbor_stream >= 0) && (neighbor_stream != candidate_stream)) {
          score.event_local += succ_edge.second;
        }
      }
      for (const auto current_level : WindowActiveLevels(unit_id, level)) {
        score.time_conflict +=
            unit_duration_hist_[unit_id][current_level] * state.stream_duration_hists[candidate_stream][current_level];
      }
      score.core_cap_delta = CoreCapDelta(unit_id, candidate_stream, level, state);
      score.time_load = state.stream_total_durations[candidate_stream] + unit_total_duration_[unit_id];
      score.candidate_stream = candidate_stream;
      score.total = options_.event_local_weight * static_cast<double>(score.event_local) +
                    options_.time_conflict_weight * score.time_conflict +
                    options_.core_cap_delta_weight * score.core_cap_delta +
                    options_.time_load_weight * score.time_load +
                    options_.new_flow_penalty_weight * static_cast<double>(opens_new_stream ? 1 : 0);
      return score;
    }

    void AdjustStreamPeakValue(std::vector<std::map<int32_t, int32_t>> &level_counts, std::vector<int32_t> &peak_hist,
                               std::vector<int32_t> &global_levels, const int32_t level, const int32_t value,
                               const int32_t delta) const {
      if (value <= 0) {
        return;
      }
      auto &counts = level_counts[level];
      const auto old_peak = peak_hist[level];
      counts[value] += delta;
      if (counts[value] <= 0) {
        counts.erase(value);
      }
      const auto new_peak = counts.empty() ? 0 : counts.rbegin()->first;
      if (new_peak != old_peak) {
        peak_hist[level] = new_peak;
        global_levels[level] += new_peak - old_peak;
      }
    }

    bool ApplyUnitToStream(const int32_t unit_id, const int32_t candidate_stream, StreamingState &state) const {
      const auto opens_new_stream = (candidate_stream == state.active_stream_count);
      if (opens_new_stream) {
        ++state.active_stream_count;
      }
      state.assignment[unit_id] = candidate_stream;
      state.stream_total_durations[candidate_stream] += unit_total_duration_[unit_id];
      for (const auto level : unit_active_levels_[unit_id]) {
        state.stream_duration_hists[candidate_stream][level] += unit_duration_hist_[unit_id][level];
        AdjustStreamPeakValue(state.stream_aiv_level_counts[candidate_stream], state.stream_peak_aiv_hists[candidate_stream],
                              state.global_aiv_levels, level, unit_peak_aiv_hist_[unit_id][level], 1);
        AdjustStreamPeakValue(state.stream_aic_level_counts[candidate_stream], state.stream_peak_aic_hists[candidate_stream],
                              state.global_aic_levels, level, unit_peak_aic_hist_[unit_id][level], 1);
      }
      const auto hint_stream_id = unit_origin_stream_hint_[unit_id];
      if (hint_stream_id >= 0) {
        ++state.origin_stream_to_flow_counts[hint_stream_id][candidate_stream];
      }
      return opens_new_stream;
    }

    int32_t RemoveUnitFromStream(const int32_t unit_id, StreamingState &state) const {
      const auto physical_stream = state.assignment[unit_id];
      if (physical_stream < 0) {
        MINIDAG_LOG_ERROR("Try to remove unassigned weighted unit %d.", unit_id);
        return -1;
      }
      state.assignment[unit_id] = -1;
      state.stream_total_durations[physical_stream] -= unit_total_duration_[unit_id];
      for (const auto level : unit_active_levels_[unit_id]) {
        state.stream_duration_hists[physical_stream][level] -= unit_duration_hist_[unit_id][level];
        AdjustStreamPeakValue(state.stream_aiv_level_counts[physical_stream], state.stream_peak_aiv_hists[physical_stream],
                              state.global_aiv_levels, level, unit_peak_aiv_hist_[unit_id][level], -1);
        AdjustStreamPeakValue(state.stream_aic_level_counts[physical_stream], state.stream_peak_aic_hists[physical_stream],
                              state.global_aic_levels, level, unit_peak_aic_hist_[unit_id][level], -1);
      }
      const auto hint_stream_id = unit_origin_stream_hint_[unit_id];
      if (hint_stream_id >= 0) {
        auto hint_iter = state.origin_stream_to_flow_counts.find(hint_stream_id);
        if (hint_iter != state.origin_stream_to_flow_counts.end()) {
          auto &flow_counter = hint_iter->second;
          auto flow_iter = flow_counter.find(physical_stream);
          if (flow_iter != flow_counter.end()) {
            --flow_iter->second;
            if (flow_iter->second <= 0) {
              flow_counter.erase(flow_iter);
            }
          }
          if (flow_counter.empty()) {
            state.origin_stream_to_flow_counts.erase(hint_iter);
          }
        }
      }
      return physical_stream;
    }

    ResourceScheduleResult SimulateAssignment(const std::vector<int32_t> &assignment,
                                              const bool include_unassigned) const {
      std::vector<int32_t> node_streams(topo_nodes_.size(), -1);
      std::vector<char> active_mask(topo_nodes_.size(), 0);
      int32_t active_nodes = 0;
      for (size_t node_index = 0UL; node_index < topo_nodes_.size(); ++node_index) {
        const auto unit_id = node_to_unit_[node_index];
        const auto physical_stream = assignment[unit_id];
        if (physical_stream < 0) {
          if (include_unassigned) {
            MINIDAG_LOG_ERROR("There is still an unassigned weighted unit in final simulation.");
            return {false, 0.0};
          }
          continue;
        }
        node_streams[node_index] = physical_stream;
        active_mask[node_index] = 1;
        ++active_nodes;
      }
      if (active_nodes == 0) {
        return {true, 0.0};
      }

      std::map<int32_t, std::deque<int32_t>> stream_to_queue;
      for (const auto node_index : topo_order_) {
        if (active_mask[node_index] == 0) {
          continue;
        }
        stream_to_queue[node_streams[node_index]].emplace_back(node_index);
      }

      std::vector<std::vector<int32_t>> filtered_preds(topo_nodes_.size());
      for (size_t node_index = 0UL; node_index < topo_nodes_.size(); ++node_index) {
        if (active_mask[node_index] == 0) {
          continue;
        }
        for (const auto pred_index : preds_[node_index]) {
          if (active_mask[pred_index] != 0) {
            filtered_preds[node_index].emplace_back(pred_index);
          }
        }
      }

      std::vector<char> finished(topo_nodes_.size(), 0);
      std::vector<char> running_in_stream(static_cast<size_t>(options_.physical_stream_limit), 0);
      std::priority_queue<RunningNode, std::vector<RunningNode>, RunningNodeGreater> running_heap;
      double current_time = 0.0;
      int32_t used_aiv = 0;
      int32_t used_aic = 0;
      int32_t running_serial_tasks = 0;
      int32_t executed_count = 0;

      while (executed_count < active_nodes) {
        std::vector<int32_t> ready_heads;
        for (const auto &stream_and_queue : stream_to_queue) {
          const auto stream = stream_and_queue.first;
          const auto &queue = stream_and_queue.second;
          if (queue.empty() || (running_in_stream[stream] != 0)) {
            continue;
          }
          const auto node_index = queue.front();
          bool preds_finished = true;
          for (const auto pred_index : filtered_preds[node_index]) {
            if (finished[pred_index] == 0) {
              preds_finished = false;
              break;
            }
          }
          if (preds_finished) {
            ready_heads.emplace_back(node_index);
          }
        }

        if (!ready_heads.empty()) {
          std::sort(ready_heads.begin(), ready_heads.end(), [this](const int32_t lhs, const int32_t rhs) {
            if (CompareDouble(node_bottom_ranks_[lhs], node_bottom_ranks_[rhs]) != 0) {
              return node_bottom_ranks_[lhs] > node_bottom_ranks_[rhs];
            }
            if (CompareDouble(node_durations_[lhs], node_durations_[rhs]) != 0) {
              return node_durations_[lhs] > node_durations_[rhs];
            }
            const auto lhs_resource = node_aiv_cores_[lhs] + node_aic_cores_[lhs];
            const auto rhs_resource = node_aiv_cores_[rhs] + node_aic_cores_[rhs];
            if (lhs_resource != rhs_resource) {
              return lhs_resource > rhs_resource;
            }
            if (topo_position_[lhs] != topo_position_[rhs]) {
              return topo_position_[lhs] < topo_position_[rhs];
            }
            return lhs < rhs;
          });

          auto available_aiv = options_.aiv_limit - used_aiv;
          auto available_aic = options_.aic_limit - used_aic;
          bool started_task = false;
          for (const auto node_index : ready_heads) {
            if (running_serial_tasks > 0) {
              break;
            }
            const bool force_serial = node_force_serial_[node_index];
            if (force_serial && (!running_heap.empty() || started_task)) {
              continue;
            }
            if ((!force_serial) && started_task) {
              continue;
            }
            const auto required_aiv = node_aiv_cores_[node_index];
            const auto required_aic = node_aic_cores_[node_index];
            if ((required_aiv > available_aiv) || (required_aic > available_aic)) {
              continue;
            }
            const auto stream = node_streams[node_index];
            auto &queue = stream_to_queue[stream];
            if (queue.empty() || (queue.front() != node_index)) {
              MINIDAG_LOG_ERROR("Weighted stream simulation queue state is inconsistent.");
              return {false, current_time};
            }
            queue.pop_front();
            running_in_stream[stream] = 1;
            running_heap.push({current_time + node_durations_[node_index], topo_position_[node_index], node_index});
            used_aiv += required_aiv;
            used_aic += required_aic;
            available_aiv -= required_aiv;
            available_aic -= required_aic;
            started_task = true;
            if (force_serial) {
              ++running_serial_tasks;
              break;
            }
          }
        }

        if (running_heap.empty()) {
          return {false, current_time};
        }

        const auto next_finish = running_heap.top().finish_time;
        current_time = next_finish;
        while (!running_heap.empty() && (CompareDouble(running_heap.top().finish_time, next_finish) == 0)) {
          const auto finished_node = running_heap.top();
          running_heap.pop();
          finished[finished_node.node_index] = 1;
          running_in_stream[node_streams[finished_node.node_index]] = 0;
          used_aiv -= node_aiv_cores_[finished_node.node_index];
          used_aic -= node_aic_cores_[finished_node.node_index];
          if (node_force_serial_[finished_node.node_index]) {
            --running_serial_tasks;
          }
          ++executed_count;
        }
      }

      return {true, current_time};
    }

    int32_t SelectBestStream(const int32_t unit_id, const int32_t level, const std::vector<int32_t> &candidate_flows,
                             StreamingState &state) const {
      std::vector<LiteScore> scored_candidates;
      scored_candidates.reserve(candidate_flows.size());
      for (const auto candidate_stream : candidate_flows) {
        scored_candidates.emplace_back(EvaluateLiteScore(unit_id, candidate_stream, level, state));
      }
      std::sort(scored_candidates.begin(), scored_candidates.end(), LiteScoreLess);
      if (options_.resim_candidate_limit <= 0) {
        return scored_candidates.front().candidate_stream;
      }

      bool has_best_resim = false;
      double best_resim_span = 0.0;
      LiteScore best_resim_score;
      const auto resim_limit =
          std::min(static_cast<int32_t>(scored_candidates.size()), options_.resim_candidate_limit);
      for (int32_t idx = 0; idx < resim_limit; ++idx) {
        const auto &candidate = scored_candidates[idx];
        const auto previous_active_stream_count = state.active_stream_count;
        (void)ApplyUnitToStream(unit_id, candidate.candidate_stream, state);
        const auto schedule = SimulateAssignment(state.assignment, false);
        (void)RemoveUnitFromStream(unit_id, state);
        state.active_stream_count = previous_active_stream_count;
        if (!schedule.feasible) {
          continue;
        }
        if ((!has_best_resim) || (CompareDouble(schedule.makespan, best_resim_span) < 0) ||
            ((CompareDouble(schedule.makespan, best_resim_span) == 0) && LiteScoreLess(candidate, best_resim_score))) {
          has_best_resim = true;
          best_resim_span = schedule.makespan;
          best_resim_score = candidate;
        }
      }
      return has_best_resim ? best_resim_score.candidate_stream : scored_candidates.front().candidate_stream;
    }

    graphStatus SolveWeightedCoreMainStream(std::vector<int32_t> &logical_to_physical_stream,
                                            StreamingState &state) const {
      for (int32_t level = 0; level <= max_level_; ++level) {
        const auto level_iter = units_by_earliest_level_.find(level);
        if (level_iter == units_by_earliest_level_.end()) {
          continue;
        }

        std::vector<int32_t> recent_units;
        for (const auto unit_id : level_iter->second) {
          int32_t best_stream = -1;
          if (MustAssignToMainStream(unit_id) && MainStreamIsCoreSafe(unit_id, level, state)) {
            best_stream = options_.main_stream;
          } else {
            const auto candidate_flows = WeightedCoreCandidateFlows(unit_id, level, state, true);
            if (candidate_flows.empty()) {
              MINIDAG_LOG_ERROR("No candidate physical stream for weighted core unit %d.", unit_id);
              return graphStatus::FAILED;
            }
            best_stream = SelectBestWeightedCoreStream(unit_id, level, candidate_flows, state);
          }
          ApplyUnitToStream(unit_id, best_stream, state);
          recent_units.emplace_back(unit_id);
        }

        if ((options_.repair_moves > 0) && (!recent_units.empty())) {
          RepairWeightedCoreRecentUnits(level, recent_units, state);
        }
      }

      logical_to_physical_stream = CompactAssignment(state.assignment);
      if (logical_to_physical_stream.empty()) {
        return graphStatus::FAILED;
      }
      return graphStatus::SUCCESS;
    }

    void RepairWeightedCoreRecentUnits(const int32_t level, const std::vector<int32_t> &recent_unit_ids,
                                       StreamingState &state) const {
      int32_t move_count = 0;
      while (move_count < options_.repair_moves) {
        BestRepairMove best_move;
        for (const auto unit_id : recent_unit_ids) {
          const auto previous_active_stream_count = state.active_stream_count;
          const auto current_stream = RemoveUnitFromStream(unit_id, state);
          if (current_stream < 0) {
            return;
          }

          if (MustAssignToMainStream(unit_id) && MainStreamIsCoreSafe(unit_id, level, state)) {
            const auto current_score = EvaluateWeightedCoreScore(unit_id, current_stream, level, state);
            const auto best_score = EvaluateWeightedCoreScore(unit_id, options_.main_stream, level, state);
            (void)ApplyUnitToStream(unit_id, current_stream, state);
            state.active_stream_count = previous_active_stream_count;
            const auto improvement = current_score.total - best_score.total;
            if ((current_stream != options_.main_stream) && (improvement > kImproveEps) &&
                (improvement > best_move.improvement)) {
              best_move = {unit_id, current_stream, options_.main_stream, improvement};
            }
            continue;
          }

          const auto current_score = EvaluateWeightedCoreScore(unit_id, current_stream, level, state);
          auto candidate_flows = WeightedCoreCandidateFlows(unit_id, level, state, false);
          if (std::find(candidate_flows.begin(), candidate_flows.end(), current_stream) == candidate_flows.end()) {
            candidate_flows.emplace_back(current_stream);
          }
          const auto best_candidate = SelectBestWeightedCoreStream(unit_id, level, candidate_flows, state);
          const auto best_score = EvaluateWeightedCoreScore(unit_id, best_candidate, level, state);
          (void)ApplyUnitToStream(unit_id, current_stream, state);
          state.active_stream_count = previous_active_stream_count;
          const auto improvement = current_score.total - best_score.total;
          if ((best_candidate != current_stream) && (improvement > kImproveEps) &&
              (improvement > best_move.improvement)) {
            best_move = {unit_id, current_stream, best_candidate, improvement};
          }
        }
        if (best_move.unit_id < 0) {
          return;
        }
        (void)RemoveUnitFromStream(best_move.unit_id, state);
        (void)ApplyUnitToStream(best_move.unit_id, best_move.to_stream, state);
        ++move_count;
      }
    }

    void RepairRecentUnits(const int32_t level, const std::vector<int32_t> &recent_unit_ids, StreamingState &state) const {
      int32_t move_count = 0;
      while (move_count < options_.repair_moves) {
        BestRepairMove best_move;
        for (const auto unit_id : recent_unit_ids) {
          const auto previous_active_stream_count = state.active_stream_count;
          const auto current_stream = RemoveUnitFromStream(unit_id, state);
          if (current_stream < 0) {
            return;
          }
          const auto current_score = EvaluateLiteScore(unit_id, current_stream, level, state);
          auto candidate_flows = CandidateFlows(unit_id, level, state, false);
          if (std::find(candidate_flows.begin(), candidate_flows.end(), current_stream) == candidate_flows.end()) {
            candidate_flows.emplace_back(current_stream);
          }
          const auto best_candidate = SelectBestStream(unit_id, level, candidate_flows, state);
          const auto best_score = EvaluateLiteScore(unit_id, best_candidate, level, state);
          (void)ApplyUnitToStream(unit_id, current_stream, state);
          state.active_stream_count = previous_active_stream_count;
          const auto improvement = current_score.total - best_score.total;
          if ((best_candidate != current_stream) && (improvement > kImproveEps) &&
              (improvement > best_move.improvement)) {
            best_move = {unit_id, current_stream, best_candidate, improvement};
          }
        }
        if (best_move.unit_id < 0) {
          return;
        }
        (void)RemoveUnitFromStream(best_move.unit_id, state);
        (void)ApplyUnitToStream(best_move.unit_id, best_move.to_stream, state);
        ++move_count;
      }
    }

    std::vector<int32_t> CompactAssignment(const std::vector<int32_t> &assignment) const {
      std::set<int32_t> used_streams;
      for (const auto stream : assignment) {
        if (stream < 0) {
          MINIDAG_LOG_ERROR("There is still an unassigned weighted unit when compacting assignment.");
          return {};
        }
        used_streams.insert(stream);
      }
      if (used_streams.empty()) {
        MINIDAG_LOG_ERROR("Weighted merge should produce at least one physical stream.");
        return {};
      }

      std::map<int32_t, int32_t> remap;
      int32_t next_stream = 0;
      for (const auto stream : used_streams) {
        remap.emplace(stream, next_stream++);
      }
      std::vector<int32_t> compact_assignment;
      compact_assignment.reserve(assignment.size());
      for (const auto stream : assignment) {
        compact_assignment.emplace_back(remap.at(stream));
      }
      return compact_assignment;
    }

    const DAGGraph &dag_;
    const std::vector<std::vector<int32_t>> &logical_stream_routes_;
    const WeightedStreamMergeOptions &options_;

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
    std::vector<std::map<int32_t, int32_t>> unit_pred_edges_;
    std::vector<std::map<int32_t, int32_t>> unit_succ_edges_;
    std::map<int32_t, std::vector<int32_t>> units_by_earliest_level_;

    std::vector<double> node_durations_;
    std::vector<int32_t> node_origin_stream_hints_;
    std::vector<int32_t> node_aiv_cores_;
    std::vector<int32_t> node_aic_cores_;
    std::vector<bool> node_force_serial_;
    std::vector<double> node_bottom_ranks_;

    std::vector<double> unit_total_duration_;
    std::vector<double> unit_total_aiv_time_;
    std::vector<double> unit_total_aic_time_;
    std::vector<std::vector<double>> unit_duration_hist_;
    std::vector<std::vector<int32_t>> unit_peak_aiv_hist_;
    std::vector<std::vector<int32_t>> unit_peak_aic_hist_;
    std::vector<int32_t> unit_peak_aiv_;
    std::vector<int32_t> unit_peak_aic_;
    std::vector<double> unit_rank_;
    std::vector<int32_t> unit_origin_stream_hint_;
    std::vector<std::vector<int32_t>> unit_active_levels_;
    std::vector<int32_t> global_level_loads_;
    std::vector<double> unit_weighted_solo_mass_;
  };

  WeightedStreamMergeOptions options_;
};

}  // namespace minidag

#endif  // GE_GRAPH_BUILD_DAG_DAG_WEIGHTED_STREAM_MERGER_H_
