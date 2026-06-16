/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <chrono>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include "ge/ge_api.h"
#include "graph.h"
#include "ops_proto_legacy.h"
#include "tensor.h"
#include "types.h"
#include "add_custom.h"

using ge::Operator;

namespace {
constexpr uint32_t kRefreshGraphId = 0U;
constexpr uint32_t kNoRefreshGraphId = 1U;
constexpr int64_t kDim0 = 4096;
constexpr int64_t kDim1 = 4096;
constexpr int64_t kNumElements = kDim0 * kDim1;
constexpr size_t kDataSizeBytes = static_cast<size_t>(kNumElements) * sizeof(float);
constexpr int kWarmupRounds = 1;
constexpr int kBenchRounds = 100;

std::unique_ptr<ge::Graph> BuildRefreshGraph() {
  ge::TensorDesc input_desc(ge::Shape({kDim0, kDim1}), ge::FORMAT_ND, ge::DT_FLOAT);
  auto data_x = ge::op::Data("data_x");
  data_x.update_input_desc_x(input_desc);
  data_x.update_output_desc_y(input_desc);
  auto data_y = ge::op::Data("data_y");
  data_y.update_input_desc_x(input_desc);
  data_y.update_output_desc_y(input_desc);

  auto add = ge::op::AddRefreshOp("add_refresh").set_input_x(data_x).set_input_y(data_y);

  std::vector<Operator> inputs = {data_x, data_y};
  std::vector<Operator> outputs = {add};
  auto graph = std::make_unique<ge::Graph>("refresh_graph");
  graph->SetInputs(inputs).SetOutputs(outputs);
  return graph;
}

std::unique_ptr<ge::Graph> BuildNoRefreshGraph() {
  ge::TensorDesc input_desc(ge::Shape({kDim0, kDim1}), ge::FORMAT_ND, ge::DT_FLOAT);
  auto data_x = ge::op::Data("data_x");
  data_x.update_input_desc_x(input_desc);
  data_x.update_output_desc_y(input_desc);
  auto data_y = ge::op::Data("data_y");
  data_y.update_input_desc_x(input_desc);
  data_y.update_output_desc_y(input_desc);

  auto add = ge::op::AddNoRefreshOp("add_no_refresh").set_input_x(data_x).set_input_y(data_y);

  std::vector<Operator> inputs = {data_x, data_y};
  std::vector<Operator> outputs = {add};
  auto graph = std::make_unique<ge::Graph>("no_refresh_graph");
  graph->SetInputs(inputs).SetOutputs(outputs);
  return graph;
}

std::vector<ge::Tensor> BuildInputTensors() {
  ge::TensorDesc desc(ge::Shape({kDim0, kDim1}), ge::FORMAT_ND, ge::DT_FLOAT);
  std::mt19937 rng(std::random_device{}());
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);

  std::vector<ge::Tensor> tensors;
  for (int i = 0; i < 2; ++i) {
    ge::Tensor t(desc);
    std::vector<float> data(kNumElements);
    for (auto &v : data) {
      v = dist(rng);
    }
    t.SetData(reinterpret_cast<const uint8_t *>(data.data()), kDataSizeBytes);
    tensors.emplace_back(std::move(t));
  }
  return tensors;
}

double BenchmarkGraph(ge::Session &session, uint32_t graph_id, int warmup, int rounds) {
  for (int i = 0; i < warmup; ++i) {
    auto inputs = BuildInputTensors();
    std::vector<ge::Tensor> outputs;
    const auto ret = session.RunGraph(graph_id, inputs, outputs);
    if (ret != ge::SUCCESS) {
      std::cerr << "RunGraph warmup failed, ret: " << ret << std::endl;
      return -1.0;
    }
  }

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < rounds; ++i) {
    auto inputs = BuildInputTensors();
    std::vector<ge::Tensor> outputs;
    const auto ret = session.RunGraph(graph_id, inputs, outputs);
    if (ret != ge::SUCCESS) {
      std::cerr << "RunGraph bench failed at round " << i << ", ret: " << ret << std::endl;
      return -1.0;
    }
  }
  const auto end = std::chrono::steady_clock::now();
  const double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
  return total_ms;
}
}  // namespace

int main(int argc, char *argv[]) {
  (void)argc;
  (void)argv;
  std::map<ge::AscendString, ge::AscendString> options = {
      {"ge.exec.deviceId", "0"},
      {"ge.graphRunMode", "1"},
  };

  const auto init_ret = ge::GEInitialize(options);
  if (init_ret != ge::SUCCESS) {
    std::cerr << "GEInitialize failed, ret: " << init_ret << std::endl;
    return 1;
  }

  int ret_code = 0;
  {
    ge::Session session(options);

    auto refresh_graph = BuildRefreshGraph();
    auto no_refresh_graph = BuildNoRefreshGraph();

    auto add_ret = session.AddGraph(kRefreshGraphId, *refresh_graph);
    if (add_ret != ge::SUCCESS) {
      std::cerr << "AddGraph refresh failed, ret: " << add_ret << std::endl;
      ret_code = 1;
    }
    if (ret_code == 0) {
      add_ret = session.AddGraph(kNoRefreshGraphId, *no_refresh_graph);
      if (add_ret != ge::SUCCESS) {
        std::cerr << "AddGraph no_refresh failed, ret: " << add_ret << std::endl;
        ret_code = 1;
      }
    }

    if (ret_code == 0) {
      std::cout << "[Perf] input shape: [" << kDim0 << ", " << kDim1 << "], float32, " << kDataSizeBytes / (1024 * 1024)
                << "MB" << std::endl;
      std::cout << "[Perf] rounds: " << kBenchRounds << std::endl;

      const double refresh_ms = BenchmarkGraph(session, kRefreshGraphId, kWarmupRounds, kBenchRounds);
      const double no_refresh_ms = BenchmarkGraph(session, kNoRefreshGraphId, kWarmupRounds, kBenchRounds);

      if (refresh_ms < 0.0 || no_refresh_ms < 0.0) {
        ret_code = 1;
      } else {
        const double refresh_avg = refresh_ms / kBenchRounds;
        const double no_refresh_avg = no_refresh_ms / kBenchRounds;
        const double speedup = no_refresh_ms / refresh_ms;

        std::cout << "[Perf] With    ArgsUpdater: " << refresh_ms << " ms (avg " << refresh_avg << " ms/round)"
                  << std::endl;
        std::cout << "[Perf] Without ArgsUpdater: " << no_refresh_ms << " ms (avg " << no_refresh_avg << " ms/round)"
                  << std::endl;
        std::cout << "[Perf] Speedup: " << speedup << " x" << std::endl;
      }
    }

    (void)session.RemoveGraph(kRefreshGraphId);
    (void)session.RemoveGraph(kNoRefreshGraphId);
  }

  const auto finalize_ret = ge::GEFinalize();
  if (finalize_ret != ge::SUCCESS) {
    std::cerr << "GEFinalize failed, ret: " << finalize_ret << std::endl;
    return 1;
  }
  return ret_code;
}
