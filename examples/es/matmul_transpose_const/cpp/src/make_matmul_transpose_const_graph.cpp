/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "es_showcase.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "es_AddN.h"
#include "es_Div.h"
#include "es_MatMulV2.h"
#include "ge/es_graph_builder.h"
#include "ge/ge_api.h"
#include "graph/tensor.h"

using namespace ge;
using namespace ge::es;

namespace {
constexpr int64_t kM = 100;
constexpr int64_t kK = 1033;
constexpr int64_t kN = 6;
constexpr int64_t kDefaultBenchmarkMatmulCount = 100;
constexpr uint32_t kBeforeGraphId = 0U;
constexpr uint32_t kAfterGraphId = 1U;

int64_t GetBenchmarkMatmulCount() {
  const char *env = std::getenv("MATMUL_BENCH_COUNT");
  if (env == nullptr) {
    return kDefaultBenchmarkMatmulCount;
  }
  char *end = nullptr;
  const long parsed = std::strtol(env, &end, 10);
  if ((end == env) || (*end != '\0') || (parsed <= 0)) {
    std::cerr << "Invalid MATMUL_BENCH_COUNT: " << env << ", use default "
              << kDefaultBenchmarkMatmulCount << std::endl;
    return kDefaultBenchmarkMatmulCount;
  }
  return static_cast<int64_t>(parsed);
}

std::vector<float> MakeInputData() {
  std::vector<float> data(static_cast<size_t>(kM * kK));
  for (size_t i = 0U; i < data.size(); ++i) {
    data[i] = static_cast<float>((static_cast<int64_t>(i % 97U) - 48) * 0.005);
  }
  return data;
}

std::vector<float> MakeRightWeightData() {
  std::vector<float> data(static_cast<size_t>(kK * kN));
  for (int64_t row = 0; row < kK; ++row) {
    for (int64_t col = 0; col < kN; ++col) {
      const auto value = ((row * 31 + col * 17) % 101) - 50;
      data[static_cast<size_t>(row * kN + col)] = static_cast<float>(value) * 0.001f;
    }
  }
  return data;
}

std::vector<float> TransposeRightWeightData(const std::vector<float> &weight) {
  std::vector<float> transposed(static_cast<size_t>(kN * kK));
  for (int64_t row = 0; row < kK; ++row) {
    for (int64_t col = 0; col < kN; ++col) {
      transposed[static_cast<size_t>(col * kK + row)] = weight[static_cast<size_t>(row * kN + col)];
    }
  }
  return transposed;
}

ge::Tensor MakeInputTensor() {
  const auto input_data = MakeInputData();
  ge::TensorDesc input_desc(ge::Shape({kM, kK}), ge::FORMAT_ND, ge::DT_FLOAT);
  input_desc.SetOriginShape(ge::Shape({kM, kK}));
  ge::Tensor input_tensor(input_desc);
  const auto *data = static_cast<const uint8_t *>(static_cast<const void *>(input_data.data()));
  if (input_tensor.SetData(data, input_data.size() * sizeof(float)) != ge::GRAPH_SUCCESS) {
    std::cerr << "Set input tensor data failed" << std::endl;
  }
  return input_tensor;
}

EsTensorHolder BuildOneMatmulV2(EsGraphBuilder &builder, const EsTensorHolder &input, bool after_pass) {
  const auto weight_data = MakeRightWeightData();
  if (after_pass) {
    auto weight = builder.CreateConst(TransposeRightWeightData(weight_data), {kN, kK});
    return MatMulV2(input, weight, nullptr, nullptr, false, true);
  }

  auto weight = builder.CreateConst(weight_data, {kK, kN});
  return MatMulV2(input, weight, nullptr, nullptr, false, false);
}

std::unique_ptr<ge::Graph> BuildMatmulTransposeConstGraph(bool after_pass, int64_t matmul_count) {
  auto builder = std::make_unique<EsGraphBuilder>(
      after_pass ? "MatmulTransposeConstAfterPass" : "MatmulTransposeConstBeforePass");
  auto input = builder->CreateInput(0, "input", ge::DT_FLOAT, ge::FORMAT_ND, {kM, kK});
  if (matmul_count <= 1) {
    auto result = BuildOneMatmulV2(*builder, input, after_pass);
    (void)builder->SetOutput(result, 0);
    return builder->BuildAndReset();
  }

  std::vector<EsTensorHolder> matmul_results;
  matmul_results.reserve(static_cast<size_t>(matmul_count));
  for (int64_t i = 0; i < matmul_count; ++i) {
    matmul_results.emplace_back(BuildOneMatmulV2(*builder, input, after_pass));
  }
  auto result = Div(AddN(matmul_results, matmul_count), builder->CreateScalar(static_cast<float>(matmul_count)));
  (void)builder->SetOutput(result, 0);
  return builder->BuildAndReset();
}

struct BenchmarkResult {
  bool success = false;
  double total_ms = 0.0;
  double avg_ms = 0.0;
  std::vector<ge::Tensor> outputs;
};

bool RunGraph(ge::Session &session, uint32_t graph_id, const std::vector<ge::Tensor> &inputs,
              std::vector<ge::Tensor> &outputs) {
  outputs.clear();
  const auto ret = session.RunGraph(graph_id, inputs, outputs);
  if (ret != ge::SUCCESS) {
    std::cerr << "RunGraph failed, graph id: " << graph_id << ", ret: " << ret << std::endl;
    return false;
  }
  if (outputs.empty()) {
    std::cerr << "RunGraph success but outputs is empty, graph id: " << graph_id << std::endl;
    return false;
  }
  return true;
}

bool WarmupGraph(ge::Session &session, uint32_t graph_id, const std::vector<ge::Tensor> &inputs,
                 size_t warmup_count) {
  std::vector<ge::Tensor> outputs;
  for (size_t i = 0U; i < warmup_count; ++i) {
    if (!RunGraph(session, graph_id, inputs, outputs)) {
      return false;
    }
  }
  return true;
}

bool TimedRunGraph(ge::Session &session, uint32_t graph_id, const std::vector<ge::Tensor> &inputs,
                   std::vector<ge::Tensor> &outputs, double &elapsed_ms) {
  const auto start = std::chrono::steady_clock::now();
  const bool ret = RunGraph(session, graph_id, inputs, outputs);
  const auto end = std::chrono::steady_clock::now();
  elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
  return ret;
}

bool MeasureGraphsAlternately(ge::Session &session, const std::vector<ge::Tensor> &inputs, size_t repeat_count,
                              BenchmarkResult &before_result, BenchmarkResult &after_result) {
  for (size_t i = 0U; i < repeat_count; ++i) {
    double before_ms = 0.0;
    double after_ms = 0.0;
    if ((i % 2U) == 0U) {
      if (!TimedRunGraph(session, kBeforeGraphId, inputs, before_result.outputs, before_ms) ||
          !TimedRunGraph(session, kAfterGraphId, inputs, after_result.outputs, after_ms)) {
        return false;
      }
    } else {
      if (!TimedRunGraph(session, kAfterGraphId, inputs, after_result.outputs, after_ms) ||
          !TimedRunGraph(session, kBeforeGraphId, inputs, before_result.outputs, before_ms)) {
        return false;
      }
    }
    before_result.total_ms += before_ms;
    after_result.total_ms += after_ms;
  }
  before_result.success = true;
  after_result.success = true;
  before_result.avg_ms = before_result.total_ms / static_cast<double>(repeat_count);
  after_result.avg_ms = after_result.total_ms / static_cast<double>(repeat_count);
  return true;
}

struct DiffStats {
  double max_abs_diff = 0.0;
  double max_rel_diff = 0.0;
};

DiffStats CalcDiffStats(const std::vector<ge::Tensor> &before_outputs, const std::vector<ge::Tensor> &after_outputs) {
  DiffStats stats;
  const size_t output_count = std::min(before_outputs.size(), after_outputs.size());
  for (size_t output_index = 0U; output_index < output_count; ++output_index) {
    const auto &before = before_outputs[output_index];
    const auto &after = after_outputs[output_index];
    const size_t before_count = before.GetSize() / sizeof(float);
    const size_t after_count = after.GetSize() / sizeof(float);
    const size_t count = std::min(before_count, after_count);
    const auto *before_data = reinterpret_cast<const float *>(before.GetData());
    const auto *after_data = reinterpret_cast<const float *>(after.GetData());
    for (size_t i = 0U; i < count; ++i) {
      const double lhs = static_cast<double>(before_data[i]);
      const double rhs = static_cast<double>(after_data[i]);
      const double abs_diff = std::abs(lhs - rhs);
      const double rel_base = std::max(std::abs(lhs), 1.0e-12);
      stats.max_abs_diff = std::max(stats.max_abs_diff, abs_diff);
      stats.max_rel_diff = std::max(stats.max_rel_diff, abs_diff / rel_base);
    }
  }
  return stats;
}
}  // namespace

namespace es_showcase {
std::unique_ptr<ge::Graph> MakeMatmulTransposeConstGraphBeforePass() {
  return BuildMatmulTransposeConstGraph(false, 1);
}

std::unique_ptr<ge::Graph> MakeMatmulTransposeConstGraphAfterPass() {
  return BuildMatmulTransposeConstGraph(true, 1);
}

void DumpMatmulTransposeConstGraphs() {
  auto before_graph = MakeMatmulTransposeConstGraphBeforePass();
  before_graph->DumpToFile(ge::Graph::DumpFormat::kOnnx, ge::AscendString("matmul_transpose_const_before_pass"));
  before_graph->DumpToFile(ge::Graph::DumpFormat::kTxt, ge::AscendString("matmul_transpose_const_before_pass"));

  auto after_graph = MakeMatmulTransposeConstGraphAfterPass();
  after_graph->DumpToFile(ge::Graph::DumpFormat::kOnnx, ge::AscendString("matmul_transpose_const_after_pass"));
  after_graph->DumpToFile(ge::Graph::DumpFormat::kTxt, ge::AscendString("matmul_transpose_const_after_pass"));

  std::ofstream compare_file("matmul_transpose_const_graph_compare.txt");
  compare_file << "before pass:\n"
               << "  input: Data, shape [100, 1033], dtype float32\n"
               << "  right: Const, shape [1033, 6], dtype float32\n"
               << "  matmul: MatMulV2, transpose_x1=false, transpose_x2=false\n"
               << "  output: [100, 6]\n\n"
               << "after pass:\n"
               << "  input: Data, shape [100, 1033], dtype float32\n"
               << "  right: Const, shape [6, 1033], dtype float32, data is transposed on host\n"
               << "  matmul: MatMulV2, transpose_x1=false, transpose_x2=true\n"
               << "  output: [100, 6]\n";
}

int BenchmarkMatmulTransposeConst(size_t repeat_count, size_t warmup_count) {
  repeat_count = std::max<size_t>(repeat_count, 1U);
  const int64_t benchmark_matmul_count = GetBenchmarkMatmulCount();

  std::map<ge::AscendString, ge::AscendString> session_options;
  ge::Session session(session_options);

  auto before_graph = BuildMatmulTransposeConstGraph(false, benchmark_matmul_count);
  auto after_graph = BuildMatmulTransposeConstGraph(true, benchmark_matmul_count);
  auto ret = session.AddGraph(kBeforeGraphId, *before_graph);
  if (ret != ge::SUCCESS) {
    std::cerr << "Add before-pass graph failed, ret: " << ret << std::endl;
    return -1;
  }
  ret = session.AddGraph(kAfterGraphId, *after_graph);
  if (ret != ge::SUCCESS) {
    std::cerr << "Add after-pass graph failed, ret: " << ret << std::endl;
    (void)session.RemoveGraph(kBeforeGraphId);
    return -1;
  }

  const std::vector<ge::Tensor> inputs = {MakeInputTensor()};
  if (!WarmupGraph(session, kBeforeGraphId, inputs, warmup_count) ||
      !WarmupGraph(session, kAfterGraphId, inputs, warmup_count)) {
    (void)session.RemoveGraph(kBeforeGraphId);
    (void)session.RemoveGraph(kAfterGraphId);
    return -1;
  }

  BenchmarkResult before_result;
  BenchmarkResult after_result;
  const bool measure_ret = MeasureGraphsAlternately(session, inputs, repeat_count, before_result, after_result);
  (void)session.RemoveGraph(kBeforeGraphId);
  (void)session.RemoveGraph(kAfterGraphId);
  if (!measure_ret || !before_result.success || !after_result.success) {
    return -1;
  }

  const double speedup = before_result.avg_ms / after_result.avg_ms;
  const double improvement = (before_result.avg_ms - after_result.avg_ms) / before_result.avg_ms * 100.0;
  const auto diff_stats = CalcDiffStats(before_result.outputs, after_result.outputs);

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "Shape: input [" << kM << ", " << kK << "], right const before [" << kK << ", " << kN
            << "], right const after [" << kN << ", " << kK << "]" << std::endl;
  std::cout << "Benchmark graph matmul count: " << benchmark_matmul_count << std::endl;
  std::cout << "Measure order: alternating before/after each repeat" << std::endl;
  std::cout << "Warmup count: " << warmup_count << ", repeat count: " << repeat_count << std::endl;
  std::cout << "Before pass avg: " << before_result.avg_ms << " ms, total: " << before_result.total_ms << " ms"
            << std::endl;
  std::cout << "After pass avg:  " << after_result.avg_ms << " ms, total: " << after_result.total_ms << " ms"
            << std::endl;
  std::cout << "Speedup: " << speedup << "x, improvement: " << improvement << "%" << std::endl;
  std::cout << "Max abs diff: " << diff_stats.max_abs_diff << ", max rel diff: " << diff_stats.max_rel_diff
            << std::endl;
  return 0;
}
}  // namespace es_showcase
