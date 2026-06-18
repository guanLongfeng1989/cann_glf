/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include "acl/acl_rt.h"
#include "ge/ge_api.h"
#include "graph.h"
#include "ops_proto_legacy.h"
#include "tensor.h"
#include "types.h"
#include "add_custom.h"

template <typename... Args>
void LogError(const char *file, int line, Args &&...args) {
  std::cerr << "[ERROR] " << file << ":" << line << " ";
  (std::cerr << ... << std::forward<Args>(args)) << std::endl;
}

#define LOG_ERROR(...) LogError(__FILE__, __LINE__, __VA_ARGS__)

using ge::Operator;

namespace {
constexpr uint32_t kRefreshGraphId = 0U;
constexpr uint32_t kNoRefreshGraphId = 1U;
constexpr int64_t kDim0 = 4096;
constexpr int64_t kDim1 = 4096;
constexpr int64_t kNumElements = kDim0 * kDim1;
constexpr size_t kDataSizeBytes = static_cast<size_t>(kNumElements) * sizeof(float);
constexpr int kWarmupRounds = 5;
constexpr int kBenchRounds = 100;

std::unique_ptr<ge::Graph> BuildGraph(const char *name, const char *op_name, bool use_refresh) {
  ge::TensorDesc input_desc(ge::Shape({kDim0, kDim1}), ge::FORMAT_ND, ge::DT_FLOAT);
  auto data_x = ge::op::Data("data_x");
  data_x.update_input_desc_x(input_desc);
  data_x.update_output_desc_y(input_desc);
  auto data_y = ge::op::Data("data_y");
  data_y.update_input_desc_x(input_desc);
  data_y.update_output_desc_y(input_desc);

  std::vector<Operator> inputs = {data_x, data_y};
  std::vector<Operator> outputs;

  if (use_refresh) {
    auto add = ge::op::AddRefreshOp(op_name).set_input_x(data_x).set_input_y(data_y);
    outputs.push_back(add);
  } else {
    auto add = ge::op::AddNoRefreshOp(op_name).set_input_x(data_x).set_input_y(data_y);
    outputs.push_back(add);
  }

  auto graph = std::make_unique<ge::Graph>(name);
  graph->SetInputs(inputs).SetOutputs(outputs);
  return graph;
}

void *AllocDeviceMemory() {
  void *dev_ptr = nullptr;
  aclrtMalloc(&dev_ptr, kDataSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
  return dev_ptr;
}

void FreeDeviceMemory(void *ptr) {
  if (ptr != nullptr) {
    aclrtFree(ptr);
  }
}

std::vector<gert::Tensor> BuildDeviceInputTensors(void *x_ptr, void *y_ptr) {
  std::vector<gert::Tensor> inputs(2);
  inputs[0] = {
      {{kDim0, kDim1}, {kDim0, kDim1}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnDeviceHbm, ge::DT_FLOAT, x_ptr};
  inputs[1] = {
      {{kDim0, kDim1}, {kDim0, kDim1}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnDeviceHbm, ge::DT_FLOAT, y_ptr};
  return inputs;
}

std::vector<gert::Tensor> BuildDeviceOutputTensors(void *z_ptr) {
  std::vector<gert::Tensor> outputs(1);
  outputs[0] = {
      {{kDim0, kDim1}, {kDim0, kDim1}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kOnDeviceHbm, ge::DT_FLOAT, z_ptr};
  return outputs;
}

bool VerifyResult(const std::vector<float> &host_x, const std::vector<float> &host_y,
                  const std::vector<float> &host_z) {
  int error_count = 0;
  float max_error = 0.0f;
  for (int i = 0; i < kNumElements; ++i) {
    float expected = host_x[i] + host_y[i];
    float error = std::abs(host_z[i] - expected);
    max_error = std::max(max_error, error);
    if (error > 1e-5f) {
      error_count++;
      if (error_count <= 10) {
        LOG_ERROR("Error at [", i, "]: expected=", expected, ", got=", host_z[i]);
      }
    }
  }

  if (error_count > 0) {
    LOG_ERROR("Precision check failed: ", error_count, " errors, max_error=", max_error);
    return false;
  }
  std::cout << "[INFO] Precision check passed, max_error=" << max_error << std::endl;
  return true;
}

double BenchmarkGraph(ge::Session &session, uint32_t graph_id, aclrtStream stream, int warmup, int rounds) {
  void *x_ptr = AllocDeviceMemory();
  void *y_ptr = AllocDeviceMemory();
  void *z_ptr = AllocDeviceMemory();

  std::vector<float> host_x(kNumElements);
  std::vector<float> host_y(kNumElements);
  std::vector<float> host_z(kNumElements);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  for (int i = 0; i < kNumElements; ++i) {
    host_x[i] = dist(rng);
    host_y[i] = dist(rng);
  }

  aclrtMemcpy(x_ptr, kDataSizeBytes, host_x.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
  aclrtMemcpy(y_ptr, kDataSizeBytes, host_y.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);

  void *ge_output_addr = nullptr;
  for (int i = 0; i < warmup; ++i) {
    auto inputs = BuildDeviceInputTensors(x_ptr, y_ptr);
    auto outputs = BuildDeviceOutputTensors(z_ptr);
    const auto ret = session.ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs);
    if (ret != ge::SUCCESS) {
      LOG_ERROR("ExecuteGraphWithStreamAsync warmup failed, ret: ", ret);
      FreeDeviceMemory(x_ptr);
      FreeDeviceMemory(y_ptr);
      FreeDeviceMemory(z_ptr);
      return -1.0;
    }
    aclrtSynchronizeStream(stream);
    if (!outputs.empty()) {
      ge_output_addr = outputs[0].GetAddr();
    }
  }

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < rounds; ++i) {
    auto inputs = BuildDeviceInputTensors(x_ptr, y_ptr);
    auto outputs = BuildDeviceOutputTensors(z_ptr);
    const auto ret = session.ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs);
    if (ret != ge::SUCCESS) {
      LOG_ERROR("ExecuteGraphWithStreamAsync bench failed at round ", i, ", ret: ", ret);
      FreeDeviceMemory(x_ptr);
      FreeDeviceMemory(y_ptr);
      FreeDeviceMemory(z_ptr);
      return -1.0;
    }
  }
  aclrtSynchronizeStream(stream);
  const auto end = std::chrono::steady_clock::now();
  const double total_ms = std::chrono::duration<double, std::milli>(end - start).count();

  void *verify_addr = (ge_output_addr != nullptr) ? ge_output_addr : z_ptr;
  aclrtMemcpy(host_z.data(), kDataSizeBytes, verify_addr, kDataSizeBytes, ACL_MEMCPY_DEVICE_TO_HOST);
  VerifyResult(host_x, host_y, host_z);

  FreeDeviceMemory(x_ptr);
  FreeDeviceMemory(y_ptr);
  FreeDeviceMemory(z_ptr);
  return total_ms;
}

bool SetupGraph(ge::Session &session, uint32_t graph_id, const std::unique_ptr<ge::Graph> &graph, aclrtStream stream,
                const char *name) {
  auto ret = session.AddGraph(graph_id, *graph);
  if (ret != ge::SUCCESS) {
    LOG_ERROR("AddGraph ", name, " failed, ret: ", ret);
    return false;
  }
  ret = session.CompileGraph(graph_id);
  if (ret != ge::SUCCESS) {
    LOG_ERROR("CompileGraph ", name, " failed, ret: ", ret);
    return false;
  }
  std::map<ge::AscendString, ge::AscendString> load_options;
  ret = session.LoadGraph(graph_id, load_options, stream);
  if (ret != ge::SUCCESS) {
    LOG_ERROR("LoadGraph ", name, " failed, ret: ", ret);
    return false;
  }
  return true;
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
    LOG_ERROR("GEInitialize failed, ret: ", init_ret);
    return 1;
  }

  aclrtStream stream = nullptr;
  aclError acl_ret = aclrtCreateStream(&stream);
  if (acl_ret != ACL_ERROR_NONE) {
    LOG_ERROR("Failed to create stream, ret: ", acl_ret);
    return 1;
  }

  int ret_code = 0;
  {
    ge::Session session(options);

    auto refresh_graph = BuildGraph("refresh_graph", "add_refresh", true);
    auto no_refresh_graph = BuildGraph("no_refresh_graph", "add_no_refresh", false);

    if (!SetupGraph(session, kRefreshGraphId, refresh_graph, stream, "refresh") ||
        !SetupGraph(session, kNoRefreshGraphId, no_refresh_graph, stream, "no_refresh")) {
      ret_code = 1;
    }

    if (ret_code == 0) {
      std::cout << "[Perf] input shape: [" << kDim0 << ", " << kDim1 << "], float32, " << kDataSizeBytes / (1024 * 1024)
                << "MB" << std::endl;
      std::cout << "[Perf] rounds: " << kBenchRounds << std::endl;

      const double refresh_ms = BenchmarkGraph(session, kRefreshGraphId, stream, kWarmupRounds, kBenchRounds);
      const double no_refresh_ms = BenchmarkGraph(session, kNoRefreshGraphId, stream, kWarmupRounds, kBenchRounds);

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

  acl_ret = aclrtDestroyStream(stream);
  if (acl_ret != ACL_ERROR_NONE) {
    LOG_ERROR("Failed to destroy stream, ret: ", acl_ret);
  }

  const auto finalize_ret = ge::GEFinalize();
  if (finalize_ret != ge::SUCCESS) {
    LOG_ERROR("GEFinalize failed, ret: ", finalize_ret);
    return 1;
  }
  return ret_code;
}
