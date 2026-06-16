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

#include "acl/acl_rt.h"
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
constexpr int kWarmupRounds = 5;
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

double BenchmarkGraph(ge::Session &session, uint32_t graph_id, aclrtStream stream, int warmup, int rounds) {
  void *x_ptr = AllocDeviceMemory();
  void *y_ptr = AllocDeviceMemory();
  void *z_ptr = AllocDeviceMemory();

  // 准备 host 数据用于精度校验
  std::vector<float> host_x(kNumElements);
  std::vector<float> host_y(kNumElements);
  std::vector<float> host_z(kNumElements);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  for (int i = 0; i < kNumElements; ++i) {
    host_x[i] = dist(rng);
    host_y[i] = dist(rng);
  }

  // 拷贝输入数据到 device
  aclError ret = aclrtMemcpy(x_ptr, kDataSizeBytes, host_x.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[ERROR] Failed to copy x to device: " << ret << std::endl;
  }
  ret = aclrtMemcpy(y_ptr, kDataSizeBytes, host_y.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[ERROR] Failed to copy y to device: " << ret << std::endl;
  }

  // 验证输入数据是否正确拷贝
  std::vector<float> verify_x(kNumElements);
  std::vector<float> verify_y(kNumElements);
  aclrtMemcpy(verify_x.data(), kDataSizeBytes, x_ptr, kDataSizeBytes, ACL_MEMCPY_DEVICE_TO_HOST);
  aclrtMemcpy(verify_y.data(), kDataSizeBytes, y_ptr, kDataSizeBytes, ACL_MEMCPY_DEVICE_TO_HOST);

  int input_error = 0;
  for (int i = 0; i < kNumElements; ++i) {
    if (std::abs(verify_x[i] - host_x[i]) > 1e-6f || std::abs(verify_y[i] - host_y[i]) > 1e-6f) {
      input_error++;
    }
  }
  std::cout << "[DEBUG] Input verification: " << input_error << " errors" << std::endl;

  for (int i = 0; i < warmup; ++i) {
    auto inputs = BuildDeviceInputTensors(x_ptr, y_ptr);
    auto outputs = BuildDeviceOutputTensors(z_ptr);
    std::cerr << "[DEBUG] Before ExecuteGraphWithStreamAsync - z_ptr=" << z_ptr << std::endl;
    const auto ret = session.ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs);
    if (ret != ge::SUCCESS) {
      std::cerr << "ExecuteGraphWithStreamAsync warmup failed, ret: " << ret << std::endl;
      FreeDeviceMemory(x_ptr);
      FreeDeviceMemory(y_ptr);
      FreeDeviceMemory(z_ptr);
      return -1.0;
    }
    // 同步 stream 确保 kernel 执行完成
    aclrtSynchronizeStream(stream);
    if (!outputs.empty()) {
      std::cerr << "[DEBUG] After ExecuteGraphWithStreamAsync - output addr=" << outputs[0].GetAddr() << std::endl;
    }
  }

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < rounds; ++i) {
    // 每次使用不同的地址来触发 UpdateHostArgs
    void *x_ptr_round = AllocDeviceMemory();
    void *y_ptr_round = AllocDeviceMemory();
    void *z_ptr_round = AllocDeviceMemory();

    // 拷贝输入数据
    aclrtMemcpy(x_ptr_round, kDataSizeBytes, host_x.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(y_ptr_round, kDataSizeBytes, host_y.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    auto inputs = BuildDeviceInputTensors(x_ptr_round, y_ptr_round);
    auto outputs = BuildDeviceOutputTensors(z_ptr_round);
    const auto ret = session.ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs);
    if (ret != ge::SUCCESS) {
      std::cerr << "ExecuteGraphWithStreamAsync bench failed at round " << i << ", ret: " << ret << std::endl;
      FreeDeviceMemory(x_ptr_round);
      FreeDeviceMemory(y_ptr_round);
      FreeDeviceMemory(z_ptr_round);
      FreeDeviceMemory(x_ptr);
      FreeDeviceMemory(y_ptr);
      FreeDeviceMemory(z_ptr);
      return -1.0;
    }

    // 最后一轮保存结果用于验证
    if (i == rounds - 1) {
      aclrtMemcpy(host_z.data(), kDataSizeBytes, z_ptr_round, kDataSizeBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    }

    FreeDeviceMemory(x_ptr_round);
    FreeDeviceMemory(y_ptr_round);
    FreeDeviceMemory(z_ptr_round);
  }
  // 同步 stream 确保所有 kernel 执行完成
  aclrtSynchronizeStream(stream);
  const auto end = std::chrono::steady_clock::now();
  const double total_ms = std::chrono::duration<double, std::milli>(end - start).count();

  // 精度校验：直接使用 z_ptr
  std::cout << "[DEBUG] Using z_ptr=" << z_ptr << std::endl;

  // 精度校验：拷贝结果回 host
  ret = aclrtMemcpy(host_z.data(), kDataSizeBytes, z_ptr, kDataSizeBytes, ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[ERROR] Failed to copy z from device: " << ret << std::endl;
  }

  // 检查 kernel 实际写入的地址（从 Execute 日志中获取）
  void *execute_output_addr = (graph_id == kRefreshGraphId) ? (void *)0x12c081200000 : (void *)0x12c095800400;
  std::vector<float> execute_output(kNumElements);
  ret = aclrtMemcpy(execute_output.data(), kDataSizeBytes, execute_output_addr, kDataSizeBytes,
                    ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret == ACL_ERROR_NONE) {
    std::cerr << "[DEBUG] Checking Execute output address " << execute_output_addr << ": first 5 values = ["
              << execute_output[0] << ", " << execute_output[1] << ", " << execute_output[2] << ", "
              << execute_output[3] << ", " << execute_output[4] << "]" << std::endl;
  }

  // 验证结果
  int error_count = 0;
  float max_error = 0.0f;
  for (int i = 0; i < kNumElements; ++i) {
    float expected = host_x[i] + host_y[i];
    float error = std::abs(host_z[i] - expected);
    max_error = std::max(max_error, error);
    if (error > 1e-5f) {
      error_count++;
      if (error_count <= 10) {
        std::cerr << "[DEBUG] Error at [" << i << "]: x=" << host_x[i] << " y=" << host_y[i] << " expected=" << expected
                  << " got=" << host_z[i] << " error=" << error << std::endl;
      }
    }
  }

  if (error_count > 0) {
    std::cerr << "[ERROR] Precision check failed: " << error_count << " errors out of " << kNumElements
              << " elements, max_error=" << max_error << std::endl;
  } else {
    std::cout << "[INFO] Precision check passed, max_error=" << max_error << std::endl;
  }

  FreeDeviceMemory(x_ptr);
  FreeDeviceMemory(y_ptr);
  FreeDeviceMemory(z_ptr);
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

  // 创建 stream
  aclrtStream stream = nullptr;
  aclError acl_ret = aclrtCreateStream(&stream);
  if (acl_ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to create stream, ret: " << acl_ret << std::endl;
    return 1;
  }
  std::cout << "[DEBUG] Created stream: " << stream << std::endl;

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
      add_ret = session.CompileGraph(kRefreshGraphId);
      if (add_ret != ge::SUCCESS) {
        std::cerr << "CompileGraph refresh failed, ret: " << add_ret << std::endl;
        ret_code = 1;
      }
    }
    if (ret_code == 0) {
      std::map<ge::AscendString, ge::AscendString> load_options;
      add_ret = session.LoadGraph(kRefreshGraphId, load_options, stream);
      if (add_ret != ge::SUCCESS) {
        std::cerr << "LoadGraph refresh failed, ret: " << add_ret << std::endl;
        ret_code = 1;
      }
    }

    if (ret_code == 0) {
      add_ret = session.AddGraph(kNoRefreshGraphId, *no_refresh_graph);
      if (add_ret != ge::SUCCESS) {
        std::cerr << "AddGraph no_refresh failed, ret: " << add_ret << std::endl;
        ret_code = 1;
      }
    }
    if (ret_code == 0) {
      add_ret = session.CompileGraph(kNoRefreshGraphId);
      if (add_ret != ge::SUCCESS) {
        std::cerr << "CompileGraph no_refresh failed, ret: " << add_ret << std::endl;
        ret_code = 1;
      }
    }
    if (ret_code == 0) {
      std::map<ge::AscendString, ge::AscendString> load_options;
      add_ret = session.LoadGraph(kNoRefreshGraphId, load_options, stream);
      if (add_ret != ge::SUCCESS) {
        std::cerr << "LoadGraph no_refresh failed, ret: " << add_ret << std::endl;
        ret_code = 1;
      }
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

  // 销毁 stream
  acl_ret = aclrtDestroyStream(stream);
  if (acl_ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to destroy stream, ret: " << acl_ret << std::endl;
  }

  const auto finalize_ret = ge::GEFinalize();
  if (finalize_ret != ge::SUCCESS) {
    std::cerr << "GEFinalize failed, ret: " << finalize_ret << std::endl;
    return 1;
  }
  return ret_code;
}
