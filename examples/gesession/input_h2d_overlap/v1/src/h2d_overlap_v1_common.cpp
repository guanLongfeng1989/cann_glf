/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
  * CANN Open Software License Agreement Version 2.0 (the "License").
  * Please refer to the License for details. You may not use this file except in compliance with the License.
  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
  * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "h2d_overlap_v1_common.h"

#include "es_Relu.h"

#include <ge/es_graph_builder.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

namespace h2d_overlap_sample_v1 {
namespace {
constexpr uint32_t kWarmupDepth = 6U;
constexpr uint32_t kStageDepth = 4U;
constexpr uint32_t kPipelineWarmupDepth = 64U;
constexpr uint32_t kPipelineStageDepth = 64U;
constexpr float kInputScale = 0.001F;
constexpr float kAbsTolerance = 1.0e-2F;
constexpr float kRelTolerance = 1.0e-3F;

struct GraphSpec {
  const char *name;
  uint32_t warmup_depth;
  uint32_t stage_depth;
};

GraphSpec GetGraphSpec(GraphKind graph_kind) {
  if (graph_kind == GraphKind::kPipeline) {
    return {"input_h2d_overlap_pipeline_graph_v1", kPipelineWarmupDepth, kPipelineStageDepth};
  }
  return {"input_h2d_overlap_graph_v1", kWarmupDepth, kStageDepth};
}

std::map<ge::AscendString, ge::AscendString> MakeGlobalOptions(const SampleOptions &options) {
  std::map<ge::AscendString, ge::AscendString> ge_options;
  ge_options.emplace(ge::AscendString("ge.exec.deviceId"), ge::AscendString(std::to_string(kDeviceId).c_str()));
  ge_options.emplace(ge::AscendString("ge.graphRunMode"), ge::AscendString("0"));
  if (options.use_host_input_indexes) {
    ge_options.emplace(ge::AscendString("ge.exec.hostInputIndexes"), ge::AscendString("0;1;2;3"));
  }

  if (options.enable_profiling) {
    ge_options.emplace(ge::AscendString("ge.exec.profilingMode"), ge::AscendString("1"));
    std::ostringstream profiling_options;
    profiling_options << "{\"output\":\"" << options.profiling_output
                      << "\",\"training_trace\":\"on\",\"task_trace\":\"on\","
                         "\"aicpu\":\"on\",\"aic_metrics\":\"PipeUtilization\","
                         "\"msproftx\":\"off\"}";
    ge_options.emplace(ge::AscendString("ge.exec.profilingOptions"), ge::AscendString(profiling_options.str().c_str()));
  }
  return ge_options;
}

std::map<ge::AscendString, ge::AscendString> MakeGraphOptions(const SampleOptions &options) {
  std::map<ge::AscendString, ge::AscendString> graph_options;
  graph_options.emplace(ge::AscendString("ge.compile.h2dOverlappedWithCompute"),
                        ge::AscendString(options.overlap_option.c_str()));
  return graph_options;
}

ge::es::EsTensorHolder AddComputeBlock(const ge::es::EsTensorHolder &input) {
  auto add0 = input + input;
  auto mul0 = add0 * input;
  auto relu0 = ge::es::Relu(mul0);
  auto sub0 = relu0 - input;
  return sub0 + relu0;
}

ge::es::EsTensorHolder AddComputeChain(const ge::es::EsTensorHolder &input, uint32_t depth) {
  ge::es::EsTensorHolder current = input;
  for (uint32_t i = 0; i < depth; ++i) {
    current = AddComputeBlock(current);
  }
  return current;
}

float ApplyComputeBlock(float input) {
  const float add0 = input + input;
  const float mul0 = add0 * input;
  const float relu0 = std::max(mul0, 0.0F);
  const float sub0 = relu0 - input;
  return sub0 + relu0;
}

float ApplyComputeChain(float input, uint32_t depth) {
  float current = input;
  for (uint32_t i = 0; i < depth; ++i) {
    current = ApplyComputeBlock(current);
  }
  return current;
}
}  // namespace

void PrintCommonUsage(const char *program) {
  std::cout << "Usage: " << program
            << " [--dim N] [--overlap 0|1|CONFIG_PATH] [--profiling 0|1]"
               " [--profiling-output DIR] [--iterations N] [--warmup-iterations N]\n";
}

bool ParseCommonArgs(int argc, char *argv[], SampleOptions &options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if ((arg == "--dim") && (i + 1 < argc)) {
      options.dim = std::strtoll(argv[++i], nullptr, 10);
    } else if ((arg == "--overlap") && (i + 1 < argc)) {
      options.overlap_option = argv[++i];
    } else if ((arg == "--profiling") && (i + 1 < argc)) {
      options.enable_profiling = (std::string(argv[++i]) != "0");
    } else if ((arg == "--profiling-output") && (i + 1 < argc)) {
      options.profiling_output = argv[++i];
    } else if ((arg == "--iterations") && (i + 1 < argc)) {
      const int64_t iterations = std::strtoll(argv[++i], nullptr, 10);
      if ((iterations <= 0) || (iterations > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))) {
        std::cerr << "Invalid --iterations: " << iterations << "\n";
        return false;
      }
      options.iterations = static_cast<uint32_t>(iterations);
    } else if ((arg == "--warmup-iterations") && (i + 1 < argc)) {
      const int64_t warmup_iterations = std::strtoll(argv[++i], nullptr, 10);
      if ((warmup_iterations < 0) || (warmup_iterations > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))) {
        std::cerr << "Invalid --warmup-iterations: " << warmup_iterations << "\n";
        return false;
      }
      options.warmup_iterations = static_cast<uint32_t>(warmup_iterations);
    } else {
      PrintCommonUsage(argv[0]);
      return false;
    }
  }

  if (options.dim <= 0) {
    std::cerr << "Invalid --dim: " << options.dim << "\n";
    return false;
  }
  if (options.iterations == 0U) {
    std::cerr << "Invalid --iterations: 0\n";
    return false;
  }
  if (options.warmup_iterations >= options.iterations) {
    std::cerr << "--warmup-iterations must be less than --iterations, warmup=" << options.warmup_iterations
              << ", iterations=" << options.iterations << "\n";
    return false;
  }
  return true;
}

void PrintSampleSummary(const std::string &mode, const SampleOptions &options) {
  const size_t per_tensor_bytes = static_cast<size_t>(options.dim) * static_cast<size_t>(options.dim) * sizeof(float);
  std::cout << "mode=" << mode << ", dim=" << options.dim << ", host_input_count=" << kHostInputCount
            << ", per_tensor_bytes=" << per_tensor_bytes << ", overlap_option=" << options.overlap_option
            << ", profiling=" << (options.enable_profiling ? "on" : "off") << ", iterations=" << options.iterations
            << ", warmup_iterations=" << options.warmup_iterations
            << ", measured_iterations=" << (options.iterations - options.warmup_iterations) << "\n";
}

bool CheckGeStatus(ge::Status status, const std::string &api) {
  if (status == ge::SUCCESS) {
    return true;
  }
  std::cerr << api << " failed, status=" << status << "\n";
  return false;
}

bool CheckAclStatus(aclError status, const std::string &api) {
  if (status == ACL_SUCCESS) {
    return true;
  }
  std::cerr << api << " failed, aclError=" << status << "\n";
  return false;
}

uint64_t GetCurrentTimeUs() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

bool ShouldPrintIteration(const SampleOptions &options) {
  return options.iterations <= 10U;
}

bool ShouldVerifyEveryIteration(const SampleOptions &options) {
  return options.iterations == 1U;
}

IterationStats::IterationStats(const SampleOptions &options) : warmup_iterations_(options.warmup_iterations) {}

void IterationStats::Record(uint32_t iteration, uint64_t elapsed_us) {
  if (iteration < warmup_iterations_) {
    return;
  }
  if (measured_iterations_ == 0U) {
    min_us_ = elapsed_us;
    max_us_ = elapsed_us;
  } else {
    min_us_ = std::min(min_us_, elapsed_us);
    max_us_ = std::max(max_us_, elapsed_us);
  }
  total_us_ += elapsed_us;
  ++measured_iterations_;
}

void IterationStats::PrintSummary(const std::string &mode) const {
  if (measured_iterations_ == 0U) {
    return;
  }
  std::cout << mode << " timing summary: warmup_iterations=" << warmup_iterations_
            << ", measured_iterations=" << measured_iterations_ << ", avg_us=" << (total_us_ / measured_iterations_)
            << ", min_us=" << min_us_ << ", max_us=" << max_us_ << "\n";
}

RuntimeGuard::~RuntimeGuard() {
  if (ge_initialized_) {
    (void)ge::GEFinalize();
    ge_initialized_ = false;
  }
  if (device_set_) {
    (void)aclrtResetDevice(kDeviceId);
    device_set_ = false;
  }
  if (acl_initialized_) {
    (void)aclFinalize();
    acl_initialized_ = false;
  }
}

bool RuntimeGuard::Init(const SampleOptions &options) {
  ge_options_ = MakeGlobalOptions(options);
  if (!CheckGeStatus(ge::GEInitialize(ge_options_), "GEInitialize")) {
    return false;
  }
  ge_initialized_ = true;

  if (!CheckAclStatus(aclInit(nullptr), "aclInit")) {
    return false;
  }
  acl_initialized_ = true;

  if (!CheckAclStatus(aclrtSetDevice(kDeviceId), "aclrtSetDevice")) {
    return false;
  }
  device_set_ = true;
  return true;
}

const std::map<ge::AscendString, ge::AscendString> &RuntimeGuard::GeOptions() const {
  return ge_options_;
}

AclStreamGuard::~AclStreamGuard() {
  if (stream_ != nullptr) {
    (void)aclrtDestroyStream(stream_);
    stream_ = nullptr;
  }
}

bool AclStreamGuard::Create() {
  return CheckAclStatus(aclrtCreateStream(&stream_), "aclrtCreateStream");
}

aclrtStream AclStreamGuard::Get() const {
  return stream_;
}

TensorResources::~TensorResources() {
  Release();
}

bool TensorResources::Init(int64_t dim) {
  dim_ = dim;
  element_count_ = static_cast<size_t>(dim_) * static_cast<size_t>(dim_);
  bytes_ = element_count_ * sizeof(float);

  if (!AllocDevice(&output_device_, bytes_, "device output")) {
    return false;
  }

  host_inputs_.resize(kHostInputCount, nullptr);
  for (uint32_t i = 0; i < kHostInputCount; ++i) {
    if (!AllocHost(&host_inputs_[i], bytes_, "host input " + std::to_string(i))) {
      return false;
    }
    FillHostInput(static_cast<float *>(host_inputs_[i]), i);
  }

  inputs_.clear();
  outputs_.clear();
  for (uint32_t i = 0; i < kHostInputCount; ++i) {
    ge::Tensor tensor;
    if (!MakeTensor(host_inputs_[i], ge::Placement::kPlacementHost, tensor)) {
      return false;
    }
    inputs_.emplace_back(tensor);
  }
  ge::Tensor output_tensor;
  if (!MakeTensor(output_device_, ge::Placement::kPlacementDevice, output_tensor)) {
    return false;
  }
  outputs_.emplace_back(output_tensor);
  return true;
}

std::vector<ge::Tensor> &TensorResources::MutableInputs() {
  return inputs_;
}

std::vector<ge::Tensor> &TensorResources::MutableOutputs() {
  return outputs_;
}

bool TensorResources::AllocHost(void **ptr, size_t bytes, const std::string &name) {
  const aclError ret = aclrtMallocHost(ptr, bytes);
  if (ret != ACL_SUCCESS) {
    std::cerr << "aclrtMallocHost failed for " << name << ", aclError=" << ret << "\n";
    return false;
  }
  return true;
}

bool TensorResources::AllocDevice(void **ptr, size_t bytes, const std::string &name) {
  const aclError ret = aclrtMalloc(ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
  if (ret != ACL_SUCCESS) {
    std::cerr << "aclrtMalloc failed for " << name << ", aclError=" << ret << "\n";
    return false;
  }
  return true;
}

void TensorResources::FillHostInput(float *ptr, uint32_t input_index) const {
  for (size_t i = 0; i < element_count_; ++i) {
    ptr[i] = static_cast<float>((i + input_index) % 257U) * kInputScale;
  }
}

bool TensorResources::MakeTensor(void *addr, ge::Placement placement, ge::Tensor &tensor) const {
  ge::TensorDesc desc(ge::Shape({dim_, dim_}), ge::FORMAT_ND, ge::DT_FLOAT);
  desc.SetPlacement(placement);
  ge::Tensor data_tensor(desc);
  const auto noop_deleter = [](uint8_t *) {};
  const ge::graphStatus ret = data_tensor.SetData(reinterpret_cast<uint8_t *>(addr), bytes_, noop_deleter);
  if (ret != ge::GRAPH_SUCCESS) {
    std::cerr << "Tensor::SetData failed, ret=" << ret << "\n";
    return false;
  }
  tensor = data_tensor;
  return true;
}

float TensorResources::GetExpectedValue(size_t index, GraphKind graph_kind) const {
  const GraphSpec spec = GetGraphSpec(graph_kind);
  auto get_input = [index](uint32_t input_index) {
    return static_cast<float>((index + input_index) % 257U) * kInputScale;
  };

  float current = ApplyComputeChain(get_input(0U), spec.warmup_depth);
  for (uint32_t i = 1U; i < kHostInputCount; ++i) {
    current = ApplyComputeChain(current + get_input(i), spec.stage_depth);
  }
  return current;
}

bool TensorResources::VerifyHostBuffer(const float *actual, size_t element_count, const std::string &name,
                                       GraphKind graph_kind) const {
  if (actual == nullptr) {
    std::cerr << name << " verify failed: output data is null\n";
    return false;
  }
  if (element_count != element_count_) {
    std::cerr << name << " verify failed: element count " << element_count << " != expected " << element_count_ << "\n";
    return false;
  }

  float max_abs_diff = 0.0F;
  float max_rel_diff = 0.0F;
  size_t max_diff_index = 0U;
  std::vector<float> expected_cache(257U);
  for (size_t i = 0; i < expected_cache.size(); ++i) {
    expected_cache[i] = GetExpectedValue(i, graph_kind);
  }
  for (size_t i = 0; i < element_count_; ++i) {
    const float expected = expected_cache[i % expected_cache.size()];
    const float diff = std::fabs(actual[i] - expected);
    const float rel = diff / std::max(std::fabs(expected), 1.0F);
    if ((diff > max_abs_diff) || (rel > max_rel_diff)) {
      max_abs_diff = std::max(max_abs_diff, diff);
      max_rel_diff = std::max(max_rel_diff, rel);
      max_diff_index = i;
    }
    if (!std::isfinite(actual[i]) || !std::isfinite(expected) || ((diff > kAbsTolerance) && (rel > kRelTolerance))) {
      std::cerr << name << " verify failed at index " << i << ": actual=" << actual[i] << ", expected=" << expected
                << ", abs_diff=" << diff << ", rel_diff=" << rel << "\n";
      return false;
    }
  }

  std::cout << name << " verify success, element_count=" << element_count_ << ", max_abs_diff=" << max_abs_diff
            << ", max_rel_diff=" << max_rel_diff << ", max_diff_index=" << max_diff_index << "\n";
  return true;
}

bool TensorResources::VerifyDeviceOutput(const std::string &name, GraphKind graph_kind) const {
  std::vector<float> host_output(element_count_);
  const aclError ret = aclrtMemcpy(host_output.data(), bytes_, output_device_, bytes_, ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret != ACL_SUCCESS) {
    std::cerr << name << " verify failed: aclrtMemcpy D2H failed, aclError=" << ret << "\n";
    return false;
  }
  return VerifyHostBuffer(host_output.data(), host_output.size(), name, graph_kind);
}

bool TensorResources::VerifyHostOutputs(const std::vector<ge::Tensor> &outputs, const std::string &name,
                                        GraphKind graph_kind) const {
  if (outputs.size() != 1U) {
    std::cerr << name << " verify failed: output_count=" << outputs.size() << "\n";
    return false;
  }
  if (outputs[0].GetSize() != bytes_) {
    std::cerr << name << " verify failed: output bytes " << outputs[0].GetSize() << " != expected " << bytes_ << "\n";
    return false;
  }
  return VerifyHostBuffer(reinterpret_cast<const float *>(outputs[0].GetData()), outputs[0].GetSize() / sizeof(float),
                          name, graph_kind);
}

void TensorResources::Release() {
  inputs_.clear();
  outputs_.clear();
  for (void *ptr : host_inputs_) {
    if (ptr != nullptr) {
      (void)aclrtFreeHost(ptr);
    }
  }
  host_inputs_.clear();
  if (output_device_ != nullptr) {
    (void)aclrtFree(output_device_);
    output_device_ = nullptr;
  }
  dim_ = 0;
  element_count_ = 0U;
  bytes_ = 0U;
}

ge::Graph BuildOverlapFriendlyGraph(int64_t dim, GraphKind graph_kind) {
  const GraphSpec spec = GetGraphSpec(graph_kind);
  ge::es::EsGraphBuilder graph_builder(spec.name);
  const std::vector<int64_t> shape{dim, dim};

  std::vector<ge::es::EsTensorHolder> host_inputs;
  host_inputs.reserve(kHostInputCount);
  for (uint32_t i = 0; i < kHostInputCount; ++i) {
    const std::string name = "host_input_" + std::to_string(i);
    host_inputs.emplace_back(
        graph_builder.CreateInput(static_cast<int64_t>(i), name.c_str(), ge::DT_FLOAT, ge::FORMAT_ND, shape));
  }

  ge::es::EsTensorHolder current = AddComputeChain(host_inputs[0], spec.warmup_depth);
  for (uint32_t i = 1U; i < kHostInputCount; ++i) {
    current = AddComputeChain(current + host_inputs[i], spec.stage_depth);
  }

  auto graph = graph_builder.BuildAndReset({current});
  return *graph;
}

bool PrepareGraph(ge::Session &session, const SampleOptions &options, void *load_stream, bool compile_and_load,
                  GraphKind graph_kind) {
  ge::Graph graph = BuildOverlapFriendlyGraph(options.dim, graph_kind);
  if (!CheckGeStatus(session.AddGraph(kGraphId, graph, MakeGraphOptions(options)), "Session::AddGraph")) {
    return false;
  }
  if (!compile_and_load) {
    return true;
  }
  if (!CheckGeStatus(session.CompileGraph(kGraphId), "Session::CompileGraph")) {
    return false;
  }
  return CheckGeStatus(session.LoadGraph(kGraphId, {}, load_stream), "Session::LoadGraph");
}

bool RemoveGraph(ge::Session &session) {
  return CheckGeStatus(session.RemoveGraph(kGraphId), "Session::RemoveGraph");
}
}  // namespace h2d_overlap_sample_v1
