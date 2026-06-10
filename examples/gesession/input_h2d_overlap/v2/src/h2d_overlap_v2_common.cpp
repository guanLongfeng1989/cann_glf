/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "h2d_overlap_v2_common.h"

#include "es_Relu.h"

#include <ge/es_graph_builder.h>

#include <cstdlib>
#include <iostream>
#include <sstream>

namespace h2d_overlap_sample {
namespace {
constexpr uint32_t kWarmupDepth = 6U;
constexpr uint32_t kStageDepth = 4U;

std::map<ge::AscendString, ge::AscendString> MakeGlobalOptions(const SampleOptions &options) {
  std::map<ge::AscendString, ge::AscendString> ge_options;
  ge_options.emplace(ge::AscendString("ge.exec.deviceId"),
                     ge::AscendString(std::to_string(kDeviceId).c_str()));
  ge_options.emplace(ge::AscendString("ge.exec.precision_mode"),
                     ge::AscendString("must_keep_origin_dtype"));

  if (options.enable_profiling) {
    ge_options.emplace(ge::AscendString("ge.exec.profilingMode"), ge::AscendString("1"));
    std::ostringstream profiling_options;
    profiling_options << "{\"output\":\"" << options.profiling_output
                      << "\",\"training_trace\":\"on\",\"task_trace\":\"on\","
                         "\"aicpu\":\"on\",\"aic_metrics\":\"PipeUtilization\","
                         "\"msproftx\":\"off\"}";
    ge_options.emplace(ge::AscendString("ge.exec.profilingOptions"),
                       ge::AscendString(profiling_options.str().c_str()));
  }
  return ge_options;
}

std::map<ge::AscendString, ge::AscendString> MakeGraphOptions(const SampleOptions &options) {
  std::map<ge::AscendString, ge::AscendString> graph_options;
  graph_options.emplace(ge::AscendString("ge.compile.inputH2DOverlap"),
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
}  // namespace

void PrintCommonUsage(const char *program) {
  std::cout << "Usage: " << program
            << " [--dim N] [--overlap auto|force|1|0] [--profiling 0|1]"
               " [--profiling-output DIR]\n";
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
    } else {
      PrintCommonUsage(argv[0]);
      return false;
    }
  }

  if (options.dim <= 0) {
    std::cerr << "Invalid --dim: " << options.dim << "\n";
    return false;
  }
  return true;
}

void PrintSampleSummary(const std::string &mode, const SampleOptions &options) {
  const size_t per_tensor_bytes =
      static_cast<size_t>(options.dim) * static_cast<size_t>(options.dim) * sizeof(float);
  std::cout << "mode=" << mode << ", dim=" << options.dim
            << ", host_input_count=" << kHostInputCount
            << ", per_tensor_bytes=" << per_tensor_bytes
            << ", overlap_option=" << options.overlap_option
            << ", profiling=" << (options.enable_profiling ? "on" : "off") << "\n";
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

RuntimeGuard::~RuntimeGuard() {
  if (ge_initialized_) {
    (void)ge::GEFinalizeV2();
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
  if (!CheckGeStatus(ge::GEInitializeV2(ge_options_), "GEInitializeV2")) {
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
    inputs_.emplace_back(MakeTensor(host_inputs_[i], gert::kOnHost));
  }
  outputs_.emplace_back(MakeTensor(output_device_, gert::kOnDeviceHbm));
  return true;
}

std::vector<gert::Tensor> &TensorResources::MutableInputs() {
  return inputs_;
}

std::vector<gert::Tensor> &TensorResources::MutableOutputs() {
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
    ptr[i] = static_cast<float>((i + input_index) % 257U) * 0.01F;
  }
}

gert::Tensor TensorResources::MakeTensor(void *addr, gert::TensorPlacement placement) const {
  const gert::StorageShape tensor_shape({dim_, dim_}, {dim_, dim_});
  const gert::StorageFormat tensor_format(ge::FORMAT_ND, ge::FORMAT_ND, {});
  return gert::Tensor(tensor_shape, tensor_format, placement, ge::DT_FLOAT, addr, nullptr);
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

ge::Graph BuildOverlapFriendlyGraph(int64_t dim) {
  ge::es::EsGraphBuilder graph_builder("input_h2d_overlap_graph");
  const std::vector<int64_t> shape{dim, dim};

  std::vector<ge::es::EsTensorHolder> host_inputs;
  host_inputs.reserve(kHostInputCount);
  for (uint32_t i = 0; i < kHostInputCount; ++i) {
    const std::string name = "host_input_" + std::to_string(i);
    host_inputs.emplace_back(graph_builder.CreateInput(static_cast<int64_t>(i), name.c_str(),
                                                       ge::DT_FLOAT, ge::FORMAT_ND, shape));
  }

  ge::es::EsTensorHolder current = AddComputeChain(host_inputs[0], kWarmupDepth);
  for (uint32_t i = 1U; i < kHostInputCount; ++i) {
    current = AddComputeChain(current + host_inputs[i], kStageDepth);
  }

  auto graph = graph_builder.BuildAndReset({current});
  return *graph;
}

bool PrepareGraph(ge::GeSession &session, const SampleOptions &options, void *load_stream) {
  ge::Graph graph = BuildOverlapFriendlyGraph(options.dim);
  if (!CheckGeStatus(session.AddGraph(kGraphId, graph, MakeGraphOptions(options)),
                     "GeSession::AddGraph")) {
    return false;
  }
  if (!CheckGeStatus(session.CompileGraph(kGraphId), "GeSession::CompileGraph")) {
    return false;
  }
  return CheckGeStatus(session.LoadGraph(kGraphId, {}, load_stream), "GeSession::LoadGraph");
}

bool RemoveGraph(ge::GeSession &session) {
  return CheckGeStatus(session.RemoveGraph(kGraphId), "GeSession::RemoveGraph");
}
}  // namespace h2d_overlap_sample
