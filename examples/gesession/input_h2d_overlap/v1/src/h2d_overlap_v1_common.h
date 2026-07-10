/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
  * CANN Open Software License Agreement Version 2.0 (the "License").
  * Please refer to the License for details. You may not use this file except in compliance with the License.
  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
  * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXAMPLES_GESESSION_INPUT_H2D_OVERLAP_V1_H2D_OVERLAP_V1_COMMON_H_
#define EXAMPLES_GESESSION_INPUT_H2D_OVERLAP_V1_H2D_OVERLAP_V1_COMMON_H_

#include <acl/acl_rt.h>
#include <ge/ge_api.h>
#include <graph/ascend_string.h>
#include <graph/graph.h>
#include <graph/tensor.h>
#include <graph/types.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace h2d_overlap_sample_v1 {
constexpr int32_t kDeviceId = 0;
constexpr uint32_t kGraphId = 100U;
constexpr int64_t kDefaultDim = 2048;
constexpr uint32_t kHostInputCount = 4U;

enum class GraphKind {
  kDefault,
  kPipeline,
};

struct SampleOptions {
  int64_t dim = kDefaultDim;
  std::string overlap_option = "auto";
  bool enable_profiling = false;
  bool use_host_input_indexes = false;
  std::string profiling_output = "./profiling";
  uint32_t iterations = 1U;
  uint32_t warmup_iterations = 0U;
};

void PrintCommonUsage(const char *program);
bool ParseCommonArgs(int argc, char *argv[], SampleOptions &options);
void PrintSampleSummary(const std::string &mode, const SampleOptions &options);

bool CheckGeStatus(ge::Status status, const std::string &api);
bool CheckAclStatus(aclError status, const std::string &api);
uint64_t GetCurrentTimeUs();
bool ShouldPrintIteration(const SampleOptions &options);
bool ShouldVerifyEveryIteration(const SampleOptions &options);

class IterationStats {
 public:
  explicit IterationStats(const SampleOptions &options);

  void Record(uint32_t iteration, uint64_t elapsed_us);
  void PrintSummary(const std::string &mode) const;

 private:
  uint32_t warmup_iterations_ = 0U;
  uint32_t measured_iterations_ = 0U;
  uint64_t total_us_ = 0U;
  uint64_t min_us_ = 0U;
  uint64_t max_us_ = 0U;
};

class RuntimeGuard {
 public:
  RuntimeGuard() = default;
  ~RuntimeGuard();

  RuntimeGuard(const RuntimeGuard &) = delete;
  RuntimeGuard &operator=(const RuntimeGuard &) = delete;

  bool Init(const SampleOptions &options);
  const std::map<ge::AscendString, ge::AscendString> &GeOptions() const;

 private:
  bool acl_initialized_ = false;
  bool device_set_ = false;
  bool ge_initialized_ = false;
  std::map<ge::AscendString, ge::AscendString> ge_options_;
};

class AclStreamGuard {
 public:
  AclStreamGuard() = default;
  ~AclStreamGuard();

  AclStreamGuard(const AclStreamGuard &) = delete;
  AclStreamGuard &operator=(const AclStreamGuard &) = delete;

  bool Create();
  aclrtStream Get() const;

 private:
  aclrtStream stream_ = nullptr;
};

class TensorResources {
 public:
  TensorResources() = default;
  ~TensorResources();

  TensorResources(const TensorResources &) = delete;
  TensorResources &operator=(const TensorResources &) = delete;

  bool Init(int64_t dim);

  std::vector<ge::Tensor> &MutableInputs();
  std::vector<ge::Tensor> &MutableOutputs();
  bool VerifyDeviceOutput(const std::string &name, GraphKind graph_kind) const;
  bool VerifyHostOutputs(const std::vector<ge::Tensor> &outputs, const std::string &name, GraphKind graph_kind) const;

 private:
  bool AllocHost(void **ptr, size_t bytes, const std::string &name);
  bool AllocDevice(void **ptr, size_t bytes, const std::string &name);
  void FillHostInput(float *ptr, uint32_t input_index) const;
  bool MakeTensor(void *addr, ge::Placement placement, ge::Tensor &tensor) const;
  float GetExpectedValue(size_t index, GraphKind graph_kind) const;
  bool VerifyHostBuffer(const float *actual, size_t element_count, const std::string &name, GraphKind graph_kind) const;
  void Release();

  int64_t dim_ = 0;
  size_t element_count_ = 0U;
  size_t bytes_ = 0U;
  void *output_device_ = nullptr;
  std::vector<void *> host_inputs_;
  std::vector<ge::Tensor> inputs_;
  std::vector<ge::Tensor> outputs_;
};

ge::Graph BuildOverlapFriendlyGraph(int64_t dim, GraphKind graph_kind = GraphKind::kDefault);

bool PrepareGraph(ge::Session &session, const SampleOptions &options, void *load_stream, bool compile_and_load,
                  GraphKind graph_kind = GraphKind::kDefault);

bool RemoveGraph(ge::Session &session);

}  // namespace h2d_overlap_sample_v1

#endif  // EXAMPLES_GESESSION_INPUT_H2D_OVERLAP_V1_H2D_OVERLAP_V1_COMMON_H_
