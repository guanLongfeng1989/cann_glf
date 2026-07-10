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

#include <iostream>

int main(int argc, char *argv[]) {
  h2d_overlap_sample_v1::SampleOptions options;
  options.profiling_output = "./profiling/v1_rungraph";
  if (!h2d_overlap_sample_v1::ParseCommonArgs(argc, argv, options)) {
    return 1;
  }
  h2d_overlap_sample_v1::PrintSampleSummary("V1 Session::RunGraph", options);

  h2d_overlap_sample_v1::RuntimeGuard runtime;
  if (!runtime.Init(options)) {
    return 1;
  }

  ge::Session session(runtime.GeOptions());
  if (!h2d_overlap_sample_v1::PrepareGraph(session, options, nullptr, false)) {
    return 1;
  }

  h2d_overlap_sample_v1::TensorResources resources;
  if (!resources.Init(options.dim)) {
    (void)h2d_overlap_sample_v1::RemoveGraph(session);
    return 1;
  }

  bool ok = true;
  h2d_overlap_sample_v1::IterationStats stats(options);
  std::vector<ge::Tensor> outputs;
  for (uint32_t i = 0U; (i < options.iterations) && ok; ++i) {
    if (h2d_overlap_sample_v1::ShouldPrintIteration(options)) {
      std::cout << "V1 RunGraph iteration " << i << "\n";
    }
    const uint64_t begin_us = h2d_overlap_sample_v1::GetCurrentTimeUs();
    ok = h2d_overlap_sample_v1::CheckGeStatus(
        session.RunGraph(h2d_overlap_sample_v1::kGraphId, resources.MutableInputs(), outputs), "Session::RunGraph");
    const uint64_t elapsed_us = h2d_overlap_sample_v1::GetCurrentTimeUs() - begin_us;
    if (ok) {
      stats.Record(i, elapsed_us);
    }
    if (ok && h2d_overlap_sample_v1::ShouldVerifyEveryIteration(options)) {
      ok = resources.VerifyHostOutputs(outputs, "V1 RunGraph output", h2d_overlap_sample_v1::GraphKind::kDefault);
    }
  }
  if (ok && !h2d_overlap_sample_v1::ShouldVerifyEveryIteration(options)) {
    ok = resources.VerifyHostOutputs(outputs, "V1 RunGraph output", h2d_overlap_sample_v1::GraphKind::kDefault);
  }
  if (ok) {
    stats.PrintSummary("V1 RunGraph");
  }
  if (!h2d_overlap_sample_v1::RemoveGraph(session)) {
    ok = false;
  }

  if (ok) {
    std::cout << "input_h2d_overlap_rungraph success\n";
    return 0;
  }
  std::cout << "input_h2d_overlap_rungraph failed\n";
  return 1;
}
