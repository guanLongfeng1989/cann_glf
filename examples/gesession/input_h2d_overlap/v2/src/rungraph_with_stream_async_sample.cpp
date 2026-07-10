/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
  * CANN Open Software License Agreement Version 2.0 (the "License").
  * Please refer to the License for details. You may not use this file except in compliance with the License.
  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
  * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "h2d_overlap_v2_common.h"

#include <iostream>

int main(int argc, char *argv[]) {
  h2d_overlap_sample::SampleOptions options;
  options.profiling_output = "./profiling/rungraphwithstreamasync";
  if (!h2d_overlap_sample::ParseCommonArgs(argc, argv, options)) {
    return 1;
  }
  h2d_overlap_sample::PrintSampleSummary("RunGraphWithStreamAsync", options);

  h2d_overlap_sample::RuntimeGuard runtime;
  if (!runtime.Init(options)) {
    return 1;
  }

  h2d_overlap_sample::AclStreamGuard stream;
  if (!stream.Create()) {
    return 1;
  }

  ge::GeSession session(runtime.GeOptions());
  if (!h2d_overlap_sample::PrepareGraph(session, options, stream.Get())) {
    return 1;
  }

  h2d_overlap_sample::TensorResources resources;
  if (!resources.Init(options.dim)) {
    (void)h2d_overlap_sample::RemoveGraph(session);
    return 1;
  }

  bool ok = true;
  h2d_overlap_sample::IterationStats stats(options);
  for (uint32_t i = 0U; (i < options.iterations) && ok; ++i) {
    if (h2d_overlap_sample::ShouldPrintIteration(options)) {
      std::cout << "RunGraphWithStreamAsync iteration " << i << "\n";
    }
    const uint64_t begin_us = h2d_overlap_sample::GetCurrentTimeUs();
    ok = h2d_overlap_sample::CheckGeStatus(
        session.RunGraphWithStreamAsync(h2d_overlap_sample::kGraphId, stream.Get(), resources.MutableInputs(),
                                        resources.MutableOutputs()),
        "GeSession::RunGraphWithStreamAsync");
    if (ok) {
      ok = h2d_overlap_sample::CheckAclStatus(aclrtSynchronizeStream(stream.Get()), "aclrtSynchronizeStream");
    }
    const uint64_t elapsed_us = h2d_overlap_sample::GetCurrentTimeUs() - begin_us;
    if (ok) {
      stats.Record(i, elapsed_us);
    }
    if (ok && h2d_overlap_sample::ShouldVerifyEveryIteration(options)) {
      ok = resources.VerifyDeviceOutput("RunGraphWithStreamAsync output", h2d_overlap_sample::GraphKind::kDefault);
    }
  }
  if (ok && !h2d_overlap_sample::ShouldVerifyEveryIteration(options)) {
    ok = resources.VerifyDeviceOutput("RunGraphWithStreamAsync output", h2d_overlap_sample::GraphKind::kDefault);
  }
  if (ok) {
    stats.PrintSummary("RunGraphWithStreamAsync");
  }

  if (!h2d_overlap_sample::RemoveGraph(session)) {
    ok = false;
  }

  if (ok) {
    std::cout << "input_h2d_overlap_rungraph_with_stream_async success\n";
    return 0;
  }
  std::cout << "input_h2d_overlap_rungraph_with_stream_async failed\n";
  return 1;
}
