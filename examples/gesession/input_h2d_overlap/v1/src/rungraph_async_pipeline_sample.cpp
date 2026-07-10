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

#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <memory>
#include <vector>

int main(int argc, char *argv[]) {
  h2d_overlap_sample_v1::SampleOptions options;
  options.profiling_output = "./profiling/v1_rungraphasync_pipeline";
  if (!h2d_overlap_sample_v1::ParseCommonArgs(argc, argv, options)) {
    return 1;
  }
  h2d_overlap_sample_v1::PrintSampleSummary("V1 Session::RunGraphAsync pipeline", options);

  h2d_overlap_sample_v1::RuntimeGuard runtime;
  if (!runtime.Init(options)) {
    return 1;
  }

  ge::Session session(runtime.GeOptions());
  if (!h2d_overlap_sample_v1::PrepareGraph(session, options, nullptr, false,
                                           h2d_overlap_sample_v1::GraphKind::kPipeline)) {
    return 1;
  }

  h2d_overlap_sample_v1::TensorResources resources;
  if (!resources.Init(options.dim)) {
    (void)h2d_overlap_sample_v1::RemoveGraph(session);
    return 1;
  }

  bool ok = true;
  h2d_overlap_sample_v1::IterationStats stats(options);
  for (uint32_t i = 0U; (i < options.iterations) && ok; ++i) {
    const bool print_iteration = h2d_overlap_sample_v1::ShouldPrintIteration(options);
    if (print_iteration) {
      std::cout << "V1 RunGraphAsync pipeline iteration " << i << "\n";
    }
    auto done = std::make_shared<std::promise<ge::Status>>();
    std::future<ge::Status> future = done->get_future();
    auto callback_called = std::make_shared<std::atomic_bool>(false);
    const bool verify_now =
        h2d_overlap_sample_v1::ShouldVerifyEveryIteration(options) || ((i + 1U) == options.iterations);
    const uint64_t begin_us = h2d_overlap_sample_v1::GetCurrentTimeUs();
    uint64_t elapsed_us = 0U;
    const ge::Status ret =
        session.RunGraphAsync(h2d_overlap_sample_v1::kGraphId, resources.MutableInputs(),
                              [&resources, &elapsed_us, done, callback_called, i, print_iteration, verify_now,
                               begin_us](ge::Status status, std::vector<ge::Tensor> &outputs) {
                                if (print_iteration) {
                                  std::cout << "V1 RunGraphAsync pipeline callback iteration=" << i
                                            << ", status=" << status << ", output_count=" << outputs.size() << "\n";
                                }
                                bool expected = false;
                                if (!callback_called->compare_exchange_strong(expected, true)) {
                                  std::cerr << "V1 RunGraphAsync pipeline callback is called more than once\n";
                                  return;
                                }
                                elapsed_us = h2d_overlap_sample_v1::GetCurrentTimeUs() - begin_us;
                                if (verify_now && (status == ge::SUCCESS) &&
                                    !resources.VerifyHostOutputs(outputs, "V1 RunGraphAsync pipeline output",
                                                                 h2d_overlap_sample_v1::GraphKind::kPipeline)) {
                                  done->set_value(ge::FAILED);
                                  return;
                                }
                                done->set_value(status);
                              });

    ok = h2d_overlap_sample_v1::CheckGeStatus(ret, "Session::RunGraphAsync pipeline");
    if (ok) {
      const auto wait_ret = future.wait_for(std::chrono::minutes(5));
      if (wait_ret != std::future_status::ready) {
        std::cerr << "V1 RunGraphAsync pipeline callback timeout\n";
        ok = false;
      } else {
        ok = h2d_overlap_sample_v1::CheckGeStatus(future.get(), "V1 RunGraphAsync pipeline callback");
      }
    }
    if (ok) {
      stats.Record(i, elapsed_us);
    }
  }
  if (ok) {
    stats.PrintSummary("V1 RunGraphAsync pipeline");
  }

  if (!h2d_overlap_sample_v1::RemoveGraph(session)) {
    ok = false;
  }

  if (ok) {
    std::cout << "input_h2d_overlap_rungraph_async_pipeline success\n";
    return 0;
  }
  std::cout << "input_h2d_overlap_rungraph_async_pipeline failed\n";
  return 1;
}
