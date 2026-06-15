/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "h2d_overlap_v2_common.h"

#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <memory>
#include <vector>

int main(int argc, char *argv[]) {
  h2d_overlap_sample::SampleOptions options;
  options.profiling_output = "./profiling/rungraphasync_pipeline";
  if (!h2d_overlap_sample::ParseCommonArgs(argc, argv, options)) {
    return 1;
  }
  h2d_overlap_sample::PrintSampleSummary("RunGraphAsync pipeline", options);

  h2d_overlap_sample::RuntimeGuard runtime;
  if (!runtime.Init(options)) {
    return 1;
  }

  ge::GeSession session(runtime.GeOptions());
  if (!h2d_overlap_sample::PrepareGraph(session, options, nullptr,
                                        h2d_overlap_sample::GraphKind::kPipeline)) {
    return 1;
  }

  h2d_overlap_sample::TensorResources resources;
  if (!resources.Init(options.dim)) {
    (void)h2d_overlap_sample::RemoveGraph(session);
    return 1;
  }

  bool ok = true;
  for (uint32_t i = 0U; (i < options.iterations) && ok; ++i) {
    std::cout << "RunGraphAsync pipeline iteration " << i << "\n";
    auto done = std::make_shared<std::promise<ge::Status>>();
    std::future<ge::Status> future = done->get_future();
    auto callback_called = std::make_shared<std::atomic_bool>(false);
    const ge::Status ret = session.RunGraphAsync(
        h2d_overlap_sample::kGraphId, resources.MutableInputs(),
        [&resources, done, callback_called, i](ge::Status status, std::vector<gert::Tensor> &outputs) {
          std::cout << "RunGraphAsync pipeline callback iteration=" << i << ", status=" << status
                    << ", output_count=" << outputs.size() << "\n";
          bool expected = false;
          if (!callback_called->compare_exchange_strong(expected, true)) {
            std::cerr << "RunGraphAsync pipeline callback is called more than once\n";
            return;
          }
          if ((status == ge::SUCCESS) &&
              !resources.VerifyOutputs(outputs, "RunGraphAsync pipeline output",
                                       h2d_overlap_sample::GraphKind::kPipeline)) {
            done->set_value(ge::FAILED);
            return;
          }
          done->set_value(status);
        });

    ok = h2d_overlap_sample::CheckGeStatus(ret, "GeSession::RunGraphAsync pipeline");
    if (ok) {
      const auto wait_ret = future.wait_for(std::chrono::minutes(5));
      if (wait_ret != std::future_status::ready) {
        std::cerr << "RunGraphAsync pipeline callback timeout\n";
        ok = false;
      } else {
        ok = h2d_overlap_sample::CheckGeStatus(future.get(), "RunGraphAsync pipeline callback");
      }
    }
  }

  if (!h2d_overlap_sample::RemoveGraph(session)) {
    ok = false;
  }

  if (ok) {
    std::cout << "input_h2d_overlap_rungraph_async_pipeline success\n";
    return 0;
  }
  std::cout << "input_h2d_overlap_rungraph_async_pipeline failed\n";
  return 1;
}
