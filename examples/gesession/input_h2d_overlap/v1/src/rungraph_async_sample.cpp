/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
  options.profiling_output = "./profiling/v1_rungraphasync";
  if (!h2d_overlap_sample_v1::ParseCommonArgs(argc, argv, options)) {
    return 1;
  }
  h2d_overlap_sample_v1::PrintSampleSummary("V1 Session::RunGraphAsync", options);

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
  for (uint32_t i = 0U; (i < options.iterations) && ok; ++i) {
    std::cout << "V1 RunGraphAsync iteration " << i << "\n";
    auto done = std::make_shared<std::promise<ge::Status>>();
    std::future<ge::Status> future = done->get_future();
    auto callback_called = std::make_shared<std::atomic_bool>(false);
    const ge::Status ret = session.RunGraphAsync(
        h2d_overlap_sample_v1::kGraphId, resources.MutableInputs(),
        [&resources, done, callback_called, i](ge::Status status, std::vector<ge::Tensor> &outputs) {
          std::cout << "V1 RunGraphAsync callback iteration=" << i << ", status=" << status
                    << ", output_count=" << outputs.size() << "\n";
          bool expected = false;
          if (!callback_called->compare_exchange_strong(expected, true)) {
            std::cerr << "V1 RunGraphAsync callback is called more than once\n";
            return;
          }
          if ((status == ge::SUCCESS) &&
              !resources.VerifyHostOutputs(outputs, "V1 RunGraphAsync output",
                                           h2d_overlap_sample_v1::GraphKind::kDefault)) {
            done->set_value(ge::FAILED);
            return;
          }
          done->set_value(status);
        });

    ok = h2d_overlap_sample_v1::CheckGeStatus(ret, "Session::RunGraphAsync");
    if (ok) {
      const auto wait_ret = future.wait_for(std::chrono::minutes(5));
      if (wait_ret != std::future_status::ready) {
        std::cerr << "V1 RunGraphAsync callback timeout\n";
        ok = false;
      } else {
        ok = h2d_overlap_sample_v1::CheckGeStatus(future.get(), "V1 RunGraphAsync callback");
      }
    }
  }

  if (!h2d_overlap_sample_v1::RemoveGraph(session)) {
    ok = false;
  }

  if (ok) {
    std::cout << "input_h2d_overlap_rungraph_async success\n";
    return 0;
  }
  std::cout << "input_h2d_overlap_rungraph_async failed\n";
  return 1;
}
