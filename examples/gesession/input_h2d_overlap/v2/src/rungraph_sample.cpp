/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "h2d_overlap_v2_common.h"

#include <iostream>

int main(int argc, char *argv[]) {
  h2d_overlap_sample::SampleOptions options;
  options.profiling_output = "./profiling/rungraph";
  if (!h2d_overlap_sample::ParseCommonArgs(argc, argv, options)) {
    return 1;
  }
  h2d_overlap_sample::PrintSampleSummary("RunGraph", options);

  h2d_overlap_sample::RuntimeGuard runtime;
  if (!runtime.Init(options)) {
    return 1;
  }

  ge::GeSession session(runtime.GeOptions());
  if (!h2d_overlap_sample::PrepareGraph(session, options, nullptr)) {
    return 1;
  }

  h2d_overlap_sample::TensorResources resources;
  if (!resources.Init(options.dim)) {
    (void)h2d_overlap_sample::RemoveGraph(session);
    return 1;
  }

  bool ok = true;
  for (uint32_t i = 0U; (i < options.iterations) && ok; ++i) {
    std::cout << "RunGraph iteration " << i << "\n";
    ok = h2d_overlap_sample::CheckGeStatus(
        session.RunGraph(h2d_overlap_sample::kGraphId, resources.MutableInputs(),
                         resources.MutableOutputs()),
        "GeSession::RunGraph");
    if (ok) {
      ok = resources.VerifyDeviceOutput("RunGraph output",
                                        h2d_overlap_sample::GraphKind::kDefault);
    }
  }
  if (!h2d_overlap_sample::RemoveGraph(session)) {
    ok = false;
  }

  if (ok) {
    std::cout << "input_h2d_overlap_rungraph success\n";
    return 0;
  }
  std::cout << "input_h2d_overlap_rungraph failed\n";
  return 1;
}
