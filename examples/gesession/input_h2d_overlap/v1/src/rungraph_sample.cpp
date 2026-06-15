/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
  for (uint32_t i = 0U; (i < options.iterations) && ok; ++i) {
    std::cout << "V1 RunGraph iteration " << i << "\n";
    ok = h2d_overlap_sample_v1::CheckGeStatus(
        session.RunGraph(h2d_overlap_sample_v1::kGraphId, resources.MutableInputs(),
                         resources.MutableOutputs()),
        "Session::RunGraph");
    if (ok) {
      ok = resources.VerifyDeviceOutput("V1 RunGraph output",
                                        h2d_overlap_sample_v1::GraphKind::kDefault);
    }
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
