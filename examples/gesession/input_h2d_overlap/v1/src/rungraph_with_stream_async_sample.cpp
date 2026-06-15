/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */

#include "h2d_overlap_v1_common.h"

#include <iostream>

int main(int argc, char *argv[]) {
  h2d_overlap_sample_v1::SampleOptions options;
  options.profiling_output = "./profiling/v1_rungraphwithstreamasync";
  if (!h2d_overlap_sample_v1::ParseCommonArgs(argc, argv, options)) {
    return 1;
  }
  options.use_host_input_indexes = true;
  h2d_overlap_sample_v1::PrintSampleSummary("V1 Session::RunGraphWithStreamAsync", options);

  h2d_overlap_sample_v1::RuntimeGuard runtime;
  if (!runtime.Init(options)) {
    return 1;
  }

  h2d_overlap_sample_v1::AclStreamGuard stream;
  if (!stream.Create()) {
    return 1;
  }

  ge::Session session(runtime.GeOptions());
  if (!h2d_overlap_sample_v1::PrepareGraph(session, options, stream.Get(), true)) {
    return 1;
  }

  h2d_overlap_sample_v1::TensorResources resources;
  if (!resources.Init(options.dim)) {
    (void)h2d_overlap_sample_v1::RemoveGraph(session);
    return 1;
  }

  bool ok = true;
  for (uint32_t i = 0U; (i < options.iterations) && ok; ++i) {
    std::cout << "V1 RunGraphWithStreamAsync iteration " << i << "\n";
    ok = h2d_overlap_sample_v1::CheckGeStatus(
        session.RunGraphWithStreamAsync(h2d_overlap_sample_v1::kGraphId, stream.Get(),
                                        resources.MutableInputs(), resources.MutableOutputs()),
        "Session::RunGraphWithStreamAsync");
    if (ok) {
      ok = h2d_overlap_sample_v1::CheckAclStatus(aclrtSynchronizeStream(stream.Get()),
                                                 "aclrtSynchronizeStream");
    }
    if (ok) {
      ok = resources.VerifyDeviceOutput("V1 RunGraphWithStreamAsync output",
                                        h2d_overlap_sample_v1::GraphKind::kDefault);
    }
  }

  if (!h2d_overlap_sample_v1::RemoveGraph(session)) {
    ok = false;
  }

  if (ok) {
    std::cout << "input_h2d_overlap_rungraph_with_stream_async success\n";
    return 0;
  }
  std::cout << "input_h2d_overlap_rungraph_with_stream_async failed\n";
  return 1;
}
