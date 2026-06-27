/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "es_showcase.h"

#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "es_all_ops.h"
#include "ge/es_graph_builder.h"
#include "ge/ge_api.h"
#include "graph/utils/graph_utils_ex.h"
#include "utils.h"

using namespace ge;
using namespace ge::es;

namespace {
constexpr const char *kHostTensorAttr = "_host_tensor";
constexpr const char *kInputShape = "ge.inputShape";
constexpr const char *kInputShapeRange = "input_shape_range";
constexpr const char *kOptimizationSwitch = "ge.optimizationSwitch";

std::map<ge::AscendString, ge::AscendString> HostCpuShapeGraphOptions() {
  return {
      {ge::AscendString(kInputShape), ge::AscendString("data:-1,4;host_shape:4")},
      {ge::AscendString(kInputShapeRange), ge::AscendString("data:[1~8,4];host_shape:[4]")},
      {ge::AscendString(kOptimizationSwitch), ge::AscendString("HostShapeOptimizationPass:on")}};
}

EsTensorHolder BuildHostShapeChain(const std::unique_ptr<EsGraphBuilder> &builder, const EsTensorHolder &host_shape) {
  // host_shape 运行时由 Host 内存输入，作为 Host CPU 调度传播的 anchor。
  auto gather_indices = builder->CreateVector(std::vector<int64_t>{0, 1});
  auto gathered_dims = Gather(host_shape, gather_indices);

  // 对齐设计文档中的 Gather -> Unsqueeze -> Concat -> Reshape shape 链。
  auto front_dims = Unsqueeze(gathered_dims, std::vector<int64_t>{0});
  auto tail_dims = builder->CreateConst(std::vector<int64_t>{2, 1}, std::vector<int64_t>{1, 2});
  auto shape_rank2 = ConcatV2({front_dims, tail_dims}, builder->CreateScalar(static_cast<int64_t>(1)), 2);
  return Reshape(shape_rank2, builder->CreateVector(std::vector<int64_t>{-1}));
}
}  // namespace

namespace es_showcase {
int RunGraph(ge::Graph &graph, const std::vector<ge::Tensor> &inputs, const std::string &output_prefix) {
  ge::Utils::PrintTensorsToFile(inputs, "input");

  std::map<ge::AscendString, ge::AscendString> session_options;
  auto *session = new (std::nothrow) ge::Session(session_options);
  if (session == nullptr) {
    std::cout << "Global session not ready" << std::endl;
    return -1;
  }

  static uint32_t next_graph_id = 0U;
  const uint32_t graph_id = next_graph_id++;
  auto ret = session->AddGraph(graph_id, graph, HostCpuShapeGraphOptions());
  if (ret != ge::SUCCESS) {
    std::cout << "AddGraph failed, ret=" << ret << std::endl;
    delete session;
    return -1;
  }

  std::vector<ge::Tensor> outputs;
  ret = session->RunGraph(graph_id, inputs, outputs);
  if (ret != ge::SUCCESS) {
    std::cout << "RunGraph failed, ret=" << ret << std::endl;
    (void)session->RemoveGraph(graph_id);
    delete session;
    return -1;
  }

  (void)session->RemoveGraph(graph_id);
  ge::Utils::PrintTensorsToFile(outputs, output_prefix);
  delete session;
  return 0;
}

std::unique_ptr<ge::Graph> MakeHostCpuShapeGraphByEs() {
  auto builder = std::make_unique<EsGraphBuilder>("MakeHostCpuShapeGraph");

  // data 使用动态第一维，确保 HostcpuEngineUpdatePass 不因静态图直接跳过。
  auto data = builder->CreateInput(0, "data", ge::DT_FLOAT, ge::FORMAT_ND, {-1, 4});

  // host_shape 模拟前端对 shape / CPU placement 输入打标后的 Data 节点。
  auto host_shape = builder->CreateInput(1, "host_shape", ge::DT_INT64, ge::FORMAT_ND, {4});
  (void)host_shape.SetAttrForNode(kHostTensorAttr, true);

  auto target_shape = BuildHostShapeChain(builder, host_shape);
  auto reshaped = Reshape(data, target_shape);

  auto graph = builder->BuildAndReset({reshaped, target_shape});
  if (graph != nullptr) {
    const auto compute_graph = ge::GraphUtilsEx::GetComputeGraph(*graph);
    if (compute_graph != nullptr) {
      // ES 构图中的 -1 shape 不一定会自动设置图级 unknown flag；HostcpuEngineUpdatePass
      // 通过该标志判断动态图，样例需显式设置以避免被误判为静态图跳过。
      compute_graph->SetGraphUnknownFlag(true);
    }
  }
  return graph;
}

void MakeHostCpuShapeGraphByEsAndDump() {
  std::unique_ptr<ge::Graph> graph = MakeHostCpuShapeGraphByEs();
  graph->DumpToFile(ge::Graph::DumpFormat::kOnnx, ge::AscendString("make_host_cpu_shape_graph"));
  graph->DumpToFile(ge::Graph::DumpFormat::kTxt, ge::AscendString("make_host_cpu_shape_graph"));
}

int MakeHostCpuShapeGraphByEsAndRun() {
  std::unique_ptr<ge::Graph> graph = MakeHostCpuShapeGraphByEs();

  std::vector<float> data(2U * 4U);
  for (size_t i = 0U; i < data.size(); ++i) {
    data[i] = static_cast<float>(i + 1U);
  }
  // Gather 前两维得到 [2, 2]，拼接尾部 [2, 1] 后得到目标 shape [2, 2, 2, 1]。
  std::vector<int64_t> host_shape = {2, 2, 2, 1};

  std::vector<ge::Tensor> inputs;
  inputs.push_back(*ge::Utils::StubTensor<float>(data, {2, 4}));
  inputs.push_back(*ge::Utils::StubTensor<int64_t>(host_shape, {4}));
  return RunGraph(*graph, inputs, "HostCpuShape");
}
}  // namespace es_showcase
