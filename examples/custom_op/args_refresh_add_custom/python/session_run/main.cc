/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <vector>

#include "add_custom.h"
#include "ge/ge_api.h"
#include "graph.h"
#include "ops_proto_legacy.h"
#include "tensor.h"
#include "types.h"

using ge::Operator;

namespace {
constexpr uint32_t kGraphId = 0U;
constexpr int64_t kNumElements = 1024;

void PrintShape(const std::vector<int64_t> &dims) {
  std::cout << "[";
  for (size_t i = 0U; i < dims.size(); ++i) {
    if (i != 0U) {
      std::cout << ", ";
    }
    std::cout << dims[i];
  }
  std::cout << "]";
}

std::unique_ptr<ge::Graph> BuildGraph() {
  ge::TensorDesc input_desc(ge::Shape({kNumElements}), ge::FORMAT_ND, ge::DT_FLOAT);

  auto data_x = ge::op::Data("data_x");
  data_x.update_input_desc_x(input_desc);
  data_x.update_output_desc_y(input_desc);

  auto data_y = ge::op::Data("data_y");
  data_y.update_input_desc_x(input_desc);
  data_y.update_output_desc_y(input_desc);

  auto add = ge::op::AddPythonCustomOp("add_python_custom");
  add.set_input_x(data_x).set_input_y(data_y);
  add.update_output_desc_z(input_desc);

  std::vector<Operator> inputs;
  inputs.emplace_back(data_x);
  inputs.emplace_back(data_y);
  std::vector<Operator> outputs;
  outputs.emplace_back(add);

  auto graph = std::make_unique<ge::Graph>("args_refresh_add_python_graph");
  graph->SetInputs(inputs).SetOutputs(outputs);
  return graph;
}

ge::Tensor BuildInputTensor(const std::vector<float> &data) {
  ge::TensorDesc input_desc(ge::Shape({kNumElements}), ge::FORMAT_ND, ge::DT_FLOAT);
  ge::Tensor input_tensor(input_desc);
  const auto *data_bytes = reinterpret_cast<const uint8_t *>(data.data());
  const size_t data_size = data.size() * sizeof(float);
  if (input_tensor.SetData(data_bytes, data_size) != ge::GRAPH_SUCCESS) {
    std::cerr << "SetData failed" << std::endl;
  }
  return input_tensor;
}

std::vector<float> BuildInputData(float start, float step) {
  std::vector<float> data;
  data.reserve(static_cast<size_t>(kNumElements));
  for (int64_t i = 0; i < kNumElements; ++i) {
    data.emplace_back(start + static_cast<float>(i) * step);
  }
  return data;
}

void PrintOutputTensor(const ge::Tensor &output_tensor) {
  const auto tensor_desc = output_tensor.GetTensorDesc();
  const auto shape = tensor_desc.GetShape();
  std::cout << "[Sample] output shape=";
  PrintShape(shape.GetDims());
  std::cout << ", dtype=" << tensor_desc.GetDataType() << ", format=" << tensor_desc.GetFormat()
            << ", size=" << output_tensor.GetSize() << std::endl;
}
}  // namespace

int main(int argc, char *argv[]) {
  (void)argc;
  (void)argv;

  std::map<ge::AscendString, ge::AscendString> options = {
      {"ge.exec.deviceId", "0"},
      {"ge.graphRunMode", "1"},
  };

  const auto init_ret = ge::GEInitialize(options);
  if (init_ret != ge::SUCCESS) {
    std::cerr << "GEInitialize failed, ret: " << init_ret << std::endl;
    return 1;
  }

  int ret_code = 0;
  {
    ge::Session session(options);
    auto graph = BuildGraph();
    if (graph == nullptr) {
      std::cerr << "BuildGraph failed" << std::endl;
      (void)ge::GEFinalize();
      return 1;
    }

    const auto add_graph_ret = session.AddGraph(kGraphId, *graph);
    if (add_graph_ret != ge::SUCCESS) {
      std::cerr << "AddGraph failed, ret: " << add_graph_ret << std::endl;
      ret_code = 1;
    } else {
      std::cout << "[Sample] graph added, graph_id=" << kGraphId << std::endl;
      std::vector<ge::Tensor> inputs{
          BuildInputTensor(BuildInputData(1.0F, 1.0F)),
          BuildInputTensor(BuildInputData(10.0F, 10.0F)),
      };
      std::vector<ge::Tensor> outputs;
      const auto run_ret = session.RunGraph(kGraphId, inputs, outputs);
      if (run_ret != ge::SUCCESS) {
        std::cerr << "RunGraph failed, ret: " << run_ret << std::endl;
        ret_code = 1;
      } else if (outputs.empty()) {
        std::cerr << "RunGraph success but outputs is empty" << std::endl;
        ret_code = 1;
      } else {
        std::cout << "[Sample] run_graph finished, outputs=" << outputs.size() << std::endl;
        PrintOutputTensor(outputs[0]);
      }
      (void)session.RemoveGraph(kGraphId);
    }
  }

  const auto finalize_ret = ge::GEFinalize();
  if (finalize_ret != ge::SUCCESS) {
    std::cerr << "GEFinalize failed, ret: " << finalize_ret << std::endl;
    return 1;
  }
  return ret_code;
}
