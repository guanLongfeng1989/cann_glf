/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <acl.h>
#include <sstream>
#include <unordered_map>
#include <chrono>
#include <atomic>
#include <iostream>
#include "tensor_utils.h"
#include "args_parser.h"

using namespace gerec;

void FreeHostTensors(std::vector<gert::Tensor> &tensors) {
  for (auto &t : tensors) {
    if (t.GetAddr()) {
      aclrtFreeHost(t.GetAddr());
    }
  }
}

ge::Status PrepareHostData(const Args &args, std::vector<gert::Tensor> &host_inputs,
    std::vector<gert::Tensor> &host_outputs) {
  for (size_t i = 0UL; i < args.input_shapes.size(); i++) {
    gert::Tensor tensor;
    if (ConstructHostTensor(args.input_shapes[i], tensor) != ge::SUCCESS) {
      std::cout << "Construct host tensor " << i << " failed" << std::endl;
      return ge::FAILED;
    }
    if (GenRandomDataForHostTensor(tensor) != ge::SUCCESS) {
      std::cout << "Generate random data for host tensor " << i << " failed" << std::endl;
      return ge::FAILED;
    }
    host_inputs.emplace_back(std::move(tensor));
  }
  for (size_t i = 0UL; i < args.output_shapes.size(); i++) {
    gert::Tensor tensor;
    if (ConstructHostTensor(args.output_shapes[i], tensor) != ge::SUCCESS) { 
      std::cout << "Construct host tensor " << i << " failed" << std::endl;
      return ge::FAILED;
    }
    host_outputs.emplace_back(std::move(tensor));
  }
  return ge::SUCCESS;
}

ge::Status RunInference(const Args &args) {
  ModelInference model_inference(args.model_path, args.model_type, args.device_id, args.rank_table);
  // 初始化GE资源
  if (model_inference.Init() != ge::SUCCESS) {
    std::cout << "Init ModelInference failed" << std::endl;
    return ge::FAILED;
  }
  // 编译模型
  if (model_inference.Compile() != ge::SUCCESS) {
    std::cout << "Compile Model failed" << std::endl;
    return ge::FAILED;
  }
  // 构造host输入输出
  std::vector<gert::Tensor> host_inputs;
  std::vector<gert::Tensor> host_outputs;
  if (PrepareHostData(args, host_inputs, host_outputs) != ge::SUCCESS) {
    FreeHostTensors(host_inputs);
    FreeHostTensors(host_outputs);
    return ge::FAILED;
  }
  // 编译执行
  PrintTensorData(host_inputs[0]);
  if (model_inference.RunGraph(host_inputs, host_outputs) != ge::SUCCESS) {
    std::cout << "Run Graph Async failed" << std::endl;
    return ge::FAILED;
  }
  PrintTensorData(host_outputs[0]);
  FreeHostTensors(host_inputs);
  FreeHostTensors(host_outputs);
  std::cout << "Run inferences success" << std::endl;
  return ge::SUCCESS;
}

int main(int argc, char *argv[]) {
  Args args;
  if (!ParseArgs(args, argc, argv)) {
    std::cout << "ERROR: invalid arguments" << std::endl;
    return EXIT_FAILURE;
  }
  if (args.help) {
    PrintHelpInfo();
    return EXIT_SUCCESS;
  }

  ge::Status status = RunInference(args);
  if (status != ge::SUCCESS) {
    std::cout << "RunInference failed" << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}