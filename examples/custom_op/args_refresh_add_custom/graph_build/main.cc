/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <map>
#include <memory>
#include <vector>

#include "ge/ge_api.h"
#include "graph.h"
#include "ops_proto_legacy.h"
#include "tensor.h"
#include "types.h"
#include "add_custom.h"

using ge::Operator;

namespace ge {
bool GenGraph(Graph &graph) {
  TensorDesc input_desc(Shape({4096, 4096}), FORMAT_ND, DT_FLOAT);

  auto data_x = op::Data("data_x");
  data_x.update_input_desc_x(input_desc);
  data_x.update_output_desc_y(input_desc);
  auto data_y = op::Data("data_y");
  data_y.update_input_desc_x(input_desc);
  data_y.update_output_desc_y(input_desc);

  auto add = op::AddRefreshOp("add_refresh").set_input_x(data_x).set_input_y(data_y);

  std::vector<Operator> inputs = {data_x, data_y};
  std::vector<Operator> outputs = {add};

  graph.SetInputs(inputs).SetOutputs(outputs);
  return graph.SaveToFile("./single_add.air");
}
}  // namespace ge

int main(int argc, char *argv[]) {
  std::cout << "========== Test Start ==========" << std::endl;
  ge::Graph graph1("add_refresh_graph");
  const bool ret = ge::GenGraph(graph1);
  if (ret == ge::GRAPH_SUCCESS) {
    std::cout << "========== Generate Graph1 Success! ==========" << std::endl;
    return 0;
  }
  std::cout << "========== Generate Graph1 Failed! ==========" << std::endl;
  return -1;
}
