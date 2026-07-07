#include <iostream>
#include <string>
#include <vector>
#include "add_custom.h"
#include "graph.h"
#include "ops_proto_legacy.h"
#include "tensor.h"
#include "types.h"

using ge::Operator;

namespace ge {
bool GenGraph(Graph &graph) {
  const std::vector<int64_t> shape_data = {-1, -1};
  TensorDesc desc_data(Shape(shape_data), FORMAT_ND, DT_FLOAT);

  auto data_x = op::Data("data_x");
  data_x.set_attr_index(0);
  data_x.update_input_desc_x(desc_data);
  data_x.update_output_desc_y(desc_data);

  auto data_y = op::Data("data_y");
  data_y.set_attr_index(1);
  data_y.update_input_desc_x(desc_data);
  data_y.update_output_desc_y(desc_data);

  auto add1 = op::AddCustom("add1").set_input_x1(data_x).set_input_x2(data_y);

  std::vector<Operator> inputs{data_x, data_y};
  std::vector<Operator> outputs{add1};

  graph.SetInputs(inputs).SetOutputs(outputs);
  return graph.SaveToFile("./dynamic_add_custom.air");
}
}

int main(int argc, char *argv[]) {
  std::cout << "========== Test Start ==========" << std::endl;
  ge::Graph graph("DynamicShapeCustomOpGraph");
  if (ge::GenGraph(graph) != ge::GRAPH_SUCCESS) {
    std::cout << "========== Generate Graph Failed! ==========" << std::endl;
    return -1;
  }
  std::cout << "========== Generate Graph Success! ==========" << std::endl;
  return 0;
}
