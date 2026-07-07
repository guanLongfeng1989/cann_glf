#include "acl/acl.h"
#include "ge/ge_api_v2.h"
#include "add_custom.h"
#include "graph.h"
#include "ops_proto_legacy.h"
#include "tensor.h"
#include "types.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <vector>

namespace {
constexpr int32_t kDeviceId = 0;
}

static ge::Graph BuildDynamicAddCustomGraph() {
  const std::vector<int64_t> shape_data = {-1, -1};
  ge::TensorDesc desc_data(ge::Shape(shape_data), ge::FORMAT_ND, ge::DT_FLOAT);

  auto data_x = ge::op::Data("data_x");
  data_x.set_attr_index(0);
  data_x.update_input_desc_x(desc_data);
  data_x.update_output_desc_y(desc_data);

  auto data_y = ge::op::Data("data_y");
  data_y.set_attr_index(1);
  data_y.update_input_desc_x(desc_data);
  data_y.update_output_desc_y(desc_data);

  auto add1 = ge::op::AddCustom("add1").set_input_x1(data_x).set_input_x2(data_y);

  std::vector<ge::Operator> inputs{data_x, data_y};
  std::vector<ge::Operator> outputs{add1};

  ge::Graph graph("DynamicAddCustomGraph");
  graph.SetInputs(inputs).SetOutputs(outputs);
  return graph;
}

static bool RunWithShape(ge::GeSession *session, uint32_t graph_id,
                         const std::vector<int64_t> &shape,
                         float fill_x, float fill_y, bool already_loaded) {
  size_t elem_count = 1;
  for (auto d : shape) {
    elem_count *= static_cast<size_t>(d);
  }
  size_t input_bytes = elem_count * sizeof(float);

  std::vector<float> host_x(elem_count, fill_x);
  std::vector<float> host_y(elem_count, fill_y);

  void *dev_x = nullptr;
  void *dev_y = nullptr;
  aclrtMalloc(&dev_x, input_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
  aclrtMalloc(&dev_y, input_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
  aclrtMemcpy(dev_x, input_bytes, host_x.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
  aclrtMemcpy(dev_y, input_bytes, host_y.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE);

  std::vector<gert::Tensor> inputs(2);
  inputs[0] = gert::Tensor(
      gert::StorageShape({shape[0], shape[1]}, {shape[0], shape[1]}),
      gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
      gert::kOnDeviceHbm, ge::DT_FLOAT, dev_x);
  inputs[1] = gert::Tensor(
      gert::StorageShape({shape[0], shape[1]}, {shape[0], shape[1]}),
      gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
      gert::kOnDeviceHbm, ge::DT_FLOAT, dev_y);

  std::vector<gert::Tensor> outputs;

  void *stream = nullptr;

  if (!already_loaded) {
    auto ret = session->LoadGraph(graph_id, {}, stream);
    if (ret != ge::SUCCESS) {
      std::cerr << "[ERROR] LoadGraph failed: " << static_cast<int>(ret) << std::endl;
      aclrtFree(dev_x);
      aclrtFree(dev_y);
      return false;
    }
  }

  auto ret = session->RunGraphWithStreamAsync(graph_id, stream, inputs, outputs);
  if (ret != ge::SUCCESS) {
    std::cerr << "[ERROR] RunGraphWithStreamAsync failed: " << static_cast<int>(ret) << std::endl;
    aclrtFree(dev_x);
    aclrtFree(dev_y);
    return false;
  }

  aclrtSynchronizeStream(stream);

  float expected = fill_x + fill_y;
  bool pass = true;

  if (!outputs.empty()) {
    size_t output_bytes = outputs[0].GetSize();
    size_t out_elem_count = output_bytes / sizeof(float);
    std::vector<float> host_output(out_elem_count);
    aclrtMemcpy(host_output.data(), output_bytes, outputs[0].GetAddr(), output_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    pass = std::fabs(host_output[0] - expected) < 1e-5f;

    std::cout << "[INFO]   shape=[";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i > 0) std::cout << ",";
      std::cout << shape[i];
    }
    std::cout << "], elements=" << elem_count
              << ", output[0]=" << host_output[0]
              << " (expected " << expected << ") "
              << (pass ? "PASS" : "FAIL") << std::endl;
  } else {
    std::cerr << "[ERROR] No outputs returned" << std::endl;
    pass = false;
  }

  aclrtFree(dev_x);
  aclrtFree(dev_y);
  return pass;
}

int main(int argc, char **argv) {
  std::cout << "[INFO] ========== Dynamic Shape Custom Op (GeSession) ==========" << std::endl;

  auto acl_ret = aclInit(nullptr);
  if (acl_ret != ACL_ERROR_NONE) {
    std::cerr << "[ERROR] aclInit failed" << std::endl;
    return 1;
  }
  auto ret = aclrtSetDevice(kDeviceId);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[ERROR] aclrtSetDevice failed" << std::endl;
    aclFinalize();
    return 1;
  }

  std::map<ge::AscendString, ge::AscendString> options;
  options.emplace(ge::OPTION_GRAPH_RUN_MODE, "1");
  auto ge_status = ge::GEInitializeV2(options);
  if (ge_status != ge::SUCCESS) {
    std::cerr << "[ERROR] GEInitializeV2 failed: " << static_cast<int>(ge_status) << std::endl;
    aclrtResetDevice(kDeviceId);
    aclFinalize();
    return 1;
  }

  auto session = std::make_unique<ge::GeSession>(options);
  auto graph = BuildDynamicAddCustomGraph();

  uint32_t graph_id = 1;
  auto status = session->AddGraph(graph_id, graph);
  if (status != ge::SUCCESS) {
    std::cerr << "[ERROR] AddGraph failed: " << static_cast<int>(status) << std::endl;
    return 1;
  }

  status = session->CompileGraph(graph_id);
  if (status != ge::SUCCESS) {
    std::cerr << "[ERROR] CompileGraph failed: " << static_cast<int>(status) << std::endl;
    return 1;
  }
  std::cout << "[INFO] Dynamic shape graph compiled successfully" << std::endl;

  bool all_pass = true;

  std::cout << "[INFO] --- Execution 1: shape [8, 1024] ---" << std::endl;
  all_pass &= RunWithShape(session.get(), graph_id, {8, 1024}, 1.0f, 2.0f, false);

  std::cout << "[INFO] --- Execution 2: shape [4, 2048] ---" << std::endl;
  all_pass &= RunWithShape(session.get(), graph_id, {4, 2048}, 3.0f, 4.0f, true);

  std::cout << "[INFO] --- Execution 3: shape [16, 512] ---" << std::endl;
  all_pass &= RunWithShape(session.get(), graph_id, {16, 512}, 5.0f, 6.0f, true);

  std::cout << "[INFO] ========== Results ==========" << std::endl;
  if (all_pass) {
    std::cout << "[INFO] SUCCESS: All executions with different dynamic shapes passed!" << std::endl;
  } else {
    std::cout << "[ERROR] FAILURE: Some executions failed." << std::endl;
  }

  session.reset();
  ge::GEFinalizeV2();
  aclrtResetDevice(kDeviceId);
  aclFinalize();

  return all_pass ? 0 : 1;
}
