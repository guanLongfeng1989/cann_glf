#include "acl/acl.h"
#include "acl/acl_mdl.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
constexpr int32_t kDeviceId = 0;
}

static bool RunWithShape(uint32_t model_id, const std::vector<int64_t> &shape, float fill_x, float fill_y) {
  size_t elem_count = 1;
  for (auto d : shape) {
    elem_count *= static_cast<size_t>(d);
  }
  size_t input_bytes = elem_count * sizeof(float);

  aclmdlDataset *input_dataset = aclmdlCreateDataset();
  std::vector<void *> input_dev_ptrs;
  for (size_t i = 0; i < 2; ++i) {
    void *dev_ptr = nullptr;
    aclrtMalloc(&dev_ptr, input_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    std::vector<float> host_data(elem_count, (i == 0) ? fill_x : fill_y);
    aclrtMemcpy(dev_ptr, input_bytes, host_data.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclDataBuffer *buf = aclCreateDataBuffer(dev_ptr, input_bytes);
    aclmdlAddDatasetBuffer(input_dataset, buf);
    input_dev_ptrs.push_back(dev_ptr);
  }

  aclmdlIODims dyn_dims{};
  dyn_dims.dimCount = shape.size();
  for (size_t i = 0; i < shape.size() && i < ACL_MAX_DIM_CNT; ++i) {
    dyn_dims.dims[i] = shape[i];
  }
  for (size_t i = 0; i < 2; ++i) {
    aclmdlSetInputDynamicDims(model_id, input_dataset, i, &dyn_dims);
  }

  size_t output_bytes = input_bytes;
  aclmdlDataset *output_dataset = aclmdlCreateDataset();
  std::vector<void *> output_dev_ptrs;
  void *dev_ptr = nullptr;
  aclrtMalloc(&dev_ptr, output_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
  aclDataBuffer *buf = aclCreateDataBuffer(dev_ptr, output_bytes);
  aclmdlAddDatasetBuffer(output_dataset, buf);
  output_dev_ptrs.push_back(dev_ptr);

  auto ret = aclmdlExecute(model_id, input_dataset, output_dataset);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[ERROR] aclmdlExecute failed: " << static_cast<int>(ret) << std::endl;
    return false;
  }

  std::vector<float> host_output(elem_count);
  aclDataBuffer *out_buf = aclmdlGetDatasetBuffer(output_dataset, 0);
  void *out_addr = aclGetDataBufferAddr(out_buf);
  aclrtMemcpy(host_output.data(), output_bytes, out_addr, output_bytes, ACL_MEMCPY_DEVICE_TO_HOST);

  float expected = fill_x + fill_y;
  bool pass = std::fabs(host_output[0] - expected) < 1e-5f;

  std::cout << "[INFO]   shape=[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) std::cout << ",";
    std::cout << shape[i];
  }
  std::cout << "], elements=" << elem_count
            << ", output[0]=" << host_output[0]
            << " (expected " << expected << ") "
            << (pass ? "PASS" : "FAIL") << std::endl;

  for (size_t i = 0; i < 2; ++i) {
    aclDataBuffer *b = aclmdlGetDatasetBuffer(input_dataset, i);
    aclDestroyDataBuffer(b);
    aclrtFree(input_dev_ptrs[i]);
  }
  aclDataBuffer *ob = aclmdlGetDatasetBuffer(output_dataset, 0);
  aclDestroyDataBuffer(ob);
  aclrtFree(output_dev_ptrs[0]);
  aclmdlDestroyDataset(input_dataset);
  aclmdlDestroyDataset(output_dataset);

  return pass;
}

int main(int argc, char **argv) {
  const char *om_path = "dynamic_add_custom.om";
  if (argc > 1) {
    om_path = argv[1];
  }

  std::cout << "[INFO] ========== Offline Dynamic Shape Custom Op Example ==========" << std::endl;

  auto ret = aclInit(nullptr);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[ERROR] aclInit failed: " << static_cast<int>(ret) << std::endl;
    return 1;
  }
  ret = aclrtSetDevice(kDeviceId);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[ERROR] aclrtSetDevice failed" << std::endl;
    aclFinalize();
    return 1;
  }

  uint32_t model_id = 0;
  ret = aclmdlLoadFromFile(om_path, &model_id);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[ERROR] aclmdlLoadFromFile failed: " << static_cast<int>(ret) << std::endl;
    aclrtResetDevice(kDeviceId);
    aclFinalize();
    return 1;
  }
  std::cout << "[INFO] Model loaded: " << om_path << ", modelId: " << model_id << std::endl;

  bool all_pass = true;

  std::cout << "[INFO] --- Execution 1: shape [8, 1024] ---" << std::endl;
  all_pass &= RunWithShape(model_id, {8, 1024}, 1.0f, 2.0f);

  std::cout << "[INFO] --- Execution 2: shape [4, 2048] ---" << std::endl;
  all_pass &= RunWithShape(model_id, {4, 2048}, 3.0f, 4.0f);

  std::cout << "[INFO] --- Execution 3: shape [16, 512] ---" << std::endl;
  all_pass &= RunWithShape(model_id, {16, 512}, 5.0f, 6.0f);

  std::cout << "[INFO] ========== Results ==========" << std::endl;
  if (all_pass) {
    std::cout << "[INFO] SUCCESS: All executions with different dynamic shapes passed!" << std::endl;
  } else {
    std::cout << "[ERROR] FAILURE: Some executions failed." << std::endl;
  }

  aclmdlUnload(model_id);
  aclrtResetDevice(kDeviceId);
  aclFinalize();

  return all_pass ? 0 : 1;
}
