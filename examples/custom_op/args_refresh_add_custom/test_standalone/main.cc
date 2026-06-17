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
#include <vector>
#include <cmath>
#include <fstream>
#include "acl/acl.h"

namespace {
constexpr int64_t kDim0 = 4096;
constexpr int64_t kDim1 = 4096;
constexpr int64_t kNumElements = kDim0 * kDim1;
constexpr size_t kDataSizeBytes = static_cast<size_t>(kNumElements) * sizeof(float);
constexpr uint32_t kBlockSize = 1024;
constexpr uint32_t kMaxBlocks = 65535;
constexpr const char *kKernelName = "add_custom";
}  // namespace

std::string GetNpubinPath() {
  const char *opp_path = std::getenv("ASCEND_CUSTOM_OPP_PATH");
  if (opp_path != nullptr) {
    std::string path = opp_path;
    size_t colon_pos = path.find(':');
    if (colon_pos != std::string::npos) {
      path = path.substr(0, colon_pos);
    }
    return path + "/op_graph/lib/linux/aarch64/add_custom.npubin";
  }
  return "add_custom.npubin";
}

int main() {
  std::cout << "=== Standalone Kernel Test ===" << std::endl;

  // 初始化 ACL
  aclError ret = aclInit(nullptr);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to init ACL, error: " << ret << std::endl;
    return 1;
  }

  // 自动检测可用设备
  int32_t device_id = -1;
  {
    const char *env_dev = std::getenv("ASCEND_DEVICE_ID");
    if (env_dev != nullptr) {
      device_id = std::atoi(env_dev);
    } else {
      uint32_t dev_count = 0;
      aclrtGetDeviceCount(&dev_count);
      for (uint32_t i = 0; i < dev_count; ++i) {
        if (aclrtSetDevice(static_cast<int32_t>(i)) == ACL_ERROR_NONE) {
          device_id = static_cast<int32_t>(i);
          aclrtResetDevice(static_cast<int32_t>(i));
          break;
        }
      }
    }
  }
  if (device_id < 0) {
    std::cerr << "No available NPU device found" << std::endl;
    aclFinalize();
    return 1;
  }
  std::cout << "[DEBUG] Using device_id=" << device_id << std::endl;

  ret = aclrtSetDevice(device_id);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to set device " << device_id << ", error: " << ret << std::endl;
    aclFinalize();
    return 1;
  }

  // 创建 stream
  aclrtStream stream = nullptr;
  ret = aclrtCreateStream(&stream);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to create stream, error: " << ret << std::endl;
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }
  std::cout << "[DEBUG] Created stream: " << stream << std::endl;

  // 加载 kernel
  std::string npubin_path = GetNpubinPath();
  std::ifstream file(npubin_path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    std::cerr << "Failed to open npubin file: " << npubin_path << std::endl;
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  std::streamsize size = file.tellg();
  file.seekg(0, std::ios::beg);

  std::vector<uint8_t> buffer(size);
  if (!file.read(reinterpret_cast<char *>(buffer.data()), size)) {
    std::cerr << "Failed to read npubin file: " << npubin_path << std::endl;
    file.close();
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }
  file.close();

  aclrtBinary binary = aclrtCreateBinary(buffer.data(), size);
  if (binary == nullptr) {
    std::cerr << "Failed to create binary" << std::endl;
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  aclrtBinHandle bin_handle = nullptr;
  ret = aclrtBinaryLoad(binary, &bin_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to load binary, error: " << ret << std::endl;
    aclrtDestroyBinary(binary);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }
  aclrtDestroyBinary(binary);

  aclrtFuncHandle func_handle = nullptr;
  ret = aclrtBinaryGetFunction(bin_handle, kKernelName, &func_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to get function: " << kKernelName << ", error: " << ret << std::endl;
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }
  std::cout << "[DEBUG] Kernel loaded successfully: " << kKernelName << " from " << npubin_path << std::endl;
  std::cout << "[DEBUG] bin_handle=" << bin_handle << " func_handle=" << func_handle << std::endl;

  // 分配设备内存
  void *x_ptr = nullptr;
  void *y_ptr = nullptr;
  void *z_ptr = nullptr;

  ret = aclrtMalloc(&x_ptr, kDataSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to allocate x memory, error: " << ret << std::endl;
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  ret = aclrtMalloc(&y_ptr, kDataSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to allocate y memory, error: " << ret << std::endl;
    aclrtFree(x_ptr);
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  ret = aclrtMalloc(&z_ptr, kDataSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to allocate z memory, error: " << ret << std::endl;
    aclrtFree(y_ptr);
    aclrtFree(x_ptr);
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  std::cout << "[DEBUG] Allocated device memory: x=" << x_ptr << " y=" << y_ptr << " z=" << z_ptr << std::endl;

  // 准备 host 数据
  std::vector<float> host_x(kNumElements);
  std::vector<float> host_y(kNumElements);
  std::vector<float> host_z(kNumElements);

  for (int i = 0; i < kNumElements; ++i) {
    host_x[i] = static_cast<float>(i % 100) / 100.0f;
    host_y[i] = static_cast<float>((i + 50) % 100) / 100.0f;
  }

  // 拷贝数据到设备
  ret = aclrtMemcpy(x_ptr, kDataSizeBytes, host_x.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to copy x to device, error: " << ret << std::endl;
    aclrtFree(z_ptr);
    aclrtFree(y_ptr);
    aclrtFree(x_ptr);
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  ret = aclrtMemcpy(y_ptr, kDataSizeBytes, host_y.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to copy y to device, error: " << ret << std::endl;
    aclrtFree(z_ptr);
    aclrtFree(y_ptr);
    aclrtFree(x_ptr);
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  std::cout << "[DEBUG] Copied input data to device" << std::endl;

  // 计算 num_blocks
  const uint32_t num_blocks = std::min((static_cast<uint32_t>(kNumElements) + kBlockSize - 1) / kBlockSize, kMaxBlocks);
  std::cout << "[DEBUG] Launching kernel with num_blocks=" << num_blocks << std::endl;

  // 准备 args
  struct __attribute__((packed)) AddArgs {
    const void *x_ptr __attribute__((aligned(8)));
    const void *y_ptr __attribute__((aligned(8)));
    void *z_ptr __attribute__((aligned(8)));
  };

  AddArgs args = {x_ptr, y_ptr, z_ptr};
  std::cout << "[DEBUG] Args: x=" << x_ptr << " y=" << y_ptr << " z=" << z_ptr << std::endl;

  // 分配 device args 并拷贝
  void *dev_args = nullptr;
  ret = aclrtMalloc(&dev_args, sizeof(args), ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to allocate dev_args, error: " << ret << std::endl;
    aclrtFree(z_ptr);
    aclrtFree(y_ptr);
    aclrtFree(x_ptr);
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  ret = aclrtMemcpy(dev_args, sizeof(args), &args, sizeof(args), ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to copy args to device, error: " << ret << std::endl;
    aclrtFree(dev_args);
    aclrtFree(z_ptr);
    aclrtFree(y_ptr);
    aclrtFree(x_ptr);
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  // 启动 kernel
  ret = aclrtLaunchKernelV2(func_handle, num_blocks, dev_args, sizeof(args), nullptr, stream);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to launch kernel, error: " << ret << std::endl;
    aclrtFree(dev_args);
    aclrtFree(z_ptr);
    aclrtFree(y_ptr);
    aclrtFree(x_ptr);
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  std::cout << "[DEBUG] Kernel launched successfully" << std::endl;

  // 同步 stream
  ret = aclrtSynchronizeStream(stream);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to synchronize stream, error: " << ret << std::endl;
    aclrtFree(dev_args);
    aclrtFree(z_ptr);
    aclrtFree(y_ptr);
    aclrtFree(x_ptr);
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  std::cout << "[DEBUG] Stream synchronized" << std::endl;

  // 拷贝结果回 host
  ret = aclrtMemcpy(host_z.data(), kDataSizeBytes, z_ptr, kDataSizeBytes, ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to copy z from device, error: " << ret << std::endl;
    aclrtFree(dev_args);
    aclrtFree(z_ptr);
    aclrtFree(y_ptr);
    aclrtFree(x_ptr);
    aclrtBinaryUnLoad(bin_handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device_id);
    aclFinalize();
    return 1;
  }

  std::cout << "[DEBUG] Copied output data from device" << std::endl;

  // 验证结果
  int error_count = 0;
  float max_error = 0.0f;
  for (int i = 0; i < kNumElements; ++i) {
    float expected = host_x[i] + host_y[i];
    float error = std::abs(host_z[i] - expected);
    max_error = std::max(max_error, error);
    if (error > 1e-5f) {
      error_count++;
      if (error_count <= 10) {
        std::cerr << "[DEBUG] Error at [" << i << "]: expected=" << expected << ", got=" << host_z[i]
                  << ", error=" << error << std::endl;
      }
    }
  }

  if (error_count > 0) {
    std::cerr << "[ERROR] Precision check failed: " << error_count << " errors out of " << kNumElements
              << " elements, max_error=" << max_error << std::endl;
  } else {
    std::cout << "[INFO] Precision check passed, max_error=" << max_error << std::endl;
  }

  // 清理
  aclrtFree(dev_args);
  aclrtFree(z_ptr);
  aclrtFree(y_ptr);
  aclrtFree(x_ptr);
  aclrtBinaryUnLoad(bin_handle);
  aclrtDestroyStream(stream);
  aclrtResetDevice(device_id);
  aclFinalize();

  std::cout << "=== Test completed ===" << std::endl;
  return error_count > 0 ? 1 : 0;
}
