/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include "acl/acl.h"
#include "acl/acl_rt_compile.h"

namespace {
constexpr int64_t kDim0 = 4096;
constexpr int64_t kDim1 = 4096;
constexpr int64_t kNumElements = kDim0 * kDim1;
constexpr size_t kDataSizeBytes = static_cast<size_t>(kNumElements) * sizeof(float);
constexpr uint32_t kBlockSize = 1024;
constexpr uint32_t kMaxBlocks = 65535;
constexpr const char *kKernelName = "add_custom";
constexpr const char *kKernelSourceFile = "add_custom.asc";

struct __attribute__((packed)) AddArgs {
  const void *x_ptr __attribute__((aligned(8)));
  const void *y_ptr __attribute__((aligned(8)));
  void *z_ptr __attribute__((aligned(8)));
};

struct AclContext {
  int32_t device_id = -1;
  aclrtStream stream = nullptr;
  aclrtBinHandle bin_handle = nullptr;
  aclrtFuncHandle func_handle = nullptr;
  void *x_ptr = nullptr;
  void *y_ptr = nullptr;
  void *z_ptr = nullptr;
  void *dev_args = nullptr;

  ~AclContext() {
    if (dev_args != nullptr) {
      aclrtFree(dev_args);
    }
    if (z_ptr != nullptr) {
      aclrtFree(z_ptr);
    }
    if (y_ptr != nullptr) {
      aclrtFree(y_ptr);
    }
    if (x_ptr != nullptr) {
      aclrtFree(x_ptr);
    }
    if (bin_handle != nullptr) {
      aclrtBinaryUnLoad(bin_handle);
    }
    if (stream != nullptr) {
      aclrtDestroyStream(stream);
    }
    if (device_id >= 0) {
      aclrtResetDevice(device_id);
    }
    aclFinalize();
  }
};

std::string GetKernelSourcePath() {
  const char *opp_path = std::getenv("ASCEND_CUSTOM_OPP_PATH");
  if (opp_path != nullptr) {
    std::string path = opp_path;
    size_t colon_pos = path.find(':');
    if (colon_pos != std::string::npos) {
      path = path.substr(0, colon_pos);
    }
    return path + "/op_graph/lib/linux/aarch64/" + kKernelSourceFile;
  }
  return kKernelSourceFile;
}

std::string LoadTextFromFile(const std::string &file_path) {
  std::ifstream file(file_path, std::ios::in);
  if (!file) {
    return {};
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

int32_t DetectDevice() {
  const char *env_dev = std::getenv("ASCEND_DEVICE_ID");
  if (env_dev != nullptr) {
    return std::atoi(env_dev);
  }
  uint32_t dev_count = 0;
  aclrtGetDeviceCount(&dev_count);
  for (uint32_t i = 0; i < dev_count; ++i) {
    if (aclrtSetDevice(static_cast<int32_t>(i)) == ACL_ERROR_NONE) {
      aclrtResetDevice(static_cast<int32_t>(i));
      return static_cast<int32_t>(i);
    }
  }
  return -1;
}

bool InitAcl(AclContext &ctx) {
  if (aclInit(nullptr) != ACL_ERROR_NONE) {
    std::cerr << "Failed to init ACL" << std::endl;
    return false;
  }

  ctx.device_id = DetectDevice();
  if (ctx.device_id < 0) {
    std::cerr << "No available NPU device found" << std::endl;
    return false;
  }

  if (aclrtSetDevice(ctx.device_id) != ACL_ERROR_NONE) {
    std::cerr << "Failed to set device " << ctx.device_id << std::endl;
    return false;
  }

  if (aclrtCreateStream(&ctx.stream) != ACL_ERROR_NONE) {
    std::cerr << "Failed to create stream" << std::endl;
    return false;
  }

  return true;
}

bool CompileKernel(AclContext &ctx) {
  const auto source_path = GetKernelSourcePath();
  const auto source = LoadTextFromFile(source_path);
  if (source.empty()) {
    std::cerr << "Failed to load kernel source from: " << source_path << std::endl;
    return false;
  }

  aclrtcProg prog = nullptr;
  if (aclrtcCreateProg(&prog, source.c_str(), kKernelName, 0, nullptr, nullptr) != ACL_ERROR_NONE) {
    std::cerr << "aclrtcCreateProg failed" << std::endl;
    return false;
  }

  int64_t npu_arch = 0;
  aclError ret = aclrtGetDeviceInfo(ctx.device_id, ACL_DEV_ATTR_NPU_ARCH, &npu_arch);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to get NPU arch, error: " << ret << ", using default dav-2201" << std::endl;
    npu_arch = 2201;
  }

  const std::string compile_option = "--npu-arch=dav-" + std::to_string(npu_arch);
  const char *options[] = {compile_option.c_str()};
  ret = aclrtcCompileProg(prog, 1, options);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtcCompileProg failed, error: " << ret << std::endl;
    aclrtcDestroyProg(&prog);
    return false;
  }

  size_t bin_size = 0;
  ret = aclrtcGetBinDataSize(prog, &bin_size);
  if (ret != ACL_ERROR_NONE) {
    aclrtcDestroyProg(&prog);
    return false;
  }

  std::vector<char> bin_data(bin_size);
  ret = aclrtcGetBinData(prog, bin_data.data());
  aclrtcDestroyProg(&prog);
  if (ret != ACL_ERROR_NONE) {
    return false;
  }

  aclrtBinaryLoadOption binary_load_option;
  aclrtBinaryLoadOptions binary_load_options;
  binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
  binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
  binary_load_options.numOpt = 1;
  binary_load_options.options = &binary_load_option;

  ret = aclrtBinaryLoadFromData(bin_data.data(), bin_size, &binary_load_options, &ctx.bin_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtBinaryLoadFromData failed, error: " << ret << std::endl;
    return false;
  }

  ret = aclrtBinaryGetFunction(ctx.bin_handle, kKernelName, &ctx.func_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "aclrtBinaryGetFunction failed, error: " << ret << std::endl;
    return false;
  }

  return true;
}

bool AllocateMemory(AclContext &ctx) {
  if (aclrtMalloc(&ctx.x_ptr, kDataSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE ||
      aclrtMalloc(&ctx.y_ptr, kDataSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE ||
      aclrtMalloc(&ctx.z_ptr, kDataSizeBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE ||
      aclrtMalloc(&ctx.dev_args, sizeof(AddArgs), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_ERROR_NONE) {
    std::cerr << "Failed to allocate device memory" << std::endl;
    return false;
  }
  return true;
}

bool VerifyResult(const std::vector<float> &host_x, const std::vector<float> &host_y,
                  const std::vector<float> &host_z) {
  int error_count = 0;
  float max_error = 0.0f;
  for (int i = 0; i < kNumElements; ++i) {
    float expected = host_x[i] + host_y[i];
    float error = std::abs(host_z[i] - expected);
    max_error = std::max(max_error, error);
    if (error > 1e-5f) {
      error_count++;
      if (error_count <= 10) {
        std::cerr << "[DEBUG] Error at [" << i << "]: expected=" << expected << ", got=" << host_z[i] << std::endl;
      }
    }
  }

  if (error_count > 0) {
    std::cerr << "[ERROR] Precision check failed: " << error_count << " errors out of " << kNumElements
              << " elements, max_error=" << max_error << std::endl;
    return false;
  }
  std::cout << "[INFO] Precision check passed, max_error=" << max_error << std::endl;
  return true;
}
}  // namespace

int main() {
  std::cout << "=== Standalone Kernel Test ===" << std::endl;

  AclContext ctx;
  if (!InitAcl(ctx) || !CompileKernel(ctx) || !AllocateMemory(ctx)) {
    return 1;
  }

  std::vector<float> host_x(kNumElements);
  std::vector<float> host_y(kNumElements);
  std::vector<float> host_z(kNumElements);

  for (int i = 0; i < kNumElements; ++i) {
    host_x[i] = static_cast<float>(i % 100) / 100.0f;
    host_y[i] = static_cast<float>((i + 50) % 100) / 100.0f;
  }

  if (aclrtMemcpy(ctx.x_ptr, kDataSizeBytes, host_x.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE) !=
          ACL_ERROR_NONE ||
      aclrtMemcpy(ctx.y_ptr, kDataSizeBytes, host_y.data(), kDataSizeBytes, ACL_MEMCPY_HOST_TO_DEVICE) !=
          ACL_ERROR_NONE) {
    std::cerr << "Failed to copy input data to device" << std::endl;
    return 1;
  }

  const uint32_t num_blocks = std::min((static_cast<uint32_t>(kNumElements) + kBlockSize - 1) / kBlockSize, kMaxBlocks);
  AddArgs args = {ctx.x_ptr, ctx.y_ptr, ctx.z_ptr};

  if (aclrtMemcpy(ctx.dev_args, sizeof(args), &args, sizeof(args), ACL_MEMCPY_HOST_TO_DEVICE) != ACL_ERROR_NONE) {
    std::cerr << "Failed to copy args to device" << std::endl;
    return 1;
  }

  aclError ret = aclrtLaunchKernelV2(ctx.func_handle, num_blocks, ctx.dev_args, sizeof(args), nullptr, ctx.stream);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "Failed to launch kernel, error: " << ret << std::endl;
    return 1;
  }

  if (aclrtSynchronizeStream(ctx.stream) != ACL_ERROR_NONE) {
    std::cerr << "Failed to synchronize stream" << std::endl;
    return 1;
  }

  if (aclrtMemcpy(host_z.data(), kDataSizeBytes, ctx.z_ptr, kDataSizeBytes, ACL_MEMCPY_DEVICE_TO_HOST) !=
      ACL_ERROR_NONE) {
    std::cerr << "Failed to copy output data from device" << std::endl;
    return 1;
  }

  bool success = VerifyResult(host_x, host_y, host_z);
  std::cout << "=== Test completed ===" << std::endl;
  return success ? 0 : 1;
}
