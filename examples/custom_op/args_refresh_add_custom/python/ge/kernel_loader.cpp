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
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "acl/acl_rt.h"
#include "acl/acl_rt_compile.h"

namespace {
constexpr const char *kKernelName = "add_custom";

std::mutex g_mutex;
aclrtBinHandle g_bin_handle = nullptr;
aclrtFuncHandle g_func_handle = nullptr;
std::string g_loaded_source_path;

std::string LoadTextFromFile(const char *file_path) {
  std::ifstream file(file_path, std::ios::in);
  if (!file) {
    return {};
  }
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

std::string GetRtcCompileOption() {
  int32_t device_id = 0;
  aclError ret = aclrtGetDevice(&device_id);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[PythonCustomOp] aclrtGetDevice failed, ret=" << ret << ", using default dav-2201" << std::endl;
    return "--npu-arch=dav-2201";
  }

  int64_t npu_arch = 0;
  ret = aclrtGetDeviceInfo(device_id, ACL_DEV_ATTR_NPU_ARCH, &npu_arch);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[PythonCustomOp] aclrtGetDeviceInfo failed, ret=" << ret << ", using default dav-2201" << std::endl;
    return "--npu-arch=dav-2201";
  }
  return "--npu-arch=dav-" + std::to_string(npu_arch);
}

int CompileKernel(const std::string &source, std::vector<char> &bin_data) {
  aclrtcProg prog = nullptr;
  aclError ret = aclrtcCreateProg(&prog, source.c_str(), kKernelName, 0, nullptr, nullptr);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[PythonCustomOp] aclrtcCreateProg failed, ret=" << ret << std::endl;
    return static_cast<int>(ret);
  }

  const std::string compile_option = GetRtcCompileOption();
  const char *options[] = {compile_option.c_str()};
  ret = aclrtcCompileProg(prog, 1, options);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[PythonCustomOp] aclrtcCompileProg failed, ret=" << ret << ", option=" << compile_option << std::endl;
    (void)aclrtcDestroyProg(&prog);
    return static_cast<int>(ret);
  }

  size_t bin_size = 0U;
  ret = aclrtcGetBinDataSize(prog, &bin_size);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[PythonCustomOp] aclrtcGetBinDataSize failed, ret=" << ret << std::endl;
    (void)aclrtcDestroyProg(&prog);
    return static_cast<int>(ret);
  }

  bin_data.resize(bin_size);
  ret = aclrtcGetBinData(prog, bin_data.data());
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[PythonCustomOp] aclrtcGetBinData failed, ret=" << ret << std::endl;
    (void)aclrtcDestroyProg(&prog);
    return static_cast<int>(ret);
  }

  (void)aclrtcDestroyProg(&prog);
  std::cout << "[PythonCustomOp] aclrtc compiled kernel, option=" << compile_option << ", bin_size=" << bin_size
            << std::endl;
  return 0;
}

int LoadKernelBinary(const std::vector<char> &bin_data) {
  aclrtBinaryLoadOption binary_load_option;
  binary_load_option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
  binary_load_option.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;

  aclrtBinaryLoadOptions binary_load_options;
  binary_load_options.numOpt = 1;
  binary_load_options.options = &binary_load_option;

  aclError ret = aclrtBinaryLoadFromData(bin_data.data(), bin_data.size(), &binary_load_options, &g_bin_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[PythonCustomOp] aclrtBinaryLoadFromData failed, ret=" << ret << std::endl;
    return static_cast<int>(ret);
  }

  ret = aclrtBinaryGetFunction(g_bin_handle, kKernelName, &g_func_handle);
  if (ret != ACL_ERROR_NONE) {
    std::cerr << "[PythonCustomOp] aclrtBinaryGetFunction failed, ret=" << ret << std::endl;
    (void)aclrtBinaryUnLoad(g_bin_handle);
    g_bin_handle = nullptr;
    return static_cast<int>(ret);
  }
  return 0;
}
}  // namespace

extern "C" int GetAddCustomFuncHandle(const char *source_path, void **func_handle) {
  if ((source_path == nullptr) || (func_handle == nullptr)) {
    return -1;
  }

  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_func_handle != nullptr) {
    *func_handle = g_func_handle;
    return 0;
  }

  const std::string source = LoadTextFromFile(source_path);
  if (source.empty()) {
    std::cerr << "[PythonCustomOp] failed to load kernel source: " << source_path << std::endl;
    return -1;
  }

  std::vector<char> bin_data;
  int ret = CompileKernel(source, bin_data);
  if (ret != 0) {
    return ret;
  }

  ret = LoadKernelBinary(bin_data);
  if (ret != 0) {
    return ret;
  }

  g_loaded_source_path = source_path;
  *func_handle = g_func_handle;
  std::cout << "[PythonCustomOp] loaded kernel source=" << g_loaded_source_path << ", kernel=" << kKernelName
            << std::endl;
  return 0;
}

extern "C" void UnloadAddCustomKernel() {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_bin_handle != nullptr) {
    (void)aclrtBinaryUnLoad(g_bin_handle);
  }
  g_bin_handle = nullptr;
  g_func_handle = nullptr;
  g_loaded_source_path.clear();
}
