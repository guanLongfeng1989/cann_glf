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

#include "rtc_kernel_loader.h"

namespace {
constexpr const char *kKernelName = "add_custom";

RtcKernelLoader g_kernel_loader;
}  // namespace

extern "C" int GetAddCustomFuncHandle(const char *source_path, void **func_handle) {
  if ((source_path == nullptr) || (func_handle == nullptr)) {
    return -1;
  }

  const bool was_loaded = g_kernel_loader.IsLoaded();
  const ge::graphStatus status = g_kernel_loader.LoadFromPath(kKernelName, source_path);
  if (status != ge::GRAPH_SUCCESS) {
    std::cerr << "[PythonCustomOp] failed to load kernel source=" << source_path << ", kernel=" << kKernelName
              << std::endl;
    return static_cast<int>(status);
  }

  *func_handle = reinterpret_cast<void *>(g_kernel_loader.GetFuncHandle());
  if (*func_handle == nullptr) {
    std::cerr << "[PythonCustomOp] kernel func handle is null, source=" << source_path << ", kernel=" << kKernelName
              << std::endl;
    return -1;
  }

  if (!was_loaded) {
    std::cout << "[PythonCustomOp] loaded kernel source=" << source_path << ", kernel=" << kKernelName << std::endl;
  }
  return 0;
}

extern "C" void UnloadAddCustomKernel() {
  g_kernel_loader.Unload();
}
