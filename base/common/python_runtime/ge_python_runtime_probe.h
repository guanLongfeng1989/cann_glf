/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BASE_COMMON_PYTHON_RUNTIME_GE_PYTHON_RUNTIME_PROBE_H_
#define BASE_COMMON_PYTHON_RUNTIME_GE_PYTHON_RUNTIME_PROBE_H_

#include <string>

namespace ge {

struct GePythonProbeResult {
  std::string python_command;
  std::string python_tag;
  std::string version;
  std::string libpython_path;
};

class GePythonRuntimeProbe {
 public:
  // dlopen libpython when CPython symbols are not visible. Caller owns *handle for dlclose.
  static bool EnsureLibpythonLoaded(void **handle);
  static bool ProbeTargetRuntime(GePythonProbeResult &result);
};

}  // namespace ge

#endif  // BASE_COMMON_PYTHON_RUNTIME_GE_PYTHON_RUNTIME_PROBE_H_
