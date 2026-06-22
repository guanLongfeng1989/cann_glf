/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/python_runtime/ge_python_runtime_manager.h"

#include <dlfcn.h>

#include "common/python_runtime/ge_python_runtime_capi.h"
#include "common/python_runtime/ge_python_runtime_probe.h"
#include "framework/common/debug/ge_log.h"

namespace ge {

GePythonRuntimeManager &GePythonRuntimeManager::Instance() {
  static GePythonRuntimeManager instance;
  return instance;
}

void GePythonRuntimeManager::AttachExistingLocked() {
  manager_is_owner_ = false;
  const char *version =
      (GePythonRuntimeCApi::Py_GetVersion != nullptr) ? GePythonRuntimeCApi::Py_GetVersion() : "";
  GELOGI("[GePythonRuntime] Attach existing interpreter, version[%s], owner=0.", version);
}

Status GePythonRuntimeManager::EnsureReadyLocked() {
  if (ready_) {
    return SUCCESS;
  }
  if (!GePythonRuntimeCApi::Resolve()) {
    if (!GePythonRuntimeProbe::EnsureLibpythonLoaded(&libpython_handle_)) {
      GELOGE(FAILED, "[GePythonRuntime] Load libpython failed.");
      return FAILED;
    }
    if (!GePythonRuntimeCApi::Resolve()) {
      GELOGE(FAILED, "[GePythonRuntime] Resolve Python C API failed after loading libpython.");
      return FAILED;
    }
  }

  if ((GePythonRuntimeCApi::Py_IsInitialized != nullptr) && (GePythonRuntimeCApi::Py_IsInitialized() != 0)) {
    AttachExistingLocked();
    ready_ = true;
    return SUCCESS;
  }

  GePythonRuntimeCApi::Py_Initialize();
  if ((GePythonRuntimeCApi::PyEval_ThreadsInitialized != nullptr) &&
      (GePythonRuntimeCApi::PyEval_ThreadsInitialized() == 0) &&
      (GePythonRuntimeCApi::PyEval_InitThreads != nullptr)) {
    GePythonRuntimeCApi::PyEval_InitThreads();
  }
  manager_is_owner_ = true;
  ready_ = true;
  const char *version = GePythonRuntimeCApi::Py_GetVersion != nullptr ? GePythonRuntimeCApi::Py_GetVersion() : "";
  GELOGI("[GePythonRuntime] Initialize owned interpreter, version[%s].", version);
  return SUCCESS;
}

Status GePythonRuntimeManager::EnsureReady() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (process_shutdown_done_) {
    GELOGW("[GePythonRuntime] Skip EnsureReady because process shutdown already done.");
    return FAILED;
  }
  return EnsureReadyLocked();
}

Status GePythonRuntimeManager::FinalizeOwnedInterpreterLocked() {
  if (!manager_is_owner_) {
    GELOGI("[GePythonRuntime] Skip finalize because manager is not interpreter owner.");
    return SUCCESS;
  }
  if ((GePythonRuntimeCApi::Py_IsInitialized == nullptr) || (GePythonRuntimeCApi::Py_IsInitialized() == 0)) {
    GELOGI("[GePythonRuntime] Skip finalize because interpreter is not initialized.");
    return SUCCESS;
  }
  GePythonRuntimeCApi::Py_Finalize();
  if (libpython_handle_ != nullptr) {
    if (dlclose(libpython_handle_) != 0) {
      GELOGW("[GePythonRuntime] dlclose libpython failed: %s.", dlerror());
    }
    libpython_handle_ = nullptr;
  }
  ready_ = false;
  manager_is_owner_ = false;
  GELOGI("[GePythonRuntime] Finalize owned interpreter done.");
  return SUCCESS;
}

Status GePythonRuntimeManager::ShutdownProcess() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (process_shutdown_done_) {
    GELOGI("[GePythonRuntime] Process shutdown already done, skip.");
    return SUCCESS;
  }
  process_shutdown_done_ = true;
  return FinalizeOwnedInterpreterLocked();
}

}  // namespace ge
