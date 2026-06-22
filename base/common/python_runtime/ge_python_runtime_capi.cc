/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/python_runtime/ge_python_runtime_capi.h"

#include <dlfcn.h>

namespace ge {
namespace {
constexpr const char *kPyIsInitializedSymbol = "Py_IsInitialized";
constexpr const char *kPyInitializeSymbol = "Py_Initialize";
constexpr const char *kPyFinalizeSymbol = "Py_Finalize";
constexpr const char *kPyGetVersionSymbol = "Py_GetVersion";
constexpr const char *kPyEvalInitThreadsSymbol = "PyEval_InitThreads";
constexpr const char *kPyEvalThreadsInitializedSymbol = "PyEval_ThreadsInitialized";
}  // namespace

GePythonRuntimeCApi::PyIsInitializedFn GePythonRuntimeCApi::Py_IsInitialized = nullptr;
GePythonRuntimeCApi::PyInitializeFn GePythonRuntimeCApi::Py_Initialize = nullptr;
GePythonRuntimeCApi::PyFinalizeFn GePythonRuntimeCApi::Py_Finalize = nullptr;
GePythonRuntimeCApi::PyGetVersionFn GePythonRuntimeCApi::Py_GetVersion = nullptr;
GePythonRuntimeCApi::PyEvalInitThreadsFn GePythonRuntimeCApi::PyEval_InitThreads = nullptr;
GePythonRuntimeCApi::PyEvalThreadsInitializedFn GePythonRuntimeCApi::PyEval_ThreadsInitialized = nullptr;

bool GePythonRuntimeCApi::BindFromDefault(const char *symbol_name, void **func_out) {
  if ((symbol_name == nullptr) || (func_out == nullptr)) {
    return false;
  }
  void *symbol = dlsym(RTLD_DEFAULT, symbol_name);
  if (symbol == nullptr) {
    return false;
  }
  *func_out = symbol;
  return true;
}

bool GePythonRuntimeCApi::HasPythonSymbols() {
  return (Py_IsInitialized != nullptr) && (Py_Initialize != nullptr) && (Py_Finalize != nullptr) &&
         (Py_GetVersion != nullptr);
}

bool GePythonRuntimeCApi::Resolve() {
  if (HasPythonSymbols()) {
    return true;
  }
  if (!BindFromDefault(kPyIsInitializedSymbol, reinterpret_cast<void **>(&Py_IsInitialized))) {
    return false;
  }
  if (!BindFromDefault(kPyInitializeSymbol, reinterpret_cast<void **>(&Py_Initialize))) {
    return false;
  }
  if (!BindFromDefault(kPyFinalizeSymbol, reinterpret_cast<void **>(&Py_Finalize))) {
    return false;
  }
  if (!BindFromDefault(kPyGetVersionSymbol, reinterpret_cast<void **>(&Py_GetVersion))) {
    return false;
  }
  (void)BindFromDefault(kPyEvalInitThreadsSymbol, reinterpret_cast<void **>(&PyEval_InitThreads));
  (void)BindFromDefault(kPyEvalThreadsInitializedSymbol, reinterpret_cast<void **>(&PyEval_ThreadsInitialized));
  return HasPythonSymbols();
}

}  // namespace ge
