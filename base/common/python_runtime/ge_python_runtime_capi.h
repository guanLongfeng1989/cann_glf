/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BASE_COMMON_PYTHON_RUNTIME_GE_PYTHON_RUNTIME_CAPI_H_
#define BASE_COMMON_PYTHON_RUNTIME_GE_PYTHON_RUNTIME_CAPI_H_

namespace ge {

class GePythonRuntimeCApi {
 public:
  using PyIsInitializedFn = int (*)();
  using PyInitializeFn = void (*)();
  using PyFinalizeFn = void (*)();
  using PyGetVersionFn = const char *(*)();
  using PyEvalInitThreadsFn = void (*)();
  using PyEvalThreadsInitializedFn = int (*)();

  static bool Resolve();
  static bool HasPythonSymbols();

  static PyIsInitializedFn Py_IsInitialized;
  static PyInitializeFn Py_Initialize;
  static PyFinalizeFn Py_Finalize;
  static PyGetVersionFn Py_GetVersion;
  static PyEvalInitThreadsFn PyEval_InitThreads;
  static PyEvalThreadsInitializedFn PyEval_ThreadsInitialized;

 private:
  static bool BindFromDefault(const char *symbol_name, void **func_out);
};

}  // namespace ge

#endif  // BASE_COMMON_PYTHON_RUNTIME_GE_PYTHON_RUNTIME_CAPI_H_
