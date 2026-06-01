/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_COMPILER_GRAPH_FUSION_PASS_PYTHON_PASS_EMBEDDED_PYTHON_H_
#define GE_COMPILER_GRAPH_FUSION_PASS_PYTHON_PASS_EMBEDDED_PYTHON_H_

#include <dlfcn.h>

#include <string>

#include "framework/common/debug/ge_log.h"
#include "python_pass_artifact_selector.h"

namespace ge {
namespace fusion {
namespace python_pass_embedded_python {

constexpr const char *kPyIsInitializedSymbol = "Py_IsInitialized";
constexpr const char *kPyGetVersionSymbol = "Py_GetVersion";
constexpr const char *kPyGILStateEnsureSymbol = "PyGILState_Ensure";
constexpr const char *kPyGILStateReleaseSymbol = "PyGILState_Release";
constexpr const char *kPyImportAddModuleSymbol = "PyImport_AddModule";
constexpr const char *kPyModuleGetDictSymbol = "PyModule_GetDict";
constexpr const char *kPyRunStringSymbol = "PyRun_String";
constexpr const char *kPyUnicodeAsUTF8Symbol = "PyUnicode_AsUTF8";
constexpr const char *kPyDecRefSymbol = "Py_DecRef";
constexpr const char *kPyErrOccurredSymbol = "PyErr_Occurred";
constexpr const char *kPyErrFetchSymbol = "PyErr_Fetch";
constexpr const char *kPyObjectStrSymbol = "PyObject_Str";
constexpr int kPyEvalInput = 258;

struct InProcessPythonApi {
  using PyObjectPtr = void *;
  using PyGILStateEnsureFn = int (*)();
  using PyGILStateReleaseFn = void (*)(int);
  using PyImportAddModuleFn = PyObjectPtr (*)(const char *);
  using PyModuleGetDictFn = PyObjectPtr (*)(PyObjectPtr);
  using PyRunStringFn = PyObjectPtr (*)(const char *, int, PyObjectPtr, PyObjectPtr);
  using PyUnicodeAsUTF8Fn = const char *(*)(PyObjectPtr);
  using PyDecRefFn = void (*)(PyObjectPtr);
  using PyErrOccurredFn = int (*)();
  using PyErrFetchFn = void (*)(PyObjectPtr *, PyObjectPtr *, PyObjectPtr *);
  using PyObjectStrFn = PyObjectPtr (*)(PyObjectPtr);

  PyGILStateEnsureFn gil_ensure{nullptr};
  PyGILStateReleaseFn gil_release{nullptr};
  PyImportAddModuleFn import_add_module{nullptr};
  PyModuleGetDictFn module_get_dict{nullptr};
  PyRunStringFn run_string{nullptr};
  PyUnicodeAsUTF8Fn unicode_as_utf8{nullptr};
  PyDecRefFn dec_ref{nullptr};
  PyErrOccurredFn err_occurred{nullptr};
  PyErrFetchFn err_fetch{nullptr};
  PyObjectStrFn object_str{nullptr};

  bool Resolve() {
    gil_ensure = reinterpret_cast<PyGILStateEnsureFn>(dlsym(RTLD_DEFAULT, kPyGILStateEnsureSymbol));
    gil_release = reinterpret_cast<PyGILStateReleaseFn>(dlsym(RTLD_DEFAULT, kPyGILStateReleaseSymbol));
    import_add_module = reinterpret_cast<PyImportAddModuleFn>(dlsym(RTLD_DEFAULT, kPyImportAddModuleSymbol));
    module_get_dict = reinterpret_cast<PyModuleGetDictFn>(dlsym(RTLD_DEFAULT, kPyModuleGetDictSymbol));
    run_string = reinterpret_cast<PyRunStringFn>(dlsym(RTLD_DEFAULT, kPyRunStringSymbol));
    unicode_as_utf8 = reinterpret_cast<PyUnicodeAsUTF8Fn>(dlsym(RTLD_DEFAULT, kPyUnicodeAsUTF8Symbol));
    dec_ref = reinterpret_cast<PyDecRefFn>(dlsym(RTLD_DEFAULT, kPyDecRefSymbol));
    err_occurred = reinterpret_cast<PyErrOccurredFn>(dlsym(RTLD_DEFAULT, kPyErrOccurredSymbol));
    err_fetch = reinterpret_cast<PyErrFetchFn>(dlsym(RTLD_DEFAULT, kPyErrFetchSymbol));
    object_str = reinterpret_cast<PyObjectStrFn>(dlsym(RTLD_DEFAULT, kPyObjectStrSymbol));
    return (gil_ensure != nullptr) && (gil_release != nullptr) && (import_add_module != nullptr) &&
           (module_get_dict != nullptr) && (run_string != nullptr) && (unicode_as_utf8 != nullptr) &&
           (dec_ref != nullptr) && (err_occurred != nullptr) && (err_fetch != nullptr) &&
           (object_str != nullptr);
  }

  std::string FormatActivePythonError() const {
    if ((err_occurred == nullptr) || (err_occurred() == 0)) {
      return "";
    }
    PyObjectPtr type = nullptr;
    PyObjectPtr value = nullptr;
    PyObjectPtr traceback = nullptr;
    err_fetch(&type, &value, &traceback);
    std::string message;
    if (value != nullptr) {
      PyObjectPtr value_str = object_str(value);
      if (value_str != nullptr) {
        const char *utf8 = unicode_as_utf8(value_str);
        if ((utf8 != nullptr) && (utf8[0] != '\0')) {
          message = utf8;
        }
        dec_ref(value_str);
      }
      dec_ref(value);
    }
    if (type != nullptr) {
      dec_ref(type);
    }
    if (traceback != nullptr) {
      dec_ref(traceback);
    }
    return message;
  }
};

struct PyGilGuard {
  explicit PyGilGuard(InProcessPythonApi &api) : api_(api), state_(api.gil_ensure()) {}
  ~PyGilGuard() {
    api_.gil_release(state_);
  }

  PyGilGuard(const PyGilGuard &) = delete;
  PyGilGuard &operator=(const PyGilGuard &) = delete;

  InProcessPythonApi &api_;
  int state_;
};

inline python_pass_artifact::PythonRuntimeKey ResolveLoadedPythonRuntimeKey() {
  using PyIsInitializedFn = int (*)();
  using PyGetVersionFn = const char *(*)();
  auto *py_is_initialized = reinterpret_cast<PyIsInitializedFn>(dlsym(RTLD_DEFAULT, kPyIsInitializedSymbol));
  auto *py_get_version = reinterpret_cast<PyGetVersionFn>(dlsym(RTLD_DEFAULT, kPyGetVersionSymbol));
  python_pass_artifact::PythonRuntimeKey runtime_key;
  runtime_key.has_python_symbols = (py_is_initialized != nullptr) && (py_get_version != nullptr);
  if (!runtime_key.has_python_symbols) {
    runtime_key.source = "unresolved(no loaded Py_* symbols)";
    return runtime_key;
  }
  runtime_key.source = "loaded Py_* symbols";
  runtime_key.is_initialized = (py_is_initialized() != 0);
  const char *version = py_get_version();
  runtime_key.version = (version == nullptr) ? "" : version;
  runtime_key.python_tag = python_pass_artifact::ParsePythonTag(version);
  return runtime_key;
}

// 进程内 fallback：仅在 libpython 已加载且解释器已初始化时可用。
// 全程只通过 dlsym 取 CPython C API 符号，不链接 libpython，不引入 Python.h；
// 真正版本敏感的 codegen 逻辑由进程内那个唯一解释器执行，版本/ABI 必然匹配。
inline bool RunEvalExpressionInProcess(const char *expression, std::string &result_utf8) {
  result_utf8.clear();
  InProcessPythonApi py_api;
  if (!py_api.Resolve()) {
    GELOGW("Skip in-process python eval: required libpython symbols are not resolvable.");
    return false;
  }

  const PyGilGuard gil_guard(py_api);
  InProcessPythonApi::PyObjectPtr main_module = py_api.import_add_module("__main__");
  InProcessPythonApi::PyObjectPtr globals =
      (main_module != nullptr) ? py_api.module_get_dict(main_module) : nullptr;
  InProcessPythonApi::PyObjectPtr result = (globals != nullptr)
      ? py_api.run_string(expression, kPyEvalInput, globals, globals)
      : nullptr;
  if (result == nullptr) {
    const auto error_message = py_api.FormatActivePythonError();
    if (error_message.empty()) {
      GELOGW("In-process python eval failed.");
    } else {
      GELOGW("In-process python eval failed: %s", error_message.c_str());
    }
    return false;
  }
  const char *utf8 = py_api.unicode_as_utf8(result);
  if ((utf8 == nullptr) || (utf8[0] == '\0')) {
    GELOGW("In-process python eval failed: result is empty.");
    py_api.dec_ref(result);
    return false;
  }
  result_utf8 = utf8;
  py_api.dec_ref(result);
  return true;
}

}  // namespace python_pass_embedded_python
}  // namespace fusion
}  // namespace ge

#endif  // GE_COMPILER_GRAPH_FUSION_PASS_PYTHON_PASS_EMBEDDED_PYTHON_H_
