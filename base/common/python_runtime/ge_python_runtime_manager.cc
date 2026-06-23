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

#include <cstdio>
#include <dlfcn.h>
#include <string>

#include "framework/common/debug/ge_log.h"
#include "graph/utils/file_utils.h"

namespace ge {
namespace {
using PyIsInitializedFn = int (*)();
using PyInitializeFn = void (*)();
using PyFinalizeFn = void (*)();
using PyGetVersionFn = const char *(*)();
using PyEvalInitThreadsFn = void (*)();
using PyEvalThreadsInitializedFn = int (*)();
using PyEvalSaveThreadFn = void *(*)();
using PyEvalRestoreThreadFn = void (*)(void *);
using PyGILStateCheckFn = int (*)();

struct PythonCApi {
  PyIsInitializedFn py_is_initialized{nullptr};
  PyInitializeFn py_initialize{nullptr};
  PyFinalizeFn py_finalize{nullptr};
  PyGetVersionFn py_get_version{nullptr};
  PyEvalInitThreadsFn py_eval_init_threads{nullptr};
  PyEvalThreadsInitializedFn py_eval_threads_initialized{nullptr};
  PyEvalSaveThreadFn py_eval_save_thread{nullptr};
  PyEvalRestoreThreadFn py_eval_restore_thread{nullptr};
  PyGILStateCheckFn py_gil_state_check{nullptr};
};

struct PythonProbeResult {
  std::string python_command;
  std::string python_tag;
  std::string version;
  std::string libpython_path;
};

constexpr const char *kPyIsInitializedSymbol = "Py_IsInitialized";
constexpr const char *kPyInitializeSymbol = "Py_Initialize";
constexpr const char *kPyFinalizeSymbol = "Py_Finalize";
constexpr const char *kPyGetVersionSymbol = "Py_GetVersion";
constexpr const char *kPyEvalInitThreadsSymbol = "PyEval_InitThreads";
constexpr const char *kPyEvalThreadsInitializedSymbol = "PyEval_ThreadsInitialized";
constexpr const char *kPyEvalSaveThreadSymbol = "PyEval_SaveThread";
constexpr const char *kPyEvalRestoreThreadSymbol = "PyEval_RestoreThread";
constexpr const char *kPyGILStateCheckSymbol = "PyGILState_Check";
constexpr const char *kPythonRuntimeProbeScript =
    " -c \"import sys; print('cp%d%d' % sys.version_info[:2]); print(sys.version.split()[0])\" 2>/dev/null";
constexpr const char *kLibpythonProbeScript =
    " -c \"import os, sysconfig\n"
    "version = sysconfig.get_config_var('VERSION') or ''\n"
    "libdir = sysconfig.get_config_var('LIBDIR') or ''\n"
    "candidates = [sysconfig.get_config_var('LDLIBRARY'), sysconfig.get_config_var('INSTSONAME'), "
    "sysconfig.get_config_var('LIBRARY')]\n"
    "candidates.extend([('libpython%s.so.1.0' % version) if version else '', "
    "('libpython%s.so' % version) if version else ''])\n"
    "seen = []\n"
    "for item in candidates:\n"
    "    if item and item not in seen:\n"
    "        seen.append(item)\n"
    "for item in seen:\n"
    "    if '.so' not in item:\n"
    "        continue\n"
    "    path = os.path.join(libdir, item) if libdir else ''\n"
    "    if path and os.path.exists(path):\n"
    "        print(path)\n"
    "        break\" 2>/dev/null";
constexpr int kOpenFlags = RTLD_NOW | RTLD_GLOBAL;
constexpr int kMinSupportedPythonMajor = 3;
constexpr int kMinSupportedPythonMinor = 7;

PythonCApi g_python_api;

#define GE_BIND_PY_SYMBOL(func_field, py_symbol) \
  do { \
    resolved.func_field = reinterpret_cast<decltype(resolved.func_field)>(dlsym(handle, py_symbol)); \
    if (resolved.func_field == nullptr) { \
      GELOGW("[GePythonRuntime] Failed to dlsym python symbol[%s].", py_symbol); \
      return false; \
    } \
  } while (0)

bool ResolvePythonCApi(void *libpython_handle) {
  void *handle = (libpython_handle != nullptr) ? libpython_handle : RTLD_DEFAULT;
  PythonCApi resolved;
  GE_BIND_PY_SYMBOL(py_is_initialized, kPyIsInitializedSymbol);
  GE_BIND_PY_SYMBOL(py_initialize, kPyInitializeSymbol);
  GE_BIND_PY_SYMBOL(py_finalize, kPyFinalizeSymbol);
  GE_BIND_PY_SYMBOL(py_get_version, kPyGetVersionSymbol);
  GE_BIND_PY_SYMBOL(py_eval_init_threads, kPyEvalInitThreadsSymbol);
  GE_BIND_PY_SYMBOL(py_eval_threads_initialized, kPyEvalThreadsInitializedSymbol);
  GE_BIND_PY_SYMBOL(py_eval_save_thread, kPyEvalSaveThreadSymbol);
  GE_BIND_PY_SYMBOL(py_eval_restore_thread, kPyEvalRestoreThreadSymbol);
  GE_BIND_PY_SYMBOL(py_gil_state_check, kPyGILStateCheckSymbol);
  g_python_api = resolved;
  return true;
}

#undef GE_BIND_PY_SYMBOL

void ResetPythonCApi() {
  g_python_api = PythonCApi {};
}

std::string FirstLine(const std::string &text) {
  const auto pos = text.find('\n');
  if (pos == std::string::npos) {
    return text;
  }
  return text.substr(0U, pos);
}

std::string SecondLine(const std::string &text) {
  const auto first_newline = text.find('\n');
  if (first_newline == std::string::npos) {
    return "";
  }
  const auto start = first_newline + 1U;
  const auto second_newline = text.find('\n', start);
  if (second_newline == std::string::npos) {
    return text.substr(start);
  }
  return text.substr(start, second_newline - start);
}

bool ReadCommandOutput(const std::string &command, std::string &output) {
  FILE *fp = popen(command.c_str(), "r");
  if (fp == nullptr) {
    return false;
  }
  char buffer[256] = {0};
  while (fgets(buffer, sizeof(buffer), fp) != nullptr) {
    output += buffer;
  }
  const auto ret = pclose(fp);
  return (ret == 0) && (!output.empty());
}

bool IsSupportedPythonVersion(const std::string &version) {
  if (version.empty()) {
    return false;
  }
  int major = 0;
  int minor = 0;
  if (std::sscanf(version.c_str(), "%d.%d", &major, &minor) < 2) {
    return false;
  }
  return (major == kMinSupportedPythonMajor) && (minor >= kMinSupportedPythonMinor);
}

bool ProbePythonRuntimeFromCommand(const char *python_command, PythonProbeResult &result) {
  if ((python_command == nullptr) || (python_command[0] == '\0')) {
    return false;
  }
  std::string output;
  if (!ReadCommandOutput(std::string(python_command) + kPythonRuntimeProbeScript, output)) {
    return false;
  }
  const auto python_tag = FirstLine(output);
  if (python_tag.empty()) {
    return false;
  }
  result.python_command = python_command;
  result.python_tag = python_tag;
  result.version = SecondLine(output);
  return true;
}

std::string ResolveLibpythonPathFromCommand(const std::string &python_command) {
  if (python_command.empty()) {
    return "";
  }
  std::string output;
  if (!ReadCommandOutput(python_command + kLibpythonProbeScript, output)) {
    return "";
  }
  const auto libpython_path = FirstLine(output);
  if (libpython_path.empty()) {
    return "";
  }
  const auto real_path = RealPath(libpython_path.c_str());
  return real_path.empty() ? libpython_path : real_path;
}

bool ProbeRuntimeCandidate(const char *candidate, PythonProbeResult &probed) {
  if (!ProbePythonRuntimeFromCommand(candidate, probed)) {
    return false;
  }
  if (!IsSupportedPythonVersion(probed.version)) {
    GELOGW("[GePythonRuntime] Skip python command[%s] because version[%s] is unsupported, require Python >= 3.7.",
           probed.python_command.c_str(), probed.version.c_str());
    return false;
  }
  probed.libpython_path = ResolveLibpythonPathFromCommand(probed.python_command);
  if (probed.libpython_path.empty()) {
    GELOGW("[GePythonRuntime] Skip python command[%s] because libpython path is unresolved.",
           probed.python_command.c_str());
    return false;
  }
  return true;
}

bool EnsureLibpythonLoaded(void **handle) {
  if (handle == nullptr) {
    return false;
  }
  if (*handle != nullptr) {
    return true;
  }

  bool has_probe_result = false;
  for (const char *candidate : {"python3", "python"}) {
    PythonProbeResult probe_result;
    if (!ProbeRuntimeCandidate(candidate, probe_result)) {
      continue;
    }
    has_probe_result = true;
    void *opened_handle = dlopen(probe_result.libpython_path.c_str(), kOpenFlags);
    if (opened_handle == nullptr) {
      const char *open_error = dlerror();
      GELOGW("[GePythonRuntime] dlopen libpython[%s] failed: %s, try next candidate.",
             probe_result.libpython_path.c_str(), open_error == nullptr ? "" : open_error);
      continue;
    }
    *handle = opened_handle;
    GELOGI("[GePythonRuntime] Loaded libpython[%s] for python tag[%s].", probe_result.libpython_path.c_str(),
           probe_result.python_tag.c_str());
    return true;
  }

  if (!has_probe_result) {
    GELOGE(FAILED, "[GePythonRuntime] Probe target python runtime failed.");
    return false;
  }
  GELOGE(FAILED, "[GePythonRuntime] Load libpython failed for all probed python runtime candidates.");
  return false;
}
}  // namespace

GePythonRuntimeManager &GePythonRuntimeManager::Instance() {
  static GePythonRuntimeManager instance;
  return instance;
}

void GePythonRuntimeManager::AttachExistingLocked() {
  manager_is_owner_ = false;
  const char *version = (g_python_api.py_get_version != nullptr) ? g_python_api.py_get_version() : "";
  GELOGI("[GePythonRuntime] Attach existing interpreter, version[%s], owner=0.", version);
}

Status GePythonRuntimeManager::EnsureReadyLocked() {
  if (ready_) {
    return SUCCESS;
  }
  if (!ResolvePythonCApi(nullptr)) {
    if (!EnsureLibpythonLoaded(&libpython_handle_)) {
      GELOGE(FAILED, "[GePythonRuntime] Load libpython failed.");
      return FAILED;
    }
    if (!ResolvePythonCApi(libpython_handle_)) {
      GELOGE(FAILED, "[GePythonRuntime] Resolve Python C API failed after loading libpython.");
      return FAILED;
    }
  }

  if (g_python_api.py_is_initialized() != 0) {
    AttachExistingLocked();
    ready_ = true;
    return SUCCESS;
  }

  g_python_api.py_initialize();
  if ((g_python_api.py_eval_threads_initialized != nullptr) &&
      (g_python_api.py_eval_threads_initialized() == 0) &&
      (g_python_api.py_eval_init_threads != nullptr)) {
    g_python_api.py_eval_init_threads();
  }
  ReleaseInitThreadGilLocked();
  manager_is_owner_ = true;
  ready_ = true;
  const char *version = g_python_api.py_get_version != nullptr ? g_python_api.py_get_version() : "";
  GELOGI("[GePythonRuntime] Initialize owned interpreter, version[%s].", version);
  return SUCCESS;
}

Status GePythonRuntimeManager::EnsureReady() {
  std::lock_guard<std::mutex> lock(mutex_);
  return EnsureReadyLocked();
}

void GePythonRuntimeManager::ReleaseInitThreadGilLocked() {
  if ((g_python_api.py_gil_state_check != nullptr) && (g_python_api.py_gil_state_check() != 0) &&
      (g_python_api.py_eval_save_thread != nullptr) && (g_python_api.py_eval_restore_thread != nullptr)) {
    py_thread_state_ = g_python_api.py_eval_save_thread();
    GELOGI("[GePythonRuntime] Saved init thread state and released GIL.");
  }
}

void GePythonRuntimeManager::ResetStateLocked() {
  if (libpython_handle_ != nullptr) {
    if (dlclose(libpython_handle_) != 0) {
      GELOGW("[GePythonRuntime] dlclose libpython failed: %s.", dlerror());
    }
    libpython_handle_ = nullptr;
  }
  ResetPythonCApi();
  py_thread_state_ = nullptr;
  ready_ = false;
  manager_is_owner_ = false;
}

Status GePythonRuntimeManager::FinalizeOwnedInterpreterLocked() {
  if (!manager_is_owner_) {
    GELOGI("[GePythonRuntime] Skip finalize because manager is not interpreter owner.");
    ResetStateLocked();
    return SUCCESS;
  }
  if ((g_python_api.py_is_initialized == nullptr) || (g_python_api.py_is_initialized() == 0)) {
    GELOGI("[GePythonRuntime] Skip finalize because interpreter is not initialized.");
    ResetStateLocked();
    return SUCCESS;
  }
  if ((py_thread_state_ != nullptr) && (g_python_api.py_eval_restore_thread != nullptr)) {
    g_python_api.py_eval_restore_thread(py_thread_state_);
    py_thread_state_ = nullptr;
    GELOGI("[GePythonRuntime] Restored init thread state before finalize.");
  }
  g_python_api.py_finalize();
  ResetStateLocked();
  GELOGI("[GePythonRuntime] Finalize owned interpreter done.");
  return SUCCESS;
}

Status GePythonRuntimeManager::ShutdownProcess() {
  std::lock_guard<std::mutex> lock(mutex_);
  return FinalizeOwnedInterpreterLocked();
}

}  // namespace ge
