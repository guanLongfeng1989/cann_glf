/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "python_pass_pybind_bridge.h"

#include <dlfcn.h>
#include <sys/wait.h>

#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include "ge/ge_api_types.h"
#include "framework/common/debug/ge_log.h"
#include "graph_metadef/graph/utils/file_utils.h"
#include "pass_registry.h"
#include "python_pass_adapter.h"
#include "python_pass_artifact_selector.h"
#include "python_pass_bridge_loader_helper.h"
#include "python_pass_bridge_c_api.h"

namespace ge {
namespace fusion {
namespace {
constexpr const char *kPythonFusionPassBridgeLibName = "libge_python_pass_bridge.so";
constexpr const char *kPyIsInitializedSymbol = "Py_IsInitialized";
constexpr const char *kPyGetVersionSymbol = "Py_GetVersion";
constexpr const char *kPythonRuntimeProbeScript =
    " -c \"import sys; print('cp%d%d' % sys.version_info[:2]); print(sys.version.split()[0])\" 2>/dev/null";
constexpr const char *kSubProcessFallbackScript =
    " -c \"from ge.passes.runtime import run_fallback_codegen; "
    "print(str(run_fallback_codegen().root))\" 2>&1";
constexpr const char *kInProcessFallbackExpression =
    "str(__import__('ge.passes.runtime', fromlist=['run_fallback_codegen']).run_fallback_codegen().root)";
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

using python_pass_artifact::BuildCachedBridgeLibraryCandidates;
using python_pass_artifact::BuildGePackageDirCandidates;
using python_pass_artifact::BuildLegacyBridgeLibraryCandidates;
using python_pass_artifact::BuildPrebuiltBridgeLibraryCandidates;
using python_pass_artifact::ParsePythonTag;
using python_pass_artifact::PythonRuntimeKey;
namespace loader_helper = python_pass_bridge_loader;

std::string ShellQuote(const std::string &value);

PythonRuntimeKey ResolveLoadedPythonRuntimeKey() {
  using PyIsInitializedFn = int (*)();
  using PyGetVersionFn = const char *(*)();
  auto *py_is_initialized = reinterpret_cast<PyIsInitializedFn>(dlsym(RTLD_DEFAULT, kPyIsInitializedSymbol));
  auto *py_get_version = reinterpret_cast<PyGetVersionFn>(dlsym(RTLD_DEFAULT, kPyGetVersionSymbol));
  PythonRuntimeKey runtime_key;
  runtime_key.has_python_symbols = (py_is_initialized != nullptr) && (py_get_version != nullptr);
  if (!runtime_key.has_python_symbols) {
    runtime_key.source = "unresolved(no loaded Py_* symbols)";
    return runtime_key;
  }
  runtime_key.source = "loaded Py_* symbols";
  runtime_key.is_initialized = (py_is_initialized() != 0);
  const char *version = py_get_version();
  runtime_key.version = (version == nullptr) ? "" : version;
  runtime_key.python_tag = ParsePythonTag(version);
  return runtime_key;
}

bool RunCommandAndCheckExitCode(const std::string &command, std::string &output) {
  FILE *fp = popen(command.c_str(), "r");
  if (fp == nullptr) {
    return false;
  }
  char buffer[256] = {0};
  while (fgets(buffer, sizeof(buffer), fp) != nullptr) {
    output += buffer;
  }
  const auto status = pclose(fp);
  if (status == -1) {
    return false;
  }
  return WIFEXITED(status) && (WEXITSTATUS(status) == 0);
}

bool ReadCommandOutput(const std::string &command, std::string &output) {
  return RunCommandAndCheckExitCode(command, output) && !output.empty();
}

bool ProbePythonRuntimeFromCommand(const char *python_command, PythonRuntimeKey &runtime_key) {
  std::string output;
  if (!ReadCommandOutput(ShellQuote(python_command) + kPythonRuntimeProbeScript, output)) {
    return false;
  }
  const auto python_tag = loader_helper::FirstLine(output);
  if (python_tag.empty()) {
    return false;
  }
  runtime_key = PythonRuntimeKey {};
  runtime_key.python_tag = python_tag;
  runtime_key.version = loader_helper::SecondLine(output);
  runtime_key.python_command = python_command;
  runtime_key.source = std::string("PATH command[") + python_command + "]";
  return true;
}

std::string ShellQuote(const std::string &value) {
  std::string quoted = "'";
  for (const char ch : value) {
    if (ch == '\'') {
      quoted += "'\\''";
    } else {
      quoted += ch;
    }
  }
  quoted += "'";
  return quoted;
}

void AppendUniqueString(const std::string &value, std::vector<std::string> &values) {
  if (value.empty()) {
    return;
  }
  for (const auto &existing_value : values) {
    if (existing_value == value) {
      return;
    }
  }
  values.emplace_back(value);
}

std::string JoinColonList(const std::vector<std::string> &values) {
  std::string joined;
  for (const auto &value : values) {
    if (value.empty()) {
      continue;
    }
    if (!joined.empty()) {
      joined += ":";
    }
    joined += value;
  }
  return joined;
}

void AppendPythonPathEntries(std::vector<std::string> &python_paths) {
  const char *python_path = std::getenv(python_pass_artifact::kPythonPathEnvName);
  if ((python_path == nullptr) || (python_path[0] == '\0')) {
    return;
  }

  const std::string paths(python_path);
  size_t start = 0U;
  while (start <= paths.size()) {
    const auto end = paths.find(':', start);
    AppendUniqueString(paths.substr(start, end - start), python_paths);
    if (end == std::string::npos) {
      break;
    }
    start = end + 1U;
  }
}

std::string BuildFallbackPythonPath(const std::string &loader_library_path) {
  std::vector<std::string> python_paths;
  for (const auto &ge_package_dir : BuildGePackageDirCandidates(loader_library_path)) {
    AppendUniqueString(python_pass_artifact::DirName(ge_package_dir), python_paths);
  }
  AppendPythonPathEntries(python_paths);
  return JoinColonList(python_paths);
}

// std::string BuildFallbackCommand(const std::string &python_command, const std::string &python_path) {
std::string BuildFallbackCommand(const std::string &python_command) {
  std::string command;
  // if (!python_path.empty()) {
  //   command += std::string(python_pass_artifact::kPythonPathEnvName) + "=" + ShellQuote(python_path) + " ";
  // }
  command += ShellQuote(python_command) + kSubProcessFallbackScript;
  return command;
}

bool RunFallbackCodegenViaSubprocess(const PythonRuntimeKey &runtime_key, const std::string &loader_library_path,
                                     std::string &gen_artifact_root) {
  std::string python_command = runtime_key.python_command;
  if (python_command.empty()) {
    for (const char *candidate : {"python3", "python"}) {
      PythonRuntimeKey probed_key;
      if (!ProbePythonRuntimeFromCommand(candidate, probed_key)) {
        continue;
      }
      if (!loader_helper::IsRuntimeKeyCompatible(runtime_key, probed_key)) {
        GELOGW("Skip python pass fallback command[%s], runtime key mismatch, expected tag[%s], probed tag[%s].",
               candidate, runtime_key.python_tag.c_str(), probed_key.python_tag.c_str());
        continue;
      }
      python_command = probed_key.python_command;
      break;
    }
  }
  if (python_command.empty()) {
    GELOGW("Skip python pass fallback codegen, no python command for runtime key[%s].",
           runtime_key.ToString().c_str());
    return false;
  }

  const auto python_path = BuildFallbackPythonPath(loader_library_path);
  // const auto command = BuildFallbackCommand(python_command, python_path);
  const auto command = BuildFallbackCommand(python_command);
  std::string output;
  GELOGI("Run python pass fallback codegen with command[%s].", python_command.c_str());
  if (!ReadCommandOutput(command, output)) {
    GELOGW("Run python pass fallback codegen failed, command[%s], output[%s].",
           python_command.c_str(), output.c_str());
    gen_artifact_root.clear();
    return false;
  }
  gen_artifact_root = loader_helper::FirstLine(output);
  GELOGI("Run python pass fallback codegen success, gen artifact root[%s].", gen_artifact_root.c_str());
  return true;
}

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

// 进程内 fallback：仅在 libpython 已加载且解释器已初始化时可用。
// 全程只通过 dlsym 取 CPython C API 符号，不链接 libpython，不引入 Python.h；
// 真正版本敏感的 codegen 逻辑由进程内那个唯一解释器执行，版本/ABI 必然匹配。
bool RunFallbackCodegenInProcess(const std::string &loader_library_path, std::string &gen_artifact_root) {
  (void)loader_library_path;
  InProcessPythonApi py_api;
  if (!py_api.Resolve()) {
    GELOGW("Skip in-process python pass fallback codegen: required libpython symbols are not resolvable.");
    return false;
  }

  struct PyGilGuard {
    PyGilGuard(InProcessPythonApi &api) : api_(api), state_(api.gil_ensure()) {}
    ~PyGilGuard() {
      api_.gil_release(state_);
    }

    InProcessPythonApi &api_;
    int state_;
  };

  const PyGilGuard gil_guard(py_api);
  InProcessPythonApi::PyObjectPtr main_module = py_api.import_add_module("__main__");
  InProcessPythonApi::PyObjectPtr globals =
      (main_module != nullptr) ? py_api.module_get_dict(main_module) : nullptr;
  InProcessPythonApi::PyObjectPtr result = (globals != nullptr)
      ? py_api.run_string(kInProcessFallbackExpression, kPyEvalInput, globals, globals)
      : nullptr;
  if (result == nullptr) {
    const auto error_message = py_api.FormatActivePythonError();
    if (error_message.empty()) {
      GELOGW("In-process python pass fallback codegen failed.");
    } else {
      GELOGW("In-process python pass fallback codegen failed: %s", error_message.c_str());
    }
    return false;
  }
  const char *root_utf8 = py_api.unicode_as_utf8(result);
  if ((root_utf8 == nullptr) || (root_utf8[0] == '\0')) {
    GELOGW("In-process python pass fallback codegen failed: artifact root is empty.");
    py_api.dec_ref(result);
    return false;
  }
  gen_artifact_root = root_utf8;
  py_api.dec_ref(result);
  GELOGI("In-process python pass fallback codegen success, gen artifact root[%s].", gen_artifact_root.c_str());
  return true;
}

bool RunFallbackCodegen(const PythonRuntimeKey &runtime_key, const std::string &loader_library_path,
                        std::string &gen_artifact_root) {
  gen_artifact_root.clear();
  if (runtime_key.python_tag.empty()) {
    GELOGW("Skip python pass fallback codegen, unresolved target runtime key[%s].",
           runtime_key.ToString().c_str());
    return false;
  }

  // libpython 已在进程内且解释器已初始化：直接在进程内解释器上做 fallback。
  // 这样用的就是目标解释器本身，无需依赖 PATH 探测（PATH 下不一定存在触发当前进程的解释器）。
  if (runtime_key.has_python_symbols && runtime_key.is_initialized) {
    return RunFallbackCodegenInProcess(loader_library_path, gen_artifact_root);
  }
  return RunFallbackCodegenViaSubprocess(runtime_key, loader_library_path, gen_artifact_root);
}

PythonRuntimeKey ResolveTargetPythonRuntimeKey() {
  auto runtime_key = ResolveLoadedPythonRuntimeKey();
  if (!runtime_key.python_tag.empty()) {
    return runtime_key;
  }
  PythonRuntimeKey probed_key;
  if (ProbePythonRuntimeFromCommand("python3", probed_key) || ProbePythonRuntimeFromCommand("python", probed_key)) {
    return probed_key;
  }
  return runtime_key;
}

std::string GetLoaderLibraryPath() {
  Dl_info dl_info{};
  if ((dladdr(reinterpret_cast<void *>(&RegisterPythonPassesFromPlugin), &dl_info) == 0) ||
      (dl_info.dli_fname == nullptr) || (dl_info.dli_fname[0] == '\0')) {
    return "";
  }
  const auto real_path = RealPath(dl_info.dli_fname);
  return real_path.empty() ? std::string(dl_info.dli_fname) : real_path;
}

loader_helper::BridgeLoadDependencies BuildBridgeLoadDependencies() {
  return loader_helper::BridgeLoadDependencies{
      &RealPath,
      &dlopen,
      &dlclose,
      &dlsym,
      &ResolveLoadedPythonRuntimeKey,
      kPythonFusionPassBridgeGetApiSymbol,
      kPythonFusionPassBridgeAbiVersion,
      RTLD_NOW | RTLD_GLOBAL,
  };
}

bool RegisterPythonPassFromBridge(const PythonPassDescriptor *pass_desc,
                                            const PythonFusionPassCallbacks *callbacks) {
  if ((pass_desc == nullptr) || (callbacks == nullptr)) {
    return false;
  }
  return RegisterPythonPass(*pass_desc, *callbacks);
}

class PythonFusionPassBridgeLoader {
 public:
  static PythonFusionPassBridgeLoader &GetInstance() {
    static PythonFusionPassBridgeLoader loader;
    return loader;
  }

  Status Register() {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto ret = EnsureLoaded();
    if (ret != SUCCESS) {
      return ret;
    }
    static constexpr PythonFusionPassRegistrar kRegistrar = {
        &RegisterPythonPassFromBridge,
    };
    GELOGI("Register python passes with bridge library[%s].", loaded_path_.c_str());
    return api_->register_passes(&kRegistrar);
  }

  void Unload() {
    std::lock_guard<std::mutex> lock(mutex_);
    GELOGI("Unload python passes with bridge library[%s], keep bridge loaded for process reuse.",
           loaded_path_.c_str());
    if ((api_ != nullptr) && (api_->reset_bridge_state != nullptr)) {
      api_->reset_bridge_state();
    }
    // 这里只清理本轮 Python pass 注册态与 C++ runtime 状态，
    // 不接管进程级 Python 解释器生命周期，也不热卸载 bridge so。
    ClearPythonPassRuntimeRegistry();
    PassRegistry::GetInstance().ClearPythonPasses();
  }

  void ShutdownForProcess() {
    std::lock_guard<std::mutex> lock(mutex_);
    GELOGI("Shutdown python pass bridge for process, current library[%s].", loaded_path_.c_str());
    if ((api_ != nullptr) && (api_->shutdown_bridge != nullptr)) {
      api_->shutdown_bridge();
    }
    // 进程级 shutdown 后再显式 dlclose bridge so，
    // 既满足资源释放要求，也避免每轮业务 Unload 都热卸载 bridge。
    api_ = nullptr;
    if (handle_ != nullptr) {
      if (dlclose(handle_) != 0) {
        GELOGW("Close python pass bridge library failed: %s", dlerror());
      }
      handle_ = nullptr;
    }
    loaded_path_.clear();
  }

 private:
  Status EnsureLoaded() {
    if (api_ != nullptr) {
      GELOGI("Reuse already loaded python pass bridge library[%s].", loaded_path_.c_str());
      return SUCCESS;
    }

    const auto runtime_key = ResolveTargetPythonRuntimeKey();
    GELOGI("Python pass runtime key before loading bridge: %s.", runtime_key.ToString().c_str());
    const auto loader_library_path = GetLoaderLibraryPath();
    const auto deps = BuildBridgeLoadDependencies();
    if (TryLoadPrebuiltBridge(runtime_key, loader_library_path, deps) ||
        TryLoadCachedBridge(runtime_key, loader_library_path, deps) ||
        TryLoadFallbackBridge(runtime_key, loader_library_path, deps) ||
        TryLoadLegacyBridge(runtime_key, loader_library_path, deps)) {
      return SUCCESS;
    }
    GELOGE(FAILED, "Load python pass bridge library failed.");
    return FAILED;
  }

  bool TryLoadBridgeCandidates(const PythonRuntimeKey &runtime_key,
                               const std::vector<python_pass_artifact::BridgeLibraryCandidate> &candidates,
                               const loader_helper::BridgeLoadDependencies &deps) {
    for (const auto &candidate : candidates) {
      loader_helper::LoadedBridgeCandidate loaded_bridge;
      const auto status = loader_helper::TryLoadBridgeCandidate(runtime_key, candidate, deps, loaded_bridge);
      if (status != loader_helper::BridgeLoadStatus::kSuccess) {
        const auto error_suffix = loader_helper::BuildBridgeLoadErrorSuffix(status, dlerror());
        GELOGW("Skip python pass bridge candidate[%s], artifact_root[%s], native_module[%s], status[%s]%s.",
               candidate.bridge_path.c_str(), candidate.artifact_root.c_str(), candidate.native_module_path.c_str(),
               loader_helper::BridgeLoadStatusToString(status), error_suffix.c_str());
        continue;
      }
      handle_ = loaded_bridge.handle;
      api_ = loaded_bridge.api;
      loaded_path_ = loaded_bridge.real_path;
      GELOGI("Load python pass bridge from [%s] success.", loaded_path_.c_str());
      return true;
    }
    return false;
  }

  bool TryLoadPrebuiltBridge(const PythonRuntimeKey &runtime_key, const std::string &loader_library_path,
                             const loader_helper::BridgeLoadDependencies &deps) {
    const auto candidates = BuildPrebuiltBridgeLibraryCandidates(
        runtime_key, loader_library_path, kPythonFusionPassBridgeAbiVersion);
    return TryLoadBridgeCandidates(runtime_key, candidates, deps);
  }

  bool TryLoadCachedBridge(const PythonRuntimeKey &runtime_key, const std::string &loader_library_path,
                           const loader_helper::BridgeLoadDependencies &deps) {
    const auto candidates = BuildCachedBridgeLibraryCandidates(
        runtime_key, loader_library_path, kPythonFusionPassBridgeAbiVersion);
    return TryLoadBridgeCandidates(runtime_key, candidates, deps);
  }

  bool TryLoadFallbackBridge(const PythonRuntimeKey &runtime_key, const std::string &loader_library_path,
                             const loader_helper::BridgeLoadDependencies &deps) {
    std::string gen_artifact_root;
    if (!RunFallbackCodegen(runtime_key, loader_library_path, gen_artifact_root)) {
      return false;
    }
    python_pass_artifact::BridgeLibraryCandidate candidate;
    if (!python_pass_artifact::LoadBridgeCandidateFromArtifactRoot(gen_artifact_root, runtime_key,
                                                                   kPythonFusionPassBridgeAbiVersion, candidate)) {
      GELOGW("Python pass fallback artifact validation failed, gen artifact root[%s].", gen_artifact_root.c_str());
      return false;
    }
    GELOGI("Python pass fallback codegen succeeded, load artifact from root[%s].",
           candidate.artifact_root.c_str());
    return TryLoadBridgeCandidates(runtime_key, {candidate}, deps);
  }

  bool TryLoadLegacyBridge(const PythonRuntimeKey &runtime_key, const std::string &loader_library_path,
                           const loader_helper::BridgeLoadDependencies &deps) {
    const auto candidates = BuildLegacyBridgeLibraryCandidates(loader_library_path, kPythonFusionPassBridgeLibName);
    return TryLoadBridgeCandidates(runtime_key, candidates, deps);
  }

  std::mutex mutex_;
  void *handle_{nullptr};
  const PythonFusionPassBridgeApi *api_{nullptr};
  std::string loaded_path_;
};
}  // namespace

Status RegisterPythonPassesFromPlugin() {
  return PythonFusionPassBridgeLoader::GetInstance().Register();
}

void UnloadPythonPasses() {
  PythonFusionPassBridgeLoader::GetInstance().Unload();
}

void ShutdownPythonPassesForProcess() {
  PythonFusionPassBridgeLoader::GetInstance().ShutdownForProcess();
}
}  // namespace fusion
}  // namespace ge
