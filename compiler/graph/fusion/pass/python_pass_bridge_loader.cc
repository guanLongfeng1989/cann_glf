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

#include <cstdio>
#include <mutex>
#include <string>

#include "ge/ge_api_types.h"
#include "framework/common/debug/ge_log.h"
#include "graph_metadef/graph/utils/file_utils.h"
#include "pass_registry.h"
#include "python_pass_adapter.h"
#include "python_pass_artifact_selector.h"
#include "python_pass_bridge_c_api.h"

namespace ge {
namespace fusion {
namespace {
constexpr const char *kPythonFusionPassBridgeLibName = "libge_python_pass_bridge.so";
constexpr const char *kPyIsInitializedSymbol = "Py_IsInitialized";
constexpr const char *kPyGetVersionSymbol = "Py_GetVersion";
constexpr const char *kPythonRuntimeProbeScript =
    " -c \"import sys; print('cp%d%d' % sys.version_info[:2]); print(sys.version.split()[0])\" 2>/dev/null";

using python_pass_artifact::BuildBridgeLibraryCandidates;
using python_pass_artifact::ParsePythonTag;
using python_pass_artifact::PythonRuntimeKey;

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

std::string FirstLine(const std::string &content) {
  const auto pos = content.find('\n');
  return (pos == std::string::npos) ? content : content.substr(0U, pos);
}

std::string SecondLine(const std::string &content) {
  const auto first_end = content.find('\n');
  if (first_end == std::string::npos) {
    return "";
  }
  const auto second_end = content.find('\n', first_end + 1U);
  if (second_end == std::string::npos) {
    return content.substr(first_end + 1U);
  }
  return content.substr(first_end + 1U, second_end - first_end - 1U);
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

bool ProbePythonRuntimeFromCommand(const char *python_command, PythonRuntimeKey &runtime_key) {
  std::string output;
  if (!ReadCommandOutput(std::string(python_command) + kPythonRuntimeProbeScript, output)) {
    return false;
  }
  const auto python_tag = FirstLine(output);
  if (python_tag.empty()) {
    return false;
  }
  runtime_key = PythonRuntimeKey {};
  runtime_key.python_tag = python_tag;
  runtime_key.version = SecondLine(output);
  runtime_key.source = std::string("PATH command[") + python_command + "]";
  return true;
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

bool CheckLoadedPythonRuntimeKey(const PythonRuntimeKey &expected_key, const std::string &bridge_path) {
  const auto loaded_key = ResolveLoadedPythonRuntimeKey();
  GELOGI("Python pass runtime key after loading bridge candidate[%s]: %s.",
         bridge_path.c_str(), loaded_key.ToString().c_str());
  if (expected_key.python_tag.empty() || loaded_key.python_tag.empty()) {
    return true;
  }
  if (loaded_key.python_tag == expected_key.python_tag) {
    return true;
  }
  GELOGW("Loaded python pass bridge[%s] resolved python tag[%s], but expected[%s].",
         bridge_path.c_str(), loaded_key.python_tag.c_str(), expected_key.python_tag.c_str());
  return false;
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
    const auto candidates = BuildBridgeLibraryCandidates(runtime_key, GetLoaderLibraryPath(),
        kPythonFusionPassBridgeLibName, kPythonFusionPassBridgeAbiVersion);
    for (const auto &candidate : candidates) {
      const auto real_path = RealPath(candidate.bridge_path.c_str());
      if (real_path.empty()) {
        GELOGI("Skip loading python pass bridge candidate[%s] because real path is invalid.",
               candidate.bridge_path.c_str());
        continue;
      }
      // bridge 会把 libpython 一并拉起并嵌入 CPython。这里使用 RTLD_GLOBAL，
      // 这样 embedded interpreter 后续导入标准库或 native extension 时，
      // 才能从已加载的 libpython 中继续解析 Python C-API 符号。
      void *handle = dlopen(real_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
      if (handle == nullptr) {
        GELOGI("Skip loading python pass bridge candidate[%s]: %s",
               real_path.c_str(),
               dlerror());
        continue;
      }
      if (!CheckLoadedPythonRuntimeKey(runtime_key, real_path)) {
        (void)dlclose(handle);
        continue;
      }
      auto *get_api = reinterpret_cast<const PythonFusionPassBridgeApi *(*)()>(
          dlsym(handle, kPythonFusionPassBridgeGetApiSymbol));
      if (get_api == nullptr) {
        GELOGW("Get python pass bridge api symbol failed from [%s]: %s",
               real_path.c_str(),
               dlerror());
        (void)dlclose(handle);
        continue;
      }
      const auto *api = get_api();
      if ((api == nullptr) || (api->abi_version != kPythonFusionPassBridgeAbiVersion) ||
          (api->set_artifact_config == nullptr) || (api->register_passes == nullptr) ||
          (api->reset_bridge_state == nullptr) || (api->shutdown_bridge == nullptr)) {
        GELOGW("Python pass bridge api is invalid from [%s].", real_path.c_str());
        (void)dlclose(handle);
        continue;
      }
      const PythonFusionPassBridgeArtifactConfig artifact_config = {
          candidate.artifact_root.empty() ? nullptr : candidate.artifact_root.c_str(),
          candidate.native_module_path.empty() ? nullptr : candidate.native_module_path.c_str(),
      };
      if (api->set_artifact_config(&artifact_config) != SUCCESS) {
        GELOGW("Set python pass bridge artifact config failed from [%s].", real_path.c_str());
        (void)dlclose(handle);
        continue;
      }
      handle_ = handle;
      api_ = api;
      loaded_path_ = real_path;
      GELOGI("Load python pass bridge from [%s] success.", loaded_path_.c_str());
      return SUCCESS;
    }
    GELOGE(FAILED, "Load python pass bridge library failed.");
    return FAILED;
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
