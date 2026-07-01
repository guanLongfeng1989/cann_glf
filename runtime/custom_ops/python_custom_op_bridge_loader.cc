/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "runtime/custom_ops/python_custom_op_bridge_loader.h"

#include <dlfcn.h>

#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include "compiler/graph/fusion/pass/python_pass_artifact_selector.h"
#include "framework/common/debug/ge_log.h"
#include "common/python_runtime/ge_python_runtime_manager.h"
#include "common/scope_guard.h"
#include "graph/ascend_string.h"
#include "graph/custom_op_factory.h"
#include "graph_metadef/graph/utils/file_utils.h"
#include "runtime/custom_ops/python_custom_op_adapter.h"
#include "runtime/custom_ops/python_custom_op_bridge_c_api.h"

namespace ge {
namespace {
constexpr const char *kEnvCustomOppPath = "ASCEND_CUSTOM_OPP_PATH";
constexpr const char *kCustomOpBridgeLibraryName = "libge_python_custom_op_bridge.so";
constexpr const char *kCustomOpNativeModuleName = "_ge_custom_op_native.so";
constexpr const char *kPyIsInitializedSymbol = "Py_IsInitialized";
constexpr const char *kPyGetVersionSymbol = "Py_GetVersion";

using PythonRuntimeKey = fusion::python_pass_artifact::PythonRuntimeKey;

bool NeedLoadPythonCustomOps() {
  const char *env_value = std::getenv(kEnvCustomOppPath);
  return (env_value != nullptr) && (env_value[0] != '\0');
}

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
  runtime_key.python_tag = fusion::python_pass_artifact::ParsePythonTag(version);
  return runtime_key;
}

std::string GetLoaderLibraryPath() {
  Dl_info dl_info{};
  if ((dladdr(reinterpret_cast<void *>(&LoadPythonCustomOps), &dl_info) == 0) || (dl_info.dli_fname == nullptr) ||
      (dl_info.dli_fname[0] == '\0')) {
    return "";
  }
  const auto real_path = RealPath(dl_info.dli_fname);
  return real_path.empty() ? std::string(dl_info.dli_fname) : real_path;
}

std::string JoinPath(const std::string &dir, const std::string &name) {
  return fusion::python_pass_artifact::JoinPath(dir, name);
}

void AppendUniquePath(const std::string &path, std::vector<std::string> &paths) {
  const auto real_path = fusion::python_pass_artifact::ResolveRealPath(path.c_str());
  if (real_path.empty()) {
    return;
  }
  for (const auto &existing_path : paths) {
    if (existing_path == real_path) {
      return;
    }
  }
  paths.emplace_back(real_path);
}

std::vector<std::string> BuildCustomOpArtifactRootCandidates() {
  std::vector<std::string> roots;
  const auto loader_path = GetLoaderLibraryPath();
  if (!loader_path.empty()) {
    const auto loader_dir = fusion::python_pass_artifact::DirName(loader_path);
    AppendUniquePath(JoinPath(loader_dir, "custom_op/python_custom_op_artifacts"), roots);
    AppendUniquePath(JoinPath(loader_dir, "python/site-packages/ge/custom_op/python_custom_op_artifacts"), roots);
  }

  const char *python_path = std::getenv(fusion::python_pass_artifact::kPythonPathEnvName);
  if ((python_path != nullptr) && (python_path[0] != '\0')) {
    const std::string python_path_value = python_path;
    size_t start = 0U;
    while (start <= python_path_value.size()) {
      const auto end = python_path_value.find(':', start);
      const auto item = python_path_value.substr(start, end == std::string::npos ? std::string::npos : end - start);
      if (!item.empty()) {
        AppendUniquePath(JoinPath(JoinPath(item, "ge"), "custom_op/python_custom_op_artifacts"), roots);
        if (fusion::python_pass_artifact::BaseName(item) == "ge") {
          AppendUniquePath(JoinPath(item, "custom_op/python_custom_op_artifacts"), roots);
        }
      }
      if (end == std::string::npos) {
        break;
      }
      start = end + 1U;
    }
  }
  return roots;
}

std::vector<fusion::python_pass_artifact::BridgeLibraryCandidate> BuildBridgeCandidates() {
  std::vector<fusion::python_pass_artifact::BridgeLibraryCandidate> candidates;
  for (const auto &root : BuildCustomOpArtifactRootCandidates()) {
    candidates.push_back(fusion::python_pass_artifact::BridgeLibraryCandidate{
        JoinPath(root, kCustomOpBridgeLibraryName),
        root,
        JoinPath(root, kCustomOpNativeModuleName),
    });
  }

  const auto loader_path = GetLoaderLibraryPath();
  if (!loader_path.empty()) {
    const auto loader_dir = fusion::python_pass_artifact::DirName(loader_path);
    candidates.push_back(fusion::python_pass_artifact::BridgeLibraryCandidate{
        JoinPath(loader_dir, kCustomOpBridgeLibraryName),
        loader_dir,
        JoinPath(loader_dir, kCustomOpNativeModuleName),
    });
  }
  return candidates;
}

bool IsBridgeApiValid(const PythonCustomOpBridgeApi *api) {
  return (api != nullptr) && (api->abi_version == kPythonCustomOpBridgeAbiVersion) &&
         (api->set_artifact_config != nullptr) && (api->register_custom_ops != nullptr) &&
         (api->reset_bridge_state != nullptr) && (api->shutdown_bridge != nullptr);
}

bool IsRuntimeKeyCompatible(const PythonRuntimeKey &expected_key, const PythonRuntimeKey &loaded_key) {
  return expected_key.python_tag.empty() || loaded_key.python_tag.empty() ||
         (loaded_key.python_tag == expected_key.python_tag);
}

PythonCustomOpBridgeArtifactConfig BuildArtifactConfig(
    const fusion::python_pass_artifact::BridgeLibraryCandidate &candidate) {
  return PythonCustomOpBridgeArtifactConfig{
      candidate.artifact_root.empty() ? nullptr : candidate.artifact_root.c_str(),
      candidate.native_module_path.empty() ? nullptr : candidate.native_module_path.c_str(),
  };
}

bool RegisterPythonCustomOpFromBridge(const PythonCustomOpDescriptor *desc, const PythonCustomOpCallbacks *callbacks) {
  if ((desc == nullptr) || (callbacks == nullptr)) {
    return false;
  }
  if (desc->descriptor_key.empty() || desc->op_type.empty()) {
    GELOGW("Register python custom op failed because descriptor is invalid.");
    return false;
  }
  if (!PythonCustomOpRuntimeRegistry::Register(*desc, *callbacks)) {
    return false;
  }

  const auto ret =
      CustomOpFactory::RegisterCustomOpCreator(AscendString(desc->op_type.c_str()), [registered_desc = *desc]() {
        return std::unique_ptr<BaseCustomOp>(new PythonCustomOpAdapter(registered_desc));
      });
  if (ret != GRAPH_SUCCESS) {
    (void)PythonCustomOpRuntimeRegistry::Unregister(desc->descriptor_key);
    GELOGW("Register python custom op creator failed, descriptor key[%s], op type[%s].", desc->descriptor_key.c_str(),
           desc->op_type.c_str());
    return false;
  }
  GELOGI("Python custom op[%s] is registered from bridge, descriptor key[%s].", desc->op_type.c_str(),
         desc->descriptor_key.c_str());
  return true;
}

class PythonCustomOpBridgeLoader {
 public:
  static PythonCustomOpBridgeLoader &GetInstance() {
    static PythonCustomOpBridgeLoader loader;
    return loader;
  }

  Status Load() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!NeedLoadPythonCustomOps()) {
      GELOGD("Skip loading python custom ops because ASCEND_CUSTOM_OPP_PATH is empty.");
      return SUCCESS;
    }
    const auto ret = EnsureLoaded();
    if (ret != SUCCESS) {
      return ret;
    }
    if (python_custom_ops_loaded_) {
      GELOGI("Python custom ops have already been registered, skip duplicate registration.");
      return SUCCESS;
    }
    static constexpr PythonCustomOpRegistrar kRegistrar = {
        &RegisterPythonCustomOpFromBridge,
    };
    GELOGI("Register python custom ops with bridge library[%s].", loaded_path_.c_str());
    const auto register_ret = api_->register_custom_ops(&kRegistrar);
    if (register_ret != SUCCESS) {
      return register_ret;
    }
    python_custom_ops_loaded_ = true;
    return SUCCESS;
  }

  void Unload() {
    std::lock_guard<std::mutex> lock(mutex_);
    GELOGI("Unload python custom ops with bridge library[%s], keep bridge loaded for process reuse.",
           loaded_path_.c_str());
    if ((api_ != nullptr) && (api_->reset_bridge_state != nullptr)) {
      api_->reset_bridge_state();
    }
  }

  void ShutdownForProcess() {
    std::lock_guard<std::mutex> lock(mutex_);
    GELOGI("Shutdown python custom op bridge for process, current library[%s], keep bridge loaded for process reuse.",
           loaded_path_.c_str());
    if ((api_ != nullptr) && (api_->shutdown_bridge != nullptr)) {
      api_->shutdown_bridge();
    }
  }

 private:
  Status EnsureLoaded() {
    if (api_ != nullptr) {
      GELOGI("Reuse already loaded python custom op bridge library[%s].", loaded_path_.c_str());
      return SUCCESS;
    }

    const auto expected_key = ResolveLoadedPythonRuntimeKey();
    GELOGI("Python custom op runtime key before loading bridge: %s.", expected_key.ToString().c_str());
    for (const auto &candidate : BuildBridgeCandidates()) {
      if (TryLoadBridgeCandidate(expected_key, candidate)) {
        return SUCCESS;
      }
    }
    GELOGE(FAILED, "Load python custom op bridge library failed.");
    return FAILED;
  }

  bool TryLoadBridgeCandidate(const PythonRuntimeKey &expected_key,
                              const fusion::python_pass_artifact::BridgeLibraryCandidate &candidate) {
    const auto real_bridge_path = RealPath(candidate.bridge_path.c_str());
    if (real_bridge_path.empty()) {
      GELOGD("Skip python custom op bridge candidate[%s] because real path is empty.", candidate.bridge_path.c_str());
      return false;
    }
    void *handle = dlopen(real_bridge_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) {
      GELOGW("Skip python custom op bridge candidate[%s], dlerror[%s].", real_bridge_path.c_str(), dlerror());
      return false;
    }

    const auto loaded_key = ResolveLoadedPythonRuntimeKey();
    if (!IsRuntimeKeyCompatible(expected_key, loaded_key)) {
      (void)dlclose(handle);
      GELOGW("Skip python custom op bridge candidate[%s] because runtime mismatch, expected[%s], loaded[%s].",
             real_bridge_path.c_str(), expected_key.ToString().c_str(), loaded_key.ToString().c_str());
      return false;
    }

    using GetApiFn = const PythonCustomOpBridgeApi *(*)();
    auto *get_api = reinterpret_cast<GetApiFn>(dlsym(handle, kPythonCustomOpBridgeGetApiSymbol));
    if (get_api == nullptr) {
      (void)dlclose(handle);
      GELOGW("Skip python custom op bridge candidate[%s] because api symbol is missing.", real_bridge_path.c_str());
      return false;
    }
    const auto *api = get_api();
    if (!IsBridgeApiValid(api)) {
      (void)dlclose(handle);
      GELOGW("Skip python custom op bridge candidate[%s] because api is invalid.", real_bridge_path.c_str());
      return false;
    }
    const auto artifact_config = BuildArtifactConfig(candidate);
    if (api->set_artifact_config(&artifact_config) != SUCCESS) {
      (void)dlclose(handle);
      GELOGW("Skip python custom op bridge candidate[%s] because set artifact config failed.",
             real_bridge_path.c_str());
      return false;
    }

    handle_ = handle;
    api_ = api;
    loaded_path_ = real_bridge_path;
    GELOGI("Load python custom op bridge from [%s] success.", loaded_path_.c_str());
    return true;
  }

  std::mutex mutex_;
  void *handle_{nullptr};
  const PythonCustomOpBridgeApi *api_{nullptr};
  bool python_custom_ops_loaded_{false};
  std::string loaded_path_;
};
}  // namespace

Status LoadPythonCustomOps() {
  return PythonCustomOpBridgeLoader::GetInstance().Load();
}

void UnloadPythonCustomOps() {
  PythonCustomOpBridgeLoader::GetInstance().Unload();
}

void ShutdownPythonCustomOpsForProcess() {
  PythonCustomOpBridgeLoader::GetInstance().ShutdownForProcess();
}
}  // namespace ge

extern "C" __attribute__((visibility("default"))) ge::graphStatus GeLoadPythonCustomOpsForPreProcess() {
  if (!ge::NeedLoadPythonCustomOps()) {
    return ge::SUCCESS;
  }
  const auto ready_ret = ge::GePythonRuntimeManager::Instance().EnsureReady();
  if (ready_ret != ge::SUCCESS) {
    GELOGW("[Ensure][PythonRuntime] failed before loading python custom ops, continue initialization, ret[%u].",
           ready_ret);
    return ge::SUCCESS;
  }
  GE_DISMISSABLE_GUARD(shutdown_python_runtime, []() {
    ge::ShutdownPythonCustomOpsForProcess();
    (void)ge::GePythonRuntimeManager::Instance().ShutdownProcess();
  });
  const auto load_ret = ge::LoadPythonCustomOps();
  if (load_ret == ge::SUCCESS) {
    GE_DISMISS_GUARD(shutdown_python_runtime);
  }
  return load_ret;
}
