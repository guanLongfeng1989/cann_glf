/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BASE_COMMON_PYTHON_RUNTIME_PYTHON_ARTIFACT_UTILS_H_
#define BASE_COMMON_PYTHON_RUNTIME_PYTHON_ARTIFACT_UTILS_H_

#include <dirent.h>
#include <dlfcn.h>
#include <sys/utsname.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "ge/ge_api_error_codes.h"
#include "nlohmann/json.hpp"

namespace ge {
namespace python_artifact {

constexpr const char *kArtifactManifestName = "manifest.json";
constexpr const char *kGePackageRelativePath = "python/site-packages/ge";
constexpr const char *kPythonPathEnvName = "PYTHONPATH";
constexpr const char *kPyIsInitializedSymbol = "Py_IsInitialized";
constexpr const char *kPyGetVersionSymbol = "Py_GetVersion";
constexpr const char *kPyGetPathSymbol = "Py_GetPath";
constexpr const char *kPyGetPrefixSymbol = "Py_GetPrefix";
constexpr const char *kHomeEnvName = "HOME";
constexpr const char *kUserSitePackagesFormat = "/.local/lib/python%d.%d/site-packages";
constexpr const char *kSystemSitePackagesFormat = "/lib/python%d.%d/site-packages";

struct BridgeLibraryCandidate {
  std::string bridge_path;
  std::string artifact_root;
  std::string native_module_path;
};

struct PythonRuntimeKey;
inline PythonRuntimeKey ResolveLoadedPythonRuntimeKey();
inline std::string ResolveRealPath(const char *path);

template <typename BridgeApiT>
struct LoadedBridgeCandidate {
  void *handle{nullptr};
  const BridgeApiT *api{nullptr};
  std::string real_path;
};

struct BridgeLoadDependencies {
  using RealPathFn = std::string (*)(const char *path);
  using OpenLibraryFn = void *(*)(const char *path, int flags);
  using CloseLibraryFn = int (*)(void *handle);
  using LookupSymbolFn = void *(*)(void *handle, const char *symbol);
  using ResolveRuntimeKeyFn = PythonRuntimeKey (*)();

  RealPathFn real_path{nullptr};
  OpenLibraryFn open_library{nullptr};
  CloseLibraryFn close_library{nullptr};
  LookupSymbolFn lookup_symbol{nullptr};
  ResolveRuntimeKeyFn resolve_runtime_key{nullptr};
  const char *api_symbol{nullptr};
  uint32_t expected_abi{0U};
  int open_flags{0};
};

enum class BridgeLoadStatus {
  kSuccess,
  kInvalidDependency,
  kInvalidPath,
  kOpenFailed,
  kRuntimeMismatch,
  kMissingApiSymbol,
  kInvalidApi,
  kSetArtifactConfigFailed,
};

struct PythonRuntimeKey {
  bool has_python_symbols{false};
  bool is_initialized{false};
  std::string python_tag;
  std::string version;
  std::string python_command;
  std::string source;

  std::string ToString() const {
    if (python_tag.empty() && version.empty()) {
      return source.empty() ? "unresolved" : source;
    }
    return "source[" + (source.empty() ? "unknown" : source) + "], python_tag[" +
           (python_tag.empty() ? "unknown" : python_tag) + "], initialized[" + (is_initialized ? "1" : "0") +
           "], version[" + version + "]";
  }
};

struct PythonArtifactSet {
  std::string root;
  std::string manifest_path;
  std::string python_tag;
  std::string platform;
  uint32_t bridge_abi{0U};
  std::string bridge_path;
  std::string native_module_path;
};

inline const char *BridgeLoadStatusToString(const BridgeLoadStatus status) {
  switch (status) {
    case BridgeLoadStatus::kSuccess:
      return "success";
    case BridgeLoadStatus::kInvalidDependency:
      return "invalid dependency";
    case BridgeLoadStatus::kInvalidPath:
      return "invalid path";
    case BridgeLoadStatus::kOpenFailed:
      return "open failed";
    case BridgeLoadStatus::kRuntimeMismatch:
      return "runtime mismatch";
    case BridgeLoadStatus::kMissingApiSymbol:
      return "missing api symbol";
    case BridgeLoadStatus::kInvalidApi:
      return "invalid api";
    case BridgeLoadStatus::kSetArtifactConfigFailed:
      return "set artifact config failed";
    default:
      return "unknown";
  }
}

inline std::string BuildBridgeLoadErrorSuffix(const BridgeLoadStatus status, const char *open_error) {
  if ((status != BridgeLoadStatus::kOpenFailed) || (open_error == nullptr) || (open_error[0] == '\0')) {
    return "";
  }
  return std::string(", dlerror[") + open_error + "]";
}

inline bool IsRuntimeKeyCompatible(const PythonRuntimeKey &expected_key, const PythonRuntimeKey &loaded_key) {
  return expected_key.python_tag.empty() || loaded_key.python_tag.empty() ||
         (loaded_key.python_tag == expected_key.python_tag);
}

template <typename ArtifactConfigT>
inline ArtifactConfigT BuildArtifactConfig(const BridgeLibraryCandidate &candidate) {
  return ArtifactConfigT{
      candidate.artifact_root.empty() ? nullptr : candidate.artifact_root.c_str(),
      candidate.native_module_path.empty() ? nullptr : candidate.native_module_path.c_str(),
  };
}

inline BridgeLoadDependencies BuildBridgeLoadDependencies(const char *api_symbol, const uint32_t expected_abi,
                                                          const int open_flags = RTLD_NOW | RTLD_GLOBAL) {
  return BridgeLoadDependencies{
      &ResolveRealPath, &dlopen, &dlclose, &dlsym, &ResolveLoadedPythonRuntimeKey, api_symbol, expected_abi, open_flags,
  };
}

inline bool IsBridgeLoadDependenciesValid(const BridgeLoadDependencies &deps) {
  return (deps.real_path != nullptr) && (deps.open_library != nullptr) && (deps.close_library != nullptr) &&
         (deps.lookup_symbol != nullptr) && (deps.resolve_runtime_key != nullptr) && (deps.api_symbol != nullptr);
}

inline void CloseLibraryQuietly(const BridgeLoadDependencies &deps, void *handle) {
  if ((handle != nullptr) && (deps.close_library != nullptr)) {
    (void)deps.close_library(handle);
  }
}

template <typename BridgeApiT, typename ArtifactConfigT>
BridgeLoadStatus TryLoadBridgeCandidate(const PythonRuntimeKey &expected_key, const BridgeLibraryCandidate &candidate,
                                        const BridgeLoadDependencies &deps,
                                        bool (*is_api_valid)(const BridgeApiT *api, uint32_t expected_abi),
                                        LoadedBridgeCandidate<BridgeApiT> &loaded_bridge) {
  loaded_bridge = LoadedBridgeCandidate<BridgeApiT>{};
  if (!IsBridgeLoadDependenciesValid(deps) || (is_api_valid == nullptr)) {
    return BridgeLoadStatus::kInvalidDependency;
  }

  const auto real_path = deps.real_path(candidate.bridge_path.c_str());
  if (real_path.empty()) {
    return BridgeLoadStatus::kInvalidPath;
  }

  void *handle = deps.open_library(real_path.c_str(), deps.open_flags);
  if (handle == nullptr) {
    return BridgeLoadStatus::kOpenFailed;
  }

  const auto loaded_key = deps.resolve_runtime_key();
  if (!IsRuntimeKeyCompatible(expected_key, loaded_key)) {
    CloseLibraryQuietly(deps, handle);
    return BridgeLoadStatus::kRuntimeMismatch;
  }

  using GetApiFn = const BridgeApiT *(*)();
  auto *get_api = reinterpret_cast<GetApiFn>(deps.lookup_symbol(handle, deps.api_symbol));
  if (get_api == nullptr) {
    CloseLibraryQuietly(deps, handle);
    return BridgeLoadStatus::kMissingApiSymbol;
  }

  const auto *api = get_api();
  if (!is_api_valid(api, deps.expected_abi)) {
    CloseLibraryQuietly(deps, handle);
    return BridgeLoadStatus::kInvalidApi;
  }

  const auto artifact_config = BuildArtifactConfig<ArtifactConfigT>(candidate);
  if (api->set_artifact_config(&artifact_config) != SUCCESS) {
    CloseLibraryQuietly(deps, handle);
    return BridgeLoadStatus::kSetArtifactConfigFailed;
  }

  loaded_bridge.handle = handle;
  loaded_bridge.api = api;
  loaded_bridge.real_path = real_path;
  return BridgeLoadStatus::kSuccess;
}

inline bool ParseLeadingNumber(const char *&cursor, int &value) {
  if ((cursor == nullptr) || (std::isdigit(static_cast<unsigned char>(*cursor)) == 0)) {
    return false;
  }
  int result = 0;
  constexpr int base = 10;
  while (std::isdigit(static_cast<unsigned char>(*cursor)) != 0) {
    result = (result * base) + (static_cast<unsigned char>(*cursor) - static_cast<unsigned char>('0'));
    ++cursor;
  }
  value = result;
  return true;
}

inline std::string ParsePythonTag(const char *version) {
  if (version == nullptr) {
    return "";
  }
  const char *cursor = version;
  int major = 0;
  int minor = 0;
  if (!ParseLeadingNumber(cursor, major) || (*cursor != '.')) {
    return "";
  }
  ++cursor;
  if (!ParseLeadingNumber(cursor, minor)) {
    return "";
  }
  return "cp" + std::to_string(major) + std::to_string(minor);
}

inline PythonRuntimeKey ResolveLoadedPythonRuntimeKey() {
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

inline std::string DirName(const std::string &path) {
  const auto pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return ".";
  }
  if (pos == 0U) {
    return "/";
  }
  return path.substr(0U, pos);
}

inline std::string BaseName(const std::string &path) {
  const auto pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return path;
  }
  return path.substr(pos + 1U);
}

inline std::string JoinPath(const std::string &dir, const std::string &name) {
  if (dir.empty()) {
    return name;
  }
  if (dir.back() == '/') {
    return dir + name;
  }
  return dir + "/" + name;
}

inline std::string CurrentPlatformTag() {
  struct utsname uts{};
  if ((uname(&uts) != 0) || (uts.machine[0] == '\0')) {
    return "linux-unknown";
  }
  return "linux-" + std::string(uts.machine);
}

inline std::string ResolveRealPath(const char *path) {
  if ((path == nullptr) || (path[0] == '\0')) {
    return "";
  }
  char *resolved_path = realpath(path, nullptr);
  if (resolved_path == nullptr) {
    return "";
  }
  std::string result(resolved_path);
  free(resolved_path);
  return result;
}

inline void AppendUniquePath(const std::string &path, std::vector<std::string> &paths) {
  const auto real_path = ResolveRealPath(path.c_str());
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

inline void AppendPythonPathGePackageDirCandidate(const std::string &python_path_entry,
                                                  std::vector<std::string> &ge_package_dirs) {
  if (python_path_entry.empty()) {
    return;
  }
  if (BaseName(python_path_entry) == "ge") {
    AppendUniquePath(python_path_entry, ge_package_dirs);
  }
  AppendUniquePath(JoinPath(python_path_entry, "ge"), ge_package_dirs);
}

inline void AppendPythonPathGePackageDirCandidates(std::vector<std::string> &ge_package_dirs) {
  const char *python_path = std::getenv(kPythonPathEnvName);
  if ((python_path != nullptr) && (python_path[0] != '\0')) {
    const std::string paths(python_path);
    size_t start = 0U;
    while (start <= paths.size()) {
      const auto end = paths.find(':', start);
      AppendPythonPathGePackageDirCandidate(paths.substr(start, end - start), ge_package_dirs);
      if (end == std::string::npos) {
        break;
      }
      start = end + 1U;
    }
  }

  // Also search Python's built-in search paths via Py_GetPath.
  using PyGetPathFn = const wchar_t *(*)();
  auto *py_get_path = reinterpret_cast<PyGetPathFn>(dlsym(RTLD_DEFAULT, kPyGetPathSymbol));
  if (py_get_path != nullptr) {
    const wchar_t *wpath = py_get_path();
    if (wpath != nullptr) {
      std::string narrow_path;
      for (const wchar_t *p = wpath; *p != L'\0'; ++p) {
        if (*p < 128) {
          narrow_path.push_back(static_cast<char>(*p));
        } else {
          narrow_path.push_back('?');
        }
      }
      if (!narrow_path.empty()) {
        size_t start = 0U;
        while (start <= narrow_path.size()) {
          const auto end = narrow_path.find(':', start);
          AppendPythonPathGePackageDirCandidate(narrow_path.substr(start, end - start), ge_package_dirs);
          if (end == std::string::npos) {
            break;
          }
          start = end + 1U;
        }
      }
    }
  }

  // Py_GetPath does not include user site-packages (e.g. ~/.local/lib/pythonX.Y/site-packages)
  // when the `site` module adds them at runtime. Derive user and system site-packages from
  // HOME env and Python version (obtained via Py_GetVersion) to discover pip-installed `ge`.
  using PyGetVersionFn = const char *(*)();
  auto *py_get_version = reinterpret_cast<PyGetVersionFn>(dlsym(RTLD_DEFAULT, kPyGetVersionSymbol));
  if (py_get_version != nullptr) {
    const char *version = py_get_version();
    int major = 0;
    int minor = 0;
    if ((version != nullptr) && (sscanf(version, "%d.%d", &major, &minor) == 2) && (major > 0) && (minor >= 0)) {
      // User site-packages: $HOME/.local/lib/pythonX.Y/site-packages
      const char *home = std::getenv(kHomeEnvName);
      if ((home != nullptr) && (home[0] != '\0')) {
        char buf[512];
        const int ret = snprintf(buf, sizeof(buf), "%s/.local/lib/python%d.%d/site-packages", home, major, minor);
        if ((ret > 0) && (static_cast<size_t>(ret) < sizeof(buf))) {
          AppendPythonPathGePackageDirCandidate(std::string(buf), ge_package_dirs);
        }
      }

      // System site-packages: <prefix>/lib/pythonX.Y/site-packages
      using PyGetPrefixFn = const wchar_t *(*)();
      auto *py_get_prefix = reinterpret_cast<PyGetPrefixFn>(dlsym(RTLD_DEFAULT, kPyGetPrefixSymbol));
      if (py_get_prefix != nullptr) {
        const wchar_t *wprefix = py_get_prefix();
        if (wprefix != nullptr) {
          std::string prefix;
          for (const wchar_t *p = wprefix; *p != L'\0'; ++p) {
            if (*p < 128) {
              prefix.push_back(static_cast<char>(*p));
            }
          }
          if (!prefix.empty()) {
            char buf[512];
            const int ret = snprintf(buf, sizeof(buf), "%s/lib/python%d.%d/site-packages", prefix.c_str(), major, minor);
            if ((ret > 0) && (static_cast<size_t>(ret) < sizeof(buf))) {
              AppendPythonPathGePackageDirCandidate(std::string(buf), ge_package_dirs);
            }
          }
        }
      }
    }
  }
}

inline std::vector<std::string> BuildGePackageDirCandidates(const std::string &loader_library_path) {
  std::vector<std::string> ge_package_dirs;
  if (!loader_library_path.empty()) {
    const auto lib_dir = DirName(loader_library_path);
    const auto install_root = DirName(lib_dir);
    AppendUniquePath(JoinPath(install_root, kGePackageRelativePath), ge_package_dirs);
    if (BaseName(lib_dir) == "lib64") {
      // GE run packages put C++ libs under <cann>/<arch>/lib64 and Python packages under <cann>/python.
      AppendUniquePath(JoinPath(DirName(install_root), kGePackageRelativePath), ge_package_dirs);
    }
    if (BaseName(lib_dir) == "_capi") {
      AppendUniquePath(DirName(lib_dir), ge_package_dirs);
    }
    if (BaseName(lib_dir) == "ge") {
      AppendUniquePath(lib_dir, ge_package_dirs);
    }
  }
  AppendPythonPathGePackageDirCandidates(ge_package_dirs);
  return ge_package_dirs;
}

inline bool ReadTextFile(const std::string &file_path, std::string &content) {
  const auto real_path = ResolveRealPath(file_path.c_str());
  if (real_path.empty()) {
    return false;
  }
  std::ifstream input(real_path);
  if (!input.is_open()) {
    return false;
  }
  content.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
  return true;
}

inline bool GetJsonString(const nlohmann::json &json_obj, const char *field_name, std::string &value) {
  const auto iter = json_obj.find(field_name);
  if ((iter == json_obj.end()) || (!iter->is_string())) {
    return false;
  }
  value = iter->get<std::string>();
  return !value.empty();
}

inline bool GetJsonUint32(const nlohmann::json &json_obj, const char *field_name, uint32_t &value) {
  const auto iter = json_obj.find(field_name);
  if ((iter == json_obj.end()) || (!iter->is_number_unsigned())) {
    return false;
  }
  value = iter->get<uint32_t>();
  return true;
}

inline bool LoadArtifactManifest(const std::string &manifest_path, PythonArtifactSet &artifact_set) {
  std::string manifest_content;
  if (!ReadTextFile(manifest_path, manifest_content)) {
    return false;
  }

  nlohmann::json manifest;
  try {
    manifest = nlohmann::json::parse(manifest_content);
  } catch (const nlohmann::json::exception &err) {
    (void)err;
    return false;
  }

  const auto real_manifest_path = ResolveRealPath(manifest_path.c_str());
  artifact_set = PythonArtifactSet{};
  artifact_set.manifest_path = real_manifest_path;
  artifact_set.root = DirName(real_manifest_path);
  std::string bridge_rel_path;
  std::string native_rel_path;
  if (!GetJsonString(manifest, "python_tag", artifact_set.python_tag) ||
      !GetJsonString(manifest, "platform", artifact_set.platform) ||
      !GetJsonUint32(manifest, "bridge_abi", artifact_set.bridge_abi)) {
    return false;
  }
  const auto artifact_iter = manifest.find("artifacts");
  if ((artifact_iter == manifest.end()) || (!artifact_iter->is_object()) ||
      !GetJsonString(*artifact_iter, "bridge", bridge_rel_path) ||
      !GetJsonString(*artifact_iter, "native", native_rel_path)) {
    return false;
  }

  artifact_set.bridge_path = ResolveRealPath(JoinPath(artifact_set.root, bridge_rel_path).c_str());
  artifact_set.native_module_path = ResolveRealPath(JoinPath(artifact_set.root, native_rel_path).c_str());
  if (artifact_set.bridge_path.empty() || artifact_set.native_module_path.empty()) {
    return false;
  }
  return true;
}

inline void AppendManifestCandidatesFromRoot(const std::string &root_path, std::vector<std::string> &manifest_paths) {
  const auto real_root = ResolveRealPath(root_path.c_str());
  if (real_root.empty()) {
    return;
  }

  const auto root_manifest_path = JoinPath(real_root, kArtifactManifestName);
  if (!ResolveRealPath(root_manifest_path.c_str()).empty()) {
    manifest_paths.emplace_back(root_manifest_path);
  }

  DIR *dir = opendir(real_root.c_str());
  if (dir == nullptr) {
    return;
  }
  while (true) {
    const auto *entry = readdir(dir);
    if (entry == nullptr) {
      break;
    }
    const std::string name = entry->d_name;
    if ((name == ".") || (name == "..")) {
      continue;
    }
    const auto child_manifest_path = JoinPath(JoinPath(real_root, name), kArtifactManifestName);
    if (!ResolveRealPath(child_manifest_path.c_str()).empty()) {
      manifest_paths.emplace_back(child_manifest_path);
    }
  }
  (void)closedir(dir);
}

inline void AppendMatchedArtifactCandidate(const PythonRuntimeKey &runtime_key, const PythonArtifactSet &artifact_set,
                                           const std::string &platform_tag, const uint32_t expected_bridge_abi,
                                           std::vector<BridgeLibraryCandidate> &candidates) {
  if (artifact_set.python_tag != runtime_key.python_tag) {
    return;
  }
  if (artifact_set.platform != platform_tag) {
    return;
  }
  if (artifact_set.bridge_abi != expected_bridge_abi) {
    return;
  }
  candidates.push_back(BridgeLibraryCandidate{
      artifact_set.bridge_path,
      artifact_set.root,
      artifact_set.native_module_path,
  });
}

inline std::vector<BridgeLibraryCandidate> BuildPrebuiltBridgeLibraryCandidates(
    const PythonRuntimeKey &runtime_key, const std::string &loader_library_path,
    const std::string &artifact_relative_path, const uint32_t expected_bridge_abi) {
  std::vector<BridgeLibraryCandidate> candidates;
  if (runtime_key.python_tag.empty() || artifact_relative_path.empty()) {
    return candidates;
  }

  std::vector<std::string> manifest_paths;
  for (const auto &ge_package_dir : BuildGePackageDirCandidates(loader_library_path)) {
    AppendManifestCandidatesFromRoot(JoinPath(ge_package_dir, artifact_relative_path), manifest_paths);
  }

  const auto platform_tag = CurrentPlatformTag();
  for (const auto &manifest_path : manifest_paths) {
    PythonArtifactSet artifact_set;
    if (!LoadArtifactManifest(manifest_path, artifact_set)) {
      continue;
    }
    AppendMatchedArtifactCandidate(runtime_key, artifact_set, platform_tag, expected_bridge_abi, candidates);
  }
  return candidates;
}

inline BridgeLibraryCandidate LoadBridgeCandidateFromArtifactRoot(const std::string &artifact_root,
                                                                  const PythonRuntimeKey &runtime_key,
                                                                  const uint32_t expected_bridge_abi) {
  if (artifact_root.empty() || runtime_key.python_tag.empty()) {
    return BridgeLibraryCandidate{};
  }
  PythonArtifactSet artifact_set;
  if (!LoadArtifactManifest(JoinPath(artifact_root, kArtifactManifestName), artifact_set)) {
    return BridgeLibraryCandidate{};
  }
  std::vector<BridgeLibraryCandidate> candidates;
  AppendMatchedArtifactCandidate(runtime_key, artifact_set, CurrentPlatformTag(), expected_bridge_abi, candidates);
  if (candidates.empty()) {
    return BridgeLibraryCandidate{};
  }
  return candidates.front();
}

}  // namespace python_artifact
}  // namespace ge

#endif  // BASE_COMMON_PYTHON_RUNTIME_PYTHON_ARTIFACT_UTILS_H_
