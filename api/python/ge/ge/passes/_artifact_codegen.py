#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build a temporary Python pass bridge artifact set for the running Python."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import textwrap
from pathlib import Path
from typing import Dict, Iterable, List, Optional

if __package__:
    from ._artifact_utils import BRIDGE_ABI_VERSION
    from ._artifact_utils import PythonPassArtifact
    from ._artifact_utils import current_platform_tag
    from ._artifact_utils import current_python_tag
    from ._artifact_utils import load_artifact_manifest
else:
    artifact_utils_spec = importlib.util.spec_from_file_location(
        "_ge_pass_artifact_utils_direct",
        Path(__file__).resolve().with_name("_artifact_utils.py"),
    )
    if artifact_utils_spec is None or artifact_utils_spec.loader is None:
        raise RuntimeError("Cannot load python pass artifact utils")
    artifact_utils = importlib.util.module_from_spec(artifact_utils_spec)
    sys.modules[artifact_utils_spec.name] = artifact_utils
    artifact_utils_spec.loader.exec_module(artifact_utils)
    BRIDGE_ABI_VERSION = artifact_utils.BRIDGE_ABI_VERSION
    PythonPassArtifact = artifact_utils.PythonPassArtifact
    current_platform_tag = artifact_utils.current_platform_tag
    current_python_tag = artifact_utils.current_python_tag
    load_artifact_manifest = artifact_utils.load_artifact_manifest


REQUIRED_LIBS = ("ge_common", "graph", "register", "ge_compiler", "unified_dlog")
BRIDGE_SOURCE_NAME = "generated_bridge.cc"
NATIVE_SOURCE_NAME = "generated_native.cc"


class CodegenError(RuntimeError):
    pass


def _dedup_existing(paths: Iterable[Path]) -> List[Path]:
    result: List[Path] = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if not resolved.exists() or resolved in seen:
            continue
        seen.add(resolved)
        result.append(resolved)
    return result


def _module_dir() -> Path:
    return Path(__file__).resolve().parent


def _infer_cann_root(ge_package_dir: Path) -> Optional[Path]:
    ge_dir = ge_package_dir.resolve()
    if ge_dir.name == "ge" and ge_dir.parent.name == "site-packages" and ge_dir.parent.parent.name == "python":
        return ge_dir.parent.parent.parent
    for env_name in ("ASCEND_INSTALL_PATH", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        env_root = os.environ.get(env_name)
        if env_root:
            return Path(env_root)
    return None


def _python_include_dir() -> Path:
    include_dir = sysconfig.get_path("include") or sysconfig.get_config_var("INCLUDEPY")
    if not include_dir:
        raise CodegenError("Cannot resolve current Python include directory")
    return Path(include_dir)


def _python_library() -> Path:
    version = sysconfig.get_config_var("VERSION") or ""
    libdir = sysconfig.get_config_var("LIBDIR") or ""
    candidates = [
        sysconfig.get_config_var("LDLIBRARY"),
        sysconfig.get_config_var("INSTSONAME"),
        sysconfig.get_config_var("LIBRARY"),
        f"libpython{version}.so.1.0" if version else "",
        f"libpython{version}.so" if version else "",
    ]
    for name in candidates:
        if not name or not libdir:
            continue
        candidate = Path(libdir) / name
        if candidate.is_file() and ".so" in candidate.name:
            return candidate.resolve()
    raise CodegenError("Cannot resolve current Python shared library")


def _pybind11_include_dir() -> Path:
    try:
        import pybind11  # type: ignore
    except ImportError as err:
        raise CodegenError(
            "pybind11 is required for python pass fallback codegen. "
            "Please install pybind11 in the current Python environment."
        ) from err
    return Path(pybind11.get_include())


def _candidate_cann_include_dirs(cann_root: Optional[Path]) -> Iterable[Path]:
    if cann_root is None:
        return []
    arch_root = cann_root / "x86_64-linux"
    return (
        cann_root / "include",
        cann_root / "include" / "external",
        cann_root / "pkg_inc",
        cann_root / "pkg_inc" / "base",
        cann_root / "pkg_inc" / "common",
        cann_root / "pkg_inc" / "common" / "ge_common",
        arch_root / "include",
        arch_root / "include" / "external",
        arch_root / "pkg_inc",
        arch_root / "pkg_inc" / "base",
        arch_root / "pkg_inc" / "common",
        arch_root / "pkg_inc" / "common" / "ge_common",
    )


def _include_dirs(cann_root: Optional[Path]) -> List[Path]:
    return _dedup_existing([
        _python_include_dir(),
        _pybind11_include_dir(),
        *_candidate_cann_include_dirs(cann_root),
    ])


def _candidate_library_dirs(cann_root: Optional[Path]) -> Iterable[Path]:
    machine = platform.machine()
    dirs: List[Path] = []
    if cann_root is not None:
        arch_root = cann_root / "x86_64-linux"
        dirs.extend([
            cann_root / "lib64",
            cann_root / "devlib",
            cann_root / "devlib" / machine,
            cann_root / "devlib" / "linux" / machine,
            arch_root / "lib64",
            arch_root / "lib64" / "device" / "lib64",
            arch_root / "devlib",
            arch_root / "devlib" / "device",
            arch_root / "devlib" / machine,
            arch_root / "devlib" / "linux" / machine,
        ])
    return dirs


def _find_library(lib_name: str, cann_root: Optional[Path]) -> Path:
    filename = f"lib{lib_name}.so"
    for lib_dir in _candidate_library_dirs(cann_root):
        candidate = lib_dir / filename
        if candidate.is_file():
            return candidate.resolve()
    raise CodegenError(f"Cannot resolve required CANN library: {filename}")


def _library_files(cann_root: Optional[Path]) -> Dict[str, Path]:
    return {name: _find_library(name, cann_root) for name in REQUIRED_LIBS}


def _cmake_quote(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace("\"", "\\\"")


def _cmake_list(paths: Iterable[Path]) -> str:
    return "\n".join(f'    "{_cmake_quote(path)}"' for path in paths)


def _write_generated_sources(source_dir: Path) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / BRIDGE_SOURCE_NAME).write_text(textwrap.dedent(_BRIDGE_SOURCE), encoding="utf-8")
    (source_dir / NATIVE_SOURCE_NAME).write_text(textwrap.dedent(_NATIVE_SOURCE), encoding="utf-8")


def _write_cmake_lists(source_dir: Path, artifact_dir: Path, include_dirs: List[Path],
                       library_dirs: List[Path], libraries: Dict[str, Path], python_lib: Path) -> None:
    all_library_dirs = _dedup_existing([
        *(path.parent for path in libraries.values()),
        *library_dirs,
        python_lib.parent,
    ])
    cmake_content = f"""
cmake_minimum_required(VERSION 3.16)
project(ge_python_pass_fallback LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH "{';'.join(_cmake_quote(path) for path in all_library_dirs)}")

set(GE_PASS_INCLUDE_DIRS
{_cmake_list(include_dirs)}
)

set(GE_PASS_LINK_LIBS
    "{_cmake_quote(libraries["ge_common"])}"
    "{_cmake_quote(libraries["graph"])}"
    "{_cmake_quote(libraries["register"])}"
    "{_cmake_quote(libraries["ge_compiler"])}"
    "{_cmake_quote(libraries["unified_dlog"])}"
)

add_library(ge_python_pass_bridge SHARED "{BRIDGE_SOURCE_NAME}")
set_target_properties(ge_python_pass_bridge PROPERTIES
    OUTPUT_NAME "ge_python_pass_bridge"
    LIBRARY_OUTPUT_DIRECTORY "{_cmake_quote(artifact_dir)}"
)
target_include_directories(ge_python_pass_bridge PRIVATE ${{GE_PASS_INCLUDE_DIRS}})
target_compile_definitions(ge_python_pass_bridge PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
target_compile_options(ge_python_pass_bridge PRIVATE
    -Wall -Wextra -Wno-float-equal -Wno-missing-field-initializers
)
target_link_libraries(ge_python_pass_bridge PRIVATE ${{GE_PASS_LINK_LIBS}} "{_cmake_quote(python_lib)}")
target_link_options(ge_python_pass_bridge PRIVATE -Wl,--disable-new-dtags)

add_library(_ge_pass_native MODULE "{NATIVE_SOURCE_NAME}")
set_target_properties(_ge_pass_native PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "{_cmake_quote(artifact_dir)}"
)
target_include_directories(_ge_pass_native PRIVATE ${{GE_PASS_INCLUDE_DIRS}})
target_compile_definitions(_ge_pass_native PRIVATE
    PYBIND11_NO_ASSERT_GIL_HELD_INCREF_DECREF
    _GLIBCXX_USE_CXX11_ABI=0
)
target_compile_options(_ge_pass_native PRIVATE
    -Wall -Wextra -Wno-float-equal -Wno-missing-field-initializers
)
target_link_libraries(_ge_pass_native PRIVATE ${{GE_PASS_LINK_LIBS}})
target_link_options(_ge_pass_native PRIVATE -Wl,--export-dynamic -Wl,--disable-new-dtags)
"""
    (source_dir / "CMakeLists.txt").write_text(cmake_content, encoding="utf-8")


def _run_command(command: List[str], cwd: Path) -> None:
    completed = subprocess.run(command, cwd=os.fspath(cwd), text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise CodegenError(completed.stdout)


def _write_manifest(artifact_dir: Path, python_tag: str, platform_tag: str, bridge_abi: int) -> Path:
    manifest = {
        "python_tag": python_tag,
        "platform": platform_tag,
        "bridge_abi": bridge_abi,
        "artifacts": {
            "bridge": "libge_python_pass_bridge.so",
            "native": "_ge_pass_native.so",
        },
    }
    manifest_path = artifact_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def build_artifact_set(ge_package_dir: Path, output_root: Path, python_tag: str,
                       platform_tag: str, bridge_abi: int) -> Path:
    artifact_dir = output_root / f"{python_tag}-{platform_tag}"
    source_dir = output_root / "generated_sources"
    build_dir = output_root / "build"
    cann_root = _infer_cann_root(ge_package_dir)
    include_dirs = _include_dirs(cann_root)
    library_dirs = _dedup_existing(_candidate_library_dirs(cann_root))
    libraries = _library_files(cann_root)
    _write_generated_sources(source_dir)
    _write_cmake_lists(source_dir, artifact_dir, include_dirs, library_dirs, libraries, _python_library())
    cmake = shutil.which("cmake")
    if cmake is None:
        raise CodegenError("cmake is required for python pass fallback codegen")
    _run_command([cmake, "-S", os.fspath(source_dir), "-B", os.fspath(build_dir),
                  "-DCMAKE_BUILD_TYPE=Release"], output_root)
    _run_command([cmake, "--build", os.fspath(build_dir), "-j2"], output_root)
    shutil.rmtree(source_dir, ignore_errors=True)
    shutil.rmtree(build_dir, ignore_errors=True)
    return _write_manifest(artifact_dir, python_tag, platform_tag, bridge_abi)


def ensure_artifact(output_root: Optional[Path] = None, ge_package_dir: Optional[Path] = None) -> PythonPassArtifact:
    ge_dir = ge_package_dir or _module_dir().parent
    root = output_root or Path(tempfile.mkdtemp(prefix="ge_python_pass_fallback_"))
    manifest_path = build_artifact_set(ge_dir, root, current_python_tag(), current_platform_tag(), BRIDGE_ABI_VERSION)
    artifact = load_artifact_manifest(manifest_path)
    if artifact is None:
        raise CodegenError(f"Generated python pass artifact manifest is invalid: {manifest_path}")
    return artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ge-package-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--python-tag", default=current_python_tag())
    parser.add_argument("--platform-tag", default=current_platform_tag())
    parser.add_argument("--bridge-abi", type=int, default=BRIDGE_ABI_VERSION)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = build_artifact_set(Path(args.ge_package_dir), Path(args.output_root),
                                       args.python_tag, args.platform_tag, args.bridge_abi)
    print(os.fspath(manifest_path))


_BRIDGE_SOURCE = r'''
#include "Python.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pybind11/embed.h"
#include "pybind11/stl.h"

#include "ge/ge_api_types.h"
#include "ge/fusion/match_result.h"
#include "ge/fusion/pass/decompose_pass.h"
#include "ge/fusion/pass/fusion_base_pass.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/fusion/pattern.h"
#include "ge/fusion/pattern_matcher_config.h"
#include "graph/ascend_string.h"
#include "graph/graph.h"
#include "graph/gnode.h"
#include "register/register_custom_pass.h"

namespace ge {
namespace fusion {
namespace py = pybind11;

enum class PythonPassKind : uint32_t {
  kFusionBase = 0U,
  kPatternFusion = 1U,
  kDecompose = 2U
};

struct PythonPassDescriptor {
  std::string descriptor_key;
  std::string pass_name;
  std::string module_name;
  std::string class_name;
  CustomPassStage stage{CustomPassStage::kBeforeInferShape};
  PythonPassKind kind{PythonPassKind::kFusionBase};
  std::vector<std::string> op_types;

  bool IsValid() const {
    return (!descriptor_key.empty()) && (!pass_name.empty());
  }
};

using PythonFusionBasePassHolderCreateFn = void *(*)(const PythonPassDescriptor *pass_desc);
using PythonFusionBasePassHolderDestroyFn = void (*)(void *holder);
using PythonFusionBasePassRunFn = Status (*)(const void *holder, GraphPtr &graph, CustomPassContext &pass_context);
using PythonFusionPassGetMatcherConfigFn =
    Status (*)(const void *holder, std::unique_ptr<PatternMatcherConfig> &matcher_config);
using PythonFusionPassPatternsFn = Status (*)(const void *holder, std::vector<PatternUniqPtr> &patterns);
using PythonFusionPassMeetRequirementsFn = bool (*)(const void *holder,
                                                   const std::unique_ptr<MatchResult> &match_result);
using PythonFusionPassReplacementFn =
    Status (*)(const void *holder, const std::unique_ptr<MatchResult> &match_result, GraphUniqPtr &replacement_graph);
using PythonDecomposePassMeetRequirementsFn = bool (*)(const void *holder, const GNode &matched_node);
using PythonDecomposePassReplacementFn =
    Status (*)(const void *holder, const GNode &matched_node, GraphUniqPtr &replacement_graph);

struct PythonFusionPassCallbacks {
  PythonFusionBasePassHolderCreateFn create{nullptr};
  PythonFusionBasePassHolderDestroyFn destroy{nullptr};
  PythonFusionBasePassRunFn run{nullptr};
  PythonFusionPassGetMatcherConfigFn get_matcher_config{nullptr};
  PythonFusionPassPatternsFn patterns{nullptr};
  PythonFusionPassMeetRequirementsFn meet_requirements{nullptr};
  PythonFusionPassReplacementFn replacement{nullptr};
  PythonDecomposePassMeetRequirementsFn decompose_meet_requirements{nullptr};
  PythonDecomposePassReplacementFn decompose_replacement{nullptr};

  bool IsValid(PythonPassKind kind) const {
    if ((create == nullptr) || (destroy == nullptr)) {
      return false;
    }
    switch (kind) {
      case PythonPassKind::kFusionBase:
        return run != nullptr;
      case PythonPassKind::kPatternFusion:
        return (patterns != nullptr) && (replacement != nullptr);
      case PythonPassKind::kDecompose:
        return decompose_replacement != nullptr;
      default:
        return false;
    }
  }
};

struct PythonFusionPassRegistrar {
  bool (*register_pass)(const PythonPassDescriptor *pass_desc, const PythonFusionPassCallbacks *callbacks);
};

struct PythonFusionPassBridgeArtifactConfig {
  const char *artifact_root;
  const char *native_module_path;
};

struct PythonFusionPassBridgeApi {
  uint32_t abi_version;
  Status (*set_artifact_config)(const PythonFusionPassBridgeArtifactConfig *config);
  Status (*register_passes)(const PythonFusionPassRegistrar *registrar);
  void (*reset_bridge_state)();
  void (*shutdown_bridge)();
};

constexpr uint32_t kPythonFusionPassBridgeAbiVersion = 1U;

namespace {
constexpr const char *kBridgeModuleName = "ge.passes._bridge";
constexpr const char *kPassNativeModuleName = "ge.passes._ge_pass_native";
constexpr const char *kPassModuleName = "ge.passes";
constexpr const char *kPassKindFusionBase = "fusion_base";
constexpr const char *kEnvPythonPassPath = "ASCEND_GE_PY_PASS_PATH";

struct PythonBridgeHolder {
  std::string descriptor_key;
  std::string instance_id;
};

CustomPassStage ParseCustomPassStage(const std::string &stage_name) {
  static const std::map<std::string, CustomPassStage> kStageMap = {
      {"BeforeInferShape", CustomPassStage::kBeforeInferShape},
      {"AfterInferShape", CustomPassStage::kAfterInferShape},
      {"AfterAssignLogicStream", CustomPassStage::kAfterAssignLogicStream},
      {"AfterBuiltinFusionPass", CustomPassStage::kAfterBuiltinFusionPass},
      {"AfterOriginGraphOptimize", CustomPassStage::kAfterOriginGraphOptimize},
      {"CompatibleInherited", CustomPassStage::kCompatibleInherited},
  };
  const auto iter = kStageMap.find(stage_name);
  return (iter == kStageMap.cend()) ? CustomPassStage::kInvalid : iter->second;
}

bool ParsePythonPassKind(const std::string &kind_name, PythonPassKind &kind) {
  if (kind_name == kPassKindFusionBase) {
    kind = PythonPassKind::kFusionBase;
    return true;
  }
  if (kind_name == "pattern_fusion") {
    kind = PythonPassKind::kPatternFusion;
    return true;
  }
  if (kind_name == "decompose") {
    kind = PythonPassKind::kDecompose;
    return true;
  }
  return false;
}

class PythonFusionPassPybindBridge {
 public:
  static PythonFusionPassPybindBridge &GetInstance() {
    static PythonFusionPassPybindBridge instance;
    return instance;
  }

  Status SetArtifactConfig(const PythonFusionPassBridgeArtifactConfig *config) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (bridge_module_ && (!bridge_module_.is_none())) {
      return FAILED;
    }
    artifact_root_ = ((config == nullptr) || (config->artifact_root == nullptr)) ? "" : config->artifact_root;
    native_module_path_ =
        ((config == nullptr) || (config->native_module_path == nullptr)) ? "" : config->native_module_path;
    return SUCCESS;
  }

  Status RegisterPythonPasses(const PythonFusionPassRegistrar &registrar) {
    const auto prepare_ret = EnsureBridgeReady();
    if (prepare_ret != SUCCESS) {
      return prepare_ret;
    }
    py::gil_scoped_acquire gil;
    py::object descriptors_obj = bridge_module_.attr("load_and_get_pass_descriptors")();
    const py::list descriptor_list = descriptors_obj.cast<py::list>();
    for (const auto &item : descriptor_list) {
      PythonPassDescriptor pass_desc;
      const auto parse_ret = ParseDescriptor(item.cast<py::dict>(), pass_desc);
      if (parse_ret != SUCCESS) {
        return parse_ret;
      }
      const auto callbacks = GetCallbacks(pass_desc.kind);
      if ((registrar.register_pass == nullptr) || (!registrar.register_pass(&pass_desc, &callbacks))) {
        return FAILED;
      }
    }
    return SUCCESS;
  }

  void ResetBridgeState() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (Py_IsInitialized() == 0) {
      return;
    }
    py::gil_scoped_acquire gil;
    ResetBridgeStateUnlocked();
  }

  void Shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (Py_IsInitialized() != 0) {
      py::gil_scoped_acquire gil;
      ResetBridgeStateUnlocked();
    }
    if (owns_interpreter_ && (Py_IsInitialized() != 0)) {
      py::finalize_interpreter();
    }
    owns_interpreter_ = false;
  }

  void *CreateHolder(const PythonPassDescriptor &pass_desc) {
    if (EnsureBridgeReady() != SUCCESS) {
      return nullptr;
    }
    py::gil_scoped_acquire gil;
    const std::string instance_id = BuildInstanceId(pass_desc.descriptor_key);
    const bool created = bridge_module_.attr("create_pass_holder")(instance_id, pass_desc.descriptor_key).cast<bool>();
    if (!created) {
      return nullptr;
    }
    return new (std::nothrow) PythonBridgeHolder{pass_desc.descriptor_key, instance_id};
  }

  void DestroyHolder(PythonBridgeHolder *holder) {
    if (holder == nullptr) {
      return;
    }
    if (Py_IsInitialized() != 0) {
      py::gil_scoped_acquire gil;
      try {
        EnsureBridgeModuleUnlocked();
        (void)bridge_module_.attr("destroy_pass_holder")(holder->instance_id);
      } catch (const py::error_already_set &) {
      }
    }
    delete holder;
  }

  Status Run(const PythonBridgeHolder *holder, const GraphPtr &graph, CustomPassContext &pass_context) {
    if (holder == nullptr) {
      pass_context.SetErrorMessage(AscendString("python bridge holder is null"));
      return FAILED;
    }
    const auto prepare_ret = EnsureBridgeReady();
    if (prepare_ret != SUCCESS) {
      return prepare_ret;
    }
    py::gil_scoped_acquire gil;
    try {
      py::object result = bridge_module_.attr("run_fusion_base_pass")(holder->instance_id,
                                                                      BuildPythonGraph(graph),
                                                                      BuildPythonPassContext(pass_context));
      return TranslateRunResult(result, pass_context);
    } catch (const py::error_already_set &err) {
      pass_context.SetErrorMessage(AscendString(err.what()));
      return FAILED;
    }
  }

  Status GetPatternMatcherConfig(const PythonBridgeHolder *holder,
                                 std::unique_ptr<PatternMatcherConfig> &matcher_config) {
    matcher_config.reset();
    if (holder == nullptr) {
      return FAILED;
    }
    const auto prepare_ret = EnsureBridgeReady();
    if (prepare_ret != SUCCESS) {
      return prepare_ret;
    }
    py::gil_scoped_acquire gil;
    py::object result = bridge_module_.attr("get_pattern_matcher_config")(holder->instance_id);
    if (result.is_none()) {
      return SUCCESS;
    }
    auto *config_ptr = reinterpret_cast<PatternMatcherConfig *>(result.cast<uintptr_t>());
    if (config_ptr == nullptr) {
      return FAILED;
    }
    matcher_config.reset(config_ptr);
    return SUCCESS;
  }

  Status GetPatterns(const PythonBridgeHolder *holder, std::vector<PatternUniqPtr> &patterns) {
    if (holder == nullptr) {
      return FAILED;
    }
    const auto prepare_ret = EnsureBridgeReady();
    if (prepare_ret != SUCCESS) {
      return prepare_ret;
    }
    py::gil_scoped_acquire gil;
    py::list pattern_list = bridge_module_.attr("get_pass_patterns")(holder->instance_id);
    for (const auto &item : pattern_list) {
      auto *pattern_ptr = reinterpret_cast<Pattern *>(item.cast<uintptr_t>());
      if (pattern_ptr == nullptr) {
        return FAILED;
      }
      patterns.emplace_back(pattern_ptr);
    }
    return SUCCESS;
  }

  bool CallMeetRequirements(const PythonBridgeHolder *holder, const std::unique_ptr<MatchResult> &match_result) {
    if ((holder == nullptr) || (match_result == nullptr)) {
      return false;
    }
    if (EnsureBridgeReady() != SUCCESS) {
      return false;
    }
    py::gil_scoped_acquire gil;
    return bridge_module_.attr("call_meet_requirements")(
        holder->instance_id, py::int_(reinterpret_cast<uintptr_t>(match_result.get()))).cast<bool>();
  }

  Status CallReplacement(const PythonBridgeHolder *holder, const std::unique_ptr<MatchResult> &match_result,
                         GraphUniqPtr &replacement_graph) {
    if (holder == nullptr) {
      return FAILED;
    }
    const auto prepare_ret = EnsureBridgeReady();
    if (prepare_ret != SUCCESS) {
      return prepare_ret;
    }
    py::gil_scoped_acquire gil;
    py::object result = bridge_module_.attr("call_replacement")(
        holder->instance_id, py::int_(reinterpret_cast<uintptr_t>(match_result.get())));
    if (result.is_none()) {
      return FAILED;
    }
    auto *graph_ptr = reinterpret_cast<Graph *>(result.cast<uintptr_t>());
    if (graph_ptr == nullptr) {
      return FAILED;
    }
    replacement_graph = GraphUniqPtr(graph_ptr);
    return SUCCESS;
  }

  bool CallDecomposeMeetRequirements(const PythonBridgeHolder *holder, const GNode &matched_node) {
    if (holder == nullptr) {
      return false;
    }
    if (EnsureBridgeReady() != SUCCESS) {
      return false;
    }
    py::gil_scoped_acquire gil;
    return bridge_module_.attr("call_decompose_meet_requirements")(
        holder->instance_id, py::int_(reinterpret_cast<uintptr_t>(&matched_node))).cast<bool>();
  }

  Status CallDecomposeReplacement(const PythonBridgeHolder *holder, const GNode &matched_node,
                                  GraphUniqPtr &replacement_graph) {
    if (holder == nullptr) {
      return FAILED;
    }
    const auto prepare_ret = EnsureBridgeReady();
    if (prepare_ret != SUCCESS) {
      return prepare_ret;
    }
    py::gil_scoped_acquire gil;
    py::object result = bridge_module_.attr("call_decompose_replacement")(
        holder->instance_id, py::int_(reinterpret_cast<uintptr_t>(&matched_node)));
    if (result.is_none()) {
      return FAILED;
    }
    auto *graph_ptr = reinterpret_cast<Graph *>(result.cast<uintptr_t>());
    if (graph_ptr == nullptr) {
      return FAILED;
    }
    replacement_graph = GraphUniqPtr(graph_ptr);
    return SUCCESS;
  }

 private:
  Status EnsureBridgeReady() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (Py_IsInitialized() == 0) {
      py::initialize_interpreter();
      owns_interpreter_ = true;
    }
    py::gil_scoped_acquire gil;
    SyncProcessEnvToPythonUnlocked();
    EnsureBridgeModuleUnlocked();
    return SUCCESS;
  }

  void EnsureBridgeModuleUnlocked() {
    if (bridge_module_ && (!bridge_module_.is_none())) {
      return;
    }
    py::object pass_native_module = LoadPassNativeModuleUnlocked();
    (void)pass_native_module;
    bridge_module_ = py::module_::import(kBridgeModuleName);
  }

  py::object LoadPassNativeModuleUnlocked() const {
    if (native_module_path_.empty()) {
      return py::module_::import(kPassNativeModuleName);
    }
    py::module_ sys_module = py::module_::import("sys");
    py::dict modules = sys_module.attr("modules");
    py::object module_name = py::str(kPassNativeModuleName);
    py::object loaded_module = modules.attr("get")(module_name, py::none());
    if (!loaded_module.is_none()) {
      return loaded_module;
    }
    py::module_ importlib_util = py::module_::import("importlib.util");
    py::object spec = importlib_util.attr("spec_from_file_location")(module_name, py::str(native_module_path_));
    if (spec.is_none()) {
      throw std::runtime_error("cannot create import spec for " + native_module_path_);
    }
    py::object module = importlib_util.attr("module_from_spec")(spec);
    modules[module_name] = module;
    try {
      spec.attr("loader").attr("exec_module")(module);
    } catch (...) {
      (void)modules.attr("pop")(module_name, py::none());
      throw;
    }
    return module;
  }

  void ResetBridgeStateUnlocked() {
    try {
      EnsureBridgeModuleUnlocked();
      (void)bridge_module_.attr("clear_pass_holders")();
      (void)bridge_module_.attr("clear_loaded_pass_modules")();
      (void)py::module_::import(kPassModuleName).attr("clear_registered_passes")();
    } catch (const py::error_already_set &) {
    }
    bridge_module_ = py::object();
    try {
      (void)py::module_::import("gc").attr("collect")();
    } catch (const py::error_already_set &) {
    }
  }

  static void ClearPythonEnvVarUnlocked() {
    py::module_ os_module = py::module_::import("os");
    py::object environ = os_module.attr("environ");
    (void)environ.attr("pop")(py::str(kEnvPythonPassPath), py::none());
  }

  static void SyncProcessEnvToPythonUnlocked() {
    const char *env_value = std::getenv(kEnvPythonPassPath);
    const bool has_env_value = (env_value != nullptr);
    const std::string env_value_str = has_env_value ? std::string(env_value) : std::string();
    ClearPythonEnvVarUnlocked();
    if (!has_env_value) {
      return;
    }
    py::module_ os_module = py::module_::import("os");
    py::object environ = os_module.attr("environ");
    environ[py::str(kEnvPythonPassPath)] = py::str(env_value_str);
  }

  std::string BuildInstanceId(const std::string &descriptor_key) {
    const uint64_t sequence = ++instance_seq_;
    std::ostringstream oss;
    oss << descriptor_key << "#" << sequence;
    return oss.str();
  }

  static Status ParseDescriptor(const py::dict &descriptor_dict, PythonPassDescriptor &pass_desc) {
    pass_desc.descriptor_key = py::str(descriptor_dict["descriptor_key"]);
    pass_desc.pass_name = py::str(descriptor_dict["pass_name"]);
    pass_desc.module_name = py::str(descriptor_dict["module_name"]);
    pass_desc.class_name = py::str(descriptor_dict["class_name"]);
    pass_desc.stage = ParseCustomPassStage(py::str(descriptor_dict["stage"]));
    if (pass_desc.stage == CustomPassStage::kInvalid) {
      return FAILED;
    }
    PythonPassKind kind;
    if (!ParsePythonPassKind(py::str(descriptor_dict["kind"]), kind)) {
      return FAILED;
    }
    pass_desc.kind = kind;
    if (descriptor_dict.contains("op_types")) {
      pass_desc.op_types = descriptor_dict["op_types"].cast<std::vector<std::string>>();
    }
    return pass_desc.IsValid() ? SUCCESS : FAILED;
  }

  static py::object BuildPythonGraph(const GraphPtr &graph) {
    if (graph == nullptr) {
      return py::none();
    }
    py::module_ ctypes_module = py::module_::import("ctypes");
    py::module_ graph_module = py::module_::import("ge.graph");
    py::object graph_type = graph_module.attr("Graph");
    py::object graph_handle = ctypes_module.attr("c_void_p")(py::int_(reinterpret_cast<uintptr_t>(graph.get())));
    py::capsule graph_owner(new (std::nothrow) GraphPtr(graph), [](void *ptr) {
      delete static_cast<GraphPtr *>(ptr);
    });
    return graph_type.attr("_create_from")(graph_handle, py::bool_(false), graph_owner);
  }

  static py::object BuildPythonPassContext(CustomPassContext &pass_context) {
    return py::cast(&pass_context, py::return_value_policy::reference);
  }

  static Status TranslateRunResult(const py::object &result, CustomPassContext &pass_context) {
    if (result.is_none()) {
      return SUCCESS;
    }
    if (py::isinstance<py::bool_>(result)) {
      return result.cast<bool>() ? SUCCESS : FAILED;
    }
    if (py::isinstance<py::int_>(result)) {
      return static_cast<Status>(result.cast<uint32_t>());
    }
    pass_context.SetErrorMessage(AscendString("python pass returned unsupported type"));
    return FAILED;
  }

  static void SetCommonCallbacks(PythonFusionPassCallbacks &callbacks) {
    callbacks.create = [](const PythonPassDescriptor *pass_desc) -> void *{
      if (pass_desc == nullptr) {
        return nullptr;
      }
      return PythonFusionPassPybindBridge::GetInstance().CreateHolder(*pass_desc);
    };
    callbacks.destroy = [](void *holder) {
      PythonFusionPassPybindBridge::GetInstance().DestroyHolder(static_cast<PythonBridgeHolder *>(holder));
    };
  }

  static void SetFusionBaseCallbacks(PythonFusionPassCallbacks &callbacks) {
    callbacks.run = [](const void *holder, GraphPtr &graph, CustomPassContext &pass_context) -> Status {
      return PythonFusionPassPybindBridge::GetInstance().Run(static_cast<const PythonBridgeHolder *>(holder),
                                                             graph, pass_context);
    };
  }

  static void SetPatternFusionCallbacks(PythonFusionPassCallbacks &callbacks) {
    callbacks.get_matcher_config = [](const void *holder,
                                      std::unique_ptr<PatternMatcherConfig> &matcher_config) -> Status {
      return PythonFusionPassPybindBridge::GetInstance().GetPatternMatcherConfig(
          static_cast<const PythonBridgeHolder *>(holder), matcher_config);
    };
    callbacks.patterns = [](const void *holder, std::vector<PatternUniqPtr> &patterns) -> Status {
      return PythonFusionPassPybindBridge::GetInstance().GetPatterns(
          static_cast<const PythonBridgeHolder *>(holder), patterns);
    };
    callbacks.meet_requirements = [](const void *holder,
                                      const std::unique_ptr<MatchResult> &match_result) -> bool {
      return PythonFusionPassPybindBridge::GetInstance().CallMeetRequirements(
          static_cast<const PythonBridgeHolder *>(holder), match_result);
    };
    callbacks.replacement =
        [](const void *holder, const std::unique_ptr<MatchResult> &match_result,
           GraphUniqPtr &replacement_graph) -> Status {
          return PythonFusionPassPybindBridge::GetInstance().CallReplacement(
              static_cast<const PythonBridgeHolder *>(holder), match_result, replacement_graph);
        };
  }

  static void SetDecomposeCallbacks(PythonFusionPassCallbacks &callbacks) {
    callbacks.decompose_meet_requirements = [](const void *holder, const GNode &matched_node) -> bool {
      return PythonFusionPassPybindBridge::GetInstance().CallDecomposeMeetRequirements(
          static_cast<const PythonBridgeHolder *>(holder), matched_node);
    };
    callbacks.decompose_replacement =
        [](const void *holder, const GNode &matched_node, GraphUniqPtr &replacement_graph) -> Status {
          return PythonFusionPassPybindBridge::GetInstance().CallDecomposeReplacement(
              static_cast<const PythonBridgeHolder *>(holder), matched_node, replacement_graph);
        };
  }

  static PythonFusionPassCallbacks GetCallbacks(const PythonPassKind kind) {
    PythonFusionPassCallbacks callbacks;
    SetCommonCallbacks(callbacks);
    switch (kind) {
      case PythonPassKind::kFusionBase:
        SetFusionBaseCallbacks(callbacks);
        break;
      case PythonPassKind::kPatternFusion:
        SetPatternFusionCallbacks(callbacks);
        break;
      case PythonPassKind::kDecompose:
        SetDecomposeCallbacks(callbacks);
        break;
      default:
        break;
    }
    return callbacks;
  }

  std::mutex mutex_;
  std::atomic<uint64_t> instance_seq_{0U};
  py::object bridge_module_;
  std::string artifact_root_;
  std::string native_module_path_;
  bool owns_interpreter_{false};
};
}  // namespace

Status SetPythonPassBridgeArtifactConfig(const PythonFusionPassBridgeArtifactConfig *config) {
  return PythonFusionPassPybindBridge::GetInstance().SetArtifactConfig(config);
}

Status RegisterPythonPassesFromBridge(const PythonFusionPassRegistrar *registrar) {
  if (registrar == nullptr) {
    return FAILED;
  }
  return PythonFusionPassPybindBridge::GetInstance().RegisterPythonPasses(*registrar);
}

void ResetPythonPassBridgeState() {
  PythonFusionPassPybindBridge::GetInstance().ResetBridgeState();
}

void ShutdownPythonPassBridge() {
  PythonFusionPassPybindBridge::GetInstance().Shutdown();
}
}  // namespace fusion
}  // namespace ge

extern "C" __attribute__((visibility("default")))
const ge::fusion::PythonFusionPassBridgeApi *GeGetPythonFusionPassBridgeApi() {
  static const ge::fusion::PythonFusionPassBridgeApi kBridgeApi = {
      ge::fusion::kPythonFusionPassBridgeAbiVersion,
      &ge::fusion::SetPythonPassBridgeArtifactConfig,
      &ge::fusion::RegisterPythonPassesFromBridge,
      &ge::fusion::ResetPythonPassBridgeState,
      &ge::fusion::ShutdownPythonPassBridge,
  };
  return &kBridgeApi;
}
'''


_NATIVE_SOURCE = r'''
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "pybind11/pybind11.h"
#include "pybind11/stl.h"

#include "ge/fusion/graph_rewriter.h"
#include "ge/fusion/match_result.h"
#include "ge/fusion/pattern.h"
#include "ge/fusion/pattern_matcher_config.h"
#include "ge/fusion/subgraph_boundary.h"
#include "graph/ascend_string.h"
#include "graph/gnode.h"
#include "graph/graph.h"
#include "register/register_custom_pass.h"

namespace py = pybind11;

namespace ge {
namespace python_pass_native {
namespace {
using ::ge::fusion::MatchResult;
using ::ge::fusion::NodeIo;
using ::ge::fusion::Pattern;
using ::ge::fusion::PatternMatcherConfig;
using ::ge::fusion::PatternMatcherConfigBuilder;
using ::ge::fusion::SubgraphBoundary;
using ::ge::fusion::SubgraphInput;
using ::ge::fusion::SubgraphOutput;
using ::ge::fusion::SubgraphRewriter;

std::string AscendStringToString(const AscendString &ascend_str) {
  return std::string(ascend_str.GetString());
}

AscendString StringToAscendString(const std::string &str) {
  return AscendString(str.c_str());
}

uintptr_t ExtractPointerValue(const py::handle &handle_obj) {
  if (handle_obj.is_none()) {
    return 0U;
  }
  if (py::isinstance<py::int_>(handle_obj)) {
    return handle_obj.cast<uintptr_t>();
  }
  if (py::hasattr(handle_obj, "value")) {
    py::object value_obj = handle_obj.attr("value");
    if (!value_obj.is_none()) {
      return value_obj.cast<uintptr_t>();
    }
  }
  throw std::runtime_error("Unsupported pointer handle object");
}

py::object BuildPointerObject(uintptr_t pointer_value) {
  py::module_ ctypes_module = py::module_::import("ctypes");
  return ctypes_module.attr("c_void_p")(py::int_(pointer_value));
}

Graph *BorrowGraphFromPython(const py::handle &graph_obj) {
  if (!py::hasattr(graph_obj, "_handle")) {
    throw std::runtime_error("Graph object must carry _handle");
  }
  return reinterpret_cast<Graph *>(ExtractPointerValue(graph_obj.attr("_handle")));
}

GNode *BorrowNodeFromPython(const py::handle &node_obj) {
  if (!py::hasattr(node_obj, "_handle")) {
    throw std::runtime_error("Node object must carry _handle");
  }
  return reinterpret_cast<GNode *>(ExtractPointerValue(node_obj.attr("_handle")));
}

void InvalidatePythonGraph(py::object graph_obj) {
  if (py::hasattr(graph_obj, "_owns_handle")) {
    graph_obj.attr("_owns_handle") = py::bool_(false);
  }
  if (py::hasattr(graph_obj, "_handle")) {
    graph_obj.attr("_handle") = py::none();
  }
  if (py::hasattr(graph_obj, "_owner")) {
    graph_obj.attr("_owner") = py::none();
  }
}

py::object BuildPythonNode(const GNode &node) {
  auto node_copy = std::make_unique<GNode>(node);
  py::module_ graph_module = py::module_::import("ge.graph");
  py::object node_type = graph_module.attr("Node");
  py::object python_node =
      node_type.attr("_create_from")(BuildPointerObject(reinterpret_cast<uintptr_t>(node_copy.get())),
                                     py::bool_(true));
  (void)node_copy.release();
  return python_node;
}

py::object BuildPythonNodeIo(const NodeIo &node_output) {
  py::module_ pattern_module = py::module_::import("ge.passes.pattern");
  py::object node_io_type = pattern_module.attr("NodeIo");
  return node_io_type(BuildPythonNode(node_output.node), py::int_(node_output.index));
}

NodeIo ParseNodeIo(const py::handle &source_obj, const py::object &index_obj) {
  py::object node_obj;
  int64_t output_index = 0;
  if (py::hasattr(source_obj, "node") && py::hasattr(source_obj, "index") && index_obj.is_none()) {
    node_obj = source_obj.attr("node");
    output_index = source_obj.attr("index").cast<int64_t>();
  } else {
    node_obj = py::reinterpret_borrow<py::object>(source_obj);
    output_index = index_obj.is_none() ? 0L : index_obj.cast<int64_t>();
  }
  auto *node_ptr = BorrowNodeFromPython(node_obj);
  if (node_ptr == nullptr) {
    throw std::runtime_error("Node handle is empty");
  }
  return NodeIo{*node_ptr, output_index};
}

class NativePattern {
 public:
  explicit NativePattern(py::object graph_obj) {
    auto *graph_ptr = BorrowGraphFromPython(graph_obj);
    if (graph_ptr == nullptr) {
      throw std::runtime_error("Pattern graph handle is empty");
    }
    try {
      pattern_ = std::make_unique<Pattern>(std::move(*graph_ptr));
    } catch (...) {
      delete graph_ptr;
      throw;
    }
    delete graph_ptr;
    InvalidatePythonGraph(std::move(graph_obj));
  }

  NativePattern &CaptureTensor(const py::object &source_obj, const py::object &index_obj) {
    EnsureValid();
    pattern_->CaptureTensor(ParseNodeIo(source_obj, index_obj));
    return *this;
  }

  py::list GetCapturedTensors() const {
    EnsureValid();
    std::vector<NodeIo> captured_tensors;
    const auto ret = pattern_->GetCapturedTensors(captured_tensors);
    if (ret != GRAPH_SUCCESS) {
      throw std::runtime_error("Failed to get captured tensors from Pattern");
    }
    py::list result;
    for (const auto &captured_tensor : captured_tensors) {
      result.append(BuildPythonNodeIo(captured_tensor));
    }
    return result;
  }

  uintptr_t Release() {
    EnsureValid();
    return reinterpret_cast<uintptr_t>(pattern_.release());
  }

  bool IsValid() const {
    return pattern_ != nullptr;
  }

 private:
  void EnsureValid() const {
    if (pattern_ == nullptr) {
      throw std::runtime_error("Pattern handle has been released");
    }
  }

  std::unique_ptr<Pattern> pattern_;
};

class BorrowedMatchResult {
 public:
  explicit BorrowedMatchResult(MatchResult *match_result) : match_result_(match_result) {}

  py::list GetMatchedNodes() const {
    EnsureValid();
    py::list result;
    for (const auto &matched_node : match_result_->GetMatchedNodes()) {
      result.append(BuildPythonNode(matched_node));
    }
    return result;
  }

  py::object GetCapturedTensor(size_t capture_index) const {
    EnsureValid();
    NodeIo node_output;
    const auto ret = match_result_->GetCapturedTensor(capture_index, node_output);
    if (ret != GRAPH_SUCCESS) {
      throw std::runtime_error("Failed to get captured tensor from MatchResult");
    }
    return BuildPythonNodeIo(node_output);
  }

  std::string GetPatternGraphName() const {
    EnsureValid();
    AscendString graph_name;
    if (match_result_->GetPatternGraph().GetName(graph_name) != GRAPH_SUCCESS) {
      throw std::runtime_error("Failed to get pattern graph name from MatchResult");
    }
    return AscendStringToString(graph_name);
  }

  std::string ToString() const {
    EnsureValid();
    return AscendStringToString(match_result_->ToAscendString());
  }

  void Invalidate() {
    valid_ = false;
    match_result_ = nullptr;
  }

 private:
  void EnsureValid() const {
    if ((!valid_) || (match_result_ == nullptr)) {
      throw std::runtime_error("MatchResult handle has expired");
    }
  }

  MatchResult *match_result_{nullptr};
  bool valid_{true};
};

BorrowedMatchResult BorrowMatchResult(uintptr_t match_result_handle) {
  if (match_result_handle == 0U) {
    throw std::runtime_error("MatchResult handle cannot be null");
  }
  return BorrowedMatchResult(reinterpret_cast<MatchResult *>(match_result_handle));
}

class NativePatternMatcherConfig {
 public:
  explicit NativePatternMatcherConfig(std::shared_ptr<PatternMatcherConfig> config) : config_(std::move(config)) {}

  bool IsEnableConstValueMatch() const {
    return (config_ != nullptr) && config_->IsEnableConstValueMatch();
  }

  bool IsEnableIrAttrMatch() const {
    return (config_ != nullptr) && config_->IsEnableIrAttrMatch();
  }

  std::unique_ptr<PatternMatcherConfig> Clone() const {
    if (config_ == nullptr) {
      return nullptr;
    }
    return std::make_unique<PatternMatcherConfig>(*config_);
  }

 private:
  std::shared_ptr<PatternMatcherConfig> config_;
};

class NativePatternMatcherConfigBuilder {
 public:
  NativePatternMatcherConfigBuilder &EnableConstValueMatch() {
    builder_.EnableConstValueMatch();
    return *this;
  }

  NativePatternMatcherConfigBuilder &EnableIrAttrMatch() {
    builder_.EnableIrAttrMatch();
    return *this;
  }

  NativePatternMatcherConfig Build() const {
    auto config = builder_.Build();
    if (config == nullptr) {
      throw std::runtime_error("Failed to build PatternMatcherConfig");
    }
    return NativePatternMatcherConfig(std::shared_ptr<PatternMatcherConfig>(std::move(config)));
  }

 private:
  PatternMatcherConfigBuilder builder_;
};

uintptr_t ClonePatternMatcherConfigHandle(const NativePatternMatcherConfig &config) {
  auto config_copy = config.Clone();
  return reinterpret_cast<uintptr_t>(config_copy.release());
}

py::object BorrowNode(uintptr_t node_handle) {
  if (node_handle == 0U) {
    throw std::runtime_error("Node handle cannot be null");
  }
  const auto *node_ptr = reinterpret_cast<GNode *>(node_handle);
  return BuildPythonNode(*node_ptr);
}

uintptr_t ReleaseGraph(py::object graph_obj) {
  auto *graph_ptr = BorrowGraphFromPython(graph_obj);
  if (graph_ptr == nullptr) {
    throw std::runtime_error("Graph handle is empty");
  }
  InvalidatePythonGraph(std::move(graph_obj));
  return reinterpret_cast<uintptr_t>(graph_ptr);
}

NodeIo BuildNodeIo(const py::handle &node_obj, int64_t index) {
  auto *node_ptr = BorrowNodeFromPython(node_obj);
  if (node_ptr == nullptr) {
    throw std::runtime_error("Node handle is empty");
  }
  return NodeIo{*node_ptr, index};
}
}  // namespace

PYBIND11_MODULE(_ge_pass_native, m) {
  py::class_<CustomPassContext>(m, "PassContext", "Pass context view on Python side")
      .def("get_pass_name", [](CustomPassContext &context) -> std::string {
        return AscendStringToString(context.GetPassName());
      })
      .def("get_error_message", [](CustomPassContext &context) -> std::string {
        return AscendStringToString(context.GetErrorMessage());
      })
      .def("set_error_message", [](CustomPassContext &context, const std::string &error_message) {
        context.SetErrorMessage(StringToAscendString(error_message));
      }, py::arg("error_message"))
      .def("set_pass_name", [](CustomPassContext &context, const std::string &pass_name) {
        context.SetPassName(StringToAscendString(pass_name));
      }, py::arg("pass_name"))
      .def("get_option_value", [](CustomPassContext &context, const std::string &option_key) -> std::string {
        AscendString option_value;
        if (context.GetOptionValue(StringToAscendString(option_key), option_value) != GRAPH_SUCCESS) {
          throw std::runtime_error("Option key not found: " + option_key);
        }
        return AscendStringToString(option_value);
      }, py::arg("option_key"));

  py::class_<NativePattern>(m, "Pattern", "Pattern template used for matching in target graph")
      .def(py::init<py::object>(), py::arg("graph"))
      .def("capture_tensor", &NativePattern::CaptureTensor, py::return_value_policy::reference_internal,
           py::arg("source"), py::arg("index") = py::none(), "Record a capture tensor")
      .def("get_captured_tensors", &NativePattern::GetCapturedTensors, "Get captured tensor list")
      .def("release", &NativePattern::Release, "Release resource ownership")
      .def("is_valid", &NativePattern::IsValid, "Check if the object is valid");

  py::class_<BorrowedMatchResult>(m, "MatchResult", "Pattern matching result")
      .def("get_matched_nodes", &BorrowedMatchResult::GetMatchedNodes, "Get list of matched nodes")
      .def("get_captured_tensor", &BorrowedMatchResult::GetCapturedTensor, py::arg("capture_index"),
           "Get captured tensor at specified index")
      .def("get_pattern_graph_name", &BorrowedMatchResult::GetPatternGraphName, "Get pattern graph name")
      .def("_invalidate", &BorrowedMatchResult::Invalidate)
      .def("__str__", &BorrowedMatchResult::ToString);

  py::class_<NativePatternMatcherConfig>(m, "PatternMatcherConfig", "Pattern matcher configuration")
      .def("is_enable_const_value_match", &NativePatternMatcherConfig::IsEnableConstValueMatch,
           "Check if const value matching is enabled")
      .def("is_enable_ir_attr_match", &NativePatternMatcherConfig::IsEnableIrAttrMatch,
           "Check if IR attribute matching is enabled");

  py::class_<NativePatternMatcherConfigBuilder>(m, "PatternMatcherConfigBuilder",
                                                "Pattern matcher configuration builder")
      .def(py::init<>())
      .def("enable_const_value_match", &NativePatternMatcherConfigBuilder::EnableConstValueMatch,
           py::return_value_policy::reference_internal, "Enable const value matching")
      .def("enable_ir_attr_match", &NativePatternMatcherConfigBuilder::EnableIrAttrMatch,
           py::return_value_policy::reference_internal, "Enable IR attribute matching")
      .def("build", &NativePatternMatcherConfigBuilder::Build);

  py::class_<SubgraphInput>(m, "SubgraphInput",
                            "Describe a subgraph input")
      .def(py::init<>())
      .def(py::init([](py::iterable node_inputs) {
        std::vector<NodeIo> inputs;
        for (py::handle item : node_inputs) {
          if (!py::isinstance<py::tuple>(item) || (py::len(item) != 2)) {
            throw std::runtime_error("SubgraphInput expects iterable of (node, index)");
          }
          py::tuple tup = py::reinterpret_borrow<py::tuple>(item);
          inputs.emplace_back(BuildNodeIo(tup[0], tup[1].cast<int64_t>()));
        }
        return SubgraphInput(std::move(inputs));
      }))
      .def("add_input", [](SubgraphInput &self, const py::handle &node, int64_t out_index) -> uint32_t {
        return static_cast<uint32_t>(self.AddInput(BuildNodeIo(node, out_index)));
      }, py::arg("node"), py::arg("out_index"), "Append an input anchor");

  py::class_<SubgraphOutput>(m, "SubgraphOutput", "Describe a subgraph output")
      .def(py::init<>())
      .def(py::init([](const py::handle &node, int64_t out_index) {
        return SubgraphOutput(BuildNodeIo(node, out_index));
      }), py::arg("node"), py::arg("out_index"))
      .def("set_output", [](SubgraphOutput &self, const py::handle &node, int64_t out_index) -> uint32_t {
        return static_cast<uint32_t>(self.SetOutput(BuildNodeIo(node, out_index)));
      }, py::arg("node"), py::arg("out_index"), "Set output anchor");

  py::class_<SubgraphBoundary>(m, "SubgraphBoundary", "Describe input/output boundary of subgraph to be replaced")
      .def(py::init<>())
      .def("add_input", [](SubgraphBoundary &self, int64_t index, const SubgraphInput &input) -> uint32_t {
        return static_cast<uint32_t>(self.AddInput(index, input));
      }, py::arg("index"), py::arg("input"), "Bind the index-th boundary input to SubgraphInput")
      .def("add_output", [](SubgraphBoundary &self, int64_t index, const SubgraphOutput &output) -> uint32_t {
        return static_cast<uint32_t>(self.AddOutput(index, output));
      }, py::arg("index"), py::arg("output"), "Bind the index-th boundary output to SubgraphOutput");

  py::class_<SubgraphRewriter>(m, "SubgraphRewriter", "Subgraph rewriter")
      .def_static("replace", [](const SubgraphBoundary &boundary, const py::handle &replacement_graph) -> uint32_t {
        auto *graph_ptr = BorrowGraphFromPython(replacement_graph);
        if (graph_ptr == nullptr) {
          throw std::runtime_error("Graph handle is empty");
        }
        return static_cast<uint32_t>(SubgraphRewriter::Replace(boundary, *graph_ptr));
      }, py::arg("boundary"), py::arg("replacement"), "Execute subgraph replacement");

  m.def("borrow_match_result", &BorrowMatchResult, py::arg("match_result_handle"));
  m.def("borrow_node", &BorrowNode, py::arg("node_handle"));
  m.def("clone_pattern_matcher_config", &ClonePatternMatcherConfigHandle, py::arg("config"));
  m.def("release_graph", &ReleaseGraph, py::arg("graph"));
}

}  // namespace python_pass_native
}  // namespace ge
'''


def _run_main() -> None:
    try:
        main()
    except CodegenError as err:
        print(str(err), file=sys.stderr)
        raise SystemExit(1) from err


if __name__ == "__main__":
    _run_main()
