/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <cstdio>
#include <unistd.h>
#include "common/share_graph.h"
#include "es_ge_test_ops.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"
#include "nlohmann/json.hpp"

#include "stub/gert_runtime_stub.h"
#include "ge/fusion/pattern.h"
#include "common/topo_checker.h"
#include "ge/fusion/pass/fusion_pass_reg.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "register/custom_pass_context_impl.h"
#include "graph/ge_local_context.h"
#include "compiler/graph/fusion/pass/fusion_pass_executor.h"
#include "register/optimization_option_registry.h"

// 单例，为了保证ut效果，需要清理其成员
#define private public
#include "compiler/graph/fusion/pass/pass_registry.h"
#include "ge/fusion/pass/decompose_pass.h"
#undef private
#include "compiler/graph/fusion/pass/python_pass_adapter.h"
#include "compiler/graph/fusion/pass/python_pass_bridge_loader_detail.h"
#include "compiler/graph/fusion/pass/python_pass_pybind_bridge.h"

namespace ge {
namespace fusion {
namespace {
std::string GetCodeDir() {
  ge::char_t current_path[MMPA_MAX_PATH] = {'\0'};
  getcwd(current_path, MMPA_MAX_PATH);
  return current_path;
}

constexpr const char *kEnvPythonPassPath = "ASCEND_GE_PY_PASS_PATH";

class PythonPassProcessShutdownEnvironment final : public ::testing::Environment {
 public:
  void TearDown() override {
    (void)unsetenv(kEnvPythonPassPath);
    ShutdownPythonPassesForProcess();
  }
};

::testing::Environment *const kPythonPassProcessShutdownEnvironment =
    ::testing::AddGlobalTestEnvironment(new PythonPassProcessShutdownEnvironment());

class ScopedTempDir {
 public:
  ScopedTempDir() {
    char dir_template[] = "/tmp/ge_python_pass_ut_XXXXXX";
    const auto *created_dir = mkdtemp(dir_template);
    dir_path_ = (created_dir == nullptr) ? std::string() : std::string(created_dir);
  }

  ~ScopedTempDir() {
    if (dir_path_.empty()) {
      return;
    }
    for (const auto &file_name : created_files_) {
      (void)remove((dir_path_ + "/" + file_name).c_str());
    }
    (void)rmdir(dir_path_.c_str());
  }

  std::string FilePath(const std::string &file_name) const {
    return dir_path_ + "/" + file_name;
  }

  std::string CreateFilePath(const std::string &file_name) {
    TrackFile(file_name);
    return FilePath(file_name);
  }

  void TrackFile(const std::string &file_name) {
    created_files_.push_back(file_name);
  }

 private:
  std::string dir_path_;
  std::vector<std::string> created_files_;
};

class ScopedEnvVar {
 public:
  ScopedEnvVar(const std::string &name, const std::string &value) : name_(name) {
    const char *old_value = getenv(name_.c_str());
    if (old_value != nullptr) {
      has_old_value_ = true;
      old_value_ = old_value;
    }
    (void)setenv(name_.c_str(), value.c_str(), 1);
  }

  ~ScopedEnvVar() {
    if (has_old_value_) {
      (void)setenv(name_.c_str(), old_value_.c_str(), 1);
      return;
    }
    (void)unsetenv(name_.c_str());
  }

 private:
  std::string name_;
  std::string old_value_;
  bool has_old_value_{false};
};

void WriteFile(const std::string &file_path, const std::string &content) {
  std::ofstream file(file_path, std::ios::out | std::ios::trunc);
  ASSERT_TRUE(file.is_open());
  file << content;
  file.close();
}

std::string ReadFile(const std::string &file_path) {
  std::ifstream file(file_path);
  std::stringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

ScopedTempDir &GetSharedPybindPassDir() {
  static ScopedTempDir dir;
  return dir;
}

const std::string &GetSharedPybindPassFilePath() {
  static const std::string path = GetSharedPybindPassDir().CreateFilePath("pybind_shared_passes.py");
  return path;
}

const std::string &GetSharedPybindMarkerFilePath() {
  static const std::string path = GetSharedPybindPassDir().CreateFilePath("bridge_success_marker.txt");
  return path;
}

const std::string &GetSharedPybindPatternPassFilePath() {
  static const std::string path = GetSharedPybindPassDir().CreateFilePath("pybind_pattern_passes.py");
  return path;
}

const std::string &GetSharedPybindPatternMarkerFilePath() {
  static const std::string path = GetSharedPybindPassDir().CreateFilePath("pattern_bridge_success_marker.txt");
  return path;
}

const std::string &GetSharedPybindPatternMatcherConfigPassFilePath() {
  static const std::string path = GetSharedPybindPassDir().CreateFilePath("pybind_pattern_matcher_config_passes.py");
  return path;
}

const std::string &GetSharedPybindPatternMatcherConfigMarkerFilePath() {
  static const std::string path =
      GetSharedPybindPassDir().CreateFilePath("pattern_matcher_config_bridge_marker.txt");
  return path;
}

const std::string &GetSharedPybindDecomposePassFilePath() {
  static const std::string path = GetSharedPybindPassDir().CreateFilePath("pybind_decompose_passes.py");
  return path;
}

const std::string &GetSharedPybindDecomposeMarkerFilePath() {
  static const std::string path = GetSharedPybindPassDir().CreateFilePath("decompose_bridge_success_marker.txt");
  return path;
}

void EnsureSharedPybindPassFile() {
  static std::once_flag once;
  std::call_once(once, []() {
    std::ostringstream pass_code;
    pass_code << "from pathlib import Path\n"
              << "from ge.graph import Graph\n"
              << "from ge.passes import FusionBasePass, PassStage, register_fusion_pass, PassContext\n\n"
              << "MARKER_FILE = r'" << GetSharedPybindMarkerFilePath() << "'\n\n"
              << "@register_fusion_pass(name='PythonPybindBridgePass', stage=PassStage.AFTER_INFER_SHAPE)\n"
              << "class PythonPybindBridgePass(FusionBasePass):\n"
              << "    def run(self, graph, context):\n"
              << "        assert isinstance(graph, Graph)\n"
              << "        Path(MARKER_FILE).write_text(f\"{graph.name}|{context.get_pass_name()}\", encoding='utf-8')\n"
              << "        return 0\n\n"
              << "@register_fusion_pass(name='PythonPybindBridgeFailedPass', "
                 "stage=PassStage.AFTER_BUILTIN_FUSION_PASS)\n"
              << "class PythonPybindBridgeFailedPass(FusionBasePass):\n"
              << "    def run(self, graph, context):\n"
              << "        raise RuntimeError('python bridge run failed')\n";
    WriteFile(GetSharedPybindPassFilePath(), pass_code.str());
  });
}

void EnsureSharedPybindPatternPassFile() {
  static std::once_flag once;
  std::call_once(once, []() {
    std::ostringstream pass_code;
    pass_code << "from pathlib import Path\n"
              << "from ge.es.graph_builder import GraphBuilder\n"
              << "from es_ut_test import Add\n"
              << "from ge.passes import (\n"
              << "    PassStage,\n"
              << "    PatternFusionPass,\n"
              << "    PatternMatcherConfigBuilder,\n"
              << "    capture_tensor,\n"
              << "    create_pattern,\n"
              << "    create_replacement,\n"
              << "    register_fusion_pass,\n"
              << ")\n\n"
              << "MARKER_FILE = r'" << GetSharedPybindPatternMarkerFilePath() << "'\n\n"
              << "@register_fusion_pass(name='PythonPybindPatternAddZeroPass', stage=PassStage.AFTER_INFER_SHAPE)\n"
              << "class PythonPybindPatternAddZeroPass(PatternFusionPass):\n"
              << "    def __init__(self):\n"
              << "        super().__init__(\n"
              << "            PatternMatcherConfigBuilder().enable_const_value_match().build()\n"
              << "        )\n\n"
              << "    def patterns(self):\n"
              << "        pattern_builder = GraphBuilder('add_zero_pattern')\n"
              << "        data = pattern_builder.create_input(0)\n"
              << "        zero = pattern_builder.create_scalar_float(0.0)\n"
              << "        add = Add(data, zero)\n"
              << "        pattern_builder.set_graph_output(add, 0)\n"
              << "        pattern = create_pattern(pattern_builder.build_and_reset())\n"
              << "        pattern.capture_tensor(capture_tensor(data))\n"
              << "        return [pattern]\n\n"
              << "    def meet_requirements(self, match_result):\n"
              << "        return True\n\n"
              << "    def replacement(self, match_result):\n"
              << "        captured = match_result.get_captured_tensor(0)\n"
              << "        Path(MARKER_FILE).write_text(\n"
              << "            f\"{match_result.get_pattern_graph_name()}|{captured.node.name}:{captured.index}\",\n"
              << "            encoding='utf-8'\n"
              << "        )\n"
              << "        replacement_builder = GraphBuilder('add_zero_replacement')\n"
              << "        passthrough = replacement_builder.create_input(0)\n"
              << "        replacement_builder.set_graph_output(passthrough, 0)\n"
              << "        return create_replacement(replacement_builder.build_and_reset())\n";
    WriteFile(GetSharedPybindPatternPassFilePath(), pass_code.str());
  });
}

void EnsureSharedPybindPatternMatcherConfigPassFile() {
  static std::once_flag once;
  std::call_once(once, []() {
    std::ostringstream pass_code;
    pass_code << "from pathlib import Path\n"
              << "from ge.es.graph_builder import GraphBuilder\n"
              << "from es_ut_test import Add\n"
              << "from ge.passes import (\n"
              << "    PassStage,\n"
              << "    PatternFusionPass,\n"
              << "    PatternMatcherConfigBuilder,\n"
              << "    create_pattern,\n"
              << "    create_replacement,\n"
              << "    register_fusion_pass,\n"
              << ")\n\n"
              << "MARKER_FILE = r'" << GetSharedPybindPatternMatcherConfigMarkerFilePath() << "'\n\n"
              << "@register_fusion_pass(name='PythonPybindPatternMatcherConfigPass', "
                 "stage=PassStage.AFTER_INFER_SHAPE)\n"
              << "class PythonPybindPatternMatcherConfigPass(PatternFusionPass):\n"
              << "    def __init__(self):\n"
              << "        super().__init__(\n"
              << "            PatternMatcherConfigBuilder().enable_const_value_match().build()\n"
              << "        )\n\n"
              << "    def patterns(self):\n"
              << "        pattern_builder = GraphBuilder('const_one_pattern')\n"
              << "        data = pattern_builder.create_input(0)\n"
              << "        one = pattern_builder.create_const_float(1.0)\n"
              << "        add = Add(data, one)\n"
              << "        pattern_builder.set_graph_output(add, 0)\n"
              << "        return [create_pattern(pattern_builder.build_and_reset())]\n\n"
              << "    def replacement(self, match_result):\n"
              << "        Path(MARKER_FILE).write_text(match_result.get_pattern_graph_name(), encoding='utf-8')\n"
              << "        replacement_builder = GraphBuilder('const_one_replacement')\n"
              << "        passthrough = replacement_builder.create_input(0)\n"
              << "        replacement_builder.set_graph_output(passthrough, 0)\n"
              << "        return create_replacement(replacement_builder.build_and_reset())\n";
    WriteFile(GetSharedPybindPatternMatcherConfigPassFilePath(), pass_code.str());
  });
}

void EnsureSharedPybindDecomposePassFile() {
  static std::once_flag once;
  std::call_once(once, []() {
    std::ostringstream pass_code;
    pass_code << "from pathlib import Path\n"
              << "from ge.es.graph_builder import GraphBuilder\n"
              << "from ge.passes import (\n"
              << "    DecomposePass,\n"
              << "    PassStage,\n"
              << "    create_replacement,\n"
              << "    register_decompose_pass,\n"
              << ")\n\n"
              << "MARKER_FILE = r'" << GetSharedPybindDecomposeMarkerFilePath() << "'\n\n"
              << "@register_decompose_pass(name='PythonPybindDecomposeAddPass', "
                 "stage=PassStage.AFTER_INFER_SHAPE, op_types=['Add'])\n"
              << "class PythonPybindDecomposeAddPass(DecomposePass):\n"
              << "    def meet_requirements(self, node):\n"
              << "        Path(MARKER_FILE).write_text(f\"{node.name}|{node.type}\", encoding='utf-8')\n"
              << "        return node.type == 'Add'\n\n"
              << "    def replacement(self, node):\n"
              << "        replacement_builder = GraphBuilder('decompose_add_replacement')\n"
              << "        passthrough = replacement_builder.create_input(0)\n"
              << "        replacement_builder.create_input(1)\n"
              << "        replacement_builder.set_graph_output(passthrough, 0)\n"
              << "        return create_replacement(replacement_builder.build_and_reset())\n";
    WriteFile(GetSharedPybindDecomposePassFilePath(), pass_code.str());
  });
}

struct PythonFusionBasePassRuntimeSnapshot {
  int create_count{0};
  int destroy_count{0};
  int run_count{0};
  Status run_status{SUCCESS};
  std::string last_descriptor_key;
  std::string last_pass_name;
  std::string last_context_pass_name;
  std::string last_graph_name;
};

struct PythonFusionBasePassHolderForUt {
  std::string descriptor_key;
  std::string pass_name;
};

PythonFusionBasePassRuntimeSnapshot g_python_fusion_base_runtime_snapshot;

struct PatternFusionPassRuntimeSnapshot {
  int create_count{0};
  int destroy_count{0};
  int patterns_count{0};
  int meet_requirements_count{0};
  int replacement_count{0};
  Status patterns_status{SUCCESS};
  bool meet_requirements_result{true};
  Status replacement_status{SUCCESS};
};

PatternFusionPassRuntimeSnapshot g_pattern_fusion_runtime_snapshot;

void ResetPatternFusionRuntimeSnapshot() {
  g_pattern_fusion_runtime_snapshot = {};
}

void *CreatePatternFusionPassHolderForUt(const PythonPassDescriptor *pass_desc) {
  ++g_pattern_fusion_runtime_snapshot.create_count;
  if (pass_desc == nullptr) {
    return nullptr;
  }
  return new (std::nothrow) PythonFusionBasePassHolderForUt{pass_desc->descriptor_key, pass_desc->pass_name};
}

void DestroyPatternFusionPassHolderForUt(void *holder) {
  ++g_pattern_fusion_runtime_snapshot.destroy_count;
  delete static_cast<PythonFusionBasePassHolderForUt *>(holder);
}

Status GetPatternsForUt(const void *holder, std::vector<PatternUniqPtr> &patterns) {
  ++g_pattern_fusion_runtime_snapshot.patterns_count;
  return g_pattern_fusion_runtime_snapshot.patterns_status;
}

bool MeetRequirementsForUt(const void *holder, const std::unique_ptr<MatchResult> &match_result) {
  ++g_pattern_fusion_runtime_snapshot.meet_requirements_count;
  return g_pattern_fusion_runtime_snapshot.meet_requirements_result;
}

Status ReplacementForUt(const void *holder, const std::unique_ptr<MatchResult> &match_result,
                        GraphUniqPtr &replacement_graph) {
  ++g_pattern_fusion_runtime_snapshot.replacement_count;
  return g_pattern_fusion_runtime_snapshot.replacement_status;
}

struct DecomposePassRuntimeSnapshot {
  int create_count{0};
  int destroy_count{0};
  int meet_requirements_count{0};
  int replacement_count{0};
  bool meet_requirements_result{true};
  Status replacement_status{SUCCESS};
};

DecomposePassRuntimeSnapshot g_decompose_runtime_snapshot;

void ResetDecomposeRuntimeSnapshot() {
  g_decompose_runtime_snapshot = {};
}

void *CreateDecomposePassHolderForUt(const PythonPassDescriptor *pass_desc) {
  ++g_decompose_runtime_snapshot.create_count;
  if (pass_desc == nullptr) {
    return nullptr;
  }
  return new (std::nothrow) PythonFusionBasePassHolderForUt{pass_desc->descriptor_key, pass_desc->pass_name};
}

void DestroyDecomposePassHolderForUt(void *holder) {
  ++g_decompose_runtime_snapshot.destroy_count;
  delete static_cast<PythonFusionBasePassHolderForUt *>(holder);
}

bool DecomposeMeetRequirementsForUt(const void *holder, const GNode &matched_node) {
  ++g_decompose_runtime_snapshot.meet_requirements_count;
  return g_decompose_runtime_snapshot.meet_requirements_result;
}

Status DecomposeReplacementForUt(const void *holder, const GNode &matched_node, GraphUniqPtr &replacement_graph) {
  ++g_decompose_runtime_snapshot.replacement_count;
  return g_decompose_runtime_snapshot.replacement_status;
}

void ResetPythonFusionBasePassRuntimeSnapshot() {
  g_python_fusion_base_runtime_snapshot = {};
}

void *CreatePythonFusionBasePassHolderForUt(const PythonPassDescriptor *pass_desc) {
  ++g_python_fusion_base_runtime_snapshot.create_count;
  if (pass_desc == nullptr) {
    return nullptr;
  }
  auto *holder = new (std::nothrow) PythonFusionBasePassHolderForUt{pass_desc->descriptor_key, pass_desc->pass_name};
  return holder;
}

void DestroyPythonFusionBasePassHolderForUt(void *holder) {
  ++g_python_fusion_base_runtime_snapshot.destroy_count;
  delete static_cast<PythonFusionBasePassHolderForUt *>(holder);
}

Status RunPythonFusionBasePassHolderForUt(const void *holder, GraphPtr &graph, CustomPassContext &pass_context) {
  ++g_python_fusion_base_runtime_snapshot.run_count;
  const auto *typed_holder = static_cast<const PythonFusionBasePassHolderForUt *>(holder);
  if (typed_holder != nullptr) {
    g_python_fusion_base_runtime_snapshot.last_descriptor_key = typed_holder->descriptor_key;
    g_python_fusion_base_runtime_snapshot.last_pass_name = typed_holder->pass_name;
  }
  g_python_fusion_base_runtime_snapshot.last_context_pass_name = pass_context.GetPassName().GetString();
  g_python_fusion_base_runtime_snapshot.last_graph_name = graph->GetName();
  return g_python_fusion_base_runtime_snapshot.run_status;
}
} // namespace
using namespace ge::es;
class UtestFusionPassExecutor : public testing::Test {
 public:
  void SetUp() override {
    PreparePythonPathForSt();
    (void)unsetenv(kEnvPythonPassPath);
    // 逐 case 只清理 Python pass 业务态，避免在同一测试进程内反复 finalize/dlclose。
    UnloadPythonPasses();
    PassRegistry::GetInstance().name_2_fusion_pass_regs_.clear();
    PassRegistry::GetInstance().descriptor_key_2_python_pass_descs_.clear();
    PassRegistry::GetInstance().pass_name_2_python_pass_create_contexts_.clear();
    ClearCurrentPythonPassCreateContext();
    ClearPythonPassRuntimeRegistry();
    ResetPythonFusionBasePassRuntimeSnapshot();
    ResetPatternFusionRuntimeSnapshot();
    ResetDecomposeRuntimeSnapshot();
    global_options_bak_ = ge::GetThreadLocalContext().GetAllGlobalOptions();
    session_options_bak_ = ge::GetThreadLocalContext().GetAllSessionOptions();
    graph_options_bak_ = ge::GetThreadLocalContext().GetAllGraphOptions();
  }
  void TearDown() override {
    (void)unsetenv(kEnvPythonPassPath);
    UnloadPythonPasses();
    PassRegistry::GetInstance().name_2_fusion_pass_regs_.clear();
    PassRegistry::GetInstance().descriptor_key_2_python_pass_descs_.clear();
    PassRegistry::GetInstance().pass_name_2_python_pass_create_contexts_.clear();
    ClearCurrentPythonPassCreateContext();
    ClearPythonPassRuntimeRegistry();
    ResetPythonFusionBasePassRuntimeSnapshot();
    ResetPatternFusionRuntimeSnapshot();
    ResetDecomposeRuntimeSnapshot();

    GetThreadLocalContext().SetGlobalOption(global_options_bak_);
    GetThreadLocalContext().SetSessionOption(session_options_bak_);
    GetThreadLocalContext().SetGraphOption(graph_options_bak_);
    GetThreadLocalContext().GetOo().Initialize({}, OptionRegistry::GetInstance().GetRegisteredOptTable());
    RestorePythonPathForSt();
  }
 private:
  void PreparePythonPathForSt() {
#ifdef ST_FUSION_PASS_PY_INSTALL_DIR
    const char *old_python_path = getenv("PYTHONPATH");
    if (old_python_path != nullptr) {
      has_python_path_bak_ = true;
      python_path_bak_ = old_python_path;
      if (python_path_bak_.find(ST_FUSION_PASS_PY_INSTALL_DIR) == std::string::npos) {
        const std::string new_python_path = std::string(ST_FUSION_PASS_PY_INSTALL_DIR) + ":" + python_path_bak_;
        (void)setenv("PYTHONPATH", new_python_path.c_str(), 1);
      }
      return;
    }
    (void)setenv("PYTHONPATH", ST_FUSION_PASS_PY_INSTALL_DIR, 1);
#endif
  }

  void RestorePythonPathForSt() {
#ifdef ST_FUSION_PASS_PY_INSTALL_DIR
    if (has_python_path_bak_) {
      (void)setenv("PYTHONPATH", python_path_bak_.c_str(), 1);
    } else {
      (void)unsetenv("PYTHONPATH");
    }
    python_path_bak_.clear();
    has_python_path_bak_ = false;
#endif
  }

  std::map<std::string, std::string> global_options_bak_;
  std::map<std::string, std::string> graph_options_bak_;
  std::map<std::string, std::string> session_options_bak_;
  std::string python_path_bak_;
  bool has_python_path_bak_{false};
};
// =====================================================================
// Python pass artifact selector / bridge loader coverage tests
//
// python_pass_bridge_loader.cc 中的 artifact 选择函数都在匿名命名空间中，
// 只能通过 RegisterPythonPassesFromPlugin() 间接触发。
// 这些测试用例覆盖以下路径:
// - ResolveTargetPythonRuntimeKey / ProbePythonRuntimeFromCommand
// - BuildBridgeLibraryCandidates / BuildPrebuiltBridgeLibraryCandidates
// - BuildGePackageDirCandidates / BuildArtifactManifestCandidates
// - AppendManifestCandidatesFromRoot / AppendUniquePath
// - LoadArtifactManifest / AppendMatchedArtifactCandidate
// - CurrentPlatformTag / BaseName / JoinPath
// - ReadTextFile / GetJsonString / GetJsonUint32
// =====================================================================

// ArtifactSelector 测试放在所有其他 UtestFusionPassExecutor 测试之前，
// 确保第一个测试在进程初始 api_==nullptr 状态下运行，自然触发完整 artifact 选择路径。

namespace {
#include <dlfcn.h>
#include <sys/stat.h>

std::string TestDirName(const std::string &path) {
  const auto pos = path.find_last_of('/');
  if (pos == std::string::npos) { return "."; }
  if (pos == 0U) { return "/"; }
  return path.substr(0U, pos);
}

std::string GetArtifactRootDir() {
  Dl_info dl_info{};
  if (dladdr(reinterpret_cast<void *>(RegisterPythonPassesFromPlugin), &dl_info) == 0) { return ""; }
  if (dl_info.dli_fname == nullptr) { return ""; }
  const auto lib_dir = TestDirName(dl_info.dli_fname);
  const auto install_root = TestDirName(lib_dir);
  return install_root + "/python/site-packages/ge/passes/python_pass_artifacts";
}

// 运行时获取当前 Python tag（复用被测代码的接口）
std::string GetCurrentPythonTag() {
  return detail::ResolveTargetPythonRuntimeKey().python_tag;
}

// 运行时获取当前 platform tag（复用被测代码的接口）
std::string GetCurrentPlatformTag() {
  return detail::CurrentPlatformTag();
}

// 运行时获取 artifact set name（如 "cp310-linux-x86_64"）
std::string GetArtifactSetName() {
  return GetCurrentPythonTag() + "-" + GetCurrentPlatformTag();
}

void WriteTextFile(const std::string &path, const std::string &content) {
  std::ofstream ofs(path, std::ios::trunc);
  if (ofs.is_open()) { ofs << content; }
}

bool EnsureDir(const std::string &path) {
  return mkdir(path.c_str(), 0755) == 0 || errno == EEXIST;
}

// RAII: 在 artifact 目录下创建子目录+manifest.json，析构时清理
struct ScopedBadManifest {
  std::string dir_path;
  bool valid;
  explicit ScopedBadManifest(const std::string &artifact_root, const std::string &subdir,
                             const std::string &manifest_content,
                             bool with_dummy_artifacts = false)
      : dir_path(artifact_root + "/" + subdir), valid(false) {
    valid = EnsureDir(dir_path);
    if (valid) {
      WriteTextFile(dir_path + "/manifest.json", manifest_content);
      if (with_dummy_artifacts) {
        WriteTextFile(dir_path + "/dummy_bridge.so", "");
        WriteTextFile(dir_path + "/dummy_native.so", "");
      }
    }
  }
  ~ScopedBadManifest() {
    if (valid) { (void)system(("rm -rf " + dir_path).c_str()); }
  }
  ScopedBadManifest(const ScopedBadManifest &) = delete;
  ScopedBadManifest &operator=(const ScopedBadManifest &) = delete;
};
} // namespace

// 进程初始 api_==nullptr，触发完整 artifact 选择路径。
// 同时在 artifact 目录中放置各种无效/不匹配 manifest，覆盖错误分支。
TEST_F(UtestFusionPassExecutor, ArtifactSelector_FullSelectionPath) {
  ShutdownPythonPassesForProcess();
  // 临时清除 LD_LIBRARY_PATH，确保第3类候选路径不会从系统路径找到其他位置的 bridge.so
  char *old_ld_library_path = getenv("LD_LIBRARY_PATH");
  std::string ld_library_path_backup = (old_ld_library_path != nullptr) ? old_ld_library_path : "";
  unsetenv("LD_LIBRARY_PATH");
  const auto artifact_root = GetArtifactRootDir();
  ASSERT_FALSE(artifact_root.empty());

  const auto py_tag = GetCurrentPythonTag();
  const auto plat_tag = GetCurrentPlatformTag();

  // 1. 无效 JSON → 覆盖 LoadArtifactManifest JSON 解析失败分支
  ScopedBadManifest bad_json(artifact_root, "ut_bad_json", "this is not json!!!");

  // 2. 缺少必要字段 → 覆盖 GetJsonString/GetJsonUint32 缺字段分支
  ScopedBadManifest bad_fields(artifact_root, "ut_bad_fields",
      R"({"python_tag": "cp27"})");

  // 3. 缺少 artifacts 对象 → 覆盖 artifacts 缺失分支
  ScopedBadManifest bad_artifacts(artifact_root, "ut_bad_artifacts",
      R"({"python_tag": "cp27", "platform": "linux-abc123", "bridge_abi": 1})");

  // 4. bridge/native 路径不存在 → 覆盖 RealPath 返回空分支
  ScopedBadManifest missing_files(artifact_root, "ut_missing_files",
      R"({"python_tag": "cp27", "platform": "linux-abc123", "bridge_abi": 1,)"
      R"( "artifacts": {"bridge": "no_such_bridge.so", "native": "no_such_native.so"}})");

  // 5. python_tag 不匹配 → 覆盖 AppendMatchedArtifactCandidate tag 不匹配分支
  ScopedBadManifest wrong_tag(artifact_root, "ut_wrong_tag",
      R"({"python_tag": "cp27", "platform": "linux-abc123", "bridge_abi": 1,)"
      R"( "artifacts": {"bridge": "dummy_bridge.so", "native": "dummy_native.so"}})",
      true);

  // 6. platform 不匹配 → 覆盖 AppendMatchedArtifactCandidate platform 不匹配分支
  ScopedBadManifest wrong_platform(artifact_root, "ut_wrong_platform",
      "{\"python_tag\": \"" + py_tag + "\", \"platform\": \"linux-abc123\", \"bridge_abi\": 1,"
      " \"artifacts\": {\"bridge\": \"dummy_bridge.so\", \"native\": \"dummy_native.so\"}}",
      true);

  // 7. bridge_abi 不匹配 → 覆盖 AppendMatchedArtifactCandidate abi 不匹配分支
  ScopedBadManifest wrong_abi(artifact_root, "ut_wrong_abi",
      "{\"python_tag\": \"" + py_tag + "\", \"platform\": \"" + plat_tag + "\", \"bridge_abi\": 99999,"
      " \"artifacts\": {\"bridge\": \"dummy_bridge.so\", \"native\": \"dummy_native.so\"}}",
      true);

  // 8. 空字符串字段 → 覆盖 GetJsonString 空值分支
  ScopedBadManifest empty_tag(artifact_root, "ut_empty_tag",
      R"({"python_tag": "", "platform": "linux-abc123", "bridge_abi": 1,)"
      R"( "artifacts": {"bridge": "dummy_bridge.so", "native": "dummy_native.so"}})",
      true);

  // 9. bridge_abi 类型错误（字符串而非整数）→ 覆盖 GetJsonUint32 失败分支
  ScopedBadManifest bad_abi_type(artifact_root, "ut_bad_abi_type",
      "{\"python_tag\": \"" + py_tag + "\", \"platform\": \"" + plat_tag + "\", \"bridge_abi\": \"not_a_number\","
      " \"artifacts\": {\"bridge\": \"dummy_bridge.so\", \"native\": \"dummy_native.so\"}}",
      true);

  // 10. artifacts 不是对象 → 覆盖 is_object 检查分支
  ScopedBadManifest bad_artifacts_type(artifact_root, "ut_bad_art_type",
      "{\"python_tag\": \"" + py_tag + "\", \"platform\": \"" + plat_tag + "\", \"bridge_abi\": 1, \"artifacts\": \"string\"}");

  // 11. 不可读的 manifest → 覆盖 ReadTextFile ifstream 打开失败分支
  ScopedBadManifest unreadable(artifact_root, "ut_unreadable",
      "{\"python_tag\": \"" + py_tag + "\", \"platform\": \"" + plat_tag + "\", \"bridge_abi\": 1,"
      " \"artifacts\": {\"bridge\": \"dummy_bridge.so\", \"native\": \"dummy_native.so\"}}",
      true);
  chmod((unreadable.dir_path + "/manifest.json").c_str(), 0000);

  // 12. 匹配 tag/platform/abi 但 bridge 是假文件（非有效 .so）
  //     → 覆盖 TryLoadCandidate 中 dlopen 失败分支（real_path 有效但 dlopen 失败）
  //     放在根目录级别的 manifest，会被 AppendManifestCandidatesFromRoot 首先扫描到
  //     测试结束时手动清理根目录 manifest 和假文件
  const std::string root_manifest = artifact_root + "/manifest.json";
  WriteTextFile(root_manifest,
      "{\"python_tag\": \"" + py_tag + "\", \"platform\": \"" + plat_tag + "\", \"bridge_abi\": 1,"
      " \"artifacts\": {\"bridge\": \"fake_bridge.so\", \"native\": \"fake_native.so\"}}");
  WriteTextFile(artifact_root + "/fake_bridge.so", "not a real shared library");
  WriteTextFile(artifact_root + "/fake_native.so", "not a real native module");
  chmod((artifact_root + "/fake_bridge.so").c_str(), 0755);
  chmod((artifact_root + "/fake_native.so").c_str(), 0755);

  // 13. 临时移走真 bridge.so，使 EnsureLoaded 所有候选失败
  //     → 覆盖 TryLoadCandidate 的 dlopen 失败（行 188,190），
  //       EnsureLoaded 返回 FAILED（行 228,229），
  //       Register 返回失败（行 105）
  Dl_info dl_info{};
  const bool has_dladdr = (dladdr(reinterpret_cast<void *>(RegisterPythonPassesFromPlugin), &dl_info) != 0)
                          && (dl_info.dli_fname != nullptr);
  std::string real_bridge_path;
  std::string hidden_bridge_path;
  std::string artifact_bridge_path;
  std::string artifact_bridge_hidden;
  if (has_dladdr) {
    const std::string lib_dir = TestDirName(dl_info.dli_fname);
    real_bridge_path = lib_dir + "/libge_python_pass_bridge.so";
    hidden_bridge_path = real_bridge_path + ".ut_hidden";
    // 重命名 compiler 目录中的真 bridge.so
    (void)rename(real_bridge_path.c_str(), hidden_bridge_path.c_str());
    // 同时重命名 artifact 目录中的真 bridge.so（被 add_custom_command 复制到 manifest 目录）
    artifact_bridge_path = artifact_root + "/" + GetArtifactSetName() + "/libge_python_pass_bridge.so";
    artifact_bridge_hidden = artifact_bridge_path + ".ut_hidden";
    (void)rename(artifact_bridge_path.c_str(), artifact_bridge_hidden.c_str());
  }

  // 第一次注册：所有候选失败（假 .so dlopen 失败，真 .so 被移走）
  const auto ret1 = RegisterPythonPassesFromPlugin();
  EXPECT_EQ(ret1, FAILED);

  // 恢复真 bridge.so
  if (!hidden_bridge_path.empty()) {
    (void)rename(hidden_bridge_path.c_str(), real_bridge_path.c_str());
  }
  if (!artifact_bridge_hidden.empty()) {
    (void)rename(artifact_bridge_hidden.c_str(), artifact_bridge_path.c_str());
  }

  // 第二次注册：真 bridge.so 恢复后成功加载
  const auto ret = RegisterPythonPassesFromPlugin();
  EXPECT_EQ(ret, SUCCESS);

  // 清理根目录的假 manifest 和假文件
  (void)unlink(root_manifest.c_str());
  (void)unlink((artifact_root + "/fake_bridge.so").c_str());
  (void)unlink((artifact_root + "/fake_native.so").c_str());
  
  // 恢复 LD_LIBRARY_PATH
  if (!ld_library_path_backup.empty()) {
    setenv("LD_LIBRARY_PATH", ld_library_path_backup.c_str(), 1);
  }
}
TEST_F(UtestFusionPassExecutor, ArtifactSelector_RegisterWithLoadedBridge) {
  const auto ret = RegisterPythonPassesFromPlugin();
  EXPECT_EQ(ret, SUCCESS);
}

// 连续两次 Register：首次 EnsureLoaded，第二次复用 singleton。
TEST_F(UtestFusionPassExecutor, ArtifactSelector_DoubleRegister) {
  const auto ret1 = RegisterPythonPassesFromPlugin();
  EXPECT_EQ(ret1, SUCCESS);
  const auto ret2 = RegisterPythonPassesFromPlugin();
  EXPECT_EQ(ret2, SUCCESS);
}

// Unload 后 Register：Unload 不重置 api_，Register 复用已加载 bridge。
TEST_F(UtestFusionPassExecutor, ArtifactSelector_UnloadThenRegister) {
  const auto ret1 = RegisterPythonPassesFromPlugin();
  EXPECT_EQ(ret1, SUCCESS);
  UnloadPythonPasses();
  const auto ret2 = RegisterPythonPassesFromPlugin();
  EXPECT_EQ(ret2, SUCCESS);
}

/**
 * single node match
 *      data
 *        |
 *     transdata
 *        |
 *       out
 */
TEST_F(UtestFusionPassExecutor, PatternFusionPassReg_Run_BeforeInferShape) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = ge::es::EsGraphBuilder("pattern");
      auto esb_graph = pattern_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto transdata = EsTransData(data, "0", "29", 0, 0, 0);
      esb_graph->SetGraphOutput(transdata, 0);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset()));
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      return replace_graph.BuildAndReset();
    }
  };
  REG_FUSION_PASS(TransDataToReluPass).Stage(CustomPassStage::kAfterInferShape);

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "DynamicRNNV3") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}, {CONSTANT}, {"Relu"}, {"Relu"}, {CONSTANT}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(1, {{"Relu"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(2, {{"Relu"}}), "success");
    }
    if (node->GetName() == "x_reshape") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
    }
    if (node->GetName() == "y_reshape") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}}), "success");
    }
    if (node->GetType() == "Relu") {
      std::cout << node->GetName() << std::endl;
      // check attr
      std::vector<std::string> origin_types;
      const bool has_origin_op_attr =
          ge::AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES, origin_types);
      EXPECT_TRUE(has_origin_op_attr);
      EXPECT_TRUE(origin_types.size() == 1);
      EXPECT_STREQ(origin_types[0].c_str(), TRANSDATA);
    }
  }
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
}
TEST_F(UtestFusionPassExecutor, PatternFusionPassReg_Run_BeforeInferShape_OptionToOff) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = ge::es::EsGraphBuilder("pattern");
      auto esb_graph = pattern_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto transdata = EsTransData(data, "0", "29", 0, 0, 0);
      esb_graph->SetGraphOutput(transdata, 0);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset()));
      patterns.emplace_back(pattern.release());
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      return replace_graph.BuildAndReset();
    }
  };
  REG_FUSION_PASS(TransDataToReluPass).Stage(CustomPassStage::kAfterInferShape);

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  GetThreadLocalContext().GetOo().Initialize({{ge::OPTIMIZATION_SWITCH, "TransDataToReluPass:off"}},
                                            OptionRegistry::GetInstance().GetRegisteredOptTable());
  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  bool has_relu = false;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Relu") {
      has_relu = true;
    }
  }
  EXPECT_FALSE(has_relu); // 图没有被改
}
TEST_F(UtestFusionPassExecutor, PatternFusionPassReg_Run_BeforeInferShape_ConfigToOff) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = ge::es::EsGraphBuilder("pattern");
      auto esb_graph = pattern_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto transdata = EsTransData(data, "0", "29", 0, 0, 0);
      esb_graph->SetGraphOutput(transdata, 0);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset()));
      patterns.emplace_back(pattern.release());
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      return replace_graph.BuildAndReset();
    }
  };
  REG_FUSION_PASS(TransDataToReluPass).Stage(CustomPassStage::kAfterInferShape);

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  std::string fusion_config_json_str = "{\n"
      "      \"Switch\":{\n"
      "          \"GraphFusion\":{\n"
      "            \"TransDataToReluPass\" : \"off\"\n"
      "          },\n"
      "          \"UBFusion\":{\n"
      "          }\n"
      "      }}";
  std::ofstream json_file("./fusion_switch_config.json");
  json_file << fusion_config_json_str << std::endl;

  // with option config
  std::string config_file_path = GetCodeDir() + "/fusion_switch_config.json";
  GetThreadLocalContext().SetGlobalOption({{FUSION_SWITCH_FILE, config_file_path}});

  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  bool has_relu = false;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Relu") {
      has_relu = true;
    }
  }
  EXPECT_FALSE(has_relu); // 图没有被改
  remove("./fusion_switch_config.json");
}

TEST_F(UtestFusionPassExecutor, PatternFusionPassReg_Run_BeforeInferShape_ConfigAllOff_PassToOn) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = ge::es::EsGraphBuilder("pattern");
      auto esb_graph = pattern_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto transdata = EsTransData(data, "0", "29", 0, 0, 0);
      esb_graph->SetGraphOutput(transdata, 0);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset()));
      patterns.emplace_back(pattern.release());
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      return replace_graph.BuildAndReset();
    }
  };
  REG_FUSION_PASS(TransDataToReluPass).Stage(CustomPassStage::kAfterInferShape);

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  std::string fusion_config_json_str = "{\n"
      "      \"Switch\":{\n"
      "          \"GraphFusion\":{\n"
      "            \"TransDataToReluPass\" : \"on\"\n"
      "            \"ALL\" : \"off\"\n"
      "          },\n"
      "          \"UBFusion\":{\n"
      "          }\n"
      "      }}";
  std::ofstream json_file("./fusion_switch_config.json");
  json_file << fusion_config_json_str << std::endl;

  // with option config
  std::string config_file_path = GetCodeDir() + "/fusion_switch_config.json";
  GetThreadLocalContext().SetGlobalOption({{FUSION_SWITCH_FILE, config_file_path}});

  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  bool has_relu = false;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Relu") {
      has_relu = true;
    }
  }
  EXPECT_TRUE(has_relu); // 图被改
  remove("./fusion_switch_config.json");
}

TEST_F(UtestFusionPassExecutor, PatternFusionPassReg_Run_BeforeInferShape_ConfigAllOff) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = ge::es::EsGraphBuilder("pattern");
      auto esb_graph = pattern_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto transdata = EsTransData(data, "0", "29", 0, 0, 0);
      esb_graph->SetGraphOutput(transdata, 0);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset()));
      patterns.emplace_back(pattern.release());
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      return replace_graph.BuildAndReset();
    }
  };
  REG_FUSION_PASS(TransDataToReluPass).Stage(CustomPassStage::kAfterInferShape);

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  std::string fusion_config_json_str = "{\n"
      "      \"Switch\":{\n"
      "          \"GraphFusion\":{\n"
      "            \"ALL\" : \"off\"\n"
      "          },\n"
      "          \"UBFusion\":{\n"
      "          }\n"
      "      }}";
  std::ofstream json_file("./fusion_switch_config.json");
  json_file << fusion_config_json_str << std::endl;

  // with option config
  std::string config_file_path = GetCodeDir() + "/fusion_switch_config.json";
  GetThreadLocalContext().SetGlobalOption({{FUSION_SWITCH_FILE, config_file_path}});

  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  bool has_relu = false;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Relu") {
      has_relu = true;
    }
  }
  EXPECT_FALSE(has_relu); // 图没有被改
  remove("./fusion_switch_config.json");
}

/**
 * shape to relu
 */
TEST_F(UtestFusionPassExecutor, PatternFusionPassReg_Run_BeforeInferShape_WithSubgraph) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = ge::es::EsGraphBuilder("pattern");
      auto esb_graph = pattern_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto shape = EsShape(data, DT_INT64);
      esb_graph->SetGraphOutput(shape, 0);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset()));
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      return replace_graph.BuildAndReset();
    }
  };
  REG_FUSION_PASS(TransDataToReluPass).Stage(CustomPassStage::kAfterInferShape);

  auto target_compute_graph = gert::ShareGraph::IfGraph2();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  NodePtr relu_node = nullptr;
  for (const auto &node : target_compute_graph->GetAllNodes()) {
    if (node->GetType() == "Relu") {
      relu_node = node;
    }
  }
  EXPECT_NE(relu_node, nullptr);
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
}

TEST_F(UtestFusionPassExecutor, PatternFusionPassReg_Run_BeforeInferShape_WithSubgraph_Failed) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = ge::es::EsGraphBuilder("pattern");
      auto esb_graph = pattern_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto shape = EsShape(data, DT_INT64);
      esb_graph->SetGraphOutput(shape, 0);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset()));
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override { // invalid replacement
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto data1 = EsCreateGraphInput(esb_graph, 1);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      esb_graph->SetGraphOutput(data1, 1);
      return replace_graph.BuildAndReset();
    }
  };
  REG_FUSION_PASS(TransDataToReluPass).Stage(CustomPassStage::kAfterInferShape);

  auto target_compute_graph = gert::ShareGraph::IfGraph2();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  FusionPassExecutor pass_executor;
  EXPECT_NE(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  EXPECT_NE(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), NOT_CHANGED);
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  NodePtr relu_node = nullptr;
  for (const auto &node : target_compute_graph->GetAllNodes()) {
    if (node->GetType() == "Relu") {
      relu_node = node;
    }
  }
  EXPECT_EQ(relu_node, nullptr);
}

TEST_F(UtestFusionPassExecutor, PatternFusionPassReg_Run_BeforeInferShape_FAILED) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = ge::es::EsGraphBuilder("pattern");
      auto esb_graph = pattern_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto transdata = EsTransData(data, "0", "29", 0, 0, 0);
      esb_graph->SetGraphOutput(transdata, 0);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset()));
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override { // invalid replacement
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto data1 = EsCreateGraphInput(esb_graph, 1);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      esb_graph->SetGraphOutput(data1, 1);
      return replace_graph.BuildAndReset();
    }
  };
  REG_FUSION_PASS(TransDataToReluPass).Stage(CustomPassStage::kAfterInferShape);

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  FusionPassExecutor pass_executor;
  auto ret = pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape);
  EXPECT_NE(ret, SUCCESS);
  EXPECT_NE(ret, NOT_CHANGED);
}

/**
 * single node match
 *      data
 *        |
 *     transdata
 *        |
 *       out
 */
TEST_F(UtestFusionPassExecutor, DecomposePass_Run_AfterInferShape) {
  // define pass
  class RunDecomposeTransDataPass : public DecomposePass {
   public:
    RunDecomposeTransDataPass(const std::vector<AscendString> &op_types) : DecomposePass(op_types) {}
   protected:
    bool MeetRequirements(const GNode &matched_node) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const GNode &matched_node) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      return replace_graph.BuildAndReset();
    }
  };
  REG_DECOMPOSE_PASS(RunDecomposeTransDataPass, {"TransData"}).Stage(CustomPassStage::kAfterInferShape);

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "DynamicRNNV3") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}, {CONSTANT}, {"Relu"}, {"Relu"}, {CONSTANT}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(1, {{"Relu"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(2, {{"Relu"}}), "success");
    }
    if (node->GetName() == "x_reshape") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
    }
    if (node->GetName() == "y_reshape") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}}), "success");
    }
    if (node->GetType() == "Relu") {
      std::cout << node->GetName() << std::endl;
      // check attr
      std::vector<std::string> origin_types;
      const bool has_origin_op_attr =
          ge::AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES, origin_types);
      EXPECT_TRUE(has_origin_op_attr);
      EXPECT_TRUE(origin_types.size() == 1);
      EXPECT_STREQ(origin_types[0].c_str(), TRANSDATA);
    }
  }
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
}

TEST_F(UtestFusionPassExecutor, DecomposePass_Run_AfterInferShape_Failed) {
  // define pass
  class RunDecomposeTransDataPass : public DecomposePass {
   public:
    RunDecomposeTransDataPass(const std::vector<AscendString> &op_type) : DecomposePass(op_type) {}
   protected:
    bool MeetRequirements(const GNode &matched_node) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const GNode &matched_node) override {
      auto replace_graph = ge::es::EsGraphBuilder("replacement");
      auto esb_graph = replace_graph.GetCGraphBuilder();
      auto data = EsCreateGraphInput(esb_graph, 0);
      auto data1 = EsCreateGraphInput(esb_graph, 1);
      auto relu = EsRelu(data);
      esb_graph->SetGraphOutput(relu, 0);
      esb_graph->SetGraphOutput(data1, 1);
      return replace_graph.BuildAndReset();
    }
  };
  REG_DECOMPOSE_PASS(RunDecomposeTransDataPass, {"TransData"}).Stage(CustomPassStage::kAfterInferShape);

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  FusionPassExecutor pass_executor;
  auto ret = pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape);
  EXPECT_NE(ret, SUCCESS);
  EXPECT_NE(ret, NOT_CHANGED);
}

TEST_F(UtestFusionPassExecutor, PythonFusionBasePass_Run_CreateExecuteDestroy) {
  PythonPassDescriptor pass_desc;
  pass_desc.descriptor_key = "python.fusion.base.stage2";
  pass_desc.pass_name = "PythonFusionBaseStage2Pass";
  pass_desc.module_name = "python.pass.sample";
  pass_desc.class_name = "PythonFusionBaseStage2Pass";
  pass_desc.stage = CustomPassStage::kAfterInferShape;
  pass_desc.kind = PythonPassKind::kFusionBase;

  PythonFusionPassCallbacks callbacks;
  callbacks.create = CreatePythonFusionBasePassHolderForUt;
  callbacks.destroy = DestroyPythonFusionBasePassHolderForUt;
  callbacks.run = RunPythonFusionBasePassHolderForUt;

  ASSERT_TRUE(RegisterPythonPass(pass_desc, callbacks));

  auto target_compute_graph = gert::ShareGraph::BuildSingleNodeGraph();
  {
    FusionPassExecutor pass_executor;
    EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
    EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
    EXPECT_EQ(g_python_fusion_base_runtime_snapshot.create_count, 1);
    EXPECT_EQ(g_python_fusion_base_runtime_snapshot.run_count, 2);
    EXPECT_EQ(g_python_fusion_base_runtime_snapshot.last_descriptor_key, pass_desc.descriptor_key);
    EXPECT_EQ(g_python_fusion_base_runtime_snapshot.last_pass_name, pass_desc.pass_name);
    EXPECT_EQ(g_python_fusion_base_runtime_snapshot.last_context_pass_name, pass_desc.pass_name);
  }
  EXPECT_EQ(g_python_fusion_base_runtime_snapshot.destroy_count, 1);
}

TEST_F(UtestFusionPassExecutor, PythonFusionBasePass_Run_Failed) {
  PythonPassDescriptor pass_desc;
  pass_desc.descriptor_key = "python.fusion.base.stage2.failed";
  pass_desc.pass_name = "PythonFusionBaseStage2FailedPass";
  pass_desc.module_name = "python.pass.sample";
  pass_desc.class_name = "PythonFusionBaseStage2FailedPass";
  pass_desc.stage = CustomPassStage::kAfterInferShape;
  pass_desc.kind = PythonPassKind::kFusionBase;

  PythonFusionPassCallbacks callbacks;
  callbacks.create = CreatePythonFusionBasePassHolderForUt;
  callbacks.destroy = DestroyPythonFusionBasePassHolderForUt;
  callbacks.run = RunPythonFusionBasePassHolderForUt;

  ASSERT_TRUE(RegisterPythonPass(pass_desc, callbacks));
  g_python_fusion_base_runtime_snapshot.run_status = FAILED;

  auto target_compute_graph = gert::ShareGraph::BuildSingleNodeGraph();
  {
    FusionPassExecutor pass_executor;
    const auto ret = pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape);
    EXPECT_EQ(ret, FAILED);
    EXPECT_EQ(g_python_fusion_base_runtime_snapshot.create_count, 1);
    EXPECT_EQ(g_python_fusion_base_runtime_snapshot.run_count, 1);
  }
  EXPECT_EQ(g_python_fusion_base_runtime_snapshot.destroy_count, 1);
}

TEST_F(UtestFusionPassExecutor, PythonFusionBasePass_PybindBridge_RunSuccess) {
  EnsureSharedPybindPassFile();
  const auto &marker_file = GetSharedPybindMarkerFilePath();
  (void)remove(marker_file.c_str());

  ScopedEnvVar scoped_py_pass_path(kEnvPythonPassPath, GetSharedPybindPassFilePath());
  ASSERT_EQ(RegisterPythonPassesFromPlugin(), SUCCESS);

  auto target_compute_graph = gert::ShareGraph::BuildSingleNodeGraph();
  const auto expected_graph_name = target_compute_graph->GetName();
  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  EXPECT_EQ(ReadFile(marker_file), expected_graph_name + "|PythonPybindBridgePass");
}

TEST_F(UtestFusionPassExecutor, PythonFusionBasePass_PybindBridge_RunFailedOnPythonException) {
  EnsureSharedPybindPassFile();
  ScopedEnvVar scoped_py_pass_path(kEnvPythonPassPath, GetSharedPybindPassFilePath());
  ASSERT_EQ(RegisterPythonPassesFromPlugin(), SUCCESS);

  auto target_compute_graph = gert::ShareGraph::BuildSingleNodeGraph();
  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterBuiltinFusionPass), FAILED);
}

TEST_F(UtestFusionPassExecutor, PythonPatternFusionPass_PybindBridge_RunSuccess) {
  EnsureSharedPybindPatternPassFile();
  const auto &marker_file = GetSharedPybindPatternMarkerFilePath();
  (void)remove(marker_file.c_str());

  ScopedEnvVar scoped_py_pass_path(kEnvPythonPassPath, GetSharedPybindPatternPassFilePath());
  ASSERT_EQ(RegisterPythonPassesFromPlugin(), SUCCESS);

  auto target_graph = ge::es::EsGraphBuilder("python_pattern_target");
  auto *esb_graph = target_graph.GetCGraphBuilder();
  auto data = EsCreateGraphInput(esb_graph, 0);
  auto zero = EsCreateScalarFloat(esb_graph, 0.0f);
  auto add = EsAdd(data, zero);
  esb_graph->SetGraphOutput(add, 0);
  auto target_ge_graph = target_graph.BuildAndReset();
  auto target_compute_graph = GraphUtilsEx::GetComputeGraph(*target_ge_graph);
  ASSERT_NE(target_compute_graph, nullptr);

  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  EXPECT_EQ(ReadFile(marker_file), "add_zero_pattern|input_0:0");

  uint32_t add_node_count = 0;
  uint32_t const_node_count = 0;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Add") {
      ++add_node_count;
    }
    if (node->GetType() == CONSTANT) {
      ++const_node_count;
    }
  }
  EXPECT_EQ(add_node_count, 0U);
  EXPECT_EQ(const_node_count, 0U);
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
}

TEST_F(UtestFusionPassExecutor, PythonPatternFusionPass_PybindBridge_MatcherConfigTakesEffect) {
  EnsureSharedPybindPatternMatcherConfigPassFile();
  const auto &marker_file = GetSharedPybindPatternMatcherConfigMarkerFilePath();
  (void)remove(marker_file.c_str());

  ScopedEnvVar scoped_py_pass_path(kEnvPythonPassPath, GetSharedPybindPatternMatcherConfigPassFilePath());
  ASSERT_EQ(RegisterPythonPassesFromPlugin(), SUCCESS);

  auto target_graph = ge::es::EsGraphBuilder("python_pattern_matcher_config_target");
  auto *esb_graph = target_graph.GetCGraphBuilder();
  auto data = EsCreateGraphInput(esb_graph, 0);
  auto zero = EsCreateScalarFloat(esb_graph, 0.0f);
  auto add = EsAdd(data, zero);
  esb_graph->SetGraphOutput(add, 0);
  auto target_ge_graph = target_graph.BuildAndReset();
  auto target_compute_graph = GraphUtilsEx::GetComputeGraph(*target_ge_graph);
  ASSERT_NE(target_compute_graph, nullptr);

  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
  EXPECT_EQ(access(marker_file.c_str(), F_OK), -1);

  uint32_t add_node_count = 0;
  uint32_t const_node_count = 0;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Add") {
      ++add_node_count;
    }
    if (node->GetType() == CONSTANT) {
      ++const_node_count;
    }
  }
  EXPECT_EQ(add_node_count, 1U);
  EXPECT_EQ(const_node_count, 1U);
}

TEST_F(UtestFusionPassExecutor, PythonDecomposePass_PybindBridge_RunSuccess) {
  EnsureSharedPybindDecomposePassFile();
  const auto &marker_file = GetSharedPybindDecomposeMarkerFilePath();
  (void)remove(marker_file.c_str());

  ScopedEnvVar scoped_py_pass_path(kEnvPythonPassPath, GetSharedPybindDecomposePassFilePath());
  ASSERT_EQ(RegisterPythonPassesFromPlugin(), SUCCESS);

  auto target_graph = ge::es::EsGraphBuilder("python_decompose_target");
  auto *esb_graph = target_graph.GetCGraphBuilder();
  auto data = EsCreateGraphInput(esb_graph, 0);
  auto zero = EsCreateScalarFloat(esb_graph, 0.0f);
  auto add = EsAdd(data, zero);
  esb_graph->SetGraphOutput(add, 0);
  auto target_ge_graph = target_graph.BuildAndReset();
  auto target_compute_graph = GraphUtilsEx::GetComputeGraph(*target_ge_graph);
  ASSERT_NE(target_compute_graph, nullptr);

  FusionPassExecutor pass_executor;
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);

  const auto marker = ReadFile(marker_file);
  EXPECT_NE(marker.find("|Add"), std::string::npos);

  uint32_t add_node_count = 0;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Add") {
      ++add_node_count;
    }
  }
  EXPECT_EQ(add_node_count, 0U);
  EXPECT_EQ(pass_executor.RunPasses(target_compute_graph, CustomPassStage::kAfterInferShape), SUCCESS);
}

TEST_F(UtestFusionPassExecutor, PythonPatternFusionPass_CreateAndDestroy) {
  PythonPassDescriptor pass_desc;
  pass_desc.descriptor_key = "python.pattern.fusion.create";
  pass_desc.pass_name = "PythonPatternFusionCreatePass";
  pass_desc.module_name = "python.pass.sample";
  pass_desc.class_name = "PythonPatternFusionCreatePass";
  pass_desc.stage = CustomPassStage::kAfterInferShape;
  pass_desc.kind = PythonPassKind::kPatternFusion;

  PythonFusionPassCallbacks callbacks;
  callbacks.create = CreatePatternFusionPassHolderForUt;
  callbacks.destroy = DestroyPatternFusionPassHolderForUt;
  callbacks.patterns = GetPatternsForUt;
  callbacks.replacement = ReplacementForUt;

  ASSERT_TRUE(RegisterPythonPass(pass_desc, callbacks));

  {
    auto adapter = std::make_unique<PythonPatternFusionPassAdapter>(pass_desc);
    ASSERT_TRUE(adapter->IsValid());
    EXPECT_EQ(g_pattern_fusion_runtime_snapshot.create_count, 1);

    // Patterns callback should be invoked
    auto patterns = adapter->Patterns();
    EXPECT_EQ(g_pattern_fusion_runtime_snapshot.patterns_count, 1);
  }
  EXPECT_EQ(g_pattern_fusion_runtime_snapshot.destroy_count, 1);
}

TEST_F(UtestFusionPassExecutor, PythonDecomposePass_CreateAndDestroy) {
  PythonPassDescriptor pass_desc;
  pass_desc.descriptor_key = "python.decompose.create";
  pass_desc.pass_name = "PythonDecomposeCreatePass";
  pass_desc.module_name = "python.pass.sample";
  pass_desc.class_name = "PythonDecomposeCreatePass";
  pass_desc.stage = CustomPassStage::kAfterInferShape;
  pass_desc.kind = PythonPassKind::kDecompose;
  pass_desc.op_types = {"Add"};

  PythonFusionPassCallbacks callbacks;
  callbacks.create = CreateDecomposePassHolderForUt;
  callbacks.destroy = DestroyDecomposePassHolderForUt;
  callbacks.decompose_replacement = DecomposeReplacementForUt;

  ASSERT_TRUE(RegisterPythonPass(pass_desc, callbacks));

  {
    auto adapter = std::make_unique<PythonDecomposePassAdapter>(pass_desc);
    ASSERT_TRUE(adapter->IsValid());
    EXPECT_EQ(g_decompose_runtime_snapshot.create_count, 1);
  }
  EXPECT_EQ(g_decompose_runtime_snapshot.destroy_count, 1);
}

TEST_F(UtestFusionPassExecutor, PythonPatternFusionPass_MeetRequirements_DefaultFallback) {
  PythonPassDescriptor pass_desc;
  pass_desc.descriptor_key = "python.pattern.fusion.meetreq";
  pass_desc.pass_name = "PythonPatternFusionMeetReqPass";
  pass_desc.module_name = "python.pass.sample";
  pass_desc.class_name = "PythonPatternFusionMeetReqPass";
  pass_desc.stage = CustomPassStage::kAfterInferShape;
  pass_desc.kind = PythonPassKind::kPatternFusion;

  PythonFusionPassCallbacks callbacks;
  callbacks.create = CreatePatternFusionPassHolderForUt;
  callbacks.destroy = DestroyPatternFusionPassHolderForUt;
  callbacks.patterns = GetPatternsForUt;
  callbacks.replacement = ReplacementForUt;
  // meet_requirements is nullptr -> should fall back to PatternFusionPass::MeetRequirements (return true)

  ASSERT_TRUE(RegisterPythonPass(pass_desc, callbacks));

  auto adapter = std::make_unique<PythonPatternFusionPassAdapter>(pass_desc);
  ASSERT_TRUE(adapter->IsValid());

  // meet_requirements callback is nullptr -> falls back to PatternFusionPass::MeetRequirements (returns true)
  auto null_result = std::unique_ptr<MatchResult>();
  EXPECT_TRUE(adapter->MeetRequirements(null_result));

  // meet_requirements callback is nullptr, so count should stay 0
  EXPECT_EQ(g_pattern_fusion_runtime_snapshot.meet_requirements_count, 0);
}

TEST_F(UtestFusionPassExecutor, PythonDecomposePass_MeetRequirements_DefaultFallback) {
  PythonPassDescriptor pass_desc;
  pass_desc.descriptor_key = "python.decompose.meetreq";
  pass_desc.pass_name = "PythonDecomposeMeetReqPass";
  pass_desc.module_name = "python.pass.sample";
  pass_desc.class_name = "PythonDecomposeMeetReqPass";
  pass_desc.stage = CustomPassStage::kAfterInferShape;
  pass_desc.kind = PythonPassKind::kDecompose;
  pass_desc.op_types = {"Add"};

  PythonFusionPassCallbacks callbacks;
  callbacks.create = CreateDecomposePassHolderForUt;
  callbacks.destroy = DestroyDecomposePassHolderForUt;
  callbacks.decompose_replacement = DecomposeReplacementForUt;

  ASSERT_TRUE(RegisterPythonPass(pass_desc, callbacks));

  auto adapter = std::make_unique<PythonDecomposePassAdapter>(pass_desc);
  ASSERT_TRUE(adapter->IsValid());

  auto target_compute_graph = gert::ShareGraph::BuildSingleNodeGraph();
  ge::NodePtr matched_node_ptr = nullptr;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    matched_node_ptr = node;
    break;
  }
  ASSERT_NE(matched_node_ptr, nullptr);
  const auto matched_node = NodeAdapter::Node2GNode(matched_node_ptr);
  EXPECT_TRUE(adapter->MeetRequirements(matched_node));
  EXPECT_EQ(g_decompose_runtime_snapshot.meet_requirements_count, 0);
}

TEST_F(UtestFusionPassExecutor, PythonPatternFusionPass_InvalidOnMissingRequiredCallbacks) {
  PythonPassDescriptor pass_desc;
  pass_desc.descriptor_key = "python.pattern.fusion.invalid";
  pass_desc.pass_name = "PythonPatternFusionInvalidPass";
  pass_desc.module_name = "python.pass.sample";
  pass_desc.class_name = "PythonPatternFusionInvalidPass";
  pass_desc.stage = CustomPassStage::kAfterInferShape;
  pass_desc.kind = PythonPassKind::kPatternFusion;

  // Missing patterns and replacement -> IsValid() should return false from callbacks validation
  PythonFusionPassCallbacks callbacks;
  callbacks.create = CreatePatternFusionPassHolderForUt;
  callbacks.destroy = DestroyPatternFusionPassHolderForUt;
  // patterns and replacement are nullptr

  EXPECT_FALSE(callbacks.IsValid(pass_desc.kind));
  EXPECT_FALSE(RegisterPythonPass(pass_desc, callbacks));
}

TEST_F(UtestFusionPassExecutor, PythonDecomposePass_InvalidOnMissingRequiredCallbacks) {
  PythonPassDescriptor pass_desc;
  pass_desc.descriptor_key = "python.decompose.invalid";
  pass_desc.pass_name = "PythonDecomposeInvalidPass";
  pass_desc.module_name = "python.pass.sample";
  pass_desc.class_name = "PythonDecomposeInvalidPass";
  pass_desc.stage = CustomPassStage::kAfterInferShape;
  pass_desc.kind = PythonPassKind::kDecompose;
  pass_desc.op_types = {"Add"};

  PythonFusionPassCallbacks callbacks;
  callbacks.create = CreateDecomposePassHolderForUt;
  callbacks.destroy = DestroyDecomposePassHolderForUt;

  EXPECT_FALSE(callbacks.IsValid(pass_desc.kind));
  EXPECT_FALSE(RegisterPythonPass(pass_desc, callbacks));
}

TEST_F(UtestFusionPassExecutor, PythonPassHolder_ReusedAcrossAdapters) {
  // Verify PythonPassHolder lifecycle works for FusionBase
  PythonPassDescriptor base_desc;
  base_desc.descriptor_key = "python.holder.base";
  base_desc.pass_name = "PythonHolderBasePass";
  base_desc.module_name = "python.pass.sample";
  base_desc.class_name = "PythonHolderBasePass";
  base_desc.stage = CustomPassStage::kAfterInferShape;
  base_desc.kind = PythonPassKind::kFusionBase;

  PythonFusionPassCallbacks base_callbacks;
  base_callbacks.create = CreatePythonFusionBasePassHolderForUt;
  base_callbacks.destroy = DestroyPythonFusionBasePassHolderForUt;
  base_callbacks.run = RunPythonFusionBasePassHolderForUt;

  ASSERT_TRUE(RegisterPythonPass(base_desc, base_callbacks));

  // Verify PythonPassHolder lifecycle works for PatternFusion
  PythonPassDescriptor pattern_desc;
  pattern_desc.descriptor_key = "python.holder.pattern";
  pattern_desc.pass_name = "PythonHolderPatternPass";
  pattern_desc.module_name = "python.pass.sample";
  pattern_desc.class_name = "PythonHolderPatternPass";
  pattern_desc.stage = CustomPassStage::kAfterInferShape;
  pattern_desc.kind = PythonPassKind::kPatternFusion;

  PythonFusionPassCallbacks pattern_callbacks;
  pattern_callbacks.create = CreatePatternFusionPassHolderForUt;
  pattern_callbacks.destroy = DestroyPatternFusionPassHolderForUt;
  pattern_callbacks.patterns = GetPatternsForUt;
  pattern_callbacks.replacement = ReplacementForUt;

  ASSERT_TRUE(RegisterPythonPass(pattern_desc, pattern_callbacks));

  // Both adapters should be valid and independently manageable
  auto base_adapter = std::make_unique<PythonFusionBasePassAdapter>(base_desc);
  auto pattern_adapter = std::make_unique<PythonPatternFusionPassAdapter>(pattern_desc);
  EXPECT_TRUE(base_adapter->IsValid());
  EXPECT_TRUE(pattern_adapter->IsValid());

  // Verify independent create/destroy
  EXPECT_EQ(g_python_fusion_base_runtime_snapshot.create_count, 1);
  EXPECT_EQ(g_pattern_fusion_runtime_snapshot.create_count, 1);

  base_adapter.reset();
  EXPECT_EQ(g_python_fusion_base_runtime_snapshot.destroy_count, 1);
  // Pattern adapter should still be valid
  EXPECT_TRUE(pattern_adapter->IsValid());

  pattern_adapter.reset();
  EXPECT_EQ(g_pattern_fusion_runtime_snapshot.destroy_count, 1);
}
} // namespace fusion
} // namespace ge

// CPython 内部分配器（_PyObject_Malloc / PyThread_allocate_lock）在 Py_Finalize()
// 后仍有残余内存不被回收，这是 CPython 的已知行为，不是业务代码的泄漏。
// pybind11 的内部类型对象（make_static_property_type / make_object_base_type）
// 在 get_internals() 中创建，在解释器关闭时也不会被释放，这是 pybind11 的已知行为。
// _ge_pass_native.so 中的 pybind11 绑定在模块卸载时的少量残余内存是 Python C 扩展的已知行为。
// 通过 LSan 抑制规则让 ut_fusion_pass_executor_utest 不因此失败。
extern "C" const char *__lsan_default_suppressions() {
  return "leak:_PyObject_Malloc\n"
         "leak:PyThread_allocate_lock\n"
         "leak:_PyObject_Realloc\n"
         "leak:PyType_GenericAlloc\n"
         "leak:pybind11::detail::make_static_property_type\n"
         "leak:pybind11::detail::make_object_base_type\n"
         "leak:pybind11::detail::get_internals\n"
         "leak:pybind11::detail::get_local_internals\n";
}
