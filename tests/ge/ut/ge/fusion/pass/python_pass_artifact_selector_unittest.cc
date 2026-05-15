/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <fstream>
#include <string>
#include <vector>

#include "compiler/graph/fusion/pass/python_pass_artifact_selector.h"

namespace ge {
namespace fusion {
namespace {
namespace selector = python_pass_artifact;

class ScopedTempTree {
 public:
  ScopedTempTree() {
    char dir_template[] = "/tmp/ge_pass_artifact_selector_ut_XXXXXX";
    const auto *created_dir = mkdtemp(dir_template);
    root_ = (created_dir == nullptr) ? std::string() : std::string(created_dir);
  }

  ~ScopedTempTree() {
    for (auto file_iter = files_.rbegin(); file_iter != files_.rend(); ++file_iter) {
      (void)remove(file_iter->c_str());
    }
    for (auto dir_iter = dirs_.rbegin(); dir_iter != dirs_.rend(); ++dir_iter) {
      (void)rmdir(dir_iter->c_str());
    }
    if (!root_.empty()) {
      (void)rmdir(root_.c_str());
    }
  }

  const std::string &Root() const {
    return root_;
  }

  std::string Path(const std::string &relative_path) const {
    return selector::JoinPath(root_, relative_path);
  }

  std::string MakeDir(const std::string &relative_path) {
    std::string current = root_;
    size_t start = 0U;
    while (start < relative_path.size()) {
      const auto end = relative_path.find('/', start);
      const auto part = relative_path.substr(start, end == std::string::npos ? end : end - start);
      if (!part.empty()) {
        current = selector::JoinPath(current, part);
        if (mkdir(current.c_str(), 0700) == 0) {
          dirs_.push_back(current);
        }
      }
      if (end == std::string::npos) {
        break;
      }
      start = end + 1U;
    }
    return current;
  }

  std::string WriteFile(const std::string &relative_path, const std::string &content) {
    const auto dir = selector::DirName(relative_path);
    if ((dir != ".") && (dir != relative_path)) {
      (void)MakeDir(dir);
    }
    const auto file_path = Path(relative_path);
    std::ofstream output(file_path);
    output << content;
    files_.push_back(file_path);
    return file_path;
  }

 private:
  std::string root_;
  std::vector<std::string> dirs_;
  std::vector<std::string> files_;
};

std::string MakeManifest(const std::string &python_tag, const std::string &platform_tag,
                         const uint32_t bridge_abi) {
  return "{\n"
         "  \"python_tag\": \"" + python_tag + "\",\n"
         "  \"platform\": \"" + platform_tag + "\",\n"
         "  \"bridge_abi\": " + std::to_string(bridge_abi) + ",\n"
         "  \"artifacts\": {\n"
         "    \"bridge\": \"libge_python_pass_bridge.so\",\n"
         "    \"native\": \"_ge_pass_native.so\"\n"
         "  }\n"
         "}\n";
}

void PrepareArtifactSet(ScopedTempTree &tree, const std::string &artifact_dir,
                        const std::string &python_tag, const uint32_t bridge_abi) {
  const auto platform_tag = selector::CurrentPlatformTag();
  tree.WriteFile(selector::JoinPath(artifact_dir, "libge_python_pass_bridge.so"), "bridge");
  tree.WriteFile(selector::JoinPath(artifact_dir, "_ge_pass_native.so"), "native");
  tree.WriteFile(selector::JoinPath(artifact_dir, "manifest.json"),
                 MakeManifest(python_tag, platform_tag, bridge_abi));
}

TEST(PythonPassArtifactSelectorTest, ParsePythonTagSupportsSupportedMinorVersions) {
  EXPECT_EQ(selector::ParsePythonTag("3.9.18"), "cp39");
  EXPECT_EQ(selector::ParsePythonTag("3.10.12"), "cp310");
  EXPECT_EQ(selector::ParsePythonTag("3.13.2 (main, Jan 1 2026)"), "cp313");
  EXPECT_EQ(selector::ParsePythonTag("3.14.0rc1"), "cp314");
}

TEST(PythonPassArtifactSelectorTest, ParsePythonTagRejectsInvalidVersionString) {
  EXPECT_EQ(selector::ParsePythonTag(nullptr), "");
  EXPECT_EQ(selector::ParsePythonTag("python 3.11"), "");
  EXPECT_EQ(selector::ParsePythonTag("3.x.1"), "");
  EXPECT_EQ(selector::ParsePythonTag(""), "");
}

TEST(PythonPassArtifactSelectorTest, PythonRuntimeKeyToStringHandlesResolvedAndUnresolvedState) {
  selector::PythonRuntimeKey runtime_key;
  EXPECT_EQ(runtime_key.ToString(), "unresolved");

  runtime_key.source = "PATH";
  EXPECT_EQ(runtime_key.ToString(), "PATH");

  runtime_key.python_tag = "cp313";
  runtime_key.version = "3.13.2";
  runtime_key.is_initialized = true;
  EXPECT_EQ(runtime_key.ToString(), "source[PATH], python_tag[cp313], initialized[1], version[3.13.2]");
}

TEST(PythonPassArtifactSelectorTest, PathHelpersHandleCommonLayouts) {
  EXPECT_EQ(selector::DirName("/a/b/c.so"), "/a/b");
  EXPECT_EQ(selector::DirName("/a"), "/");
  EXPECT_EQ(selector::DirName("c.so"), ".");
  EXPECT_EQ(selector::BaseName("/a/b/c.so"), "c.so");
  EXPECT_EQ(selector::BaseName("c.so"), "c.so");
  EXPECT_EQ(selector::JoinPath("", "c.so"), "c.so");
  EXPECT_EQ(selector::JoinPath("/a/b", "c.so"), "/a/b/c.so");
  EXPECT_EQ(selector::JoinPath("/a/b/", "c.so"), "/a/b/c.so");
  EXPECT_EQ(selector::ResolveRealPath(nullptr), "");
  EXPECT_EQ(selector::ResolveRealPath(""), "");
}

TEST(PythonPassArtifactSelectorTest, LoadArtifactManifestReturnsResolvedArtifactPaths) {
  ScopedTempTree tree;
  ASSERT_FALSE(tree.Root().empty());
  PrepareArtifactSet(tree, "artifact", "cp313", 1U);

  selector::PythonPassArtifactSet artifact;
  ASSERT_TRUE(selector::LoadArtifactManifest(tree.Path("artifact/manifest.json"), artifact));
  EXPECT_EQ(artifact.python_tag, "cp313");
  EXPECT_EQ(artifact.platform, selector::CurrentPlatformTag());
  EXPECT_EQ(artifact.bridge_abi, 1U);
  EXPECT_EQ(selector::BaseName(artifact.bridge_path), "libge_python_pass_bridge.so");
  EXPECT_EQ(selector::BaseName(artifact.native_module_path), "_ge_pass_native.so");
}

TEST(PythonPassArtifactSelectorTest, LoadArtifactManifestRejectsBrokenManifest) {
  ScopedTempTree tree;
  ASSERT_FALSE(tree.Root().empty());
  tree.WriteFile("bad_json/manifest.json", "{");
  tree.WriteFile("missing_fields/manifest.json", "{\"python_tag\":\"cp313\"}");
  tree.WriteFile("bad_artifacts/manifest.json",
                 "{\"python_tag\":\"cp313\",\"platform\":\"" + selector::CurrentPlatformTag() +
                 "\",\"bridge_abi\":1,\"artifacts\":{\"bridge\":\"libge_python_pass_bridge.so\"}}");
  tree.WriteFile("missing_native/libge_python_pass_bridge.so", "bridge");
  tree.WriteFile("missing_native/manifest.json", MakeManifest("cp313", selector::CurrentPlatformTag(), 1U));

  selector::PythonPassArtifactSet artifact;
  EXPECT_FALSE(selector::LoadArtifactManifest(tree.Path("bad_json/manifest.json"), artifact));
  EXPECT_FALSE(selector::LoadArtifactManifest(tree.Path("missing_fields/manifest.json"), artifact));
  EXPECT_FALSE(selector::LoadArtifactManifest(tree.Path("bad_artifacts/manifest.json"), artifact));
  EXPECT_FALSE(selector::LoadArtifactManifest(tree.Path("not_exist/manifest.json"), artifact));
  EXPECT_FALSE(selector::LoadArtifactManifest(tree.Path("missing_native/manifest.json"), artifact));
}

TEST(PythonPassArtifactSelectorTest, BuildGePackageDirCandidatesSupportsRunPackageAndWheelLayout) {
  ScopedTempTree tree;
  ASSERT_FALSE(tree.Root().empty());
  tree.MakeDir("run/lib64");
  tree.MakeDir("run/python/site-packages/ge");
  tree.MakeDir("wheel/ge/_capi");
  tree.MakeDir("inplace/ge");

  const auto run_dirs = selector::BuildGePackageDirCandidates(tree.Path("run/lib64/libge_compiler.so"));
  ASSERT_EQ(run_dirs.size(), 1U);
  EXPECT_EQ(run_dirs[0], tree.Path("run/python/site-packages/ge"));

  const auto wheel_dirs = selector::BuildGePackageDirCandidates(tree.Path("wheel/ge/_capi/graph.so"));
  ASSERT_EQ(wheel_dirs.size(), 1U);
  EXPECT_EQ(wheel_dirs[0], tree.Path("wheel/ge"));

  const auto inplace_dirs = selector::BuildGePackageDirCandidates(tree.Path("inplace/ge/graph.so"));
  ASSERT_EQ(inplace_dirs.size(), 1U);
  EXPECT_EQ(inplace_dirs[0], tree.Path("inplace/ge"));

  EXPECT_TRUE(selector::BuildGePackageDirCandidates("").empty());
}

TEST(PythonPassArtifactSelectorTest, BuildBridgeLibraryCandidatesPrefersMatchingPrebuiltArtifact) {
  ScopedTempTree tree;
  ASSERT_FALSE(tree.Root().empty());
  tree.MakeDir("run/lib64");
  tree.WriteFile("run/lib64/ge_compiler.so", "loader");
  PrepareArtifactSet(tree, "run/python/site-packages/ge/passes/python_pass_artifacts/cp313-linux", "cp313", 1U);
  PrepareArtifactSet(tree, "run/python/site-packages/ge/passes/python_pass_artifacts/cp312-linux", "cp312", 1U);
  PrepareArtifactSet(tree, "run/python/site-packages/ge/passes/python_pass_artifacts/cp313-bad-abi", "cp313", 2U);

  selector::PythonRuntimeKey runtime_key;
  runtime_key.python_tag = "cp313";
  const auto candidates = selector::BuildBridgeLibraryCandidates(
      runtime_key, tree.Path("run/lib64/ge_compiler.so"), "libge_python_pass_bridge.so", 1U);

  ASSERT_EQ(candidates.size(), 3U);
  EXPECT_EQ(selector::BaseName(candidates[0].bridge_path), "libge_python_pass_bridge.so");
  EXPECT_EQ(selector::BaseName(candidates[0].native_module_path), "_ge_pass_native.so");
  EXPECT_NE(candidates[0].artifact_root.find("cp313-linux"), std::string::npos);
  EXPECT_EQ(candidates[1].bridge_path, tree.Path("run/lib64/libge_python_pass_bridge.so"));
  EXPECT_EQ(candidates[2].bridge_path, "libge_python_pass_bridge.so");
}

TEST(PythonPassArtifactSelectorTest, BuildBridgeLibraryCandidatesFallsBackWhenRuntimeTagIsUnknown) {
  ScopedTempTree tree;
  ASSERT_FALSE(tree.Root().empty());
  tree.MakeDir("run/lib64");

  selector::PythonRuntimeKey runtime_key;
  const auto candidates = selector::BuildBridgeLibraryCandidates(
      runtime_key, tree.Path("run/lib64/ge_compiler.so"), "libge_python_pass_bridge.so", 1U);

  ASSERT_EQ(candidates.size(), 2U);
  EXPECT_EQ(candidates[0].bridge_path, tree.Path("run/lib64/libge_python_pass_bridge.so"));
  EXPECT_EQ(candidates[1].bridge_path, "libge_python_pass_bridge.so");
}

TEST(PythonPassArtifactSelectorTest, BuildPrebuiltBridgeLibraryCandidatesSkipsInvalidManifest) {
  ScopedTempTree tree;
  ASSERT_FALSE(tree.Root().empty());
  tree.MakeDir("run/lib64");
  tree.WriteFile("run/lib64/ge_compiler.so", "loader");
  tree.WriteFile("run/python/site-packages/ge/passes/python_pass_artifacts/bad/manifest.json", "{");

  selector::PythonRuntimeKey runtime_key;
  runtime_key.python_tag = "cp313";
  const auto candidates = selector::BuildPrebuiltBridgeLibraryCandidates(
      runtime_key, tree.Path("run/lib64/ge_compiler.so"), 1U);
  EXPECT_TRUE(candidates.empty());
}

TEST(PythonPassArtifactSelectorTest, AppendMatchedArtifactCandidateRejectsPlatformMismatch) {
  selector::PythonRuntimeKey runtime_key;
  runtime_key.python_tag = "cp313";
  selector::PythonPassArtifactSet artifact;
  artifact.python_tag = "cp313";
  artifact.platform = "linux-other";
  artifact.bridge_abi = 1U;

  std::vector<selector::BridgeLibraryCandidate> candidates;
  selector::AppendMatchedArtifactCandidate(runtime_key, artifact, selector::CurrentPlatformTag(), 1U, candidates);
  EXPECT_TRUE(candidates.empty());
}

}  // namespace
}  // namespace fusion
}  // namespace ge
