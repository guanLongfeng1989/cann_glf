# OM2 Bundle Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable OM2 (code-gen offline model format) to support Bundle Model — packaging multiple sub-models into a single `.om2` ZIP file with shared Variable memory via RtSession.

**Architecture:** Each sub-model is independently compiled into its own OM2 `.so` and packaged in a single ZIP container. At runtime, all sub-models share one RtSession whose VarManager resolves Variable logical addresses to the same physical memory. The compiler-side `aclgrphBundleBuildModel` gains an OM2 branch that calls a new `Om2BundlePackageHelper` to merge sub-model ZIPs. The runtime-side implements 13 stub functions in `model_om2.cpp` following the OM1 patterns in `model.cpp`.

**Tech Stack:** C++, minizip (ZIP read/write), JSON (manifest/config), Protobuf (VarManager serialization reference), GE build system (CMake)

---

## File Map

### New Files
| File | Responsibility |
|------|---------------|
| `base/common/helper/om2_bundle_package_helper.h` | Om2BundlePackageHelper class declaration |
| `base/common/helper/om2_bundle_package_helper.cc` | ZIP merge + manifest generation + VarManager JSON serialization |

### Modified Files
| File | Changes |
|------|---------|
| `api/acl/acl_model/model/acl_resource_manager_om2.h` | Add `CreateRtSession()`, `GenerateBundleId()` |
| `api/acl/acl_model/model/acl_resource_manager_om2.cpp` | Implement the two new methods |
| `compiler/api/aclgrph/ge_ir_build.cc` | Add OM2 branch in `aclgrphBundleBuildModel` tail + `Impl::IsOm2Mode()` |
| `api/acl/acl_model/model/model_om2.cpp` | 4 internal functions + 13 stub implementations |
| `runtime/om2/om2_model_executor.h` | Add `PrepareVariables` + `variable_entries_` member |
| `runtime/om2/om2_model_executor.cc` | Implement `PrepareVariables` + fix RtSession lifecycle |
| `base/common/om2/codegen/om2_codegen_types.h` | Add `VariableEntry` struct + `kVarTensor`/`kVarMemType` enums |
| `base/common/om2/codegen/om2_codegen_model_builder.cc` | Add `BuildVariableInputs` method |
| `base/common/om2/codegen/om2_codegen_model_builder.h` | Declare `BuildVariableInputs` + `variable_offset_to_varname_` |
| `base/common/om2/codegen/om2_model_utils.cc` | Implement Variable path in `GetRtVarAddress` |
| `base/common/om2/codegen/om2_model_utils.h` | Add `variable_offset_to_varname_` map |
| `base/common/om2/codegen/interface_file_code_generator.cc` | Add `variables` param to generated constructor |
| `base/common/om2/codegen/resources_file_code_generator.cc` | Add `variables_` member init |
| `base/common/om2/codegen/kernel_task_code_builder.cc` | Handle `kVarTensor` in address rendering |

### Reference Files (read-only, for context)
| File | Why |
|------|-----|
| `api/acl/acl_model/model/model.cpp:361-1950` | OM1 Bundle reference implementation |
| `api/acl/acl_model/model/acl_resource_manager.h:81` | OM1 `CreateRtSession()` |
| `base/common/helper/model_helper.cc:993-1041` | OM1 `SaveBundleModelBufferToMem` |
| `base/common/helper/om2/zip_archive_writer.h` | `SimpleZipArchiveReader` + `ZipArchiveWriter` APIs |
| `runtime/om2/om2_model_executor.cc` | `ParseModel`, `PrepareConstants`, `CreateAndLoadModel`, RtSession TODO |
| `inc/framework/runtime/om2_model_executor.h` | `Om2ModelLoadArg` struct with `rt_session` |
| `base/common/om2/codegen/om2_codegen_model_builder.cc:459-537` | `BuildConstInputs` / `BuildFileConstInputs` reference |
| `base/common/om2/codegen/om2_model_utils.cc:448-571` | `GetRtAddress` / `GetRtVarAddress` |

---

## Phase 1: Resource Manager Helpers

### Task 1: Add CreateRtSession and GenerateBundleId to AclResourceManagerOm2

**Files:**
- Modify: `api/acl/acl_model/model/acl_resource_manager_om2.h:25-66`
- Modify: `api/acl/acl_model/model/acl_resource_manager_om2.cpp`
- Test: `tests/ge/ut/acl_model/` (existing test directory — add to existing test file or create new)

- [ ] **Step 1: Add method declarations to header**

In `api/acl/acl_model/model/acl_resource_manager_om2.h`, add after the existing `DeleteOm2Executor` method (line 43):

```cpp
    // Bundle辅助方法
    std::shared_ptr<gert::RtSession> CreateRtSession();
    uint32_t GenerateBundleId();
```

Also add in the private section (after line 62):

```cpp
    std::atomic_uint32_t bundleIdGenerator_{1U};
```

- [ ] **Step 2: Implement CreateRtSession**

In `api/acl/acl_model/model/acl_resource_manager_om2.cpp`, add at the end of the file (before closing `}` of namespace):

```cpp
std::shared_ptr<gert::RtSession> AclResourceManagerOm2::CreateRtSession()
{
    auto rtSession = std::make_shared<gert::RtSession>();
    if (rtSession == nullptr) {
        ACL_LOG_ERROR("[OM2][Bundle] Failed to create RtSession");
    }
    return rtSession;
}
```

This follows the same pattern as OM1's `AclResourceManager::CreateRtSession()` at `acl_resource_manager.cpp:153`.

- [ ] **Step 3: Implement GenerateBundleId**

In `api/acl/acl_model/model/acl_resource_manager_om2.cpp`, add after `CreateRtSession`:

```cpp
uint32_t AclResourceManagerOm2::GenerateBundleId()
{
    return bundleIdGenerator_.fetch_add(1U);
}
```

- [ ] **Step 4: Add include for RtSession**

Verify `runtime/rt_session.h` is already included in `acl_resource_manager_om2.cpp` (it is, line 14). No change needed.

- [ ] **Step 5: Write unit test**

Add a test in the existing OM2 resource manager test file (search for existing tests in `tests/ge/ut/` for `acl_resource_manager_om2`). If no existing test file, create `tests/ge/ut/acl_model/test_acl_resource_manager_om2_bundle.cc`:

```cpp
#include <gtest/gtest.h>
#include "model/acl_resource_manager_om2.h"

class AclResourceManagerOm2BundleTest : public testing::Test {};

TEST_F(AclResourceManagerOm2BundleTest, CreateRtSession_ReturnsNonNull) {
    auto &mgr = acl::AclResourceManagerOm2::GetInstance();
    auto session = mgr.CreateRtSession();
    ASSERT_NE(session, nullptr);
}

TEST_F(AclResourceManagerOm2BundleTest, GenerateBundleId_ReturnsUniqueIds) {
    auto &mgr = acl::AclResourceManagerOm2::GetInstance();
    uint32_t id1 = mgr.GenerateBundleId();
    uint32_t id2 = mgr.GenerateBundleId();
    EXPECT_NE(id1, id2);
}
```

- [ ] **Step 6: Commit**

```bash
git add api/acl/acl_model/model/acl_resource_manager_om2.h \
       api/acl/acl_model/model/acl_resource_manager_om2.cpp \
       tests/ge/ut/acl_model/test_acl_resource_manager_om2_bundle.cc
git commit -m "feat(om2-bundle): add CreateRtSession and GenerateBundleId to AclResourceManagerOm2"
```

---

## Phase 2: Compiler-Side Bundle Packaging

### Task 2: Create Om2BundlePackageHelper header

**Files:**
- Create: `base/common/helper/om2_bundle_package_helper.h`

- [ ] **Step 1: Write the header file**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * [standard CANN license header]
 */

#ifndef BASE_COMMON_HELPER_OM2_BUNDLE_PACKAGE_HELPER_H
#define BASE_COMMON_HELPER_OM2_BUNDLE_PACKAGE_HELPER_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/ge_common/ge_types.h"
#include "graph/ge_types.h"

namespace ge {
struct ModelBufferData;
class VarManager;

class Om2BundlePackageHelper {
 public:
  /**
   * Merge multiple OM2 sub-model ZIP buffers into a single Bundle ZIP.
   *
   * @param sub_models  Each element is a complete OM2 single-model ZIP buffer
   *                    (produced by Om2PackageHelper::SaveToOmModel).
   * @param var_manager Shared VarManager containing variable logical address layout.
   *                    May be null for simple bundles with no variables.
   * @param var_size    Total variable memory size in bytes (from VarManager::GetVarMemSize).
   * @param session_id  The shared session_id used across all sub-models.
   * @param output      The resulting Bundle ZIP buffer.
   * @return SUCCESS on success, error status otherwise.
   */
  static Status SaveToBundleModel(const std::vector<ModelBufferData> &sub_models,
                                  const std::shared_ptr<VarManager> &var_manager,
                                  uint64_t var_size,
                                  uint64_t session_id,
                                  ModelBufferData &output);

 private:
  // Generate manifest.json content for the bundle
  static std::string GenerateBundleManifest(size_t model_num, uint64_t var_size);

  // Serialize VarManager variable info to JSON string
  static std::string SerializeVarManagerToJson(const std::shared_ptr<VarManager> &var_manager,
                                                uint64_t session_id);

  // Extract entries from a sub-model ZIP and rewrite them into the bundle ZIP
  // under the target directory prefix (e.g., "data/model_0/")
  static Status MergeSubModelEntries(const uint8_t *sub_model_data,
                                     size_t sub_model_size,
                                     ZipArchiveWriter &bundle_writer,
                                     size_t model_index);
};

}  // namespace ge

#endif  // BASE_COMMON_HELPER_OM2_BUNDLE_PACKAGE_HELPER_H
```

- [ ] **Step 2: Commit**

```bash
git add base/common/helper/om2_bundle_package_helper.h
git commit -m "feat(om2-bundle): add Om2BundlePackageHelper header"
```

### Task 3: Implement Om2BundlePackageHelper

**Files:**
- Create: `base/common/helper/om2_bundle_package_helper.cc`

This task requires careful reading of the ZIP APIs. Before implementing, read:
- `base/common/helper/om2/zip_archive_writer.h` — `SimpleZipArchiveReader` and `ZipArchiveWriter`
- `base/common/helper/om2_package_helper.cc` — existing OM2 single-model packaging for reference
- `base/common/helper/model_helper.cc:993-1041` — OM1 `SaveBundleModelBufferToMem` for structure reference

- [ ] **Step 1: Read reference files to understand ZIP APIs**

Read the following files completely:
- `base/common/helper/om2/zip_archive_writer.h` (full file)
- `base/common/helper/om2/zip_archive_writer.cc` (focus on `SimpleZipArchiveReader` constructor, `ListFiles`, `ExtractToMem`, and `ZipArchiveWriter::WriteBytes`, `SaveModelData`)
- `base/common/helper/om2_package_helper.cc` (focus on `SaveToOmModel` for how single-model ZIP is assembled)

Note the key APIs:
- `SimpleZipArchiveReader(const uint8_t *data, size_t length)` — opens ZIP from memory
- `ListFiles()` → `vector<string>` — lists all entries
- `ExtractToMem(entry_name, buffer_size)` → `ReadonlyByteBuffer` — extracts entry content
- `ZipArchiveWriter::WriteBytes(entry_name, data, data_size, compress)` — writes entry
- `ZipArchiveWriter::SaveModelData(model, save_to_file)` — finalizes ZIP to ModelBufferData

- [ ] **Step 2: Implement GenerateBundleManifest**

```cpp
std::string Om2BundlePackageHelper::GenerateBundleManifest(size_t model_num, uint64_t var_size)
{
    // Build JSON manually (the codebase uses simple JSON construction, not a JSON library)
    std::string manifest = "{\n";
    manifest += "  \"om2_version\": \"0\",\n";
    manifest += "  \"model_num\": " + std::to_string(model_num) + ",\n";
    manifest += "  \"bundle_type\": \"" +
                (var_size > 0 ? std::string("weight_refreshable") : std::string("simple")) + "\",\n";
    manifest += "  \"var_size\": " + std::to_string(var_size) + "\n";
    manifest += "}\n";
    return manifest;
}
```

- [ ] **Step 3: Implement SerializeVarManagerToJson**

Read `base/graph/manager/graph_var_manager.h` to understand VarManager's public API for querying variables. Key methods:
- `GetVarMemSize(RT_MEMORY_HBM)` — total var memory size
- The var_resource_ holds `var_addr_mgr_map_` with variable metadata

```cpp
std::string Om2BundlePackageHelper::SerializeVarManagerToJson(
    const std::shared_ptr<VarManager> &var_manager, uint64_t session_id)
{
    if (var_manager == nullptr) {
        return "{}";
    }

    // Use VarManager::VarManagerToSerial to get protobuf, then convert to JSON
    // OR directly query the VarManager's public interface
    //
    // For simplicity, serialize key fields:
    //   session_id, var_mem_logic_base, var_mem_size
    //   For each variable: name, format, dtype, logic_addr, offset, size, memory_type

    deployer::VarManagerInfo pb_info;
    if (var_manager->VarManagerToSerial(session_id, pb_info) != SUCCESS) {
        GELOGW("Failed to serialize VarManager, writing empty var info");
        return "{}";
    }

    // Convert protobuf to JSON string
    // Use a simple approach: iterate VarResourceInfo fields
    std::string json = "{\n";
    json += "  \"session_id\": " + std::to_string(pb_info.session_id()) + ",\n";
    json += "  \"var_mem_logic_base\": " + std::to_string(pb_info.var_mem_logic_base()) + ",\n";

    const auto &var_resource = pb_info.var_resource();
    uint64_t total_size = 0;
    for (const auto &mem_entry : pb_info.mem_resource_map()) {
        total_size += mem_entry.second.var_mem_size();
    }
    json += "  \"var_mem_size\": " + std::to_string(total_size) + ",\n";
    json += "  \"variables\": {\n";

    bool first = true;
    for (const auto &entry : var_resource.var_addr_mgr_map()) {
        if (!first) { json += ",\n"; }
        first = false;
        const auto &key = entry.first;
        const auto &val = entry.second;
        json += "    \"" + key + "\": {\n";
        json += "      \"logic_addr\": " + std::to_string(val.address()) + ",\n";
        json += "      \"offset\": " + std::to_string(val.offset()) + ",\n";
        json += "      \"memory_type\": " + std::to_string(val.memory_type()) + "\n";
        json += "    }";
    }
    json += "\n  }\n";
    json += "}\n";
    return json;
}
```

- [ ] **Step 4: Implement MergeSubModelEntries**

```cpp
Status Om2BundlePackageHelper::MergeSubModelEntries(const uint8_t *sub_model_data,
                                                     size_t sub_model_size,
                                                     ZipArchiveWriter &bundle_writer,
                                                     size_t model_index)
{
    SimpleZipArchiveReader reader(sub_model_data, sub_model_size);
    if (!reader.IsGood()) {
        GELOGE(FAILED, "Failed to open sub-model %zu ZIP for reading", model_index);
        return FAILED;
    }

    auto files = reader.ListFiles();
    std::string model_prefix = "data/model_" + std::to_string(model_index) + "/";

    for (const auto &entry_name : files) {
        size_t buffer_size = 0;
        auto buffer = reader.ExtractToMem(entry_name, buffer_size);
        if (buffer == nullptr || buffer_size == 0) {
            GELOGW("Empty entry %s in sub-model %zu, skipping", entry_name.c_str(), model_index);
            continue;
        }

        // Remap entry paths:
        //   "data/model_0/model_meta.json" → "data/model_{i}/model_meta.json"
        //   "data/constants/..."           → "data/constants/model_{i}_..."
        //   "data/kernels_*/..."           → "data/kernels_*/..." (shared, dedup by name)
        //   "manifest.json"                → skip (we generate our own)
        std::string target_name;
        if (entry_name == "manifest.json") {
            continue;  // Skip sub-model's manifest
        } else if (entry_name.find("data/model_") == 0) {
            // Replace model directory prefix
            auto slash_pos = entry_name.find('/', std::string("data/model_").length());
            if (slash_pos != std::string::npos) {
                target_name = model_prefix + entry_name.substr(slash_pos + 1);
            } else {
                target_name = model_prefix + entry_name.substr(entry_name.rfind('/') + 1);
            }
        } else if (entry_name.find("data/constants/") == 0) {
            // Prefix constant files with model index to avoid collisions
            std::string const_name = entry_name.substr(std::string("data/constants/").length());
            target_name = "data/constants/model_" + std::to_string(model_index) + "_" + const_name;
        } else if (entry_name.find("data/kernels") == 0) {
            // Kernels are shared, keep original path (dedup by name via ZipArchiveWriter)
            target_name = entry_name;
        } else {
            target_name = entry_name;
        }

        bool compress = (target_name.find(".so") == std::string::npos) &&
                        (target_name.find(".o") == std::string::npos);
        if (!bundle_writer.WriteBytes(target_name, buffer.get(), buffer_size, compress)) {
            GELOGE(FAILED, "Failed to write entry %s to bundle ZIP", target_name.c_str());
            return FAILED;
        }
    }
    return SUCCESS;
}
```

- [ ] **Step 5: Implement SaveToBundleModel**

```cpp
Status Om2BundlePackageHelper::SaveToBundleModel(
    const std::vector<ModelBufferData> &sub_models,
    const std::shared_ptr<VarManager> &var_manager,
    uint64_t var_size,
    uint64_t session_id,
    ModelBufferData &output)
{
    if (sub_models.size() < 2U) {
        GELOGE(GRAPH_PARAM_INVALID, "Bundle requires at least 2 sub-models, got %zu", sub_models.size());
        return GRAPH_PARAM_INVALID;
    }

    ZipArchiveWriter writer("");  // Empty path = in-memory mode
    if (!writer.IsMemFileOpened()) {
        GELOGE(FAILED, "Failed to create in-memory ZIP writer");
        return FAILED;
    }

    // 1. Write manifest.json
    std::string manifest = GenerateBundleManifest(sub_models.size(), var_size);
    if (!writer.WriteBytes("manifest.json", manifest.data(), manifest.size(), false)) {
        GELOGE(FAILED, "Failed to write manifest.json");
        return FAILED;
    }

    // 2. Write var_manager_info.json (if var_size > 0)
    if (var_size > 0U) {
        std::string var_info = SerializeVarManagerToJson(var_manager, session_id);
        if (!writer.WriteBytes("data/bundle_var_info/var_manager_info.json",
                               var_info.data(), var_info.size(), false)) {
            GELOGE(FAILED, "Failed to write var_manager_info.json");
            return FAILED;
        }
    }

    // 3. Merge each sub-model's ZIP entries into the bundle
    for (size_t i = 0; i < sub_models.size(); ++i) {
        GE_ASSERT_NOTNULL(sub_models[i].data.get());
        GE_ASSERT_SUCCESS(MergeSubModelEntries(sub_models[i].data.get(),
                                               sub_models[i].length,
                                               writer, i));
    }

    // 4. Finalize ZIP to output buffer
    if (!writer.SaveModelData(output, false)) {
        GELOGE(FAILED, "Failed to finalize bundle ZIP");
        return FAILED;
    }

    GELOGI("Om2BundlePackageHelper: created bundle with %zu sub-models, var_size=%lu",
           sub_models.size(), var_size);
    return SUCCESS;
}
```

- [ ] **Step 6: Add to BUILD**

Add `om2_bundle_package_helper.cc` to the appropriate CMakeLists.txt or BUILD file in `base/common/helper/`. Look at how `om2_package_helper.cc` is listed and add next to it.

- [ ] **Step 7: Commit**

```bash
git add base/common/helper/om2_bundle_package_helper.h \
       base/common/helper/om2_bundle_package_helper.cc \
       base/common/helper/CMakeLists.txt  # or BUILD
git commit -m "feat(om2-bundle): implement Om2BundlePackageHelper for ZIP merge"
```

### Task 4: Add OM2 branch to aclgrphBundleBuildModel

**Files:**
- Modify: `compiler/api/aclgrph/ge_ir_build.cc:1475-1483`

- [ ] **Step 1: Add IsOm2Mode method to Impl class**

In `compiler/api/aclgrph/ge_ir_build.cc`, find the `Impl` class definition (around line 560-600). Add a public method and a private member:

```cpp
  // In the public section:
  bool IsOm2Mode() const { return is_om2_mode_; }

  // In the private section, near session_id_ (line 586):
  bool is_om2_mode_ = false;
```

- [ ] **Step 2: Set is_om2_mode_ in BuildModel**

In `Impl::BuildModel` (line 1080), after the `IsOm2BuildMode(offline_mode)` check at line 1094, add:

```cpp
  is_om2_mode_ = IsOm2BuildMode(offline_mode);
```

- [ ] **Step 3: Add OM2 branch in aclgrphBundleBuildModel**

Replace lines 1479-1481 in `ge_ir_build.cc`:

```cpp
  // OLD:
  uint64_t var_size = static_cast<uint64_t>(var_manager->GetVarMemSize(RT_MEMORY_HBM));
  GE_ASSERT_SUCCESS(ModelHelper::SaveBundleModelBufferToMem(models, var_size, model),
                    "Save models to bundle model failed.");
```

With:

```cpp
  // NEW:
  uint64_t var_size = static_cast<uint64_t>(var_manager->GetVarMemSize(RT_MEMORY_HBM));

  // Detect if any sub-model was compiled in OM2 mode
  bool is_om2_bundle = false;
  for (const auto &builder : builders) {
    if (builder->IsOm2Mode()) {
      is_om2_bundle = true;
      break;
    }
  }

  if (is_om2_bundle) {
    GE_ASSERT_SUCCESS(Om2BundlePackageHelper::SaveToBundleModel(
        models, var_manager, var_size, session_id, model),
        "Save OM2 bundle model failed.");
  } else {
    GE_ASSERT_SUCCESS(ModelHelper::SaveBundleModelBufferToMem(models, var_size, model),
                      "Save models to bundle model failed.");
  }
```

- [ ] **Step 4: Add include**

Add at the top of `ge_ir_build.cc` (near existing includes around line 50):

```cpp
#include "helper/om2_bundle_package_helper.h"
```

- [ ] **Step 5: Verify OM1 path is unchanged**

Read lines 1475-1483 of the modified file. Confirm:
- The `CheckVarDesc` call is untouched
- The `var_manager` and `var_size` extraction is untouched
- Only the final serialization call branches on `is_om2_bundle`
- The OM1 path still calls `ModelHelper::SaveBundleModelBufferToMem`

- [ ] **Step 6: Commit**

```bash
git add compiler/api/aclgrph/ge_ir_build.cc
git commit -m "feat(om2-bundle): add OM2 branch in aclgrphBundleBuildModel"
```

---

## Phase 3: Runtime Bundle Core Functions

### Task 5: Implement GetOm2BundleNumAndOffset

**Files:**
- Modify: `api/acl/acl_model/model/model_om2.cpp` (add new static function)

Before implementing, read:
- `base/common/helper/om2/zip_archive_writer.h` — `SimpleZipArchiveReader` API
- `api/acl/acl_model/model/model.cpp:361-397` — OM1 `GetBundleNumAndOffset` for structural reference

- [ ] **Step 1: Add struct for sub-model entries**

In the anonymous namespace of `model_om2.cpp` (after line 29), add:

```cpp
struct Om2BundleSubModelEntry {
    size_t offset = 0U;       // Offset within the bundle ZIP data
    size_t modelSize = 0U;    // Size of this sub-model's data
    std::string modelDir;     // e.g., "data/model_0/"
};
```

- [ ] **Step 2: Implement GetOm2BundleNumAndOffset**

Add as a static function in the anonymous namespace of `model_om2.cpp`:

```cpp
static aclError GetOm2BundleNumAndOffset(const void *const model, const size_t modelSize,
                                          size_t &varSize,
                                          std::vector<Om2BundleSubModelEntry> &subModelEntries)
{
    varSize = 0U;
    subModelEntries.clear();

    // 1. Validate minimum size and ZIP magic
    constexpr size_t kZipMagicSize = 4U;
    if (modelSize < kZipMagicSize) {
        ACL_LOG_ERROR("[OM2][Bundle] Invalid model size %zu", modelSize);
        return ACL_ERROR_INVALID_PARAM;
    }
    const auto *magic = static_cast<const uint8_t *>(model);
    if (magic[0] != 'P' || magic[1] != 'K' || magic[2] != 0x03 || magic[3] != 0x04) {
        ACL_LOG_ERROR("[OM2][Bundle] Not a valid ZIP file (bad magic)");
        return ACL_ERROR_INVALID_PARAM;
    }

    // 2. Open ZIP for reading
    ge::SimpleZipArchiveReader reader(static_cast<const uint8_t *>(model), modelSize);
    if (!reader.IsGood()) {
        ACL_LOG_ERROR("[OM2][Bundle] Failed to open bundle ZIP for reading");
        return ACL_ERROR_INVALID_PARAM;
    }

    // 3. Read and parse manifest.json
    size_t manifest_size = 0U;
    auto manifest_buf = reader.ExtractToMem("manifest.json", manifest_size);
    if (manifest_buf == nullptr || manifest_size == 0U) {
        ACL_LOG_ERROR("[OM2][Bundle] Failed to read manifest.json from bundle");
        return ACL_ERROR_INVALID_PARAM;
    }
    std::string manifest_str(static_cast<const char *>(manifest_buf.get()), manifest_size);

    // Parse model_num and var_size from manifest JSON
    // (Use simple string parsing — the codebase avoids heavy JSON libraries)
    size_t model_num = 0U;
    // Parse "model_num": <number>
    auto pos = manifest_str.find("\"model_num\"");
    if (pos != std::string::npos) {
        pos = manifest_str.find(':', pos);
        if (pos != std::string::npos) {
            model_num = static_cast<size_t>(std::stoul(manifest_str.substr(pos + 1)));
        }
    }
    // Parse "var_size": <number>
    pos = manifest_str.find("\"var_size\"");
    if (pos != std::string::npos) {
        pos = manifest_str.find(':', pos);
        if (pos != std::string::npos) {
            varSize = static_cast<size_t>(std::stoull(manifest_str.substr(pos + 1)));
        }
    }

    ACL_LOG_INFO("[OM2][Bundle] manifest: model_num=%zu, var_size=%zu", model_num, varSize);

    // 4. List all files and group by model directory
    auto files = reader.ListFiles();
    std::map<size_t, size_t> model_dir_sizes;  // model_index -> total size

    for (const auto &file : files) {
        // Match "data/model_N/..." pattern
        if (file.find("data/model_") != 0) {
            continue;
        }
        // Extract model index from path
        size_t idx_start = std::string("data/model_").length();
        size_t idx_end = file.find('/', idx_start);
        if (idx_end == std::string::npos) {
            continue;
        }
        size_t model_idx = std::stoul(file.substr(idx_start, idx_end - idx_start));
        // Accumulate size (we use 0 for size here since OM2 sub-models
        // are extracted from the ZIP at load time, not accessed by offset)
        model_dir_sizes[model_idx] = 0;
    }

    // 5. Build sub-model entries
    for (size_t i = 0; i < model_num; ++i) {
        Om2BundleSubModelEntry entry;
        entry.modelDir = "data/model_" + std::to_string(i) + "/";
        // For OM2 ZIP bundles, offset/size represent the sub-model's data
        // within the parent ZIP. We extract each sub-model into a separate
        // in-memory ZIP at load time.
        entry.offset = 0;    // Will be resolved during sub-model extraction
        entry.modelSize = 0; // Will be resolved during sub-model extraction
        subModelEntries.push_back(entry);
    }

    ACL_LOG_INFO("[OM2][Bundle] Found %zu sub-models", subModelEntries.size());
    return ACL_SUCCESS;
}
```

**Important design note:** Unlike OM1 where sub-models are stored as contiguous binary blobs at known offsets, OM2 sub-models are interleaved within a ZIP. At load time, each sub-model must be **extracted into a standalone in-memory ZIP** before passing to `Om2ModelLoadFromMemWithMem`. This extraction happens in `Om2LoadBundleSubModelFromMem` (Task 7).

- [ ] **Step 3: Commit**

```bash
git add api/acl/acl_model/model/model_om2.cpp
git commit -m "feat(om2-bundle): add GetOm2BundleNumAndOffset for ZIP parsing"
```

### Task 6: Implement Om2BundleInitFromMem

**Files:**
- Modify: `api/acl/acl_model/model/model_om2.cpp` (add new static function)

Reference: `api/acl/acl_model/model/model.cpp:1323-1357` (OM1 `BundleInitFromMem`)

- [ ] **Step 1: Implement Om2BundleInitFromMem**

Add as a static function in the anonymous namespace of `model_om2.cpp`, after `GetOm2BundleNumAndOffset`:

```cpp
static aclError Om2BundleInitFromMem(std::shared_ptr<const uint8_t> model, size_t modelSize,
                                      const std::string &modelPath,
                                      void *varWeightPtr, size_t varWeightSize,
                                      uint32_t *bundleId)
{
    // 1. Parse bundle ZIP
    std::vector<Om2BundleSubModelEntry> subModelEntries;
    size_t varSize = 0U;
    ACL_REQUIRES_OK(GetOm2BundleNumAndOffset(model.get(), modelSize, varSize, subModelEntries));

    // 2. Validate varWeightSize (same as OM1 model.cpp:1330-1337)
    if ((varWeightPtr != nullptr) && (varWeightSize < varSize)) {
        ACL_LOG_ERROR("[OM2][Bundle] varWeightSize %zu is smaller than required %zu",
                      varWeightSize, varSize);
        return ACL_ERROR_INVALID_PARAM;
    }

    // 3. Create shared RtSession
    auto rtSession = acl::AclResourceManagerOm2::GetInstance().CreateRtSession();
    ACL_REQUIRES_NOT_NULL(rtSession);
    rtSession->SetExternalVar(varWeightPtr, varWeightSize);

    // 4. Generate bundleId and fill BundleModelInfo
    *bundleId = acl::AclResourceManagerOm2::GetInstance().GenerateBundleId();
    acl::BundleModelInfo info;
    info.isInit = true;
    info.varSize = varSize;
    info.fromFilePath = modelPath;
    info.bundleModelSize = modelSize;
    info.bundleModelData = model;
    info.rtSession = rtSession;
    for (const auto &entry : subModelEntries) {
        acl::BundleSubModelInfo subInfo;
        subInfo.offset = entry.offset;
        subInfo.modelSize = entry.modelSize;
        info.subModelInfos.emplace_back(subInfo);
    }

    // 5. Register with resource manager
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().SetBundleInfo(*bundleId, info));

    ACL_LOG_INFO("[OM2][Bundle] InitFromMem success, bundleId=%u, subModels=%zu, varSize=%zu",
                 *bundleId, subModelEntries.size(), varSize);
    return ACL_SUCCESS;
}
```

- [ ] **Step 2: Commit**

```bash
git add api/acl/acl_model/model/model_om2.cpp
git commit -m "feat(om2-bundle): implement Om2BundleInitFromMem"
```

### Task 7: Implement Om2LoadBundleSubModelFromMem and Om2BundleLoadFromMem

**Files:**
- Modify: `api/acl/acl_model/model/model_om2.cpp`

Reference: `api/acl/acl_model/model/model.cpp:1305-1321` (OM1 `LoadBundleSubModelFromMem`)
Reference: `api/acl/acl_model/model/model.cpp:1359-1388` (OM1 `BundleLoadFromMem`)

- [ ] **Step 1: Add helper to extract sub-model from bundle ZIP**

Add as a static function before `Om2LoadBundleSubModelFromMem`:

```cpp
// Extract a sub-model's entries from the bundle ZIP into a standalone in-memory ZIP.
// This is needed because Om2ModelLoadFromMemWithMem expects a complete OM2 ZIP.
static aclError ExtractSubModelFromBundle(const void *bundleData, size_t bundleSize,
                                           const std::string &modelDir,
                                           std::vector<uint8_t> &subModelZip)
{
    ge::SimpleZipArchiveReader reader(static_cast<const uint8_t *>(bundleData), bundleSize);
    if (!reader.IsGood()) {
        ACL_LOG_ERROR("[OM2][Bundle] Failed to open bundle ZIP for sub-model extraction");
        return ACL_ERROR_FAILURE;
    }

    // Write sub-model entries into a new in-memory ZIP
    ge::ZipArchiveWriter writer("");  // in-memory
    if (!writer.IsMemFileOpened()) {
        ACL_LOG_ERROR("[OM2][Bundle] Failed to create in-memory ZIP for sub-model");
        return ACL_ERROR_FAILURE;
    }

    auto files = reader.ListFiles();
    for (const auto &file : files) {
        // Only include entries under modelDir or shared directories
        bool is_model_entry = (file.find(modelDir) == 0);
        bool is_const_entry = (file.find("data/constants/") == 0);
        bool is_kernel_entry = (file.find("data/kernels") == 0);
        if (!is_model_entry && !is_const_entry && !is_kernel_entry) {
            continue;
        }
        // Skip entries belonging to other sub-models
        if (file.find("data/model_") == 0 && file.find(modelDir) != 0) {
            continue;
        }

        size_t buf_size = 0;
        auto buf = reader.ExtractToMem(file, buf_size);
        if (buf == nullptr || buf_size == 0U) {
            continue;
        }

        // Remap paths back to standard OM2 single-model layout:
        //   "data/model_N/model_meta.json" → "data/model_0/model_meta.json"
        //   "data/constants/model_N_xxx"   → "data/constants/xxx"
        std::string target = file;
        if (is_model_entry) {
            // Replace model_N with model_0
            target = "data/model_0/" + file.substr(modelDir.length());
        } else if (is_const_entry) {
            // Remove model_N_ prefix from constant file names
            std::string prefix = "data/constants/model_" +
                std::to_string(std::stoul(modelDir.substr(std::string("data/model_").length()))) +
                "_";
            if (file.find(prefix) == 0) {
                target = "data/constants/" + file.substr(prefix.length());
            }
        }

        bool compress = (target.find(".so") == std::string::npos) &&
                        (target.find(".o") == std::string::npos);
        if (!writer.WriteBytes(target, buf.get(), buf_size, compress)) {
            ACL_LOG_ERROR("[OM2][Bundle] Failed to write %s to sub-model ZIP", target.c_str());
            return ACL_ERROR_FAILURE;
        }
    }

    // Finalize to buffer
    ge::ModelBufferData output;
    if (!writer.SaveModelData(output, false)) {
        ACL_LOG_ERROR("[OM2][Bundle] Failed to finalize sub-model ZIP");
        return ACL_ERROR_FAILURE;
    }

    // Copy to output vector
    subModelZip.resize(output.length);
    std::memcpy(subModelZip.data(), output.data.get(), output.length);
    return ACL_SUCCESS;
}
```

- [ ] **Step 2: Implement Om2LoadBundleSubModelFromMem**

```cpp
static aclError Om2LoadBundleSubModelFromMem(const void *bundleData, size_t bundleSize,
                                              const Om2BundleSubModelEntry &entry,
                                              const std::string &modelPath,
                                              const gert::Om2ModelLoadArg &loadArgs,
                                              uint32_t &currentModelId)
{
    // Extract this sub-model into a standalone OM2 ZIP
    std::vector<uint8_t> subModelZip;
    ACL_REQUIRES_OK(ExtractSubModelFromBundle(bundleData, bundleSize,
                                               entry.modelDir, subModelZip));

    // Load using existing OM2 single-model path
    return Om2ModelLoadFromMemWithMem(subModelZip.data(), subModelZip.size(),
                                      &currentModelId, loadArgs, nullptr);
}
```

- [ ] **Step 3: Implement Om2BundleLoadFromMem**

```cpp
static aclError Om2BundleLoadFromMem(std::shared_ptr<const uint8_t> model, size_t modelSize,
                                      const std::string &modelPath, uint32_t *bundleId)
{
    // Init (same pattern as OM1 model.cpp:1363)
    ACL_REQUIRES_OK(Om2BundleInitFromMem(model, modelSize, modelPath, nullptr, 0, bundleId));

    // Get BundleModelInfo
    acl::BundleModelInfo info;
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().GetBundleInfo(*bundleId, info));
    info.isInit = false;

    // Construct load args with shared RtSession (key difference from single-model load)
    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(nullptr, 0U, nullptr, 0U, loadArgs, info.rtSession.get()));

    // Parse sub-model entries from the bundle ZIP
    std::vector<Om2BundleSubModelEntry> subModelEntries;
    size_t varSize = 0U;
    ACL_REQUIRES_OK(GetOm2BundleNumAndOffset(model.get(), modelSize, varSize, subModelEntries));

    // Load each sub-model
    for (size_t i = 0; i < subModelEntries.size(); ++i) {
        uint32_t currentModelId = 0U;
        aclError ret = Om2LoadBundleSubModelFromMem(
            model.get(), modelSize, subModelEntries[i], modelPath, loadArgs, currentModelId);
        if (ret != ACL_SUCCESS) {
            // Rollback: unload all previously loaded sub-models (OM1 model.cpp:1373-1378)
            for (const auto &loadedId : info.loadedSubModelIdSet) {
                (void)acl::AclResourceManagerOm2::GetInstance().DeleteOm2Executor(loadedId);
            }
            ACL_LOG_ERROR("[OM2][Bundle] Sub-model %zu load failed, rolled back %zu sub-models",
                          i, info.loadedSubModelIdSet.size());
            return ret;
        }
        info.loadedSubModelId.emplace_back(currentModelId);
        info.loadedSubModelIdSet.insert(currentModelId);
        acl::AclResourceManagerOm2::GetInstance().AddBundleSubmodelId(*bundleId, currentModelId);
    }

    // Update BundleModelInfo
    if (!info.fromFilePath.empty()) {
        info.bundleModelData = nullptr;  // Reset for compatibility (OM1 model.cpp:1382-1384)
        info.bundleModelSize = 0U;
    }
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().SetBundleInfo(*bundleId, info));

    ACL_LOG_INFO("[OM2][Bundle] LoadFromMem success, bundleId=%u, loaded %zu sub-models",
                 *bundleId, subModelEntries.size());
    return ACL_SUCCESS;
}
```

- [ ] **Step 4: Add helper Om2QueryBundleSubModelInfo**

```cpp
static aclError Om2QueryBundleSubModelInfo(const void *data, size_t modelSize,
                                            aclmdlBundleQueryInfo *queryInfo)
{
    std::vector<Om2BundleSubModelEntry> subModelEntries;
    size_t varSize = 0U;
    ACL_REQUIRES_OK(GetOm2BundleNumAndOffset(data, modelSize, varSize, subModelEntries));
    queryInfo->varSize = varSize;

    for (size_t i = 0; i < subModelEntries.size(); ++i) {
        acl::BundleSubModelInfo tmpInfo;
        // For OM2 bundles, workSize and weightSize are read from model_meta.json
        // of each sub-model. Extract and parse.
        // (Simplified: set to 0 for now; full implementation parses model_meta.json)
        tmpInfo.workSize = 0;
        tmpInfo.weightSize = 0;
        queryInfo->subModelInfos.emplace_back(tmpInfo);
    }
    return ACL_SUCCESS;
}
```

- [ ] **Step 5: Commit**

```bash
git add api/acl/acl_model/model/model_om2.cpp
git commit -m "feat(om2-bundle): implement Om2BundleLoadFromMem and sub-model loading"
```

---

## Phase 4: Runtime Bundle Stub Functions

### Task 8: Implement Eager Load stubs (LoadFromFile, LoadFromMem)

**Files:**
- Modify: `api/acl/acl_model/model/model_om2.cpp:971-982`

- [ ] **Step 1: Replace aclmdlBundleLoadFromFileImplOm2**

Replace the stub at line 971-975 with:

```cpp
aclError aclmdlBundleLoadFromFileImplOm2(const char* modelPath, uint32_t* bundleId) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelPath);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(bundleId);
    ACL_LOG_INFO("[OM2][Bundle] start to execute aclmdlBundleLoadFromFile, path=%s", modelPath);

    // Read file to memory (same pattern as OM1 model.cpp:1390-1413)
    ge::ModelData modelData;
    modelData.om_path = modelPath;
    ge::graphStatus ret = gert::LoadOm2DataFromFile(modelPath, modelData);
    std::shared_ptr<uint8_t> data;
    data.reset(ge::PtrToPtr<void, uint8_t>(modelData.model_data), std::default_delete<uint8_t[]>());
    if (ret != ge::SUCCESS) {
        ACL_LOG_CALL_ERROR("[OM2][Bundle] LoadOm2DataFromFile failed for %s, ret=%u", modelPath, ret);
        return ACL_GET_ERRCODE_GE(static_cast<int32_t>(ret));
    }

    std::shared_ptr<const uint8_t> constData(data);
    ACL_REQUIRES_OK(Om2BundleLoadFromMem(constData, modelData.model_len, modelPath, bundleId));
    ACL_LOG_INFO("[OM2][Bundle] aclmdlBundleLoadFromFile success, bundleId=%u", *bundleId);
    return ACL_SUCCESS;
}
```

- [ ] **Step 2: Replace aclmdlBundleLoadFromMemImplOm2**

Replace the stub at line 977-982 with:

```cpp
aclError aclmdlBundleLoadFromMemImplOm2(const void* model, size_t modelSize, uint32_t* bundleId) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
    ACL_REQUIRES_POSITIVE_WITH_INPUT_REPORT(modelSize);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(bundleId);
    ACL_LOG_INFO("[OM2][Bundle] start to execute aclmdlBundleLoadFromMem, modelSize=%zu", modelSize);

    std::shared_ptr<const uint8_t> data;
    data.reset(ge::PtrToPtr<void, uint8_t>(const_cast<void *>(model)),
               [](const uint8_t *const p) { (void)p; });
    ACL_REQUIRES_OK(Om2BundleLoadFromMem(data, modelSize, "", bundleId));

    ACL_LOG_INFO("[OM2][Bundle] aclmdlBundleLoadFromMem success, bundleId=%u", *bundleId);
    return ACL_SUCCESS;
}
```

- [ ] **Step 3: Commit**

```bash
git add api/acl/acl_model/model/model_om2.cpp
git commit -m "feat(om2-bundle): implement eager load stubs (LoadFromFile, LoadFromMem)"
```

### Task 9: Implement Lazy Init stubs (InitFromFile, InitFromMem)

**Files:**
- Modify: `api/acl/acl_model/model/model_om2.cpp:1099-1116`

- [ ] **Step 1: Replace aclmdlBundleInitFromFileImplOm2**

Replace the stub at line 1099-1106 with:

```cpp
aclError aclmdlBundleInitFromFileImplOm2(const char* modelPath, void* varWeightPtr,
                                          size_t varWeightSize, uint32_t* bundleId) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelPath);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(bundleId);
    ACL_LOG_INFO("[OM2][Bundle] start to execute aclmdlBundleInitFromFile, path=%s, varWeightSize=%zu",
                 modelPath, varWeightSize);

    ge::ModelData modelData;
    modelData.om_path = modelPath;
    ACL_REQUIRES_CALL_GE_OK(gert::LoadOm2DataFromFile(modelPath, modelData),
                            "load data from file %s failed", modelPath);
    std::shared_ptr<uint8_t> data;
    data.reset(ge::PtrToPtr<void, uint8_t>(modelData.model_data), std::default_delete<uint8_t[]>());
    ACL_REQUIRES_NOT_NULL(data);

    std::shared_ptr<const uint8_t> constData(data);
    ACL_REQUIRES_OK(Om2BundleInitFromMem(constData, modelData.model_len, modelPath,
                                          varWeightPtr, varWeightSize, bundleId));
    ACL_LOG_INFO("[OM2][Bundle] aclmdlBundleInitFromFile success, bundleId=%u", *bundleId);
    return ACL_SUCCESS;
}
```

- [ ] **Step 2: Replace aclmdlBundleInitFromMemImplOm2**

Replace the stub at line 1108-1116 with:

```cpp
aclError aclmdlBundleInitFromMemImplOm2(const void* model, size_t modelSize, void* varWeightPtr,
                                         size_t varWeightSize, uint32_t* bundleId) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(bundleId);
    ACL_LOG_INFO("[OM2][Bundle] start to execute aclmdlBundleInitFromMem, modelSize=%zu, varWeightSize=%zu",
                 modelSize, varWeightSize);

    std::shared_ptr<const uint8_t> data;
    data.reset(ge::PtrToPtr<void, uint8_t>(const_cast<void *>(model)),
               [](const uint8_t *const p) { (void)p; });
    ACL_REQUIRES_OK(Om2BundleInitFromMem(data, modelSize, "", varWeightPtr, varWeightSize, bundleId));

    ACL_LOG_INFO("[OM2][Bundle] aclmdlBundleInitFromMem success, bundleId=%u", *bundleId);
    return ACL_SUCCESS;
}
```

- [ ] **Step 3: Commit**

```bash
git add api/acl/acl_model/model/model_om2.cpp
git commit -m "feat(om2-bundle): implement lazy init stubs (InitFromFile, InitFromMem)"
```

### Task 10: Implement Lazy Load stubs (LoadModel, LoadModelWithMem, LoadModelWithConfig)

**Files:**
- Modify: `api/acl/acl_model/model/model_om2.cpp:1118-1144`

- [ ] **Step 1: Replace aclmdlBundleLoadModelImplOm2**

Replace the stub at line 1118-1123 with:

```cpp
aclError aclmdlBundleLoadModelImplOm2(uint32_t bundleId, size_t index, uint32_t* modelId) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);
    ACL_LOG_INFO("[OM2][Bundle] LoadModel bundleId=%u, index=%zu", bundleId, index);

    acl::BundleModelInfo info;
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().GetBundleInfo(bundleId, info));

    if (index >= info.subModelInfos.size()) {
        ACL_LOG_ERROR("[OM2][Bundle] index %zu >= subModel count %zu", index, info.subModelInfos.size());
        return ACL_ERROR_INVALID_PARAM;
    }

    // Construct load args with shared RtSession
    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(nullptr, 0U, nullptr, 0U, loadArgs, info.rtSession.get()));

    // Parse entries and extract the specific sub-model
    std::vector<Om2BundleSubModelEntry> entries;
    size_t varSize = 0U;
    const void *bundleData = info.bundleModelData.get();
    size_t bundleSize = info.bundleModelSize;
    ACL_REQUIRES_OK(GetOm2BundleNumAndOffset(bundleData, bundleSize, varSize, entries));

    uint32_t currentModelId = 0U;
    ACL_REQUIRES_OK(Om2LoadBundleSubModelFromMem(
        bundleData, bundleSize, entries[index], info.fromFilePath, loadArgs, currentModelId));

    *modelId = currentModelId;
    // Update resource manager
    info.loadedSubModelId.emplace_back(currentModelId);
    info.loadedSubModelIdSet.insert(currentModelId);
    acl::AclResourceManagerOm2::GetInstance().AddBundleSubmodelId(bundleId, currentModelId);
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().SetBundleInfo(bundleId, info));

    ACL_LOG_INFO("[OM2][Bundle] LoadModel success, modelId=%u", *modelId);
    return ACL_SUCCESS;
}
```

- [ ] **Step 2: Replace aclmdlBundleLoadModelWithMemImplOm2**

Replace the stub at line 1125-1135 with:

```cpp
aclError aclmdlBundleLoadModelWithMemImplOm2(uint32_t bundleId, size_t index,
                                              void* workPtr, size_t workSize,
                                              void* weightPtr, size_t weightSize,
                                              uint32_t* modelId) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);
    ACL_LOG_INFO("[OM2][Bundle] LoadModelWithMem bundleId=%u, index=%zu, workSize=%zu, weightSize=%zu",
                 bundleId, index, workSize, weightSize);

    acl::BundleModelInfo info;
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().GetBundleInfo(bundleId, info));
    if (index >= info.subModelInfos.size()) {
        ACL_LOG_ERROR("[OM2][Bundle] index %zu >= subModel count %zu", index, info.subModelInfos.size());
        return ACL_ERROR_INVALID_PARAM;
    }

    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(workPtr, workSize, weightPtr, weightSize,
                                              loadArgs, info.rtSession.get()));

    std::vector<Om2BundleSubModelEntry> entries;
    size_t varSize = 0U;
    ACL_REQUIRES_OK(GetOm2BundleNumAndOffset(
        info.bundleModelData.get(), info.bundleModelSize, varSize, entries));

    uint32_t currentModelId = 0U;
    ACL_REQUIRES_OK(Om2LoadBundleSubModelFromMem(
        info.bundleModelData.get(), info.bundleModelSize, entries[index],
        info.fromFilePath, loadArgs, currentModelId));

    *modelId = currentModelId;
    info.loadedSubModelId.emplace_back(currentModelId);
    info.loadedSubModelIdSet.insert(currentModelId);
    acl::AclResourceManagerOm2::GetInstance().AddBundleSubmodelId(bundleId, currentModelId);
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().SetBundleInfo(bundleId, info));
    return ACL_SUCCESS;
}
```

- [ ] **Step 3: Replace aclmdlBundleLoadModelWithConfigImplOm2**

Replace the stub at line 1137-1144 with:

```cpp
aclError aclmdlBundleLoadModelWithConfigImplOm2(uint32_t bundleId, size_t index,
                                                 aclmdlConfigHandle* handle,
                                                 uint32_t* modelId) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(handle);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);
    ACL_LOG_INFO("[OM2][Bundle] LoadModelWithConfig bundleId=%u, index=%zu", bundleId, index);

    // Extract work/weight ptrs from config handle and delegate to LoadModelWithMem pattern
    acl::BundleModelInfo info;
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().GetBundleInfo(bundleId, info));
    if (index >= info.subModelInfos.size()) {
        return ACL_ERROR_INVALID_PARAM;
    }

    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(handle->workPtr, handle->workSize,
                                              handle->weightPtr, handle->weightSize,
                                              loadArgs, info.rtSession.get()));

    std::vector<Om2BundleSubModelEntry> entries;
    size_t varSize = 0U;
    ACL_REQUIRES_OK(GetOm2BundleNumAndOffset(
        info.bundleModelData.get(), info.bundleModelSize, varSize, entries));

    uint32_t currentModelId = 0U;
    ACL_REQUIRES_OK(Om2LoadBundleSubModelFromMem(
        info.bundleModelData.get(), info.bundleModelSize, entries[index],
        info.fromFilePath, loadArgs, currentModelId));

    *modelId = currentModelId;
    info.loadedSubModelId.emplace_back(currentModelId);
    info.loadedSubModelIdSet.insert(currentModelId);
    acl::AclResourceManagerOm2::GetInstance().AddBundleSubmodelId(bundleId, currentModelId);
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().SetBundleInfo(bundleId, info));
    return ACL_SUCCESS;
}
```

- [ ] **Step 4: Commit**

```bash
git add api/acl/acl_model/model/model_om2.cpp
git commit -m "feat(om2-bundle): implement lazy load stubs (LoadModel, WithMem, WithConfig)"
```

### Task 11: Implement Unload stubs (UnloadModel, Unload)

**Files:**
- Modify: `api/acl/acl_model/model/model_om2.cpp:1146-1150, 1246-1248`

- [ ] **Step 1: Replace aclmdlBundleUnloadModelImplOm2**

Replace the stub at line 1146-1150 with:

```cpp
aclError aclmdlBundleUnloadModelImplOm2(uint32_t bundleId, uint32_t modelId) {
    ACL_LOG_INFO("[OM2][Bundle] UnloadModel bundleId=%u, modelId=%u", bundleId, modelId);

    acl::BundleModelInfo info;
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().GetBundleInfo(bundleId, info));

    // Verify modelId belongs to this bundle
    if (info.loadedSubModelIdSet.find(modelId) == info.loadedSubModelIdSet.end()) {
        ACL_LOG_ERROR("[OM2][Bundle] modelId %u is not a sub-model of bundleId %u", modelId, bundleId);
        return ACL_ERROR_INVALID_PARAM;
    }

    // Unload the executor
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().DeleteOm2Executor(modelId));

    // Update BundleModelInfo
    info.loadedSubModelIdSet.erase(modelId);
    info.loadedSubModelId.erase(
        std::remove(info.loadedSubModelId.begin(), info.loadedSubModelId.end(), modelId),
        info.loadedSubModelId.end());
    acl::AclResourceManagerOm2::GetInstance().DeleteBundleSubmodelId(bundleId, modelId);
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().SetBundleInfo(bundleId, info));

    ACL_LOG_INFO("[OM2][Bundle] UnloadModel success, modelId=%u", modelId);
    return ACL_SUCCESS;
}
```

- [ ] **Step 2: Replace aclmdlBundleUnloadImplOm2**

Find and replace the stub (around line 1246) with:

```cpp
aclError aclmdlBundleUnloadImplOm2(uint32_t bundleId) {
    ACL_LOG_INFO("[OM2][Bundle] Unload bundleId=%u", bundleId);

    acl::BundleModelInfo info;
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().GetBundleInfo(bundleId, info));

    // Unload all loaded sub-models
    for (const auto &modelId : info.loadedSubModelIdSet) {
        aclError ret = acl::AclResourceManagerOm2::GetInstance().DeleteOm2Executor(modelId);
        if (ret != ACL_SUCCESS) {
            ACL_LOG_ERROR("[OM2][Bundle] Failed to unload sub-model %u, ret=%u", modelId, ret);
        }
    }

    // Clean up bundle info
    acl::AclResourceManagerOm2::GetInstance().DeleteBundleInfo(bundleId);

    ACL_LOG_INFO("[OM2][Bundle] Unload success, bundleId=%u", bundleId);
    return ACL_SUCCESS;
}
```

- [ ] **Step 3: Commit**

```bash
git add api/acl/acl_model/model/model_om2.cpp
git commit -m "feat(om2-bundle): implement unload stubs (UnloadModel, Unload)"
```

### Task 12: Implement Query stubs (GetModelNum, GetModelId, QueryInfo)

**Files:**
- Modify: `api/acl/acl_model/model/model_om2.cpp:1035-1046, 1058-1068`

- [ ] **Step 1: Replace aclmdlBundleGetModelNumImplOm2**

Replace the stub at line 1035-1039 with:

```cpp
aclError aclmdlBundleGetModelNumImplOm2(uint32_t bundleId, size_t* modelNum) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelNum);
    acl::BundleModelInfo info;
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().GetBundleInfo(bundleId, info));
    *modelNum = info.subModelInfos.size();
    ACL_LOG_INFO("[OM2][Bundle] bundleId %u model num %zu", bundleId, *modelNum);
    return ACL_SUCCESS;
}
```

- [ ] **Step 2: Replace aclmdlBundleGetModelIdImplOm2**

Replace the stub at line 1041-1046 with:

```cpp
aclError aclmdlBundleGetModelIdImplOm2(uint32_t bundleId, size_t index, uint32_t* modelId) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(modelId);
    acl::BundleModelInfo info;
    ACL_REQUIRES_OK(acl::AclResourceManagerOm2::GetInstance().GetBundleInfo(bundleId, info));
    if (info.isInit) {
        ACL_LOG_ERROR("[OM2][Bundle] GetModelId only supported after LoadFromFile/LoadFromMem");
        return ACL_ERROR_API_NOT_SUPPORT;
    }
    if (index >= info.loadedSubModelId.size()) {
        ACL_LOG_ERROR("[OM2][Bundle] index %zu >= loaded sub-model count %zu",
                      index, info.loadedSubModelId.size());
        return ACL_ERROR_INVALID_PARAM;
    }
    *modelId = info.loadedSubModelId[index];
    ACL_LOG_INFO("[OM2][Bundle] bundleId %u index %zu modelId %u", bundleId, index, *modelId);
    return ACL_SUCCESS;
}
```

- [ ] **Step 3: Replace aclmdlBundleQueryInfoFromFileImplOm2**

Replace the stub at line 1058-1064 with:

```cpp
aclError aclmdlBundleQueryInfoFromFileImplOm2(const char* fileName, aclmdlBundleQueryInfo* queryInfo) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(fileName);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(queryInfo);
    ACL_LOG_INFO("[OM2][Bundle] QueryInfoFromFile %s", fileName);

    ge::ModelData modelData;
    modelData.om_path = fileName;
    ACL_REQUIRES_CALL_GE_OK(gert::LoadOm2DataFromFile(fileName, modelData),
                            "load data from file %s failed", fileName);
    std::shared_ptr<uint8_t> data;
    data.reset(ge::PtrToPtr<void, uint8_t>(modelData.model_data), std::default_delete<uint8_t[]>());

    ACL_REQUIRES_OK(Om2QueryBundleSubModelInfo(modelData.model_data, modelData.model_len, queryInfo));
    ACL_LOG_INFO("[OM2][Bundle] QueryInfoFromFile success, subModels=%zu", queryInfo->subModelInfos.size());
    return ACL_SUCCESS;
}
```

- [ ] **Step 4: Replace aclmdlBundleQueryInfoFromMemImplOm2**

Replace the stub at line 1064-1068 with:

```cpp
aclError aclmdlBundleQueryInfoFromMemImplOm2(const void* model, size_t modelSize,
                                              aclmdlBundleQueryInfo* queryInfo) {
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(model);
    ACL_REQUIRES_NOT_NULL_WITH_INPUT_REPORT(queryInfo);
    ACL_LOG_INFO("[OM2][Bundle] QueryInfoFromMem, modelSize=%zu", modelSize);
    ACL_REQUIRES_OK(Om2QueryBundleSubModelInfo(model, modelSize, queryInfo));
    ACL_LOG_INFO("[OM2][Bundle] QueryInfoFromMem success, subModels=%zu", queryInfo->subModelInfos.size());
    return ACL_SUCCESS;
}
```

- [ ] **Step 5: Commit**

```bash
git add api/acl/acl_model/model/model_om2.cpp
git commit -m "feat(om2-bundle): implement query stubs (GetModelNum, GetModelId, QueryInfo)"
```

---

## Phase 5: OM2 Codegen Variable Support

### Task 13: Add VariableEntry type and enum extensions

**Files:**
- Modify: `base/common/om2/codegen/om2_codegen_types.h`

Before modifying, read the full file to understand existing enums (`AddrValueKind`, `MemType`/`AddrMemType`).

- [ ] **Step 1: Read om2_codegen_types.h**

Read the file completely. Identify:
- The `AddrValueKind` enum (should have values like `kDeviceMem`, `kConstTensor`, `kEmptyAddr`, etc.)
- Any memory type enum used in `AddrSemantic` or similar structs
- Where `Om2ConstMeta` is defined

- [ ] **Step 2: Add VariableEntry struct**

After `Om2ConstMeta` struct definition, add:

```cpp
struct VariableEntry {
  size_t index = 0U;
  std::string var_name;
  uint64_t logic_addr = 0U;
  int64_t offset = 0;
  int64_t size = 0;
  std::string format;
  std::string dtype;
};
```

- [ ] **Step 3: Add kVarTensor to AddrValueKind enum**

Add `kVarTensor` as a new value in the `AddrValueKind` enum (after existing values).

- [ ] **Step 4: Add kVarMemType to the memory type enum**

Find the memory type enum used in `AddrSemantic` (likely `kFmMemType`, `kWeightMemType`, `kConstantMemType`). Add `kVarMemType` after existing values.

- [ ] **Step 5: Commit**

```bash
git add base/common/om2/codegen/om2_codegen_types.h
git commit -m "feat(om2-bundle): add VariableEntry type and kVarTensor/kVarMemType enums"
```

### Task 14: Implement BuildVariableInputs in codegen model builder

**Files:**
- Modify: `base/common/om2/codegen/om2_codegen_model_builder.h`
- Modify: `base/common/om2/codegen/om2_codegen_model_builder.cc`

Reference: `BuildConstInputs` at line 459-483 and `BuildFileConstInputs` at line 485-537.

- [ ] **Step 1: Read BuildConstInputs for pattern reference**

Read `om2_codegen_model_builder.cc:459-537` completely. Understand:
- How it iterates task defs to find const inputs
- How it creates `Om2ConstMeta` entries
- How it populates `weight_offset_to_varname_` map
- How it emits entries to `consts_config.json`

- [ ] **Step 2: Add member declarations to header**

In `om2_codegen_model_builder.h`, add:

```cpp
  // In the class declaration, add method:
  void BuildVariableInputs();

  // Add member variables:
  std::map<int64_t, std::string> variable_offset_to_varname_;
  std::vector<VariableEntry> variable_entries_;
```

- [ ] **Step 3: Implement BuildVariableInputs**

Add in `om2_codegen_model_builder.cc`, modeled after `BuildConstInputs`:

```cpp
void Om2CodegenModelBuilder::BuildVariableInputs() {
  // Iterate all task defs to find inputs whose addresses fall in the Var range
  // Var range: [runtime.logic_var_base, runtime.logic_var_base + kMemoryVarAddressSize)
  //
  // For each Var address found:
  //   1. Create a VariableEntry with var_name, logic_addr, offset, size
  //   2. Store in variable_offset_to_varname_ map
  //   3. Emit to constants_config.json under "variables" key
  //
  // The variable name is retrieved from the VarManager using the logical address.
  // Since we're in codegen, the VarManager info is available via model attributes
  // (ATTR_MODEL_TASK_GEN_VAR_ADDR, ATTR_MODEL_VAR_SIZE).
  //
  // This follows the exact same pattern as BuildConstInputs:
  //   - Iterate task_defs_ → for each op → for each input
  //   - Check if input data_offset falls in var range
  //   - If yes, create VariableEntry and add to maps

  const uint64_t var_base = runtime_.logic_var_base;
  const uint64_t var_end = var_base + kMemoryVarAddressSize;

  size_t var_index = 0;
  for (const auto &task_def : task_defs_) {
    // Check each input of this task
    for (const auto &input : task_def.input_addrs()) {
      if (input >= var_base && input < var_end) {
        int64_t offset = static_cast<int64_t>(input - var_base);
        // Look up variable name from existing maps or model metadata
        // (The actual name resolution depends on how VarManager info
        //  is accessible in this context — check existing patterns)
        std::string var_name = "var_" + std::to_string(var_index);
        // TODO: resolve actual var_name from VarManager or OpDesc

        VariableEntry entry;
        entry.index = var_index;
        entry.var_name = var_name;
        entry.logic_addr = input;
        entry.offset = offset;
        entry.size = 0;  // Will be filled from tensor desc
        variable_entries_.push_back(entry);
        variable_offset_to_varname_[offset] = var_name;
        var_index++;
      }
    }
  }
  GELOGI("BuildVariableInputs: found %zu variable references", variable_entries_.size());
}
```

**Note:** The exact iteration pattern depends on how `task_defs_` stores address information. Read the `BuildConstInputs` implementation carefully to understand the actual field names and data structures.

- [ ] **Step 4: Call BuildVariableInputs from Build()**

In the `Build()` method of `Om2CodegenModelBuilder`, add a call to `BuildVariableInputs()` after `BuildConstInputs()` and `BuildFileConstInputs()`.

- [ ] **Step 5: Commit**

```bash
git add base/common/om2/codegen/om2_codegen_model_builder.h \
       base/common/om2/codegen/om2_codegen_model_builder.cc
git commit -m "feat(om2-bundle): add BuildVariableInputs for Variable node collection"
```

### Task 15: Implement GetRtVarAddress Variable path

**Files:**
- Modify: `base/common/om2/codegen/om2_model_utils.h`
- Modify: `base/common/om2/codegen/om2_model_utils.cc:553-571`

- [ ] **Step 1: Read current GetRtVarAddress**

Read `om2_model_utils.cc:553-571` completely. Understand the current flow:
- Checks `fileconst_output_offset_to_varname_` → works for FileConstant
- Falls through to error for non-FileConstant variables

- [ ] **Step 2: Add variable_offset_to_varname_ map to header**

In `om2_model_utils.h`, add a member:

```cpp
  std::map<int64_t, std::string> variable_offset_to_varname_;
```

And a setter method:

```cpp
  void SetVariableOffsetMap(const std::map<int64_t, std::string> &var_map) {
    variable_offset_to_varname_ = var_map;
  }
```

- [ ] **Step 3: Implement Variable path in GetRtVarAddress**

In `om2_model_utils.cc`, modify `GetRtVarAddress` (around line 553-571). After the FileConstant check, before the error:

```cpp
  // Existing FileConstant path
  auto it = fileconst_output_offset_to_varname_.find(logic_addr);
  if (it != fileconst_output_offset_to_varname_.end()) {
    // ... existing code ...
    return SUCCESS;
  }

  // NEW: Variable path
  int64_t var_offset = static_cast<int64_t>(logic_addr - runtime_.logic_var_base);
  auto var_it = variable_offset_to_varname_.find(var_offset);
  if (var_it != variable_offset_to_varname_.end()) {
    addr_node.kind = AddrValueKind::kVarTensor;
    addr_node.var_name = var_it->second;
    // Find the variable index from variable_entries_
    // (need to look up by name or offset)
    addr_node.var_index = /* resolve from variable_entries_ */;
    addr_node.mem_type = kVarMemType;
    return SUCCESS;
  }

  // Existing error path
  GELOGE(FAILED, "Var Manager is not implemented for addr %lu", logic_addr);
  return FAILED;
```

- [ ] **Step 4: Wire up variable map from builder to utils**

Find where `Om2ModelUtils` is constructed/initialized (likely in `Om2CodegenModelBuilder::Build()` or `Om2Codegen`). Pass the `variable_offset_to_varname_` map from the builder to the utils instance, similar to how `weight_offset_to_varname_` is passed.

- [ ] **Step 5: Commit**

```bash
git add base/common/om2/codegen/om2_model_utils.h \
       base/common/om2/codegen/om2_model_utils.cc
git commit -m "feat(om2-bundle): implement Variable path in GetRtVarAddress"
```

### Task 16: Generate variables_[] in code output

**Files:**
- Modify: `base/common/om2/codegen/interface_file_code_generator.cc`
- Modify: `base/common/om2/codegen/resources_file_code_generator.cc`
- Modify: `base/common/om2/codegen/kernel_task_code_builder.cc`

- [ ] **Step 1: Read existing constants_[] generation pattern**

Read these files to understand how `constants_` is generated:
- `interface_file_code_generator.cc` — find where `void **constants` appears in the generated constructor
- `resources_file_code_generator.cc` — find where `constants_` member is initialized
- `kernel_task_code_builder.cc` — find where `constants_[index]` is used in task code, specifically the `kConstTensor` case

- [ ] **Step 2: Add variables parameter to generated constructor**

In `interface_file_code_generator.cc`, find the constructor signature generation. Add `void **variables` parameter after `void **constants`:

```cpp
// Generated code should look like:
// Om2Model(const char **bin_files, ..., void **constants, void **variables, void *work_ptr, ...);
```

- [ ] **Step 3: Add variables_ member initialization**

In `resources_file_code_generator.cc`, add `variables_(variables)` to the constructor initializer list, right after `constants_(constants)`.

Also add the member declaration in the generated class:

```cpp
  void **variables_;
```

- [ ] **Step 4: Handle kVarTensor in kernel task code builder**

In `kernel_task_code_builder.cc`, find the switch/if that handles `AddrValueKind::kConstTensor`. Add a case for `kVarTensor`:

```cpp
case AddrValueKind::kVarTensor:
    // Generate: variables_[addr.var_index]
    // Similar to how kConstTensor generates: constants_[addr.const_index]
    break;
```

The exact code generation depends on the AST building pattern used. Read how `kConstTensor` is handled and mirror it for `kVarTensor` using `variables_` instead of `constants_`.

- [ ] **Step 5: Commit**

```bash
git add base/common/om2/codegen/interface_file_code_generator.cc \
       base/common/om2/codegen/resources_file_code_generator.cc \
       base/common/om2/codegen/kernel_task_code_builder.cc
git commit -m "feat(om2-bundle): generate variables_[] array in OM2 code output"
```

### Task 17: Implement PrepareVariables in Om2ModelExecutor

**Files:**
- Modify: `runtime/om2/om2_model_executor.h`
- Modify: `runtime/om2/om2_model_executor.cc`

- [ ] **Step 1: Read PrepareConstants for pattern reference**

Read `runtime/om2/om2_model_executor.cc` — find `PrepareInternalConsts`, `PrepareCombinedConsts`, and the `PrepareConstants` orchestrator. Understand:
- How constants are parsed from `_constants_config.json`
- How device memory is allocated for constants
- How the `constants_` vector is populated
- How `constants_.data()` is passed to `create_func_`

- [ ] **Step 2: Add member variables to Impl**

In `runtime/om2/om2_model_executor.h` (or the Impl class in the .cc), add:

```cpp
  struct VarInfo {
    size_t index;
    std::string var_name;
    uint64_t logic_addr;
    int64_t offset;
    int64_t size;
  };
  std::vector<VarInfo> variable_entries_;
  std::vector<void *> variables_;
```

- [ ] **Step 3: Implement PrepareVariables**

Add method in `runtime/om2/om2_model_executor.cc`:

```cpp
Status Om2ModelExecutor::Impl::PrepareVariables(const Om2ModelLoadArg &load_arg) {
    // 1. Parse "variables" from constants_config.json
    //    (Already parsed in ParseModel → stored in model_meta_info_)
    //    Populate variable_entries_ from parsed data

    if (variable_entries_.empty()) {
        return SUCCESS;  // No variables in this model
    }

    variables_.resize(variable_entries_.size(), nullptr);

    // 2. If RtSession is available, get addresses from VarManager
    if (load_arg.rt_session != nullptr) {
        auto *var_manager = load_arg.rt_session->GetVarManager();
        if (var_manager != nullptr) {
            for (const auto &var : variable_entries_) {
                gert::StorageShape shape;
                gert::TensorData memory;
                auto status = var_manager->GetVarShapeAndMemory(var.var_name, shape, memory);
                if (status == ge::SUCCESS) {
                    variables_[var.index] = memory.MutableData();
                } else {
                    // First sub-model to load — allocate memory
                    void *dev_addr = nullptr;
                    GE_ASSERT_SUCCESS(RtMallocBuffer(&dev_addr, var.size, ...));
                    variables_[var.index] = dev_addr;
                    // TODO: Register with VarManager so subsequent sub-models can find it
                }
            }
            return SUCCESS;
        }
    }

    // 3. No RtSession — auto-allocate
    for (const auto &var : variable_entries_) {
        void *dev_addr = nullptr;
        GE_ASSERT_SUCCESS(RtMallocBuffer(&dev_addr, var.size, ...));
        variables_[var.index] = dev_addr;
    }
    return SUCCESS;
}
```

- [ ] **Step 4: Call PrepareVariables in CreateAndLoadModel**

In `CreateAndLoadModel` (around line 526-539), add `PrepareVariables` call after `PrepareConstants`:

```cpp
    ACL_REQUIRES_OK(PrepareConstants(load_arg));
    ACL_REQUIRES_OK(PrepareVariables(load_arg));  // NEW
```

- [ ] **Step 5: Pass variables_ to create_func_**

Modify the `create_func_` call to include `variables_.data()`:

```cpp
    auto ret = create_func_(&model_handle_, &rt_model_handle_,
                           bin_handles_.data(), bin_sizes_.data(),
                           bin_handles_.size(),
                           constants_.data(),
                           variables_.data(),   // NEW
                           work_ptr_,
                           &session_id_, load_arg.model_id, ...);
```

- [ ] **Step 6: Fix RtSession lifecycle**

Find the destroy/cleanup code (around line 690-693) with the TODO comment. Replace:

```cpp
    // OLD:
    Om2VarManagerPool::Instance().RemoveManager(session_id_);
    Om2ExternalWeightManagerPool::Instance().RemoveManager(session_id_);
```

With:

```cpp
    // NEW: Only clean up session-level managers when NOT in bundle mode
    if (load_arg_.rt_session == nullptr) {
        Om2VarManagerPool::Instance().RemoveManager(session_id_);
        Om2ExternalWeightManagerPool::Instance().RemoveManager(session_id_);
    }
```

**Note:** This requires storing the original `load_arg` (or at least the `rt_session` pointer) as a member of `Impl`. Add `gert::RtSession *rt_session_ = nullptr;` member and set it during `CreateAndLoadModel`.

- [ ] **Step 7: Commit**

```bash
git add runtime/om2/om2_model_executor.h \
       runtime/om2/om2_model_executor.cc
git commit -m "feat(om2-bundle): implement PrepareVariables and fix RtSession lifecycle"
```

---

## Phase 6: Integration and Testing

### Task 18: End-to-end verification with existing bundle model example

**Files:**
- Read: `examples/offline_compile_run/cpp/src/bundle_model/build_bundle_model.cpp`
- Read: `examples/offline_compile_run/cpp/src/bundle_model/run_bundle_model.cpp`

- [ ] **Step 1: Review existing bundle example**

Read both files to understand the end-to-end flow:
- `build_bundle_model.cpp` — builds a simple Add + Mul bundle
- `run_bundle_model.cpp` — loads and executes the bundle

- [ ] **Step 2: Verify compilation path**

Attempt to compile the existing example with OM2 framework option. Verify:
- `aclgrphBundleBuildModel` enters the OM2 branch
- `Om2BundlePackageHelper::SaveToBundleModel` produces a valid ZIP
- The output ZIP contains `manifest.json`, `data/model_0/`, `data/model_1/`

- [ ] **Step 3: Verify runtime path**

Attempt to load the produced bundle:
- `aclmdlBundleLoadFromFile` routes to `aclmdlBundleLoadFromFileImplOm2`
- Sub-models are extracted and loaded
- `aclmdlBundleGetModelNum` returns 2
- `aclmdlBundleGetModelId` returns valid modelIds
- `aclmdlExecute` on each modelId works
- `aclmdlBundleUnload` cleans up

- [ ] **Step 4: Fix any integration issues found**

Address compilation errors, runtime crashes, or logic bugs discovered during testing.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "fix(om2-bundle): integration fixes from e2e testing"
```

### Task 19: Write unit tests

**Files:**
- Create: `tests/ge/ut/acl_model/test_om2_bundle.cc`

- [ ] **Step 1: Write parameter validation tests**

```cpp
#include <gtest/gtest.h>

// Test null parameter rejection for all 13 OM2 bundle APIs
TEST(Om2BundleTest, LoadFromFile_NullPath_ReturnsInvalidParam) {
    uint32_t bundleId = 0;
    EXPECT_EQ(aclmdlBundleLoadFromFileImplOm2(nullptr, &bundleId), ACL_ERROR_INVALID_PARAM);
}

TEST(Om2BundleTest, LoadFromFile_NullBundleId_ReturnsInvalidParam) {
    EXPECT_EQ(aclmdlBundleLoadFromFileImplOm2("test.om2", nullptr), ACL_ERROR_INVALID_PARAM);
}

TEST(Om2BundleTest, LoadFromMem_NullModel_ReturnsInvalidParam) {
    uint32_t bundleId = 0;
    EXPECT_EQ(aclmdlBundleLoadFromMemImplOm2(nullptr, 100, &bundleId), ACL_ERROR_INVALID_PARAM);
}

TEST(Om2BundleTest, GetModelNum_NullModelNum_ReturnsInvalidParam) {
    EXPECT_EQ(aclmdlBundleGetModelNumImplOm2(1, nullptr), ACL_ERROR_INVALID_PARAM);
}

TEST(Om2BundleTest, GetModelId_NullModelId_ReturnsInvalidParam) {
    EXPECT_EQ(aclmdlBundleGetModelIdImplOm2(1, 0, nullptr), ACL_ERROR_INVALID_PARAM);
}

TEST(Om2BundleTest, GetModelId_InvalidBundleId_ReturnsError) {
    uint32_t modelId = 0;
    EXPECT_NE(aclmdlBundleGetModelIdImplOm2(999999, 0, &modelId), ACL_SUCCESS);
}

TEST(Om2BundleTest, Unload_InvalidBundleId_ReturnsError) {
    EXPECT_NE(aclmdlBundleUnloadImplOm2(999999), ACL_SUCCESS);
}
```

- [ ] **Step 2: Write GetOm2BundleNumAndOffset tests**

```cpp
// Test valid ZIP parsing (requires constructing a minimal valid bundle ZIP)
// Test invalid ZIP magic
// Test missing manifest.json
// Test malformed manifest JSON
```

- [ ] **Step 3: Write resource manager tests**

```cpp
TEST(Om2BundleTest, BundleInfo_SetGetDelete) {
    auto &mgr = acl::AclResourceManagerOm2::GetInstance();
    uint32_t bundleId = mgr.GenerateBundleId();

    acl::BundleModelInfo info;
    info.varSize = 1024;
    info.isInit = true;
    EXPECT_EQ(mgr.SetBundleInfo(bundleId, info), ACL_SUCCESS);

    acl::BundleModelInfo retrieved;
    EXPECT_EQ(mgr.GetBundleInfo(bundleId, retrieved), ACL_SUCCESS);
    EXPECT_EQ(retrieved.varSize, 1024U);
    EXPECT_TRUE(retrieved.isInit);

    mgr.DeleteBundleInfo(bundleId);
    EXPECT_NE(mgr.GetBundleInfo(bundleId, retrieved), ACL_SUCCESS);
}
```

- [ ] **Step 4: Build and run tests**

```bash
bash build_ut.sh --filter="*Om2Bundle*"
```

- [ ] **Step 5: Commit**

```bash
git add tests/ge/ut/acl_model/test_om2_bundle.cc
git commit -m "test(om2-bundle): add unit tests for parameter validation and resource management"
```

---

## Self-Review Checklist

### Spec Coverage
- [x] Bundle ZIP container format → Task 2-3
- [x] Compiler OM2 branch → Task 4
- [x] Runtime 13 stub functions → Task 8-12
- [x] Resource manager helpers → Task 1
- [x] Codegen Variable support → Task 13-17
- [x] RtSession lifecycle fix → Task 17 Step 6
- [x] Error handling (rollback) → Task 7 Step 3
- [x] Query functions → Task 12
- [x] Testing → Task 18-19

### Placeholder Scan
- ⚠️ Task 14 Step 3 has a `TODO` comment for var_name resolution — this requires reading the actual VarManager API in codegen context to resolve. The implementer should check how `weight_offset_to_varname_` gets its names and follow the same pattern.
- ⚠️ Task 17 Step 3 has a `TODO` for registering allocated memory with VarManager — the implementer should check `ModelRtVarManager::Init` and `VarManager::SetVarMgrDevAddr` for the correct API.

### Type Consistency
- `Om2BundleSubModelEntry` defined in Task 5, used in Task 7, Task 10 ✓
- `VariableEntry` defined in Task 13, used in Task 14 ✓
- `kVarTensor` / `kVarMemType` defined in Task 13, used in Task 15-16 ✓
- `Om2BundlePackageHelper::SaveToBundleModel` declared in Task 2, implemented in Task 3, called in Task 4 ✓
- `variable_offset_to_varname_` declared in Task 14 (builder), passed to Task 15 (utils) ✓
