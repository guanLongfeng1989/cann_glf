# OM2 在线编译执行 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有 GE Session API 管线上实现 OM2 在线编译执行能力，通过 `ge.om2BuildMode=1` graph option 启用，对外 API 零变更。

**Architecture:** ModelExecutor 内部按 `IsOm2Mode()` 路由到 OM2 路径。编译阶段通过 `BuildOm2ModelData()` 构建 `Om2ModelData` 直接数据结构存入 `GeRootModel`；加载阶段通过 `Om2ModelManager` 单例创建 `Om2ModelExecutor` 直接从 `Om2ModelData` 加载；执行/卸载阶段同样通过 `Om2ModelManager` 路由。

**Tech Stack:** C++17, gtest/gmock, minizip, dlopen/dlsym, memfd_create

**Spec:** `docs/superpowers/specs/2026-06-30-om2-online-session-final-design.md`

---

## File Structure

### New Files (Create)

| File | Responsibility |
|------|----------------|
| `base/common/om2/om2_model_data.h` | Om2ModelData 统一中间数据结构定义 |
| `runtime/om2/om2_model_manager.h` | Om2ModelManager 单例类声明 |
| `runtime/om2/om2_model_manager.cc` | Om2ModelManager 实现 |
| `base/common/helper/om2/om2_zip_serializer.h` | Om2ZipSerializer / Om2ZipDeserializer 声明 |
| `base/common/helper/om2/om2_zip_serializer.cc` | ZIP 序列化/反序列化实现 |
| `tests/ge/ut/ge/om2/om2_model_manager_unittest.cc` | Om2ModelManager 单元测试 |
| `tests/ge/ut/ge/om2/om2_model_data_unittest.cc` | Om2ModelData + BuildOm2ModelData 单元测试 |

### Modified Files

| File | Changes |
|------|---------|
| `base/graph/manager/graph_manager_utils.h` | GraphNode 新增 `is_om2_mode_` 标志及 getter/setter |
| `base/common/model/ge_root_model.h` | GeRootModel 新增 `om2_model_data_` 字段及访问方法 |
| `inc/framework/common/helper/om2_package_helper.h` | Om2PackageHelper 新增 `BuildOm2ModelData` 方法声明 |
| `base/common/helper/om2_package_helper.cc` | 新增 `BuildOm2ModelData` 实现；重构 `SaveToOmModel` 为薄包装 |
| `inc/framework/runtime/om2_model_executor.h` | Om2ModelExecutor 新增 `Load(const Om2ModelData &, ...)` 重载 |
| `runtime/om2/om2_model_executor.cc` | 新增 `Load(Om2ModelData)` 实现；旧 `Load(ModelData)` 改为反序列化+委托 |
| `runtime/v1/graph/execute/model_executor.h` | ModelExecutor 新增 OM2 路由私有方法声明 |
| `runtime/v1/graph/execute/model_executor.cc` | LoadGraph/RunGraph/ExecuteGraphWithStream/UnloadGraph 内部增加 OM2 路由 |
| `compiler/graph/manager/graph_manager.cc` | CompileGraph 和 StartForRunGraph 中追加 OM2 打包分支 |

### Not Modified

| File | Reason |
|------|--------|
| `compiler/graph/manager/graph_manager.h` | GraphManager 无需改动 |
| `api/session/session/inner_session.h/cc` | InnerSession 无需改动 |
| `base/common/helper/om2/om2_utils.h/cc` | 编译工具已支持 native 编译（`AppendCrossCompilerIfNeeded` 自动处理） |

---

## Task 1: 创建 Om2ModelData 数据结构

**Files:**
- Create: `base/common/om2/om2_model_data.h`
- Test: `tests/ge/ut/ge/om2/om2_model_data_unittest.cc`

- [ ] **Step 1: 创建 Om2ModelData 头文件**

```cpp
// base/common/om2/om2_model_data.h
#ifndef INC_COMMON_OM2_OM2_MODEL_DATA_H_
#define INC_COMMON_OM2_OM2_MODEL_DATA_H_

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/ge_common/ge_types.h"
#include "common/om2/codegen/om2_codegen_artifacts.h"

namespace gert {

/// Kernel 二进制信息
struct Om2KernelBinary {
  std::string name;
  std::vector<uint8_t> data;
};

/// Codegen 产物（源码 + .so）
struct Om2CodegenOutput {
  Om2CodegenArtifacts source_artifacts;  // 生成的 .cpp/.h/Makefile 源码
  Om2CodegenArtifact so_artifact;        // 编译后的 .so 二进制
  std::vector<Om2ConstMeta> const_metas; // codegen 产生的常量元数据
};

/// 模型元数据
struct Om2ModelMeta {
  std::string model_name;
  std::string root_graph_name;
  size_t work_size = 0U;
  std::vector<Om2TensorDesc> input_desc;
  std::vector<Om2TensorDesc> output_desc;
  std::vector<Om2TensorDesc> input_desc_v2;
  std::vector<Om2TensorDesc> output_desc_v2;
  std::vector<std::vector<int64_t>> dynamic_batch_info;
  int32_t dynamic_type = 0;
  std::vector<std::string> dynamic_output_shape;
  std::vector<std::string> user_designate_shape_order;
  std::vector<std::vector<int64_t>> origin_input_dims;
};

/// Constants 配置
struct Om2ConstantsConfig {
  size_t internal_weight_size = 0;
  std::unordered_map<std::string, Om2ConstMeta> consts;
};

/// Debug 信息
struct Om2DebugInfo {
  ge::JsonFile op_attr_json;
  std::string onnx_graph_pbtxt;
  std::string ge_proto_txt;
};

/// OM2 模型统一数据结构
struct Om2ModelData {
  Om2CodegenOutput codegen_output;
  Om2ModelMeta model_meta;
  Om2ConstantsConfig constants_config;
  std::vector<uint8_t> weight_data;
  std::vector<Om2KernelBinary> kernel_binaries;
  Om2DebugInfo debug_info;
  ge::JsonFile manifest;
};

}  // namespace gert

#endif  // INC_COMMON_OM2_OM2_MODEL_DATA_H_
```

注意：`Om2CodegenArtifacts`、`Om2CodegenArtifact`、`Om2ConstMeta`、`Om2TensorDesc` 等类型来自 `common/om2/codegen/om2_codegen_artifacts.h`（已有头文件）。`ge::JsonFile` 来自 `common/ge_common/ge_types.h`。实现时需要确认这些类型的实际头文件路径和命名空间。

- [ ] **Step 2: 编译验证头文件**

```bash
bash build.sh --ge_compiler -j16
```

Expected: 编译通过，无新增错误。

- [ ] **Step 3: 创建基本单元测试**

```cpp
// tests/ge/ut/ge/om2/om2_model_data_unittest.cc
#include "common/om2/om2_model_data.h"
#include <gtest/gtest.h>

namespace {
TEST(Om2ModelDataTest, DefaultConstruction) {
  gert::Om2ModelData data;
  EXPECT_TRUE(data.weight_data.empty());
  EXPECT_TRUE(data.kernel_binaries.empty());
  EXPECT_EQ(data.model_meta.work_size, 0U);
  EXPECT_EQ(data.constants_config.internal_weight_size, 0U);
}

TEST(Om2ModelDataTest, WeightDataCopy) {
  gert::Om2ModelData data;
  std::vector<uint8_t> weights = {0x01, 0x02, 0x03, 0x04};
  data.weight_data = weights;
  EXPECT_EQ(data.weight_data.size(), 4U);
  EXPECT_EQ(data.weight_data[0], 0x01);
  EXPECT_EQ(data.weight_data[3], 0x04);
}

TEST(Om2KernelBinaryTest, NameAndData) {
  gert::Om2KernelBinary kernel;
  kernel.name = "test_kernel";
  kernel.data = {0xDE, 0xAD};
  EXPECT_EQ(kernel.name, "test_kernel");
  EXPECT_EQ(kernel.data.size(), 2U);
}
}  // namespace
```

- [ ] **Step 4: 运行单元测试**

```bash
bash build.sh --ge_compiler -j16
# 运行 om2_model_data_unittest
```

- [ ] **Step 5: 提交**

```bash
git add base/common/om2/om2_model_data.h tests/ge/ut/ge/om2/om2_model_data_unittest.cc
git commit -m "feat: 新增 Om2ModelData 统一中间数据结构"
```

---

## Task 2: GraphNode 新增 is_om2_mode_ 标志

**Files:**
- Modify: `base/graph/manager/graph_manager_utils.h:382-434`

- [ ] **Step 1: 在 GraphNode 中添加标志**

在 `base/graph/manager/graph_manager_utils.h` 的 GraphNode 类中，在 private 成员区域（约 line 434 `run_mutex_` 之后）添加：

```cpp
// [新增] OM2 模式标志
bool is_om2_mode_ = false;
```

在 public 方法区域（约 line 378 `GetRunMutex()` 之后，line 380 `Fork()` 之前）添加：

```cpp
bool IsOm2Mode() const { return is_om2_mode_; }
void SetOm2Mode(bool mode) { is_om2_mode_ = mode; }
```

- [ ] **Step 2: 确认 Fork 行为**

查看 `GraphNode::Fork()` 实现（在 `graph_manager_utils.cc` 中），确认新标志在 Fork 时会被正确拷贝。由于 `is_om2_mode_` 是简单的 bool 成员，默认的拷贝构造/赋值会自动处理。如果 Fork 使用逐字段拷贝，需要确保新字段被包含。

- [ ] **Step 3: 编译验证**

```bash
bash build.sh --ge_compiler -j16
```

- [ ] **Step 4: 提交**

```bash
git add base/graph/manager/graph_manager_utils.h
git commit -m "feat: GraphNode 新增 is_om2_mode_ 标志"
```

---

## Task 3: GeRootModel 新增 om2_model_data_ 字段

**Files:**
- Modify: `base/common/model/ge_root_model.h:220-251`
- Modify: `base/common/model/ge_root_model.cc` (Fork 方法)

- [ ] **Step 1: 添加头文件引用**

在 `base/common/model/ge_root_model.h` 顶部添加前向声明：

```cpp
namespace gert {
struct Om2ModelData;
}
```

- [ ] **Step 2: 添加成员和方法**

在 GeRootModel 的 private 成员区域（约 line 251 `custom_op_registry_` 之后）添加：

```cpp
std::shared_ptr<gert::Om2ModelData> om2_model_data_;
```

在 public 方法区域（约 line 192 `Fork()` 之前）添加：

```cpp
bool HasOm2ModelData() const { return om2_model_data_ != nullptr; }
void SetOm2ModelData(std::shared_ptr<gert::Om2ModelData> data) {
  om2_model_data_ = std::move(data);
}
gert::Om2ModelData &GetOm2ModelData();
const gert::Om2ModelData &GetOm2ModelData() const;
```

注意：`GetOm2ModelData()` 的实现需要在 .cc 文件中（因为 `Om2ModelData` 是不完整类型），或者将 `#include "common/om2/om2_model_data.h"` 放在头文件中。推荐放在 .cc 文件中以保持头文件轻量。

- [ ] **Step 3: 实现 GetOm2ModelData**

在 `base/common/model/ge_root_model.cc` 中添加：

```cpp
#include "common/om2/om2_model_data.h"

gert::Om2ModelData &GeRootModel::GetOm2ModelData() {
  return *om2_model_data_;
}

const gert::Om2ModelData &GeRootModel::GetOm2ModelData() const {
  return *om2_model_data_;
}
```

- [ ] **Step 4: 确认 Fork 行为**

查看 `GeRootModel::Fork()` 实现。Fork 使用拷贝构造，`shared_ptr<Om2ModelData>` 会自动浅拷贝（多个 GeRootModel 共享同一 Om2ModelData，只读场景安全），符合设计文档要求。

- [ ] **Step 5: 编译验证**

```bash
bash build.sh --ge_compiler -j16
```

- [ ] **Step 6: 提交**

```bash
git add base/common/model/ge_root_model.h base/common/model/ge_root_model.cc
git commit -m "feat: GeRootModel 新增 om2_model_data_ 编译产物字段"
```

---

## Task 4: Om2PackageHelper::BuildOm2ModelData

**Files:**
- Modify: `inc/framework/common/helper/om2_package_helper.h:21-66`
- Modify: `base/common/helper/om2_package_helper.cc:394-446`

- [ ] **Step 1: 在头文件中声明 BuildOm2ModelData**

在 `inc/framework/common/helper/om2_package_helper.h` 的 public 区域（line 33 `SetSaveMode` 之后）添加：

```cpp
/// 直接构建 Om2ModelData 结构体（在线路径使用，不经过 ZIP）
Status BuildOm2ModelData(const GeModelPtr &ge_model,
                          gert::Om2ModelData &model_data,
                          const GeRootModelPtr &ge_root_model);
```

在 private 区域添加辅助方法声明：

```cpp
static Status BuildKernelBinaries(const GeModelPtr &ge_model,
                                   std::vector<gert::Om2KernelBinary> &kernel_binaries);
static Status BuildModelMeta(const GeModelPtr &ge_model,
                              gert::Om2ModelMeta &model_meta);
static Status BuildConstantsConfig(const GeModelPtr &ge_model,
                                    const std::vector<Om2ConstMeta> &const_metas,
                                    gert::Om2ConstantsConfig &config);
static Status BuildDebugInfo(const GeModelPtr &ge_model,
                              const GeRootModelPtr &ge_root_model,
                              gert::Om2DebugInfo &debug_info);
static Status BuildManifest(const GeRootModelPtr &ge_root_model,
                             ge::JsonFile &manifest);
```

添加头文件引用：

```cpp
#include "common/om2/om2_model_data.h"
```

- [ ] **Step 2: 实现 BuildOm2ModelData**

在 `base/common/helper/om2_package_helper.cc` 中实现。核心逻辑是从现有 `SaveToOmModel` 的 8 步 ZIP 构建流程中提取每一步的数据构建部分，改为直接填充 Om2ModelData 字段：

```cpp
Status Om2PackageHelper::BuildOm2ModelData(const GeModelPtr &ge_model,
                                            gert::Om2ModelData &model_data,
                                            const GeRootModelPtr &ge_root_model) {
  GE_ASSERT_NOTNULL(ge_model);

  // 1. Codegen + 编译（复用 SaveCodegenArtifacts 的核心逻辑）
  Om2Codegen codegen;
  Om2CodegenArtifacts artifacts;
  GE_ASSERT_SUCCESS(codegen.Om2CodegenAndCompile(ge_model, artifacts,
                                                   model_data.codegen_output.const_metas));
  if (!artifacts.empty()) {
    model_data.codegen_output.so_artifact = artifacts.back();
    artifacts.pop_back();
    model_data.codegen_output.source_artifacts = std::move(artifacts);
  }

  // 2. 权重拷贝（独立持有，避免 GeModel 释放后悬垂指针）
  const auto *weight_data = ge_model->GetWeightData();
  size_t weight_size = ge_model->GetWeightSize();
  if (weight_data != nullptr && weight_size > 0) {
    model_data.weight_data.assign(weight_data, weight_data + weight_size);
  }

  // 3. 内核二进制（从 tbe_kernel_store / cust_aicpu_kernel_store 提取）
  GE_ASSERT_SUCCESS(BuildKernelBinaries(ge_model, model_data.kernel_binaries));

  // 4. 模型元数据（从 GeModel 图结构直接填充，不走 JSON）
  GE_ASSERT_SUCCESS(BuildModelMeta(ge_model, model_data.model_meta));

  // 5. Constants 配置
  GE_ASSERT_SUCCESS(BuildConstantsConfig(ge_model, model_data.codegen_output.const_metas,
                                          model_data.constants_config));

  // 6. Debug 信息
  GE_ASSERT_SUCCESS(BuildDebugInfo(ge_model, ge_root_model, model_data.debug_info));

  // 7. Manifest
  GE_ASSERT_SUCCESS(BuildManifest(ge_root_model, model_data.manifest));

  return SUCCESS;
}
```

每个 `Build*` 辅助方法的实现需要参考对应的 `Save*` 方法（如 `SaveConstants` → `BuildConstantsConfig`），将"写入 ZIP"改为"填充结构体字段"。具体来说：

- `BuildKernelBinaries`：参考 `SaveTbeKernels` (lines 551-592) 和 `SaveCustAICpuKernels` (lines 594-623)，遍历图节点查找 kernel store，但不写 ZIP，而是 push 到 `kernel_binaries` vector
- `BuildModelMeta`：参考 `SaveModelInfo` (lines 625-652)，收集 input/output 信息和 dynamic batch info，但不序列化为 JSON，而是直接填充 `Om2ModelMeta` 结构体
- `BuildConstantsConfig`：参考 `SaveConstants` (lines 503-549) 中构建 constants JSON 配置的部分，直接填充 `Om2ConstantsConfig`
- `BuildDebugInfo`：参考 `SaveGraphDebugFiles` (lines 784-792)，生成 debug 文件内容但不写 ZIP
- `BuildManifest`：参考 `SaveManifest` (lines 794-803)，构建 manifest JSON 但不写 ZIP

- [ ] **Step 3: 重构 SaveToOmModel 为薄包装**

将现有 `SaveToOmModel` (lines 394-442) 重构为：

```cpp
Status Om2PackageHelper::SaveToOmModel(const GeModelPtr &ge_model, const std::string &output_file,
                                       ModelBufferData &model, const GeRootModelPtr &ge_root_model) {
  // 1. 构建 Om2ModelData（复用同一方法）
  gert::Om2ModelData model_data;
  GE_ASSERT_SUCCESS(BuildOm2ModelData(ge_model, model_data, ge_root_model));

  // 2. 序列化为 ZIP（离线兼容路径）
  //    复用现有 ZipArchiveWriter 逻辑，从 Om2ModelData 字段写入 ZIP
  GE_ASSERT_SUCCESS(SerializeOm2ModelDataToZip(model_data, model));

  // 3. 写入文件（离线场景）
  if (is_offline_ && !output_file.empty()) {
    // 现有写文件逻辑
  }
  return SUCCESS;
}
```

注意：`SerializeOm2ModelDataToZip` 可以是 Om2ZipSerializer 的方法（Task 5），也可以暂时内联在 SaveToOmModel 中。推荐先内联实现保证离线兼容，后续 Task 5 提取为 Om2ZipSerializer。

- [ ] **Step 4: 编译验证**

```bash
bash build.sh --ge_compiler -j16
```

- [ ] **Step 5: 提交**

```bash
git add inc/framework/common/helper/om2_package_helper.h base/common/helper/om2_package_helper.cc
git commit -m "feat: Om2PackageHelper 新增 BuildOm2ModelData，SaveToOmModel 改为薄包装"
```

---

## Task 5: Om2ZipSerializer / Om2ZipDeserializer

**Files:**
- Create: `base/common/helper/om2/om2_zip_serializer.h`
- Create: `base/common/helper/om2/om2_zip_serializer.cc`

- [ ] **Step 1: 创建头文件**

```cpp
// base/common/helper/om2/om2_zip_serializer.h
#ifndef INC_COMMON_HELPER_OM2_OM2_ZIP_SERIALIZER_H_
#define INC_COMMON_HELPER_OM2_OM2_ZIP_SERIALIZER_H_

#include "common/om2/om2_model_data.h"
#include "common/ge_common/ge_types.h"

namespace gert {

class Om2ZipSerializer {
 public:
  /// Om2ModelData → ZIP 内存 buffer（离线打包用）
  static ge::Status Serialize(const Om2ModelData &model_data,
                               ge::ModelBufferData &output);
 private:
  static void WriteCodegenArtifacts(std::shared_ptr<ZipArchiveWriter> &writer,
                                     const Om2CodegenOutput &output);
  static void WriteConstants(std::shared_ptr<ZipArchiveWriter> &writer,
                              const Om2ModelData &model_data);
  static void WriteKernelBinaries(std::shared_ptr<ZipArchiveWriter> &writer,
                                   const std::vector<Om2KernelBinary> &kernels);
  static void WriteModelMeta(std::shared_ptr<ZipArchiveWriter> &writer,
                              const Om2ModelMeta &meta);
  static void WriteDebugInfo(std::shared_ptr<ZipArchiveWriter> &writer,
                              const Om2DebugInfo &debug);
  static void WriteManifest(std::shared_ptr<ZipArchiveWriter> &writer,
                             const ge::JsonFile &manifest);
};

class Om2ZipDeserializer {
 public:
  /// ZIP 内存 buffer → Om2ModelData（离线加载用）
  static ge::Status Deserialize(const uint8_t *data, size_t len,
                                 Om2ModelData &model_data);
 private:
  static ge::Status ParseModelMeta(const std::string &json_str,
                                    Om2ModelMeta &meta);
  static ge::Status ParseConstantsConfig(const std::string &json_str,
                                          Om2ConstantsConfig &config);
};

}  // namespace gert

#endif  // INC_COMMON_HELPER_OM2_OM2_ZIP_SERIALIZER_H_
```

- [ ] **Step 2: 实现序列化**

`Serialize` 方法从 Om2ModelData 各字段转回 JSON 字符串并写入 ZipArchiveWriter。产出的 ZIP 格式必须与现有 `SaveToOmModel` 产出的格式完全一致。实现参考现有 `SaveToOmModel` 中的 8 步 ZIP 写入逻辑：

- `WriteCodegenArtifacts`：从 `codegen_output.source_artifacts` 和 `so_artifact` 写入 ZIP（参考 `SaveCodegenArtifacts` lines 805-821）
- `WriteConstants`：从 `weight_data` 和 `constants_config` 写入（参考 `SaveConstants` lines 503-549）
- `WriteKernelBinaries`：从 `kernel_binaries` 写入（参考 `SaveTbeKernels` + `SaveCustAICpuKernels`）
- `WriteModelMeta`：从 `model_meta` 序列化为 JSON 写入（参考 `SaveModelInfo` lines 625-652）
- `WriteDebugInfo`：从 `debug_info` 写入（参考 `SaveGraphDebugFiles`）
- `WriteManifest`：从 `manifest` 写入（参考 `SaveManifest` lines 794-803）

- [ ] **Step 3: 实现反序列化**

`Deserialize` 方法从 ZIP buffer 中提取文件并解析 JSON 到 Om2ModelData 字段。实现参考现有 `Om2ModelExecutor::Impl::ParseModel` (lines 386-419) 和 `ParseArchiveFiles` (lines 421-507)：

1. 创建 `RAIIZipArchive` 打开 buffer
2. 提取 `model_meta.json` → 解析为 `Om2ModelMeta`
3. 提取 `constant_*` → `weight_data`
4. 提取 `*_constants_config.json` → 解析为 `Om2ConstantsConfig`
5. 提取 `*.o` → `kernel_binaries`
6. 提取 `.so` → `codegen_output.so_artifact`
7. 提取 debug 文件 → `debug_info`
8. 提取 manifest → `manifest`

- [ ] **Step 4: 编译验证**

```bash
bash build.sh --ge_compiler -j16
```

- [ ] **Step 5: 提交**

```bash
git add base/common/helper/om2/om2_zip_serializer.h base/common/helper/om2/om2_zip_serializer.cc
git commit -m "feat: 新增 Om2ZipSerializer/Om2ZipDeserializer 序列化层"
```

---

## Task 6: Om2ModelExecutor::Load(Om2ModelData) 重载

**Files:**
- Modify: `inc/framework/runtime/om2_model_executor.h:34-63`
- Modify: `runtime/om2/om2_model_executor.cc:953-966`

- [ ] **Step 1: 在头文件中添加新 Load 重载**

在 `inc/framework/runtime/om2_model_executor.h` 的 `Om2ModelExecutor` 类 public 区域（line 44 现有 `Load` 声明之前）添加：

```cpp
/// 新接口：直接从 Om2ModelData 加载（统一入口）
ge::Status Load(const gert::Om2ModelData &model_data,
                const Om2ModelLoadArg &load_arg,
                const uint64_t session_id) const;
```

添加前向声明或 include：

```cpp
namespace gert { struct Om2ModelData; }
```

注意：现有 `Load` 签名 (line 44) 是 `Load(ge::ModelData &model_data, ...)`，参数类型不同（`ge::ModelData` vs `gert::Om2ModelData`），可以构成重载。

- [ ] **Step 2: 实现新 Load 方法**

在 `runtime/om2/om2_model_executor.cc` 中添加新 Load 实现。核心逻辑是跳过 ParseModel 中的 ZIP 解压，直接使用 Om2ModelData 各字段：

```cpp
ge::Status Om2ModelExecutor::Load(const gert::Om2ModelData &model_data,
                                   const Om2ModelLoadArg &load_arg,
                                   const uint64_t session_id) const {
  // 1. 直接使用 model_meta（已解析的结构体，无需 JSON 反序列化）
  impl_->LoadModelMetaFromStruct(model_data.model_meta);

  // 2. 直接使用 weight_data（无需 ZIP 解压）
  ge::ReadonlyByteBuffer weight_buf(model_data.weight_data.data(),
                                     model_data.weight_data.size());

  // 3. 直接使用 kernel_binaries（无需 ZIP 解压）
  std::vector<KernelBinInfo> kernel_bin_info;
  impl_->BuildKernelBinInfoFromStruct(model_data.kernel_binaries, kernel_bin_info);

  // 4. .so → memfd → dlopen → dlsym（.so 字节已是原始格式）
  GE_ASSERT_SUCCESS(impl_->LoadSoFromBuffer(model_data.codegen_output.so_artifact));
  GE_ASSERT_SUCCESS(impl_->ResolveSymbols());

  // 5. 创建 dump manager
  GE_ASSERT_SUCCESS(impl_->CreateDumpManager(load_arg));

  // 6. 创建并加载模型
  ge::ModelData dummy_model_data;  // CreateAndLoadModel 需要此参数
  GE_ASSERT_SUCCESS(impl_->CreateAndLoadModel(dummy_model_data, weight_buf,
                                                kernel_bin_info,
                                                model_data.constants_config,
                                                load_arg, session_id));
  return ge::SUCCESS;
}
```

注意：需要在 `Impl` 中新增辅助方法：
- `LoadModelMetaFromStruct(const Om2ModelMeta &)`：从结构体直接填充 `model_meta_info_`，替代 `ParseModelMetaInfo` 的 JSON 解析
- `BuildKernelBinInfoFromStruct(const vector<Om2KernelBinary> &, vector<KernelBinInfo> &)`：从结构体构建 kernel bin info
- `LoadSoFromBuffer(const Om2CodegenArtifact &)`：从 .so 字节创建 memfd 并 dlopen

还需要修改 `CreateAndLoadModel` 的签名，使其接受 `Om2ConstantsConfig` 而非 `JsonFile`，或添加一个重载。

- [ ] **Step 3: 修改旧 Load 为兼容包装**

将现有 `Load(ge::ModelData &, ...)` (lines 953-966) 改为：

```cpp
ge::Status Om2ModelExecutor::Load(ge::ModelData &model_data,
                                   const Om2ModelLoadArg &load_arg,
                                   const uint64_t session_id) const {
  // ZIP 反序列化为 Om2ModelData
  gert::Om2ModelData om2_data;
  GE_ASSERT_SUCCESS(gert::Om2ZipDeserializer::Deserialize(
      static_cast<uint8_t *>(model_data.model_data),
      model_data.model_len, om2_data));
  // 统一入口
  return Load(om2_data, load_arg, session_id);
}
```

- [ ] **Step 4: 编译验证**

```bash
bash build.sh --ge_compiler -j16
```

- [ ] **Step 5: 提交**

```bash
git add inc/framework/runtime/om2_model_executor.h runtime/om2/om2_model_executor.cc
git commit -m "feat: Om2ModelExecutor 新增 Load(Om2ModelData) 统一加载入口"
```

---

## Task 7: Om2ModelManager 单例

**Files:**
- Create: `runtime/om2/om2_model_manager.h`
- Create: `runtime/om2/om2_model_manager.cc`
- Test: `tests/ge/ut/ge/om2/om2_model_manager_unittest.cc`

- [ ] **Step 1: 创建头文件**

```cpp
// runtime/om2/om2_model_manager.h
#ifndef RUNTIME_OM2_OM2_MODEL_MANAGER_H_
#define RUNTIME_OM2_OM2_MODEL_MANAGER_H_

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "common/ge_common/ge_types.h"
#include "common/om2/om2_model_data.h"
#include "framework/runtime/om2_model_executor.h"
#include "graph/graph.h"

namespace gert {

class Om2ModelManager {
 public:
  static Om2ModelManager &GetInstance();

  /// 创建 Om2ModelExecutor，调用 Load，存入 model_map_
  ge::Status LoadModel(uint32_t model_id, const Om2ModelData &model_data,
                       const Om2ModelLoadArg &load_arg, uint64_t session_id);

  /// 从 model_map_ 取 executor 执行推理
  ge::Status RunModel(uint32_t model_id, void *stream,
                      std::vector<gert::Tensor *> &inputs,
                      std::vector<gert::Tensor *> &outputs);

  /// 从 model_map_ 移除 executor，自动 Cleanup
  ge::Status UnloadModel(uint32_t model_id);

 private:
  Om2ModelManager() = default;
  ~Om2ModelManager() = default;
  Om2ModelManager(const Om2ModelManager &) = delete;
  Om2ModelManager &operator=(const Om2ModelManager &) = delete;

  std::mutex mutex_;
  std::map<uint32_t, std::shared_ptr<Om2ModelExecutor>> model_map_;
};

}  // namespace gert

#endif  // RUNTIME_OM2_OM2_MODEL_MANAGER_H_
```

- [ ] **Step 2: 实现 Om2ModelManager**

```cpp
// runtime/om2/om2_model_manager.cc
#include "om2_model_manager.h"

#include "common/ge_common/ge_api.h"
#include "framework/common/debug/ge_log.h"

namespace gert {

Om2ModelManager &Om2ModelManager::GetInstance() {
  static Om2ModelManager instance;
  return instance;
}

ge::Status Om2ModelManager::LoadModel(uint32_t model_id,
                                       const Om2ModelData &model_data,
                                       const Om2ModelLoadArg &load_arg,
                                       uint64_t session_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (model_map_.count(model_id) > 0) {
    GELOGW("Model %u already loaded", model_id);
    return ge::GE_GRAPH_ALREADY_LOADED;
  }

  auto executor = std::make_shared<Om2ModelExecutor>();
  ge::Status ret = executor->Load(model_data, load_arg, session_id);
  if (ret != ge::SUCCESS) {
    GELOGE(ret, "Om2ModelExecutor::Load failed for model %u", model_id);
    return ret;  // executor 未存入 map，析构自动清理
  }

  model_map_[model_id] = std::move(executor);
  GELOGI("Om2 model %u loaded successfully", model_id);
  return ge::SUCCESS;
}

ge::Status Om2ModelManager::RunModel(uint32_t model_id, void *stream,
                                      std::vector<gert::Tensor *> &inputs,
                                      std::vector<gert::Tensor *> &outputs) {
  std::shared_ptr<Om2ModelExecutor> executor;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = model_map_.find(model_id);
    if (it == model_map_.end()) {
      GELOGE(ge::GE_GRAPH_NOT_LOADED, "Model %u not loaded", model_id);
      return ge::GE_GRAPH_NOT_LOADED;
    }
    executor = it->second;  // 拷贝 shared_ptr，防止并发卸载
  }
  return executor->RunAsync(stream, inputs, outputs);
}

ge::Status Om2ModelManager::UnloadModel(uint32_t model_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = model_map_.find(model_id);
  if (it == model_map_.end()) {
    return ge::SUCCESS;  // 幂等
  }
  model_map_.erase(it);  // shared_ptr 析构 → ~Om2ModelExecutor → Cleanup
  GELOGI("Om2 model %u unloaded", model_id);
  return ge::SUCCESS;
}

}  // namespace gert
```

- [ ] **Step 3: 编写单元测试**

```cpp
// tests/ge/ut/ge/om2/om2_model_manager_unittest.cc
#include "om2/om2_model_manager.h"
#include <gtest/gtest.h>

namespace {

TEST(Om2ModelManagerTest, SingletonIdentity) {
  auto &inst1 = gert::Om2ModelManager::GetInstance();
  auto &inst2 = gert::Om2ModelManager::GetInstance();
  EXPECT_EQ(&inst1, &inst2);
}

TEST(Om2ModelManagerTest, RunModelNotLoaded) {
  std::vector<gert::Tensor *> inputs;
  std::vector<gert::Tensor *> outputs;
  auto ret = gert::Om2ModelManager::GetInstance().RunModel(99999, nullptr, inputs, outputs);
  EXPECT_EQ(ret, ge::GE_GRAPH_NOT_LOADED);
}

TEST(Om2ModelManagerTest, UnloadModelIdempotent) {
  auto ret = gert::Om2ModelManager::GetInstance().UnloadModel(99999);
  EXPECT_EQ(ret, ge::SUCCESS);
}

}  // namespace
```

- [ ] **Step 4: 编译并运行测试**

```bash
bash build.sh --ge_compiler -j16
```

- [ ] **Step 5: 提交**

```bash
git add runtime/om2/om2_model_manager.h runtime/om2/om2_model_manager.cc tests/ge/ut/ge/om2/om2_model_manager_unittest.cc
git commit -m "feat: 新增 Om2ModelManager 单例管理 OM2 执行器"
```

---

## Task 8: ModelExecutor OM2 路由

**Files:**
- Modify: `runtime/v1/graph/execute/model_executor.h:105-146`
- Modify: `runtime/v1/graph/execute/model_executor.cc:137-175,285-337`

- [ ] **Step 1: 在头文件中添加 OM2 路由声明**

在 `runtime/v1/graph/execute/model_executor.h` 的 private 区域（line 135 `DoReleaseModel` 之后）添加：

```cpp
// [新增] OM2 路由辅助方法
ge::Status LoadOm2Graph(const GeRootModelPtr &ge_root_model,
                        const GraphNodePtr &graph_node,
                        const aclrtStream stream);
ge::Status RunOm2Graph(const GraphNodePtr &graph_node, uint32_t graph_id,
                       const aclrtStream stream,
                       const std::vector<gert::Tensor> &inputs,
                       std::vector<gert::Tensor> &outputs);
ge::Status UnloadOm2Graph(uint32_t graph_id);

// [新增] graph_id → model_id 映射
std::map<uint32_t, uint32_t> om2_graph_to_model_map_;
std::mutex om2_map_mutex_;
```

添加头文件引用：

```cpp
#include "om2/om2_model_manager.h"
```

- [ ] **Step 2: 修改 LoadGraph 添加 OM2 路由**

在 `runtime/v1/graph/execute/model_executor.cc` 中修改 `LoadGraph` (lines 137-142)：

```cpp
Status ModelExecutor::LoadGraph(const GeRootModelPtr &ge_root_model,
                                const GraphNodePtr &graph_node,
                                const aclrtStream stream) {
  GE_ASSERT_NOTNULL(graph_node);
  GE_ASSERT_NOTNULL(ge_root_model);
  if (graph_node->IsOm2Mode()) {
    return LoadOm2Graph(ge_root_model, graph_node, stream);
  }
  return ModelLoad(ge_root_model, graph_node, stream);
}
```

- [ ] **Step 3: 实现 LoadOm2Graph**

```cpp
Status ModelExecutor::LoadOm2Graph(const GeRootModelPtr &ge_root_model,
                                    const GraphNodePtr &graph_node,
                                    const aclrtStream stream) {
  GE_ASSERT_TRUE(ge_root_model->HasOm2ModelData());
  auto &model_data = ge_root_model->GetOm2ModelData();

  // model_id 分配：OM2 模式使用 GeRootModel 的 model_id
  // （与 OM1 的 GraphLoader::LoadModelOnline 分配机制不同，
  //  OM2 在 Build 阶段已通过 SetModelId 分配）
  uint32_t model_id = ge_root_model->GetModelId();
  uint32_t graph_id = graph_node->GetGraphId();

  gert::Om2ModelLoadArg load_arg;
  load_arg.device_id = /* 从 session 上下文获取 device_id */;
  load_arg.model_id = model_id;

  ge::Status ret = gert::Om2ModelManager::GetInstance().LoadModel(
      model_id, model_data, load_arg, session_id_);
  if (ret == ge::SUCCESS) {
    std::lock_guard<std::mutex> lock(om2_map_mutex_);
    om2_graph_to_model_map_[graph_id] = model_id;
    graph_node->SetLoaded();
    AddGraphNode(graph_id, graph_node);
  }
  return ret;
}
```

注意：`device_id` 的获取需要参考 OM1 路径中 `ModelLoad` 如何获取 device_id（通过 `ge::GetContext()` 或 session options）。实现时需要确认。

- [ ] **Step 4: 修改 ExecuteGraphWithStream 添加 OM2 路由**

修改 `ExecuteGraphWithStream` (lines 322-337)：

```cpp
Status ModelExecutor::ExecuteGraphWithStream(const GraphNodePtr &graph_node,
                                             const GraphId graph_id,
                                             aclrtStream const stream,
                                             const std::vector<gert::Tensor> &inputs,
                                             std::vector<gert::Tensor> &outputs) {
  GE_ASSERT_NOTNULL(graph_node);
  if (graph_node->IsOm2Mode()) {
    return RunOm2Graph(graph_node, graph_id, stream, inputs, outputs);
  }
  // 原有 OM1 路径（lines 325-337 不变）
  auto ge_root_model = graph_node->GetGeRootModel();
  // ...
}
```

- [ ] **Step 5: 实现 RunOm2Graph**

```cpp
Status ModelExecutor::RunOm2Graph(const GraphNodePtr &graph_node,
                                   uint32_t graph_id,
                                   const aclrtStream stream,
                                   const std::vector<gert::Tensor> &inputs,
                                   std::vector<gert::Tensor> &outputs) {
  uint32_t model_id;
  {
    std::lock_guard<std::mutex> lock(om2_map_mutex_);
    auto it = om2_graph_to_model_map_.find(graph_id);
    if (it == om2_graph_to_model_map_.end()) {
      GELOGE(ge::GE_GRAPH_NOT_LOADED, "OM2 graph %u not loaded", graph_id);
      return ge::GE_GRAPH_NOT_LOADED;
    }
    model_id = it->second;
  }

  // 构造 Tensor 指针 vector（Om2ModelExecutor::RunAsync 需要指针）
  std::vector<gert::Tensor *> input_ptrs;
  std::vector<gert::Tensor *> output_ptrs;
  for (auto &t : inputs) { input_ptrs.push_back(const_cast<gert::Tensor *>(&t)); }
  for (auto &t : outputs) { output_ptrs.push_back(&t); }

  ge::Status ret = gert::Om2ModelManager::GetInstance().RunModel(
      model_id, stream, input_ptrs, output_ptrs);
  graph_node->SetRunFlag(false);
  return ret;
}
```

- [ ] **Step 6: 修改 UnloadGraph 添加 OM2 路由**

修改 `UnloadGraph` (lines 151-162)：

```cpp
Status ModelExecutor::UnloadGraph(const GeRootModelPtr &ge_root_model,
                                  const uint32_t graph_id) {
  GE_ASSERT_NOTNULL(ge_root_model);
  auto ret = AclSetDevice();  // 现有逻辑
  RemoveGraphNode(graph_id);

  ge::Status unload_ret;
  auto graph_node_it = graph_nodes_.find(graph_id);  // 需要查找 graph_node
  if (/* graph_node is OM2 mode */) {
    unload_ret = UnloadOm2Graph(graph_id);
  } else {
    unload_ret = UnloadModel(ge_root_model, graph_id);
  }

  // 现有清理逻辑...
  return unload_ret;
}
```

注意：UnloadGraph 的参数中没有直接的 `graph_node`，需要通过 `graph_id` 从 `graph_nodes_` map 中查找。实现时需要确认 graph_node 在 RemoveGraphNode 之前是否仍可访问。

- [ ] **Step 7: 实现 UnloadOm2Graph**

```cpp
Status ModelExecutor::UnloadOm2Graph(uint32_t graph_id) {
  uint32_t model_id;
  {
    std::lock_guard<std::mutex> lock(om2_map_mutex_);
    auto it = om2_graph_to_model_map_.find(graph_id);
    if (it == om2_graph_to_model_map_.end()) {
      return ge::SUCCESS;  // 幂等卸载
    }
    model_id = it->second;
    om2_graph_to_model_map_.erase(it);
  }
  return gert::Om2ModelManager::GetInstance().UnloadModel(model_id);
}
```

- [ ] **Step 8: 编译验证**

```bash
bash build.sh --ge_compiler -j16
```

- [ ] **Step 9: 提交**

```bash
git add runtime/v1/graph/execute/model_executor.h runtime/v1/graph/execute/model_executor.cc
git commit -m "feat: ModelExecutor 内部 OM2 路由（Load/Run/Unload）"
```

---

## Task 9: GraphManager CompileGraph/StartForRunGraph OM2 分支

**Files:**
- Modify: `compiler/graph/manager/graph_manager.cc:5075-5154,1571-1645`

- [ ] **Step 1: 添加共享 OM2 打包方法**

在 `compiler/graph/manager/graph_manager.cc` 中添加一个共享的 OM2 打包辅助方法（避免在 CompileGraph 和 StartForRunGraph 中重复代码）：

```cpp
namespace {
ge::Status BuildOm2PackageIfNeeded(const GraphNodePtr &graph_node,
                                    const GeRootModelPtr &ge_root_model) {
  if (!graph_node->IsOm2Mode()) {
    return ge::SUCCESS;
  }
  GE_ASSERT_NOTNULL(ge_root_model);

  // 从 GeRootModel 获取主图 GeModel
  // （参考 SaveRootModel 和 GetGeModel 的查找方式）
  const auto &root_graph = ge_root_model->GetRootGraph();
  GE_ASSERT_NOTNULL(root_graph);
  const auto &name_to_model = ge_root_model->GetSubgraphInstanceNameToModel();
  auto it = name_to_model.find(root_graph->GetName());
  GE_ASSERT_TRUE(it != name_to_model.end());
  GeModelPtr ge_model = it->second;

  // 构建 Om2ModelData
  auto model_data = std::make_shared<gert::Om2ModelData>();
  Om2PackageHelper package_helper;
  GE_ASSERT_SUCCESS(package_helper.BuildOm2ModelData(ge_model, *model_data, ge_root_model));
  ge_root_model->SetOm2ModelData(std::move(model_data));

  GELOGI("OM2 model data built successfully for graph %u", graph_node->GetGraphId());
  return ge::SUCCESS;
}
}  // namespace
```

- [ ] **Step 2: 修改 CompileGraph 添加 OM2 分支**

在 `CompileGraph` (line 5075-5154) 中，在 PreRun 成功后（line 5142 之后）、SetBuildFlag 之前（line 5144 之前），插入 OM2 打包：

```cpp
// line 5142 之后:
// PreRun 已完成，ge_root_model 已构建

// [新增] OM2 模式：构建 Om2ModelData 直接数据结构
GE_ASSERT_SUCCESS(BuildOm2PackageIfNeeded(graph_node, ge_root_model));

// line 5144: graph_node->SetBuildFlag(true);
```

- [ ] **Step 3: 修改 StartForRunGraph 添加 OM2 分支**

在 `StartForRunGraph` (lines 1571-1645) 中，在 PreRun 成功后（line 1611 之后）、InnerLoadGraph 之前（line 1628 之前），插入 OM2 打包：

```cpp
// line 1611 之后:
// PreRun 已完成

// [新增] OM2 模式：构建 Om2ModelData
GE_ASSERT_SUCCESS(BuildOm2PackageIfNeeded(graph_node, ge_root_model));

// line 1616: graph_node->SetBuildFlag(true);
// ...
// line 1628: InnerLoadGraph(ge_root_model, graph_node, stream);
```

- [ ] **Step 4: 处理 AddGraph 中的 OM2 选项解析**

在 `GraphManager::AddGraph` 方法中（需要找到该方法），解析 `ge.om2BuildMode` 选项并设置到 GraphNode：

```cpp
// 在 AddGraph 方法中，GraphNode 创建后：
bool is_om2 = false;
const auto &options = graph_node->GetOptions();
auto it = options.find("ge.om2BuildMode");
if (it != options.end() && it->second == "1") {
  is_om2 = true;
}
graph_node->SetOm2Mode(is_om2);
```

注意：需要确认 `AddGraph` 中 graph options 是如何传递到 GraphNode 的。从 exploration 结果看，GraphNode 有 `SetOptions()` (line 242-250) 和 `GetOptions()` 方法。options 可能来自 `Session::AddGraph` 的参数。

- [ ] **Step 5: 编译验证**

```bash
bash build.sh --ge_compiler -j16
```

- [ ] **Step 6: 提交**

```bash
git add compiler/graph/manager/graph_manager.cc
git commit -m "feat: CompileGraph/StartForRunGraph 新增 OM2 打包分支"
```

---

## Task 10: 端到端集成验证

**Files:**
- All files from Tasks 1-9

- [ ] **Step 1: 全量编译**

```bash
bash build.sh -j16
```

Expected: 全量编译通过，无新增编译错误。

- [ ] **Step 2: 运行现有 OM1 回归测试**

运行现有 Session API 相关 UT/ST，确认 OM1 路径不受影响：

```bash
# 运行 model_executor 相关 UT
# 运行 graph_manager 相关 UT
# 运行 om2_model_executor 相关 UT
```

- [ ] **Step 3: 运行新增 OM2 UT**

```bash
# 运行 om2_model_data_unittest
# 运行 om2_model_manager_unittest
```

- [ ] **Step 4: 检查验收标准**

逐项检查设计文档中的 15 条验收标准：

1. ✅ `ge::Session` API 无新增/修改接口
2. 需要 aarch64 设备验证端到端推理（ST）
3. ✅ OM1 回归测试通过
4. 编译失败恢复：检查 BuildOm2PackageIfNeeded 错误路径
5. LoadGraph 失败恢复：检查 Om2ModelManager 无残留
6. ✅ GraphNode 不持有 Om2ModelExecutor 或 Om2ModelData（代码审查）
7. ✅ GraphManager 和 InnerSession 无需改动（代码审查）
8. ✅ Om2ModelManager 单例管理（代码审查）
9. 需要 aarch64 设备验证本地编译
10. 需要 aarch64 设备验证推理数值一致性
11. ✅ 在线 CompileGraph 直接产出 Om2ModelData（代码审查）
12. ✅ 在线 LoadGraph 直接从 Om2ModelData 加载（代码审查）
13. 离线 .om2 文件格式不变：对比 SaveToOmModel 重构前后的 ZIP 结构
14. ✅ Om2ModelExecutor 统一 Load 入口（代码审查）
15. 需要 aarch64 设备验证混合 Session

- [ ] **Step 5: 最终提交**

```bash
git add -A
git commit -m "feat: OM2 在线编译执行端到端集成"
```

---

## 依赖关系

```
Task 1 (Om2ModelData)
  ↓
Task 2 (GraphNode) ──→ Task 8 (ModelExecutor routing)
  ↓                          ↑
Task 3 (GeRootModel) ────────┤
  ↓                          │
Task 4 (BuildOm2ModelData) ──┤
  ↓                          │
Task 5 (ZipSerializer) ──────┤
  ↓                          │
Task 6 (Om2ModelExecutor) ───┤
  ↓                          │
Task 7 (Om2ModelManager) ────┘
                             ↓
                      Task 9 (GraphManager)
                             ↓
                      Task 10 (集成验证)
```

Tasks 1-3 可并行开发（无交叉依赖）。Tasks 4-5 可并行。Tasks 6-7 依赖 1+5。Task 8 依赖 1+2+3+7。Task 9 依赖 4+8。Task 10 依赖全部。
