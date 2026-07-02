# OM2 在线数据结构优化设计——消除 ZIP 打包/解压开销

# 简介

## 目的

本文档描述 OM2 在线编译执行路径的数据结构优化方案。当前设计（见 [2026-06-25-om2-online-session-design-optimized.md](2026-06-25-om2-online-session-design-optimized.md)）在线场景复用离线 ZIP 文件格式存储中间数据（仅不落盘），导致不必要的 ZIP 压缩/解压和 JSON 序列化/反序列化开销。本方案引入 `Om2ModelData` 直接数据结构作为 OM2 模型的统一中间表示，ZIP 降级为离线场景的序列化/反序列化包装层，Om2ModelExecutor 统一从 Om2ModelData 加载。

## 范围

**包含：**
- 新增 Om2ModelData 统一中间数据结构
- 重构 Om2PackageHelper：新增 `BuildOm2ModelData()` 直接构建方法
- 新增 Om2ZipSerializer / Om2ZipDeserializer 序列化层
- 重构 Om2ModelExecutor：新增 `Load(Om2ModelData)` 重载作为统一加载入口
- GeRootModel 从持有 ZIP buffer 改为持有 Om2ModelData

**不包含：**
- ModelExecutor 路由逻辑（不变）
- Om2ModelManager 单例管理（不变）
- 对外 Session API（零变更）
- 离线 `.om2` 文件格式（不变）
- OM1 路径（不受影响）

## 与现有设计的关系

本设计是对 [2026-06-25-om2-online-session-design-optimized.md](2026-06-25-om2-online-session-design-optimized.md) 的**增量优化**，不改变其架构决策（ModelExecutor 路由、Om2ModelManager 单例、GraphNode 干净等），仅将数据传输介质从 ZIP buffer 替换为 Om2ModelData 直接结构。

# 问题分析

## 当前在线路径的冗余开销

当前在线场景中，数据经历不必要的 ZIP 打包/解包：

```
CompileGraph（打包侧）:
  Codegen → 源码 + .so（内存中的结构体）
      ↓
  Om2PackageHelper::SaveToOmModel()
      ├── 结构体 → JSON 序列化（model_meta.json, constants_config.json, manifest.json, op_attr.json）
      ├── 所有数据写入 ZipArchiveWriter（minizip 初始化、entry 创建）
      ├── deflate 压缩（对 .so 和二进制数据几乎无效，因为它们已是压缩/二进制格式）
      └── 产出 ModelBufferData（ZIP 内存 buffer）→ 存入 GeRootModel

LoadGraph（加载侧）:
  GeRootModel.om2_model_buffer_（ZIP buffer）
      ↓
  Om2ModelExecutor::Load(ModelData{zip_buffer, zip_len})
      ├── RAIIZipArchive 打开 ZIP（minizip 初始化、内存 I/O 回调构建）
      ├── 遍历 central directory（entry 列表构建缓存）
      ├── 解压 model_meta.json → JSON 反序列化 → ModelMetaInfo
      ├── 解压 constant_N → weight_buf（内存分配 + inflate）
      ├── 解压 *_constants_config.json → JSON 反序列化 → constants_json
      ├── 解压 *.o → kernel_bin_info（每个内核二进制单独解压）
      ├── 解压 .so → CreateSoMemFd（解压 + 写 memfd）
      └── dlopen → ResolveSymbols() → dlsym
```

**问题总结**：
1. 打包侧：结构体 → JSON 序列化 → ZIP 压缩 → buffer（不必要的格式转换链）
2. 加载侧：buffer → ZIP 解压 → JSON 反序列化 → 结构体（反向的不必要格式转换链）
3. ZIP 压缩对 .so 和二进制数据无效（已是压缩/二进制格式，deflate 只会增加体积或无效尝试）
4. 每次 JSON 序列化/反序列化都有构建和解析开销

# 设计方案

## 核心设计原则

1. **Om2ModelData 为唯一中间表示**：所有 OM2 路径（在线编译、离线打包、在线加载、离线加载）统一围绕 Om2ModelData 运作
2. **ZIP 降级为序列化层**：ZIP 不再是核心数据格式，仅作为离线场景的文件序列化方式
3. **Om2ModelExecutor 统一入口**：只接受 Om2ModelData，旧 Load(ModelData) 接口内部先反序列化再委托

## Om2ModelData 数据结构

```cpp
// 文件：base/common/om2/om2_model_data.h

namespace gert {

/// Kernel 二进制信息（从 GeModel 的 tbe_kernel_store / cust_aicpu_kernel_store 提取）
struct Om2KernelBinary {
  std::string name;          // kernel 名称（对应 ZIP 中的文件名）
  std::vector<uint8_t> data; // 二进制内容
};

/// Codegen 产物（源码 + .so）
struct Om2CodegenOutput {
  Om2CodegenArtifacts source_artifacts;  // 生成的 .cpp/.h/Makefile 源码
  Om2CodegenArtifact so_artifact;        // 编译后的 .so 二进制
  std::vector<Om2ConstMeta> const_metas; // codegen 产生的常量元数据
};

/// 模型元数据（原 model_meta.json 的内容，直接为已解析结构体）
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

/// Constants 配置（原 model_N_constants_config.json 的内容）
struct Om2ConstantsConfig {
  size_t internal_weight_size = 0;
  std::unordered_map<std::string, Om2ConstMeta> consts;  // key → meta
};

/// Debug 信息
struct Om2DebugInfo {
  ge::JsonFile op_attr_json;                    // op_attr.json 的已解析结构
  std::string onnx_graph_pbtxt;                 // ONNX 图（protobuf text 格式）
  std::string ge_proto_txt;                     // GE proto（protobuf text 格式）
};

/// OM2 模型统一数据结构
struct Om2ModelData {
  Om2CodegenOutput codegen_output;              // 生成的源码 + .so
  Om2ModelMeta model_meta;                      // 模型元数据
  Om2ConstantsConfig constants_config;          // 常量配置
  std::vector<uint8_t> weight_data;             // 内部权重原始字节（拷贝，独立持有）
  std::vector<Om2KernelBinary> kernel_binaries; // TBE + CustAICPU 内核二进制
  Om2DebugInfo debug_info;                      // 调试信息
  ge::JsonFile manifest;                        // manifest.json 的已解析结构
};

}  // namespace gert
```

### 与 ZIP 文件的对应关系

| ZIP 中的文件 | Om2ModelData 中的字段 | 数据类型 |
|---|---|---|
| `data/model_0/runtime/*.cpp, *.h, Makefile` | `codegen_output.source_artifacts` | `vector<Om2CodegenArtifact>` |
| `data/model_0/runtime/lib{name}_om2.so` | `codegen_output.so_artifact` | `Om2CodegenArtifact{file_name, data}` |
| `data/model_0/model_meta.json` | `model_meta` | 已解析的 `Om2ModelMeta` 结构体 |
| `data/constants/constant_0` | `weight_data` | `vector<uint8_t>` |
| `data/constants/model_0_constants_config.json` | `constants_config` | 已解析的 `Om2ConstantsConfig` 结构体 |
| `data/kernels_npu_arch/*.o` | `kernel_binaries` | `vector<Om2KernelBinary>` |
| `data/model_0/debug/op_attr.json` | `debug_info.op_attr_json` | 已解析的 `JsonFile` |
| `data/model_0/debug/*.pbtxt` | `debug_info.onnx_graph_pbtxt` | `string` |
| `data/model_0/debug/*.txt` | `debug_info.ge_proto_txt` | `string` |
| `manifest.json` | `manifest` | 已解析的 `JsonFile` |

## 架构变更

### 优化前数据流

```
在线编译：
  Om2Codegen → artifacts（结构体）
    → JSON 序列化 + ZIP 压缩
    → ModelBufferData（ZIP buffer）→ GeRootModel.om2_model_buffer_

在线加载：
  GeRootModel.om2_model_buffer_（ZIP buffer）
    → ZIP 解压 + JSON 反序列化
    → Om2ModelExecutor::Load(ModelData)
```

### 优化后数据流

```
在线编译：
  Om2Codegen → artifacts（结构体）
    → 直接赋值/拷贝到 Om2ModelData（无 JSON 序列化，无 ZIP 压缩）
    → GeRootModel.om2_model_data_

在线加载：
  GeRootModel.om2_model_data_（Om2ModelData）
    → Om2ModelExecutor::Load(Om2ModelData)（直接使用结构体字段，无 ZIP 解压，无 JSON 反序列化）

离线打包（atc --mode=7）：
  Om2Codegen → artifacts
    → BuildOm2ModelData() → Om2ModelData（复用同一方法）
    → Om2ZipSerializer::Serialize() → ZIP buffer
    → 写入 .om2 文件

离线加载（ACL Model API 从 .om2 文件）：
  .om2 文件 → 读取为 ZIP buffer
    → Om2ZipDeserializer::Deserialize() → Om2ModelData
    → Om2ModelExecutor::Load(Om2ModelData)（统一入口）
```

### 组件变更总览

| 组件 | 变更类型 | 说明 |
|------|---------|------|
| **Om2ModelData** | **新增** | 统一中间数据结构 |
| **Om2PackageHelper** | 重构 | 新增 `BuildOm2ModelData()` 方法，`SaveToOmModel` 变为 BuildOm2ModelData + Serialize 的薄包装 |
| **Om2ZipSerializer** | **新增** | Om2ModelData → ZIP buffer（离线打包用） |
| **Om2ZipDeserializer** | **新增** | ZIP buffer → Om2ModelData（离线加载用） |
| **Om2ModelExecutor::Load** | 重构 | 新增 `Load(Om2ModelData)` 重载作为统一入口，旧 `Load(ModelData)` 内部反序列化后委托 |
| **GeRootModel** | 修改 | `om2_model_buffer_` → `om2_model_data_`（类型从 `ModelBufferData` 改为 `shared_ptr<Om2ModelData>`） |
| **ModelExecutor** | 不变 | 路由逻辑不变，仅数据获取方式变更 |
| **Om2ModelManager** | 微调 | `LoadModel` 参数类型从 `ModelData` 改为 `Om2ModelData` |
| **GraphNode** | 不变 | 仅持有 `is_om2_mode_` 标志 |

## 关键组件详细设计

### Om2PackageHelper 重构

#### BuildOm2ModelData 方法（新增）

```cpp
// base/common/helper/om2_package_helper.h

class Om2PackageHelper {
 public:
  /// 新方法：直接构建 Om2ModelData
  /// 在线路径直接调用此方法，离线路径通过 SaveToOmModel 间接调用
  ge::Status BuildOm2ModelData(const GeModelPtr &ge_model,
                                Om2ModelData &model_data,
                                const GeRootModelPtr &ge_root_model);
  // ... 其他方法不变
};
```

**内部流程**：

```
BuildOm2ModelData(ge_model, model_data, ge_root_model):
│
├── 1. Codegen + 编译
│   Om2Codegen codegen;
│   Om2CodegenArtifacts artifacts;
│   codegen.Om2CodegenAndCompile(ge_model, artifacts, model_data.codegen_output.const_metas);
│   → 分离源码和 .so：
│     model_data.codegen_output.so_artifact = artifacts.back();
│     artifacts.pop_back();
│     model_data.codegen_output.source_artifacts = artifacts;
│
├── 2. 权重（拷贝，独立持有，避免 GeModel 释放后悬垂指针）
│   model_data.weight_data.assign(ge_model->GetWeightData(),
│                                  ge_model->GetWeightData() + ge_model->GetWeightSize());
│
├── 3. 内核二进制（直接拷贝）
│   BuildKernelBinaries(ge_model, model_data.kernel_binaries);
│   → 从 tbe_kernel_store / cust_aicpu_kernel_store 提取，无需经过 ZIP
│
├── 4. 模型元数据（直接构建结构体，不走 JSON）
│   BuildModelMeta(ge_model, model_data.model_meta);
│   → 从 GeModel 的图结构直接填充 Om2ModelMeta 字段
│
├── 5. Constants 配置（直接构建结构体）
│   BuildConstantsConfig(ge_model, const_metas, model_data.constants_config);
│
├── 6. Debug 信息
│   BuildDebugInfo(ge_model, ge_root_model, model_data.debug_info);
│   → 生成 ONNX pbtxt、GE proto txt、op_attr.json（已解析结构）
│
└── 7. Manifest
    BuildManifest(ge_root_model, model_data.manifest);
```

#### SaveToOmModel 变为薄包装

```cpp
Status Om2PackageHelper::SaveToOmModel(const GeModelPtr &ge_model,
                                        const std::string &output_file,
                                        ge::ModelBufferData &model_buffer,
                                        const GeRootModelPtr &ge_root_model) {
  // 1. 构建 Om2ModelData（复用同一方法）
  Om2ModelData model_data;
  GE_ASSERT_SUCCESS(BuildOm2ModelData(ge_model, model_data, ge_root_model));

  // 2. 序列化为 ZIP（仅离线路径需要）
  GE_ASSERT_SUCCESS(Om2ZipSerializer::Serialize(model_data, model_buffer));

  // 3. 写入文件（离线场景）
  if (is_offline_ && !output_file.empty()) {
    GE_ASSERT_SUCCESS(WriteToFile(output_file, model_buffer));
  }
  return ge::SUCCESS;
}
```

### Om2ZipSerializer / Om2ZipDeserializer

**新增文件**：`base/common/helper/om2/om2_zip_serializer.h/cc`

```cpp
namespace gert {

class Om2ZipSerializer {
 public:
  /// Om2ModelData → ZIP 内存 buffer
  static ge::Status Serialize(const Om2ModelData &model_data,
                               ge::ModelBufferData &output);
 private:
  static void WriteCodegenArtifacts(ZipArchiveWriter &writer,
                                     const Om2CodegenOutput &output);
  static void WriteConstants(ZipArchiveWriter &writer,
                              const Om2ModelData &model_data);
  static void WriteKernelBinaries(ZipArchiveWriter &writer,
                                   const std::vector<Om2KernelBinary> &kernels);
  static void WriteModelMeta(ZipArchiveWriter &writer,
                              const Om2ModelMeta &meta);
  static void WriteDebugInfo(ZipArchiveWriter &writer,
                              const Om2DebugInfo &debug);
  static void WriteManifest(ZipArchiveWriter &writer,
                             const ge::JsonFile &manifest);
};

class Om2ZipDeserializer {
 public:
  /// ZIP 内存 buffer → Om2ModelData
  static ge::Status Deserialize(const uint8_t *data, size_t len,
                                 Om2ModelData &model_data);
 private:
  static ge::Status ParseModelMeta(const std::string &json_str,
                                    Om2ModelMeta &meta);
  static ge::Status ParseConstantsConfig(const std::string &json_str,
                                          Om2ConstantsConfig &config);
  // ... 其他解析方法
};

}  // namespace gert
```

**序列化方向**：从 Om2ModelData 的已解析结构体字段转回 JSON 字符串，然后写入 ZIP。与当前 `SaveToOmModel` 的 ZIP 写入逻辑对应，只是数据来源从 GeModel 变为 Om2ModelData 字段。产出的 ZIP 文件格式与当前完全一致。

**反序列化方向**：从 ZIP 中提取文件，解析 JSON 到 Om2ModelData 字段。与当前 `Om2ModelExecutor::Impl::ParseModel` + `ParseArchiveFiles` 的逻辑对应，只是输出目标从 RunModelInfo/ModelMetaInfo 变为 Om2ModelData 结构体。

### Om2ModelExecutor::Load 重构

#### 新增 Load(Om2ModelData) 重载

```cpp
// inc/framework/runtime/om2_model_executor.h

class Om2ModelExecutor {
 public:
  /// 新接口：直接从 Om2ModelData 加载（统一入口）
  ge::Status Load(const Om2ModelData &model_data,
                  const Om2ModelLoadArg &load_arg,
                  const uint64_t session_id) const;

  /// 旧接口保留：从 ZIP ModelData 加载（离线兼容）
  /// 内部调用 Deserialize → Load(Om2ModelData)
  ge::Status Load(ge::ModelData &model_data,
                  const Om2ModelLoadArg &load_arg,
                  const uint64_t session_id) const;
  // ... 其他方法不变
};
```

#### 新 Load 内部实现

```cpp
Status Om2ModelExecutor::Load(const Om2ModelData &model_data,
                               const Om2ModelLoadArg &load_arg,
                               const uint64_t session_id) const {
  // 1. 直接使用 model_meta（已解析的结构体，无需 JSON 反序列化）
  impl_->LoadModelMeta(model_data.model_meta);

  // 2. 直接使用 weight_data（无需 ZIP 解压）
  ReadonlyByteBuffer weight_buf(model_data.weight_data.data(),
                                 model_data.weight_data.size());

  // 3. 直接使用 kernel_binaries（无需 ZIP 解压）
  std::vector<KernelBinInfo> kernel_bin_info;
  impl_->BuildKernelBinInfo(model_data.kernel_binaries, kernel_bin_info);

  // 4. .so → memfd → dlopen → dlsym
  //    （唯一保留的"打包"步骤，但 .so 已是原始字节，无需解压）
  GE_ASSERT_SUCCESS(impl_->LoadSoFromBuffer(model_data.codegen_output.so_artifact));
  GE_ASSERT_SUCCESS(impl_->ResolveSymbols());

  // 5. 创建 dump manager
  GE_ASSERT_SUCCESS(impl_->CreateDumpManager(load_arg));

  // 6. 创建并加载模型
  GE_ASSERT_SUCCESS(impl_->CreateAndLoadModel(weight_buf, kernel_bin_info,
                                                model_data.constants_config,
                                                load_arg, session_id));
  return ge::SUCCESS;
}
```

#### 旧 Load 接口（离线兼容）

```cpp
Status Om2ModelExecutor::Load(ge::ModelData &model_data,
                               const Om2ModelLoadArg &load_arg,
                               const uint64_t session_id) const {
  // ZIP 反序列化为 Om2ModelData
  Om2ModelData om2_data;
  GE_ASSERT_SUCCESS(Om2ZipDeserializer::Deserialize(
      static_cast<uint8_t *>(model_data.model_data),
      model_data.model_len, om2_data));

  // 统一入口
  return Load(om2_data, load_arg, session_id);
}
```

### GeRootModel 变更

```cpp
// base/graph/manager/ge_root_model.h

class GeRootModel {
  // 现有成员不变...

  // [修改] 从 ZIP buffer 改为 Om2ModelData
  // 移除：ge::ModelBufferData om2_model_buffer_;
  // 移除：bool has_om2_buffer_ = false;
  // 新增：
  std::shared_ptr<gert::Om2ModelData> om2_model_data_;

 public:
  bool HasOm2ModelData() const { return om2_model_data_ != nullptr; }
  void SetOm2ModelData(std::shared_ptr<gert::Om2ModelData> data) {
    om2_model_data_ = std::move(data);
  }
  gert::Om2ModelData &GetOm2ModelData() { return *om2_model_data_; }
  const gert::Om2ModelData &GetOm2ModelData() const { return *om2_model_data_; }
};
```

**生命周期**：`Om2ModelData` 通过 `shared_ptr` 管理。GeRootModel 持有 shared_ptr，Fork 时拷贝 shared_ptr（与当前 buffer 的 Fork 行为一致）。Om2ModelData 析构时自动释放所有成员（.so 字节、权重、内核二进制等）。

### ModelExecutor 路由变更

ModelExecutor 路由逻辑不变，仅数据获取方式变更：

```cpp
Status ModelExecutor::LoadOm2Graph(const GeRootModelPtr &ge_root_model,
                                    const GraphNodePtr &graph_node,
                                    const aclrtStream stream) {
  // 变更：从获取 buffer 改为获取 Om2ModelData
  auto &model_data = ge_root_model->GetOm2ModelData();
  uint32_t model_id = /* 从 ge_root_model 获取 */;
  uint32_t graph_id = graph_node->GetGraphId();

  Om2ModelLoadArg load_arg{/* device_id, model_id, session_id_ */};

  Status ret = Om2ModelManager::GetInstance().LoadModel(model_id, model_data,
                                                         load_arg, session_id_);
  if (ret == SUCCESS) {
    std::lock_guard<std::mutex> lock(om2_map_mutex_);
    om2_graph_to_model_map_[graph_id] = model_id;
  }
  return ret;
}
```

### Om2ModelManager 签名变更

```cpp
// runtime/om2/om2_model_manager.h

class Om2ModelManager {
 public:
  // LoadModel 参数从 ModelData 改为 Om2ModelData
  Status LoadModel(uint32_t model_id,
                   const gert::Om2ModelData &model_data,  // 变更
                   const Om2ModelLoadArg &load_arg,
                   uint64_t session_id);
  // RunModel / UnloadModel 不变
};
```

## 关键调用链

### 在线 CompileGraph

```
GraphManager::CompileGraph
  → PreRun → GeRootModel
  → if IsOm2Mode():
      Om2PackageHelper helper;
      auto model_data = std::make_shared<Om2ModelData>();
      helper.BuildOm2ModelData(ge_model, *model_data, ge_root_model);
      ge_root_model->SetOm2ModelData(std::move(model_data));
```

### 在线 LoadGraph

```
ModelExecutor::LoadOm2Graph
  → auto &model_data = ge_root_model->GetOm2ModelData();
  → Om2ModelManager::LoadModel(model_id, model_data, load_arg, session_id)
      → Om2ModelExecutor::Load(model_data, load_arg, session_id)
          → 直接使用 model_data 各字段（无 ZIP/JSON 处理）
          → .so → memfd → dlopen → dlsym
          → CreateAndLoadModel()
```

### 离线打包（atc --mode=7）

```
原有离线流程
  → Om2PackageHelper::SaveToOmModel()
      → BuildOm2ModelData() → Om2ModelData   ← 复用
      → Om2ZipSerializer::Serialize() → ZIP buffer
      → 写入 .om2 文件
```

### 离线加载（ACL Model API 从 .om2 文件）

```
.om2 文件 → 读取为 ZIP buffer
  → Om2ModelExecutor::Load(ModelData)（旧接口）
      → Om2ZipDeserializer::Deserialize() → Om2ModelData
      → Load(Om2ModelData)（统一入口）
```

## 性能收益分析

| 环节 | 消除的开销 | 说明 |
|------|-----------|------|
| 打包侧 JSON 序列化 | model_meta、constants_config、manifest、op_attr 不再需要 `json.dump()` 构建 JSON 字符串 | 减少 JSON 构建开销 |
| 打包侧 ZIP 写入 | minizip 初始化、entry 创建、数据分块写入 | 减少 minizip 操作开销 |
| 打包侧无效压缩 | .so 和二进制数据的 deflate 压缩（对已压缩/二进制数据几乎无效，可能反而增大体积） | 消除无效压缩尝试 |
| 加载侧 ZIP 初始化 | RAIIZipArchive 构建、内存 I/O 回调注册 | 减少初始化开销 |
| 加载侧 entry 遍历 | central directory 扫描、entry 缓存构建 | 减少遍历开销 |
| 加载侧 deflate 解压 | 各 entry 的 inflate 解压 + 临时 buffer 分配 | **主要收益** |
| 加载侧 JSON 解析 | model_meta.json、constants_config.json 的 `json.parse()` | 减少 JSON 解析开销 |
| 加载侧内存分配 | 不再需要为每个 ZIP entry 解压分配独立临时 buffer | 减少内存峰值 |
| 总 buffer 大小 | ZIP 目录结构、entry 头、deflate 元数据被消除 | 减少内存占用 |

## 错误处理

| 错误场景 | 处理方式 |
|---------|---------|
| `BuildOm2ModelData` 中 Codegen 失败 | CompileGraph 透传错误，Om2ModelData 未构建，GeRootModel 无残留 |
| `BuildOm2ModelData` 中内核二进制缺失 | `BuildKernelBinaries` 校验 kernel_store 查找结果，缺失返回错误码 |
| `.so` 字节为空 | `LoadSoFromBuffer` 校验 `so_artifact.data` 非空，空则返回 `FAILED` |
| `Om2ZipDeserializer::Deserialize` 失败（离线路径） | 旧 `Load(ModelData)` 返回错误，Om2ModelData 未构建，无残留 |
| memfd 创建失败 | `CreateSoMemFd` 返回错误，`LoadSoFromBuffer` 透传 |
| dlopen/dlsym 失败 | 与现有行为一致，返回 `FAILED` + 日志 |
| CreateAndLoadModel 失败 | Load 透传错误，Om2ModelExecutor 未存入 Om2ModelManager，无残留 |
| `Om2ModelData` 中 `weight_data` 为空 | 合法情况（无内部权重），`weight_data.empty()`，`PrepareConstants` 跳过权重拷贝 |

## 兼容性

| 检查项 | 结论 |
|--------|------|
| **离线 atc 兼容** | `SaveToOmModel` 签名不变，内部先构建 Om2ModelData 再序列化为 ZIP，产出的 `.om2` 文件格式完全一致 |
| **离线 ACL Model API** | 从 `.om2` 文件加载时走 `Om2ModelExecutor::Load(ModelData)` 旧接口，内部反序列化为 Om2ModelData 后统一加载，行为不变 |
| **OM1 路径** | 完全不受影响，`IsOm2Mode()` 为 false 时走原有 DavinciModel 路径 |
| **对外 Session API** | 零变更，OM2 模式仍通过 `ge.om2BuildMode=1` 控制 |
| **Fork 操作** | `Om2ModelData` 通过 `shared_ptr` 共享，Fork 时拷贝指针。Om2ModelData 内包含 `vector` 和 `string`，共享后多个 GeRootModel 引用同一份数据，只读场景安全 |

## 修改文件清单

| 文件路径 | 修改类型 | 修改内容 |
|---------|---------|---------|
| `base/common/om2/om2_model_data.h` | **新增** | Om2ModelData、Om2KernelBinary、Om2CodegenOutput、Om2ModelMeta、Om2ConstantsConfig、Om2DebugInfo 结构体定义 |
| `base/common/helper/om2/om2_zip_serializer.h` | **新增** | Om2ZipSerializer / Om2ZipDeserializer 声明 |
| `base/common/helper/om2/om2_zip_serializer.cc` | **新增** | ZIP 序列化/反序列化实现（从现有 SaveToOmModel + ParseModel 逻辑迁移） |
| `base/common/helper/om2_package_helper.h` | 修改 | 新增 `BuildOm2ModelData` 方法声明及辅助方法声明 |
| `base/common/helper/om2_package_helper.cc` | 重构 | `SaveToOmModel` 改为调用 `BuildOm2ModelData` + `Om2ZipSerializer::Serialize`；新增 `BuildOm2ModelData`、`BuildKernelBinaries`、`BuildModelMeta`、`BuildConstantsConfig`、`BuildDebugInfo`、`BuildManifest` 方法实现 |
| `base/graph/manager/ge_root_model.h` | 修改 | `om2_model_buffer_` → `om2_model_data_`（类型从 `ModelBufferData` 改为 `shared_ptr<Om2ModelData>`），更新访问方法 |
| `inc/framework/runtime/om2_model_executor.h` | 修改 | 新增 `Load(const Om2ModelData &, ...)` 重载 |
| `runtime/om2/om2_model_executor.cc` | 重构 | 新增 `Load(Om2ModelData)` 实现；旧 `Load(ModelData)` 改为反序列化 + 委托新接口；新增 `LoadModelMeta`、`BuildKernelBinInfo`、`LoadSoFromBuffer` 辅助方法 |
| `runtime/om2/om2_model_manager.h` | 修改 | `LoadModel` 参数从 `ModelData` 改为 `const Om2ModelData &` |
| `runtime/om2/om2_model_manager.cc` | 修改 | 对应参数类型变更 |
| `runtime/v1/graph/execute/model_executor.cc` | 修改 | `LoadOm2Graph` 从获取 buffer 改为获取 Om2ModelData |
| `compiler/graph/manager/graph_manager.cc` | 修改 | CompileGraph OM2 分支从 `SaveToOmModel` 改为 `BuildOm2ModelData` |

**不需要修改的文件**：
- ~~`compiler/graph/manager/graph_manager.h`~~：GraphManager 无需改动
- ~~`api/session/session/inner_session.h/cc`~~：InnerSession 无需改动
- ~~`base/graph/manager/graph_manager_utils.h`~~：GraphNode 不变（已有 `is_om2_mode_`）

## 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|---------|-----------|---------|:-------:|
| **功能** | `BuildOm2ModelData` 产出完整 Om2ModelData | 单算子图，验证所有字段非空且内容正确 | UT |
| **功能** | `Om2ZipSerializer::Serialize` 产出合法 ZIP | 序列化后验证 ZIP 可被 minizip 打开，文件结构与离线一致 | UT |
| **功能** | `Om2ZipDeserializer::Deserialize` 从 ZIP 还原 | Serialize → Deserialize 往返验证，所有字段一致 | UT |
| **功能** | `Om2ModelExecutor::Load(Om2ModelData)` 端到端 | AddGraph→Compile→Load→Execute，验证推理输出正确 | ST |
| **功能** | `Om2ModelExecutor::Load(ModelData)` 离线兼容 | 从 ZIP buffer 加载，验证推理输出正确 | UT |
| **功能** | 编译失败恢复 | `BuildOm2ModelData` 失败后 GeRootModel 无残留 | UT |
| **功能** | 加载失败恢复 | `Load(Om2ModelData)` 失败后 Om2ModelManager 无残留 | UT |
| **回归** | 离线 .om2 文件格式不变 | 对比重构前后 .om2 文件的 ZIP 结构 | ST |
| **回归** | OM1 路径不受影响 | 回归现有 Session API 测试用例 | ST |
| **性能** | CompileGraph 耗时对比 | 重构前后对比，预期减少 ZIP 序列化开销 | ST |
| **性能** | LoadGraph 耗时对比 | 重构前后对比，预期减少 ZIP 解压 + JSON 解析开销 | ST |
| **精度** | 推理数值一致性 | OM2 输出与 OM1 DavinciModel 输出逐元素比对 | ST |

## 验收标准

1. Om2ModelData 结构体能完整承载 OM2 模型的所有编译产物
2. 在线 CompileGraph 直接产出 Om2ModelData，不经过 ZIP 序列化
3. 在线 LoadGraph 直接从 Om2ModelData 加载，不经过 ZIP 解压
4. 离线 `atc --mode=7` 产出的 `.om2` 文件格式与重构前完全一致
5. 离线 ACL Model API 从 `.om2` 文件加载行为不变
6. OM1 路径完全不受影响（回归测试通过）
7. 对外 Session API 零变更
8. Om2ModelExecutor 只有一个核心 Load 入口（接受 Om2ModelData），旧接口为兼容包装
9. 端到端推理输出数值与重构前一致
10. CompileGraph 和 LoadGraph 耗时有可测量的改善
