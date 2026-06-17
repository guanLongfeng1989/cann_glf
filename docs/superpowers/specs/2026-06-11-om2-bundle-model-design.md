# OM2 Bundle Model 设计文档

# 简介

## 目的

本文档描述 OM2（Offline Model v2）支持 Bundle Model 的设计方案。Bundle Model 是一种复合模型容器格式，将多个相互关联的子图打包进一个文件中，核心应用场景为动态权重更新（LoRA、在线学习等）和多阶段推理。

读者：GE 编译器、运行时、测试开发人员。

## 范围

本文档包括：
- OM2 Bundle 的 ZIP 容器格式设计
- 编译器侧 `aclgrphBundleBuildModel` 的 OM2 适配
- 运行时侧 13 个 Bundle stub 函数的实现
- OM2 Codegen 对 Variable 节点的适配
- 跨特性交叉分析、兼容性、测试设计

本文档不包括：
- 动态 shape Bundle 支持（后续迭代）
- OM2 单模型的编译/加载改动
- 非 Bundle 场景的功能变更

# 总体概述

## 软件概述

### 项目介绍

GE 当前的 OM1 已完整支持 Bundle Model（编译→打包→加载→执行→卸载全链路）。OM2 采用 Codegen 模式（编译生成 C++ 代码 → 编译为 .so → 运行时 dlopen 执行），目前 OM2 的 13 个 Bundle API 均为 stub（返回 `ACL_ERROR_API_NOT_SUPPORT`）。本方案在 OM2 架构上实现 Bundle 支持，当前迭代仅关注离线静态 shape。

### 产品环境介绍

Bundle Model 横跨四个架构层：

```
┌─────────────────────────────────────────────────────────────────┐
│  Layer 1: 编译器层 (Compiler)                                    │
│  文件: compiler/api/aclgrph/ge_ir_build.cc                       │
│  职责: 图转换、编译、打包                                        │
├─────────────────────────────────────────────────────────────────┤
│  Layer 2: 运行时 API 层 (Runtime API)                            │
│  文件: api/acl/acl_model/model/model_om2.cpp                     │
│  职责: 加载、执行、卸载的公共 API                                │
├─────────────────────────────────────────────────────────────────┤
│  Layer 3: 资源管理层 (Resource Manager)                          │
│  文件: api/acl/acl_model/model/acl_resource_manager_om2.h/.cpp   │
│  职责: 全局 Bundle 和子模型跟踪                                  │
├─────────────────────────────────────────────────────────────────┤
│  Layer 4: 路由层 (Router)                                        │
│  文件: api/acl/acl_model/model/acl_model_router.h/.cpp           │
│  职责: 检测 OM1/OM2 格式，路由到对应实现                         │
└─────────────────────────────────────────────────────────────────┘
```

## 软件功能

| 功能 | 说明 |
|------|------|
| 普通多图 Bundle | 将多个独立静态 shape 计算图打包到一个 OM2 文件中，按需加载执行 |
| 权重可刷新 Bundle | 三图架构（infer + var_init + var_update），支持 Variable 内存共享和运行时动态权重更新 |
| Eager Loading | `aclmdlBundleLoadFromFile` 一步加载所有子模型 |
| Lazy Loading | `aclmdlBundleInitFromFile` + `aclmdlBundleLoadModel` 按需加载 |
| Bundle Query | `aclmdlBundleQueryInfoFromFile/Mem` 查询 Bundle 元信息 |

## 设计约束

- **仅支持离线静态 shape**：所有子模型必须是静态 shape 的 OM2 模型
- **复用 OM1 API**：Bundle 的公共 API（`aclmdlBundle*`）签名不变，路由层自动分发
- **复用 VarManager**：Variable 共享复用 OM1 的编译期逻辑地址分配机制
- **ATC 不支持 Bundle**：Bundle 仅通过 `aclgrphBundleBuildModel` C++ API 构建

## 假设和依赖关系

| 依赖项 | 说明 |
|--------|------|
| `Om2ModelLoadArg.rt_session` | 已有字段，可传递共享 RtSession |
| `AclResourceManagerOm2` Bundle 方法 | `SetBundleInfo`/`GetBundleInfo`/`DeleteBundleInfo` 等已实现 |
| 路由层 `AclIsOm2BundleById` | 已实现 |
| OM2 ZIP 工具类 | `ZipArchiveReader`/`ZipArchiveWriter` 已有 |

---

# 特性1需求分析&设计

## 整体介绍

OM2 Bundle Model 采用**方案 A：独立子模型 + RtSession 共享**。每个子模型编译为独立的 OM2 `.so`，打包在同一个 ZIP 中。Variable 共享通过 RtSession + VarManager 在加载时建立。

核心设计决策：

| 维度 | 决策 | 原因 |
|------|------|------|
| 功能范围 | 普通多图 + 权重可刷新 Bundle | 覆盖全部 OM1 Bundle 场景 |
| 打包格式 | 单 ZIP 多子模型目录 | 与 OM2 单模型 ZIP 格式一致 |
| 编译器 API | 复用 `aclgrphBundleBuildModel` | 减少用户迁移成本 |
| Variable 共享 | 复用 VarManager + RtSession | 复用 OM1 成熟机制 |
| Shape 范围 | 仅离线静态 shape | 当前迭代约束 |

## 功能需求

### 功能需求1：Bundle ZIP 容器格式

1. 介绍

   OM2 Bundle 使用 ZIP 格式容器，将多个 OM2 子模型打包在一个文件中，每个子模型有独立的目录、.so 和元数据。

2. 输入

   - 来源：多个 OM2 子模型的 ZIP 产物（`ModelBufferData`）
   - 数量：≥2 个子模型
   - VarManager 序列化信息（变量逻辑地址布局）

3. 处理

   ZIP 目录结构：

   ```
   bundle.om2 (ZIP 格式，PK magic)
   ├── manifest.json                          ← Bundle 级元信息
   ├── data/
   │   ├── bundle_var_info/
   │   │   └── var_manager_info.json         ← VarManager 序列化（JSON）
   │   ├── model_0/                          ← 第 1 个子模型
   │   │   ├── model_meta.json
   │   │   └── runtime/
   │   │       └── lib{model0}_om2.so
   │   ├── model_1/                          ← 第 2 个子模型
   │   │   ├── model_meta.json
   │   │   └── runtime/
   │   │       └── lib{model1}_om2.so
   │   ├── model_2/                          ← 第 3 个子模型（可选）
   │   │   ├── model_meta.json
   │   │   └── runtime/
   │   │       └── lib{model2}_om2.so
   │   ├── constants/
   │   │   ├── constant_*                    ← 各子模型的内部权重
   │   │   ├── model_0_constants_config.json
   │   │   ├── model_1_constants_config.json
   │   │   └── model_2_constants_config.json
   │   └── kernels_{npu_arch}/
   │       └── *.o                           ← 共享的 kernel 二进制
   ```

   manifest.json 格式：

   ```json
   {
     "om2_version": "0",
     "model_num": 3,
     "bundle_type": "weight_refreshable",
     "var_size": 6295552,
     "sub_model_roles": [
       {"index": 0, "role": "infer", "name": "infer_graph"},
       {"index": 1, "role": "var_init", "name": "var_init_graph"},
       {"index": 2, "role": "var_update", "name": "var_update_graph"}
     ],
     "atc_command": "..."
   }
   ```

   关键字段：
   - `bundle_type`：`"simple"` (普通多图) 或 `"weight_refreshable"` (权重可刷新)
   - `var_size`：所有 Variable 的总内存大小（编译期从 VarManager 获取）
   - `sub_model_roles`：标识每个子模型的角色（可选，普通 Bundle 可为空）

   var_manager_info.json 格式：

   ```json
   {
     "session_id": 12345,
     "var_mem_logic_base": 137438953472,
     "var_mem_size": 6295552,
     "variables": {
       "W_lora_A_ND_FP32": {
         "name": "W_lora_A",
         "format": "ND",
         "dtype": "DT_FLOAT",
         "logic_addr": 137438953472,
         "offset": 0,
         "size": 4194304,
         "memory_type": "HBM",
         "allocated_graph_id": 0
       }
     }
   }
   ```

4. 输出

   - 单个 `.om2` ZIP 文件
   - ZIP magic 为 `PK\x03\x04`（与 OM2 单模型一致）
   - 路由层通过 `AclIsOm2ModelByPath` 检测 ZIP magic → 检查 manifest 中 `model_num > 1` 或 `bundle_type` 字段区分 Bundle

### 功能需求2：编译器 Bundle 构建

1. 介绍

   复用现有 `aclgrphBundleBuildModel` API（`ge_ir_build.cc:1440`），内部根据编译模式区分 OM1/OM2 路径。

2. 输入

   - `std::vector<GraphWithOptions>`：≥2 个计算图
   - 可选：通过 `aclgrphConvertToWeightRefreshableGraphs` 预先生成三图（仅权重刷新场景）

3. 处理

   当前 `aclgrphBundleBuildModel` 已有能力：

   | 能力 | 代码位置 | 状态 |
   |------|---------|------|
   | 统一 session_id | `SessionIdManager::GetNextSessionId()` (line 1448) | ✅ |
   | 各子图独立编译 | `impl->BuildModel()` (line 1471) | ✅ |
   | OM2 编译路径 | `IsOm2BuildMode` → `GenerateOnlineOm2Model` (line 1121) | ✅ |
   | Variable 一致性校验 | `CheckVarDesc()` (line 1475) | ✅ |
   | 获取 var_size | `VarManagerPool::GetVarManager(session_id)->GetVarMemSize(RT_MEMORY_HBM)` (line 1477-1479) | ✅ |
   | 资源清理 guard | `GE_MAKE_GUARD` (line 1451-1455) | ✅ |

   需要修改的部分（仅在函数尾部分支）：

   ```
   aclgrphBundleBuildModel (ge_ir_build.cc:1440)
       │
       ├── [现有逻辑，不变]
       │   SessionIdManager::GetNextSessionId()
       │   for each graph: impl->BuildModel()
       │   CheckVarDesc()
       │   GetVarMemSize() → var_size
       │
       └── [新增分支]
           ├── if is_om2:
           │     Om2BundlePackageHelper::SaveToBundleModel(
           │         models, var_manager, var_size, model)
           │
           └── else:
                 ModelHelper::SaveBundleModelBufferToMem(
                     models, var_size, model)  // 原有 OM1 路径
   ```

   新增类 `Om2BundlePackageHelper`（`base/common/helper/om2_bundle_package_helper.h/.cc`）：

   ```
   Om2BundlePackageHelper::SaveToBundleModel()
       1. 创建外层 ZipArchiveWriter
       2. 写入 manifest.json（含 bundle_type, var_size, model_num）
       3. 写入 data/bundle_var_info/var_manager_info.json
          （从 var_manager 序列化 Variable 逻辑地址布局）
       4. 遍历 sub_models：
          a. ZipArchiveReader 打开每个子模型的 OM2 ZIP
          b. 提取 data/model_0/ → 重写到 data/model_{i}/
          c. 提取 data/constants/ → 合并到 data/constants/（加 model_{i}_ 前缀）
          d. 提取 data/kernels_*/ → 合并到 data/kernels_*/（去重）
       5. 关闭 ZIP，输出 ModelBufferData
   ```

4. 输出

   - `ModelBufferData`：包含 Bundle ZIP 数据的内存缓冲区

### 功能需求3：运行时 Bundle 加载

1. 介绍

   在 `model_om2.cpp` 中实现 13 个 Bundle stub 函数，参照 OM1 的同名函数实现（`model.cpp`），复用 OM2 单模型加载路径。

2. 输入

   - Bundle 文件路径或内存数据
   - 可选的 `varWeightPtr`（外部变量权重内存）

3. 处理

   新增 4 个内部函数：

   **`GetOm2BundleNumAndOffset`**（参照 OM1 `GetBundleNumAndOffset` model.cpp:361-397）：
   - 验证 ZIP magic
   - 使用 `ZipArchiveReader` 打开 ZIP
   - 读取 `manifest.json` → 提取 `model_num`、`var_size`
   - 遍历 `data/model_{i}/` 目录 → 提取各子模型偏移/大小
   - 输出 `subModelEntries` 列表

   **`Om2BundleInitFromMem`**（参照 OM1 `BundleInitFromMem` model.cpp:1323-1357）：
   - 调用 `GetOm2BundleNumAndOffset` 解析 Bundle
   - 验证 `varWeightSize >= varSize`（与 OM1 line 1330-1337 一致）
   - 创建共享 RtSession
   - `rtSession->SetExternalVar(varWeightPtr, varWeightSize)`
   - 填充 `BundleModelInfo`（复用 `model_common.h` 中的结构体）
   - 注册到 `AclResourceManagerOm2.SetBundleInfo()`

   **`Om2BundleLoadFromMem`**（参照 OM1 `BundleLoadFromMem` model.cpp:1359-1388）：
   - 调用 `Om2BundleInitFromMem`
   - 构造 `Om2ModelLoadArg`（★ 关键：`loadArgs.rt_session = info.rtSession.get()`）
     - `ConstructOm2ModelLoadArg` 已支持 `rtSession` 参数（line 232-233）
   - 遍历子模型 → `Om2LoadBundleSubModelFromMem`
   - 失败回滚：卸载所有已加载子模型（参照 OM1 line 1373-1378）
   - 更新 `BundleModelInfo`

   **`Om2LoadBundleSubModelFromMem`**（参照 OM1 `LoadBundleSubModelFromMem` model.cpp:1305-1321）：
   - 直接复用 `Om2ModelLoadFromMemWithMem`（line 275-298）
   - `loadArgs` 中已包含共享 RtSession

   13 个 stub 函数的实现映射：

   | Stub 函数 | 实现逻辑 | 参照 OM1 |
   |-----------|---------|---------|
   | `aclmdlBundleLoadFromFileImplOm2` | 读文件 → `Om2BundleLoadFromMem` | line 1390 |
   | `aclmdlBundleLoadFromMemImplOm2` | 包装 → `Om2BundleLoadFromMem` | line 1415 |
   | `aclmdlBundleInitFromFileImplOm2` | 读文件 → `Om2BundleInitFromMem` | — |
   | `aclmdlBundleInitFromMemImplOm2` | 包装 → `Om2BundleInitFromMem` | — |
   | `aclmdlBundleLoadModelImplOm2` | GetBundleInfo → 定位子模型 → `Om2LoadBundleSubModelFromMem` | — |
   | `aclmdlBundleLoadModelWithMemImplOm2` | 同上 + 用户 work/weight ptr | — |
   | `aclmdlBundleLoadModelWithConfigImplOm2` | 同上 + ConfigHandle | — |
   | `aclmdlBundleUnloadModelImplOm2` | GetBundleInfo → UnloadOm2Executor → 更新 | — |
   | `aclmdlBundleUnloadImplOm2` | 遍历卸载 → 清理 RtSession → DeleteBundleInfo | — |
   | `aclmdlBundleGetModelNumImplOm2` | GetBundleInfo → `subModelInfos.size()` | — |
   | `aclmdlBundleGetModelIdImplOm2` | GetBundleInfo → `loadedSubModelId[index]` | — |
   | `aclmdlBundleQueryInfoFromFileImplOm2` | 读文件 → `Om2QueryBundleSubModelInfo` | — |
   | `aclmdlBundleQueryInfoFromMemImplOm2` | 包装 → `Om2QueryBundleSubModelInfo` | — |

   关键数据流（完整加载场景）：

   ```
   aclmdlBundleLoadFromFile("bundle.om2", &bundleId)
       │
       ├── 1. 读文件到内存
       │
       ├── 2. Om2BundleLoadFromMem(data, modelSize, modelPath, &bundleId)
       │       │
       │       ├── 2a. GetOm2BundleNumAndOffset()
       │       │       → 打开 ZIP → 解析 manifest.json
       │       │       → model_num=3, var_size=6MB
       │       │
       │       ├── 2b. Om2BundleInitFromMem()
       │       │       → 创建 RtSession
       │       │       → rtSession->SetExternalVar()
       │       │       → 填充 BundleModelInfo
       │       │       → AclResourceManagerOm2.SetBundleInfo()
       │       │
       │       ├── 2c. ConstructOm2ModelLoadArg(loadArgs, rtSession.get())
       │       │       → loadArgs.rt_session = 共享 RtSession ★
       │       │
       │       └── 2d. 遍历子模型：
       │               for (subInfo : subModelInfos) {
       │                   Om2LoadBundleSubModelFromMem(subModelPtr, loadArgs, modelId)
       │                   → Om2ModelLoadFromMemWithMem()
       │                       → LoadOm2ExecutorFromData(modelData, loadArgs)
       │                           → ParseModel() 解析子模型 ZIP
       │                           → PrepareConstants() 加载权重
       │                           → PrepareVariables() 加载变量 ★
       │                           → Om2ModelCreate()
       │                           → Om2ModelLoad()
       │               }
       │
       └── 返回 bundleId
   ```

4. 输出

   - `bundleId`：Bundle 标识符
   - 各子模型的 `modelId`（通过 `aclmdlBundleGetModelId` 获取）

### 功能需求4：OM2 Codegen 适配 Variable

1. 介绍

   当前 OM2 Codegen 不支持 Variable 节点：
   - `IsUnsupportedNodeType`（`om2_codegen_utils.cc:114`）将 `VARIABLE` 标记为不支持
   - `GetRtVarAddress`（`om2_model_utils.cc:553-571`）对非 FileConstant 报错 "Var Manager is not implemented"
   - `Om2ModelExecutor` 中 RtSession 仅用于 session_id 解析（line 180-181）
   - 存在 TODO 注释（line 690-693）："When bundle model or shared RtSession is supported, add a condition"

   需要让 OM2 Codegen 能处理 Variable 节点，并在运行时通过共享 RtSession 实现跨子图的 Variable 内存共享。

2. 输入

   - 含有 Variable 节点的子图（infer_graph / var_init_graph / var_update_graph）
   - VarManager 已为 Variable 分配的逻辑地址

3. 处理

   **3.1 Variable 不是计算算子，而是内存引用**

   Variable 不生成 kernel launch（与 CONSTANTOP 处理方式一致——CONSTANTOP 也在 `IsUnsupportedNodeType` 中，但通过 `BuildConstInputs` 被单独收集）。Variable 应通过新增的 `BuildVariableInputs` 被单独收集为变量条目。

   **3.2 新增 `BuildVariableInputs`**（参照 `BuildConstInputs` om2_codegen_model_builder.cc:459-483）：

   ```
   遍历所有 task defs → 找到输入引用了 Var 地址范围的条目
   Var 地址范围：runtime.logic_var_base (ATTR_MODEL_TASK_GEN_VAR_ADDR)
   
   对于每个 Var 地址：
     1. 从 VarManager 获取变量名（逻辑地址反查）
     2. 创建 VariableEntry { var_name, logic_addr, offset, size, format, dtype }
     3. 存储到 variable_offset_to_varname_ map
     4. 在 *_constants_config.json 中记录变量信息
   ```

   **3.3 实现 `GetRtVarAddress` 的 Variable 路径**：

   在 `AddrValueKind` enum 中新增 `kVarTensor`，在 `MemType` enum 中新增 `kVarMemType`。

   ```
   GetRtVarAddress(logic_addr):
     1. 先检查 fileconst_output_offset_to_varname_（现有 FileConstant 路径）
     2. 新增：检查 variable_offset_to_varname_
        → addr_node.kind = AddrValueKind::kVarTensor（新增枚举值）
        → addr_node.var_name = 变量名
        → addr_node.var_index = 在 variables_[] 数组中的索引
        → addr_node.mem_type = MemType::kVarMemType（新增枚举值）
     3. 都找不到 → 报错
   ```

   **3.4 生成变量引用代码**

   参照 `constants_[]` 的生成模式，新增 `variables_[]` 数组：

   ```cpp
   // 生成的 interface.h
   class Om2Model {
   public:
       Om2Model(... void **constants, void **variables, void *work_ptr, ...);
       //                            ^^^^^^^^^^^^^^^^ 新增
   private:
       void **constants_;
       void **variables_;   // ★ 新增：变量物理地址数组
   };
   ```

   **3.5 `*_constants_config.json` 扩展**

   ```json
   {
     "internal_weight_size": 401408,
     "consts": { ... },
     "variables": {
       "W_lora_A": {
         "index": 0,
         "logic_addr": 137438953472,
         "offset": 0,
         "size": 4194304,
         "format": "ND",
         "dtype": "DT_FLOAT"
       }
     }
   }
   ```

   **3.6 运行时 `PrepareVariables`**（新增于 `Om2ModelExecutor`）：

   ```cpp
   PrepareVariables(load_arg):
     1. 解析 constants_config.json 中的 "variables" 部分
     2. 获取 VarManager（始终使用 VarManager，不走裸内存分配）:
        - Bundle 场景 (rt_session != nullptr):
          → 使用共享 RtSession 的 VarManager
          → 多个子模型的 Variable 映射到同一物理地址
        - 单模型场景 (rt_session == nullptr):
          → 使用 session_id_ 从 Om2VarManagerPool 获取私有 VarManager
          → 单模型独享，其他模型不可见
     3. 为每个 Variable 获取物理地址:
        var_manager->GetVarMemoryAddr(logic_addr, RT_MEMORY_HBM, device_id_)
        → 首次: ExpandableMemoryAllocator 分配 HBM → 缓存到 var_dev_addr_mgr_map_
        → 后续: 命中缓存 → 返回同一物理地址
        → variables_[index] = 物理地址
     4. 内存生命周期由 VarManager 管理，模型卸载时自动清理
   ```

**关键设计决策**：始终通过 VarManager 管理 Variable 内存，即使单模型场景也通过 `session_id_` 获取私有 VarManager，确保内存生命周期可控、地址映射可缓存。

   **3.7 修复 RtSession 生命周期**（`om2_model_executor.cc:690-693`）：

   ```cpp
   // 现有代码（有问题）：无条件清理
   Om2VarManagerPool::Instance().RemoveManager(session_id_);
   
   // 修复后：仅非 Bundle 模式清理
   if (rt_session_ == nullptr) {
       // 非 Bundle 模式：独占 session，可以安全清理
       Om2VarManagerPool::Instance().RemoveManager(session_id_);
       Om2ExternalWeightManagerPool::Instance().RemoveManager(session_id_);
   }
   // Bundle 模式：session 由 BundleModelInfo 管理，在 aclmdlBundleUnload 时统一清理
   ```

4. 输出

   - Variable 节点在 OM2 Codegen 中被正确识别和处理
   - 生成的 `.so` 通过 `variables_[]` 数组访问 Variable 物理地址
   - 共享 RtSession 时，多个子模型的 Variable 访问同一物理内存

### 功能需求5：VarManager 设计

1. 介绍

   VarManager 是 Variable 内存管理的核心组件，负责编译期逻辑地址分配和运行时物理地址映射。OM2 Bundle 需要在编译期复用 OM1 VarManager 机制，并在运行时提供一套新的变量管理器将逻辑地址翻译为物理地址。

   本节从 Bundle Model 的实际需求出发，设计 OM2 的 Om2VarManager，采用**连续内存块模型**。

   **Bundle Model 对 VarManager 的需求**：

   | 需求 | 说明 |
   |------|------|
   | 跨子图共享 | infer / var_init / var_update 三图必须访问同一 Variable 物理内存 |
   | 编译期布局已知 | 所有 Variable 的 offset 和 size 在编译期由 bump allocator 分配 |
   | 总大小已知 | `var_size = VarManager::GetVarMemSize()` 在编译期可获取 |
   | 外部变量内存 | 用户可通过 `aclmdlBundleInitFromFile(path, varWeightPtr, varWeightSize, &bundleId)` 传入预分配内存 |
   | 自动分配 | 无外部内存时系统自动分配物理内存 |
   | 延迟分配 | 不在加载前一次性分配，首次访问时按需分配 |
   | 单模型支持 | 非 Bundle 的 OM2 单模型也有 Variable，需要私有 VarManager |

2. 输入

   - OM1 编译期 VarManager：`VarManagerPool`（全局单例）+ `VarManager`（session 级）+ `VarResource`（`var_addr_mgr_map_`）+ `HbmMemResource`（bump allocator，512B 对齐）
   - 编译期产物：`ATTR_MODEL_TASK_GEN_VAR_ADDR`（逻辑基址 128GB）、`ATTR_MODEL_VAR_SIZE`（总变量大小）
   - OM2 Bundle 序列化：`var_manager_info.json`（变量逻辑地址布局）

3. 处理

   **3.1 OM1 vs OM2 变量管理架构对比**

   | 维度 | OM1 编译期 | OM1 运行时 | OM2 Bundle（新设计） |
   |------|-----------|-----------|-------------------|
   | 核心类 | `VarManager` + `VarResource` + `MemResource` | `VarManager` + `ModelRtVarManager` | `Om2VarManager` |
   | 内存模型 | bump allocator（逻辑 offset，512B 对齐） | 双路径：连续块(External Var) / 逐个分配(Auto-Malloc) | **统一连续块** |
   | 寻址方式 | `logic_base + offset` | `GetVarMemoryAddr()` 逻辑→物理翻译 | **`base + offset`**（直接映射） |
   | 总大小 | 编译期已知（`GetVarMemSize`） | 从模型 ATTR 恢复 | 从 JSON 恢复 |
   | 序列化 | protobuf（`VarManagerToSerial`） | 同左 | JSON（`var_manager_info.json`） |
   | 共享机制 | `SessionIdManager` 统一 session_id → 共享 VarManager | 同左 | session_id → 共享 `Om2VarManager` |
   | External Var | `SetExternalVar(addr, size)` | `GetVarMemoryAddr` 中判断路径 | `Init` 时设置 |

   **核心设计决策：连续内存块模型**

   OM1 运行时有两条物理内存路径：External Var（一块连续内存，`base + offset`）和 Auto-Malloc（逐个变量 `aclrtMalloc`，缓存到 map）。OM2 Bundle **统一为连续内存块模型**：

   | 对比维度 | 连续内存块模型（采用） | 逐个变量分配模型（不采用） |
   |---------|-------------------|---------------------|
   | 内存分配 | 一次 `aclrtMalloc(var_size)` | N 次 `aclrtMalloc(size_i)` |
   | 地址计算 | `base + offset`，O(1) | map 查找 key → addr |
   | External Var | 天然支持（`base = user_ptr`） | 需特殊处理每个变量 |
   | 跨子图共享 | 共享 base 即可 | 共享 map |
   | 内存碎片 | 无（连续块内按 offset 布局） | 有（N 次独立分配） |
   | 编译期 offset 利用 | 直接使用 | 仅作为 key，丢失 offset 语义 |

   选择连续块的理由：编译期 bump allocator 已为所有 Variable 分配了非重叠 offset（在 [0, var_size) 范围内），运行时只需一块 var_size 大小的物理内存即可覆盖所有 Variable。

   **3.2 编译期：复用 OM1 VarManager**

   OM2 Bundle 编译**完全复用** OM1 的编译期 VarManager，无需新增编译期逻辑。`aclgrphBundleBuildModel`（`ge_ir_build.cc:1440`）已有能力覆盖所有需求：

   ```
   aclgrphBundleBuildModel()
       │
       ├── 1. SessionIdManager::GetNextSessionId()  ← 生成统一 session_id
       │       所有子图共享此 session_id
       │       VarManagerPool::Instance().GetVarManager(session_id)  ← 创建 VarManager
       │
       ├── 2. for each sub_graph:
       │       impl->BuildModel(sub_graph)
       │         │
       │         └── VarMemAssignUtil::AssignStaticMemory2Node()
       │               │
       │               └── VarManager::AssignVarMem(var_name, op_desc, tensor_desc, RT_MEMORY_HBM)
       │                     │
       │                     ├── VarResource::IsVarExist(var_name, tensor_desc)
       │                     │     └── 若已存在（跨子图同名变量）→ 复用逻辑地址
       │                     │
       │                     └── HbmMemResource::AssignVarMem(...)
       │                           └── offset = var_mem_size_（bump allocator）
       │                               var_mem_size_ += aligned_size（512B 对齐）
       │                               logic_addr = var_mem_logic_base_ + offset
       │                               SetOutputOffset(logic_addr)
       │
       ├── 3. CheckVarDesc()  ← 校验所有子图的 Variable 描述一致性
       │
       └── 4. VarManager::GetVarMemSize(RT_MEMORY_HBM)  ← 获取总变量内存大小
   ```

   编译期已有机制汇总：

   | 机制 | 代码位置 | 说明 |
   |------|---------|------|
   | 统一 session_id | `ge_ir_build.cc:1448` | `SessionIdManager::GetNextSessionId()` |
   | 变量去重 | `graph_var_manager.cc:266-268` | `IsVarExist()` 检测同名同描述变量，复用逻辑地址 |
   | 逻辑地址分配 | `graph_var_manager.cc:130-145` | `HbmMemResource` bump allocator，512B 对齐 |
   | 逻辑基址 | `graph_var_manager.h:44` | `kVarMemoryLogicBase = 137438953472`（128GB） |
   | 一致性校验 | `ge_ir_build.cc:1475` | `CheckVarDesc()` 确保所有子图 Variable 定义一致 |
   | 总大小获取 | `ge_ir_build.cc:1477-1479` | `VarManager::GetVarMemSize()` |
   | 模型属性写入 | `task_generator.cc:152-156` | `ATTR_MODEL_TASK_GEN_VAR_ADDR`、`ATTR_MODEL_VAR_SIZE` |

   **3.3 变量信息序列化（JSON 桥接）**

   编译完成后，从 OM1 VarManager 提取变量信息，序列化为 JSON。

   **Bundle 级 `var_manager_info.json`**（写入 `data/bundle_var_info/`，与功能需求1 已定义格式一致）：

   由 `Om2BundlePackageHelper::SerializeVarManagerInfo()` 生成：

   ```json
   {
     "var_mem_logic_base": 137438953472,
     "var_mem_size": 6295552,
     "variables": {
       "W_lora_A|ND|DT_FLOAT": {
         "name": "W_lora_A",
         "format": "ND",
         "dtype": "DT_FLOAT",
         "logic_addr": 137438953472,
         "offset": 0,
         "size": 4194304,
         "memory_type": "HBM"
       },
       "W_lora_B|ND|DT_FLOAT": {
         "name": "W_lora_B",
         "format": "ND",
         "dtype": "DT_FLOAT",
         "logic_addr": 137443147776,
         "offset": 4194304,
         "size": 2101248,
         "memory_type": "HBM"
       }
     }
   }
   ```

   字段说明：

   | 字段 | 类型 | 来源 | 说明 |
   |------|------|------|------|
   | `var_mem_logic_base` | uint64 | `VarManager::GetVarMemLogicBase()` | 128GB（`kVarMemoryLogicBase`） |
   | `var_mem_size` | int64 | `VarManager::GetVarMemSize(RT_MEMORY_HBM)` | 所有变量的总内存大小 |
   | JSON key | string | `VarResource::VarKey()` | `name\|format\|dtype` |
   | `logic_addr` | uint64 | `VarAddrMgr.address` | 编译期分配的逻辑地址 |
   | `offset` | int64 | `VarAddrMgr.offset` | 相对于 logic_base 的偏移（**运行时寻址的核心数据**） |
   | `size` | int64 | `TensorDesc.GetSize()` | 变量大小（字节） |
   | `memory_type` | string | `VarAddrMgr.memory_type` | 内存类型（当前仅 HBM） |

   **子模型级 `constants_config.json`** 中的 `"variables"` 字段（与功能需求4 的 3.5 节对齐）：

   ```json
   {
     "internal_weight_size": 401408,
     "consts": { ... },
     "variables": {
       "W_lora_A|ND|DT_FLOAT": {
         "index": 0,
         "logic_addr": 137438953472,
         "offset": 0,
         "size": 4194304
       },
       "W_lora_B|ND|DT_FLOAT": {
         "index": 1,
         "logic_addr": 137443147776,
         "offset": 4194304,
         "size": 2101248
       }
     }
   }
   ```

   `offset` 是桥接的核心数据：编译期由 bump allocator 分配 → 序列化到 JSON → 运行时作为 `base + offset` 使用。

   **3.4 运行时 Om2VarManager 设计（连续内存块模型）**

   **3.4.1 类定义**

   文件：`runtime/om2/om2_var_manager.h`

   ```cpp
   class Om2VarManager {
    public:
     Om2VarManager() = default;
     ~Om2VarManager();

     // 初始化：保存编译期已知的逻辑基址和总大小
     ge::Status Init(uint64_t logic_var_base, int64_t total_var_size);

     // 设置外部变量内存（用户通过 aclmdlBundleInit 传入 varWeightPtr）
     ge::Status SetExternalVar(void *external_addr, size_t external_size);

     // 核心接口：offset → 物理地址
     // offset: 编译期分配的偏移（相对于 logic_var_base）
     // size: 变量大小（用于边界校验）
     ge::Status GetVarAddr(int64_t offset, size_t size, uint32_t device_id, void *&addr);

     // 获取物理基址（供 PrepareVariables 直接批量使用）
     void *GetVarMemBase(uint32_t device_id) const;

     int64_t GetVarMemSize() const { return total_var_size_; }
     bool IsInitialized() const { return total_var_size_ > 0; }

     // 释放所有变量内存
     void Finalize() noexcept;

    private:
     // 确保连续内存块已分配（延迟分配）
     ge::Status EnsureVarMemAllocated(uint32_t device_id);

     uint64_t logic_var_base_{0U};       // 编译期逻辑基址（128GB）
     int64_t total_var_size_{0};          // 变量总大小

     // 物理内存（二选一）
     void *external_var_addr_{nullptr};   // 用户提供（Finalize 时不 free）
     size_t external_var_size_{0U};
     void *owned_var_addr_{nullptr};      // 系统分配（Finalize 时 free）

     // 按设备的物理基址缓存
     std::map<uint32_t, void *> device_var_base_;

     mutable std::mutex mutex_;
   };
   ```

   **3.4.2 Init + SetExternalVar 流程**

   ```
   Init(logic_var_base, total_var_size):
     1. 保存 logic_var_base_ = logic_var_base（128GB）
     2. 保存 total_var_size_ = total_var_size
     3. 不分配物理内存（延迟到首次 GetVarAddr）
     return SUCCESS

   SetExternalVar(external_addr, external_size):
     1. 校验 external_size >= total_var_size_
        若不足：返回 FAILED，日志提示"external var size 不足"
     2. 保存 external_var_addr_ = external_addr
     3. 保存 external_var_size_ = external_size
     return SUCCESS
   ```

   **3.4.3 GetVarAddr 地址解析**

   ```
   GetVarAddr(offset, size, device_id, addr):
     1. EnsureVarMemAllocated(device_id)  // 确保物理内存就绪
     2. 边界校验：offset >= 0 && offset + size <= total_var_size_
     3. base = device_var_base_[device_id]
     4. addr = static_cast<uint8_t*>(base) + offset
     return SUCCESS

   EnsureVarMemAllocated(device_id):  // 首次调用时触发
     if device_var_base_ 中已有 device_id → 直接返回
     if (external_var_addr_ != nullptr):
       device_var_base_[device_id] = external_var_addr_  // 使用用户内存
     else:
       aclrtMalloc(&owned_var_addr_, total_var_size_, RT_MEMORY_HBM, 0)
       device_var_base_[device_id] = owned_var_addr_     // 使用系统分配
     return SUCCESS
   ```

   **3.4.4 Finalize 清理语义**

   ```
   Finalize():
     if (owned_var_addr_ != nullptr):
       aclrtFree(owned_var_addr_)       // 只 free 系统分配的
       owned_var_addr_ = nullptr
     // external_var_addr_ 不 free（用户拥有，不在此管理）
     device_var_base_.clear()
   ```

   **3.4.5 Om2VarManagerPool 生命周期**

   ```cpp
   class Om2VarManagerPool {
    public:
     static Om2VarManagerPool &Instance();  // Meyer's 单例

     // 获取或创建 VarManager（懒创建）
     Om2VarManagerPtr GetManager(uint64_t session_id);

     // 移除并 Finalize
     void RemoveManager(uint64_t session_id);

     void Destroy() noexcept;

    private:
     Om2VarManagerPool() = default;
     std::mutex mutex_;
     std::map<uint64_t, Om2VarManagerPtr> session_id_to_manager_;
   };
   ```

   - `GetManager(session_id)`：加锁查找，不存在则 `make_shared<Om2VarManager>()` 创建并插入
   - `RemoveManager(session_id)`：加锁取出 → 从 map erase → **解锁后**调用 `Finalize()`（避免持锁时执行 aclrtFree）

   **3.5 Bundle 变量共享机制**

   ```
   aclmdlBundleLoadFromFile("bundle.om2", varWeightPtr, varWeightSize, &bundleId)
       │
       ├── Om2BundleInitFromMem()
       │     ├── 解析 var_manager_info.json → logic_base=128GB, var_size=6MB
       │     ├── 创建 RtSession → session_id
       │     ├── Om2VarManagerPool::GetManager(session_id)
       │     │     └── 懒创建 Om2VarManager
       │     ├── Init(128GB, 6MB)
       │     └── SetExternalVar(varWeightPtr, varWeightSize)  // 如有
       │
       ├── LoadSubModel(0, infer_graph):
       │     PrepareVariables():
       │       for W_lora_A (offset=0, size=4MB):
       │         GetVarAddr(0, 4MB, device, &addr)
       │           → EnsureVarMemAllocated(): base = varWeightPtr
       │           → addr = base + 0 = varWeightPtr
       │         variables_[0] = addr
       │
       │       for W_lora_B (offset=4MB, size=2MB):
       │         GetVarAddr(4MB, 2MB, device, &addr)
       │           → addr = base + 4MB = varWeightPtr + 4MB
       │         variables_[1] = addr
       │
       ├── LoadSubModel(1, var_init_graph):
       │     PrepareVariables():
       │       for W_lora_A (offset=0, size=4MB):
       │         GetVarAddr(0, 4MB, device, &addr)
       │           → addr = base + 0 = varWeightPtr  ← 同一物理地址！
       │         variables_[0] = addr                 ← 共享成功
       │
       └── aclmdlBundleUnload(bundleId):
             Om2VarManagerPool::RemoveManager(session_id)
               → Finalize()
                 → external_var_addr_ 不为空 → 不 free（用户拥有）
   ```

   共享机制的三个关键：

   | 关键 | 说明 |
   |------|------|
   | 统一 base | 所有子模型通过 RtSession 共享同一个 Om2VarManager → 同一 base |
   | offset 一致性 | `CheckVarDesc()` 保证同名变量在所有子图中 offset 相同 |
   | 直接映射 | `addr = base + offset`，O(1) 访问，无查找开销 |

   **3.6 单模型 vs Bundle 生命周期对比**

   | 维度 | 单模型 | Bundle |
   |------|--------|--------|
   | Om2VarManager 创建 | 懒创建（首次 `GetManager`） | `Om2BundleInitFromMem` 时创建 |
   | Init 参数来源 | `model_meta.json` 中的 `var_base` / `var_size` | `var_manager_info.json` |
   | External Var | 不支持（单模型无 varWeightPtr API） | 支持（`aclmdlBundleInitFromFile` 传入） |
   | 物理分配触发 | 首次 `PrepareVariables` → `GetVarAddr` | 同上 |
   | 物理分配方式 | `aclrtMalloc(var_size)` | 同上（或使用外部内存） |
   | 清理时机 | executor 析构 → `RemoveManager` | `aclmdlBundleUnload` → `RemoveManager` |
   | Finalize 行为 | `aclrtFree(owned_var_addr_)` | 同左（External Var 时不 free） |

   RtSession 生命周期修复（`om2_model_executor.cc:786-788`）：

   ```cpp
   // 现有代码（有问题）：无条件清理，Bundle 场景会提前释放共享资源
   Om2VarManagerPool::Instance().RemoveManager(session_id_);
   Om2ExternalWeightManagerPool::Instance().RemoveManager(session_id_);

   // 修复后：
   if (rt_session_ == nullptr) {
       // 非 Bundle 模式：独占 session，可以安全清理
       Om2VarManagerPool::Instance().RemoveManager(session_id_);
       Om2ExternalWeightManagerPool::Instance().RemoveManager(session_id_);
   }
   // Bundle 模式：session 由 BundleModelInfo 管理，在 aclmdlBundleUnload 时统一清理
   ```

   **3.7 编译期 → 运行时桥接**

   ```
   ┌──────── 编译期（ge::VarManager）──────────┐
   │                                            │
   │  VarManagerPool::GetVarManager(sid)        │
   │    → VarManager::AssignVarMem()            │
   │      → HbmMemResource 分配 offset          │
   │      → logic_addr = 128GB + offset          │
   │      → SetOutputOffset(logic_addr)          │
   │                                            │
   │  TaskGenerator                             │
   │    → ATTR_MODEL_TASK_GEN_VAR_ADDR = 128GB  │
   │    → ATTR_MODEL_VAR_SIZE = var_size        │
   │                                            │
   │  Om2BundlePackageHelper                    │
   │    → SerializeVarManagerInfo()             │
   │      → var_manager_info.json               │
   │                                            │
   │  Codegen: BuildVariableInputs              │
   │    → constants_config.json (per model)     │
   │                                            │
   └──────────── 打包到 Bundle ZIP ────────────┘
                     │
                     ▼
   ┌──────── 运行时（Om2VarManager）────────────┐
   │                                            │
   │  Om2BundleInitFromMem()                    │
   │    → 解析 var_manager_info.json             │
   │      → logic_base, var_size                │
   │    → Om2VarManager::Init(logic_base, size)  │
   │    → SetExternalVar(user_ptr) [可选]        │
   │                                            │
   │  PrepareVariables()（每个子模型）           │
   │    → 解析 constants_config.json             │
   │      → 获取 offset, size, index             │
   │    → Om2VarManager::GetVarAddr(offset,…)    │
   │      → EnsureVarMemAllocated()              │
   │      → addr = base + offset                 │
   │    → variables_[index] = addr               │
   │                                            │
   └────────────────────────────────────────────┘
   ```

   桥接关键原则：

   - **编译期不分配物理内存**：仅分配逻辑 offset，不涉及 `aclrtMalloc`
   - **offset 是桥接核心**：编译期分配 → JSON 序列化 → 运行时作为 `base + offset` 使用
   - **session_id 不跨域**：编译期 session_id（`SessionIdManager` 分配）和运行时 session_id（`GetNextSessionId()` 或 `RtSession` 分配）独立，`var_manager_info.json` 中无需记录编译期 session_id

4. 输出

   - **编译期产物**：`var_manager_info.json`（变量逻辑地址布局，打包在 Bundle ZIP 的 `data/bundle_var_info/` 中）
   - **运行时实例**：`Om2VarManager`（通过 session_id 在 Pool 中索引，Bundle 内所有子模型共享）
   - **物理内存**：一块 var_size 大小的连续 HBM 内存（或用户提供的 External Var 内存），所有 Variable 通过 `base + offset` 访问

## 非功能需求

### 可维护性

- Bundle 加载逻辑集中在 `model_om2.cpp` 的 4 个内部函数中
- 与 OM1 Bundle 实现（`model.cpp`）保持结构对齐，便于对照维护
- Codegen 的 Variable 处理与 Constant 处理保持对称模式

### 可测试性

- `GetOm2BundleNumAndOffset` 可独立单元测试（输入 ZIP 数据，验证解析结果）
- `PrepareVariables` 可通过 mock RtSession 测试两种路径（共享/自动分配）
- 端到端 ST 测试覆盖普通多图和权重可刷新两种场景

### 可移植性

- 无平台特定代码。ZIP 读写使用已有的跨平台工具类。

### 可靠性

- 子模型加载失败时回滚：卸载所有已加载子模型（参照 OM1 line 1373-1378）
- Bundle Unload 时统一清理 RtSession 和 VarManager 资源
- ZIP 解析严格校验偏移/大小不越界

### 平台化要求

不涉及芯片区分。Bundle 的加载/执行逻辑与芯片类型无关。

### 特性交叉分析

详见 [cross_feature_check.md](../../guidelines/cross_feature_check.md)

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | ✅ 适用 | 本方案仅关注静态 shape。所有子模型都是静态 shape 的 OM2 模型，走 OM2 codegen 路径，不经过 `runtime/v1/` 的 DavinciModel。 |
| 动态 Shape | ❌ 不适用 | 本迭代明确只关注离线静态 shape。OM2 Bundle 不支持动态 shape 子模型。 |
| 动态 Shape 静态子图（图拆分） | ❌ 不适用 | Bundle 中的子模型都是完整编译的独立模型，不涉及 `DavinciModelKernel` 走 v1 路径的场景。不涉及 `static_compiled_graph_converter.cc` 和 `DavinciModelCreate/DavinciModelCreateV2`。 |
| 离线场景（atc 编译） | ✅ 适用 | Bundle 编译通过 `aclgrphBundleBuildModel` 实现（ATC 不支持 Bundle）。影响 OM 产物结构：Bundle ZIP 格式。 |
| 在线场景（框架适配） | ❌ 不适用 | Bundle Model 仅通过 aclgrph API 构建，不走框架适配层。 |

## 性能

### 模型编译时长

| 阶段 | 影响 |
|------|------|
| 编译阶段 | 无额外开销。各子图独立编译，与 OM1 Bundle 相同。 |
| 打包阶段 | 新增 ZIP 合并操作（`Om2BundlePackageHelper`），开销为 ZIP 读写，远小于编译耗时。 |

### OM大小和加载占用内存

| 维度 | 影响 |
|------|------|
| OM 文件大小 | Bundle ZIP ≈ 各子模型 ZIP 之和 + manifest + var_manager_info.json。与 OM1 Bundle 大小相近。 |
| 加载内存 | Bundle 数据整体加载到内存。共享 RtSession 不额外增加内存。Variable 内存共享避免重复分配。 |
| 运行时内存 | Variable 物理内存由 VarManager 按需分配，所有子图共享同一份。 |

### 执行性能

| 维度 | 影响 |
|------|------|
| Variable 访问 | 通过 `variables_[]` 数组直接索引，O(1) 访问。与 OM1 通过 VarManager 查找性能一致。 |
| 子模型切换 | 通过 `aclmdlExecute(modelId, ...)` 实现，无额外开销。 |

## 接口设计

### 新增/修改接口描述

本方案不新增公共 API。所有 Bundle API（`aclmdlBundle*`）签名保持不变，通过路由层自动分发到 OM1/OM2 实现。

编译器侧 `aclgrphBundleBuildModel` / `aclgrphBundleSaveModel` 签名不变，内部自动区分 OM1/OM2。

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
|------------|------------|:-----------:|
| 接口说明 | 接口是否需要评审 | 否（无新增公共接口） |
| 接口兼容 | 接口行为兼容性，修改前后行为是否发生变化 | 否（OM1 路径不受影响） |
| 接口兼容 | 接口有无兼容性 | 是（OM2 Bundle API 行为与 OM1 对齐） |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 是（参数校验、越界检查） |

## 软件设计

### 关键数据结构

无新增数据结构。复用已有：

- `BundleModelInfo` / `BundleSubModelInfo`（`model_common.h`）
- `Om2ModelLoadArg`（`om2_model_executor.h`，已有 `rt_session` 字段）
- `aclmdlBundleQueryInfo`（`model_desc_internal.h`）

新增内部结构（仅 codegen 内部使用）：

```cpp
// om2_codegen_types.h 新增
struct VariableEntry {
    size_t index = 0U;          // 在 variables_[] 数组中的索引
    std::string var_name;       // 变量名
    uint64_t logic_addr = 0U;   // 逻辑地址
    int64_t offset = 0;         // 在变量内存区的偏移
    int64_t size = 0;           // 变量大小
    std::string format;         // 存储格式
    std::string dtype;          // 数据类型
};
```

### 关键技术/算法

1. **Variable 逻辑地址共享**：编译期通过 `SessionIdManager::GetNextSessionId()` 生成统一 session_id → 各子图编译时 `VarManager::IsVarExist()` 检测同名 Variable → 复用逻辑地址。已有机制，无需改动。

2. **ZIP 合并打包**：`Om2BundlePackageHelper` 将多个子模型 ZIP 的条目提取并重写到外层 Bundle ZIP 中。使用已有的 `ZipArchiveReader`/`ZipArchiveWriter`。

3. **运行时 Variable 物理地址注入**：`PrepareVariables` 始终通过 VarManager 获取物理地址。Bundle 场景从 `loadArgs.rt_session` 获取共享 VarManager，单模型场景从 `Om2VarManagerPool` 用 `session_id_` 获取私有 VarManager → `GetVarMemoryAddr()` 返回物理地址 → 填充 `variables_[]` 数组 → 生成代码通过 `variables_[index]` 访问。

### 流程设计

见功能需求中的流程图。

### 对子模块的修改

| 子模块 | 修改范围 | 是否涉及主流程 |
|--------|---------|:-----------:|
| OM2 Codegen | 新增 Variable 处理（BuildVariableInputs、GetRtVarAddress） | 是（codegen 主流程扩展） |
| OM2 ModelExecutor | 新增 PrepareVariables + RtSession 生命周期修复 | 是（load 主流程扩展） |
| OM2 Bundle Package | 新增 Om2BundlePackageHelper | 否（新增模块） |
| OM2 Runtime API | 实现 13 个 stub 函数 | 是（新增 Bundle 路径） |
| ACL 资源管理器 OM2 | 可能需新增辅助方法 | 否 |

### 错误处理

#### 系统错误

| 错误场景 | 处理方式 |
|---------|---------|
| ZIP 文件损坏 | 返回 `ACL_ERROR_INVALID_PARAM` |
| 内存分配失败 | 返回 `ACL_ERROR_FAILURE`，清理已分配资源 |
| 子模型加载失败 | 回滚：卸载所有已加载子模型 |
| VarManager 逻辑地址无效 | 返回 `ACL_ERROR_FAILURE`，打印日志 |
| RtSession 创建失败 | 返回 `ACL_ERROR_FAILURE` |

#### 接口错误

| 错误场景 | 错误码 |
|---------|--------|
| `modelPath` / `bundleId` 为 nullptr | `ACL_ERROR_INVALID_PARAM` |
| `bundleId` 无效 | `ACL_ERROR_INVALID_PARAM` |
| `varWeightSize < varSize` | `ACL_ERROR_INVALID_PARAM` |
| 对 Bundle 子模型调用 `aclmdlUnload` | 返回错误（已检查 `IsBundleInnerId`） |
| index 超出子模型范围 | `ACL_ERROR_INVALID_PARAM` |

## 安全检查

### 编码军规

| 检查项 | 分析 | 是否涉及 |
|--------|------|:-------:|
| 资源生命周期管理 | RtSession 生命周期为 Bundle 级（Init/Load → Unload）。子模型 executor 跟随 modelId。Bundle Unload 时统一清理。 | ✅ |
| 是否创建新线程 | 不创建新线程。所有操作在调用线程上同步执行。 | ❌ |

### 内存安全

| 关注点 | 措施 |
|--------|------|
| ZIP 数据解析 | 校验偏移/大小不越界（`CheckSizeTAddOverflow`） |
| Variable 内存越界 | VarManager 的 `IsVarExist` + 边界断言 |
| 子模型数据隔离 | 各子模型 ZIP 条目大小在 manifest 中记录，不交叉访问 |

## 兼容性检查

### 向前兼容（老 OM 在新版本上运行）

| 场景 | 分析 | 结论 |
|------|------|------|
| OM1 Bundle (.om) | 路由层检测非 ZIP → 走 OM1 路径 | ✅ 兼容 |
| OM2 单模型 (.om2) | 路由层检测 ZIP → `model_num=1` 或无 `bundle_type` → 走 OM2 单模型路径 | ✅ 兼容 |

### 向后兼容（新 OM 在老版本上运行）

| 场景 | 分析 | 结论 |
|------|------|------|
| OM2 Bundle (.om2) | 老版本无 OM2 Bundle 支持 → 解析 manifest 失败 → 返回错误 | ⚠️ 不兼容（可接受的降级行为） |

## DT设计

### 测试边界

- **测试入口**：`aclgrphBundleBuildModel` (编译) + `aclmdlBundle*` 系列 API (运行时)
- **测试出口**：推理结果正确性、Variable 共享一致性、资源泄漏检查
- **打桩模块**：`Om2ModelExecutor`（UT 场景）、ZIP 读写（UT 场景）

### 测试设计

**用例类型: UT、ST**

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
| ------------ | -------------- | ------------ | ------------ |
| **功能** | `GetOm2BundleNumAndOffset` 解析正确性 | 构造有效/无效 ZIP 验证输出 | UT |
| **功能** | `Om2BundleInitFromMem` 初始化 | mock RtSession 验证 BundleModelInfo 填充 | UT |
| **功能** | 13 个 stub 函数参数校验 | nullptr/非法参数/越界 index | UT |
| **功能** | 子模型加载失败回滚 | mock 第 2 个子模型加载失败，验证第 1 个被卸载 | UT |
| **功能** | `PrepareVariables` 有/无 RtSession | 验证 Variable 地址正确注入 | UT |
| **功能** | 普通多图 Bundle 端到端 | 编译 Add/Mul 图 → Bundle → 加载 → 执行 → 验证 | ST |
| **功能** | 权重可刷新 Bundle 端到端 | 三图编译 → Init → Load → 初始化 → 推理 → 更新 → 再推理 | ST |
| **功能** | Lazy Load + Unload 子模型 | InitFromFile → LoadModel(0) → Execute → Unload → LoadModel(1) | ST |
| **功能** | Eager Load 全流程 | LoadFromFile → GetModelNum/Id → Execute → Unload | ST |
| **兼容性** | OM1 Bundle 在新版本运行 | 使用已有 OM1 Bundle .om 文件加载 | ST |
| **兼容性** | OM2 单模型不受影响 | 编译 OM2 单模型 → 加载 → 执行 | ST |

### 测试框架设计

当前测试框架满足要求。UT 使用 Google Mock，ST 使用现有的 `tests/ge/st/` 框架。

## 验收标准

| 验收项 | 标准 |
|--------|------|
| 普通多图 Bundle 编译 | `aclgrphBundleBuildModel` 成功生成 OM2 Bundle ZIP |
| 普通多图 Bundle 加载/执行 | `LoadFromFile` → `Execute` → 结果正确 |
| 权重可刷新 Bundle 编译 | 三图编译 → 同一 VarManager → Variable 逻辑地址一致 |
| 权重可刷新 Bundle 推理+更新 | Init → 推理 → 更新权重 → 再推理 → 新权重生效 |
| Lazy Loading | `InitFromFile` + `LoadModel(index)` 按需加载 |
| 回滚机制 | 子模型加载失败 → 已加载的被正确卸载 |
| API 兼容 | 18 个 Bundle API 全部通过路由层正确分发 |
| 兼容性 | OM1 Bundle 在新版本上正常运行 |
| UT 覆盖率 | 新增代码 UT 覆盖率 ≥ 80% |

---

## 附录：修改文件清单

| 文件 | 修改内容 | 预估行数 |
|------|---------|---------|
| `compiler/api/aclgrph/ge_ir_build.cc` | `aclgrphBundleBuildModel` 尾部增加 OM2 分支 + `Impl::IsOm2Mode()` | ~20 |
| `base/common/helper/om2_bundle_package_helper.h` | 新增类声明 | ~20 |
| `base/common/helper/om2_bundle_package_helper.cc` | ZIP 打包实现 | ~150 |
| `base/common/om2/codegen/om2_codegen_utils.cc` | Variable 节点处理逻辑 | ~10 |
| `base/common/om2/codegen/om2_codegen_model_builder.cc` | 新增 `BuildVariableInputs` | ~40 |
| `base/common/om2/codegen/om2_model_utils.cc` | 实现 `GetRtVarAddress` Variable 路径 | ~25 |
| `base/common/om2/codegen/om2_codegen_types.h` | 新增 `VariableEntry` 等类型 | ~15 |
| `base/common/om2/codegen/program_generator*.cc` | 生成 `variables_[]` 相关代码 | ~30 |
| `base/common/om2/codegen/interface_file_code_generator.cc` | 构造函数增加 `variables` 参数 | ~10 |
| `base/common/om2/codegen/resources_file_code_generator.cc` | 构造实现增加 `variables_` | ~10 |
| `runtime/om2/om2_model_executor.cc` | 新增 `PrepareVariables` + RtSession 生命周期修复 | ~60 |
| `runtime/om2/om2_model_executor.h` | 新增成员变量 | ~10 |
| `api/acl/acl_model/model/model_om2.cpp` | 4 个内部函数 + 13 个 stub 实现 | ~600 |
| `api/acl/acl_model/model/acl_resource_manager_om2.h/.cpp` | 新增 `CreateRtSession` / `GenerateBundleId` / `UnloadOm2Executor` 等辅助方法 | ~40 |
| **总计** | | **~1040** |

## 附录：关键代码引用

| 代码 | 文件:行号 |
|------|---------|
| `aclgrphBundleBuildModel` | `compiler/api/aclgrph/ge_ir_build.cc:1440-1483` |
| `SessionIdManager::GetNextSessionId()` | `ge_ir_build.cc:1448` |
| `CheckVarDesc` | `ge_ir_build.cc:1401-1438` |
| `Impl::BuildModel` (OM2 路径) | `ge_ir_build.cc:1080-1132` |
| `IsOm2BuildMode` | `ge_ir_build.cc:1094, 1121` |
| `ModelHelper::SaveBundleModelBufferToMem` | `base/common/helper/model_helper.cc:993-1041` |
| `GetBundleNumAndOffset` (OM1) | `api/acl/acl_model/model/model.cpp:361-397` |
| `BundleInitFromMem` (OM1) | `model.cpp:1323-1357` |
| `BundleLoadFromMem` (OM1) | `model.cpp:1359-1388` |
| `LoadBundleSubModelFromMem` (OM1) | `model.cpp:1305-1321` |
| `ConstructOm2ModelLoadArg` | `model_om2.cpp:232-244` |
| `Om2ModelLoadFromMemWithMem` | `model_om2.cpp:275-298` |
| `Om2ModelLoadFromFileWithMem` | `model_om2.cpp:246-273` |
| `Om2ModelLoadArg` (含 rt_session) | `inc/framework/runtime/om2_model_executor.h:23-31` |
| `ResolveSessionId` | `runtime/om2/om2_model_executor.cc:180-181` |
| `IsUnsupportedNodeType` | `base/common/om2/codegen/om2_codegen_utils.cc:114` |
| `GetRtVarAddress` | `base/common/om2/codegen/om2_model_utils.cc:553-571` |
| `BuildConstInputs` | `base/common/om2/codegen/om2_codegen_model_builder.cc:459-483` |
| OM2 RtSession TODO 注释 | `runtime/om2/om2_model_executor.cc:690-693` |
| 13 个 OM2 Bundle stub | `model_om2.cpp:971-1248` |
