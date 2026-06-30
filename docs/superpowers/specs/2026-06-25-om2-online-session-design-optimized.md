# GE Session API 支持 OM2 在线编译执行设计（架构优化版）

# 简介

## 目的

本文档描述 GE Session API（`AddGraph → CompileGraph → LoadGraph → ExecuteGraphWithStreamAsync`）支持 OM2 在线编译执行的软件设计。面向 GE 开发者和上层框架集成工程师，说明如何在现有 Session 管线上引入 OM2 编译执行能力。

**本文档为架构优化版本**，核心优化：将 OM2 执行器从 GraphNode 中移出，通过 ModelExecutor 内部路由 + Om2ModelManager 单例管理，与 OM1 架构完全对齐。

## 范围

本文档覆盖以下范围：

**包含：**
- CompileGraph 阶段追加 OM2 打包步骤
- BuildGraph 阶段追加 OM2 打包步骤（复用共享方法）
- LoadGraph 阶段新增 OM2 在线加载路径
- ExecuteGraphWithStreamAsync 阶段新增 OM2 执行路径
- aarch64 本地编译支持
- Om2ModelManager 单例管理 OM2 执行器

**不包含：**
- 动态 Shape 场景
- 地址刷新（FM 刷新）
- 离线 ATC 编译路径（不受影响）
- 外置权重（FileConstant）场景

### 在线 Session 接口适配计划

**对外 API 零变更**：Session API（`ge_api.h` / `ge_api_v2.h`）不新增、不修改任何接口签名。OM2 模式通过 graph option `ge.om2BuildMode=1` 控制。

**V1/V2 统一路由机制**：V1 API（`ge::Tensor`）与 V2 API（`gert::Tensor`）的执行类接口共享同一条 OM2 路由。V1 接口通过现有 `TensorTransUtils::AsTensorsView()`（零拷贝视图）转换为 `gert::Tensor` 后自动进入 OM2 路由，结果通过 `TensorTransUtils::GertTensors2Tensors()` 转回。

#### 图生命周期接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `AddGraph(graph_id, graph)` | V1+V2 | 需适配 | 解析 `ge.om2BuildMode` 选项，设置 `GraphNode::is_om2_mode_` |
| `AddGraph(graph_id, graph, options)` | V1+V2 | 需适配 | 同上，从 options 中解析 OM2 标志 |
| `AddGraphWithCopy(graph_id, graph)` | V1 | 需适配 | 同 AddGraph，OM2 标志需正确传递 |
| `AddGraphClone(graph_id, graph)` | V2 | 需适配 | 同 AddGraphWithCopy，OM2 标志需正确传递 |
| `RemoveGraph(graph_id)` | V1+V2 | 需适配 | OM2 模式路由到 `ModelExecutor::UnloadGraph` → `Om2ModelManager::UnloadModel` |

#### 编译接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `CompileGraph(graph_id)` | V1 | 需适配 | PreRun 后追加 OM2 打包（`BuildOm2PackageIfNeeded`） |
| `CompileGraph(graph_id, inputs)` | V2 | 需适配 | 同上，带 inputs 的编译重载，复用同一共享方法 |
| `BuildGraph(graph_id, inputs)` | V1（InputTensorInfo） | 需适配 | `StartForRunGraph` 中 PreRun 后追加 OM2 打包（`BuildOm2PackageIfNeeded`），紧接 `InnerLoadGraph` |
| `BuildGraph(graph_id, inputs)` | V1（ge::Tensor） | 需适配 | 同上 |

#### 加载接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `LoadGraph(graph_id, options, stream)` | V1+V2 | 需适配 | `ModelExecutor::LoadGraph` 内部按 `IsOm2Mode()` 路由到 `Om2ModelManager` |

#### 执行接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `RunGraph(graph_id, inputs, outputs)` | V1（ge::Tensor） | 自动覆盖 | V1 通过 `TensorTransUtils` 转 `gert::Tensor` 后进入路由 |
| `RunGraph(graph_id, inputs, outputs)` | V2（gert::Tensor） | 自动覆盖 | `GraphManager::RunGraph(gert::Tensor)` → `ModelExecutor::RunGraph` → OM2 路由 |
| `RunGraphWithStreamAsync(graph_id, stream, inputs, outputs)` | V1（ge::Tensor） | 自动覆盖 | V1 通过 `TensorAdapter::AsGeTensorShared` 转 `GeTensor` 后进入路由 |
| `RunGraphWithStreamAsync(graph_id, stream, inputs, outputs)` | V2（gert::Tensor） | 自动覆盖 | 同 RunGraph 路由机制 |
| `ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs)` | V1（gert::Tensor） | 需适配 | `ModelExecutor::ExecuteGraphWithStream` 内部按 `IsOm2Mode()` 路由 |
| `ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs)` | V2（gert::Tensor） | 需适配 | 同上 |
| `RunGraphAsync(graph_id, inputs, callback)` | V1（ge::Tensor） | 自动覆盖 | V1 通过 `TensorTransUtils` 转换后路由到 V2 路径 |
| `RunGraphAsync(graph_id, inputs, callback)` | V2（gert::Tensor） | 自动覆盖 | `GraphManager::RunGraphAsync` → `ModelExecutor` → OM2 路由 |

#### 查询/调试接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `GetCompiledGraphSummary(graph_id)` | V1+V2 | 无需改动 | 纯编译阶段产物，不涉及执行器 |
| `GetCompiledModel(graph_id, model_buffer)` | V2 | 需适配 | OM2 模式下从 `GeRootModel::om2_model_buffer_` 返回内存 buffer |
| `IsGraphNeedRebuild(graph_id)` | V1+V2 | 无需改动 | 基于 GraphNode 标志判断，与 OM2 无关 |
| `GraphDebugJSONPrint(graph_id, flags, json_result)` | V1+V2 | 不支持 | 维测能力，依赖 kernel 下发时缓存 `aclrtCacheLastTaskExtendInfo`，OM2 暂不支持 |
| `GetSessionId()` | V1+V2 | 无需改动 | Session 级属性，与执行模式无关 |

#### 内存管理接口（OM2 模式下不支持）

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `SetGraphConstMemoryBase(graph_id, memory, size)` | V1+V2 | 不支持 | 依赖 OM2 地址刷新，暂不支持 |
| `UpdateGraphFeatureMemoryBase(graph_id, memory, size)` | V1+V2 | 不支持 | 依赖 OM2 地址刷新，暂不支持 |
| `SetGraphFixedFeatureMemoryBase(graph_id, memory, size)` | V1+V2 | 不支持 | 依赖 OM2 地址刷新，暂不支持 |
| `SetGraphFixedFeatureMemoryBaseWithType(graph_id, type, memory, size)` | V1+V2 | 不支持 | 依赖 OM2 地址刷新，暂不支持 |
| `UpdateGraphRefreshableFeatureMemoryBase(graph_id, memory, size)` | V1+V2 | 不支持 | 依赖 OM2 地址刷新，暂不支持 |

#### 图管理接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `ForkGraph(origin, forked)` | InnerSession | 需适配 | OM2 标志和 `GeRootModel::om2_model_buffer_` 需正确 Fork |
| `PaRemapped(va, new_pa, len)` | V1+V2 | 需评估 | PA 重映射，OM2 模式下内存管理方式不同 |

#### 变量/回调/资源接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `GetVariables(var_names, var_values)` | V1 | 需适配 | OM2 模式下需设计 Om2 VarManager 获取变量值，方案待定 |
| `RegisterCallBackFunc(key, callback)` | V1+V2 | 无需改动 | 回调注册，与执行模式无关 |
| `RegisterExternalAllocator(stream, allocator)` | V1+V2 | 无需改动 | 外部内存分配器注册，与执行模式无关 |
| `UnregisterExternalAllocator(stream)` | V1+V2 | 无需改动 | 同上 |

#### 数据流/序列化接口（与 OM2 静态图无关）

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `FeedDataFlowGraph(...)` 全部重载 | V1 | 无需改动 | 数据流图接口，与 OM2 静态图执行模式无关 |
| `FetchDataFlowGraph(...)` 全部重载 | V1 | 无需改动 | 同上 |
| `FeedRawData(...)` | V1 | 无需改动 | 同上 |
| `ShardGraphsToFile(file_path)` | V1 | 无需改动 | 图分片序列化 |
| `ShardGraphs()` | V1 | 无需改动 | 同上 |
| `SaveGraphsToPb(file_path)` | V1 | 无需改动 | 图序列化到 PB |

#### C 接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `GeSessionLoadGraph(session, graph_id, options, stream)` | C | 自动覆盖 | 委托 `Session::LoadGraph`，路由统一 |
| `GeSessionExecuteGraphWithStreamAsync(session, graph_id, stream, inputs, outputs)` | C | 自动覆盖 | 委托 `Session::ExecuteGraphWithStreamAsync`，路由统一 |
| `GeSessionGraphDebugJSONPrint(session, graph_id, flags, json_result)` | C | 不支持 | 委托 `Session::GraphDebugJSONPrint`，OM2 暂不支持维测能力 |

#### 全局接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `GEInitialize(options)` | V1+V2 | 无需改动 | 进程级初始化，与执行模式无关 |
| `GEFinalize()` | V1+V2 | 无需改动 | 进程级清理 |
| `GEGetErrorMsg()` / `GEGetWarningMsg()` | V1+V2 | 无需改动 | 错误信息获取 |
| `GetRegisteredIrDef(op_type, inputs, outputs, attrs)` | V1+V2 | 无需改动 | IR 定义查询 |

#### 接口适配方式统计

| 适配方式 | V1 接口数 | V2 接口数 | C 接口数 | 合计 | 占比 | 说明 |
|---------|:--------:|:--------:|:-------:|:----:|:----:|------|
| **需适配** | 10 | 6 | 0 | 16 | 44% | 需新增 OM2 分支代码（AddGraph/RemoveGraph/CompileGraph/BuildGraph/LoadGraph/ExecuteGraphWithStreamAsync/GetCompiledModel/ForkGraph/GetVariables） |
| **自动覆盖** | 5 | 3 | 2 | 10 | 28% | V1→V2 TensorTransUtils 转换或 C 接口委托调用，路由统一后自动生效 |
| **无需改动** | 14 | 7 | 0 | 21 | 58% | 纯编译产物、Session 属性、数据流、序列化、全局接口等，与执行模式无关 |
| **不支持** | 5 | 2 | 0 | 7 | 19% | 内存管理接口（5）和维测接口 GraphDebugJSONPrint（2），依赖 OM2 地址刷新或暂不支持维测 |
| **需评估** | 1 | 0 | 0 | 1 | 3% | PaRemapped，OM2 模式下内存管理方式不同，需确认行为 |
| **合计** | **35** | **18** | **2** | **55** | 100% | 注：V1+V2 共享接口在两个版本中各计 1 次 |

# 总体概述

## 软件概述

### 项目介绍

OM2（Open Model 2）是 GE 的新一代模型格式，核心思想是"模型即代码"——将计算图编译为可直接执行的 C++ 源代码并编译为 `.so` 动态库。当前 OM2 仅支持离线场景（通过 `atc --mode=7` 生成 `.om2` ZIP 文件，再通过 ACL Model API 加载执行）。

本次需求将 OM2 能力扩展到 Session API 的在线编译执行路径，使上层框架（如 TorchAir、TF Adapter）通过 `ge::Session` 接口即可利用 OM2 的轻量化执行时优势。

### 产品环境介绍

本设计处于 GE 运行时层，涉及以下组件的交互：

```
上层框架（TorchAir / TF Adapter）
    ↓ ge::Session API
GE Session 层（InnerSession → GraphManager → ModelExecutor）
    ↓ 编译/加载/执行（ModelExecutor 内部按 IsOm2Mode() 路由）
    ├── OM1 路径：GraphLoader → ModelManager（单例） → DavinciModel
    └── OM2 路径：Om2ModelManager（单例） → Om2ModelExecutor
                      ↓
               ACL Runtime（aclrt / aclmdlRI）
```

### 整体设计

在线场景中，GE Session API 支持 OM1 和 OM2 两种执行模式，核心组件及其交互流程如下图所示：

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         上层框架（TorchAir / TF Adapter）                     │
│                    调用 ge::Session API（V1 或 V2）                          │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              GE Session 层                                   │
│  ┌──────────────┐    ┌──────────────────┐    ┌──────────────────────┐     │
│  │ InnerSession │───▶│   GraphManager   │───▶│    ModelExecutor     │     │
│  │  (会话管理)   │    │  (图生命周期管理)  │    │  (路由分发中心)       │     │
│  └──────────────┘    └──────────────────┘    └──────────┬───────────┘     │
│                                                          │                  │
│                          ┌───────────────────────────────┼───────────────┐ │
│                          │         GraphNode             │               │ │
│                          │  (图元数据 + is_om2_mode_)    │               │ │
│                          │                               │               │ │
│                          └───────────────────────────────┼───────────────┘ │
└──────────────────────────────────────────────────────────┼─────────────────┘
                                                           │
                          ┌────────────────────────────────┼────────────────────────────────┐
                          │                                ▼                                │
                          │              ┌─────────────────────────────────┐               │
                          │              │    IsOm2Mode() 路由判断          │               │
                          │              └──────────┬──────────────────┬───┘               │
                          │                         │                  │                    │
                          │                OM1 路径  │                  │  OM2 路径          │
                          │                         ▼                  ▼                    │
                          │              ┌──────────────────┐  ┌─────────────────────┐     │
                          │              │   GraphLoader    │  │  Om2ModelManager    │     │
                          │              │   (图加载器)      │  │  (OM2 模型管理器)   │     │
                          │              └────────┬─────────┘  └──────────┬──────────┘     │
                          │                       │                       │                 │
                          │                       ▼                       ▼                 │
                          │              ┌──────────────────┐  ┌─────────────────────┐     │
                          │              │  ModelManager    │  │  Om2ModelExecutor   │     │
                          │              │  (OM1 单例)      │  │  (OM2 执行器)       │     │
                          │              └────────┬─────────┘  └──────────┬──────────┘     │
                          │                       │                       │                 │
                          │                       ▼                       ▼                 │
                          │              ┌──────────────────┐  ┌─────────────────────┐     │
                          │              │  DavinciModel    │  │   .so 动态库         │     │
                          │              │  (OM1 模型)      │  │  (编译产物)          │     │
                          │              └────────┬─────────┘  └──────────┬──────────┘     │
                          └───────────────────────┼───────────────────────┼─────────────────┘
                                                  │                       │
                                                  └───────────┬───────────┘
                                                              ▼
                          ┌───────────────────────────────────────────────────────────────┐
                          │                    ACL Runtime (aclrt / aclmdlRI)              │
                          │                      昇腾 NPU 设备驱动                         │
                          └───────────────────────────────────────────────────────────────┘
```

**核心组件角色说明：**

| 组件 | 职责 | 阶段 | 备注 |
|------|------|------|------|
| **InnerSession** | 会话管理 | 全局 | 对外 API 入口，无需感知 OM2 |
| **GraphManager** | 图生命周期管理 | 全局 | 调用 ModelExecutor 执行操作 |
| **ModelExecutor** | 路由分发中心 | 执行期 | 根据 `IsOm2Mode()` 分发请求 |
| **GraphNode** | 图元数据 + 标志 | 全局 | 持有 `is_om2_mode_` 标志 |
| **GeRootModel** | 编译产物存储 | 编译期 | OM1: GeModel; OM2: om2_model_buffer_ |
| **GraphLoader** | OM1 图加载器 | 执行期 | 加载 DavinciModel |
| **ModelManager** | OM1 单例管理 | 执行期 | 管理 DavinciModel 实例 |
| **Om2ModelManager** | OM2 单例管理 | 执行期 | **新增**，管理 Om2ModelExecutor |
| **Om2ModelExecutor** | OM2 执行器 | 执行期 | 加载 .so 并执行推理 |
| **Om2PackageHelper** | OM2 打包工具 | 编译期 | **新增调用点**，打包为内存 buffer |

**全链路交互流程：**

```
阶段                    OM1 路径                              OM2 路径
─────────────────────────────────────────────────────────────────────────────

1. AddGraph             GraphManager::AddGraph                同左
                        → 创建 GraphNode                      → 创建 GraphNode
                                                              → 解析 ge.om2BuildMode
                                                              → SetOm2Mode(true)

2. CompileGraph         GraphManager::CompileGraph            同左
                        → PreRun (编译优化)                   → PreRun (编译优化)
                        → GeRootModel                        → GeRootModel
                                                              → [新增] Om2PackageHelper
                                                              → 打包为内存 buffer
                                                              → 存入 GeRootModel

3. BuildGraph           GraphManager::BuildGraph              同左（含 OM2 打包）
(编译+加载一步完成)      → StartForRunGraph                    → StartForRunGraph
                        → PreRun                             → PreRun
                        → InnerLoadGraph                     → [新增] Om2PackageHelper
                                                              → InnerLoadGraph

4. LoadGraph            ModelExecutor::LoadGraph              ModelExecutor::LoadGraph
                        → IsOm2Mode()? → 否                   → IsOm2Mode()? → 是
                        → GraphLoader::LoadModel             → Om2ModelManager::LoadModel
                        → ModelManager 单例存储              → Om2ModelExecutor::Load
                        → DavinciModel                       → 解析 .so + 加载到 NPU
                                                              → Om2ModelManager 单例存储

5. Execute              ModelExecutor::RunGraph               ModelExecutor::RunGraph
                        → IsOm2Mode()? → 否                   → IsOm2Mode()? → 是
                        → ModelManager::ExecuteModel         → Om2ModelManager::RunModel
                        → DavinciModel 推理                  → Om2ModelExecutor::RunAsync
                        → aclrt 调用                         → aclmdlRIExecuteAsync

6. Unload/Remove        ModelExecutor::UnloadGraph            ModelExecutor::UnloadGraph
                        → IsOm2Mode()? → 否                   → IsOm2Mode()? → 是
                        → ModelManager::Unload               → Om2ModelManager::UnloadModel
                        → DavinciModel 析构                  → Om2ModelExecutor 析构
                                                              → dlclose(.so)
                                                              → 释放 device 内存
```

## 软件功能

本设计在现有 Session 管线上实现以下功能：

1. **在线编译为 OM2**：CompileGraph 阶段在图编译完成后，复用 Om2PackageHelper 将模型打包为内存 OM2 buffer
2. **在线加载 OM2**：LoadGraph 阶段 ModelExecutor 检测 OM2 模式，通过 Om2ModelManager 单例创建并加载 Om2ModelExecutor
3. **在线执行 OM2**：ExecuteGraphWithStreamAsync 阶段 ModelExecutor 路由到 Om2ModelManager 执行推理
4. **aarch64 本地编译**：支持在 aarch64 设备上直接编译生成 `.so`，无需交叉编译

## 设计约束

1. **对外 API 零变更**：Session API（`ge_api.h`）不新增、不修改任何接口。OM2 模式通过 graph option 控制
2. **仅静态 Shape**：与当前 OM2 已有能力对齐，不支持动态维度
3. **地址固定**：在线场景输入输出地址在模型生命周期内不变，不引入地址刷新机制
4. **同设备编译执行**：编译和执行在同一台 aarch64 设备上完成，设备上需有 C++ 编译工具链
5. **不落盘**：在线场景不需要生成 `.om2` ZIP 文件，buffer 存储在内存中
6. **在线离线一致性**：在线和离线的 codegen 打包内容完全一致，仅 `is_offline_` 标志控制是否落盘，新增功能无需单独适配在线和离线
7. **架构对齐 OM1**：OM2 执行器通过 Om2ModelManager 单例管理，与 OM1 的 ModelManager 对称；GraphNode 不持有执行器

## 假设和依赖关系

| 依赖项 | 说明 |
|--------|------|
| aarch64 编译工具链 | 设备上需安装 g++（支持 C++17）用于编译生成的 C++ 代码 |
| ACL Runtime 头文件 | 生成的 `.so` 链接 `-lacl_rt`，编译时需要 ACL 头文件路径 |
| Om2PackageHelper | 复用 `base/common/helper/om2_package_helper.cc` 的打包能力 |
| Om2ModelExecutor | 复用 `runtime/om2/om2_model_executor.cc` 的加载执行能力 |
| ModelExecutor | 扩展现有 `runtime/v1/graph/execute/model_executor.cc` 增加 OM2 路由 |

# 架构设计

## 核心设计原则

1. **GraphNode 保持干净**：只存元数据和状态标志，不存执行器和编译产物
2. **ModelExecutor 内部路由**：OM2 路由逻辑封装在 ModelExecutor 内部，GraphManager 和 InnerSession 无需任何改动
3. **Om2ModelManager 单例**：与 OM1 的 ModelManager 对称，集中管理 Om2ModelExecutor 实例
4. **编译产物归 GeRootModel**：om2_model_buffer_ 与 OM1 的 GeModel/subgraph 同级，都是编译结果

## OM1 vs OM2 架构对比

```
                        OM1 (不变)                          OM2 (优化后)
                        ──────────                          ──────────────
GraphNode:              元数据 + 标志                        元数据 + is_om2_mode_ 标志
                        (不持有 executor)                    (不持有 executor，不持有 buffer)

GeRootModel:            编译产物(GeModel, subgraph)          编译产物 + om2_model_buffer_ (NEW)

Executor 调用链:        GraphManager                         GraphManager (不变)
                            ↓ executor_->LoadGraph()            ↓ executor_->LoadGraph()
                        ModelExecutor                        ModelExecutor
                            ↓                                    ↓ IsOm2Mode()?
                        GraphLoader                          ├── 否：原有 OM1 路径
                            ↓                                └── 是：Om2ModelManager (NEW)
                        ModelManager (单例)                           ↓
                            ↓                                Om2ModelExecutor::Load
                        DavinciModel

ModelManager:           ModelManager (单例)                  Om2ModelManager (单例) (NEW)
                        model_map_ → DavinciModel            model_map_ → Om2ModelExecutor
```

## 全链路数据流

```
用户代码                                    GE 内部
────────                                   ────────
Session::AddGraph(graph_id, graph,     →   GraphManager::AddGraph
  options["ge.om2BuildMode"]="1")          → GraphNode 创建，SetOm2Mode(true)

Session::CompileGraph(graph_id)        →   PreRun → Build → GeRootModel
                                               ↓
                                          [新增] if (IsOm2Mode())
                                            ├── Om2PackageHelper::SaveToOmModel()
                                            │     → 内存 buffer（与离线 ZIP 结构完全一致，不落盘）
                                            └── 存入 GeRootModel.om2_model_buffer_

Session::LoadGraph(graph_id,           →   ModelExecutor::LoadGraph（GraphManager 不变）
  options, stream)                         ├── [OM2 分支] if (IsOm2Mode())
                                                │     → LoadOm2Graph()
                                                │       ├── 从 GeRootModel 取 buffer
                                                │       ├── 构造 ModelData + LoadArg
                                                │       └── Om2ModelManager::LoadModel()
                                                │             ├── 创建 Om2ModelExecutor
                                                │             ├── executor->Load()
                                                │             │     ├── ParseModel()
                                                │             │     ├── LoadSharedObject()
                                                │             │     ├── ResolveSymbols()
                                                │             │     └── CreateAndLoadModel()
                                                │             └── 存入 model_map_
                                                │
                                           └── [OM1 分支] 原有 DavinciModel 路径

Session::ExecuteGraphWithStreamAsync   →   ModelExecutor（GraphManager 不变）
                                           ├── [OM2] Om2ModelManager::RunModel()
                                           │     → executor->RunAsync()
                                           └── [OM1] 原有路径
```

# 特性需求分析&设计

## 功能需求

### 编译阶段 OM2 打包

#### 1. 介绍

在 `GraphManager::CompileGraph` 的 Build 完成后，对标记为 OM2 模式的 GraphNode 直接调用 Om2PackageHelper 将模型打包为内存 buffer。Om2PackageHelper 内部完成 Codegen、编译 `.so`、打包 ZIP 的全部工作。在线模式（`is_offline_=false`）仅不落盘，打包内容与离线完全一致。

#### 2. 输入

- **GeRootModel**：Build 阶段产出
- **GeModel**：包含计算图、task 序列、内核二进制、权重等
- **Graph ATTR**：内存大小、资源计数等

#### 3. 处理

```
CompileGraph 中 OM2 分支：
│
├── Om2PackageHelper package_helper;
│   package_helper.SetSaveMode(false);  // 在线模式：只产内存 buffer，不落盘
│
├── ModelBufferData model_buffer;
│   package_helper.SaveToOmModel(ge_model, "", model_buffer, ge_root_model);
│   │
│   ├── 内部调用 Om2Codegen::Om2CodegenAndCompile() → .so
│   ├── SaveCodegenArtifacts → ZIP 写入 C++ 源码 + .so
│   ├── SaveConstants → ZIP 写入权重数据
│   ├── SaveTbeKernels → ZIP 写入 AICore 内核二进制
│   ├── SaveCustAICpuKernels → ZIP 写入自定义 AICPU 内核二进制
│   ├── SaveModelInfo → ZIP 写入 model_meta.json（IO 元数据）
│   ├── SaveOpAttrJson → ZIP 写入算子属性
│   └── SaveManifest → ZIP 写入 manifest.json
│
└── ge_root_model->SetOm2ModelBuffer(std::move(model_buffer));
```

#### 4. 输出

- `ModelBufferData`：存入 GeRootModel（非 GraphNode），包含完整的内存 OM2 ZIP buffer
- 若编译失败，GraphNode 的 `build_flag` 保持 false，无残留资源

### 加载阶段 OM2 在线加载

#### 1. 介绍

LoadGraph 时 GraphManager 调用 `executor_->LoadGraph()`（与 OM1 调用完全一致），ModelExecutor 内部检测 GraphNode 是否为 OM2 模式，若是则路由到 `LoadOm2Graph`，从 GeRootModel 取 buffer，委托 Om2ModelManager 单例创建并加载 Om2ModelExecutor。

#### 2. 输入

- `ModelBufferData`：CompileGraph 阶段产出，存入 GeRootModel 的内存 OM2 buffer
- `Om2ModelLoadArg`：包含 device_id、model_id、session_id 等加载参数

#### 3. 处理

```
ModelExecutor::LoadGraph 内部：
│
├── if (graph_node->IsOm2Mode())
│   └── LoadOm2Graph(ge_root_model, graph_node, stream)
│       │
│       ├── 从 GeRootModel 获取 buffer，构造 ModelData
│       │
│       ├── 构造 Om2ModelLoadArg（device_id, model_id, session_id）
│       │
│       └── Om2ModelManager::GetInstance().LoadModel(model_id, model_data, load_arg, session_id)
│           │
│           ├── 创建 Om2ModelExecutor
│           │
│           ├── executor->Load(model_data, load_arg, session_id)
│           │   │
│           │   ├── ParseModel()           ← 复用（解析内存 ZIP）
│           │   │   ├── RAIIZipArchive 打开 buffer
│           │   │   ├── 解析 model_meta.json → model_meta_info_
│           │   │   ├── 提取 constant_* → weight_buf
│           │   │   ├── 提取 *.o → kernel_bin_info
│           │   │   └── 提取 .so → CreateSoMemFd
│           │   │
│           │   ├── LoadSharedObject()     ← 复用（dlopen .so）
│           │   │
│           │   ├── ResolveSymbols()       ← 复用（dlsym 获取函数指针）
│           │   │
│           │   └── CreateAndLoadModel()   ← 复用
│           │       ├── PrepareWorkPtr()   → 分配 device 工作内存
│           │       ├── PrepareConstants() → 权重 H2D，构造 constants[]
│           │       ├── create_func(...)   → Om2Model 构造 + InitResources + RegisterKernels
│           │       └── load_func()        → 所有 task 下沉
│           │
│           └── 存入 model_map_[model_id]
│
└── else: 原有 OM1 路径（ModelLoad → GraphLoader → ModelManager → DavinciModel）
```

#### 4. 输出

- Om2ModelExecutor 实例存入 Om2ModelManager 的 model_map_
- `load_flag` 置为 true
- 若加载失败，Om2ModelManager 不存入 executor，无残留资源，Graph 可重试

### 执行阶段 OM2 在线执行

#### 1. 介绍

ExecuteGraphWithStreamAsync 时 GraphManager 调用 `executor_->ExecuteGraphWithStream()`（与 OM1 调用完全一致），ModelExecutor 内部检测 OM2 模式并路由到 Om2ModelManager。

#### 2. 输入

- `gert::Tensor` 输入数组：用户提供的输入数据（device 地址）
- `gert::Tensor` 输出数组：用于接收推理结果的输出缓冲区（device 地址）
- `aclrtStream`：执行流

#### 3. 处理

```
ModelExecutor::RunGraphWithStream 内部：
│
├── if (graph_node->IsOm2Mode())
│   └── RunOm2Graph(graph_node, graph_id, stream, inputs, outputs)
│       │
│       └── Om2ModelManager::GetInstance().RunModel(model_id, stream, inputs, outputs)
│           │
│           ├── 从 model_map_ 获取 Om2ModelExecutor
│           └── executor->RunAsync(stream, inputs, outputs)
│               ├── 校验 input_count/output_count 与 model_meta_info_ 一致
│               ├── 更新 args_table（当前为地址固定场景，无需刷新）
│               ├── CopyArgsToDevice（H→D）
│               └── aclmdlRIExecuteAsync(model_handle, stream)
│
└── else: 原有 OM1 路径
```

#### 4. 输出

- 推理结果写入输出 Tensor 的 device 地址
- 异步模式下通过 stream 同步获取结果

### 卸载阶段 OM2 在线卸载

#### 1. 介绍

UnloadGraph 时 ModelExecutor 内部检测 OM2 模式，委托 Om2ModelManager 卸载对应 model_id 的执行器。

#### 2. 处理

```
ModelExecutor::UnloadGraph 内部：
│
├── if (graph_node->IsOm2Mode())
│   ├── model_id = 获取 model_id
│   ├── Om2ModelManager::GetInstance().UnloadModel(model_id)
│   │   └── model_map_.erase(model_id)
│   │         → shared_ptr<Om2ModelExecutor> 引用计数归零
│   │         → ~Om2ModelExecutor → Impl::Cleanup()
│   │             → destroy_func(model_handle)  // .so 内 Om2ModelDestroy
│   │             → dlclose(so_handle)          // 关闭 .so 句柄
│   │             → 释放 device 内存
│   └── RemoveGraphNode(graph_id)
│
└── else: 原有 OM1 路径
```

### 生命周期管理

#### 1. 介绍

各组件的生命周期与职责边界清晰分离：

| 组件 | 持有资源 | 生命周期 |
|------|---------|---------|
| GraphNode | `is_om2_mode_` 标志 | Session 级（AddGraph → RemoveGraph） |
| GeRootModel | `om2_model_buffer_` | 编译产物，随 GeRootModel 析构释放 |
| Om2ModelManager | Om2ModelExecutor 实例 | 全局单例，UnloadModel 时移除 |
| Om2ModelExecutor | .so handle, device 内存, model handle | 存入 model_map_ 至 UnloadModel |

#### 2. 处理

```
GraphNode 析构:
  无 OM2 相关资源（干净，与原设计一致）

GeRootModel 析构:
  om2_model_buffer_ = {};     // 自动释放内存 buffer

Om2ModelManager::UnloadModel(model_id):
  model_map_.erase(model_id);
    → shared_ptr<Om2ModelExecutor> 引用计数归零
    → ~Om2ModelExecutor → Impl::Cleanup()
      → destroy_func(model_handle)
      → dlclose(so_handle)
      → 释放 device 内存

Om2ModelManager 析构（进程退出）:
  model_map_.clear();
    → 所有未卸载的 Om2ModelExecutor 自动 Cleanup
```

**析构顺序保证**：Om2ModelExecutor 内部自行管理所有资源（.so handle、device 内存、model handle），析构时 `Impl::Cleanup()` 完成全部清理。GeRootModel 的 buffer 释放与 executor 销毁无依赖关系——buffer 是 ZIP 数据，executor 加载时已解析完毕，运行时不依赖原始 buffer。

## 非功能需求

### 可维护性

- **OM2 路由逻辑集中在 ModelExecutor**：一处路由，三个入口（Load/Run/Unload），易于理解和维护
- **Om2ModelManager 与 ModelManager 对称**：相同的管理模式（单例 + map），GE 开发者无学习成本
- **GraphNode 保持干净**：不增加认知负担，Fork 操作无需处理 OM2 字段
- **GeRootModel 持有 buffer**：编译产物集中管理，Fork 时随 GeRootModel 一起 Fork
- 在线和离线共享同一套 Om2PackageHelper 打包逻辑，新增功能只需在一处维护
- 加载阶段完全复用 Om2ModelExecutor 的现有 Load 方法，不引入新的执行路径

### 可测试性

- 可通过 graph option 切换 OM2/OM1 模式，便于 A/B 对比测试
- Om2ModelExecutor 的离线 UT 已覆盖 Load/RunAsync 核心路径
- Om2ModelManager 可独立测试（Mock Om2ModelExecutor::Load）
- ModelExecutor 的 OM2 路由可通过设置 `is_om2_mode_` 标志测试分支选择
- 可独立验证 CompileGraph 产出的 buffer 是否为合法 ZIP 结构

### 可移植性

- 生成的 `.so` 仅链接 `-lacl_rt`，无其他 GE 库依赖
- aarch64 本地编译，不涉及交叉编译工具链

### 可靠性

- CompileGraph 失败时 GraphNode 状态不变（`build_flag` 保持 false）
- LoadGraph 失败时 Om2ModelManager 不存入 executor，无残留资源
- Om2ModelExecutor 析构自动清理已分配资源
- GeRootModel 析构自动释放 buffer

## 性能

### 模型编译时长

| 阶段 | 影响评估 |
|------|---------|
| OptimizeStage1/2 | 无影响。OM2 模式复用现有图优化流程 |
| Build | 无影响。GeRootModel 构建流程不变 |
| **[新增] Om2PackageHelper 打包** | 新增开销：Codegen 生成 C++ 源码 + g++ 编译为 .so + ZIP 序列化到内存 buffer。Codegen 和编译耗时与离线一致；ZIP 序列化到内存（非磁盘）开销可忽略 |

### OM 大小和加载占用内存

- 在线场景不生成 OM 文件，不涉及 OM 大小问题
- 内存 buffer 与离线 OM2 文件大小相当（ZIP 结构一致）
- CompileGraph 阶段内存峰值增加：需持有 buffer，存入 GeRootModel
- LoadGraph 完成后 buffer 仍由 GeRootModel 持有，直到 GeRootModel 析构时释放
- LoadGraph 阶段 device 内存分配与离线 OM2 一致

### 执行性能

- 执行路径与离线 OM2 一致：`aclmdlRIExecuteAsync`
- 地址固定场景下无需每次执行前刷新 args，与离线 Model IO 刷新性能持平
- 不涉及流分配变更，不影响并发
- ModelExecutor 内部 OM2 路由开销可忽略（一次 bool 判断）

## 接口设计

### 新增/修改接口描述

**对外 API 无变更**。Session API（`ge_api.h`）不新增、不修改任何接口。

**内部接口说明：**

本设计不新增任何 Executor 接口方法。OM2 路由逻辑封装在 ModelExecutor 内部，复用现有调用路径。

| 接口 | 位置 | 说明 |
|------|------|------|
| `Om2ModelExecutor::Load` | `inc/framework/runtime/om2_model_executor.h` | 已有接口，接收 ModelData，内部走 ParseModel → CreateAndLoadModel |
| `Om2ModelExecutor::RunAsync` | `inc/framework/runtime/om2_model_executor.h` | 已有接口，异步执行推理 |
| `Om2ModelManager::LoadModel` | `runtime/om2/om2_model_manager.h` | **新增**，创建 Om2ModelExecutor 并加载，存入 model_map_ |
| `Om2ModelManager::RunModel` | `runtime/om2/om2_model_manager.h` | **新增**，从 model_map_ 取 executor 执行推理 |
| `Om2ModelManager::UnloadModel` | `runtime/om2/om2_model_manager.h` | **新增**，从 model_map_ 移除 executor 并清理 |

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
|------------|-------------|:-----------:|
| **接口说明** | 接口是否需要评审 | 否（内部接口） |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等 | 是 |
| **接口兼容** | 接口行为兼容性 | 是。未设置 `ge.om2BuildMode` 时走原有 DavinciModel 路径，行为不变 |
| **接口兼容** | 接口有无兼容性 | 是。OM2 模式为新增能力，不影响旧版本 |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | 是。OM2 模式仅适用于 CompileGraph + LoadGraph + ExecuteGraphWithStreamAsync 路径，不适用于 RunGraph/BuildGraph |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | 是。OM2 模式下调用 RunGraph 返回 UNSUPPORTED |

## 软件设计

### 关键数据结构

#### GraphNode —— 仅新增标志

```cpp
// 文件：base/graph/manager/graph_manager_utils.h

class GraphNode {
  // 现有成员全部不变...

  // [新增] 仅一个布尔标志
  bool is_om2_mode_ = false;

 public:
  // [新增] 访问方法
  bool IsOm2Mode() const { return is_om2_mode_; }
  void SetOm2Mode(bool mode) { is_om2_mode_ = mode; }
};
```

**与原设计对比**：
- ~~`om2_model_buffer_`~~ → 移入 GeRootModel
- ~~`om2_executor_`~~ → 移入 Om2ModelManager
- 保留 `is_om2_mode_`：GraphNode 的职责是记录"这个图是什么模式"

#### GeRootModel —— 新增 OM2 编译产物

```cpp
// 文件：base/graph/manager/ge_root_model.h（或等价位置）

class GeRootModel {
  // 现有成员：ge_model_, subgraph_map_ 等编译产物...

  // [新增] OM2 编译产物
  ge::ModelBufferData om2_model_buffer_;
  bool has_om2_buffer_ = false;  // 标识是否已生成 OM2 buffer

 public:
  // [新增] 访问方法
  bool HasOm2Buffer() const { return has_om2_buffer_; }
  void SetOm2ModelBuffer(ge::ModelBufferData buffer);
  ge::ModelBufferData &GetOm2ModelBuffer();
};
```

其中 `ge::ModelBufferData` 是已有类型，包含 `data`（`shared_ptr<uint8_t>`）和 `length`（`size_t`），与离线 OM2 文件加载使用同一类型。

**理由**：GeRootModel 已经是 OM1 编译产物的容器（GeModel、subgraph），OM2 的 buffer 自然归属此处。Fork 操作时随 GeRootModel 一起 Fork。

#### Om2ModelManager —— 新增单例

```cpp
// 文件：runtime/om2/om2_model_manager.h

class Om2ModelManager {
 public:
  static Om2ModelManager &GetInstance();

  // 创建 Om2ModelExecutor，调用 Load，存入 model_map_
  Status LoadModel(uint32_t model_id, ge::ModelData &model_data,
                   const Om2ModelLoadArg &load_arg, uint64_t session_id);

  // 从 model_map_ 取 executor 执行推理
  Status RunModel(uint32_t model_id, void *stream,
                  std::vector<gert::Tensor *> &inputs,
                  std::vector<gert::Tensor *> &outputs);

  // 从 model_map_ 移除 executor，自动 Cleanup
  Status UnloadModel(uint32_t model_id);

 private:
  Om2ModelManager() = default;
  ~Om2ModelManager() = default;

  std::mutex mutex_;
  std::map<uint32_t, std::shared_ptr<gert::Om2ModelExecutor>> model_map_;
};
```

**与 OM1 的 ModelManager 对称**：

| OM1 ModelManager | Om2ModelManager |
|-----------------|-----------------|
| `model_map_` → `shared_ptr<DavinciModel>` | `model_map_` → `shared_ptr<Om2ModelExecutor>` |
| `LoadModelOnline(model_id, ...)` | `LoadModel(model_id, ...)` |
| `ExecuteModel(model_id, ...)` | `RunModel(model_id, ...)` |
| `Unload(model_id)` | `UnloadModel(model_id)` |
| 单例 `ModelManager::GetInstance()` | 单例 `Om2ModelManager::GetInstance()` |

#### ModelExecutor —— 内部 OM2 路由（关键变更）

```cpp
// 文件：runtime/v1/graph/execute/model_executor.h

class ModelExecutor {
 public:
  // 现有公共方法签名全部不变

  // LoadGraph / RunGraph / UnloadGraph 内部增加 OM2 路由分支
  Status LoadGraph(const GeRootModelPtr &ge_root_model,
                   const GraphNodePtr &graph_node,
                   const aclrtStream stream);
  Status RunGraph(const GraphNodePtr &graph_node, uint32_t graph_id,
                  const std::vector<ge::Tensor> &inputs,
                  std::vector<ge::Tensor> &outputs);
  Status UnloadGraph(const GeRootModelPtr &ge_root_model, uint32_t graph_id);

 private:
  // [新增] OM2 路由辅助方法
  Status LoadOm2Graph(const GeRootModelPtr &ge_root_model,
                      const GraphNodePtr &graph_node,
                      const aclrtStream stream);
  Status RunOm2Graph(const GraphNodePtr &graph_node, uint32_t graph_id,
                     const aclrtStream stream,
                     const std::vector<ge::Tensor> &inputs,
                     std::vector<ge::Tensor> &outputs);
  Status UnloadOm2Graph(uint32_t graph_id);

  // [新增] graph_id → model_id 映射（用于 Run/Unload 时查找）
  std::map<uint32_t, uint32_t> om2_graph_to_model_map_;
  std::mutex om2_map_mutex_;
};
```

**GraphManager / InnerSession —— 完全不变**：

```cpp
// GraphManager 不变：仍然只持有 Executor *executor_
// InnerSession 不变：仍然只持有 ModelExecutor model_executor_
// 所有 OM2 路由逻辑封装在 ModelExecutor 内部
```

### 关键技术/算法

#### OM2 模式检测

通过 graph option 控制：

```cpp
// AddGraph 时设置
options["ge.om2BuildMode"] = "1";

// GraphManager::AddGraph 中解析
bool is_om2 = (options.count("ge.om2BuildMode") > 0 &&
               options.at("ge.om2BuildMode") == "1");
graph_node->SetOm2Mode(is_om2);
```

#### ModelExecutor 内部路由

```cpp
// runtime/v1/graph/execute/model_executor.cc

Status ModelExecutor::LoadGraph(const GeRootModelPtr &ge_root_model,
                                 const GraphNodePtr &graph_node,
                                 const aclrtStream stream) {
  if (graph_node->IsOm2Mode()) {
    return LoadOm2Graph(ge_root_model, graph_node, stream);
  }
  // 原有 OM1 路径不变
  return ModelLoad(ge_root_model, graph_node, stream);
}

Status ModelExecutor::LoadOm2Graph(const GeRootModelPtr &ge_root_model,
                                    const GraphNodePtr &graph_node,
                                    const aclrtStream stream) {
  // 1. 从 GeRootModel 取 OM2 buffer
  auto &buffer = ge_root_model->GetOm2ModelBuffer();
  ge::ModelData model_data{buffer.data.get(), buffer.length};

  // 2. 获取 model_id（来自 ge_root_model）
  uint32_t model_id = /* 从 ge_root_model 获取 */;
  uint32_t graph_id = graph_node->GetGraphId();

  // 3. 构造 LoadArg
  Om2ModelLoadArg load_arg{/* device_id, model_id, session_id_ */};

  // 4. 委托 Om2ModelManager 创建并存储
  Status ret = Om2ModelManager::GetInstance().LoadModel(model_id, model_data,
                                                         load_arg, session_id_);
  if (ret == SUCCESS) {
    // 记录 graph_id → model_id 映射
    std::lock_guard<std::mutex> lock(om2_map_mutex_);
    om2_graph_to_model_map_[graph_id] = model_id;
  }
  return ret;
}

Status ModelExecutor::RunGraphWithStream(const GraphNodePtr &graph_node,
                                          uint32_t graph_id,
                                          const aclrtStream stream,
                                          const std::vector<ge::Tensor> &inputs,
                                          std::vector<ge::Tensor> &outputs) {
  if (graph_node->IsOm2Mode()) {
    return RunOm2Graph(graph_node, graph_id, stream, inputs, outputs);
  }
  // 原有 OM1 路径不变
  return graph_executor_.ExecuteGraph(graph_id, /* ... */);
}

Status ModelExecutor::RunOm2Graph(const GraphNodePtr &graph_node,
                                   uint32_t graph_id,
                                   const aclrtStream stream,
                                   const std::vector<ge::Tensor> &inputs,
                                   std::vector<ge::Tensor> &outputs) {
  uint32_t model_id;
  {
    std::lock_guard<std::mutex> lock(om2_map_mutex_);
    auto it = om2_graph_to_model_map_.find(graph_id);
    if (it == om2_graph_to_model_map_.end()) {
      return GE_GRAPH_NOT_LOADED;
    }
    model_id = it->second;
  }
  return Om2ModelManager::GetInstance().RunModel(model_id, stream, inputs, outputs);
}

Status ModelExecutor::UnloadGraph(const GeRootModelPtr &ge_root_model,
                                   uint32_t graph_id) {
  auto graph_node = GetGraphNode(graph_id);
  if (graph_node != nullptr && graph_node->IsOm2Mode()) {
    return UnloadOm2Graph(graph_id);
  }
  // 原有 OM1 路径不变
  return UnloadModel(ge_root_model, graph_id);
}

Status ModelExecutor::UnloadOm2Graph(uint32_t graph_id) {
  uint32_t model_id;
  {
    std::lock_guard<std::mutex> lock(om2_map_mutex_);
    auto it = om2_graph_to_model_map_.find(graph_id);
    if (it == om2_graph_to_model_map_.end()) {
      return SUCCESS;  // 幂等卸载
    }
    model_id = it->second;
    om2_graph_to_model_map_.erase(it);
  }
  Om2ModelManager::GetInstance().UnloadModel(model_id);
  RemoveGraphNode(graph_id);
  return SUCCESS;
}
```

#### Om2ModelManager 实现

```cpp
// runtime/om2/om2_model_manager.cc

Om2ModelManager &Om2ModelManager::GetInstance() {
  static Om2ModelManager instance;
  return instance;
}

Status Om2ModelManager::LoadModel(uint32_t model_id, ModelData &model_data,
                                   const Om2ModelLoadArg &load_arg,
                                   uint64_t session_id) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (model_map_.count(model_id) > 0) {
    return GE_GRAPH_ALREADY_LOADED;
  }

  auto executor = std::make_shared<gert::Om2ModelExecutor>();
  Status ret = executor->Load(model_data, load_arg, session_id);
  if (ret != SUCCESS) {
    return ret;  // executor 未存入 map，析构自动清理
  }

  model_map_[model_id] = std::move(executor);
  return SUCCESS;
}

Status Om2ModelManager::RunModel(uint32_t model_id, void *stream,
                                  std::vector<gert::Tensor *> &inputs,
                                  std::vector<gert::Tensor *> &outputs) {
  std::shared_ptr<gert::Om2ModelExecutor> executor;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = model_map_.find(model_id);
    if (it == model_map_.end()) {
      return GE_GRAPH_NOT_LOADED;
    }
    executor = it->second;  // 拷贝 shared_ptr，持有引用防止并发卸载
  }
  return executor->RunAsync(stream, inputs, outputs);
}

Status Om2ModelManager::UnloadModel(uint32_t model_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = model_map_.find(model_id);
  if (it == model_map_.end()) {
    return SUCCESS;  // 幂等
  }
  model_map_.erase(it);  // shared_ptr 析构 → ~Om2ModelExecutor → Cleanup
  return SUCCESS;
}
```

#### 在线离线一致性

```cpp
// 离线路径（atc --mode=7）
Om2PackageHelper package_helper;
// is_offline_ 默认为 true
package_helper.SaveToOmModel(ge_model, output_file, model_buffer, ge_root_model);
// → 落盘为 .om2 文件

// 在线路径（Session API）
Om2PackageHelper package_helper;
package_helper.SetSaveMode(false);  // 在线模式
package_helper.SaveToOmModel(ge_model, "", model_buffer, ge_root_model);
// → 只产内存 buffer，不落盘

// 两条路径的打包内容完全一致，仅 is_offline_ 标志控制是否落盘
```

#### aarch64 本地编译适配

```cpp
// base/common/om2/codegen/om2_model_utils.cc

Status CompileGeneratedCppToSo(const SourceArtifacts &source,
                                const std::string &model_name,
                                SoArtifact &so,
                                bool is_cross_compile) {
  if (is_cross_compile) {
    return CrossCompileToSo(source, model_name, so);  // 现有 x86→aarch64
  } else {
    return NativeCompileToSo(source, model_name, so); // 新增 aarch64 本地
  }
}

Status NativeCompileToSo(const SourceArtifacts &source,
                          const std::string &model_name,
                          SoArtifact &so) {
  // g++ -std=c++17 -O2 -fPIC -shared -I<acl_inc> -lacl_rt *.cpp -o lib<name>_om2.so
  // 通过 uname -m 或编译宏检测当前平台
}
```

### 流程设计

#### CompileGraph 扩展

```cpp
// compiler/graph/manager/graph_manager.cc

Status GraphManager::CompileGraph(uint32_t graph_id, uint64_t session_id,
                                   const vector<ge::Tensor> &inputs) {
  GraphNodePtr graph_node = nullptr;
  GE_ASSERT_SUCCESS(GetGraphNode(graph_id, graph_node));

  if (graph_node->GetRunFlag()) {
    return GE_GRAPH_ALREADY_RUNNING;
  }
  if (graph_node->GetBuildFlag()) {
    return SUCCESS;  // 已编译，幂等返回
  }

  // 准备输入
  std::vector<GeTensor> ge_tensor_inputs;
  // ... 构造输入 tensors ...

  // 编译（现有流程）
  GeRootModelPtr ge_root_model = nullptr;
  GE_ASSERT_SUCCESS(PreRun(graph_node, ge_tensor_inputs, ge_root_model, session_id));

  // [新增] OM2 模式：直接调用 Om2PackageHelper 打包到内存 buffer
  if (graph_node->IsOm2Mode()) {
    GeModelPtr ge_model = /* 从 ge_root_model 获取主图 GeModel */;
    Om2PackageHelper package_helper;
    package_helper.SetSaveMode(false);  // 在线：只产内存 buffer，不落盘
    ModelBufferData model_buffer;
    GE_ASSERT_SUCCESS(package_helper.SaveToOmModel(ge_model, "", model_buffer, ge_root_model));
    ge_root_model->SetOm2ModelBuffer(std::move(model_buffer));  // 存入 GeRootModel
  }

  graph_node->SetBuildFlag(true);
  return SUCCESS;
}
```

#### InnerLoadGraph 扩展

```cpp
// compiler/graph/manager/graph_manager.cc —— 完全不变！
Status GraphManager::InnerLoadGraph(const GeRootModelPtr &ge_root_model,
                                     const GraphNodePtr &graph_node,
                                     const aclrtStream stream) {
  // 与 OM1 完全相同的调用，路由在 ModelExecutor 内部完成
  return executor_->LoadGraph(ge_root_model, graph_node, stream);
}
```

#### ExecuteGraphWithStreamAsync 扩展

```cpp
// compiler/graph/manager/graph_manager.cc —— 完全不变！
Status GraphManager::ExecuteGraphWithStreamAsync(...) {
  // ... 参数校验 ...
  // 与 OM1 完全相同的调用，路由在 ModelExecutor 内部完成
  return executor_->ExecuteGraphWithStream(graph_id, session_id, stream, inputs, outputs);
}
```

### 对子模块的修改

| 子模块 | 修改内容 | 是否涉及主流程 |
|--------|---------|:-------------:|
| `compiler/graph/manager/graph_manager.cc` | CompileGraph OM2 分支调用 Om2PackageHelper，buffer 存入 ge_root_model | 是 |
| `base/graph/manager/graph_manager_utils.h` | GraphNode 仅新增 `is_om2_mode_` 标志 | 否（仅数据结构） |
| `base/graph/manager/ge_root_model.h` | 新增 `om2_model_buffer_` 编译产物字段 | 否（仅数据结构） |
| `runtime/v1/graph/execute/model_executor.h` | 新增 `LoadOm2Graph`、`RunOm2Graph`、`UnloadOm2Graph` 私有方法声明 | 否（仅声明） |
| `runtime/v1/graph/execute/model_executor.cc` | LoadGraph/RunGraph/UnloadGraph 内部增加 OM2 路由分支及实现 | 是 |
| `runtime/om2/om2_model_manager.h` | **新增** Om2ModelManager 单例类声明 | 否（新增文件） |
| `runtime/om2/om2_model_manager.cc` | **新增** Om2ModelManager 实现 | 否（新增文件） |
| `base/common/om2/codegen/om2_model_utils.h` | CompileGeneratedCppToSo 增加 is_cross_compile 参数；新增 NativeCompileToSo 声明 | 否（编译工具方法） |
| `base/common/om2/codegen/om2_model_utils.cc` | 实现 NativeCompileToSo（aarch64 本地编译） | 否（编译工具方法） |

**不需要修改的文件**：
- ~~`compiler/graph/manager/graph_manager.h`~~：GraphManager 无需新增 executor 指针
- ~~`api/session/session/inner_session.h`~~：InnerSession 无需任何改动
- ~~`api/session/session/inner_session.cc`~~：初始化流程不变
- ~~`compiler/graph/manager/model_executor.h/cc`~~（compiler 层）：不需要 OM2 包装方法
- ~~`inc/framework/runtime/om2_model_executor.h`~~：不再需要 LoadOnline 方法声明
- ~~`runtime/om2/om2_model_executor.cc`~~：完全复用现有 Load/RunAsync，无需修改

### 修改文件清单

| 文件路径 | 修改类型 | 修改内容 |
|---------|---------|---------|
| `base/graph/manager/graph_manager_utils.h` | 修改 | GraphNode 新增 `is_om2_mode_` 字段及 IsOm2Mode/SetOm2Mode 方法 |
| `base/graph/manager/ge_root_model.h` | 修改 | 新增 `om2_model_buffer_`、`has_om2_buffer_` 字段及访问方法 |
| `compiler/graph/manager/graph_manager.cc` | 修改 | CompileGraph OM2 分支：调用 Om2PackageHelper，buffer 存入 ge_root_model |
| `runtime/v1/graph/execute/model_executor.h` | 修改 | 新增 LoadOm2Graph/RunOm2Graph/UnloadOm2Graph 私有方法声明；新增 om2_graph_to_model_map_ 成员 |
| `runtime/v1/graph/execute/model_executor.cc` | 修改 | LoadGraph/RunGraphWithStream/UnloadGraph 内部增加 OM2 路由分支及实现 |
| `runtime/om2/om2_model_manager.h` | **新增** | Om2ModelManager 单例类声明 |
| `runtime/om2/om2_model_manager.cc` | **新增** | Om2ModelManager 实现：LoadModel/RunModel/UnloadModel |
| `base/common/om2/codegen/om2_model_utils.h` | 修改 | CompileGeneratedCppToSo 增加 is_cross_compile 参数；新增 NativeCompileToSo 声明 |
| `base/common/om2/codegen/om2_model_utils.cc` | 修改 | 实现 NativeCompileToSo（aarch64 本地编译） |

### 错误处理

#### 系统错误

| 错误场景 | 处理方式 |
|---------|---------|
| aarch64 g++ 不存在 | CompileGeneratedCppToSo 失败，CompileGraph 透传错误，日志提示安装编译工具链 |
| C++ 编译失败 | Om2CodegenAndCompile 失败，CompileGraph 透传错误 |
| 内存 buffer 异常 | Om2ModelManager::LoadModel → executor->Load → ParseModel 校验 ZIP 结构，失败返回错误；executor 不存入 map，无残留 |
| device 内存分配失败 | PrepareWorkPtr 返回 `GE_MEMORY_NOT_ENOUGH`，LoadModel 不存入 map |
| 内核注册失败 | CreateAndLoadModel 返回错误，Load 透传 |
| task 下沉失败 | LoadModel 返回错误，Load 透传 |

#### 接口错误

| 错误码 | 触发条件 | 说明 |
|--------|---------|------|
| `GE_OM2_DYNAMIC_SHAPE_NOT_SUPPORTED` | OM2 模式下图包含动态维度 | Om2PackageHelper 内部校验，CompileGraph 透传 |
| `GE_GRAPH_ALREADY_LOADED` | 已加载的图重复 LoadGraph | Om2ModelManager::LoadModel 检查 model_map_ 返回 |
| `GE_GRAPH_NOT_LOADED` | 未加载的图执行 RunGraph | ModelExecutor::RunOm2Graph 检查 om2_graph_to_model_map_ 返回 |
| `UNSUPPORTED` | OM2 模式下调用内存管理接口（SetGraphConstMemoryBase 等） | OM2 .so 内部固化内存布局，外部内存管理不兼容 |

## 安全检查

### 编码军规

| 检查项 | 涉及情况 |
|--------|---------|
| 资源生命周期管理 | 涉及。GeRootModel 持有 om2_model_buffer_，随析构自动释放；Om2ModelExecutor 由 Om2ModelManager 单例管理，UnloadModel 时通过 shared_ptr 自动触发 Cleanup。两者生命周期独立，无析构顺序依赖 |
| 是否创建新线程 | 不涉及。本方案不创建新线程 |

### 编码检查项

| **检查项** | **检查项说明** | **是否涉及** |
|------------|---------------|:-----------:|
| 是否涉及资源生命周期管理 | GeRootModel 持有 buffer（编译产物），Om2ModelManager 持有 executor（运行时资源），各自析构自动清理。比原设计更简洁——无需在 GraphNode 中管理析构顺序 | 是 |
| 是否创建新线程 | 不涉及 | 否 |

## 兼容性检查

| 检查项 | 结论 |
|--------|------|
| 老 OM 在新版本下执行 | 不受影响。未设置 `ge.om2BuildMode` 时走原有 DavinciModel 路径 |
| 新 OM 在老版本下执行 | 不涉及。本方案不产生新的 OM 文件格式 |
| ACL Model API 兼容性 | 不受影响。本方案仅影响 Session API 路径 |

## 特性交叉分析

详见 [cross_feature_check.md](../../zh/design/cross_feature_check.md)

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | ✅ 适用 | 本方案核心场景。CompileGraph 调用 Om2PackageHelper 打包静态图到内存 buffer，LoadGraph 通过 ModelExecutor 路由到 Om2ModelManager 加载。走 `runtime/om2` 路径，不涉及 DavinciModel |
| 动态 Shape | ❌ 不适用 | 本期仅支持静态 shape。Om2PackageHelper::SaveToOmModel 内部已有动态 shape 校验，若包含动态维度返回错误 |
| 动态 Shape 静态子图（图拆分） | ❌ 不适用 | 图拆分后的静态子图走 DavinciModelKernel（v2→v1），本方案不涉及 v2 路径 |
| 离线场景（atc 编译） | ❌ 不受影响 | 离线 OM2 通过 atc --mode=7 生成 .om2 文件，完全不经过 Session API。本方案的在线路径复用 Om2PackageHelper，不影响离线路径 |
| 在线场景（框架适配） | ⚠ 需兼容 | 上层框架通过 Session API 调用。需确保：(1) 未设置 OM2 选项时走原有 DavinciModel 路径；(2) V1/V2 全部执行接口通过统一路由支持 OM2 |
| OM1/OM2 混合 Session | ✅ 适用 | 同一个 Session 可同时包含 OM1 和 OM2 的图。ModelExecutor 内部按 graph_node->IsOm2Mode() 逐图路由，互不干扰 |

### 关键约束文档交叉检查

| 约束文档 | 检查结论 |
|---------|---------|
| `known_shape_runtime.md` | 静态 shape 执行约束：本方案 OM2 执行器与 DavinciModel 独立运行，不影响 DavinciModel 的已知约束 |
| `memory-constraints.md` | 内存复用约束：OM2 .so 内部已固化内存布局（偏移量），与 GE 编译期的内存规划一致 |
| `rt2_runtime.md` | RT2 动态 shape 约束：不涉及 |
| `graph_split.md` | 图拆分约束：不涉及图拆分路径 |

## DT 设计

### 测试边界

- **测试入口**：`ge::Session` API（AddGraph、CompileGraph、LoadGraph、ExecuteGraphWithStreamAsync）
- **测试出口**：推理输出数值与 DavinciModel 路径对比、资源正确释放
- **打桩模块**：GeModel（Mock kernel_store 和 weights）、Om2PackageHelper（Mock 打包过程）、Om2ModelManager（Mock 加载过程）

### 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
|:-----------:|---------------|-------------|:-----------:|
| **功能** | CompileGraph OM2 模式产出 buffer 存入 GeRootModel | 单算子图，验证 ge_root_model->HasOm2Buffer() && buffer 非空且为合法 ZIP 结构 | UT |
| **功能** | ModelExecutor::LoadGraph OM2 分支路由到 Om2ModelManager | Mock Om2ModelManager::LoadModel，验证调用和参数传递 | UT |
| **功能** | ModelExecutor::RunGraph OM2 分支路由到 Om2ModelManager | Mock Om2ModelManager::RunModel，验证 model_id 查找正确 | UT |
| **功能** | GraphNode IsOm2Mode 标志 | 设置/不设置 om2BuildMode，验证 IsOm2Mode() | UT |
| **功能** | 端到端静态推理 | AddGraph→Compile→Load→Execute×N，验证输出正确 | ST |
| **功能** | 多模型并发 | Session 中 Add 多个 Graph（OM1+OM2 混合），各自 Compile/Load/Execute | ST |
| **功能** | 编译失败恢复 | CompileGraph 失败后检查 GraphNode 和 GeRootModel 状态 | UT |
| **功能** | LoadGraph 失败恢复 | LoadModel 失败后检查 Om2ModelManager::model_map_ 无残留 | UT |
| **功能** | UnloadGraph 幂等性 | 重复 UnloadGraph 不报错 | UT |
| **性能** | CompileGraph 耗时对比 | OM1 vs OM2 模式 CompileGraph 耗时 | ST |
| **性能** | LoadGraph 耗时对比 | OM1 DavinciModel::Init vs OM2 Load 耗时 | ST |
| **精度** | 推理数值一致性 | OM2 输出与 DavinciModel 输出逐元素比对 | ST |
| **兼容性** | 未设置 OM2 选项时行为不变 | 回归现有 Session API 测试用例 | ST |
| **特性交叉** | OM2 模式下调用 RunGraph | 验证返回 UNSUPPORTED | UT |

## 验收标准

1. `ge::Session` API 不新增、不修改任何接口
2. 通过 graph option `ge.om2BuildMode=1` 启用 OM2 模式后，CompileGraph→LoadGraph→ExecuteGraphWithStreamAsync 端到端推理输出正确
3. 未设置 OM2 选项时，所有现有行为不变（回归测试通过）
4. CompileGraph 失败时 GraphNode 和 GeRootModel 状态干净，无资源泄漏
5. LoadGraph 失败时 Om2ModelManager 的 model_map_ 无残留 executor
6. **GraphNode 不持有 Om2ModelExecutor 或 om2_model_buffer**（架构对齐 OM1 的核心验收项）
7. **GraphManager 和 InnerSession 无需任何改动**（OM2 路由封装在 ModelExecutor 内部）
8. Om2ModelManager 单例管理所有 Om2ModelExecutor 实例，与 OM1 的 ModelManager 模式对称
9. aarch64 设备上本地编译 `.so` 成功
10. OM2 在线执行推理结果与 OM1 DavinciModel 路径数值一致
11. 在线和离线的 codegen 打包内容完全一致（仅 `is_offline_` 标志不同）
12. 同一 Session 可同时包含 OM1 和 OM2 的图，各自互不干扰
