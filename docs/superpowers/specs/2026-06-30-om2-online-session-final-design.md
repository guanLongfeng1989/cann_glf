# GE Session API 支持 OM2 在线编译执行设计

# 简介

## 目的

本文档描述 GE Session API（`AddGraph → CompileGraph → LoadGraph → ExecuteGraphWithStreamAsync`）支持 OM2 在线编译执行的软件设计。面向 GE 开发者和上层框架集成工程师，说明如何在现有 Session 管线上引入 OM2 编译执行能力。

## 范围

本文档覆盖以下范围：

**包含：**
- CompileGraph 阶段追加 OM2 打包步骤
- BuildGraph 阶段追加 OM2 打包步骤（复用共享方法）
- LoadGraph 阶段新增 OM2 在线加载路径
- ExecuteGraphWithStreamAsync 阶段新增 OM2 执行路径
- aarch64 本地编译支持
- Om2ModelManager 单例管理 OM2 执行器
- Om2ModelData 统一中间数据结构

**不包含：**
- 动态 Shape 场景
- 地址刷新（FM 刷新）
- 离线 ATC 编译路径（不受影响）
- 外置权重（FileConstant）场景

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

**核心组件角色说明：**

| 组件 | 职责 | 阶段 | 备注 |
|------|------|------|------|
| **InnerSession** | 会话管理 | 全局 | 对外 API 入口，无需感知 OM2 |
| **GraphManager** | 图生命周期管理 | 全局 | 调用 ModelExecutor 执行操作 |
| **ModelExecutor** | 路由分发中心 | 执行期 | 根据 `IsOm2Mode()` 分发请求 |
| **GraphNode** | 图元数据 + 标志 | 全局 | 持有 `is_om2_mode_` 标志 |
| **GeRootModel** | 编译产物存储 | 编译期 | OM1: GeModel; OM2: Om2ModelData |
| **GraphLoader** | OM1 图加载器 | 执行期 | 加载 DavinciModel |
| **ModelManager** | OM1 单例管理 | 执行期 | 管理 DavinciModel 实例 |
| **Om2ModelManager** | OM2 单例管理 | 执行期 | **新增**，管理 Om2ModelExecutor |
| **Om2ModelExecutor** | OM2 执行器 | 执行期 | 加载 .so 并执行推理 |
| **Om2PackageHelper** | OM2 打包工具 | 编译期 | 构建 Om2ModelData 直接数据结构 |

## 软件功能

本设计在现有 Session 管线上实现以下功能：

1. **在线编译为 OM2**：CompileGraph 阶段在图编译完成后，调用 Om2PackageHelper::BuildOm2ModelData() 将模型编译产物直接构建为 Om2ModelData 结构体
2. **在线加载 OM2**：LoadGraph 阶段 ModelExecutor 检测 OM2 模式，通过 Om2ModelManager 单例创建并加载 Om2ModelExecutor，直接从 Om2ModelData 加载
3. **在线执行 OM2**：ExecuteGraphWithStreamAsync 阶段 ModelExecutor 路由到 Om2ModelManager 执行推理
4. **在线卸载 OM2**：UnloadGraph/RemoveGraph 阶段 ModelExecutor 路由到 Om2ModelManager 卸载对应执行器
5. **aarch64 本地编译**：支持在 aarch64 设备上直接编译生成 `.so`，无需交叉编译
6. **OM1/OM2 混合 Session**：同一 Session 可同时包含 OM1 和 OM2 的图，互不干扰

## 设计约束

1. **对外 API 零变更**：Session API（`ge_api.h`）不新增、不修改任何接口。OM2 模式通过 graph option 控制
2. **仅静态 Shape**：与当前 OM2 已有能力对齐，不支持动态维度
3. **地址固定**：在线场景输入输出地址在模型生命周期内不变，不引入地址刷新机制
4. **同设备编译执行**：编译和执行在同一台 aarch64 设备上完成，设备上需有 C++ 编译工具链
5. **不落盘**：在线场景不需要生成 `.om2` ZIP 文件，数据以 Om2ModelData 结构体存储在内存中
6. **架构对齐 OM1**：OM2 执行器通过 Om2ModelManager 单例管理，与 OM1 的 ModelManager 对称；GraphNode 不持有执行器
7. **Om2ModelData 为统一中间表示**：所有 OM2 路径（在线编译、离线打包、在线加载、离线加载）统一围绕 Om2ModelData 运作，ZIP 降级为离线场景的序列化层

## 假设和依赖关系

| 依赖项 | 说明 |
|--------|------|
| aarch64 编译工具链 | 设备上需安装 g++（支持 C++17）用于编译生成的 C++ 代码 |
| ACL Runtime 头文件 | 生成的 `.so` 链接 `-lacl_rt`，编译时需要 ACL 头文件路径 |
| Om2PackageHelper | 复用 `base/common/helper/om2_package_helper.cc` 的打包能力 |
| Om2ModelExecutor | 复用 `runtime/om2/om2_model_executor.cc` 的加载执行能力 |
| ModelExecutor | 扩展现有 `runtime/v1/graph/execute/model_executor.cc` 增加 OM2 路由 |

# 特性：OM2 在线编译执行

## 整体介绍

在线场景中，GE Session API 支持 OM1 和 OM2 两种执行模式。OM2 模式通过 graph option `ge.om2BuildMode=1` 启用，对外 API 零变更。ModelExecutor 内部按 `IsOm2Mode()` 路由到 OM2 路径，与 OM1 的 DavinciModel 路径完全独立。

核心设计原则：
1. **GraphNode 保持干净**：只存元数据和状态标志，不存执行器和编译产物
2. **ModelExecutor 内部路由**：OM2 路由逻辑封装在 ModelExecutor 内部，GraphManager 和 InnerSession 无需任何改动
3. **Om2ModelManager 单例**：与 OM1 的 ModelManager 对称，集中管理 Om2ModelExecutor 实例
4. **编译产物归 GeRootModel**：Om2ModelData 与 OM1 的 GeModel/subgraph 同级，都是编译结果

## 功能需求

### 编译阶段 OM2 打包

#### 1. 介绍

在 `GraphManager::CompileGraph` 的 Build 完成后，对标记为 OM2 模式的 GraphNode 调用 `Om2PackageHelper::BuildOm2ModelData()` 直接构建 Om2ModelData 结构体。在线场景不经过 ZIP 序列化，直接以结构体形式存储在 GeRootModel 中。

#### 2. 输入

- **GeRootModel**：Build 阶段产出
- **GeModel**：包含计算图、task 序列、内核二进制、权重等
- **Graph ATTR**：内存大小、资源计数等

#### 3. 处理

```
CompileGraph 中 OM2 分支：
│
├── Om2PackageHelper package_helper;
│
├── auto model_data = std::make_shared<Om2ModelData>();
│   package_helper.BuildOm2ModelData(ge_model, *model_data, ge_root_model);
│   │
│   ├── 1. Codegen + 编译
│   │   Om2Codegen::Om2CodegenAndCompile() → 源码 + .so
│   │   → 分离源码和 .so 到 codegen_output
│   │
│   ├── 2. 权重（拷贝，独立持有，避免 GeModel 释放后悬垂指针）
│   │   → weight_data.assign(ge_model 权重)
│   │
│   ├── 3. 内核二进制（直接拷贝）
│   │   → kernel_binaries 从 tbe_kernel_store / cust_aicpu_kernel_store 提取
│   │
│   ├── 4. 模型元数据（直接构建结构体，不走 JSON）
│   │   → model_meta 从 GeModel 图结构直接填充
│   │
│   ├── 5. Constants 配置（直接构建结构体）
│   │   → constants_config 直接构建
│   │
│   ├── 6. Debug 信息
│   │   → debug_info 生成
│   │
│   └── 7. Manifest
│       → manifest 构建
│
└── ge_root_model->SetOm2ModelData(std::move(model_data));
```

**错误处理**：BuildOm2ModelData 中任何步骤失败，CompileGraph 透传错误，GraphNode 的 `build_flag` 保持 false，GeRootModel 无残留。动态 Shape 场景由 BuildOm2ModelData 内部校验返回 `GE_OM2_DYNAMIC_SHAPE_NOT_SUPPORTED`。

#### 4. 输出

- `shared_ptr<Om2ModelData>`：存入 GeRootModel，包含完整的 OM2 编译产物
- 若编译失败，GraphNode 的 `build_flag` 保持 false，无残留资源

### 加载阶段 OM2 在线加载

#### 1. 介绍

LoadGraph 时 GraphManager 调用 `executor_->LoadGraph()`（与 OM1 调用完全一致），ModelExecutor 内部检测 GraphNode 是否为 OM2 模式，若是则路由到 `LoadOm2Graph`，从 GeRootModel 取 Om2ModelData，委托 Om2ModelManager 单例创建并加载 Om2ModelExecutor。

#### 2. 输入

- `Om2ModelData`：CompileGraph 阶段产出，存入 GeRootModel 的直接数据结构
- `Om2ModelLoadArg`：包含 device_id、model_id、session_id 等加载参数

#### 3. 处理

```
ModelExecutor::LoadGraph 内部：
│
├── if (graph_node->IsOm2Mode())
│   └── LoadOm2Graph(ge_root_model, graph_node, stream)
│       │
│       ├── 从 GeRootModel 获取 Om2ModelData
│       │
│       ├── 构造 Om2ModelLoadArg（device_id, model_id, session_id）
│       │
│       └── Om2ModelManager::GetInstance().LoadModel(model_id, model_data, load_arg, session_id)
│           │
│           ├── 检查 model_map_ 中是否已存在（重复加载返回 GE_GRAPH_ALREADY_LOADED）
│           │
│           ├── 创建 Om2ModelExecutor
│           │
│           ├── executor->Load(model_data, load_arg, session_id)
│           │   │
│           │   ├── LoadModelMeta()         ← 直接使用 model_meta（已解析结构体）
│           │   ├── 直接使用 weight_data    ← 无 ZIP 解压
│           │   ├── BuildKernelBinInfo()    ← 直接使用 kernel_binaries
│           │   ├── LoadSoFromBuffer()      ← .so 字节 → memfd → dlopen
│           │   ├── ResolveSymbols()        ← dlsym 获取函数指针
│           │   └── CreateAndLoadModel()
│           │       ├── PrepareWorkPtr()    → 分配 device 工作内存
│           │       ├── PrepareConstants()  → 权重 H2D，构造 constants[]
│           │       ├── create_func(...)    → Om2Model 构造 + InitResources + RegisterKernels
│           │       └── load_func()         → 所有 task 下沉
│           │
│           └── 存入 model_map_[model_id]
│
└── else: 原有 OM1 路径（ModelLoad → GraphLoader → ModelManager → DavinciModel）
```

**错误处理**：LoadGraph 失败时 Om2ModelManager 不存入 executor（executor 未进入 map，shared_ptr 析构自动清理），无残留资源，Graph 可重试。

#### 4. 输出

- Om2ModelExecutor 实例存入 Om2ModelManager 的 model_map_
- `load_flag` 置为 true
- 若加载失败，Om2ModelManager 的 model_map_ 无残留 executor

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
│       ├── 从 om2_graph_to_model_map_ 查找 model_id
│       │   （未找到返回 GE_GRAPH_NOT_LOADED）
│       │
│       └── Om2ModelManager::GetInstance().RunModel(model_id, stream, inputs, outputs)
│           │
│           ├── 从 model_map_ 获取 Om2ModelExecutor
│           │   （拷贝 shared_ptr，持有引用防止并发卸载）
│           └── executor->RunAsync(stream, inputs, outputs)
│               ├── 校验 input_count/output_count 与 model_meta 一致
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

UnloadGraph/RemoveGraph 时 ModelExecutor 内部检测 OM2 模式，委托 Om2ModelManager 卸载对应 model_id 的执行器。支持幂等卸载。

#### 2. 处理

```
ModelExecutor::UnloadGraph 内部：
│
├── if (graph_node->IsOm2Mode())
│   ├── 从 om2_graph_to_model_map_ 查找 model_id
│   │   （未找到返回 SUCCESS，幂等）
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

各组件的生命周期与职责边界清晰分离：

| 组件 | 持有资源 | 生命周期 |
|------|---------|---------|
| GraphNode | `is_om2_mode_` 标志 | Session 级（AddGraph → RemoveGraph） |
| GeRootModel | `om2_model_data_`（shared_ptr） | 编译产物，随 GeRootModel 析构释放 |
| Om2ModelManager | Om2ModelExecutor 实例 | 全局单例，UnloadModel 时移除 |
| Om2ModelExecutor | .so handle, device 内存, model handle | 存入 model_map_ 至 UnloadModel |

```
GraphNode 析构:
  无 OM2 相关资源（干净，与原设计一致）

GeRootModel 析构:
  om2_model_data_.reset();     // shared_ptr 释放，自动清理 Om2ModelData 所有成员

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

**析构顺序保证**：Om2ModelExecutor 在 Load 阶段已将所有需要的数据（权重、内核二进制、.so 字节）拷贝到内部结构中，运行时不依赖 Om2ModelData 原始数据。因此 GeRootModel 的 Om2ModelData 释放与 executor 销毁无依赖关系——即使 GeRootModel 先析构，Om2ModelExecutor 仍可正常执行和卸载。

## 非功能需求

### 可维护性

- **OM2 路由逻辑集中在 ModelExecutor**：一处路由，三个入口（Load/Run/Unload），易于理解和维护
- **Om2ModelManager 与 ModelManager 对称**：相同的管理模式（单例 + map），GE 开发者无学习成本
- **GraphNode 保持干净**：不增加认知负担，Fork 操作无需处理 OM2 字段
- **GeRootModel 持有 Om2ModelData**：编译产物集中管理，Fork 时随 GeRootModel 一起 Fork
- **Om2ModelData 为统一中间表示**：在线和离线共享 BuildOm2ModelData 方法，一处维护
- **Om2ModelExecutor 只有一个核心 Load 入口**：接受 Om2ModelData，旧接口为兼容包装

### 可测试性

- 可通过 graph option 切换 OM2/OM1 模式，便于 A/B 对比测试
- Om2ModelExecutor 的离线 UT 已覆盖 Load/RunAsync 核心路径
- Om2ModelManager 可独立测试（Mock Om2ModelExecutor::Load）
- ModelExecutor 的 OM2 路由可通过设置 `is_om2_mode_` 标志测试分支选择
- 可独立验证 BuildOm2ModelData 产出的 Om2ModelData 是否完整正确

### 可移植性

- 生成的 `.so` 仅链接 `-lacl_rt`，无其他 GE 库依赖
- aarch64 本地编译，不涉及交叉编译工具链

### 可靠性

- CompileGraph 失败时 GraphNode 状态不变（`build_flag` 保持 false）
- LoadGraph 失败时 Om2ModelManager 不存入 executor，无残留资源
- Om2ModelExecutor 析构自动清理已分配资源
- GeRootModel 析构自动释放 Om2ModelData

### 平台化要求

GE 是 onetrack 部件，本特性不涉及芯片区分。OM2 在线编译执行仅在 aarch64 设备上可用（需有 g++ 编译工具链），x86 设备上不会启用 OM2 在线模式（通过 `ge.om2BuildMode` 选项控制，不设则走 OM1 路径）。aarch64 本地编译依赖设备上已安装的 g++ 和 ACL Runtime 头文件。

### 特性交叉分析

详见 [cross_feature_check.md](../../zh/design/cross_feature_check.md)

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | ✅ 适用 | 本方案核心场景。CompileGraph 调用 BuildOm2ModelData 打包静态图到 Om2ModelData，LoadGraph 通过 ModelExecutor 路由到 Om2ModelManager 加载。走 `runtime/om2` 路径，不涉及 DavinciModel |
| 动态 Shape | ❌ 不适用 | 本期仅支持静态 shape。BuildOm2ModelData 内部已有动态 shape 校验，若包含动态维度返回 `GE_OM2_DYNAMIC_SHAPE_NOT_SUPPORTED` |
| 动态 Shape 静态子图（图拆分） | ❌ 不适用 | 图拆分后的静态子图走 DavinciModelKernel（v2→v1），本方案不涉及 v2 路径。OM2 在线模式不走图拆分 |
| 离线场景（atc 编译） | ❌ 不受影响 | 离线 OM2 通过 atc --mode=7 生成 .om2 文件，完全不经过 Session API。本方案的 SaveToOmModel 内部复用 BuildOm2ModelData + Om2ZipSerializer，产出的 .om2 文件格式完全一致 |
| 在线场景（框架适配） | ⚠ 需兼容 | 上层框架通过 Session API 调用。需确保：(1) 未设置 OM2 选项时走原有 DavinciModel 路径；(2) V1/V2 全部执行接口通过统一路由支持 OM2 |
| OM1/OM2 混合 Session | ✅ 适用 | 同一 Session 可同时包含 OM1 和 OM2 的图。ModelExecutor 内部按 graph_node->IsOm2Mode() 逐图路由，互不干扰 |

**关键约束文档交叉检查**：

| 约束文档 | 检查结论 |
|---------|---------|
| `known_shape_runtime.md` | 静态 shape 执行约束：本方案 OM2 执行器与 DavinciModel 独立运行，不影响 DavinciModel 的已知约束。OM2 路径通过 Om2ModelExecutor 的 `aclmdlRIExecuteAsync` 下发，与 DavinciModel 的 task 下发机制独立 |
| `memory-constraints.md` | 内存复用约束：OM2 .so 内部已固化内存布局（偏移量），与 GE 编译期的内存规划一致。OM2 模式下不支持外部内存管理接口（SetGraphConstMemoryBase 等），返回 UNSUPPORTED |
| `rt2_runtime.md` | RT2 动态 shape 约束：不涉及，本方案仅支持静态 shape |
| `graph_split.md` | 图拆分约束：不涉及图拆分路径，OM2 在线模式不走图拆分 |

## 性能

### 模型编译时长

| 阶段 | 影响评估 |
|------|---------|
| OptimizeStage1/2 | 无影响。OM2 模式复用现有图优化流程 |
| Build | 无影响。GeRootModel 构建流程不变 |
| **BuildOm2ModelData** | 新增开销：Codegen 生成 C++ 源码 + g++ 编译为 .so + 直接赋值/拷贝到 Om2ModelData 字段。相比 ZIP 方式消除了 JSON 序列化和 ZIP 压缩开销 |

### OM 大小和加载占用内存

- 在线场景不生成 OM 文件，不涉及 OM 大小问题
- Om2ModelData 内存占用与离线 OM2 文件大小相当（.so 字节 + 权重 + 内核二进制 + 元数据）
- CompileGraph 阶段内存峰值增加：需持有 Om2ModelData，存入 GeRootModel
- LoadGraph 完成后 Om2ModelData 仍由 GeRootModel 持有，直到 GeRootModel 析构时释放
- LoadGraph 阶段 device 内存分配与离线 OM2 一致（工作内存 + 权重 H2D）

### 执行性能

- 执行路径与离线 OM2 一致：`aclmdlRIExecuteAsync`
- 地址固定场景下无需每次执行前刷新 args，与离线 Model IO 刷新性能持平
- 不涉及流分配变更，不影响并发
- ModelExecutor 内部 OM2 路由开销可忽略（一次 bool 判断）
- 相比 ZIP buffer 方式，加载阶段消除了 ZIP 解压、JSON 反序列化、临时 buffer 分配等开销

## 接口设计

### 新增/修改接口描述

**对外 API 无变更**。Session API（`ge_api.h`）不新增、不修改任何接口。

**V1/V2 统一路由机制**：V1 API（`ge::Tensor`）与 V2 API（`gert::Tensor`）的执行类接口共享同一条 OM2 路由。V1 接口通过现有 `TensorTransUtils::AsTensorsView()`（零拷贝视图）转换为 `gert::Tensor` 后自动进入 OM2 路由。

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
| `BuildGraph(graph_id, inputs)` | V1（InputTensorInfo） | 需适配 | `StartForRunGraph` 中 PreRun 后追加 OM2 打包，紧接 `InnerLoadGraph` |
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
| `RunGraphWithStreamAsync(graph_id, stream, inputs, outputs)` | V1（ge::Tensor） | 自动覆盖 | V1 通过 `TensorAdapter::AsGeTensorShared`（共享引用，非拷贝）转 `GeTensor` 后进入路由 |
| `RunGraphWithStreamAsync(graph_id, stream, inputs, outputs)` | V2（gert::Tensor） | 自动覆盖 | 同 RunGraph 路由机制 |
| `ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs)` | V1（gert::Tensor） | 需适配 | `ModelExecutor::ExecuteGraphWithStream` 内部按 `IsOm2Mode()` 路由 |
| `ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs)` | V2（gert::Tensor） | 需适配 | 同上 |
| `RunGraphAsync(graph_id, inputs, callback)` | V1（ge::Tensor） | 自动覆盖 | V1 通过 `TensorTransUtils` 转换后路由到 V2 路径 |
| `RunGraphAsync(graph_id, inputs, callback)` | V2（gert::Tensor） | 自动覆盖 | `GraphManager::RunGraphAsync` → `ModelExecutor` → OM2 路由 |

#### 查询/调试接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `GetCompiledGraphSummary(graph_id)` | V1+V2 | 无需改动 | 纯编译阶段产物，不涉及执行器 |
| `GetCompiledModel(graph_id, model_buffer)` | V2 | 需适配 | OM2 模式下从 `GeRootModel::om2_model_data_` 返回 |
| `IsGraphNeedRebuild(graph_id)` | V1+V2 | 无需改动 | 基于 GraphNode 标志判断，与 OM2 无关 |
| `GraphDebugJSONPrint(graph_id, flags, json_result)` | V1+V2 | 不支持 | 维测能力，依赖 kernel 下发时缓存，OM2 暂不支持 |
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
| `ForkGraph(origin, forked)` | InnerSession | 需适配 | OM2 标志需正确复制；`GeRootModel::om2_model_data_` 通过 shared_ptr 浅拷贝（Fork 后多个 GeRootModel 共享同一 Om2ModelData，只读场景安全） |
| `PaRemapped(va, new_pa, len)` | V1+V2 | 需评估 | PA 重映射，OM2 .so 内部固化内存布局，需确认 OM2 模式下是否触发此接口。本期暂不支持，若上层框架调用返回 UNSUPPORTED |

#### 变量/回调/资源接口

| 接口 | API | 适配方式 | 说明 |
|------|-----|---------|------|
| `GetVariables(var_names, var_values)` | V1 | 不支持 | OM2 模式下变量管理由 .so 内部处理，本期不支持通过 Session API 获取变量值，调用返回 UNSUPPORTED |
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

| 适配方式 | V1 接口数 | V2 接口数 | C 接口数 | 合计 | 说明 |
|---------|:--------:|:--------:|:-------:|:----:|------|
| **需适配** | 9 | 6 | 0 | 15 | 需新增 OM2 分支代码 |
| **自动覆盖** | 5 | 3 | 2 | 10 | V1→V2 转换或 C 接口委托调用 |
| **无需改动** | 14 | 7 | 0 | 21 | 纯编译产物、Session 属性、数据流等 |
| **不支持** | 7 | 2 | 0 | 9 | 内存管理接口（5）、维测接口（1）、GetVariables（1）、PaRemapped（1） |
| **合计** | **35** | **18** | **2** | **55** | V1+V2 共享接口在两个版本中各计 1 次 |

#### 内部接口

本设计不新增任何 Executor 接口方法。OM2 路由逻辑封装在 ModelExecutor 内部，复用现有调用路径。

| 接口 | 位置 | 说明 |
|------|------|------|
| `Om2ModelExecutor::Load(Om2ModelData)` | `inc/framework/runtime/om2_model_executor.h` | **新增**，统一加载入口，直接从 Om2ModelData 加载 |
| `Om2ModelExecutor::Load(ModelData)` | `inc/framework/runtime/om2_model_executor.h` | 已有接口保留，离线兼容，内部反序列化后委托新接口 |
| `Om2ModelExecutor::RunAsync` | `inc/framework/runtime/om2_model_executor.h` | 已有接口，异步执行推理 |
| `Om2ModelManager::LoadModel` | `runtime/om2/om2_model_manager.h` | **新增**，创建 Om2ModelExecutor 并加载，存入 model_map_ |
| `Om2ModelManager::RunModel` | `runtime/om2/om2_model_manager.h` | **新增**，从 model_map_ 取 executor 执行推理 |
| `Om2ModelManager::UnloadModel` | `runtime/om2/om2_model_manager.h` | **新增**，从 model_map_ 移除 executor 并清理 |
| `Om2PackageHelper::BuildOm2ModelData` | `base/common/helper/om2_package_helper.h` | **新增**，直接构建 Om2ModelData 结构体 |
| `Om2ZipSerializer::Serialize` | `base/common/helper/om2/om2_zip_serializer.h` | **新增**，Om2ModelData → ZIP（仅离线场景使用） |
| `Om2ZipDeserializer::Deserialize` | `base/common/helper/om2/om2_zip_serializer.h` | **新增**，ZIP → Om2ModelData（仅离线场景使用） |

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
|------------|-------------|:-----------:|
| **接口说明** | 接口是否需要评审 | 否（内部接口） |
| **接口说明** | 是否需要补充资料说明 | 否 |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等 | 是 |
| **接口兼容** | 接口行为兼容性 | 是。未设置 `ge.om2BuildMode` 时走原有 DavinciModel 路径，行为不变 |
| **接口兼容** | 接口有无兼容性 | 是。OM2 模式为新增能力，不影响旧版本 |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | 是。OM2 模式适用于 CompileGraph + LoadGraph + ExecuteGraphWithStreamAsync 路径 |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | 是。OM2 模式下调用不支持的接口返回 UNSUPPORTED |
| **接口约束** | 是否需要设计单独的测试用例 | 是。OM2 路由分支和错误码需单独覆盖 |

## 软件设计

### 关键数据结构

#### Om2ModelData —— 统一中间数据结构

Om2ModelData 是 OM2 模型编译产物的直接数据结构，避免了 ZIP 打包/解压和 JSON 序列化/反序列化的开销。所有 OM2 路径统一围绕此结构运作。

```cpp
// 文件：base/common/om2/om2_model_data.h

namespace gert {

/// Kernel 二进制信息（从 GeModel 的 tbe_kernel_store / cust_aicpu_kernel_store 提取）
struct Om2KernelBinary {
  std::string name;          // kernel 名称
  std::vector<uint8_t> data; // 二进制内容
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
  std::unordered_map<std::string, Om2ConstMeta> consts;  // key → meta
};

/// Debug 信息
struct Om2DebugInfo {
  ge::JsonFile op_attr_json;
  std::string onnx_graph_pbtxt;
  std::string ge_proto_txt;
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

**与离线 ZIP 文件的对应关系**：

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

#### GraphNode —— 仅新增标志

```cpp
// 文件：base/graph/manager/graph_manager_utils.h

class GraphNode {
  // 现有成员全部不变...

  // [新增] 仅一个布尔标志
  bool is_om2_mode_ = false;

 public:
  bool IsOm2Mode() const { return is_om2_mode_; }
  void SetOm2Mode(bool mode) { is_om2_mode_ = mode; }
};
```

#### GeRootModel —— 新增 OM2 编译产物

```cpp
// 文件：base/graph/manager/ge_root_model.h

class GeRootModel {
  // 现有成员：ge_model_, subgraph_map_ 等编译产物...

  // [新增] OM2 编译产物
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

**生命周期**：`Om2ModelData` 通过 `shared_ptr` 管理。GeRootModel 持有 shared_ptr，Fork 时拷贝 shared_ptr。Om2ModelData 析构时自动释放所有成员（.so 字节、权重、内核二进制等）。

#### Om2ModelManager —— 新增单例

```cpp
// 文件：runtime/om2/om2_model_manager.h

class Om2ModelManager {
 public:
  static Om2ModelManager &GetInstance();

  Status LoadModel(uint32_t model_id, const gert::Om2ModelData &model_data,
                   const Om2ModelLoadArg &load_arg, uint64_t session_id);
  Status RunModel(uint32_t model_id, void *stream,
                  std::vector<gert::Tensor *> &inputs,
                  std::vector<gert::Tensor *> &outputs);
  Status UnloadModel(uint32_t model_id);

 private:
  Om2ModelManager() = default;
  ~Om2ModelManager() = default;

  std::mutex mutex_;
  std::map<uint32_t, std::shared_ptr<gert::Om2ModelExecutor>> model_map_;
};
```

**与 OM1 的 ModelManager 对称：**

| OM1 ModelManager | Om2ModelManager |
|-----------------|-----------------|
| `model_map_` → `shared_ptr<DavinciModel>` | `model_map_` → `shared_ptr<Om2ModelExecutor>` |
| `LoadModelOnline(model_id, ...)` | `LoadModel(model_id, ...)` |
| `ExecuteModel(model_id, ...)` | `RunModel(model_id, ...)` |
| `Unload(model_id)` | `UnloadModel(model_id)` |
| 单例 `ModelManager::GetInstance()` | 单例 `Om2ModelManager::GetInstance()` |

#### ModelExecutor —— 内部 OM2 路由

```cpp
// 文件：runtime/v1/graph/execute/model_executor.h

class ModelExecutor {
 public:
  // 现有公共方法签名全部不变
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

  // [新增] graph_id → model_id 映射
  std::map<uint32_t, uint32_t> om2_graph_to_model_map_;
  std::mutex om2_map_mutex_;
};
```

### 关键技术/算法

#### OM2 模式检测

```cpp
// AddGraph 时设置（精确匹配字符串 "1"，其他值如 "true"/"yes" 不启用）
options["ge.om2BuildMode"] = "1";

// GraphManager::AddGraph 中解析
bool is_om2 = (options.count("ge.om2BuildMode") > 0 &&
               options.at("ge.om2BuildMode") == "1");
graph_node->SetOm2Mode(is_om2);
```

#### ModelExecutor 内部路由

```cpp
Status ModelExecutor::LoadGraph(...) {
  if (graph_node->IsOm2Mode()) {
    return LoadOm2Graph(ge_root_model, graph_node, stream);
  }
  return ModelLoad(ge_root_model, graph_node, stream);  // 原有 OM1 路径
}

Status ModelExecutor::LoadOm2Graph(...) {
  auto &model_data = ge_root_model->GetOm2ModelData();
  // model_id 从 GeRootModel 中获取，与 OM1 路径复用同一 model_id 分配机制
  // （GeRootModel 在 Build 阶段已分配 model_id，通过 GetModelId() 获取）
  uint32_t model_id = ge_root_model->GetModelId();
  Om2ModelLoadArg load_arg{device_id_, model_id, session_id_};
  Status ret = Om2ModelManager::GetInstance().LoadModel(model_id, model_data,
                                                         load_arg, session_id_);
  if (ret == SUCCESS) {
    std::lock_guard<std::mutex> lock(om2_map_mutex_);
    om2_graph_to_model_map_[graph_id] = model_id;
  }
  return ret;
}

Status ModelExecutor::RunOm2Graph(...) {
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

#### Om2ModelExecutor::Load 实现

```cpp
// 统一加载入口：直接从 Om2ModelData 加载
Status Om2ModelExecutor::Load(const Om2ModelData &model_data,
                               const Om2ModelLoadArg &load_arg,
                               const uint64_t session_id) const {
  impl_->LoadModelMeta(model_data.model_meta);
  ReadonlyByteBuffer weight_buf(model_data.weight_data.data(),
                                 model_data.weight_data.size());
  std::vector<KernelBinInfo> kernel_bin_info;
  impl_->BuildKernelBinInfo(model_data.kernel_binaries, kernel_bin_info);
  GE_ASSERT_SUCCESS(impl_->LoadSoFromBuffer(model_data.codegen_output.so_artifact));
  GE_ASSERT_SUCCESS(impl_->ResolveSymbols());
  GE_ASSERT_SUCCESS(impl_->CreateDumpManager(load_arg));
  GE_ASSERT_SUCCESS(impl_->CreateAndLoadModel(weight_buf, kernel_bin_info,
                                                model_data.constants_config,
                                                load_arg, session_id));
  return ge::SUCCESS;
}

// 离线兼容接口：从 ZIP ModelData 加载
Status Om2ModelExecutor::Load(ge::ModelData &model_data,
                               const Om2ModelLoadArg &load_arg,
                               const uint64_t session_id) const {
  Om2ModelData om2_data;
  GE_ASSERT_SUCCESS(Om2ZipDeserializer::Deserialize(
      static_cast<uint8_t *>(model_data.model_data),
      model_data.model_len, om2_data));
  return Load(om2_data, load_arg, session_id);
}
```

#### Om2PackageHelper::BuildOm2ModelData 实现

```cpp
Status Om2PackageHelper::BuildOm2ModelData(const GeModelPtr &ge_model,
                                            Om2ModelData &model_data,
                                            const GeRootModelPtr &ge_root_model) {
  // 1. Codegen + 编译
  Om2Codegen codegen;
  Om2CodegenArtifacts artifacts;
  codegen.Om2CodegenAndCompile(ge_model, artifacts, model_data.codegen_output.const_metas);
  model_data.codegen_output.so_artifact = artifacts.back();
  artifacts.pop_back();
  model_data.codegen_output.source_artifacts = artifacts;

  // 2. 权重（拷贝，独立持有，避免 GeModel 释放后悬垂指针）
  model_data.weight_data.assign(ge_model->GetWeightData(),
                                 ge_model->GetWeightData() + ge_model->GetWeightSize());

  // 3~7. 内核二进制、模型元数据、Constants 配置、Debug 信息、Manifest
  BuildKernelBinaries(ge_model, model_data.kernel_binaries);
  BuildModelMeta(ge_model, model_data.model_meta);
  BuildConstantsConfig(ge_model, model_data.codegen_output.const_metas,
                        model_data.constants_config);
  BuildDebugInfo(ge_model, ge_root_model, model_data.debug_info);
  BuildManifest(ge_root_model, model_data.manifest);
  return ge::SUCCESS;
}

// SaveToOmModel 变为薄包装（离线兼容）
Status Om2PackageHelper::SaveToOmModel(const GeModelPtr &ge_model,
                                        const std::string &output_file,
                                        ge::ModelBufferData &model_buffer,
                                        const GeRootModelPtr &ge_root_model) {
  Om2ModelData model_data;
  GE_ASSERT_SUCCESS(BuildOm2ModelData(ge_model, model_data, ge_root_model));
  GE_ASSERT_SUCCESS(Om2ZipSerializer::Serialize(model_data, model_buffer));
  if (is_offline_ && !output_file.empty()) {
    GE_ASSERT_SUCCESS(WriteToFile(output_file, model_buffer));
  }
  return ge::SUCCESS;
}
```

#### aarch64 本地编译适配

```cpp
Status CompileGeneratedCppToSo(const SourceArtifacts &source,
                                const std::string &model_name,
                                SoArtifact &so,
                                bool is_cross_compile) {
  if (is_cross_compile) {
    return CrossCompileToSo(source, model_name, so);
  } else {
    return NativeCompileToSo(source, model_name, so);  // 新增 aarch64 本地
  }
}
```

#### 离线兼容性

离线打包复用 `BuildOm2ModelData` 方法，再通过 `Om2ZipSerializer` 序列化为 ZIP 文件：

```
Om2PackageHelper::SaveToOmModel()
  → BuildOm2ModelData() → Om2ModelData     ← 与在线路径复用同一方法
  → Om2ZipSerializer::Serialize() → ZIP buffer
  → 写入 .om2 文件
```

离线加载走旧接口，内部反序列化后统一从 Om2ModelData 加载：

```
.om2 文件 → 读取为 ZIP buffer
  → Om2ModelExecutor::Load(ModelData)（旧兼容接口）
      → Om2ZipDeserializer::Deserialize() → Om2ModelData
      → Load(Om2ModelData)（统一入口）
```

### 流程设计

#### 全链路交互流程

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
                                                              → BuildOm2ModelData()
                                                              → 存入 GeRootModel

3. BuildGraph           GraphManager::BuildGraph              同左（含 OM2 打包）
(编译+加载一步完成)      → StartForRunGraph                    → StartForRunGraph
                        → PreRun                             → PreRun
                        → InnerLoadGraph                     → BuildOm2ModelData()
                                                              → InnerLoadGraph

4. LoadGraph            ModelExecutor::LoadGraph              ModelExecutor::LoadGraph
                        → IsOm2Mode()? → 否                   → IsOm2Mode()? → 是
                        → GraphLoader::LoadModel             → Om2ModelManager::LoadModel
                        → ModelManager 单例存储              → Om2ModelExecutor::Load(Om2ModelData)
                        → DavinciModel                       → .so 加载到 NPU

5. Execute              ModelExecutor::RunGraph               ModelExecutor::RunGraph
                        → IsOm2Mode()? → 否                   → IsOm2Mode()? → 是
                        → ModelManager::ExecuteModel         → Om2ModelManager::RunModel
                        → DavinciModel 推理                  → aclmdlRIExecuteAsync

6. Unload/Remove        ModelExecutor::UnloadGraph            ModelExecutor::UnloadGraph
                        → IsOm2Mode()? → 否                   → IsOm2Mode()? → 是
                        → ModelManager::Unload               → Om2ModelManager::UnloadModel
                        → DavinciModel 析构                  → Om2ModelExecutor 析构
                                                              → dlclose(.so) + 释放 device 内存
```

### 对子模块的修改

| 子模块 | 修改内容 | 是否涉及主流程 |
|--------|---------|:-------------:|
| `compiler/graph/manager/graph_manager.cc` | CompileGraph OM2 分支调用 BuildOm2ModelData，数据存入 ge_root_model | 是 |
| `base/graph/manager/graph_manager_utils.h` | GraphNode 仅新增 `is_om2_mode_` 标志 | 否（仅数据结构） |
| `base/graph/manager/ge_root_model.h` | 新增 `om2_model_data_` 编译产物字段 | 否（仅数据结构） |
| `runtime/v1/graph/execute/model_executor.h` | 新增 LoadOm2Graph/RunOm2Graph/UnloadOm2Graph 私有方法声明 | 否（仅声明） |
| `runtime/v1/graph/execute/model_executor.cc` | LoadGraph/RunGraph/UnloadGraph 内部增加 OM2 路由分支及实现 | 是 |
| `runtime/om2/om2_model_manager.h` | **新增** Om2ModelManager 单例类声明 | 否（新增文件） |
| `runtime/om2/om2_model_manager.cc` | **新增** Om2ModelManager 实现 | 否（新增文件） |
| `base/common/om2/om2_model_data.h` | **新增** Om2ModelData 等结构体定义 | 否（新增文件） |
| `base/common/helper/om2_package_helper.h/cc` | 新增 BuildOm2ModelData 方法；SaveToOmModel 改为薄包装 | 是（复用方法） |
| `base/common/helper/om2/om2_zip_serializer.h/cc` | **新增** ZIP 序列化/反序列化 | 否（仅离线场景） |
| `inc/framework/runtime/om2_model_executor.h` | 新增 Load(Om2ModelData) 重载 | 否（仅声明） |
| `runtime/om2/om2_model_executor.cc` | 新增 Load(Om2ModelData) 实现；旧 Load 改为兼容包装 | 是 |
| `base/common/om2/codegen/om2_model_utils.h/cc` | CompileGeneratedCppToSo 增加 is_cross_compile 参数 | 否（编译工具方法） |

**不需要修改的文件**：
- `compiler/graph/manager/graph_manager.h`：GraphManager 无需改动
- `api/session/session/inner_session.h/cc`：InnerSession 无需改动

### 修改文件清单

| 文件路径 | 修改类型 | 修改内容 |
|---------|---------|---------|
| `base/common/om2/om2_model_data.h` | **新增** | Om2ModelData 等结构体定义 |
| `base/common/helper/om2/om2_zip_serializer.h` | **新增** | Om2ZipSerializer / Om2ZipDeserializer 声明 |
| `base/common/helper/om2/om2_zip_serializer.cc` | **新增** | ZIP 序列化/反序列化实现 |
| `base/graph/manager/graph_manager_utils.h` | 修改 | GraphNode 新增 `is_om2_mode_` |
| `base/graph/manager/ge_root_model.h` | 修改 | 新增 `om2_model_data_` |
| `base/common/helper/om2_package_helper.h` | 修改 | 新增 `BuildOm2ModelData` 声明 |
| `base/common/helper/om2_package_helper.cc` | 重构 | SaveToOmModel 改为薄包装，新增 BuildOm2ModelData |
| `compiler/graph/manager/graph_manager.cc` | 修改 | CompileGraph OM2 分支 |
| `runtime/v1/graph/execute/model_executor.h` | 修改 | 新增 OM2 路由方法声明 |
| `runtime/v1/graph/execute/model_executor.cc` | 修改 | OM2 路由分支实现 |
| `runtime/om2/om2_model_manager.h` | **新增** | Om2ModelManager 声明 |
| `runtime/om2/om2_model_manager.cc` | **新增** | Om2ModelManager 实现 |
| `inc/framework/runtime/om2_model_executor.h` | 修改 | 新增 Load(Om2ModelData) 重载 |
| `runtime/om2/om2_model_executor.cc` | 重构 | 统一 Load 入口 |
| `base/common/om2/codegen/om2_model_utils.h` | 修改 | 增加 is_cross_compile 参数 |
| `base/common/om2/codegen/om2_model_utils.cc` | 修改 | 实现 NativeCompileToSo |

### 错误处理

#### 系统错误

| 错误场景 | 处理方式 |
|---------|---------|
| aarch64 g++ 不存在 | CompileGeneratedCppToSo 失败，CompileGraph 透传错误，日志提示安装编译工具链 |
| C++ 编译失败 | Om2CodegenAndCompile 失败，CompileGraph 透传错误 |
| Om2ModelData 构建异常 | BuildOm2ModelData 返回错误，CompileGraph 透传，GeRootModel 无残留 |
| .so 字节为空 | LoadSoFromBuffer 校验非空，空则返回 FAILED |
| memfd 创建失败 | CreateSoMemFd 返回错误，LoadSoFromBuffer 透传 |
| dlopen/dlsym 失败 | 返回 FAILED + 日志 |
| device 内存分配失败 | PrepareWorkPtr 返回 `GE_MEMORY_NOT_ENOUGH`，Load 不存入 map |
| 内核注册失败 | CreateAndLoadModel 返回错误，Load 透传 |
| task 下沉失败 | CreateAndLoadModel 返回错误，Load 透传 |
| Om2ZipDeserializer 反序列化失败（离线兼容路径） | 旧 Load(ModelData) 返回错误，无残留 |

#### 接口错误

| 错误码 | 触发条件 | 说明 |
|--------|---------|------|
| `GE_OM2_DYNAMIC_SHAPE_NOT_SUPPORTED` | OM2 模式下图包含动态维度 | BuildOm2ModelData 内部校验，CompileGraph 透传 |
| `GE_GRAPH_ALREADY_LOADED` | 已加载的图重复 LoadGraph | Om2ModelManager::LoadModel 检查 model_map_ 返回 |
| `GE_GRAPH_NOT_LOADED` | 未加载的图执行 RunGraph | ModelExecutor::RunOm2Graph 检查映射返回 |
| `UNSUPPORTED` | OM2 模式下调用内存管理接口（SetGraphConstMemoryBase 等） | OM2 .so 内部固化内存布局，外部内存管理不兼容 |

## 安全检查

### 编码军规

参考 编码军规.md

| 检查项 | 涉及情况 |
|--------|---------|
| 资源生命周期管理 | 涉及。GeRootModel 持有 om2_model_data_（shared_ptr），随析构自动释放；Om2ModelExecutor 由 Om2ModelManager 单例管理，UnloadModel 时通过 shared_ptr 自动触发 Cleanup。两者生命周期独立，无析构顺序依赖 |
| 是否创建新线程 | 不涉及。本方案不创建新线程 |

### 编码检查项

| **检查项** | **检查项说明** | **是否涉及** |
|------------|---------------|:-----------:|
| **是否涉及资源生命周期管理** | GeRootModel 持有 Om2ModelData（编译产物，shared_ptr），Om2ModelManager 持有 executor（运行时资源，shared_ptr），各自析构自动清理。GraphNode 不持有任何 OM2 资源 | 是 |
| **是否创建新线程** | 不涉及 | 否 |

## 兼容性检查

| 检查项 | 结论 |
|--------|------|
| 老 OM 在新版本下执行 | 不受影响。未设置 `ge.om2BuildMode` 时走原有 DavinciModel 路径 |
| 新 OM 在老版本下执行 | 不涉及。本方案不产生新的 OM 文件格式 |
| ACL Model API 兼容性 | 不受影响。本方案仅影响 Session API 路径 |
| 离线 atc 兼容 | `SaveToOmModel` 签名不变，内部先构建 Om2ModelData 再序列化为 ZIP，产出的 `.om2` 文件格式完全一致 |
| 离线 ACL Model API | 从 `.om2` 文件加载时走旧兼容接口，行为不变 |
| OM1 路径 | 完全不受影响 |
| Fork 操作 | Om2ModelData 通过 shared_ptr 共享，Fork 时拷贝指针 |

## DT 设计

### 测试边界

- **测试入口**：`ge::Session` API（AddGraph、CompileGraph、LoadGraph、ExecuteGraphWithStreamAsync）
- **测试出口**：推理输出数值与 DavinciModel 路径对比、资源正确释放
- **打桩模块**：GeModel（Mock kernel_store 和 weights）、Om2PackageHelper（Mock 打包过程）、Om2ModelManager（Mock 加载过程）

### 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
|:-----------:|---------------|-------------|:-----------:|
| **功能** | BuildOm2ModelData 产出完整 Om2ModelData | 单算子图，验证所有字段非空且内容正确 | UT |
| **功能** | ModelExecutor::LoadGraph OM2 分支路由到 Om2ModelManager | Mock Om2ModelManager::LoadModel，验证调用和参数传递 | UT |
| **功能** | ModelExecutor::RunGraph OM2 分支路由到 Om2ModelManager | Mock Om2ModelManager::RunModel，验证 model_id 查找正确 | UT |
| **功能** | GraphNode IsOm2Mode 标志 | 设置/不设置 om2BuildMode，验证 IsOm2Mode() | UT |
| **功能** | Om2ModelExecutor::Load(Om2ModelData) 端到端 | AddGraph→Compile→Load→Execute，验证推理输出正确 | ST |
| **功能** | Om2ModelExecutor::Load(ModelData) 离线兼容 | 从 ZIP buffer 加载，验证推理输出正确 | UT |
| **功能** | 多模型并发 | Session 中 Add 多个 Graph（OM1+OM2 混合），各自 Compile/Load/Execute | ST |
| **功能** | 编译失败恢复 | BuildOm2ModelData 失败后 GeRootModel 无残留 | UT |
| **功能** | LoadGraph 失败恢复 | LoadModel 失败后 Om2ModelManager 无残留 | UT |
| **功能** | UnloadGraph 幂等性 | 重复 UnloadGraph 不报错 | UT |
| **性能** | CompileGraph 耗时对比 | OM1 vs OM2 模式 CompileGraph 耗时 | ST |
| **性能** | LoadGraph 耗时对比 | OM1 vs OM2 模式 LoadGraph 耗时 | ST |
| **精度** | 推理数值一致性 | OM2 输出与 DavinciModel 输出逐元素比对 | ST |
| **兼容性** | 未设置 OM2 选项时行为不变 | 回归现有 Session API 测试用例 | ST |
| **兼容性** | 离线 .om2 文件格式不变 | 对比重构前后 .om2 文件的 ZIP 结构 | ST |
| **特性交叉** | OM2 模式下调用不支持的接口 | 验证返回 UNSUPPORTED | UT |

### 测试框架设计

当前测试框架满足测试要求。UT 使用现有 GE gtest 框架，ST 使用现有 Session API 测试框架。Mock Om2ModelManager 和 Om2PackageHelper 通过 gmock 实现。

## 验收标准

1. `ge::Session` API 不新增、不修改任何接口
2. 通过 graph option `ge.om2BuildMode=1` 启用 OM2 模式后，CompileGraph→LoadGraph→ExecuteGraphWithStreamAsync 端到端推理输出正确
3. 未设置 OM2 选项时，所有现有行为不变（回归测试通过）
4. CompileGraph 失败时 GraphNode 和 GeRootModel 状态干净，无资源泄漏
5. LoadGraph 失败时 Om2ModelManager 的 model_map_ 无残留 executor
6. **GraphNode 不持有 Om2ModelExecutor 或 Om2ModelData**（架构对齐 OM1 的核心验收项）
7. **GraphManager 和 InnerSession 无需任何改动**（OM2 路由封装在 ModelExecutor 内部）
8. Om2ModelManager 单例管理所有 Om2ModelExecutor 实例，与 OM1 的 ModelManager 模式对称
9. aarch64 设备上本地编译 `.so` 成功
10. OM2 在线执行推理结果与 OM1 DavinciModel 路径数值一致
11. 在线 CompileGraph 直接产出 Om2ModelData，不经过 ZIP 序列化
12. 在线 LoadGraph 直接从 Om2ModelData 加载，不经过 ZIP 解压
13. 离线 `atc --mode=7` 产出的 `.om2` 文件格式不变
14. Om2ModelExecutor 只有一个核心 Load 入口（接受 Om2ModelData），旧接口为兼容包装
15. 同一 Session 可同时包含 OM1 和 OM2 的图，各自互不干扰

---

### 设计文档检查结果

- [x] **跨特性交叉影响**：已按 cross_feature_check.md 逐场景分析。方案涉及 `runtime/om2/`、`runtime/v1/graph/execute/`、`compiler/graph/manager/`、`base/common/helper/`、`base/common/om2/`。已检查 known_shape_runtime.md 和 memory-constraints.md，方案与现有内存模型兼容，不影响 DavinciModel 静态 shape 执行流程。OM2 路径通过独立的 Om2ModelExecutor 执行，与 v1/v2 路径互不干扰
- [x] **关键特性设计原则**：已加载 known_shape_runtime.md 和 memory-constraints.md。方案遵循静态 shape 执行约束，OM2 .so 内部已固化内存布局。无突破已有设计原则
