# 1. 简介

## 1.1. 目的

本文档描述 OM2 表驱动模式下 HCCL Task 的适配设计方案。读者为 GE runtime 和编译器开发人员。

当前 OM2 表驱动模式已支持 AICORE task（`KernelTaskCodeBuilder::SupportsTableDriven()` 返回 `true`），但 `HcclTaskCodeBuilder` 为纯空实现（`RenderDistribution`/`RenderDistHelper` 均返回空，未 override `Contribute`/`SupportsTableDriven`/`RenderDispatchOpCaseBody`/`RenderOpDefTableFields`/`GetOpDefBuildData`/`GetTaskType`），且 `MODEL_TASK_HCCL` 不在 `kSupportedTaskTypes` 列表中，含 HCCL 通信算子的模型无法编译为 OM2 产物。本文档定义将 `HcclTaskCodeBuilder` 适配为表驱动模式的完整方案。

> **架构背景**：当前 OM2 表驱动框架采用"表驱动 + 内联分发"双路径模式。`BuildLoadBody`（`load_and_run_file_code_generator.cc:59-87`）对每个 builder 调用 `SupportsTableDriven()` 判断：若为 `true`，生成 `DispatchOp(kOpDefs[op_idx], ctx)` 调用（表驱动路径）；若为 `false`，调用 `RenderDistribution(task_body)` 生成内联代码。`DispatchOp` 函数内部按 `dispatch_type` 走 switch-case，每个 case 的 body 由 `RenderDispatchOpCaseBody` 生成。本设计使 HCCL 走表驱动路径。

> **核心设计思路**：codegen 只负责地址解析和回调调用，不嵌入 HCCL 二进制逻辑（不生成 `GETaskInfo` 构造、不生成 dlsym 调用、不管理 follow stream）。HCCL 的 Prepare+Load 合并为一个 C 回调函数，回调函数所有数据从入参获取（`HcclTaskParams*`、`HcclRuntimeAddrs*`、`aclrtStream`、`aclmdlRI`、`uint32_t model_id`），内部通过 `model_id` 访问 executor 维护的从流状态。Unload 在 executor `Cleanup()` 中直接调用，不经 codegen。回调函数指针以 `task_callbacks` map 形式经 `Om2ModelCreate` 传给生成的 .so。

## 1.2. 范围

本文档涵盖 OM2 适配 HCCL task 下发的整体设计：

- **编译期（codegen）**：`HcclTaskCodeBuilder` 提取 HCCL 全部参数写入 `kOpDefs[]` 静态表，生成 `DispatchOp` 的 case body 做地址解析 + 回调调用，不嵌入 HCCL 二进制逻辑
- **运行时（executor）**：C 回调函数接管 Prepare/Load/Unload 生命周期，内部通过 `so_handles` + dlsym 调用 `hcom_graph_adaptor.so` 的 C 接口，从流状态由 executor `Impl` 维护
- **编译期与运行时桥接**：`task_callbacks` map 经 `Om2ModelCreate` 从 executor 传给生成的 .so，回调通过 `model_id` 访问 executor 侧状态

本文档不涵盖:
- `ops_kernel_manager` 侧 dlopen `hcom_graph_adaptor.so` 并调用 `SetSoHandles` 的实现（独立需求）

# 2. 总体概述

## 2.1. 软件概述

OM2 是 GE 的下一代模型编译产物格式，采用 codegen 方式将模型编译为 C++ 源码再编译为 .so。本特性为 OM2 新增 HCCL 通信算子支持，使含 HCCL 算子的静态 shape 模型可编译为 OM2 产物。

本特性提供以下能力：

1. **HCCL Task 语义提取**：编译期从 `TaskDef` 和 `OpDesc` 提取全部 HCCL 参数（含 `hccl_type`/`dataType`/`count`/`rootId`/`reduce_op`/`private_def`/`zero_copy_flags` 等），编码到 `kOpDefs[].task_data.hccl`（`HcclTaskParams` 结构体）
2. **OpDef 表项生成**：为 `kOpDefs[]` 静态表生成 `DISPATCH_HCCL` 分支的 `HcclTaskParams` 字段（含全部 HCCL 静态参数 + 编址元数据）
3. **DispatchOp case 分支生成**：通过 `RenderDispatchOpCaseBody` 生成 `case DISPATCH_HCCL:` 的执行体代码，包含地址解析、构造 `HcclRuntimeAddrs`、查找 `task_callbacks["hccl"]`、`reinterpret_cast` 后调用回调函数
4. **HCCL Stream RT_STREAM_FORCE_COPY 标志设置**：在 `Om2CodegenModelBuilder::UpdateStreamFlag` 中检测 HCCL 算子并设置 `RT_STREAM_FORCE_COPY`
5. **Executor 侧 HCCL 生命周期管理**：C 回调函数实现 Prepare+Load，通过 `model_id` 访问 executor `Impl` 维护的从流状态；Cleanup 中直接遍历从流执行 UnloadTask + UnBindStream + DestroyStream

## 2.2. HCCL Task 下发流程

### 2.2.1. V1 流程

```mermaid
flowchart TD
    subgraph Init["Init() — 模型加载阶段"]
        A1["解析 TaskDef → OpDesc"] --> A2["CreateKernelHcclInfo"]
        A2 --> A3["HcomOmeUtil: 提取 hccl_type / dataType / count / rootId"]
        A3 --> A4["SetFollowStream: 按主流共享创建从流<br/>flags = RT_STREAM_PERSISTENT | RT_STREAM_FORCE_COPY"]
        A4 --> A5["SetAddrs / SetWorkspace / SetOverflowAddrs"]
        A5 --> A6["TransToGETaskInfo → PrepareTaskAsync"]
    end

    Init --> B["模型加载完成"]

    B --> Distribute

    subgraph Distribute["Distribute() — 每次执行"]
        C1["TransToGETaskInfo<br/>（patch 运行时地址）"] --> C2["InsertDumpOp(kDumpInput)<br/>Input Dump"]
        C2 --> C3["ops_kernel_store_→LoadTask"]
        C3 --> C4["CacheLastTaskExtendInfoIfCollective"]
        C4 --> C5["InsertDumpOp(kDumpOutput)<br/>Output Dump"]
    end

    Distribute --> Release

    subgraph Release["Release() — 模型卸载阶段"]
        D1["TransToGETaskInfo"] --> D2["ops_kernel_store_→UnloadTask"]
    end
```

> **关键特征**：Init/Distribute/Release 三阶段分离，PrepareTaskAsync 在 Init 阶段提前完成，从流按主流共享，DumpOp 嵌入 Distribute 前后。

### 2.2.2. OM2 流程

```mermaid
flowchart TD
    subgraph Compile["编译期 (codegen)"]
        E1["TaskDef + OpDesc"] --> E2["Contribute()<br/>提取 HCCL 全部参数到 builder 私有成员"]
        E2 --> E3["RenderOpDefTableFields()<br/>写入 kOpDefs[].task_data.hccl"]
        E2 --> E4["RenderDispatchOpCaseBody()<br/>生成 case DISPATCH_HCCL body"]
        E4 --> E5["地址解析循环<br/>构造 HcclRuntimeAddrs"]
        E5 --> E6["task_callbacks.at('hccl')<br/>reinterpret_cast + 回调调用"]
    end

    Compile --> Exec

    subgraph Exec["运行时 (executor)"]
        subgraph Load["Load — 每次执行"]
            F1["DispatchOp → case DISPATCH_HCCL"] --> F2["GetOrCreateFollowStreams<br/>按主流共享 + mutex 保护<br/>flags = RT_STREAM_PERSISTENT | RT_STREAM_FORCE_COPY"]
            F2 --> F3["dlsym PrepareTask + LoadTask<br/>（Prepare 与 Load 合并调用）"]
            F3 --> F4["if collective:<br/>aclrtCacheLastTaskExtendInfo"]
        end

        subgraph Cleanup["Cleanup — 模型卸载阶段"]
            G1["遍历 entries_: dlsym UnloadTask"] --> G2["遍历 stream_follow_streams_:<br/>UnBindStream + DestroyStream"]
        end
    end
```

> **关键特征**：Prepare 与 Load 合并在 ExecuteTask 中调用，从流按主流共享（与 V1 一致），Unload 不经 codegen 直接在 Cleanup 中执行，DumpOp 由 DFX 框架 `ReportOm2Task*` 接管（不嵌入 case body）。

### 2.2.3. V1 与 OM2 关键差异

| 维度 | V1 | OM2 |
|------|-----|------|
| Prepare 时机 | Init 阶段（模型加载时） | ExecuteTask 中与 Load 合并调用 |
| Load 触发方式 | `Distribute()` 内联调用 `LoadTask` | `DispatchOp` case body → 回调 → `LoadTask` |
| Unload 触发方式 | `Release()` 逐个 task | `Cleanup()` 中 `UnloadAll` 批量处理 |
| DumpOp | 嵌入 `Distribute()` 前后 | DFX 框架 `ReportOm2Task*` 接管 |
| 从流管理 | `DavinciModel` + `ReusableStreamAllocator` | executor `Impl` 自管理，按主流共享 |
| 下发方式 | `ops_kernel_store_` 虚函数调用 | dlsym C 接口 + 回调函数指针 |

## 2.3. 设计约束

- 必须复用现有表驱动的地址解析机制（`OpArgInfo` + `BuildOpArgList`）
- 不引入运行时性能劣化：`DispatchOp` 的 switch-case 开销与 AICORE 同级
- HCCL stream 的 `RT_STREAM_FORCE_COPY` 标志需在 `Om2CodegenModelBuilder::UpdateStreamFlag` 中设置
- **codegen 不能依赖 GE 其他 so**：生成的 .so 仅链接 ACL/RT/mmpa 层，不能链接 `libge_executor.so`、`libgraph.so` 等 GE 内部库
- **codegen 不嵌入 HCCL 二进制逻辑**：不生成 `GETaskInfo` 构造、不生成 dlsym 调用、不管理 follow stream。全部通过回调函数委托给 executor 侧
- **回调函数的所有数据从入参传入**：回调签名包含 `params`/`addrs`/`main_stream`/`model_handle`/`model_id`，回调内部通过 `model_id` 访问 executor 状态，不依赖全局状态
- **`task_callbacks` 透传**：executor 通过 `Om2ModelCreate` 将回调函数指针 map 传给生成的 .so，回调通过 `model_id` 访问 executor 状态
- **遵循当前 builder 模式**：`HcclTaskData` 加入 `OpDefBuildData::task_specific` variant（遵循 `AicoreTaskData` 模式），`GetOpDefBuildData` 返回填充后的 `OpDefBuildData`，`RenderOpDefTableFields` 双参数版本生成 `task_data` 字段

## 2.4. 假设和依赖关系

- HCCL 参数（`data_type`/`count`/`root_id`/`reduce_op`）直接从 `OpDesc` 和 `TaskDef` 解析，不依赖 V1 的 `HcomOmeUtil`（codegen 库不链接 `ge_executor`）
- 依赖 `TaskCodeBuilder::BuildOpArgList`（基类 protected 方法）将 `OpArgBuildData` 列表转换为 `OpArgInfo[]` AST
- 依赖 `Om2ModelUtils::ResolveInputAddrs` / `ResolveOutputAddrs` / `ResolveWorkspaceAddrs` 编译期地址解析
- 依赖 `Om2ModelExecutor::SetSoHandles()` 接收 dlopen handle map（executor 私有，供回调 dlsym 用）
- 依赖 `Om2ModelExecutor::SetTaskCallbacks()` 设置回调函数指针 map
- 依赖 `ops_kernel_manager` 在线场景通过 `PluginManager` dlopen `hcom_graph_adaptor.so`
- 依赖 `mmDlsym` 动态符号解析能力（mmpa 库，executor 侧使用）
- 依赖 `hcom_graph_adaptor.so` 导出 C 接口函数 `PrepareTask` / `LoadTask` / `UnloadTask`
- Data Dump 由 [OM2 DumpOp 设计文档](hccl_om2_dumpop_design.md) 接管，不侵入 codegen
- FeatureBaseRefreshable / GetTaskIowPaRemapInfos / PostProcess 等 OM2 已明确不适配

# 3. HCCL Task 表驱动适配 需求分析&设计

## 3.1. 整体介绍

本特性涉及 codegen 编译期和 executor 运行时两个子系统：

```mermaid
flowchart TD
    subgraph Compile["编译期 (codegen)"]
        A["TaskDef (protobuf)"] --> B["HcclTaskCodeBuilder"]
        B --> C["Contribute()<br/>提取 HCCL 全部参数"]
        B --> D["RenderOpDefTableFields()<br/>→ kOpDefs[] 静态表<br/>task_data.hccl = HcclTaskParams"]
        B --> E["RenderDispatchOpCaseBody()<br/>→ DispatchOp case 分支<br/>地址解析 + 回调调用"]
    end

    Compile --> Load

    subgraph Load["运行时 (executor) — Load"]
        F["SetSoHandles(so_handles)<br/>SetTaskCallbacks(callbacks)"] --> G["CreateModel → Om2ModelCreate<br/>传入 task_callbacks"]
        G --> H["LoadModel → DispatchOp"]
        H --> I["case DISPATCH_HCCL:<br/>地址解析 → HcclRuntimeAddrs"]
        I --> J["reinterpret_cast&lt;HcclExecuteFunc&gt;<br/>ctx.task_callbacks-&gt;at('hccl')"]
        J --> K["回调(params, &addrs, stream, model_handle, model_id)<br/>↓ 内部通过 model_id 访问 executor 状态<br/>GetOrCreateFollowStreams<br/>dlsym PrepareTask + LoadTask<br/>if collective: aclrtCacheLastTaskExtendInfo"]
    end

    Load --> Cleanup

    subgraph Cleanup["运行时 (executor) — Cleanup"]
        L["遍历 stream_follow_streams_:<br/>dlsym UnloadTask"] --> M["aclmdlRIUnBindStream<br/>aclrtDestroyStream"]
        M --> N["destroy_func(&model_handle)"]
    end
```

外部依赖:

- `hcom_graph_adaptor.so`：HCCL 插件库，导出 `PrepareTask` / `LoadTask` / `UnloadTask` 函数
- `ops_kernel_manager`：在线场景 dlopen 插件库，封装 `map<string, void*>`，调用 `Om2ModelExecutor::SetSoHandles()`
- `Om2ModelExecutor`：接收 `task_callbacks` map 并透传给生成的 .so

将 `HcclTaskCodeBuilder` 从空实现改造为完整的表驱动 builder，使其 `SupportsTableDriven()` 返回 `true`。

核心思路：**codegen 只做地址解析和回调调用，HCCL 的全部运行时逻辑（follow stream 管理、PrepareTask、LoadTask、UnloadTask）由 executor 侧 C 回调函数实现，从流状态由 executor `Impl` 维护**。

编译期 codegen 提取全部 HCCL 参数（含 `hccl_type`/`dataType`/`count`/`rootId`/`reduce_op`/`private_def`/`zero_copy_flags` 等），编码到 `kOpDefs[].task_data.hccl`（`HcclTaskParams` 结构体）。运行时 `DispatchOp` 的 case body 中做地址解析，构造 `HcclRuntimeAddrs`，然后通过 `task_callbacks` map 查找回调函数指针，`reinterpret_cast` 后调用。回调函数由 executor 侧实现，内部用 `so_handles` + `mmDlsym` 调用 `PrepareTask`/`LoadTask`。

Unload 不经 codegen：executor 在 `Cleanup()` 中 `destroy_func` 之前直接遍历 `stream_follow_streams_` 执行 UnloadTask + UnBindStream + DestroyStream。

V1 运行时 `HcclTaskInfo` 生命周期与 om2 的对应关系：

```
V1                                              om2
Init()      → Contribute + GetOpDefBuildData (编译期提取全部参数到 kOpDefs)
Distribute() → RenderDispatchOpCaseBody (地址解析 + 回调调用)
              + Prepare 与 Load 在回调中合并调用 (运行时)
Release()   → executor Cleanup() 中遍历从流执行 UnloadTask (不经 codegen)
```

与当前 `KernelTaskCodeBuilder`（表驱动参考实现）的模式对比：

| 步骤 | KernelTaskCodeBuilder | HcclTaskCodeBuilder（本设计） |
|------|----------------------|------------------------------|
| TaskData 结构体 | `AicoreTaskData`（在 `task_code_builder.h`） | `HcclTaskData`（在 `task_code_builder.h`） |
| variant | `OpDefBuildData::task_specific` = `AicoreTaskData` | `OpDefBuildData::task_specific` = `HcclTaskData` |
| SupportsTableDriven | `return IsAicoreTask(semantic_)` | `return true` |
| GetTaskType | `return semantic_.task_type` | `return MODEL_TASK_HCCL`（= 6，对应 `DISPATCH_HCCL`） |
| GetOpDefBuildData | 构建 `OpDefBuildData` 含 `AicoreTaskData` | 构建 `OpDefBuildData` 含 `HcclTaskData`（含全部参数） |
| RenderOpDefTableFields | 调用基类 + 添加 `task_data.aicore` | 调用基类 + 添加 `task_data.hccl`（`HcclTaskParams`） |
| RenderDispatchOpCaseBody | setup + loop + distribution（aclrtLaunchKernel） | setup + loop + 构造 HcclRuntimeAddrs + 回调调用 |
| RenderInitResource | 不需要 | 不需要（executor 回调内部处理） |
| RenderReleaseResource | 不需要 | 不需要（executor Cleanup 直接处理） |
| 下发方式 | `aclrtLaunchKernel`（codegen 生成） | 回调函数（executor 实现，dlsym 调用） |

## 3.2. 功能需求

### 3.2.1. Codegen 模块

#### 3.2.1.1. 功能需求1：HCCL Task 语义提取（Contribute）

1. **介绍**

`Contribute` 在 codegen 阶段从 `TaskDef` 和 `OpDesc` 提取 HCCL task 的全部语义数据，存入 builder 私有成员，供后续 `GetOpDefBuildData` 使用。

2. **输入**

- `TaskDef`：包含 `kernel_hccl()`（`KernelHcclDef` proto）和 `private_def()`
- `OpDesc`：包含算子类型、数据类型、count、rootId 等属性
- `TaskSemanticContributeContext`：codegen 上下文，提供 `runtime`、`model_io`、`next_args_table_index` 等

3. **处理**

顺序与 V1 `HcclTaskInfo::Init()` 对齐：

| 步骤 | 提取内容 | 等价 V1 |
|------|---------|---------|
| 1 | `header_`（op_index, stream_id, op_name, op_type）via `FillTaskSemanticHeader` | — |
| 2 | `task_id`（全局递增） | `static atomic` |
| 3 | `private_def`（从 `task.private_def()` 拷贝） | `GetPrivateDefByTaskDef` |
| 4 | `hccl_type`（从 `KernelHcclDef.hccl_type()`） | `GetHcclType` |
| 5 | `dataType`（从 tensor descriptor 查表映射），`count`（512 对齐计算，含 ReduceScatter/AllGather 特殊处理），`rootId`，`reduce_op`（字符串→枚举映射） | `GetHcclDataType` + `GetHcclCount` + `GetAllRootId` + `GetHcclOperationType` |
| 6 | `used_stream_num`（从 `AttrUtils::GetInt(op_desc, "used_stream_num")`） | `SetFollowStream` |
| 7 | 地址解析：`ResolveInputAddrs` / `ResolveOutputAddrs` / `ResolveWorkspaceAddrs` | `UpdateIoAndWorkspaceAddrs` |
| 8 | 分配 `args_table_entry`（通过 `context.next_args_table_index`） | `Set args pointer` |
| 9 | `input_zero_copy_flags`, `output_zero_copy_flags`（从 `KernelHcclDef` 获取） | `InitZeroCopyInfos` |
| 10 | `input_size`（`GetInputsSize()`），`output_size`（`GetOutputsSize()`） | — |
| 11 | `is_collective_comm`（`IsCollectiveCommOp(op_type)`） | `IsCollectiveCommOp` |
| 12 | `has_overflow`（`AttrUtils::HasAttr(op_desc, GLOBALWORKSPACE_TYPE)`） | `SetOverflowAddrs` |
| 13 | 设置 `task_type_` = `MODEL_TASK_HCCL` | — |

输入校验：

- `TaskDef` 和 `OpDesc` 不能为空
- `dataType` 必须在 GE→HCCL 数据类型映射表中，否则 codegen 终止
- `private_def` 可为空（部分 HCCL 算子无 private_def）
- `used_stream_num` 获取失败或 <0 时设为 0
- `count` 依赖 tensor shape，仅静态 shape 可计算（OM2 约束），不支持动态 shape

4. **输出**

`OpDefBuildData` 被填充，`task_specific` 为 `HcclTaskData`（供 `RenderOpDefTableFields` 编码到 `kOpDefs[].task_data.hccl`）：

```cpp
struct HcclTaskData {
  // —— 算子标识 ——
  std::string op_kernel_lib_name;          // 算子 kernel lib 名称
  std::string op_type_name;                // 算子类型名称（如 HcomAllReduce）
  uint32_t task_id{0U};                    // 全局唯一 task ID（static atomic 递增）

  // —— HCCL 通信参数 ——
  std::string hccl_type;                   // HCCL 通信类型
  int32_t data_type{0};                    // 数据类型（GE DataType 枚举值）
  int32_t reduce_op{0};                    // Reduce 操作类型（HcclReduceOp 枚举值）
  int64_t count{0};                        // 通信元素个数（512 对齐）
  int64_t root_id{0};                      // Broadcast/Gather 的 root rank
  bool is_collective_comm{false};          // 是否为集合通信算子

  // —— 地址语义（ResolveInputAddrs / ResolveOutputAddrs / ResolveWorkspaceAddrs 解析结果）——
  std::vector<OpArgBuildData> ordered_args; // 逐地址语义（INPUT/OUTPUT/WORKSPACE + offset）
  uint32_t args_idx{0U};                   // args_table 索引（运行时 GetArgsInfo 用）
  uint64_t workspace_mem_size{0};          // workspace 大小

  // —— 流与资源配置 ——
  int64_t stream_id{0};                    // 主流 ID
  int64_t used_stream_num{0};              // 需要的从流数量
  uint32_t hccl_qos_cfg{0};                // QoS 配置
  bool has_overflow{false};                // 是否需要溢出检测地址

  // —— 二进制数据（静态嵌入 kOpDefs）——
  std::vector<uint8_t> private_def_data;   // private_def 原始数据
  std::vector<int32_t> input_zero_copy_flags;   // 输入零拷贝标志（长度 == ordered_args 中 INPUT 数量）
  std::vector<int32_t> output_zero_copy_flags;  // 输出零拷贝标志（长度 == ordered_args 中 OUTPUT 数量）
};
```

> `ordered_args` 中每个 `OpArgBuildData` 包含地址类型（`INPUT`/`OUTPUT`/`WORKSPACE`/`CONST_TENSOR`）和编译期解析的 offset。`RenderOpDefTableFields` 将 `ordered_args` 生成 `kOpDefs[].argsInfo[]`，`RenderDispatchOpCaseBody` 据此生成地址解析循环。`input_size`/`output_size`/`num_io_addrs` 由 `ordered_args` 推导得出，不再需要单独存储。

#### 3.2.1.2. 功能需求2：OpDef 表项生成（GetOpDefBuildData + RenderOpDefTableFields）

1. **介绍**

生成 `kOpDefs[]` 静态常量表中 HCCL task 对应的表项。全部 HCCL 参数（含 `hccl_type`/`dataType`/`count`/`private_def` 等）都编码到 `HcclTaskParams` 结构体中，作为 `task_data.hccl` union 成员。

2. **输入**

- builder 私有成员（来自 `Contribute` 阶段）
- `dispatch_type` 参数（= `DISPATCH_HCCL = 6`）

3. **处理**

遵循当前 builder 模式（参见 `KernelTaskCodeBuilder::GetOpDefBuildData` 和 `RenderOpDefTableFields`）：

**GetOpDefBuildData**：构建 `OpDefBuildData`，填充 `ordered_args`（`OpArgBuildData` 列表）和 `task_specific`（`HcclTaskData`，含全部 HCCL 参数）。

**RenderOpDefTableFields**：先调用基类 `TaskCodeBuilder::RenderOpDefTableFields(fields, dispatch_type)` 生成公共字段（`dispatch_type`、`op_name`、`argsInfo`），再追加 `task_data` 字段。`task_data.hccl` 的类型为 `HcclTaskParams`：

```cpp
struct HcclTaskParams {
  const char *op_name;                      // 算子名称
  const char *op_type;                      // 算子类型（如 HcomAllReduce）
  uint32_t task_id;                         // 全局唯一 task ID（static atomic 递增）
  const char *hccl_type;                    // HCCL 通信类型
  int32_t data_type;                        // 数据类型（GE DataType 枚举值）
  int32_t reduce_op;                        // Reduce 操作类型（HcclReduceOp 枚举值）
  int64_t count;                            // 通信数据元素个数（512 对齐）
  int64_t root_id;                          // Broadcast/Gather 的 root rank
  uint64_t workspace_mem_size;              // workspace 大小
  const uint8_t *private_def;               // private_def 数据（静态嵌入）
  uint32_t private_def_len;                 // private_def 长度
  const int32_t *input_zero_copy_flags;     // 输入零拷贝标志数组（静态嵌入）
  uint32_t input_zero_copy_flags_len;       // 输入零拷贝标志数组长度
  const int32_t *output_zero_copy_flags;    // 输出零拷贝标志数组（静态嵌入）
  uint32_t output_zero_copy_flags_len;      // 输出零拷贝标志数组长度
  uint32_t hccl_qos_cfg;                    // HCCL QoS 配置
  int64_t used_stream_num;                  // 需要的从流数量
  int64_t stream_id;                        // 主流 ID
  bool is_collective_comm;                  // 是否为集合通信算子
  bool has_overflow;                        // 是否有溢出检测
  uint32_t args_idx;                        // args_table 索引
  uint32_t num_io_addrs;                    // IO 地址总数
  uint32_t input_size;                      // 输入数量
  uint32_t output_size;                     // 输出数量
};
```

- 指针字段（`private_def`/`input_zero_copy_flags`/`output_zero_copy_flags`）指向 codegen 生成的 `static const` 数组
- 字符串字段（`op_name`/`op_type`/`hccl_type`）指向编译期字符串字面量

4. **输出**

codegen 生成 `kOpDefs[]` 中的一条完整表项。以 HcomAllReduce 为例：

```cpp
// codegen 生成：static const 数据
static const uint8_t __hccl_priv_0[] = {0x08, 0x01, ...};           // private_def
static const int32_t __hccl_izf_0[] = {0, 0};                       // input_zero_copy_flags
static const int32_t __hccl_ozf_0[] = {0};                          // output_zero_copy_flags
static const OpArgInfo __hccl_args_0[] = {                           // argsInfo[]
    {OpArgType::INPUT,  {.offset = 0x0000}},                          // input[0]
    {OpArgType::INPUT,  {.offset = 0x1000}},                          // input[1]
    {OpArgType::OUTPUT, {.offset = 0x2000}},                          // output[0]
    {OpArgType::WORKSPACE, {.offset = 0x0080}},                       // workspace[0]
};

// kOpDefs[] 表项
const OpDef kOpDefs[] = {
    // ... 其他 op ...
    {
        .dispatch_type = DISPATCH_HCCL,             // = 6
        .op_name       = "allreduce_0",
        .argsInfo      = __hccl_args_0,             // → argsInfo[]
        .task_data     = {
            .hccl = {                               // HcclTaskParams
                .op_name                  = "allreduce_0",
                .op_type                  = "HcomAllReduce",
                .task_id                  = 0,
                .hccl_type                = "hcom_all_reduce",
                .data_type                = DT_FLOAT,
                .reduce_op                = HCCL_REDUCE_SUM,
                .count                    = 1024,
                .root_id                  = -1,
                .workspace_mem_size       = 8192,
                .private_def              = __hccl_priv_0,
                .private_def_len          = sizeof(__hccl_priv_0),
                .input_zero_copy_flags    = __hccl_izf_0,
                .input_zero_copy_flags_len = 2,
                .output_zero_copy_flags   = __hccl_ozf_0,
                .output_zero_copy_flags_len = 1,
                .hccl_qos_cfg             = 0,
                .used_stream_num          = 1,
                .stream_id                = 0,
                .is_collective_comm       = true,
                .has_overflow             = false,
                .args_idx                 = 0,
                .num_io_addrs             = 4,       // 2 in + 1 out + 1 ws
                .input_size               = 2,
                .output_size              = 1,
            }
        }
    },
};
```

> `dispatch_type`、`op_name`、`argsInfo` 由基类 `TaskCodeBuilder::RenderOpDefTableFields` 生成。`task_data.hccl` 由 `HcclTaskCodeBuilder` 追加，字段值从 `HcclTaskData`（Contribute 输出）编码，`InitListWithDesignators` 指定 union 分支。指针字段指向同文件内的 `static const` 数组。

#### 3.2.1.3. 功能需求3：DispatchOp HCCL case 分支生成（RenderDispatchOpCaseBody）

1. **介绍**

生成 `switch(dispatch_type) { case DISPATCH_HCCL: ... }` 的执行体代码。`BuildDispatchOp`（`load_and_run_file_code_generator.cc:339-383`）遍历所有 `SupportsTableDriven()` 为 true 的 builder，按 `GetTaskType()` 去重后为每种类型生成一个 case，case body 由 `RenderDispatchOpCaseBody` 生成。

生成的代码做三件事：**地址解析 → 构造 `HcclRuntimeAddrs` → 调用回调函数**。不生成 `GETaskInfo` 构造、不生成 dlsym 调用。

2. **输入**

- `OpDef` 结构定义（含 `task_data.hccl` = `HcclTaskParams`）
- `DispatchOpContext` 结构定义（含 `task_callbacks` / `model_handle` / `stream` / `model_id`）
- `task_callbacks`：`map<string, void*>`，key 为 `"hccl"`，value 为回调函数指针

3. **处理**

生成的 case body 分为三个阶段：

```
阶段1 — 前置声明:
  ArgsInfo *args_info = ctx.args_table.GetArgsInfo(op->task_data.hccl.args_idx)
  if (args_info == nullptr) return ACL_ERROR_FAILURE;
  声明 ordered_io_addrs (std::vector<uint64_t>)

阶段2 — 地址解析循环:
  for (j = 0; j < op->task_data.hccl.num_io_addrs; j++)
    switch (argsInfo[j].type):
      INPUT/OUTPUT/CONST_TENSOR → addr = (uint64_t)(ctx.total_dev_mem_ptr + argsInfo[j].addr.offset)
      WORKSPACE                 → addr = (uint64_t)(ctx.total_dev_mem_ptr + argsInfo[j].addr.offset)
      default                   → addr = 0
    ordered_io_addrs.push_back(addr)

阶段3 — 构造 HcclRuntimeAddrs + 回调调用:
  HcclRuntimeAddrs addrs = {
    .input_addrs = ordered_io_addrs.data(),
    .input_count = op->task_data.hccl.input_size,
    .output_addrs = ordered_io_addrs.data() + input_size,
    .output_count = op->task_data.hccl.output_size,
    .workspace_addrs = ordered_io_addrs.data() + input_size + output_size,
    .workspace_count = ...,
    .overflow_addr = op->task_data.hccl.has_overflow ? ctx.overflow_addr : nullptr
  };
  auto fn = reinterpret_cast<int32_t (*)(const HcclTaskParams*, const HcclRuntimeAddrs*,
                                          aclrtStream, aclmdlRI, uint32_t)>(
      ctx.task_callbacks->at("hccl"));
  int32_t ret = fn(&op->task_data.hccl, &addrs, ctx.stream, ctx.model_handle,
                   ctx.model_id);
  if (ret != 0) return ACL_ERROR_FAILURE;
  break;
```

异常处理：

- `args_info` 为空 → 返回 `ACL_ERROR_FAILURE`
- `task_callbacks` 为空或未找到 `"hccl"` key → 返回 `ACL_ERROR_FAILURE`
- 回调函数返回非 0 → 返回 `ACL_ERROR_FAILURE`

4. **输出**

codegen 生成 `DispatchOp` 函数中的 `case DISPATCH_HCCL` 分支，以下为最终 .cc 文件中的实际代码：

```cpp
case DISPATCH_HCCL: {
  // 阶段1: 获取地址元数据
  ArgsInfo *args_info = ctx.args_table.GetArgsInfo(op->task_data.hccl.args_idx);
  if (args_info == nullptr) {
    return ACL_ERROR_FAILURE;
  }
  std::vector<uint64_t> ordered_io_addrs;

  // 阶段2: 地址解析循环（HCCL 仅 INPUT/OUTPUT/WORKSPACE，统一 base + offset）
  for (uint32_t j = 0; j < op->task_data.hccl.num_io_addrs; j++) {
    ordered_io_addrs.push_back(
        reinterpret_cast<uint64_t>(ctx.total_dev_mem_ptr) + args_info[j].addr.offset);
  }

  // 阶段3: 构造 HcclRuntimeAddrs + 调用回调
  HcclRuntimeAddrs addrs = {
    .input_addrs      = reinterpret_cast<void**>(ordered_io_addrs.data()),
    .input_count      = op->task_data.hccl.input_size,
    .output_addrs     = reinterpret_cast<void**>(ordered_io_addrs.data() + op->task_data.hccl.input_size),
    .output_count     = op->task_data.hccl.output_size,
    .workspace_addrs  = reinterpret_cast<void**>(ordered_io_addrs.data() + op->task_data.hccl.input_size + op->task_data.hccl.output_size),
    .workspace_count  = op->task_data.hccl.num_io_addrs - op->task_data.hccl.input_size - op->task_data.hccl.output_size,
    .overflow_addr    = op->task_data.hccl.has_overflow ? ctx.overflow_addr : nullptr,
  };

  auto fn = reinterpret_cast<int32_t (*)(const HcclTaskParams*, const HcclRuntimeAddrs*,
                                          aclrtStream, aclmdlRI, uint32_t)>(
      ctx.task_callbacks->at("hccl"));
  int32_t ret = fn(&op->task_data.hccl, &addrs, ctx.stream, ctx.model_handle,
                   ctx.model_id);
  if (ret != 0) {
    return ACL_ERROR_FAILURE;
  }
  break;
}
```

> 生成的代码不包含 `GETaskInfo` 构造、dlsym 调用和 follow stream 管理——这些全部由 executor 侧回调函数内部处理。codegen 仅生成地址解析 + 回调调用。

#### 3.2.1.4. 功能需求4：HCCL Stream RT_STREAM_FORCE_COPY 标志设置

1. **介绍**

V1 `DavinciModel::CollectHcomRelatedStreams` 对 HCCL 通信算子的主流设置 `RT_STREAM_FORCE_COPY` 标志。OM2 在 codegen 阶段 `Om2CodegenModelBuilder::UpdateStreamFlag` 中生成等价配置。

2. **输入**

- `OpDesc`：提供算子类型
- `stream_id`：主流 stream id
- 已有 stream flags 配置

3. **处理**

`UpdateStreamFlag`（`om2_codegen_model_builder.cc:380-412`）当前仅处理 `STREAMACTIVE`、`STREAMSWITCH`、`huge_stream` 三种情况。需增加 HCCL 检测：遍历 op_list，若算子类型为 HCOM 算子（`HcomAllReduce`/`HcomBroadcast`/`HcomAllGather`/`HcomReduceScatter`/`HcomReduce`/`HcomSend`/`HcomReceive`/`HcomAllToAll`/...）或 Horovod 算子（`HVDCALLBACK*`/`HVDWAIT`），在 `stream_flag_values[stream_id]` 中设置 `RT_STREAM_PERSISTENT|RT_STREAM_FORCE_COPY`。

4. **输出**

生成的 stream 配置中，HCCL 主流的 flags 包含 `RT_STREAM_FORCE_COPY`（与 `RT_STREAM_PERSISTENT` 组合）。

### 3.2.2. Executor 模块

#### 3.2.2.1. 功能需求5：HCCL Task 回调执行（Prepare + Load）

1. **介绍**

回调函数 `HcclExecuteTask` 在 `DispatchOp` 的 case body 中被调用，负责 HCCL task 的运行时下发。回调编译在 executor .so 中，存入 `task_callbacks` map。

2. **输入**

- `HcclTaskParams`：codegen 编译期提取的全部静态参数
- `HcclRuntimeAddrs`：codegen 地址解析后构造的运行时地址
- `aclrtStream`：主流
- `aclmdlRI`：RtModel handle（用于从流绑定）
- `uint32_t model_id`：模型 ID（回调内部通过此 ID 查 executor 维护的从流状态）

3. **处理**

```
1. GetOrCreateFollowStreams(model_id, stream_id, used_stream_num, model_handle)
   - 仅 HCOM 算子需要从流（used_stream_num > 0）
   - 按 (model_id, stream_id) 共享：同主流多 task 复用已有从流
   - std::lock_guard 保护，flags = RT_STREAM_PERSISTENT | RT_STREAM_FORCE_COPY
     (+ RT_STREAM_OVERFLOW 若 overflow detection 开启)
2. 构造 GETaskKernelHcclInfo（从 params 填充全部字段）
3. dlsym(so_handles_, "hcom_graph_adaptor", "PrepareTask") → 调用
4. dlsym(so_handles_, "hcom_graph_adaptor", "LoadTask") → 调用
5. 记录 loaded_task_ids_.insert({model_id, task_id})
6. if collective: aclrtCacheLastTaskExtendInfo
```

4. **输出**

HCCL task 完成 Prepare 和 Load，通信操作已下发到流。从流状态注册到 `stream_follow_streams_`，task ID 注册到 `loaded_task_ids_`。

5. **异常处理**

- `so_handles_` 未找到 `"hcom_graph_adaptor"` → 返回 `ACL_ERROR_FAILURE`
- `mmDlsym` 返回 nullptr → 返回 `ACL_ERROR_FAILURE`
- `PrepareTask`/`LoadTask` 返回非 0 → 返回 `ACL_ERROR_FAILURE`

#### 3.2.2.2. 功能需求6：从流管理与生命周期清理（Cleanup）

1. **介绍**

executor `Cleanup()` 中负责 HCCL task 的卸载和从流销毁。从流按主流共享，每条流只解绑销毁一次。

2. **处理**

```
Cleanup() 中 destroy_func 之前:
  1. 遍历 loaded_task_ids_:
       dlsym UnloadTask → 调用（逐个 task 卸载）
       失败时记录日志但不中断
     loaded_task_ids_.clear()
  2. 遍历 stream_follow_streams_[model_id]（按主流去重）:
       aclmdlRIUnBindStream(model_handle, stream)
       aclrtDestroyStream(stream)
     stream_follow_streams_.erase(model_id)
```

3. **约束**

- UnloadTask + UnBindStream + DestroyStream 必须在 `destroy_func`（内部 `aclmdlRIDestroy`）之前执行

4. **异常处理**

- `UnloadTask` 失败时记录日志但不中断 Cleanup 流程

## 3.3. 非功能需求

### 3.3.1. 可维护性

- HCCL 表驱动 builder 与其他 builder 共享基类 `TaskCodeBuilder`，地址解析逻辑复用基类 `BuildOpArgList` 方法
- 新增 `HcclTaskData` 与 `AicoreTaskData` 平行，加入 `OpDefBuildData::task_specific` variant
- 遵循 `KernelTaskCodeBuilder` 建立的表驱动模式（`SupportsTableDriven` + `GetOpDefBuildData` + `RenderOpDefTableFields` + `RenderDispatchOpCaseBody`）
- codegen 与 executor 职责分离：codegen 只做地址解析和回调调用，HCCL 运行时逻辑全部在 executor 侧 C 回调函数中实现

### 3.3.2. 可测试性

- `HcclTaskCodeBuilder` 各方法可独立 UT 测试
- 回调函数可独立 UT 测试（mock dlopen handle + dlsym 返回的函数指针）
- 可构造含 HCCL 算子的 ComputeGraph + TaskDef 进行 ST 测试

### 3.3.3. 可靠性

- HCCL 参数解析失败时需明确报错并终止 codegen
- `private_def` 为空时需正确处理（部分 HCCL 算子无 private_def）
- 回调函数返回错误时需中断 Load 流程
- UnloadAll 失败时记录日志但不中断 Cleanup 流程

### 3.3.4. 平台化要求

本特性不区分芯片。HCCL 插件在各平台下统一提供 `PrepareTask` / `LoadTask` / `UnloadTask` C 接口。executor 侧通过 `so_handles` + `mmDlsym` 动态调用。

### 3.3.5. 特性交叉分析

详见 [cross_feature_check.md](../zh/design/cross_feature_check.md)

| 场景 | 适用性 | 说明 |
|------|--------|------|
| 静态 Shape | 适用 | OM2 本身是静态编译产物 |
| 动态 Shape | 不适用 | OM2 codegen 仅用于静态编译 |
| 动态 Shape 静态子图（图拆分） | 适用 | 静态子图含 HCCL 算子时生效 |
| 离线场景（atc 编译） | 适用 | codegen 生成 .so |
| 在线场景（框架适配） | 不适用 | 未支持 |

## 3.4. 性能

### 3.4.1. 模型编译时长

codegen 阶段新增 HCCL task 的 `Contribute` / `Render` 逻辑，对编译时长影响极小（仅遍历 OpDesc 属性和 TaskDef 字段）。不影响 optimizeStage1 / optimizeStage2 / build 阶段。

### 3.4.2. OM大小和加载占用内存

- `kOpDefs[]` 表新增 HCCL 表项，每个 HCCL task 增加约 300-600 字节静态常量（含 `private_def` 数据和 `zero_copy_flags` 数组）
- `private_def` 通常较小（几十到几百字节），对 OM 大小影响可忽略
- `stream_follow_streams_` 和 `GETaskKernelHcclInfo` 在 executor 侧分配，不在 OM 中

### 3.4.3. 执行性能

- Load 阶段 `DispatchOp` 按 `dispatch_type` 走 switch-case，HCCL case 与 AICORE case 同级开销
- 地址解析循环与 AICORE 完全相同，无额外开销
- 回调函数调用为一次间接函数调用（`reinterpret_cast` 后直接调用），dlsym 在回调内部做，首次调用后可缓存函数指针
- follow stream 创建在 `GetOrCreateFollowStreams` 首次遇到新主流时执行（一次性开销），后续同主流 task 直接复用

## 3.5. 接口设计

### 3.5.1. 新增/修改接口描述

本特性不新增对外接口，仅修改 codegen 内部接口和 executor 内部接口：

| 接口 | 类型 | 说明 |
|------|------|------|
| `HcclTaskCodeBuilder::Contribute` | override | 从基类默认实现改为完整实现（提取 HCCL 全部参数） |
| `HcclTaskCodeBuilder::SupportsTableDriven` | override | 从默认 `false` 改为 `return true` |
| `HcclTaskCodeBuilder::GetTaskType` | override | 返回 `MODEL_TASK_HCCL`（= 6） |
| `HcclTaskCodeBuilder::GetOpDefBuildData` | override | 返回含 `HcclTaskData` 的 `OpDefBuildData` |
| `HcclTaskCodeBuilder::RenderOpDefTableFields` | override | 调用基类 + 生成 `task_data.hccl`（`HcclTaskParams`）字段 |
| `HcclTaskCodeBuilder::RenderDispatchOpCaseBody` | override | 生成 case body（地址解析 + `HcclRuntimeAddrs` 构造 + 回调调用） |
| `HcclTaskCodeBuilder::RenderDistribution` | override | 保持空实现（表驱动模式下不调用） |
| `HcclTaskCodeBuilder::RenderDistHelper` | override | 保持空实现（不生成辅助函数） |
| `Om2CodegenModelBuilder::UpdateStreamFlag` | 修改 | 新增 HCCL stream 的 `RT_STREAM_FORCE_COPY` 标志检测 |
| `Om2ModelExecutor::SetTaskCallbacks` | 新增 | 接收 `map<string, void*>` 回调函数指针 map |
| `Om2ModelExecutor::SetSoHandles` | 新增 | 接收 `map<string, void*>` dlopen handle map（executor 私有，供回调 dlsym 用） |
| `Om2ModelCreate` 签名 | 修改 | `so_handles` 参数 → `task_callbacks` |
| `kSupportedTaskTypes` | 修改 | 新增 `MODEL_TASK_HCCL` |
| `HcclExecuteTask` | 新增 | C 回调函数，Prepare 与 Load 合并调用，存入 `task_callbacks` map |

### 3.5.2. 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
| ---------- | ------------ | :----------- |
| **接口说明** | 接口是否需要评审 | 否（内部接口） |
| **接口说明** | 是否需要补充资料说明 | 否 |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等的说明 | 否（内部接口） |
| **接口兼容** | 接口行为兼容性 | 否（新增 override，不影响已有行为） |
| **接口兼容** | 接口有无兼容性 | 否 |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | 是（`UnloadAll` 必须在 `destroy_func` 之前调用） |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | 是（Contribute 中参数解析失败需报错） |
| **接口约束** | 是否需要设计单独的测试用例 | 是 |

## 3.6. 软件设计

### 3.6.1. 关键数据结构

#### HcclTaskData（`task_code_builder.h` 新增）

> `OpDefBuildData::task_specific` 的 HCCL variant，Contribute 的输出。完整定义见 [3.2.1.1. 功能需求1](#3211-功能需求1hccl-task-语义提取contribute)。

#### OpDefBuildData variant 扩展（`task_code_builder.h`）

```cpp
struct OpDefBuildData {
  std::vector<OpArgBuildData> ordered_args;
  std::variant<std::monostate,
               AicoreTaskData,   // KERNEL (AICORE)
               HcclTaskData      // HCCL（新增）
              > task_specific;
};
```

#### HcclTaskParams（`stable_part_provider.cc` 预定义）

> `kOpDefs[].task_data.hccl` 的类型，完整定义见 [3.2.1.2. 功能需求2](#3212-功能需求2opdef-表项生成getopdefbuilddata--renderopdeftablefields)。

#### HcclRuntimeAddrs（`stable_part_provider.cc` 预定义）

> 运行时地址，codegen 地址解析后构造，传给回调函数。

```cpp
struct HcclRuntimeAddrs {
  void **input_addrs;
  uint32_t input_count;
  void **output_addrs;
  uint32_t output_count;
  void **workspace_addrs;
  uint32_t workspace_count;
  void *overflow_addr;
};
```

#### HcclExecuteFunc 回调签名

```cpp
using HcclExecuteFunc = int32_t (*)(const HcclTaskParams *params,
                                      const HcclRuntimeAddrs *addrs,
                                      aclrtStream main_stream,
                                      aclmdlRI model_handle,
                                      uint32_t model_id);
```

所有数据从入参传入：
- `params`：codegen 编译期提取的 HCCL 全部参数（从 `kOpDefs[op_idx].task_data.hccl`）
- `addrs`：codegen 地址解析后构造的运行时地址
- `main_stream`：从 `DispatchOpContext.stream`
- `model_handle`：从 `DispatchOpContext.model_handle`（新增）
- `model_id`：从 `DispatchOpContext.model_id`（已有），回调内部通过 `model_id` 访问 executor 维护的从流状态

#### OpDef union 扩展（`stable_part_provider.cc`）

```cpp
struct OpDef {
  OpDispatchType dispatch_type;
  const char *op_name;
  const OpArgInfo *argsInfo;
  union {
    struct { ... } aicore;    // 现有
    struct { ... } aicpu;     // 现有
    HcclTaskParams hccl;      // HCCL — 新增（含全部参数）
  } task_data;
};
```

#### OpDispatchType 枚举扩展（`stable_part_provider.cc`）

```cpp
enum OpDispatchType : uint32_t {
    DISPATCH_AICORE = 0,        // AI Core / AICPU 算子执行
    DISPATCH_HCCL = 6,          // HCCL 通信算子（新增，与 MODEL_TASK_HCCL 枚举值一致）
};
```

> **说明**：`DISPATCH_HCCL = 6` 与 `MODEL_TASK_HCCL` 枚举值一致，因为 `BuildDispatchOp` 使用 `static_cast<uint32_t>(builder->GetTaskType())` 作为 case 标签，`GetTaskType()` 返回 `MODEL_TASK_HCCL = 6`。

#### DispatchOpContext 扩展（`stable_part_provider.cc`）

```cpp
struct DispatchOpContext {
  // ... 现有字段（total_dev_mem_ptr, session_scope_mem_ptr, constants, args_table,
  //     func_handles, stream, model_id, instance_handle, event_id_mem_map,
  //     dev_dynamic_mem_ptrs, overflow_addr）...
  aclmdlRI model_handle;                                   // 新增（回调需要绑定 follow stream）
  const std::map<std::string, void*> *task_callbacks;      // 新增（替换 so_handles）
};
```

#### Om2ModelCreate 签名变更（`stable_part_provider.cc`）

```
当前:  Om2ModelCreate(..., void *instance_handle,
                     const std::map<std::string, void*> *so_handles)

新:    Om2ModelCreate(..., void *instance_handle,
                     const std::map<std::string, void*> *task_callbacks)
```

生成的 `Om2ModelCreate` 内部：
```cpp
if (task_callbacks != nullptr) { obj->task_callbacks_ = *task_callbacks; }
```

#### Om2Model 类成员变更（`interface_file_code_generator.cc` 生成）

```
移除:
  std::map<std::string, void*> so_handles_;
  std::map<int64_t, std::vector<aclrtStream>> hccl_follow_stream_map_;
  std::vector<GETaskKernelHcclInfo> hccl_infos_;

新增:
  std::map<std::string, void*> task_callbacks_;
```

#### Om2ModelClassGeneratorBase VarRef 变更（`om2_model_class_generator_base.h/.cc`）

```
移除:
  VarRef so_handles_;
  VarRef hccl_follow_stream_map_;
  VarRef hccl_infos_;

新增:
  VarRef task_callbacks_;
```

#### Executor 侧回调实现（`runtime/om2/om2_model_executor.cc`）

回调函数编译在 executor .so 中，存入 `task_callbacks` map。回调内部通过 `model_id` 访问 `Impl` 维护的从流状态（`so_handles_` 在 `Impl` 中已有，可直接用）。

```cpp
// C 回调（存入 task_callbacks_ map，"hccl" key）
int32_t HcclExecuteTask(const HcclTaskParams *params, const HcclRuntimeAddrs *addrs,
                         aclrtStream main_stream, aclmdlRI model_handle,
                         uint32_t model_id);
```

回调内部逻辑：
1. 通过 `model_id` 查 executor 侧 registry 获取从流状态
2. `GetOrCreateFollowStreams`（按主流共享 + mutex 保护）
3. `dlsym PrepareTask` + `dlsym LoadTask`
4. `if collective: aclrtCacheLastTaskExtendInfo`

#### Om2ModelExecutor::Impl 成员变更（`om2_model_executor.cc`）

```
保留:
  std::map<std::string, void*> so_handles_;              // 私有，供回调 dlsym 用

新增:
  std::map<std::string, void*> task_callbacks_;          // 传给 .so
  // model_id → (stream_id → streams) — 按主流共享从流，Cleanup 时解绑销毁
  std::map<uint32_t, std::map<int64_t, std::vector<aclrtStream>>> stream_follow_streams_;
  std::set<std::pair<uint32_t, uint32_t>> loaded_task_ids_;  // (model_id, task_id)，供 Unload 遍历
  std::mutex follow_stream_mutex_;                       // 保护从流创建（与 V1 hccl_follow_stream_mutex_ 等价）
```

### 3.6.2. 关键技术/算法

#### 整体数据流

```
编译期:
  TaskDef + OpDesc → Contribute → builder 私有成员（全部 HCCL 参数）
    → GetOpDefBuildData → HcclTaskData
    → RenderOpDefTableFields → kOpDefs[].task_data.hccl (HcclTaskParams)
    → RenderDispatchOpCaseBody → DispatchOp 的 case DISPATCH_HCCL body
      （地址解析 → HcclRuntimeAddrs → 回调调用）

运行时 executor Load:
  1. SetSoHandles(so_handles) → impl_->so_handles_（私有）
  2. SetTaskCallbacks(callbacks) → impl_->task_callbacks_
  3. CreateModel → Om2ModelCreate(..., &task_callbacks_)
     → obj->task_callbacks_ = *task_callbacks_
  4. LoadModel → DispatchOp → case DISPATCH_HCCL:
     地址解析 → HcclRuntimeAddrs
     fn = reinterpret_cast<HcclExecuteFunc>(ctx.task_callbacks->at("hccl"))
     fn(params, &addrs, ctx.stream, ctx.model_handle, ctx.model_id)
       ↓ 回调到 executor
       通过 model_id 查 registry → GetOrCreateFollowStreams（按主流共享，已存在则复用）
       dlsym PrepareTask + dlsym LoadTask（Prepare 与 Load 合并调用）
       if collective: aclrtCacheLastTaskExtendInfo

运行时 executor Cleanup:
  1. 遍历 loaded_task_ids_:
       dlsym UnloadTask → 调用（逐个 task 卸载）
     loaded_task_ids_.clear()
  2. 遍历 stream_follow_streams_[model_id]（按主流去重）:
       aclmdlRIUnBindStream + aclrtDestroyStream（每条从流只销毁一次）
     stream_follow_streams_.erase(model_id)
  3. destroy_func(&model_handle)（现有：delete Om2Model → ReleaseResources）
  4. mmDlclose(so_handle)（现有）
```

#### task_callbacks 透传

```
executor Impl:
  so_handles_ (已有)
  task_callbacks_ = {"hccl": &HcclExecuteTask}

  CreateModel:
    create_func(..., &task_callbacks_)

生成的 .so:
  Om2ModelCreate(..., const map *task_callbacks):
    obj->task_callbacks_ = *task_callbacks

  Load() → DispatchOp(op, DispatchOpContext{
      ..., stream, model_id, instance_handle, ...,
      model_handle_,               ← 新增
      task_callbacks_.Addr(),      ← 新增
  })

  case DISPATCH_HCCL:
    fn = reinterpret_cast<HcclExecuteFunc>(ctx.task_callbacks->at("hccl"))
    fn(&op->task_data.hccl, &addrs, ctx.stream, ctx.model_handle,
       ctx.model_id)
```

#### Executor 侧回调实现逻辑

```
HcclExecuteTask(params, addrs, main_stream, model_handle, model_id):
  1. GetOrCreateFollowStreams(model_id, params->stream_id, params->used_stream_num,
                               model_handle) → follow_streams
      - 仅 HCOM 算子需要从流（params->used_stream_num > 0）
      - 按 (model_id, stream_id) 共享：同主流多 task 复用已有从流
      - std::lock_guard<std::mutex> 保护
      - flags: RT_STREAM_PERSISTENT | RT_STREAM_FORCE_COPY
        (+ RT_STREAM_OVERFLOW 若 overflow detection 开启)
      - aclrtCreateStreamWithFlag 创建 → aclmdlRIBindStream 绑定到 model_handle
  2. 构造 GETaskKernelHcclInfo（从 params 填充全部静态字段）
      - hcclStreamList = follow_streams
      - inputDataAddr / inputDataAddrs / outputDataAddrs
      - if has_overflow: global_workspace_addr = {addrs->overflow_addr}
  3. 构造 GETaskInfo（id, type=MODEL_TASK_HCCL, stream, kernelHcclInfo, privateDef, privateDefLen）
  4. dlsym(so_handles_, "hcom_graph_adaptor", "PrepareTask") → 调用
  5. dlsym(so_handles_, "hcom_graph_adaptor", "LoadTask") → 调用
  6. 记录 loaded_task_ids_.insert({model_id, params->task_id})
  7. if params->is_collective_comm:
     aclrtCacheLastTaskExtendInfo("{\"taskType\":\"communication\"}", ...)

GetOrCreateFollowStreams(model_id, stream_id, used_stream_num, model_handle):
  1. std::lock_guard<std::mutex> lock(impl->follow_stream_mutex_)
  2. 查找 impl->stream_follow_streams_[model_id][stream_id]
  3. 若已存在且容量足够 → 直接返回已有从流（复用）
  4. 若已存在但容量不足 → 复用已有 + 补充创建差额
  5. 若不存在 → 全部新建
  6. 创建单个从流:
     - flags = RT_STREAM_PERSISTENT | RT_STREAM_FORCE_COPY
     - if (GetContext().IsOverflowDetectionOpen()) flags |= RT_STREAM_OVERFLOW
     - aclrtCreateStreamWithFlag(&stream, flags)
     - aclmdlRIBindStream(model_handle, stream, ACL_MODEL_STREAM_FLAG_DEFAULT)
  7. 保存到 impl->stream_follow_streams_[model_id][stream_id]
```

#### executor Cleanup 中 Unload 逻辑

```
Cleanup():
  1. // 卸载所有 task
  遍历 impl->loaded_task_ids_:
    构造 GETaskInfo（id, type=MODEL_TASK_HCCL, kernelHcclInfo, privateDef, privateDefLen）
    dlsym(so_handles_, "hcom_graph_adaptor", "UnloadTask") → 调用
    失败时记录日志但不中断
  loaded_task_ids_.clear()

  2. // 销毁从流（按 stream_id 去重，每条流只销毁一次）
  遍历 impl->stream_follow_streams_[model_id]:
    遍历 streams:
      aclmdlRIUnBindStream(model_handle, stream)
      aclrtDestroyStream(stream)
  stream_follow_streams_.erase(model_id)

  3. destroy_func(&model_handle)  // 现有
  4. mmDlclose(so_handle)         // 现有
```

> **设计要点**：从流与 task 分离管理。多个 task 共享同一主流的从流，所以 Cleanup 分两步——先逐个 task 调 UnloadTask，再按主流去重销毁从流，避免同一条流被多次 UnBindStream/DestroyStream。

#### UnloadAll 调用时序

```
Cleanup() 修改后:
  1. dump_manager_.reset()                          // 现有
  2. 遍历 loaded_task_ids_: dlsym UnloadTask          // 新增
  3. 遍历 stream_follow_streams_: UnBindStream + DestroyStream  // 新增
     ↑ 必须在 destroy_func 之前，因为 follow stream 绑定在 RtModel 上
  4. destroy_func(&model_handle)                    // 现有：delete Om2Model → ReleaseResources → aclmdlRIDestroy
  5. mmDlclose(so_handle)                           // 现有
  6. 其他清理                                        // 现有
```

> **为什么必须在 `destroy_func` 之前**：follow stream 在回调中通过 `aclmdlRIBindStream(model_handle, stream, ...)` 绑定到 RtModel。`destroy_func` 内部 `ReleaseResources` 会调用 `aclmdlRIDestroy(model_handle_)`，RtModel 销毁后 `aclmdlRIUnBindStream` 会失败。顺序必须是：`UnloadTask` → `UnBindStream` → `DestroyStream` → `aclmdlRIDestroy`。

#### 与现有表驱动 builder 的复用

| 组件 | AICORE (KernelTaskCodeBuilder) | HCCL (HcclTaskCodeBuilder) | 复用程度 |
|------|------|------|---------|
| `argsInfo[]` 地址解析 | 完整 switch-case（13 种 OpArgType） | 仅 4 种类型 | 简化复用 |
| `BuildOpArgList`（基类方法） | 使用 | 使用 | 100% |
| 下发方式 | `aclrtLaunchKernel`（codegen 生成） | 回调函数（executor 实现） | 全新 |
| `RenderInitResource` | 不需要 | 不需要 | — |
| `RenderReleaseResource` | 不需要 | 不需要 | — |
| TaskData 结构体 | `AicoreTaskData` | `HcclTaskData` | 平行 |
| OpDef union 成员 | `task_data.aicore` | `task_data.hccl`（`HcclTaskParams`） | 平行 |

### 3.6.3. 流程设计

#### Contribute 流程

```
HcclTaskCodeBuilder::Contribute(context)
  ├─ FillTaskSemanticHeader(context, header_) —— 基类方法
  ├─ task_type_ = MODEL_TASK_HCCL
  ├─ 分配 task_id
  ├─ 解析 private_def
  ├─ 解析 KernelHcclDef: hccl_type
  ├─ 解析 OpDesc 属性: dataType, count, rootId, reduce_op
  ├─ 解析 used_stream_num
  ├─ 解析 zero_copy_flags
  ├─ 解析 is_collective_comm
  ├─ 解析 has_overflow
  ├─ ResolveTaskAddrs (ResolveInputAddrs / ResolveOutputAddrs / ResolveWorkspaceAddrs)
  └─ 分配 args_table_entry
```

#### RenderDispatchOpCaseBody 流程

```
RenderDispatchOpCaseBody(items)
  ├─ 阶段1: BuildDispatchSetup — 前置声明（args_info, ordered_io_addrs）
  ├─ 阶段2: BuildDispatchLoop — 地址解析循环
  └─ 阶段3: 构造 HcclRuntimeAddrs + 查找 task_callbacks["hccl"] + reinterpret_cast + 调用
```

#### executor Load 流程

```
Om2ModelExecutor::Load(model_data, load_arg, session_id)
  ├─ ParseModel
  ├─ LoadSharedObject (dlopen .so)
  ├─ ResolveSymbols (dlsym Om2ModelCreate 等)
  ├─ CreateDumpManager
  ├─ task_callbacks_ = {{"hccl", &HcclExecuteTask}}                ← 新增
  └─ CreateAndLoadModel
       ├─ CreateModel → Om2ModelCreate(..., &task_callbacks_)
       └─ LoadModel → DispatchOp → case DISPATCH_HCCL → 回调(Parepare+Load)
```

#### executor Cleanup 流程

```
Om2ModelExecutor::~Om2ModelExecutor()
  └─ impl_->Cleanup()
       ├─ dump_manager_.reset()                                    ← 现有
       ├─ 遍历 loaded_task_ids_: dlsym UnloadTask                    ← 新增
       ├─ 遍历 stream_follow_streams_: UnBindStream + DestroyStream  ← 新增
       ├─ destroy_func(&model_handle)                              ← 现有
       ├─ mmDlclose(so_handle)                                     ← 现有
       └─ 其他清理                                                  ← 现有
```

#### DFX DumpOp 调用流程

```mermaid
flowchart TD
    subgraph Preprocess["ReportOm2TaskPreprocess（codegen 生成）"]
        A["ReportDfxTaskPreprocess<br/>（C API）"] --> B["ModelDumpManager::<br/>PreprocessOm2TaskInfo"]
        B --> C["[现有] exception_impl_<br/>→ ReportL0ExceptionDumpInfo()"]
        B --> D{"[新增] task_type == HCCL<br/>&& dump 开关开启?"}
        D -->|Yes| E["dump_op_→<br/>LaunchInputDump<br/>(task_info, model_info_)"]
        E --> F["构建 OpMappingInfo proto<br/>→ 序列化<br/>→ rtCpuKernelLaunchWithFlag"]
    end

    Preprocess --> G["⚙️ 原始 HCCL task 执行<br/>（HcomOpsKernelInfoStore::LoadTask）"]

    G --> Postprocess

    subgraph Postprocess["ReportLaunchedOm2Task（codegen 生成）"]
        H["ReportDfxTaskPostprocess<br/>（C API）"] --> I["ModelDumpManager::<br/>AddOm2TaskInfo"]
        I --> J["[现有] data_dump_impl_→SaveTask()<br/>exception_impl_→SaveOpInfo()<br/>profiling"]
        I --> K{"[新增] task_type == HCCL<br/>&& dump 开关开启?"}
        K -->|Yes| L["dump_op_→<br/>LaunchOutputDump<br/>(task_info, model_info_)"]
        L --> M["构建 OpMappingInfo proto<br/>→ 序列化<br/>→ rtCpuKernelLaunchWithFlag"]
    end
```

> **说明**：`ReportOm2TaskPreprocess` 和 `ReportLaunchedOm2Task` 由 codegen 自动生成，分别嵌入每个 task 执行前/后的位置。HCCL task 的 Input/Output Dump 通过 `dump_op_->LaunchInputDump` / `LaunchOutputDump` 触发，由 DFX 框架的 `DumpOpImpl` 接管，不侵入 codegen 的 task body 生成逻辑。

### 3.6.4. 对子模块的修改

| 模块 | 文件 | 修改内容 |
|------|------|----------|
| TaskCodeBuilder 基类 | `base/common/om2/codegen/task_code_builder/task_code_builder.h` | 新增 `HcclTaskData` 结构体；`OpDefBuildData::task_specific` variant 新增 `HcclTaskData` |
| HCCL task builder 头文件 | `base/common/om2/codegen/task_code_builder/hccl/hccl_task_code_builder.h` | 声明 `Contribute`/`SupportsTableDriven`/`GetTaskType`/`GetOpDefBuildData`/`RenderOpDefTableFields`/`RenderDispatchOpCaseBody`；新增私有成员（全部 HCCL 参数） |
| HCCL task builder 实现 | `base/common/om2/codegen/task_code_builder/hccl/hccl_task_code_builder.cc` | 实现 `Contribute`（提取全部参数）/`GetOpDefBuildData`/`RenderOpDefTableFields`（生成 `HcclTaskParams`）/`RenderDispatchOpCaseBody`（地址解析+`HcclRuntimeAddrs`+回调调用）；`RenderDistribution`/`RenderDistHelper` 保持空实现 |
| Stable parts | `base/common/om2/codegen/emitter/stable_parts/stable_part_provider.cc` | `kOpDefStructs`：新增 `HcclTaskParams`/`HcclRuntimeAddrs` 结构体；OpDef union 新增 `hccl` 成员（`HcclTaskParams` 类型）；`OpDispatchType` 枚举新增 `DISPATCH_HCCL = 6`；`DispatchOpContext` 移除 `so_handles`，新增 `model_handle`/`task_callbacks`；`Om2ModelCreate` 签名 `so_handles` → `task_callbacks` |
| Interface file generator | `base/common/om2/codegen/file_code_generator/interface_file_code_generator.cc` | `BuildOm2ModelClass` 移除 `so_handles_`/`hccl_follow_stream_map_`/`hccl_infos_`，新增 `task_callbacks_`；`BuildExternalApiDecls` 中 `Om2ModelCreate` 签名变更 |
| Resources file generator | `base/common/om2/codegen/file_code_generator/resources_file_code_generator.h/.cc` | `BuildReleaseResourcesMethod` 的 `task_code_builders` 参数保留（通用机制，HCCL 不再使用但其他 task 类型可能需要） |
| Load and run file generator | `base/common/om2/codegen/file_code_generator/load_and_run_file_code_generator.cc` | `BuildLoadBody` 的 ctx InitList：`so_handles_` → `task_callbacks_` + `model_handle_` |
| OM2 model class generator base | `base/common/om2/codegen/om2_model_class_generator_base.h/.cc` | 移除 `so_handles_`/`hccl_follow_stream_map_`/`hccl_infos_` VarRef，新增 `task_callbacks_` VarRef |
| OM2 codegen model builder | `base/common/om2/codegen/om2_codegen_model_builder.cc` | `UpdateStreamFlag`（行 380-412）增加 HCCL `RT_STREAM_FORCE_COPY` 检测 |
| OM2 codegen utils | `base/common/om2/codegen/om2_codegen_utils.cc` | `kSupportedTaskTypes`（行 25-47）加入 `MODEL_TASK_HCCL` |
| OM2 model executor 头文件 | `inc/framework/runtime/om2_model_executor.h` | 新增 `SetTaskCallbacks` 接口（保留 `SetSoHandles`） |
| OM2 model executor 实现 | `runtime/om2/om2_model_executor.cc` | 新增 `task_callbacks_`/`stream_follow_streams_`/`loaded_task_ids_`/`follow_stream_mutex_` 成员；`CreateFunc` 签名变更；`CreateModel` 传参变更；回调 `HcclExecuteTask` 实现（Prepare 与 Load 合并调用）；`Cleanup()` 中 `destroy_func` 前执行 UnloadTask + UnBindStream + DestroyStream |
| hcom_graph_adaptor.so | — | 导出 `PrepareTask` / `LoadTask` / `UnloadTask` C 接口函数 |

### 3.6.5. 错误处理

#### 系统错误

- HCCL 参数解析失败（如不支持的 dataType）：`Contribute` 返回 FAILED，codegen 终止
- `private_def` 内存拷贝失败：`Contribute` 返回 FAILED，codegen 终止

#### 接口错误

- `task_callbacks` 为空或未找到 `"hccl"` key：返回 `ACL_ERROR_FAILURE`
- 回调函数返回非 0：返回 `ACL_ERROR_FAILURE`
- `args_info` 为空：返回 `ACL_ERROR_FAILURE`
- 回调内部 `so_handles_` 未找到 `"hcom_graph_adaptor"`：返回 `ACL_ERROR_FAILURE`
- `mmDlsym` 返回 nullptr：返回 `ACL_ERROR_FAILURE`
- `PrepareTask`/`LoadTask` 返回非 0：返回 `ACL_ERROR_FAILURE`
- `UnloadAll` 时 `UnloadTask` 失败：记录日志但不中断 Cleanup 流程

## 3.7. 安全检查

### 3.7.1. 编码军规

参考 编码军规.md

### 3.7.2. 编码检查项

| **检查项** | **检查项说明** | **是否涉及** |
| ---------- | -------------- | :----------- |
| **是否涉及资源生命周期管理** | 是。Follow streams 在 `GetOrCreateFollowStreams` 首次遇到新主流时创建，生命周期为 executor Impl 级别。Cleanup 中 `destroy_func` 之前执行 `UnloadTask` + `aclmdlRIUnBindStream` + `aclrtDestroyStream`。`so_handles_` 中的 dlopen handle 由 `ops_kernel_manager` 管理，回调不负责 dlclose。从流状态作为 `Impl` 的成员，生命周期与 `Impl` 一致 | 是 |
| **是否创建新线程** | 否。HCCL 下发在 Load 阶段的调用线程执行 | 否 |

## 3.8. 兼容性检查

- 老 OM（含 HCCL task 的 OM v1）在新版本 OM2 加载器下需正常工作：OM v1 走 `DavinciModel` 路径，不受 OM2 codegen 影响
- `DISPATCH_HCCL = 6` 新增枚举值，不影响 `DISPATCH_AICORE = 0` 的已有行为
- 含 HCCL task 的模型编译为 OM2 后，老版本 OM2 加载器无法识别 `DISPATCH_HCCL`：需版本校验
- `OpDefBuildData::task_specific` variant 新增 `HcclTaskData`，不影响已有 `AicoreTaskData` 的 `std::get` 访问
- `DispatchOpContext` 移除 `so_handles` 字段，新增 `model_handle`/`task_callbacks`：仅影响 HCCL case（当前未使用），不影响 AICORE case
- `Om2ModelCreate` 签名 `so_handles` → `task_callbacks`：executor 侧和生成的 .so 侧同步变更，不影响外部接口

## 3.9. DT设计

### 3.9.1. 测试边界

- 测试入口：`HcclTaskCodeBuilder` 各方法（UT）、回调函数 `HcclExecuteTask`（UT）、OM2 模型编译+加载+执行（ST）
- 测试出口：codegen 产物正确性、HCCL 通信结果正确性
- 打桩模块：`TaskCodeBuilderUtil`、`so_handles_` map（mock dlopen handle + dlsym 返回的函数指针）、`hcom_graph_adaptor.so` 导出函数

### 3.9.2. 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
| ------------ | -------------- | ------------ | ------------ |
| **功能** | Contribute 正确解析 HCCL 全部参数 | 构造 TaskDef + OpDesc，验证 builder 私有成员 | UT |
| **功能** | GetOpDefBuildData 返回正确的 HcclTaskData | 验证 OpDefBuildData 字段 | UT |
| **功能** | RenderOpDefTableFields 生成正确的 task_data.hccl (HcclTaskParams) | 验证生成的 AST 节点 | UT |
| **功能** | RenderDispatchOpCaseBody 生成正确的 case body（地址解析+回调调用） | 验证生成的 AST 节点 | UT |
| **功能** | 回调函数 `HcclExecuteTask` 每次调用执行 Prepare+Load | mock so_handles_ + mock PrepareTask/LoadTask 函数 | UT |
| **功能** | 同主流多 task 复用从流 | 验证 GetOrCreateFollowStreams 只创建一次 | UT |
| **功能** | Cleanup 正确卸载+销毁 follow stream | mock UnloadTask，验证 aclmdlRIUnBindStream + aclrtDestroyStream 调用序列 | UT |
| **功能** | Cleanup 中 Unload 在 destroy_func 之前执行 | 验证 Cleanup 调用顺序 | UT |
| **功能** | 零拷贝标志正确传递到 HcclTaskParams | 构造含 zero_copy_flag 的 TaskDef，验证 flags | UT |
| **功能** | collective_comm 算子触发 aclrtCacheLastTaskExtendInfo | 构造 AllReduce 算子，验证调用 | UT |
| **功能** | 含 HcomAllReduce 模型编译为 OM2 后 Load + Run | 构造 ComputeGraph 含 HCCL 算子，编译+执行 | ST |
| **功能** | 含 HcomBroadcast 模型编译为 OM2 后 Load + Run | 同上 | ST |
| **功能** | 含 HcomAllGather 模型编译为 OM2 后 Load + Run | 同上 | ST |
| **功能** | used_stream_num=0 时不创建从流 | 构造无 used_stream_num 属性的 OpDesc | UT |
| **功能** | 同一主流多 task 共享从流 | 构造同一 stream 下多个 HCCL task | UT |
| **性能** | DispatchOp switch-case 无性能劣化 | 对比 AICORE case 的执行耗时 | ST |
| **兼容性** | 不含 HCCL 的模型编译不受影响 | 纯 AICORE 模型编译+执行 | ST |
| **特性交叉** | 动态 shape 静态子图含 HCCL 算子 | 构造混合图，验证静态子图 OM2 路径 | ST |

### 3.9.3. 测试框架设计

当前测试框架满足测试要求，无需新增测试类。UT 复用 `tests/ge/ut/` 框架，ST 复用 `tests/ge/st/` 框架。

## 3.10. 验收标准

1. 含 HcomAllReduce / HcomBroadcast / HcomAllGather / HcomReduceScatter 的模型可成功编译为 OM2 产物
2. OM2 产物 Load 阶段 `DispatchOp` 正确走 `DISPATCH_HCCL` case 分支
3. case body 正确调用回调函数，回调内部正确执行 Prepare + Load
4. HCCL task 正确下发，多卡通信结果与 V1 静态执行器一致
5. 纯 AICORE 模型的 OM2 编译和执行不受影响
6. executor Cleanup 时正确执行 UnloadAll（UnloadTask + 销毁 follow stream）
7. codegen 阶段对编译时长影响 < 1%
