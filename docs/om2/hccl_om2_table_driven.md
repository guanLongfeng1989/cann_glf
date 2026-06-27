# 简介

## 目的

本文档描述 OM2 表驱动模式下 HCCL Task 的适配设计方案。读者为 GE runtime 和编译器开发人员。

当前 OM2 表驱动模式已支持 AICORE/AICPU task，但 `HcclTaskCodeBuilder` 为纯空实现，含 HCCL 通信算子的模型无法编译为 OM2 产物。本文档定义将 `HcclTaskCodeBuilder` 适配为表驱动模式的完整方案。

## 范围

本文档涵盖:

- `HcclTaskCodeBuilder` 的 `Contribute` / `RenderOpDefTableFields` / `RenderDispatchOpCaseBody` / `RenderDistHelper` / `RenderInitResource` 实现
- `OpDef` 结构体扩展及 `DISPATCH_HCCL` 分支设计
- 在线场景 `so_handles_` map（`op_kernel_lib_name` → dlopen handle）透传及 `mmDlsym` 动态函数调用机制
- Follow stream 创建、`GETaskKernelHcclInfo` 静态字段初始化、PrepareTaskAsync 调用的 codegen 生成
- HCCL task 卸载与 follow stream 销毁的 codegen 生成

本文档不涵盖:

- HCCL 通信协议本身的实现
- V1 静态执行器 `HcclTaskInfo` 的修改（已有实现，不在此范围）
- 其他执行器路径的修改（独立路径，不走 codegen）

### 明确不适配的 V1 功能

| V1 功能 | 不适配原因 |
|---------|-----------|
| FeatureBaseRefreshable（`UpdateHostArgs`、`GetTaskArgsRefreshInfos`、`args_io_addrs_updater_`） | OM2 不支持地址刷新 |
| `GetTaskIowPaRemapInfos` | OM2 无需适配 |
| `PostProcess`（SDMA dump 任务构建） | 由 DFX 框架 `ReportOm2Task*` 替代 |
| `InsertDumpOp` / `LaunchDumpOp`（Data Dump） | 由 `DumpOpImpl` 接管，参见 [OM2 DumpOp 设计文档](hccl_om2_dumpop_design.md) |
| `HcclWatcherModeProcess` | DFX 框架覆盖 |
| `UpdateIoAndWorkspaceAddrs`（IowAddrs 合并） | OM2 编译期 `Resolve*Addrs` 替代 |
| `ParseTaskRunParam`（args_mem_type_） | OM2 ArgsTable 管理 |
| `SetHcclTaskStream` | OM2 无 DavinciModel |

# 总体概述

## 软件概述

### 项目介绍

OM2 是 GE 的下一代模型编译产物格式，采用 codegen 方式将模型编译为 C++ 源码再编译为 .so。本特性为 OM2 新增 HCCL 通信算子支持，使含 HCCL 算子的静态 shape 模型可编译为 OM2 产物。

### 产品环境介绍

本特性属于 OM2 codegen 管线的一部分，涉及以下子系统：

```
编译期:
  TaskDef (protobuf) → HcclTaskCodeBuilder ─┬─→ RenderOpDefTableFields() → kOpDefs[] 静态表
                                            ├─→ RenderInitResource()     → InitResources() 代码
                                            └─→ RenderDispatchOpCaseBody() → DispatchOp case 分支

运行时:
  InitResources: 创建 follow streams → 初始化 hccl_infos_ → PrepareTask (dlsym)
  Load:          DispatchOp → case DISPATCH_HCCL → 地址解析 → patch → LoadTask (dlsym)
  析构:          UnloadTask (dlsym) → 销毁 follow streams
```

外部依赖:

- `hcom_graph_adaptor.so`：HCCL 插件库，导出 `PrepareTask` / `LoadTask` / `UnloadTask` 函数
- `ops_kernel_manager`：在线场景 dlopen 插件库，封装 `map<string, void*>`
- `Om2ModelExecutor`：接收 map 并透传给生成的 .so

## 软件功能

1. **HCCL Task 语义提取**：编译期从 `TaskDef` 和 `OpDesc` 提取全部 HCCL 参数，分为静态数据（存入 `GETaskKernelHcclInfo`）和编址元数据（编码到 `kOpDefs[]`）
2. **OpDef 表项生成**：为 `kOpDefs[]` 静态表生成 `DISPATCH_HCCL` 分支的编址元数据字段
3. **DispatchOp 分支生成**：生成 `case DISPATCH_HCCL:` 的执行体代码，采用 copy-patch 模式
4. **so_handles 透传 + dlsym 动态调用**：运行时通过 `mmDlsym` 动态获取 `LoadTask` 函数指针并调用
5. **Follow Stream 创建 + hccl_infos_ 初始化**：在 `InitResources` 阶段生成从流创建和 `GETaskKernelHcclInfo` 静态字段初始化代码
6. **PrepareTaskAsync 调用**：在 `InitResources` 阶段通过 dlsym 调用 `PrepareTask`
7. **HCCL 地址设置**：`DispatchOp` 中 patch 运行时字段，等价 V1 `SetAddrs` + `SetWorkspace`
8. **HCCL Task 卸载与资源清理**：析构时通过 dlsym 调用 `UnloadTask`，销毁 follow streams

## 设计约束

- 必须复用 AICORE 表驱动的地址解析机制（`argsInfo[]` 遍历 + `ordered_io_addrs` 构建）
- 不引入运行时性能劣化：`DispatchOp` 的 switch-case 开销与 AICORE 同级
- HCCL stream 的 `RT_STREAM_FORCE_COPY` 标志需在 `Om2CodegenModelBuilder::UpdateStreamFlag` 中设置
- HCCL follow streams 需在 `RenderInitResource` 阶段创建，创建后绑定到 RtModel 并缓存
- **codegen 不能依赖 GE 其他 so**：生成的 .so 仅链接 ACL/RT/mmpa 层，不能链接 `libge_executor.so`、`libgraph.so` 等 GE 内部库
- **`map<string, void*>` 透传 + `mmDlsym` 动态调用**：在线场景 `ops_kernel_manager` dlopen `hcom_graph_adaptor.so`，生成 map 后经 `Om2ModelExecutor` → `Om2ModelCreate` 透传到生成 .so
- **不新增数据结构**：直接复用 `GETaskKernelHcclInfo`，编译期静态字段在 `InitResources` 赋值，运行时只 patch 动态字段

## 假设和依赖关系

- HCCL 参数（`data_type`/`count`/`root_id`/`reduce_op`）直接从 `OpDesc` 和 `TaskDef` 解析，不依赖 V1 的 `HcomOmeUtil`
- 依赖 `Om2ModelUtils::ResolveInputAddrs` / `ResolveOutputAddrs` / `ResolveWorkspaceAddrs` 编译期地址解析
- 依赖 `Om2ModelExecutor::SetSoHandles()` setter 接收 dlopen handle map
- 依赖 `ops_kernel_manager` 在线场景通过 `PluginManager` dlopen `hcom_graph_adaptor.so`
- 依赖 `mmDlsym` 动态符号解析能力（mmpa 库）
- Data Dump 由 [OM2 DumpOp 设计文档](hccl_om2_dumpop_design.md) 接管，不侵入 codegen
- FeatureBaseRefreshable / GetTaskIowPaRemapInfos / PostProcess 等 OM2 已明确不适配

# HCCL Task 表驱动适配 需求分析&设计

## 整体介绍

将 `HcclTaskCodeBuilder` 从空实现改造为完整的表驱动 builder，使其支持 `SupportsTableDriven()=true`。核心思路：**直接复用 `GETaskKernelHcclInfo` 结构体**，编译期提取的静态字段在 `InitResources` 阶段赋值到 `hccl_infos_[op_index]`，`DispatchOp` 中拷贝后仅 patch 运行时字段（地址、stream）。OpDef 只保留编址元数据（~10 字段），大幅提升可读性。

V1 运行时 `HcclTaskInfo` 生命周期与 om2 的对应关系：

```
V1                                         om2
Init()      → Contribute (编译期提取) + RenderInitResource (运行时初始化)
Distribute() → RenderDispatchOpCaseBody (DispatchOp case 分支)
Release()   → 析构函数 (interface_file_code_generator 生成)
```

## 功能需求

### 功能需求1：HCCL Task 语义提取（Contribute）

1. **介绍**

`Contribute` 在 codegen 阶段从 `TaskDef` 和 `OpDesc` 提取 HCCL task 的全部语义数据，存入 `HcclTaskData` 结构。

2. **输入**

- `TaskDef`：包含 `kernel_hccl()`（`KernelHcclDef` proto）和 `private_def()`
- `OpDesc`：包含算子类型、数据类型、count、rootId 等属性
- `context`：codegen 上下文，提供 `args_table_index`、`host_args_offset` 等

3. **处理**

顺序与 V1 `HcclTaskInfo::Init()` 对齐：

| 步骤 | 提取内容 | 等价 V1 |
|------|---------|---------|
| 1 | `header_`（op_index, stream_id, op_name, op_type） | — |
| 2 | `task_id`（全局递增） | `static atomic` |
| 3 | `private_def`（从 `task.private_def()` 拷贝） | `GetPrivateDefByTaskDef` |
| 4 | `hccl_type`, `workspace_mem_size`, `is_reduce_op`, `need_output_addr`, `is_collective_comm` | `GetHcclType` + `IsCollectiveCommOp` |
| 5 | `dataType`（从 tensor descriptor 查表映射）, `count`（512 对齐计算，含 ReduceScatter/AllGather 特殊处理）, `rootId`, `reduce_op`（字符串→枚举映射） | `GetHcclDataType` + `GetHcclCount` + `GetAllRootId` |
| 6 | `used_stream_num`（从 `AttrUtils::GetInt(op_desc, "used_stream_num")`） | `SetFollowStream` |
| 7 | 地址解析：`ResolveInputAddrs` / `ResolveOutputAddrs` / `ResolveWorkspaceAddrs` | `UpdateIoAndWorkspaceAddrs` |
| 8 | `ordered_arg_values`（构建地址语义，复用 kernel 的地址解析机制） | — |
| 9 | `args_table_entry`（分配 args table 槽位） | `Set args pointer` |
| 10 | `input_zero_copy_flags`, `output_zero_copy_flags`, `support_zero_copy` | `InitZeroCopyInfos` |
| 11 | `stream_id`（从 header_） | — |
| 12 | `input_size`（`GetInputsSize()`） | — |
| 13 | `output_size`（`GetOutputsSize()`） | — |
| 14 | `attached_stream_ids`（`GetAttachedStreamIds()`） | — |
| 15 | `has_overflow`（`AttrUtils::HasAttr(op_desc, GLOBALWORKSPACE_TYPE)`） | `SetOverflowAddrs` |

输入校验：

- `TaskDef` 和 `OpDesc` 不能为空
- `dataType` 必须在 `kConstOpHcclDataType` 映射表中，否则 codegen 终止
- `private_def` 可为空（部分 HCCL 算子无 private_def）
- `used_stream_num` 获取失败或 <0 时设为 0
- `count` 依赖 tensor shape，仅静态 shape 可计算（OM2 约束），不支持动态 shape

4. **输出**

`HcclTaskData` 结构体，分为静态数据（供 RenderInitResource 使用）和编址元数据（供 RenderOpDefTableFields 使用）：

```
静态数据（→ hccl_infos_ 初始化）:
  hccl_type, input_name, data_type, reduce_op, count, root_id,
  workspace_mem_size, dims, input_zero_copy_flags, output_zero_copy_flags,
  support_zero_copy, hccl_qos_cfg

编址元数据（→ OpDef.task_data.hccl）:
  op_kernel_lib_name, op_type_name, private_def_data,
  args_idx, num_io_addrs, input_size, output_size,
  task_id, stream_id, used_stream_num, attached_stream_ids, has_overflow
```

### 功能需求2：OpDef 表项生成（RenderOpDefTableFields）

1. **介绍**

生成 `kOpDefs[]` 静态常量表中 HCCL task 对应的表项。静态数据（`hccl_type`/`dataType`/`count` 等）**不在此处生成**，由 `RenderInitResource` 生成。

2. **输入**

- `HcclTaskData`（来自 Contribute 阶段）
- `TaskSemanticHeader`
- `dispatch_type = DISPATCH_HCCL`

3. **处理**

```
1. TaskCodeBuilder::RenderOpDefTableFields(fields, DISPATCH_HCCL)
   → 生成公共字段: dispatch_type, op_name, argsInfo[]
2. 生成 task_data.hccl 字段（仅编址元数据）:
   - op_type_name, op_kernel_lib_name: 字符串字面量
   - private_def: static const uint8_t[] 嵌入
   - private_def_len: 长度
   - args_idx, num_io_addrs, input_size: 整型常量
   - task_id, stream_id, used_stream_num: 整型常量
   - attached_stream_ids[], num_attached_streams
   - has_overflow: bool 常量
```

4. **输出**

`fields` 向量，包含 `dispatch_type`、`op_name`、`argsInfo`、`task_data.hccl` 四个字段。

### 功能需求3：DispatchOp HCCL 分支生成（RenderDispatchOpCaseBody）

1. **介绍**

生成 `switch(dispatch_type) { case DISPATCH_HCCL: ... }` 的执行体代码。采用 copy-patch 模式：从 `hccl_infos_[op_index]` 拷贝静态数据，然后 patch 运行时字段。

2. **输入**

- `OpDef` 结构定义（含 `task_data.hccl` 编址元数据）
- `DispatchOpContext` 结构定义

3. **处理**

生成的代码分为三个阶段：

```
阶段1 — 前置声明:
  ArgsInfo *args_info = ctx.args_table.GetArgsInfo(op->task_data.hccl.args_idx)
  声明 ordered_io_addrs, report_inputs, report_outputs,
       report_workspace_addrs, report_workspace_sizes

阶段2 — 地址解析循环:
  for (j = 0; j < num_io_addrs; j++)
    if (INPUT/OUTPUT/CONST_TENSOR) → HandleInputOutputArg (同时填充 report 向量)
    else if (WORKSPACE)            → HandleWorkspaceArg (同时填充 report 向量)

阶段2.5 — attached streams 解析:
  for (k = 0; k < num_attached_streams; k++)
    从 ctx.stream_list 按 sid 查找 stream

阶段3 — copy + patch + 下发:
  info = hccl_infos_[op_index]                    // 拷贝静态数据
  patch inputDataAddr/outputDataAddr              // 指向 args_info->dev_addr 槽位
  patch inputDataAddrs/outputDataAddrs            // 从 ordered_io_addrs 切片
  patch hcclStreamList                            // 从 hccl_follow_stream_map_ 获取
  patch global_workspace_addr                     // ctx.overflow_addr (if has_overflow)
  构造 GETaskInfo                                  // 等价 V1 TransToGETaskInfo
  ReportOm2TaskPreprocess                         // dump 前置上报
  CallSoFunc("LoadTask")                          // dlsym 动态调用
  ReportLaunchedOm2Task                           // dump 后置上报
  if (is_collective_comm)                         // 通知 runtime 通信 task 类型
    aclrtCacheLastTaskExtendInfo(communication_json)
```

异常处理：

- `args_info` 为空 → 返回 `ACL_ERROR_FAILURE`
- `hccl_follow_stream_map_` 未找到 `stream_id` → 返回 `ACL_ERROR_FAILURE`
- `CallSoFunc` 返回非 0 → 返回 `ACL_ERROR_FAILURE`

4. **输出**

`items` 向量，包含 case 标签、前置声明、地址解析循环、attached streams 解析、copy-patch 下发、report 调用、`aclrtCacheLastTaskExtendInfo`、break。

### 功能需求4：so_handles 透传 + dlsym 动态调用（RenderDistHelper）

1. **介绍**

DispatchOp 中通过 `so_handles_` map 查找 dlopen handle，再通过 `mmDlsym` 动态获取 `LoadTask` 函数指针并调用。`RenderDistHelper` 无需生成额外代码（下发逻辑直接在 DispatchOp case body 中生成）。

2. **输入**

- `so_handles_`：`map<string, void*>`，由 `Om2ModelCreate` 透传
- `op_kernel_lib_name`：编译期常量，存储在 `OpDef.task_data.hccl` 中

3. **处理**

数据流：

```
ops_kernel_manager → PluginManager::LoadSo("hcom_graph_adaptor.so")
  → map<string, void*> {op_kernel_lib_name → handle}
  → Om2ModelExecutor::SetSoHandles()
  → Om2ModelCreate() 透传
  → Om2Model::so_handles_
```

生成的 .so 中通过 `CallSoFunc<GETaskInfo>` 模板封装 `find → dlsym → reinterpret_cast → call` 模式，与 `PluginManager::InvokeAll` 一致：

```cpp
template <typename T>
int32_t CallSoFunc(const std::map<std::string, void*> &so_handles,
                   const std::string &op_kernel_lib_name,
                   const std::string &func_name, T &task) {
  auto it = so_handles.find(op_kernel_lib_name);
  if (it == so_handles.end()) return ACL_ERROR_FAILURE;
  auto fn = reinterpret_cast<int32_t (*)(T)>(mmDlsym(it->second, func_name.c_str()));
  if (fn == nullptr) return ACL_ERROR_FAILURE;
  return fn(task);
}
```

`hcom_graph_adaptor.so` 导出函数：

| 函数名 | 签名 | 对应 V1 |
|--------|------|---------|
| `PrepareTask` | `int32_t PrepareTask(GETaskInfo task)` | `store->PrepareTaskAsync` |
| `LoadTask` | `int32_t LoadTask(GETaskInfo task)` | `store->LoadTask` |
| `UnloadTask` | `int32_t UnloadTask(GETaskInfo task)` | `store->UnloadTask` |

> **设计依据**：V1 中 `ops_kernel_store_` 是指向运行时对象的裸指针，不能序列化。生成的 .so 仅链接 ACL/RT/mmpa 层，不能依赖 GE 内部库。map 透传 + dlsym 模式借鉴 `PluginManager::handles_` 的成熟机制，生成的 .so 零 GE 依赖。

4. **输出**

`items` 向量为空（无需生成额外代码），`CallSoFunc` 模板函数作为生成 .so 的公共代码嵌入。

### 功能需求5：Follow Stream 创建 + hccl_infos_ 静态字段初始化（RenderInitResource）

1. **介绍**

V1 `HcclTaskInfo::Init` 中的从流创建（`SetFollowStream` + `CreateStream`）和 HCCL task 静态数据填充（`CreateKernelHcclInfo` + `GetHcclType/GetHcclDataType/GetHcclCount/GetAllRootId`）在 OM2 中由 `RenderInitResource` 生成代码，在 `InitResources` 时一次性执行。

2. **输入**

- `HcclTaskData`（来自 Contribute 阶段）
- `OpDesc` 的 `used_stream_num` / `stream_id` 属性
- `model_handle_`：RtModel 句柄，用于绑定从流

3. **处理**

**步骤 A：从流创建**（等价 V1 `SetFollowStream` + `CreateStream`）：

- 仅 HCOM 算子生成（`used_stream_num > 0`），Horovod 不生成
- 通过 `hccl_follow_stream_map_[main_stream_id]` 实现跨 task 复用（等价 V1 `main_follow_stream_mapping`）
- stream flags：`RT_STREAM_PERSISTENT | RT_STREAM_FORCE_COPY`，`has_overflow` 时追加 `RT_STREAM_OVERFLOW`
- 创建后 `aclmdlRIBindStream` 绑定 RtModel，然后 `push_back` 到 map

> **与 V1 差异**：V1 使用 `GetReusableStreamAllocator()->GetOrCreateRtStream()`，om2 直接使用 `aclrtCreateStreamWithConfig`。原因：codegen 生成的 .so 不能依赖 GE 内部库（设计约束），且 HCCL 从流是模型生命周期内的非复用流，直接 ACL 创建语义等价。V1 的 `task_num` 约束（`GetTaskNumOfStream`）是 StreamAllocator 复用池限制，om2 不适用。

**步骤 B：hccl_infos_ 静态字段初始化**（等价 V1 `CreateKernelHcclInfo` + `GetHcclType` / `GetHcclDataType` / `GetHcclCount` / `GetAllRootId` / `GetHorovodInputs`）：

- HCOM 算子：1 个 entry，设置 `hccl_type`、`dataType`、`count`、`opType`、`rootId`、`workSpaceMemSize`、`hcclQosCfg`、`inputZeroCopyFlags`、`outputZeroCopyFlags`
- Horovod 算子（HVDCALLBACK*）：每个 input 一个 entry，额外设置 `input_name` 和 `dims`
- HVDWAIT：1 个 entry，不设置 `input_name`/`dims`

所有字段均为编译期常量，直接硬编码为 struct 初始化语句。

4. **输出**

`items` 向量，包含从流创建代码 + `hccl_infos_` 初始化代码。运行时 `hccl_follow_stream_map_` 和 `hccl_infos_` 被填充，供 `DispatchOp` 使用。

### 功能需求6：PrepareTaskAsync 调用（RenderInitResource）

1. **介绍**

V1 `HcclTaskInfo::Init` 末尾调用 `ops_kernel_store_->PrepareTaskAsync(ge_task)`。OM2 中在 `RenderInitResource` 阶段生成，位于从流创建和 `hccl_infos_` 初始化之后。

2. **输入**

- `so_handles_`：`map<string, void*>`，由 `Om2ModelCreate` 透传
- `op_kernel_lib_name`：编译期常量，存储在 `kOpDefs[].task_data.hccl` 中
- `hccl_infos_`：已初始化的静态数据（步骤 B）
- `hccl_follow_stream_map_`：已创建的从流

3. **处理**

在从流创建和 `hccl_infos_` 初始化之后，为每个 HCCL op 生成：

1. 从 `hccl_infos_[op_index]` 获取 `GETaskKernelHcclInfo`
2. 设置 `info.hcclStreamList = hccl_follow_stream_map_[stream_id]`
3. 构造 `GETaskInfo`（`id`、`type`、`stream`、`kernelHcclInfo`、`privateDef`、`privateDefLen`）
4. 调用 `CallSoFunc<GETaskInfo>(so_handles_, op_kernel_lib_name, "PrepareTask", ge_task)`
5. 返回值非 0 时返回错误

4. **输出**

`items` 向量，包含 `PrepareTask` 调用代码。运行时通过 `mmDlsym(handle, "PrepareTask")` 动态获取函数指针并调用。

### 功能需求7：HCCL 地址设置（SetAddrs 适配）

1. **介绍**

V1 `SetAddrs` 负责设置 `GETaskKernelHcclInfo` 的 input/output/workspace 地址。OM2 中这些逻辑分布在各个阶段。

2. **输入**

- `ordered_io_addrs`：地址解析循环产出的 IO 地址列表
- `args_info->dev_addr`：args table 中的 args 内存区
- `HcclTaskData` 中的 `hccl_type`、`data_type`、`reduce_op`、`input_zero_copy_flags`、`output_zero_copy_flags`

3. **处理**

V1 `SetAddrs` 的 5 个子逻辑在 OM2 中的适配：

**子逻辑 1 — FeatureBaseRefreshable 地址计算**：OM2 中 `inputDataAddr` 和 `outputDataAddr` 指向 `args_info->dev_addr` 槽位（`DispatchOp` patch 阶段）。

**子逻辑 2 — UpdateOutputAddr / IsReduceOp 分支判断**：`IsReduceOp` / `UpdateOutputAddr` 的判定在 `Contribute` 步骤 4 编译期完成。`reduce_op` 枚举值同样编译期解析。`outputDataAddr` 在 `DispatchOp` patch 阶段统一设置。

**子逻辑 3 — 完整地址列表保存**：`ordered_io_addrs` 已包含完整地址列表，`DispatchOp` 中直接切片赋值到 `inputDataAddrs` / `outputDataAddrs`。

**子逻辑 4 — DisableZeroCopy**：OM2 不调用 `DisableZeroCopy`。args table 机制在编译期已将 IO 地址的来源（`mem_src` 字段）编码到 `kOpDefs[]` 中，运行时根据 `mem_src` 从正确的内存池获取地址，无需运行时标记。

**子逻辑 5 — SetZeroCopyAddrs 零拷贝地址映射**：`Contribute` 步骤 10 提取 `input_zero_copy_flags` / `output_zero_copy_flags`，`RenderInitResource` 步骤 B 直接赋值到 `info.inputZeroCopyFlags` / `info.outputZeroCopyFlags`。OM2 args table 的 `OpArgBuildData.type` 字段编译期区分零拷贝/非零拷贝。

4. **输出**

`GETaskKernelHcclInfo` 的 `inputDataAddr` / `outputDataAddr` / `inputDataAddrs` / `outputDataAddrs` / `opType` / `inputZeroCopyFlags` / `outputZeroCopyFlags` 等字段在 `RenderInitResource` 赋值（静态部分）和 `DispatchOp` patch（动态部分）中被正确设置。

### 功能需求8：HCCL Task 卸载与 Follow Stream 销毁

1. **介绍**

V1 `HcclTaskInfo::Release()` 调用 `ops_kernel_store_->UnloadTask(ge_task)` 卸载 task。OM2 中需在 `Om2Model` 析构时生成对应的卸载和销毁代码。

2. **输入**

- `so_handles_`：dlopen handle map
- `op_kernel_lib_name`：编译期常量
- `hccl_follow_stream_map_`：从流缓存
- `model_handle_`：RtModel 句柄

3. **处理**

**步骤1 — 卸载 task**：为每个 HCCL op 生成：

1. `so_handles_.find(op_kernel_lib_name)` 查找 handle
2. 构造 `GETaskInfo`（复用 `BuildHcclTaskInfo` 或直接构造）
3. `CallSoFunc(so_handles_, op_kernel_lib_name, "UnloadTask", ge_task)`
4. 卸载失败记录日志但不中断析构流程（与 V1 的 `return INTERNAL_ERROR` 行为有差异，om2 更宽容）

**步骤2 — 销毁从流**：遍历 `hccl_follow_stream_map_`，逐一 `aclmdlRIUnBindStream` + `aclrtDestroyStream`。

4. **输出**

`items` 向量，包含 UnloadTask 调用代码和 follow stream 销毁代码。

### 功能需求9：HCCL Stream RT_STREAM_FORCE_COPY 标志设置

1. **介绍**

V1 `DavinciModel::CollectHcomRelatedStreams` 对 HCCL 通信算子的主流设置 `RT_STREAM_FORCE_COPY` 标志。OM2 在 codegen 阶段 `Om2CodegenModelBuilder::UpdateStreamFlag` 中生成等价配置。

2. **输入**

- `OpDesc`：提供算子类型
- `stream_id`：主流 stream id
- 已有 stream flags 配置

3. **处理**

`UpdateStreamFlag` 遍历 op_list，若 `IsHCOMOp(op_desc)` 或 `IsHorovodOp(op_desc)` 为 true，在 `stream_configs[stream_id]` 中设置 `RT_STREAM_FORCE_COPY` 标志。从流的 flags 在 `RenderInitResource` 中直接硬编码为 `RT_STREAM_PERSISTENT | RT_STREAM_FORCE_COPY`，不受此逻辑影响。

4. **输出**

生成的 stream 配置中，HCCL 主流的 flags 包含 `RT_STREAM_FORCE_COPY`（与 `RT_STREAM_PERSISTENT` 组合）。

## 非功能需求

### 可维护性

- HCCL 表驱动 builder 与 AICORE builder 共享基类 `TaskCodeBuilder`，地址解析逻辑完全复用
- 新增 `HcclTaskData` 与 `AicoreTaskData` 平行，互不干扰

### 可测试性

- `HcclTaskCodeBuilder` 各方法可独立 UT 测试
- 可构造含 HCCL 算子的 ComputeGraph + TaskDef 进行 ST 测试

### 可靠性

- HCCL 参数解析失败时需明确报错并终止 codegen
- `private_def` 为空时需正确处理（部分 HCCL 算子无 private_def）

### 平台化要求

本特性不区分芯片。HCCL 插件在各平台下统一提供 `OpsKernelInfoStore::LoadTask` / `PrepareTaskAsync` / `UnloadTask` 接口。在线场景通过 `ops_kernel_manager` dlopen `hcom_graph_adaptor.so`，将 `map<string, void*>` 透传到生成的 .so。

### 特性交叉分析

详见 [cross_feature_check.md](../zh/design/cross_feature_check.md)

| 场景 | 适用性 | 说明 |
|------|--------|------|
| 静态 Shape | 适用 | OM2 本身是静态编译产物 |
| 动态 Shape | 不适用 | OM2 codegen 仅用于静态编译 |
| 动态 Shape 静态子图（图拆分） | 适用 | 静态子图含 HCCL 算子时生效 |
| 离线场景（atc 编译） | 适用 | codegen 生成 .so |
| 在线场景（框架适配） | 不适用 | 在线编译不走 OM2 codegen |

## 性能

### 模型编译时长

codegen 阶段新增 HCCL task 的 `Contribute` / `Render` 逻辑，对编译时长影响极小（仅遍历 OpDesc 属性和 TaskDef 字段）。不影响 optimizeStage1 / optimizeStage2 / build 阶段。

### OM大小和加载占用内存

- `kOpDefs[]` 表新增 HCCL 表项，每个 HCCL task 增加约 200-500 字节静态常量（含 `private_def` 数据）
- `private_def` 通常较小（几十到几百字节），对 OM 大小影响可忽略
- `hccl_infos_` 向量在 InitResources 分配，大小与 HCCL task 数量成正比

### 执行性能

- Load 阶段 `DispatchOp` 按 `dispatch_type` 走 switch-case，HCCL case 与 AICORE case 同级开销
- 地址解析循环与 AICORE 完全相同，无额外开销
- dlsym 获取的函数内部调用 `store->LoadTask(ge_task)`，与 V1 路径一致
- `RenderInitResource` 阶段的 follow stream 创建和 `PrepareTask` 在 `InitResources` 中执行（一次性开销），不影响每次 Load 的性能

## 接口设计

### 新增/修改接口描述

本特性不新增对外接口，仅修改 codegen 内部接口：

| 接口 | 类型 | 说明 |
|------|------|------|
| `HcclTaskCodeBuilder::Contribute` | override | 从空实现改为完整实现 |
| `HcclTaskCodeBuilder::SupportsTableDriven` | override | 从默认 false 改为 true |
| `HcclTaskCodeBuilder::RenderOpDefTableFields` | override | 新增，生成 HCCL 表项 |
| `HcclTaskCodeBuilder::RenderDispatchOpCaseBody` | override | 新增，生成 case 分支 |
| `HcclTaskCodeBuilder::GetOpDefBuildData` | override | 新增，返回 HcclTaskData |
| `HcclTaskCodeBuilder::RenderDistHelper` | override | 无需生成额外代码 |
| `HcclTaskCodeBuilder::RenderInitResource` | override | 新增，生成从流创建 + hccl_infos_ 初始化 + PrepareTask |
| `Om2CodegenModelBuilder::UpdateStreamFlag` | 修改 | 新增 HCCL stream 的 `RT_STREAM_FORCE_COPY` 标志检测 |
| `Om2ModelExecutor::SetSoHandles` | 新增 | 接收 `map<string, void*>`，通过 `Om2ModelCreate` 透传 |
| `Om2ModelCreate` 签名 | 修改 | 新增 `const std::map<std::string, void*> *so_handles` 参数 |
| Om2Model 析构函数生成 | 新增 | 生成 `UnloadTask` 调用 + follow stream 销毁 |

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
| ---------- | ------------ | :----------- |
| **接口说明** | 接口是否需要评审 | 否（内部接口） |
| **接口说明** | 是否需要补充资料说明 | 否 |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等的说明 | 否（内部接口） |
| **接口兼容** | 接口行为兼容性 | 否（新增 override，不影响已有行为） |
| **接口兼容** | 接口有无兼容性 | 否 |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | 否 |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | 是（Contribute 中参数解析失败需报错） |
| **接口约束** | 是否需要设计单独的测试用例 | 是 |

## 软件设计

### 关键数据结构

#### HcclTaskData（`om2_codegen_types.h` 新增）

```cpp
struct HcclTaskData {
  // 静态数据 — RenderInitResource 赋值到 hccl_infos_[op_index]
  std::string hccl_type, input_name;
  int32_t data_type{0}, reduce_op{0};
  int64_t count{0}, root_id{0};
  uint64_t workspace_mem_size{0};
  std::vector<int64_t> dims;
  std::vector<int32_t> input_zero_copy_flags, output_zero_copy_flags;
  bool support_zero_copy{false};
  uint32_t hccl_qos_cfg{0};

  // 编址元数据 — 编码到 OpDef.task_data.hccl
  std::string op_kernel_lib_name, op_type_name;
  std::vector<uint8_t> private_def_data;
  uint32_t args_idx{0}, num_io_addrs{0}, input_size{0}, output_size{0};
  uint32_t task_id{0};
  int64_t stream_id{0}, used_stream_num{0};
  std::vector<int64_t> attached_stream_ids;
  bool has_overflow{false};
  bool is_collective_comm{false};
};
```

#### OpDefBuildData 扩展（`task_code_builder.h`）

```cpp
struct OpDefBuildData {
  std::vector<OpArgBuildData> ordered_args;
  std::variant<std::monostate, AicoreTaskData, HcclTaskData> task_specific;
};
```

#### OpDef 结构扩展（`stable_part_provider.cc`）

```cpp
struct OpDef {
  OpDispatchType dispatch_type;
  const char *op_name;
  const OpArgInfo *argsInfo;
  union {
    struct { /* AICORE */ } aicore;
    struct { /* AICPU */ } aicpu;
    struct {                      // HCCL — 仅编址元数据
      const char *op_type_name, *op_kernel_lib_name;
      const uint8_t *private_def;
      uint32_t private_def_len;
      uint32_t args_idx, num_io_addrs, input_size;
      uint32_t task_id;
      int64_t stream_id, used_stream_num;
      int64_t attached_stream_ids[MAX_ATTACHED_STREAMS];
      uint32_t num_attached_streams;
      bool has_overflow;
      bool is_collective_comm;
    } hccl;
  } task_data;
};
```

#### OpDispatchType 枚举扩展

```cpp
enum OpDispatchType : uint32_t {
  DISPATCH_AICORE = 0,
  DISPATCH_HCCL   = 1,  // 新增
};
```

#### DispatchOpContext 扩展

```cpp
struct DispatchOpContext {
  // ... 现有字段 ...
  const std::map<std::string, void*> *so_handles;  // 新增，HCCL dlsym 用
};
```

#### Om2Model 类新增成员（`interface_file_code_generator.cc` 生成）

```cpp
std::map<std::string, void*> so_handles_;
std::map<int64_t, std::vector<aclrtStream>> hccl_follow_stream_map_;
std::vector<GETaskKernelHcclInfo> hccl_infos_;
```

### 关键技术/算法

#### 整体数据流

```
编译期:
  TaskDef + OpDesc → Contribute → HcclTaskData
    ├─ 静态数据  → RenderInitResource → hccl_infos_ 初始化代码
    └─ 编址元数据 → RenderOpDefTableFields → kOpDefs[].task_data.hccl

运行时 InitResources:
  1. 创建 follow streams → hccl_follow_stream_map_
  2. hccl_infos_[op_index] = {静态字段}
  3. CallSoFunc("PrepareTask") → store->PrepareTaskAsync()

运行时 Load (DispatchOp):
  1. 地址解析 → ordered_io_addrs
  2. info = hccl_infos_[op_index]（拷贝）
  3. patch 运行时字段
  4. ReportOm2TaskPreprocess → CallSoFunc("LoadTask") → ReportLaunchedOm2Task

析构:
  1. CallSoFunc("UnloadTask") → store->UnloadTask()
  2. 遍历 hccl_follow_stream_map_ → UnBindStream + DestroyStream
```

#### so_handles_ 透传

```
ops_kernel_manager → PluginManager::LoadSo("hcom_graph_adaptor.so")
  → map<string, void*> {op_kernel_lib_name → handle}
  → Om2ModelExecutor::SetSoHandles()
  → Om2ModelCreate() 透传
  → Om2Model::so_handles_
  → 运行时 CallSoFunc(so_handles_, name, func, task)
    → find → mmDlsym → reinterpret_cast → call
```

#### 与 AICORE 表驱动的复用

| 组件 | AICORE | HCCL | 复用程度 |
|------|--------|------|---------|
| `argsInfo[]` 地址解析 | 完整 switch-case | 仅 4 种类型 if-else | 简化复用 |
| `ArgsTable` | GetArgsInfo | 完全相同 | 100% |
| `ordered_io_addrs` | for 循环 | 完全相同 | 100% |
| `ReportOm2Task*` | 有 | 适配 task_type | 适配参数 |
| 下发函数 | `KernelTaskDistribute` | `CallSoFunc` 模板 | 全新 |
| `LaunchConfig` / `L0ArgSlot` | 需要 | 不需要 | 不复用 |
| `RenderInitResource` | 不需要 | 需要（从流 + PrepareTask） | 全新 |

### 流程设计

#### Contribute 流程

```
HcclTaskCodeBuilder::Contribute(context)
  ├─ TaskCodeBuilder::Contribute(context) —— header_
  ├─ 分配 task_id
  ├─ 解析 private_def
  ├─ 解析 KernelHcclDef: hccl_type, workspace_mem_size, is_reduce_op, need_output_addr, is_collective_comm
  ├─ 解析 OpDesc 属性: dataType, count, rootId, reduce_op
  ├─ 解析 used_stream_num
  ├─ 解析 IO + Workspace 地址: ResolveInputAddrs / ResolveOutputAddrs / ResolveWorkspaceAddrs
  ├─ 构建 ordered_arg_values
  ├─ 分配 args_table_entry
  ├─ 解析 zero_copy_flags
  ├─ 填充 stream_id, input_size, output_size
  ├─ 解析 attached_stream_ids
  └─ 解析 overflow 标志
```

#### RenderOpDefTableFields 流程

```
RenderOpDefTableFields(fields, DISPATCH_HCCL)
  ├─ base: dispatch_type, op_name, argsInfo
  ├─ task_data.hccl: op_type_name, op_kernel_lib_name, private_def,
     args_idx, num_io_addrs, input_size, task_id, stream_id,
     used_stream_num, attached_stream_ids, has_overflow, is_collective_comm
```

#### RenderDispatchOpCaseBody 流程

```
RenderDispatchOpCaseBody(items)
  ├─ 阶段1: 前置声明（args_info, ordered_io_addrs, report 向量）
  ├─ 阶段2: 地址解析循环 + attached streams 解析
  └─ 阶段3: copy-patch + ReportOm2TaskPreprocess + CallSoFunc + ReportLaunchedOm2Task
```

### 对子模块的修改

| 模块 | 文件 | 修改内容 |
|------|------|----------|
| OM2 codegen types | `base/common/om2/codegen/om2_codegen_types.h` | 新增 `HcclTaskData`（含 `is_collective_comm`） |
| TaskCodeBuilder base | `base/common/om2/codegen/task_code_builder/task_code_builder.h` | variant 新增 `HcclTaskData` |
| HCCL task builder | `base/common/om2/codegen/task_code_builder/hccl/hccl_task_code_builder.h` | 声明 `RenderInitResource` 等方法 |
| HCCL task builder | `base/common/om2/codegen/task_code_builder/hccl/hccl_task_code_builder.cc` | 实现 Contribute / SupportsTableDriven / RenderOpDefTableFields / RenderDispatchOpCaseBody / GetOpDefBuildData / RenderDistHelper / RenderInitResource |
| OM2 model class generator base | `base/common/om2/codegen/om2_model_class_generator_base.h` | 新增 `VarRef hccl_infos_` |
| OM2 model class generator base | `base/common/om2/codegen/om2_model_class_generator_base.cc` | 构造函数初始化 `hccl_infos_` |
| Stable parts | `base/common/om2/codegen/emitter/stable_parts/stable_part_provider.cc` | OpDef 新增 `hccl` union；`DISPATCH_HCCL` 枚举；`DispatchOpContext` 新增 `so_handles`；`Om2ModelCreate` 签名新增参数 |
| Interface file generator | `base/common/om2/codegen/file_code_generator/interface_file_code_generator.cc` | Om2Model 新增 `so_handles_`、`hccl_follow_stream_map_`、`hccl_infos_`；析构函数生成 UnloadTask + 从流销毁 |
| Resources file generator | `base/common/om2/codegen/file_code_generator/resources_file_code_generator.cc` | `BuildInitResourcesMethod` 调用 `RenderInitResource`；`DispatchOp` 支持 copy-patch |
| OM2 codegen model builder | `base/common/om2/codegen/om2_codegen_model_builder.cc` | `UpdateStreamFlag` 增加 HCCL `RT_STREAM_FORCE_COPY` 检测 |
| OM2 codegen utils | `base/common/om2/codegen/om2_codegen_utils.cc` | `kSupportedTaskTypes` 加入 `MODEL_TASK_HCCL` |
| OM2 model executor | `runtime/om2/om2_model_executor.h/.cc` | 新增 `SetSoHandles()` setter + `so_handles_` 成员 |
| ops_kernel_manager | `compiler/engines/manager/opskernel_manager/ops_kernel_manager.cc` | dlopen `hcom_graph_adaptor.so`，封装 map，调用 `SetSoHandles()` |
| hcom_graph_adaptor.so | — | 导出 `PrepareTask` / `LoadTask` / `UnloadTask` |

### 错误处理

#### 系统错误

- HCCL 参数解析失败（如不支持的 dataType）：`Contribute` 返回 FAILED，codegen 终止
- `private_def` 内存拷贝失败：`Contribute` 返回 FAILED，codegen 终止

#### 接口错误

- `so_handles_` 中未找到 `op_kernel_lib_name`：返回 `ACL_ERROR_FAILURE`
- `mmDlsym` 返回 nullptr：返回 `ACL_ERROR_FAILURE`
- dlsym 获取的函数返回非 0：返回 `ACL_ERROR_FAILURE`
- `DispatchOp` 中 `hccl_follow_stream_map_` 未找到 `stream_id`：返回 `ACL_ERROR_FAILURE`
- `args_info` 为空：返回 `ACL_ERROR_FAILURE`
- 析构时 `UnloadTask` 失败：记录日志但不中断析构流程

## 安全检查

### 编码军规

参考 编码军规.md

### 编码检查项

| **检查项** | **检查项说明** | **是否涉及** |
| ---------- | -------------- | :----------- |
| **是否涉及资源生命周期管理** | 是。Follow streams 在 `InitResources` 创建，生命周期为 Om2Model 级别。Om2Model 析构时执行 dlsym `UnloadTask` + `aclmdlRIUnBindStream` + `aclrtDestroyStream`。`so_handles_` 中的 dlopen handle 由 `ops_kernel_manager` 管理，Om2Model 不负责 dlclose | 是 |
| **是否创建新线程** | 否。HCCL 下发在 Load 阶段的调用线程执行 | 否 |

## 兼容性检查

- 老 OM（含 HCCL task 的 OM v1）在新版本 OM2 加载器下需正常工作：OM v1 走 `DavinciModel` 路径，不受 OM2 codegen 影响
- `DISPATCH_HCCL = 1` 新增枚举值，不影响 `DISPATCH_AICORE = 0` 的已有行为
- 含 HCCL task 的模型编译为 OM2 后，老版本 OM2 加载器无法识别 `DISPATCH_HCCL`：需版本校验

## DT设计

### 测试边界

- 测试入口：`HcclTaskCodeBuilder` 各方法（UT）、OM2 模型编译+加载+执行（ST）
- 测试出口：codegen 产物正确性、HCCL 通信结果正确性
- 打桩模块：`Om2ModelUtils`、`so_handles_` map（mock dlopen handle + dlsym 返回的函数指针）、`hcom_graph_adaptor.so` 导出函数

### 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
| ------------ | -------------- | ------------ | ------------ |
| **功能** | Contribute 正确解析 HCCL 参数 | 构造 TaskDef + OpDesc，验证 HcclTaskData 字段 | UT |
| **功能** | RenderOpDefTableFields 生成正确的 OpDef 表项 | 验证生成的 AST 节点 | UT |
| **功能** | RenderDispatchOpCaseBody 生成正确的 case 分支 | 验证生成的 AST 节点 | UT |
| **功能** | RenderInitResource 生成正确的从流创建 / hccl_infos_ 初始化 / PrepareTask 调用 | 验证生成的 AST 节点 | UT |
| **功能** | 零拷贝标志正确传递到 GETaskKernelHcclInfo | 构造含 zero_copy_flag 的 TaskDef，验证 flags | UT |
| **功能** | so_handles_ map 查找 + dlsym 正确调用 | mock so_handles_ map + mock 导出函数 | UT |
| **功能** | Om2Model 析构时 UnloadTask + 从流销毁 | 验证 aclmdlRIUnBindStream + aclrtDestroyStream 调用序列 | UT |
| **功能** | 含 HcomAllReduce 模型编译为 OM2 后 Load + Run | 构造 ComputeGraph 含 HCCL 算子，编译+执行 | ST |
| **功能** | 含 HcomBroadcast 模型编译为 OM2 后 Load + Run | 同上 | ST |
| **功能** | 含 HcomAllGather 模型编译为 OM2 后 Load + Run | 同上 | ST |
| **功能** | used_stream_num=0 时不创建从流 | 构造无 used_stream_num 属性的 OpDesc | UT |
| **功能** | 同一主流多 task 共享从流 | 构造同一 stream 下多个 HCCL task | UT |
| **性能** | DispatchOp switch-case 无性能劣化 | 对比 AICORE case 的执行耗时 | ST |
| **兼容性** | 不含 HCCL 的模型编译不受影响 | 纯 AICORE 模型编译+执行 | ST |
| **特性交叉** | 动态 shape 静态子图含 HCCL 算子 | 构造混合图，验证静态子图 OM2 路径 | ST |

### 测试框架设计

当前测试框架满足测试要求，无需新增测试类。UT 复用 `tests/ge/ut/` 框架，ST 复用 `tests/ge/st/` 框架。

## 验收标准

1. 含 HcomAllReduce / HcomBroadcast / HcomAllGather / HcomReduceScatter 的模型可成功编译为 OM2 产物
2. OM2 产物 Load 阶段 `DispatchOp` 正确走 `DISPATCH_HCCL` case 分支
3. HCCL task 正确下发，多卡通信结果与 V1 静态执行器一致
4. 纯 AICORE 模型的 OM2 编译和执行不受影响
5. codegen 阶段对编译时长影响 < 1%
