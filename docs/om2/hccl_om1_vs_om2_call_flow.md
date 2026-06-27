# OM1 vs OM2：HCCL 调用链对比

## 简介

本文档用时序图展示 OM1 (V1) 和 OM2 中 HCCL 三个核心函数（`PrepareTask` / `LoadTask` / `UnloadTask`）的完整调用链，对比两者的架构差异。

- **OM1 (V1)**：`HcclTaskInfo` 静态执行器路径（`runtime/v1/graph/load/model_manager/task_info/hccl/hccl_task_info.cc`）
- **OM2**：codegen 表驱动路径（`base/common/om2/codegen/` + `runtime/om2/`），采用 `map<string, void*>` + `CallSoFunc<T>` 模板（封装 `mmDlsym`）动态调用方案

关联设计文档：[hccl_om2_table_driven.md](hccl_om2_table_driven.md)

---

## OM1 (V1) HCCL 调用链

### 2.1 PrepareTask 调用链

```mermaid
sequenceDiagram
    participant Init as HcclTaskInfo::Init()
    participant PDef as GetPrivateDefByTaskDef
    participant Ext as OpDesc ext attr
    participant Mgr as OpsKernelExecutorManager
    participant CK as CreateKernelHcclInfo
    participant Util as HcomOmeUtil
    participant SA as SetAddrs / SetWorkspace
    participant SF as SetFollowStream
    participant TT as TransToGETaskInfo
    participant Store as HcomOpsKernelInfoStore

    Init->>PDef: 获取 ops_kernel_store_ 指针
    alt Path A: 编译期 ext attr 注入
        PDef->>Ext: TryGetExtAttr("OpsKernelInfoStorePtr")
        Note over Ext: TaskGenerator::SetKernelInfo() 在编译期注入<br/>GELib::OpsKernelManagerObj().GetOpsKernelInfoStore("ops_kernel_info_hccl")
    else Path B: 运行时 fallback
        PDef->>Mgr: GetExecutor("ops_kernel_info_hccl", store)
        Note over Mgr: 懒加载 libhcom_executor.so → PluginManager::LoadSo()
    end

    Init->>CK: CreateKernelHcclInfo(op_desc)
    Note over CK: 创建 GETaskKernelHcclInfo 容器<br/>HCOM 算子: 1个, Horovod: 按输入数

    Init->>Util: GetHcclType / GetHcclDataType / GetHcclCount / GetAllRootId
    Note over Util: 从 OpDesc 属性和 tensor descriptor 解析<br/>count = aligned_size / data_type_size (512字节对齐)

    Init->>SF: SetFollowStream(op_desc)
    Note over SF: used_stream_num → hccl_stream_num<br/>创建/复用 follow streams (RT_STREAM_PERSISTENT|RT_STREAM_FORCE_COPY)

    Init->>SA: SetAddrs / SetWorkspace / SetOverflowAddrs
    Note over SA: FeatureBaseRefreshable → args slot 地址<br/>IsReduceOp / UpdateOutputAddr → 字符串比较<br/>SetZeroCopyAddrs → 零拷贝映射

    Init->>TT: TransToGETaskInfo(ge_task)
    Note over TT: 打包 GETaskInfo:<br/>type=MODEL_TASK_HCCL, stream=stream_,<br/>kernelHcclInfo=kernel_hccl_infos_,<br/>privateDef=private_def_, opsKernelStorePtr=ops_kernel_store_

    Init->>Store: ops_kernel_store_->PrepareTaskAsync(ge_task)
    Note over Store: ⚠️ HcomOpsKernelInfoStore 没有重写 PrepareTaskAsync<br/>基类默认实现: return SUCCESS (空操作)
```

**关键点：**

1. **`ops_kernel_store_` 获取**：两条路径。
   - **Path A（优先）**：编译期 `TaskGenerator::SetKernelInfo()` 通过 `GELib::OpsKernelManagerObj().GetOpsKernelInfoStore("ops_kernel_info_hccl")` 获取指针，注入到 OpDesc ext attr `"OpsKernelInfoStorePtr"` 中。
   - **Path B（fallback）**：`OpsKernelExecutorManager::GetExecutor()` 懒加载 `libhcom_executor.so`。

2. **PrepareTaskAsync 是空操作**：`HcomOpsKernelInfoStore` 继承基类 `OpsKernelInfoStore::PrepareTaskAsync()` 的默认实现（直接 `return SUCCESS`），不执行任何实际工作。真正的初始化在 `CreateKernelHcclInfo`、`SetAddrs`、`SetFollowStream` 等步骤中完成。

3. **`kernel_hccl_infos_`**（`vector<GETaskKernelHcclInfo>`）在此阶段被填充了全部执行参数（地址、stream、workspace、zero_copy_flags 等），供后续 `Distribute` 阶段使用。

---

### 2.2 LoadTask 调用链

```mermaid
sequenceDiagram
    participant DM as DavinciModel::DistributeTask()
    participant Dist as HcclTaskInfo::Distribute()
    participant TT as TransToGETaskInfo
    participant ARS as AssembleAttachedRtStream
    participant Store as HcomOpsKernelInfoStore
    participant Hcom as InitHcom / InitGroup
    participant GT as GetCollectiveTypeFromTaskInfo
    participant TV as GetTagVectorInfo
    participant WS as SetWorkspaceResource
    participant KO as HCCLOpsKernel
    participant KFT as kernelFuncTable_[hccl_type]()
    participant HCCL as HCCL C API

    DM->>Dist: Distribute()
    Dist->>TT: TransToGETaskInfo(ge_task)
    Note over TT: 重新打包 GETaskInfo<br/>(与 Init 末尾调用的是同一个函数)

    Dist->>ARS: AssembleAttachedRtStream(ge_task)
    Note over ARS: op_desc->GetAttachedStreamIds()<br/>→ davinci_model_->GetStreamList()<br/>→ ge_task.rt_attached_streams

    Dist->>Store: ops_kernel_store_->LoadTask(ge_task)

    rect rgb(240, 248, 255)
        Note over Store,HCCL: HcomOpsKernelInfoStore::LoadTask() 内部
        Store->>Hcom: InitHcom() / InitGroup()
        Note over Hcom: 初始化 HCCL 通信域和 group

        Store->>GT: GetCollectiveTypeFromTaskInfo(task, sCollectiveType)
        Note over GT: 从 kernelHcclInfo[0].hccl_type 提取<br/>如 "HcomAllReduce"

        Store->>TV: GetTagVectorInfo(task, sCollectiveType, tagVec)
        Note over TV: 从 privateDef 解析 nodeNameHash/graphId/group<br/>生成 HCCL tag 字符串

        Store->>WS: SetKnownShapeWorkspaceResource()<br/>或 SetUnknownShapeWorkspaceResource()
        Note over WS: offset 模式 vs addr 模式

        Store->>Store: SetAttachedStream(task)
        Note over Store: ActivateSubStreams(task)

        Store->>KO: HCCLOpsKernel(task, sCollectiveType, tagVec)
        KO->>KFT: kernelFuncTable_[hccl_type](task, tagVec)

        alt AllReduce
            KFT->>HCCL: HcomAllReduce(tag, input, output, count, dataType, reduceType, group, stream)
        else Broadcast
            KFT->>HCCL: HcomBroadcast(tag, input, output, count, dataType, root, group, stream)
        else AllGather
            KFT->>HCCL: HcomAllGather(tag, input, output, count, dataType, group, stream)
        else ReduceScatter
            KFT->>HCCL: HcomReduceScatter(tag, input, output, count, dataType, reduceType, group, stream)
        else Send/Receive
            KFT->>HCCL: HcomSend() / HcomReceive()
        else AllToAll
            KFT->>HCCL: HcomAllToAll() / HcomAlltoAllV() / HcomAlltoAllVC()
        else Reduce
            KFT->>HCCL: HcomReduce(tag, input, output, count, dataType, reduceType, root, group, stream)
        end
    end

    Dist->>Dist: InsertDumpOp(kDumpOutput)
    Dist->>Dist: CacheLastTaskExtendInfoIfCollective()
```

**关键点：**

1. **`TransToGETaskInfo` 被调用多次**：同一个函数在 `Init`（末尾）、`Distribute`、`Release` 中各调用一次，每次都根据当前 `HcclTaskInfo` 成员重新构造 `GETaskInfo`。

2. **`kernelFuncTable_` 是字符串 key 的 map**：`std::map<std::string, std::function<...>>`，将 `hccl_type` 字符串（如 `"HcomAllReduce"`）映射到具体的 kernel 函数。这是一个 **运行时字符串查找**。

3. **`taskIDtoTag_`**：`LoadTask` 中将 `task.id → tagVec` 保存到 `HcomOpsKernelInfoStore` 成员 map 中，供后续 `UnloadTask` 使用。

4. **Follow streams 激活**：在 `Init` 中创建、`LoadTask` 中通过 `ActivateSubStreams` 激活（HCCL 运行时层面）。

---

### 2.3 UnloadTask 调用链

```mermaid
sequenceDiagram
    participant DM as DavinciModel::Unload()
    participant Rel as HcclTaskInfo::Release()
    participant TT as TransToGETaskInfo
    participant Store as HcomOpsKernelInfoStore
    participant UT as HcomUnloadTask
    participant Dtor as ~HcclTaskInfo()

    DM->>Rel: Release()
    Rel->>TT: TransToGETaskInfo(ge_task)
    Rel->>Store: ops_kernel_store_->UnloadTask(ge_task)

    rect rgb(255, 245, 238)
        Note over Store,UT: HcomOpsKernelInfoStore::UnloadTask() 内部
        Store->>Store: taskIDtoTag_[task.id] → tagVec
        loop 每个 tag
            Store->>UT: HcomUnloadTask(group, tag)
            Note over UT: 卸载 HCCL 通信资源
        end
        Store->>Store: HcomAicpuStreamUnRegister(task)
        Store->>Store: DeactivateSubStreams(task)
        Store->>Store: taskIDtoTag_.erase(task.id)
    end

    Note over Dtor: HcclTaskInfo 析构时:<br/>释放 private_def_ (aclrtFreeHost)<br/>释放 HCCL streams (aclrtDestroyStream)
```

**关键点：**

1. **`taskIDtoTag_` 是关键映射**：在 `LoadTask` 中写入、`UnloadTask` 中通过 `task.id` 查找对应的 tag 列表。tag 是 HCCL 通信域的标识符（由 `nodeNameHash`、`graphId`、`group` 等字段生成）。

2. **UnloadTask 不销毁 stream**：`HcomOpsKernelInfoStore::UnloadTask()` 只卸载 task 和反激活子流，不销毁 stream 资源和 `private_def_`。这些资源的释放发生在 `HcclTaskInfo::~HcclTaskInfo()` 析构函数中。

3. **错误处理宽松**：`Release()` 中 `ops_kernel_store_` 为 nullptr 时直接返回错误，但外部调用者通常不会因 `Release` 失败而中断卸载流程。

---

## OM2 HCCL 调用链设计

### 3.0 数据流总览

```mermaid
sequenceDiagram
    participant OSKM as ops_kernel_manager.cc
    participant PM as PluginManager
    participant So as libhcom_graph_adaptor.so
    participant Exec as Om2ModelExecutor
    participant MC as Om2ModelCreate
    participant GenSo as 生成的 .so (Om2Model)

    Note over OSKM: 在线场景

    OSKM->>PM: LoadSo("libhcom_graph_adaptor.so")
    PM->>So: mmDlopen()
    So-->>PM: handle (void*)
    PM-->>OSKM: handles_["ops_kernel_info_hccl"] = handle

    OSKM->>Exec: SetSoHandles({"ops_kernel_info_hccl" → handle})
    Note over Exec: om2_executor 保存 so_handles_ (map<string, void*>)

    Exec->>MC: Om2ModelCreate(..., &so_handles_)
    Note over MC: 透传 map 指针到生成的 .so

    MC->>GenSo: Om2Model::so_handles_ = *so_handles
    Note over GenSo: 生成的 .so 保存为成员

    Note over GenSo: 运行时通过 CallSoFunc<GETaskInfo> 模板<br/>封装 find + dlsym + reinterpret_cast + call
```

**关键设计决策：**

- `map<string, void*>` 的 key 是 `op_kernel_lib_name`（如 `"ops_kernel_info_hccl"`），该值在 codegen 阶段从 `OpDesc::GetOpKernelLibName()` 获取，编码到 `kOpDefs[].task_data.hccl.op_kernel_lib_name` 中
- 生成的 .so **零 GE 依赖**：仅使用 `std::map`、`std::string`、`mmDlsym`（mmpa 库）和 `aclrtStream`
- 此模式与 `PluginManager::handles_`（`inc/graph_metadef/common/plugin/plugin_manager.h:276`）完全一致

---

### 3.1 PrepareTask 调用链（OM2）

```mermaid
sequenceDiagram
    participant IR as Om2Model::InitResources()
    participant Codegen as codegen 生成的代码
    participant So as libhcom_graph_adaptor.so
    participant Store as HcomOpsKernelInfoStore

    IR->>Codegen: 执行 RenderInitResource 生成的代码

    rect rgb(230, 255, 230)
        Note over Codegen: 阶段1: 创建 follow streams
        Codegen->>Codegen: aclrtCreateStreamWithConfig(RT_STREAM_PERSISTENT|RT_STREAM_FORCE_COPY)
        Codegen->>Codegen: aclmdlRIBindStream(model_handle_, stream)
        Codegen->>Codegen: hccl_follow_stream_map_[stream_id].push_back(stream)
    end

    rect rgb(255, 255, 230)
        Note over Codegen,Store: 阶段2: dlsym 获取 PrepareTask 并调用
        Codegen->>Codegen: so_handles_.find(kOpDefs[i].task_data.hccl.op_kernel_lib_name)
        Note over Codegen: 返回 it_handle (key="ops_kernel_info_hccl")

        Codegen->>Codegen: BuildHcclTaskInfo(&ge_task, &kOpDefs[i].task_data.hccl, ...)
        Note over Codegen: 等价 V1 TransToGETaskInfo<br/>构造 GETaskInfo

        Codegen->>So: CallSoFunc<GETaskInfo>(so_handles_,<br/>op_kernel_lib_name, "PrepareTask", ge_task)
        Note over So: 入参 GETaskInfo*, 与 V1 一致:
        So->>Store: store->PrepareTaskAsync(ge_task)
        Note over Store: 与 V1 不同:<br/>OM2 的 PrepareTask 预期有实际实现
    end
```

**与 V1 的关键区别：**

| 维度 | OM1 (V1) | OM2 |
|------|----------|-----|
| PrepareTask 实现 | 空操作（基类默认 `return SUCCESS`） | 预期有实际实现，用于预准备 task |
| 调用方式 | `ops_kernel_store_->PrepareTaskAsync(ge_task)` — C++ 虚函数 | `CallSoFunc<GETaskInfo>(so_handles_, lib_name, "PrepareTask", ge_task)` — 模板 + dlsym |
| 参数 | `GETaskInfo&` 对象引用 | `GETaskInfo*`（生成的 .so 通过 `BuildHcclTaskInfo` 构造，以 `void*` 传递） |
| follow stream 创建 | `HcclTaskInfo::SetFollowStream()` 中创建 | `RenderInitResource` 生成创建代码，`InitResources` 阶段执行 |
| 执行时机 | `HcclTaskInfo::Init()` 末尾 | `Om2Model::InitResources()` 中（模型级，一次性） |

---

### 3.2 LoadTask 调用链（OM2）

```mermaid
sequenceDiagram
    participant Dispatch as DispatchOp(&kOpDefs[i], ctx)
    participant Codegen as codegen 生成的代码
    participant So as libhcom_graph_adaptor.so
    participant Store as HcomOpsKernelInfoStore
    participant HCCL as HCCL C API

    Dispatch->>Codegen: case DISPATCH_HCCL:

    rect rgb(230, 240, 255)
        Note over Codegen: 阶段1: 前置声明
        Codegen->>Codegen: ArgsInfo *args_info = ctx.args_table.GetArgsInfo(args_idx)
        Codegen->>Codegen: vector<uint64_t> ordered_io_addrs
    end

    rect rgb(240, 255, 240)
        Note over Codegen: 阶段2: 地址解析循环
        loop j = 0..num_io_addrs
            Codegen->>Codegen: switch(argsInfo[j].type)
            Note over Codegen: INPUT/OUTPUT/CONST_TENSOR → HandleInputOutputArg()<br/>WORKSPACE → HandleWorkspaceArg()
            Codegen->>Codegen: ordered_io_addrs[j] = addr
        end
    end

    rect rgb(255, 240, 240)
        Note over Codegen: 阶段2.5: 解析 attached streams
        loop k = 0..num_attached_streams
            Codegen->>Codegen: ctx.stream_list[attached_stream_ids[k]] → attached_streams
        end
    end

    rect rgb(255, 255, 230)
        Note over Codegen,So: 阶段3: 下发（等价 V1 Distribute）

        Codegen->>Codegen: memcpy_s(args_info->host_addr, ordered_io_addrs)
        Note over Codegen: 将 io_addrs 拷贝到 args table

        Codegen->>Codegen: so_handles_.find(op->task_data.hccl.op_kernel_lib_name)
        Note over Codegen: key = "ops_kernel_info_hccl"

        Codegen->>Codegen: hccl_follow_stream_map_.find(op->task_data.hccl.stream_id)
        Note over Codegen: 获取 follow streams

        Codegen->>Codegen: BuildHcclTaskInfo(&ge_task, &op->task_data.hccl,<br/>ordered_io_addrs, args_dev_addr,<br/>hccl_streams, attached_streams, ...)
        Note over Codegen: 等价 V1 TransToGETaskInfo + SetAddrs<br/>构造 GETaskInfo

        Codegen->>So: CallSoFunc<GETaskInfo>(so_handles_,<br/>op_kernel_lib_name, "LoadTask", ge_task)
        Note over So: 模板封装 find + dlsym +<br/>reinterpret_cast + call
    end

    rect rgb(240, 248, 255)
        Note over So,HCCL: hcom_graph_adaptor.so 内部 (与 V1 逻辑一致)
        So->>Store: 入参 GETaskInfo*, 直接调用:
        So->>Store: store->LoadTask(ge_task)
        Note over Store: is_reduce_op / need_output_addr 已是 bool 常量<br/>无需运行时 strcmp
        So->>Store: InitHcom() / InitGroup()
        So->>Store: GetTagVectorInfo() / SetWorkspaceResource()
        So->>Store: HCCLOpsKernel() → kernelFuncTable_[hccl_type]()
        Store->>HCCL: HcomAllReduce() / HcomBroadcast() / ...
    end
```

**与 V1 的关键区别：**

| 维度 | OM1 (V1) | OM2 |
|------|----------|-----|
| 调用方式 | `ops_kernel_store_->LoadTask(ge_task)` — C++ 虚函数 | `CallSoFunc<GETaskInfo>(so_handles_, lib_name, "LoadTask", ge_task)` — 模板 + dlsym，与 V1 `Status LoadTask(GETaskInfo &task)` 一致 |
| GETaskInfo | 在 `HcclTaskInfo::TransToGETaskInfo()` 中构造，跨 .so 边界传递 | 生成的 .so 通过 `BuildHcclTaskInfo` 构造（等价 V1 TransToGETaskInfo），以 `void*` 传递给 dlsym 函数 |
| 地址解析 | `HcclTaskInfo::Distribute()` 独立实现 | 复用 AICORE 的 `argsInfo[]` 循环机制 |
| hccl_type 分类 | 运行时 `strcmp`（`IsReduceOp`/`UpdateOutputAddr`） | 编译期判定为 `bool` 常量，编码到 `kOpDefs[].is_reduce_op`/`need_output_addr` |
| attached stream | 运行时从 `DavinciModel::stream_list_` 查找 | `kOpDefs[].attached_stream_ids[]` 编译期嵌入，DispatchOp 从 `ctx.stream_list` 解析 |
| follow stream | `HcclTaskInfo::SetFollowStream()` 在 Init 中创建 | `RenderInitResource` 生成创建代码，`hccl_follow_stream_map_` 模型级管理 |

---

### 3.3 UnloadTask 调用链（OM2）

```mermaid
sequenceDiagram
    participant Dtor as Om2Model::~Om2Model()
    participant Codegen as codegen 生成的代码
    participant So as libhcom_graph_adaptor.so
    participant Store as HcomOpsKernelInfoStore

    Dtor->>Codegen: 执行析构函数中生成的清理代码

    rect rgb(255, 245, 238)
        Note over Codegen,Store: 阶段1: UnloadTask 每个 HCCL task

        loop 每个 HCCL op
            Codegen->>Codegen: BuildHcclTaskInfo(&ge_task, &kOpDefs[i].task_data.hccl, ...)
            Note over Codegen: 等价 V1 TransToGETaskInfo

            Codegen->>So: CallSoFunc<GETaskInfo>(so_handles_,<br/>op_kernel_lib_name, "UnloadTask", ge_task)
            Note over So: 入参 GETaskInfo*, 直接调用:
            So->>Store: store->UnloadTask(ge_task)
            Note over Store: taskIDtoTag_[task.id] → tagVec<br/>HcomUnloadTask(group, tag) for each tag<br/>HcomAicpuStreamUnRegister()<br/>DeactivateSubStreams()
        end
    end

    rect rgb(230, 255, 230)
        Note over Codegen: 阶段2: 销毁 follow streams

        loop hccl_follow_stream_map_ 每条主流
            loop 每个从流
                Codegen->>Codegen: aclmdlRIUnBindStream(model_handle_, stream)
                Codegen->>Codegen: aclrtDestroyStream(stream)
            end
        end
    end
```

**与 V1 的关键区别：**

| 维度 | OM1 (V1) | OM2 |
|------|----------|-----|
| 调用方式 | `ops_kernel_store_->UnloadTask(ge_task)` — C++ 虚函数 | `CallSoFunc<GETaskInfo>(so_handles_, lib_name, "UnloadTask", ge_task)` — 模板 + dlsym |
| follow stream 销毁 | `HcclTaskInfo::~HcclTaskInfo()` 逐个销毁 | `~Om2Model()` 遍历 `hccl_follow_stream_map_` 批量销毁 |
| 销毁时机 | 每个 HcclTaskInfo 析构时独立执行 | 模型析构时统一执行，顺序为: UnloadTask → UnBindStream → DestroyStream |
| 错误容忍 | `ops_kernel_store_` 为 nullptr 时返回错误 | handle 未找到或 dlsym 返回 nullptr 时跳过，不中断析构流程 |

---

## OM1 vs OM2 对比总结

| 对比维度 | OM1 (V1) HcclTaskInfo | OM2 (表驱动 + dlsym) |
|----------|----------------------|----------------------|
| **架构模式** | 运行时 C++ 虚函数调用 | 编译期生成静态表 + dlsym 动态函数调用 |
| **Store 获取方式** | `ops_kernel_store_` 裸指针（OpDesc ext attr 或 OpsKernelExecutorManager） | `so_handles_` map（`op_kernel_lib_name` → dlopen handle），经 SetSoHandles setter → Om2ModelCreate 透传 |
| **函数调用方式** | `store->LoadTask(ge_task)` — C++ 虚函数 | `CallSoFunc<GETaskInfo>` 模板：封装 `find + dlsym + reinterpret_cast<int32_t(*)(GETaskInfo)> + call` |
| **GE 头文件依赖** | 需要 `#include` `ops_kernel_info_store.h`、`ge_task_info.h` 等 | 零依赖：仅 `std::map`、`string`、`mmDlsym`、`aclrtStream`，`CallSoFunc<T>` 模板参数化 |
| **GETaskInfo** | 在 `HcclTaskInfo::TransToGETaskInfo()` 中完整构造，跨 .so 边界传递 | 生成的 .so 通过 `BuildHcclTaskInfo` 构造（等价 V1 TransToGETaskInfo + SetAddrs），`CallSoFunc<GETaskInfo>` 调用 |
| **参数传递** | `GETaskInfo&` 对象引用（含 `vector<GETaskKernelHcclInfo>` 等） | `GETaskInfo task` — 值传递（`CallSoFunc<T>` 模板参数 `T = GETaskInfo`），与 V1 `Status Func(GETaskInfo &task)` 对应 |
| **PrepareTask** | 默认空实现（no-op） | 预期有实际实现 |
| **LoadTask 内部分发** | `kernelFuncTable_[hccl_type]()` — 运行时 map 查找 | **相同**：插件侧 `HcomOpsKernelInfoStore` 内部逻辑复用 |
| **IsReduceOp / UpdateOutputAddr** | 运行时 `strcmp` 字符串比较 | 编译期决定为 `bool` 常量，编码到 `kOpDefs[]` |
| **地址解析** | `HcclTaskInfo` 独立实现 | 复用 AICORE 的 `argsInfo[]` 表驱动循环 |
| **Follow stream 创建** | `SetFollowStream()` + `CreateStream()` 在 `HcclTaskInfo::Init()` 中 | `RenderInitResource` 生成创建代码，`InitResources` 阶段执行 |
| **Follow stream 销毁** | `~HcclTaskInfo()` 逐个销毁 | `~Om2Model()` 遍历 `hccl_follow_stream_map_` 批量销毁 |
| **Stream FORCE_COPY 标志** | `DavinciModel::CollectHcomRelatedStreams` 运行时遍历 | `Om2CodegenModelBuilder::UpdateStreamFlag` 编译期设置 |
| **Attached stream 传递** | `AssembleAttachedRtStream()` 运行时查找 | `kOpDefs[].attached_stream_ids[]` 编译期嵌入 |
| **Overflow 检测** | `SetOverflowAddrs()` 运行时从 DavinciModel 获取 | `has_overflow` flag 编译期嵌入，DispatchOp 传 `ctx.overflow_addr` |
| **多 task 共享 follow stream** | 全局 map（`DavinciModel::GetHcclFolowStream()`）+ mutex | 模型级 map（`hccl_follow_stream_map_`），无锁（模型级生命周期） |
| **Offline/Online** | 统一走 HcclTaskInfo | Online: `ops_kernel_manager` dlopen + setter 注入；Offline: 无 map，需 stub |
| **性能** | 每次 Load 构造 `GETaskInfo`（含 vector 拷贝）+ 运行时 `strcmp` | 地址解析统一循环，dlsym 一次调用，无运行时字符串比较 |
| **代码复用** | N/A | 与 `PluginManager::GetAllFunctions` 模式一致（`inc/graph_metadef/common/plugin/plugin_manager.h`） |

---

## 关键文件索引

| 文件 | 说明 |
|------|------|
| `runtime/v1/graph/load/model_manager/task_info/hccl/hccl_task_info.cc` | V1 HcclTaskInfo::Init/Distribute/Release |
| `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_ops_kernel_info_store.cc` | V1 HcomOpsKernelInfoStore::LoadTask/UnloadTask 实际实现 |
| `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_ops_kernel_info_store.h` | HcomOpsKernelInfoStore 类声明 |
| `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.h` | `HCCL_OPS_LIB_NAME = "ops_kernel_info_hccl"` |
| `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/plugin_manager.cc` | HcomPlugin 入口：GetOpsKernelInfoStores 注册 |
| `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/dlhccl_function.cc` | dlopen libhccl.so → dlsym HCCL C API 函数 |
| `inc/graph_metadef/common/opskernel/ops_kernel_info_store.h` | OpsKernelInfoStore 基类（PrepareTaskAsync/LoadTask/UnloadTask） |
| `inc/graph_metadef/common/opskernel/ge_task_info.h` | GETaskInfo / GETaskKernelHcclInfo 结构体定义 |
| `inc/graph_metadef/common/plugin/plugin_manager.h` | PluginManager::handles_（map<string, void*>）+ dlsym 模式 |
| `compiler/engines/manager/opskernel_manager/ops_kernel_manager.cc` | 在线场景 dlopen 入口 |
| `compiler/graph/build/task_generator.cc` | `SetKernelInfo()` 注入 OpsKernelInfoStorePtr ext attr |
| `docs/om2/hccl_om2_table_driven.md` | OM2 HCCL 表驱动完整设计（关联文档） |
