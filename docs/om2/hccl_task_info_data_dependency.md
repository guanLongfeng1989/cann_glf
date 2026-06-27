# HcclTaskInfo 依赖分析

> 源文件: `runtime/v1/graph/load/model_manager/task_info/hccl/hccl_task_info.{h,cc}`

---

## 一、整体依赖总览

### 1.1 直接 `#include` 依赖 (.cc 文件)

| 头文件 | 提供的功能 |
|--------|-----------|
| `hccl_task_info.h` | 自身类声明 |
| `common/checker.h` | `GE_CHECK_NOTNULL`、`GE_CHK_STATUS_RET`、`GE_ASSERT_TRUE` 等断言宏 |
| `common/aclrt_malloc_helper.h` | `AclrtMallocHost` host 内存分配封装 |
| `graph/ge_context.h` | `GetContext()` 获取全局 GE 上下文（如溢出检测开关） |
| `graph/load/model_manager/davinci_model.h` | `DavinciModel` — 模型运行时核心类，提供 stream、内存、dump 属性等 |
| `graph/load/model_manager/model_utils.h` | `ModelUtils` — 获取算子的 input/output/workspace 尺寸和地址，以及地址刷新判断 |
| `opskernel_executor/ops_kernel_executor_manager.h` | `OpsKernelExecutorManager` — 按 kernel lib name 查找 executor 单例 |
| `acl/acl_rt.h` | `aclrtFreeHost`、`aclrtMemcpy`、`ACL_SUCCESS` 等 Ascend Runtime API |
| `acl/acl_mdl.h` | `aclmdlRIBindStream` 模型 stream 绑定 |
| `runtime/dev.h` | `rtGetTsMemType`、`RT_MEMORY_TS`、`RT_MEMORY_HBM` 等 device 内存类型 |

### 1.2 通过头文件间接依赖 (.h 文件引入)

| 头文件 | 提供的类/结构 | 用途 |
|--------|--------------|------|
| `task_info.h` | **`TaskInfo`** 基类 + `REGISTER_TASK_INFO` 宏 | 虚接口 `Distribute()`/`Release()`/`UpdateHostArgs()` 等 |
| `ops_kernel_info_store.h` | **`OpsKernelInfoStore`** | HCCL 算子 kernel store 抽象，提供 `PrepareTaskAsync()`/`LoadTask()`/`UnloadTask()` |
| `ge_task_info.h` | **`GETaskInfo`** / **`GETaskKernelHcclInfo`** | 传递给 HCCL 的 task 信息结构体 |
| `hcom_ome_util.h` | **`HcomOmeUtil`** | HCCL 工具类：获取 hccl_type/data_type/count/root_id/operation_type 等 |
| `dump_op.h` | **`DumpOp`** | dump 算子，用于 InsertDumpOp 流程 |
| `args_io_addrs_updater.h` | **`ArgsIoAddrsUpdater`** | 管理 args 中 IO 地址的动态刷新和重映射 |

### 1.3 TaskInfo — 继承

```
HcclTaskInfo
└── 继承自 TaskInfo (task_info.h)
    └── REGISTER_TASK_INFO(MODEL_TASK_HCCL, HcclTaskInfo) 注册到工厂
```

基类 `TaskInfo` 提供虚接口：`Distribute()` / `Release()` / `UpdateHostArgs()` / `GetTaskArgsRefreshInfos()` / `ParseTaskRunParam()` / `PostProcess()` / `GetTaskIowPaRemapInfos()` 等。通过 `REGISTER_TASK_INFO` 宏将 `HcclTaskInfo` 注册到 TaskInfo 工厂，由 `task_info_factory.h` 根据 `ModelTaskType` 创建实例。

### 1.4 OpsKernelInfoStore — 组合（核心依赖）

```
HcclTaskInfo
└── 组合 OpsKernelInfoStore (ops_kernel_info_store.h)
    ├── PrepareTaskAsync()  在 Init() L160 中调用
    ├── LoadTask()          在 Distribute() L351 中调用
    └── UnloadTask()        在 Release() L758 中调用
```

HCCL 算子 kernel store 抽象，贯穿整个 task 生命周期：
- `Init()` → `PrepareTaskAsync(ge_task)` — 预编译 task
- `Distribute()` → `LoadTask(ge_task)` — 下发执行
- `Release()` → `UnloadTask(ge_task)` — 卸载回收

#### 获取路径 (`GetPrivateDefByTaskDef` L666-683)

```
GetPrivateDefByTaskDef(op_desc, task_def)
│
├─ 路径1 (优先): op_desc->TryGetExtAttr<OpsKernelExecutor*>("OpsKernelInfoStorePtr", nullptr)
│   └─ 直接从 op_desc 的扩展属性中读取已注册的 executor 指针
│
└─ 路径2 (备选): OpsKernelExecutorManager::GetInstance().GetExecutor(
                   op_desc->GetOpKernelLibName(), ops_kernel_store_)
    └─ 通过 kernel lib name 从全局单例 Manager 中查找
```

### 1.5 OpDesc — 组合（核心数据载体）

```
HcclTaskInfo
└── 组合 OpDesc (graph/op_desc.h) — 成员 hccl_op_desc_
    来源: davinci_model_->GetOpByIndex(op_index) → Init L70
    流向: 几乎所有方法都读取, 作为参数传递给 HcomOmeUtil/ModelUtils/SetAddrs/SetWorkspace 等
    │
    ├── 元信息 (4):
    │   ├── GetName() → 日志/错误信息 全文件大量使用
    │   ├── GetNamePtr() → Distribute L365, AssembleAttachedRtStream L868
    │   ├── GetType() → IsHCOMOp/IsHorovodOp 类型判断, 日志 全文件大量使用
    │   └── GetTypePtr() → Distribute L366
    │
    ├── IO 规格 (8):
    │   ├── GetInputsSize() → ParseTaskRunParam L463, InsertDumpOp L313,
    │   │       CreateKernelHcclInfo L699, SetAddrs L620, SetWorkspace L722
    │   │       SetZeroCopyAddrs L806, UpdateHostArgs L541, UpdateDumpInfos L563
    │   ├── GetOutputsSize() → ParseTaskRunParam L464, InsertDumpOp L316,
    │   │       SetWorkspace L722, SetZeroCopyAddrs L807, PostProcess L389
    │   │       UpdateDumpInfos L563
    │   ├── GetInputDescPtr(0U) → PostProcess L409
    │   │       获取第 0 个输入 TensorDesc, 用于取 data_type
    │   ├── GetOutputDescPtr() → (间接) ModelUtils::GetOutputAddrs 内部
    │   ├── GetAllInputsDescPtr() → (间接) ModelUtils::GetInputAddrs 内部 L467
    │   │       遍历所有输入 TensorDesc, 计算 size/offset/mem_type
    │   ├── GetAllOutputsDescPtr() → (间接) ModelUtils::GetOutputAddrs 内部 L737
    │   ├── GetInputOffset() → (间接) ModelUtils::GetInputDataAddrs 内部 L571
    │   └── GetOutputOffset() → (间接) ModelUtils::GetOutputDataAddrs 内部 L796
    │
    ├── 内存/Workspace (3):
    │   ├── GetWorkspaceBytes() → SetWorkspace L715
    │   │       获取 workspace 字节数, 写入 kernel_hccl_infos[i].workSpaceMemSize
    │   ├── GetWorkspace() → (间接) ModelUtils::GetWorkspaceDataAddrs 内部 L1007
    │   └── GetIsInputConst() → (间接) ModelUtils::GetInputDataAddrs 内部 L572
    │
    ├── Stream (2):
    │   ├── GetStreamId() → SetFollowStream L215
    │   │       获取算子声明的主 stream id, 用于查找/创建 follow stream
    │   └── GetAttachedStreamIds() → AssembleAttachedRtStream L862
    │          获取附加 stream id 列表, 组装到 ge_task.rt_attached_streams
    │
    ├── Kernel (2):
    │   ├── GetOpKernelLibName() → GetPrivateDefByTaskDef L671
    │   │       kernel lib 名, 作为 OpsKernelExecutorManager fallback 查找的 key
    │   └── TryGetExtAttr<OpsKernelExecutor*>("OpsKernelInfoStorePtr", nullptr)
    │          → GetPrivateDefByTaskDef L669
    │          从扩展属性中读取已注册的 executor 指针 ← OpsKernelInfoStore 主获取路径
    │
    └── 动态构造 (2):
        ├── AddInputDesc(input_desc) → PostProcess L428
        │       为 sdma dump 构造临时 OpDesc, 添加 FORMAT_ND 输入 TensorDesc
        └── AddOutputDesc(output_desc) → PostProcess L432
                为 sdma dump 构造临时 OpDesc, 添加 FORMAT_ND 输出 TensorDesc
```

### 1.6 DavinciModel — 组合（30+ 接口）

```
HcclTaskInfo
└── 组合 DavinciModel (davinci_model.h) — 成员 davinci_model_, 共 30+ 个接口被调用
    │
    ├── Stream 管理 (9):
    │   ├── GetStreamList() → Init L57, AssembleAttachedRtStream L861
    │   │       获取模型所有 stream, 用于 SetStream 绑定基类 stream_ 及 attached stream 查表
    │   ├── SetHcclTaskStream(stream_) → Init L59
    │   │       将 HCCL task 的 stream 写入 model (供后续查询)
    │   ├── GetStreamFlagById(logic_stream_id_) → Init L60
    │   │       获取 stream flag (RT_STREAM_FORCE_COPY 等), 写入 stream_flag_
    │   ├── GetHcclFolowStream() → SetFollowStream L216
    │   │       获取 main→follow stream 映射表, 决定复用已有 follow stream 还是新建
    │   ├── GetReusableStreamAllocator() → CreateStream L257
    │   │       获取可复用 stream 分配器 (避免频繁创建/销毁 stream)
    │   ├── GetTaskNumOfStream(logic_stream_id_) → CreateStream L259
    │   │       获取主 stream 上的 task 数量, follow stream 不能超过此值
    │   ├── PushHcclStream(stream) → CreateStream L269
    │   │       将新创建的 HCCL stream 注册到 model 的 stream 列表
    │   ├── SaveHcclFollowStream(main_stream_id, stream) → CreateStream L275
    │   │       保存 main→follow 映射, 供后续其他 HCCL task 复用
    │   └── GetRtModelHandle() → CreateStream L272
    │           获取 runtime model handle, 传给 aclmdlRIBindStream 绑定 slave stream
    │
    ├── OpDesc 入口 (1): GetOpByIndex → Init L70, ParseTaskRunParam L459, PostProcess L403
    │
    ├── 模型属性 (5): GetModelId, GetRuntimeModelId, Priority, IsStaticAddrFixed,
    │       IsFeatureBaseRefreshable (决定地址获取走 args 间接寻址还是成员变量)
    │
    ├── 内存/地址 (5): GetRuntimeParam, IsArgsUpdateByDeviceAicpu,
    │       GetLogicalMemAllocation, DisableZeroCopy, SetZeroCopyAddr
    │
    ├── Dump (13): OpNeedDump, GetDumpProperties, IsKnownNode, GetGlobalStep,
    │       GetLoopPerIter, GetLoopCond, GetDumpModelName, GetOmName,
    │       GetDumpModelId, GetRootGraphName, GetOpDugReg,
    │       OpNeedDumpOnWatcherModel, OpNoNeedDumpOnWatcherModel, SaveDumpTask
    │
    ├── Overflow (1): GetOverflowAddr → SetOverflowAddrs L740
    │
    └── Profiling (1): SaveProfilingTaskDescInfo → PostProcess L449
```

### 1.7 ArgsIoAddrsUpdater — 组合

```
HcclTaskInfo
└── 组合 ArgsIoAddrsUpdater (args_io_addrs_updater.h) — 成员 args_io_addrs_updater_
    ├── Init()          在 Init() L154-156 调用
    ├── SetArgIoAddrs() 在 UpdateHostArgs() L536 调用
    └── GenArgsRefreshInfos() 在 GetTaskArgsRefreshInfos() L583 调用
```

管理 args 中 IO 地址的动态刷新和重映射。`Init` 时注入逻辑内存分配和 IO 地址，运行时通过 `SetArgIoAddrs` 按新的物理基址刷新 args 内容，`GenArgsRefreshInfos` 生成地址刷新描述供上层使用。

### 1.8 DumpOp — 组合（值成员 ×2）

```
HcclTaskInfo
└── 组合 DumpOp × 2 (dump_op.h) — 值成员, 非指针, 自动析构
    │
    ├── 成员: input_hccl_dump_ (L91)  /  output_hccl_dump_ (L92)
    │       类型为 DumpOp 值对象, 生命周期与 HcclTaskInfo 绑定
    │       ~DumpOp() 在 ~HcclTaskInfo 后自动调用 (释放 proto_dev_mem_ 等 device 资源)
    │
    ├── SetDumpInfo(dump_properties, op_desc, input_addrs, output_addrs, stream)
    │       写入: dump_properties_, op_desc_, input_addrs_, output_addrs_, stream_
    │       InsertDumpOp L320
    │
    ├── SetLoopAddr(global_step, loop_per_iter, loop_cond)
    │       写入: global_step_, loop_per_iter_, loop_cond_
    │       InsertDumpOp L322 (known node, loop_per_iter/cond 传 0)
    │       InsertDumpOp L324-325 (非 known node, 传真实值)
    │
    ├── SetDynamicModelInfo(dynamic_model_name, dynamic_om_name, dynamic_model_id)
    │       写入: dynamic_model_name_, dynamic_om_name_, dynamic_model_id_
    │       InsertDumpOp L327-328
    │
    ├── SetRootGraphName(name)
    │       写入: root_graph_name_
    │       InsertDumpOp L329
    │
    ├── LaunchDumpOp(is_single_op_dump, need_device_args)
    │       读取: 上述 setter 写入的全部成员, 构造 aicpu dump Task 并下发执行
    │       InsertDumpOp L330 (is_single_op_dump 始终传 false)
    │       need_device_args = (stream_flag_ & RT_STREAM_FORCE_COPY) == 0U
    │
    └── UpdateAddrs(input_addrs, output_addrs)
          读取+写入: input_addrs_, output_addrs_ (刷新为新一轮地址)
          UpdateHostArgs L548 (input_hccl_dump_), L550 (output_hccl_dump_)
          UpdateDumpInfos L572 (input_hccl_dump_), L574 (output_hccl_dump_)
          > 注意: UpdateAddrs 的 input_addrs/output_addrs 参数允许为 empty, 表示跳过该侧更新
```

### 1.9 domi::TaskDef — 入参（protobuf）

```
HcclTaskInfo
└── 入参 domi::TaskDef (protobuf) — Init/ParseTaskRunParam/PostProcess 的入口参数
    非成员变量, 通过方法参数传入, 是 hccl_op_desc_ 和 ops_kernel_store_ 的最终数据源
    │
    ├── stream_id() → Init L56 → logic_stream_id_
    │       决定 HCCL task 绑定的逻辑 stream
    │
    ├── kernel_hccl() → 返回 KernelHcclDef 子消息
    │   ├── op_index() → Init L67, ParseTaskRunParam L456, PostProcess L400, ParseOpIndex L851
    │   │       → davinci_model_->GetOpByIndex() → hccl_op_desc_ (整个 OpDesc 的入口)
    │   ├── input_zero_copy_flag_size() → InitZeroCopyInfos L770
    │   ├── input_zero_copy_flag(idx)   → InitZeroCopyInfos L774 → input_zero_copy_flag_
    │   ├── output_zero_copy_flag_size() → InitZeroCopyInfos L784
    │   └── output_zero_copy_flag(idx)   → InitZeroCopyInfos L788 → output_zero_copy_flag_
    │
    ├── private_def() → GetPrivateDefByTaskDef L674/679
    │       → private_def_len_ (L676) + private_def_ (AclrtMallocHost + aclrtMemcpy, L677-680)
    │       二进制 blob, 传递给 GETaskInfo.privateDef → ops_kernel_store_->PrepareTaskAsync/LoadTask
    │
    └── type() → PostProcess L417 → static_cast<ModelTaskType>
          决定 PostProcess 中 SaveDumpTask/SaveProfilingTaskDescInfo 的 task_type 参数
```

### 1.10 HcomOmeUtil — 工具类

```
HcclTaskInfo
└── 使用 HcomOmeUtil (静态方法类, hcom_ome_util.h)
    ├── GetHcclType()          Init L81
    ├── GetHorovodInputs()     Init L84
    ├── GetHcclDataType()      Init L90
    ├── GetHcclCount()         Init L96
    ├── GetAllRootId()         Init L105
    ├── CheckKernelHcclInfo()  SetAddrs L601
    ├── GetHcclOperationType() SetAddrs L630
    ├── IsHCOMOp()             SetFollowStream L204, CreateKernelHcclInfo L688
    └── IsHorovodOp()          CreateKernelHcclInfo L691
```

HCCL 工具类，负责解析 HCCL 算子的各种属性：hccl_type、data_type、count、root_id、operation_type，以及算子类型判断。

### 1.11 ModelUtils — 工具类

```
HcclTaskInfo
└── 使用 ModelUtils (静态方法类, model_utils.h)
    ├── GetInputAddrs()              ParseTaskRunParam L473
    ├── GetOutputAddrs()             ParseTaskRunParam L474
    ├── GetWorkspaceDataAddrs()      ParseTaskRunParam L475
    ├── GetInputSize()               GetTaskIowPaRemapInfos L169
    ├── GetOutputSize()              GetTaskIowPaRemapInfos L170
    ├── GetWorkspaceSize()           GetTaskIowPaRemapInfos L171
    └── IsSuppoprtAddrRefreshable()  UpdateIoAndWorkspaceAddrs L498/507/517
```

### 1.12 OpsKernelExecutorManager — 单例

```
HcclTaskInfo
└── 使用 OpsKernelExecutorManager (单例, ops_kernel_executor_manager.h)
    └── GetInstance().GetExecutor(op_desc->GetOpKernelLibName(), ops_kernel_store_)
        → GetPrivateDefByTaskDef L670-672
        当 op_desc 上没有 OpsKernelInfoStorePtr 时的 fallback 查找
```

### 1.13 ACL Runtime API

```
HcclTaskInfo
└── 使用 ACL Runtime API (acl_rt.h / acl_mdl.h)
    ├── aclrtMallocHost / aclrtFreeHost / aclrtMemcpy
    │       → GetPrivateDefByTaskDef L677-680 (private_def 分配与拷贝)
    │       → ~HcclTaskInfo L37 (private_def 释放)
    └── aclmdlRIBindStream
            → CreateStream L272 (slave stream 绑定到 runtime model)
```

### 1.14 Device API

```
HcclTaskInfo
└── 使用 Device API (runtime/dev.h)
    └── rtGetTsMemType / RT_MEMORY_TS / RT_MEMORY_HBM
        → ParseTaskRunParam L468
        决定 args 内存类型 (TS 还是 HBM), 进而影响 pls_ 和 args_placement

---

## 二、三个接口逐行依赖分析

> 标注: **R**=读, **W**=写, **R+W**=读写, `← xxx L行 产出`=跨函数依赖来源

---

## 1. ParseTaskRunParam

```
ParseTaskRunParam (L452-488)
│  入参: task_def[in], davinci_model[in], task_run_param[out]
│
├─ L454  GE_CHECK_NOTNULL(davinci_model)                         R: davinci_model
│
├─ L455  const auto &hccl_def = task_def.kernel_hccl()           R: task_def
│
├─ L456  const uint32_t op_index = hccl_def.op_index()
│        R: hccl_def ← task_def.kernel_hccl()(L455)
│
├─ L459  const auto op_desc = davinci_model->GetOpByIndex(op_index)
│        R: davinci_model, op_index(L456) ← task_def.kernel_hccl().op_index()
│        > op_desc 溯源: task_def → op_index → davinci_model->GetOpByIndex()
│
├─ L460  GE_CHECK_NOTNULL(op_desc)                               R: op_desc ← L459
│
├─ L461  GELOGI(..., op_desc->GetType(), op_desc->GetName())     R: op_desc ← L459
│
├─ L463  const auto input_size = op_desc->GetInputsSize()        R: op_desc ← L459
│
├─ L464  const auto output_size = op_desc->GetOutputsSize()      R: op_desc ← L459
│
├─ L465  const auto workspace_size = op_desc->GetWorkspaceBytes().size()
│        R: op_desc ← L459
│
├─ L466  const uint32_t args_size = sizeof(void*) * (input_size + output_size + workspace_size)
│        R: input_size(L463), output_size(L464), workspace_size(L465)
│
├─ L467  args_mem_type_ = davinci_model->IsArgsUpdateByDeviceAicpu()
│        W: args_mem_type_  ← Init L122-123 读取, 决定 args_placement
│        R: davinci_model
│        R: args_size(L466) → rtGetTsMemType 参数
│
├─ L470  pls_ = ((args_mem_type_ & RT_MEMORY_TS) == 0U)? kArgsPlacementHbm : kArgsPlacementTs
│        W: pls_  ← Init L124 通过 args_placement 间接使用
│        R: args_mem_type_(L467)
│
├─ L471  task_run_param.args_descs.push_back({args_size, pls_})
│        W: task_run_param.args_descs  ← 外层 DavinciModel 据此分配 args 内存池
│        R: args_size(L466), pls_(L470)
│
├─ L472  const RuntimeParam &rts_param = davinci_model->GetRuntimeParam()
│        R: davinci_model
│
├─ L473  input_data_addrs_ = ModelUtils::GetInputAddrs(rts_param, op_desc, input_mem_types_)
│        W: input_data_addrs_  ← Init L492/L623 读取
│        W: input_mem_types_   ← Init L496/L498 读取
│        │
│        └─ ModelUtils::GetInputAddrs (model_utils.cc L463-474)
│           │
│           ├─ L466  GetInputDataAddrs(model_param, op_desc, mem_type)  [调用]
│           │  │
│           │  ├─ L570  inputs_size = op_desc->GetInputsSize()          R: op_desc
│           │  ├─ L571  v_input_offset = op_desc->GetInputOffset()      R: op_desc
│           │  ├─ L572  v_is_input_const = op_desc->GetIsInputConst()   R: op_desc
│           │  ├─ L577  AttrUtils::GetListInt(op_desc, ATTR_NAME_INPUT_MEM_TYPE_LIST, ...)
│           │  │        R: op_desc
│           │  ├─ L590  for i < op_desc->GetAllInputsSize()             R: op_desc
│           │  ├─ L591  tensor_desc = op_desc->MutableInputDesc(i)      R: op_desc
│           │  │   ├─ L604  TensorUtils::GetSize(*tensor_desc, ...)     R: tensor_desc
│           │  │   ├─ L608  TensorUtils::GetDataOffset(*tensor_desc, ...) R: tensor_desc
│           │  │   ├─ L612  TensorUtils::GetTensorSizeInBytes(...)      R: tensor_desc
│           │  │   ├─ L636  AttrUtils::GetInt(ATTR_NAME_INNER_OFFSET)   R: tensor_desc
│           │  │   └─ L655  AttrUtils::GetInt(ATTR_NAME_TENSOR_MEM_TYPE) R: tensor_desc
│           │  └─ L663  RefreshAddressByMemType(model_param, node_mem_info, mem_addr)
│           │           R: model_param (内包含 memory_infos, ts_mem_mall, mem_size 等)
│           │
│           └─ L467  GetInputOutputDescAddrs(model_param, op_desc,
│                       op_desc->GetAllInputsDescPtr(), mem_type, v_input_addr)  [调用]
│              │
│              ├─ L919  AttrUtils::GetListInt(op_desc, ATTR_NAME_OUTPUT_MEM_TYPE_LIST, ...)
│              │        R: op_desc
│              ├─ L922  for tensor_desc : tensor_desc_visitor          R: GetAllInputsDescPtr()
│              │   ├─ L935  TensorUtils::IsMemorySizeCalcTypeAlwaysEmpty R: tensor_desc
│              │   └─ L940  AttrUtils::GetInt(ATTR_NAME_TENSOR_DESC_MEM_OFFSET) R: tensor_desc
│              └─ L962  FillSinkTensorDesc(sink_tensor_desc, tensor_desc, ...) R: tensor_desc
│
├─ L474  output_data_addrs_ = ModelUtils::GetOutputAddrs(rts_param, op_desc, output_mem_types_)
│        W: output_data_addrs_  ← Init L501/L624 读取
│        W: output_mem_types_   ← Init L505/L507 读取
│        │
│        └─ ModelUtils::GetOutputAddrs (model_utils.cc L733-743)
│           │
│           ├─ L736  GetOutputDataAddrs(model_param, op_desc, mem_type)  [调用]
│           │  │
│           │  ├─ L795  outputs_size = op_desc->GetOutputsSize()          R: op_desc
│           │  ├─ L796  v_output_offset = op_desc->GetOutputOffset()      R: op_desc
│           │  ├─ L801  AttrUtils::GetListInt(op_desc, ATTR_NAME_OUTPUT_MEM_TYPE_LIST, ...)
│           │  │        R: op_desc
│           │  ├─ L823  tensor_desc = op_desc->MutableOutputDesc(i)       R: op_desc
│           │  │   ├─ L829  TensorUtils::IsMemorySizeCalcTypeAlwaysEmpty  R: tensor_desc
│           │  │   ├─ L840  AttrUtils::GetInt(ATTR_NAME_INNER_OFFSET)     R: tensor_desc
│           │  │   └─ L842  TensorUtils::GetSize(*tensor_desc, ...)       R: tensor_desc
│           │  └─ (同 RefreshAddressByMemType 逻辑)
│           │
│           └─ L737  GetInputOutputDescAddrs(model_param, op_desc,
│                       op_desc->GetAllOutputsDescPtr(), mem_type, v_output_addr)  [调用]
│              │   (同 L473 中的 GetInputOutputDescAddrs 展开)
│
├─ L475  workspace_addrs_ = ModelUtils::GetWorkspaceDataAddrs(rts_param, op_desc, workspace_mem_types_)
│        W: workspace_addrs_  ← Init L510/L725 读取
│        W: workspace_mem_types_ ← Init L514/L517 读取
│        │
│        └─ ModelUtils::GetWorkspaceDataAddrs (model_utils.cc L1002-1041)
│           │
│           ├─ L1007  v_workspace_offset = op_desc->GetWorkspace()         R: op_desc
│           ├─ L1008  v_workspace_bytes = op_desc->GetWorkspaceBytes()     R: op_desc
│           ├─ L1016  AttrUtils::GetListBool(op_desc, "workspace_reuse_flag", ...)
│           │         R: op_desc
│           ├─ L1019  AttrUtils::GetListInt(op_desc, TVM_ATTR_NAME_WORKSPACE_TYPE, ...)
│           │         R: op_desc
│           ├─ L1021  AttrUtils::GetListInt(op_desc, ATTR_NAME_WORKSPACE_TYPE_LIST, ...)
│           │         R: op_desc
│           └─ L1040  AttrUtils::GetListInt(op_desc, ATTR_NAME_WORKSPACE_MEMORY_NO_REUSE_SCOPE, ...)
│                     R: op_desc
│
├─ L476  for i < input_data_addrs_.size()                             R: input_data_addrs_(L473)
├─ L477    task_run_param.parsed_input_addrs.push_back(
│            {PtrToValue(input_data_addrs_[i]), input_mem_types_[i], true, {0}})
│          W: task_run_param.parsed_input_addrs
│          R: input_data_addrs_(L473), input_mem_types_(L473)
│
├─ L479  for i < output_data_addrs_.size()                            R: output_data_addrs_(L474)
├─ L480    task_run_param.parsed_output_addrs.push_back(
│            {PtrToValue(output_data_addrs_[i]), output_mem_types_[i], true, {0}})
│          W: task_run_param.parsed_output_addrs
│          R: output_data_addrs_(L474), output_mem_types_(L474)
│
├─ L482  for i < workspace_addrs_.size()                              R: workspace_addrs_(L475)
├─ L483-4  task_run_param.parsed_workspace_addrs.push_back(
│            {PtrToValue(workspace_addrs_[i]), workspace_mem_types_[i], true, {0}})
│          W: task_run_param.parsed_workspace_addrs
│          R: workspace_addrs_(L475), workspace_mem_types_(L475)
│
└─ L487  return SUCCESS
```

**ParseTaskRunParam 写入成员变量汇总 (跨接口桥梁):**

| 成员变量 | 写入行 | 被依赖方 |
|---|---|---|
| `args_mem_type_` | L467 | Init L122-123 |
| `pls_` | L470 | Init L124 |
| `input_data_addrs_` | L473 | Init L492-498(UpdateIoAndWorkspaceAddrs), L623(SetAddrs) |
| `input_mem_types_` | L473 | Init L496-498(UpdateIoAndWorkspaceAddrs) |
| `output_data_addrs_` | L474 | Init L501-507(UpdateIoAndWorkspaceAddrs), L624(SetAddrs) |
| `output_mem_types_` | L474 | Init L505-507(UpdateIoAndWorkspaceAddrs) |
| `workspace_addrs_` | L475 | Init L510-516(UpdateIoAndWorkspaceAddrs), L725(SetWorkspace) |
| `workspace_mem_types_` | L475 | Init L514-516(UpdateIoAndWorkspaceAddrs) |

---

## 2. Init

```
Init (L49-166)
│  入参: task_def[in], davinci_model[in], args[in], persistent_workspace[in/未使用], iow_addrs[in]
│
├─ L52   (void)persistent_workspace                                  忽略
│
├─ L53   GE_CHECK_NOTNULL(davinci_model)                             R: davinci_model
├─ L54   davinci_model_ = davinci_model                              W: davinci_model_
│        ← Distribute L282-330(InsertDumpOp 多处), L345(AssembleAttachedRtStream),
│          L659(IsFeatureBaseRefreshable), PostProcess 读取
│
├─ L56   logic_stream_id_ = task_def.stream_id()                     W: logic_stream_id_
│        └─ R: task_def.stream_id()  ← 入参 task_def
│
├─ L57   GE_CHK_STATUS_RET_NOLOG(SetStream(logic_stream_id_, davinci_model_->GetStreamList()))
│        R: logic_stream_id_(L56), davinci_model_->GetStreamList()
│        W: stream_ (基类成员)
│        ← Distribute L342(TaskProfGuarder→GetTaskStream), L366(日志),
│          SetHcclTaskStream(L59), TransToGETaskInfo(L654) 读取
│
├─ L59   davinci_model_->SetHcclTaskStream(stream_)                  W: davinci_model_ 内部
│        └─ R: stream_(L57)
│
├─ L60   stream_flag_ = davinci_model_->GetStreamFlagById(logic_stream_id_)
│        W: stream_flag_
│        ← Distribute L330(InsertDumpOp→LaunchDumpOp 参数) 读取
│        └─ R: davinci_model_, logic_stream_id_(L56)
│
├─ L64   id_ = hccl_task_id.fetch_add(1U)                            W: id_
│        ← Distribute→TransToGETaskInfo(L652) 读取
│        └─ R: static atomic 全局递增
│
├─ L66   const auto &hccl_def = task_def.kernel_hccl()
│        R: task_def.kernel_hccl()  ← 入参 task_def
│        > Init 独立从 task_def 重新获取 hccl_def, 不依赖 ParseTaskRunParam 的 hccl_def
│
├─ L67   const uint32_t op_index = hccl_def.op_index()
│        R: hccl_def.op_index() ← task_def.kernel_hccl()(L66)
│
├─ L70   hccl_op_desc_ = davinci_model_->GetOpByIndex(op_index)      W: hccl_op_desc_
│        ← Distribute L334(断言), L282-320(InsertDumpOp), L351-354,
│          PostProcess, UpdateHostArgs 等大量读取
│        └─ R: davinci_model_(L54), op_index(L67) ← task_def.kernel_hccl().op_index()
│
├─ L71   GE_CHECK_NOTNULL(hccl_op_desc_)                             R: hccl_op_desc_(L70)
│
├─ L72-74 GELOGI(..., davinci_model_->GetModelId(), hccl_op_desc_->GetName/Type)
│        └─ R: davinci_model_(L54), hccl_op_desc_(L70)
│
├─ L75   GetPrivateDefByTaskDef(hccl_op_desc_, task_def)              [调用]
│        │  入参: hccl_op_desc_ ← L70 ← davinci_model_->GetOpByIndex(op_index)
│        │        task_def ← 入参 task_def
│        │
│        ├─ L669  ops_kernel_store_ = op_desc->TryGetExtAttr<OpsKernelExecutor*>(
│        │           "OpsKernelInfoStorePtr", nullptr)                 W: ops_kernel_store_
│        │         ← Distribute L337(空指针检查), L351(LoadTask),
│        │           TransToGETaskInfo(L658), Release 读取
│        │         └─ R: op_desc ← hccl_op_desc_(L70)
│        │
│        ├─ L670-2 if (ops_kernel_store_ == nullptr)
│        │           OpsKernelExecutorManager::GetInstance().GetExecutor(
│        │             op_desc->GetOpKernelLibName(), ops_kernel_store_)
│        │         W: ops_kernel_store_ (备选路径)
│        │         └─ R: op_desc->GetOpKernelLibName() ← hccl_op_desc_(L70)
│        │
│        ├─ L674  const std::string &private_def_temp = task.private_def()
│        │         R: task.private_def() ← 入参 task_def
│        │
│        ├─ L676  private_def_len_ = static_cast<uint32_t>(private_def_temp.size())
│        │         W: private_def_len_
│        │         ← Distribute→TransToGETaskInfo(L657) 读取
│        │         └─ R: private_def_temp(L674) ← task_def.private_def()
│        │
│        ├─ L677-8 AclrtMallocHost(&private_def_, private_def_len_)   W: private_def_
│        │         ← Distribute→TransToGETaskInfo(L656) 读取,
│        │           析构函数 ~HcclTaskInfo L37 aclrtFreeHost 释放
│        │         └─ R: private_def_len_(L676) ← task_def.private_def().size()
│        │
│        └─ L679-80 aclrtMemcpy(private_def_, ..., task.private_def().c_str(), ...)
│                   W: private_def_ (内容)
│                   └─ R: task.private_def().c_str() ← 入参 task_def
│
├─ L78   CreateKernelHcclInfo(hccl_op_desc_)                           [调用]
│        │  入参: hccl_op_desc_ ← L70 ← davinci_model_->GetOpByIndex(op_index)
│        │                                         ← task_def.kernel_hccl().op_index()
│        │
│        ├─ L688  if HcomOmeUtil::IsHCOMOp(op_desc->GetType())        R: op_desc ← hccl_op_desc_(L70)
│        │           kernel_hccl_infos_.emplace_back(空 info)          W: kernel_hccl_infos_ (1 个元素)
│        │
│        ├─ L691  else if HcomOmeUtil::IsHorovodOp(op_desc->GetType()) R: op_desc ← hccl_op_desc_(L70)
│        │   ├─ L694  if op_desc->GetType() == HVDWAIT                R: op_desc
│        │   │           kernel_hccl_infos_.emplace_back(1 个)         W: kernel_hccl_infos_
│        │   └─ L699  else for i < op_desc->GetInputsSize()           R: op_desc
│        │               kernel_hccl_infos_.emplace_back               W: kernel_hccl_infos_
│        └─ (非 HCOM 非 Horovod: 不作任何事, kernel_hccl_infos_ 保持空)
│
├─ L81   HcomOmeUtil::GetHcclType(task_def, kernel_hccl_infos_)       [调用]
│        R: task_def ← 入参 task_def
│        R+W: kernel_hccl_infos_ ← CreateKernelHcclInfo(L78) (填充 hccl_type 字段)
│
├─ L84   ret = HcomOmeUtil::GetHorovodInputs(hccl_op_desc_, kernel_hccl_infos_)  [调用]
│        R: hccl_op_desc_ ← L70 ← davinci_model_->GetOpByIndex(op_index)
│                              ← task_def.kernel_hccl().op_index()
│        R+W: kernel_hccl_infos_ (填充 Horovod 输入名/Shape)
│        L85-88  if (ret != SUCCESS) return ret
│
├─ L90   dmrt = HcomOmeUtil::GetHcclDataType(hccl_op_desc_, kernel_hccl_infos_) [调用]
│        R: hccl_op_desc_ ← L70  R+W: kernel_hccl_infos_ (填充 data_type)
│        L91-94  if (dmrt != SUCCESS) return dmrt
│
├─ L96   dmrt = HcomOmeUtil::GetHcclCount(hccl_op_desc_, kernel_hccl_infos_) [调用]
│        R: hccl_op_desc_ ← L70  R+W: kernel_hccl_infos_ (填充 count)
│        L97-102  if (dmrt != SUCCESS) return dmrt
│
├─ L105  dmrt = HcomOmeUtil::GetAllRootId(hccl_op_desc_, kernel_hccl_infos_) [调用]
│        R: hccl_op_desc_ ← L70  R+W: kernel_hccl_infos_ (填充 root_id, 仅 Broadcast/Gather 类)
│        L106-111  if (dmrt != SUCCESS) return dmrt
│
├─ L115  ret = SetFollowStream(hccl_op_desc_)                         [调用]
│        │  入参: hccl_op_desc_ ← L70 ← davinci_model_->GetOpByIndex(op_index)
│        │                                   ← task_def.kernel_hccl().op_index()
│        │
│        ├─ L204  if !HcomOmeUtil::IsHCOMOp(op_desc->GetType())      R: op_desc ← hccl_op_desc_(L70)
│        │            return SUCCESS  (非 HCOM 无需从流)
│        │
│        ├─ L209-11 AttrUtils::GetInt(op_desc, "used_stream_num", hccl_stream_num)
│        │           R: op_desc ← hccl_op_desc_(L70)
│        │
│        ├─ L215  main_stream_id = op_desc->GetStreamId()             R: op_desc ← hccl_op_desc_(L70)
│        │
│        ├─ L216  main_follow_stream_mapping = davinci_model_->GetHcclFolowStream()
│        │           R: davinci_model_(L54)
│        │
│        ├─ L218-50 根据 main_stream_id 是否已存在从流映射:
│        │   ├─ L223-4  若已存在且容量够: 复用已有 stream
│        │   │             R: main_follow_stream_mapping  W: hccl_stream_list_
│        │   ├─ L227-37 若已存在但容量不够: 复用已有 + CreateStream(差额)
│        │   │             R: main_follow_stream_mapping  W: hccl_stream_list_
│        │   │             └─ CreateStream (L254-279)     [调用]
│        │   │                ├─ L256  davinci_model_->GetReusableStreamAllocator()
│        │   │                │        R: davinci_model_
│        │   │                ├─ L259  task_num = davinci_model_->GetTaskNumOfStream(logic_stream_id_)
│        │   │                │        R: davinci_model_, logic_stream_id_(L56)
│        │   │                ├─ L260-7 for i < stream_num:
│        │   │                │         allocator->GetOrCreateRtStream(stream, ...)
│        │   │                │         hccl_stream_list_.emplace_back(stream)      W: hccl_stream_list_
│        │   │                │         davinci_model_->PushHcclStream(stream)       W: davinci_model_ 内部
│        │   │                │         aclmdlRIBindStream(...)                      W: davinci_model_ 内部
│        │   │                │         davinci_model_->SaveHcclFollowStream(...)    W: davinci_model_ 内部
│        │   │                │         └─ R: davinci_model_
│        │   └─ L242-9  若不存在: CreateStream(全部)
│        │                 └─ (同上 CreateStream)
│        │
│        └─ L251  return SUCCESS
│        W: hccl_stream_list_  ← Distribute→TransToGETaskInfo(L662) 读取
│
├─ L120  UpdateIoAndWorkspaceAddrs(iow_addrs)                         [调用]
│        │
│        ├─ L492  for i < input_data_addrs_.size()
│        │         R: input_data_addrs_  ← ParseTaskRunParam L473 产出
│        │
│        ├─ L493-5  if iow_addrs.input_logic_addrs.empty():
│        │              input_data_addrs_[i] = input_data_addrs_[i] (保持原值)
│        │          else:
│        │              input_data_addrs_[i] = ValueToPtr(iow_addrs.input_logic_addrs[i].logic_addr)
│        │         R+W: input_data_addrs_
│        │         R: iow_addrs (入参)
│        │
│        ├─ L496-7  input_mem_types_[i] = iow_addrs empty? 原值 : iow_addrs 新值
│        │         R+W: input_mem_types_  ← ParseTaskRunParam L473 产出
│        │         R: iow_addrs
│        │
│        ├─ L498  is_refresh_addr_op_ |= ModelUtils::IsSuppoprtAddrRefreshable(input_mem_types_[i])
│        │         W: is_refresh_addr_op_
│        │         ← Distribute→IsFeatureBaseRefreshable(L854-855) 读取
│        │         R: input_mem_types_
│        │
│        ├─ L501-7  for output: 同 input 逻辑
│        │         R+W: output_data_addrs_  ← ParseTaskRunParam L474 产出
│        │         R+W: output_mem_types_   ← ParseTaskRunParam L474 产出
│        │         W: is_refresh_addr_op_ (累积)
│        │         R: iow_addrs
│        │
│        ├─ L510-7  for workspace: 同 input 逻辑
│        │         R+W: workspace_addrs_   ← ParseTaskRunParam L475 产出
│        │         R+W: workspace_mem_types_ ← ParseTaskRunParam L475 产出
│        │         W: is_refresh_addr_op_ (累积)
│        │         R: iow_addrs
│        │
│        ├─ L520-5  io_addrs_ = VPtrToValue(input_data_addrs_)
│        │                    + VPtrToValue(output_data_addrs_)
│        │                    + VPtrToValue(workspace_addrs_)
│        │         W: io_addrs_  ← Distribute L314/L318(InsertDumpOp) 读取
│        │         R: input_data_addrs_, output_data_addrs_, workspace_addrs_
│        │
│        └─ L526-9  io_addr_mem_types_ = input_mem_types_ + output_mem_types_
│                                       + workspace_mem_types_
│                   W: io_addr_mem_types_  ← L154 args_io_addrs_updater_.Init 读取
│                   R: input_mem_types_, output_mem_types_, workspace_mem_types_
│
├─ L122-3 const auto args_placement = ((args_mem_type_ & RT_MEMORY_TS) == 0U)
│                                      ? kArgsPlacementHbm : kArgsPlacementTs
│        R: args_mem_type_  ← ParseTaskRunParam L467 产出
│
├─ L124-6 GE_ASSERT_TRUE(args[args_placement].dev_addr != 0U, ...)
│        R: args (入参 PisToArgs), args_placement(L122-3)
│
├─ L127  args_ = ValueToPtr(args[args_placement].dev_addr)
│        W: args_  ← SetAddrs L619/L620, SetWorkspace L722-723, SetZeroCopyAddrs 读取
│        R: args (入参), args_placement(L122-3)
│
├─ L130  GE_CHK_STATUS_RET(InitZeroCopyInfos(hccl_op_desc_, hccl_def), ...)  [调用]
│        │
│        ├─ L769-80 if hccl_def.input_zero_copy_flag not empty:
│        │   ├─ L770  check flag_size == op_desc->GetInputsSize()       R: op_desc, hccl_def
│        │   ├─ L774  input_zero_copy_flag = hccl_def.input_zero_copy_flag(idx)
│        │   │         R: hccl_def
│        │   ├─ L775-6 if flag == kSupportZeroCopy: support_zero_copy_ = true
│        │   │         W: support_zero_copy_  ← SetAddrs L643, SetZeroCopyAddrs L801 读取
│        │   └─ L779  input_zero_copy_flag_.emplace_back(flag)          W: input_zero_copy_flag_
│        │             ← SetZeroCopyAddrs L814-827 读取
│        │
│        └─ L783-95 if hccl_def.output_zero_copy_flag not empty:
│            ├─ L784  check flag_size == op_desc->GetOutputsSize()      R: op_desc, hccl_def
│            ├─ L788  output_zero_copy_flag = hccl_def.output_zero_copy_flag(idx)
│            │         R: hccl_def
│            ├─ L789-90 if flag == kSupportZeroCopy: support_zero_copy_ = true
│            │         W: support_zero_copy_
│            └─ L793  output_zero_copy_flag_.emplace_back(flag)         W: output_zero_copy_flag_
│                      ← SetZeroCopyAddrs L830-844 读取
│        └─ R: hccl_op_desc_ ← L70  |  hccl_def ← task_def.kernel_hccl()(L66)
│
├─ L133  ret = SetAddrs(hccl_op_desc_, kernel_hccl_infos_)             [调用]
│        │  入参: hccl_op_desc_ ← L70  |  kernel_hccl_infos_ ← L78-112
│        │
│        ├─ L600  GE_CHECK_NOTNULL(op_desc)                            R: op_desc ← hccl_op_desc_(L70)
│        │
│        ├─ L601  HcomOmeUtil::CheckKernelHcclInfo(op_desc, kernel_hccl_infos) [调用]
│        │         R: op_desc ← hccl_op_desc_(L70), kernel_hccl_infos_
│        │
│        ├─ L606  if (op_desc->GetType() == HVDWAIT) return SUCCESS    R: op_desc ← hccl_op_desc_(L70)
│        │
│        ├─ L611  GE_CHECK_NOTNULL(davinci_model_)                     R: davinci_model_(L54)
│        │
│        ├─ L616  for i < kernel_hccl_infos.size()                     R: kernel_hccl_infos_
│        │   │
│        │   ├─ L618  if IsFeatureBaseRefreshable(davinci_model_)
│        │   │         R: davinci_model_, is_refresh_addr_op_(L120→L498/507/517)
│        │   │
│        │   ├─ L619  input_data_addr = ValueToPtr(
│        │   │           PtrToValue(args_) + (i * sizeof(uint64_t)))
│        │   │         R: args_ ← Init L127 ← args[args_placement].dev_addr ← 入参 args
│        │   │            (Refreshable 路径: 地址通过 args_ 间接获取, 非直接使用 input_data_addrs_)
│        │   │
│        │   ├─ L620  output_data_addr = ValueToPtr(
│        │   │           PtrToValue(args_) + ((op_desc->GetInputsSize()+i) * sizeof(uint64_t)))
│        │   │         R: args_ ← Init L127 ← args[args_placement].dev_addr
│        │   │            op_desc->GetInputsSize() ← hccl_op_desc_(L70) ← davinci_model_->GetOpByIndex
│        │   │            (Refreshable 路径)
│        │   │
│        │   ├─ L622-4 else (非 Refreshable):
│        │   │         input_data_addr  = input_data_addrs_.empty() ? nullptr : input_data_addrs_[i]
│        │   │         output_data_addr = output_data_addrs_.empty() ? nullptr : output_data_addrs_[i]
│        │   │         R: input_data_addrs_  ← ParseTaskRunParam L473 产出
│        │   │         R: output_data_addrs_ ← ParseTaskRunParam L474 产出
│        │   │
│        │   ├─ L626  kernel_hccl_infos[i].inputDataAddr = input_data_addr
│        │   │         W: kernel_hccl_infos_[i].inputDataAddr
│        │   │
│        │   ├─ L627-33 根据 hccl_type 设置 outputDataAddr:
│        │   │   ├─ UpdateOutputAddr(hccl_type) → outputDataAddr = output_data_addr
│        │   │   │         W: kernel_hccl_infos_[i].outputDataAddr
│        │   │   ├─ IsReduceOp(hccl_type) → GetHcclOperationType + outputDataAddr + opType
│        │   │   │         W: kernel_hccl_infos_[i].outputDataAddr, .opType
│        │   │   └─ else: do nothing
│        │   │
│        │   ├─ L638-40 if !IsFeatureBaseRefreshable:
│        │   │           kernel_hccl_infos[i].inputDataAddrs.assign(
│        │   │             input_data_addrs_.begin(), input_data_addrs_.end())
│        │   │           kernel_hccl_infos[i].outputDataAddrs.assign(
│        │   │             output_data_addrs_.begin(), output_data_addrs_.end())
│        │   │         W: kernel_hccl_infos_[i].inputDataAddrs, .outputDataAddrs
│        │   │         R: input_data_addrs_, output_data_addrs_  ← ParseTaskRunParam L473/474
│        │   │
│        │   └─ L643-6 if (!support_zero_copy_)                        R: support_zero_copy_(L130/InitZeroCopyInfos)
│        │             DisableZeroCopy(input_data_addr)                W: davinci_model_ 内部
│        │             DisableZeroCopy(output_data_addr)
│        │
│        └─ L648  return SetZeroCopyAddrs(op_desc, kernel_hccl_infos)  [调用]
│           │
│           ├─ L801  if (!support_zero_copy_) return SUCCESS           R: support_zero_copy_(L130)
│           │
│           ├─ L806-9 input_size/output_size/input/output_addrs_value   R: op_desc, input/output_data_addrs_
│           │
│           ├─ L810-3 if IsFeatureBaseRefreshable:
│           │           kernel_hccl_infos[0].inputDataAddrs.assign(...)
│           │           kernel_hccl_infos[0].outputDataAddrs.assign(...)
│           │         W: kernel_hccl_infos_[0]
│           │         R: input_data_addrs_, output_data_addrs_  ← ParseTaskRunParam
│           │
│           ├─ L814-27 if input_zero_copy_flag_ not empty:
│           │   ├─ L815  kernel_hccl_infos[0].inputZeroCopyFlags.assign(...)
│           │   │         W: kernel_hccl_infos_[0]
│           │   │         R: input_zero_copy_flag_(L130)
│           │   ├─ L816-7 davinci_model_->SetZeroCopyAddr(op_desc, input_addrs_value, ...)
│           │   │         W: davinci_model_ 内部  R: args_, input_data_addrs_
│           │   ├─ L818-9 if flag==1: kernel_hccl_infos[0].inputDataAddr = args_
│           │   │         W: kernel_hccl_infos_[0]  R: args_(L127)
│           │   └─ L821-7 for each flag:
│           │               if flag==1: inputDataAddrs[i] = ValueToPtr(PtrToValue(args_) + i*kAddressLen)
│           │               else: DisableZeroCopy(...)
│           │             W: kernel_hccl_infos_[0]  R: args_, input_data_addrs_
│           │
│           └─ L830-44 if output_zero_copy_flag_ not empty: (同 input 对称逻辑)
│                     R: output_zero_copy_flag_(L130), args_, output_data_addrs_
│                     W: kernel_hccl_infos_[0], davinci_model_ 内部
│
├─ L139  ret = SetWorkspace(hccl_op_desc_, kernel_hccl_infos_)          [调用]
│        │  入参: hccl_op_desc_ ← L70  |  kernel_hccl_infos_ ← L78-112
│        │
│        ├─ L710-11 GE_CHECK_NOTNULL(op_desc), GE_CHECK_NOTNULL(davinci_model_)
│        │           R: op_desc ← hccl_op_desc_(L70), davinci_model_(L54)
│        │
│        ├─ L715  workspace_bytes = op_desc->GetWorkspaceBytes()       R: op_desc ← hccl_op_desc_(L70)
│        │
│        ├─ L716-7 if !workspace_bytes.empty() && workspace_bytes[0] != 0:
│        │
│        ├─ L720  workspace_mem_size = workspace_bytes[0]
│        │
│        ├─ L721-3 if IsFeatureBaseRefreshable(davinci_model_):
│        │           workspace_addr = ValueToPtr(
│        │             PtrToValue(args_) + (op_desc->GetInputsSize() + op_desc->GetOutputsSize()) * sizeof(uint64_t))
│        │         R: args_ ← Init L127 ← args[args_placement].dev_addr (Refreshable 路径)
│        │         R: op_desc ← hccl_op_desc_(L70)
│        │
│        ├─ L724-5 else:
│        │           workspace_addr = workspace_addrs_.empty() ? nullptr : workspace_addrs_[0]
│        │         R: workspace_addrs_  ← ParseTaskRunParam L475 产出
│        │
│        └─ L729-32 for i < kernel_hccl_infos.size():
│                   kernel_hccl_infos[i].workSpaceMemSize = workspace_mem_size   W
│                   kernel_hccl_infos[i].workSpaceAddr = workspace_addr          W
│                   R: kernel_hccl_infos_
│
├─ L147  ret = SetOverflowAddrs(hccl_op_desc_, kernel_hccl_infos_)     [调用]
│        │  入参: hccl_op_desc_ ← L70  |  kernel_hccl_infos_ ← L78-112
│        │
│        ├─ L740  globalworkspace_overflow_addr = davinci_model_->GetOverflowAddr()
│        │         R: davinci_model_(L54)
│        │
│        ├─ L741-4 if (addr != nullptr && AttrUtils::HasAttr(op_desc, GLOBALWORKSPACE_TYPE)):
│        │           global_workspace_addr_.emplace_back(addr)          W: global_workspace_addr_
│        │           kernel_hccl_infos[i].global_workspace_addr = global_workspace_addr_  W
│        │         R: op_desc ← hccl_op_desc_(L70)
│        │
│        └─ for i < kernel_hccl_infos.size()
│
├─ L154-6 GE_ASSERT_SUCCESS(args_io_addrs_updater_.Init(
│           davinci_model_->GetLogicalMemAllocation(), io_addrs_, io_addr_mem_types_,
│           {hccl_op_desc_->GetName(), hccl_op_desc_->GetType()}))
│        W: args_io_addrs_updater_
│        ← UpdateHostArgs(L536), GetTaskArgsRefreshInfos(L583) 读取
│        R: davinci_model_(L54)
│        R: io_addrs_ ← L120→L520-5 ← VPtrToValue(input/output/workspace_data_addrs_)
│           input_data_addrs_ ← ParseTaskRunParam L473
│        R: io_addr_mem_types_ ← L120→L526-9 ← input/output/workspace_mem_types_
│        R: hccl_op_desc_ ← L70
│
├─ L157  GE_CHECK_NOTNULL(ops_kernel_store_)                           R: ops_kernel_store_(L75→L669)
│
├─ L158  GETaskInfo ge_task
├─ L159  TransToGETaskInfo(ge_task)                                    [调用]
│        │
│        ├─ L652  ge_task.id = id_            R: id_ ← Init L64 ← static atomic
│        ├─ L653  ge_task.type = MODEL_TASK_HCCL
│        ├─ L654  ge_task.stream = stream_    R: stream_ ← Init L57 ← SetStream
│        ├─ L655  ge_task.kernelHcclInfo = kernel_hccl_infos_
│        │         R: kernel_hccl_infos_ ← Init L78-152
│        ├─ L656  ge_task.privateDef = private_def_
│        │         R: private_def_ ← Init L75→L677-8 ← task_def.private_def()
│        ├─ L657  ge_task.privateDefLen = private_def_len_
│        │         R: private_def_len_ ← Init L75→L676 ← task_def.private_def().size()
│        ├─ L658  ge_task.opsKernelStorePtr = ops_kernel_store_
│        │         R: ops_kernel_store_ ← Init L75→L669 ← hccl_op_desc_->TryGetExtAttr
│        ├─ L659  ge_task.needRefresh = IsFeatureBaseRefreshable(davinci_model_)
│        │         R: davinci_model_(L54) ← 入参 davinci_model
│        │         R: is_refresh_addr_op_(L120) ← UpdateIoAndWorkspaceAddrs
│        └─ L661-2 for each: kernelHcclInfo[i].hcclStreamList = hccl_stream_list_
│                   R: hccl_stream_list_(L115) ← SetFollowStream→CreateStream
│        W: ge_task (局部, 聚合全部成员变量)
│
├─ L160  const auto result = ops_kernel_store_->PrepareTaskAsync(ge_task)
│        R: ops_kernel_store_(L75), ge_task(L158-9)
│        (副作用: HCCL 运行时预编译 task)
│
├─ L161  GE_CHK_BOOL_RET_STATUS(result == HCCL_SUCCESS, INTERNAL_ERROR, ...)
│
└─ L165  return SUCCESS
```

**Init 读取 ParseTaskRunParam 产出的首次位置:**

| 被读变量 (ParseTaskRunParam 产出) | Init 首次读取位置 |
|---|---|
| `args_mem_type_` (Parse L467) | Init L122 `(args_mem_type_ & RT_MEMORY_TS)` |
| `input_data_addrs_` (Parse L473) | Init L492 `UpdateIoAndWorkspaceAddrs → for i < input_data_addrs_.size()` |
| `input_mem_types_` (Parse L473) | Init L496 `input_mem_types_[i] = ...` |
| `output_data_addrs_` (Parse L474) | Init L501 `UpdateIoAndWorkspaceAddrs → for output` |
| `output_mem_types_` (Parse L474) | Init L505 `output_mem_types_[i] = ...` |
| `workspace_addrs_` (Parse L475) | Init L510 `UpdateIoAndWorkspaceAddrs → for workspace` |
| `workspace_mem_types_` (Parse L475) | Init L514 `workspace_mem_types_[i] = ...` |

---

## 3. Distribute

```
Distribute (L333-368)
│  无入参, 全部依赖 Init 填充的成员变量
│  每个成员变量的最终溯源标注为: ← Init Lxx ← 原始来源
│
├─ L334  GE_ASSERT_NOTNULL(hccl_op_desc_)
│        R: hccl_op_desc_ ← Init L70 ← davinci_model_->GetOpByIndex(op_index)
│                                      ← task_def.kernel_hccl().op_index()
│
├─ L335-6 GELOGI(..., hccl_op_desc_->GetName(), hccl_op_desc_->GetType())
│        R: hccl_op_desc_ ← Init L70
│
├─ L337  if (ops_kernel_store_ == nullptr)
│        R: ops_kernel_store_ ← Init L75→GetPrivateDefByTaskDef L669
│                               ← op_desc->TryGetExtAttr("OpsKernelInfoStorePtr")
│                               ← hccl_op_desc_(Init L70)
├─ L338-41 若空: 报错 + return INTERNAL_ERROR
│
├─ L342  const TaskProfGuarder prof_guarder(this)
│        R: this → stream_ ← Init L57 ← SetStream(logic_stream_id_, davinci_model_->GetStreamList())
│        W: prof_api_.begin_time (构造) + end_time/stream_id (析构, ~TaskProfGuarder L566-571)
│        └─ 析构时: aclrtStreamGetId(GetTaskStream(), &stream_id)
│           R: stream_ → prof_api_.stream_id  W: prof_api_
│
├─ L343  GETaskInfo ge_task
├─ L344  TransToGETaskInfo(ge_task)                                    [调用]
│        │
│        ├─ L652  ge_task.id = id_                R: id_ ← Init L64 ← static atomic
│        ├─ L653  ge_task.type = MODEL_TASK_HCCL
│        ├─ L654  ge_task.stream = stream_        R: stream_ ← Init L57
│        ├─ L655  ge_task.kernelHcclInfo = kernel_hccl_infos_
│        │         R: kernel_hccl_infos_ ← Init L78-152
│        ├─ L656  ge_task.privateDef = private_def_
│        │         R: private_def_ ← Init L75→L677 AclrtMallocHost + L679 aclrtMemcpy
│        │                          ← task_def.private_def()
│        ├─ L657  ge_task.privateDefLen = private_def_len_
│        │         R: private_def_len_ ← Init L75→L676 ← task_def.private_def().size()
│        ├─ L658  ge_task.opsKernelStorePtr = ops_kernel_store_
│        │         R: ops_kernel_store_ ← Init L75→L669 ← hccl_op_desc_->TryGetExtAttr
│        ├─ L659  ge_task.needRefresh = IsFeatureBaseRefreshable(davinci_model_)
│        │         R: davinci_model_ ← Init L54 ← 入参 davinci_model
│        │         R: is_refresh_addr_op_ ← Init L120→L498/507/517
│        └─ L661-2 for each: kernelHcclInfo[i].hcclStreamList = hccl_stream_list_
│                   R: hccl_stream_list_ ← Init L115 ← SetFollowStream→CreateStream
│        W: ge_task (局部)
│
├─ L345  GE_ASSERT_SUCCESS(AssembleAttachedRtStream(ge_task))         [调用]
│        │
│        ├─ L859  GE_CHECK_NOTNULL(hccl_op_desc_)   R: hccl_op_desc_ ← Init L70
│        ├─ L860  GE_CHECK_NOTNULL(davinci_model_)  R: davinci_model_ ← Init L54
│        ├─ L861  stream_list = davinci_model_->GetStreamList()      R: davinci_model_
│        ├─ L862  stream_ids = hccl_op_desc_->GetAttachedStreamIds() R: hccl_op_desc_
│        └─ L863-9 for stream_id : stream_ids:
│                  if stream_id >= 0 && < stream_list.size():
│                    ge_task_info.rt_attached_streams.push_back(stream_list[stream_id])
│                  W: ge_task.rt_attached_streams  R: stream_list, stream_ids
│
├─ L346  if (InsertDumpOp(kDumpInput) != SUCCESS)                     [调用]
│        │
│        ├─ L282  if !davinci_model_->OpNeedDump(hccl_op_desc_->GetName())
│        │           return SUCCESS
│        │         R: davinci_model_ ← Init L54  |  hccl_op_desc_ ← Init L70
│        │
│        ├─ L287  hccl_dump_properties = davinci_model_->GetDumpProperties()
│        │         R: davinci_model_ ← Init L54
│        │
│        ├─ L289-97 if dump_mode == "input":
│        │   ├─ L290  if GetDumpMode() == kDumpOutput: return SUCCESS
│        │   ├─ L297  dump_op = &input_hccl_dump_
│        │   │         W: input_hccl_dump_ (通过后续 LaunchDumpOp)
│        │
│        ├─ L311-4 for i < hccl_op_desc_->GetInputsSize():
│        │           input_addrs.push_back(io_addrs_[i])
│        │         R: hccl_op_desc_ ← Init L70  |  io_addrs_ ← Init L120→L520-5
│        │           io_addrs_ 溯源: UpdateIoAndWorkspaceAddrs 从 input/output/workspace_data_addrs_ 拼接
│        │
│        ├─ L316-8 for i < hccl_op_desc_->GetOutputsSize():
│        │           output_addrs.push_back(io_addrs_[i + input_size])
│        │         R: hccl_op_desc_ ← Init L70  |  io_addrs_ ← Init L120→L520-5
│        │
│        ├─ L320  dump_op->SetDumpInfo(hccl_dump_properties, hccl_op_desc_,
│        │                              input_addrs, output_addrs, stream_)
│        │         R: hccl_op_desc_ ← Init L70  |  stream_ ← Init L57
│        │
│        ├─ L321-6 dump_op->SetLoopAddr(davinci_model_->GetGlobalStep(), ...)
│        │         R: davinci_model_ ← Init L54
│        │
│        ├─ L327-9 dump_op->SetDynamicModelInfo(...), SetRootGraphName(...)
│        │         R: davinci_model_ ← Init L54
│        │
│        └─ L330  return dump_op->LaunchDumpOp(false, (stream_flag_ & RT_STREAM_FORCE_COPY) == 0U)
│                   R: stream_flag_ ← Init L60 ← davinci_model_->GetStreamFlagById(logic_stream_id_)
│
│        L346-9 if 失败: return INTERNAL_ERROR
│
├─ L351  const auto result = ops_kernel_store_->LoadTask(ge_task)
│        R: ops_kernel_store_ ← Init L75→L669 ← hccl_op_desc_->TryGetExtAttr
│        R: ge_task (L343-5 构造, 含全部成员变量副本)
│        (副作用: HCCL 运行时加载 task, 写回 ge_task.kernelHcclInfo[0].hccl_dump_info)
│
├─ L352-3 GE_CHK_BOOL_RET_STATUS(result == HCCL_SUCCESS, INTERNAL_ERROR, ...)
│        R: result(L351), hccl_op_desc_ ← Init L70
│
├─ L354  CacheLastTaskExtendInfoIfCollective(hccl_op_desc_->GetName(), hccl_op_desc_->GetType())
│        R: hccl_op_desc_ ← Init L70  (基类静态方法, 副作用)
│
├─ L355  if (InsertDumpOp(kDumpOutput) != SUCCESS)                    [调用]
│        │  (同 L346 逻辑, dump_mode == "output")
│        │  W: output_hccl_dump_ (LaunchDumpOp)
│        │  R: davinci_model_(Init L54), hccl_op_desc_(Init L70),
│        │     io_addrs_(Init L120→L520-5), stream_(Init L57), stream_flag_(Init L60)
│        L355-8 if 失败: return INTERNAL_ERROR
│
├─ L360  if ge_task.kernelHcclInfo.size() > 0
├─ L361    hccl_dump_infos_ = ge_task.kernelHcclInfo[0].hccl_dump_info
│        W: hccl_dump_infos_
│        ← PostProcess L420-444(遍历 hccl_dump_infos_ 创建 sdma dump) 读取
│        R: ge_task.kernelHcclInfo[0] ← LoadTask(L351) 回填的返回值
│
├─ L364  is_support_redistribute_ = true
│        W: is_support_redistribute_ (基类成员)
│
└─ L367  return SUCCESS
```

**Distribute 读取 Init 产出的汇总:**

| Init 产出 (行号) | Distribute 读取位置 |
|---|---|
| `hccl_op_desc_` (L70) | L334, L335-6, L282/L313-8/L320(InsertDumpOp×2), L351-4, L360 |
| `ops_kernel_store_` (L75→L669) | L337, L351 |
| `kernel_hccl_infos_` (L78-152) | L344→L655, L360-1 |
| `private_def_` (L75→L677-8) | L344→L656 |
| `private_def_len_` (L75→L676) | L344→L657 |
| `hccl_stream_list_` (L115) | L344→L662 |
| `stream_` (L57) | L342(TaskProfGuarder), L344→L654, L320(InsertDumpOp) |
| `id_` (L64) | L344→L652 |
| `io_addrs_` (L120→L520-5) | L314, L318(InsertDumpOp×2) |
| `stream_flag_` (L60) | L330(InsertDumpOp×2→LaunchDumpOp) |
| `davinci_model_` (L54) | L282-330(InsertDumpOp×2 多处), L344→L659, L345→L859-61 |
| `is_refresh_addr_op_` (L120) | L344→L659→IsFeatureBaseRefreshable |
| `args_io_addrs_updater_` (L154-6) | Distribute 本身不读, UpdateHostArgs(L536) 读取 |
