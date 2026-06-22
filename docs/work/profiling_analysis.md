# GE Profiling 组件系统分析报告

> 本报告针对 `docs/work/profiling_task.md` 中提出的算子级 profiling 需求，分析当前 GE profiling 组件的设计与实现。

## 1. 任务需求概述

根据 `docs/work/profiling_task.md`，本次需求的核心要点是：

1. **profSwitch 扩展**：`MsprofCommandHandle` 结构体中 `profSwitch` 和 `profSwitchHi` 为算子级别开关预留 bit 位
2. **算子级过滤**：GE 需判断回调中同时有 taskinfo bit (L0/L1/L2) 和 scale bit 时，调用 profiling 接口判断算子是否使能 profiling
3. **选择性上报**：下发 task 时只输出匹配 opType 或 opName 的算子 taskinfo
4. **Runtime Prof Tag**：调用 runtime 时需配置 prof tag

### 1.1 MsprofCommandHandle 结构体

```cpp
struct MsprofCommandHandle {
    uint64_t profSwitch;      // 低 64 bit 开关位
    uint64_t profSwitchHi;    // 高 64 bit 开关位 (预留算子级)
    uint32_t devNums;
    uint32_t devIdList[MSPROF_MAX_DEV_NUM];
    uint32_t modelId;
    uint32_t type;
    uint32_t cacheFlag;
    struct MsprofCommandHandleParams params;
};
```

### 1.2 中间结论（与 SE 讨论）

1. 回调 → GE → 解析，解析完成之后把这些信息放到 `SingleDiagnoseSwitch` 里
2. GE 需判断如果 profiling 回调中同时有需要输出 taskinfo（不管是 L0/L1 还是 L2）的 bit 以及 scale 的 bit，那么 GE 需调用 profiling 接口判断算子是否使能了 profiling
3. 在下发 task 时，只会输出对应 opType 或 opName 匹配的算子的 taskinfo
4. launch 的时候，调用 profiling 接口判断 opType 或 opName 来设置标志位
5. 同时调用 runtime 时，需要配置 prof tag 给 runtime

---

## 2. 当前架构设计

### 2.1 Profiling 开关回调机制

**关键代码位置**：

| 组件 | 文件路径 | 函数 |
|------|----------|------|
| 回调入口 | `runtime/v1/common/profiling/command_handle.cc` | `ProfCtrlHandle()` |
| OM2 回调 | `runtime/om2/dump/profiling_callback_manager.cc` | `ProfilingCtrlCallback()` |
| 命令处理 | `runtime/v1/common/profiling/command_handle.cc` | `HandleCtrlSwitch()` |
| 启动处理 | `runtime/v1/common/profiling/profiling_manager.cc` | `ProfStartProfiling()` |

**回调处理流程**：

```
MsprofCommandHandle 回调
    ↓
ProfCtrlHandle (command_handle.cc:280)
    ↓
HandleCtrlSwitch (command_handle.cc:204)
    ↓
ExecuteCommand (command_handle.cc:163)
    ↓
ModelManager::HandleCommand
    ↓
ProfilingManager::ProfStartProfiling (profiling_manager.cc:237)
    ↓
解析 profSwitch 位 → diagnoseSwitch::EnableXxxProfiling()
    ↓
SingleDiagnoseSwitch::SetEnableFlag
    ↓
通知所有订阅者
```

**当前 profSwitch 位解析**（`profiling_manager.cc:241-288`）：

```cpp
Status ProfilingManager::ProfStartProfiling(const uint64_t module, ...) {
  if (IsEnabled(PROF_MODEL_LOAD_MASK)) {
    ProfilingProperties::Instance().SetLoadProfiling(true);
  }
  if (IsEnabled(PROF_TASK_TIME_MASK)) {
    diagnoseSwitch::EnableTaskTimeProfiling();  // L0
  }
  if (IsEnabled(PROF_TASK_TIME_L1_MASK)) {
    diagnoseSwitch::EnableDeviceProfiling();    // L1
  }
  if (IsEnabled(PROF_TASK_MEMORY_MASK)) {
    diagnoseSwitch::EnableMemoryProfiling();
  }
  if (IsEnabled(PROF_TRAINING_TRACE_MASK)) {
    diagnoseSwitch::EnableTrainingTrace();
  }
  if (IsEnabled(PROF_OP_DETAIL_MASK)) {
    ProfOpDetailProfiling(module, cache_flag);
  }
  if (IsEnabled(PROF_TASK_FRAMEWORK_MASK)) {
    diagnoseSwitch::EnableCannHostProfiling();
  }
}
```

### 2.2 SingleDiagnoseSwitch 状态管理

**定义位置**：`base/common/global_variables/diagnose_switch.h:24`

```cpp
class SingleDiagnoseSwitch {
 public:
  uint64_t GetEnableFlag() const;
  void SetEnableFlag(uint64_t enable_flags);  // 设置并发布事件
  void RegisterHandler(const void* key, DiagnoseSwitchHandler handler);  // 注册订阅
  void UnregisterHandler(const void* const key);
  
 private:
  uint64_t enable_flag_{0UL};  // 开关位掩码
  std::map<const void*, DiagnoseSwitchHandler> keys_to_handler_;  // 订阅者
  mutable std::mutex mutex_lock_;
};
```

**当前使能位映射**（`diagnose_switch.cc`）：

| 使能函数 | ProfilingType | 说明 |
|----------|---------------|------|
| `EnableTaskTimeProfiling()` | `kTaskTime` | L0 级 task 时间 |
| `EnableDeviceProfiling()` | `kDevice` | L1 级设备信息 |
| `EnableMemoryProfiling()` | `kMemory` | 内存 profiling |
| `EnableCannHostProfiling()` | `kCannHost` | Host 调度信息 |
| `EnableGeHostProfiling()` | `kGeHost` | GE Host 层 |
| `EnableTrainingTrace()` | - | 训练轨迹 |

**订阅者机制**：

`GlobalProfilingWrapper` 在构造时注册订阅（`global_profiler.cc:333`）：

```cpp
GlobalProfilingWrapper::GlobalProfilingWrapper() {
  ge::diagnoseSwitch::MutableProfiling().RegisterHandler(
      this, {this, GlobalProfilingWrapper::OnGlobalProfilingSwitch});
}

void GlobalProfilingWrapper::OnGlobalProfilingSwitch(void *ins, uint64_t enable_flags) {
  if (enable_flags != 0ULL) {
    global_prof_wrapper->Init(enable_flags);  // 初始化
  } else {
    global_prof_wrapper->DumpAndFree(std::cout);  // 清理
  }
}
```

### 2.3 GlobalProfilingWrapper 使能判断

**定义位置**：`inc/framework/runtime/subscriber/global_profiler.h:112`

```cpp
class GlobalProfilingWrapper {
 public:
  bool IsEnabled(ProfilingType profiling_type) {
    return enable_flags_.load() & BuiltInSubscriberUtil::EnableBit<ProfilingType>(profiling_type);
  }
  
  void SetEnableFlags(const uint64_t enable_flags);
  uint64_t GetEnableFlags() const;
  
 private:
  std::atomic<uint64_t> enable_flags_{0UL};
};
```

**当前仅支持模型级使能判断，无算子级过滤机制**。

### 2.4 TaskInfo 上报机制

#### 2.4.1 静态图 (V1 Known Shape)

**上报入口**：`runtime/v1/graph/load/model_manager/davinci_model.cc:4812`

```cpp
Status DavinciModel::ReportProfilingData() {
  // L0 级信息
  GE_ASSERT_SUCCESS(ReportTaskTimeL0Info(prof_model_id));
  // L1 级信息  
  GE_ASSERT_SUCCESS(ReportTaskTimeL1Info());
}
```

**L0 级上报内容**（`davinci_model.cc:4784`）：

| 上报内容 | msprof 接口 | 说明 |
|----------|-------------|------|
| 模型加载事件 | `MsprofReportEvent` | model_load_event |
| stream 映射 | `ReportLogicStreamInfo` | logic_stream → physic_stream |
| context_id 信息 | `MsprofReportAdditionalInfo` | 用于 PMU 数据匹配 |
| launch API | `MsprofReportApi` | 算子 launch 信息 |

**L1 级上报内容**（`davinci_model.cc:4758`）：

```cpp
Status DavinciModel::ReportTaskTimeL1Info() {
  if (!GlobalProfilingWrapper::GetInstance()->IsEnabled(ProfilingType::kDevice)) {
    return SUCCESS;
  }
  
  // 遍历所有节点上报
  for (auto &node_basic_info : node_basic_infos_) {
    node_basic_info.node_basic_info.data.nodeBasicInfo.opName = MsprofGetHashId(...);
    node_basic_info.node_basic_info.data.nodeBasicInfo.opType = MsprofGetHashId(...);
    MsprofReportCompactInfo(..., &node_basic_info.node_basic_info, ...);
  }
  
  // 上报 Tensor 信息
  for (const auto &task_desc_info : task_desc_info_) {
    GlobalProfilingWrapper::ReportTensorInfo(...);
  }
}
```

**当前无过滤逻辑，所有使能算子都会上报**。

#### 2.4.2 动态图 (V2 Unknown Shape)

**上报入口**：`runtime/v2/subscriber/profiler/cann_profiler_v2.cc`

```cpp
// 执行事件处理
void CannProfilerV2::OnExecuteEvent(..., ExecutorEvent event, ...) {
  if (event == kExecuteStart) {
    profiler->RecordLaunchBeginTime(*node);
  }
  if (event == kExecuteEnd) {
    profiler->DoProf(static_cast<const Node*>(node));
  }
}

// 上报算子信息
Status CannProfilerV2::DoProf(const Node* node) {
  // 1. 上报 MsprofApi (算子 API 级别)
  addition_info->api.type = prof_extend_infos_[node->node_id].kernel_prof_type;
  MsprofReportApi(true, &addition_info->api);
  
  // 2. 上报节点基本信息和 Tensor 信息
  DoProfByNodeId(report_node_id, prof_time, tid);
}

Status CannProfilerV2::DoProfByNodeId(NodeIdentity report_node, ...) {
  if (GetGlobalProf()->IsEnabled(ProfilingType::kDevice)) {
    RecordNodeBasicInfo(report_node, prof_time, tid);  // CompactInfo
    RecordTensorInfo(prof_time, tid, *addition_info);  // AdditionalInfo
  }
}
```

**当前仅检查模型级 `kDevice` 使能，无算子级过滤**。

### 2.5 Launch Kernel 下发机制

#### 2.5.1 AiCore Launch

**代码位置**：`runtime/v2/engine/aicore/launch_kernel/ai_core_launch_kernel.cc:616`

```cpp
ge::graphStatus AiCoreLaunchKernelWithHandle(KernelContext* context) {
  auto stream = context->GetInputValue<void*>(static_cast<int32_t>(InputCommon::kStream));
  auto handle = context->GetInputValue<void*>(static_cast<int32_t>(InputCommon::kBinHandle));
  auto dev_fun = context->GetInputValue<size_t>(static_cast<int32_t>(WithHandle::kTilingKey));
  auto block_dim = context->GetInputPointer<uint64_t>(static_cast<int32_t>(InputCommon::kBlockDim));
  auto cfg = context->MutableInputPointer<rtTaskCfgInfo_t>(static_cast<size_t>(InputCommon::kCfg));
  auto args = context->MutableInputPointer<RtKernelLaunchArgsEx>(static_cast<size_t>(InputCommon::kRtArg));
  
  // 配置 schedule mode 和 local memory size
  cfg->schemMode = static_cast<uint8_t>(schedule_mode & k2BitsMask);
  cfg->localMemorySize = local_mem_size;
  
  // 下发 kernel - 无 prof tag 配置
  auto ret = rtKernelLaunchWithHandleV2(handle, dev_fun, *block_dim, 
                                        args->GetBase(), nullptr, stream, cfg);
}
```

**当前 `rtTaskCfgInfo_t` 中无 prof tag 字段，`rtKernelLaunchWithHandleV2` 无 prof tag 参数**。

#### 2.5.2 AICPU Launch

**代码位置**：`runtime/v2/engine/aicpu/kernel/aicpu_launch_kernel.cc`

```cpp
// TF Kernel Launch
ge::graphStatus AicpuLaunchTfKernel(KernelContext* context) {
  // 兼容模式
  rtAicpuKernelLaunchExWithArgs(KERNEL_TYPE_FWK, op_name.c_str(), 1U, 
                                &arg_ex, nullptr, stream, RT_KERNEL_DEFAULT);
  
  // 新接口模式
  aclrtLaunchKernelWithHostArgs(func_handle, 1U, stream, &cfg, 
                                args, argsSize, placeHolder_info, placeHolder_size);
}

// CC Kernel Launch  
ge::graphStatus AicpuLaunchCCKernel(KernelContext* context) {
  // 兼容模式
  rtAicpuKernelLaunchExWithArgs(rt_kernel_type, op_name.c_str(), block_dim, 
                                &arg_ex, nullptr, stream, flag);
  
  // 新接口模式
  aclrtLaunchKernelWithHostArgs(func_handle, block_dim, stream, &cfg, 
                                args, argsSize, placeHolder_info, placeHolder_size);
}
```

**当前 AICPU launch 也无 prof tag 相关参数**。

---

## 3. 与任务需求对比分析

### 3.1 需求点：profSwitch 为算子级别开关预留 bit

| 现状 | 需求 | 差异 |
|------|------|------|
| 当前 `profSwitch` 仅支持模型级别开关（如 `PROF_TASK_TIME_MASK`, `PROF_OP_DETAIL_MASK`） | 解析 `profSwitchHi` 或特定 bit 位，获取算子级使能信息 | 需扩展回调解析逻辑 |
| `profSwitchHi` 字段已定义但未使用 | 存储算子级配置到状态管理结构 | 需新建算子级配置存储 |

**修改点**：
1. `command_handle.cc` → `HandleCtrlSwitch()`：解析 `profSwitchHi` 或算子级 bit
2. `profiling_manager.cc` → `ProfStartProfiling()`：存储算子级配置
3. `diagnose_switch.h`：新建算子级开关管理或扩展现有结构

### 3.2 需求点：调用 profiling 接口判断算子是否使能

| 现状 | 需求 | 差异 |
|------|------|------|
| 当前无算子级过滤机制，所有使能算子的 taskinfo 都上报 | 新增接口判断算子级使能 | 需新增判断接口 |
| `GlobalProfilingWrapper::IsEnabled()` 仅检查模型级开关 | 新增 `IsOpProfilingEnabled(opName, opType)` | 需扩展判断逻辑 |

**修改点**：
1. `global_profiler.h` → 新增 `IsOpProfilingEnabled()` 方法
2. 需确认 msprof 库是否提供算子级判断接口，如 `MsprofIsOpProfilingEnabled(opName, opType)`

### 3.3 需求点：只输出匹配 opType/opName 的算子 taskinfo

| 现状 | 需求 | 差异 |
|------|------|------|
| `ReportTaskTimeL1Info()` 遍历所有 `node_basic_infos_` 上报，无过滤 | 静态图添加过滤逻辑 | 需修改上报函数 |
| `DoProfByNodeId()` 对所有节点上报，仅检查 `kDevice` | 动态图添加过滤判断 | 需修改 DoProf |

**修改点**：
1. `davinci_model.cc` → `ReportTaskTimeL1Info()`：遍历时过滤未使能算子
2. `cann_profiler_v2.cc` → `DoProfByNodeId()`：上报前检查算子级使能

### 3.4 需求点：配置 prof tag 给 runtime

| 现状 | 需求 | 差异 |
|------|------|------|
| `AiCoreLaunchKernelWithHandle` 使用 `rtKernelLaunchWithHandleV2`，无 prof tag 配置 | 配置 prof tag 到 launch | 需扩展 launch 参数 |
| `rtTaskCfgInfo_t` 中无 prof tag 字段 | 新增 prof tag 字段 | 需确认 runtime 支持 |
| AICPU launch 也无 prof tag 相关参数 | 配置 prof tag | 需扩展 AICPU launch |

**修改点**：
1. `ai_core_launch_kernel.cc` → `AiCoreLaunchKernelWithHandle()`：配置 prof tag 到 cfg
2. `aicpu_launch_kernel.cc` → `AicpuLaunchTfKernel()` / `AicpuLaunchCCKernel()`：配置 prof tag
3. 需确认 runtime 是否支持 prof tag 参数

---

## 4. 关键代码修改点汇总

### 4.1 回调解析层

| 文件 | 函数 | 修改内容 |
|------|------|----------|
| `runtime/v1/common/profiling/command_handle.cc` | `HandleCtrlSwitch()` | 解析 `profSwitchHi` 或算子级 bit，传递给 ProfilingManager |
| `runtime/v1/common/profiling/profiling_manager.cc` | `ProfStartProfiling()` | 接收并存储算子级配置到新结构 |

### 4.2 状态管理层

| 文件 | 新增内容 |
|------|----------|
| `base/common/global_variables/diagnose_switch.h` | 新建 `OpLevelProfilingSwitch` 类或扩展 `SingleDiagnoseSwitch` 支持算子级配置 |
| `inc/framework/runtime/subscriber/global_profiler.h` | 新增 `IsOpProfilingEnabled(opName, opType)` 方法 |

### 4.3 TaskInfo 上报层

| 文件 | 函数 | 修改内容 |
|------|------|----------|
| `runtime/v1/graph/load/model_manager/davinci_model.cc` | `ReportTaskTimeL1Info()` | 遍历 `node_basic_infos_` 时调用 `IsOpProfilingEnabled()` 过滤 |
| `runtime/v2/subscriber/profiler/cann_profiler_v2.cc` | `DoProfByNodeId()` | 上报前调用 `IsOpProfilingEnabled()` 检查算子级使能 |

### 4.4 Launch 下发层

| 文件 | 函数 | 修改内容 |
|------|------|----------|
| `runtime/v2/engine/aicore/launch_kernel/ai_core_launch_kernel.cc` | `AiCoreLaunchKernelWithHandle()` | 根据算子级使能配置 prof tag 到 `rtTaskCfgInfo_t` |
| `runtime/v2/engine/aicore/launch_kernel/ai_core_launch_kernel.cc` | `AiCoreLaunchMixKernelWithHandle()` | 同上 |
| `runtime/v2/engine/aicpu/kernel/aicpu_launch_kernel.cc` | `AicpuLaunchTfKernel()` | 配置 prof tag 到 launch 参数 |
| `runtime/v2/engine/aicpu/kernel/aicpu_launch_kernel.cc` | `AicpuLaunchCCKernel()` | 配置 prof tag 到 launch 参数 |

---

## 4.5 概念解释：上报与下发

对于 profiling 新手开发者，理解"上报"和"下发"的区别非常重要。

### 4.5.1 整体流程概览

```
┌──────────────┐     下发任务      ┌──────────────┐
│     GE       │ ──────────────→ │   Runtime    │
│              │                  │   (Device)   │
│              │ ←─────────────── │              │
└──────────────┘    执行完成      └──────────────┘
       │                                │
       │ 上报数据                       │
       ↓                                ↓
┌──────────────┐                 ┌──────────────┐
│    msprof    │                 │  Device端    │
│  (分析工具)  │                 │  采集数据    │
└──────────────┘                 └──────────────┘
```

### 4.5.2 下发 = GE 发任务给 Device 执行

**场景**：执行一个 MatMul 算子

```cpp
// AiCoreLaunchKernelWithHandle() 在做什么？
rtKernelLaunchWithHandleV2(handle, dev_fun, block_dim, args, nullptr, stream, cfg);
// 这行代码的意思是：告诉 Device "请执行这个 kernel"
// 方向：GE → Device（向下发送）
```

**为什么叫"下发"**：任务从 Host 端 GE 发送到 Device 端执行

**修改目的**：下发时告诉 runtime"这个算子需要采集 prof tag"

### 4.5.3 上报 = GE 发数据给 msprof 分析

**场景**：算子执行完后，GE 把性能数据发给 msprof

```cpp
// DoProf() 在做什么？
MsprofReportApi(true, &addition_info->api);        // 上报：算子耗时
MsprofReportCompactInfo(true, &node_basic_info);   // 上报：算子名称、类型
MsprofReportAdditionalInfo(true, &tensor_info);    // 上报：Tensor 信息
// 这些代码的意思是：把性能数据发送给 msprof 库进行分析
// 方向：GE → msprof（向上报告）
```

**为什么叫"上报"**：数据从 GE 发送到 msprof 分析工具

**修改目的**：上报时只发送"使能算子"的数据，不发送未使能算子的数据

### 4.5.4 用快递类比

| 概念 | 快递类比 | 方向 |
|------|----------|------|
| **下发** | 寄快递给客户（Device） | GE → Device |
| **上报** | 向总部（msprof）汇报快递送达情况 | GE → msprof |

- **修改下发**：寄快递时标注"这个包裹需要拍照记录"
- **修改上报**：只向总部汇报"需要记录的包裹"的情况

### 4.5.5 为什么需要两个都修改？

**问题**：当前所有算子都会采集和上报数据

**需求**：只采集和上报"配置中指定的算子"

**解决方案**：

| 修改点 | 作用 | 说明 |
|--------|------|------|
| **修改下发** | 告诉 runtime"只对这个算子采集数据" | 源头控制，在 Device 端就只采集需要的算子 |
| **修改上报** | GE 只发送"使能算子"的数据到 msprof | 结果过滤，确保分析工具只收到需要的数据 |

两条路都要改，才能实现完整的算子级 profiling 控制。

### 4.5.6 四个修改点的关系

| 序号 | 修改点 | 所属阶段 | 方向 | 作用 |
|------|--------|----------|------|------|
| 1 | 回调解析层 | 初始化 | msprof → GE | 获取算子级配置信息 |
| 2 | 状态管理层 | 初始化 | GE 内部 | 存储配置并提供判断接口 |
| 3 | TaskInfo 上报层 | 执行结束 | GE → msprof | 选择性上报 taskinfo |
| 4 | Launch 下发层 | 执行开始 | GE → Device | 配置 prof tag 给 runtime |

**完整链路**：回调接收 → 配置存储 → 判断过滤 → runtime 控制

---

## 5. 数据流全景图

```
┌─────────────────────────────────────────────────────────────────────┐
│                    初始化阶段                                        │
├─────────────────────────────────────────────────────────────────────┤
│  ACL/msprof                                                          │
│     │                                                                │
│     │ MsprofCommandHandle (profSwitch + profSwitchHi)               │
│     ↓                                                                │
│  ProfCtrlHandle (command_handle.cc)                                 │
│     │                                                                │
│     │ HandleCtrlSwitch                                               │
│     ↓                                                                │
│  ProfilingManager::ProfStartProfiling                               │
│     │                                                                │
│     ├─ 模型级开关 → diagnoseSwitch::EnableXxxProfiling()           │
│     │                                                                │
│     └─ [新增] 算子级开关 → OpLevelProfilingSwitch::SetConfig()     │
│     ↓                                                                │
│  SingleDiagnoseSwitch::SetEnableFlag                                │
│     │                                                                │
│     ↓                                                                │
│  GlobalProfilingWrapper::OnGlobalProfilingSwitch                    │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    执行阶段 - 静态图 (V1)                            │
├─────────────────────────────────────────────────────────────────────┤
│  DavinciModel                                                        │
│     │                                                                │
│     │ 模型加载完成                                                   │
│     ↓                                                                │
│  ReportProfilingData                                                 │
│     │                                                                │
│     ├─ ReportTaskTimeL0Info (kTaskTime 使能)                        │
│     │                                                                │
│     └─ ReportTaskTimeL1Info (kDevice 使能)                          │
│         │                                                            │
│         │ 遍历 node_basic_infos_                                     │
│         │                                                            │
│         └─ [新增] IsOpProfilingEnabled(opName, opType) 过滤        │
│             │                                                        │
│             ↓                                                        │
│         MsprofReportCompactInfo (仅上报使能算子)                    │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    执行阶段 - 动态图 (V2)                            │
├─────────────────────────────────────────────────────────────────────┤
│  CannProfilerV2                                                      │
│     │                                                                │
│     │ OnExecuteEvent(kExecuteStart)                                 │
│     ↓                                                                │
│  RecordLaunchBeginTime                                               │
│     │                                                                │
│     │ 算子执行                                                       │
│     │                                                                │
│     │ OnExecuteEvent(kExecuteEnd)                                   │
│     ↓                                                                │
│  DoProf                                                              │
│     │                                                                │
│     ├─ MsprofReportApi (API 级别)                                   │
│     │                                                                │
│     └─ DoProfByNodeId                                               │
│         │                                                            │
│         │ IsEnabled(kDevice)                                        │
│         │                                                            │
│         └─ [新增] IsOpProfilingEnabled(opName, opType) 过滤        │
│             │                                                        │
│             ↓                                                        │
│         RecordNodeBasicInfo + RecordTensorInfo                      │
│             │                                                        │
│             ↓                                                        │
│         MsprofReportCompactInfo + MsprofReportAdditionalInfo        │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    Launch 下发阶段                                   │
├─────────────────────────────────────────────────────────────────────┤
│  AiCore/AICPU Launch                                                 │
│     │                                                                │
│     │ 准备 launch 参数                                               │
│     │                                                                │
│     ├─ [新增] 判断 IsOpProfilingEnabled                             │
│     │                                                                │
│     └─ [新增] 配置 prof tag                                         │
│         │                                                            │
│         ↓                                                            │
│  Runtime Launch (rtKernelLaunchWithHandleV2 / aclrtLaunchKernel...) │
│     │                                                                │
│     └─ [新增] 传递 prof tag                                         │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 6. 关键依赖确认

### 6.1 msprof 库接口

需要确认 msprof 是否提供以下接口：

| 接口 | 用途 | 状态 |
|------|------|------|
| `MsprofIsOpProfilingEnabled(opName/opType)` | 判断算子级使能 | **待确认** |
| `MsprofSetProfTag()` | 设置 prof tag | **待确认** |

**当前已知接口**（`runtime/c/dbg/profiling/profiling_dynamic.c`）：

| 接口 | 用途 |
|------|------|
| `MsprofInit` | 初始化 msprof 库 |
| `MsprofFinalize` | 结束 profiling，触发数据落盘 |
| `MsprofGetHashId` | 计算字符串 Hash |
| `MsprofSysCycleTime` | 获取高精度时间戳 |
| `MsprofReportApi` | 上报 API 级别 profiling 数据 |
| `MsprofReportEvent` | 上报事件级别 profiling 数据 |
| `MsprofReportCompactInfo` | 上报紧凑信息（算子基本信息） |
| `MsprofReportAdditionalInfo` | 上报附加信息（Tensor 信息、Context ID） |
| `MsprofRegisterCallback` | 注册控制回调 |

### 6.2 Runtime 接口

需要确认 runtime 是否支持：

| 接口/结构 | 支持情况 | 状态 |
|-----------|----------|------|
| `rtKernelLaunchWithHandleV2` 的 prof tag 参数 | 当前无 prof tag 参数 | **待确认** |
| `rtTaskCfgInfo_t` 中是否有 prof tag 字段 | 当前无 | **待确认** |
| `aclrtLaunchKernelWithHostArgs` 的 prof tag 参数 | 当前无 | **待确认** |

---

## 7. 实现建议

### 7.1 分阶段实现

**Phase 1：回调解析与状态存储**
1. 扩展 `HandleCtrlSwitch()` 解析算子级开关位
2. 新建 `OpLevelProfilingSwitch` 类存储配置
3. 注册订阅机制

**Phase 2：算子级使能判断**
1. 新增 `IsOpProfilingEnabled()` 接口
2. 对接 msprof 库的算子级判断接口（如有）

**Phase 3：TaskInfo 上报过滤**
1. 修改静态图 `ReportTaskTimeL1Info()`
2. 修改动态图 `DoProfByNodeId()`

**Phase 4：Launch Prof Tag 配置**
1. 确认 runtime 接口支持
2. 扩展 AiCore/AICPU launch 参数

### 7.2 风险点

1. **msprof 接口依赖**：需确认 msprof 是否提供算子级判断接口
2. **runtime 接口依赖**：需确认 runtime 是否支持 prof tag 参数
3. **性能影响**：launch 阶段增加判断逻辑可能影响性能，需优化
4. **兼容性**：需考虑旧版本 msprof/runtime 的兼容

---

## 8. 总结

当前 GE Profiling 架构采用**分层采集、统一上报**的设计：

1. **回调机制**：通过 `ProfCtrlHandle` 接收 msprof 回调，解析 `profSwitch` 位
2. **状态管理**：`SingleDiagnoseSwitch` 发布订阅模式通知开关变化
3. **上报机制**：静态图 V1 和动态图 V2 分别通过不同路径上报 TaskInfo
4. **Launch 机制**：AiCore/AICPU 分别通过 runtime 接口下发

**本次需求核心差异**：从**模型级开关**扩展到**算子级开关**，需要：
- 扩展回调解析逻辑
- 新增算子级过滤机制
- Launch 阶段配置 prof tag

**下一步行动**：
1. 与 msprof 团队确认算子级判断接口支持情况
2. 与 runtime 团队确认 prof tag 参数支持情况
3. 根据确认结果制定详细实现方案

---

## 附录

### 附录 A：关键代码文件索引

| 类别 | 文件路径 | 关键函数 |
|------|----------|----------|
| 回调入口 | `runtime/v1/common/profiling/command_handle.cc` | `ProfCtrlHandle`, `HandleCtrlSwitch` |
| OM2 回调 | `runtime/om2/dump/profiling_callback_manager.cc` | `ProfilingCtrlCallback` |
| 状态管理 | `runtime/v1/common/profiling/profiling_manager.cc` | `ProfStartProfiling` |
| 开关结构 | `base/common/global_variables/diagnose_switch.h` | `SingleDiagnoseSwitch` |
| 开关实现 | `base/common/global_variables/diagnose_switch.cc` | 使能函数 |
| 全局 Profiler | `inc/framework/runtime/subscriber/global_profiler.h` | `GlobalProfilingWrapper` |
| Profiler 实现 | `base/common/profiling/global_profiler.cc` | `OnGlobalProfilingSwitch` |
| V1 上报 | `runtime/v1/graph/load/model_manager/davinci_model.cc` | `ReportTaskTimeL0Info`, `ReportTaskTimeL1Info` |
| V2 Profiler | `runtime/v2/subscriber/profiler/cann_profiler_v2.cc` | `DoProf`, `DoProfByNodeId` |
| AiCore Launch | `runtime/v2/engine/aicore/launch_kernel/ai_core_launch_kernel.cc` | `AiCoreLaunchKernelWithHandle` |
| AICPU Launch | `runtime/v2/engine/aicpu/kernel/aicpu_launch_kernel.cc` | `AicpuLaunchTfKernel`, `AicpuLaunchCCKernel` |

---

### 附录 B：PR #8857 已完成工作分析

#### B.1 已完成部分：OM2 profiling 回调机制框架

PR #8857 完成了 OM2 (Online Model 2.0) profiling 的回调机制框架，实现了**模型级** profiling 配置的解析和状态管理。

| 文件 | 功能 | 说明 |
|------|------|------|
| `runtime/om2/dump/profiling_callback_manager.cc` | OM2 回调入口 | 接收 msprof 命令并解析 |
| `inc/framework/runtime/dump/profiling_config.h` | 配置管理 | `ProfilingOptions` 结构体 + `ProfilingConfig` 单例类 |

#### B.2 已解析的模型级开关

`BuildProfilingOptions()` 函数解析了 `profSwitch` 的模型级开关位：

```cpp
// profiling_callback_manager.cc:49-56
options.model_load_enabled = ((command.profSwitch & PROF_MODEL_LOAD_MASK) != 0U);
options.model_execute_enabled = ((command.profSwitch & PROF_MODEL_EXECUTE_MASK) != 0U);
options.task_time_enabled = ((command.profSwitch & PROF_TASK_TIME_MASK) != 0U);
options.task_time_l1_enabled = ((command.profSwitch & PROF_TASK_TIME_L1_MASK) != 0U);
options.op_detail_enabled = ((command.profSwitch & PROF_OP_DETAIL_MASK) != 0U);
```

#### B.3 未完成的算子级扩展

| 需要做的工作 | 当前状态 | 影响 |
|--------------|----------|------|
| 解析 `profSwitchHi` | **未使用** - 字段存在但未解析 | msprof 发送的算子级配置被忽略 |
| 存储算子级配置 | **未实现** - `ProfilingOptions` 无 opName/opType 列表字段 | 无法知道"哪些算子需要采集" |
| 提供 `IsOpProfilingEnabled()` 接口 | **未实现** | 上报时无法过滤算子 |
| 下发时配置 prof tag | **未实现** | runtime 无法区分算子级别采集 |

#### B.4 当前行为分析

**上报路径**（`DoProfByNodeId`）：只检查模型级开关，无算子级过滤：

```cpp
// cann_profiler_v2.cc:851-854
if (GetGlobalProf()->IsEnabled(ProfilingType::kDevice) &&
    prof_extend_infos_[report_node].engine_type != std::numeric_limits<uint32_t>::max()) {
    (void)RecordNodeBasicInfo(report_node, prof_time, tid);  // 上报所有使能算子
    (void)RecordTensorInfo(prof_time, tid, ...);
}
```

**结论**：PR #8857 后，即使 msprof 发送算子级配置（`profSwitchHi`），GE 会忽略并采集所有算子。用户无法获取"只采集指定算子"的 profiling 数据。

#### B.5 与本次需求的关系

PR #8857 完成了本次需求的**第一层（回调解析层）的模型级部分**，算子级扩展需要在此基础上进行：

| 层次 | PR #8857 状态 | 本次需求 |
|------|---------------|----------|
| 回调解析层 | ✅ 已实现模型级解析 | 需扩展解析 `profSwitchHi` |
| 状态管理层 | ✅ `ProfilingConfig` 单例 | 需扩展存储算子级配置 |
| TaskInfo 上报层 | ❌ 无过滤机制 | 需新增算子级过滤 |
| Launch 下发层 | ❌ 无 prof tag 配置 | 需新增 prof tag 参数 |