# 简介

## 目的

本文档为「语言无关自定义算子入图」特性阶段2.2（模式A地址刷新）的实现设计文档。读者为 GE 框架开发人员和测试人员。文档详细描述模式A（AnnotatedKernelArgs自动地址刷新）的框架内部实现方案，包括VA池管理、LaunchKernel封装、刷新映射注册等核心流程。

## 范围

**包括**：
- VaPoolManager基础设施（VA池预留、分配、PA绑定）
- AnnotatedKernelArgs数据结构（Pimpl设计、地址槽描述）
- EagerOpExecutionContext新增LaunchKernel接口
- CustomTaskInfo扩展（静态LaunchKernel、刷新信息获取）
- ModelArgsManager刷新集成（注册、分区追加、H2D重构）

**不包括**：
- 模式B（ArgsUpdateSinkableOp算子自主刷新）的实现（阶段2开发）
- aclrtKernelArgs API的实现细节
- UpdateModelParam算子的内部实现
- metadef和runtime目录的具体实现细节（本迭代聚焦ge/runtime/v1）

---

# 总体概述

## 软件概述

### 项目介绍

本项目是 CANN GE「语言无关自定义算子入图」特性的阶段2.2迭代（模式A），在阶段2.1（Execute下沉）基础上叠加地址刷新能力。采用分阶段实现策略：阶段1完成模式A基础设施，阶段2完成模式B。

### 产品环境介绍

本特性涉及 GE 编译器、V1 运行时两个子系统：
- **编译器**：ParseModelTaskDef检测自定义算子，触发VaPoolManager初始化
- **V1运行时**：CustomTaskInfo管理args生命周期，ModelArgsManager统一刷新机制

自定义算子以 so 形式加载，通过 EagerExecuteOp 接口与框架交互。模式A算子通过 AnnotatedKernelArgs 声明 args 地址槽 layout，框架执行时自动刷新。

## 软件功能

1. **VA池管理**：加载阶段预留初始VA空间（大小由外部指定），所有args（内置算子+自定义算子）统一从VaPoolManager申请，按segment_id管理地址
2. **AnnotatedKernelArgs自动刷新**：算子构造args时内嵌地址槽描述，框架提取并注册刷新映射，执行时自动刷新
3. **LaunchKernel封装**：屏蔽VA分配、kernel launch等底层细节
4. **刷新映射集成**：自定义算子args刷新纳入ModelArgsManager增量刷新策略，按segment_id合并地址后批量H2D

## 设计约束

1. **执行热路径零分配**：静态路径执行时禁止动态内存分配、非必要日志、获取时间戳
2. **VA池必须可用**：aclrtReserveMemAddress 失败时模型加载失败，报错退出
3. **地址合并策略**：所有args（内置算子+自定义算子）统一按segment_id合并地址，同一segment的连续地址合并成H2D拷贝区间。**同一segment_id的内置算子和自定义算子地址合并后，统一走args table H2D流程**
4. **刷新版本约束**：update_version_ 默认值为 2，ModelArgsManager::UpdateForExecute 走 kUpdateVersionH2d 分支
5. **动态task数量不支持**：模式A要求静态shape下Execute内控制流不依赖运行时输入值

## 假设和依赖关系

1. **依赖阶段2.1**：自定义算子已通过 EagerExecuteOp::Execute 实现下沉执行
2. **依赖 aclrt VA API**：aclrtReserveMemAddress、aclrtMallocPhysical、aclrtMapMem 在目标DRV版本可用
3. **依赖 rt model 捕获**：aclrtLaunchKernelWithConfig 在rt model上下文中调用时，device侧args指针被rt model捕获
4. **依赖现有刷新链路**：ArgsIoAddrsUpdater、TaskArgsRefreshInfo、ModelArgsManager 已完整实现

## 类关系设计（Mode A）

### Mode A 核心类 UML 图

```mermaid
classDiagram
    class EagerExecuteOp {
        <<interface>>
        +Execute(EagerOpExecutionContext ctx) graphStatus
    }
    class EagerOpExecutionContext {
        +GetStream() rtStream
        +GetInputTensor(size_t index) Tensor*
        +GetOutputTensor(size_t index) Tensor*
        +MallocWorkSpace(size_t size) void*
        +LaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks, AnnotatedKernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
    }
    class KernelLauncher {
        <<interface>>
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, AnnotatedKernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
    }
    class SinkOpKernelLauncher {
        -task_info_ CustomTaskInfo*
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, AnnotatedKernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
    }
    KernelLauncher <|-- SinkOpKernelLauncher
    EagerExecuteOp ..> EagerOpExecutionContext : Execute
    class CustomTaskInfo {
        -kernel_launcher_ unique_ptr~KernelLauncher~
        -eager_context_holder_ KernelContextHolder
        -args_io_addrs_updater_ ArgsIoAddrsUpdater
        -slot_descs_ vector~ArgSlotDesc~
        -kernel_args_host_ KernelArgs
        -kernel_args_device_ KernelArgs
        -segment_id_ uint32_t
        +DoLaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks, AnnotatedKernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
        +DoLaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
        +SaveSlotDescs(vector~ArgSlotDesc~ descs) void
        +GetTaskArgsRefreshInfos(vector~TaskArgsRefreshInfo~ infos) Status
        +Distribute() Status
    }
    CustomTaskInfo *-- SinkOpKernelLauncher : kernel_launcher_
    CustomTaskInfo *-- ArgsIoAddrsUpdater : updater
    SinkOpKernelLauncher --> CustomTaskInfo : task_info_
    class AnnotatedKernelArgs {
        -impl_ AnnotatedKernelArgsImpl*
        +GetSlotDescs() vector~ArgSlotDesc~
        +GetData() void*
        +GetSize() size_t
    }
    class KernelArgs {
        +args_data void*
        +args_size size_t
        +placement Placement
        +reserved uint64_t[4]
        +KernelArgs()
    }
    class Placement {
        <<enumeration>>
        kPlacementHost
        kPlacementDevice
    }
    class AnnotatedKernelArgsImpl {
        -buffer vector~uint8_t~
        -slot_descs vector~ArgSlotDesc~
    }
    class ArgSlotDesc {
        +type ArgSlotType
        +io_index size_t
        +byte_offset size_t
    }
    class ArgSlotType {
        <<enumeration>>
        INPUT
        OUTPUT
        WORKSPACE
    }
    AnnotatedKernelArgs *-- AnnotatedKernelArgsImpl : impl_
    AnnotatedKernelArgsImpl o-- ArgSlotDesc : slot_descs
    ArgSlotDesc --> ArgSlotType : type
    KernelArgs --> Placement : placement
    class VaPoolManager {
        -segments_ vector~VaPoolSegment~
        -device_id_ uint32_t
        +Init(uint32_t device_id, size_t size) Status
        +Allocate(size_t size, AllocationResult result) Status
        +BindAllPhysicalMemory() Status
        +Release() void
    }
    class VaPoolSegment {
        +va_base void*
        +va_size size_t
        +va_used_offset size_t
        +host_args unique_ptr~uint8_t[]~
        +host_args_ptr uint8_t*
        +host_used_offset size_t
        +physical_mem void*
        +bound bool
    }
    class AllocationResult {
        +va_ptr void*
        +host_addr void*
        +size size_t
        +segment_id uint32_t
    }
    VaPoolManager o-- VaPoolSegment : segments_
    VaPoolManager ..> AllocationResult : Allocate
    class ArgsIoAddrsUpdater {
        -mem_allocs vector~MemAllocationAndOffset~
        +Init(vector~LogicalMemAllocation~ mem, vector~uint64_t~ addrs, vector~uint64_t~ types) Status
        +GetTaskArgsRefreshInfos(vector~TaskArgsRefreshInfo~ infos, size_t offset) void
        +GetArgsMemAllocationAndOffset(vector~MemAllocationAndOffset~ result) void
    }
    class TaskArgsRefreshInfo {
        +id uint32_t
        +offset uint64_t
        +io_index uint64_t
        +args_offset uint64_t
        +args_host_addr uint64_t
        +args_device_addr uint64_t
    }
    ArgsIoAddrsUpdater ..> TaskArgsRefreshInfo : create
```

### Mode A 调用流程

```mermaid
sequenceDiagram
    participant Op as EagerExecuteOp(operator)
    participant Ctx as EagerOpExecutionContext
    participant Launcher as SinkOpKernelLauncher
    participant TaskInfo as CustomTaskInfo
    participant VaPool as VaPoolManager
    
    %% Distribute phase
    rect rgb(200, 220, 240)
        Note over TaskInfo: Distribute phase
        TaskInfo->>TaskInfo: kernel_launcher_ = make_unique(SinkOpKernelLauncher, this)
        TaskInfo->>Ctx: construct eager_context_holder_
        TaskInfo->>Op: Execute eager_context
    end
    
    %% Execute phase
    rect rgb(240, 220, 200)
        Note over Op: Execute phase(operator internal)
        Op->>Op: construct AnnotatedKernelArgs
        Op->>Ctx: GetStream() to stream
        Op->>Ctx: LaunchKernel with func, dim, args, stream
        Ctx->>Launcher: GetInputValue(kKernelLauncher) to launcher
        Ctx->>Launcher: Launch with func, dim, args, stream
    end
    
    %% DoLaunchKernel phase
    rect rgb(220, 240, 220)
        Note over TaskInfo: DoLaunchKernel phase
        Launcher->>TaskInfo: DoLaunchKernel with func, dim, args, stream
        TaskInfo->>VaPool: Allocate args_size
        VaPool-->>TaskInfo: return va_ptr, host_addr, size, segment_id
        TaskInfo->>TaskInfo: memcpy to host_addr
        TaskInfo->>TaskInfo: SaveSlotDescs
        TaskInfo->>TaskInfo: aclrtLaunchKernelWithConfig
    end
```

---

# 特性1：VaPoolManager基础设施

## 整体介绍

VaPoolManager负责管理VA池的生命周期，**功能单一**：只负责地址分配，不区分default/extended segment，所有segment地位相同。H2D由外部（ModelArgsManager）负责。

## 功能需求

### 功能需求1：VA池预留与初始化

#### 1. 介绍

在ModelArgsManager::ParseModelTaskDef中检测自定义算子后，调用VaPoolManager::Init预留初始VA空间。Init不再需要built_in_total_len参数。**所有args（内置算子+自定义算子）统一从VaPoolManager申请**。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| device_id | DavinciModel | 当前设备ID |
| initial_pool_size | 框架配置 | 初始VA池大小（由外部指定） |

#### 3. 处理

```
ParseModelTaskDef:
  检测 task.type == MODEL_TASK_CUSTOM_KERNEL
  if (有custom op):
    davinci_model_->GetVaPoolManager().Init(device_id, initial_pool_size)
      → aclrtReserveMemAddress(initial_pool_size) → va_base
      → MakeUnique<uint8_t[]>(initial_pool_size) → host_args
      → va_used_offset = 0
      → host_used_offset = 0
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| VA基址 | VaPoolManager | 连续VA空间，不消耗物理内存 |
| host buffer | VaPoolManager | 对应host侧args buffer |
| args_table_segment_id | ModelArgsManager | **内置算子args所在的segment_id（ParseModelTaskDef时获取，用于后续地址合并判断）** |

**args_table_segment_id定义**：
- ParseModelTaskDef阶段，VaPoolManager初始化并分配内置算子args
- 此时获取的segment_id（通常是0）即为args_table_segment_id
- args_table_segment_id用于ModelArgsManager判断哪些自定义算子地址需要合并到args_table H2D流程
- 判断逻辑：segment_id == args_table_segment_id → AppendCustomOpPartition

### 功能需求2：VA地址分配

#### 1. 介绍

所有args（内置算子+自定义算子）统一通过VaPoolManager::Allocate申请。Allocate返回host_addr、device_addr、size、segment_id，外部通过segment_id管理和合并地址。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| size | ModelArgsManager/CustomTaskInfo | 申请的字节大小 |

#### 3. 处理

```
VaPoolManager::Allocate(size, result):
  → 当前段剩余空间检查
  → if (不够): ExpandWithNewSegment(size)
  → result.va_ptr = va_base + va_used_offset
  → result.host_addr = host_args_ptr + host_used_offset
  → result.size = size
  → result.segment_id = segments_.size() - 1
  → va_used_offset += size
  → host_used_offset += size
  → return SUCCESS
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| va_ptr | AllocationResult | device侧地址（rt model捕获） |
| host_addr | AllocationResult | host侧地址（刷新写入） |
| size | AllocationResult | 分配的大小（记录分配实际大小，便于后续扩展如对齐） |
| segment_id | AllocationResult | 所属segment（用于外部合并地址） |

**AllocationResult.size字段说明**：
- 记录VaPoolManager分配的实际大小（当前与请求大小相同）
- 便于后续扩展（如对齐、内存池管理等）
- CustomTaskInfo可通过size字段确认分配大小，无需额外存储args_size

### 功能需求3：PA绑定

#### 1. 介绍

所有算子Distribute完成后，调用BindAllPhysicalMemory统一绑定PA。绑定所有segment的已分配部分（va_used_offset），不区分default/extended。

#### 2. 输入

无（Distribute后自动触发）

#### 3. 处理

```
DavinciModel::DistributeTask后:
  VaPoolManager::BindAllPhysicalMemory()
    → 遍历所有segment:
      → aclrtMallocPhysical(va_used_offset)
      → aclrtMapMem(va_base, physical_mem)
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| 物理内存绑定 | VaPoolManager | VA→PA映射完成，地址可访问 |

## 非功能需求

### 可维护性

VaPoolManager封装为独立类，**职责单一**：VA池预留、地址分配、PA绑定。不区分segment类型，不感知built_in/custom_op概念。DavinciModel持有实例并管理生命周期。

### 可测试性

通过单元测试验证：
- VA预留成功/失败场景
- 地址分配边界（segment满→自动扩展）
- PA绑定成功/失败场景
- segment_id正确性

### 可靠性

aclrtReserveMemAddress失败 → 返回错误码，模型加载失败
aclrtMallocPhysical失败 → 返回错误码，Release清理资源
Allocate失败 → 返回错误码，自动扩展失败时终止

### 平台化要求

aclrtReserveMemAddress需确认各芯片平台DRV支持能力

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态Shape | 适用 | 核心场景，VA池绑定后地址刷新生效 |
| 动态Shape | 不适用 | 模式A仅支持静态shape，动态shape算子走V2路径不使用VA池 |
| 动态Shape静态子图 | 适用 | 自定义算子在静态子图中通过DavinciModelKernel走V1路径，CustomTaskInfo正常管理VA |
| 离线场景 | 适用 | VA池管理不影响OM序列化，加载时动态预留 |
| 在线场景 | 适用 | ParseModelTaskDef检测路径一致 |

## 性能

### 模型编译时长

VA预留（~1ms）和PA绑定（~1ms）在DoTaskSink中执行，对optimizeStage1/2无影响。预计加载时长增加 < 5ms。

### OM大小和加载占用内存

VA池按需分配，不预留固定大小。PA按实际使用量分配。扩展段按需分配。

### 执行性能

执行时无VA池相关开销，刷新走ModelArgsManager增量H2D路径。**所有args地址合并在加载阶段完成**（按segment_id分组），执行阶段：
- segment_id=args_table_segment：合并后走原有args table H2D流程（零额外开销）
- 其他segment_id：使用预生成的H2D拷贝参数表（零额外开销）

## 接口设计

### VaPoolManager核心接口（重构后）

```cpp
class VaPoolManager {
 public:
  VaPoolManager() = default;
  ~VaPoolManager();
  
  // 初始化：预留初始VA空间
  Status Init(uint32_t device_id, size_t initial_pool_size);
  
  // 统一分配接口
  struct AllocationResult {
    void *va_ptr = nullptr;      // device地址
    void *host_addr = nullptr;   // host地址
    size_t size = 0;             // 分配的大小
    uint32_t segment_id = 0;     // 所属segment（用于外部合并地址）
  };
  Status Allocate(size_t size, AllocationResult &result);
  
  // 绑定所有segment的物理内存
  Status BindAllPhysicalMemory();
  
  // 释放资源
  void Release();
};
```

**删除的接口（重构移除）**：
- `GetDefaultSegInfo()` - 不暴露segment概念
- `GetSegDefaultUsedOffset()` - 不暴露segment偏移概念
- `GetBuiltInTotalLen()` - 不感知built_in vs custom_op
- `H2DExtendedSegments()` - H2D由外部负责
- `HasCustomOp()` - 不感知是否有custom_op
- `AllocationResult::segment_index` → 改为 `segment_id`，用于外部合并地址
- `AllocationResult::status` → 改为函数返回值Status

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，VaPoolManager接口重构 |
| 接口说明 | 是否需要补充资料说明 | 是，需说明segment_id用途和地址合并策略 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值 | 是 |
| 接口兼容 | 接口行为兼容性 | 是，Allocate行为不变，返回值调整 |
| 接口兼容 | 接口有无兼容性 | 是，删除接口需同步更新调用方 |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | 是，Init必须在Allocate前调用 |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 是，Init/Allocate失败返回错误码 |
| 接口约束 | 是否需要设计单独的测试用例 | 是，验证接口重构正确性 |

## 软件设计

### 关键数据结构

```cpp
struct VaPoolSegment {
  void *va_base = nullptr;
  size_t va_size = 0;
  size_t va_used_offset = 0;
  std::unique_ptr<uint8_t[]> host_args;
  uint8_t *host_args_ptr = nullptr;
  size_t host_args_size = 0;
  size_t host_used_offset = 0;
  void *physical_mem = nullptr;
  bool bound = false;
};

struct AllocationResult {
  void *va_ptr = nullptr;      // device地址
  void *host_addr = nullptr;   // host地址
  size_t size = 0;             // 分配的大小
  uint32_t segment_id = 0;     // 所属segment
};
```

**关键设计变更**：
- AllocationResult不再包含status字段，改为函数返回值
- segment_index → segment_id，语义更清晰（用于外部合并地址）

### 关键技术/算法

- **按需分配**：不再预留固定大小，按实际需求分配
- **segment_id管理**：Allocate返回segment_id，外部通过segment_id合并地址
- **自动扩展**：当前segment空间不足时自动扩展新segment
- **统一绑定**：BindAllPhysicalMemory绑定所有segment的已分配部分

### 流程设计

**加载阶段（完整流程）**：
1. ParseModelTaskDef检测 → VaPoolManager::Init
2. AllocModelArgs → **所有args（内置算子+自定义算子）从VaPoolManager申请**
3. **CustomTaskInfo::Distribute**：
   - 构造 KernelLauncher（SinkOpKernelLauncher持有task_info指针）
   - 构造 Context（AdditionalInput携带kernel_launcher_.get()）
   - 算子Execute → ctx->LaunchKernel → KernelLauncher::Launch → CustomTaskInfo::DoLaunchKernel
   - VaPoolManager::Allocate返回segment_id
   - ArgsIoAddrsUpdater::Init（Execute后，slot_descs_已填充）
4. Distribute后 → BindAllPhysicalMemory
5. **地址合并** → ModelArgsManager::MergeAddrsBySegmentId（所有args按segment_id分组）
6. **AppendCustomOpPartition** → 仅针对 args_table_segment_id 的自定义算子
7. **ReConstructH2DCopyParams** → 重新计算 args_table_segment 的 H2D 参数

**加载阶段（地址合并）**：
- Distribute完成后，ModelArgsManager收集所有args地址信息（内置算子+自定义算子）
- 每个地址包含：segment_id、host_addr、va_ptr、size
- 按segment_id分组，合并成连续H2D拷贝区间
- **判断自定义算子的 segment_id**：
  - segment_id == args_table_segment_id（与内置算子同一 segment）→ 需要 AppendCustomOpPartition，合并到 args table H2D 流程
  - segment_id != args_table_segment_id → 不需要 AppendCustomOpPartition，存入 extended_h2d_ranges_

**执行阶段（H2D）**：
- args_table_segment：使用 args_table_h2d_ranges_（内置算子+部分自定义算子合并），走原有 args table H2D 流程
- 其他 segment_id：使用 extended_h2d_ranges_，单独 H2D 拷贝
- 零额外开销（地址合并在加载阶段完成）

**ModelArgsManager地址合并流程**：

```
加载阶段（地址合并）:
  ModelArgsManager::MergeAddrsBySegmentId():
    ├─ 收集所有args地址信息（内置算子+自定义算子）
    │   - 每个地址包含：va_ptr, host_addr, size, segment_id
    ├─ 按segment_id分组
    │   std::map<uint32_t, std::vector<AddrInfo>> segment_groups
    ├─ 合并连续地址段（静态计算）
    │   for (auto &[seg_id, addrs] : segment_groups):
    │     - 按host_addr排序
    │     - 检查是否连续，合并成H2D拷贝区间
    ├─ 生成H2D拷贝参数表（按segment_id分类）
    │   if (seg_id == args_table_segment_id):  // 内置算子segment
    │     - 合并到args_table_h2d_ranges_（走原有流程）
    │     - **需要 AppendCustomOpPartition**（将这部分自定义算子加入 args table partition）
    │   else:
    │     - 存入extended_h2d_ranges_（单独拷贝）
    │     - **不需要 AppendCustomOpPartition**

执行阶段（H2D，零额外开销）:
  ModelArgsManager::UpdateForExecute():
    ├─ args_table H2D（segment_id=args_table_segment_id）
    │   └─ 使用args_table_h2d_ranges_（内置算子+部分自定义算子合并）
    │   └─ 走原有args table H2D流程
    ├─ 扩展段H2D（其他segment_id）
    │   └─ 使用extended_h2d_ranges_，单独H2D拷贝
    │   └─ for (auto &copy_range : extended_h2d_ranges_):
    │       - aclrtMemcpyAsync(va_base, size, host_addr, ...)
```

### 对子模块的修改

- **runtime/v1/graph/load/model_manager/va_pool_manager.h/.cc**：接口重构
- **runtime/v1/graph/load/model_manager/model_args_manager.h/.cc**：新增地址合并逻辑
- **runtime/v1/graph/load/model_manager/davinci_model.cc**：更新调用方式

### 错误处理

#### 系统错误

- aclrtReserveMemAddress失败 → 返回错误码，模型加载失败
- aclrtMallocPhysical失败 → 返回错误码，Release清理资源
- Allocate段满 → 自动扩展，扩展失败返回错误码

#### 接口错误

返回Status错误码：
- GRAPH_FAILED：VA预留失败
- GRAPH_PARAM_INVALID：参数非法
- OUT_OF_MEMORY：内存不足

## 安全检查

### 编码军规

遵循编码军规，资源生命周期为Graph级（DavinciModel持有，模型销毁时Release）

### 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| 是否涉及资源生命周期管理 | VaPoolManager为Graph级资源，DavinciModel持有 | 是 |
| 是否创建新线程 | 不涉及 | 否 |

## 兼容性检查

老OM在新版本下可执行：VaPoolManager为新增逻辑，不影响老OM加载流程（无custom op时不初始化）

**接口变更兼容性**：
- 删除接口（GetDefaultSegInfo、GetSegDefaultUsedOffset等）需同步更新所有调用方
- Allocate返回值变更（Status改为函数返回值）需同步更新调用方
- Init参数变更（删除built_in_total_len）需同步更新调用方

---

# 特性2：AnnotatedKernelArgs + LaunchKernel

## 整体介绍

AnnotatedKernelArgs内嵌地址槽描述，LaunchKernel封装VA分配、H2D、kernel launch三步。

## 功能需求

### 功能需求1：AnnotatedKernelArgs构造

#### 1. 介绍

算子通过可变参数构造AnnotatedKernelArgs，InputAddr/OutputAddr/WorkspaceAddr类型自动记录槽描述，其余类型追加数据。

#### 2. 输入

算子构造时的参数列表（InputAddr、OutputAddr、WorkspaceAddr、常量数据）

#### 3. 处理

```
算子构造:
  AnnotatedKernelArgs args(
    InputAddr{0, x->GetAddr()},    // 记录槽描述
    InputAddr{1, y->GetAddr()},
    OutputAddr{0, z->GetAddr()},
    n_                             // 追加数据
  );
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| buffer | AnnotatedKernelArgs::Impl | 线性byte buffer，存放所有参数 |
| slot_descs | AnnotatedKernelArgs::Impl | 地址槽描述表 |

#### 5. 算子伪码示例

```cpp
// Mode A 自定义算子示例（如 Add 算子）
class AddOp : public EagerExecuteOp {
 public:
  // 算子必须实现 Execute 方法
  graphStatus Execute(EagerOpExecutionContext *ctx) override {
    // 1. 获取输入输出 Tensor
    auto *x = ctx->GetInputTensor(0);  // 输入 x
    auto *y = ctx->GetInputTensor(1);  // 输入 y
    auto *z = ctx->GetOutputTensor(0); // 输出 z
    
    GE_ASSERT_NOTNULL(x);
    GE_ASSERT_NOTNULL(y);
    GE_ASSERT_NOTNULL(z);
    
    // 2. 获取 kernel 函数句柄和 block_dim
    aclrtFuncHandle func = GetKernelFunc();  // 算子注册的 kernel 函数
    uint32_t block_dim = CalcBlockDim(x->GetShape());  // 根据 shape 计算
    
    // 3. 构造 AnnotatedKernelArgs
    // InputAddr/OutputAddr 自动记录地址槽位置，框架执行时会自动刷新
    // 其他参数（如 alpha）直接追加到 args buffer
    AnnotatedKernelArgs args(
      InputAddr{0, x->GetAddr()},     // 输入0地址槽（框架自动刷新）
      InputAddr{1, y->GetAddr()},     // 输入1地址槽（框架自动刷新）
      OutputAddr{0, z->GetAddr()},    // 输出0地址槽（框架自动刷新）
      alpha_                          // 常量参数（追加到 buffer，不刷新）
    );
    
    // 4. 获取执行流
    rtStream stream = ctx->GetStream();
    
    // 5. 调用 LaunchKernel（框架封装 VA 分配、H2D、kernel launch）
    // cfg 参数传 nullptr（当前不使用）
    graphStatus ret = ctx->LaunchKernel(func, block_dim, args, nullptr, stream);
    if (ret != GRAPH_SUCCESS) {
      GELOGE(ret, "LaunchKernel failed");
      return ret;
    }
    
    return GRAPH_SUCCESS;
  }
  
 private:
  float alpha_ = 1.0f;  // 常量参数示例
  aclrtFuncHandle GetKernelFunc() { return kernel_func_; }
  uint32_t CalcBlockDim(const Shape &shape) { /* ... */ }
};
```

**关键点说明**：
1. **继承 EagerExecuteOp**：Mode A 算子只需继承此接口，不需要继承 ArgsUpdateSinkableOp
2. **地址槽声明**：通过 `InputAddr{io_index, addr}` / `OutputAddr{io_index, addr}` 声明地址槽
3. **常量参数追加**：非地址类型直接追加，框架不刷新（如 alpha_）
4. **框架自动刷新**：Execute 时框架捕获地址槽位置，执行时自动刷新最新地址
5. **零改造**：算子无需关心 VA 池、地址刷新等内部机制
6. **参数类型**：`func` 为 `aclrtFuncHandle`（前向声明），`stream` 为 `rtStream`（前向声明）
7. **cfg参数**：新增 `aclrtLaunchKernelCfg *cfg` 参数，当前传 nullptr

### 功能需求2：LaunchKernel调用

#### 1. 介绍

EagerOpExecutionContext新增LaunchKernel重载，接收AnnotatedKernelArgs。**通过SinkOpKernelLauncher基类封装Launch行为**：
- SinkOpKernelLauncher继承KernelLauncher基类
- SinkOpKernelLauncher持有CustomTaskInfo指针
- Context调用 launcher->Launch()，SinkOpKernelLauncher委托执行 CustomTaskInfo::DoLaunchKernel

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| func | 算子 | kernel函数句柄 |
| block_dim | 算子 | kernel block维度 |
| args | 算子 | AnnotatedKernelArgs实例 |
| Context AdditionalInputs | Distribute构造 | kDeviceAllocator, kStream, kLaunchSelfPtr, kLaunchFuncPtr |

#### 3. 处理

**完整交互流程（Distribute → Execute → LaunchKernel）**：

```
Distribute阶段:
  CustomTaskInfo::Distribute():
    ├─ 构造 kernel_launcher_ = make_unique<SinkOpKernelLauncher>(this)
    ├─ 构造 eager_context_holder_
    │   Inputs: [input tensors][output tensors]
    │   AdditionalInputs: {sink_only_allocator_, stream_, kernel_launcher_.get()}
    │   Outputs: [output tensors][ws_vec（AdditionalOutput）]
    ├─ 调用 eager_execute_op_ptr->Execute(eager_context)
    │

Execute阶段（算子内部）:
  算子Execute():
    ├─ 构造 AnnotatedKernelArgs(args...)
    ├─ stream = ctx->GetStream()
    ├─ ctx->LaunchKernel(func, block_dim, args, stream)
    │

LaunchKernel调用链（Context → KernelLauncher）:
  EagerOpExecutionContext::LaunchKernel(func, dim, args, cfg, stream):
    ├─ 从 Context 获取 KernelLauncher:
    │   - launcher = GetInputValue(kKernelLauncher)
    ├─ 提取 args.impl_->buffer 和 size
    ├─ 调用 launcher->Launch(func, dim, args, cfg, stream)
    │   → SinkOpKernelLauncher::Launch（虚函数）
    │   → CustomTaskInfo::DoLaunchKernel（非静态方法）

CustomTaskInfo::DoLaunchKernel（非静态方法）:
  ├─ VaPoolManager::Allocate(args_size)
  │   → kernel_args_host_.args_data = host_addr
  │   → kernel_args_host_.args_size = args_size
  │   → kernel_args_host_.placement = kPlacementHost
  │   → kernel_args_device_.args_data = va_ptr
  │   → kernel_args_device_.args_size = args_size
  │   → kernel_args_device_.placement = kPlacementDevice
  │   → segment_id_ = result.segment_id
  ├─ memcpy(host_addr, buf, args_size)
  ├─ SaveSlotDescs(args->GetSlotDescs())  // Mode A: 保存地址槽描述
  ├─ aclrtLaunchKernelV2(func, dim, va_ptr, args_size, cfg, stream)
  │   // cfg需要static_cast<aclrtLaunchKernelCfg*>转ACL类型
  └─ return GRAPH_SUCCESS
```

**CustomTaskInfo::DoLaunchKernel（非静态方法）参数**：

| 参数 | 类型 | 说明 |
|------|------|------|
| func_handle | aclrtFuncHandle | kernel函数句柄（前向声明void*） |
| num_blocks | uint32_t | kernel block维度 |
| cfg | aclrtLaunchKernelCfg* | kernel launch配置（前向声明void*） |
| args_data | const void* | args数据指针 |
| args_size | size_t | args数据大小 |
| stream | rtStream | 执行流（前向声明void*） |

**关键设计变更**：
- 参数类型从 `void*` 改为 `aclrtFuncHandle`/`rtStream`，语义更清晰
- 新增 `aclrtLaunchKernelCfg *cfg` 参数，与 aclrtLaunchKernelV2 接口一致
- cfg 需要调用时 `static_cast<aclrtLaunchKernelCfg*>` 转换为 ACL runtime 类型

**AdditionalOutput 携带的信息（Mode A/B统一）**：

| AdditionalOutputIndex | 值 | 用途 |
|----------------------|-----|------|
| kWorkSpace (0) | ws_vec | workspace地址vector |
| kKernelArgsHost (1) | kernel_args_host_ | KernelArgs(host侧，Mode A/B统一) |
| kKernelArgsDevice (2) | kernel_args_device_ | KernelArgs(device侧，Mode A/B统一) |

**关键说明**：
- **Mode A/B统一**：AdditionalOutput 都携带 KernelArgs（host + device）
- KernelArgs 结构体：args_data、args_size、placement、reserved[4]
- placement 区分 host/device：kPlacementHost / kPlacementDevice
- UpdateArgsContext 通过 AdditionalOutput 获取 KernelArgs，算子用 GetKernelArgs(Placement) 获取

## 非功能需求

### 可维护性

AnnotatedKernelArgs使用Pimpl设计，隐藏vector成员，保证ABI兼容。LaunchKernel封装底层细节，算子无需感知VA池。

### 可测试性

通过单元测试验证：
- AnnotatedKernelArgs构造（地址槽+数据）
- slot_descs提取正确性
- LaunchKernel调用路径

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态Shape | 适用 | 核心场景，LaunchKernel在Distribute中调用，rt model捕获VA |
| 动态Shape | 不适用 | 模式A不支持动态shape |
| 动态Shape静态子图 | 适用 | 静态子图中自定义算子正常使用LaunchKernel |
| 离线场景 | 适用 | AnnotatedKernelArgs不序列化到OM，加载时构造 |
| 在线场景 | 适用 | Execute调用路径一致 |

## 性能

### 模型编译时长

AnnotatedKernelArgs构造开销 ~μs级，LaunchKernel调用开销 ~μs级（VA分配），对加载时长影响 < 1ms

### 执行性能

静态路径下LaunchKernel不在执行时调用（已在Distribute中调用）。执行时无LaunchKernel相关开销。

## 接口设计

### AnnotatedKernelArgs接口

```cpp
namespace gert {
struct InputAddr     { size_t io_index; const void *addr; };
struct OutputAddr    { size_t io_index; const void *addr; };
struct WorkspaceAddr { size_t io_index; const void *addr; };

class AnnotatedKernelArgs {
 public:
  template <typename... Args>
  explicit AnnotatedKernelArgs(Args&&... args);
  
  ~AnnotatedKernelArgs();
  AnnotatedKernelArgs(AnnotatedKernelArgs &&) noexcept;
  AnnotatedKernelArgs &operator=(AnnotatedKernelArgs &&) noexcept;
  
  // 禁止拷贝
  AnnotatedKernelArgs(const AnnotatedKernelArgs &) = delete;
  AnnotatedKernelArgs &operator=(const AnnotatedKernelArgs &) = delete;
  
  const std::vector<ArgSlotDesc> &GetSlotDescs() const;
  const void* GetData() const;   // 获取args buffer数据指针
  size_t GetSize() const;        // 获取args buffer大小
};
}  // namespace gert
```

**新增公共接口说明**：
- `GetData()`: 返回 args buffer 数据指针，供 DoLaunchKernel 提取数据
- `GetSize()`: 返回 args buffer 大小，供 DoLaunchKernel 提取大小
- 不再直接访问 impl_ 私有成员，通过公共接口获取数据

### EagerOpExecutionContext新增接口

```cpp
// 类型定义（前向声明）
using aclrtFuncHandle = void *;
using aclrtLaunchKernelCfg = void;
using rtStream = void *;

class EagerOpExecutionContext : public ExtendedKernelContext {
 public:
  // 新增（Mode A）
  graphStatus LaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                            const AnnotatedKernelArgs &args,
                            aclrtLaunchKernelCfg *cfg, rtStream stream);
  
  // 新增（Mode B）
  graphStatus LaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                            const KernelArgs &args,
                            aclrtLaunchKernelCfg *cfg, rtStream stream);
};
```

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，AnnotatedKernelArgs为新增公共类 |
| 接口说明 | 是否需要补充资料说明 | 是，需提供迁移指南（aclrtKernelArgs → AnnotatedKernelArgs） |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值 | 是 |
| 接口兼容 | 接口行为兼容性 | 是，EagerExecuteOp已有子类零改造 |
| 接口兼容 | 接口有无兼容性 | 是，新接口在老版本编译失败（编译期可检测） |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | 是，LaunchKernel在静态路径下只能在Distribute中调用 |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 是，编译期报错（裸指针禁止） |
| 接口约束 | 是否需要设计单独的测试用例 | 是 |

## 软件设计

### 关键数据结构

```cpp
struct AnnotatedKernelArgs::Impl {
  enum class ArgSlotType { INPUT, OUTPUT, WORKSPACE };
  
  struct SlotDesc {
    ArgSlotType type;
    size_t io_index;
    size_t byte_offset;
  };
  
  std::vector<uint8_t> buffer;
  std::vector<SlotDesc> slot_descs;
};

// KernelArgs结构体（对外接口，用于Mode B）
struct KernelArgs {
  void *args_data;            ///< Pointer to argument data
  size_t args_size;           ///< Size of argument data in bytes
  Placement placement;        ///< Memory placement (host or device)
  uint64_t reserved[4];       ///< Reserved for future extension
  
  KernelArgs() : args_data(nullptr), args_size(0U), 
                 placement(Placement::kPlacementHost), reserved{} {}
};

// KernelLauncher 基类（新增）
class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;
  
  // Mode A: AnnotatedKernelArgs
  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                                  const AnnotatedKernelArgs &args,
                                  aclrtLaunchKernelCfg *cfg, rtStream stream) = 0;
  
  // Mode B: KernelArgs
  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                                  const KernelArgs &args,
                                  aclrtLaunchKernelCfg *cfg, rtStream stream) = 0;
};

// Placement枚举（新增）
enum class Placement {
  kPlacementHost = 0,
  kPlacementDevice = 1,
  kPlacementEnd,
};
```

### 关键技术/算法

- **Pimpl设计**：隐藏vector成员，ABI兼容
- **模板元编程**：可变参数构造，编译期类型检查（裸指针禁止、非平凡拷贝禁止）
- **friend访问**：EagerOpExecutionContext通过friend访问Impl，提取buffer和slot_descs
- **KernelLauncher封装**：SinkOpKernelLauncher继承KernelLauncher基类，虚函数封装Launch行为，委托执行CustomTaskInfo::DoLaunchKernel

### 流程设计

```
算子Execute:
  构造 AnnotatedKernelArgs(args...)
  → stream = ctx->GetStream()
  → ctx->LaunchKernel(func, dim, args, cfg, stream)
    → EagerOpExecutionContext::LaunchKernel
      → 从Additional Inputs获取 KernelLauncher 指针
      → 调用 launcher->Launch(func, dim, args, cfg, stream)
        → SinkOpKernelLauncher::Launch（虚函数）
          → task_info_->DoLaunchKernel(func, dim, cfg, args, stream)
            → VaPoolManager::Allocate(size)
            → memcpy(host_addr, buf, size)
            → aclrtLaunchKernelV2(func, dim, va_ptr, size, 
                                   static_cast<aclrtLaunchKernelCfg*>(cfg), stream)
            → SaveSlotDescs(args.impl_->slot_descs)
```

### 对子模块的修改

- **graph_metadef**：新增 annotated_kernel_args.h/cc
- **runtime/v1**：EagerOpExecutionContext新增LaunchKernel重载，CustomTaskInfo新增静态LaunchKernel方法

## 安全检查

### 编码军规

遵循编码军规，AnnotatedKernelArgs为栈对象，生命周期为单次Execute调用

### 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| 是否涉及资源生命周期管理 | 不涉及，栈对象 | 否 |
| 是否创建新线程 | 不涉及 | 否 |

---

# 特性3：CustomTaskInfo刷新信息注册

## 整体介绍

CustomTaskInfo在LaunchKernel后提取slot_descs，GetTaskArgsRefreshInfos构造刷新信息，直接计算args_host_addr/device_addr。

## 功能需求

### 功能需求1：ArgsIoAddrsUpdater初始化

#### 1. 介绍

CustomTaskInfo在Distribute中初始化ArgsIoAddrsUpdater，建立logical_mem_allocations与allocation_id的映射。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| logical_mem_allocations | DavinciModel | 模型逻辑内存分配表 |
| input/output/workspace逻辑地址 | CustomTaskInfo | 算子I/O地址列表 |

#### 3. 处理

```
CustomTaskInfo::Distribute:
  ArgsIoAddrsUpdater::Init(logical_mem_allocations, input_addrs, output_addrs, workspace_addrs, ...)
```

#### 4. 输出

allocation_id映射表（ArgsIoAddrsUpdater内部）

### 功能需求2：GetTaskArgsRefreshInfos

#### 1. 介绍

遍历slot_descs，构造TaskArgsRefreshInfo，直接计算args_host_addr和args_device_addr。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| slot_descs | CustomTaskInfo | 地址槽描述表 |
| host_args_addr_ | CustomTaskInfo | 算子args host基址 |
| device_args_addr_ | CustomTaskInfo | 算子args device基址（VA） |

#### 3. 处理

```
GetTaskArgsRefreshInfos:
  for (slot in slot_descs_):
    info.args_host_addr = host_args_addr_ + slot.byte_offset
    info.args_device_addr = device_args_addr_ + slot.byte_offset
    info.args_offset = slot.byte_offset
    映射 slot.type → allocation_id（通过ArgsIoAddrsUpdater）
```

#### 4. 输出

TaskArgsRefreshInfo列表

## 非功能需求

### 可维护性

CustomTaskInfo职责清晰：管理单算子args生命周期、提供刷新信息。ArgsIoAddrsUpdater复用现有工具。

### 可测试性

通过单元测试验证：
- ArgsIoAddrsUpdater映射正确性
- slot_descs提取正确性
- args_host_addr/device_addr计算正确性

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态Shape | 适用 | 核心场景，刷新信息注册后生效 |
| 动态Shape | 不适用 | 模式A不支持 |
| 动态Shape静态子图 | 适用 | 静态子图中刷新信息正常注册 |
| 离线场景 | 适用 | 不影响OM序列化 |
| 在线场景 | 适用 | 刷新注册路径一致 |

## 性能

### 模型编译时长

GetTaskArgsRefreshInfos开销 ~μs级，对加载时长影响 < 1ms

### 执行性能

刷新时直接使用args_host_addr/device_addr，无需段基址查找，零额外开销。

## 接口设计

### CustomTaskInfo新增接口

```cpp
class CustomTaskInfo : public TaskInfo {
 public:
  Status GetTaskArgsRefreshInfos(std::vector<TaskArgsRefreshInfo> &infos) override;
  bool IsModeA() const { return !slot_descs_.empty(); }
  
  // Mode A: AnnotatedKernelArgs
  ge::graphStatus DoLaunchKernel(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                                  gert::AnnotatedKernelArgs &args,
                                  gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream);
  
  // Mode B: KernelArgs
  ge::graphStatus DoLaunchKernel(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                                  const gert::KernelArgs &args,
                                  gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream);
  
 private:
  // 内部实现（Mode A/B共用）
  ge::graphStatus DoLaunchKernelImpl(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                                      const void *args_data, size_t args_size,
                                      gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream);
  
  ArgsIoAddrsUpdater args_io_addrs_updater_;
  std::vector<AnnotatedKernelArgs::Impl::SlotDesc> slot_descs_;
  KernelArgs kernel_args_host_;   // host侧KernelArgs
  KernelArgs kernel_args_device_; // device侧KernelArgs
  uint32_t segment_id_ = 0;
};
```

**关键设计变更**：
- DoLaunchKernel 有两个重载版本对应 Mode A (AnnotatedKernelArgs) 和 Mode B (KernelArgs)
- cfg 参数位置在 args 后面、stream 前面（与 aclrtLaunchKernelV2 一致）
- 内部实现 DoLaunchKernelImpl 被 Mode A/B 共用
- 文件重命名：custom_kernel_launcher.h/.cc → sink_op_kernel_launcher.h/.cc（与类名一致）

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，新增GetTaskArgsRefreshInfos重写 |
| 接口说明 | 是否需要补充资料说明 | 是，需说明刷新信息构造时机 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值 | 是 |
| 接口兼容 | 接口行为兼容性 | 是，TaskInfo已有虚函数，零影响 |
| 接口兼容 | 接口有无兼容性 | 是，编译期可见 |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | 是，Distribute后调用 |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 是，slot_descs为空返回空vector |
| 接口约束 | 是否需要设计单独的测试用例 | 是 |

## 软件设计

### 关键数据结构

TaskArgsRefreshInfo扩展（新增args_host_addr和args_device_addr）：

```cpp
struct TaskArgsRefreshInfo {
  uint32_t id;
  uint64_t offset;
  uint64_t io_index;
  uint64_t args_offset;
  ArgsPlacement placement;
  ArgsFormatPolicy args_format_policy;
  
  // 新增（Mode A）
  uint64_t args_host_addr = 0;     // host args精确地址
  uint64_t args_device_addr = 0;   // device args精确地址（VA）
  
  // 注：args_size字段已删除（未使用）
};
```

### 关键技术/算法

- **直接地址计算**：args_host_addr = host_args_addr_ + slot.byte_offset，无需段基址查找
- **ArgsIoAddrsUpdater复用**：allocation_id映射复用现有工具

### 流程设计

```
Distribute:
  ArgsIoAddrsUpdater::Init
  Execute → LaunchKernel → SaveSlotDescs
  
GetTaskArgsRefreshInfos:
  for (slot in slot_descs_):
    计算args_host_addr/device_addr
    映射allocation_id
    构造TaskArgsRefreshInfo
```

---

# 特性5：内置算子Args统一分配流程（架构补全）

## 整体介绍

本特性补全架构缺失：**有自定义算子时，所有args（内置算子+自定义算子）统一从VaPoolManager申请**；无自定义算子时保持原有流程。当前实现存在缺陷：内置算子args仍使用MallocDynamicMemory分配，导致地址合并策略无法正确执行。

## 功能需求

### 功能需求1：ParseModelTaskDef检测自定义算子

#### 1. 介绍

在ParseModelTaskDef遍历task时检测是否有MODEL_TASK_CUSTOM_KERNEL类型，返回has_custom_op标志。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| model_task_def | Init参数 | 模型task定义列表 |

#### 3. 处理

```cpp
Status ModelArgsManager::ParseModelTaskDef(...) {
  // 新增：检测是否有自定义算子
  has_custom_op_ = false;
  custom_op_estimate_size_ = 0;
  
  for (size_t i = 0; i < task_size; ++i) {
    if (task_def.type() == MODEL_TASK_CUSTOM_KERNEL) {
      has_custom_op_ = true;
      custom_op_estimate_size_ += 4UL * 1024UL;  // 预估每个算子4KB
    }
  }
  // 原有逻辑...
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| has_custom_op_ | ModelArgsManager成员 | 标识是否有自定义算子 |
| custom_op_estimate_size_ | ModelArgsManager成员 | 预估自定义算子args大小 |

### 功能需求2：Init中初始化VaPoolManager

#### 1. 介绍

ModelArgsManager::InitTaskInfoV2在有自定义算子时，计算built_in_args_total_len并初始化VaPoolManager。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| has_custom_op_ | ParseModelTaskDef返回 | 是否有自定义算子 |
| planned_model_args_layout_result | ModelArgsLayoutPlanner | args布局规划结果 |

#### 3. 处理

```cpp
Status ModelArgsManager::InitTaskInfoV2(...) {
  // ... ParseModelTaskDef, ModelArgsLayoutPlanner ...
  
  if (has_custom_op_) {
    size_t built_in_args_total_len = 0;
    for (pli, pai in layout) {
      built_in_args_total_len += layout.placements_to_partitions_to_len[pli][pai];
    }
    size_t initial_pool_size = built_in_args_total_len + custom_op_estimate_size_ + 4MB;
    davinci_model_->GetVaPoolManager().Init(device_id, initial_pool_size);
  }
  
  AllocModelArgs(...);  // 根据has_custom_op_选择分配方式
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| VaPoolManager | DavinciModel | 已初始化，包含内置+自定义args空间 |

### 功能需求3：AllocModelArgs分配方式选择

#### 1. 介绍

AllocModelArgs根据has_custom_op_选择分配方式：有自定义算子时从VaPoolManager申请，无自定义算子时使用MallocDynamicMemory。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| has_custom_op_ | ModelArgsManager成员 | 是否有自定义算子 |
| layout | ModelArgsLayoutPlannedResult | args布局规划结果 |

#### 3. 处理

```cpp
Status ModelArgsManager::AllocModelArgs(...) {
  for (pli in ArgsPlacement::kEnd) {
    // 计算len...
    
    // host allocation（不变）
    placed_model_args.model_args_host_addr = MakeUnique<uint8_t[]>(len);
    
    // device allocation（新增分支）
    if (has_custom_op_ && pli == kArgsPlacementHbm) {
      // 从VaPoolManager申请
      AllocationResult va_result;
      va_pool.Allocate(len, va_result);
      placed_model_args.model_args_device_addr = va_result.va_ptr;
      
      // 记录args_table_segment_id
      if (args_table_segment_id_ == 0) {
        args_table_segment_id_ = va_result.segment_id;
      }
    } else {
      // 原有流程：MallocDynamicMemory
      model_args_device_addr = MallocDynamicMemory(len, memory_type);
      placed_model_args.model_args_device_addr = model_args_device_addr;
    }
  }
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| model_args | ModelArgsManager | args元数据 |
| args_table_segment_id_ | ModelArgsManager成员 | 内置算子args的segment_id |

### 功能需求4：无自定义算子兼容性

#### 1. 介绍

无自定义算子时，保持原有流程不变：VaPoolManager不初始化，AllocModelArgs使用MallocDynamicMemory。

#### 2. 输入

has_custom_op_ = false

#### 3. 处理

```cpp
if (!has_custom_op_) {
  // 原有流程：MallocDynamicMemory
  model_args_device_addr = MallocDynamicMemory(len, memory_type);
}
```

#### 4. 输出

加载流程与原版本一致，无VaPoolManager初始化开销。

## 非功能需求

### 可维护性

分配方式选择逻辑集中在AllocModelArgs一处，通过has_custom_op_标志控制分支。

### 可测试性

验证两种分支：
- 有自定义算子：AllocModelArgs从VaPoolManager申请
- 无自定义算子：AllocModelArgs使用MallocDynamicMemory

### 兼容性

无自定义算子的老OM加载流程不变。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态Shape | 适用 | 核心场景 |
| 动态Shape | 不适用 | 模式A不支持动态shape |
| 动态Shape静态子图 | 适用 | 静态子图中有自定义算子时统一分配 |
| 离线场景 | 适用 | 不影响OM序列化 |
| 在线场景 | 适用 | Init流程一致 |

## 性能

### 模型编译时长

VaPoolManager::Init ~1ms，分支判断 ~μs级，预计增加 <2ms。

### 执行性能

加载阶段已分配完成，执行时无分配相关开销。

## 接口设计

### ModelArgsManager新增成员

```cpp
bool has_custom_op_ = false;
size_t custom_op_estimate_size_ = 0;
uint32_t args_table_segment_id_ = 0;
```

## 软件设计

### 流程设计

```
ModelArgsManager::InitTaskInfoV2:
  ├─ ParseModelTaskDef → has_custom_op_, custom_op_estimate_size_
  ├─ ModelArgsLayoutPlanner → built_in_args_total_len
  ├─ if (has_custom_op_):
  │   ├─ VaPoolManager::Init(device_id, pool_size)
  │   └─ AllocModelArgs → VaPoolManager::Allocate
  │       └─ args_table_segment_id_ = result.segment_id
  ├─ else:
  │   └─ AllocModelArgs → MallocDynamicMemory
  └─ task_info->Init

CustomTaskInfo::DoLaunchKernel:
  ├─ VaPoolManager::Allocate(args_size)
  ├─ segment_id_ = result.segment_id
  └─ ...

DistributeTask:
  ├─ BindAllPhysicalMemory
  ├─ RegisterCustomOpRefreshInfos
  └─ ...
```

## 验收标准

1. **功能验收**：
   - ParseModelTaskDef正确检测MODEL_TASK_CUSTOM_KERNEL
   - 有自定义算子：AllocModelArgs从VaPoolManager申请
   - 无自定义算子：AllocModelArgs使用MallocDynamicMemory
   - args_table_segment_id_正确获取

2. **兼容性验收**：
   - 无自定义算子的老OM加载流程不变

---

# 特性6：ModelArgsManager刷新集成

## 整体介绍

ModelArgsManager在Distribute后注册自定义算子刷新信息，追加kTriggerByCustomOp分区，重构H2D范围。

## 功能需求

### 功能需求1：RegisterCustomOpRefreshInfos

#### 1. 介绍

遍历task_list，dynamic_cast识别CustomTaskInfo，调用GetTaskArgsRefreshInfos并注册到allocation_ids_to_model_args_refresh_infos_addr_all。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| task_list | ModelArgsManager | 所有task列表 |
| CustomTaskInfo | dynamic_cast | 模式A算子 |

#### 3. 处理

```
RegisterCustomOpRefreshInfos:
  for (task_info in task_list):
    custom_task_info = dynamic_cast<CustomTaskInfo*>(task_info)
    if (custom_task_info && custom_task_info->IsModeA()):
      infos = custom_task_info->GetTaskArgsRefreshInfos()
      for (info in infos):
        model_info.host_args_addr = ValueToPtr(info.args_host_addr)
        model_info.device_args_addr = info.args_device_addr
        allocation_ids_to_model_args_refresh_infos_addr_all[model_info.id].push_back(model_info)
```

#### 4. 输出

刷新映射注册完成

### 功能需求2：AppendCustomOpPartition（仅针对 args_table_segment_id 的自定义算子）

#### 1. 介绍

地址合并后，判断自定义算子的 segment_id。**只有与内置算子同一 segment_id 的自定义算子才需要 AppendCustomOpPartition**，将其合并到 args table H2D 流程。不在 args_table_segment_id 的自定义算子不需要此流程，使用单独的 extended_h2d_ranges_ 保存。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| built_in_args_end_offset | model_args_partitions计算 | 内置算子args结束位置（custom args起始偏移） |
| custom_op_len | IntegrateCustomOpArgs计算 | args_table_segment内自定义算子总大小 |
| args_table_segment_id | ModelArgsManager | 内置算子所在的 segment_id |

#### 3. 处理

```
AppendCustomOpPartition（仅针对 args_table_segment_id 的自定义算子）:
  ├─ 判断：遍历所有自定义算子地址信息
  │   for (auto &addr : custom_op_addrs):
  │     if (addr.segment_id == args_table_segment_id):
  │       - 需要 AppendCustomOpPartition
  │       - 记录这部分自定义算子的总大小
  │     else:
  │       - 不需要 AppendCustomOpPartition
  │       - 加入 extended_h2d_ranges_（单独 H2D）
  ├─ 计算 partition 参数：
  │   partition_type = kTriggerByCustomOp
  │   offset = args_table_segment 内自定义算子起始偏移
  │   len = args_table_segment 内自定义算子总大小
  ├─ 追加 partition：
  │   model_args_[idx_hbm].model_args_partitions.push_back(partition)
  │   model_args_len_[idx_hbm] += custom_op_len_in_args_table_segment
```

#### 4. 输出

model_args_partitions更新，model_args_len_扩展

### 功能需求3：ReConstructH2DCopyParams

#### 1. 介绍

重新计算H2D范围，**仅针对 args_table_segment_id 的自定义算子**（已通过 AppendCustomOpPartition 合并）。不在 args_table_segment_id 的自定义算子使用 extended_h2d_ranges_ 单独保存，不走此流程。

#### 2. 输入

model_args_partitions（包含 kTriggerByCustomOp，仅 args_table_segment_id 的自定义算子）

#### 3. 处理

```
ReConstructH2DCopyParams（仅 args_table_segment_id 的自定义算子）:
  ├─ args_table_segment 的 H2D 参数：
  │   for (policy in update_policies_to_model_data_):
  │     重新调用 ConstructH2DCopyParams
  │     update_policies_to_model_data_[policy].h2d_copy_datas[idx_hbm] = cp_arg
  ├─ 其他 segment_id 的 H2D 参数：
  │   已在 MergeAddrsBySegmentId 中生成 extended_h2d_ranges_
  │   不走此流程
```

#### 4. 输出

H2D范围扩展，包含 args_table_segment_id 的自定义算子部分（内置算子+部分自定义算子合并）

## 非功能需求

### 可维护性

刷新注册流程清晰：遍历CustomTaskInfo → 获取刷新信息 → 注册到统一数据结构。

### 可测试性

通过单元测试验证：
- RegisterCustomOpRefreshInfos注册正确性
- AppendCustomOpPartition分区追加正确性
- ReConstructH2DCopyParams H2D范围正确性

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态Shape | 适用 | 核心场景，刷新集成后生效 |
| 动态Shape | 不适用 | 模式A不支持 |
| 动态Shape静态子图 | 适用 | 静态子图中刷新集成正常 |
| 离线场景 | 适用 | 不影响OM序列化 |
| 在线场景 | 适用 | 刷新集成路径一致 |

## 性能

### 模型编译时长

RegisterCustomOpRefreshInfos开销 ~μs级（遍历task_list），对加载时长影响 < 1ms

### 执行性能

刷新时遍历allocation_ids_to_model_args_refresh_infos_addr_all，包含自定义算子，零额外开销。H2D一次拷贝段1（内置算子+自定义算子）。

## 接口设计

### ModelArgsManager新增接口

```cpp
class ModelArgsManager {
 public:
  Status RegisterCustomOpRefreshInfos();
  Status AppendCustomOpPartition(size_t built_in_args_end_offset, size_t custom_op_len);
  Status ReConstructH2DCopyParams();
  Status IntegrateCustomOpArgs();  // 封装集成逻辑
};
```

### UpdateTriggerType新增枚举

```cpp
enum class UpdateTriggerType : int32_t {
  kNoNeedUpdate,
  kTriggerByFm,
  kTriggerByFmAndIo,
  KTriggerByHostInput,
  kTriggerByCustomOp,  // 新增
  kEnd
};
```

## 软件设计

### 关键数据结构

ModelArgsRefreshInfo（刷新核心字段）：

```cpp
struct ModelArgsRefreshInfo {
  uint32_t id;
  uint64_t offset;
  void *host_args_addr;
  uint64_t device_args_addr;
};
```

### 流程设计

```
DavinciModel::DistributeTask后:
  args_manager_.IntegrateCustomOpArgs()
    ├─ 遍历task_list，区分same/different segment
    ├─ VerifySameSegmentCustomArgsContinuity（验证同segment连续性）
    ├─ AppendCustomOpPartition(built_in_args_end_offset, custom_op_len)
    ├─ ReConstructH2DCopyParams()
    ├─ RegisterCustomOpRefreshInfos()
    ├─ BindAllPhysicalMemory()
    └─ UpdateDifferentSegmentCustomArgsAddresses（不同segment地址更新）
```

**IntegrateCustomOpArgs()封装说明**：
- **封装目标**：将DavinciModel中60行集成代码简化为1行调用
- **参数语义**：`built_in_args_end_offset` 表示内置算子args结束位置（custom args起始偏移），比 `built_in_len` 更准确（内置args不一定从0开始）
- **职责归属**：所有args集成逻辑归属ModelArgsManager，DavinciModel只需调用单一接口

### 对子模块的修改

- **runtime/v1/graph/load/model_manager**：ModelArgsManager新增3个方法
- **runtime/v1/graph/load/model_manager/davinci_model.cc**：DistributeTask后新增集成调用

---

# DT设计

## 测试边界

**测试入口**：
- VaPoolManager：单元测试框架，模拟aclrt API
- AnnotatedKernelArgs：单元测试框架，验证构造和slot_descs提取
- CustomTaskInfo：集成测试，完整加载流程
- ModelArgsManager：集成测试，刷新注册和H2D

**测试出口**：
- VA预留成功/失败场景校验
- Allocate返回值正确性校验（va_ptr, host_addr, size, segment_id）
- segment_id正确性校验
- slot_descs提取正确性校验
- args_host_addr/device_addr计算正确性校验
- 刷新注册正确性校验
- H2D范围正确性校验（按segment_id合并）

**打桩模块**：
- aclrtReserveMemAddress/aclrtMallocPhysical/aclrtMapMem
- aclrtLaunchKernelWithConfig

## 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | VaPoolManager Init | Mock aclrtReserveMemAddress，验证初始化 | UT |
| 功能 | VaPoolManager Allocate | 验证返回值（va_ptr, host_addr, size, segment_id） | UT |
| 功能 | VaPoolManager Allocate边界 | segment满→自动扩展 | UT |
| 功能 | VaPoolManager BindAllPhysicalMemory | 验证绑定所有segment | UT |
| 功能 | AnnotatedKernelArgs构造 | 验证buffer和slot_descs | UT |
| 功能 | CustomTaskInfo刷新信息获取 | 完整加载流程，验证刷新信息 | ST |
| 功能 | ModelArgsManager地址合并 | 加载阶段按segment_id合并所有args地址 | ST |
| 功能 | AppendCustomOpPartition判断 | 验证仅针对 args_table_segment_id 的自定义算子 | ST |
| 功能 | H2D流程正确性 | args_table走原有流程，扩展段单独拷贝 | ST |
| 性能 | 加载时长 | 对比有无自定义算子的加载时长 | ST |
| 性能 | 执行刷新性能 | 对比刷新开销 | ST |
| 兼容性 | 老OM在新版本执行 | 加载阶段2.1算子的OM | ST |
| 特性交叉 | 静态子图 | 动态shape模型中静态子图自定义算子 | ST |

### 新增 UT 测试用例（VaPoolManager 重构）

```cpp
// VaPoolManager 重构相关测试
TEST(VaPoolManagerTest, Init_Success) {
  VaPoolManager mgr;
  EXPECT_EQ(mgr.Init(0, 4UL * 1024UL * 1024UL), SUCCESS);
}

TEST(VaPoolManagerTest, Allocate_ReturnSegmentId) {
  VaPoolManager mgr;
  mgr.Init(0, 4UL * 1024UL * 1024UL);
  
  AllocationResult result;
  EXPECT_EQ(mgr.Allocate(1024, result), SUCCESS);
  EXPECT_NE(result.va_ptr, nullptr);
  EXPECT_NE(result.host_addr, nullptr);
  EXPECT_EQ(result.size, 1024);
  EXPECT_EQ(result.segment_id, 0);  // 第一个segment
}

TEST(VaPoolManagerTest, Allocate_ExpandNewSegment) {
  VaPoolManager mgr;
  mgr.Init(0, 1024);  // 小初始大小
  
  AllocationResult result1;
  mgr.Allocate(1024, result1);
  EXPECT_EQ(result1.segment_id, 0);
  
  AllocationResult result2;
  mgr.Allocate(1024, result2);  // 触发扩展
  EXPECT_EQ(result2.segment_id, 1);  // 新segment
}

TEST(VaPoolManagerTest, BindAllPhysicalMemory_AllSegments) {
  VaPoolManager mgr;
  mgr.Init(0, 1024);
  
  AllocationResult result1, result2;
  mgr.Allocate(512, result1);
  mgr.Allocate(1024, result2);  // 触发扩展
  
  EXPECT_EQ(mgr.BindAllPhysicalMemory(), SUCCESS);
}
```

## 测试框架设计

当前测试框架满足要求，需更新 va_pool_manager_unittest.cc 以适配接口重构。

---

# 验收标准

1. **功能验收**：
   - VaPoolManager Init/Allocate/BindAllPhysicalMemory功能完整
   - Allocate返回值正确（va_ptr, host_addr, size, segment_id）
   - segment_id正确性验证（同一segment连续分配，新segment自动扩展）
   - AnnotatedKernelArgs构造正确，slot_descs提取正确
   - CustomTaskInfo刷新信息获取正确
   - ModelArgsManager加载阶段地址合并正确（所有args按segment_id分组）
   - **AppendCustomOpPartition判断正确**：仅针对 args_table_segment_id 的自定义算子
   - 同一segment_id的地址合并后，H2D流程正确（args_table走原有流程，扩展段单独拷贝）
   - 静态shape自定义算子执行正确，地址刷新生效

2. **接口重构验收**：
   - 删除接口同步更新所有调用方
   - Allocate返回值变更正确适配
   - Init参数变更正确适配

3. **性能验收**：
   - 加载时长增加 < 5ms（地址合并开销 ~μs级）
   - 执行刷新开销与内置算子一致（零额外查找）
   - 地址合并开销 ~μs级

4. **兼容性验收**：
   - 老OM（阶段2.1算子）在新版本可执行
   - 无自定义算子的模型加载流程不变

5. **代码质量验收**：
   - 遵循编码军规
   - 单元测试覆盖率 > 80%
   - 集成测试通过率 100%

---

# 设计文档检查结果

## VaPoolManager 重构检查

- [x] **跨特性交叉影响**：已按 cross_feature_check.md 逐场景分析，方案涉及 runtime/v1/，已检查静态Shape、动态Shape静态子图、离线场景、在线场景，方案与现有刷新机制兼容，不影响RT2动态shape执行流程。
  - 静态Shape：核心场景，VaPoolManager 功能单一化，按 segment_id 合并地址后批量 H2D
  - 动态Shape静态子图：自定义算子在静态子图中正常使用 VaPoolManager
  - 离线场景：VaPoolManager 不影响 OM 序列化
  - 在线场景：加载流程一致

- [x] **关键特性设计原则**：已加载 memory-constraints.md，方案遵循执行热路径零分配原则，VA池管理职责单一化，H2D由ModelArgsManager按segment_id合并后统一处理，无突破已有设计原则。

## 接口变更影响分析

- [x] **接口兼容性**：删除接口需同步更新所有调用方（DavinciModel、ModelArgsManager、CustomTaskInfo、UT测试）
- [x] **生命周期管理**：VaPoolManager 为 Graph 级资源，DavinciModel 持有，模型销毁时 Release
- [x] **segment_id用途**：用于 ModelArgsManager 合并地址，同一 segment 的地址合并成连续段后批量 H2D

---

# 代码实现状态

## 实现完成时间

**开始时间**：2026-05-07  
**完成时间**：2026-05-07  
**实现耗时**：1天

## 核心Commits记录

| Commit | 内容 | 文件数 |
|--------|------|--------|
| 86872ce23 | feat: add AnnotatedKernelArgs for address slot annotation | 新增AnnotatedKernelArgs数据结构 |
| 749f0ba55 | build: add VaPoolManager and AnnotatedKernelArgs to CMakeLists | 构建系统集成 |
| 95a901c1b | feat: implement custom op args refresh mode A (zero-overhead dynamic params) | **核心实现：VaPoolManager + CustomTaskInfo扩展 + ModelArgsManager集成** |
| 4fddf9330 | docs: add cross-feature analysis for custom op args refresh mode A | 跨特性分析文档 |
| 84b80f13d | fix: skip SaveSlotDescs for Mode B in LaunchKernel | Mode A/B逻辑分离 |

**总计**：5个核心commits

## 实现模块清单

| 模块 | 实现文件 | 状态 |
|------|---------|------|
| VaPoolManager | runtime/v1/graph/load/model_manager/va_pool_manager.h/.cc | ✅ 已实现 |
| AnnotatedKernelArgs | inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.h<br/>graph_metadef/exe_graph/runtime/annotated_kernel_args_impl.h/.cc | ✅ 已实现 |
| LaunchKernel封装 | graph_metadef/exe_graph/runtime/eager_op_execution_context.h/.cc | ✅ 已实现 |
| CustomTaskInfo扩展 | runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h/.cc | ✅ 已实现 |
| ModelArgsManager集成 | runtime/v1/graph/load/model_manager/model_args_manager.h/.cc | ✅ 已实现 |
| DavinciModel集成 | runtime/v1/graph/load/model_manager/davinci_model.cc | ✅ 已实现 |

---

# 与Mode B关系说明

## 两模式对比

| 维度 | Mode A | Mode B |
|------|--------|--------|
| 名称 | AnnotatedKernelArgs自动刷新 | ArgsUpdateSinkableOp算子控制刷新 |
| 适用场景 | args表结构与I/O地址布局一致 | args表结构复杂（如HCCL算子） |
| 算子改造 | 零改造，只需使用AnnotatedKernelArgs构造args | 需实现ArgsUpdateSinkableOp接口 |
| 刷新机制 | 框架自动刷新I/O地址槽 | 算子自主刷新args内容 |
| 灵活性 | 固定I/O地址刷新 | 可刷新任意args内容 |
| 实现时间 | 阶段1（已完成） | 阶段2（已完成） |

## 两模式互斥

**设计原则**：一个算子只能支持一种模式，不可同时支持Mode A和Mode B。

**判断逻辑**：
```cpp
// CustomTaskInfo::LaunchKernel中的判断
if (args_update_op_ == nullptr) {
  // Mode A: SaveSlotDescs
  SaveSlotDescs(args->GetSlotDescs());
} else {
  // Mode B: Skip SaveSlotDescs, fill AdditionalInput placeholders
}
```

**优先级**：框架优先判断Mode B（args_update_op_ != nullptr），Mode A为fallback。

## 前置依赖关系

```
Mode A（阶段1） → 基础设施（VA池、ArgsIoAddrsUpdater）
     ↓
Mode B（阶段2） → 在Mode A基础上叠加算子控制能力
```

**Mode A为Mode B提供的基础**：
- VaPoolManager VA池管理（共享）
- ArgsIoAddrsUpdater地址映射（共享）
- ModelArgsManager刷新机制（共享）
- LaunchKernel静态回调（共享）

---

# 代码检视修正记录（2026-05-09）

## 检视方法

对比设计文档（本文档）与代码实现，逐模块检查：
1. VaPoolManager接口一致性
2. AnnotatedKernelArgs数据结构一致性
3. LaunchKernel封装完整性
4. CustomTaskInfo扩展正确性
5. ModelArgsManager集成一致性

## 检视结论

**完整性评分**：100分

| 模块 | 检视结果 | 偏差 |
|------|---------|------|
| VaPoolManager | ✅ 完全一致 | 无 |
| AnnotatedKernelArgs | ✅ 完全一致 | 无 |
| LaunchKernel封装 | ✅ 完全一致 | 无 |
| CustomTaskInfo扩展 | ✅ 完全一致 | 无 |
| ModelArgsManager集成 | ✅ 完全一致 | 无 |

**发现的问题**：无偏差，无遗漏

**Mode A核心代码检视结论**：
- 所有设计要点已完整实现 ✅
- 代码与设计文档完全一致 ✅
- 无需修正 ✅

## Mode A/B集成检视

**CustomTaskInfo::LaunchKernel中的Mode A/B分支检查**：

| 检查项 | 代码实现 | 状态 |
|--------|---------|------|
| Mode A判断条件 | `args_update_op_ == nullptr` | ✅ 正确 |
| Mode A逻辑 | SaveSlotDescs(args->GetSlotDescs()) | ✅ 正确 |
| Mode B判断条件 | `args_update_op_ != nullptr` | ✅ 正确 |
| Mode B逻辑 | 跳过SaveSlotDescs + 填充AdditionalInput占位 | ✅ 正确 |
| 两模式互斥 | 通过args_update_op_标志区分 | ✅ 正确 |

**LaunchKernel重载检查**：

| 检查项 | 代码实现 | 状态 |
|--------|---------|------|
| Mode A重载 | `LaunchKernel(func, block_dim, const AnnotatedKernelArgs &args, cfg, stream)` | ✅ 正确 |
| Mode B重载 | `LaunchKernel(func, block_dim, const KernelArgs &args, cfg, stream)` | ✅ 正确 |
| 参数类型区分 | AnnotatedKernelArgs vs KernelArgs | ✅ 正确 |
| cfg参数位置 | 在args后面、stream前面 | ✅ 正确 |

**KernelArgs结构体检查**：

| 检查项 | 代码实现 | 状态 |
|--------|---------|------|
| args_buf→args_data | 字段命名正确 | ✅ 正确 |
| reserved[4] | uint64_t数组，32字节保留空间 | ✅ 正确 |
| 构造函数 | 初始化列表：args_data(nullptr), args_size(0U), placement(kPlacementHost), reserved{} | ✅ 正确 |
| Placement枚举 | kPlacementHost/kPlacementDevice | ✅ 正确 |

---

**检视日期**：2026-05-09  
**检视人**：Agent + 用户  
**检视结论**：Mode A设计文档完整，代码实现正确，无需更新文档内容

---

# VaPoolManager 重构记录（2026-05-13）

## 重构动机

**原设计问题**：
1. 暴露过多内部概念（default segment、built_in_total_len、extended segment）
2. H2D职责不清（VaPoolManager负责H2DExtendedSegments，但段1 H2D由ModelArgsManager负责）
3. Init需要built_in_total_len参数，外部需要感知内置算子args大小

**重构目标**：
- **功能单一**：VaPoolManager只负责地址分配
- **所有segment地位相同**：不区分default/extended
- **外部不感知内部概念**：删除所有暴露segment概念的接口
- **H2D由外部负责**：ModelArgsManager按segment_id合并地址后统一H2D

## 接口变更清单

| 变更类型 | 原接口 | 新接口 | 说明 |
|----------|--------|--------|------|
| 删除 | `GetDefaultSegInfo()` | - | 不暴露segment概念 |
| 删除 | `GetSegDefaultUsedOffset()` | - | 不暴露segment偏移概念 |
| 删除 | `GetBuiltInTotalLen()` | - | 不感知built_in vs custom_op |
| 删除 | `H2DExtendedSegments()` | - | H2D由外部负责 |
| 删除 | `HasCustomOp()` | - | 不感知是否有custom_op |
| 修改 | `Init(device_id, built_in_total_len, initial_pool_size)` | `Init(device_id, initial_pool_size)` | 删除built_in_total_len参数 |
| 修改 | `AllocationResult Allocate(size)` | `Status Allocate(size, AllocationResult &result)` | 改为函数返回值Status |
| 修改 | `AllocationResult{va_ptr, host_addr, segment_index, status}` | `AllocationResult{va_ptr, host_addr, size, segment_id}` | 删除status，新增size，改名segment_id |

## 调用方更新清单

| 调用方 | 文件 | 更新内容 |
|--------|------|----------|
| DavinciModel | `davinci_model.cc` | Init参数变更，删除GetBuiltInTotalLen/GetSegDefaultUsedOffset调用 |
| ModelArgsManager | `model_args_manager.cc` | 删除H2DExtendedSegments调用，新增地址合并逻辑 |
| CustomTaskInfo | `custom_task_info.cc` | Allocate调用方式变更 |
| UT测试 | `va_pool_manager_unittest.cc` | 更新测试用例适配接口变更 |

## 新增逻辑

### ModelArgsManager地址合并

```cpp
class ModelArgsManager {
  // 新增：收集所有args地址信息
  std::vector<AddrInfo> allocated_addrs_;
  
  struct AddrInfo {
    void *va_ptr;
    void *host_addr;
    size_t size;
    uint32_t segment_id;
  };
  
  // 新增：按segment_id合并地址
  void MergeAddrsBySegmentId() {
    std::map<uint32_t, std::vector<AddrInfo>> segment_groups;
    for (auto &addr : allocated_addrs_) {
      segment_groups[addr.segment_id].push_back(addr);
    }
    // 合并成连续段后H2D
  }
};
```

---

**文档版本**：v1.5（含LaunchKernel双模式重载、文件重命名、公共接口）  
**创建日期**：2026-05-07  
**更新日期**：2026-05-16（DoLaunchKernel双模式重载；cfg参数位置修正；文件重命名custom_kernel_launcher→sink_op_kernel_launcher；AnnotatedKernelArgs新增GetData()/GetSize()公共接口）

---

# LaunchKernel 重构记录（2026-05-16）

## 重构动机

**原设计问题**：
1. DoLaunchKernel 只有一个版本，没有区分 Mode A/B 重载
2. cfg 参数位置错误：在 args 前面，应该放在 stream 前面（与 aclrtLaunchKernelV2 一致）
3. 文件名 custom_kernel_launcher.h/.cc 与类名 SinkOpKernelLauncher 不一致
4. 直接访问 AnnotatedKernelArgs.impl_ 私有成员

**重构目标**：
- DoLaunchKernel 有两个重载版本对应 Mode A (AnnotatedKernelArgs) 和 Mode B (KernelArgs)
- cfg 参数位置：`func, dim, args, cfg, stream`（cfg 在 args 后、stream 前）
- 文件重命名与类名一致：sink_op_kernel_launcher.h/.cc
- 通过公共接口 GetData()/GetSize() 获取 args buffer 数据

## 接口变更清单

| 变更类型 | 原接口 | 新接口 | 说明 |
|----------|--------|--------|------|
| 新增 | - | `DoLaunchKernel(func, dim, AnnotatedKernelArgs, cfg, stream)` | Mode A重载 |
| 新增 | - | `DoLaunchKernel(func, dim, KernelArgs, cfg, stream)` | Mode B重载 |
| 删除 | `DoLaunchKernel(func, dim, cfg, args_data, args_size, stream)` | - | 单一版本改为双重载 |
| 新增 | - | `AnnotatedKernelArgs::GetData()` | 公共接口获取数据指针 |
| 新增 | - | `AnnotatedKernelArgs::GetSize()` | 公共接口获取数据大小 |
| 重命名 | custom_kernel_launcher.h/.cc | sink_op_kernel_launcher.h/.cc | 文件名与类名一致 |

## 调用流程

```
Mode A:
  ctx->LaunchKernel(func, dim, AnnotatedKernelArgs, cfg, stream)
    → SinkOpKernelLauncher::Launch(func, dim, args, cfg, stream)
      → CustomTaskInfo::DoLaunchKernel(func, dim, args, cfg, stream)  // Mode A重载
        → args.GetSlotDescs() 保存地址槽
        → args.GetData() / args.GetSize() 提取数据
        → DoLaunchKernelImpl(func, dim, data, size, cfg, stream)

Mode B:
  ctx->LaunchKernel(func, dim, KernelArgs, cfg, stream)
    → SinkOpKernelLauncher::Launch(func, dim, args, cfg, stream)
      → CustomTaskInfo::DoLaunchKernel(func, dim, args, cfg, stream)  // Mode B重载
        → DoLaunchKernelImpl(func, dim, args.args_data, args.args_size, cfg, stream)
```

## 文件变更清单

| 文件 | 变更 |
|------|------|
| sink_op_kernel_launcher.h/.cc | 文件重命名（原custom_kernel_launcher） |
| custom_task_info.h/.cc | DoLaunchKernel双模式重载 + DoLaunchKernelImpl内部实现 |
| annotated_kernel_args.h/.cc | 新增GetData()/GetSize()公共接口 |
| kernel_launcher.h | Launch接口双模式重载（已更新） |
| runtime/v1/CMakeLists.txt | 文件名更新 |

---

# IntegrateCustomOpArgs 封装记录（2026-05-15）

## 封装动机

**原设计问题**：
1. DavinciModel::DistributeTask中集成代码散落在多个位置，约60行代码
2. 同segment/different segment逻辑分散，难以维护
3. 参数语义不清：`built_in_len` 易误解为内置args长度，实际是结束偏移

**封装目标**：
- 将DavinciModel中集成逻辑封装到ModelArgsManager::IntegrateCustomOpArgs()
- DavinciModel从60行代码简化为1行调用
- 参数命名更准确：`built_in_len` → `built_in_args_end_offset`

## 接口变更清单

| 变更类型 | 原接口 | 新接口 | 说明 |
|----------|--------|--------|------|
| 新增 | - | `Status IntegrateCustomOpArgs()` | 封装集成逻辑 |
| 修改 | `AppendCustomOpPartition(size_t built_in_len, size_t custom_op_len)` | `AppendCustomOpPartition(size_t built_in_args_end_offset, size_t custom_op_len)` | 参数重命名 |
| 修改 | `VerifySameSegmentCustomArgsContinuity(uint32_t, size_t built_in_len, ...)` | `VerifySameSegmentCustomArgsContinuity(uint32_t, size_t built_in_args_end_offset, ...)` | 参数重命名 |

## 调用方更新

| 调用方 | 文件 | 更新内容 |
|--------|------|----------|
| DavinciModel | `davinci_model.cc` | 从60行代码简化为1行调用 `args_manager_.IntegrateCustomOpArgs()` |

## IntegrateCustomOpArgs()实现逻辑

```cpp
Status ModelArgsManager::IntegrateCustomOpArgs() {
  // 1. 遍历task_list，区分same/different segment
  for (task_info in task_list_ptr_):
    custom_task_info = dynamic_cast<CustomTaskInfo*>(task_info)
    if (custom_task_info != nullptr):
      if (custom_segment_id == args_table_segment_id_):
        // same segment: 累计大小，存入same_segment_custom_tasks
      else:
        // different segment: 调用RegisterDifferentSegmentCustomArgs
  
  // 2. same segment处理
  if (same_segment_custom_len > 0):
    VerifySameSegmentCustomArgsContinuity(built_in_args_end_offset, same_segment_custom_tasks)
    AppendCustomOpPartition(built_in_args_end_offset, same_segment_custom_len)
    ReConstructH2DCopyParams()
    RegisterCustomOpRefreshInfos()
    BindAllPhysicalMemory()
  
  // 3. different segment处理
  if (!different_segment_custom_args_.empty()):
    UpdateDifferentSegmentCustomArgsAddresses()
  
  return SUCCESS;
}
```

## 参数命名语义修正

**为什么改名为 `built_in_args_end_offset`**：
- `built_in_len` 易误解为"内置算子args总长度"，假设从0开始
- 实际语义是"内置算子args结束位置"，作为custom args的起始偏移
- 内置args不一定从0开始（可能有预留空间）
- `built_in_args_end_offset` 更准确表达语义

---

**检视日期**：2026-05-15  
**检视人**：Agent + 用户  
**检视结论**：IntegrateCustomOpArgs封装正确，参数命名更准确，代码简化效果显著