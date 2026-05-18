# 简介

## 目的

本文档描述GE（Graph Engine）自定义算子地址刷新特性Mode B（Operator-Controlled Refresh）的软件需求和设计。读者为GE框架开发人员和自定义算子开发人员。

## 范围

**包括**：
- ArgsUpdateSinkableOp接口设计（算子继承接口）
- UpdateHostArgsContext实现（Context复用EagerOpExecutionContext）
- CustomTaskInfo的Mode B判断和刷新流程
- Workspace地址固定传递机制
- ArgsIoAddrsUpdater共用机制（Mode A+B共用，但刷新行为不同）
- 错误处理和性能评估

**不包括**：
- Mode A（AnnotatedKernelArgs自动刷新）设计（已在Mode A文档中描述）
- VaPoolManager实现细节（已在Mode A文档中描述）
- ModelArgsManager统一刷新机制（已有实现）

---

# 总体概述

## 软件概述

### 项目介绍

本项目是CANN GE「语言无关自定义算子入图」特性的阶段2.2迭代，在阶段2.1（Execute下沉）基础上叠加地址刷新能力。Mode B是地址刷新的第二种模式，允许算子在运行期间自主控制args内容刷新。

Mode B与Mode A互补：
- **Mode A（AnnotatedKernelArgs）**：框架自动刷新I/O地址，算子零改造，适用于args表结构与I/O地址布局一致的算子
- **Mode B（ArgsUpdateSinkableOp）**：算子自主刷新args内容，适用于args表结构复杂（如HCCL算子）的场景

### 产品环境介绍

GE作为CANN栈的核心组件，与以下模块交互：
- **Runtime层**：rtModel捕获args VA指针，执行时刷新VA→PA映射
- **Compiler层**：编译期确定I/O/workspace的allocation映射
- **Operator层**：算子通过ArgsUpdateSinkableOp接口参与刷新控制

## 软件功能

### 核心功能

1. **算子刷新控制接口**：提供ArgsUpdateSinkableOp接口，算子继承并实现UpdateHostArgs方法
2. **Context复用机制**：UpdateArgsContext完全继承EagerOpExecutionContext，无新增成员
3. **I/O地址更新**：CustomTaskInfo手动更新EagerContext中的I/O地址（通过MutableInput/MutableOutput）
4. **Workspace固定传递**：Workspace通过AdditionalOutput传递，地址固定不变
5. **Allocation映射共用**：ArgsIoAddrsUpdater.Init建立allocation_id映射（仅I/O地址）
6. **AdditionalOutput扩展**：新增kKernelArgsHost/kKernelArgsDevice传递KernelArgs信息

### 刷新流程差异

| 特性 | Mode A（AnnotatedKernelArgs） | Mode B（ArgsUpdateSinkableOp） |
|------|------------------------------|--------------------------------|
| 刷新触发 | ModelArgsManager统一刷新 | CustomTaskInfo触发operator callback |
| 刷新机制 | GenArgsRefreshInfos返回刷新信息 | 手动更新I/O地址 + operator callback |
| Args刷新 | ModelArgsManager刷新args表（仅I/O地址） | Operator填充args内容 |
| Workspace | 通过AdditionalOutput传递（不在args表中刷新） | 通过AdditionalOutput传递（地址固定） |
| 算子参与 | 零改造，自动刷新 | 继承接口，自主控制 |

## 设计约束

1. **一个operator只支持一种模式**：Mode A与Mode B互斥，不应同时继承AnnotatedKernelArgs和ArgsUpdateSinkableOp
2. **POD约束**：UpdateArgsContext必须保持POD约束（无虚函数，无新增成员）
3. **Workspace固定内存**：Workspace地址运行期间不变，Mode B不刷新workspace地址
4. **性能约束**：执行热路径禁止动态内存分配、禁止非必要日志
5. **接口兼容**：新接口在老版本框架上编译失败（编译期可检测）

## 假设和依赖关系

### 依赖关系

1. **Mode A基础设施复用**：
   - VaPoolManager（VA池管理）
   - ArgsIoAddrsUpdater（allocation_id映射建立）
   - ModelArgsManager（刷新策略管理）

2. **Runtime依赖**：
   - aclrtReserveMemAddress（VA地址预留）
   - aclrtMapMem（VA→PA映射）
   - rtDevVA2PA（动态刷新PA）

3. **Compiler依赖**：
   - 编译期确定I/O allocation_id
   - MemAllocation结构（logical_addr、data_size、type）

### 假设

1. **Custom op的workspace固定**：运行期间workspace地址不变，通过AdditionalOutput传递
2. **OpDesc workspace属性为空**：custom op场景GetWorkspace()返回空
3. **Input布局**：`[inputs][outputs]`，不包含workspace
4. **Workspace传递**：通过Outputs的AdditionalOutputIndex::kWorkSpace传递
5. **ArgsIoAddrsUpdater刷新范围**：仅刷新I/O地址，不包含workspace

## 类关系设计（Mode B）

### Mode B 核心类 UML 图

```mermaid
classDiagram
    class BaseCustomOp {
        <<interface>>
    }
    class EagerExecuteOp {
        <<interface>>
        +Execute(EagerOpExecutionContext ctx) graphStatus
    }
    class ArgsUpdateSinkableOp {
        <<interface>>
        +UpdateHostArgs(UpdateHostArgsContext ctx) graphStatus
    }
    BaseCustomOp <|-- EagerExecuteOp : virtual
    BaseCustomOp <|-- ArgsUpdateSinkableOp : virtual
    class MyModeBOp {
        +Execute(EagerOpExecutionContext ctx) graphStatus
        +UpdateHostArgs(UpdateHostArgsContext ctx) graphStatus
    }
    EagerExecuteOp <|-- MyModeBOp
    ArgsUpdateSinkableOp <|-- MyModeBOp
    class EagerOpExecutionContext {
        +GetStream() rtStream
        +GetInputTensor(size_t index) Tensor*
        +GetOutputTensor(size_t index) Tensor*
        +LaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
    }
    class UpdateArgsContext {
        +GetKernelArgs(Placement placement) const vector_KernelArgs
        +GetWorkspaceAddr() const vector_uintptr_t
    }
    EagerOpExecutionContext <|-- UpdateArgsContext
    class KernelLauncher {
        <<interface>>
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
    }
    class SinkOpKernelLauncher {
        -task_info_ CustomTaskInfo*
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
    }
    KernelLauncher <|-- SinkOpKernelLauncher
    class CustomTaskInfo {
        -kernel_launcher_ unique_ptr~KernelLauncher~
        -eager_context_holder_ KernelContextHolder
        -args_io_addrs_updater_ ArgsIoAddrsUpdater
        -args_update_op_ ArgsUpdateSinkableOp*
        -kernel_args_host_ KernelArgs
        -kernel_args_device_ KernelArgs
        -segment_id_ uint32_t
        +DoLaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
        +UpdateHostArgs(uint64_t addr, size_t size) graphStatus
        +Distribute() Status
    }
    CustomTaskInfo *-- SinkOpKernelLauncher : kernel_launcher_
    CustomTaskInfo --> ArgsUpdateSinkableOp : args_update_op_
    SinkOpKernelLauncher --> CustomTaskInfo : task_info_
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
    KernelArgs --> Placement : placement
```

### Mode B 补充类 UML 图（缺失类补全）

```mermaid
classDiagram
    %% AnnotatedKernelArgs 类（Mode A核心类，但在Mode B的KernelLauncher接口中出现）
    class AnnotatedKernelArgs {
        -impl_ AnnotatedKernelArgsConstructorImpl_ptr
        +GetSlotDescs() const vector_ArgSlotDesc
        +GetData() const void_ptr
        +GetSize() size_t
    }
    class AnnotatedKernelArgsImpl {
        <<Pimpl implementation>>
        -slot_descs_ vector_ArgSlotDesc
        -data_ vector_uint8_t
    }
    AnnotatedKernelArgs o-- AnnotatedKernelArgsImpl : impl_
    
    %% 地址槽标注结构
    class InputAddr {
        +io_index size_t
        +addr const void*
    }
    class OutputAddr {
        +io_index size_t
        +addr const void*
    }
    class WorkspaceAddr {
        +io_index size_t
        +addr const void*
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
    ArgSlotDesc --> ArgSlotType : type
    AnnotatedKernelArgs ..> InputAddr : Append
    AnnotatedKernelArgs ..> OutputAddr : Append
    AnnotatedKernelArgs ..> WorkspaceAddr : Append
    AnnotatedKernelArgs --> ArgSlotDesc : GetSlotDescs
    
    %% ArgsIoAddrsUpdater（Mode B核心类图中缺失）
    class ArgsIoAddrsUpdater {
        -mem_allocs vector_MemAllocationAndOffset
        +Init(vector_LogicalMemAllocation mem, vector_uint64_t addrs, vector_uint64_t types) Status
        +GetArgsMemAllocationAndOffset(vector_MemAllocationAndOffset result) void
    }
    class MemAllocationAndOffset {
        +id size_t
        +offset uint64_t
        +type MemAllocation::Type
    }
    ArgsIoAddrsUpdater --> MemAllocationAndOffset : GetArgsMemAllocationAndOffset
    CustomTaskInfo *-- ArgsIoAddrsUpdater : args_io_addrs_updater_
    
    %% AdditionalInputIndex 枚举（Context构造使用）
    class AdditionalInputIndex {
        <<enumeration>>
        kDeviceAllocator
        kStream
        kKernelLauncher
    }
    
    %% AdditionalOutputIndex 枚举（Mode B传递机制使用）
    class AdditionalOutputIndex {
        <<enumeration>>
        kWorkSpace
        kKernelArgsHost
        kKernelArgsDevice
    }
    
    %% KernelLauncher双模式重载（补充AnnotatedKernelArgs参数）
    class KernelLauncher {
        <<interface>>
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, AnnotatedKernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
    }
    KernelLauncher ..> AnnotatedKernelArgs : Mode A Launch
    KernelLauncher ..> KernelArgs : Mode B Launch
```

**关键补充说明**：

1. **AnnotatedKernelArgs 类**：虽然主要用于 Mode A，但在 KernelLauncher 的 Launch 方法签名中出现，需要展示其定义供读者理解参数类型。

2. **ArgsIoAddrsUpdater 类**：Mode B 的核心组件，用于建立 allocation_id 映射，原类图中缺失，现补充展示。

3. **MemAllocationAndOffset 结构**：Mode B 的 UpdateHostArgs 流程依赖此结构计算新地址。

4. **AdditionalInputIndex/AdditionalOutputIndex 枚举**：Context 构造和 AdditionalOutput 传递机制依赖这些索引。

**注：Mermaid 简化语法说明**：
- `vector_T` 表示 `std::vector<T>`
- `void_ptr` 表示 `void*`
- `Type_ptr` 表示 `Type*`
- 实际代码类型更复杂（含 const、引用等），此处简化以兼容不同渲染器

### Mode B 调用流程

```mermaid
sequenceDiagram
    participant Op as ModeB operator
    participant Ctx as EagerOpExecutionContext
    participant Launcher as SinkOpKernelLauncher
    participant TaskInfo as CustomTaskInfo
    participant VaPool as VaPoolManager
    participant UpdateCtx as UpdateArgsContext

    %% Distribute phase
    rect rgb(200, 220, 240)
        Note over TaskInfo: Distribute phase
        TaskInfo->>TaskInfo: args_update_op_ = dynamic_cast ArgsUpdateSinkableOp
        TaskInfo->>TaskInfo: kernel_launcher_ = make_unique SinkOpKernelLauncher this
        TaskInfo->>Ctx: construct eager_context_holder_
        Note right of Ctx: AdditionalInputs: kKernelLauncher + AdditionalOutput kKernelArgsHost kKernelArgsDevice
        TaskInfo->>Op: Execute eager_context
    end

    %% Execute phase
    rect rgb(240, 220, 200)
        Note over Op: Execute phase
        Op->>Op: construct KernelArgs buf size placement
        Op->>Ctx: GetStream to stream
        Op->>Ctx: LaunchKernel with func dim args stream
        Ctx->>Launcher: Launch with func dim args stream
        Launcher->>TaskInfo: DoLaunchKernel
    end

    %% DoLaunchKernel phase
    rect rgb(220, 240, 220)
        Note over TaskInfo: DoLaunchKernel phase
        TaskInfo->>VaPool: Allocate args_size
        VaPool-->>TaskInfo: return va_ptr host_addr size segment_id
        TaskInfo->>TaskInfo: select copy method based on placement
        TaskInfo->>TaskInfo: fill kernel_args_host_ kernel_args_device_
        TaskInfo->>Ctx: MutableOutput kKernelArgsHost kKernelArgsDevice Set
        Note right of Ctx: AdditionalOutput filled
        TaskInfo->>TaskInfo: aclrtLaunchKernelWithConfig
    end

    %% UpdateHostArgs phase execution time
    rect rgb(255, 230, 200)
        Note over TaskInfo: UpdateHostArgs phase execution refresh
        TaskInfo->>TaskInfo: check args_update_op_ not nullptr Mode B
        TaskInfo->>TaskInfo: ArgsIoAddrsUpdater GetArgsMemAllocationAndOffset
        TaskInfo->>TaskInfo: calculate new_addr from active_mem_base_addr
        TaskInfo->>UpdateCtx: reinterpret_cast UpdateArgsContext eager_context
        TaskInfo->>UpdateCtx: MutableInput MutableOutput update IO addr
        TaskInfo->>Op: args_update_op_ UpdateHostArgs update_ctx
        Op->>UpdateCtx: GetInputTensor GetOutputTensor get latest addr
        Op->>UpdateCtx: GetKernelArgs kPlacementHost get args buffer
        Op->>Op: fill args content to host_args_buffer
    end
```

### AdditionalOutput 传递机制

```mermaid
flowchart TB
    subgraph Distribute["Distribute phase"]
        A1["construct KernelLauncher"]
        A2["construct eager_context_holder_"]
        A3["AdditionalInputs: kKernelLauncher AdditionalOutputs: kKernelArgsHost kKernelArgsDevice kWorkSpace"]
        A4["operator Execute"]
    end

    subgraph DoLaunch["DoLaunchKernel phase"]
        B1["VaPoolManager::Allocate"]
        B2["fill kernel_args_host_ kernel_args_device_"]
        B3["copy args buffer based on placement"]
        B4["fill AdditionalOutput kKernelArgsHost kKernelArgsDevice"]
        B5["aclrtLaunchKernelWithConfig"]
    end

    subgraph Update["UpdateHostArgs phase"]
        C1["operator call GetKernelArgs kPlacementHost"]
        C2["get from AdditionalOutput kernel_args_host_.args_data"]
        C3["operator fill args content"]
    end

    Distribute --> DoLaunch
    DoLaunch --> Update

    A3 -.->|AdditionalOutput slots reserved| B4
    B2 -.->|member variable| C2
    B4 -.->|fill pointer| C2
```

---

# 共用基础设施（Mode A/B共用）

本章节描述 Mode A 和 Mode B 共用的基础设施，包括 VaPoolManager、KernelLauncher、KernelArgs、AdditionalOutput 等。这些特性在 Mode A 文档中首次设计，Mode B 复用并扩展。

## 特性1：VaPoolManager基础设施

### 整体介绍

VaPoolManager负责管理VA池的生命周期，**功能单一**：只负责地址分配，不区分default/extended segment，所有segment地位相同。H2D由外部（ModelArgsManager）负责。

### 功能需求

#### 功能需求1：VA池预留与初始化

**介绍**：在ModelArgsManager::ParseModelTaskDef中检测自定义算子后，调用VaPoolManager::Init预留初始VA空间。Init不再需要built_in_total_len参数。**所有args（内置算子+自定义算子）统一从VaPoolManager申请**。

**输入**：
| 输入项 | 来源 | 说明 |
|--------|------|------|
| device_id | DavinciModel | 当前设备ID |
| initial_pool_size | 框架配置 | 初始VA池大小（由外部指定） |

**处理**：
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

**输出**：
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

#### 功能需求2：VA地址分配

**介绍**：所有args（内置算子+自定义算子）统一通过VaPoolManager::Allocate申请。Allocate返回host_addr、device_addr、size、segment_id，外部通过segment_id管理和合并地址。

**输入**：
| 输入项 | 来源 | 说明 |
|--------|------|------|
| size | ModelArgsManager/CustomTaskInfo | 申请的字节大小 |

**处理**：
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

**输出**：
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

#### 功能需求3：PA绑定

**介绍**：所有算子Distribute完成后，调用BindAllPhysicalMemory统一绑定PA。绑定所有segment的已分配部分（va_used_offset），不区分default/extended。

**处理**：
```
DavinciModel::DistributeTask后:
  VaPoolManager::BindAllPhysicalMemory()
    → 遍历所有segment:
      → aclrtMallocPhysical(va_used_offset)
      → aclrtMapMem(va_base, physical_mem)
```

**输出**：
| 输出项 | 目标 | 说明 |
|--------|------|------|
| 物理内存绑定 | VaPoolManager | VA→PA映射完成，地址可访问 |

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

---

## 特性2：KernelLauncher基类与双模式重载

### 整体介绍

KernelLauncher是封装Launch行为的基类，提供双模式重载（Mode A: AnnotatedKernelArgs，Mode B: KernelArgs）。SinkOpKernelLauncher继承基类，委托执行CustomTaskInfo::DoLaunchKernel。

### KernelLauncher接口定义

```cpp
// 类型定义（前向声明）
using aclrtFuncHandle = void *;
using aclrtLaunchKernelCfg = void;
using rtStream = void *;

class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;
  
  // Mode A: AnnotatedKernelArgs
  virtual ge::graphStatus Launch(aclrtFuncHandle func_handle, uint32_t num_blocks,
                                  const AnnotatedKernelArgs &args,
                                  aclrtLaunchKernelCfg *cfg, rtStream stream) = 0;
  
  // Mode B: KernelArgs
  virtual ge::graphStatus Launch(aclrtFuncHandle func_handle, uint32_t num_blocks,
                                  const KernelArgs &args,
                                  aclrtLaunchKernelCfg *cfg, rtStream stream) = 0;
};
```

**关键设计**：
- 参数类型从 `void*` 改为 `aclrtFuncHandle`/`rtStream`（前向声明），语义更清晰
- cfg 参数位置：在 args 后面、stream 前面（与 aclrtLaunchKernelV2 API 一致）
- 双模式重载：Mode A 使用 AnnotatedKernelArgs，Mode B 使用 KernelArgs

### SinkOpKernelLauncher实现

```cpp
class SinkOpKernelLauncher : public KernelLauncher {
 public:
  explicit SinkOpKernelLauncher(CustomTaskInfo *task_info) : task_info_(task_info) {}
  
  // Mode A重载
  ge::graphStatus Launch(aclrtFuncHandle func_handle, uint32_t num_blocks,
                          const AnnotatedKernelArgs &args,
                          aclrtLaunchKernelCfg *cfg, rtStream stream) override {
    return task_info_->DoLaunchKernel(func_handle, num_blocks, args, cfg, stream);
  }
  
  // Mode B重载
  ge::graphStatus Launch(aclrtFuncHandle func_handle, uint32_t num_blocks,
                          const KernelArgs &args,
                          aclrtLaunchKernelCfg *cfg, rtStream stream) override {
    return task_info_->DoLaunchKernel(func_handle, num_blocks, args, cfg, stream);
  }
  
 private:
  CustomTaskInfo *task_info_;
};
```

**文件命名**：sink_op_kernel_launcher.h/.cc（与类名一致）

### CustomTaskInfo::DoLaunchKernel双模式实现

```cpp
class CustomTaskInfo : public TaskInfo {
 public:
  // Mode A重载
  ge::graphStatus DoLaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks,
                                  AnnotatedKernelArgs &args,
                                  aclrtLaunchKernelCfg *cfg, rtStream stream);
  
  // Mode B重载
  ge::graphStatus DoLaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks,
                                  const KernelArgs &args,
                                  aclrtLaunchKernelCfg *cfg, rtStream stream);
  
 private:
  // 内部实现（Mode A/B共用）
  ge::graphStatus DoLaunchKernelImpl(aclrtFuncHandle func_handle, uint32_t num_blocks,
                                      const void *args_data, size_t args_size,
                                      aclrtLaunchKernelCfg *cfg, rtStream stream);
  
  KernelArgs kernel_args_host_;   // host侧KernelArgs
  KernelArgs kernel_args_device_; // device侧KernelArgs
  uint32_t segment_id_ = 0;
};
```

**调用流程**：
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

---

## 特性3：KernelArgs结构体与Placement枚举

### Placement枚举

```cpp
enum class Placement {
  kPlacementHost = 0,     // host data addr
  kPlacementDevice = 1,   // device data addr
  kPlacementEnd,
};
```

**用途**：标识 args_data 内存位置
- `kPlacementHost`：args_data 为 host 内存，使用 memcpy_s 拷贝
- `kPlacementDevice`：args_data 为 device 内存，使用 aclrtMemcpy D2H 拷贝

### KernelArgs结构体

```cpp
struct KernelArgs {
  void *args_data = nullptr;       ///< Pointer to argument data
  size_t args_size = 0U;           ///< Size of argument data in bytes
  Placement placement = Placement::kPlacementHost;  ///< Memory placement (host or device)
  uint64_t reserved[4] = {};       ///< Reserved for future extension (32 bytes)
  
  KernelArgs() = default;          ///< Default constructor with zero initialization
};
```

**字段说明**：
- `args_data`：args 数据指针（host 或 device 内存）
- `args_size`：args 数据大小（字节）
- `placement`：内存位置标识（kPlacementHost 或 kPlacementDevice）
- `reserved[4]`：32字节保留空间，用于未来扩展
- `args_buf → args_data`：字段命名重构，语义更清晰

**构造函数**：
- 默认构造函数：args_data(nullptr), args_size(0U), placement(kPlacementHost), reserved{} 零初始化
- 空初始化列表 `reserved{}` 自动零初始化所有元素

---

## 特性4：AdditionalOutput扩展（kKernelArgsHost/kKernelArgsDevice）

### 整体介绍

KernelArgs 通过 AdditionalOutput 传递（kKernelArgsHost/kKernelArgsDevice），不再使用 ArgsMemoryInfo 和 placeholder 机制。UpdateArgsContext 通过 GetKernelArgs(Placement) 获取。

### AdditionalOutputIndex扩展

```cpp
enum class AdditionalOutputIndex : size_t {
  kWorkSpace = 0,          // workspace地址vector
  kKernelArgsHost = 1,     // KernelArgs host侧
  kKernelArgsDevice = 2    // KernelArgs device侧
};
```

### KernelArgs传递路径

```
DoLaunchKernel:
  ├─ VaPoolManager::Allocate(args_size, result)
  ├─ kernel_args_host_.args_data = result.host_addr
  ├─ kernel_args_host_.args_size = args_size
  ├─ kernel_args_host_.placement = kPlacementHost
  ├─ kernel_args_device_.args_data = result.va_ptr
  ├─ kernel_args_device_.args_size = args_size
  ├─ kernel_args_device_.placement = kPlacementDevice
  ├─ segment_id_ = result.segment_id
  ├─ 填充 AdditionalOutput:
  │    ├─ MutableOutput(kKernelArgsHost)->Set(&kernel_args_host_)
  │    ├─ MutableOutput(kKernelArgsDevice)->Set(&kernel_args_device_)
  └─ aclrtLaunchKernelV2(...)
```

### UpdateArgsContext::GetKernelArgs接口

```cpp
class UpdateArgsContext : public EagerOpExecutionContext {
 public:
  // 通过AdditionalOutput获取KernelArgs
  inline const KernelArgs& GetKernelArgs(Placement placement) const {
    auto additional_output_start = GetAdditionalOutputStartIndex();
    size_t index = (placement == Placement::kPlacementHost) 
        ? static_cast<size_t>(AdditionalOutputIndex::kKernelArgsHost)
        : static_cast<size_t>(AdditionalOutputIndex::kKernelArgsDevice);
    
    auto* kernel_args_vec = GetOutputPointer<std::vector<KernelArgs>>(
        static_cast<size_t>(additional_output_start) + index);
    return (kernel_args_vec != nullptr && !kernel_args_vec->empty()) 
        ? kernel_args_vec->front() : empty_kernel_args;
  }
};
```

**使用示例**：
```cpp
// 算子在UpdateHostArgs中获取KernelArgs
const KernelArgs& host_args = ctx->GetKernelArgs(Placement::kPlacementHost);
void *args_buf = host_args.args_data;
size_t args_size = host_args.args_size;

const KernelArgs& device_args = ctx->GetKernelArgs(Placement::kPlacementDevice);
void *device_addr = device_args.args_data;  // VA地址（特定场景使用）
```

**关键设计变更**：
- GetHostArgsBuffer/GetHostArgsSize/GetDeviceArgs → GetKernelArgs(Placement)（合并为单一接口）
- 返回类型从 `void*` 改为 `const KernelArgs&`（通过 AdditionalOutput 获取）
- 不再使用 ArgsMemoryInfo 结构体和 placeholder 机制

---

## 特性5：内置算子Args统一分配流程（架构补全）

### 整体介绍

本特性补全架构缺失：**有自定义算子时，所有args（内置算子+自定义算子）统一从VaPoolManager申请**；无自定义算子时保持原有流程。

### ParseModelTaskDef检测自定义算子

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

### AllocModelArgs分配方式选择

```cpp
Status ModelArgsManager::AllocModelArgs(...) {
  for (pli in ArgsPlacement::kEnd) {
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

---

## 特性6：ModelArgsManager刷新集成（共用部分）

### 整体介绍

ModelArgsManager在Distribute后按segment_id合并地址，追加kTriggerByCustomOp分区，重构H2D范围。**RegisterCustomOpRefreshInfos是Mode A特有流程，见Mode A设计文档。**

### AppendCustomOpPartition（仅针对 args_table_segment_id 的自定义算子）

地址合并后，判断自定义算子的 segment_id。**只有与内置算子同一 segment_id 的自定义算子才需要 AppendCustomOpPartition**。

```
AppendCustomOpPartition（仅针对 args_table_segment_id 的自定义算子）:
  ├─ 判断：遍历所有自定义算子地址信息
  │   for (auto &addr : custom_op_addrs):
  │     if (addr.segment_id == args_table_segment_id):
  │       - 需要 AppendCustomOpPartition
  │     else:
  │       - 不需要，加入 extended_h2d_ranges_
  ├─ 计算 partition 参数：
  │   partition_type = kTriggerByCustomOp
  │   offset = args_table_segment 内自定义算子起始偏移
  │   len = args_table_segment 内自定义算子总大小
  ├─ 追加 partition：
  │   model_args_[idx_hbm].model_args_partitions.push_back(partition)
```

### 地址合并流程

```
加载阶段（地址合并）:
  ModelArgsManager::MergeAddrsBySegmentId():
    ├─ 收集所有args地址信息（内置算子+自定义算子）
    ├─ 按segment_id分组
    ├─ 合并连续地址段（静态计算）
    ├─ 生成H2D拷贝参数表（按segment_id分类）
    │   if (seg_id == args_table_segment_id):  // 内置算子segment
    │     - 合并到args_table_h2d_ranges_
    │   else:
    │     - 存入extended_h2d_ranges_

执行阶段（H2D，零额外开销）:
  ModelArgsManager::UpdateForExecute():
    ├─ args_table H2D（segment_id=args_table_segment_id）
    ├─ 扩展段H2D（其他segment_id）
```

---

## 共用基础设施UML类图

```mermaid
classDiagram
    class KernelLauncher {
        <<interface>>
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, AnnotatedKernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
    }
    class SinkOpKernelLauncher {
        -task_info_ CustomTaskInfo_ptr
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, AnnotatedKernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
        +Launch(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
    }
    KernelLauncher <|-- SinkOpKernelLauncher
    
    class CustomTaskInfo {
        -kernel_launcher_ unique_ptr_KernelLauncher
        -eager_context_holder_ KernelContextHolder
        -args_io_addrs_updater_ ArgsIoAddrsUpdater
        -kernel_args_host_ KernelArgs
        -kernel_args_device_ KernelArgs
        -segment_id_ uint32_t
        +DoLaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks, AnnotatedKernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
        +DoLaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks, KernelArgs args, aclrtLaunchKernelCfg cfg, rtStream stream) graphStatus
        +Distribute() Status
    }
    CustomTaskInfo *-- SinkOpKernelLauncher : kernel_launcher_
    SinkOpKernelLauncher --> CustomTaskInfo : task_info_
    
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
    KernelArgs --> Placement : placement
    
    class VaPoolManager {
        -segments_ vector_VaPoolSegment
        -device_id_ uint32_t
        +Init(uint32_t device_id, size_t size) Status
        +Allocate(size_t size, AllocationResult result) Status
        +BindAllPhysicalMemory() Status
        +Release() void
    }
    class VaPoolSegment {
        +va_base void_ptr
        +va_size size_t
        +va_used_offset size_t
        +host_args unique_ptr_uint8_t_array
        +host_args_ptr uint8_t_ptr
        +host_used_offset size_t
        +physical_mem void_ptr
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
        -mem_allocs vector_MemAllocationAndOffset
        +Init(vector_LogicalMemAllocation mem, vector_uint64_t addrs, vector_uint64_t types) Status
        +GetArgsMemAllocationAndOffset(vector_MemAllocationAndOffset result) void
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
    CustomTaskInfo *-- ArgsIoAddrsUpdater : updater
```

---

## 共用基础设施总结

| 特性 | Mode A使用 | Mode B使用 | 共用程度 |
|------|-----------|-----------|---------|
| VaPoolManager | ✅ VA池分配 | ✅ VA池分配 | 100%共用 |
| KernelLauncher | ✅ AnnotatedKernelArgs重载 | ✅ KernelArgs重载 | 基类共用，子类行为不同 |
| KernelArgs结构体 | ✅ AdditionalOutput传递 | ✅ Launch参数 + AdditionalOutput传递 | 100%共用 |
| AdditionalOutput | ✅ kKernelArgsHost/kKernelArgsDevice | ✅ kKernelArgsHost/kKernelArgsDevice | 100%共用 |
| ArgsIoAddrsUpdater | ✅ allocation_id映射（I/O） | ✅ allocation_id映射（I/O+Workspace） | 基类共用，Init参数不同 |
| ModelArgsManager刷新集成 | ✅ RegisterCustomOpRefreshInfos（Mode A特有） | ✅ 触发UpdateHostArgs | 地址合并/H2D共用，刷新触发方式不同 |

---

# Mode B Operator-Controlled Refresh需求分析&设计

## 整体介绍

Mode B提供operator-controlled refresh机制，允许算子在运行期间自主控制args内容刷新。核心设计思想：
- **最小侵入**：UpdateArgsContext完全继承EagerOpExecutionContext，无新增成员
- **allocation映射共用**：ArgsIoAddrsUpdater.Init建立映射（Mode A+B共用）
- **手动I/O更新**：CustomTaskInfo手动更新EagerContext中的I/O地址
- **operator callback**：调用UpdateHostArgs让算子填充args内容

## 功能需求

### 功能需求1：ArgsUpdateSinkableOp接口设计

#### 1. 介绍

提供算子继承接口，允许算子实现UpdateHostArgs方法参与刷新控制。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| UpdateArgsContext | CustomTaskInfo | Context提供I/O地址获取接口 |
| operator类型 | BaseCustomOp | 继承ArgsUpdateSinkableOp标识为Mode B |

#### 3. 处理

```cpp
// ArgsUpdateSinkableOp接口定义（新增）
namespace ge {
class ArgsUpdateSinkableOp : virtual public BaseCustomOp {
 public:
  /**
   * 算子自主刷新args内容的回调接口
   * @param ctx Context提供I/O地址获取接口
   * @return 刷新状态码
   */
  virtual graphStatus UpdateHostArgs(gert::UpdateArgsContext *ctx) = 0;

  ~ArgsUpdateSinkableOp() override = default;
};
}  // namespace ge
```

**关键设计**：
- `virtual public BaseCustomOp`解决菱形继承问题
- UpdateHostArgs为纯虚函数，算子必须实现
- 传递UpdateArgsContext指针（非const，允许算子获取地址）

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| 刷新状态 | CustomTaskInfo | GRAPH_SUCCESS表示刷新成功，算子已填充args内容 |

---
#### 5. 算子伪码示例
```cpp
// 算子继承示例（Mode B）
class MyOp : public EagerExecuteOp, public ArgsUpdateSinkableOp {
 public:
  // Execute 方法：构造 args 并调用 LaunchKernel
  graphStatus Execute(EagerOpExecutionContext *ctx) override {
    // 1. 获取输入输出 Tensor
    auto *x = ctx->GetInputTensor(0);  // 输入 x
    auto *z = ctx->GetOutputTensor(0); // 输出 z

    GE_ASSERT_NOTNULL(x);
    GE_ASSERT_NOTNULL(z);

    // 2. 获取 kernel 函数句柄和 block_dim
    aclrtFuncHandle func = GetKernelFunc();
    uint32_t block_dim = CalcBlockDim(x->GetShape());

    // 3. 构造 args buffer（算子自主管理）
    // Mode B 算子自己准备 args 内容，框架不自动刷新
    void *buf = PrepareArgsBuffer();  // 算子自定义方法
    size_t size = GetArgsSize();      // args 大小

    // 4. 构造 KernelArgs（必须指定 placement）
    KernelArgs args;  // 使用默认构造函数
    args.args_data = buf;
    args.args_size = size;
    args.placement = Placement::kPlacementHost;  // args 在 host 内存

    // 5. 获取执行流
    rtStream stream = ctx->GetStream();

    // 6. 调用 LaunchKernel（框架封装 VA 分配、拷贝、kernel launch）
    // cfg 参数传 nullptr（当前不使用）
    graphStatus ret = ctx->LaunchKernel(func, block_dim, args, nullptr, stream);
    if (ret != GRAPH_SUCCESS) {
      GELOGE(ret, "LaunchKernel failed");
      return ret;
    }

    return GRAPH_SUCCESS;
  }

// UpdateHostArgs 方法：执行时刷新 args 内容
  graphStatus UpdateHostArgs(UpdateArgsContext *ctx) override {
    // 通过继承的GetInputTensor/GetOutputTensor获取Tensor，再获取地址
    auto *input_tensor = ctx->GetInputTensor(0);
    auto *output_tensor = ctx->GetOutputTensor(0);
    uintptr_t input_addr = input_tensor ? reinterpret_cast<uintptr_t>(input_tensor->GetAddr()) : 0;
    uintptr_t output_addr = output_tensor ? reinterpret_cast<uintptr_t>(output_tensor->GetAddr()) : 0;

    // 获取workspace地址（返回vector，取第一个元素）
    auto& workspace_addrs = ctx->GetWorkspaceAddr();
    uintptr_t workspace_addr = workspace_addrs.empty() ? 0 : workspace_addrs[0];

    // 获取 KernelArgs（框架通过 AdditionalOutput 传递）
    const KernelArgs& host_args = ctx->GetKernelArgs(Placement::kPlacementHost);
    void *args_buf = host_args.args_data;
    size_t args_size = host_args.args_size;
    
    const KernelArgs& device_args = ctx->GetKernelArgs(Placement::kPlacementDevice);
    void *device_addr = device_args.args_data;  // VA地址（特定场景使用）

    // 填充 args 内容到 args_buf
    // 算子根据新的 I/O 地址自主更新 args 内容
    // ...

    return GRAPH_SUCCESS;
  }

 private:
  aclrtFuncHandle GetKernelFunc() { return kernel_func_; }
  uint32_t CalcBlockDim(const Shape &shape) { /* ... */ }
  void *PrepareArgsBuffer() { /* 算子自主准备 args buffer */ }
  size_t GetArgsSize() { /* 返回 args 大小 */ }
};
```

**关键变更说明**：
- 参数类型：func 为 `aclrtFuncHandle`，stream 为 `rtStream`（前向声明）
- KernelArgs 结构体：args_buf → args_data，新增 reserved[4] 和构造函数
- cfg 参数：新增 `aclrtLaunchKernelCfg *cfg` 参数（在 args 后、stream 前），当前传 nullptr
- AdditionalOutput 传递：KernelArgs 通过 AdditionalOutput（kKernelArgsHost/kKernelArgsDevice）传递，算子用 GetKernelArgs(Placement) 获取

### 功能需求2：UpdateArgsContext实现

#### 1. 介绍

UpdateArgsContext完全继承EagerOpExecutionContext，新增2个接口（GetKernelArgs和GetWorkspaceAddr），无新增成员。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| EagerOpExecutionContext | 已有 | 提供MutableInput/MutableOutput/GetInputTensor/GetOutputTensor等接口 |
| AdditionalOutputs | DoLaunchKernel填充 | kKernelArgsHost/kKernelArgsDevice传递KernelArgs |
| workspace | AdditionalOutput | 通过Outputs携带（AdditionalOutputIndex::kWorkSpace） |

#### 3. 处理

```cpp
// update_args_context.h
class UpdateArgsContext : public EagerOpExecutionContext {
 public:
  // 继承EagerOpExecutionContext，新增2个接口
  
  // 通过AdditionalOutput获取KernelArgs
  const std::vector<KernelArgs>& GetKernelArgs(Placement placement) const;
  
  // 获取workspace地址vector
  std::vector<uintptr_t>& GetWorkspaceAddr() const;
  
  // 注：I/O地址通过继承的GetInputTensor/GetOutputTensor获取
  // auto* tensor = GetInputTensor(io_index); uintptr_t addr = tensor->GetAddr();
};

// 注：保持POD约束（无新增成员变量）
static_assert(sizeof(UpdateArgsContext) == sizeof(EagerOpExecutionContext));
```

**I/O地址获取方式（通过继承接口）**：

```cpp
// I/O地址通过继承的接口获取：
auto* input_tensor = ctx->GetInputTensor(io_index);  // 继承自EagerOpExecutionContext
uintptr_t input_addr = input_tensor ? reinterpret_cast<uintptr_t>(input_tensor->GetAddr()) : 0;

auto* output_tensor = ctx->GetOutputTensor(io_index);  // 继承自EagerOpExecutionContext
uintptr_t output_addr = output_tensor ? reinterpret_cast<uintptr_t>(output_tensor->GetAddr()) : 0;

// GetKernelArgs实现：
const std::vector<KernelArgs>& UpdateArgsContext::GetKernelArgs(Placement placement) const {
  auto additional_output_start = GetAdditionalOutputStartIndex();  // protected接口
  size_t index = (placement == Placement::kPlacementHost) 
      ? static_cast<size_t>(AdditionalOutputIndex::kKernelArgsHost)
      : static_cast<size_t>(AdditionalOutputIndex::kKernelArgsDevice);
  
  auto* kernel_args = GetOutputPointer<std::vector<KernelArgs>>(
      static_cast<size_t>(additional_output_start) + index);
  return kernel_args != nullptr ? *kernel_args : empty_kernel_args;
}

// GetWorkspaceAddr实现：
std::vector<uintptr_t>& UpdateArgsContext::GetWorkspaceAddr() const {
  auto additional_output_start = GetAdditionalOutputStartIndex();
  auto* ws_vec = GetOutputPointer<std::vector<uintptr_t>>(
      static_cast<size_t>(additional_output_start) +
      static_cast<size_t>(AdditionalOutputIndex::kWorkSpace));
  return ws_vec != nullptr ? *ws_vec : empty_addr_vector;
}
```

**POD约束实现原理**：

```cpp
// GetAdditionalOutputStartIndex的实现（从private改为protected）
int64_t GetAdditionalOutputStartIndex() const {
  const auto compute_node_info = GetComputeNodeInfo();
  if (compute_node_info == nullptr) {
    return -1;
  }
  return compute_node_info->GetOutputsNum();  // Normal outputs数量
}

// POD约束保证：
// 1. UpdateArgsContext无新增成员变量，sizeof与EagerOpExecutionContext相同
// 2. 所有"新增能力"通过AdditionalOutput传递（存储在KernelContext.values数组）
// 3. 新增接口只是"封装函数"，从KernelContext.values中索引数据
// 4. 可安全reinterpret_cast强转（内存布局一致）
```

**KernelContext.values数组布局（已重构）**：

```
[0, input_count)                         → Normal Inputs（tensor数据）
[input_count, input_count+output_count)  → Outputs作为Inputs传递
[input_count+output_count, additional_start) → Additional Inputs（Allocator/Stream/KernelLauncher）
[additional_start+0]                     → kDeviceAllocator
[additional_start+1]                     → kStream
[additional_start+2]                     → kKernelLauncher
[output_start, output_start+output_count) → Normal Outputs
[output_start+output_count]              → kWorkSpace（workspace地址vector）
[output_start+output_count+1]            → kKernelArgsHost（KernelArgs host侧）
[output_start+output_count+2]            → kKernelArgsDevice（KernelArgs device侧）
```

**关键设计点**：
- **I/O地址通过继承接口获取**：GetInputTensor(io_index)->GetAddr() / GetOutputTensor(io_index)->GetAddr()
- **GetKernelArgs**：调用继承的GetOutputPointer，从AdditionalOutput获取KernelArgs vector
- **GetWorkspaceAddr**：返回workspace地址vector的引用
- **POD约束保证**：所有接口都是"封装函数"，不存储任何数据，只是调用继承接口
- **文件重命名**：update_host_args_context.h → update_args_context.h（去掉Host）

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| 地址获取能力 | 算子 | 通过便捷接口GetInputTensorAddr/GetOutputTensorAddr获取最新I/O地址 |
| Workspace地址 | 算子 | 通过GetWorkspaceAddr便捷接口获取固定workspace地址 |
| Host args buffer | 算子 | 通过GetHostArgsBuffer/GetHostArgsSize获取args buffer信息 |
| Device args地址 | 算子 | 通过GetDeviceArgs获取VA地址（特定场景使用） |

---
#### 5. 算子伪码示例

```cpp
graphStatus MyOp::UpdateHostArgs(UpdateArgsContext *ctx) override {
  // 通过继承的GetInputTensor/GetOutputTensor获取Tensor，再获取地址
  auto *input_tensor = ctx->GetInputTensor(0);
  auto *output_tensor = ctx->GetOutputTensor(0);
  uintptr_t input0_addr = input_tensor ? reinterpret_cast<uintptr_t>(input_tensor->GetAddr()) : 0;
  uintptr_t output0_addr = output_tensor ? reinterpret_cast<uintptr_t>(output_tensor->GetAddr()) : 0;

  // 获取workspace地址（返回vector，取第一个元素）
  auto& workspace_addrs = ctx->GetWorkspaceAddr();
  uintptr_t workspace_addr = workspace_addrs.empty() ? 0 : workspace_addrs[0];

  // 获取 KernelArgs（框架通过 AdditionalOutput 传递）
  const KernelArgs& host_args = ctx->GetKernelArgs(Placement::kPlacementHost);
  void *args_buf = host_args.args_data;
  size_t args_size = host_args.args_size;

  const KernelArgs& device_args = ctx->GetKernelArgs(Placement::kPlacementDevice);
  void *device_addr = device_args.args_data;  // VA地址（特定场景使用）

  // 填充args内容到 args_buf
  // ...

  return GRAPH_SUCCESS;
}
```

**关键变更说明**：
- UpdateHostArgsContext → UpdateArgsContext（去掉Host）
- GetHostArgsBuffer/GetHostArgsSize/GetDeviceArgs → GetKernelArgs(Placement)（合并为一个接口）
- 返回类型从 `void*` 改为 `const KernelArgs&`（通过 AdditionalOutput 获取）
### 功能需求3：LaunchKernel与Context交互流程（Mode B）

#### 1. 介绍

Mode B算子通过 `LaunchKernel(func, dim, args, cfg, stream)` 调用 KernelLauncher，args 为 KernelArgs 结构体（包含 args_data、args_size、placement），cfg 为 kernel launch 配置，stream 为执行流。Context通过AdditionalOutput携带KernelArgs信息。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| func | 算子 | kernel函数句柄（aclrtFuncHandle类型） |
| block_dim | 算子 | kernel block维度 |
| args | 算子 | KernelArgs结构体（args_data + args_size + placement） |
| cfg | 算子 | kernel launch配置（aclrtLaunchKernelCfg*，当前传nullptr） |
| stream | 算子 | 执行流（rtStream类型） |
| Context AdditionalInputs | Distribute构造 | kDeviceAllocator, kStream, kKernelLauncher |

#### 3. 处理

**完整交互流程（Distribute → Execute → LaunchKernel）**：

```
Distribute阶段:
  CustomTaskInfo::Distribute():
    ├─ dynamic_cast<ArgsUpdateSinkableOp*>检测Mode B
    ├─ 构造 kernel_launcher_ = make_unique<SinkOpKernelLauncher>(this)
    ├─ 构造 eager_context_holder_
    │   Inputs: [input tensors][output tensors]
    │   AdditionalInputs: {sink_only_allocator_, stream_, kernel_launcher_.get()}
    │   Outputs: [output tensors][ws_vec, kernel_args_host_, kernel_args_device_]
    ├─ 调用 eager_execute_op_ptr->Execute(eager_context)
    │

Execute阶段（算子内部）:
  算子Execute():
    ├─ 构造 KernelArgs args（args_data, args_size, placement）
    ├─ stream = ctx->GetStream()
    ├─ ctx->LaunchKernel(func, block_dim, args, cfg, stream)
    │

LaunchKernel调用链（Context → KernelLauncher）:
  EagerOpExecutionContext::LaunchKernel(func, dim, args, cfg, stream):
    ├─ 从 Context 获取 KernelLauncher:
    │   - launcher = GetInputValue(kKernelLauncher)
    ├─ 调用 launcher->Launch(func, dim, args, cfg, stream)
    │   → SinkOpKernelLauncher::Launch（虚函数）
    │   → CustomTaskInfo::DoLaunchKernel（非静态方法）
    │

CustomTaskInfo::DoLaunchKernel（Mode B重载）:
  ├─ VaPoolManager::Allocate(args.args_size, result)
  │   → kernel_args_host_.args_data = result.host_addr
  │   → kernel_args_host_.args_size = args.args_size
  │   → kernel_args_host_.placement = Placement::kPlacementHost
  │   → kernel_args_device_.args_data = result.va_ptr
  │   → kernel_args_device_.args_size = args.args_size
  │   → kernel_args_device_.placement = Placement::kPlacementDevice
  │   → segment_id_ = result.segment_id
  ├─ 根据 args.placement 选择拷贝方式:
  │   ├─ kPlacementHost: memcpy_s(host_addr, args.args_data, args.args_size)
  │   ├─ kPlacementDevice: aclrtMemcpy(host_addr, args.args_data, ACL_MEMCPY_DEVICE_TO_HOST)
  ├─ 填充 AdditionalOutput:
  │   ├─ MutableOutput(kKernelArgsHost)->Set(&kernel_args_host_)
  │   ├─ MutableOutput(kKernelArgsDevice)->Set(&kernel_args_device_)
  ├─ aclrtLaunchKernelV2(func, dim, va_ptr, args.args_size, cfg, stream)
  │   // cfg需要static_cast<aclrtLaunchKernelCfg*>转ACL类型
  └─ return GRAPH_SUCCESS
```

**Context 携带的 AdditionalOutput 信息（Mode B）**：

| AdditionalOutputIndex | 值 | 用途 |
|----------------------|-----|------|
| kWorkSpace (0) | ws_vec | workspace地址vector |
| kKernelArgsHost (1) | kernel_args_host_ | KernelArgs host侧 |
| kKernelArgsDevice (2) | kernel_args_device_ | KernelArgs device侧 |

**关键设计变更**：
- KernelArgs 通过 AdditionalOutput 传递（kKernelArgsHost/kKernelArgsDevice）
- UpdateArgsContext 通过 GetKernelArgs(Placement) 获取
- 不再使用 ArgsMemoryInfo 结构体和 placeholder 机制
- cfg 参数位置：在 args 后面、stream 前面（与 aclrtLaunchKernelV2 一致）
- 参数类型：func 为 aclrtFuncHandle，stream 为 rtStream

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| kernel执行 | device | rt model捕获VA指针 |
| KernelArgs填充 | Context AdditionalOutputs | host/device KernelArgs已填充 |
| kernel_args_host_ | CustomTaskInfo | host args KernelArgs |
| kernel_args_device_ | CustomTaskInfo | device args KernelArgs |
| segment_id_ | CustomTaskInfo | 所属segment（用于地址合并） |

---

### 功能需求4：CustomTaskInfo Mode B刷新流程

#### 1. 介绍

CustomTaskInfo在UpdateHostArgs中判断模式，Mode B手动更新I/O地址并调用operator callback。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| active_mem_base_addr | ModelArgsManager | 最新的内存基址数组 |
| host_args | ModelArgsManager | args表的host侧地址 |
| args_update_op_ | Distribute | dynamic_cast获得的ArgsUpdateSinkableOp指针 |
| args_io_addrs_updater_ | Init | allocation_id映射 |

#### 3. 处理

```cpp
Status CustomTaskInfo::UpdateHostArgs(
    const std::vector<uint64_t> &active_mem_base_addr,
    void *const host_args,
    const size_t host_args_max_len) {

  // 判断是否Mode B
  if (args_update_op_ == nullptr) {
    // Mode A：刷新信息已通过GetTaskArgsRefreshInfos返回
    return SUCCESS;
  }

  // Mode B：手动更新I/O地址 + operator callback

  // 步骤1：获取allocation映射
  std::vector<MemAllocationAndOffset> mem_allocs;
  args_io_addrs_updater_.GetArgsMemAllocationAndOffset(mem_allocs);

  // 步骤2：手动更新Input地址到EagerContext（强转后）
  UpdateArgsContext* ctx = reinterpret_cast<UpdateArgsContext*>(eager_context_holder_.context_);

  for (size_t i = 0; i < input_count_; i++) {
    const auto &alloc = mem_allocs[i];
    uint64_t new_addr = active_mem_base_addr[alloc.id] + alloc.offset;
    ctx->MutableInput(i)->Set(ValueToPtr(new_addr), nullptr);
  }

  // 步骤3：手动更新Output地址到EagerContext
  for (size_t i = 0; i < output_count_; i++) {
    const auto &alloc = mem_allocs[input_count_ + i];
    uint64_t new_addr = active_mem_base_addr[alloc.id] + alloc.offset;
    ctx->MutableOutput(i)->Set(ValueToPtr(new_addr), nullptr);
  }

  // 步骤4：workspace地址不更新（固定地址，通过AdditionalOutput获取）
  // 获取方式：ctx->GetOutputPointer<std::vector<GertMemBlock*>>(kWorkSpace)

  // 步骤5：调用operator callback
  graphStatus ret = args_update_op_->UpdateHostArgs(ctx);
  if (ret != GRAPH_SUCCESS) {
    GELOGE(FAILED, "UpdateHostArgs callback failed, op=%s, ret=%d",
           op_desc_->GetName().c_str(), ret);
    return FAILED;
  }

  return SUCCESS;
}
```

**关键流程**：
1. 判断模式：`args_update_op_ != nullptr`标识为Mode B
2. 获取allocation映射：`mem_allocs[i] = {id, offset, type}`（含workspace，mem_type=kMemoryTypeFix）
3. 计算新地址：`new_addr = active_mem_base_addr[id] + offset`
4. **更新EagerContext中的Tensor地址**：
   - `chain = MutableInput(io_index)`
   - `tensor = chain->GetPointer<Tensor>()`
   - `tensor->SetData(new_addr)`（更新Tensor内部地址字段）
5. workspace地址不更新：地址固定，mem_type=kMemoryTypeFix
6. 调用callback：`args_update_op_->UpdateHostArgs(ctx)`

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| I/O地址更新 | eager_context_holder_ | Context中的I/O地址已更新为最新值（通过强转后的ctx） |
| Args内容 | host_args | 算子通过callback填充args内容 |
| 刷新状态 | ModelArgsManager | 返回刷新成功/失败状态 |

---

### 功能需求5：Workspace固定传递机制

#### 1. 介绍

Workspace通过AdditionalOutput（AdditionalOutputIndex::kWorkSpace）传递，地址固定不变，Mode B不刷新workspace地址。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| workspace_addrs_ | RuntimeParam | ModelUtils::GetWorkspaceDataAddrsValue获取 |
| workspace_mem_types_ | RuntimeParam | workspace内存类型 |

#### 3. 处理

```cpp
// Distribute时构造context
CustomTaskInfo::Distribute() {
  // ...

  // 构造 KernelLauncher
  kernel_launcher_ = std::make_unique<SinkOpKernelLauncher>(this);

  // 构造eager_context_holder（使用AdditionalOutput）
  eager_context_holder_ = gert::KernelRunContextBuilder()
      .Inputs(GetHoldersRawPtr(inputs_holder))  // Normal inputs: [inputs][outputs]
      .Inputs({sink_only_allocator_, stream_, kernel_launcher_.get()})  // AdditionalInputs
      .Outputs(GetHoldersRawPtr(outputs_holder))
      .Outputs({&ws_vec, &kernel_args_host_, &kernel_args_device_})  // AdditionalOutputs
      .Build(op_desc_);
}

// DoLaunchKernel时填充AdditionalOutput
CustomTaskInfo::DoLaunchKernel(...) {
  // ...
  // 填充 AdditionalOutput
  MutableOutput(kKernelArgsHost)->Set(&kernel_args_host_);
  MutableOutput(kKernelArgsDevice)->Set(&kernel_args_device_);
}
```

**AdditionalOutput布局（Execute和UpdateHostArgs共用）**：

```
eager_context_holder（Execute和UpdateHostArgs共用）：
Normal Input布局：[inputs][outputs]
Additional Input布局：
  [kDeviceAllocator, kStream, kKernelLauncher]  // 3个固定
Normal Output布局：[output tensors]
Additional Output布局：
  [kWorkSpace]              // workspace地址vector
  [kKernelArgsHost]         // KernelArgs host侧
  [kKernelArgsDevice]       // KernelArgs device侧

UpdateArgsContext接口实现方式：
- GetInputTensor：继承自EagerOpExecutionContext
- GetOutputTensor：继承自EagerOpExecutionContext
- GetWorkspaceAddr：调用继承的GetOutputPointer<std::vector<uintptr_t>>(kWorkSpace)
- GetKernelArgs：调用继承的GetOutputPointer<std::vector<KernelArgs>>(kKernelArgsHost/kKernelArgsDevice)
```

**Workspace地址获取（代码实现）**：

```cpp
// UpdateArgsContext::GetWorkspaceAddr实现（update_args_context.cc）
std::vector<uintptr_t>& UpdateArgsContext::GetWorkspaceAddr() const {
  auto additional_output_start = GetAdditionalOutputStartIndex();
  if (additional_output_start < 0) {
    return empty_addr_vector;
  }

  auto* ws_vec = GetOutputPointer<std::vector<uintptr_t>>(
      static_cast<size_t>(additional_output_start) +
      static_cast<size_t>(AdditionalOutputIndex::kWorkSpace));

  return ws_vec != nullptr ? *ws_vec : empty_addr_vector;
}

// 算子在UpdateHostArgs中获取workspace地址（调用接口）
auto& workspace_addrs = ctx->GetWorkspaceAddr();
uintptr_t workspace_addr = workspace_addrs.empty() ? 0 : workspace_addrs[0];
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| Workspace地址 | EagerContext | 通过AdditionalOutput传递，地址固定不变 |

---

### 功能需求5：AdditionalInput扩展（Placeholder机制）

#### 1. 介绍

Mode B通过placeholder机制传递host args信息：Distribute时预留nullptr占位，LaunchKernel时填充真实值，UpdateHostArgs时算子通过便捷接口获取。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| host_args_addr_ | VaPoolManager::Allocate（LaunchKernel时） | host args buffer地址 |
| args_size_ | LaunchKernel传入（LaunchKernel时） | args大小 |
| device_args_addr_ | VaPoolManager::Allocate（LaunchKernel时） | device args VA地址 |

#### 3. 处理

**Distribute时预留placeholder**：

```cpp
// CustomTaskInfo::Distribute()
// Mode B分支
if (args_update_op != nullptr) {
  // 新增：构造 KernelLauncher
  kernel_launcher_ = std::make_unique<SinkOpKernelLauncher>(this);

  // kKernelLauncher + kArgsMemoryInfo placeholder（索引 3）
  additional_inputs = {sink_only_allocator_.get(), stream_,
                       kernel_launcher_.get(),
                       nullptr};  // kArgsMemoryInfo placeholder
  GELOGI("Mode B operator detected, reserving ArgsMemoryInfo placeholder");
}

eager_context_holder_ = gert::KernelRunContextBuilder()
    .Inputs(GetHoldersRawPtr(inputs_holder))
    .Inputs(additional_inputs)  // 4个参数（前3个固定，第4个placeholder）
    .Outputs(GetHoldersRawPtr(outputs_holder))
    .Outputs({&ws_vec})
    .Build(op_desc_);
```

**DoLaunchKernel时填充placeholder**：

```cpp
// CustomTaskInfo::DoLaunchKernel（Mode B分支）

// 填充 args_memory_info_ 成员变量
args_memory_info_.host_addr = result.host_addr;
args_memory_info_.args_size = args.args_size;
args_memory_info_.device_addr = result.va_ptr;

// 填充 kArgsMemoryInfo placeholder（索引 3）
auto* eager_context = reinterpret_cast<gert::EagerOpExecutionContext*>(eager_context_holder_.context_);
if (eager_context != nullptr) {
  const auto compute_node_info = eager_context->GetComputeNodeInfo();
  if (compute_node_info != nullptr) {
    size_t additional_input_start = static_cast<size_t>(compute_node_info->GetInputsNum());

    // Update kArgsMemoryInfo (index 3)
    auto* chain_args_info = eager_context_holder_.context_->MutableInput(additional_input_start + 3U);
    if (chain_args_info != nullptr) {
      chain_args_info->Set(&args_memory_info_, nullptr);
    }
  }
}
```

**UpdateHostArgs时获取填充后的值**：

```cpp
// UpdateHostArgsContext便捷接口（算子调用，签名不变）

inline uintptr_t GetHostArgsBuffer() const {
  auto additional_input_start = GetAdditionalInputStartIndex();
  if (additional_input_start < 0) {
    return 0;
  }
  auto* args_info = GetInputValue<ArgsMemoryInfo*>(
      static_cast<size_t>(additional_input_start) +
      static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
  return args_info != nullptr ? reinterpret_cast<uintptr_t>(args_info->host_addr) : 0;
}

inline size_t GetHostArgsSize() const {
  auto additional_input_start = GetAdditionalInputStartIndex();
  if (additional_input_start < 0) {
    return 0;
  }
  auto* args_info = GetInputValue<ArgsMemoryInfo*>(
      static_cast<size_t>(additional_input_start) +
      static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
  return args_info != nullptr ? args_info->args_size : 0;
}

inline uintptr_t GetDeviceArgs() const {
  auto additional_input_start = GetAdditionalInputStartIndex();
  if (additional_input_start < 0) {
    return 0;
  }
  auto* args_info = GetInputValue<ArgsMemoryInfo*>(
      static_cast<size_t>(additional_input_start) +
      static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
  return args_info != nullptr ? reinterpret_cast<uintptr_t>(args_info->device_addr) : 0;
}
```

**关键设计点**：
- **Placeholder机制**：Distribute时为nullptr，DoLaunchKernel时填充 ArgsMemoryInfo 指针
- **时机分离**：args地址在LaunchKernel时由VaPoolManager分配，Distribute时尚未分配
- **Context复用**：Execute和UpdateHostArgs共用同一个eager_context_holder_
- **填充时机**：DoLaunchKernel 通过 MutableInput 填充 args_memory_info_ 指针（索引 3）
- **args_memory_info_生命周期**：为CustomTaskInfo成员变量，Graph级生命周期，保证UpdateHostArgs时指针有效
- **便捷接口签名不变**：算子调用方式不变，内部从 ArgsMemoryInfo 结构体获取字段

#### 4. 输出

### 功能需求6：ArgsIoAddrsUpdater地址映射建立

#### 1. 介绍

ArgsIoAddrsUpdater.Init建立allocation_id映射，Mode A+B共用，但刷新行为不同。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| logical_mem_allocations | DavinciModel | 内存allocation数组 |
| all_addrs | CustomTaskInfo | [inputs][outputs]地址数组（不包含workspace） |
| input_mem_types_ | RuntimeParam | input内存类型（指示刷新范围） |

#### 3. 处理

```cpp
// Mode B分支（Distribute后，Execute完成）
if (args_update_op != nullptr) {
  // Mode B: ArgsIoAddrsUpdater for allocation mapping (I/O + workspace)
  std::vector<uint64_t> logical_addrs;
  logical_addrs.insert(logical_addrs.end(), input_data_addrs_.begin(), input_data_addrs_.end());
  logical_addrs.insert(logical_addrs.end(), output_data_addrs_.begin(), output_data_addrs_.end());

  // **workspace_addr加入logical_addrs**（mem_type=kMemoryTypeFix）
  if (workspace_addr != 0U) {
    logical_addrs.push_back(workspace_addr);
  }

  std::vector<uint64_t> mem_types;
  mem_types.insert(mem_types.end(), input_mem_types_.begin(), input_mem_types_.end());
  mem_types.insert(mem_types.end(), output_mem_types_.begin(), output_mem_types_.end());

  // **workspace使用kMemoryTypeFix标记**（地址固定，不刷新）
  if (workspace_addr != 0U) {
    mem_types.push_back(static_cast<uint64_t>(MemoryAppType::kMemoryTypeFix));
  }

  GE_ASSERT_SUCCESS(args_io_addrs_updater_.Init(davinci_model_->GetLogicalMemAllocation(),
                                                 logical_addrs, mem_types, op_info));
  args_update_op_ = args_update_op;
}
```

**关键差异**：
- **Mode A**：GenArgsRefreshInfos返回刷新信息，ModelArgsManager统一刷新args表（仅I/O地址）
- **Mode B**：GetArgsMemAllocationAndOffset获取映射（I/O + workspace），手动更新I/O地址
- **Workspace**：Mode B workspace_addr加入logical_addrs（mem_type=kMemoryTypeFix），地址固定，不参与刷新

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| allocation映射 | v_mem_allocation_id_and_offset_ | `{id, offset, type}`数组（含I/O+workspace） |

---

## 非功能需求

### 可维护性

1. **接口清晰**：ArgsUpdateSinkableOp接口明确，算子只需实现UpdateHostArgs方法
2. **Context复用**：UpdateArgsContext无新增成员，复用EagerOpExecutionContext接口
3. **职责分离**：
   - ArgsIoAddrsUpdater：建立allocation映射
   - CustomTaskInfo：判断模式，手动更新I/O地址
   - ArgsUpdateSinkableOp：算子自主刷新args内容

### 可测试性

1. **接口Mock**：可Mock UpdateArgsContext验证算子实现
2. **刷新验证**：可通过Mock ModelArgsManager验证I/O地址更新正确性
3. **workspace验证**：验证workspace地址固定不变

### 可靠性

1. **错误处理**：UpdateHostArgs callback失败返回明确错误码
2. **地址验证**：算子应检查GetInputTensor返回值（nullptr检查）
3. **Workspace验证**：workspace地址固定，算子不应尝试更新

### 平台化要求

- Mode B特性涉及Runtime接口（aclrtReserveMemAddress），需确认各芯片平台DRV支持能力
- VA→PA刷新机制依赖rtDevVA2PA，需确认平台兼容性

### 特性交叉分析

详见 [cross_feature_check.md](cross_feature_check.md)，本节逐项分析：

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态Shape | 适用 | **核心场景**，Mode B用于静态shape自定义算子（如HCCL），走V1 TaskSink路径，args VA绑定后地址刷新生效 |
| 动态Shape | 适用 | 走V2动态路径，每次Execute直接launch，不使用地址刷新，UpdateHostArgs不触发 |
| 动态Shape静态子图 | 适用 | 自定义算子在静态子图中时，通过DavinciModelKernel走V1路径，CustomTaskInfo在Distribute中完成VA绑定。UpdateHostArgs在执行时触发，无需传递额外数据 |
| 离线场景（atc编译） | 适用 | ArgsUpdateSinkableOp接口在编译期识别，算子注册信息包含接口类型 |
| 在线场景（框架适配） | 适用 | 自定义算子通过EagerExecuteOp+ArgsUpdateSinkableOp注册，框架适配层需识别接口并路由到对应处理分支 |

**关键交叉场景分析（动态Shape静态子图）**：
- Mode B不涉及跨v2→v1边界数据传递
- ArgsUpdateSinkableOp接口识别在加载期（dynamic_cast）
- CustomTaskInfo::UpdateHostArgs在执行期触发，无需在DavinciModelCreate时传递额外数据

---

## 性能

### 模型编译时长

- **加载阶段新增**：
  - ArgsIoAddrsUpdater.Init（~μs级，allocation映射建立）
  - UpdateHostArgsContext构造（~μs级，复用KernelRunContextBuilder）
  - dynamic_cast判断模式（~μs级）
- **预计影响**：< 1ms（相比Mode A无明显额外开销）

### OM大小和加载占用内存

- **无新增OM字段**：UpdateHostArgsContext在运行时构造，不序列化到OM
- **内存占用**：无新增成员（UpdateHostArgsContext通过强转使用，不需要额外holder）
- **预计影响**：零额外内存占用（强转方式节省内存）

### 执行性能

- **地址变化时**：
  - 手动更新I/O地址（~μs级，数个字段写入）
  - operator callback（算子函数调用，取决于算子实现）
  - 无动态内存分配、无日志、无时间戳获取
- **地址未变化时**：
  - UpdateHostArgs不触发（ModelArgsManager降级为kNoNeedUpdate）
  - **零开销**（Mode B判断后直接返回）
- **对比Mode A**：
  - Mode A：ModelArgsManager统一刷新args表（无算子参与）
  - Mode B：算子callback参与刷新（增加μs级调用开销）
  - **结论**：Mode B性能略低于Mode A（但operator-controlled场景必须）

---

## 接口设计

### 新增/修改接口描述

#### Placement 枚举和 KernelArgs 结构体

**头文件**：`inc/graph_metadef/external/exe_graph/runtime/kernel_launcher.h`

```cpp
enum Placement {
  kPlacementHost = 0,     // host data addr
  kPlacementDevice = 1,   // device data addr
  kPlacementEnd,
};

struct KernelArgs {
  void *args_buf;
  size_t args_size;
  Placement placement;
};
```

**接口说明**：
- `Placement`：标识 args_buf 内存位置
  - `kPlacementHost`：args_buf 为 host 内存，使用 memcpy_s 拷贝
  - `kPlacementDevice`：args_buf 为 device 内存，使用 aclrtMemcpy D2H 拷贝
- `KernelArgs`：封装 Mode B Launch 参数（args_buf + args_size + placement），无默认值

#### ArgsUpdateSinkableOp接口

**头文件**：`inc/graph_metadef/external/graph/custom_op.h`

```cpp
class ArgsUpdateSinkableOp : virtual public BaseCustomOp {
 public:
  virtual graphStatus UpdateHostArgs(UpdateHostArgsContext *ctx) = 0;
};
```

**接口说明**：
- 算子继承接口标识为Mode B
- UpdateHostArgs为纯虚函数，算子必须实现
- Context提供I/O地址获取接口

#### UpdateArgsContext接口

**头文件**：`inc/graph_metadef/external/exe_graph/runtime/update_args_context.h`

```cpp
class UpdateArgsContext : public EagerOpExecutionContext {
 public:
  // 继承EagerOpExecutionContext，新增2个接口
  
  // 获取KernelArgs（用于填充args内容）
  const std::vector<KernelArgs>& GetKernelArgs(Placement placement) const;
  
  // 获取workspace地址vector
  std::vector<uintptr_t>& GetWorkspaceAddr() const;
};
```

**接口说明**：
- **新增2个接口**：通过AdditionalOutput获取KernelArgs和Workspace地址
- `GetKernelArgs(placement)`：
  - `kPlacementHost`：获取host侧KernelArgs vector，用于填充args内容
  - `kPlacementDevice`：获取device侧KernelArgs vector（VA地址）
  - 返回 `const std::vector<KernelArgs>&`
- `GetWorkspaceAddr()`：获取workspace地址vector，地址固定不变
- **I/O地址获取**：通过继承的 `GetInputTensor(io_index)->GetAddr()` 和 `GetOutputTensor(io_index)->GetAddr()` 获取
- **保持POD约束**：无新增成员变量（仅新增方法）
- CustomTaskInfo内部使用父类接口：`MutableInput/MutableOutput`更新地址

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | **是**，ArgsUpdateSinkableOp和UpdateArgsContext接口需评审（算子可见） |
| 接口说明 | 是否需要补充资料说明 | **是**，需提供算子迁移指南（Mode A vs Mode B选择），说明接口使用方式 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值 | **是**，2个新增接口原型、功能、返回值已明确 |
| 接口兼容 | 接口行为兼容性 | **是**，新增接口为追加式，EagerExecuteOp已有子类零改造 |
| 接口兼容 | 接口有无兼容性 | **是**，新接口在老版本框架上编译失败（编译期可检测） |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | **是**，UpdateHostArgs仅在执行时调用（静态路径） |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | **是**，算子返回GRAPH_FAILED，框架记录日志 |
| 接口约束 | 是否需要设计单独的测试用例 | **是**，需测试算子callback、GetKernelArgs、GetWorkspaceAddr、workspace固定 |

---

## 软件设计

### 关键数据结构

#### CustomTaskInfo新增成员

```cpp
class CustomTaskInfo : public TaskInfo {
 private:
  // 已有成员
  std::vector<uint64_t> input_data_addrs_;
  std::vector<uint64_t> output_data_addrs_;
  std::vector<uint64_t> workspace_addrs_;
  gert::KernelContextHolder eager_context_holder_;

  // Mode B新增成员
  ArgsUpdateSinkableOp *args_update_op_ = nullptr;  // Distribute中dynamic_cast获得
  ArgsIoAddrsUpdater args_io_addrs_updater_;         // Mode A+B共用
  size_t input_count_ = 0;       // 从op_desc获取
  size_t output_count_ = 0;      // 从op_desc获取
};
```

**成员说明**：
- `args_update_op_`：非nullptr标识为Mode B
- `args_io_addrs_updater_`：建立allocation_id映射（Mode A+B共用）
- `input_count_/output_count_`：用于索引mem_allocs数组
- **不需要新增update_host_args_ctx_holder_**：直接强转eager_context_holder_.context_为UpdateHostArgsContext*
- **UpdateHostArgsContext新增6个便捷接口**：GetInputTensorAddr/GetOutputTensorAddr/GetWorkspaceAddr/GetHostArgsBuffer/GetHostArgsSize/GetDeviceArgs

#### MemAllocationAndOffset结构

```cpp
struct MemAllocationAndOffset {
  size_t id;      // allocation_id（用于获取active_mem_base_addr[id]）
  uint64_t offset; // 偏移量
  MemAllocation::Type type;
};
```

**用途**：计算新地址 `new_addr = active_mem_base_addr[id] + offset`

### 关键技术/算法

#### Allocation映射建立

```cpp
// ArgsIoAddrsUpdater::Init伪代码
for (size_t io_index = 0; io_index < logical_addrs.size(); io_index++) {
  uint64_t addr = logical_addrs[io_index];

  // 在logical_mem_allocations中查找包含addr的allocation
  size_t id = FindAllocationId(logical_mem_allocations, addr);

  // 计算offset
  uint64_t offset = addr - logical_mem_allocations[id].logical_addr;

  v_mem_allocation_id_and_offset_.emplace_back(id, offset, type);
}
```

**查找算法**：二分查找（logical_mem_allocations已排序）

#### 地址计算公式

```cpp
// Mode B手动更新I/O地址（UpdateHostArgs中）
// 直接强转eager_context_holder_.context_为UpdateHostArgsContext*
UpdateHostArgsContext* ctx = reinterpret_cast<UpdateHostArgsContext*>(eager_context_holder_.context_);

for (size_t i = 0; i < input_count_; i++) {
  const auto &alloc = mem_allocs[i];
  uint64_t new_addr = active_mem_base_addr[alloc.id] + alloc.offset;
  ctx->MutableInput(i)->Set(ValueToPtr(new_addr), nullptr);
}
```

**关键**：`new_addr = active_mem_base_addr[allocation_id] + offset`

### 流程设计

#### Distribute流程（Mode B分支）

```
CustomTaskInfo::Distribute():
  ├─ dynamic_cast<ArgsUpdateSinkableOp*>(custom_op_ptr) → args_update_op_
  ├─ 从op_desc获取input_count_, output_count_
  ├─ 构造 kernel_launcher_ = make_unique<SinkOpKernelLauncher>(this)
  ├─ 构造 inputs_holder 和 outputs_holder（Tensor holders）
  ├─ 构造 ws_vec（workspace vector，初始为空）
  ├─ if (args_update_op_ != nullptr):  // Mode B分支
  │    ├─ 构造 additional_inputs（placeholder机制）:
  │    │    {sink_only_allocator_.get(), stream_, kernel_launcher_.get(),
  │    │     nullptr}  // kArgsMemoryInfo placeholder（索引 3）
  │    ├─ 构造 eager_context_holder（Execute和UpdateHostArgs共用）
  │    │    Inputs: [inputs][outputs][allocator,stream,launcher,placeholder]
│    │    Outputs: [output_tensors][ws_vec（AdditionalOutput）]
   │    ├─ 调用 args_update_op_ptr->Execute(eager_context_holder_.context_)
   │    │    → Execute内部：算子构造 KernelArgs args{buf, size, placement}
   │    │    → Execute内部：ctx->LaunchKernel(func, dim, args)
   │    │    → LaunchKernel内部：
   │    │         ├─ 从Context获取 KernelLauncher 指针、stream
   │    │         ├─ 调用 launcher->Launch(func, dim, args, stream)
   │    │         ├─ SinkOpKernelLauncher::Launch → task_info_->DoLaunchKernel
   │    │         ├─ VaPoolManager::Allocate(args.args_size, result)
   │    │         ├─ 根据 args.placement 选择拷贝方式:
   │    │         │    kPlacementHost: memcpy_s(host_addr, args.args_buf, args.args_size)
   │    │         │    kPlacementDevice: aclrtMemcpy D2H(host_addr, args.args_buf)
   │    │         ├─ 填充 args_memory_info_ 成员变量
   │    │         ├─ 存储 segment_id（用于后续地址合并）
   │    │         ├─ 填充placeholder（索引 3）:
   │    │         │    MutableInput(additional_start+3)->Set(&args_memory_info_)
   │    │         ├─ aclrtLaunchKernelWithConfig(...)
   │    ├─ ArgsIoAddrsUpdater::Init（Execute后）
   │    │    - logical_addrs: [inputs][outputs][workspace（可选）]
   │    │    - mem_types: [input_types][output_types][kMemoryTypeFix（workspace）]
   │    │    - workspace_addr加入logical_addrs，但mem_type=kMemoryTypeFix标记固定
  │    ├─ args_update_op_非nullptr标识为Mode B
  └─ else:  // Mode A分支（已在Mode A文档描述）
       └─ ...
```

**关键设计**：
- **Placeholder机制**：Distribute时预留nullptr占位，DoLaunchKernel时填充 ArgsMemoryInfo 指针
- **一个holder两用**：eager_context_holder_用于Execute和UpdateHostArgs
- **Context强转**：UpdateHostArgs时直接强转eager_context_holder_.context_为UpdateHostArgsContext*
- **节省内存**：不需要重新构造holder（UpdateHostArgsContext无新增成员，内存布局一致）
- **args_memory_info_生命周期**：为CustomTaskInfo成员变量，Graph级生命周期，保证UpdateHostArgs时指针有效
- **Placement拷贝**：根据 args.placement 选择 memcpy_s（host）或 aclrtMemcpy D2H（device）

#### UpdateHostArgs流程（Mode B分支）

```
ModelArgsManager::RefreshArgs():
  ├─ CalcUpdatePolicy() → up_
  ├─ if (up_ >= kUpdateModelIo):
  │    ├─ for each task_info in update_datas:
  │    │    task_info->UpdateHostArgs(active_mem_base_addr, size)
  │    │
  │    │    CustomTaskInfo::UpdateHostArgs(active_mem_base_addr, size):
  │    │      ├─ if (args_update_op_ == nullptr): return SUCCESS  // Mode A不处理
  │    │      ├─ args_io_addrs_updater_.GetArgsMemAllocationAndOffset(mem_allocs)
  │    │      ├─ **更新Context中的I/O Tensor地址**:
  │    │      │    for (io_index < mem_allocs.size()):
  │    │      │      ├─ allocation_id = mem_allocs[io_index].id
  │    │      │      ├─ offset = mem_allocs[io_index].offset
  │    │      │      ├─ new_addr = active_mem_base_addr[allocation_id] + offset
  │    │      │      ├─ if (io_index < input_count_):
  │    │      │      │    chain = MutableInput(io_index)
  │    │      │      │    tensor = chain->GetPointer<Tensor>()
  │    │      │      │    tensor->SetData(new_addr)  // 更新input tensor地址
  │    │      │      ├─ else (output):
  │    │      │      │    chain = GetOutput(io_index - input_count_)
  │    │      │      │    tensor = chain->GetPointer<Tensor>()
  │    │      │      │    tensor->SetData(new_addr)  // 更新output tensor地址
  │    │      │      注：workspace不更新（地址固定，mem_allocs中mem_type=kMemoryTypeFix）
  │    │      ├─ **Context强转并调用operator callback**:
│    │      │    ctx = reinterpret_cast<UpdateHostArgsContext*>(eager_context_holder_.context_)
   │    │      │    args_update_op_->UpdateHostArgs(ctx)
   │    │      │      ├─ 算子获取更新后的I/O地址：GetInputTensorAddr(io_index)
   │    │      │      ├─ 算子获取workspace地址：GetWorkspaceAddr()
   │    │      │      ├─ 算子获取args buffer信息：GetHostArgsBuffer/GetHostArgsSize/GetDeviceArgs
   │    │      │      ├─ 算子填充args内容到host_args_buffer
   │    │      │      └─ return GRAPH_SUCCESS
   │    │      └─ return SUCCESS
   │    └─ ModelArgsManager按segment_id合并地址并H2D  // H2D由ModelArgsManager负责
   └─ else (up_ == kNoNeedUpdate):
        └─ 不触发UpdateHostArgs（零开销）
```

**Context复用机制详解**：

```
CustomTaskInfo::UpdateHostArgs():
  ├─ **复用 eager_context_holder_**（与Execute共用）
  │   - Distribute时构造：Inputs含placeholder
  │   - LaunchKernel时填充：placeholder → 真实值
  │   - UpdateHostArgs时使用：算子获取已填充的值
  ├─ **更新I/O Tensor地址**:
  │   - Context中存储Tensor对象，Tensor内部有地址字段
  │   - 通过MutableInput/MutableOutput获取Chain
  │   - Chain->GetPointer<Tensor>()获取Tensor指针
  │   - Tensor->SetData(new_addr)更新地址
  ├─ **强转为UpdateHostArgsContext**:
  │   - reinterpret_cast强转（内存布局完全一致）
  │   - UpdateHostArgsContext无新增成员，只是新增便捷接口
  │   - 算子调用便捷接口获取已更新的地址和args信息
  └─ **算子UpdateHostArgs callback**:
      - Context已包含最新I/O地址和args buffer信息
      - 算子直接使用，无需关心地址计算
```

**关键设计点**：
- **Context复用**：Execute和UpdateHostArgs共用同一个eager_context_holder_，节省内存
- **地址更新在callback前**：框架先更新I/O地址，算子在callback中获取已更新的地址
- **workspace固定**：workspace地址不变，不参与地址更新（mem_type=kMemoryTypeFix）
- **args buffer已填充**：LaunchKernel时填充placeholder，UpdateHostArgs时算子直接获取

### 对子模块的修改

| 模块 | 修改内容 | 是否需通知MDE |
|------|----------|--------------|
| CustomTaskInfo | 新增args_update_op_成员<br>新增UpdateHostArgs override（Mode B分支）<br>Distribute时扩展AdditionalInput（3个新增索引） | 否（内部实现） |
| ArgsIoAddrsUpdater | 无修改（GetArgsMemAllocationAndOffset已有） | 否 |
| ModelArgsManager | 无修改（UpdateHostArgs调用已有） | 否 |
| EagerOpExecutionContext | 扩展AdditionalInputIndex枚举（3个新增索引） | **是**（接口变更，需评审） |

### 错误处理

#### 系统错误

| 错误场景 | 处理方式 | 错误码 |
|----------|----------|--------|
| VA allocation failure | VaPoolManager::Allocate失败，LaunchKernel返回FAILED | FAILED |
| workspace地址获取失败 | GetWorkspaceAddr返回nullptr（index越界或ws_vec为空），算子需检查 | - |
| GetHostArgsBuffer返回nullptr | 非静态路径或buffer未分配，算子不应写入 | - |
| ArgsIoAddrsUpdater.Init失败 | Init返回FAILED，模型加载失败 | FAILED |

#### 接口错误

| 错误场景 | 处理方式 | 错误码 |
|----------|----------|--------|
| UpdateHostArgs callback失败 | 记录日志，返回FAILED | FAILED |
| Operator未实现ArgsUpdateSinkableOp | dynamic_cast返回nullptr，判定为Mode A或不支持 | SUCCESS |
| GetInputTensor越界 | 返回nullptr，算子需检查返回值 | - |

---

## 安全检查

### 编码军规

参考 [编码军规.md](编码军规.md)

### 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| 是否涉及资源生命周期管理 | eager_context_holder_生命周期为CustomTaskInfo级（模型级），需要在Release中清理 | **是**，需在Release中reset |
| 是否创建新线程 | 无新线程创建 | **否** |
| 是否修改枚举定义 | 扩展AdditionalInputIndex枚举（新增3个索引），需确认兼容性 | **是**，老版本可能不支持新索引 |

---

## 兼容性检查

### 老OM在新版本执行

- **兼容性保证**：Mode B算子在老OM中不存在ArgsUpdateSinkableOp接口，框架判定为Mode A或不支持，不影响执行

### 新OM在老版本执行

- **编译期检测**：ArgsUpdateSinkableOp接口在老版本框架不存在，编译失败（算子需等待框架升级）

---

## DT设计

### 测试边界

**测试入口**：
- CustomTaskInfo::UpdateHostArgs接口
- ArgsUpdateSinkableOp::UpdateHostArgs接口

**测试出口**：
- 验证I/O地址更新正确性（GetInputTensor返回最新地址）
- 验证workspace地址固定不变
- 验证operator callback触发正确性

**打桩模块**：
- Mock UpdateHostArgsContext（返回预设地址）
- Mock ModelArgsManager（提供active_mem_base_addr）
- Mock ArgsIoAddrsUpdater（返回预设mem_allocs）

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | Mode B判断正确性 | dynamic_cast返回非nullptr | UT |
| 功能 | I/O地址更新正确性 | 验证MutableInput/MutableOutput->Set调用 | UT |
| 功能 | Workspace地址固定 | 验证GetWorkspaceAddr返回固定地址 | UT |
| 功能 | Host args buffer获取 | 验证GetHostArgsBuffer/GetHostArgsSize/GetDeviceArgs返回正确 | UT |
| 功能 | Operator callback触发 | 验证UpdateHostArgs被调用 | UT |
| 功能 | 便捷接口正确性 | GetInputTensorAddr/GetOutputTensorAddr/GetWorkspaceAddr/GetDeviceArgs返回正确地址 | UT |
| 功能 | Operator callback失败 | UpdateHostArgs返回GRAPH_FAILED | UT |
| 功能 | 地址未变化场景 | ModelArgsManager降级为kNoNeedUpdate，不触发callback | UT |
| 性能 | 地址变化时开销 | 测量手动更新I/O地址+callback耗时 | UT |
| 性能 | 地址未变化时开销 | 测量UpdateHostArgs判断耗时（应为μs级） | UT |
| 兼容性 | 老OM兼容 | 无ArgsUpdateSinkableOp接口，判定为Mode A | ST |
| 特性交叉 | 动态Shape静态子图 | DavinciModelKernel路径，UpdateHostArgs触发正确 | ST |

### 测试框架设计

**UT测试类**：
```cpp
class CustomTaskInfoModeBTest : public testing::Test {
 protected:
  void SetUp() {
    // Mock DavinciModel
    // Mock op_desc
    // Mock ArgsUpdateSinkableOp
    // Mock ArgsIoAddrsUpdater
  }

  void TestUpdateHostArgs() {
    // 测试I/O地址更新
    // 测试workspace固定
    // 测试callback触发
  }
};
```

**ST测试场景**：
- 实算子集成测试（HCCL算子继承ArgsUpdateSinkableOp）
- 动态Shape静态子图场景

---

## 验收标准

### 功能验收

1. ✅ ArgsUpdateSinkableOp接口编译通过，算子可继承
2. ✅ UpdateHostArgsContext新增6个便捷接口，保持POD约束（无新增成员）
3. ✅ 便捷接口封装正确：GetInputTensorAddr/GetOutputTensorAddr/GetWorkspaceAddr/GetHostArgsBuffer/GetHostArgsSize/GetDeviceArgs
4. ✅ 接口实现通过继承接口+AdditionalInput机制，无新增成员变量
5. ✅ AdditionalInput扩展正确（新增kHostArgsBuffer/kHostArgsSize/kDeviceArgs）
6. ✅ Mode B判断正确（dynamic_cast）
4. ✅ I/O地址更新正确（active_mem_base_addr[id] + offset）
5. ✅ Workspace地址固定不变
6. ✅ Operator callback触发正确
7. ✅ 错误处理正确（callback失败返回错误码）

### 性能验收

1. ✅ 地址变化时UpdateHostArgs耗时 < 10μs（不含算子callback）
2. ✅ 地址未变化时UpdateHostArgs判断耗时 < 1μs
3. ✅ 无动态内存分配
4. ✅ 无非必要日志

### 接口验收

1. ✅ ArgsUpdateSinkableOp接口文档完整
2. ✅ UpdateArgsContext接口文档完整（2个新增接口原型、功能、返回值）
3. ✅ 算子迁移指南提供（Mode A vs Mode B选择，便捷接口使用说明）

---

## 附录

### 附录A：Input/Output布局和新增接口使用示例

```cpp
// 示例：input_count=2, output_count=1, workspace_count=1

eager_context_holder（Execute和UpdateHostArgs共用）：
Input[0] → 第1个输入tensor
Input[1] → 第2个输入tensor
Input[2] → 第1个输出tensor（作为Input传递）
Output[0] → 第1个输出tensor
Output[AdditionalOutput::kWorkSpace] → ws_vec（workspace vector）

UpdateHostArgs时Context强转：
UpdateHostArgsContext* ctx = reinterpret_cast<UpdateHostArgsContext*>(eager_context_holder_.context_);

算子使用新增便捷接口：
void *input_addr = ctx->GetInputTensorAddr(0);      // 获取第0个input地址
void *output_addr = ctx->GetOutputTensorAddr(0);     // 获取第0个output地址
void *workspace_addr = ctx->GetWorkspaceAddr(0);     // 获取第0个workspace地址
void *host_args = ctx->GetHostArgsBuffer();         // 获取host args buffer
size_t args_size = ctx->GetHostArgsSize();           // 获取args大小
void *device_args = ctx->GetDeviceArgs();           // 获取device args地址（VA地址）
```

### 附录B：mem_allocs顺序和接口实现示例

```cpp
// ArgsIoAddrsUpdater.Init传入
all_addrs = [input0_addr, input1_addr, output0_addr]  // 不包含workspace

// v_mem_allocation_id_and_offset_顺序（仅I/O地址）
mem_allocs[0] = {input0_allocation_id, offset0, type_input}
mem_allocs[1] = {input1_allocation_id, offset1, type_input}
mem_allocs[2] = {output0_allocation_id, offset2, type_output}

// Mode B手动更新I/O地址（在UpdateHostArgs中）
// input_count=2, output_count=1

// 更新input地址（mem_allocs[0..input_count)）
input0_new_addr = active_mem_base_addr[mem_allocs[0].id] + mem_allocs[0].offset
input1_new_addr = active_mem_base_addr[mem_allocs[1].id] + mem_allocs[1].offset

// 更新output地址（mem_allocs[input_count..input_count+output_count)）
output0_new_addr = active_mem_base_addr[mem_allocs[2].id] + mem_allocs[2].offset

// 算子通过继承的接口获取地址
auto* input_tensor = ctx->GetInputTensor(0);       // 继承自EagerOpExecutionContext
uintptr_t input_addr = input_tensor ? reinterpret_cast<uintptr_t>(input_tensor->GetAddr()) : 0;
auto* output_tensor = ctx->GetOutputTensor(0);      // 继承自EagerOpExecutionContext
uintptr_t output_addr = output_tensor ? reinterpret_cast<uintptr_t>(output_tensor->GetAddr()) : 0;
auto& workspace_addrs = ctx->GetWorkspaceAddr();    // 从AdditionalOutput获取vector
const KernelArgs& host_args = ctx->GetKernelArgs(Placement::kPlacementHost);  // 从AdditionalOutput获取
const KernelArgs& device_args = ctx->GetKernelArgs(Placement::kPlacementDevice);  // 从AdditionalOutput获取VA地址
```

---

### 附录C：Mode B完整生命周期流程图

```
编译期：
  ├─ 算子继承ArgsUpdateSinkableOp + EagerExecuteOp
  ├─ 实现Execute()和UpdateHostArgs()方法
  └─ 编译期识别接口类型

加载期（CustomTaskInfo::Init）：
  ├─ ModelUtils::GetInputAddrsValue → input_data_addrs_
  ├─ ModelUtils::GetOutputAddrsValue → output_data_addrs_
  ├─ ModelUtils::GetWorkspaceDataAddrsValue → workspace_addrs_
  ├─ 从op_desc获取input_count_, output_count_
  └─ ArgsIoAddrsUpdater::Init(all_addrs) → 建立allocation映射

加载期（CustomTaskInfo::Distribute）：
  ├─ dynamic_cast<ArgsUpdateSinkableOp*> → args_update_op_
  │    ├─ 成功 → Mode B
  │    └─ 失败 → Mode A或不支持
  ├─ 构造 kernel_launcher_ = make_unique<SinkOpKernelLauncher>(this)
  ├─ 构造eager_context_holder（Execute和UpdateHostArgs共用）
  │    ├─ Normal Inputs: [inputs][outputs]
│    ├─ Additional Inputs: [Allocator,Stream,KernelLauncher]
   │    ├─ Normal Outputs: [output_tensors]
   │    └─ Additional Outputs: [ws_vec, kernel_args_host_, kernel_args_device_]
   ├─ args_update_op_->Execute(ctx)
   │    └─ 算子内部构造 KernelArgs args{buf, size, placement}
   │    └─ ctx->LaunchKernel(func, dim, args)
   │         └─ launcher->Launch(func, dim, args, stream)
   │              └─ CustomTaskInfo::DoLaunchKernel
   │                   ├─ VaPoolManager::Allocate(args.args_size, result) → {host_addr, va_ptr, size, segment_id}
│                   ├─ 根据 args.placement 选择拷贝方式:
   │                   │    ├─ kPlacementHost: memcpy_s(host_addr, args.args_data, args.args_size)
   │                   │    └─ kPlacementDevice: aclrtMemcpy(host_addr, args.args_data, ACL_MEMCPY_DEVICE_TO_HOST)
   │                   ├─ 填充 kernel_args_host_/kernel_args_device_ 成员变量
   │                   ├─ 存储 segment_id（用于后续地址合并）
   │                   ├─ 填充AdditionalOutput: MutableOutput(kKernelArgsHost)->Set(&kernel_args_host_)
   │                   │                              MutableOutput(kKernelArgsDevice)->Set(&kernel_args_device_)
   │                   └─ aclrtLaunchKernelWithConfig(func, dim, va_ptr, args.args_size, stream)
   └─ args_update_op_非nullptr → 标记为Mode B

执行期（每次NnExecute）：
   ├─ ModelArgsManager::RefreshArgs()
   │    ├─ CalcUpdatePolicy() → up_
   │    ├─ 检查：up_ >= kUpdateModelIo？
   │    │    ├─ 是 → 触发UpdateHostArgs
   │    │    └─ 否（model_io_hit_count==0） → 零开销，不触发
   │    └─ for each task_info: UpdateHostArgs()
   │
   ├─ CustomTaskInfo::UpdateHostArgs()
   │    ├─ if (args_update_op_ == nullptr) → Mode A，返回
   │    ├─ Context强转：UpdateArgsContext* ctx = reinterpret_cast<...>(eager_context_holder_.context_)
   │    ├─ ArgsIoAddrsUpdater::GetArgsMemAllocationAndOffset(mem_allocs)
   │    ├─ 手动更新I/O地址到ctx：
   │    │    ├─ for (i < input_count): ctx->MutableInput(i)->Set(new_addr)
   │    │    └─ for (i < output_count): ctx->MutableOutput(i)->Set(new_addr)
   │    ├─ workspace不更新（地址固定，通过GetWorkspaceAddr获取）
   │    └─ args_update_op_->UpdateHostArgs(ctx)
   │         ├─ 算子获取地址：
│         │    ├─ ctx->GetInputTensor(i)->GetAddr() → 最新input地址
   │         │    ├─ ctx->GetOutputTensor(i)->GetAddr() → 最新output地址
   │         │    ├─ ctx->GetWorkspaceAddr() → workspace地址vector
   │         │    ├─ ctx->GetKernelArgs(kPlacementHost).args_data → host args buffer
   │         │    ├─ ctx->GetKernelArgs(kPlacementHost).args_size → args大小
   │         │    └─ ctx->GetKernelArgs(kPlacementDevice).args_data → VA地址
   │         ├─ 算子填充args内容到host_args
   │         └─ return GRAPH_SUCCESS
   │
   └─ ModelArgsManager按segment_id合并地址并H2D
        └─ rtDevVA2PA(device_args_addr) → VA→PA刷新

卸载期：
   ├─ VaPoolManager::Release() → 释放VA池
   ├─ eager_context_holder_.reset() → 清理context
   └─ args_update_op_ = nullptr（析构）
```

**关键设计要点回顾**：
1. **一个holder两用**：eager_context_holder_同时用于Execute和UpdateHostArgs
2. **Context强转**：reinterpret_cast安全（POD约束，内存布局一致）
3. **AdditionalOutput传递信息**：KernelArgs通过AdditionalOutput传递（kKernelArgsHost/kKernelArgsDevice）
4. **Workspace固定**：通过AdditionalOutput传递，地址不变
5. **POD约束**：UpdateArgsContext无新增成员，所有能力通过继承接口+AdditionalOutput实现
6. **H2D由ModelArgsManager负责**：按segment_id合并地址后统一H2D

---

## 设计文档检查结果

- [x] **跨特性交叉影响**：已按cross_feature_check.md逐场景分析
  - 静态Shape：适用（核心场景）
  - 动态Shape：适用（UpdateHostArgs不触发）
  - 动态Shape静态子图：适用（DavinciModelKernel路径，无跨边界数据传递）
  - 离线场景：适用（接口编译期识别）
  - 在线场景：适用（框架适配层识别接口）

- [x] **关键特性设计原则**：已加载known_shape_runtime.md
  - 执行流程性能约束：无动态内存分配、无日志、无时间戳获取
  - TaskInfo职责边界：仅负责本node刷新处理
  - 地址刷新策略：支持多种更新策略（kUpdateModelIo等）
  - 模块间解耦：ArgsIoAddrsUpdater建立映射，CustomTaskInfo处理刷新，算子参与控制

---

## 代码检视修正记录（2026-05-09）

### 检视方法

对比设计文档（D1-D30确认章节）与代码实现（inc/graph_metadef + runtime/v1），逐项检查：
1. 接口定义一致性
2. 流程逻辑完整性
3. 关键遗漏检测

### 发现的设计文档错误（4处，代码已正确实现）

| # | 文档位置 | 错误描述 | 代码正确实现 | 影响 |
|---|---------|---------|------------|------|
| 1 | D4详细设计（Line 78-83） | `tensor->GetData()`错误，GetData返回指针而非地址值 | `reinterpret_cast<uintptr_t>(tensor->GetAddr())` | 低（文档错误） |
| 2 | D4详细设计（Line 87） | `GetOutputPointer<OpLValueTensor>`错误，OpLValueTensor类型不存在 | `GetOutputPointer<Tensor>` | 低（文档错误） |
| 3 | D4详细设计（Line 87） | `AdditionalOutputIndex::kWorkSpace`缺少类型转换 | `static_cast<size_t>(AdditionalOutputIndex::kWorkSpace)` | 低（文档错误） |
| 4 | D4详细设计（Line 92-100） | `AdditionalInputIndex::kHostArgsBuffer`等缺少类型转换 | `static_cast<size_t>(AdditionalInputIndex::kHostArgsBuffer)` | 低（文档错误） |

**修正措施**：已更新D4详细设计代码示例，标注"已修正"和具体修正内容。

### 发现的关键遗漏（1处，已修复）

| # | 模块 | 遗漏描述 | 影响 | 修复措施 |
|---|------|---------|------|---------|
| 1 | ModelArgsManager::OnTaskDistributed | **未存储Mode B task_info指针到custom_op_policies_to_task_infos_** | **致命：UpdateForExecute无法找到task_info，Mode B刷新失效** | 已添加检测逻辑：dynamic_cast<CustomTaskInfo*> + 存储到custom_op_policies_to_task_infos_[kUpdateModelIo] |

**修复详情**：
```cpp
// 在ModelArgsManager::OnTaskDistributed中添加
auto* custom_task_info = dynamic_cast<const CustomTaskInfo*>(task_info);
if (custom_task_info != nullptr && custom_task_info->GetArgsUpdateOp() != nullptr) {
  custom_op_policies_to_task_infos_[kUpdateModelIo].push_back(const_cast<TaskInfo*>(task_info));
}
```

**修复commit**：`af2023f2b`

**修复原因**：
- Distribute时，CustomTaskInfo已检测并存储args_update_op_指针 ✅
- 但ModelArgsManager未存储task_info指针，导致UpdateForExecute无法触发UpdateHostArgs ❌
- 存储在kUpdateModelIo下，因为Mode B触发条件是up >= kUpdateModelIo
- 这样确保up_=kUpdateModelIo或kUpdateFmAndModelIo时都会触发

### 检视结论

**完整性评分**：95分 → 100分（修复遗漏后）

| 模块 | 检视前 | 检视后 |
|------|--------|--------|
| 接口层 | ✅ 完全一致 | ✅ 完全一致（文档已修正） |
| Runtime层（流程） | ⚠️ **遗漏1处** | ✅ 完全一致（已修复） |
| 文档准确性 | ⚠️ 4处错误 | ✅ 已修正 |

**Mode B完整流程现已打通**：
1. ✅ Distribute → CustomTaskInfo检测并存储args_update_op_
2. ✅ Distribute → ModelArgsManager::OnTaskDistributed存储task_info指针（新增修复）
3. ✅ LaunchKernel → VA池分配 + 填充AdditionalInput占位 + 跳过SaveSlotDescs
4. ✅ UpdateForExecute → 遍历custom_op_policies_to_task_infos_触发UpdateHostArgs
5. ✅ UpdateHostArgs → 更新Tensor地址 + 回调算子::UpdateHostArgs

**检视日期**：2026-05-09
**检视人**：Agent + 用户
**检视方法**：设计文档对比代码实现

---

**文档版本**：v1.5（LaunchKernel重构同步更新）
**创建日期**：2026-05-07
**更新日期**：2026-05-16（DoLaunchKernel参数类型改名；cfg参数位置修正；文件重命名；KernelArgs结构体更新；AdditionalOutput传递KernelArgs；UpdateArgsContext接口合并）
**作者**：GE框架开发团队

---

# D1-D30设计点确认结果

本章节记录Mode B设计的关键决策点确认结果，由用户逐一确认。

## D1-D3: 基础架构

| 设计点 | 确认结果 | 关键决策 |
|--------|---------|---------|
| D1: 算子接口继承 | ✅ 已确认 | ArgsUpdateSinkableOp + EagerExecuteOp（virtual继承，互斥，必须同时继承） |
| D2: Context复用设计 | ✅ 已确认 | UpdateHostArgsContext继承EagerOpExecutionContext（无新增成员，一个holder两用） |
| D3: POD约束保障 | ✅ 已确认 | static_assert(sizeof相等)，inline函数实现新增接口 |

**D1详细设计**：
```cpp
// 接口定义
class ArgsUpdateSinkableOp : virtual public BaseCustomOp {
 public:
  virtual graphStatus UpdateHostArgs(UpdateHostArgsContext *ctx) = 0;
};

class EagerExecuteOp : virtual public BaseCustomOp {
 public:
  virtual graphStatus Execute(EagerOpExecutionContext *ctx) = 0;
};

// 算子继承（Mode B）
class MyOp : public EagerExecuteOp, public ArgsUpdateSinkableOp {
 public:
  graphStatus Execute(EagerOpExecutionContext *ctx) override;
  graphStatus UpdateHostArgs(UpdateHostArgsContext *ctx) override;
};
```

**关键要点**：
- Mode A与Mode B互斥，一个算子只能支持一种模式
- 使用virtual继承避免菱形继承（BaseCustomOp只有一份实例）
- Mode B算子必须同时继承两个接口（ArgsUpdateSinkableOp + EagerExecuteOp）

## D4-D7: 新增接口

| 设计点 | 确认结果 | 关键决策 |
|--------|---------|---------|
| D4: 2个新增接口详细设计 | ✅ 已确认 | GetKernelArgs和GetWorkspaceAddr，I/O地址通过继承的GetInputTensor/GetOutputTensor获取 |
| D5: AdditionalOutput扩展 | ✅ 已确认 | 追加索引（kKernelArgsHost=1, kKernelArgsDevice=2），通过AdditionalOutput传递KernelArgs |
| D6: Workspace传递设计 | ✅ 已确认 | 通过AdditionalOutput::kWorkSpace传递，Input布局不含workspace |
| D7: ArgsIoAddrsUpdater设计 | ✅ 已修正 | **Mode B：建立I/O+Workspace地址映射**（logical_addrs含workspace，mem_type=kMemoryTypeFix） |

**D4详细设计（已修正）**：
```cpp
class UpdateArgsContext : public EagerOpExecutionContext {
 public:
  // 新增2个接口（其余通过继承获取）
  
  // 通过AdditionalOutput获取KernelArgs
  const std::vector<KernelArgs>& GetKernelArgs(Placement placement) const;
  
  // 获取workspace地址vector
  std::vector<uintptr_t>& GetWorkspaceAddr() const;
};

// I/O地址通过继承的接口获取：
// auto* tensor = ctx->GetInputTensor(io_index);  // 继承自EagerOpExecutionContext
// uintptr_t addr = tensor ? reinterpret_cast<uintptr_t>(tensor->GetAddr()) : 0;

// POD约束检查
static_assert(std::is_standard_layout<UpdateArgsContext>::value,
              "UpdateArgsContext must be standard layout");
static_assert(sizeof(UpdateArgsContext) == sizeof(EagerOpExecutionContext),
              "POD constraint violated: UpdateArgsContext must not add member variables");
```

**D5详细设计**：
```cpp
// AdditionalOutputIndex扩展（已重构）
enum class AdditionalOutputIndex : size_t {
  kWorkSpace = 0,          // workspace地址vector
  kKernelArgsHost = 1,     // KernelArgs host侧
  kKernelArgsDevice = 2    // KernelArgs device侧
};

// KernelArgs传递路径：
// 1. Distribute时构造EagerOpExecutionContext，预留AdditionalOutput slot
// 2. DoLaunchKernel时填充kernel_args_host_/kernel_args_device_成员变量
// 3. UpdateHostArgs时算子通过GetKernelArgs(Placement)获取
```

**D6-D7关键要点**：
- Workspace通过AdditionalOutput::kWorkSpace传递，不在Input布局中
- **ArgsIoAddrsUpdater建立I/O+Workspace映射**（Mode B：workspace_addr加入logical_addrs，mem_type=kMemoryTypeFix）
- GetArgsMemAllocationAndOffset返回`<allocation_id, offset, type>`，算子通过allocation_id查VA池获取base_addr
- workspace的mem_type=kMemoryTypeFix，地址不变，不参与刷新

## D8-D10: 刷新流程

| 设计点 | 确认结果 | 关键决策 |
|--------|---------|---------|
| D8: 刷新触发时机 | ✅ 已确认 | up_ >= kUpdateModelIo 且 model_io_hit_count != 0时触发 |
| D9: 刷新流程顺序 | ✅ 已确认 | 先UpdateHostArgs再H2D，算子写入内容无约束 |
| D10: 地址计算方式 | ✅ 已确认 | **框架计算并更新Context，算子直接获取已更新地址** |

**D10关键设计（重要澄清）**：
```cpp
// 地址更新流程（框架内部）
// 1. ModelArgsManager获取active_mem_base_addr[allocation_id]
// 2. 调用CustomTaskInfo::UpdateHostArgs(active_mem_base_addr)
// 3. CustomTaskInfo用ArgsIoAddrsUpdater::GetArgsMemAllocationAndOffset获取allocation_id+offset
// 4. 计算新地址：new_addr = active_mem_base_addr[allocation_id] + offset
// 5. **更新Context中的I/O地址**（通过KernelContext.values）
// 6. 调用算子::UpdateHostArgs

// 算子视角（无需关心地址计算）
// - 直接调用GetInputTensorAddr(io_index)获取最新地址
// - Context已包含更新后的地址，算子不需要自己计算
// - 不需要GetActiveMemBaseAddr接口
```

**重要澄清**：
- ActiveMemBaseAddr **不传递给Context**
- 框架用它计算最新地址并更新到Context
- 算子通过GetInputTensorAddr/GetOutputTensorAddr直接获取已更新的地址
- **UpdateHostArgsContext不需要新增GetActiveMemBaseAddr接口**

## D11-D15: Context和成员管理

| 设计点 | 确认结果 | 关键决策 |
|--------|---------|---------|
| D11: KernelContext布局 | ✅ 已确认 | [NormalInputs][OutputsAsInputs][AdditionalInputs][NormalOutputs][AdditionalOutputs] |
| D12: CustomTaskInfo成员 | ✅ 已确认 | 新增args_update_op_成员（ArgsUpdateSinkableOp指针），Distribute时dynamic_cast判断并存储 |
| D13: Context复用 | ✅ 已确认 | 不新增update_host_args_ctx_holder_，复用eager_context_holder_（一个holder两用） |
| D14: ModelArgsManager成员 | ✅ 已确认 | 新增custom_op_policies_to_task_infos_成员，存储Mode B算子的task_info指针 |
| D15: 内存管理 | ✅ 已确认 | host_args_buffer生命周期由VaPoolManager管理，算子不保存指针跨次使用 |

**D13关键设计**：
```cpp
// CustomTaskInfo只构造一个eager_context_holder_
// Execute时：EagerOpExecutionContext* ctx = eager_context_holder_.context_;
// UpdateHostArgs时：reinterpret_cast<UpdateHostArgsContext*>(eager_context_holder_.context_)
```

## D16-D20: 错误处理和约束

| 设计点 | 确认结果 | 关键决策 |
|--------|---------|---------|
| D16: 错误处理 | ✅ 已确认 | UpdateHostArgs返回GRAPH_FAILED，框架记录错误并终止后续刷新 |
| D17: 越界处理 | ✅ 已确认 | GetInputTensor/GetOutputTensor越界返回nullptr，算子需检查返回值（文档约束） |
| D18: 性能约束 | ✅ 已确认 | 每次执行调用一次，无地址变化时不调用（up<kUpdateModelIo） |
| D19: 模式互斥 | ✅ 已确认 | Mode A和Mode B互斥，一个算子只能支持一种模式，框架在Distribute时优先判断Mode B |
| D20: 动态路径约束 | ✅ 已确认 | UpdateHostArgs仅在静态路径调用，动态路径不调用（RT2不支持） |

## D21-D25: 模式兼容和交叉特性

| 设计点 | 确认结果 | 关键决策 |
|--------|---------|---------|
| D21: 模式兼容 | ✅ 已确认 | **框架同时支持Mode A和Mode B**，不同算子可选择不同模式 |
| D22: ZeroCopy交叉 | ✅ 已确认 | ZeroCopy输入通过GetInputTensor获取Tensor，零拷贝地址变化时刷新 |
| D23: MemoryConflict交叉 | ✅ 已确认 | Mode B算子内存排布遵循MemoryConflict约束，无需特殊处理 |
| D24: DynamicGear交叉 | ✅ 已确认 | 动态分档场景VA池管理多档内存，Mode B刷新流程相同 |
| D25: DataDump交叉 | ✅ 已确认 | DataDump获取算子输出地址，Mode B刷新不影响DataDump逻辑 |

**D21重要澄清**：
- "兼容"指框架同时支持两种模式，不同算子可选择不同刷新方式
- 一个算子只能选择一种模式（互斥），不是算子同时支持两种模式

## D26-D30: 测试和文档

| 设计点 | 确认结果 | 关键决策 |
|--------|---------|---------|
| D26: KnownShapeExecutor交叉 | ✅ 已确认 | Mode B在静态执行器（v1）中使用，刷新流程在DavinciModel::Execute中调用 |
| D27: UT覆盖 | ✅ 已确认 | CustomTaskInfo::UpdateHostArgs override、GetInputTensor/GetOutputTensor越界、GetKernelArgs、算子写入后H2D |
| D28: ST覆盖 | ✅ 已确认 | Mode B算子完整刷新流程、多算子刷新、错误场景 |
| D29: API文档 | ✅ 已确认 | ArgsUpdateSinkableOp和UpdateHostArgsContext接口文档，示例代码 |
| D30: 架构文档 | ✅ 已确认 | docs/architecture/features/custom_op_args_refresh.md新增Mode B章节 |

---

**确认日期**：2026-05-08
**确认方式**：用户逐一确认（D1-D30，共30个设计点）

---

# LaunchKernel 重构记录（2026-05-16）

## 重构动机

**原设计问题**：
1. DoLaunchKernel 参数类型语义不清（void*）
2. cfg 参数位置错误：应该在 args 后、stream 前（与 aclrtLaunchKernelV2 一致）
3. 文件名 custom_kernel_launcher.h/.cc 与类名 SinkOpKernelLauncher 不一致
4. KernelArgs 结构体字段命名 args_buf 语义不清
5. ArgsMemoryInfo 和 placeholder 机制复杂

**重构目标**：
- 参数类型语义清晰：aclrtFuncHandle、rtStream（前向声明）
- cfg 参数位置正确：`func, dim, args, cfg, stream`
- 文件名与类名一致：sink_op_kernel_launcher.h/.cc
- KernelArgs 结构体：args_buf → args_data，新增 reserved[4] 和构造函数
- AdditionalOutput 传递 KernelArgs：不再使用 ArgsMemoryInfo 和 placeholder

## 接口变更清单

| 变更类型 | 原接口 | 新接口 | 说明 |
|----------|--------|--------|------|
| 修改 | `DoLaunchKernel(void* func, ...)` | `DoLaunchKernel(aclrtFuncHandle func, ...)` | 参数类型语义清晰 |
| 新增 | - | `cfg` 参数 | aclrtLaunchKernelCfg*，在 args 后、stream 前 |
| 重命名 | args_buf | args_data | 语义更清晰 |
| 新增 | - | `reserved[4]` | 32字节保留空间 |
| 新增 | - | KernelArgs() 构造函数 | 默认初始化 |
| 修改 | ArgsMemoryInfo + placeholder | AdditionalOutput 传递 KernelArgs | 简化机制 |
| 修改 | GetHostArgsBuffer/GetHostArgsSize/GetDeviceArgs | GetKernelArgs(Placement) | 合并为单一接口 |
| 重命名 | UpdateHostArgsContext | UpdateArgsContext | 去掉Host |
| 重命名 | update_host_args_context.h | update_args_context.h | 文件名同步 |
| 重命名 | custom_kernel_launcher.h/.cc | sink_op_kernel_launcher.h/.cc | 文件名与类名一致 |

## 调用流程

```
Mode B:
  ctx->LaunchKernel(func, dim, KernelArgs, cfg, stream)
    → SinkOpKernelLauncher::Launch(func, dim, args, cfg, stream)
      → CustomTaskInfo::DoLaunchKernel(func, dim, args, cfg, stream)  // Mode B重载
        → DoLaunchKernelImpl(func, dim, args.args_data, args.args_size, cfg, stream)
          → VaPoolManager::Allocate(args_size, result)
          → kernel_args_host_.args_data = result.host_addr
          → kernel_args_device_.args_data = result.va_ptr
          → 填充 AdditionalOutput（kKernelArgsHost/kKernelArgsDevice）

UpdateHostArgs:
  args_update_op_->UpdateHostArgs(ctx)
    → ctx->GetKernelArgs(Placement::kPlacementHost)  // 获取 host KernelArgs
    → ctx->GetKernelArgs(Placement::kPlacementDevice) // 获取 device KernelArgs
```

## 文件变更清单

| 文件 | 变更 |
|------|------|
| sink_op_kernel_launcher.h/.cc | 文件重命名（原custom_kernel_launcher） |
| custom_task_info.h/.cc | DoLaunchKernel参数类型改名 + AdditionalOutput传递KernelArgs |
| update_args_context.h/.cc | 文件重命名 + GetKernelArgs接口合并 |
| kernel_launcher.h | Launch接口参数类型改名 + cfg参数 |
| kernel_args结构体 | args_buf→args_data + reserved[4] + 构造函数 |