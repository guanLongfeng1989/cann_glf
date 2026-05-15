# 简介

## 目的

本文档描述 GE（Graph Engine）自定义算子 LaunchKernel 机制的重构设计。重构目标是消除 EagerOpExecutionContext 中的静态回调模式，通过 `KernelLauncher` 基类封装 Launch 行为，使 Context 只需调用基类接口。读者为 GE 框架开发人员和测试人员。

## 范围

**包括**：
- KernelLauncher 基类接口设计（两个 Launch 重载）
- SinkOpKernelLauncher 派生类实现
- EagerOpExecutionContext AdditionalInputIndex 变更
- EagerOpExecutionContext LaunchKernel 实现简化
- CustomTaskInfo 新增 kernel_launcher_ 成员和 DoLaunchKernel 非静态方法
- CustomTaskInfo Distribute 构造 KernelLauncher 流程
- Mode A/B 文档同步更新

**不包括**：
- VaPoolManager 实现细节（已有实现）
- AnnotatedKernelArgs 数据结构（已有实现）
- ArgsUpdateSinkableOp 接口（已有实现）
- UpdateHostArgsContext 接口（已有实现）

---

# 总体概述

## 软件概述

### 项目介绍

本项目是 GE 自定义算子地址刷新特性的设计缺陷修正迭代，重构 EagerOpExecutionContext 与 CustomTaskInfo 之间的 LaunchKernel 交互机制。当前设计通过 AdditionalInput 传递 `self_ptr + launch_func` 静态回调，不够清晰。新设计通过 KernelLauncher 基类封装，让 Context 只需调用基类方法。

### 产品环境介绍

本重构涉及以下模块：
- **graph_metadef**：新增 kernel_launcher.h 和 custom_kernel_launcher.h/.cc，修改 eager_op_execution_context.h/.cc
- **runtime/v1**：修改 custom_task_info.h/.cc

重构不影响其他外部模块接口，仅内部实现变更。

## 软件功能

1. **KernelLauncher 基类封装**：提供两个 Launch 重载（Mode A/B），统一 Launch 行为接口
2. **Context 调用简化**：EagerOpExecutionContext 只需获取 KernelLauncher 指针并调用 Launch
3. **派生类委托执行**：SinkOpKernelLauncher 持有 CustomTaskInfo 指针，委托执行实际 Launch 逻辑
4. **AdditionalInput 简化**：删除 kLaunchSelfPtr/kLaunchFuncPtr，新增 kKernelLauncher，减少 1 个 AdditionalInput

## 设计约束

1. **保持 POD 约束**：EagerOpExecutionContext 仍为 POD 类型，只传递指针
2. **接口兼容**：LaunchKernel 两个重载接口签名不变，算子调用方式不变
3. **行为不变**：Mode A/B 的 Launch 行为逻辑不变，只是封装方式改变
4. **生命周期管理**：kernel_launcher_ 由 CustomTaskInfo 持有，生命周期为 Graph 级

## 假设和依赖关系

1. **依赖现有实现**：VaPoolManager、AnnotatedKernelArgs、ArgsUpdateSinkableOp 等已有实现不变
2. **依赖 Mode A/B 测试**：现有 UT/ST 测试覆盖 Launch 流程，重构后测试需同步更新
3. **假设派生类可扩展**：未来可添加其他 KernelLauncher 派生类（如 V2 路径）

## 类关系设计

### 核心类 UML 图

```mermaid
classDiagram
    class KernelLauncher {
        <<interface>>
        +Launch(void func, uint32_t dim, AnnotatedKernelArgs args, void stream) graphStatus
        +Launch(void func, uint32_t dim, KernelArgs args, void stream) graphStatus
    }
    class SinkOpKernelLauncher {
        -task_info_ CustomTaskInfo*
        +Launch(void func, uint32_t dim, AnnotatedKernelArgs args, void stream) graphStatus
        +Launch(void func, uint32_t dim, KernelArgs args, void stream) graphStatus
    }
    KernelLauncher <|-- SinkOpKernelLauncher
    class CustomTaskInfo {
        -kernel_launcher_ unique_ptr~KernelLauncher~
        -eager_context_holder_ KernelContextHolder
        -args_io_addrs_updater_ ArgsIoAddrsUpdater
        -args_update_op_ ArgsUpdateSinkableOp*
        -args_memory_info_ ArgsMemoryInfo
        -slot_descs_ vector~ArgSlotDesc~
        -host_args_addr_ uint64_t
        -device_args_addr_ uint64_t
        -segment_id_ uint32_t
        -args_size_ size_t
        +DoLaunchKernel(void func, uint32_t dim, AnnotatedKernelArgs args, void stream) graphStatus
        +DoLaunchKernel(void func, uint32_t dim, KernelArgs args, void stream) graphStatus
        +Distribute() Status
        +UpdateHostArgs(uint64_t addr) graphStatus
    }
    CustomTaskInfo *-- SinkOpKernelLauncher : launcher
    CustomTaskInfo *-- ArgsIoAddrsUpdater : updater
    CustomTaskInfo o-- ArgsMemoryInfo : args_mem
    CustomTaskInfo --> ArgsUpdateSinkableOp : update_op
    class KernelContext {
        +GetInputPointer(size_t index) T*
        +GetOutputPointer(size_t index) T*
        +MutableInput(size_t index) Chain*
        +MutableOutput(size_t index) Chain*
    }
    class ExtendedKernelContext {
        +GetComputeNodeInfo() ComputeNodeInfo*
        +GetAdditionalInputStartIndex() int64_t
        +GetAdditionalOutputStartIndex() int64_t
    }
    class EagerOpExecutionContext {
        +GetStream() rtStream
        +GetInputTensor(size_t index) Tensor*
        +GetOutputTensor(size_t index) Tensor*
        +MallocWorkSpace(size_t size) void*
        +LaunchKernel(void func, uint32_t dim, AnnotatedKernelArgs args, void stream) graphStatus
        +LaunchKernel(void func, uint32_t dim, KernelArgs args, void stream) graphStatus
    }
    class UpdateHostArgsContext {
        +GetInputTensorAddr(size_t index) uintptr_t
        +GetOutputTensorAddr(size_t index) uintptr_t
        +GetWorkspaceAddr() uintptr_t
        +GetHostArgsBuffer() void*
        +GetHostArgsSize() size_t
        +GetDeviceArgs() void*
    }
    KernelContext <|-- ExtendedKernelContext
    ExtendedKernelContext <|-- EagerOpExecutionContext
    EagerOpExecutionContext <|-- UpdateHostArgsContext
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
    BaseCustomOp <|-- EagerExecuteOp
    BaseCustomOp <|-- ArgsUpdateSinkableOp
    class AnnotatedKernelArgs {
        -impl_ AnnotatedKernelArgsImpl*
        +GetSlotDescs() vector~ArgSlotDesc~
    }
    class KernelArgs {
        +args_buf void*
        +args_size size_t
        +placement Placement
    }
    class ArgsMemoryInfo {
        +host_addr void*
        +args_size size_t
        +device_addr void*
    }
    class VaPoolManager {
        -segments_ vector~VaPoolSegment~
        +Init(uint32_t device_id, size_t size) Status
        +Allocate(size_t size, AllocationResult result) Status
        +BindAllPhysicalMemory() Status
        +Release() void
    }
    class AllocationResult {
        +va_ptr void*
        +host_addr void*
        +size size_t
        +segment_id uint32_t
    }
    VaPoolManager ..> AllocationResult : Allocate
```

### 类包含关系说明

| 类名 | 持有的关键成员 | 成员类型 | 生命周期 | 说明 |
|------|---------------|---------|---------|------|
| CustomTaskInfo | kernel_launcher_ | unique_ptr<KernelLauncher> | Graph级 | CustomTaskInfo 持有 SinkOpKernelLauncher 实例 |
| CustomTaskInfo | eager_context_holder_ | KernelContextHolder | Graph级 | 持有 Context 实例，Execute 和 UpdateHostArgs 复用 |
| CustomTaskInfo | args_memory_info_ | ArgsMemoryInfo | Graph级 | Mode B placeholder 数据，DoLaunchKernel 时填充 |
| CustomTaskInfo | args_update_op_ | ArgsUpdateSinkableOp* | Graph级 | Mode B 算子指针，Distribute 时 dynamic_cast 获得 |
| SinkOpKernelLauncher | task_info_ | CustomTaskInfo* | Graph级 | 指向持有者的反向指针，委托执行 DoLaunchKernel |

### 关键设计点

1. **KernelLauncher 基类封装**：
   - 提供两个 Launch 重载（Mode A: AnnotatedKernelArgs, Mode B: KernelArgs）
   - EagerOpExecutionContext 只需调用基类接口，不感知派生类

2. **SinkOpKernelLauncher 委托模式**：
   - 持有 CustomTaskInfo 指针（反向指针）
   - Launch 虚函数委托执行 task_info_->DoLaunchKernel()

3. **生命周期管理**：
   - kernel_launcher_ 由 CustomTaskInfo 持有（unique_ptr），Graph 级生命周期
   - task_info_ 是反向指针，指向持有者，不存在悬垂指针风险

4. **Context 复用（Mode B）**：
   - UpdateHostArgsContext 无新增成员，sizeof 与 EagerOpExecutionContext 相同
   - Execute 和 UpdateHostArgs 复用同一个 eager_context_holder_
   - 通过 reinterpret_cast 强转使用

---

# 特性1：KernelLauncher 基类设计

## 整体介绍

KernelLauncher 基类封装 Launch 行为，提供两个 Launch 重载（Mode A/B）。派生类 SinkOpKernelLauncher 持有 CustomTaskInfo 指针，委托执行实际 Launch 逻辑。

## 功能需求

### 功能需求1：基类接口定义

#### 1. 介绍

KernelLauncher 基类定义两个 Launch 重载接口，分别支持 Mode A（AnnotatedKernelArgs）和 Mode B（raw buffer）。

#### 2. 输入

无（基类定义）

#### 3. 处理

```cpp
// inc/graph_metadef/external/exe_graph/runtime/kernel_launcher.h
namespace gert {

class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;

  /**
   * Mode A: Launch with AnnotatedKernelArgs (address slot annotation)
   * @param func Kernel function handle
   * @param block_dim Block dimension
   * @param args Annotated kernel args containing buffer and slot_descs
   * @param stream Execution stream
   * @return Launch status
   */
  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                                 const AnnotatedKernelArgs &args,
                                 rtStream stream) = 0;

  /**
   * Mode B: Launch with raw buffer (operator-controlled)
   * @param func Kernel function handle
   * @param block_dim Block dimension
   * @param host_buf Host args buffer (operator-managed)
   * @param args_size Buffer size in bytes
   * @param stream Execution stream
   * @return Launch status
   */
  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                                 void *host_buf, size_t args_size,
                                 rtStream stream) = 0;
};

}  // namespace gert
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| KernelLauncher 基类 | graph_metadef | 统一 Launch 行为接口 |

### 功能需求2：SinkOpKernelLauncher 派生类实现

#### 1. 介绍

SinkOpKernelLauncher 持有 CustomTaskInfo 指针，委托执行 CustomTaskInfo::DoLaunchKernel 非静态方法。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| task_info | CustomTaskInfo::Distribute | CustomTaskInfo 指针 |

#### 3. 处理

```cpp
// inc/graph_metadef/external/exe_graph/runtime/custom_kernel_launcher.h
namespace ge {

class CustomTaskInfo;

class SinkOpKernelLauncher : public gert::KernelLauncher {
 public:
  explicit SinkOpKernelLauncher(CustomTaskInfo *task_info);
  ~SinkOpKernelLauncher() override = default;

  // Mode A
  ge::graphStatus Launch(gert::aclrtFuncHandle func, uint32_t block_dim,
                         const gert::AnnotatedKernelArgs &args,
                         gert::rtStream stream) override;

  // Mode B
  ge::graphStatus Launch(gert::aclrtFuncHandle func, uint32_t block_dim,
                         const gert::KernelArgs &args,
                         gert::rtStream stream) override;

 private:
  CustomTaskInfo *task_info_;  // 持有 taskinfo 指针
};

}  // namespace ge
```

```cpp
// graph_metadef/exe_graph/runtime/custom_kernel_launcher.cc
namespace ge {

SinkOpKernelLauncher::SinkOpKernelLauncher(CustomTaskInfo *task_info)
    : task_info_(task_info) {}

// Mode A
ge::graphStatus SinkOpKernelLauncher::Launch(gert::aclrtFuncHandle func,
                                              uint32_t block_dim,
                                              const gert::AnnotatedKernelArgs &args,
                                              gert::rtStream stream) {
  GE_ASSERT_NOTNULL(task_info_);
  return task_info_->DoLaunchKernel(func, block_dim, args, stream);
}

// Mode B
ge::graphStatus SinkOpKernelLauncher::Launch(gert::aclrtFuncHandle func,
                                              uint32_t block_dim,
                                              const gert::KernelArgs &args,
                                              gert::rtStream stream) {
  GE_ASSERT_NOTNULL(task_info_);
  return task_info_->DoLaunchKernel(func, block_dim, args, stream);
}

}  // namespace ge
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| SinkOpKernelLauncher | graph_metadef | 委托执行 CustomTaskInfo Launch |

## 非功能需求

### 可维护性

KernelLauncher 封装 Launch 行为，职责清晰。派生类委托执行，避免静态回调模式。

### 可测试性

可通过 Mock KernelLauncher 测试 Context 调用路径，无需 Mock 静态函数。

### 可靠性

task_info_ 指针由 CustomTaskInfo 管理，生命周期为 Graph 级，不存在悬垂指针风险。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 核心场景，KernelLauncher 在 Distribute 时构造，执行时调用 |
| 动态 Shape | 不适用 | 动态 Shape 走 V2 路径，不使用 KernelLauncher |
| 动态 Shape 静态子图 | 适用 | 静态子图中自定义算子正常使用 KernelLauncher |
| 离线场景 | 适用 | KernelLauncher 在运行时构造，不影响 OM 序列化 |
| 在线场景 | 适用 | Distribute 调用路径一致 |

## 性能

### 模型编译时长

KernelLauncher 构造开销 ~μs 级（make_unique），对加载时长影响 < 1ms。

### OM大小和加载占用内存

新增 kernel_launcher_ 成员（unique_ptr），内存占用 ~指针大小（8字节），影响微乎其微。

### 执行性能

Launch 调用链：Context → launcher->Launch() → task_info_->DoLaunchKernel()

增加一次虚函数调用开销（~ns 级），相比静态回调无显著差异。

## 接口设计

### 新增接口描述

**头文件**：`inc/graph_metadef/external/exe_graph/runtime/kernel_launcher.h`

```cpp
namespace gert {
class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;
virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                               const AnnotatedKernelArgs &args,
                               rtStream stream) = 0;
  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                               const KernelArgs &args,
                               rtStream stream) = 0;
};
}
```

**头文件**：`inc/graph_metadef/external/exe_graph/runtime/custom_kernel_launcher.h`

```cpp
namespace ge {
class SinkOpKernelLauncher : public gert::KernelLauncher {
 public:
  explicit SinkOpKernelLauncher(CustomTaskInfo *task_info);
  ge::graphStatus Launch(...) override;  // 两个重载
};
}
```

### 接口检查项

| 查查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，KernelLauncher 为新增公共类 |
| 接口说明 | 是否需要补充资料说明 | 是，需说明基类封装动机 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值 | 是 |
| 接口兼容 | 接口行为兼容性 | 是，Launch 两个重载接口签名不变 |
| 接口兼容 | 接口有无兼容性 | 是，新类编译期可见 |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | 是，KernelLauncher 在 Distribute 时构造 |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 是，task_info_ nullptr 时 GE_ASSERT 失败 |
| 接口约束 | 是否需要设计单独的测试用例 | 是 |

## 软件设计

### 关键数据结构

无新增数据结构，仅新增类定义。

### 关键技术/算法

- **虚函数封装**：通过基类虚函数统一 Launch 行为
- **委托模式**：派生类持有 task_info_ 指针，委托执行

### 流程设计

```
Distribute阶段:
  CustomTaskInfo::Distribute():
    ├─ 构造 kernel_launcher_ = make_unique<SinkOpKernelLauncher>(this)
    ├─ 传递 kernel_launcher_.get() 到 Context AdditionalInput

Execute阶段（算子内部）:
  算子Execute():
    ├─ ctx->LaunchKernel(func, dim, args)  // Mode A
    │   → launcher->Launch(func, dim, args, stream)
    │     → task_info_->DoLaunchKernel(func, dim, args, stream)
    ├─ ctx->LaunchKernel(func, dim, buf, size)  // Mode B
    │   → launcher->Launch(func, dim, buf, size, stream)
    │     → task_info_->DoLaunchKernel(func, dim, buf, size, stream)
```

### 对子模块的修改

- **graph_metadef**：新增 kernel_launcher.h、custom_kernel_launcher.h/.cc
- **runtime/v1**：无修改（KernelLauncher 在 graph_metadef）

---

# 特性2：EagerOpExecutionContext 修改

## 整体介绍

EagerOpExecutionContext 的 AdditionalInputIndex 删除 kLaunchSelfPtr/kLaunchFuncPtr，新增 kKernelLauncher。LaunchKernel 实现简化为调用 launcher->Launch()。

## 功能需求

### 功能需求1：AdditionalInputIndex 变更

#### 1. 介绍

删除 kLaunchSelfPtr 和 kLaunchFuncPtr，新增 kKernelLauncher，减少 1 个 AdditionalInput。

#### 2. 输入

无（枚举定义）

#### 3. 处理

```cpp
// eager_op_execution_context.h

enum class AdditionalInputIndex : uint32_t {
  kDeviceAllocator = 0,
  kStream,
  kKernelLauncher,   // 新增：替代 kLaunchSelfPtr + kLaunchFuncPtr
  kArgsMemoryInfo,   // Mode B placeholder: ArgsMemoryInfo 结构体指针
};
```

删除：
- `kLaunchSelfPtr`（原索引 2）
- `kLaunchFuncPtr`（原索引 3）
- `kHostArgsBuffer`（原索引 4）
- `kHostArgsSize`（原索引 5）
- `kDeviceArgs`（原索引 6）

新增：
- `kKernelLauncher`（索引 2）
- `kArgsMemoryInfo`（索引 3，ArgsMemoryInfo 结构体指针）

Mode B placeholder 合并：
- 三个独立字段合并为单个 ArgsMemoryInfo 结构体指针
- AdditionalInput 数量从 6 个减少到 4 个

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| AdditionalInputIndex | EagerOpExecutionContext | 简化 AdditionalInput |

### 功能需求2：LaunchKernel 实现简化

#### 1. 介绍

删除静态回调逻辑，改为调用 launcher->Launch()。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| launcher | AdditionalInput | KernelLauncher 指针 |

#### 3. 处理

```cpp
// eager_op_execution_context.cc

// 删除
using LaunchKernelFunc = ge::graphStatus (*)(void *self_ptr, aclrtFuncHandle func,
                                              uint32_t block_dim, void *host_buf,
                                              size_t args_size, rtStream stream);

// Mode A（简化）
ge::graphStatus EagerOpExecutionContext::LaunchKernel(aclrtFuncHandle func,
                                                       uint32_t block_dim,
                                                       const AnnotatedKernelArgs &args) {
  auto additional_start_index = GetAdditionalInputStartIndex();
  GE_ASSERT_TRUE(additional_start_index >= 0);

  auto *launcher = GetInputValue<KernelLauncher*>(
      additional_start_index + static_cast<int64_t>(AdditionalInputIndex::kKernelLauncher));
  GE_ASSERT_NOTNULL(launcher);

  auto stream = GetStream();

  return launcher->Launch(func, block_dim, args, stream);
}

// Mode B（简化）
ge::graphStatus EagerOpExecutionContext::LaunchKernel(aclrtFuncHandle func,
                                                        uint32_t block_dim,
                                                        const KernelArgs &args) {
  auto additional_start_index = GetAdditionalInputStartIndex();
  GE_ASSERT_TRUE(additional_start_index >= 0);

  auto *launcher = GetInputValue<KernelLauncher*>(
      additional_start_index + static_cast<int64_t>(AdditionalInputIndex::kKernelLauncher));
  GE_ASSERT_NOTNULL(launcher);

  auto stream = GetStream();

  GE_ASSERT_NOTNULL(args.args_buf);
  GE_ASSERT_TRUE(args.args_size > 0U);

  return launcher->Launch(func, block_dim, args, stream);
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| LaunchKernel 调用 | Context | 简化为 launcher->Launch() |

## 非功能需求

### 可维护性

删除静态回调逻辑，代码更清晰，易于理解。

### 可测试性

可通过 Mock KernelLauncher 测试 Launch 调用路径，无需 Mock 静态函数。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 核心场景，Launch 调用路径简化 |
| 动态 Shape | 不适用 | 不涉及 |
| 动态 Shape 静态子图 | 适用 | 静态子图中 Launch 调用路径一致 |
| 离线场景 | 适用 | 不影响 OM 序列化 |
| 在线场景 | 适用 | 调用路径一致 |

## 性能

### 执行性能

Launch 调用路径简化：获取 launcher → launcher->Launch()

删除获取 self_ptr + launch_func 的两次 GetInputValue 调用，改为一次 GetInputValue + 虚函数调用。

开销：~ns 级，无显著差异。

## 接口设计

### 修改接口描述

**删除**：
```cpp
using LaunchKernelFunc = ge::graphStatus (*)(void *self_ptr, aclrtFuncHandle func,
                                              uint32_t block_dim, void *host_buf,
                                              size_t args_size, rtStream stream);
```

**新增**：
```cpp
enum class AdditionalInputIndex : uint32_t {
  kKernelLauncher = 2,  // 新增
  ...
};
```

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，AdditionalInputIndex 变更 |
| 接口兼容 | 接口行为兼容性 | 是，LaunchKernel 签名不变 |
| 接口兼容 | 接口有无兼容性 | 是，AdditionalInputIndex 变更需同步更新调用方 |
| 接口约束 | 是否需要设计单独的测试用例 | 是，验证 placeholder 索引调整 |

---

# 特性3：CustomTaskInfo 修改

## 整体介绍

CustomTaskInfo 新增 kernel_launcher_ 成员，新增 DoLaunchKernel 非静态方法。Distribute 时构造 KernelLauncher 并传递到 Context。

## 功能需求

### 功能需求1：新增 kernel_launcher_ 成员

#### 1. 介绍

CustomTaskInfo 持有 KernelLauncher 实例，生命周期为 Graph 级。

#### 2. 输入

无（成员定义）

#### 3. 处理

```cpp
// custom_task_info.h

class CustomTaskInfo : public TaskInfo {
 private:
  // 新增
  std::unique_ptr<gert::KernelLauncher> kernel_launcher_;

  // 已有成员保持不变
  gert::KernelContextHolder eager_context_holder_;
  std::shared_ptr<gert::memory::SinkOnlyAllocator> sink_only_allocator_;
  ...
};
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| kernel_launcher_ | CustomTaskInfo | 持有 KernelLauncher 实例 |

### 功能需求2：新增 DoLaunchKernel 非静态方法

#### 1. 介绍

新增两个 DoLaunchKernel 重载（Mode A/B），替代原有静态 LaunchKernel 方法。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| func | 算子 | Kernel 函数句柄 |
| block_dim | 算子 | Block 维度 |
| args/host_buf | 算子 | Args 数据 |
| stream | Context | 执行流 |

#### 3. 处理

```cpp
// custom_task_info.h

class CustomTaskInfo : public TaskInfo {
 public:
  // 新增：Mode A
  ge::graphStatus DoLaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                                 const gert::AnnotatedKernelArgs &args,
                                 rtStream stream);

// 新增：Mode B
  ge::graphStatus DoLaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                                  const gert::KernelArgs &args,
                                  rtStream stream);

  // 删除：静态 LaunchKernel
  // static ge::graphStatus LaunchKernel(void *self_ptr, ...) - 删除
};
```

```cpp
// custom_task_info.cc

// Mode A
ge::graphStatus CustomTaskInfo::DoLaunchKernel(aclrtFuncHandle func,
                                                uint32_t block_dim,
                                                const gert::AnnotatedKernelArgs &args,
                                                rtStream stream) {
  GE_ASSERT_NOTNULL(davinci_model_);

  auto *impl = args.impl_;
GE_ASSERT_NOTNULL(impl);

   void *buf = const_cast<void*>(impl->buffer.data());
   size_t size = impl->buffer.size();

   auto &va_pool = davinci_model_->GetVaPoolManager();
   VaPoolManager::AllocationResult result;
   Status st = va_pool.Allocate(size, result);
   if (st != SUCCESS) {
     return static_cast<ge::graphStatus>(st);
   }

   host_args_addr_ = reinterpret_cast<uint64_t>(result.host_addr);
   device_args_addr_ = reinterpret_cast<uint64_t>(result.va_ptr);
   segment_id_ = result.segment_id;
   args_size_ = result.size;

std::memcpy(result.host_addr, buf, size);

    // Mode A: SaveSlotDescs
    SaveSlotDescs(args.GetSlotDescs());

    // Mode A: Launch kernel with args
    auto ret = aclrtLaunchKernelWithConfig(func, block_dim, result.va_ptr, size, nullptr, stream);
    if (ret != ACL_SUCCESS) {
      GELOGE(FAILED, "aclrtLaunchKernelWithConfig failed, ret=%d", ret);
      return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

// Mode B
ge::graphStatus CustomTaskInfo::DoLaunchKernel(aclrtFuncHandle func,
                                                uint32_t block_dim,
                                                const gert::KernelArgs &args,
                                                rtStream stream) {
  GE_ASSERT_NOTNULL(davinci_model_);
  GE_ASSERT_NOTNULL(args.args_buf);
  GE_ASSERT_TRUE(args.args_size > 0U);

   auto &va_pool = davinci_model_->GetVaPoolManager();
   VaPoolManager::AllocationResult result;
   Status st = va_pool.Allocate(args.args_size, result);
   if (st != SUCCESS) {
     return static_cast<ge::graphStatus>(st);
}

    host_args_addr_ = reinterpret_cast<uint64_t>(result.host_addr);
   device_args_addr_ = reinterpret_cast<uint64_t>(result.va_ptr);
   segment_id_ = result.segment_id;
   args_size_ = result.size;  // 从Allocate返回值获取

   // 根据 args.placement 选择拷贝方式
   if (args.placement == gert::kPlacementHost) {
     auto ret = memcpy_s(result.host_addr, args.args_size,
                         args.args_buf, args.args_size);
     if (ret != EOK) {
       GELOGE(FAILED, "memcpy_s failed, ret=%d", ret);
       return ge::GRAPH_FAILED;
     }
   } else if (args.placement == gert::kPlacementDevice) {
     auto ret = aclrtMemcpy(result.host_addr, args.args_size,
                            args.args_buf, args.args_size,
                            ACL_MEMCPY_DEVICE_TO_HOST);
     if (ret != ACL_SUCCESS) {
      GELOGE(FAILED, "aclrtMemcpy D2H failed, ret=%d", ret);
      return ge::GRAPH_FAILED;
    }
  } else {
    GELOGE(FAILED, "Invalid placement=%d", args.placement);
    return ge::GRAPH_FAILED;
  }

  // 填充 args_memory_info_ 成员变量
  args_memory_info_.host_addr = result.host_addr;
  args_memory_info_.args_size = args.args_size;
  args_memory_info_.device_addr = result.va_ptr;

  // Mode B: 填充 kArgsMemoryInfo placeholder（索引 3）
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

  return ge::GRAPH_SUCCESS;
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| DoLaunchKernel | CustomTaskInfo | 非静态 Launch 方法 |

### 功能需求3：Distribute 构造 KernelLauncher

#### 1. 介绍

Distribute 时构造 KernelLauncher 并传递到 Context AdditionalInput。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| this | CustomTaskInfo | 自身指针 |

#### 3. 处理

```cpp
// custom_task_info.cc

Status CustomTaskInfo::Distribute() {
  GE_ASSERT_NOTNULL(op_desc_);
  GELOGI("CustomTaskInfo Distribute Start, op: %s", op_desc_->GetName().c_str());

  AscendString op_type(op_desc_->GetType().c_str());
  auto custom_op_ptr = CustomOpFactory::CreateOrGetCustomOp(op_type);
  GE_ASSERT_NOTNULL(custom_op_ptr);

  auto* args_update_op = dynamic_cast<ArgsUpdateSinkableOp*>(custom_op_ptr);

  // ... ConstructCustomKernelContextInputsOutputs ...

  std::vector<void *> ws_vec;

  // 新增：构造 KernelLauncher
  kernel_launcher_ = std::make_unique<SinkOpKernelLauncher>(this);

  // 修改：AdditionalInput 构造
  std::vector<void*> additional_inputs;
  if (args_update_op != nullptr) {
    // Mode B: kKernelLauncher + placeholders（索引调整为 3/4/5）
    additional_inputs = {sink_only_allocator_.get(), stream_,
                         kernel_launcher_.get(),  // 新增
                         nullptr, nullptr, nullptr};
  } else {
    // Mode A: kKernelLauncher only
    additional_inputs = {sink_only_allocator_.get(), stream_,
                         kernel_launcher_.get()};  // 新增
  }

  eager_context_holder_ = gert::KernelRunContextBuilder()
      .Inputs(GetHoldersRawPtr(inputs_holder))
      .Inputs(additional_inputs)
      .Outputs(GetHoldersRawPtr(outputs_holder))
      .Outputs({&ws_vec})
      .Build(op_desc_);

  // ... 后续逻辑保持不变 ...
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| KernelLauncher | Context AdditionalInput | 传递到 Context |

## 非功能需求

### 可维护性

删除静态 LaunchKernel 方法，改为非静态 DoLaunchKernel，逻辑更清晰。

### 可测试性

DoLaunchKernel 为非静态方法，可直接测试，无需传递 self_ptr。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 核心场景，Distribute 构造 KernelLauncher |
| 动态 Shape | 不适用 | 不涉及 |
| 动态 Shape 静态子图 | 适用 | 静态子图中 Distribute 流程一致 |
| 离线场景 | 适用 | 不影响 OM 序列化 |
| 在线场景 | 适用 | Distribute 流程一致 |

## 性能

### 模型编译时长

kernel_launcher_ 构造开销 ~μs 级（make_unique），对加载时长影响 < 1ms。

### 执行性能

DoLaunchKernel 为非静态方法，直接访问成员，无需 static_cast<CustomTaskInfo*>(self_ptr)。

删除一次指针强转开销，~ns 级，无显著差异。

## 接口设计

### 新增接口描述

**新增**：
```cpp
ge::graphStatus DoLaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                               const gert::AnnotatedKernelArgs &args,
                               rtStream stream);

ge::graphStatus DoLaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                               const gert::KernelArgs &args,
                               rtStream stream);
```

**删除**：
```cpp
static ge::graphStatus LaunchKernel(void *self_ptr, aclrtFuncHandle func,
                                    uint32_t block_dim, void *host_buf,
                                    size_t args_size, rtStream stream);
```

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，新增 DoLaunchKernel |
| 接口兼容 | 接口行为兼容性 | 是，删除静态方法，新增非静态方法 |
| 接口约束 | 是否需要设计单独的测试用例 | 是，验证 DoLaunchKernel |

## 软件设计

### 关键数据结构

```cpp
std::unique_ptr<gert::KernelLauncher> kernel_launcher_;
```

### 流程设计

```
Distribute阶段:
  ├─ 构造 kernel_launcher_ = make_unique<SinkOpKernelLauncher>(this)
  ├─ additional_inputs = {allocator, stream, kernel_launcher_.get(), ...}
  ├─ 传递到 Context

Execute阶段:
  ├─ 算子 ctx->LaunchKernel(...)
  ├─ Context: launcher->Launch(...)
  ├─ SinkOpKernelLauncher: task_info_->DoLaunchKernel(...)
  ├─ CustomTaskInfo: DoLaunchKernel 直接访问成员
```

---

# 特性4：原文档同步更新

## 整体介绍

重构影响 Mode A/B 文档中的 LaunchKernel 交互描述，需同步更新。

## Mode A 文档更新清单

### 更新位置：特性2：AnnotatedKernelArgs + LaunchKernel

#### 删除静态回调描述

删除原有 LaunchKernel 调用链（静态回调模式）描述。

#### 新增 KernelLauncher 描述

新增 LaunchKernel 调用链（KernelLauncher 封装）描述：
- Context 获取 KernelLauncher 指针
- Context 调用 launcher->Launch()
- SinkOpKernelLauncher 委托执行 DoLaunchKernel

#### Context 携带 Launch 信息 表格更新

| AdditionalInputIndex | 原值 | 新值 |
|---------------------|------|------|
| kDeviceAllocator (0) | sink_only_allocator_ | sink_only_allocator_ |
| kStream (1) | stream_ | stream_ |
| kKernelLauncher (2) | **新增** | kernel_launcher_.get() |
| ~~kLaunchSelfPtr~~ (2) | **删除** | ~~this~~ |
| ~~kLaunchFuncPtr~~ (3) | **删除** | ~~LaunchKernel~~ |

### 更新位置：接口设计

删除 LaunchKernelFunc typedef 定义。

## Mode B 文档更新清单

### 更新位置：功能需求2.5：LaunchKernel与Context交互流程

#### Distribute placeholder 构造更新

```cpp
if (args_update_op != nullptr) {
  // Mode B: kKernelLauncher + ArgsMemoryInfo placeholder（索引 3）
  additional_inputs = {sink_only_allocator_.get(), stream_,
                       kernel_launcher_.get(),
                       nullptr};  // kArgsMemoryInfo placeholder
}
```

#### Context 携带 Launch 信息 表格更新

| AdditionalInputIndex | Distribute值 | LaunchKernel填充值 |
|---------------------|--------------|-------------------|
| kKernelLauncher (2) | **新增** kernel_launcher_.get() | - |
| ~~kLaunchSelfPtr~~ (2) | **删除** | ~~this~~ |
| ~~kLaunchFuncPtr~~ (3) | **删除** | ~~LaunchKernel~~ |
| ~~kHostArgsBuffer~~ (3) | **删除** | ~~host_addr~~ |
| ~~kHostArgsSize~~ (4) | **删除** | ~~args_size~~ |
| ~~kDeviceArgs~~ (5) | **删除** | ~~va_ptr~~ |
| **kArgsMemoryInfo** (3) | **新增** nullptr | &args_memory_info_ |

#### LaunchKernel 填充 placeholder（合并）

```cpp
// 填充 args_memory_info_ 成员变量
args_memory_info_.host_addr = result.host_addr;
args_memory_info_.args_size = args.args_size;
args_memory_info_.device_addr = result.va_ptr;

// 填充 kArgsMemoryInfo placeholder（索引 3）
auto* chain_args_info = MutableInput(additional_input_start + 3U);
if (chain_args_info != nullptr) {
  chain_args_info->Set(&args_memory_info_, nullptr);
}
```

---

# DT设计

## 测试边界

**测试入口**：
- KernelLauncher：单元测试框架，验证 Launch 调用
- EagerOpExecutionContext：单元测试框架，验证 Launch 简化
- CustomTaskInfo：集成测试，完整 Distribute 流程

**测试出口**：
- KernelLauncher Launch 调用正确性
- placeholder 索引调整正确性
- DoLaunchKernel 非静态方法正确性

**打桩模块**：
- VaPoolManager（已有 UT）

## 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | KernelLauncher Launch 调用 | Mock CustomTaskInfo | UT |
| 功能 | SinkOpKernelLauncher 委托执行 | 验证 DoLaunchKernel 调用 | UT |
| 功能 | placeholder 索引调整 | Mode B Distribute 验证 | ST |
| 功能 | DoLaunchKernel 非静态方法 | 完整 Launch 流程 | UT |
| 兼容性 | Mode A/B 行为不变 | 对比重构前后 | ST |

### 新增 UT 测试文件

```cpp
// custom_kernel_launcher_unittest.cc
TEST(SinkOpKernelLauncherTest, LaunchModeA_Success) {
  MockCustomTaskInfo task_info;
  EXPECT_CALL(task_info, DoLaunchKernel(_, _, _, _))
      .WillOnce(Return(GRAPH_SUCCESS));

  SinkOpKernelLauncher launcher(&task_info);
  AnnotatedKernelArgs args(...);
  EXPECT_EQ(launcher.Launch(nullptr, 0, args, nullptr), GRAPH_SUCCESS);
}

TEST(SinkOpKernelLauncherTest, LaunchModeB_Success) {
  MockCustomTaskInfo task_info;
  EXPECT_CALL(task_info, DoLaunchKernel(_, _, _, _))  // 4个参数
      .WillOnce(Return(GRAPH_SUCCESS));

  SinkOpKernelLauncher launcher(&task_info);
  void *buf = malloc(1024);
  KernelArgs args{buf, 1024, kPlacementHost};  // 使用新签名
  EXPECT_EQ(launcher.Launch(nullptr, 0, args, nullptr), GRAPH_SUCCESS);
  free(buf);
}
```

## 测试框架设计

当前测试框架满足要求，新增 custom_kernel_launcher_unittest.cc。

---

# 验收标准

1. **功能验收**：
   - KernelLauncher 基类两个 Launch 重载正确
   - SinkOpKernelLauncher 委托执行正确
   - EagerOpExecutionContext Launch 简化正确
   - CustomTaskInfo DoLaunchKernel 非静态方法正确
   - placeholder 索引调整正确（ArgsMemoryInfo 索引 3）

2. **性能验收**：
   - 加载时长增加 < 1ms
   - 执行 Launch 调用开销无显著差异（~ns 级）

3. **兼容性验收**：
   - Mode A/B 行为不变
   - 算子调用 LaunchKernel 签名不变

4. **代码质量验收**：
   - 遵循编码军规
   - 单元测试覆盖率 > 80%
   - 集成测试通过率 100%

---

# 设计文档检查结果

## KernelLauncher 重构检查

- [x] **跨特性交叉影响**：已按 cross_feature_check.md 逐场景分析，方案涉及 graph_metadef/ 和 runtime/v1/，已检查静态Shape、动态Shape静态子图、离线场景、在线场景，方案与现有刷新机制兼容，不影响RT2动态shape执行流程。- [x] **关键特性设计原则**：已加载 memory-constraints.md，方案遵循执行热路径零分配原则（新增虚函数调用开销 ~ns 级），遵循生命周期管理原则（kernel_launcher_ 为 Graph 级），无突破已有设计原则。

## VaPoolManager 重构关联

- [x] **Allocate调用变更**：`Allocate(size, result)` 返回 `{va_ptr, host_addr, size, segment_id}`
- [x] **segment_id用途**：用于 ModelArgsManager 合并地址，同一 segment 的地址合并成连续段后批量 H2D
- [x] **H2D责任归属**：由 ModelArgsManager 负责，按 segment_id 合并地址后统一处理
- [x] **args_table_segment_id定义**：ParseModelTaskDef阶段VaPoolManager初始化时获取的segment_id（通常是0），用于判断自定义算子地址是否需要合并到args_table H2D流程

---

---

# 特性5：Launch Placement 参数支持

## 整体介绍

Mode B Launch 增加 Placement 参数，支持 args_buf 来源于 host 或 device 内存。通过 KernelArgs 结构体封装参数，减少函数参数数量。

## 功能需求

### 功能需求1：Placement 枚举定义

#### 1. 介绍

Placement 枚举标识 args_buf 的内存位置，定义在 kernel_launcher.h 中。

#### 2. 输入

无（枚举定义）

#### 3. 处理

```cpp
// kernel_launcher.h

enum Placement {
  kPlacementHost = 0,     // host data addr
  kPlacementDevice = 1,   // device data addr
  kPlacementEnd,
};
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| Placement 枚举 | kernel_launcher.h | 标识 args_buf 内存位置 |

### 功能需求2：KernelArgs 结构体定义

#### 1. 介绍

KernelArgs 结构体封装 Mode B Launch 的三个参数（args_buf、args_size、placement），减少函数参数数量。

#### 2. 输入

无（结构体定义）

#### 3. 处理

```cpp
// kernel_launcher.h

struct KernelArgs {
  void *args_buf;
  size_t args_size;
  Placement placement;
};
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| KernelArgs 结构体 | kernel_launcher.h | 封装 Mode B Launch 参数 |

### 功能需求3：Mode B Launch 签名变更

#### 1. 介绍

Mode B Launch 重载签名变更：从 `(void* host_buf, size_t args_size, stream)` 改为 `(const KernelArgs& args, stream)`。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| args | 算子 | KernelArgs 结构体（buf + size + placement） |

#### 3. 处理

**签名对比**：

| 重载 | 原签名 | 新签名 |
|------|--------|--------|
| Mode A | `Launch(func, dim, AnnotatedKernelArgs, stream)` | **不变** |
| Mode B | `Launch(func, dim, void* host_buf, size_t args_size, stream)` **（已删除）** | `Launch(func, dim, const KernelArgs& args, stream)` **（新增）** |

**两个重载签名统一形式**：
- Mode A: 结构体 `AnnotatedKernelArgs`（buffer + slot_descs）
- Mode B: 结构体 `KernelArgs`（buf + size + placement）

**算子适配说明**：
- Mode B 算子需从旧签名 `LaunchKernel(func, dim, buf, size)` 适配为新签名 `LaunchKernel(func, dim, KernelArgs{buf, size, placement}, stream)`
- 必须显式指定 `placement` 参数（kPlacementHost 或 kPlacementDevice）

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| Mode B Launch 签名 | KernelLauncher | 结构体封装参数 |

### 功能需求4：DoLaunchKernel Placement 拷贝逻辑

#### 1. 介绍

DoLaunchKernel 根据 `args.placement` 选择拷贝方式：host 内存用 memcpy_s，device 内存用 aclrtMemcpy。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| args.placement | 算子 | 标识 args_buf 内存位置 |
| args.args_buf | 算子 | args buffer 地址 |
| args.args_size | 算子 | args buffer 大小 |
| result.host_addr | VaPoolManager | VA池分配的 host 地址 |

#### 3. 处理

```cpp
// Mode B DoLaunchKernel

ge::graphStatus CustomTaskInfo::DoLaunchKernel(aclrtFuncHandle func,
uint32_t block_dim,
                                                const gert::KernelArgs &args,
                                                rtStream stream) {
  GE_ASSERT_NOTNULL(davinci_model_);
  GE_ASSERT_NOTNULL(args.args_buf);
  GE_ASSERT_TRUE(args.args_size > 0U);

   auto &va_pool = davinci_model_->GetVaPoolManager();
   VaPoolManager::AllocationResult result;
   Status st = va_pool.Allocate(args.args_size, result);
   if (st != SUCCESS) {
     return static_cast<ge::graphStatus>(st);
   }

   host_args_addr_ = reinterpret_cast<uint64_t>(result.host_addr);
   device_args_addr_ = reinterpret_cast<uint64_t>(result.va_ptr);
   segment_id_ = result.segment_id;
   args_size_ = result.size;

   // 根据 placement 选择拷贝方式
   if (args.placement == gert::kPlacementHost) {
     // Host memory: memcpy_s
     auto ret = memcpy_s(result.host_addr, args.args_size,
                         args.args_buf, args.args_size);
     if (ret != EOK) {
       GELOGE(FAILED, "memcpy_s failed, ret=%d", ret);
       return ge::GRAPH_FAILED;
     }
   } else if (args.placement == gert::kPlacementDevice) {
     // Device memory: aclrtMemcpy D2H
     auto ret = aclrtMemcpy(result.host_addr, args.args_size,
                           args.args_buf, args.args_size,
                           ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
      GELOGE(FAILED, "aclrtMemcpy D2H failed, ret=%d", ret);
      return ge::GRAPH_FAILED;
    }
  } else {
    GELOGE(FAILED, "Invalid placement=%d", args.placement);
    return ge::GRAPH_FAILED;
  }

  // Mode B: 填充 placeholder（索引 3/4/5）
  // ...

  return ge::GRAPH_SUCCESS;
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| args buffer 拷贝 | VA pool host_addr | 根据 placement 选择拷贝方式 |

## 非功能需求

### 可维护性

Placement 参数显式标识内存位置，避免隐式假设，代码更清晰。

### 可测试性

可通过 Mock 验证 placement 分支逻辑，测试 host/device 两种场景。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 核心场景，placement 在 Launch 时传入 |
| 动态 Shape | 不适用 | 不涉及 |
| 动态 Shape 静态子图 | 适用 | 静态子图中 Launch 流程一致 |
| 离线场景 | 适用 | 不影响 OM 序列化 |
| 在线场景 | 适用 | Launch 调用路径一致 |

## 性能

### 执行性能

- Host 拷贝：memcpy_s（~μs 级，取决于 args_size）
- Device 拷贝：aclrtMemcpy D2H（~μs 级，取决于 args_size 和 PCIe 带宽）

Device 拷贝比 Host 拷贝慢，算子应尽量使用 host 内存构造 args。

## 接口设计

### 新增数据结构

**头文件**：`inc/graph_metadef/external/exe_graph/runtime/kernel_launcher.h`

```cpp
enum Placement {
  kPlacementHost = 0,
  kPlacementDevice = 1,
  kPlacementEnd,
};

struct KernelArgs {
  void *args_buf;
  size_t args_size;
  Placement placement;
};
```

### 接口签名变更

**Mode B Launch 签名变更**：

```cpp
// 原签名（删除）
virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                               void *host_buf, size_t args_size,
                               rtStream stream) = 0;

// 新签名
virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                               const KernelArgs &args,
                               rtStream stream) = 0;
```

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，Placement 和 KernelArgs 为新增公共类型 |
| 接口说明 | 是否需要补充资料说明 | 是，需说明 placement 使用场景 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值 | 是 |
| 接口兼容 | 接口行为兼容性 | 是，Launch 签名变更，算子需适配 |
| 接口兼容 | 接口有无兼容性 | 是，新签名编译期可见 |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | 是，placement 无默认值，算子必须显式传 |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 是，placement 无效返回错误 |
| 接口约束 | 是否需要设计单独的测试用例 | 是，验证 placement 分支逻辑 |

## 软件设计

### 关键数据结构

```cpp
struct KernelArgs {
  void *args_buf;
  size_t args_size;
  Placement placement;
};
```

### 流程设计

```
算子Execute():
   ├─ 构造 KernelArgs args{buf, size, placement}
   ├─ ctx->LaunchKernel(func, dim, args)
   │   → launcher->Launch(func, dim, args, stream)
   │     → task_info_->DoLaunchKernel(func, dim, args, stream)
   │       ├─ VaPoolManager::Allocate(args.args_size, result)
   │       ├─ 根据 args.placement 选择拷贝方式:
   │       │   ├─ kPlacementHost: memcpy_s(args.args_buf → result.host_addr)
   │       │   ├─ kPlacementDevice: aclrtMemcpy D2H(args.args_buf → result.host_addr)
   │       ├─ 存储 segment_id（用于后续地址合并）
   │       ├─ 填充 args_memory_info_ 成员变量
```

### 对子模块的修改

- **kernel_launcher.h**：新增 Placement 枚举、KernelArgs 结构体，修改 Mode B Launch 签名
- **custom_kernel_launcher.h/.cc**：修改 Mode B Launch 方法签名
- **custom_task_info.h/.cc**：修改 DoLaunchKernel 签名，新增 placement 分支拷贝逻辑，segment_index → segment_id
- **eager_op_execution_context.h/.cc**：修改 Mode B LaunchKernel 签名

---

# DT设计（更新）

## 测试设计（新增 Placement 测试）

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | Placement Host 拷贝 | 验证 memcpy_s 调用 | UT |
| 功能 | Placement Device 拷贝 | Mock aclrtMemcpy，验证 D2H | UT |
| 功能 | Placement 无效值 | 验证错误返回 | UT |
| 功能 | KernelArgs 结构体封装 | 验证参数传递正确性 | UT |

### 新增 UT 测试用例

```cpp
TEST(SinkOpKernelLauncherTest, LaunchModeB_PlacementHost) {
  MockCustomTaskInfo task_info;
  EXPECT_CALL(task_info, DoLaunchKernel(_, _, _, _))
      .WillOnce(Return(GRAPH_SUCCESS));

  SinkOpKernelLauncher launcher(&task_info);
  void *buf = malloc(1024);
  KernelArgs args{buf, 1024, kPlacementHost};
  EXPECT_EQ(launcher.Launch(nullptr, 0, args, nullptr), GRAPH_SUCCESS);
  free(buf);
}

TEST(SinkOpKernelLauncherTest, LaunchModeB_PlacementDevice) {
  MockCustomTaskInfo task_info;
  EXPECT_CALL(task_info, DoLaunchKernel(_, _, _, _))
      .WillOnce(Return(GRAPH_SUCCESS));

  SinkOpKernelLauncher launcher(&task_info);
  void *buf = malloc(1024);
  KernelArgs args{buf, 1024, kPlacementDevice};
  EXPECT_EQ(launcher.Launch(nullptr, 0, args, nullptr), GRAPH_SUCCESS);
  free(buf);
}

TEST(CustomTaskInfoTest, DoLaunchKernel_PlacementHost_Success) {
  // Mock VaPoolManager
  // 验证 memcpy_s 调用
}

TEST(CustomTaskInfoTest, DoLaunchKernel_PlacementDevice_Success) {
  // Mock VaPoolManager + aclrtMemcpy
  // 验证 ACL_MEMCPY_DEVICE_TO_HOST
}

TEST(CustomTaskInfoTest, DoLaunchKernel_InvalidPlacement) {
  KernelArgs args{nullptr, 0, kPlacementEnd};
  EXPECT_EQ(task_info.DoLaunchKernel(nullptr, 0, args, nullptr), GRAPH_FAILED);
}
```

---

# 验收标准（更新）

1. **功能验收**：
   - Placement 枚举定义正确
   - KernelArgs 结构体封装正确
   - Mode B Launch 签名变更正确
   - DoLaunchKernel placement 分支拷贝逻辑正确（host/device）
   - Mode A Launch 签名不变

2. **性能验收**：
   - Host 拷贝开销 ~μs 级（memcpy_s）
   - Device 拷贝开销 ~μs 级（aclrtMemcpy D2H）

3. **兼容性验收**：
   - Mode A 行为不变
   - Mode B 算子需适配新签名（KernelArgs 结构体）

---

# 特性6：合并 AdditionalInput placeholder

## 整体介绍

Mode B 的三个 placeholder（kHostArgsBuffer/kHostArgsSize/kDeviceArgs）合并为单个 ArgsMemoryInfo 结构体指针，简化 AdditionalInput 数量和填充逻辑。

## 功能需求

### 功能需求1：ArgsMemoryInfo 结构体定义

#### 1. 介绍

ArgsMemoryInfo 封装 VaPoolManager 分配的三个字段：host_addr、args_size、device_addr。

#### 2. 输入

无（结构体定义）

#### 3. 处理

```cpp
// kernel_launcher.h

struct ArgsMemoryInfo {
  void *host_addr;     // VaPoolManager 分配的 host 地址
  size_t args_size;    // args 大小
  void *device_addr;   // VaPoolManager 分配的 VA 地址
};
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| ArgsMemoryInfo 结构体 | kernel_launcher.h | 封装 placeholder 三个字段 |

### 功能需求2：AdditionalInputIndex 变更

#### 1. 介绍

删除 kHostArgsBuffer/kHostArgsSize/kDeviceArgs，新增 kArgsMemoryInfo，从 6 个 AdditionalInput 减少到 4 个。

#### 2. 输入

无（枚举变更）

#### 3. 处理

| 索引 | 原字段 | 新字段 |
|------|--------|--------|
| 0 | kDeviceAllocator | kDeviceAllocator |
| 1 | kStream | kStream |
| 2 | kKernelLauncher | kKernelLauncher |
| 3 | kHostArgsBuffer | **kArgsMemoryInfo**（ArgsMemoryInfo*） |
| 4 | kHostArgsSize | **删除** |
| 5 | kDeviceArgs | **删除** |

```cpp
enum class AdditionalInputIndex : uint32_t {
  kDeviceAllocator = 0,
  kStream = 1,
  kKernelLauncher = 2,
  kArgsMemoryInfo = 3,  // 新增：ArgsMemoryInfo 结构体指针
};
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| AdditionalInputIndex | EagerOpExecutionContext | 简化为 4 个 |

### 功能需求3：CustomTaskInfo 成员变量新增

#### 1. 介绍

新增 args_memory_info_ 成员变量（ArgsMemoryInfo 类型），存储 DoLaunchKernel 时填充的信息，供 UpdateHostArgs 使用。

#### 2. 输入

无（成员定义）

#### 3. 处理

```cpp
// custom_task_info.h

class CustomTaskInfo : public TaskInfo {
 private:
  // 新增：Mode B args memory info
  ArgsMemoryInfo args_memory_info_;

  // 已有成员保持不变
  std::unique_ptr<gert::KernelLauncher> kernel_launcher_;
  gert::KernelContextHolder eager_context_holder_;
  ...
};
```

**关键**：args_memory_info_ 为成员变量，非临时栈对象，保证 UpdateHostArgs 时指针有效。

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| args_memory_info_ | CustomTaskInfo | 存储分配的 args 内存信息 |

### 功能需求4：Distribute placeholder 构造变更

#### 1. 介绍

Distribute 时 placeholder 从 3 个减少到 1 个（ArgsMemoryInfo 指针，初始为 nullptr）。

#### 2. 输入

无（构造逻辑）

#### 3. 处理

```cpp
// CustomTaskInfo::Distribute()

// Mode B
if (args_update_op != nullptr) {
  kernel_launcher_ = std::make_unique<SinkOpKernelLauncher>(this);

  // placeholder: kArgsMemoryInfo（索引 3）
  additional_inputs = {sink_only_allocator_.get(), stream_,
                       kernel_launcher_.get(),
                       nullptr};  // ArgsMemoryInfo placeholder
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| AdditionalInput 构造 | Context | 简化为 4 个参数 |

### 功能需求5：DoLaunchKernel 填充逻辑变更

#### 1. 介绍

DoLaunchKernel 填充 args_memory_info_ 成员变量，并通过 MutableInput 更新 placeholder。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| result.host_addr | VaPoolManager | host 地址 |
| args.args_size | 算子传入 | args 大小 |
| result.va_ptr | VaPoolManager | VA 地址 |

#### 3. 处理

```cpp
// CustomTaskInfo::DoLaunchKernel（Mode B）

ge::graphStatus CustomTaskInfo::DoLaunchKernel(aclrtFuncHandle func,
                                                uint32_t block_dim,
                                                const gert::KernelArgs &args,
                                                rtStream stream) {
  // ... VaPoolManager::Allocate ...

  // 填充 args_memory_info_ 成员变量
  args_memory_info_.host_addr = result.host_addr;
  args_memory_info_.args_size = args.args_size;
  args_memory_info_.device_addr = result.va_ptr;

  // ... placement 拷贝逻辑 ...

  // 填充 placeholder（索引 3）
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

  return ge::GRAPH_SUCCESS;
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| args_memory_info_ | CustomTaskInfo | 已填充分配信息 |
| placeholder | Context | 已更新为 args_memory_info_ 指针 |

### 功能需求6：便捷接口实现变更

#### 1. 介绍

三个便捷接口（GetHostArgsBuffer/GetHostArgsSize/GetDeviceArgs）签名不变，内部从 ArgsMemoryInfo 结构体获取字段。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| args_info | AdditionalInput | ArgsMemoryInfo 结构体指针 |

#### 3. 处理

```cpp
// UpdateHostArgsContext 便捷接口（签名不变）

inline uintptr_t GetHostArgsBuffer() const {
  auto additional_start = GetAdditionalInputStartIndex();
  if (additional_start < 0) {
    return 0;
  }
  auto* args_info = GetInputValue<ArgsMemoryInfo*>(
      static_cast<size_t>(additional_start) +
      static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
  return args_info != nullptr ? reinterpret_cast<uintptr_t>(args_info->host_addr) : 0;
}

inline size_t GetHostArgsSize() const {
  auto additional_start = GetAdditionalInputStartIndex();
  if (additional_start < 0) {
    return 0;
  }
  auto* args_info = GetInputValue<ArgsMemoryInfo*>(
      static_cast<size_t>(additional_start) +
      static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
  return args_info != nullptr ? args_info->args_size : 0;
}

inline uintptr_t GetDeviceArgs() const {
  auto additional_start = GetAdditionalInputStartIndex();
  if (additional_start < 0) {
    return 0;
  }
  auto* args_info = GetInputValue<ArgsMemoryInfo*>(
      static_cast<size_t>(additional_start) +
      static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
  return args_info != nullptr ? reinterpret_cast<uintptr_t>(args_info->device_addr) : 0;
}
```

**关键设计**：
- 便捷接口签名不变，算子调用方式不变
- 内部从 ArgsMemoryInfo 结构体指针获取字段
- args_info 指针指向 CustomTaskInfo 成员变量 args_memory_info_，生命周期为 Graph 级

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| GetHostArgsBuffer | 算子 | 返回 host_addr |
| GetHostArgsSize | 算子 | 返回 args_size |
| GetDeviceArgs | 算子 | 返回 device_addr |

## 非功能需求

### 可维护性

合并 placeholder 简化 AdditionalInput 管理，从 6 个减少到 4 个，填充逻辑更清晰。

### 可测试性

可通过 Mock ArgsMemoryInfo 测试便捷接口，验证字段获取正确性。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 核心场景，args_memory_info_ 生命周期为 Graph 级 |
| 动态 Shape | 不适用 | 不涉及 |
| 动态 Shape 静态子图 | 适用 | 静态子图中 args_memory_info_ 正常管理 |
| 离线场景 | 适用 | 不影响 OM 序列化 |
| 在线场景 | 适用 | Distribute 流程一致 |

## 性能

### 执行性能

- placeholder 填充：从 3 次 MutableInput 调用减少到 1 次
- 便捷接口：增加一次指针解引用开销（~ns 级，无显著差异）
- args_memory_info_ 为成员变量，无动态内存分配

## 接口设计

### 新增数据结构

```cpp
struct ArgsMemoryInfo {
  void *host_addr;
  size_t args_size;
  void *device_addr;
};
```

### AdditionalInputIndex 变更

```cpp
enum class AdditionalInputIndex : uint32_t {
  kDeviceAllocator = 0,
  kStream = 1,
  kKernelLauncher = 2,
  kArgsMemoryInfo = 3,
};
```

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，ArgsMemoryInfo 为新增公共类型 |
| 接口说明 | 是否需要补充资料说明 | 是，需说明合并动机 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值 | 是 |
| 接口兼容 | 接口行为兼容性 | 是，便捷接口签名不变 |
| 接口兼容 | 接口有无兼容性 | 是，编译期可见 |
| 接口约束 | 是否需要设计单独的测试用例 | 是，验证 args_memory_info_ 生命周期 |

## 软件设计

### 关键数据结构

```cpp
struct ArgsMemoryInfo {
  void *host_addr;
  size_t args_size;
  void *device_addr;
};
```

### 流程设计

```
Distribute阶段:
  ├─ 构造 additional_inputs = {allocator, stream, launcher, nullptr}
  ├─ placeholder: kArgsMemoryInfo（索引 3）

DoLaunchKernel阶段:
  ├─ args_memory_info_.host_addr = result.host_addr
  ├─ args_memory_info_.args_size = args.args_size
  ├─ args_memory_info_.device_addr = result.va_ptr
  ├─ MutableInput(additional_start + 3)->Set(&args_memory_info_)

UpdateHostArgs阶段（算子调用）:
  ├─ GetHostArgsBuffer() → args_info->host_addr
  ├─ GetHostArgsSize() → args_info->args_size
  ├─ GetDeviceArgs() → args_info->device_addr
```

### 对子模块的修改

- **kernel_launcher.h**：新增 ArgsMemoryInfo 结构体
- **custom_task_info.h**：新增 args_memory_info_ 成员变量
- **custom_task_info.cc**：Distribute placeholder 构造、DoLaunchKernel 填充逻辑
- **eager_op_execution_context.h**：AdditionalInputIndex 枚举变更
- **update_host_args_context.cc**：便捷接口实现变更

---

# DT设计（更新）

## 测试设计（新增 ArgsMemoryInfo 测试）

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | ArgsMemoryInfo 结构体封装 | 验证字段正确性 | UT |
| 功能 | placeholder 填充逻辑 | 验证 MutableInput 调用 | UT |
| 功能 | args_memory_info_ 生命周期 | 验证成员变量存储 | UT |
| 功能 | 便捷接口正确性 | Mock ArgsMemoryInfo，验证返回值 | UT |

### 新增 UT 测试用例

```cpp
TEST(CustomTaskInfoTest, DoLaunchKernel_FillArgsMemoryInfo) {
  CustomTaskInfo task_info;
  KernelArgs args{buf, 1024, kPlacementHost};

  EXPECT_EQ(task_info.DoLaunchKernel(nullptr, 0, args, nullptr), GRAPH_SUCCESS);
  EXPECT_EQ(task_info.args_memory_info_.args_size, 1024);
  EXPECT_NE(task_info.args_memory_info_.host_addr, nullptr);
  EXPECT_NE(task_info.args_memory_info_.device_addr, nullptr);
}

TEST(UpdateHostArgsContextTest, GetHostArgsBuffer_FromArgsMemoryInfo) {
  ArgsMemoryInfo args_info{host_buf, 1024, va_ptr};
  // Mock Context AdditionalInput
  EXPECT_EQ(ctx.GetHostArgsBuffer(), reinterpret_cast<uintptr_t>(host_buf));
  EXPECT_EQ(ctx.GetHostArgsSize(), 1024);
  EXPECT_EQ(ctx.GetDeviceArgs(), reinterpret_cast<uintptr_t>(va_ptr));
}
```

---

# 验收标准（更新）

1. **功能验收**：
   - ArgsMemoryInfo 结构体定义正确
   - AdditionalInputIndex 简化为 4 个
   - DoLaunchKernel 填充 args_memory_info_ 正确
   - placeholder 填充逻辑简化（单次 MutableInput）
   - 便捷接口签名不变，返回值正确

2. **性能验收**：
   - placeholder 填充开销减少（3 次 → 1 次）
   - 便捷接口增加一次指针解引用（~ns 级）

3. **兼容性验收**：
   - 算子调用便捷接口方式不变
   - args_memory_info_ 生命周期正确（Graph 级）

---

**文档版本**：v1.3（VaPoolManager重构同步更新）
**创建日期**：2026-05-12
**更新日期**：2026-05-13（Allocate调用方式变更、segment_id更新）
**作者**：Agent