# 简介

## 目的

本文档描述 GE（Graph Engine）自定义算子 args table 内存分配机制重新设计的软件需求和设计。读者为 GE 框架开发人员和测试人员。

## 范围

**包括**：
- 移除 VaPoolManager，简化内存管理架构
- ModelArgsManager 预留分配机制（ParseModelTaskDef 统计 + AllocModelArgs 追加）
- AllocateArgsTable 接口设计（预留优先 + 额外分配 fallback）
- IntegrateCustomOpArgs 批量处理流程
- H2D 拷贝策略（预留段合并 + 额外段独立）

**不包括**：
- Mode A/B 地址刷新机制（见 Mode A/B 设计文档）
- ArgsIoAddrsUpdater 映射机制（见 Mode B 设计文档）
- UpdateModelParam 算子实现细节
- metadef 目录具体实现

---

# 总体概述

## 软件概述

### 项目介绍

本项目是 CANN GE「语言无关自定义算子入图」特性的阶段 2.3 迭代，在阶段 2.2（地址刷新）基础上重新设计 args table 内存分配机制。原 VaPoolManager 设计存在职责不清、概念暴露过多等问题，本次重构将其移除，改为 ModelArgsManager 内部预留 + 额外申请方案。

### 产品环境介绍

本特性涉及 GE 编译器、V1 运行时两个子系统：
- **编译器**：ParseModelTaskDef 统计预留大小
- **V1 运行时**：ModelArgsManager 管理预留/额外内存，CustomTaskInfo 调用分配接口

## 软件功能

1. **预留分配**：ParseModelTaskDef 按 placement 统计预留大小，AllocModelArgs 追加到 model_args
2. **AllocateArgsTable 接口**：预留优先，不足时申请额外内存（大小 = 预留/2）
3. **批量集成**：所有 custom op Distribute 完成后，IntegrateCustomOpArgs 统一处理
4. **H2D 拷贝**：预留段合并到现有 H2D 流程，额外段按块独立拷贝

## 设计约束

1. **allocation_id 与 args table 无关**：allocation_id 用于 tensor 内存刷新，args table 内存独立管理
2. **预留追加到现有 placement**：预留内存追加到现有 model_args，不创建新的 placement
3. **额外内存独立管理**：额外申请的内存存储在 extra_args_pools_，刷新数据存储在 extra_policy_to_update_datas_[kUpdateModelIo]
4. **执行热路径零分配**：UpdateForExecute 中禁止动态申请内存
5. **预留大小计算**：(input + output + 16) * 8，按 placement 分组统计（不含 workspace）
6. **额外内存统一刷新策略**：额外内存统一使用 kUpdateModelIo policy，I/O 变化时全部 H2D，不按 policy 分级

## 假设和依赖关系

1. **依赖阶段 2.2**：Mode A/B 地址刷新机制已完整实现
2. **依赖现有刷新链路**：ModelArgsManager 刷新机制、ArgsIoAddrsUpdater 映射已可用
3. **依赖 custom op Distribute 流程**：Distribute 时调用 AllocateArgsTable，完成后调用 IntegrateCustomOpArgs

---

# 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | **核心场景**，预留/额外分配在加载阶段完成，执行阶段无额外开销 |
| 动态 Shape | 不适用 | 自定义算子 args table 仅支持静态 shape |
| 动态 Shape 静态子图 | 适用 | 静态子图中自定义算子正常使用预留/额外分配机制 |
| 离线场景 | 适用 | 预留大小在 OM 中记录，加载时追加到 model_args |
| 在线场景 | 适用 | Distribute 流程一致 |

---

# 特性1：移除 VaPoolManager

## 整体介绍

完全移除 VaPoolManager 类及其相关接口，简化内存管理架构。CustomTaskInfo 直接调用 ModelArgsManager::AllocateArgsTable 接口分配 args 内存。

## 功能需求

### 功能需求1：删除 VaPoolManager

#### 1. 介绍

删除 VaPoolManager 类及所有相关文件、接口调用。

#### 2. 输入

无（删除操作）

#### 3. 处理

```
删除文件:
  - runtime/v1/graph/load/model_manager/va_pool_manager.h
  - runtime/v1/graph/load/model_manager/va_pool_manager.cc

删除调用:
  - DavinciModel: 删除 va_pool_manager_ 成员及 Init 调用
  - CustomTaskInfo: 删除 VaPoolManager::Allocate 调用，改为 ModelArgsManager::AllocateArgsTable
  - ModelArgsManager: 删除 VaPoolManager 相关逻辑

更新测试:
  - 删除 va_pool_manager_unittest.cc
```

#### 4. 输出

代码库中不再存在 VaPoolManager 相关代码。

## 非功能需求

### 可维护性

移除 VaPoolManager 后，内存管理职责单一化到 ModelArgsManager，代码更易理解维护。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 删除不影响静态 shape 执行流程 |
| 动态 Shape 静态子图 | 适用 | 静态子图中正常工作 |
| 离线场景 | 适用 | 删除不影响 OM 序列化 |
| 在线场景 | 适用 | 删除不影响在线执行 |

---

# 特性2：预留分配机制

## 整体介绍

ParseModelTaskDef 按 placement 统计预留大小，AllocModelArgs 追加预留内存到 model_args，记录 reserved_segment_starts_。

## 功能需求

### 功能需求1：ParseModelTaskDef 统计预留大小

#### 1. 介绍

在 ParseModelTaskDef 中遍历所有 task，统计每个 placement 的预留大小。预留大小计算公式：`(input_count + output_count + 16) * 8`（不含 workspace）。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| model_task_def | DavinciModel | 模型 task 定义 |
| task_list | DavinciModel | task 列表 |

#### 3. 处理

```cpp
// ModelArgsManager::ParseModelTaskDef
for (size_t i = 0UL; i < static_cast<size_t>(ArgsPlacement::kEnd); ++i) {
  reserved_segments_[i].total_size = 0UL;
  reserved_segments_[i].start_offset = 0UL;
  reserved_segments_[i].current_offset = 0UL;
}

has_custom_op_ = false;
for (size_t i = 0UL; i < task_size; ++i) {
  domi::TaskDef *task_def = model_task_def.mutable_task(static_cast<int32_t>(i));
  auto &task_info = task_list_ptr_->at(i);
  task_info = TaskInfoFactory::Instance().Create(static_cast<ModelTaskType>(task_def->type()));
  
  // 解析 task_run_param，获取 args_descs
  task_info->ParseTaskRunParam(*task_def, davinci_model_, task_indexes_to_run_param[i]);
  
  const auto op_index = task_info->ParseOpIndex(*task_def);
  const OpDescPtr op_desc = davinci_model_->GetOpByIndex(static_cast<uint32_t>(op_index));
  
  if (op_desc != nullptr) {
    if (static_cast<ModelTaskType>(task_def->type()) == ModelTaskType::MODEL_TASK_CUSTOM_KERNEL) {
      has_custom_op_ = true;
      const size_t input_count = op_desc->GetInputsSize();
      const size_t output_count = op_desc->GetOutputsSize();
      const size_t args_size = (input_count + output_count + 16UL) * 8UL;
      
      // 使用 args_descs 获取真实 placement（而非从 OpDesc 推断）
      const auto &args_descs = task_indexes_to_run_param[i].args_descs;
      for (const auto &args_desc : args_descs) {
        reserved_segments_[static_cast<size_t>(args_desc.placement)].total_size += args_size;
      }
    }
  }
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| reserved_segments_[placement].total_size | ModelArgsManager | 每个 placement 的预留总大小（统计累计） |
| has_custom_op_ | ModelArgsManager | 是否有自定义算子标志 |

### 功能需求2：AllocModelArgs 一次性分配预留内存

#### 1. 介绍

AllocModelArgs 时，如果 has_custom_op_，在分配 model_args 时一次性计算 total_len = built_in_len + reserved_len，避免后续扩展。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| layout | ModelArgsLayoutPlanner | 布局规划结果（含 built_in_len） |
| reserved_segments_ | ModelArgsManager | 预留段信息数组 |

#### 3. 处理

```cpp
// ModelArgsManager::AllocModelArgs
Status AllocModelArgs(const ModelArgsLayoutPlannedResult &layout,
                      std::vector<ModelArgs> &model_args, 
                      std::vector<uint64_t> &model_args_len,
                      ArgsPlacement &pls) {
  
  for (placement in ArgsPlacement::kArgsPlacementHbm, kArgsPlacementTs, ...) {
    // 从 layout 获取内置算子 args 长度
    size_t built_in_len = layout.GetBuiltInArgsLen(placement);
    
    // 新增：一次性计算 total_len
    size_t reserved_len = has_custom_op_ ? reserved_segments_[placement].total_size : 0;
    size_t total_len = built_in_len + reserved_len;
    
    if (total_len > 0) {
      ModelArgs placed_model_args;
      placed_model_args.placement = placement;
      
      // 分配 host + device 内存（一次性）
      placed_model_args.model_args_host_addr = ge::MakeUnique<uint8_t[]>(total_len);
      placed_model_args.model_args_device_addr = MallocDeviceMemory(total_len, placement);
      
      // 记录预留段信息
      if (reserved_len > 0) {
        reserved_segments_[placement].start_offset = built_in_len;
        reserved_segments_[placement].current_offset = built_in_len;
        // total_size 在 ParseModelTaskDef 已统计完成
      }
      
      model_args.emplace_back(std::move(placed_model_args));
      model_args_len.emplace_back(total_len);
    }
  }
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| model_args_ | ModelArgsManager | 追加预留内存后的 model_args |
| reserved_segments_ | ModelArgsManager | 预留段信息（按 placement） |

#### 5. ReservedSegmentInfo 结构体定义

将预留段的三个信息封装为一个结构体，提高代码可读性：

```cpp
struct ReservedSegmentInfo {
  size_t start_offset;      // 预留段起始偏移（相对于 model_args 基地址）
  size_t total_size;        // 预留段总大小（容量）
  size_t current_offset;    // 预留段当前分配偏移（下次分配的起始位置）
};

// ModelArgsManager 成员
std::array<ReservedSegmentInfo, static_cast<size_t>(ArgsPlacement::kEnd)> reserved_segments_;
```

#### 6. 预留段成员变量含义

| 成员名 | 含义 | 初始值 | 变化规则 | 用途 |
|--------|------|--------|----------|------|
| start_offset | 预留段起始偏移（相对于 model_args 基地址） | built_in_len | 固定不变 | 标识预留段的边界，预留段从这里开始 |
| total_size | 预留段总大小（预留段容量） | reserved_len（统计值） | 固定不变 | 预留段的总容量，用于判断是否在预留范围内 |
| current_offset | 预留段当前分配偏移（下次分配的起始位置） | built_in_len（与 start_offset 相同） | 每次分配后 current_offset += args_size | 记录已分配到哪个位置，用于下次分配 |

**示例说明**：

假设 HBM placement：
- built_in_len = 1000（内置算子 args 总长度）
- reserved_len = 500（预留总大小，统计计算）

初始化后：
```
model_args_[HBM]:  [0 ... 999][1000 ... 1499]
                    内置算子      预留段

reserved_segments_[HBM]:
  start_offset = 1000     // 预留段起始
  total_size = 500        // 预留段总大小
  current_offset = 1000   // 下次分配从 1000 开始
```

分配 200 字节后：
```
model_args_[HBM]:  [0 ... 999][1000 ... 1199][1200 ... 1499]
                    内置算子      已分配        未分配

reserved_segments_[HBM]:
  start_offset = 1000     // 固定不变
  total_size = 500        // 固定不变
  current_offset = 1200   // 下次分配从 1200 开始
```

**判断预留段是否有空间**：
```cpp
ReservedSegmentInfo& info = reserved_segments_[placement];
if (info.current_offset + args_size <= info.start_offset + info.total_size) {
  // 可以在预留段分配
}
```

**已分配长度计算**：
```cpp
ReservedSegmentInfo& info = reserved_segments_[placement];
size_t allocated_len = info.current_offset - info.start_offset;
```

## 非功能需求

### 可维护性

预留统计与追加分离到不同阶段，职责清晰。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 预留在加载阶段完成 |
| 离线场景 | 适用 | 预留大小可序列化到 OM |
| 在线场景 | 适用 | AllocModelArgs 流程一致 |

---

# 特性3：AllocateArgsTable 接口

## 整体介绍

ModelArgsManager 新增 AllocateArgsTable 接口，CustomTaskInfo::MallocAndSetDevArgsImpl 时调用（替换 VaPoolManager::Allocate）。预留优先分配，不足时申请额外内存。

## 功能需求

### 功能需求1：ArgsAllocationResult 结构

#### 1. 介绍

定义 ArgsAllocationResult 结构，返回分配结果。

#### 2. 处理

```cpp
struct ArgsAllocationResult {
  void *host_addr;           // host args 地址
  uint64_t device_addr;      // device args 地址
  size_t size;               // args 大小
  ArgsPlacement placement;   // args placement
  bool is_from_reserved;     // 是否从预留段分配
  uint32_t extra_pool_index; // 额外内存池索引（is_from_reserved=false 时有效）
};
```

#### 3. 输出

ArgsAllocationResult 结构定义。

### 功能需求2：AllocateArgsTable 接口实现

#### 1. 介绍

AllocateArgsTable 接口：预留优先，不足时申请额外内存。额外内存大小 = 预留段总大小 / 2。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| size | CustomTaskInfo::MallocAndSetDevArgsImpl | 算子传递的实际 args 大小 |
| placement | CustomTaskInfo::MallocAndSetDevArgsImpl | args placement（从 op_desc 获取） |

#### 3. 处理

```cpp
// ModelArgsManager::AllocateArgsTable - 主入口，拆分为 3 个 helper 函数
Status ModelArgsManager::AllocateArgsTable(size_t size, ArgsPlacement placement, ArgsAllocationResult &result) {
  GE_ASSERT_TRUE(size > 0UL, "AllocateArgsTable size must be positive");
  GE_ASSERT_TRUE(placement < ArgsPlacement::kEnd, "Invalid placement");

  // 1. 预留段有空间 → 从预留段分配
  if (AllocateFromReservedSegment(size, placement, result) == SUCCESS) {
    return SUCCESS;
  }
  // 2. 现有 extra_args_pools_ 有空间 → 从现有 pool 分配
  if (AllocateFromExistingPool(size, placement, result) == SUCCESS) {
    return SUCCESS;
  }
  // 3. 创建新 pool
  return AllocateFromNewPool(size, placement, result);
}

// Helper 1: 从预留段分配
Status ModelArgsManager::AllocateFromReservedSegment(size_t size, ArgsPlacement placement,
                                                      ArgsAllocationResult &result) {
  const size_t placement_idx = static_cast<size_t>(placement);
  ReservedSegmentInfo &info = reserved_segments_[placement_idx];
  if (info.current_offset + size > info.start_offset + info.total_size) {
    return FAILED;  // 预留段不足
  }

  ModelArgs *args = nullptr;
  for (auto &model_arg : model_args_) {
    if (model_arg.placement == placement) {
      args = &model_arg;
      break;
    }
  }
  if (args == nullptr) {
    return FAILED;
  }

  result.host_addr = args->model_args_host_addr.get() + info.current_offset;
  result.device_addr = args->model_args_device_addr + info.current_offset;
  info.current_offset += size;
  result.size = size;
  result.placement = placement;
  result.is_from_reserved = true;
  result.extra_pool_index = std::numeric_limits<uint32_t>::max();  // 无效值标识预留段

  return SUCCESS;
}

// Helper 2: 从现有额外 pool 分配
Status ModelArgsManager::AllocateFromExistingPool(size_t size, ArgsPlacement placement,
                                                   ArgsAllocationResult &result) {
  for (size_t pool_idx = 0UL; pool_idx < extra_args_pools_.size(); ++pool_idx) {
    ExtraArgsPool &pool = extra_args_pools_[pool_idx];
    if (pool.placement != placement) {
      continue;
    }
    if (pool.allocated_offset + size > pool.total_size) {
      continue;
    }

    result.host_addr = pool.host_addr.get() + pool.allocated_offset;
    result.device_addr = pool.device_addr + pool.allocated_offset;
    pool.allocated_offset += size;
    result.size = size;
    result.placement = placement;
    result.is_from_reserved = false;
    result.extra_pool_index = static_cast<uint32_t>(pool_idx);

    return SUCCESS;
  }
  return FAILED;
}

// Helper 3: 创建新 pool 并分配
Status ModelArgsManager::AllocateFromNewPool(size_t size, ArgsPlacement placement,
                                              ArgsAllocationResult &result) {
  constexpr size_t kMinExtraPoolSize = 4096UL;  // 4KB 最小值
  const size_t pool_size = std::max(size, kMinExtraPoolSize);

  ExtraArgsPool new_pool;
  new_pool.host_addr = ge::MakeUnique<uint8_t[]>(pool_size);
  new_pool.device_addr = MallocDeviceMemory(pool_size, placement);
  new_pool.total_size = pool_size;
  new_pool.allocated_offset = 0UL;
  new_pool.placement = placement;

  extra_args_pools_.emplace_back(std::move(new_pool));
  const uint32_t new_pool_idx = static_cast<uint32_t>(extra_args_pools_.size() - 1UL);

  ExtraArgsPool &pool = extra_args_pools_[new_pool_idx];
  result.host_addr = pool.host_addr.get() + pool.allocated_offset;
  result.device_addr = pool.device_addr + pool.allocated_offset;
  pool.allocated_offset += size;
  result.size = size;
  result.placement = placement;
  result.is_from_reserved = false;
  result.extra_pool_index = new_pool_idx;

  return SUCCESS;
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| result | CustomTaskInfo | 分配结果 |
| reserved_args_offsets_ | ModelArgsManager | 更新后的预留偏移 |
| extra_args_pools_ | ModelArgsManager | 新增的额外内存池 |

### 功能需求3：ExtraArgsPool 结构

#### 1. 介绍

定义 ExtraArgsPool 结构，管理额外申请的内存池。

#### 2. 处理

```cpp
struct ExtraArgsPool {
  std::unique_ptr<uint8_t[]> host_addr;  // host 内存
  uint64_t device_addr;                   // device 内存地址
  size_t total_size;                      // 总大小
  size_t allocated_offset;                // 已分配偏移
  ArgsPlacement placement;                // 内存 placement
};
```

#### 4. 输出

ExtraArgsPool 结构定义。

### 功能需求4：CustomTaskInfo::MallocAndSetDevArgsImpl 调用 AllocateArgsTable

#### 1. 介绍

CustomTaskInfo::MallocAndSetDevArgsImpl 时调用 AllocateArgsTable，替换 VaPoolManager::Allocate。支持多次 malloc（如 HCCL 算子）。

#### 2. 处理

```cpp
// Mode A 重载
KernelArgs& CustomTaskInfo::MallocAndSetDevArgsImpl(AnnotatedKernelArgs &args) {
  ArgsAllocationResult result;
  // 使用 DavinciModel 封装接口（而非 GetModelArgsManager）
  GE_ASSERT_SUCCESS(davinci_model_->AllocateArgsTable(
      args.GetSize(), args_placement_, result));
  
  std::memcpy(result.host_addr, args.GetData(), args.GetSize());
  
  kernel_args_host_vec_.push_back({result.host_addr, args.GetSize(), kPlacementHost});
  kernel_args_device_vec_.push_back({result.device_addr, args.GetSize(), kPlacementDevice});
  
  args_allocation_results_.push_back(result);
  
  return kernel_args_device_vec_.back();
}

// Mode B 重载
KernelArgs& CustomTaskInfo::MallocAndSetDevArgsImpl(void *host_args, size_t args_size) {
  ArgsAllocationResult result;
  // 使用 DavinciModel 封装接口（而非 GetModelArgsManager）
  GE_ASSERT_SUCCESS(davinci_model_->AllocateArgsTable(
      args_size, args_placement_, result));
  
  std::memcpy(result.host_addr, host_args, args_size);
  
  kernel_args_host_vec_.push_back({result.host_addr, args_size, kPlacementHost});
  kernel_args_device_vec_.push_back({result.device_addr, args_size, kPlacementDevice});
  
  args_allocation_results_.push_back(result);
  
  return kernel_args_device_vec_.back();
}
```

#### 4. 输出

args_allocation_results_ 成员新增到 CustomTaskInfo（支持多次 malloc）。

#### 5. 关键设计点

- **替换 VaPoolManager::Allocate**：MallocAndSetDevArgsImpl 调用 AllocateArgsTable
- **支持多次 malloc**：算子可多次调用 MallocAndSetDevArgs，每次返回新的 KernelArgs
- **segment_id 删除**：不再需要 segment_id（无 VaPoolManager 概念）
- **ArgsAllocationResult 存储用途**：用于后续 H2D 合并判断（is_from_reserved）
- **args_placement_ 从 op_desc 获取**：MallocAndSetDevArgsImpl 传入 placement 参数
- **DavinciModel 封装接口**：CustomTaskInfo 调用 `davinci_model_->AllocateArgsTable()` 而非 GetModelArgsManager
- **函数拆分**：AllocateArgsTable 拆分为 3 个 helper 函数，顺序尝试：预留段 → 现有 pool → 新建 pool
- **extra_pool_index 默认值**：预留段分配时设置为 `std::numeric_limits<uint32_t>::max()`（无效值标识）

## 非功能需求

### 可维护性

预留/额外分配逻辑集中到 AllocateArgsTable，接口清晰。

### 性能

### 模型编译时长

AllocateArgsTable 调用开销 ~μs 级，对加载时长影响 < 1ms

### 执行性能

预留段分配的 args 在 UpdateForExecute 中合并刷新，无额外开销。额外段分配的 args 需独立 H2D 拷贝。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | MallocAndSetDevArgsImpl 在 Distribute 内的 Execute 中调用（加载阶段） |
| 动态 Shape 静态子图 | 适用 | 静态子图中正常工作 |
| 离线场景 | 适用 | args_allocation_results 不序列化（加载时重新分配） |
| 在线场景 | 适用 | MallocAndSetDevArgsImpl 流程一致 |

---

# 特性4：OnTaskDistributed 与 IntegrateCustomOpArgs 批量处理

## 整体介绍

所有 custom op Distribute 完成后，DavinciModel 调用 OnTaskDistributed（每个 task 完成后调用一次），删除 VaPoolArgsInfo 收集，保留 Mode B 算子收集。所有 task Distribute 完成后，调用 IntegrateCustomOpArgs，批量更新 H2D 拷贝参数和刷新信息。

## 功能需求

### 功能需求1：OnTaskDistributed 删除 VaPoolArgsInfo 收集

#### 1. 介绍

ModelArgsManager::OnTaskDistributed 在每个 task Distribute 完成后调用，删除 VaPoolArgsInfo 收集逻辑（不再需要 segment_to_args_），保留 Mode B 算子收集。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| task_index | DavinciModel | task 索引 |
| task_info | DavinciModel | TaskInfo 指针 |

#### 3. 处理

```cpp
Status ModelArgsManager::OnTaskDistributed(const size_t task_index, const TaskInfo *task_info) {
  // 1. 执行注册的回调函数（现有逻辑）
  const auto iter = task_indexes_to_update_data_appenders_on_distributed_.find(task_index);
  if (iter != task_indexes_to_update_data_appenders_on_distributed_.end()) {
    for (const auto &func : iter->second) {
      func(task_info);
    }
  }

  // 2. 删除 VaPoolArgsInfo 收集逻辑（不再需要 segment_to_args_）

  // 3. Mode B: 需要单独刷新回调（现有逻辑）
  if (task_info->NeedArgsRefresh()) {
    UpdatePolicy policy = kUpdateModelIo;
    custom_op_policies_to_task_infos_[policy].push_back(const_cast<TaskInfo*>(task_info));
  }

  return SUCCESS;
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| custom_op_policies_to_task_infos_ | ModelArgsManager | Mode B 算子列表 |

#### 5. 关键设计点

- **删除 VaPoolArgsInfo 收集**：不再收集 segment_to_args_，args_allocation_results_ 由 CustomTaskInfo 自己保存
- **IntegrateCustomOpArgs 直接获取**：预留段通过 reserved_segments_[placement].current_offset 判断，额外段通过遍历 extra_args_pools_ 获取
- **Mode B 算子收集保留**：NeedArgsRefresh() 判断逻辑不变
- **每个 task 完成后调用一次**：DavinciModel 遍历所有 task，每个完成后调用 OnTaskDistributed

### 功能需求2：IntegrateCustomOpArgs 使用预留/额外内存信息

#### 1. 介绍

IntegrateCustomOpArgs 直接使用 reserved_segments_ 和 extra_args_pools_ 判断预留/额外内存使用情况，批量更新 H2D 拷贝参数。不需要预先收集 args_allocation_results_。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| reserved_segments_[placement].current_offset | ModelArgsManager | 预留段当前分配偏移 |
| reserved_segments_[placement].start_offset | ModelArgsManager | 预留段起始偏移 |
| extra_args_pools_ | ModelArgsManager | 额外内存池列表 |
| update_policies_to_model_data_ | ModelArgsManager | 现有刷新数据（内置算子） |

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| reserved_segments_[placement].current_offset | ModelArgsManager | 预留段当前分配偏移 |
| reserved_segments_[placement].start_offset | ModelArgsManager | 预留段起始偏移 |
| extra_args_pools_ | ModelArgsManager | 额外内存池列表 |
| update_policies_to_model_data_ | ModelArgsManager | 现有刷新数据（内置算子） |

#### 3. 处理

```cpp
// ModelArgsManager::IntegrateCustomOpArgs - 主入口，拆分为 5 个 helper 函数
Status ModelArgsManager::IntegrateCustomOpArgs() {
  std::unordered_map<size_t, std::vector<ArgsAllocationResult>> task_reserved_results;
  std::unordered_map<size_t, std::vector<ArgsAllocationResult>> task_extra_results;

  // 1. 收集所有 TaskInfo 的 args_allocation_results_
  GE_ASSERT_SUCCESS(CollectTaskAllocationResults(task_reserved_results, task_extra_results));
  
  // 2. 预留内存 H2D 拷贝参数集成
  GE_ASSERT_SUCCESS(IntegrateReservedH2DCopyDatas());
  
  // 3. 额外内存 H2D 拷贝参数集成
  GE_ASSERT_SUCCESS(IntegrateExtraH2DCopyDatas());
  
  // 4. 预留内存 update_datas 集成
  GE_ASSERT_SUCCESS(IntegrateReservedUpdateDatas(task_reserved_results));
  
  // 5. 额外内存 update_datas 集成
  GE_ASSERT_SUCCESS(IntegrateExtraUpdateDatas(task_extra_results));

  GELOGI("[IntegrateCustomArgs] Done, reserved_placements=%zu, extra_pools=%zu",
         reserved_segments_.size(), extra_args_pools_.size());

  return SUCCESS;
}

// Helper 1: 收集所有 TaskInfo 的分配结果
Status ModelArgsManager::CollectTaskAllocationResults(
    std::unordered_map<size_t, std::vector<ArgsAllocationResult>> &task_reserved_results,
    std::unordered_map<size_t, std::vector<ArgsAllocationResult>> &task_extra_results) {
  for (size_t i = 0UL; i < task_list_ptr_->size(); ++i) {
    const auto& results = task_list_ptr_->at(i)->GetArgsAllocationResults();
    if (results.empty()) {
      continue;  // 非 custom op 返回空
    }
    
    for (const auto& result : results) {
      if (result.is_from_reserved) {
        task_reserved_results[i].push_back(result);
      } else {
        task_extra_results[i].push_back(result);
      }
    }
  }
  return SUCCESS;
}

// Helper 2: 预留内存 H2D 拷贝参数集成
Status ModelArgsManager::IntegrateReservedH2DCopyDatas() {
  // 遍历所有 placement，扩大现有 policy 的 h2d_copy_data.len
  // 使用 GenerateTriggerTypesToCorrespondingUpdatePolicies() 获取包含关系
  // reserved args 添加到所有 >= kUpdateModelIo 的 policy
  // 具体实现略（见 model_args_manager.cc）
  return SUCCESS;
}

// Helper 3: 额外内存 H2D 拷贝参数集成
Status ModelArgsManager::IntegrateExtraH2DCopyDatas() {
  // 遍历 extra_args_pools_，按 pool 创建 ArgsUpdateData
  // 每个 pool 对应一个 h2d_copy_data，统一存入 extra_policy_to_update_datas_[kUpdateModelIo]
  // 具体实现略（见 model_args_manager.cc）
  return SUCCESS;
}

// Helper 4: 预留内存 update_datas 集成
Status ModelArgsManager::IntegrateReservedUpdateDatas(
    const std::unordered_map<size_t, std::vector<ArgsAllocationResult>> &task_reserved_results) {
  // 遍历 task_reserved_results，按 placement 构造 UpdateHostArgsArg
  // 添加到所有 >= kUpdateModelIo 的 policy
  // 具体实现略（见 model_args_manager.cc）
  return SUCCESS;
}

// Helper 5: 额外内存 update_datas 集成
Status ModelArgsManager::IntegrateExtraUpdateDatas(
    const std::unordered_map<size_t, std::vector<ArgsAllocationResult>> &task_extra_results) {
  // 遍历 task_extra_results，按 pool_index 构造 UpdateHostArgsArg
  // 添加到 extra_policy_to_update_datas_[kUpdateModelIo]
  // 具体实现略（见 model_args_manager.cc）
  return SUCCESS;
}
```

#### 4. 合并流程说明

**第一步：按 is_from_reserved 区分预留和额外**

```cpp
// 遍历所有 TaskInfo，按 is_from_reserved 分类
for (size_t i = 0; i < task_list_ptr_->size(); ++i) {
  const auto& results = task_list_ptr_->at(i)->GetArgsAllocationResults();
  for (const auto& result : results) {
    if (result.is_from_reserved) {
      task_reserved_results[i].push_back(result);  // 预留内存
    } else {
      task_extra_results[i].push_back(result);      // 额外内存
    }
  }
}
```

**第二步：预留内存按 placement 分组填充**

| 内存类型 | 合并方式 | 说明 |
|----------|----------|------|
| 预留内存 H2D | 遍历所有 policy，找到对应 placement 的 h2d_copy_data 扩大 len | 预留内存追加到现有 model_args_，需在每个有该 placement 的 policy 下扩大 H2D 范围 |
| 预留内存 update_datas | 遍历 task_reserved_results，按 placement 筛选，构造只包含该 placement HostArg 的 UpdateHostArgsArg | 每个 placement 对应一个 policy，每个 task 只添加一次 |

**第三步：额外内存按 pool_index 分组填充**

| 内存类型 | 合并方式 | 说明 |
|----------|----------|------|
| 额外内存 H2D | 直接遍历 extra_args_pools_，每个 pool 一个 h2d_copy_data | 同一个 ExtraArgsPool 中的多个 args 合并成一个大的 H2D 拷贝 |
| 额外内存 update_datas | 遍历 task_extra_results，按 pool_index 筛选，构造只包含该 pool HostArg 的 UpdateHostArgsArg | 每个 pool 对应一个 ArgsUpdateData，每个 task 只添加一次 |

**关键设计点**：
- **先区分预留和额外**：通过 is_from_reserved 分成两组
- **预留按 placement 分组**：不同 placement 的 HostArg 分别构造 UpdateHostArgsArg
- **额外按 pool_index 分组**：不同 pool 的 HostArg 分别构造 UpdateHostArgsArg
- **每个 task 可多次出现**：同一个 task 在不同 placement 或不同 pool 下会有多个 UpdateHostArgsArg（但 host_args 只包含对应的 HostArg）
- **update_datas 用于 dump info 分支**：H2D 分支使用 custom_op_policies_to_task_infos_ 触发 UpdateHostArgs
- **RegisterCustomOpRefreshInfos 与 update_datas 无关**：它只通过 GetTaskArgsRefreshInfos 更新 allocation_ids_to_model_args_refresh_infos_addr_all
- **Policy 包含关系**：GenerateTriggerTypesToCorrespondingUpdatePolicies() 返回包含关系数组
  ```cpp
  // kTriggerByFmAndIo 对应 {kUpdateModelIo, kUpdateFmAndModelIo, kInitOneTime}
  // reserved args 添加到所有 >= kUpdateModelIo 的 policy
  ```
- **函数拆分**：IntegrateCustomOpArgs 拆分为 5 个 helper 函数，每个职责单一

**额外内存合并优势**：
- 同一个 pool 中可能有多个 custom op 的 args（按顺序分配）
- 合并成一个大的 H2D 拷贝，减少拷贝次数
- UpdateForExecute 时一次 H2D 整个 pool，效率更高

#### 5. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| update_policies_to_model_data_[policy]->h2d_copy_datas | ModelArgsManager | 预留段 H2D 范围扩大 |
| extra_policy_to_update_datas_[kUpdateModelIo] | ModelArgsManager | 额外段刷新数据（统一存储） |

### 功能需求3：ArgsUpdateData 结构详解

#### 1. 介绍

ArgsUpdateData 是刷新数据的核心结构，包含 H2D 拷贝参数、UpdateHostArgsArg 回调参数和 SQE 后处理参数。预留内存和额外内存都需要填充 update_datas 字段。

#### 2. 结构定义

```cpp
// ArgsUpdateData - 刷新数据结构（已有定义，无需修改）
struct ArgsUpdateData {
  std::vector<UpdateHostArgsArg> update_datas;      // Mode B UpdateHostArgs 回调参数
  SmallVector<H2DCopyArg, kArgsPlacementEnd> h2d_copy_datas;  // H2D 拷贝参数
  std::vector<SqeUpdateArg> seq_update_datas;       // SQE 后处理参数
};

// UpdateHostArgsArg - Mode B UpdateHostArgs 回调参数
struct UpdateHostArgsArg {
  size_t task_index;                // task 索引
  TaskInfo *task_info;              // TaskInfo 指针
  std::vector<HostArg> host_args;   // host args 参数列表
};

// HostArg - 单个 host args 参数
struct HostArg {
  void *addr;                       // host args 地址
  int64_t len;                      // args 大小
  ArgsPlacement placement;          // args placement
};

// H2DCopyArg - H2D 拷贝参数（需新增 placement 字段）
struct H2DCopyArg {
  uint64_t len;
  uint64_t device_addr;
  void *host_addr;
  ArgsPlacement placement;          // 新增：标识该 h2d_copy_arg 对应的 placement
};

// 额外内存统一用 kUpdateModelIo，不按 policy 分类
std::unordered_map<UpdatePolicy, std::vector<ArgsUpdateData>> extra_policy_to_update_datas_;
```

#### 3. update_datas 填充流程

**整体流程**：
1. 先通过 GetArgsAllocationResults() 获取所有 args_allocation_results_
2. 按 is_from_reserved 区分：预留（task_reserved_results）和额外（task_extra_results）
3. 预留内存：按 placement 分组，构造只包含该 placement HostArg 的 UpdateHostArgsArg
4. 额外内存：按 pool_index 分组，构造只包含该 pool HostArg 的 UpdateHostArgsArg

**预留内存 update_datas 填充**：
```cpp
// 遍历 task_reserved_results，按 placement 筛选
for (const auto& [task_index, reserved_results] : task_reserved_results) {
  bool has_placement = false;
  for (const auto& result : reserved_results) {
    if (result.placement == placement) {
      has_placement = true;
      break;
    }
  }
  if (has_placement) {
    // 构造 UpdateHostArgsArg（只包含该 placement 的预留 HostArg）
    UpdateHostArgsArg update_arg;
    update_arg.task_index = task_index;
    update_arg.task_info = task_list_ptr_->at(task_index).get();
    for (const auto& result : reserved_results) {
      if (result.placement == placement) {
        HostArg host_arg;
        host_arg.addr = result.host_addr;
        host_arg.len = static_cast<int64_t>(result.size);
        host_arg.placement = result.placement;
        update_arg.host_args.push_back(host_arg);
      }
    }
    model_data->update_datas.push_back(update_arg);
  }
}
```

**额外内存 update_datas 填充**：
```cpp
// 遍历 task_extra_results，按 pool_index 筛选
for (const auto& [task_index, extra_results] : task_extra_results) {
  bool has_pool = false;
  for (const auto& result : extra_results) {
    if (result.extra_pool_index == pool_index) {
      has_pool = true;
      break;
    }
  }
  if (has_pool) {
    // 构造 UpdateHostArgsArg（只包含该 pool 的额外 HostArg）
    UpdateHostArgsArg update_arg;
    update_arg.task_index = task_index;
    update_arg.task_info = task_list_ptr_->at(task_index).get();
    for (const auto& result : extra_results) {
      if (result.extra_pool_index == pool_index) {
        HostArg host_arg;
        host_arg.addr = result.host_addr;
        host_arg.len = static_cast<int64_t>(result.size);
        host_arg.placement = result.placement;
        update_arg.host_args.push_back(host_arg);
      }
    }
    update_data.update_datas.push_back(update_arg);
  }
}
```

#### 4. 设计说明

- **预留和额外内存都需要填充 update_datas**：用于 dump info 分支
- **Mode B UpdateHostArgs 触发方式**：H2D 分支使用 custom_op_policies_to_task_infos_，dump info 分支使用 update_datas
- **UpdateHostArgsArg 按 task 索引分组**：一个 task 可能有多次 malloc，所有 HostArg 合并到一个 UpdateHostArgsArg
- **每个 task 只添加一次**：即使有多个 HostArg，整个 UpdateHostArgsArg 只添加一次到 update_datas
- **额外内存按 pool 分组**：每个 pool 对应一个 ArgsUpdateData，update_datas 包含使用该 pool 的所有 task

#### 5. 输出

ArgsUpdateData 结构详解，预留和额外内存的 update_datas 填充流程。

## 非功能需求

### 可维护性

IntegrateCustomOpArgs 封装所有后处理逻辑，DavinciModel 从多行代码简化为 1 行调用。

---

# 特性5：UpdateForExecute 刷新流程

## 整体介绍

UpdateForExecute 中，预留段走原有刷新流程，额外段独立 H2D 拷贝刷新。

## 功能需求

### 功能需求1：UpdateForExecute 刷新逻辑

#### 1. 介绍

UpdateForExecute 中，预留段走原有 H2D 流程（已合并到 model_args），额外段从 extra_policy_to_update_datas_[kUpdateModelIo] 取出统一 H2D 拷贝。

#### 2. 处理

```cpp
Status ModelArgsManager::UpdateForExecute(uint32_t &up, aclrtStream stm, uint32_t model_execute_stage) {
  // 1. 预留段刷新（原有逻辑）
  // 预留段 args 已合并到 model_args_，H2D 范围已扩大
  // 调用原有 H2D 拷贝逻辑（遍历 update_policies_to_model_data_[policy]->h2d_copy_datas）
  
  // 2. 额外段刷新：policy >= kUpdateModelIo 时，额外内存统一 H2D
  if (up >= kUpdateModelIo) {
    auto &extra_datas = extra_policy_to_update_datas_[kUpdateModelIo];
    for (auto &update_data : extra_datas) {
      // 遍历 h2d_copy_datas 执行 H2D 拷贝
      for (auto &h2d_arg : update_data.h2d_copy_datas) {
        ret = aclrtMemcpyAsync(h2d_arg.device_addr, h2d_arg.len,
                               h2d_arg.host_addr, h2d_arg.len,
                               ACL_MEMCPY_HOST_TO_DEVICE, stm);
        if (ret != ACL_SUCCESS) {
          return ret;
        }
      }
    }
  }
  
  // 3. Mode B: 触发 UpdateHostArgs（通过 custom_op_policies_to_task_infos_）
  //    注意：update_datas 只在 dump info 分支使用，H2D 分支使用 custom_op_policies_to_task_infos_
  for (auto &entry : custom_op_policies_to_task_infos_) {
    for (auto task_info : entry.second) {
      task_info->UpdateHostArgs(active_mem_base_addr, active_mem_size);
    }
  }
  
  return SUCCESS;
}
```

#### 3. 设计说明

- **预留段**：已合并到 model_args_，H2D 范围通过 h2d_copy_datas.len 扩大，走原有刷新流程
- **额外段**：统一存入 extra_policy_to_update_datas_[kUpdateModelIo]，I/O 变化时全部 H2D
- **刷新策略简单**：额外内存不按 policy 分级，统一在 I/O 变化时刷新
- **Mode B UpdateHostArgs**：通过 custom_op_policies_to_task_infos_ 触发，update_datas 只在 dump info 分支使用
- **两个分支**：
  - H2D 分支（我们走这个）：使用 custom_op_policies_to_task_infos_ 触发 UpdateHostArgs
  - dump info 分支：使用 update_datas

#### 4. 输出

预留段和额外段 args 完成 H2D 拷贝刷新，Mode B task 完成 UpdateHostArgs 回调。

## 非功能需求

### 性能

### 执行性能

额外段 H2D 拷贝开销 ~μs 级，与预留段刷新并行执行（同 stream）。

---

# 软件设计

## 关键数据结构

```cpp
// ArgsAllocationResult - 分配结果
struct ArgsAllocationResult {
  void *host_addr;
  uint64_t device_addr;
  size_t size;
  ArgsPlacement placement;   // args placement
  bool is_from_reserved;
  uint32_t extra_pool_index; // 预留段分配时为 std::numeric_limits<uint32_t>::max()（无效值标识）
};

// ExtraArgsPool - 额外内存池
struct ExtraArgsPool {
  std::unique_ptr<uint8_t[]> host_addr;
  uint64_t device_addr;
  size_t total_size;
  size_t allocated_offset;
  ArgsPlacement placement;
};

// ArgsUpdateData - 刷新数据结构（已有定义，无需修改）
struct ArgsUpdateData {
  std::vector<UpdateHostArgsArg> update_datas;      // Mode B UpdateHostArgs 回调参数
  SmallVector<H2DCopyArg, kArgsPlacementEnd> h2d_copy_datas;  // H2D 拷贝参数
  std::vector<SqeUpdateArg> seq_update_datas;       // SQE 后处理参数
};

// UpdateHostArgsArg - Mode B UpdateHostArgs 回调参数
struct UpdateHostArgsArg {
  size_t task_index;
  TaskInfo *task_info;
  std::vector<HostArg> host_args;
};

// HostArg - 单个 host args 参数
struct HostArg {
  void *addr;
  int64_t len;
  ArgsPlacement placement;
};

// H2DCopyArg - 新增 placement 字段（方案1）
struct H2DCopyArg {
  uint64_t len;
  uint64_t device_addr;
  void *host_addr;
  ArgsPlacement placement;  // 新增：标识该 h2d_copy_arg 对应的 placement
};

// TaskInfo 基类新增虚函数（解耦 ModelArgsManager 和 CustomTaskInfo）
class TaskInfo {
 public:
  // 返回 args_allocation_results_，非 custom op 返回空 vector
  virtual const std::vector<ArgsAllocationResult>& GetArgsAllocationResults() const {
    return empty_results_;  // 默认返回空
  }
 private:
  static const std::vector<ArgsAllocationResult> empty_results_;
};

// ReservedSegmentInfo - 预留段信息
struct ReservedSegmentInfo {
  size_t start_offset;      // 预留段起始偏移（相对于 model_args 基地址）
  size_t total_size;        // 预留段总大小（容量）
  size_t current_offset;    // 预留段当前分配偏移（下次分配的起始位置）
};

// UpdateTriggerType enum（model_args_layout_planner.h）
enum class UpdateTriggerType : int32_t {
  kNoNeedUpdate,      // 不需要被刷新
  kTriggerByFm,       // fm地址变化时，需要被刷新
  kTriggerByFmAndIo,  // fm、输入输出变化时，需要被刷新
  KTriggerByHostInput, // 存在host输入随路拷贝时，需要被刷新
  kEnd
};
// 注意：已删除 kTriggerByCustomOp（无实际使用）

// GenerateTriggerTypesToCorrespondingUpdatePolicies 返回包含关系
// kTriggerByFmAndIo 对应 {kUpdateModelIo, kUpdateFmAndModelIo, kInitOneTime}
// reserved args 添加到所有 >= kUpdateModelIo 的 policy

// ModelArgsManager 新增成员
class ModelArgsManager {
 private:
  // 预留段信息（按 placement）
  std::array<ReservedSegmentInfo, static_cast<size_t>(ArgsPlacement::kEnd)> reserved_segments_;
  
  // 额外内存池
  std::vector<ExtraArgsPool> extra_args_pools_;
  
  // 额外段刷新数据（统一用 kUpdateModelIo，不按 policy 分类）
  std::unordered_map<UpdatePolicy, std::vector<ArgsUpdateData>> extra_policy_to_update_datas_;
  
  // Mode B task_info 映射
  std::unordered_map<UpdatePolicy, std::vector<TaskInfo*>> custom_op_policies_to_task_infos_;
};

// CustomTaskInfo 重写虚函数
class CustomTaskInfo : public TaskInfo {
 private:
  std::vector<ArgsAllocationResult> args_allocation_results_;
  
 public:
  const std::vector<ArgsAllocationResult>& GetArgsAllocationResults() const override {
    return args_allocation_results_;
  }
};
```

## 关键技术/算法

- **预留优先分配**：预留段分配优先，不足时 fallback 到额外申请
- **追加到现有 placement**：预留内存追加到现有 model_args，避免创建新 placement
- **批量集成**：IntegrateCustomOpArgs 统一处理，避免散落代码
- **预留段合并刷新**：使用 GenerateTriggerTypesToCorrespondingUpdatePolicies() 获取 policy 包含关系，reserved args 添加到所有 >= kUpdateModelIo 的 policy
- **额外段统一策略**：额外内存统一存入 extra_policy_to_update_datas_[kUpdateModelIo]，I/O 变化时全部 H2D
- **函数拆分**：AllocateArgsTable 拆分为 3 个 helper（AllocateFromReservedSegment/AllocateFromExistingPool/AllocateFromNewPool），IntegrateCustomOpArgs 拆分为 5 个 helper（CollectTaskAllocationResults/IntegrateReservedH2DCopyDatas/IntegrateExtraH2DCopyDatas/IntegrateReservedUpdateDatas/IntegrateExtraUpdateDatas）
- **DavinciModel 封装**：提供 AllocateArgsTable() 封装接口，降低 CustomTaskInfo 与 ModelArgsManager 耦合
- **args_descs 获取真实 placement**：ParseModelTaskDef 使用 args_descs 获取 placement，而非从 OpDesc 推断

## 流程设计

```
ParseModelTaskDef:
  统计预留大小 reserved_segments_[placement].total_size
  
AllocModelArgs:
  分配内置算子 args
  追加预留内存到 model_args
  记录 reserved_segments_[placement].start_offset 和 current_offset
  
CustomTaskInfo::Distribute:
  调用 AllocateArgsTable(size, placement)
  保存 args_allocation_results_（CustomTaskInfo 自己保存）
  
OnTaskDistributed (每个 task 完成后调用):
  ├─ 执行注册的回调函数（现有逻辑）
  └─ 收集 Mode B 算子到 custom_op_policies_to_task_infos_
  
IntegrateCustomOpArgs (所有 task 完成后调用):
  ├─ CollectTaskAllocationResults: 收集所有 TaskInfo 的 args_allocation_results_
  ├─ IntegrateReservedH2DCopyDatas: 预留内存 H2D 拷贝参数集成
  │   ├─ 使用 GenerateTriggerTypesToCorrespondingUpdatePolicies() 获取包含关系
  │   ├─ reserved args 添加到所有 >= kUpdateModelIo 的 policy
  │   └─ 扩大现有 h2d_copy_data.len 或新建 h2d_copy_data
  ├─ IntegrateExtraH2DCopyDatas: 额外内存 H2D 拷贝参数集成
  │   ├─ 遍历 extra_args_pools_
  │   ├─ 每个 pool 创建一个 ArgsUpdateData
  │   └─ 存入 extra_policy_to_update_datas_[kUpdateModelIo]
  ├─ IntegrateReservedUpdateDatas: 预留内存 update_datas 集成
  │   ├─ 遍历 task_reserved_results
  │   ├─ 按 placement 构造 UpdateHostArgsArg
  │   └─ 添加到所有 >= kUpdateModelIo 的 policy
  ├─ IntegrateExtraUpdateDatas: 额外内存 update_datas 集成
  │   ├─ 遍历 task_extra_results
  │   ├─ 按 pool_index 构造 UpdateHostArgsArg
  │   └─ 添加到 extra_policy_to_update_datas_[kUpdateModelIo]
  └─ 完成集成
  
UpdateForExecute:
  预留段刷新（原有流程，H2D 范围已扩大）
  额外段刷新（policy >= kUpdateModelIo 时，从 extra_policy_to_update_datas_[kUpdateModelIo] 取出统一 H2D）
  Mode B 触发 UpdateHostArgs：
    ├─ H2D 分支：通过 custom_op_policies_to_task_infos_ 触发
    └─ dump info 分支：通过 update_datas 触发
```

## 对子模块的修改

| 模块 | 文件 | 修改内容 |
|------|------|----------|
| ModelArgsManager | model_args_manager.h | 新增 ArgsAllocationResult、ExtraArgsPool、ReservedSegmentInfo 结构体；新增 AllocateArgsTable + 3 helper 函数；新增 IntegrateCustomOpArgs + 5 helper 函数；新增 reserved_segments_、extra_args_pools_、extra_policy_to_update_datas_ 成员 |
| ModelArgsManager | model_args_manager.cc | ParseModelTaskDef 使用 args_descs 获取真实 placement；AllocModelArgs 追加预留内存；AllocateArgsTable 拆分实现；IntegrateCustomOpArgs 拆分实现 |
| TaskInfo | task_info.h | 新增 GetArgsAllocationResults 虚函数（默认返回空） |
| CustomTaskInfo | custom_task_info.h/.cc | 新增 args_allocation_results_，重写 GetArgsAllocationResults；MallocAndSetDevArgsImpl 调用 davinci_model_->AllocateArgsTable() |
| DavinciModel | davinci_model.h/.cc | 新增 AllocateArgsTable() 封装接口；删除 VaPoolManager；调用 IntegrateCustomOpArgs |
| ModelArgsLayoutPlanner | model_args_layout_planner.h | UpdateTriggerType enum：删除 kTriggerByCustomOp（仅保留 kNoNeedUpdate, kTriggerByFm, kTriggerByFmAndIo, KTriggerByHostInput, kEnd） |

**已删除内容**：
- va_pool_manager.h/.cc（VaPoolManager 类）
- VaPoolArgsInfo 结构体及相关函数
- kTriggerByCustomOp enum 常量
- AppendCustomOpPartition 函数
- GetArgsPlacementFromOpDesc 函数（改用 args_descs）
- ReConstructH2DCopyParams 函数（无调用者）
- hbm_args_index_ 成员（仅 ReConstructH2DCopyParams 使用）
- kMaxArgsTableSize 常量
- custom_op_estimate_size_, args_table_segment_id_, hbm_h2d_indices_（无用成员）
- args_size_, annotated_args_vec_, GetArgsSize()（CustomTaskInfo 无用成员）

---

# 性能

## 模型编译时长

| 阶段 | 影响评估 |
|------|----------|
| ParseModelTaskDef | 预留统计开销 ~μs 级，新增遍历一次 task_list |
| AllocModelArgs | 预留追加开销 ~μs 级，扩展现有 model_args |
| Distribute | AllocateArgsTable 调用开销 ~μs 级 |
| IntegrateCustomOpArgs | 集成开销 ~μs 级，批量处理 |

**总影响**：< 2ms

## OM大小和加载占用内存

预留内存追加到 model_args，无额外内存增长。

## 执行性能

| 操作 | 开销 |
|------|------|
| 预留段刷新 | 与内置算子合并，零额外开销 |
| 额外段刷新 | H2D 拷贝 ~μs 级，同 stream 并行 |
| UpdateHostArgs | Mode B callback ~μs 级 |

---

# 接口设计

## 新增/修改接口描述

### DavinciModel 封装接口

```cpp
class DavinciModel {
 public:
  // 封装 ModelArgsManager::AllocateArgsTable，避免暴露 GetModelArgsManager()
  Status AllocateArgsTable(size_t size, ArgsPlacement placement, ArgsAllocationResult &result) {
    return args_manager_.AllocateArgsTable(size, placement, result);
  }
};
```

**设计说明**：
- DavinciModel 提供封装接口，CustomTaskInfo 无需直接访问 ModelArgsManager
- 降低 CustomTaskInfo 与 ModelArgsManager 的耦合度

### AllocateArgsTable 接口（ModelArgsManager）

```cpp
class ModelArgsManager {
 public:
  Status AllocateArgsTable(size_t size, ArgsPlacement placement, ArgsAllocationResult &result);
};
```

### GetArgsAllocationResults 接口（TaskInfo 基类）

```cpp
// TaskInfo 基类新增虚函数（解耦 ModelArgsManager 和 CustomTaskInfo）
class TaskInfo {
 public:
  // 返回 args_allocation_results_，非 custom op 返回空 vector
  virtual const std::vector<ArgsAllocationResult>& GetArgsAllocationResults() const {
    return empty_results_;  // 默认返回空
  }
 private:
  static const std::vector<ArgsAllocationResult> empty_results_;
};

// CustomTaskInfo 重写虚函数
class CustomTaskInfo : public TaskInfo {
 public:
  const std::vector<ArgsAllocationResult>& GetArgsAllocationResults() const override {
    return args_allocation_results_;
  }
};
```

**设计说明**：
- TaskInfo 基类提供虚函数，默认返回空 vector
- ModelArgsManager 通过 TaskInfo 基类接口获取数据，无需 dynamic_cast
- CustomTaskInfo 重写虚函数返回实际的 args_allocation_results_
- 实现 ModelArgsManager 与 CustomTaskInfo 解耦
- args_allocation_results_ 仅用于 IntegrateCustomOpArgs 集成流程，不用于 UpdateHostArgs（UpdateHostArgs 通过 custom_op_policies_to_task_infos_ 触发）

### IntegrateCustomOpArgs 接口

```cpp
class ModelArgsManager {
 public:
  Status IntegrateCustomOpArgs();
};
```

## 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，新增 AllocateArgsTable 接口 |
| 接口说明 | 是否需要补充资料说明 | 是，需说明预留/额外分配策略 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值 | 是 |
| 接口兼容 | 接口行为兼容性 | 是，新接口不影响旧模型 |
| 接口兼容 | 接口有无兼容性 | 是，新接口编译期可见 |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | 是，IntegrateCustomOpArgs 在所有 Distribute 后调用 |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 是，预留不足时返回错误 |
| 接口约束 | 是否需要设计单独的测试用例 | 是 |

---

# 安全检查

## 编码军规

遵循编码军规，预留/额外内存为 Graph 级资源，模型销毁时释放。

## 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| 是否涉及资源生命周期管理 | 预留/额外内存为 Graph 级 | 是，需确认释放时序 |
| 是否创建新线程 | 不涉及 | 否 |

---

# 兼容性检查

| 检查项 | 检查结果 |
|--------|----------|
| 老OM在新版本下执行 | 兼容，无预留时 AllocModelArgs 不追加 |
| 新OM在老版本下执行 | 不兼容，新 OM 有预留字段 |

---

# DT设计

## 测试边界

**测试入口**：
- ModelArgsManager::AllocateArgsTable
- CustomTaskInfo::Distribute
- ModelArgsManager::OnTaskDistributed
- ModelArgsManager::IntegrateCustomOpArgs
- ModelArgsManager::UpdateForExecute

**测试出口**：
- ArgsAllocationResult 正确性校验
- reserved_segments_ 正确性校验
- extra_args_pools_ 正确性校验
- H2D 拷贝正确性校验
- 刷新信息正确性校验

**打桩模块**：
- aclrtMemcpyAsync

## 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | 预留统计正确性 | ParseModelTaskDef 验证 | UT |
| 功能 | AllocModelArgs 追加正确性 | 验证 reserved_segment_starts_ | UT |
| 功能 | AllocateArgsTable 预留优先 | 预留充足场景验证 | UT |
| 功能 | AllocateArgsTable 额外分配 | 预留不足场景验证 | UT |
| 功能 | IntegrateCustomOpArgs 正确性 | 完整加载流程验证 | ST |
| 功能 | UpdateForExecute 刷新正确性 | 执行流程验证 | ST |
| 性能 | 加载时长 | 对比有无预留分配 | ST |
| 性能 | 执行刷新开销 | 对比额外段刷新开销 | ST |
| 兼容性 | 老OM执行 | 无预留场景验证 | ST |
| 特性交叉 | 静态子图 | 动态 shape 模型中静态子图验证 | ST |

---

# 验收标准

1. **功能验收**：
   - VaPoolManager 完全移除，无残留代码
   - ParseModelTaskDef 预留统计正确
   - AllocModelArgs 追加预留内存正确
   - AllocateArgsTable 预留优先/额外 fallback 正确
   - IntegrateCustomOpArgs H2D 参数更新正确
   - UpdateForExecute 刷新流程正确

2. **性能验收**：
   - 加载时长增加 < 2ms
   - 执行刷新开销 < 10μs

3. **兼容性验收**：
   - 老OM（无预留）在新版本可执行
   - 无自定义算子的模型加载流程不变

4. **代码质量验收**：
   - 单元测试覆盖率 > 80%
   - 集成测试通过率 100%

---

# 设计文档检查结果

- [x] **跨特性交叉影响**：已按 cross_feature_check.md 逐场景分析，方案涉及 runtime/v1/，已检查静态Shape、动态Shape静态子图、离线场景、在线场景，方案与现有刷新机制兼容。

- [x] **关键特性设计原则**：已加载 memory-constraints.md 和 known_shape_runtime.md，方案遵循执行热路径零分配原则，预留/额外分配在加载阶段完成，UpdateForExecute 中无动态内存申请。

---

# 代码实现状态

## 实现已完成

| 阶段 | 内容 | Commit | 状态 |
|------|------|--------|------|
| 数据结构定义 | ArgsAllocationResult, ExtraArgsPool, ReservedSegmentInfo | fc72fd69c | ✓ |
| TaskInfo 基类虚函数 | GetArgsAllocationResults | e1fa4c07f | ✓ |
| CustomTaskInfo 成员 | args_allocation_results_ | ed156370a | ✓ |
| ParseModelTaskDef 预留统计 | 使用 args_descs 获取真实 placement | 7ebf0cc62 + 926332289 | ✓ |
| AllocModelArgs 预留分配 | 追加预留内存到 model_args | e50c494ee | ✓ |
| AllocateArgsTable 接口 | 拆分为 3 个 helper 函数 | 229c53fea | ✓ |
| CustomTaskInfo MallocAndSetDevArgsImpl | 调用 davinci_model_->AllocateArgsTable() | 309829c02 | ✓ |
| OnTaskDistributed | 收集 Mode B 算子 | b164cf589 | ✓ |
| IntegrateCustomOpArgs | 拆分为 5 个 helper 函数 | 9d5450d69 | ✓ |
| UpdateForExecute 刷新流程 | 预留段合并刷新，额外段独立刷新 | b164cf589 | ✓ |
| VaPoolManager 删除 | 移除全套遗留代码 | fd725dee8 + dbc04e9ef | ✓ |
| UT 测试 | ModelArgsManagerUT + UtestCustomTaskInfo | ✓ 通过 | ✓ |

## 代码重构与 Review 修复

| 内容 | Commit |
|------|--------|
| DavinciModel 直接提供 AllocateArgsTable() | 3161211e9 |
| 删除 VaPoolArgsInfo 全套遗留代码 | a1df5a7da |
| 删除 kTriggerByCustomOp enum | a1df5a7da |
| 删除 kMaxArgsTableSize 常量 | 26e2e2c71 |
| 删除 GetArgsPlacementFromOpDesc（改用 args_descs） | 7ebf0cc62 |
| 复用 op_desc 避免重复 GetOpByIndex | 926332289 |
| 删除 ReConstructH2DCopyParams | b42c43101 |
| 删除无用成员变量 | b42c43101 + 5a08e127d |
| 回退 GenerateTriggerTypesToCorrespondingUpdatePolicies 原始风格 | e4924afc7 |
| 拆分 AllocateArgsTable 为 3 个 helper | 229c53fea |
| 拆分 IntegrateCustomOpArgs 为 5 个 helper | 9d5450d69 |
| 修复 IntegrateCustomOpArgs 逻辑（policy 包含关系） | 33d0ce9c5 + 5e23ded64 |
| 删除 CustomTaskInfo 无用成员 | ac619d8ae |
| 修复 custom_task_info.h 缩进 | 22b635a08 |

## 实现耗时

| 阶段 | 预计耗时 | 实际耗时 |
|------|----------|----------|
| 移除 VaPoolManager | 0.5天 | 1天（含遗留代码清理） |
| 实现 ParseModelTaskDef 统计预留 | 0.5天 | 0.5天 |
| 实现 AllocModelArgs 追加预留 | 0.5天 | 0.5天 |
| 实现 AllocateArgsTable 接口 | 1天 | 1天（含拆分重构） |
| 实现 IntegrateCustomOpArgs 更新 | 1天 | 1.5天（含拆分重构） |
| 实现 UpdateForExecute 刷新 | 0.5天 | 0.5天 |
| UT/ST 测试 + Review 修复 | 2天 | 2天 |

**总实际耗时**：7天

---

**文档版本**：v2.0（与代码实现同步更新）  
**创建日期**：2026-05-20  
**更新日期**：2026-05-21