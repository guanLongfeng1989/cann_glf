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
3. **额外内存独立管理**：额外申请的内存存储在 extra_args_pools_，不放入 model_args_
4. **执行热路径零分配**：UpdateForExecute 中禁止动态申请内存
5. **预留大小计算**：(input + output + workspace + 16) * 8，按 placement 分组统计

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

在 ParseModelTaskDef 中遍历所有 task，统计每个 placement 的预留大小。预留大小计算公式：(input + output + workspace + 16) * 8。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| model_task_def | DavinciModel | 模型 task 定义 |
| task_list | DavinciModel | task 列表 |

#### 3. 处理

```cpp
// ModelArgsManager::ParseModelTaskDef
reserved_args_offsets_[ArgsPlacement::kArgsPlacementHbm] = 0;
reserved_args_offsets_[ArgsPlacement::kArgsPlacementTs] = 0;
// ... 其他 placement

for (task_def in model_task_def.tasks()):
  if (IsCustomTask(task_def)):
    op_desc = GetOpDesc(task_def)
    input_count = op_desc->GetInputsSize()
    output_count = op_desc->GetOutputsSize()
    workspace_size = GetWorkspaceSize(op_desc)
    args_size = (input_count + output_count + workspace_size + 16) * 8
    
    placement = GetArgsPlacement(op_desc)
    reserved_args_offsets_[placement] += args_size
    has_custom_op_ = true
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| reserved_args_offsets_ | ModelArgsManager | 每个 placement 的预留偏移（累计） |
| has_custom_op_ | ModelArgsManager | 是否有自定义算子标志 |

### 功能需求2：AllocModelArgs 追加预留内存

#### 1. 介绍

AllocModelArgs 时，如果 has_custom_op_，追加预留内存到对应 placement 的 model_args，记录 reserved_segment_starts_。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| layout | ModelArgsLayoutPlanner | 布局规划结果 |
| reserved_args_offsets_ | ModelArgsManager | 预留偏移数组 |

#### 3. 处理

```cpp
// ModelArgsManager::AllocModelArgs
Status AllocModelArgs(...) {
  // 原有逻辑：分配内置算子 args
  
  // 新增：追加预留内存
  if (has_custom_op_) {
    for (placement in ArgsPlacement::kArgsPlacementHbm, kArgsPlacementTs, ...) {
      size_t reserved_size = reserved_args_offsets_[placement];
      if (reserved_size > 0) {
        // 查找对应 placement 的 model_args
        auto it = std::find_if(model_args.begin(), model_args.end(),
          [&](const ModelArgs &args) { return args.placement == placement; });
        
        if (it != model_args.end()) {
          // 追加到现有 model_args
          size_t old_len = it->len;
          size_t new_len = old_len + reserved_size;
          // 扩展内存（重新分配 host + device）
          ExpandModelArgs(*it, new_len);
          reserved_segment_starts_[placement] = old_len;
          reserved_total_sizes_[placement] = reserved_size;
        } else {
          // 创建新的 model_args
          ModelArgs new_args;
          new_args.placement = placement;
          AllocMemoryForModelArgs(new_args, reserved_size);
          model_args.push_back(new_args);
          reserved_segment_starts_[placement] = 0;
          reserved_total_sizes_[placement] = reserved_size;
        }
      }
    }
  }
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| model_args_ | ModelArgsManager | 追加预留内存后的 model_args |
| reserved_segment_starts_ | ModelArgsManager | 预留段起始偏移（按 placement） |
| reserved_total_sizes_ | ModelArgsManager | 预留段总大小（按 placement） |
| reserved_args_offsets_ | ModelArgsManager | 预留段当前分配偏移（按 placement） |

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

ModelArgsManager 新增 AllocateArgsTable 接口，CustomTaskInfo::Distribute 时调用。预留优先分配，不足时申请额外内存。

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
| size | CustomTaskInfo | args 大小 |
| placement | CustomTaskInfo | args placement |

#### 3. 处理

```cpp
Status ModelArgsManager::AllocateArgsTable(
    size_t size, ArgsPlacement placement, ArgsAllocationResult &result) {
  
  size_t reserved_offset = reserved_args_offsets_[placement];
  size_t reserved_total = reserved_total_sizes_[placement];
  size_t reserved_start = reserved_segment_starts_[placement];
  
  // 预留段还有空间
  if (reserved_offset + size <= reserved_total) {
    // 查找对应 placement 的 model_args
    ModelArgs &args = FindModelArgs(placement);
    result.host_addr = args.model_args_host_addr.get() + reserved_start + reserved_offset;
    result.device_addr = args.model_args_device_addr + reserved_start + reserved_offset;
    result.size = size;
    result.is_from_reserved = true;
    result.extra_pool_index = 0;
    reserved_args_offsets_[placement] += size;
    return SUCCESS;
  }
  
  // 预留段不足，申请额外内存
  size_t extra_size = reserved_total / 2;
  if (extra_size < size) {
    extra_size = size;  // 至少满足当前请求
  }
  
  ExtraArgsPool pool;
  pool.placement = placement;
  pool.total_size = extra_size;
  pool.allocated_offset = 0;
  
  // 分配 host + device 内存
  AllocMemoryForExtraPool(pool);
  
  uint32_t pool_index = extra_args_pools_.size();
  extra_args_pools_.push_back(pool);
  
  result.host_addr = pool.host_addr;
  result.device_addr = pool.device_addr;
  result.size = size;
  result.is_from_reserved = false;
  result.extra_pool_index = pool_index;
  pool.allocated_offset += size;
  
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

### 功能需求4：CustomTaskInfo::Distribute 调用

#### 1. 介绍

CustomTaskInfo::Distribute 时调用 AllocateArgsTable，保存分配结果到 args_allocation_results_。

#### 2. 处理

```cpp
Status CustomTaskInfo::Distribute() {
  // ... 原有逻辑
  
  // 分配 args
  ArgsAllocationResult result;
  Status ret = davinci_model_->GetModelArgsManager().AllocateArgsTable(
      args_size_, args_placement_, result);
  if (ret != SUCCESS) {
    return ret;
  }
  
  args_allocation_results_.push_back(result);
  
  // ... 后续逻辑
}

const std::vector<ArgsAllocationResult>& CustomTaskInfo::GetArgsAllocationResults() const {
  return args_allocation_results_;
}
```

#### 4. 输出

args_allocation_results_ 成员新增到 CustomTaskInfo。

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
| 静态 Shape | 适用 | Distribute 在加载阶段调用 |
| 动态 Shape 静态子图 | 适用 | 静态子图中正常工作 |
| 离线场景 | 适用 | args_allocation_results 不序列化（加载时重新分配） |
| 在线场景 | 适用 | Distribute 流程一致 |

---

# 特性4：IntegrateCustomOpArgs 批量处理

## 整体介绍

所有 custom op Distribute 完成后，DavinciModel 调用 IntegrateCustomOpArgs，批量更新 H2D 拷贝参数和刷新信息。

## 功能需求

### 功能需求1：OnTaskDistributed 收集刷新信息

#### 1. 介绍

ModelArgsManager::OnTaskDistributed 中，收集 custom op 的刷新信息到 allocation_ids_to_model_args_refresh_infos_addr_all。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| task_index | DavinciModel | task 索引 |
| task_info | DavinciModel | task_info 指针 |

#### 3. 处理

```cpp
Status ModelArgsManager::OnTaskDistributed(size_t task_index, TaskInfo *task_info) {
  CustomTaskInfo *custom_task = dynamic_cast<CustomTaskInfo*>(task_info);
  if (custom_task == nullptr) {
    return SUCCESS;
  }
  
  // 获取刷新信息（Mode A）
  std::vector<TaskArgsRefreshInfo> infos = custom_task->GetTaskArgsRefreshInfos();
  
  // 合并到刷新信息表
  for (auto &info : infos) {
    allocation_ids_to_model_args_refresh_infos_addr_all[info.id].push_back(info);
  }
  
  // Mode B: 保存到 custom_op_policies_to_task_infos_
  if (custom_task->IsModeB()) {
    UpdatePolicy policy = CalcPolicyForCustomOp(custom_task);
    custom_op_policies_to_task_infos_[policy].push_back(task_info);
  }
  
  return SUCCESS;
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| allocation_ids_to_model_args_refresh_infos_addr_all | ModelArgsManager | 更新后的刷新信息表 |
| custom_op_policies_to_task_infos_ | ModelArgsManager | Mode B task_info 映射 |

### 功能需求2：IntegrateCustomOpArgs 更新 H2D 参数

#### 1. 介绍

遍历预留段和额外段的分配结果，更新 H2DCopyArg 参数。

#### 2. 处理

```cpp
Status ModelArgsManager::IntegrateCustomOpArgs() {
  // 1. 更新预留段 H2DCopyArg
  for (placement in ArgsPlacement::kArgsPlacementHbm, ...) {
    size_t reserved_len = reserved_args_offsets_[placement];
    if (reserved_len > 0) {
      size_t h2d_len = reserved_segment_starts_[placement] + reserved_len;
      // 查找对应 policy 的 h2d_copy_datas
      UpdatePolicy policy = GetPolicyForPlacement(placement);
      auto &h2d_datas = update_policies_to_model_data_[policy]->h2d_copy_datas;
      if (!h2d_datas.empty()) {
        h2d_datas[0].len = h2d_len;  // 扩展 len
      }
    }
  }
  
  // 2. 添加额外段 H2DCopyArg
  for (size_t i = 0; i < extra_args_pools_.size(); ++i) {
    auto &pool = extra_args_pools_[i];
    UpdatePolicy policy = GetPolicyForPlacement(pool.placement);
    
    // 创建 ArgsUpdateData
    auto update_data = std::make_unique<ArgsUpdateData>();
    H2DCopyArg arg;
    arg.host_addr = pool.host_addr.get();
    arg.device_addr = pool.device_addr;
    arg.len = pool.allocated_offset;
    update_data->h2d_copy_datas.push_back(arg);
    
    extra_policy_to_update_datas_[policy].push_back(std::move(update_data));
  }
  
  // 3. 注册刷新信息
  RegisterCustomOpRefreshInfos();
  
  return SUCCESS;
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| update_policies_to_model_data_ | ModelArgsManager | 更新后的 H2D 参数（预留段） |
| extra_policy_to_update_datas_ | ModelArgsManager | 额外段 H2D 参数 |

### 功能需求3：extra_policy_to_update_datas_ 结构

#### 1. 介绍

定义 extra_policy_to_update_datas_ 结构，管理额外段的刷新数据。

#### 2. 处理

```cpp
std::unordered_map<UpdatePolicy, std::vector<std::unique_ptr<ArgsUpdateData>>> extra_policy_to_update_datas_;
```

#### 4. 输出

extra_policy_to_update_datas_ 成员定义。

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

UpdateForExecute 中，先刷新预留段，再刷新额外段。

#### 2. 处理

```cpp
Status ModelArgsManager::UpdateForExecute(uint32_t &up, aclrtStream stm, uint32_t model_execute_stage) {
  // 1. 预留段刷新（原有逻辑）
  // 预留段 args 已合并到 model_args，走原有 H2D 流程
  
  // 2. 额外段刷新
  for (auto &policy_entry : extra_policy_to_update_datas_) {
    UpdatePolicy policy = policy_entry.first;
    for (auto &update_data : policy_entry.second) {
      for (auto &h2d_arg : update_data->h2d_copy_datas) {
        // H2D 拷贝
        ret = aclrtMemcpyAsync(h2d_arg.device_addr, h2d_arg.len,
                               h2d_arg.host_addr, h2d_arg.len,
                               ACL_MEMCPY_HOST_TO_DEVICE, stm);
        if (ret != ACL_SUCCESS) {
          return ret;
        }
      }
    }
  }
  
  return SUCCESS;
}
```

#### 4. 输出

额外段 args 完成 H2D 拷贝刷新。

### 功能需求2：Mode B UpdateHostArgs 流程

#### 1. 介绍

Mode B 算子通过 custom_op_policies_to_task_infos_ 触发 UpdateHostArgs callback。

#### 2. 处理

```cpp
Status ModelArgsManager::UpdateForExecute(...) {
  // ... 预留段/额外段刷新
  
  // Mode B: 触发 UpdateHostArgs
  for (auto &entry : custom_op_policies_to_task_infos_) {
    for (auto task_info : entry.second) {
      CustomTaskInfo *custom_task = static_cast<CustomTaskInfo*>(task_info);
      custom_task->UpdateHostArgs(active_mem_base_addr, active_mem_size);
    }
  }
  
  return SUCCESS;
}
```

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
  bool is_from_reserved;
  uint32_t extra_pool_index;
};

// ExtraArgsPool - 额外内存池
struct ExtraArgsPool {
  std::unique_ptr<uint8_t[]> host_addr;
  uint64_t device_addr;
  size_t total_size;
  size_t allocated_offset;
  ArgsPlacement placement;
};

// ModelArgsManager 新增成员
class ModelArgsManager {
 private:
  // 预留分配
  std::array<size_t, static_cast<size_t>(ArgsPlacement::kEnd)> reserved_args_offsets_;
  std::array<size_t, static_cast<size_t>(ArgsPlacement::kEnd)> reserved_segment_starts_;
  std::array<size_t, static_cast<size_t>(ArgsPlacement::kEnd)> reserved_total_sizes_;
  
  // 额外内存池
  std::vector<ExtraArgsPool> extra_args_pools_;
  
  // 额外段刷新数据
  std::unordered_map<UpdatePolicy, std::vector<std::unique_ptr<ArgsUpdateData>>> extra_policy_to_update_datas_;
  
  // Mode B task_info 映射
  std::unordered_map<UpdatePolicy, std::vector<TaskInfo*>> custom_op_policies_to_task_infos_;
};

// CustomTaskInfo 新增成员
class CustomTaskInfo {
 private:
  std::vector<ArgsAllocationResult> args_allocation_results_;
  
 public:
  const std::vector<ArgsAllocationResult>& GetArgsAllocationResults() const;
};
```

## 关键技术/算法

- **预留优先分配**：预留段分配优先，不足时 fallback 到额外申请
- **追加到现有 placement**：预留内存追加到现有 model_args，避免创建新 placement
- **批量集成**：IntegrateCustomOpArgs 统一处理，避免散落代码
- **H2D 分离管理**：预留段合并到现有 H2D 流程，额外段独立拷贝

## 流程设计

```
ParseModelTaskDef:
  统计预留大小 reserved_args_offsets_[placement]
  
AllocModelArgs:
  分配内置算子 args
  追加预留内存到 model_args
  记录 reserved_segment_starts_[placement]
  
CustomTaskInfo::Distribute:
  调用 AllocateArgsTable(size, placement)
  保存 args_allocation_results_
  
OnTaskDistributed:
  收集刷新信息到 allocation_ids_to_model_args_refresh_infos_addr_all
  Mode B 保存到 custom_op_policies_to_task_infos_
  
IntegrateCustomOpArgs:
  更新预留段 H2DCopyArg len
  添加额外段 H2DCopyArg
  注册刷新信息
  
UpdateForExecute:
  预留段刷新（原有流程）
  额外段刷新（独立 H2D）
  Mode B 触发 UpdateHostArgs
```

## 对子模块的修改

| 模块 | 文件 | 修改内容 |
|------|------|----------|
| ModelArgsManager | model_args_manager.h/.cc | 新增预留/额外分配逻辑，IntegrateCustomOpArgs 更新 |
| CustomTaskInfo | custom_task_info.h/.cc | 新增 args_allocation_results_，GetArgsAllocationResults 接口 |
| DavinciModel | davinci_model.cc | 删除 VaPoolManager，调用 IntegrateCustomOpArgs |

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

### AllocateArgsTable 接口

```cpp
class ModelArgsManager {
 public:
  Status AllocateArgsTable(size_t size, ArgsPlacement placement, ArgsAllocationResult &result);
};
```

### GetArgsAllocationResults 接口

```cpp
class CustomTaskInfo {
 public:
  const std::vector<ArgsAllocationResult>& GetArgsAllocationResults() const override;
};
```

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
- ModelArgsManager::IntegrateCustomOpArgs
- ModelArgsManager::UpdateForExecute

**测试出口**：
- ArgsAllocationResult 正确性校验
- reserved_args_offsets_ 正确性校验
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

## 实现计划

| 阶段 | 内容 | 预计耗时 |
|------|------|----------|
| 阶段1 | 移除 VaPoolManager | 0.5天 |
| 阶段2 | 实现 ParseModelTaskDef 统计预留 | 0.5天 |
| 阶段3 | 实现 AllocModelArgs 追加预留 | 0.5天 |
| 阶段4 | 实现 AllocateArgsTable 接口 | 1天 |
| 阶段5 | 实现 IntegrateCustomOpArgs 更新 | 1天 |
| 阶段6 | 实现 UpdateForExecute 刷新 | 0.5天 |
| 阶段7 | UT/ST 测试 | 2天 |

**总预计**：6天

---

**文档版本**：v1.0  
**创建日期**：2026-05-20  
**更新日期**：2026-05-20