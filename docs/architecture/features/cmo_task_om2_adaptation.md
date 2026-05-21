# 简介

## 目的

本文档描述将 `MODEL_TASK_CMO`、`MODEL_TASK_BARRIER`、`MODEL_TASK_CMO_ADDR` 三种缓存内存操作任务类型适配到 OM2（Offline Model V2）代码生成框架的需求和设计。

**读者**：GE 模块开发者、OM2 代码生成模块维护者。

## 范围

**包括**：
- **CmoTaskCodeBuilder**（MODEL_TASK_CMO）：新增，实现 CmoTaskDef 语义解析与 `rtGeneralCtrl` 代码生成
- **BarrierTaskCodeBuilder**（MODEL_TASK_BARRIER）：新增，实现 CmoBarrierTaskDef 语义解析与 `rtGeneralCtrl` 代码生成
- **CmoAddrTaskCodeBuilder**（MODEL_TASK_CMO_ADDR）：补全现有空实现，实现 args_format 动态生成、args_table 地址刷新机制与 `rtCmoAddrTaskLaunch` 代码生成
- **ParseOpIndex 适配**：CMO/Barrier 返回 `kInvalidOpIndex`（无 op_index），CMO_ADDR 返回 `op_index`（需获取 OpDesc 用于 args_format 生成）
- **辅助函数生成**：`KernelCmoTaskDistribute`、`KernelBarrierTaskDistribute`、`KernelCmoAddrTaskDistribute` 的声明与实现

**不包括**：
- 编译侧 TaskDef 生成逻辑（已有实现）
- 运行侧 TaskInfo 执行逻辑（已有实现，包括 CmoTaskInfo、CmoBarrierTaskInfo、CmoAddrTaskInfo）
- RTS 底层接口实现（`rtGeneralCtrl`、`rtCmoAddrTaskLaunch` 由 runtime 提供）
- TaskCodeBuilderFactory 修改（通过 REGISTER 宏自动注册，无需修改工厂代码）

# 总体概述

## 软件概述

### 项目介绍

OM2 是 GE 的离线模型代码生成框架，将 OM 模型转换为可编译的 C++ 源码，实现模型下沉执行。当前已有 20+ 种 TaskType 适配，CMO 相关任务类型适配不完整。

本项目是对现有 OM2 框架的功能扩展，新增三种 task type 的代码生成能力。

### 产品环境介绍

**接口调用链路**：

```
+-------------------+     +------------------+     +-------------------+
|  Compiler Side    | --> |   OM2 Codegen    | --> |  Generated C++   |
| (TaskDef Generate)|     | (TaskCodeBuilder)|     |   (Load & Run)   |
+-------------------+     +------------------+     +-------------------+
        |                         |                         |
        v                         v                         v
+-------------------+     +------------------+     +-------------------+
| MODEL_TASK_CMO    | --> | CmoTaskCodeBuilder| --> | rtGeneralCtrl    |
|                   |     |                   |     | type=CMO_TSK     |
|                   |     |                   |     | (RTS底层接口)    |
+-------------------+     +------------------+     +-------------------+
| MODEL_TASK_BARRIER| --> | BarrierTaskCode  | --> | rtGeneralCtrl    |
|                   |     |                   |     | type=BARRIER_TSK |
+-------------------+     +------------------+     +-------------------+
| MODEL_TASK_CMO_ADDR| --> | CmoAddrTaskCode | --> | rtCmoAddrTaskLaunch|
|                   |     |                   |     | (runtime stub)   |
+-------------------+     +------------------+     +-------------------+
```

**关键说明**：
- CMO/Barrier Task：OM2 直接生成 `rtGeneralCtrl` 调用代码，不依赖 GE 包装函数
- CMO_ADDR Task：使用 runtime 中已定义的 `rtCmoAddrTaskLaunch`
- **ParseOpIndex 行为差异**：
  - CMO/Barrier Task：返回 `kInvalidOpIndex`（无 op_index 字段，`RequireBinaryKernel` 返回 false，不会被拦截）
  - CMO_ADDR Task：返回 `task_def.cmo_addr_task().op_index()`（有 op_index 字段，需要获取 OpDesc 用于 args_format 生成）

**当前适配状态**：

| Task Type | TaskCodeBuilder | 状态 |
|-----------|----------------|------|
| MODEL_TASK_CMO | 未实现 | 需新增 |
| MODEL_TASK_BARRIER | 未实现 | 需新增 |
| MODEL_TASK_CMO_ADDR | 空实现 | 需补全 |

## 软件功能

**功能概述**：
1. CMO Task：生成 `rtGeneralCtrl` 调用代码（prefetch/invalid/writeback）
2. Barrier Task：生成 `rtGeneralCtrl` 调用代码（CMO 操作同步）
3. CMO_ADDR Task：生成 `rtCmoAddrTaskLaunch` 调用代码（地址级 CMO 操作）

## 设计约束

1. **遵循 OM2 模式**：继承 `TaskCodeBuilder`，实现 `Contribute`、`RenderDistribution`、`RenderDistHelper`、`ParseOpIndex`
2. **地址转换一致性**：与 OM2 内存模型一致，使用 `GetAddr()` 或 args_table 刷新机制
3. **args_format 支持**：动态生成 args_format 字符串（参考 CmoAddrTaskInfo）
4. **RTS 接口兼容**：生成的代码直接调用 `rtGeneralCtrl`，参数与 RTS 接口定义一致

## 假设和依赖关系

**依赖**：
- `runtime/rt_general.h`：`rtGeneralCtrl` 底层 RTS 接口，`RT_GNL_CTRL_TYPE_CMO_TSK`、`RT_GNL_CTRL_TYPE_BARRIER_TSK` 控制类型
- `runtime/mem.h`：`rtCmoAddrTaskLaunch`（CMO_ADDR 使用）
- `args_format_desc.h`：`ArgsFormatDesc` 解析工具
- `task.proto`：`CmoTaskDef`、`CmoBarrierTaskDef`、`CmoAddrTaskDef`

**假设**：
- 编译侧已正确生成 TaskDef（含 `op_index`、`stream_id`）
- 运行侧已正确注册 `CmoTaskInfo`、`CmoBarrierTaskInfo`、`CmoAddrTaskInfo`

# 特性1需求分析&设计：MODEL_TASK_CMO

## 整体介绍

CMO（Cache Memory Operation）任务用于执行缓存内存操作，支持 prefetch、invalid、writeback 等操作，优化 NPU 内存访问性能。

## 功能需求

### CMO语义解析

1. 介绍

从 `CmoTaskDef` 解析任务语义信息，构建 `CmoTaskSemantic` 结构体。

2. 输入

| 字段 | 类型 | 来源 | 说明 |
|------|------|------|------|
| cmo_type | uint32 | CmoTaskDef | CMO 操作类型（PREFETCH=1, INVALID=2, WRITEBACK=3）|
| logic_id | uint32 | CmoTaskDef | 逻辑 ID |
| op_code | uint32 | CmoTaskDef | 操作码 |
| qos | uint32 | CmoTaskDef | QoS 配置 |
| part_id | uint32 | CmoTaskDef | Partition ID |
| pmg | uint32 | CmoTaskDef | PMG |
| num_inner | uint32 | CmoTaskDef | Inner 循环次数 |
| num_outer | uint32 | CmoTaskDef | Outer 循环次数 |
| length_inner | uint32 | CmoTaskDef | Inner 长度 |
| source_addr | uint64 | CmoTaskDef | 源地址（逻辑地址）|
| strider_outer | uint32 | CmoTaskDef | Outer 步长 |
| strider_inner | uint32 | CmoTaskDef | Inner 步长 |
| stream_id | uint32 | TaskDef | 流 ID |

3. 处理

- `FillTaskSemanticHeader()` 填充 header_
- 解析 CmoTaskDef 各字段到 semantic_
- 调用 `Om2ModelUtils::GetRtAddress()` 转换 source_addr
- 检查 stream_id 有效性

4. 输出

`CmoTaskSemantic` 结构体：

```cpp
struct CmoTaskSemantic {
  uint16_t cmo_type;
  uint32_t logic_id;
  uint16_t op_code;
  uint8_t qos;
  uint8_t part_id;
  uint8_t pmg;
  uint16_t num_inner;
  uint16_t num_outer;
  uint32_t length_inner;
  AddrSemantic source_addr;
  uint32_t strider_outer;
  uint32_t strider_inner;
};
```

### CMO代码生成

1. 介绍

生成 CMO 任务分发代码，通过辅助函数调用 `rtGeneralCtrl`。

2. 输入

`CmoTaskSemantic` + `AstBuildContext`

3. 处理

- 构建 `rtCmoTaskInfo_t` 结构体初始化
- 使用 `GetAddr()` 获取 source_addr 物理地址
- 调用 `KernelCmoTaskDistribute(info, stream, flag)`

4. 输出

**生成代码示例**：

```cpp
rtCmoTaskInfo_t op0_cmo_info = {
  .cmoType = static_cast<uint16_t>(1U),
  .logicId = 0U,
  .qos = static_cast<uint8_t>(0U),
  .partId = static_cast<uint8_t>(0U),
  .pmg = static_cast<uint8_t>(0U),
  .opCode = static_cast<uint16_t>(0U),
  .numInner = static_cast<uint16_t>(4U),
  .numOuter = static_cast<uint16_t>(1U),
  .lengthInner = 4096U,
  .sourceAddr = reinterpret_cast<uint64_t>(GetAddr(total_dev_mem_ptr_, 0x10000)),
  .striderOuter = 0U,
  .striderInner = 0U
};
GE_CHK_RT(KernelCmoTaskDistribute(&op0_cmo_info, stream_list_[0], 0U));
```

## 非功能需求

### 可维护性

- 参考 `MemcpyAsyncTaskCodeBuilder` 模式
- 代码结构清晰，便于扩展

### 可测试性

- 通过 UT 验证生成的代码正确性
- 支持 args_format 动态生成测试

### 可移植性

- 不涉及平台差异代码

### 可靠性

- 输入校验：检查 stream_id 有效性
- 错误处理：生成代码包含 `GE_CHK_RT` 检查

### 平台化要求

- `rtGeneralCtrl` 及控制类型需确认各平台 RTS 支持
- 不区分芯片，但需确认 RTS 版本兼容性

### 特性交叉分析

详见 [cross_feature_check.md](cross_feature_check.md)

## 性能

### 模型编译时长

- **影响评估**：单 op CMO task codegen < 1ms，对整体编译时长影响可忽略
- **涉及阶段**：build 阶段（TaskCodeBuilder 执行）

### OM大小和加载占用内存

- **影响评估**：每个 CMO task 增加约 50 bytes 代码，无额外内存占用

### 执行性能

- **影响评估**：生成的代码与 TaskInfo 执行一致，无额外开销
- **动态shape场景**：不涉及

## 接口设计

### 新增/修改接口描述

| 接口 | 类型 | 描述 |
|------|------|------|
| `CmoTaskCodeBuilder::Contribute` | 新增 | 解析 CmoTaskDef |
| `CmoTaskCodeBuilder::RenderDistribution` | 新增 | 生成分发代码 |
| `CmoTaskCodeBuilder::RenderDistHelper` | 新增 | 定义辅助函数 |
| `KernelCmoTaskDistribute` | 新增（生成代码） | 调用 rtGeneralCtrl |

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，模块内部接口 |
| 接口说明 | 是否需要补充资料说明 | 否 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值等的说明 | 是 |
| 接口兼容 | 接口行为兼容性 | 是，新增接口 |
| 接口兼容 | 新接口在老版本上是否能正常工作 | 需检查 RTS 版本 |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | 是，需在 Contribute 后调用 Render |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 是，GE_ASSERT |
| 接口约束 | 是否需要设计单独的测试用例 | 是 |

## 软件设计

### 关键数据结构

```cpp
class CmoTaskCodeBuilder : public TaskCodeBuilder {
 public:
  using TaskCodeBuilder::TaskCodeBuilder;
  Status Contribute(TaskSemanticContributeContext &context) override;
  Status RenderDistribution(std::vector<BodyItem> &items) override;
  Status RenderDistHelper(std::vector<DeclNode *> &items) override;
  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;

 private:
  CmoTaskSemantic semantic_;
};

struct CmoTaskSemantic {
  uint16_t cmo_type;
  uint32_t logic_id;
  uint16_t op_code;
  uint8_t qos;
  uint8_t part_id;
  uint8_t pmg;
  uint16_t num_inner;
  uint16_t num_outer;
  uint32_t length_inner;
  AddrSemantic source_addr;
  uint32_t strider_outer;
  uint32_t strider_inner;
};
```

### 关键技术/算法

| 技术 | 描述 |
|------|------|
| 地址转换 | 使用 `Om2ModelUtils::GetRtAddress()` 转换逻辑地址 |
| 结构体初始化 | 使用聚合初始化列表 `{.cmoType = ..., .logicId = ...}` |
| RTS 接口调用 | `rtGeneralCtrl(inputs, size, RT_GNL_CTRL_TYPE_CMO_TSK)` |

### 流程设计

```
Contribute() --> 解析 CmoTaskDef --> GetRtAddress() --> 存储 semantic_
RenderDistribution() --> 构建 rtCmoTaskInfo_t --> 调用 KernelCmoTaskDistribute()
RenderDistHelper() --> 定义 KernelCmoTaskDistribute() 函数
                     --> 内部调用 rtGeneralCtrl(inputs, 3, RT_GNL_CTRL_TYPE_CMO_TSK)
ParseOpIndex() --> 返回 kInvalidOpIndex（CMO 无 op_index 字段）
```

**关键说明**：
- `RequireBinaryKernel(MODEL_TASK_CMO)` 返回 false，不会触发 `BuildKernelRegistryForTFAicpu` 中的 op_index 断言
- 第 743 行的 `if (op_index != kInvalidOpIndex)` 逻辑允许 CMO Task 使用无效 op_index

### 对子模块的修改

| 模块 | 文件 | 修改 |
|------|------|------|
| task_code_builder/fe/ | 新增 `cmo_task_code_builder.h` | CmoTaskSemantic + CmoTaskCodeBuilder |
| task_code_builder/fe/ | 新增 `cmo_task_code_builder.cc` | 完整实现 |
| task_code_builder_factory.cc | 无需修改 | 通过 REGISTER 自动注册 |

### 错误处理

#### 系统错误

- `GetRtAddress` 失败：返回错误码，生成代码不会生成
- stream_id 越界：`GE_ASSERT` 检查

#### 接口错误

- 生成的代码使用 `GE_CHK_RT` 检查 `rtGeneralCtrl` 返回值

## 安全检查

### 编码军规

参考 编码军规.md

### 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| 是否涉及资源生命周期管理 | 无新增资源管理 | 否 |
| 是否创建新线程 | 无新增线程 | 否 |

## 兼容性检查

- **老 OM 在新版本下执行**：无影响，CMO 为新特性
- **新 OM 在老版本下执行**：需检查 RTS 是否支持 `RT_GNL_CTRL_TYPE_CMO_TSK`

## DT设计

### 测试边界

**测试入口**：`TaskCodeBuilderFactory::CreateTaskCodeBuilder(MODEL_TASK_CMO)`
**测试出口**：验证生成的代码字符串正确性
**打桩模块**：`AstBuildContext`、`domi::TaskDef`

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|---------|-----------|---------|---------|
| 功能 | CMO task 代码生成正确 | 验证 KernelCmoTaskDistribute 参数 | UT |
| 功能 | rtGeneralCtrl 调用正确 | 验证 inputs 数组 + type 参数 | UT |
| 功能 | 多种 CMO type | PREFETCH/INVALID/WRITEBACK | UT |
| 兼容性 | RTS 版本兼容性 | RT_GNL_CTRL_TYPE_CMO_TSK 宏定义检查 | UT |

### 测试框架设计

当前测试框架满足要求，无需新增类设计。

## 验收标准

1. ✅ CmoTaskCodeBuilder 完整实现并通过 UT
2. ✅ 生成的代码可编译并功能与 CmoTaskInfo 一致
3. ✅ KernelCmoTaskDistribute 正确调用 rtGeneralCtrl
4. ✅ 无性能回归

---

# 特性2需求分析&设计：MODEL_TASK_BARRIER

## 整体介绍

Barrier 任务用于 CMO 操作的同步，等待一组指定 logic_id 的 CMO 操作完成。

## 功能需求

### Barrier语义解析

1. 介绍

从 `CmoBarrierTaskDef` 解析任务语义信息，构建 `BarrierTaskSemantic`。

2. 输入

| 字段 | 类型 | 来源 | 说明 |
|------|------|------|------|
| logic_id_num | uint32 | CmoBarrierTaskDef | 逻辑 ID 数量 |
| barrier_info | repeated | CmoBarrierTaskDef | Barrier 信息数组 |
| stream_id | uint32 | TaskDef | 流 ID |

**barrier_info 元素**：

| 字段 | 类型 | 说明 |
|------|------|------|
| cmo_type | uint32 | CMO 类型 |
| logic_id | uint32 | 逻辑 ID |

3. 处理

- `FillTaskSemanticHeader()` 填充 header_
- 解析 logic_id_num 和 barrier_info 数组
- 构建 semantic_.barrier_infos vector
- 检查数组大小不超过 RT_CMO_MAX_BARRIER_NUM

4. 输出

`BarrierTaskSemantic` 结构体：

```cpp
struct BarrierInfo {
  uint16_t cmo_type;
  uint32_t logic_id;
};

struct BarrierTaskSemantic {
  uint8_t logic_id_num;
  std::vector<BarrierInfo> barrier_infos;
};
```

### Barrier代码生成

1. 介绍

生成 Barrier 任务分发代码，通过辅助函数调用 `rtGeneralCtrl`。

2. 输入

`BarrierTaskSemantic` + `AstBuildContext`

3. 处理

- 构建 `rtBarrierTaskInfo_t` 结构体
- 遍历 barrier_infos 填充 cmoInfo 数组
- 调用 `KernelBarrierTaskDistribute(info, stream, flag)`

4. 输出

**生成代码示例**：

```cpp
rtBarrierTaskInfo_t op0_barrier_info = {
  .logicIdNum = static_cast<uint8_t>(3U)
};
op0_barrier_info.cmoInfo[0] = {.cmoType = static_cast<uint16_t>(1U), .logicId = 0U};
op0_barrier_info.cmoInfo[1] = {.cmoType = static_cast<uint16_t>(2U), .logicId = 1U};
op0_barrier_info.cmoInfo[2] = {.cmoType = static_cast<uint16_t>(3U), .logicId = 2U};
GE_CHK_RT(KernelBarrierTaskDistribute(&op0_barrier_info, stream_list_[0], 0U));
```

## 软件设计

### 关键数据结构

```cpp
class BarrierTaskCodeBuilder : public TaskCodeBuilder {
 public:
  using TaskCodeBuilder::TaskCodeBuilder;
  Status Contribute(TaskSemanticContributeContext &context) override;
  Status RenderDistribution(std::vector<BodyItem> &items) override;
  Status RenderDistHelper(std::vector<DeclNode *> &items) override;
  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;

 private:
  BarrierTaskSemantic semantic_;
};

struct BarrierInfo {
  uint16_t cmo_type;
  uint32_t logic_id;
};

struct BarrierTaskSemantic {
  uint8_t logic_id_num;
  std::vector<BarrierInfo> barrier_infos;
};
```

### 流程设计

```
Contribute() --> 解析 CmoBarrierTaskDef --> 验证 barrier_info 数组 --> 存储 semantic_
RenderDistribution() --> 构建 rtBarrierTaskInfo_t --> 调用 KernelBarrierTaskDistribute()
RenderDistHelper() --> 定义 KernelBarrierTaskDistribute() 函数
                     --> 内部调用 rtGeneralCtrl(inputs, 3, RT_GNL_CTRL_TYPE_BARRIER_TSK)
ParseOpIndex() --> 返回 kInvalidOpIndex（Barrier 无 op_index 字段）
```

**关键说明**：
- `RequireBinaryKernel(MODEL_TASK_BARRIER)` 返回 false，不会触发 op_index 断言
- Barrier Task 不需要关联 OpDesc，直接分发即可

### 对子模块的修改

| 模块 | 文件 | 修改 |
|------|------|------|
| task_code_builder/fe/ | 新增 `barrier_task_code_builder.h` | BarrierTaskSemantic + BarrierTaskCodeBuilder |
| task_code_builder/fe/ | 新增 `barrier_task_code_builder.cc` | 完整实现 |

## DT设计

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|---------|-----------|---------|---------|
| 功能 | Barrier task 代码生成正确 | 验证 KernelBarrierTaskDistribute 参数 | UT |
| 功能 | rtGeneralCtrl 调用正确 | 验证 inputs 数组 + type 参数 | UT |
| 功能 | barrier_info 数组填充正确 | 验证 cmoInfo 数组元素 | UT |

---

# 特性3需求分析&设计：MODEL_TASK_CMO_ADDR

## 整体介绍

CMO_ADDR 任务是地址级的 CMO 操作，支持 args_format 动态生成和地址刷新机制。当前 `CmoAddrTaskCodeBuilder` 已存在但只有空实现，需补全。

## 功能需求

### args_format动态生成

1. 介绍

当 `task_def.cmo_addr_task().args_format()` 为空时，需要动态生成 args_format 字符串。

2. 输入

| 条件 | 来源 |
|------|------|
| args_format 为空 | `task_def.cmo_addr_task().args_format() == ""` |
| op_desc | `context.op_desc` |
| tensor_desc | `op_desc->GetInputDesc(0)` |
| shape_len | tensor 形状大小 |
| offset | op_desc 属性 `offset` |
| max_size | op_desc 属性 `max_size`（默认 120MB）|

3. 处理

参考 `CmoAddrTaskInfo::ParseTaskRunParam` 第 29-57 行：

- 获取 op_desc 和 tensor_desc
- 计算 `shape_len = GetSizeInBytes(shape.GetShapeSize(), dtype)`
- 获取 offset 属性（默认 0）
- 谢减：`shape_len -= offset`
- 获取 max_size 属性（默认 kMaxPrefetchLen = 120MB）
- 计算 `len_inner = min(shape_len, max_size)`
- 生成 `format_str = "{}{.32b}{#.32b" + len_inner + "}{i_instance0*}{}"`
- 解析 `ArgsFormatDesc::FromString(format_, op_desc, format_str)`

4. 输出

`args_format_str_`（完整 args_format 字符串）：

```
{}{.32b}{#.32b4096}{i_instance0*}{}
```

### 地址刷新机制

1. 介绍

CMO_ADDR 任务需要 args_table 地址刷新机制，支持动态地址更新。

2. 输入

| 输入 | 来源 |
|------|------|
| arg_descs | ArgsFormatDesc 解析结果 |
| src_addr_node | GetRtAddress 结果 |

3. 处理

参考 `MemcpyAddrAsyncTaskCodeBuilder::BuildOrderedArgs`：

- 计算 64 字节对齐偏移 `align_offset_`
- 遍历 arg_descs：
  - INPUT_INSTANCE -> `AppendOrderedArgValue(src_addr_node)`
- 构建 `ArgsTableEntrySemantic`
- 设置 `io_addr_refresh_records_`

4. 输出

- `ordered_arg_values_`：有序地址语义数组
- `entry_`：args_table entry
- `io_addr_refresh_records_`：地址刷新记录

### CMO_ADDR代码生成

1. 介绍

生成 CMO_ADDR 任务分发代码，调用 `rtCmoAddrTaskLaunch`。

2. 输入

- `CmoAddrTaskSemantic`
- `args_format_str_`
- `ordered_arg_values_`
- `entry_`

3. 处理

参考 `MemcpyAddrAsyncTaskCodeBuilder::RenderDistribution`：

- `CollectIoAddrVars()` -> 构建 IO 地址变量
- 构建 `ioaddr_var (std::vector<uint64_t>)`
- `MemcpyS(args_table_.host_addr + aligned_io_offset_, ioaddr_var)`
- 调用 `KernelCmoAddrTaskDistribute()`
- `AclrtMemcpy(device_to_host)` 回拷 args
- `RenderCustomValueWriteback()` 写入 CUSTOM_VALUE

4. 输出

**生成代码示例**：

```cpp
auto op0_input0 = BuildOm2Tensor(GetAddr(total_dev_mem_ptr_, 0x10000), 4096, ...);
std::vector<uint64_t> op0_iow_addr0 = FlattenHostArgs(op0_input0);
GE_CHK_STATUS(MemcpyS(args_table_.GetArgsInfo(0).host_addr + 64, 
                      args_table_.GetArgsInfo(0).size - 64,
                      op0_iow_addr0.data(), 8));
GE_CHK_STATUS(KernelCmoAddrTaskDistribute(
    "op0_prefetch_addr",
    args_table_.GetArgsInfo(0).dev_addr + 64,
    stream_list_[0], 0));
GE_CHK_STATUS(AclrtMemcpy(args_table_.GetArgsInfo(0).host_addr + 64, args_size,
                           args_table_.GetArgsInfo(0).dev_addr + 64, args_size,
                           ACL_MEMCPY_DEVICE_TO_HOST));
```

## 软件设计

### 关键数据结构

```cpp
class CmoAddrTaskCodeBuilder : public TaskCodeBuilder {
 public:
  using TaskCodeBuilder::TaskCodeBuilder;
  Status Contribute(TaskSemanticContributeContext &context) override;
  Status RenderDistribution(std::vector<BodyItem> &items) override;
  Status RenderDistHelper(std::vector<DeclNode *> &items) override;
  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;

 private:
  void AppendOrderedArgValue(const AddrSemantic &semantic, uint64_t current_host_offset);
  void ResolveInternalIndex(TaskSemanticContributeContext &context);
  Status GenerateArgsFormat(TaskSemanticContributeContext &context);
  Status CalcArgSizes(const TaskSemanticContributeContext &context);
  Status BuildOrderedArgs(TaskSemanticContributeContext &context);
  void CollectIoAddrVars(std::vector<BodyItem> &items, std::vector<Arg> &args_vars);
  void RenderCustomValueWriteback(std::vector<BodyItem> &items);

  std::vector<AddrSemantic> ordered_arg_values_;
  std::vector<ArgDesc> arg_descs_;
  std::vector<size_t> arg_sizes_;
  rtCmoOpCode_t cmo_op_code_;
  uint32_t internal_index_{0U};
  size_t aligned_io_offset_{0U};
  std::string args_format_str_;
  size_t args_size_{0UL};
  size_t align_offset_{0UL};
  ArgsTableEntrySemantic entry_;
};
```

### 关键技术

| 技术 | 参考 |
|------|------|
| args_format 动态生成 | `CmoAddrTaskInfo::ParseTaskRunParam` 第 29-57 行 |
| ArgsFormatDesc 解析 | `ArgsFormatDesc::FromString` / `ArgsFormatDesc::Parse` |
| 地址刷新 | `MemcpyAddrAsyncTaskCodeBuilder::BuildOrderedArgs` |
| ArgsTable | `MemcpyAddrAsyncTaskCodeBuilder` entry_ 模式 |
| CustomValue 回写 | `MemcpyAddrAsyncTaskCodeBuilder::RenderCustomValueWriteback` |

### 流程设计

```
Contribute() --> 解析 CmoAddrTaskDef --> GenerateArgsFormat() --> BuildOrderedArgs()
RenderDistribution() --> CollectIoAddrVars --> 调用 KernelCmoAddrTaskDistribute()
RenderDistHelper() --> 定义 KernelCmoAddrTaskDistribute() 函数
                     --> 内部调用 rtCmoAddrTaskLaunch（runtime stub）
ParseOpIndex() --> 返回 task_def.cmo_addr_task().op_index()（CMO_ADDR 有 op_index 字段）
```

**关键说明**：
- `RequireBinaryKernel(MODEL_TASK_CMO_ADDR)` 返回 false，但 CMO_ADDR 需要 op_index 来获取 OpDesc
- OpDesc 用于 args_format 动态生成（需要获取 tensor_desc、shape_len、offset、max_size）

### 对子模块的修改

| 模块 | 文件 | 修改 |
|------|------|------|
| task_code_builder/rts/ | 补全 `cmo_addr_task_code_builder.h` | 新增成员变量和方法 |
| task_code_builder/rts/ | 补全 `cmo_addr_task_code_builder.cc` | 完整实现 |

## DT设计

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|---------|-----------|---------|---------|
| 功能 | args_format 动态生成 | args_format 为空场景 | UT |
| 功能 | 地址刷新记录正确 | io_addr_refresh_records 验证 | UT |
| 功能 | CustomValue 回写正确 | 验证 host_addr 写入值 | UT |

---

# 技术风险分析

## ParseOpIndex 返回 kInvalidOpIndex 的安全性

**问题**：OM2 中第 559 行有断言 `GE_ASSERT_TRUE(op_index != kInvalidOpIndex)`，CMO/Barrier Task 返回 `kInvalidOpIndex` 是否会被拦截？

**分析**：

```cpp
// om2_codegen_model_builder.cc 第 550-559 行
if (!Om2CodegenUtils::RequireBinaryKernel(task_type)) {
  continue;  // ← CMO/BARRIER 在这里跳过，不会执行后续断言
}
// ... 第 559 行的断言不会执行 ...
```

**结论**：
- `RequireBinaryKernel(MODEL_TASK_CMO)` = false
- `RequireBinaryKernel(MODEL_TASK_BARRIER)` = false
- 断言不会执行，返回 `kInvalidOpIndex` 是安全的

**验证点**（参考 `om2_codegen_utils.cc` 第 90-97 行）：

```cpp
bool Om2CodegenUtils::RequireBinaryKernel(ModelTaskType type) {
  return type == MODEL_TASK_KERNEL ||
         type == MODEL_TASK_KERNEL_EX || ...;  // 不包含 CMO/BARRIER
}
```

---

# 兼容性检查

## 老 OM 在新版本下执行

- **影响**：无。CMO/Barrier/CMO_ADDR 为新特性，老 OM 不包含这些 task type
- **检查**：需验证 OM 版本号识别，跳过未适配的 task type

## 新 OM 在老版本下执行

- **风险**：如果老版本 RTS 不支持 `RT_GNL_CTRL_TYPE_CMO_TSK`/`RT_GNL_CTRL_TYPE_BARRIER_TSK`，会导致执行失败
- **检查项**：`rtGeneralCtrl` 接口及控制类型定义是否存在于目标 RTS 版本
- **建议**：
  - 生成代码前检查 RTS 版本号
  - 在 RenderDistHelper 中添加版本兼容性检查（如 `#ifdef RT_GNL_CTRL_TYPE_CMO_TSK`）
  - 不支持时 fallback 到空操作或报错

---

# DT设计

## 测试边界

**测试入口**：`TaskCodeBuilderFactory::CreateTaskCodeBuilder(task_type)`
**测试出口**：
- 验证生成的代码字符串正确性
- 验证 args_format 动态生成逻辑
- 验证地址刷新记录正确性
**打桩模块**：`AstBuildContext`、`domi::TaskDef`、`ArgsFormatDesc`

## 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|---------|-----------|---------|---------|
| 功能 | CMO task 代码生成正确 | 验证 KernelCmoTaskDistribute 参数 | UT |
| 功能 | CMO rtGeneralCtrl 调用正确 | 验证 inputs 数组 + type 参数 | UT |
| 功能 | Barrier task 代码生成正确 | 验证 KernelBarrierTaskDistribute 参数 | UT |
| 功能 | Barrier rtGeneralCtrl 调用正确 | 验证 inputs 数组 + type 参数 | UT |
| 功能 | CMO_ADDR args_format 动态生成 | args_format 为空场景 | UT |
| 功能 | 地址刷新记录正确 | io_addr_refresh_records 验证 | UT |
| 功能 | CustomValue 回写正确 | 验证 host_addr 写入值 | UT |
| 兼容性 | 多种 CMO type | PREFETCH/INVALID/WRITEBACK | UT |
| 兼容性 | RTS 版本兼容性 | RT_GNL_CTRL_TYPE_CMO_TSK 宏定义检查 | UT |
| 性能 | codegen 耗时 | 单 op < 5ms | UT |

## 测试框架设计

当前测试框架满足要求，无需新增类设计。

---

# 验收标准

1. ✅ 三种 TaskCodeBuilder 完整实现并通过 UT
2. ✅ args_format 动态生成功能验证
3. ✅ 生成的代码可编译并功能与 TaskInfo 一致
4. ✅ 地址刷新机制与 MemcpyAddrAsync 一致
5. ✅ KernelCmoTaskDistribute/KernelBarrierTaskDistribute 正确调用 rtGeneralCtrl
6. ✅ 无性能回归（编译时长 < 5ms/op）