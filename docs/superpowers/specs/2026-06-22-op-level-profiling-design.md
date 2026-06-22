# 算子级 Profiling 功能设计文档

## 简介

### 目的

本设计文档描述 GE (Graph Engine) 算子级 profiling 功能的需求和设计方案。目标读者为 GE 开发人员、测试人员和代码审查人员。

**关键定义**：根据 CANN 头文件 `aprof_pub.h`，算子级 profiling 开关 mask 定义为 `PROF_OP_MASK = 0x0000200000000ULL`。

### 范围

本文档涵盖：
- 算子级 profiling 开关机制（`PROF_OP_MASK` bit 位解析）
- 算子级过滤机制（`MsprofCheckOpSwitch` 接口调用）
- TaskInfo 上报层修改（V1 静态图 + V2 动态图）
- Launch 下发层修改（**待确认**）

本文档不涵盖：
- msprof 工具侧的算子级配置下发机制
- runtime 底层的 profiling 采集机制

# 总体概述

## 软件概述

### 项目介绍

本项目是对现有 GE profiling 功能的扩展，从**模型级 profiling 开关**扩展到**算子级 profiling 开关**。现有系统仅支持模型级开关（如 `PROF_TASK_TIME_MASK`、`PROF_OP_DETAIL_MASK`），本次需求新增算子级开关（`PROF_OP_MASK`），实现选择性上报和采集指定 opType 算子的 profiling 数据。

### 产品环境介绍

GE profiling 功能与以下组件交互：

| 组件 | 交互方式 | 说明 |
|------|----------|------|
| msprof | 回调下发、接口查询 | msprof 通过回调下发 `MsprofCommandHandle`，GE 调用 `MsprofCheckOpSwitch` 查询算子使能状态 |
| runtime | Launch 下发 | GE 通过 runtime 接口下发 kernel，需配置 prof tag（待确认） |

## 软件功能

### 功能概述

1. **回调解析**：解析 `profSwitch` 中的 `PROF_OP_MASK` bit 位，存储到全局状态
2. **算子级过滤**：上报 TaskInfo 时，调用 `MsprofCheckOpSwitch` 判断算子是否使能，只上报使能算子
3. **Launch 配置**：下发 kernel 时，配置 prof tag（待确认）

### 数据流图

```
┌─────────────────────────────────────────────────────────────────┐
│                    初始化阶段（回调解析）                          │
├─────────────────────────────────────────────────────────────────┤
│  msprof                                                           │
│     │                                                             │
│     │ MsprofCommandHandle (profSwitch 包含 PROF_OP_MASK)       │
│     ↓                                                             │
│  HandleCtrlSwitch → 检测 PROF_OP_MASK bit                      │
│     ↓                                                             │
│  SingleDiagnoseSwitch::SetEnableFlag(kScale)                     │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                    执行阶段（上报过滤）                            │
├─────────────────────────────────────────────────────────────────┤
│  V1/V2 上报                                                       │
│     │                                                             │
│     ├─ 检测 SingleDiagnoseSwitch::IsEnabled(kScale)              │
│     │                                                             │
│     └─ 若使能，调用 MsprofCheckOpSwitch(0, opType, len)          │
│         │                                                         │
│         └─ 只上报使能算子的 taskinfo                              │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                    执行阶段（Launch 配置）                         │
├─────────────────────────────────────────────────────────────────┤
│  V1/V2 Launch Kernel                                              │
│     │                                                             │
│     ├─ 检测 SingleDiagnoseSwitch::IsEnabled(kScale)              │
│     │                                                             │
│     └─ 若使能，调用 MsprofCheckOpSwitch(0, opType, len)          │
│         │                                                         │
│         └─ 若算子使能，配置 prof tag（待确认）                     │
└─────────────────────────────────────────────────────────────────┘
```

## 设计约束

| 约束项 | 说明 |
|--------|------|
| msprof 接口依赖 | 必须使用 `MsprofCheckOpSwitch(uint32_t type, const char *op, size_t len)` 接口 |
| runtime 接口依赖 | Launch 阶段 prof tag 配置方式待确认 |
| 执行模式支持 | 必须同时支持 V1 静态图和 V2 动态图 |

## 假设和依赖关系

| 依赖项 | 状态 | 说明 |
|--------|------|------|
| `MsprofCheckOpSwitch` 接口 | 已确认 | 接口定义：`bool MsprofCheckOpSwitch(uint32_t type, const char *op, size_t len)`，type=0 表示按 opType 查询 |
| `PROF_OP_MASK` 定义 | 已确认 | `constexpr uint64_t PROF_OP_MASK = 0x0000200000000ULL`（来源：CANN aprof_pub.h） |
| Launch 阶段 prof tag 配置 | **待确认** | 需与 runtime/msprof 团队确认具体接口和机制 |
| `rtSetTaskTag` 适用场景 | **待确认** | 该接口用于异常 dump，是否也适用于算子级 profiling 需确认 |

# 特性需求分析&设计

## 整体介绍

采用**实时判断式**设计：在需要判断算子是否使能 profiling 时，直接调用 `MsprofCheckOpSwitch` 接口。该方案简单直接，符合 YAGNI 原则，若性能测试发现瓶颈可后续优化为缓存式。

## 功能需求

### 功能需求1：回调解析层

#### 介绍

解析 msprof 回调中的 `PROF_OP_MASK` bit 位，存储到全局状态管理结构。

#### 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| `MsprofCommandHandle` | msprof 回调 | 包含 `profSwitch` 字段 |
| `PROF_OP_MASK` | CANN aprof_pub.h | `0x0000200000000ULL` |

#### 处理

1. `HandleCtrlSwitch()` 检测 `profSwitch & PROF_OP_MASK`
2. 若使能，调用 `diagnoseSwitch::EnableScaleProfiling()`
3. `SingleDiagnoseSwitch::SetEnableFlag()` 存储状态并通知订阅者

#### 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| `ProfilingType::kScale` 使能状态 | `SingleDiagnoseSwitch` | 全局状态管理结构 |

#### 修改文件

| 文件 | 修改内容 |
|------|----------|
| `inc/framework/common/profiling_definitions.h` | 新增 `PROF_OP_MASK` 定义（来源：CANN aprof_pub.h） |
| `inc/framework/runtime/subscriber/built_in_subscriber_definitions.h` | 新增 `kScale = 7` 枚举值 |
| `runtime/v1/common/profiling/profiling_manager.cc` | `ProfStartProfiling()` 中检测 `PROF_OP_MASK` |
| `base/common/global_variables/diagnose_switch.h` | 新增 `EnableScaleProfiling()` 声明 |
| `base/common/global_variables/diagnose_switch.cc` | 新增 `EnableScaleProfiling()` 实现 |

### 功能需求2：TaskInfo 上报层

#### 介绍

在上报算子 taskinfo 时，过滤未使能 profiling 的算子。

#### 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| 算子 opType | `OpDesc` | 算子类型字符串（如 "MatMul"） |
| `MsprofCheckOpSwitch` 返回值 | msprof 接口 | `true` 表示该 opType 使能 |

#### 处理

1. 检测 `GlobalProfilingWrapper::IsEnabled(ProfilingType::kScale)`
2. 若使能，调用 `MsprofCheckOpSwitch(0U, op_type.c_str(), op_type.length())`
3. 若返回 `true`，执行上报逻辑；否则跳过

#### 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| TaskInfo 数据 | msprof | 仅使能算子的 taskinfo |

#### V1 静态图修改

**修改文件**：`runtime/v1/graph/load/model_manager/davinci_model.cc`

**修改函数**：`ReportTaskTimeL1Info()`

```cpp
Status DavinciModel::ReportTaskTimeL1Info() {
  if (!GlobalProfilingWrapper::GetInstance()->IsEnabled(ProfilingType::kDevice)) {
    return SUCCESS;
  }
  
  for (auto &node_basic_info : node_basic_infos_) {
    const std::string &op_type = node_basic_info.op_type;
    
    // 新增：算子级过滤（按 opType）
    if (GlobalProfilingWrapper::GetInstance()->IsEnabled(ProfilingType::kScale)) {
      bool enabled = MsprofCheckOpSwitch(0U, op_type.c_str(), op_type.length());
      if (!enabled) {
        continue;  // 该 opType 未使能，跳过上报
      }
    }
    
    // 上报 taskinfo（现有逻辑）
    ...
  }
}
```

#### V2 动态图修改

**修改文件**：`runtime/v2/subscriber/profiler/cann_profiler_v2.cc`

**修改函数**：`DoProfByNodeId()`

```cpp
Status CannProfilerV2::DoProfByNodeId(NodeIdentity report_node, ...) {
  if (!GetGlobalProf()->IsEnabled(ProfilingType::kDevice)) {
    return SUCCESS;
  }
  
  const std::string &op_type = GetOpType(report_node);
  
  // 新增：算子级过滤（按 opType）
  if (GetGlobalProf()->IsEnabled(ProfilingType::kScale)) {
    bool enabled = MsprofCheckOpSwitch(0U, op_type.c_str(), op_type.length());
    if (!enabled) {
      return SUCCESS;  // 该 opType 未使能，不上报
    }
  }
  
  // 上报 taskinfo（现有逻辑）
  RecordNodeBasicInfo(report_node, prof_time, tid);
  RecordTensorInfo(prof_time, tid, ...);
}
```

### 功能需求3：Launch 下发层（待确认）

#### 介绍

下发 kernel 时，配置 prof tag 使 runtime 只采集使能算子的 profiling 数据。

#### 当前状态

**已确认**：
- 上报层：通过 `MsprofCheckOpSwitch()` 过滤算子，选择性上报 taskinfo

**待确认**：
- Launch 层：如何配置 runtime 使其只采集使能算子的 profiling 数据？

#### 可能的方案

| 方案 | 说明 | 需确认 |
|------|------|--------|
| A: 不需要 Launch 层修改 | runtime 可能通过其他机制实现算子级 profiling | 需确认 runtime 是否已支持 |
| B: 新增 runtime 参数 | runtime 可能需要新增 prof tag 参数或字段 | 需与 runtime 团队确认接口设计 |
| C: 使用 `rtSetTaskTag` | 可能 profiling 也使用该接口 | 需确认接口适用场景 |

#### 修改文件（待确认）

| 执行模式 | 文件 | 修改内容 |
|----------|------|----------|
| V1 静态图 | `runtime/v1/hybrid/node_executor/aicore/aicore_op_task.cc` | Launch 前增加判断和 prof tag 配置 |
| V1 静态图 | `runtime/v1/hybrid/node_executor/aicpu/aicpu_node_executor.cc` | 同上 |
| V1 单算子 | `runtime/v1/single_op/task/op_task.cc` | 同上 |
| V2 动态图 | `runtime/v2/engine/aicore/launch_kernel/ai_core_launch_kernel.cc` | 同上 |
| V2 动态图 | `runtime/v2/engine/aicpu/kernel/aicpu_launch_kernel.cc` | 同上 |

## 非功能需求

### 可维护性

- 遵循现有 profiling 模块的代码风格和架构
- 新增代码集中在现有文件中，不新建独立模块

### 可测试性

- 提供 UT 和 ST 测试用例
- 支持性能测试验证 `MsprofCheckOpSwitch` 调用开销

### 平台化要求

GE 是 onetrack 部件，不区分芯片。需确认 `MsprofCheckOpSwitch` 接口在各平台下的支持能力。

### 特性交叉分析

详见 [cross_feature_check.md](../../guidelines/cross_feature_check.md)

| 特性 | 是否有交叉影响 | 说明 |
|------|----------------|------|
| 内存管理 | 无 | 本功能不涉及内存分配 |
| 流分配 | 无 | 本功能不涉及流分配逻辑 |
| 异常 dump | 待确认 | `rtSetTaskTag` 是否与算子级 profiling 共用 |
| 模型缓存 | 无 | 本功能不涉及模型缓存 |

## 性能

### 执行性能

**影响评估**：

| 修改点 | 性能影响 | 评估 |
|--------|----------|------|
| `MsprofCheckOpSwitch` 调用 | 每次 launch/上报增加一次接口调用 | 需验证 msprof 接口性能（预期为轻量级内存查找） |
| 条件判断逻辑 | 新增 `IsEnabled(kScale)` 和 `MsprofCheckOpSwitch` 判断 | 预期影响在 ns 级别，需实际测量 |

**性能测试要求**：
- 验证 `MsprofCheckOpSwitch()` 单次调用耗时
- 验证 1000+ 算子模型下的 profiling 性能

## 接口设计

### 新增/修改接口描述

| 接口 | 类型 | 说明 |
|------|------|------|
| `PROF_OP_MASK` | 常量 | `constexpr uint64_t PROF_OP_MASK = 0x0000200000000ULL`（来源：CANN aprof_pub.h） |
| `ProfilingType::kScale` | 枚举 | 算子级 profiling 类型，值为 7 |
| `EnableScaleProfiling()` | 函数 | 使能算子级 profiling 开关 |

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 不涉及（内部接口） |
| 接口兼容 | 接口行为兼容性 | 不涉及（新增接口） |
| 接口约束 | 接口调用约束 | `MsprofCheckOpSwitch` 需在 profiling 使能时调用 |

## 软件设计

### 关键数据结构

```cpp
// 新增常量定义（来源：CANN aprof_pub.h）
constexpr uint64_t PROF_OP_MASK = 0x0000200000000ULL;

// 新增枚举值（在现有枚举中添加）
enum class ProfilingType {
  kCannHost = 0,
  kDevice = 1,
  kGeHost = 2,
  kTrainingTrace = 3,
  kTaskTime = 4,
  kMemory = 5,
  kCannHostL1 = 6,
  kScale = 7,  // 新增
  kNum,
  kAll = kNum
};
```

### 关键技术/算法

- **实时判断式**：直接调用 `MsprofCheckOpSwitch` 判断算子使能状态
- **双重检测**：先检测 `kScale` 全局开关，再检测具体 opType

### 流程设计

见上方数据流图。

### 对子模块的修改

| 模块 | 修改影响 | 是否需通知 MDE |
|------|----------|----------------|
| runtime/v1/common/profiling | 新增回调解析逻辑 | 否（内部修改） |
| runtime/v1/graph/load/model_manager | 新增上报过滤逻辑 | 否（内部修改） |
| runtime/v2/subscriber/profiler | 新增上报过滤逻辑 | 否（内部修改） |

### 错误处理

#### 系统错误

| 错误场景 | 处理方式 |
|----------|----------|
| `MsprofCheckOpSwitch` 调用失败 | 记录日志，继续执行（不影响正常流程） |

#### 接口错误

不涉及新增对外接口。

## 安全检查

### 编码检查项

| 检查项 | 是否涉及 |
|--------|----------|
| 资源生命周期管理 | 不涉及 |
| 创建新线程 | 不涉及 |

## 兼容性检查

| 检查项 | 说明 |
|--------|------|
| 老 OM 在新版本执行 | 不涉及 OM 格式变更 |
| 新 OM 在老版本执行 | 不涉及 OM 格式变更 |
| API 兼容性 | 新增内部接口，不影响对外 API |

## DT 设计

### 测试边界

| 边界项 | 说明 |
|--------|------|
| 测试入口 | `ProfStartProfiling()`、`ReportTaskTimeL1Info()`、`DoProfByNodeId()` |
| 测试出口 | 验证上报的 taskinfo 是否只包含使能算子 |
| 打桩模块 | `MsprofCheckOpSwitch` 返回值可 mock |

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | `PROF_OP_MASK` 解析 | 设置回调，验证状态存储 | UT |
| 功能 | 算子级过滤（V1） | 开启 kScale + 特定 opType，验证上报数据 | ST |
| 功能 | 算子级过滤（V2） | 同上，V2 执行模式 | ST |
| 性能 | `MsprofCheckOpSwitch` 调用耗时 | 测量单次调用时间 | ST |
| 性能 | 大规模算子场景 | 1000+ 算子模型 profiling 性能 | ST |
| E2E | msprof 工具验证 | 使用 msprof 采集，验证数据完整性 | ST |

### 测试框架设计

现有测试框架满足要求，无需新增测试框架。

## 验收标准

| 标准 | 说明 |
|------|------|
| 功能实现 | V1 + V2 算子级 profiling 功能正确 |
| UT 通过 | 新增 UT 用例全部通过 |
| ST 通过 | 系统测试用例全部通过 |
| 性能测试通过 | `MsprofCheckOpSwitch` 调用性能开销在可接受范围内（< 100ns） |
| E2E 验证通过 | msprof 工具采集数据正确，只包含使能算子的 taskinfo |
| Launch 层设计确认 | 与 runtime/msprof 团队确认 Launch 阶段 prof tag 配置方式 |