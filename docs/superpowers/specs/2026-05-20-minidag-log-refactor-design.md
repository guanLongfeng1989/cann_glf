# 简介

## 目的

本文档描述 minidag 日志模块重构的设计方案。目标读者为 GE 开发团队成员，包括编译器开发和测试人员。

## 范围

本文档涵盖：
- minidag 日志系统从自定义实现迁移到 CANN 标准 `dlog_pub.h` API 的设计方案
- 涉及文件修改、环境变量控制、测试用例调整

本文档不涵盖：
- minidag 其他模块的设计（如流分配算法、图结构等）
- GE 主流程日志系统的修改

# 总体概述

## 软件概述

### 项目介绍

minidag 是 GE 图编译流程中的子模块，负责流分配算法的实现。当前使用自定义日志系统（`DagLogger` 类），需要重构为 CANN 标准日志系统，以保持与 GE 及其他 CANN 组件的一致性。

### 产品环境介绍

minidag 作为 GE 编译器的一部分，与以下模块交互：
- `DAGAdapter`：GE ComputeGraph 与 minidag DAGGraph 的转换适配层
- `MiniDAGStreamPass`：CustomPass 注册的流分配 Pass
- `CvStreamMerger`：CV 流合并算法模块

## 软件功能

重构后日志系统将：
1. 复用 GE 模块 ID（45），使用 `dlog_debug/info/warn/error` 宏输出日志
2. 保持 `MINIDAG_LOG_DEBUG/INFO/WARN/ERROR` 宏命名不变，现有调用无需修改
3. 遵循 CANN 标准环境变量控制（ASCEND_GLOBAL_LOG_LEVEL 等）
4. 输出格式与 ge_log.h 一致（tid + 函数名）

## 设计约束

- **命名约束**：宏命名保持 `MINIDAG_LOG_xxx`，便于区分 minidag 与其他 GE 组件日志
- **模块 ID 约束**：复用 GE 模块 ID（45），不新增独立模块 ID
- **环境变量约束**：废弃 MINIDAG_LOG_LEVEL/MINIDAG_LOG_FILE，改用 CANN 标准环境变量

## 假设和依赖关系

- 依赖 `dlog_pub.h` 及底层 slog 日志库
- 依赖 GE 编译环境中已有的日志基础设施

# minidag 日志重构需求分析&设计

## 整体介绍

将 minidag 自定义日志系统替换为 CANN 标准 dlog API，实现：
- 删除 DagLogger 类及 dag_log.cc 实现文件
- 使用 dlog_xxx 宏直接输出
- 统一日志控制方式

## 功能需求

### 日志输出功能

1. 介绍
   - 使用 `dlog_debug/info/warn/error` 宏输出日志
   - 格式与 ge_log.h 一致：`[tid:xxx][FuncName] user message`

2. 输入
   - 用户通过 `MINIDAG_LOG_xxx(fmt, ...)` 宏调用
   - fmt 参数为格式化字符串，支持可变参数

3. 处理
   - 宏内部调用 `dlog_xxx(moduleId, fmt, tid, func, ...)`
   - 底层 dlog 库根据环境变量决定是否输出

4. 输出
   - 默认输出到 `/usr/local/Ascend/log/ge/` 目录
   - 可通过 `ASCEND_SLOG_PRINT_TO_STDOUT=1` 输出到 stdout

### 日志级别控制功能

1. 介绍
   - 通过 CANN 标准环境变量控制日志级别

2. 输入
   - 环境变量：
     - `ASCEND_GLOBAL_LOG_LEVEL`：全局级别（0=debug, 1=info, 2=warn, 3=error）
     - `ASCEND_MODULE_LOG_LEVEL`：模块级别（如 `GE:0`）
     - `ASCEND_SLOG_PRINT_TO_STDOUT`：是否输出到 stdout

3. 处理
   - 底层 dlog 库解析环境变量，通过 `CheckLogLevel(moduleId, level)` 判断是否输出

4. 输出
   - 根据级别过滤后的日志内容

## 非功能需求

### 可维护性

- 代码精简，删除 DagLogger 类实现（约 100 行）
- 与 CANN 其他组件一致，降低维护成本

### 可测试性

- 保留宏基本功能测试
- 删除环境变量相关测试（改由 slog 库统一测试）

### 可移植性

- 无平台差异，dlog API 跨平台统一

### 特性交叉分析

详见 [cross_feature_check.md](../../guidelines/cross_feature_check.md)

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 不适用 | 日志系统不影响编译流程逻辑 |
| 动态 Shape | 不适用 | 日志系统不影响动态 shape 处理 |
| 动态 Shape 静态子图（图拆分） | 不适用 | 日志系统不涉及跨 v2/v1 边界数据传递 |
| 离线场景（atc 编译） | 不适用 | 日志系统不影响 OM 产物结构 |
| 在线场景（框架适配） | 不适用 | 日志系统不影响 session 级别编译执行流程 |

## 性能

### 模型编译时长

无影响。日志宏在编译阶段仅做级别判断，不涉及耗时操作。

### OM 大小和加载占用内存

无影响。日志系统为编译态组件，不进入 OM 产物。

### 执行性能

无影响。日志系统仅用于编译阶段调试。

## 接口设计

### 新增/修改接口描述

修改 `dag_log.h` 中的宏定义：

```cpp
// 修改前
#define MINIDAG_LOG_INFO(fmt, ...)                                            \
  do {                                                                        \
    auto& logger = minidag::DagLogger::GetInstance();                         \
    if (logger.IsEnabled(minidag::DagLogLevel::INFO)) {                       \
      logger.Log(minidag::DagLogLevel::INFO, __FILE__, __LINE__,              \
                 __FUNCTION__, fmt, ##__VA_ARGS__);                           \
    }                                                                         \
  } while (0)

// 修改后
#define MINIDAG_LOG_INFO(fmt, ...)                                            \
  dlog_info(minidag::kModuleId, "%lu %s:" fmt, minidag::GetTid(),             \
            __FUNCTION__, ##__VA_ARGS__)
```

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
|------------|--------------|--------------|
| **接口说明** | 接口是否需要评审 | 不涉及（内部宏，无外部调用方） |
| **接口兼容** | 宏命名不变，调用方无需修改 | 不涉及 |
| **接口约束** | 无新增约束 | 不涉及 |

## 软件设计

### 关键数据结构

无新增数据结构。删除 `DagLogLevel` 枚举和 `DagLogger` 类。

### 关键技术/算法

- 使用 `dlog_xxx` 宏替代自定义日志实现
- 使用 `thread_local` 存储线程 ID（GetTid）

### 流程设计

```cpp
// dag_log.h 新实现
#include "dlog_pub.h"
#include <sys/syscall.h>
#include <unistd.h>

namespace minidag {
inline uint64_t GetTid() {
    thread_local static uint64_t tid = static_cast<uint64_t>(syscall(__NR_gettid));
    return tid;
}
constexpr int32_t kModuleId = static_cast<int32_t>(GE);  // 复用 GE=45
}

#define MINIDAG_LOG_DEBUG(fmt, ...) \
    dlog_debug(minidag::kModuleId, "%lu %s:" fmt, minidag::GetTid(), __FUNCTION__, ##__VA_ARGS__)
#define MINIDAG_LOG_INFO(fmt, ...) \
    dlog_info(minidag::kModuleId, "%lu %s:" fmt, minidag::GetTid(), __FUNCTION__, ##__VA_ARGS__)
#define MINIDAG_LOG_WARN(fmt, ...) \
    dlog_warn(minidag::kModuleId, "%lu %s:" fmt, minidag::GetTid(), __FUNCTION__, ##__VA_ARGS__)
#define MINIDAG_LOG_ERROR(fmt, ...) \
    dlog_error(minidag::kModuleId, "%lu %s:" fmt, minidag::GetTid(), __FUNCTION__, ##__VA_ARGS__)
```

### 对子模块的修改

| 文件 | 操作 | 说明 |
|------|------|------|
| `compiler/graph/build/dag/dag_log.h` | 修改 | 替换宏实现，删除 DagLogger 类 |
| `compiler/graph/build/dag/dag_log.cc` | 删除 | 宏实现无需 .cc 文件 |
| `tests/ge/ut/ge/graph/build/dag/dag_log_test.cc` | 修改 | 删除环境变量相关测试 |
| `build.sh` 或 CMake 配置 | 修改 | 移除 dag_log.cc 编译 |

### 错误处理

#### 系统错误

无新增系统错误处理。dlog 库统一处理底层错误。

#### 接口错误

无新增错误码。日志输出失败由 dlog 库内部处理。

## 安全检查

### 编码检查项

| **检查项** | **是否涉及** |
|------------|--------------|
| 是否涉及资源生命周期管理 | 不涉及（无线程池、内存池等） |
| 是否创建新线程 | 不涉及 |

## 兼容性检查

- **调用方兼容**：宏命名不变，现有代码无需修改
- **环境变量兼容**：废弃 MINIDAG_LOG_LEVEL/MINIDAG_LOG_FILE，需更新文档说明新控制方式
- **OM 兼容**：不涉及 OM 产物

## DT 设计

### 测试边界

- **测试入口**：`MINIDAG_LOG_xxx` 宏调用
- **测试出口**：验证宏可编译运行
- **打桩模块**：无（dlog 为真实调用）

### 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
|--------------|----------------|--------------|--------------|
| **功能** | 宏基本功能 | 调用宏验证输出 | UT |
| **功能** | 环境变量控制 | 设置 ASCEND_GLOBAL_LOG_LEVEL 验证级别过滤 | UT |
| **兼容** | 现有调用兼容 | 运行现有 minidag 测试验证日志输出 | UT/ST |

### 测试框架设计

当前 UT 测试框架满足要求，无需新增测试类。

删除测试用例：
- `DagLoggerTest::DefaultLevel`
- `DagLoggerTest::LogLevelEnumValues`
- `DagLoggerTest::IsEnabledComparison`
- `DagLoggerTest::LogFileOutput`
- `DagLoggerTest::FallbackToStdout`
- `DagLoggerTest::ResetInMainProcess`
- 所有涉及 `logger.Reset()` / `MINIDAG_LOG_LEVEL` / `MINIDAG_LOG_FILE` 的测试

保留测试用例：
- `MacroBasic`：验证宏可编译运行
- `LogFormatBasic`：改为验证宏调用

## 验收标准

1. dag_log.h 使用 dlog API 实现
2. dag_log.cc 文件删除
3. 所有现有 minidag 代码无需修改调用方式
4. UT 测试通过（删除环境变量相关测试）
5. 日志输出格式与 ge_log.h 一致
6. 日志级别通过 ASCEND_GLOBAL_LOG_LEVEL 控制

---

### 设计文档检查结果

- [x] 跨特性交叉影响：已按 cross_feature_check.md 逐场景分析，日志系统为编译态调试组件，不影响静态/动态 shape、离线/在线场景、OM 产物结构
- [x] 关键特性设计原则：不涉及 runtime/memory 等关键约束目录，无需加载额外架构文档