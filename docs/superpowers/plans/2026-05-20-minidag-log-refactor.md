# minidag 日志模块重构实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 minidag 自定义日志系统替换为 CANN 标准 dlog API，保持宏命名不变

**Architecture:** 删除 DagLogger 类实现，直接使用 dlog_pub.h 宏，复用 GE 模块 ID（45），输出格式与 ge_log.h 一致

**Tech Stack:** CANN dlog_pub.h API、thread_local、syscall(__NR_gettid)

---

## File Structure

| 文件 | 操作 | 责任 |
|------|------|------|
| `compiler/graph/build/dag/dag_log.h` | 修改 | 替换 DagLogger 类为 dlog 宏 + GetTid 辅助函数 |
| `compiler/graph/build/dag/dag_log.cc` | 删除 | 宏实现无需 .cc 文件 |
| `compiler/CMakeLists.txt` | 修改 | 移除 dag_log.cc 编译项 |
| `tests/ge/ut/ge/graph/build/dag/dag_log_test.cc` | 修改 | 删除环境变量相关测试，保留宏测试 |

---

### Task 1: 修改 dag_log.h - 替换为 dlog API

**Files:**
- Modify: `compiler/graph/build/dag/dag_log.h` (全部重写)

- [ ] **Step 1: 重写 dag_log.h 头文件**

删除 DagLogger 类，替换为 dlog 宏：

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_DAG_MINIDAG_DAG_LOG_H_
#define GE_GRAPH_BUILD_DAG_MINIDAG_DAG_LOG_H_

#include <cstdint>
#include "dlog_pub.h"

#ifdef __GNUC__
#include <unistd.h>
#include <sys/syscall.h>
#endif

namespace minidag {

inline uint64_t GetTid() {
#ifdef __GNUC__
    thread_local static uint64_t tid = static_cast<uint64_t>(syscall(__NR_gettid));
    return tid;
#else
    return 0U;
#endif
}

constexpr int32_t kModuleId = static_cast<int32_t>(GE);

}  // namespace minidag

#define MINIDAG_LOG_DEBUG(fmt, ...) \
    dlog_debug(minidag::kModuleId, "%" PRIu64 " %s:" fmt, minidag::GetTid(), __FUNCTION__, ##__VA_ARGS__)

#define MINIDAG_LOG_INFO(fmt, ...) \
    dlog_info(minidag::kModuleId, "%" PRIu64 " %s:" fmt, minidag::GetTid(), __FUNCTION__, ##__VA_ARGS__)

#define MINIDAG_LOG_WARN(fmt, ...) \
    dlog_warn(minidag::kModuleId, "%" PRIu64 " %s:" fmt, minidag::GetTid(), __FUNCTION__, ##__VA_ARGS__)

#define MINIDAG_LOG_ERROR(fmt, ...) \
    dlog_error(minidag::kModuleId, "%" PRIu64 " %s:" fmt, minidag::GetTid(), __FUNCTION__, ##__VA_ARGS__)

#endif  // GE_GRAPH_BUILD_DAG_MINIDAG_DAG_LOG_H_
```

- [ ] **Step 2: 验证头文件编译**

检查修改后的头文件语法正确：
```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079 && grep -l "dag_log.h" compiler/graph/build/dag/*.cc | head -5
```
确认头文件被正确引用。

---

### Task 2: 删除 dag_log.cc 文件

**Files:**
- Delete: `compiler/graph/build/dag/dag_log.cc`

- [ ] **Step 1: 删除 dag_log.cc 文件**

```bash
rm /mnt/workspace/gitCode/lihuachao/ge_9079/compiler/graph/build/dag/dag_log.cc
```

- [ ] **Step 2: 确认文件已删除**

```bash
ls /mnt/workspace/gitCode/lihuachao/ge_9079/compiler/graph/build/dag/dag_log.cc
```
Expected: `No such file or directory`

---

### Task 3: 修改 compiler/CMakeLists.txt - 移除 dag_log.cc 编译项

**Files:**
- Modify: `compiler/CMakeLists.txt:123` (删除一行)

- [ ] **Step 1: 移除 dag_log.cc 编译项**

从 `compiler/CMakeLists.txt` 第 123 行删除 `"graph/build/dag/dag_log.cc"` 行：

```diff
     "graph/build/dag/dag_graph.cc"
     "graph/build/dag/dag_stream_allocator.cc"
     "graph/build/dag/dag_cv_stream_merger.cc"
-    "graph/build/dag/dag_log.cc"
     "graph/build/stream/dag_adapter.cc"
     "graph/build/stream/dag_stream_allocator_pass.cc"
```

- [ ] **Step 2: 验证 CMakeLists.txt 修改**

```bash
grep "dag_log.cc" /mnt/workspace/gitCode/lihuachao/ge_9079/compiler/CMakeLists.txt
```
Expected: 无输出（dag_log.cc 已移除）

---

### Task 4: 修改测试文件 - 删除环境变量相关测试

**Files:**
- Modify: `tests/ge/ut/ge/graph/build/dag/dag_log_test.cc` (大范围删除)

- [ ] **Step 1: 重写测试文件 - 仅保留宏测试**

删除所有 DagLogger 类相关测试，仅保留宏编译验证测试：

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "graph/build/dag/dag_log.h"

namespace minidag {

class MinidagLogTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

/**
 * 场景 1: 日志宏编译验证
 * 验证 MINIDAG_LOG_xxx 宏可正常编译调用
 */
TEST_F(MinidagLogTest, MacroBasic) {
  MINIDAG_LOG_INFO("Info log test");
  MINIDAG_LOG_WARN("Warn log test");
  MINIDAG_LOG_ERROR("Error log test");
  MINIDAG_LOG_DEBUG("Debug log test - output depends on ASCEND_GLOBAL_LOG_LEVEL");
  SUCCEED();
}

/**
 * 场景 2: 日志宏格式化参数验证
 * 验证宏支持可变参数格式化
 */
TEST_F(MinidagLogTest, MacroFormatArguments) {
  MINIDAG_LOG_INFO("Value: %d, String: %s", 42, "test");
  MINIDAG_LOG_WARN("Float: %.2f, Hex: 0x%x", 3.14, 255);
  MINIDAG_LOG_ERROR("Error code: %d, Message: %s", -1, "failed");
  SUCCEED();
}

/**
 * 场景 3: GetTid 辅助函数验证
 * 验证 GetTid 返回有效线程 ID
 */
TEST_F(MinidagLogTest, GetTidValid) {
  uint64_t tid = GetTid();
  EXPECT_GT(tid, 0U);
}

/**
 * 场景 4: kModuleId 验证
 * 验证模块 ID 为 GE（45）
 */
TEST_F(MinidagLogTest, ModuleIdIsGE) {
  EXPECT_EQ(kModuleId, static_cast<int32_t>(GE));
}

}  // namespace minidag
```

- [ ] **Step 2: 确认测试文件修改正确**

```bash
grep -E "DagLogger|MINIDAG_LOG_LEVEL|MINIDAG_LOG_FILE" /mnt/workspace/gitCode/lihuachao/ge_9079/tests/ge/ut/ge/graph/build/dag/dag_log_test.cc
```
Expected: 无输出（旧 API 已移除）

---

### Task 5: 编译验证 - 确保修改编译通过

**Files:**
- 无文件修改，仅编译验证

- [ ] **Step 1: 编译 ge_compiler 目标**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079 && bash build.sh --ge_compiler -j8
```
Expected: 编译成功，无 dag_log.cc 相关错误

- [ ] **Step 2: 编译 ge_executor 目标（如依赖 dag 模块）**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079 && bash build.sh --ge_executor -j8
```
Expected: 编译成功

---

### Task 6: 运行 UT 测试 - 验证修改正确

**Files:**
- 无文件修改，仅测试验证

- [ ] **Step 1: 运行 dag_log_test UT 测试**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079 && bash build.sh --ge_compiler -j8 && ./output/ge/lib64/libge_compiler.so
```

或使用 UT 测试框架（具体命令根据项目实际测试框架）：
```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/build_ut && ctest -R dag_log -V
```
Expected: 4 个测试全部通过（MacroBasic、MacroFormatArguments、GetTidValid、ModuleIdIsGE）

- [ ] **Step 2: 运行完整 minidag 相关 UT 测试**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/build_ut && ctest -R dag -V
```
Expected: 所有 dag 相关测试通过，日志宏调用正常工作

---

### Task 7: 提交修改

**Files:**
- 无文件修改，仅 git 操作

- [ ] **Step 1: 检查修改状态**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079 && git status
```
Expected: 
- `dag_log.h` modified
- `dag_log.cc` deleted
- `compiler/CMakeLists.txt` modified
- `dag_log_test.cc` modified

- [ ] **Step 2: 添加修改文件**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079 && git add compiler/graph/build/dag/dag_log.h compiler/graph/build/dag/dag_log.cc compiler/CMakeLists.txt tests/ge/ut/ge/graph/build/dag/dag_log_test.cc
```

- [ ] **Step 3: 提交修改**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079 && git commit -m "refactor(minidag): replace custom DagLogger with CANN dlog API

- Delete DagLogger class and dag_log.cc implementation
- Replace MINIDAG_LOG_xxx macros with dlog_pub.h API calls
- Reuse GE module ID (45) for log level control
- Output format matches ge_log.h: tid + function name
- Environment variables: ASCEND_GLOBAL_LOG_LEVEL/ASCEND_MODULE_LOG_LEVEL
- Remove MINIDAG_LOG_LEVEL/MINIDAG_LOG_FILE custom env vars
- Simplify test cases to macro compilation verification"
```

---

## Self-Review

**1. Spec coverage:**
- [x] dag_log.h 使用 dlog API 实现 → Task 1
- [x] dag_log.cc 文件删除 → Task 2
- [x] CMakeLists.txt 移除编译项 → Task 3
- [x] 现有调用无需修改 → 宏命名不变（MINIDAG_LOG_xxx）
- [x] UT 测试通过 → Task 6
- [x] 日志格式与 ge_log.h 一致 → Task 1 使用 `%" PRIu64 " %s:" fmt`
- [x] 日志级别通过 ASCEND_GLOBAL_LOG_LEVEL 控制 → dlog API 自动处理

**2. Placeholder scan:**
- 无 TBD/TODO/未完成章节
- 无 "implement later" 等占位符
- 所有代码完整提供

**3. Type consistency:**
- `minidag::GetTid()` 返回 `uint64_t`，与 ge_log.h 一致
- `minidag::kModuleId` 类型 `int32_t`，与 dlog API 参数类型一致
- 宏格式 `"%" PRIu64` 与 `uint64_t` 类型匹配

---

## Execution Handoff

**Plan complete and saved to `docs/superpowers/plans/2026-05-20-minidag-log-refactor.md`. Two execution options:**

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?"