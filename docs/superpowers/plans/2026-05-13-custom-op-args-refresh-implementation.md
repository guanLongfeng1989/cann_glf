# Custom Op Args Refresh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现自定义算子地址刷新特性的 VaPoolManager重构、KernelLauncher体系、AdditionalInputIndex变更、CustomTaskInfo重构等核心模块

**Architecture:** 
- KernelLauncher基类封装Launch行为，派生类SinkOpKernelLauncher委托执行CustomTaskInfo::DoLaunchKernel
- AdditionalInputIndex简化：删除kLaunchSelfPtr/kLaunchFuncPtr，合并Mode B placeholder为ArgsMemoryInfo
- VaPoolManager职责单一化：删除H2D职责，Allocate返回Status+AllocationResult

**Tech Stack:** C++、gtest、aclrt API（aclrtLaunchKernelWithConfig、aclrtReserveMemAddress）

---

## 文件结构

### 新增文件
| 文件路径 | 职责 |
|----------|------|
| `inc/graph_metadef/external/exe_graph/runtime/kernel_launcher.h` | KernelLauncher基类接口、Placement枚举、KernelArgs结构体、ArgsMemoryInfo结构体 |
| `inc/graph_metadef/external/exe_graph/runtime/custom_kernel_launcher.h` | SinkOpKernelLauncher派生类头文件 |
| `graph_metadef/exe_graph/runtime/custom_kernel_launcher.cc` | SinkOpKernelLauncher派生类实现 |
| `tests/ut/graph_metadef/kernel_launcher_unittest.cc` | KernelLauncher体系UT测试 |

### 修改文件
| 文件路径 | 修改内容 |
|----------|----------|
| `runtime/v1/graph/load/model_manager/va_pool_manager.h` | Init删除built_in_total_len、Allocate返回Status、新增size字段、segment_index改为segment_id、删除旧接口 |
| `runtime/v1/graph/load/model_manager/va_pool_manager.cc` | 对应实现修改 |
| `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h` | AdditionalInputIndex变更、删除LaunchKernelFunc、LaunchKernel添加stream参数 |
| `graph_metadef/exe_graph/runtime/eager_op_execution_context.cc` | LaunchKernel实现简化、调用launcher->Launch |
| `inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h` | 便捷接口从ArgsMemoryInfo获取 |
| `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h` | 新增kernel_launcher_、args_memory_info_、DoLaunchKernel、segment_id_ |
| `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc` | Distribute构造KernelLauncher、DoLaunchKernel实现、UpdateHostArgs适配 |
| `runtime/v1/graph/load/model_manager/model_args_manager.cc` | UpdateForExecute适配、args_table_segment_id逻辑 |
| `runtime/v1/graph/load/model_manager/davinci_model.cc` | VaPoolManager::Init调用修改、args_table_segment_id获取 |

---

## Phase 1: 基础设施（P0优先级）

### Task 1: 创建 KernelLauncher 基类和数据结构

**Files:**
- Create: `inc/graph_metadef/external/exe_graph/runtime/kernel_launcher.h`

- [ ] **Step 1: 创建 kernel_launcher.h 文件，定义核心数据结构**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_INC_EXE_GRAPH_RUNTIME_KERNEL_LAUNCHER_H_
#define METADEF_INC_EXE_GRAPH_RUNTIME_KERNEL_LAUNCHER_H_

#include <cstddef>
#include "graph/ge_error_codes.h"

namespace gert {
using aclrtFuncHandle = void *;
using rtStream = void *;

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

struct ArgsMemoryInfo {
  void *host_addr;
  size_t args_size;
  void *device_addr;
};

class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;

  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                                  const void *args_buffer, size_t args_size,
                                  rtStream stream) = 0;
};

}  // namespace gert

#endif  // METADEF_INC_EXE_GRAPH_RUNTIME_KERNEL_LAUNCHER_H_
```

- [ ] **Step 2: Commit 基类文件**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/kernel_launcher.h
git commit -m "feat: add KernelLauncher base class and data structures (Placement, KernelArgs, ArgsMemoryInfo)"
```

---

### Task 2: 创建 SinkOpKernelLauncher 派生类

**Files:**
- Create: `inc/graph_metadef/external/exe_graph/runtime/custom_kernel_launcher.h`
- Create: `graph_metadef/exe_graph/runtime/custom_kernel_launcher.cc`

- [ ] **Step 1: 创建 custom_kernel_launcher.h 头文件**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef METADEF_INC_EXE_GRAPH_RUNTIME_CUSTOM_KERNEL_LAUNCHER_H_
#define METADEF_INC_EXE_GRAPH_RUNTIME_CUSTOM_KERNEL_LAUNCHER_H_

#include "exe_graph/runtime/kernel_launcher.h"

namespace ge {
class CustomTaskInfo;

class SinkOpKernelLauncher : public gert::KernelLauncher {
 public:
  explicit SinkOpKernelLauncher(CustomTaskInfo *task_info);
  ~SinkOpKernelLauncher() override = default;

  ge::graphStatus Launch(gert::aclrtFuncHandle func, uint32_t block_dim,
                          const void *args_buffer, size_t args_size,
                          gert::rtStream stream) override;

 private:
  CustomTaskInfo *task_info_;
};

}  // namespace ge

#endif  // METADEF_INC_EXE_GRAPH_RUNTIME_CUSTOM_KERNEL_LAUNCHER_H_
```

- [ ] **Step 2: 创建 custom_kernel_launcher.cc 实现文件**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "exe_graph/runtime/custom_kernel_launcher.h"
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "framework/common/ge_inner_error_codes.h"

namespace ge {

SinkOpKernelLauncher::SinkOpKernelLauncher(CustomTaskInfo *task_info)
    : task_info_(task_info) {}

ge::graphStatus SinkOpKernelLauncher::Launch(gert::aclrtFuncHandle func,
                                               uint32_t block_dim,
                                               const void *args_buffer,
                                               size_t args_size,
                                               gert::rtStream stream) {
  GE_ASSERT_NOTNULL(task_info_);
  return task_info_->DoLaunchKernel(func, block_dim, args_buffer, args_size, stream);
}

}  // namespace ge
```

- [ ] **Step 3: Commit SinkOpKernelLauncher**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/custom_kernel_launcher.h \
        graph_metadef/exe_graph/runtime/custom_kernel_launcher.cc
git commit -m "feat: add SinkOpKernelLauncher derived class"
```

---

### Task 3: 修改 AdditionalInputIndex 枚举

**Files:**
- Modify: `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h:132-140`

- [ ] **Step 1: 修改 AdditionalInputIndex 枚举，删除旧索引，新增新索引**

修改内容：
```cpp
enum class AdditionalInputIndex : uint32_t {
  kDeviceAllocator = 0,
  kStream,
  kKernelLauncher,   // 新增：替代 kLaunchSelfPtr + kLaunchFuncPtr
  kArgsMemoryInfo    // 新增：Mode B placeholder（合并 kHostArgsBuffer/kHostArgsSize/kDeviceArgs）
};
```

删除：
```cpp
// 删除以下枚举值
kLaunchSelfPtr,
kLaunchFuncPtr,
kHostArgsBuffer,
kHostArgsSize,
kDeviceArgs
```

- [ ] **Step 2: 删除 LaunchKernelFunc typedef**

删除内容：
```cpp
// 删除以下typedef
using LaunchKernelFunc = ge::graphStatus (*)(void *self_ptr, aclrtFuncHandle func,
                                               uint32_t block_dim, void *host_buf,
                                               size_t args_size, rtStream stream);
```

- [ ] **Step 3: Commit AdditionalInputIndex变更**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h
git commit -m "feat: refactor AdditionalInputIndex - delete old indexes, add kKernelLauncher and kArgsMemoryInfo"
```

---

### Task 4: 修改 EagerOpExecutionContext LaunchKernel 接口

**Files:**
- Modify: `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h:117-130`
- Modify: `graph_metadef/exe_graph/runtime/eager_op_execution_context.cc`

- [ ] **Step 1: 修改 LaunchKernel 接口签名，添加 stream 参数**

修改内容：
```cpp
// Mode A: Launch with args buffer
ge::graphStatus LaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                              const void *args_buffer, size_t args_size,
                              rtStream stream);
```

删除旧签名：
```cpp
// 删除以下旧签名
ge::graphStatus LaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                              void *host_buf, size_t args_size);
```

- [ ] **Step 2: 修改 LaunchKernel 实现，调用 launcher->Launch**

修改 `eager_op_execution_context.cc`：
```cpp
ge::graphStatus EagerOpExecutionContext::LaunchKernel(aclrtFuncHandle func,
                                                         uint32_t block_dim,
                                                         const void *args_buffer,
                                                         size_t args_size,
                                                         rtStream stream) {
  auto additional_start_index = GetAdditionalInputStartIndex();
  GE_ASSERT_TRUE(additional_start_index >= 0);

  auto *launcher = GetInputValue<KernelLauncher*>(
      additional_start_index + static_cast<int64_t>(AdditionalInputIndex::kKernelLauncher));
  GE_ASSERT_NOTNULL(launcher);

  GE_ASSERT_NOTNULL(args_buffer);
  GE_ASSERT_TRUE(args_size > 0U);

  return launcher->Launch(func, block_dim, args_buffer, args_size, stream);
}
```

删除旧实现中的静态回调逻辑。

- [ ] **Step 3: Commit LaunchKernel实现简化**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h \
        graph_metadef/exe_graph/runtime/eager_op_execution_context.cc
git commit -m "feat: simplify LaunchKernel - add stream param, call launcher->Launch"
```

---

### Task 5: 修改 CustomTaskInfo 新增成员和方法

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h`
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc`

- [ ] **Step 1: 新增成员变量**

在 `custom_task_info.h` private 区域新增：
```cpp
// 新增成员
std::unique_ptr<gert::KernelLauncher> kernel_launcher_;
gert::ArgsMemoryInfo args_memory_info_;
```

修改：
```cpp
// segment_index_ 改为 segment_id_
uint32_t segment_id_ = 0;
```

- [ ] **Step 2: 新增 DoLaunchKernel 非静态方法声明**

在 `custom_task_info.h` public 区域新增：
```cpp
// 新增 DoLaunchKernel 非静态方法
ge::graphStatus DoLaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                                const void *args_buffer, size_t args_size,
                                rtStream stream);
```

删除：
```cpp
// 删除静态 LaunchKernel 方法
static ge::graphStatus LaunchKernel(void *self_ptr, aclrtFuncHandle func,
                                     uint32_t block_dim, void *host_buf,
                                     size_t args_size, rtStream stream);
```

- [ ] **Step 3: 实现 DoLaunchKernel**

在 `custom_task_info.cc` 新增：
```cpp
ge::graphStatus CustomTaskInfo::DoLaunchKernel(aclrtFuncHandle func,
                                                 uint32_t block_dim,
                                                 const void *args_buffer,
                                                 size_t args_size,
                                                 rtStream stream) {
  GE_ASSERT_NOTNULL(davinci_model_);
  GE_ASSERT_NOTNULL(args_buffer);
  GE_ASSERT_TRUE(args_size > 0U);

  auto &va_pool = davinci_model_->GetVaPoolManager();
  VaPoolManager::AllocationResult result;
  Status st = va_pool.Allocate(args_size, result);
  if (st != SUCCESS) {
    return static_cast<ge::graphStatus>(st);
  }

  host_args_addr_ = reinterpret_cast<uint64_t>(result.host_addr);
  device_args_addr_ = reinterpret_cast<uint64_t>(result.va_ptr);
  segment_id_ = result.segment_id;
  args_size_ = result.size;

  std::memcpy(result.host_addr, args_buffer, args_size);

  // Mode B: 填充 args_memory_info_ 成员变量
  args_memory_info_.host_addr = result.host_addr;
  args_memory_info_.args_size = args_size;
  args_memory_info_.device_addr = result.va_ptr;

  // Mode B: 填充 placeholder（索引 3）
  if (args_update_op_ != nullptr) {
    auto* eager_context = reinterpret_cast<gert::EagerOpExecutionContext*>(eager_context_holder_.context_);
    if (eager_context != nullptr) {
      const auto compute_node_info = eager_context->GetComputeNodeInfo();
      if (compute_node_info != nullptr) {
        size_t additional_input_start = static_cast<size_t>(compute_node_info->GetInputsNum());
        auto* chain_args_info = eager_context_holder_.context_->MutableInput(additional_input_start + 3U);
        if (chain_args_info != nullptr) {
          chain_args_info->Set(&args_memory_info_, nullptr);
        }
      }
    }
  }

  // Launch kernel
  auto ret = aclrtLaunchKernelWithConfig(func, block_dim, result.va_ptr, args_size, nullptr, stream);
  if (ret != ACL_SUCCESS) {
    GELOGE(FAILED, "aclrtLaunchKernelWithConfig failed, ret=%d", ret);
    return ge::GRAPH_FAILED;
  }

  return ge::GRAPH_SUCCESS;
}
```

删除旧的静态 `LaunchKernel` 方法实现。

- [ ] **Step 4: Commit CustomTaskInfo新增成员和方法**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h \
        runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc
git commit -m "feat: add kernel_launcher_ and args_memory_info_ to CustomTaskInfo, add DoLaunchKernel"
```

---

### Task 6: 修改 CustomTaskInfo Distribute 流程

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc` Distribute方法

- [ ] **Step 1: 构造 KernelLauncher 并传递到 Context**

修改 Distribute 方法中的 AdditionalInput 构造：
```cpp
// 新增：构造 KernelLauncher
kernel_launcher_ = std::make_unique<SinkOpKernelLauncher>(this);

// 修改：AdditionalInput 构造（Mode B）
std::vector<void*> additional_inputs;
if (args_update_op != nullptr) {
  // Mode B: kKernelLauncher + ArgsMemoryInfo placeholder（索引 3）
  additional_inputs = {sink_only_allocator_.get(), stream_,
                       kernel_launcher_.get(),
                       nullptr};  // ArgsMemoryInfo placeholder
} else {
  // Mode A: kKernelLauncher only
  additional_inputs = {sink_only_allocator_.get(), stream_,
                       kernel_launcher_.get()};
}
```

删除旧的 AdditionalInput 构造（包含 kLaunchSelfPtr、kLaunchFuncPtr、kHostArgsBuffer 等）。

- [ ] **Step 2: Commit Distribute流程修改**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc
git commit -m "feat: modify Distribute to construct KernelLauncher and pass to Context"
```

---

## Phase 2: VaPoolManager重构（P1优先级）

### Task 7: 修改 VaPoolManager Init 参数

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/va_pool_manager.h:43-44`
- Modify: `runtime/v1/graph/load/model_manager/va_pool_manager.cc`

- [ ] **Step 1: 修改 Init 方法签名，删除 built_in_total_len 参数**

修改 `va_pool_manager.h`：
```cpp
Status Init(uint32_t device_id, size_t initial_pool_size = 16UL * 1024UL * 1024UL);
```

删除：
```cpp
// 删除 built_in_total_len 参数
Status Init(uint32_t device_id, size_t built_in_total_len,
            size_t initial_pool_size = 16UL * 1024UL * 1024UL);
```

- [ ] **Step 2: 修改 Init 实现**

修改 `va_pool_manager.cc` Init 方法，删除 built_in_total_len 相关逻辑。

- [ ] **Step 3: Commit VaPoolManager Init修改**

```bash
git add runtime/v1/graph/load/model_manager/va_pool_manager.h \
        runtime/v1/graph/load/model_manager/va_pool_manager.cc
git commit -m "feat: VaPoolManager Init - remove built_in_total_len parameter"
```

---

### Task 8: 修改 VaPoolManager Allocate 返回值

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/va_pool_manager.h:31-36`
- Modify: `runtime/v1/graph/load/model_manager/va_pool_manager.cc`

- [ ] **Step 1: 修改 AllocationResult 结构体**

修改 `va_pool_manager.h`：
```cpp
struct AllocationResult {
  void *va_ptr = nullptr;
  void *host_addr = nullptr;
  size_t size = 0;            // 新增：分配的实际大小
  uint32_t segment_id = 0;    // 改名：segment_index -> segment_id
};
```

删除：
```cpp
// 删除 status 字段
Status status = FAILED;
// 删除 segment_index
uint32_t segment_index = 0;
```

- [ ] **Step 2: 修改 Allocate 方法签名和返回**

修改 `va_pool_manager.h`：
```cpp
Status Allocate(size_t size, AllocationResult &result);
```

删除：
```cpp
// 删除旧签名
AllocationResult Allocate(size_t size);
```

修改 `va_pool_manager.cc` Allocate 实现：
```cpp
Status VaPoolManager::Allocate(size_t size, AllocationResult &result) {
  // ... 分配逻辑 ...
  result.va_ptr = va_base + va_used_offset;
  result.host_addr = host_args_ptr + host_used_offset;
  result.size = size;  // 新增：记录分配大小
  result.segment_id = segments_.size() - 1;  // 改名
  return SUCCESS;
}
```

- [ ] **Step 3: Commit VaPoolManager Allocate修改**

```bash
git add runtime/v1/graph/load/model_manager/va_pool_manager.h \
        runtime/v1/graph/load/model_manager/va_pool_manager.cc
git commit -m "feat: VaPoolManager Allocate - return Status, add size field, rename segment_id"
```

---

### Task 9: 删除 VaPoolManager 旧接口

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/va_pool_manager.h`
- Modify: `runtime/v1/graph/load/model_manager/va_pool_manager.cc`

- [ ] **Step 1: 删除旧接口声明**

删除 `va_pool_manager.h` 中的：
```cpp
// 删除以下接口
struct SegDefaultInfo {
  std::unique_ptr<uint8_t[]> host_args;
  uint64_t va_base;
};
SegDefaultInfo GetDefaultSegInfo();
size_t GetSegDefaultUsedOffset() const;
size_t GetBuiltInTotalLen() const;
bool HasCustomOp() const { return has_custom_op_; }
Status H2DExtendedSegments(void *stream, bool is_async_mode);
```

- [ ] **Step 2: 删除旧接口实现**

删除 `va_pool_manager.cc` 中对应的实现。

- [ ] **Step 3: 删除 built_in_total_len_ 成员**

删除 `va_pool_manager.h` 中的：
```cpp
size_t built_in_total_len_ = 0;
bool has_custom_op_ = false;
```

- [ ] **Step 4: Commit VaPoolManager删除旧接口**

```bash
git add runtime/v1/graph/load/model_manager/va_pool_manager.h \
        runtime/v1/graph/load/model_manager/va_pool_manager.cc
git commit -m "feat: VaPoolManager - delete GetDefaultSegInfo, GetBuiltInTotalLen, H2DExtendedSegments, HasCustomOp"
```

---

## Phase 3: UpdateHostArgsContext适配（P1优先级）

### Task 10: 修改 UpdateHostArgsContext 便捷接口

**Files:**
- Modify: `inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h:68-105`

- [ ] **Step 1: 修改 GetHostArgsBuffer 从 ArgsMemoryInfo 获取**

修改 `update_host_args_context.h`：
```cpp
inline void* GetHostArgsBuffer() const {
  auto additional_input_start = GetAdditionalInputStartIndex();
  if (additional_input_start < 0) {
    return nullptr;
  }
  auto *args_info = GetInputValue<ArgsMemoryInfo*>(
      static_cast<size_t>(additional_input_start) +
      static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
  return args_info != nullptr ? args_info->host_addr : nullptr;
}
```

- [ ] **Step 2: 修改 GetHostArgsSize 从 ArgsMemoryInfo 获取**

```cpp
inline size_t GetHostArgsSize() const {
  auto additional_input_start = GetAdditionalInputStartIndex();
  if (additional_input_start < 0) {
    return 0;
  }
  auto *args_info = GetInputValue<ArgsMemoryInfo*>(
      static_cast<size_t>(additional_input_start) +
      static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
  return args_info != nullptr ? args_info->args_size : 0;
}
```

- [ ] **Step 3: 修改 GetDeviceArgs 从 ArgsMemoryInfo 获取**

```cpp
inline void* GetDeviceArgs() const {
  auto additional_input_start = GetAdditionalInputStartIndex();
  if (additional_input_start < 0) {
    return nullptr;
  }
  auto *args_info = GetInputValue<ArgsMemoryInfo*>(
      static_cast<size_t>(additional_input_start) +
      static_cast<size_t>(AdditionalInputIndex::kArgsMemoryInfo));
  return args_info != nullptr ? args_info->device_addr : nullptr;
}
```

- [ ] **Step 4: Commit UpdateHostArgsContext适配**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h
git commit -m "feat: UpdateHostArgsContext - get fields from ArgsMemoryInfo instead of separate indexes"
```

---

## Phase 4: DavinciModel和ModelArgsManager适配（P1优先级）

### Task 11: 修改 DavinciModel VaPoolManager::Init 调用

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/davinci_model.cc`

- [ ] **Step 1: 修改 VaPoolManager::Init 调用，删除 built_in_total_len 参数**

找到 VaPoolManager::Init 调用位置，修改为：
```cpp
va_pool_manager_->Init(device_id, initial_pool_size);
```

删除 built_in_total_len 参数传递。

- [ ] **Step 2: 适配 Allocate 返回值**

找到所有 VaPoolManager::Allocate 调用位置，修改为：
```cpp
VaPoolManager::AllocationResult result;
Status st = va_pool_manager_->Allocate(size, result);
if (st != SUCCESS) {
  // error handling
}
// 使用 result.va_ptr, result.host_addr, result.size, result.segment_id
```

- [ ] **Step 3: Commit DavinciModel适配**

```bash
git add runtime/v1/graph/load/model_manager/davinci_model.cc
git commit -m "feat: DavinciModel - adapt VaPoolManager Init and Allocate changes"
```

---

## Phase 5: UT测试（P2优先级）

### Task 12: 新增 KernelLauncher UT 测试

**Files:**
- Create: `tests/ut/graph_metadef/kernel_launcher_unittest.cc`

- [ ] **Step 1: 编写 KernelLauncher UT 测试**

```cpp
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "exe_graph/runtime/kernel_launcher.h"
#include "exe_graph/runtime/custom_kernel_launcher.h"

using namespace ge;
using namespace gert;

class MockCustomTaskInfo {
 public:
  MOCK_METHOD(graphStatus, DoLaunchKernel, (aclrtFuncHandle, uint32_t, const void*, size_t, rtStream));
};

TEST(SinkOpKernelLauncherTest, Launch_Success) {
  MockCustomTaskInfo task_info;
  EXPECT_CALL(task_info, DoLaunchKernel(_, _, _, _, _))
      .WillOnce(Return(GRAPH_SUCCESS));

  SinkOpKernelLauncher launcher(&task_info);
  void *buf = malloc(1024);
  EXPECT_EQ(launcher.Launch(nullptr, 0, buf, 1024, nullptr), GRAPH_SUCCESS);
  free(buf);
}

TEST(ArgsMemoryInfoTest, FieldsCorrect) {
  ArgsMemoryInfo info;
  info.host_addr = reinterpret_cast<void*>(0x1000);
  info.args_size = 1024;
  info.device_addr = reinterpret_cast<void*>(0x2000);
  
  EXPECT_EQ(info.host_addr, reinterpret_cast<void*>(0x1000));
  EXPECT_EQ(info.args_size, 1024);
  EXPECT_EQ(info.device_addr, reinterpret_cast<void*>(0x2000));
}

TEST(KernelArgsTest, PlacementHost) {
  KernelArgs args;
  args.args_buf = malloc(512);
  args.args_size = 512;
  args.placement = kPlacementHost;
  
  EXPECT_EQ(args.placement, kPlacementHost);
  free(args.args_buf);
}
```

- [ ] **Step 2: 运行 UT 测试**

```bash
cd /home/yuht/workspace/gitcode/ge
bash build.sh --ge_executor
cd build_ut
ctest -R KernelLauncher -V
```

Expected: All tests PASS

- [ ] **Step 3: Commit UT测试**

```bash
git add tests/ut/graph_metadef/kernel_launcher_unittest.cc
git commit -m "test: add KernelLauncher UT tests"
```

---

### Task 13: 修改 VaPoolManager UT 测试

**Files:**
- Modify: `tests/ut/runtime/v1/graph/load/model_manager/va_pool_manager_unittest.cc`

- [ ] **Step 1: 修改 Init 测试，删除 built_in_total_len 参数**

```cpp
TEST(VaPoolManagerTest, Init_Success) {
  VaPoolManager mgr;
  EXPECT_EQ(mgr.Init(0, 4UL * 1024UL * 1024UL), SUCCESS);
}
```

- [ ] **Step 2: 修改 Allocate 测试，适配新返回值**

```cpp
TEST(VaPoolManagerTest, Allocate_ReturnsStatusAndResult) {
  VaPoolManager mgr;
  mgr.Init(0, 4UL * 1024UL * 1024UL);
  
  VaPoolManager::AllocationResult result;
  EXPECT_EQ(mgr.Allocate(1024, result), SUCCESS);
  EXPECT_NE(result.va_ptr, nullptr);
  EXPECT_NE(result.host_addr, nullptr);
  EXPECT_EQ(result.size, 1024);
  EXPECT_EQ(result.segment_id, 0);
}
```

- [ ] **Step 3: 运行 UT 测试**

```bash
cd build_ut
ctest -R VaPoolManager -V
```

Expected: All tests PASS

- [ ] **Step 4: Commit VaPoolManager UT修改**

```bash
git add tests/ut/runtime/v1/graph/load/model_manager/va_pool_manager_unittest.cc
git commit -m "test: update VaPoolManager UT for Init and Allocate changes"
```

---

## Phase 6: ST测试（P2优先级）

### Task 14: Mode A/B 端到端 ST 测试

**Files:**
- Create: `tests/st/custom_op_args_refresh_test.cc`

- [ ] **Step 1: 编写 Mode A ST 测试**

（具体ST测试代码由ST框架决定，此处为框架性描述）

- [ ] **Step 2: 编写 Mode B ST 测试**

- [ ] **Step 3: 运行 ST 测试**

```bash
cd build_st
ctest -R CustomOpArgsRefresh -V
```

Expected: All tests PASS

- [ ] **Step 4: Commit ST测试**

```bash
git add tests/st/custom_op_args_refresh_test.cc
git commit -m "test: add Mode A/B ST tests for custom op args refresh"
```

---

## 验收清单

| 验收项 | 验证方法 | 状态 |
|--------|----------|------|
| KernelLauncher基类编译通过 | `bash build.sh --ge_executor` 无编译错误 | 待验证 |
| SinkOpKernelLauncher编译通过 | `bash build.sh --ge_executor` 无编译错误 | 待验证 |
| AdditionalInputIndex变更生效 | UT测试验证新索引正确 | 待验证 |
| VaPoolManager Init参数变更 | UT测试验证无built_in_total_len | 待验证 |
| VaPoolManager Allocate返回值变更 | UT测试验证返回Status+Result | 待验证 |
| CustomTaskInfo新增成员和方法 | UT测试验证DoLaunchKernel调用 | 待验证 |
| Mode A算子执行正确 | ST测试端到端验证 | 待验证 |
| Mode B算子UpdateHostArgs触发 | ST测试验证算子回调 | 待验证 |
| placeholder填充正确 | UT测试验证ArgsMemoryInfo填充 | 待验证 |
| 老OM兼容性 | ST测试加载老版本模型 | 待验证 |

---

**文档创建日期**：2026-05-13  
**计划状态**：待执行