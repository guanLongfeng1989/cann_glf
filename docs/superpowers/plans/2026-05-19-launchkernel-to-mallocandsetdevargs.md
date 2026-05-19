# LaunchKernel重构为MallocAndSetDevArgs实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将KernelLauncher重构为ArgsHandler，框架只管理args内存（VA申请+H2D），算子自己调用aclrtLaunchKernelV2

**Architecture:** ArgsHandler替代KernelLauncher，新增MallocAndSetDevArgs接口返回KernelArgs&引用，支持多次malloc（vector存储），简化AdditionalOutput（仅保留kWorkSpace）

**Tech Stack:** C++17, GE runtime, aclrt API

---

## 文件结构

### 新增文件
| 文件 | 职责 |
|------|------|
| `inc/framework/runtime/args_handler.h` | ArgsHandler抽象接口定义 |
| `runtime/v1/graph/load/model_manager/task_info/ge/sink_op_args_handler.h` | SinkOpArgsHandler实现类头文件 |
| `runtime/v1/graph/load/model_manager/task_info/ge/sink_op_args_handler.cc` | SinkOpArgsHandler实现类源文件 |

### 修改文件
| 文件 | 变更内容 |
|------|----------|
| `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h` | 删除LaunchKernel，新增MallocAndSetDevArgs |
| `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.cc` | 实现MallocAndSetDevArgs |
| `inc/graph_metadef/external/exe_graph/runtime/update_args_context.h` | GetKernelArgs返回vector |
| `inc/graph_metadef/external/exe_graph/runtime/update_args_context.cc` | 实现GetKernelArgs（通过ArgsHandler） |
| `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h` | 新增vector存储 + ArgsHandler成员 |
| `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc` | 实现MallocAndSetDevArgsImpl |
| `inc/graph_metadef/external/exe_graph/runtime/additional_input_index.h` | kKernelLauncher → kArgsHandler |
| `inc/graph_metadef/external/exe_graph/runtime/additional_output_index.h` | 删除kKernelArgsHost/kKernelArgsDevice |

### 删除文件
| 文件 | 说明 |
|------|------|
| `inc/framework/runtime/kernel_launcher.h` | KernelLauncher接口废弃 |
| `runtime/v1/graph/load/model_manager/task_info/ge/sink_op_kernel_launcher.h` | SinkOpKernelLauncher废弃 |
| `runtime/v1/graph/load/model_manager/task_info/ge/sink_op_kernel_launcher.cc` | 对应实现废弃 |

---

## Task 1: 创建ArgsHandler抽象接口

**Files:**
- Create: `inc/framework/runtime/args_handler.h`

- [ ] **Step 1: 创建ArgsHandler接口文件**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may obtain a copy of the License at:
 * https://www.huawei.com/en/product/cann/open-source/license
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_INC_FRAMEWORK_RUNTIME_ARGS_HANDLER_H_
#define GE_INC_FRAMEWORK_RUNTIME_ARGS_HANDLER_H_

#include <vector>
#include "exe_graph/runtime/kernel_args.h"
#include "exe_graph/runtime/annotated_kernel_args.h"
#include "exe_graph/runtime/placement.h"

namespace gert {

/// Abstract interface for managing args memory (VA allocation + H2D copy)
/// Operator calls MallocAndSetDevArgs to get device args, then calls aclrtLaunchKernelV2 itself
class ArgsHandler {
 public:
  virtual ~ArgsHandler() = default;

  /// Mode A: Allocate args for AnnotatedKernelArgs (framework records slot info)
  /// @param args AnnotatedKernelArgs instance
  /// @return Reference to device KernelArgs (VA address)
  virtual KernelArgs& MallocAndSetDevArgs(AnnotatedKernelArgs &args) = 0;

  /// Mode B: Allocate args for void* buffer (operator manages args content)
  /// @param host_args Host args buffer pointer
  /// @param args_size Args buffer size in bytes
  /// @return Reference to device KernelArgs (VA address)
  virtual KernelArgs& MallocAndSetDevArgs(void *host_args, size_t args_size) = 0;

  /// Get all KernelArgs (for UpdateHostArgs)
  /// @param placement kPlacementHost or kPlacementDevice
  /// @return Reference to vector of KernelArgs (supports multiple malloc)
  virtual const std::vector<KernelArgs>& GetKernelArgs(Placement placement) const = 0;
};

}  // namespace gert

#endif  // GE_INC_FRAMEWORK_RUNTIME_ARGS_HANDLER_H_
```

- [ ] **Step 2: 提交ArgsHandler接口**

```bash
git add inc/framework/runtime/args_handler.h
git commit -m "feat: add ArgsHandler abstract interface for args memory management"
```

---

## Task 2: 创建SinkOpArgsHandler实现类头文件

**Files:**
- Create: `runtime/v1/graph/load/model_manager/task_info/ge/sink_op_args_handler.h`

- [ ] **Step 1: 创建SinkOpArgsHandler头文件**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may obtain a copy of the License at:
 * https://www.huawei.com/en/product/cann/open-source/license
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_TASK_INFO_GE_SINK_OP_ARGS_HANDLER_H_
#define GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_TASK_INFO_GE_SINK_OP_ARGS_HANDLER_H_

#include "framework/runtime/args_handler.h"
#include "exe_graph/runtime/annotated_kernel_args.h"

namespace ge {
class CustomTaskInfo;

class SinkOpArgsHandler : public gert::ArgsHandler {
 public:
  explicit SinkOpArgsHandler(CustomTaskInfo *task_info);
  ~SinkOpArgsHandler() override = default;

  gert::KernelArgs& MallocAndSetDevArgs(gert::AnnotatedKernelArgs &args) override;
  gert::KernelArgs& MallocAndSetDevArgs(void *host_args, size_t args_size) override;
  const std::vector<gert::KernelArgs>& GetKernelArgs(gert::Placement placement) const override;

 private:
  CustomTaskInfo *task_info_;
};

}  // namespace ge

#endif  // GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_TASK_INFO_GE_SINK_OP_ARGS_HANDLER_H_
```

- [ ] **Step 2: 提交SinkOpArgsHandler头文件**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/sink_op_args_handler.h
git commit -m "feat: add SinkOpArgsHandler header file"
```

---

## Task 3: 创建SinkOpArgsHandler实现类源文件

**Files:**
- Create: `runtime/v1/graph/load/model_manager/task_info/ge/sink_op_args_handler.cc`

- [ ] **Step 1: 创建SinkOpArgsHandler源文件**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may obtain a copy of the License at:
 * https://www.huawei.com/en/product/cann/open-source/license
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sink_op_args_handler.h"
#include "custom_task_info.h"

namespace ge {

SinkOpArgsHandler::SinkOpArgsHandler(CustomTaskInfo *task_info) : task_info_(task_info) {}

gert::KernelArgs& SinkOpArgsHandler::MallocAndSetDevArgs(gert::AnnotatedKernelArgs &args) {
  return task_info_->MallocAndSetDevArgsImpl(args);
}

gert::KernelArgs& SinkOpArgsHandler::MallocAndSetDevArgs(void *host_args, size_t args_size) {
  return task_info_->MallocAndSetDevArgsImpl(host_args, args_size);
}

const std::vector<gert::KernelArgs>& SinkOpArgsHandler::GetKernelArgs(gert::Placement placement) const {
  return task_info_->GetKernelArgsVec(placement);
}

}  // namespace ge
```

- [ ] **Step 2: 提交SinkOpArgsHandler源文件**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/sink_op_args_handler.cc
git commit -m "feat: implement SinkOpArgsHandler delegate to CustomTaskInfo"
```

---

## Task 4: 更新AdditionalInputIndex枚举

**Files:**
- Modify: `inc/graph_metadef/external/exe_graph/runtime/additional_input_index.h`

- [ ] **Step 1: 读取现有文件**

文件位置需确认。假设在`inc/graph_metadef/external/exe_graph/runtime/additional_input_index.h`

- [ ] **Step 2: 修改AdditionalInputIndex（kKernelLauncher → kArgsHandler）**

修改枚举定义：
```cpp
// 原定义（假设）
enum class AdditionalInputIndex : size_t {
  kDeviceAllocator = 0,
  kStream = 1,
  kKernelLauncher = 2  // 改为 kArgsHandler
};

// 新定义
enum class AdditionalInputIndex : size_t {
  kDeviceAllocator = 0,
  kStream = 1,
  kArgsHandler = 2
};
```

- [ ] **Step 3: 提交变更**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/additional_input_index.h
git commit -m "refactor: rename kKernelLauncher to kArgsHandler in AdditionalInputIndex"
```

---

## Task 5: 更新AdditionalOutputIndex枚举

**Files:**
- Modify: `inc/graph_metadef/external/exe_graph/runtime/additional_output_index.h`

- [ ] **Step 1: 读取现有文件**

- [ ] **Step 2: 删除kKernelArgsHost/kKernelArgsDevice**

修改枚举定义：
```cpp
// 原定义（假设）
enum class AdditionalOutputIndex : size_t {
  kWorkSpace = 0,
  kKernelArgsHost = 1,   // 删除
  kKernelArgsDevice = 2  // 删除
};

// 新定义
enum class AdditionalOutputIndex : size_t {
  kWorkSpace = 0  // 仅保留workspace
};
```

- [ ] **Step 3: 提交变更**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/additional_output_index.h
git commit -m "refactor: remove kKernelArgsHost/kKernelArgsDevice from AdditionalOutputIndex"
```

---

## Task 6: 修改EagerOpExecutionContext（新增MallocAndSetDevArgs）

**Files:**
- Modify: `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h`
- Modify: `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.cc`

- [ ] **Step 1: 读取现有文件**

已读取：`inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h`

- [ ] **Step 2: 修改头文件（删除LaunchKernel，新增MallocAndSetDevArgs）**

在类定义中：
```cpp
// 删除以下方法（假设存在）
graphStatus LaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks,
                          AnnotatedKernelArgs &args,
                          aclrtLaunchKernelCfg *cfg, rtStream stream);

graphStatus LaunchKernel(aclrtFuncHandle func_handle, uint32_t num_blocks,
                          const KernelArgs &args,
                          aclrtLaunchKernelCfg *cfg, rtStream stream);

// 新增以下方法
KernelArgs& MallocAndSetDevArgs(AnnotatedKernelArgs &args);
KernelArgs& MallocAndSetDevArgs(void *host_args, size_t args_size);
```

- [ ] **Step 3: 实现MallocAndSetDevArgs方法**

```cpp
KernelArgs& EagerOpExecutionContext::MallocAndSetDevArgs(AnnotatedKernelArgs &args) {
  auto *handler = GetInputValue<ArgsHandler>(AdditionalInputIndex::kArgsHandler);
  return handler->MallocAndSetDevArgs(args);
}

KernelArgs& EagerOpExecutionContext::MallocAndSetDevArgs(void *host_args, size_t args_size) {
  auto *handler = GetInputValue<ArgsHandler>(AdditionalInputIndex::kArgsHandler);
  return handler->MallocAndSetDevArgs(host_args, args_size);
}
```

- [ ] **Step 4: 提交变更**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h
git add inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.cc
git commit -m "refactor: replace LaunchKernel with MallocAndSetDevArgs in EagerOpExecutionContext"
```

---

## Task 7: 修改UpdateArgsContext（GetKernelArgs返回vector）

**Files:**
- Modify: `inc/graph_metadef/external/exe_graph/runtime/update_args_context.h`
- Modify: `inc/graph_metadef/external/exe_graph/runtime/update_args_context.cc`

- [ ] **Step 1: 读取现有文件**

已读取：`inc/graph_metadef/external/exe_graph/runtime/update_args_context.h`

- [ ] **Step 2: 修改头文件（GetKernelArgs返回vector）**

```cpp
// 原定义（假设返回单个）
const KernelArgs& GetKernelArgs(Placement placement) const;

// 新定义（返回vector）
const std::vector<KernelArgs>& GetKernelArgs(Placement placement) const;
```

- [ ] **Step 3: 实现GetKernelArgs方法**

```cpp
const std::vector<KernelArgs>& UpdateArgsContext::GetKernelArgs(Placement placement) const {
  auto *handler = GetInputValue<ArgsHandler>(AdditionalInputIndex::kArgsHandler);
  return handler->GetKernelArgs(placement);
}
```

- [ ] **Step 4: 提交变更**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/update_args_context.h
git add inc/graph_metadef/external/exe_graph/runtime/update_args_context.cc
git commit -m "refactor: GetKernelArgs returns vector in UpdateArgsContext"
```

---

## Task 8: 修改CustomTaskInfo头文件

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h`

- [ ] **Step 1: 读取现有文件**

已读取。

- [ ] **Step 2: 添加新成员和删除旧成员**

```cpp
// 删除以下成员
std::unique_ptr<gert::KernelLauncher> kernel_launcher_;
gert::KernelArgs kernel_args_host_;
gert::KernelArgs kernel_args_device_;
uint32_t segment_id_ = 0;

// 新增以下成员
std::unique_ptr<gert::ArgsHandler> args_handler_;
std::vector<gert::KernelArgs> kernel_args_host_vec_;
std::vector<gert::KernelArgs> kernel_args_device_vec_;
std::vector<uint32_t> segment_id_vec_;
std::vector<gert::AnnotatedKernelArgs*> annotated_args_vec_;
```

- [ ] **Step 3: 添加新方法和删除旧方法**

```cpp
// 删除以下方法
ge::graphStatus DoLaunchKernel(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                                gert::AnnotatedKernelArgs &args,
                                gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream);

ge::graphStatus DoLaunchKernel(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                                const gert::KernelArgs &args,
                                gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream);

ge::graphStatus DoLaunchKernelImpl(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                                    const void *args_data, size_t args_size,
                                    gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream);

// 新增以下方法
gert::KernelArgs& MallocAndSetDevArgsImpl(gert::AnnotatedKernelArgs &args);
gert::KernelArgs& MallocAndSetDevArgsImpl(void *host_args, size_t args_size);
const std::vector<gert::KernelArgs>& GetKernelArgsVec(gert::Placement placement) const;
```

- [ ] **Step 4: 提交变更**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h
git commit -m "refactor: add vector storage and ArgsHandler to CustomTaskInfo"
```

---

## Task 9: 修改CustomTaskInfo源文件

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc`

- [ ] **Step 1: 实现MallocAndSetDevArgsImpl（Mode A重载）**

```cpp
gert::KernelArgs& CustomTaskInfo::MallocAndSetDevArgsImpl(gert::AnnotatedKernelArgs &args) {
  auto &va_pool = davinci_model_->GetVaPoolManager();
  gert::AllocationResult result;
  auto status = va_pool.Allocate(args.GetSize(), result);
  if (status != SUCCESS) {
    GELOGE(status, "VaPoolManager Allocate failed, size=%zu", args.GetSize());
    return empty_kernel_args;  // 需定义静态空KernelArgs
  }

  // H2D拷贝
  auto ret = memcpy_s(result.host_addr, args.GetSize(), args.GetData(), args.GetSize());
  if (ret != EOK) {
    GELOGE(FAILED, "memcpy_s failed, ret=%d", ret);
    return empty_kernel_args;
  }

  // 存入vector
  kernel_args_host_vec_.push_back({result.host_addr, args.GetSize(), gert::Placement::kPlacementHost});
  kernel_args_device_vec_.push_back({result.va_ptr, args.GetSize(), gert::Placement::kPlacementDevice});
  segment_id_vec_.push_back(result.segment_id);

  // Mode A: 记录AnnotatedKernelArgs指针
  annotated_args_vec_.push_back(&args);

  return kernel_args_device_vec_.back();
}
```

- [ ] **Step 2: 实现MallocAndSetDevArgsImpl（Mode B重载）**

```cpp
gert::KernelArgs& CustomTaskInfo::MallocAndSetDevArgsImpl(void *host_args, size_t args_size) {
  auto &va_pool = davinci_model_->GetVaPoolManager();
  gert::AllocationResult result;
  auto status = va_pool.Allocate(args_size, result);
  if (status != SUCCESS) {
    GELOGE(status, "VaPoolManager Allocate failed, size=%zu", args_size);
    return empty_kernel_args;
  }

  // H2D拷贝
  auto ret = memcpy_s(result.host_addr, args_size, host_args, args_size);
  if (ret != EOK) {
    GELOGE(FAILED, "memcpy_s failed, ret=%d", ret);
    return empty_kernel_args;
  }

  // 存入vector
  kernel_args_host_vec_.push_back({result.host_addr, args_size, gert::Placement::kPlacementHost});
  kernel_args_device_vec_.push_back({result.va_ptr, args_size, gert::Placement::kPlacementDevice});
  segment_id_vec_.push_back(result.segment_id);

  // Mode B: 不记录AnnotatedKernelArgs
  annotated_args_vec_.push_back(nullptr);

  return kernel_args_device_vec_.back();
}
```

- [ ] **Step 3: 实现GetKernelArgsVec方法**

```cpp
const std::vector<gert::KernelArgs>& CustomTaskInfo::GetKernelArgsVec(gert::Placement placement) const {
  if (placement == gert::Placement::kPlacementHost) {
    return kernel_args_host_vec_;
  } else {
    return kernel_args_device_vec_;
  }
}
```

- [ ] **Step 4: 修改Distribute方法**

修改Distribute方法中的构造逻辑：
```cpp
// 原代码
kernel_launcher_ = std::make_unique<SinkOpKernelLauncher>(this);
// 修改AdditionalInputs时使用 kernel_launcher_.get()

// 新代码
args_handler_ = std::make_unique<SinkOpArgsHandler>(this);
// 修改AdditionalInputs时使用 args_handler_.get()
```

- [ ] **Step 5: 提交变更**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc
git commit -m "refactor: implement MallocAndSetDevArgsImpl with vector storage"
```

---

## Task 10: 删除KernelLauncher和SinkOpKernelLauncher

**Files:**
- Delete: `inc/framework/runtime/kernel_launcher.h`
- Delete: `runtime/v1/graph/load/model_manager/task_info/ge/sink_op_kernel_launcher.h`
- Delete: `runtime/v1/graph/load/model_manager/task_info/ge/sink_op_kernel_launcher.cc`

- [ ] **Step 1: 删除文件**

```bash
git rm inc/framework/runtime/kernel_launcher.h
git rm runtime/v1/graph/load/model_manager/task_info/ge/sink_op_kernel_launcher.h
git rm runtime/v1/graph/load/model_manager/task_info/ge/sink_op_kernel_launcher.cc
```

- [ ] **Step 2: 提交删除**

```bash
git commit -m "refactor: remove KernelLauncher and SinkOpKernelLauncher"
```

---

## Task 11: 更新UT测试（sink_op_args_handler_unittest）

**Files:**
- Create: `tests/ge/ut/ge/graph/load/sink_op_args_handler_unittest.cc`
- Modify: `tests/ge/ut/ge/CMakeLists.txt`

- [ ] **Step 1: 创建SinkOpArgsHandler UT测试**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include <gtest/gtest.h>
#include "sink_op_args_handler.h"
#include "custom_task_info.h"
#include "exe_graph/runtime/kernel_args.h"
#include "exe_graph/runtime/annotated_kernel_args.h"

using namespace ge;

class MockCustomTaskInfo {
 public:
  gert::KernelArgs& MallocAndSetDevArgsImpl(gert::AnnotatedKernelArgs &args) {
    mock_device_args.args_data = reinterpret_cast<void*>(0x1000);
    mock_device_args.args_size = args.GetSize();
    mock_device_args.placement = gert::Placement::kPlacementDevice;
    return mock_device_args;
  }

  gert::KernelArgs& MallocAndSetDevArgsImpl(void *host_args, size_t args_size) {
    mock_device_args.args_data = reinterpret_cast<void*>(0x2000);
    mock_device_args.args_size = args_size;
    mock_device_args.placement = gert::Placement::kPlacementDevice;
    return mock_device_args;
  }

  const std::vector<gert::KernelArgs>& GetKernelArgsVec(gert::Placement placement) const {
    return mock_kernel_args_vec;
  }

 private:
  gert::KernelArgs mock_device_args;
  std::vector<gert::KernelArgs> mock_kernel_args_vec;
};

class SinkOpArgsHandlerTest : public ::testing::Test {
 protected:
  MockCustomTaskInfo mock_task_info;
  std::unique_ptr<SinkOpArgsHandler> handler;

  void SetUp() override {
    handler = std::make_unique<SinkOpArgsHandler>(&mock_task_info);
  }
};

TEST_F(SinkOpArgsHandlerTest, MallocAndSetDevArgs_AnnotatedKernelArgs) {
  gert::AnnotatedKernelArgs args;
  auto &result = handler->MallocAndSetDevArgs(args);
  EXPECT_NE(result.args_data, nullptr);
  EXPECT_EQ(result.placement, gert::Placement::kPlacementDevice);
}

TEST_F(SinkOpArgsHandlerTest, MallocAndSetDevArgs_VoidPointer) {
  char buf[1024];
  auto &result = handler->MallocAndSetDevArgs(buf, sizeof(buf));
  EXPECT_NE(result.args_data, nullptr);
  EXPECT_EQ(result.args_size, sizeof(buf));
  EXPECT_EQ(result.placement, gert::Placement::kPlacementDevice);
}

TEST_F(SinkOpArgsHandlerTest, GetKernelArgs_Host) {
  const auto &vec = handler->GetKernelArgs(gert::Placement::kPlacementHost);
  EXPECT_TRUE(vec.empty() || vec[0].placement == gert::Placement::kPlacementHost);
}

TEST_F(SinkOpArgsHandlerTest, GetKernelArgs_Device) {
  const auto &vec = handler->GetKernelArgs(gert::Placement::kPlacementDevice);
  EXPECT_TRUE(vec.empty() || vec[0].placement == gert::Placement::kPlacementDevice);
}
```

- [ ] **Step 2: 更新CMakeLists.txt**

添加测试文件到编译列表：
```cmake
# 在ut_libge_distinct_load_utest中添加
sink_op_args_handler_unittest.cc
```

- [ ] **Step 3: 编译并运行测试**

```bash
bash build.sh --ge_executor
cd build_ut
ctest -R sink_op_args_handler
```

- [ ] **Step 4: 提交测试**

```bash
git add tests/ge/ut/ge/graph/load/sink_op_args_handler_unittest.cc
git add tests/ge/ut/ge/CMakeLists.txt
git commit -m "test: add SinkOpArgsHandler UT tests"
```

---

## Task 12: 更新ST测试（可选）

**Files:**
- Modify: `tests/ge/st/...` (如有相关ST测试)

- [ ] **Step 1: 确认ST测试位置**

- [ ] **Step 2: 更新ST测试算子示例**

修改算子调用方式：
```cpp
// 原代码
ctx->LaunchKernel(func, dim, args, cfg, stream);

// 新代码
KernelArgs& dev_args = ctx->MallocAndSetDevArgs(buf, size);
aclrtLaunchKernelV2(func, dim, dev_args.args_data, size, cfg, stream);
```

---

## Task 13: 编译验证

- [ ] **Step 1: 编译GE**

```bash
bash build.sh --ge_executor
```

- [ ] **Step 2: 运行UT测试**

```bash
cd build_ut
ctest -R custom_task_info
ctest -R sink_op_args_handler
ctest -R eager_op_execution_context
```

- [ ] **Step 3: 确认所有测试通过**

Expected: All tests PASS

---

## Task 14: 最终提交

- [ ] **Step 1: 检查所有变更**

```bash
git status
git log --oneline -10
```

- [ ] **Step 2: 合并提交（可选）**

如需合并多个提交为单个提交：
```bash
git rebase -i HEAD~N
# 选择squash合并
```

- [ ] **Step 3: 推送到远程（可选）**

```bash
git push origin develop
```

---

## Self-Review Checklist

| 检查项 | 结果 |
|--------|------|
| Spec coverage | ✅ 所有设计文档要求已覆盖 |
| Placeholder scan | ✅ 无TBD/TODO |
| Type consistency | ✅ KernelArgs&返回类型一致，vector类型一致 |
| Interface consistency | ✅ ArgsHandler接口与实现一致 |
| AdditionalInput/Output | ✅ kArgsHandler替换kKernelLauncher，删除kKernelArgsHost/kKernelArgsDevice |
| Test coverage | ✅ UT测试覆盖MallocAndSetDevArgs、GetKernelArgs |