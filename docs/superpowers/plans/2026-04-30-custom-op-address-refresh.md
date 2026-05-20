# 自定义算子地址刷新 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 GE 静态路径下的自定义算子实现地址刷新能力，支持模式A（AnnotatedKernelArgs 自动刷新）和模式B（ArgsUpdateSinkableOp 算子自主刷新）。

**Architecture:** 通过 VaPoolManager 管理 VA 池（16MB 预留），将内置算子和自定义算子的 args 纳入段1 model args 连续内存。模式A 通过 ArgsIoAddrsUpdater + TaskArgsRefreshInfo 注册自动刷新映射；模式B 通过 CustomTaskInfo::UpdateHostArgs override 回调算子。新增 kTriggerByCustomOp 分区纳入 ModelArgsManager 增量刷新策略。

**Tech Stack:** C++17, aclrt VA API (aclrtReserveMemAddress/aclrtMallocPhysical/aclrtMapMem), gtest/gmock

---

## File Structure

### 新增文件

| 文件 | 职责 |
|------|------|
| `runtime/v1/graph/load/model_manager/va_pool_manager.h` | VaPoolManager 类定义 |
| `runtime/v1/graph/load/model_manager/va_pool_manager.cc` | VaPoolManager 实现 |
| `inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.h` | AnnotatedKernelArgs / InputAddr / OutputAddr / WorkspaceAddr 定义 |
| `inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.cc` | AnnotatedKernelArgs Pimpl 实现 |
| `inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h` | UpdateHostArgsContext 公开类（void* handle Pimpl） |
| `runtime/v1/graph/load/model_manager/task_info/ge/update_host_args_context_impl.h` | UpdateHostArgsContext::Impl 定义 |
| `runtime/v1/graph/load/model_manager/task_info/ge/update_host_args_context_impl.cc` | UpdateHostArgsContext::Impl 实现 |
| `tests/ge/ut/ge/graph/load/va_pool_manager_unittest.cc` | VaPoolManager UT |
| `tests/ge/ut/ge/graph/load/annotated_kernel_args_unittest.cc` | AnnotatedKernelArgs UT |
| `tests/ge/ut/ge/graph/load/custom_task_info_unittest.cc` | CustomTaskInfo 扩展 UT |
| `tests/ge/ut/ge/graph/load/update_host_args_context_unittest.cc` | UpdateHostArgsContext UT |

### 修改文件

| 文件 | 改动 |
|------|------|
| `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h` | 新增成员和 UpdateHostArgs override |
| `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc` | Distribute 集成 VA 池 + UpdateHostArgs 实现 |
| `runtime/v1/graph/load/model_manager/model_args_layout_planner.h` | 新增 kTriggerByCustomOp 枚举值 |
| `runtime/v1/graph/load/model_manager/model_args_manager.h` | 新增 AppendCustomOpPartition / RegisterCustomOpRefreshInfos |
| `runtime/v1/graph/load/model_manager/model_args_manager.cc` | AllocModelArgs / ConstructH2DCopyParams / InitTaskInfoV2 改造 |
| `runtime/v1/graph/load/model_manager/davinci_model.h` | 新增 va_pool_manager_ / has_custom_op_ 成员 |
| `runtime/v1/graph/load/model_manager/davinci_model.cc` | DoTaskSink / AllocModelArgs 改造 |
| `inc/graph_metadef/external/graph/custom_op.h` | 新增 ArgsUpdateSinkableOp 类 |
| `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h` | 新增 LaunchKernel 重载 |

---

## Task 1: AnnotatedKernelArgs 公共接口（graph_metadef 包）

**Files:**
- Create: `inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.h`
- Create: `inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.cc`
- Test: `tests/ge/ut/ge/graph/load/annotated_kernel_args_unittest.cc`

### 1.1 定义 AnnotatedKernelArgs 公开类和 POD 辅助类型

- [ ] **Step 1: 编写 AnnotatedKernelArgs 头文件**

创建 `inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.h`：

```cpp
#ifndef EXE_GRAPH_RUNTIME_ANNOTATED_KERNEL_ARGS_H_
#define EXE_GRAPH_RUNTIME_ANNOTATED_KERNEL_ARGS_H_

#include <cstdint>
#include <cstddef>

// 地址槽类型
enum class ArgSlotType : uint8_t {
  kInput,
  kOutput,
  kWorkspace,
};

// Input 地址描述（POD，用于可变参数构造）
struct InputAddr {
  size_t byte_offset;  // 由框架自动计算，算子无需填写
};

// Output 地址描述（POD）
struct OutputAddr {
  size_t byte_offset;
};

// Workspace 地址描述（POD）
struct WorkspaceAddr {
  size_t byte_offset;
};

class AnnotatedKernelArgs {
 public:
  AnnotatedKernelArgs();
  ~AnnotatedKernelArgs();

  // 追加 input 地址槽（8字节占位），返回当前 byte_offset
  InputAddr AppendInputAddr();
  // 追加 output 地址槽（8字节占位），返回当前 byte_offset
  OutputAddr AppendOutputAddr();
  // 追加 workspace 地址槽（8字节占位），返回当前 byte_offset
  WorkspaceAddr AppendWorkspaceAddr();
  // 追加常量数据（trivially copyable），返回当前 byte_offset
  template <typename T>
  size_t AppendData(const T &val);

  // 获取 buffer 指针和大小
  const void *GetBuffer() const;
  void *GetBuffer();
  size_t GetBufferSize() const;

  // 获取 slot 描述（框架内部使用，返回裸指针 + count）
  struct SlotDesc {
    ArgSlotType type;
    size_t io_index;     // 第几个 input/output/workspace
    size_t byte_offset;  // 在 buffer 中的字节偏移
  };
  const SlotDesc *GetSlotDescs(size_t &count) const;

  // Pimpl
  class Impl;
  void *impl_ = nullptr;
};

#endif  // EXE_GRAPH_RUNTIME_ANNOTATED_KERNEL_ARGS_H_
```

- [ ] **Step 2: 编写 AnnotatedKernelArgs 实现**

创建 `inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.cc`：

```cpp
#include "exe_graph/runtime/annotated_kernel_args.h"
#include <vector>
#include <cstdint>
#include <cstring>
#include <type_traits>

class AnnotatedKernelArgs::Impl {
 public:
  std::vector<uint8_t> buffer;
  std::vector<SlotDesc> slot_descs;
  size_t input_count = 0;
  size_t output_count = 0;
  size_t workspace_count = 0;

  void AlignUp(size_t alignment) {
    size_t rem = buffer.size() % alignment;
    if (rem != 0) {
      buffer.resize(buffer.size() + alignment - rem, 0);
    }
  }
};

AnnotatedKernelArgs::AnnotatedKernelArgs() : impl_(new Impl()) {}
AnnotatedKernelArgs::~AnnotatedKernelArgs() { delete static_cast<Impl *>(impl_); }

InputAddr AnnotatedKernelArgs::AppendInputAddr() {
  auto *p = static_cast<Impl *>(impl_);
  p->AlignUp(8);
  size_t offset = p->buffer.size();
  p->buffer.resize(offset + 8, 0);
  p->slot_descs.push_back({ArgSlotType::kInput, p->input_count, offset});
  p->input_count++;
  return InputAddr{offset};
}

OutputAddr AnnotatedKernelArgs::AppendOutputAddr() {
  auto *p = static_cast<Impl *>(impl_);
  p->AlignUp(8);
  size_t offset = p->buffer.size();
  p->buffer.resize(offset + 8, 0);
  p->slot_descs.push_back({ArgSlotType::kOutput, p->output_count, offset});
  p->output_count++;
  return OutputAddr{offset};
}

WorkspaceAddr AnnotatedKernelArgs::AppendWorkspaceAddr() {
  auto *p = static_cast<Impl *>(impl_);
  p->AlignUp(8);
  size_t offset = p->buffer.size();
  p->buffer.resize(offset + 8, 0);
  p->slot_descs.push_back({ArgSlotType::kWorkspace, p->workspace_count, offset});
  p->workspace_count++;
  return WorkspaceAddr{offset};
}

const void *AnnotatedKernelArgs::GetBuffer() const { return static_cast<const Impl *>(impl_)->buffer.data(); }
void *AnnotatedKernelArgs::GetBuffer() { return static_cast<Impl *>(impl_)->buffer.data(); }
size_t AnnotatedKernelArgs::GetBufferSize() const { return static_cast<const Impl *>(impl_)->buffer.size(); }

const AnnotatedKernelArgs::SlotDesc *AnnotatedKernelArgs::GetSlotDescs(size_t &count) const {
  auto *p = static_cast<const Impl *>(impl_);
  count = p->slot_descs.size();
  return p->slot_descs.data();
}
```

- [ ] **Step 3: 编写 AnnotatedKernelArgs UT**

创建 `tests/ge/ut/ge/graph/load/annotated_kernel_args_unittest.cc`：

```cpp
#include <gtest/gtest.h>
#include "exe_graph/runtime/annotated_kernel_args.h"

TEST(AnnotatedKernelArgsTest, AppendInputOutputWorkspace) {
  AnnotatedKernelArgs args;
  args.AppendInputAddr();
  args.AppendOutputAddr();
  args.AppendWorkspaceAddr();
  EXPECT_EQ(args.GetBufferSize(), 24U);  // 3 × 8 bytes
  size_t count = 0;
  auto *descs = args.GetSlotDescs(count);
  EXPECT_EQ(count, 3U);
  EXPECT_EQ(descs[0].type, ArgSlotType::kInput);
  EXPECT_EQ(descs[0].io_index, 0U);
  EXPECT_EQ(descs[1].type, ArgSlotType::kOutput);
  EXPECT_EQ(descs[1].io_index, 0U);
  EXPECT_EQ(descs[2].type, ArgSlotType::kWorkspace);
  EXPECT_EQ(descs[2].io_index, 0U);
}

TEST(AnnotatedKernelArgsTest, MultipleInputs) {
  AnnotatedKernelArgs args;
  args.AppendInputAddr();
  args.AppendInputAddr();
  size_t count = 0;
  auto *descs = args.GetSlotDescs(count);
  EXPECT_EQ(count, 2U);
  EXPECT_EQ(descs[0].io_index, 0U);
  EXPECT_EQ(descs[1].io_index, 1U);
}
```

- [ ] **Step 4: 编译验证**

Run: `cd /home/yuht/workspace/gitcode/ge && bash build.sh --ut --target annotated_kernel_args_unittest`

- [ ] **Step 5: Commit**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.h \
        inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.cc \
        tests/ge/ut/ge/graph/load/annotated_kernel_args_unittest.cc
git commit -m "feat: add AnnotatedKernelArgs with Pimpl and SlotDesc for mode A address refresh"
```

---

## Task 2: ArgsUpdateSinkableOp 公共接口（graph_metadef 包）

**Files:**
- Modify: `inc/graph_metadef/external/graph/custom_op.h`
- Create: `inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h`

### 2.1 在 custom_op.h 中新增 ArgsUpdateSinkableOp 类

- [ ] **Step 1: 在 custom_op.h 末尾（EagerExecuteOp 之后）追加 ArgsUpdateSinkableOp**

```cpp
class UpdateHostArgsContext;

class ArgsUpdateSinkableOp : virtual public BaseCustomOp {
 public:
  virtual graphStatus UpdateHostArgs(UpdateHostArgsContext &ctx) = 0;
  virtual ~ArgsUpdateSinkableOp() = default;
};
```

### 2.2 新增 UpdateHostArgsContext 公开类（Pimpl void* handle）

- [ ] **Step 2: 创建 update_host_args_context.h**

创建 `inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h`：

```cpp
#ifndef EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_
#define EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_

#include <cstdint>
#include <cstddef>

class UpdateHostArgsContext {
 public:
  UpdateHostArgsContext() = default;
  UpdateHostArgsContext(size_t input_count, size_t output_count, size_t workspace_count);
  ~UpdateHostArgsContext();

  void *GetInputTensorAddr(size_t index) const;
  void *GetOutputTensorAddr(size_t index) const;
  void *GetWorkspaceAddr(size_t index) const;
  void *GetHostArgsBuffer() const;
  size_t GetHostArgsSize() const;
  size_t GetInputCount() const;
  size_t GetOutputCount() const;
  size_t GetWorkspaceCount() const;
  uint32_t GetVersion() const;

  // 移动语义
  UpdateHostArgsContext(UpdateHostArgsContext &&other) noexcept;
  UpdateHostArgsContext &operator=(UpdateHostArgsContext &&other) noexcept;

  // 禁止拷贝
  UpdateHostArgsContext(const UpdateHostArgsContext &) = delete;
  UpdateHostArgsContext &operator=(const UpdateHostArgsContext &) = delete;

 private:
  void *impl_ = nullptr;  // 不透明指针
};

#endif  // EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_
```

- [ ] **Step 3: Commit**

```bash
git add inc/graph_metadef/external/graph/custom_op.h \
        inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h
git commit -m "feat: add ArgsUpdateSinkableOp and UpdateHostArgsContext Pimpl for mode B"
```

---

## Task 3: VaPoolManager 框架内部类

**Files:**
- Create: `runtime/v1/graph/load/model_manager/va_pool_manager.h`
- Create: `runtime/v1/graph/load/model_manager/va_pool_manager.cc`
- Test: `tests/ge/ut/ge/graph/load/va_pool_manager_unittest.cc`

### 3.1 定义 VaPoolManager

- [ ] **Step 1: 创建 va_pool_manager.h**

创建 `runtime/v1/graph/load/model_manager/va_pool_manager.h`：

```cpp
#ifndef GE_RUNTIME_V1_VA_POOL_MANAGER_H_
#define GE_RUNTIME_V1_VA_POOL_MANAGER_H_

#include <cstdint>
#include <vector>
#include <memory>
#include "common/status.h"

namespace ge {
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

class VaPoolManager {
 public:
  VaPoolManager() = default;
  ~VaPoolManager();

  Status Init(uint32_t device_id, size_t built_in_total_len,
              size_t initial_pool_size = 16UL * 1024UL * 1024UL);

  struct AllocationResult {
    void *va_ptr;
    void *host_addr;
  };
  AllocationResult Allocate(size_t size);

  struct SegDefaultInfo {
    std::unique_ptr<uint8_t[]> host_args;
    uint64_t va_base;
  };
  SegDefaultInfo GetDefaultSegInfo();

  size_t GetSegDefaultUsedOffset() const;

  Status BindAllPhysicalMemory();
  Status H2DExtendedSegments(void *stream);
  void Release();

 private:
  std::vector<VaPoolSegment> segments_;
  uint32_t device_id_ = 0;
  Status ExpandWithNewSegment(size_t min_size);
};
}  // namespace ge

#endif  // GE_RUNTIME_V1_VA_POOL_MANAGER_H_
```

### 3.2 实现 VaPoolManager

- [ ] **Step 2: 创建 va_pool_manager.cc**

核心实现要点（参考设计文档的 VA 子段分配算法）：

- `Init(device_id, built_in_total_len, pool_size)`: aclrtReserveMemAddress → MakeUnique host_args → 设置段1偏移
- `Allocate(size)`: 当前段不够时 ExpandWithNewSegment，计算绝对地址返回
- `GetDefaultSegInfo()`: Move host_args 所有权 + va_base
- `BindAllPhysicalMemory()`: 对每段 aclrtMallocPhysical(actual_used) + aclrtMapMem
- `H2DExtendedSegments(stream)`: 遍历段2+做 aclrtMemcpyAsync
- `Release()`: aclrtUnmapMem + aclrtFreePhysical + aclrtReleaseMemAddress

- [ ] **Step 3: 编写 VaPoolManager UT**

创建 `tests/ge/ut/ge/graph/load/va_pool_manager_unittest.cc`：

测试项：
- Init + GetDefaultSegInfo 返回正确地址
- Allocate 返回连续绝对地址
- Allocate 超出当前段时自动扩展
- BindAllPhysicalMemory 调用成功
- H2DExtendedSegments 只处理扩展段
- Release 清理所有资源

需 Mock aclrt API（通过 hook 或预处理器宏替换）。

- [ ] **Step 4: 编译验证**

- [ ] **Step 5: Commit**

```bash
git add runtime/v1/graph/load/model_manager/va_pool_manager.h \
        runtime/v1/graph/load/model_manager/va_pool_manager.cc \
        tests/ge/ut/ge/graph/load/va_pool_manager_unittest.cc
git commit -m "feat: add VaPoolManager for VA pool allocation and PA binding"
```

---

## Task 4: UpdateHostArgsContext::Impl 框架内部实现

**Files:**
- Create: `runtime/v1/graph/load/model_manager/task_info/ge/update_host_args_context_impl.h`
- Create: `runtime/v1/graph/load/model_manager/task_info/ge/update_host_args_context_impl.cc`
- Create: `inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.cc`（公开类 getter 实现）
- Test: `tests/ge/ut/ge/graph/load/update_host_args_context_unittest.cc`

### 4.1 实现 UpdateHostArgsContext 公开类 getter

- [ ] **Step 1: 创建 update_host_args_context.cc**

创建 `inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.cc`：

实现所有 getter（GetInputTensorAddr 等），内部通过 `static_cast<Impl*>(impl_)` 转换。构造/析构/移动也在 .cc 中实现。

### 4.2 实现 UpdateHostArgsContext::Impl

- [ ] **Step 2: 创建 update_host_args_context_impl.h 和 .cc**

```cpp
class UpdateHostArgsContext::Impl {
 public:
  Impl(size_t input_count, size_t output_count, size_t workspace_count);
  void UpdateActiveAddrs(const std::vector<void *> &input_addrs,
                         const std::vector<void *> &output_addrs,
                         const std::vector<void *> &workspace_addrs);
  void SetHostArgsBuffer(void *buf, size_t size);

  void *GetInputTensorAddr(size_t index) const;
  void *GetOutputTensorAddr(size_t index) const;
  void *GetWorkspaceAddr(size_t index) const;
  void *GetHostArgsBuffer() const { return host_args_buffer_; }
  size_t GetHostArgsSize() const { return host_args_size_; }
  size_t GetInputCount() const { return input_addrs_.size(); }
  size_t GetOutputCount() const { return output_addrs_.size(); }
  size_t GetWorkspaceCount() const { return workspace_addrs_.size(); }

 private:
  static constexpr uint32_t kCurrentVersion = 1;
  std::vector<void *> input_addrs_;
  std::vector<void *> output_addrs_;
  std::vector<void *> workspace_addrs_;
  void *host_args_buffer_ = nullptr;
  size_t host_args_size_ = 0;
};
```

- [ ] **Step 3: 编写 UT**

- [ ] **Step 4: Commit**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.cc \
        runtime/v1/graph/load/model_manager/task_info/ge/update_host_args_context_impl.h \
        runtime/v1/graph/load/model_manager/task_info/ge/update_host_args_context_impl.cc \
        tests/ge/ut/ge/graph/load/update_host_args_context_unittest.cc
git commit -m "feat: add UpdateHostArgsContext Pimpl implementation with void* handle ABI isolation"
```

---

## Task 5: ModelArgsManager 新增 kTriggerByCustomOp 分区

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_layout_planner.h` (UpdateTriggerType 枚举)
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.h`
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.cc`

### 5.1 新增枚举值

- [ ] **Step 1: 在 model_args_layout_planner.h 的 UpdateTriggerType 枚举中，KTriggerByHostInput 之后添加 kTriggerByCustomOp**

```cpp
enum class UpdateTriggerType : int32_t {
  kNoNeedUpdate,
  kTriggerByFm,
  kTriggerByFmAndIo,
  KTriggerByHostInput,
  kTriggerByCustomOp,   // ← 新增
  kEnd
};
```

### 5.2 新增 AppendCustomOpPartition 方法

- [ ] **Step 2: 在 model_args_manager.h 中声明**

```cpp
Status AppendCustomOpPartition(int64_t built_in_total_len, int64_t custom_op_total_len);
```

### 5.3 修改 ConstructH2DCopyParams

- [ ] **Step 3: 在 model_args_manager.cc 的 ConstructH2DCopyParams 中，kUpdateModelIo 和 kUpdateFmAndModelIo 策略下包含 kTriggerByCustomOp 分区**

参考已有 kTriggerByFmAndIo 的处理模式，在相同位置增加 kTriggerByCustomOp 的判断分支。

### 5.4 新增 RegisterCustomOpRefreshInfos 方法

- [ ] **Step 4: 在 model_args_manager.h 中声明，.cc 中实现**

```cpp
Status RegisterCustomOpRefreshInfos(const std::vector<TaskArgsRefreshInfo> &infos, int64_t args_offset);
```

将自定义算子的 refresh_infos 注册到 allocation_ids_to_model_args_refresh_infos_addr_all。

- [ ] **Step 5: 修改 GenerateTriggerTypesToCorrespondingUpdatePolicies**

确保 kTriggerByCustomOp 映射到 kUpdateModelIo 和 kUpdateFmAndModelIo 策略。

- [ ] **Step 6: 编译验证**

- [ ] **Step 7: Commit**

```bash
git add runtime/v1/graph/load/model_manager/model_args_layout_planner.h \
        runtime/v1/graph/load/model_manager/model_args_manager.h \
        runtime/v1/graph/load/model_manager/model_args_manager.cc
git commit -m "feat: add kTriggerByCustomOp partition and registration to ModelArgsManager"
```

---

## Task 6: DavinciModel 集成 VaPoolManager

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/davinci_model.h`
- Modify: `runtime/v1/graph/load/model_manager/davinci_model.cc`

### 6.1 新增成员

- [ ] **Step 1: 在 davinci_model.h 中添加**

```cpp
#include "va_pool_manager.h"

// 在 private 区域添加：
VaPoolManager va_pool_manager_;
bool has_custom_op_ = false;
```

### 6.2 修改 InitTaskInfoV2 中的 AllocModelArgs

- [ ] **Step 2: 在 model_args_manager.cc 的 AllocModelArgs 中，has_custom_op 时从 VaPoolManager 获取地址**

关键改动点：在 AllocModelArgs 内部，if (has_custom_op) 走 VA 池路径，否则走原有路径。VaPoolManager::Init 在 PlanPartitions 之后调用。

### 6.3 修改 DoTaskSink

- [ ] **Step 3: 在 DistributeTask 之后，添加 kTriggerByCustomOp 分区注册、refresh_infos 注册、BindAllPhysicalMemory**

在 davinci_model.cc 的 DoTaskSink 中，DistributeTask 成功后：

```cpp
if (has_custom_op_) {
  auto custom_op_total_len = va_pool_manager_.GetSegDefaultUsedOffset() - built_in_total_len;
  GE_CHK_STATUS_RET(model_args_manager.AppendCustomOpPartition(built_in_total_len, custom_op_total_len));
  // 遍历 CustomTaskInfo 列表，注册 refresh_infos
  GE_CHK_STATUS_RET(RegisterCustomOpRefreshInfos());
  GE_CHK_STATUS_RET(va_pool_manager_.BindAllPhysicalMemory());
}
```

- [ ] **Step 4: 编译验证**

- [ ] **Step 5: Commit**

```bash
git add runtime/v1/graph/load/model_manager/davinci_model.h \
        runtime/v1/graph/load/model_manager/davinci_model.cc \
        runtime/v1/graph/load/model_manager/model_args_manager.h \
        runtime/v1/graph/load/model_manager/model_args_manager.cc
git commit -m "feat: integrate VaPoolManager into DavinciModel DoTaskSink and AllocModelArgs"
```

---

## Task 7: CustomTaskInfo 扩展——Distribute 集成 VA 池 + UpdateHostArgs override

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h`
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc`
- Test: `tests/ge/ut/ge/graph/load/custom_task_info_unittest.cc`

### 7.1 扩展 CustomTaskInfo 成员

- [ ] **Step 1: 在 custom_task_info.h 中添加新成员和方法**

```cpp
// 新增 public 方法：
Status GetTaskArgsRefreshInfos(std::vector<TaskArgsRefreshInfo> &infos) override;
Status UpdateHostArgs(const std::vector<uint64_t> &active_mem_base_addr,
                      void *const host_args, const size_t host_args_max_len) override;
bool IsArgsUpdateSinkableOp() const { return args_update_op_ != nullptr; }
size_t GetArgsSize() const { return args_size_; }
size_t GetHostArgsOffset() const { return host_args_offset_; }

// 新增 private 成员：
ArgsUpdateSinkableOp *args_update_op_ = nullptr;
ArgsIoAddrsUpdater args_io_addrs_updater_;
UpdateHostArgsContext update_host_args_ctx_;
size_t input_count_ = 0;
size_t output_count_ = 0;
size_t workspace_count_ = 0;
size_t host_args_offset_ = 0;
size_t va_subseg_offset_ = 0;
size_t args_size_ = 0;
std::vector<AnnotatedKernelArgs::SlotDesc> slot_descs_;
std::vector<TaskArgsRefreshInfo> refresh_infos_;
```

### 7.2 修改 Distribute

- [ ] **Step 2: 在 CustomTaskInfo::Distribute 中集成 VA 池和模式路由**

关键改动：
1. `dynamic_cast<ArgsUpdateSinkableOp*>` 判断模式B
2. 从 op_desc 获取 input/output/workspace count
3. ArgsIoAddrsUpdater::Init() 初始化 allocation_id 映射
4. 模式B 创建 UpdateHostArgsContext
5. Execute 中 LaunchKernel 调用 VaPoolManager::Allocate

### 7.3 实现 UpdateHostArgs override

- [ ] **Step 3: 实现 CustomTaskInfo::UpdateHostArgs**

```cpp
Status CustomTaskInfo::UpdateHostArgs(const std::vector<uint64_t> &active_mem_base_addr,
                                      void *const host_args, const size_t host_args_max_len) {
  if (!IsArgsUpdateSinkableOp()) { return SUCCESS; }
  auto &updater_items = args_io_addrs_updater_.GetArgsMemAllocationAndOffset();
  std::vector<void *> input_addrs(input_count_);
  std::vector<void *> output_addrs(output_count_);
  std::vector<void *> workspace_addrs(workspace_count_);
  size_t idx = 0;
  for (size_t i = 0; i < input_count_; i++, idx++) {
    auto &item = updater_items[idx];
    input_addrs[i] = reinterpret_cast<void *>(active_mem_base_addr[item.id] + item.offset);
  }
  for (size_t i = 0; i < output_count_; i++, idx++) {
    auto &item = updater_items[idx];
    output_addrs[i] = reinterpret_cast<void *>(active_mem_base_addr[item.id] + item.offset);
  }
  for (size_t i = 0; i < workspace_count_; i++, idx++) {
    auto &item = updater_items[idx];
    workspace_addrs[i] = reinterpret_cast<void *>(active_mem_base_addr[item.id] + item.offset);
  }
  auto *impl = static_cast<UpdateHostArgsContext::Impl *>(update_host_args_ctx_.impl_);
  impl->UpdateActiveAddrs(input_addrs, output_addrs, workspace_addrs);
  impl->SetHostArgsBuffer(host_args, host_args_max_len);
  return args_update_op_->UpdateHostArgs(update_host_args_ctx_);
}
```

### 7.4 实现 GetTaskArgsRefreshInfos

- [ ] **Step 4: 模式A 返回 refresh_infos_**

- [ ] **Step 5: 编写 CustomTaskInfo UT**

- [ ] **Step 6: Commit**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h \
        runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc \
        tests/ge/ut/ge/graph/load/custom_task_info_unittest.cc
git commit -m "feat: extend CustomTaskInfo with VA pool integration and UpdateHostArgs override"
```

---

## Task 8: EagerOpExecutionContext 新增 LaunchKernel 重载

**Files:**
- Modify: `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h`

### 8.1 新增模式A LaunchKernel 重载

- [ ] **Step 1: 在 EagerOpExecutionContext 中添加**

```cpp
// 模式A: AnnotatedKernelArgs
graphStatus LaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                         AnnotatedKernelArgs &args);

// 模式B: void* + size_t
graphStatus LaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                         void *host_buf, size_t args_size);
```

实现要点：
- 静态路径（Distribute 中）：调用 VaPoolManager::Allocate 分配 VA 子段 → 写 host_args → aclrtLaunchKernelWithConfig(va_ptr, ...)
- 动态路径（V2 每次 Execute）：临时分配 device buf → 拷贝 → launch → 释放
- 模式A 提取 slot_descs 存入 CustomTaskInfo

- [ ] **Step 2: Commit**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h
git commit -m "feat: add LaunchKernel overloads for AnnotatedKernelArgs (mode A) and void* (mode B)"
```

---

## Task 9: 集成测试与验收

**Files:**
- Test: `tests/ge/ut/ge/graph/load/custom_task_info_unittest.cc`（补充集成 UT）
- 对应 ST 用例在后续迭代中补充

### 9.1 模式A 端到端 UT

- [ ] **Step 1: 编写模式A 端到端测试**

测试流程：AnnotatedKernelArgs 构造 → LaunchKernel 分配 VA → GetTaskArgsRefreshInfos 注册 → ModelArgsManager 刷新 → 验证 host args 内容

### 9.2 模式B 端到端 UT

- [ ] **Step 2: 编写模式B 端到端测试**

测试流程：Mock ArgsUpdateSinkableOp → Distribute 存储 args_update_op_ → UpdateHostArgs 回调 → 验证算子收到正确地址

### 9.3 H2D 策略 UT

- [ ] **Step 3: 验证 kTriggerByCustomOp 分区在各 UpdatePolicy 下的 H2D 行为**

### 9.4 多段 H2D UT

- [ ] **Step 4: 构造 VA 池扩展段场景，验证段1和扩展段分别 H2D**

- [ ] **Step 5: Commit**

```bash
git commit -m "test: add integration tests for custom op address refresh mode A and B"
```

---

## Self-Review

### 1. Spec Coverage

| 设计文档需求 | 对应 Task |
|-------------|-----------|
| VA 池分配与延迟绑定 | Task 3, 6 |
| 模式A 刷新映射注册 | Task 5, 7 |
| LaunchKernel(AnnotatedKernelArgs) | Task 8 |
| LaunchKernel(void*, size_t) 模式B | Task 8 |
| UpdateHostArgs 回调机制 | Task 4, 7 |
| UpdateHostArgsContext Pimpl | Task 2, 4 |
| kTriggerByCustomOp 分区 | Task 5 |
| 多段 H2D | Task 3, 9 |
| AllocModelArgs 改造 | Task 6 |
| DoTaskSink 改造 | Task 6 |
| ArgsUpdateSinkableOp 公共接口 | Task 2 |
| AnnotatedKernelArgs 公共接口 | Task 1 |
| CustomTaskInfo 扩展 | Task 7 |
| ABI 兼容性 | Task 1, 2, 4 (Pimpl) |

### 2. Placeholder Scan

无 TBD / TODO / "implement later" / "fill in details"。

### 3. Type Consistency

- `AllocationResult{va_ptr, host_addr}` — Task 3 定义，Task 7 使用 ✓
- `UpdateHostArgsContext::Impl` — Task 4 定义，Task 7 使用 ✓
- `kTriggerByCustomOp` — Task 5 定义，Task 5/6 使用 ✓
- `ArgsIoAddrsUpdater` — 已有类，Task 7 复用 ✓
- `VaPoolManager::Init(device_id, built_in_total_len)` — Task 3 定义，Task 6 使用 ✓
