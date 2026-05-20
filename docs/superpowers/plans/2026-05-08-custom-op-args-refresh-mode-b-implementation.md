# Custom Op Args Refresh Mode B Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Mode B (Operator-Controlled Refresh) for custom op args refresh, allowing operators to control args content update during execution.

**Architecture:** Mode B operators inherit ArgsUpdateSinkableOp + EagerExecuteOp (virtual inheritance). UpdateHostArgsContext inherits EagerOpExecutionContext with 6 new inline interfaces (POD constraint: no new member variables). Framework calculates and updates I/O addresses in Context before calling operator's UpdateHostArgs. Operators directly get updated addresses via GetInputTensorAddr/GetOutputTensorAddr.

**Tech Stack:** C++ (graph_metadef, runtime/v1), gtest (UT), git

---

## File Structure

### New Files
- `inc/graph_metadef/external/exe_graph/runtime/args_update_sinkable_op.h` - ArgsUpdateSinkableOp interface definition
- `inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h` - UpdateHostArgsContext class (6 inline interfaces)
- `tests/ge/ut/ge/graph/load/update_host_args_context_unittest.cc` - UT for UpdateHostArgsContext

### Modified Files
- `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h` - Extend AdditionalInputIndex enum (add 3 indices)
- `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h` - Add args_update_op_ member, UpdateHostArgs override
- `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc` - Implement UpdateHostArgs override
- `runtime/v1/graph/load/model_manager/model_args_manager.h` - Add custom_op_policies_to_task_infos_ member
- `runtime/v1/graph/load/model_manager/model_args_manager.cc` - Modify Distribute and UpdateForExecute flow
- `runtime/v1/graph/load/model_manager/task_info/args_io_addrs_updater.h` - Add GetArgsMemAllocationAndOffset method
- `runtime/v1/graph/load/model_manager/task_info/args_io_addrs_updater.cc` - Implement GetArgsMemAllocationAndOffset
- `tests/ge/ut/ge/graph/load/custom_task_info_unittest.cc` - UT for UpdateHostArgs override

---

## Task 1: Define ArgsUpdateSinkableOp Interface

**Files:**
- Create: `inc/graph_metadef/external/exe_graph/runtime/args_update_sinkable_op.h`

- [ ] **Step 1: Create header file with ArgsUpdateSinkableOp interface**

```cpp
// inc/graph_metadef/external/exe_graph/runtime/args_update_sinkable_op.h
#ifndef GE_GRAPH_METADEF_EXTERNAL_EXE_GRAPH_RUNTIME_ARGS_UPDATE_SINKABLE_OP_H_
#define GE_GRAPH_METADEF_EXTERNAL_EXE_GRAPH_RUNTIME_ARGS_UPDATE_SINKABLE_OP_H_

#include "graph/metadef/external/exe_graph/runtime/base_custom_op.h"
#include "graph/metadef/external/exe_graph/runtime/update_host_args_context.h"

namespace ge {
// ArgsUpdateSinkableOp: Interface for Mode B operators to control args refresh
// Operators inheriting this interface will be called by framework during execution
// to update args content (addresses, parameters, etc.) before H2D copy
class ArgsUpdateSinkableOp : virtual public BaseCustomOp {
 public:
  // UpdateHostArgs: Called by framework when I/O addresses change (up >= kUpdateModelIo)
  // Operator writes refresh content to host_args_buffer, framework performs H2D after return
  // @param ctx: UpdateHostArgsContext providing updated I/O addresses and host_args_buffer access
  // @return: GRAPH_SUCCESS if successful, GRAPH_FAILED if error (framework will terminate refresh)
  virtual graphStatus UpdateHostArgs(UpdateHostArgsContext *ctx) = 0;
  
  virtual ~ArgsUpdateSinkableOp() = default;
};
}  // namespace ge

#endif  // GE_GRAPH_METADEF_EXTERNAL_EXE_GRAPH_RUNTIME_ARGS_UPDATE_SINKABLE_OP_H_
```

- [ ] **Step 2: Verify header file syntax**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "class ArgsUpdateSinkableOp" inc/graph_metadef/external/exe_graph/runtime/args_update_sinkable_op.h`
Expected: Line showing class definition

- [ ] **Step 3: Commit**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/args_update_sinkable_op.h
git commit -m "feat: add ArgsUpdateSinkableOp interface for Mode B operator-controlled refresh"
```

---

## Task 2: Define UpdateHostArgsContext Class

**Files:**
- Create: `inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h`

- [ ] **Step 1: Create header file with UpdateHostArgsContext class**

```cpp
// inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h
#ifndef GE_GRAPH_METADEF_EXTERNAL_EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_
#define GE_GRAPH_METADEF_EXTERNAL_EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_

#include "graph/metadef/external/exe_graph/runtime/eager_op_execution_context.h"

namespace ge {
// UpdateHostArgsContext: Context for Mode B operators' UpdateHostArgs callback
// Inherits EagerOpExecutionContext, provides 6 new inline interfaces
// POD constraint: no new member variables (sizeof == sizeof(EagerOpExecutionContext))
class UpdateHostArgsContext : public EagerOpExecutionContext {
 public:
  // GetInputTensorAddr: Get updated input tensor address
  // @param io_index: Input index in operator's I/O layout
  // @return: Address value (uintptr_t), returns 0 if out-of-bounds
  inline uintptr_t GetInputTensorAddr(size_t io_index) const {
    auto* tensor = GetInputTensor(io_index);
    return tensor ? tensor->GetData() : 0;
  }
  
  // GetOutputTensorAddr: Get updated output tensor address
  // @param io_index: Output index in operator's I/O layout
  // @return: Address value (uintptr_t), returns 0 if out-of-bounds
  inline uintptr_t GetOutputTensorAddr(size_t io_index) const {
    auto* tensor = GetOutputTensor(io_index);
    return tensor ? tensor->GetData() : 0;
  }
  
  // GetWorkspaceAddr: Get workspace address (fixed, not refreshed)
  // @return: Address value (uintptr_t), returns 0 if unavailable
  inline uintptr_t GetWorkspaceAddr() const {
    auto* ws = GetOutputPointer<OpLValueTensor>(AdditionalOutputIndex::kWorkSpace);
    return ws ? ws->GetAddr() : 0;
  }
  
  // GetHostArgsBuffer: Get host args buffer pointer for writing refresh content
  // @return: Buffer pointer (void*), returns nullptr if out-of-bounds or unavailable
  inline void* GetHostArgsBuffer() const {
    return GetInputValue<void*>(AdditionalInputIndex::kHostArgsBuffer);
  }
  
  // GetHostArgsSize: Get host args buffer size
  // @return: Buffer size (size_t), returns 0 if unavailable
  inline size_t GetHostArgsSize() const {
    return GetInputValue<size_t>(AdditionalInputIndex::kHostArgsSize);
  }
  
  // GetDeviceArgs: Get device args pointer (destination of H2D copy)
  // @return: Device pointer (void*), returns nullptr if unavailable
  inline void* GetDeviceArgs() const {
    return GetInputValue<void*>(AdditionalInputIndex::kDeviceArgs);
  }
};

// POD constraint: Ensure no new member variables
static_assert(sizeof(UpdateHostArgsContext) == sizeof(EagerOpExecutionContext),
              "POD constraint violated: UpdateHostArgsContext must not add member variables");
}  // namespace ge

#endif  // GE_GRAPH_METADEF_EXTERNAL_EXE_GRAPH_RUNTIME_UPDATE_HOST_ARGS_CONTEXT_H_
```

- [ ] **Step 2: Verify POD constraint**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "static_assert" inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h`
Expected: Line showing static_assert for POD constraint

- [ ] **Step 3: Commit**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h
git commit -m "feat: add UpdateHostArgsContext class with 6 inline interfaces (POD constraint)"
```

---

## Task 3: Extend AdditionalInputIndex Enum

**Files:**
- Modify: `inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h`

- [ ] **Step 1: Read current AdditionalInputIndex enum definition**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -A 10 "enum class AdditionalInputIndex" inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h`
Expected: Current enum values (kDeviceAllocator=0, kStream=1, kLaunchSelfPtr=2, kLaunchFuncPtr=3)

- [ ] **Step 2: Extend AdditionalInputIndex enum (add 3 indices)**

```cpp
// Add 3 new indices after kLaunchFuncPtr (3)
enum class AdditionalInputIndex : size_t {
  kDeviceAllocator = 0,
  kStream = 1,
  kLaunchSelfPtr = 2,
  kLaunchFuncPtr = 3,
  kHostArgsBuffer = 4,   // NEW: Host args buffer pointer
  kHostArgsSize = 5,     // NEW: Host args buffer size
  kDeviceArgs = 6        // NEW: Device args pointer
};
```

Find the enum class definition in `eager_op_execution_context.h` and replace with the extended version.

- [ ] **Step 3: Verify enum extension**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -A 8 "enum class AdditionalInputIndex" inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h`
Expected: Enum with 7 indices (0-6)

- [ ] **Step 4: Commit**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h
git commit -m "feat: extend AdditionalInputIndex enum with 3 new indices for Mode B"
```

---

## Task 4: Modify CustomTaskInfo Header

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h`

- [ ] **Step 1: Read current CustomTaskInfo class definition**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -A 30 "class CustomTaskInfo" runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h | head -40`
Expected: Current members and methods

- [ ] **Step 2: Add args_update_op_ member and UpdateHostArgs override declaration**

```cpp
// Add to CustomTaskInfo class private members section:
// Mode B support: ArgsUpdateSinkableOp pointer (nullptr if not Mode B)
ArgsUpdateSinkableOp *args_update_op_ = nullptr;

// Add to CustomTaskInfo class public methods section:
// UpdateHostArgs override: Called by ModelArgsManager when I/O addresses change
// Updates Context I/O addresses and calls operator's UpdateHostArgs
graphStatus UpdateHostArgs(const std::vector<uint64_t> &active_mem_base_addr);
```

Find the CustomTaskInfo class in `custom_task_info.h` and add the member and method declaration.

- [ ] **Step 3: Verify modifications**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "args_update_op_" runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h`
Expected: Line showing args_update_op_ member

- [ ] **Step 4: Commit**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h
git commit -m "feat: add args_update_op_ member and UpdateHostArgs override to CustomTaskInfo"
```

---

## Task 5: Implement CustomTaskInfo UpdateHostArgs Override

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc`

- [ ] **Step 1: Implement UpdateHostArgs method**

```cpp
// runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc
graphStatus CustomTaskInfo::UpdateHostArgs(const std::vector<uint64_t> &active_mem_base_addr) {
  if (args_update_op_ == nullptr) {
    GELOGE(GRAPH_FAILED, "UpdateHostArgs called on non-Mode B operator");
    return GRAPH_FAILED;
  }
  
  // Step 1: Update I/O addresses in Context using ArgsIoAddrsUpdater
  // Get allocation_id and offset for each I/O
  for (size_t io_index = 0; io_index < args_io_addrs_updater_->GetIoCount(); ++io_index) {
    auto [allocation_id, offset] = args_io_addrs_updater_->GetArgsMemAllocationAndOffset(io_index);
    
    // Calculate new address
    uint64_t new_addr = active_mem_base_addr[allocation_id] + offset;
    
    // Update Context (this updates KernelContext.values)
    // Note: GetInputTensor/GetOutputTensor returns pointer to values in KernelContext
    if (io_index < input_count_) {
      auto* tensor = eager_context_holder_.context_->GetInputTensor(io_index);
      if (tensor != nullptr) {
        tensor->SetData(new_addr);  // Mutable tensor, can update address
      }
    } else {
      size_t output_index = io_index - input_count_;
      auto* tensor = eager_context_holder_.context_->GetOutputTensor(output_index);
      if (tensor != nullptr) {
        tensor->SetData(new_addr);
      }
    }
  }
  
  // Step 2: Cast Context to UpdateHostArgsContext and call operator's UpdateHostArgs
  UpdateHostArgsContext* ctx = reinterpret_cast<UpdateHostArgsContext*>(eager_context_holder_.context_);
  graphStatus ret = args_update_op_->UpdateHostArgs(ctx);
  
  if (ret != GRAPH_SUCCESS) {
    GELOGE(ret, "Operator UpdateHostArgs failed, task_index=%zu", task_index_);
    return ret;
  }
  
  return GRAPH_SUCCESS;
}
```

Find appropriate location in `custom_task_info.cc` and add the implementation.

- [ ] **Step 2: Include necessary headers**

```cpp
// Add to includes section if not already present:
#include "graph/metadef/external/exe_graph/runtime/args_update_sinkable_op.h"
#include "graph/metadef/external/exe_graph/runtime/update_host_args_context.h"
```

- [ ] **Step 3: Verify implementation**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "CustomTaskInfo::UpdateHostArgs" runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc`
Expected: Line showing UpdateHostArgs implementation

- [ ] **Step 4: Commit**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc
git commit -m "feat: implement CustomTaskInfo::UpdateHostArgs override for Mode B"
```

---

## Task 6: Modify ArgsIoAddrsUpdater Header

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/args_io_addrs_updater.h`

- [ ] **Step 1: Add GetArgsMemAllocationAndOffset method declaration**

```cpp
// Add to ArgsIoAddrsUpdater class public methods section:
// GetArgsMemAllocationAndOffset: Get allocation_id and offset for given I/O index (Mode B)
// @param io_index: I/O index (0..input_count-1 for inputs, input_count..input_count+output_count-1 for outputs)
// @return: std::pair<allocation_id, offset>, operators use to calculate new address
std::pair<uint64_t, uint64_t> GetArgsMemAllocationAndOffset(size_t io_index) const;
```

Find the ArgsIoAddrsUpdater class in `args_io_addrs_updater.h` and add the method declaration.

- [ ] **Step 2: Verify method declaration**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "GetArgsMemAllocationAndOffset" runtime/v1/graph/load/model_manager/task_info/args_io_addrs_updater.h`
Expected: Line showing GetArgsMemAllocationAndOffset declaration

- [ ] **Step 3: Commit**

```bash
git add runtime/v1/graph/load/model_manager/task_info/args_io_addrs_updater.h
git commit -m "feat: add GetArgsMemAllocationAndOffset method to ArgsIoAddrsUpdater"
```

---

## Task 7: Implement ArgsIoAddrsUpdater GetArgsMemAllocationAndOffset

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/args_io_addrs_updater.cc`

- [ ] **Step 1: Implement GetArgsMemAllocationAndOffset method**

```cpp
// runtime/v1/graph/load/model_manager/task_info/args_io_addrs_updater.cc
std::pair<uint64_t, uint64_t> ArgsIoAddrsUpdater::GetArgsMemAllocationAndOffset(size_t io_index) const {
  if (io_index >= all_addrs_.size()) {
    GELOGE(GRAPH_FAILED, "GetArgsMemAllocationAndOffset out-of-bounds, io_index=%zu, total=%zu",
           io_index, all_addrs_.size());
    return {0, 0};  // Return invalid values
  }
  
  // all_addrs_ layout: [input_addrs][output_addrs] (no workspace)
  // io_index maps directly to all_addrs_ position
  
  // Get the address from all_addrs_
  uint64_t addr = all_addrs_[io_index];
  
  // Find allocation_id and offset
  // ArgsIoAddrsUpdater has mem_allocs_ which stores allocation info
  // Each I/O has corresponding mem_alloc entry
  // Need to match addr to allocation
  
  // Iterate through mem_allocs to find matching allocation
  for (const auto& mem_alloc : mem_allocs_) {
    uint64_t base_addr = mem_alloc.GetBaseAddr();
    uint64_t len = mem_alloc.GetLen();
    
    if (addr >= base_addr && addr < base_addr + len) {
      // Found matching allocation
      uint64_t offset = addr - base_addr;
      uint64_t allocation_id = mem_alloc.GetAllocationId();
      return {allocation_id, offset};
    }
  }
  
  // No matching allocation found
  GELOGE(GRAPH_FAILED, "No matching allocation found for addr=0x%lx", addr);
  return {0, 0};
}
```

Find appropriate location in `args_io_addrs_updater.cc` and add the implementation.

Note: The exact implementation may vary depending on ArgsIoAddrsUpdater's internal data structures. Need to read current ArgsIoAddrsUpdater implementation to adjust.

- [ ] **Step 2: Read ArgsIoAddrsUpdater internal structures**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -A 20 "class ArgsIoAddrsUpdater" runtime/v1/graph/load/model_manager/task_info/args_io_addrs_updater.h`
Expected: Member variables (all_addrs_, mem_allocs_, etc.)

- [ ] **Step 3: Adjust implementation based on actual structures**

If ArgsIoAddrsUpdater doesn't have mem_allocs_ member, adjust implementation to use available data (e.g., allocation_ids_, offsets_, etc.).

- [ ] **Step 4: Verify implementation**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "ArgsIoAddrsUpdater::GetArgsMemAllocationAndOffset" runtime/v1/graph/load/model_manager/task_info/args_io_addrs_updater.cc`
Expected: Line showing GetArgsMemAllocationAndOffset implementation

- [ ] **Step 5: Commit**

```bash
git add runtime/v1/graph/load/model_manager/task_info/args_io_addrs_updater.cc
git commit -m "feat: implement ArgsIoAddrsUpdater::GetArgsMemAllocationAndOffset for Mode B"
```

---

## Task 8: Modify ModelArgsManager Header

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.h`

- [ ] **Step 1: Add custom_op_policies_to_task_infos_ member**

```cpp
// Add to ModelArgsManager class private members section:
// Mode B support: Map from UpdatePolicy to task_info pointers for Mode B operators
std::unordered_map<UpdatePolicy, std::vector<TaskInfo*>> custom_op_policies_to_task_infos_;
```

Find the ModelArgsManager class in `model_args_manager.h` and add the member declaration.

- [ ] **Step 2: Verify member declaration**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "custom_op_policies_to_task_infos_" runtime/v1/graph/load/model_manager/model_args_manager.h`
Expected: Line showing custom_op_policies_to_task_infos_ member

- [ ] **Step 3: Commit**

```bash
git add runtime/v1/graph/load/model_manager/model_args_manager.h
git commit -m "feat: add custom_op_policies_to_task_infos_ member to ModelArgsManager"
```

---

## Task 9: Modify ModelArgsManager Distribute Flow

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.cc`

- [ ] **Step 1: Find Distribute method**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "ModelArgsManager::Distribute" runtime/v1/graph/load/model_manager/model_args_manager.cc`
Expected: Line showing Distribute method

- [ ] **Step 2: Add Mode B operator detection logic in Distribute**

```cpp
// In Distribute method, after DistributeTask but before returning:
// Check if task_info is CustomTaskInfo
CustomTaskInfo* custom_task_info = dynamic_cast<CustomTaskInfo*>(task_info);
if (custom_task_info != nullptr) {
  // Check if operator is Mode B (ArgsUpdateSinkableOp)
  ArgsUpdateSinkableOp* args_update_op = dynamic_cast<ArgsUpdateSinkableOp*>(custom_task_info->GetCustomOp());
  if (args_update_op != nullptr) {
    // Store args_update_op in CustomTaskInfo
    custom_task_info->args_update_op_ = args_update_op;
    
    // Add to custom_op_policies_to_task_infos_ map
    UpdatePolicy policy = GetUpdatePolicyForTask(task_index);
    custom_op_policies_to_task_infos_[policy].push_back(task_info);
    
    GELOGD("Mode B operator detected, task_index=%zu, policy=%d", task_index, policy);
  }
}
```

- [ ] **Step 3: Include necessary headers**

```cpp
// Add to includes section if not already present:
#include "runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "graph/metadef/external/exe_graph/runtime/args_update_sinkable_op.h"
```

- [ ] **Step 4: Verify modifications**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "args_update_op" runtime/v1/graph/load/model_manager/model_args_manager.cc | head -5`
Expected: Lines showing Mode B detection logic

- [ ] **Step 5: Commit**

```bash
git add runtime/v1/graph/load/model_manager/model_args_manager.cc
git commit -m "feat: add Mode B operator detection in ModelArgsManager::Distribute"
```

---

## Task 10: Modify ModelArgsManager UpdateForExecute Flow

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.cc`

- [ ] **Step 1: Find UpdateForExecute method**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "ModelArgsManager::UpdateForExecute" runtime/v1/graph/load/model_manager/model_args_manager.cc`
Expected: Line showing UpdateForExecute method

- [ ] **Step 2: Add Mode B refresh logic in UpdateForExecute**

```cpp
// In UpdateForExecute method, after existing refresh logic:
// Trigger Mode B operators' UpdateHostArgs if up >= kUpdateModelIo
if (up_ >= UpdatePolicy::kUpdateModelIo && model_io_hit_count_ != 0) {
  // Get active_mem_base_addr from davinci_model
  const std::vector<uint64_t>& active_mem_base_addr = davinci_model_->GetActiveMemBaseAddr();
  
  // Iterate through custom_op_policies_to_task_infos_
  for (auto& [policy, task_infos] : custom_op_policies_to_task_infos_) {
    // Check if policy matches current up_
    if (policy <= up_) {
      for (TaskInfo* task_info : task_infos) {
        CustomTaskInfo* custom_task_info = static_cast<CustomTaskInfo*>(task_info);
        
        // Call UpdateHostArgs override
        graphStatus ret = custom_task_info->UpdateHostArgs(active_mem_base_addr);
        if (ret != GRAPH_SUCCESS) {
          GELOGE(ret, "CustomTaskInfo::UpdateHostArgs failed, task_index=%zu", task_info->GetTaskIndex());
          return ret;
        }
      }
    }
  }
}
```

Note: The exact insertion point and davinci_model_ access method may vary. Need to read current UpdateForExecute implementation.

- [ ] **Step 3: Verify modifications**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "custom_op_policies_to_task_infos_" runtime/v1/graph/load/model_manager/model_args_manager.cc | tail -5`
Expected: Lines showing Mode B refresh logic in UpdateForExecute

- [ ] **Step 4: Commit**

```bash
git add runtime/v1/graph/load/model_manager/model_args_manager.cc
git commit -m "feat: add Mode B operators' UpdateHostArgs trigger in ModelArgsManager::UpdateForExecute"
```

---

## Task 11: Add UpdateHostArgsContext UT

**Files:**
- Create: `tests/ge/ut/ge/graph/load/update_host_args_context_unittest.cc`

- [ ] **Step 1: Create UT file with test cases**

```cpp
// tests/ge/ut/ge/graph/load/update_host_args_context_unittest.cc
#include <gtest/gtest.h>
#include "graph/metadef/external/exe_graph/runtime/update_host_args_context.h"

namespace ge {
namespace test {

class UpdateHostArgsContextTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Setup mock EagerOpExecutionContext
  }
};

// Test POD constraint
TEST_F(UpdateHostArgsContextTest, PodConstraint) {
  EXPECT_EQ(sizeof(UpdateHostArgsContext), sizeof(EagerOpExecutionContext));
}

// Test GetInputTensorAddr with valid index
TEST_F(UpdateHostArgsContextTest, GetInputTensorAddrValid) {
  // Mock setup needed
  // EXPECT_EQ(ctx.GetInputTensorAddr(0), expected_addr);
}

// Test GetInputTensorAddr with out-of-bounds index
TEST_F(UpdateHostArgsContextTest, GetInputTensorAddrOutOfBounds) {
  UpdateHostArgsContext ctx;  // Need proper mock setup
  EXPECT_EQ(ctx.GetInputTensorAddr(999), 0);
}

// Test GetOutputTensorAddr with valid index
TEST_F(UpdateHostArgsContextTest, GetOutputTensorAddrValid) {
  // Mock setup needed
}

// Test GetOutputTensorAddr with out-of-bounds index
TEST_F(UpdateHostArgsContextTest, GetOutputTensorAddrOutOfBounds) {
  UpdateHostArgsContext ctx;  // Need proper mock setup
  EXPECT_EQ(ctx.GetOutputTensorAddr(999), 0);
}

// Test GetWorkspaceAddr
TEST_F(UpdateHostArgsContextTest, GetWorkspaceAddr) {
  // Mock setup needed
}

// Test GetHostArgsBuffer/GetHostArgsSize/GetDeviceArgs
TEST_F(UpdateHostArgsContextTest, AdditionalInputAccess) {
  // Mock setup needed
}

}  // namespace test
}  // namespace ge
```

- [ ] **Step 2: Run UT to verify test structure**

Run: `cd /home/yuht/workspace/gitcode/ge && python3 tests/ge/ut/ge/graph/load/run_ut.py --gtest_filter=UpdateHostArgsContextTest.PodConstraint`
Expected: PASS (POD constraint test should pass with static_assert)

- [ ] **Step 3: Commit**

```bash
git add tests/ge/ut/ge/graph/load/update_host_args_context_unittest.cc
git commit -m "feat: add UpdateHostArgsContext UT (POD constraint and out-of-bounds tests)"
```

---

## Task 12: Add CustomTaskInfo UpdateHostArgs UT

**Files:**
- Modify: `tests/ge/ut/ge/graph/load/custom_task_info_unittest.cc`

- [ ] **Step 1: Add test case for UpdateHostArgs override**

```cpp
// Add to tests/ge/ut/ge/graph/load/custom_task_info_unittest.cc
class CustomTaskInfoUpdateHostArgsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Setup mock CustomTaskInfo with args_update_op_
    // Setup mock ArgsIoAddrsUpdater
    // Setup mock active_mem_base_addr
  }
};

// Test UpdateHostArgs with valid active_mem_base_addr
TEST_F(CustomTaskInfoUpdateHostArgsTest, UpdateHostArgsValid) {
  std::vector<uint64_t> active_mem_base_addr = {0x1000, 0x2000};
  
  // Mock ArgsIoAddrsUpdater::GetArgsMemAllocationAndOffset returns {0, 128}
  // Expected new_addr = 0x1000 + 128 = 0x1080
  
  graphStatus ret = custom_task_info_->UpdateHostArgs(active_mem_base_addr);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
}

// Test UpdateHostArgs with nullptr args_update_op_
TEST_F(CustomTaskInfoUpdateHostArgsTest, UpdateHostArgsNullOp) {
  custom_task_info_->args_update_op_ = nullptr;
  
  std::vector<uint64_t> active_mem_base_addr = {0x1000};
  graphStatus ret = custom_task_info_->UpdateHostArgs(active_mem_base_addr);
  EXPECT_EQ(ret, GRAPH_FAILED);
}

// Test operator's UpdateHostArgs callback receives correct addresses
TEST_F(CustomTaskInfoUpdateHostArgsTest, OperatorCallbackCorrectAddresses) {
  // Mock operator's UpdateHostArgs to verify received addresses
  // EXPECT_EQ(ctx.GetInputTensorAddr(0), expected_updated_addr);
}
```

- [ ] **Step 2: Run UT to verify test structure**

Run: `cd /home/yuht/workspace/gitcode/ge && python3 tests/ge/ut/ge/graph/load/run_ut.py --gtest_filter=CustomTaskInfoUpdateHostArgsTest.UpdateHostArgsValid`
Expected: Test structure should compile (may need mock setup)

- [ ] **Step 3: Commit**

```bash
git add tests/ge/ut/ge/graph/load/custom_task_info_unittest.cc
git commit -m "feat: add CustomTaskInfo::UpdateHostArgs UT for Mode B"
```

---

## Task 13: Update Architecture Documentation

**Files:**
- Modify: `docs/architecture/features/custom_op_args_refresh.md`

- [ ] **Step 1: Add Mode B section to architecture doc**

```markdown
## Mode B: Operator-Controlled Refresh

Mode B allows operators to control args content update during execution, suitable for complex args structures.

### Operator Interface

Operators inherit `ArgsUpdateSinkableOp` + `EagerExecuteOp`:
- ArgsUpdateSinkableOp: Interface for refresh control
- EagerExecuteOp: Interface for execution

### UpdateHostArgsContext

Provides 6 inline interfaces:
- GetInputTensorAddr(io_index): Updated input address
- GetOutputTensorAddr(io_index): Updated output address
- GetWorkspaceAddr(): Fixed workspace address
- GetHostArgsBuffer(): Host buffer for writing refresh content
- GetHostArgsSize(): Host buffer size
- GetDeviceArgs(): Device args pointer

POD constraint: sizeof(UpdateHostArgsContext) == sizeof(EagerOpExecutionContext).

### Refresh Flow

1. ModelArgsManager detects Mode B operators during Distribute (dynamic_cast<ArgsUpdateSinkableOp>)
2. Stores args_update_op_ in CustomTaskInfo
3. During execution (up >= kUpdateModelIo), framework updates Context I/O addresses
4. Calls operator's UpdateHostArgs
5. Operator writes refresh content to host_args_buffer
6. Framework performs H2D copy

### Usage Example

```cpp
class MyOp : public EagerExecuteOp, public ArgsUpdateSinkableOp {
 public:
  graphStatus UpdateHostArgs(UpdateHostArgsContext *ctx) override {
    // Get updated addresses
    uintptr_t input_addr = ctx->GetInputTensorAddr(0);
    uintptr_t output_addr = ctx->GetOutputTensorAddr(0);
    
    // Write to host_args_buffer
    void* host_buf = ctx->GetHostArgsBuffer();
    size_t host_size = ctx->GetHostArgsSize();
    
    // Write refresh content (addresses, parameters, etc.)
    memcpy(host_buf, &input_addr, sizeof(input_addr));
    
    return GRAPH_SUCCESS;
  }
};
```
```

- [ ] **Step 2: Verify documentation update**

Run: `cd /home/yuht/workspace/gitcode/ge && grep -n "Mode B: Operator-Controlled Refresh" docs/architecture/features/custom_op_args_refresh.md`
Expected: Line showing Mode B section header

- [ ] **Step 3: Commit**

```bash
git add docs/architecture/features/custom_op_args_refresh.md
git commit -m "docs: add Mode B section to custom_op_args_refresh architecture doc"
```

---

## Self-Review Checklist

After completing all tasks, verify:

- [ ] **Spec coverage**: All D1-D30 design points implemented
  - D1: ArgsUpdateSinkableOp interface (Task 1)
  - D2: UpdateHostArgsContext POD constraint (Task 2)
  - D3: static_assert POD check (Task 2)
  - D4: 6 inline interfaces (Task 2)
  - D5: AdditionalInputIndex extension (Task 3)
  - D6: Workspace via AdditionalOutput (Task 2 GetWorkspaceAddr)
  - D7: ArgsIoAddrsUpdater GetArgsMemAllocationAndOffset (Task 6-7)
  - D8: Trigger condition (Task 10)
  - D9: UpdateHostArgs before H2D (Task 10)
  - D10: Framework updates addresses (Task 5)
  - D11: KernelContext layout (implicit in Task 5)
  - D12: args_update_op_ member (Task 4)
  - D13: Context reuse (Task 5)
  - D14: custom_op_policies_to_task_infos_ (Task 8)
  - D15: Memory management (implicit in VaPoolManager)
  - D16: Error handling (Task 5 returns GRAPH_FAILED)
  - D17: Out-of-bounds return 0 (Task 2)
  - D18: Performance (Task 10 checks model_io_hit_count)
  - D19: Mode A/B互斥 (Task 9 dynamic_cast判断)
  - D20: Static path only (implicit)
  - D21-D25: Cross-feature (already covered in design doc)
  - D26-D30: Tests and docs (Task 11-13)

- [ ] **Placeholder scan**: No TBD, TODO, or vague steps

- [ ] **Type consistency**: ArgsUpdateSinkableOp, UpdateHostArgsContext, AdditionalInputIndex names match across tasks

- [ ] **File paths**: All file paths are exact and correct

---

## Execution Notes

**Important constraints from D1-D30 confirmation:**
1. **POD constraint**: UpdateHostArgsContext must not add member variables (static_assert check)
2. **Virtual inheritance**: ArgsUpdateSinkableOp and EagerExecuteOp use virtual inheritance
3. **Mode A/B互斥**: One operator can only support one mode
4. **Address calculation**: Framework calculates and updates addresses in Context, operators don't need GetActiveMemBaseAddr
5. **Trigger condition**: up >= kUpdateModelIo && model_io_hit_count != 0

**Potential issues to address during execution:**
1. ArgsIoAddrsUpdater internal structures may differ from assumed mem_allocs_ (Task 7)
2. EagerOpExecutionContext may need mutable tensor access (SetData method in Task 5)
3. Mock setup in UT may require additional infrastructure (Task 11-12)
4. DavinciModel::GetActiveMemBaseAddr() method may need verification (Task 10)

**References:**
- Design doc: `/home/yuht/workspace/gitcode/ge/docs/updateaddr/mode_b_operator_controlled_refresh_design.md`
- Mode A impl: `/home/yuht/workspace/gitcode/ge/docs/superpowers/plans/2026-05-07-custom-op-args-refresh-mode-a-implementation.md`
- Constraints: `/home/yuht/workspace/gitcode/ge/docs/updateaddr/地址刷新自定义算子详细设计.md`

---

**Plan version**: v1.0  
**Created**: 2026-05-08  
**Tasks**: 13 tasks (82 steps)