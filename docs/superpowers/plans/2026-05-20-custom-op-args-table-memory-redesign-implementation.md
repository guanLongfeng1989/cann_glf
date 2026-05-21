# Custom Op Args Table Memory Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Redesign custom op args table memory allocation mechanism: remove VaPoolManager, implement reserved/extra allocation in ModelArgsManager

**Architecture:** Reserved allocation during ParseModelTaskDef/AllocModelArgs, extra allocation fallback during MallocAndSetDevArgsImpl, batch integration via IntegrateCustomOpArgs

**Tech Stack:** C++11, GE runtime V1, aclrtMemcpyAsync, std::array/std::unordered_map

---

## File Structure

**Create:**
- None (all modifications to existing files)

**Modify:**
- `runtime/v1/graph/load/model_manager/model_args_manager.h`: Add ArgsAllocationResult, ExtraArgsPool, ReservedSegmentInfo structures, placement field to H2DCopyArg, GetArgsAllocationResults virtual function to TaskInfo base class
- `runtime/v1/graph/load/model_manager/model_args_manager.cc`: Implement ParseModelTaskDef reserved statistics, AllocModelArgs reserved allocation, AllocateArgsTable interface, IntegrateCustomOpArgs logic, UpdateForExecute extra memory refresh
- `runtime/v1/graph/load/model_manager/task_info/task_info.h`: Add GetArgsAllocationResults virtual function (default returns empty)
- `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h`: Add args_allocation_results_ member, override GetArgsAllocationResults
- `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc`: Modify MallocAndSetDevArgsImpl to call AllocateArgsTable, remove VaPoolManager usage

**Delete:**
- `runtime/v1/graph/load/model_manager/va_pool_manager.h`: Remove entire file
- `runtime/v1/graph/load/model_manager/va_pool_manager.cc`: Remove entire file

**Test:**
- `tests/ut/runtime/v1/graph/load/model_manager/model_args_manager_unittest.cc`: Add AllocateArgsTable tests
- `tests/ut/runtime/v1/graph/load/model_manager/task_info/custom_task_info_unittest.cc`: Add args_allocation_results tests

---

## Task 1: Define New Data Structures

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.h:103-107` (H2DCopyArg)
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.h` (add structures after line 143)

- [ ] **Step 1: Add ArgsPlacement enum verification**

Check existing ArgsPlacement enum definition in model_args_manager.h:

```cpp
// Verify this exists (should be in def_types.h or similar)
enum class ArgsPlacement : size_t {
  kArgsPlacementHbm = 0,
  kArgsPlacementTs = 1,
  // ... other placements
  kEnd = 2  // or appropriate end value
};
```

Run: `grep -n "ArgsPlacement" runtime/v1/graph/load/model_manager/model_args_manager.h`
Expected: Found enum definition or include statement

- [ ] **Step 2: Add placement field to H2DCopyArg**

```cpp
struct H2DCopyArg {
  uint64_t len;
  uint64_t device_addr;
  void *host_addr;
  ArgsPlacement placement;  // NEW: identifies which placement this h2d_copy_arg belongs to
};
```

Edit: Replace lines 103-107 in model_args_manager.h

- [ ] **Step 3: Add ArgsAllocationResult structure**

After line 143 (after ModelArgsRefreshInfo struct), add:

```cpp
struct ArgsAllocationResult {
  void *host_addr;           // host args address
  uint64_t device_addr;      // device args address
  size_t size;               // args size
  ArgsPlacement placement;   // args placement
  bool is_from_reserved;     // whether allocated from reserved segment
  uint32_t extra_pool_index; // extra memory pool index (valid when is_from_reserved=false)
};
```

- [ ] **Step 4: Add ExtraArgsPool structure**

After ArgsAllocationResult, add:

```cpp
struct ExtraArgsPool {
  std::unique_ptr<uint8_t[]> host_addr;  // host memory
  uint64_t device_addr;                   // device memory address
  size_t total_size;                      // total size
  size_t allocated_offset;                // allocated offset
  ArgsPlacement placement;                // memory placement
};
```

- [ ] **Step 5: Add ReservedSegmentInfo structure**

After ExtraArgsPool, add:

```cpp
struct ReservedSegmentInfo {
  size_t start_offset;      // reserved segment start offset (relative to model_args base address)
  size_t total_size;        // reserved segment total size (capacity)
  size_t current_offset;    // reserved segment current allocation offset (next allocation start position)
};
```

- [ ] **Step 6: Add new member variables to ModelArgsManager class**

In ModelArgsManager private section (after existing members), add:

```cpp
// Reserved segment info (by placement)
std::array<ReservedSegmentInfo, static_cast<size_t>(ArgsPlacement::kEnd)> reserved_segments_;

// Extra memory pools
std::vector<ExtraArgsPool> extra_args_pools_;

// Extra segment refresh data (unified kUpdateModelIo policy)
std::unordered_map<UpdatePolicy, std::vector<ArgsUpdateData>> extra_policy_to_update_datas_;

// Mode B task_info mapping
std::unordered_map<UpdatePolicy, std::vector<TaskInfo*>> custom_op_policies_to_task_infos_;

// Has custom op flag
bool has_custom_op_ = false;
```

- [ ] **Step 7: Add AllocateArgsTable interface declaration**

In ModelArgsManager public section (after IntegrateCustomOpArgs), add:

```cpp
// Allocate args table memory: reserved first, extra fallback
Status AllocateArgsTable(size_t size, ArgsPlacement placement, ArgsAllocationResult &result);
```

- [ ] **Step 8: Commit data structures**

```bash
git add runtime/v1/graph/load/model_manager/model_args_manager.h
git commit -m "feat: add data structures for custom op args table memory redesign

- Add ArgsAllocationResult structure for allocation results
- Add ExtraArgsPool structure for extra memory pool management
- Add ReservedSegmentInfo structure for reserved segment tracking
- Add placement field to H2DCopyArg for placement identification
- Add new member variables to ModelArgsManager class
- Add AllocateArgsTable interface declaration"
```

---

## Task 2: Add GetArgsAllocationResults Virtual Function to TaskInfo

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/task_info.h`

- [ ] **Step 1: Locate TaskInfo class definition**

Run: `grep -n "class TaskInfo" runtime/v1/graph/load/model_manager/task_info/task_info.h`
Expected: Found class definition line number

- [ ] **Step 2: Read TaskInfo public section**

Read task_info.h around class definition to find public section location.

- [ ] **Step 3: Add GetArgsAllocationResults virtual function**

In TaskInfo public section, add:

```cpp
// Returns args_allocation_results_, non-custom op returns empty vector
virtual const std::vector<ArgsAllocationResult>& GetArgsAllocationResults() const {
  static const std::vector<ArgsAllocationResult> empty_results;
  return empty_results;
}
```

Note: Need to forward declare ArgsAllocationResult or include model_args_manager.h

- [ ] **Step 4: Add include if needed**

If ArgsAllocationResult not visible, add include at top of task_info.h:

```cpp
#include "graph/load/model_manager/model_args_manager.h"  // for ArgsAllocationResult
```

- [ ] **Step 5: Commit TaskInfo modification**

```bash
git add runtime/v1/graph/load/model_manager/task_info/task_info.h
git commit -m "feat: add GetArgsAllocationResults virtual function to TaskInfo

- TaskInfo base class provides virtual function, default returns empty vector
- ModelArgsManager can access data through base class interface
- No need for dynamic_cast to CustomTaskInfo"
```

---

## Task 3: Add args_allocation_results_ to CustomTaskInfo

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h`
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc`

- [ ] **Step 1: Add args_allocation_results_ member to CustomTaskInfo**

In custom_task_info.h private section (after segment_id_vec_), add:

```cpp
std::vector<ArgsAllocationResult> args_allocation_results_;
```

- [ ] **Step 2: Override GetArgsAllocationResults in CustomTaskInfo**

In custom_task_info.h public section (after GetVaPoolArgsInfo), add:

```cpp
const std::vector<ArgsAllocationResult>& GetArgsAllocationResults() const override {
  return args_allocation_results_;
}
```

- [ ] **Step 3: Remove segment_id_vec_ member**

Delete line containing `std::vector<uint32_t> segment_id_vec_;` (no longer needed)

- [ ] **Step 4: Remove GetSegmentIdVec function**

Delete line containing `const std::vector<uint32_t>& GetSegmentIdVec() const { return segment_id_vec_; }` (no longer needed)

- [ ] **Step 5: Commit CustomTaskInfo header modifications**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h
git commit -m "feat: add args_allocation_results_ to CustomTaskInfo

- Add args_allocation_results_ member to track allocation results
- Override GetArgsAllocationResults to return actual results
- Remove segment_id_vec_ (no VaPoolManager concept)
- Remove GetSegmentIdVec (no longer needed)"
```

---

## Task 4: Implement ParseModelTaskDef Reserved Statistics

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.cc`

- [ ] **Step 1: Find ParseModelTaskDef function**

Run: `grep -n "Status ModelArgsManager::ParseModelTaskDef" runtime/v1/graph/load/model_manager/model_args_manager.cc`
Expected: Found function definition

- [ ] **Step 2: Read ParseModelTaskDef implementation**

Read model_args_manager.cc to understand current ParseModelTaskDef flow.

- [ ] **Step 3: Add reserved statistics logic at beginning**

At the beginning of ParseModelTaskDef, add:

```cpp
// Initialize reserved_segments_ total_size to 0
for (size_t i = 0; i < static_cast<size_t>(ArgsPlacement::kEnd); ++i) {
  reserved_segments_[i].total_size = 0;
  reserved_segments_[i].start_offset = 0;
  reserved_segments_[i].current_offset = 0;
}
has_custom_op_ = false;
```

- [ ] **Step 4: Add custom op statistics in task loop**

Inside task loop (where task_def is iterated), add:

```cpp
// Check if this task is custom op
if (IsCustomTask(task_def)) {
  // Get op_desc from task_def
  OpDescPtr op_desc = GetOpDescFromTaskDef(task_def);
  if (op_desc != nullptr) {
    size_t input_count = op_desc->GetInputsSize();
    size_t output_count = op_desc->GetOutputsSize();
    // Formula: (input + output + 16) * 8
    size_t args_size = (input_count + output_count + 16UL) * 8UL;
    
    // Get placement from op_desc
    ArgsPlacement placement = GetArgsPlacementFromOpDesc(op_desc);
    
    // Accumulate to reserved_segments_
    reserved_segments_[static_cast<size_t>(placement)].total_size += args_size;
    has_custom_op_ = true;
  }
}
```

- [ ] **Step 5: Add helper functions if needed**

If IsCustomTask or GetArgsPlacementFromOpDesc not exists, implement:

```cpp
bool IsCustomTask(const domi::TaskDef &task_def) {
  return task_def.type() == domi::TaskDef::kCustom;
}

ArgsPlacement GetArgsPlacementFromOpDesc(const OpDescPtr &op_desc) {
  // Default to HBM, can be extended
  return ArgsPlacement::kArgsPlacementHbm;
}
```

- [ ] **Step 6: Commit ParseModelTaskDef modification**

```bash
git add runtime/v1/graph/load/model_manager/model_args_manager.cc
git commit -m "feat: implement ParseModelTaskDef reserved statistics

- Initialize reserved_segments_ at beginning
- Accumulate reserved size for each custom op
- Formula: (input + output + 16) * 8
- Set has_custom_op_ flag when custom op found"
```

---

## Task 5: Implement AllocModelArgs Reserved Allocation

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.cc`

- [ ] **Step 1: Find AllocModelArgs function**

Run: `grep -n "Status ModelArgsManager::AllocModelArgs" runtime/v1/graph/load/model_manager/model_args_manager.cc`
Expected: Found function definition

- [ ] **Step 2: Read AllocModelArgs implementation**

Read model_args_manager.cc to understand current AllocModelArgs flow.

- [ ] **Step 3: Modify model_args allocation to include reserved**

In AllocModelArgs where model_args are allocated, modify:

```cpp
// Original: allocate built_in_len only
// New: allocate total_len = built_in_len + reserved_len

for (size_t placement_idx = 0; placement_idx < static_cast<size_t>(ArgsPlacement::kEnd); ++placement_idx) {
  ArgsPlacement placement = static_cast<ArgsPlacement>(placement_idx);
  
  // Get built_in_len from layout
  size_t built_in_len = layout.GetBuiltInArgsLen(placement_idx);  // or equivalent
  
  // Add reserved_len if has_custom_op_
  size_t reserved_len = has_custom_op_ ? reserved_segments_[placement_idx].total_size : 0UL;
  size_t total_len = built_in_len + reserved_len;
  
  if (total_len > 0UL) {
    ModelArgs model_args;
    model_args.placement = placement;
    
    // Allocate host memory
    model_args.model_args_host_addr = ge::MakeUnique<uint8_t[]>(total_len);
    GE_ASSERT_NOTNULL(model_args.model_args_host_addr);
    
    // Allocate device memory
    model_args.model_args_device_addr = MallocDeviceMemory(total_len, placement);
    GE_ASSERT_TRUE(model_args.model_args_device_addr != 0U);
    
    // Record reserved segment info if reserved_len > 0
    if (reserved_len > 0UL) {
      reserved_segments_[placement_idx].start_offset = built_in_len;
      reserved_segments_[placement_idx].current_offset = built_in_len;
      // total_size already set in ParseModelTaskDef
    }
    
    model_args_.push_back(std::move(model_args));
    model_args_len_.push_back(total_len);
  }
}
```

- [ ] **Step 4: Verify layout interface**

Check if layout.GetBuiltInArgsLen exists, if not find equivalent method.

- [ ] **Step 5: Commit AllocModelArgs modification**

```bash
git add runtime/v1/graph/load/model_manager/model_args_manager.cc
git commit -m "feat: implement AllocModelArgs reserved allocation

- Calculate total_len = built_in_len + reserved_len
- Allocate host + device memory in one shot
- Record reserved segment start_offset and current_offset
- Avoid re-allocation during Distribute"
```

---

## Task 6: Implement AllocateArgsTable Interface

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.cc`

- [ ] **Step 1: Add AllocateArgsTable implementation**

Add new function after IntegrateCustomOpArgs:

```cpp
Status ModelArgsManager::AllocateArgsTable(size_t size, ArgsPlacement placement, ArgsAllocationResult &result) {
  size_t placement_idx = static_cast<size_t>(placement);
  ReservedSegmentInfo &info = reserved_segments_[placement_idx];
  
  // 1. Try reserved segment first
  if (info.current_offset + size <= info.start_offset + info.total_size) {
    // Find corresponding model_args
    ModelArgs *args = nullptr;
    for (auto &model_arg : model_args_) {
      if (model_arg.placement == placement) {
        args = &model_arg;
        break;
      }
    }
    GE_ASSERT_NOTNULL(args);
    
    result.host_addr = args->model_args_host_addr.get() + info.current_offset;
    result.device_addr = args->model_args_device_addr + info.current_offset;
    result.size = size;
    result.placement = placement;
    result.is_from_reserved = true;
    result.extra_pool_index = 0U;
    info.current_offset += size;
    return SUCCESS;
  }
  
  // 2. Try existing extra_args_pools
  for (size_t i = 0UL; i < extra_args_pools_.size(); ++i) {
    auto &pool = extra_args_pools_[i];
    if (pool.placement == placement && pool.allocated_offset + size <= pool.total_size) {
      result.host_addr = pool.host_addr.get() + pool.allocated_offset;
      result.device_addr = pool.device_addr + pool.allocated_offset;
      result.size = size;
      result.placement = placement;
      result.is_from_reserved = false;
      result.extra_pool_index = static_cast<uint32_t>(i);
      pool.allocated_offset += size;
      return SUCCESS;
    }
  }
  
  // 3. Create new extra_args_pool
  constexpr size_t kMinExtraArgsSize = 4UL * 1024UL;  // 4KB minimum
  size_t extra_size = std::max(info.total_size / 2UL, kMinExtraArgsSize);
  if (extra_size < size) {
    extra_size = size;
  }
  
  ExtraArgsPool new_pool;
  new_pool.placement = placement;
  new_pool.total_size = extra_size;
  new_pool.allocated_offset = size;  // allocate immediately
  new_pool.host_addr = ge::MakeUnique<uint8_t[]>(extra_size);
  GE_ASSERT_NOTNULL(new_pool.host_addr);
  new_pool.device_addr = MallocDeviceMemory(extra_size, placement);
  GE_ASSERT_TRUE(new_pool.device_addr != 0U);
  
  uint32_t pool_index = static_cast<uint32_t>(extra_args_pools_.size());
  extra_args_pools_.push_back(std::move(new_pool));
  
  result.host_addr = extra_args_pools_[pool_index].host_addr.get();
  result.device_addr = extra_args_pools_[pool_index].device_addr;
  result.size = size;
  result.placement = placement;
  result.is_from_reserved = false;
  result.extra_pool_index = pool_index;
  
  return SUCCESS;
}
```

- [ ] **Step 2: Add MallocDeviceMemory helper if needed**

If MallocDeviceMemory not exists, implement:

```cpp
uint64_t ModelArgsManager::MallocDeviceMemory(size_t size, ArgsPlacement placement) {
  void *device_addr = nullptr;
  aclError ret = aclrtMalloc(&device_addr, size, ACL_MEMORY_MALLOC_HUGE_FIRST);
  GE_ASSERT_TRUE(ret == ACL_SUCCESS);
  return PtrToValue(device_addr);
}
```

- [ ] **Step 3: Commit AllocateArgsTable implementation**

```bash
git add runtime/v1/graph/load/model_manager/model_args_manager.cc
git commit -m "feat: implement AllocateArgsTable interface

- Reserved segment allocation first
- Existing extra_args_pools fallback second
- New extra_args_pool creation third
- Minimum extra memory size 4KB
- Track placement in ArgsAllocationResult"
```

---

## Task 7: Modify CustomTaskInfo MallocAndSetDevArgsImpl

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc`

- [ ] **Step 1: Find MallocAndSetDevArgsImpl implementations**

Run: `grep -n "CustomTaskInfo::MallocAndSetDevArgsImpl" runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc`
Expected: Found two implementations (Mode A and Mode B)

- [ ] **Step 2: Read existing MallocAndSetDevArgsImpl**

Read custom_task_info.cc to understand current VaPoolManager usage.

- [ ] **Step 3: Modify Mode A MallocAndSetDevArgsImpl**

Replace VaPoolManager::Allocate with AllocateArgsTable:

```cpp
gert::KernelArgs* CustomTaskInfo::MallocAndSetDevArgsImpl(gert::AnnotatedKernelArgs &args) {
  ArgsAllocationResult result;
  GE_ASSERT_SUCCESS(davinci_model_->GetModelArgsManager().AllocateArgsTable(
      args.GetSize(), args_placement_, result));
  
  // Copy args data
  std::memcpy(result.host_addr, args.GetData(), args.GetSize());
  
  // Add to kernel_args vectors
  kernel_args_host_vec_.push_back({result.host_addr, args.GetSize(), gert::Placement::kHost});
  kernel_args_device_vec_.push_back({result.device_addr, args.GetSize(), gert::Placement::kDevice});
  
  // Save allocation result
  args_allocation_results_.push_back(result);
  
  return &(kernel_args_device_vec_.back());
}
```

- [ ] **Step 4: Modify Mode B MallocAndSetDevArgsImpl**

Replace VaPoolManager::Allocate with AllocateArgsTable:

```cpp
gert::KernelArgs* CustomTaskInfo::MallocAndSetDevArgsImpl(void *host_args, size_t args_size) {
  ArgsAllocationResult result;
  GE_ASSERT_SUCCESS(davinci_model_->GetModelArgsManager().AllocateArgsTable(
      args_size, args_placement_, result));
  
  // Copy args data
  std::memcpy(result.host_addr, host_args, args_size);
  
  // Add to kernel_args vectors
  kernel_args_host_vec_.push_back({result.host_addr, args_size, gert::Placement::kHost});
  kernel_args_device_vec_.push_back({result.device_addr, args_size, gert::Placement::kDevice});
  
  // Save allocation result
  args_allocation_results_.push_back(result);
  
  return &(kernel_args_device_vec_.back());
}
```

- [ ] **Step 5: Remove PopulateVaPoolArgsInfo function**

Delete PopulateVaPoolArgsInfo implementation (no longer needed).

- [ ] **Step 6: Remove GetVaPoolArgsInfo implementation**

Delete GetVaPoolArgsInfo implementation (no longer needed).

- [ ] **Step 7: Commit CustomTaskInfo modifications**

```bash
git add runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc
git commit -m "feat: modify CustomTaskInfo to use AllocateArgsTable

- Replace VaPoolManager::Allocate with ModelArgsManager::AllocateArgsTable
- Save ArgsAllocationResult for later H2D merge
- Remove PopulateVaPoolArgsInfo (no VaPoolManager)
- Remove GetVaPoolArgsInfo (no VaPoolManager)
- Support multiple malloc (HCCL operators)"
```

---

## Task 8: Modify OnTaskDistributed to Remove VaPoolArgsInfo Collection

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.cc`

- [ ] **Step 1: Find OnTaskDistributed implementation**

Run: `grep -n "Status ModelArgsManager::OnTaskDistributed" runtime/v1/graph/load/model_manager/model_args_manager.cc`
Expected: Found function definition

- [ ] **Step 2: Read OnTaskDistributed implementation**

Read model_args_manager.cc to understand current VaPoolArgsInfo collection logic.

- [ ] **Step 3: Remove VaPoolArgsInfo collection**

Delete logic that collects VaPoolArgsInfo:

```cpp
// DELETE: VaPoolArgsInfo collection
// auto va_pool_args_info = task_info->GetVaPoolArgsInfo();
// for (auto &info : va_pool_args_info) {
//   segment_to_args_[info.segment_id].push_back(info);
// }
```

- [ ] **Step 4: Keep Mode B task_info collection**

Ensure Mode B task_info collection logic remains:

```cpp
// Mode B: need separate refresh callback
if (task_info->NeedArgsRefresh()) {
  UpdatePolicy policy = kUpdateModelIo;
  custom_op_policies_to_task_infos_[policy].push_back(const_cast<TaskInfo*>(task_info));
}
```

- [ ] **Step 5: Commit OnTaskDistributed modification**

```bash
git add runtime/v1/graph/load/model_manager/model_args_manager.cc
git commit -m "feat: remove VaPoolArgsInfo collection from OnTaskDistributed

- Delete segment_to_args_ collection logic
- Keep Mode B task_info collection (NeedArgsRefresh)
- IntegrateCustomOpArgs uses GetArgsAllocationResults directly"
```

---

## Task 9: Implement IntegrateCustomOpArgs

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.cc`

- [ ] **Step 1: Find IntegrateCustomOpArgs implementation**

Run: `grep -n "Status ModelArgsManager::IntegrateCustomOpArgs" runtime/v1/graph/load/model_manager/model_args_manager.cc`
Expected: Found existing placeholder or need to implement

- [ ] **Step 2: Implement IntegrateCustomOpArgs**

Replace or add implementation:

```cpp
Status ModelArgsManager::IntegrateCustomOpArgs() {
  // 1. Collect args_allocation_results_ from all TaskInfo
  std::unordered_map<size_t, std::vector<ArgsAllocationResult>> task_reserved_results;
  std::unordered_map<size_t, std::vector<ArgsAllocationResult>> task_extra_results;
  
  for (size_t i = 0UL; i < task_list_ptr_->size(); ++i) {
    const auto &results = task_list_ptr_->at(i)->GetArgsAllocationResults();
    if (results.empty()) {
      continue;
    }
    
    for (const auto &result : results) {
      if (result.is_from_reserved) {
        task_reserved_results[i].push_back(result);
      } else {
        task_extra_results[i].push_back(result);
      }
    }
  }
  
  // 2. Reserved memory: expand h2d_copy_data.len for each placement
  for (size_t placement_idx = 0UL; placement_idx < static_cast<size_t>(ArgsPlacement::kEnd); ++placement_idx) {
    ArgsPlacement placement = static_cast<ArgsPlacement>(placement_idx);
    ReservedSegmentInfo &info = reserved_segments_[placement_idx];
    size_t reserved_used = info.current_offset - info.start_offset;
    
    if (reserved_used == 0UL) {
      continue;
    }
    
    // Find model_args for this placement
    ModelArgs *args = nullptr;
    for (auto &model_arg : model_args_) {
      if (model_arg.placement == placement) {
        args = &model_arg;
        break;
      }
    }
    GE_ASSERT_NOTNULL(args);
    
    // Expand h2d_copy_data.len for each policy
    for (size_t policy = 0UL; policy < static_cast<size_t>(kUpdatePolicyEnd); ++policy) {
      auto &model_data = update_policies_to_model_data_[policy];
      if (model_data == nullptr) {
        // May need to create new ArgsUpdateData if this placement/policy combo exists
        continue;
      }
      
      // Find h2d_copy_data for this placement
      for (auto &h2d_arg : model_data->h2d_copy_datas) {
        if (h2d_arg.placement == placement) {
          h2d_arg.len += reserved_used;
          break;
        }
      }
      
      // Fill update_datas for reserved memory
      for (const auto &[task_index, reserved_results] : task_reserved_results) {
        UpdateHostArgsArg update_arg;
        update_arg.task_index = task_index;
        update_arg.task_info = task_list_ptr_->at(task_index).get();
        
        for (const auto &result : reserved_results) {
          if (result.placement == placement) {
            HostArg host_arg;
            host_arg.addr = result.host_addr;
            host_arg.len = static_cast<int64_t>(result.size);
            host_arg.placement = result.placement;
            update_arg.host_args.push_back(host_arg);
          }
        }
        
        if (!update_arg.host_args.empty()) {
          model_data->update_datas.push_back(update_arg);
        }
      }
    }
  }
  
  // 3. Extra memory: create ArgsUpdateData for each pool
  auto &extra_datas = extra_policy_to_update_datas_[kUpdateModelIo];
  for (size_t pool_index = 0UL; pool_index < extra_args_pools_.size(); ++pool_index) {
    const auto &pool = extra_args_pools_[pool_index];
    if (pool.allocated_offset == 0UL) {
      continue;
    }
    
    ArgsUpdateData update_data;
    update_data.h2d_copy_datas.push_back({
      pool.allocated_offset,
      pool.device_addr,
      pool.host_addr.get(),
      pool.placement
    });
    
    // Fill update_datas for extra memory
    for (const auto &[task_index, extra_results] : task_extra_results) {
      UpdateHostArgsArg update_arg;
      update_arg.task_index = task_index;
      update_arg.task_info = task_list_ptr_->at(task_index).get();
      
      for (const auto &result : extra_results) {
        if (result.extra_pool_index == static_cast<uint32_t>(pool_index)) {
          HostArg host_arg;
          host_arg.addr = result.host_addr;
          host_arg.len = static_cast<int64_t>(result.size);
          host_arg.placement = result.placement;
          update_arg.host_args.push_back(host_arg);
        }
      }
      
      if (!update_arg.host_args.empty()) {
        update_data.update_datas.push_back(update_arg);
      }
    }
    
    extra_datas.push_back(std::move(update_data));
  }
  
  return SUCCESS;
}
```

- [ ] **Step 3: Commit IntegrateCustomOpArgs implementation**

```bash
git add runtime/v1/graph/load/model_manager/model_args_manager.cc
git commit -m "feat: implement IntegrateCustomOpArgs logic

- Collect ArgsAllocationResults from all TaskInfo
- Reserved memory: expand h2d_copy_data.len for each placement
- Extra memory: create ArgsUpdateData for each pool
- Fill update_datas for both reserved and extra memory"
```

---

## Task 10: Modify UpdateForExecute for Extra Memory Refresh

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_args_manager.cc`

- [ ] **Step 1: Find UpdateForExecute implementation**

Run: `grep -n "Status ModelArgsManager::UpdateForExecute" runtime/v1/graph/load/model_manager/model_args_manager.cc`
Expected: Found function definition

- [ ] **Step 2: Read UpdateForExecute implementation**

Read model_args_manager.cc to understand current H2D refresh logic.

- [ ] **Step 3: Add extra memory H2D refresh**

After existing H2D refresh logic (for reserved/model_args), add:

```cpp
// Extra memory refresh: unified kUpdateModelIo policy
if (up >= kUpdateModelIo) {
  auto &extra_datas = extra_policy_to_update_datas_[kUpdateModelIo];
  for (auto &update_data : extra_datas) {
    for (auto &h2d_arg : update_data.h2d_copy_datas) {
      aclError ret = aclrtMemcpyAsync(h2d_arg.device_addr, h2d_arg.len,
                                       h2d_arg.host_addr, h2d_arg.len,
                                       ACL_MEMCPY_HOST_TO_DEVICE, stm);
      GE_ASSERT_TRUE(ret == ACL_SUCCESS);
    }
  }
}
```

- [ ] **Step 4: Ensure Mode B UpdateHostArgs call exists**

Verify that Mode B UpdateHostArgs call exists:

```cpp
// Mode B: trigger UpdateHostArgs callback
for (auto &entry : custom_op_policies_to_task_infos_) {
  for (auto task_info : entry.second) {
    task_info->UpdateHostArgs(active_mem_base_addr, active_mem_size);
  }
}
```

- [ ] **Step 5: Commit UpdateForExecute modification**

```bash
git add runtime/v1/graph/load/model_manager/model_args_manager.cc
git commit -m "feat: add extra memory H2D refresh to UpdateForExecute

- Extra memory unified kUpdateModelIo policy
- H2D copy when policy >= kUpdateModelIo
- Mode B UpdateHostArgs through custom_op_policies_to_task_infos_"
```

---

## Task 11: Delete VaPoolManager Files

**Files:**
- Delete: `runtime/v1/graph/load/model_manager/va_pool_manager.h`
- Delete: `runtime/v1/graph/load/model_manager/va_pool_manager.cc`

- [ ] **Step 1: Remove VaPoolManager files**

```bash
rm runtime/v1/graph/load/model_manager/va_pool_manager.h
rm runtime/v1/graph/load/model_manager/va_pool_manager.cc
```

- [ ] **Step 2: Remove VaPoolManager includes**

Search for VaPoolManager includes and remove:

```bash
grep -r "va_pool_manager.h" runtime/v1/graph/load/model_manager/
```

Remove all includes found.

- [ ] **Step 3: Remove VaPoolManager member from DavinciModel**

If davinci_model.h has VaPoolManager member, remove:

```cpp
// DELETE: VaPoolManager member and init
// std::unique_ptr<VaPoolManager> va_pool_manager_;
```

- [ ] **Step 4: Remove VaPoolManager Init call from DavinciModel**

If davinci_model.cc calls VaPoolManager::Init, remove:

```cpp
// DELETE: VaPoolManager init
// va_pool_manager_ = ge::MakeUnique<VaPoolManager>();
// va_pool_manager_->Init(device_id_);
```

- [ ] **Step 5: Commit VaPoolManager removal**

```bash
git add -A  # Add all deletions
git commit -m "feat: remove VaPoolManager completely

- Delete va_pool_manager.h and va_pool_manager.cc
- Remove VaPoolManager includes
- Remove VaPoolManager member from DavinciModel
- Remove VaPoolManager init calls"
```

---

## Task 12: Run Unit Tests

**Files:**
- Test: `tests/ut/runtime/v1/graph/load/model_manager/model_args_manager_unittest.cc`

- [ ] **Step 1: Build UT tests**

```bash
bash build.sh --ge_executor --build_ut
```

Expected: Build succeeds

- [ ] **Step 2: Run model_args_manager_unittest**

```bash
cd build_ut && ctest -R model_args_manager_unittest -V
```

Expected: All tests pass

- [ ] **Step 3: Run custom_task_info_unittest**

```bash
cd build_ut && ctest -R custom_task_info_unittest -V
```

Expected: All tests pass

- [ ] **Step 4: Fix any test failures**

If tests fail, fix issues and re-run until all pass.

- [ ] **Step 5: Commit test fixes if needed**

```bash
git add tests/ut/
git commit -m "fix: resolve unit test failures after VaPoolManager removal"
```

---

## Task 13: Integration Testing

**Files:**
- Test: ST tests with custom op models

- [ ] **Step 1: Build ST tests**

```bash
bash build.sh --ge_executor --build_st
```

Expected: Build succeeds

- [ ] **Step 2: Run ST tests with custom op**

```bash
cd build_st && python3 tests/st/run_custom_op_test.py
```

Expected: Custom op execution succeeds

- [ ] **Step 3: Verify H2D refresh correctness**

Check logs for H2D memcpy calls and verify addresses.

- [ ] **Step 4: Performance testing**

Compare execution time before and after changes.

- [ ] **Step 5: Commit ST test additions if needed**

```bash
git add tests/st/
git commit -m "test: add ST tests for custom op args table memory redesign"
```

---

## Task 14: Final Verification and Cleanup

- [ ] **Step 1: Run all UT tests**

```bash
cd build_ut && ctest -V
```

Expected: All tests pass

- [ ] **Step 2: Run all ST tests**

```bash
cd build_st && ctest -V
```

Expected: All tests pass

- [ ] **Step 3: Check code quality**

Run lint check if available:

```bash
bash build.sh --lint
```

Expected: No lint errors

- [ ] **Step 4: Update documentation**

Update any affected documentation files.

- [ ] **Step 5: Final commit**

```bash
git add -A
git commit -m "docs: update documentation for custom op args table memory redesign"
```

- [ ] **Step 6: Create final summary**

Document all changes made and verification results.

---

## Summary

This plan implements the custom op args table memory redesign by:
1. Defining new data structures (ArgsAllocationResult, ExtraArgsPool, ReservedSegmentInfo)
2. Adding GetArgsAllocationResults virtual function to TaskInfo base class
3. Implementing ParseModelTaskDef reserved statistics
4. Implementing AllocModelArgs reserved allocation
5. Implementing AllocateArgsTable interface (reserved first, extra fallback)
6. Modifying CustomTaskInfo to use AllocateArgsTable
7. Removing VaPoolArgsInfo collection from OnTaskDistributed
8. Implementing IntegrateCustomOpArgs batch processing
9. Adding extra memory H2D refresh to UpdateForExecute
10. Removing VaPoolManager completely
11. Running comprehensive tests

Each task follows TDD principles with specific verification steps.