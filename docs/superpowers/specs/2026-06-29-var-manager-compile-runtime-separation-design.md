# VarManager 编译期与运行时分离设计

## 1. 背景

### 1.1 现状问题

当前 `VarManager` 同时承担编译期和运行时职责，混合了逻辑内存规划与物理内存管理：

- **编译期职责**（~20 个方法）：`AssignVarMem`（逻辑偏移分配）、`SetTransRoad`（格式转换路径）、`RenewCurVarDesc`（描述更新）等
- **运行时职责**（~14 个方法）：`GetVarMemoryAddr`（物理内存分配）、`FreeVarMemory`（物理内存释放）、`IsVarReady`（就绪状态）等
- **混合职责**（~20 个方法）：`IsVarExist`、`GetVarAddr`、`GetCurVarDesc` 等

这种混合导致：
- 编译期代码依赖运行时基础设施（MemManager、ExpandableMemoryAllocator）
- 运行时状态与编译期产物混杂在同一个类中，难以理解
- 职责边界模糊，维护困难

下图直观展示了重构前后的架构差异（蓝色=编译期，橙色=运行时）：

<p align="center">
<img src="../../architecture/figures/var-manager-separation.png" alt="VarManager 重构前后对比" width="1200"/>
</p>

### 1.2 目标

**将编译期与运行时彻底分离**：
- VarManager 仅负责编译期逻辑内存规划（当前不动，仅新增方法）
- 新增 OM2RtVarManager 负责运行时物理内存管理，独立实现，不依赖 VarManager
- 两者通过不可变快照 `OM2VarResource` 传递数据，快照存储在编译产物中

### 1.3 约束

- VarManager 代码不做修改（仅新增 `BuildOM2VarResource()` 方法）
- 运行时调用方逐步迁移到 OM2RtVarManager
- 保持与现有 Protobuf 序列化兼容

## 2. 设计原则

### 2.1 单向依赖

```
编译期 → 快照 → 运行时
VarManager → OM2VarResource ← OM2RtVarManager
```

- OM2VarResource 是纯数据结构，不依赖任何管理类
- OM2RtVarManager 仅依赖 OM2VarResource，不依赖 VarManager
- VarManager 依赖 OM2VarResource（仅类型定义，用于 BuildOM2VarResource 返回类型）

### 2.2 数据复用

- OM2VarResource 的数据结构**与 VarResource 保持一致**
- 复用 `graph_var_manager.h` 中已有的结构体（`VarAddrMgr`、`VarDevAddrMgr`、`TransNodeInfo`、`VarTransRoad`）
- map 类型与 VarResource 对齐（`unordered_map` 或 `map` 保持一致），便于理解

### 2.3 不可变性

- OM2VarResource 是编译期产物的**不可变快照**
- OM2RtVarManager 读取快照但不修改
- 运行时状态（物理地址缓存、就绪状态等）由 OM2RtVarManager 自行管理

### 2.4 延迟实例化

- OM2RtVarManager 在**运行时加载阶段**才实例化
- 编译期不存在 OM2RtVarManager 实例
- 快照存储在编译产物中（GeModel / OM 文件），运行时加载时读出

## 3. OM2VarResource 数据结构

### 3.1 与 VarResource 的映射关系

VarResource 的私有成员分为两类。**编译产物**进入快照，**运行时状态**由 OM2RtVarManager 自行管理：

| VarResource 成员 | 容器类型 | OM2VarResource | 说明 |
|-----------------|---------|----------------|------|
| `var_addr_mgr_map_` | `unordered_map<string, VarAddrMgr>` | ✅ 包含 | 变量地址表（含逻辑偏移） |
| `var_offset_map_` | `unordered_map<uint64_t, rtMemType_t>` | ✅ 包含 | 偏移→内存类型 |
| `cur_var_tensor_desc_map_` | `unordered_map<string, GeTensorDesc>` | ✅ 包含 | 当前变量描述 |
| `var_to_trans_road_` | `unordered_map<string, VarTransRoad>` | ✅ 包含 | 格式转换路径 |
| `var_names_to_allocated_graph_id_` | `map<string, uint32_t>` | ✅ 包含 | 分配图 ID |
| `file_constant_var_map_` | `unordered_map<string, string>` | ✅ 包含 | 文件常量路径→var_key |
| `batch_var_name_map_` | `unordered_map<string, string>` | ✅ 包含 | batch 变量名映射 |
| `var_names_to_changed_graph_id_` | `map<string, uint32_t>` | ✅ 包含 | 编译期设置的初始 changed_graph_id |
| `device_id_to_var_dev_addr_mgr_map_` | `map<uint32_t, unordered_map<...>>` | ❌ 不包含 | 物理地址缓存（运行时） |
| `var_is_instance_` | `map<uint32_t, set<string>>` | ❌ 不包含 | 就绪状态（运行时） |
| `dev_loaded_var_offset_` | `map<uint32_t, set<pair<...>>>` | ❌ 不包含 | 加载状态（运行时） |
| `graph_id_to_changed_var_names_` | `map<uint32_t, set<string>>` | ❌ 不包含 | 反向索引（运行时重建） |

### 3.2 数据结构定义

```cpp
// inc/framework/common/om2_var_resource.h
// 独立头文件，不依赖 graph_var_manager.h

#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include "graph/ge_tensor.h"
#include "graph/op_desc.h"

namespace ge {

// 复用 graph_var_manager.h 中已有的结构体定义
// VarAddrMgr, VarDevAddrMgr, TransNodeInfo, VarTransRoad 均已在 graph_var_manager.h 中定义
// 此处不重定义，仅引用

struct OM2VarResource {
  // ---- 基础配置（对应 VarManager 的成员） ----
  uint64_t session_id = 0;
  uint64_t var_mem_max_size = 0;
  uint64_t var_mem_logic_base = 0;

  // ---- 编译产物（与 VarResource 私有成员一一对应） ----
  // 变量地址表：var_key → VarAddrMgr
  // HBM: address 字段为逻辑地址（var_mem_logic_base + offset）
  // RDMA/Host: address 字段为编译期已分配的物理指针
  std::unordered_map<std::string, VarAddrMgr> var_addr_mgr_map;

  // 偏移→内存类型映射
  std::unordered_map<uint64_t, rtMemType_t> var_offset_map;

  // 变量当前 Tensor 描述
  std::unordered_map<std::string, GeTensorDesc> cur_var_tensor_desc_map;

  // 格式转换路径
  std::unordered_map<std::string, VarTransRoad> var_to_trans_road_map;

  // 变量首次分配的图 ID
  std::map<std::string, uint32_t> var_names_to_allocated_graph_id;

  // 变量最后修改的图 ID（编译期设置，运行时初始化从此值开始）
  std::map<std::string, uint32_t> var_names_to_changed_graph_id;

  // 文件常量路径→var_key 映射
  std::unordered_map<std::string, std::string> file_constant_var_map;

  // batch 变量名映射
  std::unordered_map<std::string, std::string> batch_var_name_map;

  // ---- 序列化支持 ----
  void ToProtobuf(deployer::VarManagerInfo *info) const;
  static OM2VarResource FromProtobuf(const deployer::VarManagerInfo &info);
};

} // namespace ge
```

### 3.3 关键设计决策

**1. 复用已有结构体**
- `VarAddrMgr`、`VarDevAddrMgr`、`TransNodeInfo`、`VarTransRoad` 已在 `graph_var_manager.h` 中定义
- OM2VarResource 不重定义这些结构体，直接 `#include "graph_var_manager.h"` 或通过前向声明引用
- `om2_var_resource.h` 放在 `inc/framework/common/` 下，作为独立头文件

**2. 容器类型与 VarResource 一致**
- `var_addr_mgr_map` 使用 `unordered_map`（与 VarResource 的 `var_addr_mgr_map_` 一致）
- `var_names_to_allocated_graph_id` 使用 `map`（与 VarResource 一致）
- 便于理解映射关系，降低认知负担

**3. 包含 changed_graph_id**
- `var_names_to_changed_graph_id` 在编译期由 `VariableOpPass` 设置
- 运行时 OM2RtVarManager 以此为初始值，在 `TransVarDataIfNeeded` 中更新
- 这是编译期到运行时的数据传递，不是运行时状态

**4. op_desc 字段**
- 在线场景：`VarAddrMgr::op_desc` 保留 OpDescPtr
- 离线场景（从 Protobuf 加载）：op_desc 为 nullptr

## 4. VarManager 扩展

### 4.1 VarResource 新增只读访问方法

VarManager 通过 `var_resource_` 持有 VarResource，但不能直接访问其私有成员。需要为 VarResource 新增公开的只读访问方法：

```cpp
// base/graph/manager/graph_var_manager.h — VarResource 新增

class VarResource {
 public:
  // ... 现有方法 ...

  // 构建 OM2VarResource 快照（只读访问所有编译产物成员）
  OM2VarResource BuildSnapshot(uint64_t var_mem_max_size, uint64_t var_mem_logic_base) const;
};
```

### 4.2 VarResource::BuildSnapshot 实现

```cpp
// base/graph/manager/graph_var_manager.cc

OM2VarResource VarResource::BuildSnapshot(uint64_t var_mem_max_size,
                                           uint64_t var_mem_logic_base) const {
  OM2VarResource snap;

  // 基础配置
  snap.session_id = session_id_;
  snap.var_mem_max_size = var_mem_max_size;
  snap.var_mem_logic_base = var_mem_logic_base;

  // 编译产物（直接拷贝，类型一致）
  snap.var_addr_mgr_map = var_addr_mgr_map_;
  snap.var_offset_map = var_offset_map_;
  snap.cur_var_tensor_desc_map = cur_var_tensor_desc_map_;
  snap.var_to_trans_road_map = var_to_trans_road_;
  snap.var_names_to_allocated_graph_id = var_names_to_allocated_graph_id_;
  snap.var_names_to_changed_graph_id = var_names_to_changed_graph_id_;
  snap.file_constant_var_map = file_constant_var_map_;
  snap.batch_var_name_map = batch_var_name_map_;

  return snap;
}
```

**关键点**：
- BuildSnapshot 是 VarResource 的成员方法，可以直接访问所有私有成员
- 不拷贝运行时状态（`device_id_to_var_dev_addr_mgr_map_`、`var_is_instance_`、`dev_loaded_var_offset_`）
- `var_mem_max_size` 和 `var_mem_logic_base` 从 VarManager 传入（VarResource 不持有这些配置）

### 4.3 VarManager::BuildOM2VarResource

```cpp
// base/graph/manager/graph_var_manager.h — VarManager 新增

class VarManager {
 public:
  // ... 现有方法 ...
  OM2VarResource BuildOM2VarResource() const;
};
```

```cpp
// base/graph/manager/graph_var_manager.cc

OM2VarResource VarManager::BuildOM2VarResource() const {
  if (var_resource_ == nullptr) {
    return OM2VarResource{};
  }
  return var_resource_->BuildSnapshot(var_mem_max_size_, var_mem_logic_base_);
}
```

### 4.4 调用时机

编译完成后，将快照写入编译产物（GeModel）：

```
编译流程（现有）                     快照构建（新增）
VarMemAssignUtil::AssignStaticMemory2Node
  → VarManager::AssignVarMem              │
VariableOpPass::Run                       │  编译期积累数据
  → VarManager::SetTransRoad              │
  → VarManager::RenewCurVarDesc           │
  → VarManager::SetChangedGraphId         │
  ...                                     │
                                          ▼
编译完成                              BuildOM2VarResource()
                                      → 写入 GeModel
```

## 5. OM2RtVarManager 设计

### 5.1 类定义

```cpp
// runtime/v1/common/runtime/om2_rt_var_manager.h

namespace gert {

class OM2RtVarManager {
 public:
  // 构造：接收编译期快照
  explicit OM2RtVarManager(ge::OM2VarResource &&resource);
  ~OM2RtVarManager();

  // 初始化（注入运行时依赖）
  void Init(uint32_t device_id, ExpandableMemoryAllocator *allocator);

  // 设置外部变量内存（用户预分配场景）
  void SetExternalVar(void *external_var_addr, uint64_t external_var_size);

  // ========== 物理内存管理 ==========

  // 逻辑地址 → 物理地址（首次 malloc，后续缓存）
  // 对应 VarManager::GetVarMemoryAddr
  uint8_t *GetVarMemoryAddr(const std::string &graph_name,
                             const uint8_t *logic_addr,
                             rtMemType_t memory_type,
                             uint32_t device_id);

  // 释放所有运行时物理内存
  // 对应 VarManager::FreeVarMemory
  Status FreeVarMemory();

  // ========== 就绪状态管理 ==========
  // 对应 VarManager::IsVarReady / SetVarIsReady

  bool IsVarReady(const std::string &var_name,
                  const ge::GeTensorDesc &tensor_desc,
                  uint32_t device_id) const;

  void SetVarIsReady(const std::string &var_name,
                     const ge::GeTensorDesc &tensor_desc,
                     uint32_t device_id);

  // ========== 常量去重（线程安全） ==========
  // 对应 VarManager::CheckAndSetVarLoaded

  bool CheckAndSetVarLoaded(const ge::OpDescPtr &op_desc, uint32_t device_id);

  // ========== 跨图数据迁移 ==========
  // 替代 TransVarDataUtils::TransAllVarData

  Status TransVarDataIfNeeded(const std::vector<ge::NodePtr> &var_nodes,
                               uint32_t current_graph_id,
                               uint32_t device_id);

  // ========== 查询接口（从快照只读） ==========

  bool IsVarExist(const std::string &var_name,
                  const ge::GeTensorDesc &tensor_desc) const;
  bool IsVarExist(const std::string &var_name) const;
  bool IsVarAddr(int64_t offset) const;
  rtMemType_t GetVarMemType(int64_t offset) const;

  Status GetVarAddr(const std::string &var_name,
                    const ge::GeTensorDesc &tensor_desc,
                    uint8_t *&dev_ptr,
                    rtMemType_t &memory_type) const;

  const ge::VarTransRoad *GetTransRoad(const std::string &var_name) const;
  const ge::GeTensorDesc *GetCurVarDesc(const std::string &var_name) const;
  uint32_t GetAllocatedGraphId(const std::string &var_name) const;

  // ========== 诊断 ==========

  int64_t GetVarMallocMemSize() const;
  void LogVarMemInfo() const;

 private:
  // ---- 编译期快照（不可变） ----
  const ge::OM2VarResource var_resource_;

  // ---- 运行时依赖 ----
  uint32_t device_id_ = 0;
  ExpandableMemoryAllocator *mem_allocator_ = nullptr;
  MemoryManager *fallback_mem_manager_ = nullptr;  // 回退路径

  // 外部变量内存
  void *external_var_addr_ = nullptr;
  uint64_t external_var_size_ = 0;

  // ---- 运行时状态（OM2RtVarManager 自行管理） ----

  // 物理地址缓存：device_id → { logic_offset → VarDevAddrMgr }
  // 对应 VarResource 的 device_id_to_var_dev_addr_mgr_map_
  std::map<uint32_t, std::unordered_map<uint64_t, ge::VarDevAddrMgr>> dev_addr_cache_;

  // 变量就绪状态：device_id → set<var_key>
  // 对应 VarResource 的 var_is_instance_
  std::map<uint32_t, std::set<std::string>> var_ready_set_;

  // 常量加载状态：device_id → set<(var_name, offset)>
  // 对应 VarResource 的 dev_loaded_var_offset_
  std::map<uint32_t, std::set<std::pair<std::string, int64_t>>> var_loaded_set_;
  mutable std::mutex loaded_mutex_;

  // 跨图追踪：var_name → changed_graph_id（运行时可变）
  // 初始值取自快照的 var_names_to_changed_graph_id
  std::map<std::string, uint32_t> changed_graph_ids_;

  int64_t var_malloc_mem_size_ = 0;

  // ---- 内部辅助 ----
  uint8_t *AllocatePhysicalAddr(const std::string &graph_name,
                                 const uint8_t *logic_addr,
                                 rtMemType_t memory_type,
                                 uint32_t device_id);
  void InitVarIfHasInitValue(const ge::VarAddrMgr &addr_mgr, void *dev_addr);
};

} // namespace gert
```

### 5.2 核心方法实现

#### GetVarMemoryAddr — 逻辑地址→物理地址转换

与当前 `VarManager::GetVarMemoryAddr` 逻辑一致，但数据源从 VarResource 切换到快照：

```cpp
uint8_t *OM2RtVarManager::GetVarMemoryAddr(const std::string &graph_name,
                                            const uint8_t *logic_addr,
                                            rtMemType_t memory_type,
                                            uint32_t device_id) {
    // 快速路径 1：RDMA → 快照中 address 已是物理指针，直接返回
    if (memory_type == RT_MEMORY_RDMA_HBM) {
        return const_cast<uint8_t *>(logic_addr);
    }

    // 快速路径 2：外部变量内存 → 偏移计算
    if (external_var_addr_ != nullptr && memory_type == RT_MEMORY_HBM) {
        uint64_t real_offset = PtrToValue(logic_addr) - var_resource_.var_mem_logic_base;
        return static_cast<uint8_t *>(external_var_addr_) + real_offset;
    }

    // HBM 默认路径：延迟分配
    return AllocatePhysicalAddr(graph_name, logic_addr, memory_type, device_id);
}
```

#### AllocatePhysicalAddr — 物理地址分配

```cpp
uint8_t *OM2RtVarManager::AllocatePhysicalAddr(const std::string &graph_name,
                                                const uint8_t *logic_addr,
                                                rtMemType_t memory_type,
                                                uint32_t device_id) {
    auto &cache = dev_addr_cache_[device_id];
    uint64_t logic_key = PtrToValue(logic_addr);

    // 1. 查缓存
    auto it = cache.find(logic_key);
    if (it == cache.end()) {
        // logic_addr 可能指向变量内部（子张量访问）
        // 在快照 var_offset_map 中查找包含该地址的变量
        uint64_t inner_offset = 0;
        logic_key = FindContainingVar(logic_addr, inner_offset);
        it = cache.find(logic_key);
        if (it != cache.end() && it->second.dev_addr != nullptr) {
            return it->second.dev_addr + inner_offset + kSessionMemAlignSize;
        }
    } else if (it->second.dev_addr != nullptr) {
        if (it->second.is_extern_mem) {
            return it->second.dev_addr;
        }
        return it->second.dev_addr + kSessionMemAlignSize;
    }

    // 2. 首次访问 → 分配物理内存
    // 从快照查找对应的 VarAddrMgr 获取 tensor_desc
    const ge::VarAddrMgr *addr_mgr = FindVarAddrMgrByOffset(logic_key);
    int64_t alloc_size = 0;
    ge::VarManager::GetVarMallocSize(addr_mgr->tensor_desc, alloc_size);

    uint8_t *dev_addr = nullptr;
    if (mem_allocator_ != nullptr) {
        // 首选：可扩展分配器
        dev_addr = mem_allocator_->MallocMemory(graph_name, alloc_size, true);
    }
    if (dev_addr == nullptr && !ge::VarManager::IsVariableUse1gHugePageOnly()) {
        // 回退：MemoryManager（通过注入，不直接依赖）
        mem_allocator_ = nullptr;  // 永久禁用
        dev_addr = fallback_mem_manager_->MallocMemory(
            memory_type, graph_name, static_cast<size_t>(alloc_size), device_id);
    }

    var_malloc_mem_size_ += alloc_size;

    // 3. 缓存
    cache[logic_key] = ge::VarDevAddrMgr{addr_mgr->tensor_desc, logic_addr, dev_addr, false};

    // 4. 初始化值拷贝（如果有 _init_value 属性）
    InitVarIfHasInitValue(*addr_mgr, dev_addr + kSessionMemAlignSize);

    return dev_addr + kSessionMemAlignSize;
}
```

**`+kSessionMemAlignSize` 说明**：与当前 `VarManager::GetAutoMallocVarAddr` 行为一致。编译期 `HbmMemResource::AssignVarMem` 为每个变量预留了前导 512 字节 padding，运行时返回地址需要跳过这段 padding。

#### TransVarDataIfNeeded — 跨图数据迁移

```cpp
Status OM2RtVarManager::TransVarDataIfNeeded(
        const std::vector<ge::NodePtr> &var_nodes,
        uint32_t current_graph_id,
        uint32_t device_id) {

    for (const auto &node : var_nodes) {
        const std::string &var_name = node->GetName();

        // 1. 初始化 changed_graph_id（首次从快照取值）
        auto [cg_it, inserted] = changed_graph_ids_.try_emplace(var_name, 0);
        if (inserted) {
            auto snap_it = var_resource_.var_names_to_changed_graph_id.find(var_name);
            if (snap_it != var_resource_.var_names_to_changed_graph_id.end()) {
                cg_it->second = snap_it->second;
            }
        }
        uint32_t changed_graph_id = cg_it->second;

        // 2. 判断是否需要迁移
        if (changed_graph_id == 0 || changed_graph_id == current_graph_id) {
            continue;
        }

        // 3. 获取源变量物理地址
        uint8_t *src_logic = nullptr;
        rtMemType_t src_mem_type;
        GE_RETURN_IF_ERROR(GetVarAddr(var_name, /*tensor_desc*/{}, src_logic, src_mem_type));
        uint8_t *src_dev = GetVarMemoryAddr("", src_logic, src_mem_type, device_id);

        // 4. 获取格式转换路径
        const ge::VarTransRoad *road = GetTransRoad(var_name);

        // 5. 执行数据迁移（读出 → 格式转换 → 写回）
        GE_RETURN_IF_ERROR(CopyAndTransformVar(src_dev, road, device_id));

        // 6. 清除迁移标记
        cg_it->second = 0;
    }
    return SUCCESS;
}
```

### 5.3 全局访问点

```cpp
// runtime/v1/common/runtime/om2_rt_var_manager.cc

namespace gert {

static std::map<uint64_t, std::unique_ptr<OM2RtVarManager>> g_om2_rt_var_managers;
static std::mutex g_om2_rt_var_managers_mutex;

OM2RtVarManager *GetOM2RtVarManager(uint64_t session_id) {
    std::lock_guard<std::mutex> lock(g_om2_rt_var_managers_mutex);
    auto it = g_om2_rt_var_managers.find(session_id);
    if (it == g_om2_rt_var_managers.end()) {
        GELOGW("OM2RtVarManager not found for session: %lu", session_id);
        return nullptr;
    }
    return it->second.get();
}

// 由运行时加载阶段调用
void CreateOM2RtVarManager(uint64_t session_id, ge::OM2VarResource &&resource) {
    std::lock_guard<std::mutex> lock(g_om2_rt_var_managers_mutex);
    g_om2_rt_var_managers[session_id] =
        std::make_unique<OM2RtVarManager>(std::move(resource));
}

// 由运行时卸载阶段调用
void DestroyOM2RtVarManager(uint64_t session_id) {
    std::lock_guard<std::mutex> lock(g_om2_rt_var_managers_mutex);
    auto it = g_om2_rt_var_managers.find(session_id);
    if (it != g_om2_rt_var_managers.end()) {
        it->second->FreeVarMemory();
        g_om2_rt_var_managers.erase(it);
    }
}

} // namespace gert
```

### 5.4 方法对照表（旧调用 → 新调用）

| 当前调用 | 新调用 |
|---------|--------|
| `VarManager::Instance(sid)->GetVarMemoryAddr(...)` | `GetOM2RtVarManager(sid)->GetVarMemoryAddr(...)` |
| `VarManager::Instance(sid)->IsVarReady(...)` | `GetOM2RtVarManager(sid)->IsVarReady(...)` |
| `VarManager::Instance(sid)->SetVarIsReady(...)` | `GetOM2RtVarManager(sid)->SetVarIsReady(...)` |
| `VarManager::Instance(sid)->CheckAndSetVarLoaded(...)` | `GetOM2RtVarManager(sid)->CheckAndSetVarLoaded(...)` |
| `VarManager::Instance(sid)->FreeVarMemory()` | `GetOM2RtVarManager(sid)->FreeVarMemory()` |
| `VarManager::Instance(sid)->IsVarExist(...)` | `GetOM2RtVarManager(sid)->IsVarExist(...)` |
| `VarManager::Instance(sid)->GetVarAddr(...)` | `GetOM2RtVarManager(sid)->GetVarAddr(...)` |
| `VarManager::Instance(sid)->GetTransRoad(...)` | `GetOM2RtVarManager(sid)->GetTransRoad(...)` |
| `VarManager::Instance(sid)->SetExternalVar(...)` | `GetOM2RtVarManager(sid)->SetExternalVar(...)` |
| `VarManager::Instance(sid)->InitExpandableMemoryAllocator(...)` | `GetOM2RtVarManager(sid)->Init(allocator)` |
| `TransVarDataUtils::TransAllVarData(nodes, sid, gid, dev)` | `GetOM2RtVarManager(sid)->TransVarDataIfNeeded(nodes, gid, dev)` |

## 6. 集成点

### 6.1 编译期：构建快照并写入产物

```cpp
// compiler/graph/manager/graph_manager.cc

Status GraphManager::CompileGraph(uint32_t graph_id, const GeGraph &graph, ...) {
    // 现有编译流程...

    // 编译完成后，构建快照并写入编译产物
    OM2VarResource var_resource = VarManager::Instance(session_id_)->BuildOM2VarResource();
    ge_model->SetVarResource(std::move(var_resource));

    return SUCCESS;
}
```

### 6.2 运行时：加载时创建 OM2RtVarManager

```cpp
// runtime/v1/graph/load/graph_loader.cc

Status GraphLoader::LoadModel(uint64_t session_id, const GeModel &model, ...) {
    // 从编译产物读出快照
    OM2VarResource var_resource = model.GetVarResource();

    // 创建 OM2RtVarManager（此时才实例化）
    gert::CreateOM2RtVarManager(session_id, std::move(var_resource));

    // 获取实例并初始化
    OM2RtVarManager *rt_mgr = gert::GetOM2RtVarManager(session_id);
    rt_mgr->Init(device_id, allocator);

    // 后续加载流程...
    return SUCCESS;
}
```

**离线场景**（从 OM 文件加载）：

```cpp
// 反序列化路径
deployer::VarManagerInfo info;
DeserializeFromOmFile(om_data, info);

OM2VarResource var_resource = OM2VarResource::FromProtobuf(info);
gert::CreateOM2RtVarManager(session_id, std::move(var_resource));
```

### 6.3 GeModel 变更

```cpp
// inc/framework/common/ge_model.h — 新增

class GeModel {
 public:
    // ... 现有方法 ...
    void SetVarResource(ge::OM2VarResource &&resource);
    const ge::OM2VarResource &GetVarResource() const;
 private:
    ge::OM2VarResource var_resource_;
};
```

## 7. 文件组织

```
inc/framework/common/
  om2_var_resource.h              # OM2VarResource 数据结构定义（独立头文件）

base/graph/manager/
  graph_var_manager.h             # VarResource 新增 BuildSnapshot()
                                  # VarManager 新增 BuildOM2VarResource()
  graph_var_manager.cc            # 实现

runtime/v1/common/runtime/
  om2_rt_var_manager.h            # OM2RtVarManager 类定义
  om2_rt_var_manager.cc           # OM2RtVarManager 实现 + 全局访问点

inc/framework/common/
  ge_model.h                      # 新增 var_resource_ 成员 + Get/Set
  ge_model.cc                     # 实现
```

**头文件依赖关系**：

```
om2_var_resource.h
  依赖：ge_tensor.h, op_desc.h, var_manager.pb.h
  不依赖：graph_var_manager.h

graph_var_manager.h
  依赖：om2_var_resource.h（BuildOM2VarResource 返回类型）

om2_rt_var_manager.h
  依赖：om2_var_resource.h（构造参数类型）
  不依赖：graph_var_manager.h（切断！）
```

## 8. 测试策略

### 8.1 OM2VarResource 单元测试

```cpp
// tests/ut/common/om2_var_resource_ut.cc

TEST(OM2VarResourceTest, BuildSnapshotFromVarResource) {
    // 构造 VarResource 并通过 VarManager 添加变量
    auto var_mgr = VarManager::Instance(1);
    var_mgr->Init(CLOUD_VERSION, 1, 0, 0);

    // 通过编译期接口添加变量
    auto op_desc = MakeShared<OpDesc>("var1", "Variable");
    GeTensorDesc tensor_desc;
    tensor_desc.SetShape(GeShape({2, 3}));
    var_mgr->AssignVarMem("var1", op_desc, tensor_desc, RT_MEMORY_HBM);

    // 构建快照
    OM2VarResource snap = var_mgr->BuildOM2VarResource();

    // 验证字段
    EXPECT_EQ(snap.session_id, 1);
    EXPECT_EQ(snap.var_addr_mgr_map.size(), 1);
    EXPECT_NE(snap.var_addr_mgr_map.find("var1"), snap.var_addr_mgr_map.end());
}

TEST(OM2VarResourceTest, SerializationRoundTrip) {
    OM2VarResource resource;
    resource.session_id = 42;
    resource.var_mem_logic_base = kMemoryVarLogicBase;

    // 序列化
    deployer::VarManagerInfo info;
    resource.ToProtobuf(&info);

    // 反序列化
    OM2VarResource loaded = OM2VarResource::FromProtobuf(info);

    EXPECT_EQ(loaded.session_id, 42);
    EXPECT_EQ(loaded.var_mem_logic_base, kMemoryVarLogicBase);
}
```

### 8.2 OM2RtVarManager 单元测试

```cpp
// tests/ut/common/om2_rt_var_manager_ut.cc

TEST(OM2RtVarManagerTest, QueryFromSnapshot) {
    OM2VarResource resource;
    resource.session_id = 1;

    // 手动构造快照条目
    VarAddrMgr addr;
    addr.tensor_desc = MakeTensorDesc({2, 3});
    addr.memory_type = RT_MEMORY_HBM;
    addr.offset = 1024;
    resource.var_addr_mgr_map["var1_nchw_float"] = addr;
    resource.var_offset_map[1024] = RT_MEMORY_HBM;

    // 创建 OM2RtVarManager
    OM2RtVarManager mgr(std::move(resource));

    // 验证查询
    EXPECT_TRUE(mgr.IsVarExist("var1"));
    EXPECT_TRUE(mgr.IsVarAddr(1024));
    EXPECT_EQ(mgr.GetVarMemType(1024), RT_MEMORY_HBM);
}

TEST(OM2RtVarManagerTest, ReadyStatePerDevice) {
    OM2VarResource resource;
    OM2RtVarManager mgr(std::move(resource));
    GeTensorDesc desc;

    EXPECT_FALSE(mgr.IsVarReady("var1", desc, 0));
    mgr.SetVarIsReady("var1", desc, 0);
    EXPECT_TRUE(mgr.IsVarReady("var1", desc, 0));
    // 不同 device_id 独立
    EXPECT_FALSE(mgr.IsVarReady("var1", desc, 1));
}

TEST(OM2RtVarManagerTest, CheckAndSetVarLoadedConcurrent) {
    OM2VarResource resource;
    OM2RtVarManager mgr(std::move(resource));
    auto op_desc = MakeShared<OpDesc>("const1", "ConstantOp");

    // 多线程并发调用
    std::atomic<int> copy_count{0};
    auto worker = [&]() {
        if (!mgr.CheckAndSetVarLoaded(op_desc, 0)) {
            copy_count++;  // 只有一个线程应进入此分支
        }
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < 10; ++i) threads.emplace_back(worker);
    for (auto &t : threads) t.join();

    EXPECT_EQ(copy_count.load(), 1);
}
```

### 8.3 集成测试

```cpp
// tests/ut/graph/om2_integration_ut.cc

TEST(OM2IntegrationTest, CompileThenLoad) {
    // 编译
    auto ge_model = CompileSimpleGraph(session_id);

    // 验证产物包含快照
    const auto &resource = ge_model->GetVarResource();
    EXPECT_FALSE(resource.var_addr_mgr_map.empty());

    // 加载
    gert::CreateOM2RtVarManager(session_id, OM2VarResource(resource));
    auto *mgr = gert::GetOM2RtVarManager(session_id);
    ASSERT_NE(mgr, nullptr);

    // 验证运行时查询与编译期一致
    EXPECT_TRUE(mgr->IsVarExist("var1"));

    // 清理
    gert::DestroyOM2RtVarManager(session_id);
}
```

## 9. 迁移计划

### 9.1 阶段一：基础设施（无行为变更）

1. 新增 `OM2VarResource` 数据结构（`inc/framework/common/om2_var_resource.h`）
2. VarResource 新增 `BuildSnapshot()` 方法
3. VarManager 新增 `BuildOM2VarResource()` 方法
4. GeModel 新增 `var_resource_` 成员
5. 编译流程调用 `BuildOM2VarResource()` 写入产物
6. 加载流程创建 OM2RtVarManager

**验证**：现有测试全部通过（OM2RtVarManager 创建但无调用方）

### 9.2 阶段二：逐步迁移调用方

1. DavinciModel → OM2RtVarManager
2. HybridExecutor → OM2RtVarManager
3. HybridBuilder → OM2RtVarManager
4. TransVarDataUtils → 逻辑内聚到 OM2RtVarManager::TransVarDataIfNeeded
5. ModelUtils → OM2RtVarManager

**验证**：每个模块迁移后运行对应 UT + ST

### 9.3 阶段三：清理

1. 删除 VarManager 中的运行时方法（`GetVarMemoryAddr`、`FreeVarMemory`、`IsVarReady` 等）
2. 删除 ModelRtVarManager（被 OM2RtVarManager 替代）
3. 更新文档

## 10. 风险与缓解

| 风险 | 缓解 |
|------|------|
| 快照与 VarResource 不同步 | 快照在编译完成后立即构建，一次性拷贝，后续 VarResource 不再修改 |
| 快照占用额外内存 | 快照仅一份，运行时 OM2RtVarManager 持有。编译完成后可释放 VarResource（未来优化） |
| 调用方迁移遗漏 | 分阶段迁移，每阶段验证。方法签名基本不变，迁移成本低 |
| 回退路径依赖 MemManager | 通过 Init 注入 fallback_mem_manager_，不直接依赖 MemManager 单例 |

## 11. 与现有模块的关系

| 模块 | 关系 |
|------|------|
| ModelRtVarManager | 迁移期间共存，最终被 OM2RtVarManager 替代 |
| VarManagerPool | 管理 VarManager 实例（编译期），不受影响 |
| RtVarManager 抽象接口 | OM2RtVarManager 不继承，未来如需统一可实现 |
| TransVarDataUtils | 逻辑内聚到 OM2RtVarManager::TransVarDataIfNeeded，最终废弃 |

## 文件索引

| 模块 | 文件路径 |
|------|---------|
| OM2VarResource 数据结构 | `inc/framework/common/om2_var_resource.h` |
| VarManager 扩展 | `base/graph/manager/graph_var_manager.h`、`.cc` |
| OM2RtVarManager | `runtime/v1/common/runtime/om2_rt_var_manager.h`、`.cc` |
| GeModel 扩展 | `inc/framework/common/ge_model.h`、`.cc` |
| 现有变量管理器 | `base/graph/manager/graph_var_manager.h`、`.cc` |
| 现有运行时变量管理 | `runtime/v1/common/runtime/model_rt_var_manager.h`、`.cc` |
| 变量内存分配 | `base/graph/build/memory/var_mem_assign_util.h`、`.cc` |