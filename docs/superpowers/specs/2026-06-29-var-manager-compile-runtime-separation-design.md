# OM2 VarManager 编译期与运行时分离设计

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

### 1.2 目标

**为 OM2 在线形态设计独立的运行时变量管理器**：
- VarManager 保持现有编译期功能不变（仅新增快照构建方法）
- 新增 OM2RtVarManager 负责 OM2 运行时物理内存管理，完全独立实现
- 两者通过不可变快照 `OM2VarResource` 传递数据
- OM2RtVarManager 与 OM1 的 VarManager 运行时并行共存，不涉及调用方迁移

### 1.3 约束

- VarManager 现有代码不做修改（仅新增 `BuildOM2VarResource()` 方法）
- OM2RtVarManager 完全独立实现，不依赖 VarManager
- OM2 常量权重由 codegen 处理，不经过变量管理器
- OM2RtVarManager 是 session 级别单例，生命周期与 session 对齐

## 2. 设计原则

### 2.1 单向依赖

```
编译期 → 快照 → 运行时
VarManager → OM2VarResource ← OM2RtVarManager
```

- OM2VarResource 是纯数据结构，不依赖任何管理类
- OM2RtVarManager 仅依赖 OM2VarResource，不依赖 VarManager
- VarManager 依赖 OM2VarResource（仅用于 BuildOM2VarResource 返回类型）

### 2.2 OM2 独立类型

- OM2VarResource 使用 OM2 专用结构体（OM2VarAddrInfo、OM2VarDevAddrInfo、OM2TransNodeInfo）
- 不复用 `graph_var_manager.h` 中的 VarAddrMgr、VarDevAddrMgr、TransNodeInfo
- 快照构建时进行类型转换，切断头文件依赖

### 2.3 不可变性

- OM2VarResource 是编译期产物的**不可变快照**
- OM2RtVarManager 读取快照但不修改
- 运行时状态（物理地址缓存、就绪状态等）由 OM2RtVarManager 自行管理

### 2.4 线程安全

- OM2RtVarManager 使用 `recursive_mutex` 保护所有可变运行时状态
- 与 VarManager 保持一致的线程安全保证
- 支持 TransVarDataIfNeeded 的线程池并行处理

### 2.5 延迟实例化

- OM2RtVarManager 在**首次 LoadOm2Graph 时**懒创建
- 编译期不存在 OM2RtVarManager 实例
- 生命周期与 session 对齐，在 session 销毁时释放

## 3. OM2VarResource 数据结构

### 3.1 与 VarResource 的映射关系

VarResource 的私有成员分为两类。**编译产物**进入快照，**运行时状态**由 OM2RtVarManager 自行管理：

| VarResource 成员 | OM2VarResource | 说明 |
|-----------------|----------------|------|
| `var_addr_mgr_map_` | ✅ 包含（OM2VarAddrInfo） | 变量地址表（不含 op_desc） |
| `var_offset_map_` | ✅ 包含 | 偏移→内存类型 |
| `cur_var_tensor_desc_map_` | ✅ 包含 | 当前变量描述 |
| `var_to_trans_road_` | ✅ 包含（OM2VarTransRoad） | 格式转换路径 |
| `var_names_to_allocated_graph_id_` | ✅ 包含 | 分配图 ID |
| `var_names_to_changed_graph_id_` | ✅ 包含 | 初始 changed_graph_id |
| `batch_var_name_map_` | ✅ 包含 | batch 变量名映射（VarKey 生成必需） |
| `file_constant_var_map_` | ❌ 不包含 | 编译期内存去重，运行时不需要 |
| `graph_id_to_staged_var_desc_` | ❌ 不包含 | 编译期缓存专用 |
| `var_broad_cast_info_` | ❌ 不包含 | 无运行时消费方 |
| `device_id_to_var_dev_addr_mgr_map_` | ❌ 不包含 | 物理地址缓存（运行时） |
| `var_is_instance_` | ❌ 不包含 | 就绪状态（运行时） |
| `dev_loaded_var_offset_` | ❌ 不包含 | 加载状态（运行时，OM2 不需要） |
| `graph_id_to_changed_var_names_` | ❌ 不包含 | 反向索引（运行时重建） |

### 3.2 OM2 专用结构体定义

```cpp
// inc/framework/common/om2_var_resource.h
// OM2 独立头文件，仅依赖 ge_tensor.h, op_desc.h, rt_external_mem.h

#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include "graph/ge_tensor.h"
#include "graph/op_desc.h"
#include "rt_external_mem.h"

namespace ge {

// OM2 变量地址信息（对应 VarAddrMgr，不含 op_desc）
struct OM2VarAddrInfo {
  GeTensorDesc tensor_desc;
  const uint8_t *address;       // 逻辑地址
  uint64_t offset;
  rtMemType_t memory_type;
};

// OM2 设备地址管理（对应 VarDevAddrMgr）
struct OM2VarDevAddrInfo {
  GeTensorDesc tensor_desc;
  const uint8_t *logic_addr;
  uint8_t *dev_addr;
  bool is_extern_mem;
};

// OM2 转换节点信息（对应 TransNodeInfo）
struct OM2TransNodeInfo {
  std::string node_type;
  GeTensorDesc input;
  GeTensorDesc output;
};

using OM2VarTransRoad = std::vector<OM2TransNodeInfo>;

// OM2 变量资源快照
struct OM2VarResource {
  // 基础配置
  uint64_t session_id = 0;
  uint64_t var_mem_max_size = 0;
  uint64_t var_mem_logic_base = 0;
  bool use_1g_huge_page_only = false;   // 原 IsVariableUse1gHugePageOnly()

  // 编译产物
  std::unordered_map<std::string, OM2VarAddrInfo> var_addr_mgr_map;
  std::unordered_map<uint64_t, rtMemType_t> var_offset_map;
  std::unordered_map<std::string, GeTensorDesc> cur_var_tensor_desc_map;
  std::unordered_map<std::string, OM2VarTransRoad> var_to_trans_road_map;
  std::map<std::string, uint32_t> var_names_to_allocated_graph_id;
  std::map<std::string, uint32_t> var_names_to_changed_graph_id;
  std::unordered_map<std::string, std::string> batch_var_name_map;

  // 变量初始值（替代 op_desc->_init_value）
  std::unordered_map<std::string, Buffer> var_init_values;  // var_key → init data
};

} // namespace ge
```

### 3.3 关键设计决策

**1. OM2 独立类型**
- 不复用 `VarAddrMgr`、`VarDevAddrMgr`、`TransNodeInfo`
- 快照构建时进行类型转换（VarAddrMgr → OM2VarAddrInfo）
- 切断 `om2_rt_var_manager.h` 对 `graph_var_manager.h` 的依赖

**2. 不含 OpDescPtr**
- `OM2VarAddrInfo` 中移除 `op_desc` 字段
- 初始值数据提取到 `var_init_values` map 中
- 运行时直接从快照读取 init_value，不依赖 op_desc

**3. 包含 batch_var_name_map**
- 运行时 VarKey 生成必需
- 多 batch 克隆场景下，变量名归一化到原始名
- 所有 batch 副本共享同一份变量内存

**4. 不含 file_constant_var_map**
- 纯编译期内存去重（多个 FILECONSTANT 共享同一权重文件）
- 内存地址在编译期已固化到 op 的 output offset 中
- 运行时不再需要此映射

**5. 不含 staged_var_desc 和 broadcast_info**
- staged_var_desc：编译期 ModelCache 专用，运行时不使用
- broadcast_info：连运行时消费代码都不存在

## 4. OM2RtVarManager 内部 VarKey 实现

### 4.1 设计原则

- OM2RtVarManager 内部实现与 `VarResource::VarKey` **行为一致**的私有方法
- 现有 VarResource 代码不做任何修改
- 不提取公共函数，未来重构时再统一

### 4.2 实现

```cpp
// runtime/v1/common/runtime/om2_rt_var_manager.h — private 区域

class OM2RtVarManager {
 private:
  // 与 VarResource::VarKey 逻辑一致
  std::string VarKey(const std::string &var_name, const GeTensorDesc &tensor_desc) const;
  std::string GetBatchVarKeyName(const std::string &var_name) const;
  
  // 分配大小计算（与 VarManager::GetVarMallocSize 行为一致）
  static int64_t GetVarMallocSize(const GeTensorDesc &tensor_desc);
};
```

```cpp
// runtime/v1/common/runtime/om2_rt_var_manager.cc

std::string OM2RtVarManager::GetBatchVarKeyName(const std::string &var_name) const {
  auto it = var_resource_.batch_var_name_map.find(var_name);
  return (it == var_resource_.batch_var_name_map.end()) ? var_name : it->second;
}

std::string OM2RtVarManager::VarKey(const std::string &var_name,
                                     const GeTensorDesc &tensor_desc) const {
  std::string key = GetBatchVarKeyName(var_name);
  return key.append(std::to_string(static_cast<int32_t>(tensor_desc.GetFormat())))
            .append("_")
            .append(std::to_string(static_cast<int32_t>(tensor_desc.GetDataType())));
}
```

## 5. OM2RtVarManager 类设计

### 5.1 类定义

```cpp
// runtime/v1/common/runtime/om2_rt_var_manager.h

namespace gert {

class OM2RtVarManager {
 public:
  explicit OM2RtVarManager(ge::OM2VarResource &&resource);
  ~OM2RtVarManager();

  // 初始化：注入运行时依赖
  // device_id: 设备 ID
  // allocator: HBM 可扩展分配器
  // fallback_mem_manager: 回退内存管理器（allocator 失败时使用）
  void Init(uint32_t device_id, ExpandableMemoryAllocator *allocator,
            MemoryManager *fallback_mem_manager = nullptr);
  void SetExternalVar(void *external_var_addr, uint64_t external_var_size);

  // ========== 物理内存管理 ==========
  uint8_t *GetVarMemoryAddr(const std::string &graph_name,
                             const uint8_t *logic_addr,
                             rtMemType_t memory_type,
                             uint32_t device_id);
  Status FreeVarMemory();

  // ========== 就绪状态管理 ==========
  bool IsVarReady(const std::string &var_name,
                  const ge::GeTensorDesc &tensor_desc,
                  uint32_t device_id) const;
  void SetVarIsReady(const std::string &var_name,
                     const ge::GeTensorDesc &tensor_desc,
                     uint32_t device_id);

  // ========== 跨图数据迁移（线程池并行） ==========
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

  const ge::OM2VarTransRoad *GetTransRoad(const std::string &var_name) const;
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
  MemoryManager *fallback_mem_manager_ = nullptr;

  void *external_var_addr_ = nullptr;
  uint64_t external_var_size_ = 0;

  // ---- 运行时状态（mutex_ 保护） ----
  mutable std::recursive_mutex mutex_;

  std::map<uint32_t, std::unordered_map<uint64_t, ge::OM2VarDevAddrInfo>> dev_addr_cache_;
  std::map<uint32_t, std::set<std::string>> var_ready_set_;
  std::map<std::string, uint32_t> changed_graph_ids_;
  int64_t var_malloc_mem_size_ = 0;

  // ---- 内部辅助 ----
  std::string VarKey(const std::string &var_name,
                     const ge::GeTensorDesc &tensor_desc) const;
  std::string GetBatchVarKeyName(const std::string &var_name) const;
  static int64_t GetVarMallocSize(const ge::GeTensorDesc &tensor_desc);

  uint8_t *AllocatePhysicalAddr(const std::string &graph_name,
                                 const uint8_t *logic_addr,
                                 rtMemType_t memory_type,
                                 uint32_t device_id);
  uint64_t FindContainingVar(const uint8_t *logic_addr,
                              uint64_t &inner_offset) const;
  const ge::OM2VarAddrInfo *FindVarAddrInfoByOffset(uint64_t offset) const;
  void InitVarIfHasInitValue(const std::string &var_key, void *dev_addr);
  Status CopyAndTransformVar(uint8_t *src_dev,
                              const ge::OM2VarTransRoad *road,
                              uint32_t device_id);
};

} // namespace gert
```

### 5.2 核心方法实现

#### GetVarMemoryAddr — 逻辑地址→物理地址转换

```cpp
uint8_t *OM2RtVarManager::GetVarMemoryAddr(const std::string &graph_name,
                                            const uint8_t *logic_addr,
                                            rtMemType_t memory_type,
                                            uint32_t device_id) {
    const std::lock_guard<std::recursive_mutex> lock(mutex_);
    
    // 快速路径 1：RDMA → 快照中 address 已是物理指针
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
        // 在快照 var_addr_mgr_map 中查找包含该地址的变量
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
    const ge::OM2VarAddrInfo *addr_info = FindVarAddrInfoByOffset(logic_key);
    int64_t alloc_size = GetVarMallocSize(addr_info->tensor_desc);

    uint8_t *dev_addr = nullptr;
    if (mem_allocator_ != nullptr) {
        dev_addr = mem_allocator_->MallocMemory(graph_name, alloc_size, true);
    }
    if (dev_addr == nullptr && !var_resource_.use_1g_huge_page_only) {
        mem_allocator_ = nullptr;  // 永久禁用
        dev_addr = fallback_mem_manager_->MallocMemory(
            memory_type, graph_name, static_cast<size_t>(alloc_size), device_id);
    }

    var_malloc_mem_size_ += alloc_size;

    // 3. 缓存
    cache[logic_key] = ge::OM2VarDevAddrInfo{
        addr_info->tensor_desc, logic_addr, dev_addr, false};

    // 4. 初始化值拷贝（从快照 var_init_values）
    // logic_key 就是 var_addr_mgr_map 中的 key（即 var_key）
    // 需要反查 var_key：遍历 var_addr_mgr_map 找到 address == logic_key 的条目
    std::string var_key;
    for (const auto &[key, info] : var_resource_.var_addr_mgr_map) {
        if (PtrToValue(info.address) == logic_key) {
            var_key = key;
            break;
        }
    }
    InitVarIfHasInitValue(var_key, dev_addr + kSessionMemAlignSize);

    return dev_addr + kSessionMemAlignSize;
}
```

#### FindContainingVar — 子张量访问查找

```cpp
uint64_t OM2RtVarManager::FindContainingVar(const uint8_t *logic_addr,
                                             uint64_t &inner_offset) const {
    uint64_t addr_val = PtrToValue(logic_addr);
    
    // 遍历 var_addr_mgr_map 做范围匹配
    for (const auto &[key, info] : var_resource_.var_addr_mgr_map) {
        uint64_t start = PtrToValue(info.address);
        int64_t size = GetVarMallocSize(info.tensor_desc);
        uint64_t end = start + size;
        
        if (addr_val >= start && addr_val < end) {
            inner_offset = addr_val - start;
            return start;
        }
    }
    
    return addr_val;  // 未找到，返回原值
}
```

#### FindVarAddrInfoByOffset — 根据偏移查找变量信息

```cpp
const ge::OM2VarAddrInfo *OM2RtVarManager::FindVarAddrInfoByOffset(uint64_t offset) const {
    // 遍历 var_addr_mgr_map 查找匹配的 address
    for (const auto &[key, info] : var_resource_.var_addr_mgr_map) {
        if (PtrToValue(info.address) == offset) {
            return &info;
        }
    }
    return nullptr;
}
```

#### CopyAndTransformVar — 跨图数据迁移核心逻辑

```cpp
Status OM2RtVarManager::CopyAndTransformVar(uint8_t *src_dev,
                                             const ge::OM2VarTransRoad *road,
                                             uint32_t device_id) {
    // 与 TransVarDataUtils::TransVarData 逻辑一致
    // 1. 从设备拷贝数据到 host
    // 2. 按 road 进行格式转换
    // 3. 重新分配设备内存
    // 4. 拷贝回设备
    // 实现细节参考 TransVarDataUtils::TransVarData
    return SUCCESS;  // 具体实现参考现有代码
}
```

#### InitVarIfHasInitValue — 从快照读取初始值

```cpp
void OM2RtVarManager::InitVarIfHasInitValue(const std::string &var_key,
                                             void *dev_addr) {
    auto it = var_resource_.var_init_values.find(var_key);
    if (it == var_resource_.var_init_values.end()) {
        return;
    }
    
    const auto &init_data = it->second;
    if (init_data.GetSize() == 0) {
        return;
    }
    
    // 拷贝初始值到设备内存
    aclrtMemcpy(dev_addr, init_data.GetSize(),
                init_data.GetData(), init_data.GetSize(),
                ACL_MEMCPY_HOST_TO_DEVICE);
}
```

#### TransVarDataIfNeeded — 跨图数据迁移（并行）

```cpp
Status OM2RtVarManager::TransVarDataIfNeeded(
        const std::vector<ge::NodePtr> &var_nodes,
        uint32_t current_graph_id,
        uint32_t device_id) {
    
    // 使用线程池并行处理
    ThreadPool pool("ge_vartrans", kDefaultVarTransThreadNum);
    std::vector<std::future<Status>> futures;
    
    for (const auto &node : var_nodes) {
        futures.emplace_back(pool.submit([this, &node, current_graph_id, device_id]() {
            return TransSingleVarData(node, current_graph_id, device_id);
        }));
    }
    
    // 等待所有任务完成
    for (auto &future : futures) {
        Status ret = future.get();
        if (ret != SUCCESS) {
            return ret;
        }
    }
    
    return SUCCESS;
}

Status OM2RtVarManager::TransSingleVarData(const ge::NodePtr &node,
                                            uint32_t current_graph_id,
                                            uint32_t device_id) {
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
        return SUCCESS;
    }

    // 3. 从快照获取 tensor_desc（不传空 tensor_desc）
    const ge::GeTensorDesc *tensor_desc = GetCurVarDesc(var_name);
    if (tensor_desc == nullptr) {
        return FAILED;
    }

    // 4. 获取源变量物理地址
    uint8_t *src_logic = nullptr;
    rtMemType_t src_mem_type;
    GE_RETURN_IF_ERROR(GetVarAddr(var_name, *tensor_desc, src_logic, src_mem_type));
    uint8_t *src_dev = GetVarMemoryAddr("", src_logic, src_mem_type, device_id);

    // 5. 获取格式转换路径
    const ge::OM2VarTransRoad *road = GetTransRoad(var_name);

    // 6. 执行数据迁移
    GE_RETURN_IF_ERROR(CopyAndTransformVar(src_dev, road, device_id));

    // 7. 清除迁移标记
    cg_it->second = 0;
    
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
        return nullptr;
    }
    return it->second.get();
}

void CreateOM2RtVarManager(uint64_t session_id, ge::OM2VarResource &&resource) {
    std::lock_guard<std::mutex> lock(g_om2_rt_var_managers_mutex);
    g_om2_rt_var_managers[session_id] =
        std::make_unique<OM2RtVarManager>(std::move(resource));
}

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

### 5.4 方法对照表（OM2 新增）

| 功能 | OM2 调用 |
|------|---------|
| 逻辑地址→物理地址 | `GetOM2RtVarManager(sid)->GetVarMemoryAddr(...)` |
| 就绪状态检查 | `GetOM2RtVarManager(sid)->IsVarReady(...)` |
| 设置就绪状态 | `GetOM2RtVarManager(sid)->SetVarIsReady(...)` |
| 释放物理内存 | `GetOM2RtVarManager(sid)->FreeVarMemory()` |
| 变量存在性检查 | `GetOM2RtVarManager(sid)->IsVarExist(...)` |
| 获取变量地址 | `GetOM2RtVarManager(sid)->GetVarAddr(...)` |
| 获取转换路径 | `GetOM2RtVarManager(sid)->GetTransRoad(...)` |
| 设置外部变量内存 | `GetOM2RtVarManager(sid)->SetExternalVar(...)` |
| 跨图数据迁移 | `GetOM2RtVarManager(sid)->TransVarDataIfNeeded(...)` |

**注意**：OM2 不实现 `CheckAndSetVarLoaded`（常量由 codegen 处理，不经过变量管理器）

## 6. 存储位置与构建时机

### 6.1 存储在 GraphManager 中

GraphManager 是 session 级别结构（属于 InnerSession），持有所有图的 GraphNode。变量是 session 级别数据，生命周期匹配。

```cpp
// compiler/graph/manager/graph_manager.h — GraphManager 新增

class GraphManager {
 public:
  // ... 现有方法 ...

  void SetVarResource(ge::OM2VarResource &&resource);
  const ge::OM2VarResource &GetVarResource() const;
  bool HasVarResource() const;

 private:
  // ... 现有成员 ...
  std::optional<ge::OM2VarResource> var_resource_;
};
```

### 6.2 构建时机：每次 CompileGraph 完成后

```
图1编译完成 → BuildOM2VarResource() → 覆盖 GraphManager::var_resource_
图2编译完成 → BuildOM2VarResource() → 覆盖 GraphManager::var_resource_
图3编译完成 → BuildOM2VarResource() → 覆盖 GraphManager::var_resource_
LoadGraph    → 首次创建 OM2RtVarManager（懒创建，使用最新快照）
```

每次编译完成后快照包含**到当前图为止所有已编译图的完整数据**（因为 VarManager 是累积的）。

### 6.3 生命周期

| 组件 | 级别 | 创建时机 | 销毁时机 |
|------|------|---------|---------|
| VarManager | Session | InnerSession::InitializeVarManager | Session 销毁 |
| OM2VarResource（快照） | Session | 首次 CompileGraph 后 | Session 销毁 |
| OM2RtVarManager | Session | 首次 LoadOm2Graph（懒创建） | Session 销毁 |
| Om2ModelExecutor | Model | LoadOm2Graph | UnloadOm2Graph |

## 7. 集成点

### 7.1 编译期：CompileGraph 完成后构建快照

```cpp
// compiler/graph/manager/graph_manager.cc — CompileGraph

Status GraphManager::CompileGraph(uint32_t graph_id, uint64_t session_id, ...) {
    // 现有编译流程：PreRun → Build → GeRootModel

    // [新增] OM2 模式
    if (graph_node->IsOm2Mode()) {
        // 现有：Om2PackageHelper 打包到内存 buffer
        // ...

        // 新增：构建快照并存入 GraphManager
        auto var_mgr = ge::VarManager::Instance(session_id);
        if (var_mgr != nullptr) {
            SetVarResource(var_mgr->BuildOM2VarResource());
        }
    }

    graph_node->SetBuildFlag(true);
    return SUCCESS;
}
```

### 7.2 VarManager 新增方法（唯一修改）

```cpp
// base/graph/manager/graph_var_manager.h — VarManager 新增一个方法

class VarManager {
 public:
  // ... 现有方法不动 ...
  ge::OM2VarResource BuildOM2VarResource() const;
};
```

```cpp
// base/graph/manager/graph_var_manager.cc

ge::OM2VarResource VarManager::BuildOM2VarResource() const {
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (var_resource_ == nullptr) {
    return ge::OM2VarResource{};
  }
  return var_resource_->BuildSnapshot(var_mem_max_size_, var_mem_logic_base_);
}

ge::OM2VarResource VarResource::BuildSnapshot(uint64_t var_mem_max_size,
                                               uint64_t var_mem_logic_base) const {
  ge::OM2VarResource snap;
  snap.session_id = session_id_;
  snap.var_mem_max_size = var_mem_max_size;
  snap.var_mem_logic_base = var_mem_logic_base;
  snap.use_1g_huge_page_only = VarManager::IsVariableUse1gHugePageOnly();

  // 类型转换：VarAddrMgr → OM2VarAddrInfo（去掉 op_desc，提取 init_value）
  for (const auto &[key, addr_mgr] : var_addr_mgr_map_) {
    snap.var_addr_mgr_map[key] = {addr_mgr.tensor_desc, addr_mgr.address,
                                   addr_mgr.offset, addr_mgr.memory_type};
    // 提取 init_value
    if (addr_mgr.op_desc != nullptr) {
      auto init_value = /* 从 op_desc ext attr 获取 _init_value */;
      if (init_value.GetDataSize() > 0) {
        snap.var_init_values[key] = init_value;
      }
    }
  }

  // 直接拷贝（类型一致）
  snap.var_offset_map = var_offset_map_;
  snap.cur_var_tensor_desc_map = cur_var_tensor_desc_map_;
  snap.batch_var_name_map = batch_var_name_map_;
  snap.var_names_to_allocated_graph_id = var_names_to_allocated_graph_id_;
  snap.var_names_to_changed_graph_id = var_names_to_changed_graph_id_;

  // TransNodeInfo → OM2TransNodeInfo 转换
  for (const auto &[key, road] : var_to_trans_road_) {
    ge::OM2VarTransRoad om2_road;
    for (const auto &node : road) {
      om2_road.push_back({node.node_type, node.input, node.output});
    }
    snap.var_to_trans_road_map[key] = std::move(om2_road);
  }

  return snap;
}
```

### 7.3 运行时：ModelExecutor::LoadOm2Graph 中懒创建 OM2RtVarManager

```cpp
// runtime/v1/graph/execute/model_executor.cc

Status ModelExecutor::LoadOm2Graph(const GeRootModelPtr &ge_root_model,
                                    const GraphNodePtr &graph_node,
                                    const aclrtStream stream) {
    // 1. 从 GeRootModel 取 OM2 buffer，构造 ModelData
    auto &buffer = ge_root_model->GetOm2ModelBuffer();
    ge::ModelData model_data{buffer.data.get(), buffer.length};

    // 2. 构造 LoadArg
    Om2ModelLoadArg load_arg{/* device_id, model_id, session_id_ */};

    // 3. 委托 Om2ModelManager 创建并加载
    uint32_t model_id = /* 从 ge_root_model 获取 */;
    Status ret = Om2ModelManager::GetInstance().LoadModel(model_id, model_data,
                                                           load_arg, session_id_);
    GE_ASSERT_SUCCESS(ret);

    // 4. [新增] 懒创建 OM2RtVarManager（session 级别，只创建一次）
    auto *rt_mgr = gert::GetOM2RtVarManager(session_id_);
    if (rt_mgr == nullptr) {
        // 通过 InnerSession 访问 GraphManager
        auto session = InnerSession::GetInstance(session_id_);
        if (session != nullptr) {
            auto &graph_mgr = session->GetGraphManager();
            if (graph_mgr.HasVarResource()) {
                gert::CreateOM2RtVarManager(session_id_,
                    ge::OM2VarResource(graph_mgr.GetVarResource()));
                rt_mgr = gert::GetOM2RtVarManager(session_id_);
                rt_mgr->Init(load_arg.device_id, allocator);
            }
        }
    }

    // 5. 记录 graph_id → model_id 映射
    std::lock_guard<std::mutex> lock(om2_map_mutex_);
    om2_graph_to_model_map_[graph_node->GetGraphId()] = model_id;

    return SUCCESS;
}
```

### 7.4 运行时：Session 销毁时销毁 OM2RtVarManager

```cpp
// api/session/session/inner_session.cc

Status InnerSession::Finalize() {
    // 现有清理流程...

    // [新增] 销毁 OM2RtVarManager
    gert::DestroyOM2RtVarManager(session_id_);

    return SUCCESS;
}
```

### 7.5 UnloadOm2Graph 不销毁 OM2RtVarManager

```cpp
Status ModelExecutor::UnloadOm2Graph(uint32_t graph_id) {
    uint32_t model_id;
    {
        std::lock_guard<std::mutex> lock(om2_map_mutex_);
        auto it = om2_graph_to_model_map_.find(graph_id);
        if (it == om2_graph_to_model_map_.end()) {
            return SUCCESS;
        }
        model_id = it->second;
        om2_graph_to_model_map_.erase(it);
    }

    // 卸载执行器，释放 .so 和 device 内存
    Om2ModelManager::GetInstance().UnloadModel(model_id);
    RemoveGraphNode(graph_id);
    
    // OM2RtVarManager 不在此销毁 — session 级别生命周期
    return SUCCESS;
}
```

## 8. 文件组织

```
inc/framework/common/
  om2_var_resource.h              # OM2VarResource + OM2 结构体
                                  # 独立头文件，仅依赖 ge_tensor.h, op_desc.h, rt_external_mem.h

base/graph/manager/
  graph_var_manager.h/.cc         # VarResource 新增 BuildSnapshot()
                                  # VarManager 新增 BuildOM2VarResource()

compiler/graph/manager/
  graph_manager.h/.cc             # GraphManager 新增 var_resource_ 成员
                                  # CompileGraph OM2 分支构建快照

runtime/v1/graph/execute/
  model_executor.cc               # LoadOm2Graph 中懒创建 OM2RtVarManager

api/session/session/
  inner_session.cc                # Finalize 中销毁 OM2RtVarManager

runtime/v1/common/runtime/
  om2_rt_var_manager.h/.cc        # OM2RtVarManager 类 + 全局访问点
```

**头文件依赖关系**：

```
om2_var_resource.h
  依赖：ge_tensor.h, op_desc.h, rt_external_mem.h
  不依赖：graph_var_manager.h

graph_var_manager.h
  依赖：om2_var_resource.h（BuildOM2VarResource 返回类型）

graph_manager.h
  依赖：om2_var_resource.h（成员类型）

om2_rt_var_manager.h
  依赖：om2_var_resource.h（构造参数类型）
  不依赖：graph_var_manager.h    ← 彻底切断
```

## 9. 实施计划

### 9.1 阶段一：数据结构

1. 新增 `om2_var_resource.h`：`OM2VarResource`、`OM2VarAddrInfo`、`OM2VarDevAddrInfo`、`OM2TransNodeInfo`
2. VarResource 新增 `BuildSnapshot()` 方法（含类型转换）
3. VarManager 新增 `BuildOM2VarResource()` 方法

**验证**：单元测试验证快照构建正确性

### 9.2 阶段二：集成编译期

1. GraphManager 新增 `var_resource_` 成员 + `Get/Set/Has`
2. CompileGraph 完成后调用 `BuildOM2VarResource()` 存入 GraphManager

**验证**：多图编译场景验证快照累积正确性

### 9.3 阶段三：OM2RtVarManager 实现

1. 新增 `om2_rt_var_manager.h`/`.cc`：完整类定义与实现
2. 全局访问点（Create/Get/Destroy）
3. LoadOm2Graph 中懒创建 OM2RtVarManager
4. Session Finalize 中销毁 OM2RtVarManager

**验证**：端到端 OM2 推理验证

## 10. 风险与缓解

| 风险 | 缓解 |
|------|------|
| 快照与 VarResource 不一致 | 每次 CompileGraph 后覆盖构建，LoadGraph 时取到最新完整数据 |
| VarKey 生成逻辑不一致 | 内部复制实现，单元测试对比验证相同输入产生相同 key |
| 多图编译中间快照不完整 | 快照仅在首次 LoadOm2Graph 时使用，此时所有相关图已编译完成 |
| 线程池并行 TransVarData 与 GetVarMemoryAddr 竞争 | recursive_mutex 保护所有可变状态 |
| 快照深拷贝开销 | 仅在 CompileGraph 和 LoadOm2Graph 时拷贝一次，变量数通常 < 1000 |
| 回退路径依赖 MemManager | 通过 Init 注入 fallback_mem_manager_，不直接依赖单例 |

## 11. 测试策略

### 11.1 OM2VarResource 单元测试

```cpp
TEST(OM2VarResourceTest, BuildSnapshotFromVarManager) {
    auto var_mgr = VarManager::Instance(1);
    var_mgr->Init(CLOUD_VERSION, 1, 0, 0);

    auto op_desc = MakeShared<OpDesc>("var1", "Variable");
    GeTensorDesc tensor_desc;
    tensor_desc.SetShape(GeShape({2, 3}));
    var_mgr->AssignVarMem("var1", op_desc, tensor_desc, RT_MEMORY_HBM);

    OM2VarResource snap = var_mgr->BuildOM2VarResource();

    EXPECT_EQ(snap.session_id, 1);
    EXPECT_EQ(snap.var_addr_mgr_map.size(), 1);
}

TEST(OM2VarResourceTest, InitValueExtractedFromOpDesc) {
    // 验证 op_desc 上的 _init_value 被提取到 var_init_values
    // ... 构造带 init_value 的 op_desc ...
    OM2VarResource snap = var_mgr->BuildOM2VarResource();
    EXPECT_FALSE(snap.var_init_values.empty());
}
```

### 11.2 OM2RtVarManager 单元测试

```cpp
TEST(OM2RtVarManagerTest, QueryFromSnapshot) {
    // 手动构造快照，验证查询接口
}

TEST(OM2RtVarManagerTest, ReadyStatePerDevice) {
    // 验证不同 device_id 的就绪状态独立
}

TEST(OM2RtVarManagerTest, VarKeyConsistency) {
    // 验证 OM2RtVarManager::VarKey 与 VarResource::VarKey 产生相同结果
    // 对 batch 变量名、不同 format/datatype 组合进行对比
}

TEST(OM2RtVarManagerTest, ThreadSafety_GetVarMemoryAddr) {
    // 多线程并发调用 GetVarMemoryAddr，验证 dev_addr_cache_ 无数据竞争
}
```

### 11.3 集成测试

```cpp
TEST(OM2IntegrationTest, CompileThenLoad) {
    // 编译 → GraphManager 持有快照 → LoadOm2Graph → OM2RtVarManager 可用
    // 验证运行时查询与编译期一致
}

TEST(OM2IntegrationTest, MultiGraphCompile) {
    // 编译图1 → 快照包含图1变量
    // 编译图2 → 快照包含图1+图2变量
    // LoadOm2Graph → OM2RtVarManager 能查到所有变量
}

TEST(OM2IntegrationTest, SessionLifecycle) {
    // Session 创建 → 编译多个图 → 加载多个图 → 卸载部分图 → Session 销毁
    // 验证 OM2RtVarManager 生命周期与 session 对齐
}
```

## 12. 与现有模块的关系

| 模块 | 关系 |
|------|------|
| VarManager（OM1） | 并行共存，不修改现有代码 |
| VarManagerPool | 管理 VarManager 实例（编译期），不受影响 |
| ModelRtVarManager（OM1） | 并行共存，OM2 不迁移调用方 |
| RtVarManager 抽象接口 | OM2RtVarManager 不继承，独立实现 |
| TransVarDataUtils（OM1） | 并行共存，OM2 使用自己的 TransVarDataIfNeeded |
| Om2ModelManager | OM2RtVarManager 在 LoadOm2Graph 中创建，生命周期更长 |
| Om2ModelExecutor | OM2RtVarManager 提供变量管理服务，生命周期更长 |
