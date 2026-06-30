# OM2 VarManager 编译期与运行时分离设计

# 简介

## 目的

本文档描述 GE（Graph Engine）中 OM2 在线形态下 VarManager 编译期与运行时职责分离的软件需求和设计。目标读者为 GE 模块开发人员、代码评审人员和测试人员。

## 范围

本文档包括：
- OM2VarResource 不可变快照数据结构设计
- OM2RtVarManager 运行时变量管理器类设计
- VarManager 编译期快照构建方法
- 编译期与运行时集成点设计
- 测试策略与实施计划

本文档不包括：
- OM1 形态下 VarManager 的运行时行为（保持不变）
- OM2 常量权重管理（由 codegen 处理）
- 调用方迁移方案（OM2RtVarManager 与 OM1 并行共存，不涉及迁移）

# 总体概述

## 软件概述

### 项目介绍

本项目是 GE 框架 OM2 在线形态的组成部分。当前 VarManager 同时承担编译期和运行时职责，混合了逻辑内存规划与物理内存管理：

- **编译期职责**（~20 个方法）：`AssignVarMem`（逻辑偏移分配）、`SetTransRoad`（格式转换路径）、`RenewCurVarDesc`（描述更新）等
- **运行时职责**（~14 个方法）：`GetVarMemoryAddr`（物理内存分配）、`FreeVarMemory`（物理内存释放）、`IsVarReady`（就绪状态）等
- **混合职责**（~20 个方法）：`IsVarExist`、`GetVarAddr`、`GetCurVarDesc` 等

这种混合导致：
- 编译期代码依赖运行时基础设施（MemManager、ExpandableMemoryAllocator）
- 运行时状态与编译期产物混杂在同一个类中，难以理解
- 职责边界模糊，维护困难

本设计将运行时职责从 VarManager 中分离出来，为 OM2 在线形态创建独立的运行时变量管理器。

### 产品环境介绍

#### 1. 整体架构：组件角色与分层

OM2 VarManager 方案将变量管理分为三层：**编译期层**、**不可变快照层**、**运行时层**。每层组件职责单一，层间通过明确接口通信。

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          GE Session (InnerSession)                          │
│                                                                             │
│  ┌─────────────────────────────────┐                                        │
│  │         编译期层 (Compile)       │                                        │
│  │                                 │                                        │
│  │  ┌────────────┐  ┌───────────┐  │                                        │
│  │  │ VarManager  │  │ Graph     │  │                                        │
│  │  │ (编译期功能) │  │ Manager   │  │                                        │
│  │  │            │  │ (持有快照) │  │                                        │
│  │  │ AssignVarMem│  │           │  │                                        │
│  │  │ SetTransRoad│  │ var_      │  │                                        │
│  │  │ BuildOM2   ─┼─→ resource_ │  │                                        │
│  │  │ VarResource │  │           │  │                                        │
│  │  └────────────┘  └─────┬─────┘  │                                        │
│  └────────────────────────┼────────┘                                        │
│                           │                                                 │
│  ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┼ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─  │
│                           │  交互界面：OM2VarResource（不可变快照）           │
│  ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┼ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─  │
│                           ▼                                                 │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │                       不可变快照层 (Snapshot)                            │ │
│  │                                                                         │ │
│  │  ┌──────────────────────────────────────────────────────────────────┐   │ │
│  │  │                     OM2VarResource                               │   │ │
│  │  │                                                                  │   │ │
│  │  │  基础配置          编译产物                 初始值                 │   │ │
│  │  │  ├─ session_id    ├─ var_addr_mgr_map      └─ var_init_values    │   │ │
│  │  │  ├─ var_mem_max   ├─ var_offset_map                             │   │ │
│  │  │  ├─ var_mem_base  ├─ cur_var_tensor_desc_map                    │   │ │
│  │  │  └─ use_1g_huge   ├─ var_to_trans_road_map                      │   │ │
│  │  │                   ├─ var_names_to_allocated_graph_id             │   │ │
│  │  │                   ├─ var_names_to_changed_graph_id               │   │ │
│  │  │                   └─ batch_var_name_map                          │   │ │
│  │  └──────────────────────────────────────────────────────────────────┘   │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
│                           │                                                 │
│                           ▼                                                 │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │                        运行时层 (Runtime)                                │ │
│  │                                                                         │ │
│  │  ┌───────────────────────────────────────────────────────────────┐      │ │
│  │  │                    OM2RtVarManager                            │      │ │
│  │  │                                                               │      │ │
│  │  │  物理内存管理           就绪状态管理        跨图数据迁移         │      │ │
│  │  │  ├─ GetVarMemoryAddr   ├─ IsVarReady      └─ TransVarData     │      │ │
│  │  │  ├─ AllocatePhysical   └─ SetVarIsReady      IfNeeded         │      │ │
│  │  │  └─ FreeVarMemory                                             │      │ │
│  │  │                                                               │      │ │
│  │  │  运行时状态（mutex 保护）                                      │      │ │
│  │  │  ├─ dev_addr_cache_     (物理地址缓存)                         │      │ │
│  │  │  ├─ var_ready_set_      (就绪状态集合)                         │      │ │
│  │  │  ├─ changed_graph_ids_  (迁移标记)                             │      │ │
│  │  │  └─ var_malloc_mem_size_(已分配大小)                           │      │ │
│  │  └────────────────┬─────────────────────────┬────────────────────┘      │ │
│  │                   │                         │                            │ │
│  │                   ▼                         ▼                            │ │
│  │  ┌─────────────────────────┐  ┌──────────────────────────────┐          │ │
│  │  │ ExpandableMemAllocator  │  │      MemoryManager           │          │ │
│  │  │ (HBM 主分配器)          │  │ (回退分配器)                  │          │ │
│  │  └─────────────────────────┘  └──────────────────────────────┘          │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────────┐ │
│  │  并行共存（OM1 运行时，本设计不修改）                                     │ │
│  │  ├─ VarManager（OM1 运行时功能：GetVarMemoryAddr, IsVarReady 等）       │ │
│  │  ├─ ModelRtVarManager（OM1 模型运行时变量管理）                          │ │
│  │  └─ TransVarDataUtils（OM1 跨图数据迁移工具）                            │ │
│  └─────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### 2. 组件依赖关系

组件间遵循严格的**单向依赖**规则：编译期 → 快照 ← 运行时。快照是纯数据结构，不依赖任何管理类。OM2RtVarManager 彻底切断对 `graph_var_manager.h` 的依赖。

```
头文件依赖图（→ 表示 "依赖"）：

    ┌──────────────────┐
    │ om2_var_resource │  ← OM2 独立头文件
    │     .h           │     仅依赖: ge_tensor.h, op_desc.h, rt_external_mem.h
    └───┬───────┬──┬───┘     不依赖: graph_var_manager.h ✅
        │       │  │
        │       │  └──────────────────────────────┐
        │       │                                 │
        ▼       ▼                                 ▼
┌───────────┐  ┌──────────────┐          ┌──────────────────┐
│ graph_var │  │  graph_      │          │ om2_rt_var_      │
│ _manager  │  │  manager.h   │          │  manager.h       │
│  .h       │  │              │          │                  │
│           │  │  var_resource│          │  OM2RtVarManager │
│ VarManager│  │  _  (可选)   │          │  (运行时类)       │
│ VarResource│ │              │          │                  │
│           │  │              │          │  ✗ 不依赖        │
│ BuildOM2  │  │              │          │  graph_var_      │
│ VarRes()  │  │              │          │  manager.h ✅    │
└───────────┘  └──────────────┘          └──────────────────┘
   编译期            编译期                      运行时


依赖规则验证：
  ┌──────────┐     ┌───────────────┐     ┌────────────────┐
  │ 编译期    │ ──→ │   快照(纯数据) │ ←── │    运行时       │
  │VarManager│     │OM2VarResource │     │OM2RtVarManager │
  └──────────┘     └───────────────┘     └────────────────┘
       │                   │                    │
       │  写入(构建快照)    │   只读(查询)       │
       │                   │                    │
       └─── 无直接依赖 ────┼──── 无直接依赖 ────┘
                           │
                    单向数据流，无环
```

#### 3. 编译期与运行时交互界面

编译期和运行时通过 OM2VarResource 快照进行**单向数据传递**。快照在编译期构建，在运行时被读取。整个生命周期中快照被构建多次（每个图编译后覆盖），但只在首次 LoadOm2Graph 时被消费。

```
时间线 ──────────────────────────────────────────────────────────────────────→

 ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────┐
 │CompileGraph│  │CompileGraph│  │CompileGraph│  │ LoadOm2    │
 │   (图1)    │  │   (图2)    │  │   (图3)    │  │  Graph     │
 └─────┬──────┘  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘
       │               │               │               │
       ▼               ▼               ▼               ▼
 ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────────┐
 │BuildOM2  │    │BuildOM2  │    │BuildOM2  │    │GetOM2RtVar   │
 │VarRes()  │    │VarRes()  │    │VarRes()  │    │Manager()==   │
 │          │    │          │    │          │    │ nullptr?     │
 └────┬─────┘    └────┬─────┘    └────┬─────┘    └──┬───────┬───┘
      │               │               │             │       │
      ▼               ▼               ▼             │       │  是(首次)
 ┌─────────┐    ┌─────────┐    ┌─────────┐          │       │
 │GraphMgr │    │GraphMgr │    │GraphMgr │          │       ▼
 │.SetVar  │    │.SetVar  │    │.SetVar  │          │  ┌──────────┐
 │Resource │    │Resource │    │Resource │          │  │GraphMgr  │
 │(覆盖)   │    │(覆盖)   │    │(覆盖)   │          │  │.GetVar   │
 └─────────┘    └─────────┘    └─────────┘          │  │Resource()│
      │               │               │             │  └────┬─────┘
      │          图1变量          图1+图2+图3变量     │       │
      │          图1+图2变量                          │       ▼
      │               │               │             │  ┌──────────────┐
      │               │               │             │  │CreateOM2Rt   │
      │               │               │             │  │VarManager()  │
      │               │               │             │  │              │
      │               │               │             │  │  move(快照)  │
      │               │               │             │  │  ─────────→  │
      │               │               │             │  │ OM2RtVar     │
      │               │               │             │  │ Manager      │
      │               │               │             │  └──────────────┘
      │               │               │             │
      │    ┌──────────┴───────────────┘             │
      │    │                                        │
      │    │  交互界面：OM2VarResource               │
      │    │  ┌─────────────────────┐                │
      │    │  │  编译产物(只读)      │                │
      │    │  │  • 变量地址表        │                │
      │    │  │  • 偏移→内存类型     │                │
      │    │  │  • 格式转换路径      │                │
      │    │  │  • batch变量名映射   │                │
      │    │  │  • 变量初始值        │                │
      │    │  └─────────────────────┘                │
      │    │  数据流向: 编译期 ──构建──→ 快照 ──只读──→ 运行时
      │    │                                        │
```

**交互界面核心要点**：

| 维度 | 编译期 (VarManager) | 交互界面 (OM2VarResource) | 运行时 (OM2RtVarManager) |
|------|---------------------|--------------------------|-------------------------|
| **角色** | 快照生产者 | 不可变数据载体 | 快照消费者 |
| **访问方式** | 构建（写入） | 值传递（move） | 只读引用 |
| **构建时机** | 每次 CompileGraph 后 | — | — |
| **消费时机** | — | — | 首次 LoadOm2Graph |
| **可变性** | VarManager 可变 | 构建后不可变 | 运行时状态独立可变 |
| **线程安全** | VarManager::mutex_ | 值语义，无需保护 | recursive_mutex |

#### 4. 生命周期全景

```
Session 创建
  │
  ├─→ VarManager::Instance(sid)                    [编译期] Session 级
  │
  ├─→ CompileGraph(图1) ─→ BuildOM2VarResource() ─→ GraphMgr::SetVarResource()
  ├─→ CompileGraph(图2) ─→ BuildOM2VarResource() ─→ GraphMgr::SetVarResource()  [覆盖]
  ├─→ CompileGraph(图3) ─→ BuildOM2VarResource() ─→ GraphMgr::SetVarResource()  [覆盖]
  │
  ├─→ LoadOm2Graph(图1)
  │     ├─→ GetOM2RtVarManager(sid) == nullptr
  │     ├─→ CreateOM2RtVarManager(sid, snapshot)   [运行时] 懒创建
  │     └─→ OM2RtVarManager::Init(device_id, allocator)
  │
  ├─→ LoadOm2Graph(图2)
  │     └─→ GetOM2RtVarManager(sid) != nullptr     [已存在，跳过创建]
  │
  ├─→ 运行时请求
  │     ├─→ GetVarMemoryAddr(...)                   [物理内存分配]
  │     ├─→ IsVarReady(...) / SetVarIsReady(...)    [就绪状态]
  │     └─→ TransVarDataIfNeeded(...)               [跨图迁移]
  │
  ├─→ UnloadOm2Graph(图1)                          [OM2RtVarManager 保持存活]
  │
  └─→ InnerSession::Finalize()
        └─→ DestroyOM2RtVarManager(sid)            [Session 级销毁]
```

#### 5. 组件清单

| 组件 | 所属层 | 职责 | 位置 | 生命周期 |
|------|--------|------|------|---------|
| VarManager | 编译期 | 逻辑偏移分配、快照构建 | `base/graph/manager/` | Session |
| GraphManager | 编译期 | 持有 OM2VarResource 快照 | `compiler/graph/manager/` | Session |
| OM2VarResource | 快照 | 编译产物不可变数据载体 | `inc/framework/common/` | Session（值语义） |
| OM2RtVarManager | 运行时 | 物理内存管理、就绪状态、跨图迁移 | `runtime/v1/common/runtime/` | Session |
| ModelExecutor | 运行时 | OM2 图加载/卸载，触发 OM2RtVarManager 懒创建 | `runtime/v1/graph/execute/` | Session |
| InnerSession | 框架 | Session 管理，Finalize 时销毁 OM2RtVarManager | `api/session/session/` | Session |
| ExpandableMemAllocator | 基础设施 | HBM 物理内存分配 | — | 注入 |
| MemoryManager | 基础设施 | 回退内存分配 | — | 注入 |

## 软件功能

OM2RtVarManager 提供以下主要功能：

1. **物理内存管理**：逻辑地址到物理地址的延迟分配与转换（`GetVarMemoryAddr`、`FreeVarMemory`）
2. **就绪状态管理**：按设备 ID 跟踪变量就绪状态（`IsVarReady`、`SetVarIsReady`）
3. **跨图数据迁移**：线程池并行的变量数据格式转换（`TransVarDataIfNeeded`）
4. **查询接口**：从不可变快照进行只读查询（`IsVarExist`、`GetVarAddr`、`GetTransRoad` 等）
5. **快照构建**：VarManager 在编译期构建 OM2VarResource 快照（`BuildOM2VarResource`）

## 设计约束

1. **VarManager 现有代码不做修改**：仅新增 `BuildOM2VarResource()` 方法
2. **OM2RtVarManager 完全独立实现**：不依赖 VarManager
3. **OM2 常量权重由 codegen 处理**：不经过变量管理器
4. **OM2RtVarManager 是 session 级别单例**：生命周期与 session 对齐
5. **OM2 独立类型**：OM2VarResource 使用 OM2 专用结构体（OM2VarAddrInfo、OM2VarDevAddrInfo、OM2TransNodeInfo），不复用 `graph_var_manager.h` 中的 VarAddrMgr、VarDevAddrMgr、TransNodeInfo
6. **单向依赖**：编译期 → 快照 → 运行时，快照是纯数据结构，不依赖任何管理类
7. **不可变性**：OM2VarResource 是编译期产物的不可变快照，OM2RtVarManager 读取快照但不修改

## 假设和依赖关系

- **VarManager（OM1）运行时**：OM2RtVarManager 与 OM1 的 VarManager 运行时并行共存，不涉及调用方迁移
- **InnerSession**：OM2RtVarManager 通过 InnerSession 访问 GraphManager 获取快照
- **ExpandableMemoryAllocator**：运行时物理内存分配依赖 HBM 可扩展分配器
- **MemoryManager**：作为 allocator 失败时的回退内存管理器
- **ThreadPool**：跨图数据迁移依赖线程池进行并行处理

# 特性1：VarManager 编译期与运行时分离 需求分析&设计

## 整体介绍

本特性的核心思路是将 VarManager 的运行时职责独立为 OM2RtVarManager，两者通过不可变快照 OM2VarResource 传递数据。设计遵循以下原则：

- **单向依赖**：`VarManager → OM2VarResource ← OM2RtVarManager`
- **OM2 独立类型**：快照使用 OM2 专用结构体，切断头文件依赖
- **不可变性**：快照是编译期产物的只读副本
- **线程安全**：OM2RtVarManager 使用 `recursive_mutex` 保护所有可变运行时状态
- **延迟实例化**：OM2RtVarManager 在首次 LoadOm2Graph 时懒创建

## 功能需求

### OM2VarResource 快照数据结构

1. 介绍

    OM2VarResource 是编译期产物的不可变快照，用于在编译期和运行时之间传递变量管理数据。快照包含编译产物，不包含运行时状态。

    **与 VarResource 成员的映射关系**：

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

    **关键设计决策**：

    - **OM2 独立类型**：不复用 VarAddrMgr、VarDevAddrMgr、TransNodeInfo，快照构建时进行类型转换（VarAddrMgr → OM2VarAddrInfo），切断头文件依赖
    - **不含 OpDescPtr**：OM2VarAddrInfo 中移除 op_desc 字段，初始值数据提取到 `var_init_values` map 中
    - **包含 batch_var_name_map**：运行时 VarKey 生成必需，多 batch 克隆场景下变量名归一化到原始名
    - **不含 file_constant_var_map**：纯编译期内存去重，内存地址在编译期已固化到 op 的 output offset 中
    - **不含 staged_var_desc 和 broadcast_info**：staged_var_desc 为编译期 ModelCache 专用，broadcast_info 无运行时消费代码

2. 输入

    - 来源：VarManager 的 VarResource 内部状态
    - 触发时机：每次 CompileGraph 完成后
    - 输入数据：var_addr_mgr_map_、var_offset_map_、cur_var_tensor_desc_map_ 等编译产物

3. 处理

    A. 快照构建流程（`VarResource::BuildSnapshot`）：
    - 加锁保护 VarResource 内部状态
    - 类型转换：VarAddrMgr → OM2VarAddrInfo（去掉 op_desc，提取 init_value 到 var_init_values）
    - 直接拷贝类型一致的成员：var_offset_map_、cur_var_tensor_desc_map_、batch_var_name_map_ 等
    - TransNodeInfo → OM2TransNodeInfo 转换

    B. 快照存储：
    - 每次 CompileGraph 完成后覆盖 GraphManager::var_resource_
    - 快照包含到当前图为止所有已编译图的完整数据（VarManager 是累积的）

4. 输出

    - OM2VarResource 结构体，存储在 GraphManager 中
    - 在 LoadOm2Graph 时传递给 OM2RtVarManager 构造函数

### OM2RtVarManager 运行时变量管理器

1. 介绍

    OM2RtVarManager 是 OM2 在线形态的运行时变量管理器，负责物理内存管理、就绪状态管理和跨图数据迁移。该类完全独立于 VarManager，仅依赖不可变快照 OM2VarResource。

    **类定义**：

    ```cpp
    // runtime/v1/common/runtime/om2_rt_var_manager.h

    namespace gert {

    class OM2RtVarManager {
     public:
      explicit OM2RtVarManager(ge::OM2VarResource &&resource);
      ~OM2RtVarManager();

      // 初始化：注入运行时依赖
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

    **方法对照表（OM2 新增）**：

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

2. 输入

    - 构造参数：`OM2VarResource &&resource`（从 GraphManager 获取的不可变快照）
    - Init 参数：device_id、ExpandableMemoryAllocator 指针、MemoryManager 指针（可选回退）
    - 运行时请求参数：graph_name、logic_addr、memory_type、device_id 等

3. 处理

    A. **GetVarMemoryAddr — 逻辑地址→物理地址转换**：
    - 快速路径 1：RDMA 内存类型 → 直接返回逻辑地址（已是物理指针）
    - 快速路径 2：外部变量内存 → 偏移计算返回物理地址
    - 默认路径：调用 AllocatePhysicalAddr 进行延迟分配

    B. **AllocatePhysicalAddr — 物理地址分配**：
    - 查缓存（dev_addr_cache_），处理子张量访问场景（FindContainingVar）
    - 首次访问时分配物理内存：优先使用 ExpandableMemoryAllocator，失败后回退到 MemoryManager
    - 缓存分配结果，从快照读取初始值（InitVarIfHasInitValue）

    C. **TransVarDataIfNeeded — 跨图数据迁移**：
    - 使用线程池并行处理多个变量节点
    - 对每个节点：初始化 changed_graph_id → 判断是否需要迁移 → 获取源变量物理地址 → 获取转换路径 → 执行数据迁移 → 清除迁移标记

    D. **VarKey — 变量键值生成**：
    - 与 VarResource::VarKey 行为一致的私有方法
    - 多 batch 克隆场景下通过 batch_var_name_map 归一化变量名
    - key = batch_var_name + format + "_" + datatype

4. 输出

    - 物理内存地址（uint8_t *）：返回给调用方用于设备内存访问
    - Status 返回值：SUCCESS 或 FAILED
    - 查询结果：布尔值、指针、描述信息等

### 全局访问点与生命周期管理

1. 介绍

    OM2RtVarManager 通过全局静态 map 管理，以 session_id 为键。提供 Create/Get/Destroy 三个全局函数。

    ```cpp
    // runtime/v1/common/runtime/om2_rt_var_manager.cc

    namespace gert {

    static std::map<uint64_t, std::unique_ptr<OM2RtVarManager>> g_om2_rt_var_managers;
    static std::mutex g_om2_rt_var_managers_mutex;

    OM2RtVarManager *GetOM2RtVarManager(uint64_t session_id);
    void CreateOM2RtVarManager(uint64_t session_id, ge::OM2VarResource &&resource);
    void DestroyOM2RtVarManager(uint64_t session_id);

    } // namespace gert
    ```

2. 输入

    - session_id：会话标识
    - OM2VarResource：编译期快照数据

3. 处理

    - CreateOM2RtVarManager：加锁后创建 OM2RtVarManager 实例并存入全局 map
    - GetOM2RtVarManager：加锁后按 session_id 查找并返回指针
    - DestroyOM2RtVarManager：加锁后先调用 FreeVarMemory() 释放物理内存，再从 map 中移除

4. 输出

    - OM2RtVarManager 指针（Get 操作），nullptr 表示不存在

### 编译期集成：快照构建与存储

1. 介绍

    在 CompileGraph 完成后，OM2 模式下构建 OM2VarResource 快照并存入 GraphManager。GraphManager 是 session 级别结构（属于 InnerSession），持有所有图的 GraphNode。

    **GraphManager 新增**：

    ```cpp
    // compiler/graph/manager/graph_manager.h

    class GraphManager {
     public:
      void SetVarResource(ge::OM2VarResource &&resource);
      const ge::OM2VarResource &GetVarResource() const;
      bool HasVarResource() const;
     private:
      std::optional<ge::OM2VarResource> var_resource_;
    };
    ```

    **VarManager 新增方法（唯一修改）**：

    ```cpp
    // base/graph/manager/graph_var_manager.h

    class VarManager {
     public:
      // ... 现有方法不动 ...
      ge::OM2VarResource BuildOM2VarResource() const;
    };
    ```

2. 输入

    - CompileGraph 完成事件
    - VarManager 当前累积的编译产物

3. 处理

    - CompileGraph 完成 → 判断 OM2 模式 → 调用 VarManager::BuildOM2VarResource() → 存入 GraphManager
    - 每次编译完成后覆盖更新（快照包含到当前图为止所有已编译图的完整数据）

    **构建时机**：
    ```
    图1编译完成 → BuildOM2VarResource() → 覆盖 GraphManager::var_resource_
    图2编译完成 → BuildOM2VarResource() → 覆盖 GraphManager::var_resource_
    图3编译完成 → BuildOM2VarResource() → 覆盖 GraphManager::var_resource_
    LoadGraph    → 首次创建 OM2RtVarManager（懒创建，使用最新快照）
    ```

4. 输出

    - GraphManager 中存储的 OM2VarResource 快照

### 运行时集成：懒创建与销毁

1. 介绍

    OM2RtVarManager 在 ModelExecutor::LoadOm2Graph 中懒创建，在 InnerSession::Finalize 中销毁。UnloadOm2Graph 不销毁 OM2RtVarManager（session 级别生命周期）。

2. 输入

    - LoadOm2Graph：GeRootModel、GraphNode、aclrtStream
    - Finalize：session_id

3. 处理

    A. **LoadOm2Graph 中懒创建**：
    - 从 GeRootModel 取 OM2 buffer 构造 ModelData
    - 委托 Om2ModelManager 加载模型
    - 首次调用时通过 InnerSession 访问 GraphManager 获取快照
    - 创建 OM2RtVarManager 并调用 Init 注入运行时依赖

    B. **Finalize 中销毁**：
    - 在现有清理流程后调用 DestroyOM2RtVarManager

    C. **UnloadOm2Graph 不销毁**：
    - 仅卸载执行器、释放 .so 和 device 内存
    - OM2RtVarManager 保持存活（session 级别生命周期）

4. 输出

    - OM2RtVarManager 实例（创建）或销毁

## 非功能需求

### 可维护性

- **职责分离**：编译期（VarManager）和运行时（OM2RtVarManager）职责清晰分离，通过不可变快照接口通信
- **单向依赖**：编译期 → 快照 → 运行时，消除循环依赖
- **OM2 独立类型**：切断 OM2RtVarManager 对 graph_var_manager.h 的头文件依赖
- **最小化修改**：VarManager 仅新增一个方法，现有代码不做修改

### 可测试性

- OM2VarResource 快照构建可独立测试（不依赖运行时基础设施）
- OM2RtVarManager 可通过手动构造快照进行单元测试
- VarKey 一致性可通过与 VarResource::VarKey 对比验证

### 可移植性

- OM2VarResource 使用 OM2 专用结构体，不依赖 VarManager 内部类型
- 头文件依赖最小化：om2_var_resource.h 仅依赖 ge_tensor.h、op_desc.h、rt_external_mem.h

### 可靠性

- **线程安全**：OM2RtVarManager 使用 `recursive_mutex` 保护所有可变运行时状态
- **延迟分配**：物理内存在首次访问时才分配，减少资源浪费
- **回退机制**：ExpandableMemoryAllocator 失败时回退到 MemoryManager

### 平台化要求

本设计不涉及芯片区分。OM2RtVarManager 的运行时依赖（ExpandableMemoryAllocator、MemoryManager）通过 Init 注入，不直接依赖平台相关单例。

### 特性交叉分析

详见 [cross_feature_check.md](../../zh/design/cross_feature_check.md)

## 性能

### 模型编译时长

- **BuildOM2VarResource()**：在 CompileGraph 完成后执行，涉及类型转换和 map 拷贝
- 影响评估：变量数通常 < 1000，map 拷贝开销可忽略
- 每次 CompileGraph 后覆盖构建，不会累积开销

### OM大小和加载占用内存

- **OM2VarResource 快照**：在 GraphManager 中存储一份，LoadOm2Graph 时传递给 OM2RtVarManager（move 语义）
- **运行时内存**：OM2RtVarManager 的物理内存分配量与现有 VarManager 一致（dev_addr_cache_ 替代原有缓存）
- 新增内存开销：仅快照数据结构本身，通常 < 1MB

### 执行性能

- **GetVarMemoryAddr 快速路径**：RDMA 和外部变量内存路径无锁操作，性能不受影响
- **AllocatePhysicalAddr**：首次分配时加锁，后续命中缓存。与现有 VarManager 行为一致
- **TransVarDataIfNeeded**：线程池并行处理，与现有 TransVarDataUtils 行为一致
- **VarKey 生成**：内部复制实现，字符串拼接操作，与现有 VarResource::VarKey 行为一致

## 接口设计

### 新增/修改接口描述

**新增头文件**：
- `inc/framework/common/om2_var_resource.h`：OM2VarResource + OM2 结构体定义

**VarManager 新增方法**：
```cpp
ge::OM2VarResource BuildOM2VarResource() const;
```

**VarResource 新增方法**：
```cpp
ge::OM2VarResource BuildSnapshot(uint64_t var_mem_max_size,
                                   uint64_t var_mem_logic_base) const;
```

**GraphManager 新增方法**：
```cpp
void SetVarResource(ge::OM2VarResource &&resource);
const ge::OM2VarResource &GetVarResource() const;
bool HasVarResource() const;
```

**全局访问函数**：
```cpp
namespace gert {
OM2RtVarManager *GetOM2RtVarManager(uint64_t session_id);
void CreateOM2RtVarManager(uint64_t session_id, ge::OM2VarResource &&resource);
void DestroyOM2RtVarManager(uint64_t session_id);
}
```

### 接口检查项

| **检查项**   | **子检查项**                                                 | **是否涉及** |
| ------------ | ------------------------------------------------------------ | :----------- |
| **接口说明** | 接口是否需要评审，评审需关注接口兼容和接口约束（模块间可选，组件间必选） | 是，组件间新增接口需评审 |
| **接口说明** | 是否需要补充资料说明                                         | 否 |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等的说明             | 是 |
| **接口兼容** | 接口行为兼容性，修改前后行为是否发生变化，是否要通知相关组件 | 否，纯新增接口 |
| **接口兼容** | 接口有无兼容性，新接口在老版本上是否能正常工作，涉及本组件和外组件新增接口 | 不涉及，OM2 新形态 |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束                         | 是，需在 LoadOm2Graph 之前完成 CompileGraph |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错                       | 是 |
| **接口约束** | 是否需要设计单独的测试用例                                   | 是 |

## 软件设计

### 关键数据结构

**OM2 专用结构体定义**：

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

### 关键技术/算法

**1. VarKey 生成算法**

OM2RtVarManager 内部实现与 VarResource::VarKey 行为一致的私有方法：

```cpp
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

**2. FindContainingVar — 子张量访问查找**

遍历 var_addr_mgr_map 做范围匹配，找到包含指定逻辑地址的变量：

```cpp
uint64_t OM2RtVarManager::FindContainingVar(const uint8_t *logic_addr,
                                             uint64_t &inner_offset) const {
    uint64_t addr_val = PtrToValue(logic_addr);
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

**3. BuildSnapshot — 快照构建算法**

VarResource 内部执行类型转换和数据提取：

```cpp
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

### 流程设计

**编译期→快照→运行时 完整生命周期**：

```
Session 创建
    │
    ▼
InnerSession::InitializeVarManager ─→ VarManager 实例创建
    │
    ▼
CompileGraph(图1) ─→ 编译完成 ─→ BuildOM2VarResource() ─→ GraphManager::SetVarResource()
    │
    ▼
CompileGraph(图2) ─→ 编译完成 ─→ BuildOM2VarResource() ─→ GraphManager::SetVarResource()（覆盖）
    │
    ▼
LoadOm2Graph(图1)
    │
    ├── GetOM2RtVarManager(sid) == nullptr ─→ 首次加载
    │       │
    │       ▼
    │   GraphManager::GetVarResource() ─→ 获取快照
    │       │
    │       ▼
    │   CreateOM2RtVarManager(sid, snapshot) ─→ OM2RtVarManager 创建
    │       │
    │       ▼
    │   OM2RtVarManager::Init(device_id, allocator)
    │
    ▼
运行时请求
    │
    ├── GetVarMemoryAddr(graph_name, logic_addr, ...) ─→ 物理内存分配
    ├── IsVarReady(var_name, tensor_desc, device_id) ─→ 就绪状态查询
    ├── TransVarDataIfNeeded(var_nodes, graph_id, ...) ─→ 跨图数据迁移
    │
    ▼
UnloadOm2Graph(图1) ─→ 卸载执行器（OM2RtVarManager 保持存活）
    │
    ▼
InnerSession::Finalize() ─→ DestroyOM2RtVarManager(sid) ─→ OM2RtVarManager 销毁
```

### 对子模块的修改

| 子模块 | 修改内容 | 影响范围 |
|--------|---------|---------|
| base/graph/manager/graph_var_manager | VarResource 新增 BuildSnapshot()，VarManager 新增 BuildOM2VarResource() | 仅新增方法，不修改现有代码 |
| compiler/graph/manager/graph_manager | GraphManager 新增 var_resource_ 成员和 Get/Set/Has 方法 | 仅新增，不影响现有编译流程 |
| runtime/v1/graph/execute/model_executor | LoadOm2Graph 中新增 OM2RtVarManager 懒创建逻辑 | 仅 OM2 模式分支 |
| api/session/session/inner_session | Finalize 中新增 DestroyOM2RtVarManager 调用 | 仅新增清理步骤 |

### 错误处理

#### 系统错误

| 错误场景 | 处理方式 |
|---------|---------|
| ExpandableMemoryAllocator::MallocMemory 失败 | 永久禁用 allocator，回退到 MemoryManager::MallocMemory |
| MemoryManager::MallocMemory 失败 | 返回 nullptr，上层 GetVarMemoryAddr 返回 nullptr |
| FreeVarMemory 调用 | 遍历 dev_addr_cache_ 逐个释放物理内存 |
| 线程池 TransVarData 部分失败 | 收集首个失败状态并返回，其他任务继续执行后丢弃结果 |

#### 接口错误

| 接口 | 错误条件 | 返回值 |
|------|---------|--------|
| GetVarMemoryAddr | 无法分配物理内存 | nullptr |
| GetVarAddr | var_name 在快照中不存在 | FAILED |
| TransVarDataIfNeeded | 变量在快照中不存在或 GetVarAddr 失败 | FAILED |
| CopyAndTransformVar | 数据拷贝或格式转换失败 | FAILED |
| IsVarReady | var_name 不在 var_ready_set_ 中 | false |

## 安全检查

### 编码军规

参考 编码军规.md

### 编码检查项

| **检查项**                                         | **检查项说明**                                               | **是否涉及** |
| -------------------------------------------------- | ------------------------------------------------------------ | ------------ |
| **是否涉及资源生命周期管理（如线程池、内存池等）** | 资源生命周期过长可能导致资源不足、响应变慢、系统崩溃等严重系统稳定性和可靠性问题。明确资源的生命周期（进程级/Session级/Graph级等）可以帮助我们更好地控制资源的使用，确保资源的有效利用和及时释放。对于使用生命周期较长的资源，需要上代码设计会议评审或考虑其他技术手段。 | **是**。OM2RtVarManager 和 OM2VarResource 为 Session 级生命周期，在 InnerSession::Finalize 中销毁。dev_addr_cache_ 中的物理内存在 FreeVarMemory 或析构时释放。 |
| **是否创建新线程**                                 | 1）新创建的线程需要拷贝ThreadLocalContext、ErrorContext等上下文信息。2）新创建线程需要设置线程名称。 | **是**。TransVarDataIfNeeded 使用 ThreadPool 创建线程池（线程名 "ge_vartrans"），需确认上下文拷贝。 |

## 兼容性检查

| 兼容性场景 | 分析 |
|-----------|------|
| 老 OM 在新版本下执行 | **不受影响**。老 OM 走 OM1 路径，使用现有 VarManager 运行时，本设计为纯新增 OM2 路径 |
| 新 OM 在老版本下执行 | **不涉及**。OM2 是新形态，老版本不支持 OM2 加载 |
| OM1 与 OM2 混合 session | **并行共存**。同一 session 内 VarManager（OM1 运行时）和 OM2RtVarManager 独立工作，通过 session_id 隔离 |

## DT设计

### 测试边界

- **测试入口**：VarManager::BuildOM2VarResource()、OM2RtVarManager 构造和公共接口、全局访问函数
- **测试出口**：快照数据正确性、物理地址分配正确性、就绪状态正确性、VarKey 一致性
- **打桩模块**：Mock ExpandableMemoryAllocator、Mock MemoryManager、Mock OpDesc（构造 init_value）

### 测试设计

**用例类型: UT、ST、BBIT**

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
| ------------ | -------------- | ------------ | ------------ |
| **功能** | 快照构建正确性：验证 BuildOM2VarResource 输出的各字段与 VarResource 一致 | 构造 VarManager 状态，调用 BuildOM2VarResource，逐字段比对 | UT |
| **功能** | init_value 提取：验证 op_desc 上的 _init_value 被正确提取到 var_init_values | 构造带 init_value 的 op_desc，验证 var_init_values 非空且数据正确 | UT |
| **功能** | 查询接口正确性：手动构造 OM2VarResource，验证 IsVarExist、GetVarAddr、GetTransRoad 等返回正确结果 | 手动构造快照，调用各查询接口验证 | UT |
| **功能** | 就绪状态按设备独立：不同 device_id 的就绪状态互不干扰 | 设置 device 0 就绪，验证 device 1 仍为未就绪 | UT |
| **功能** | VarKey 一致性：OM2RtVarManager::VarKey 与 VarResource::VarKey 对相同输入产生相同输出 | 对 batch 变量名、不同 format/datatype 组合进行对比验证 | UT |
| **功能** | 多图编译快照累积：编译图1后快照含图1变量，编译图2后快照含图1+图2变量 | 顺序编译多个图，验证快照数据累积正确 | ST |
| **功能** | 端到端集成：CompileGraph → GraphManager 持有快照 → LoadOm2Graph → OM2RtVarManager 可用 | 完整编译→加载→推理流程验证 | ST |
| **功能** | Session 生命周期：Session 创建 → 编译 → 加载 → 卸载 → 销毁，OM2RtVarManager 正确创建和销毁 | 验证 GetOM2RtVarManager 在各阶段的返回值 | ST |
| **性能** | GetVarMemoryAddr 快速路径无锁性能 | 多线程并发调用 RDMA 路径，对比 OM1 路径性能 | UT |
| **性能** | 快照构建耗时 | 构造大量变量（>1000），测量 BuildOM2VarResource 耗时 | UT |
| **兼容性** | OM1 路径不受影响 | 在非 OM2 模式下运行现有测试套件，验证无回归 | BBIT |
| **特性交叉** | OM2RtVarManager 与 Om2ModelManager 生命周期协调 | 多次 Load/Unload OM2 图，验证 OM2RtVarManager 始终可用 | ST |

### 测试框架设计

现有 GE 测试框架（gtest）满足测试需求，不需要新增测试框架类。OM2RtVarManager 的单元测试可通过手动构造 OM2VarResource 结构体实现，无需依赖 VarManager 运行时基础设施。

## 验收标准

1. **功能验收**：
   - 快照构建正确：BuildOM2VarResource 输出与 VarResource 内部数据一致
   - 物理内存分配正确：GetVarMemoryAddr 返回有效设备地址
   - 就绪状态管理正确：IsVarReady/SetVarIsReady 按设备独立工作
   - 跨图数据迁移正确：TransVarDataIfNeeded 完成格式转换
   - VarKey 一致性：与 VarResource::VarKey 相同输入产生相同输出

2. **性能验收**：
   - 快照构建耗时 < 1ms（变量数 < 1000）
   - GetVarMemoryAddr 快速路径（缓存命中）无性能退化
   - 端到端推理性能无退化

3. **兼容性验收**：
   - OM1 路径所有现有测试无回归
   - OM1 与 OM2 可在同一 session 内并行工作

4. **质量验收**：
   - 新增代码单元测试覆盖率 > 80%
   - 无编译警告、无静态检查告警

## 实施计划

### 阶段一：数据结构

1. 新增 `om2_var_resource.h`：OM2VarResource、OM2VarAddrInfo、OM2VarDevAddrInfo、OM2TransNodeInfo
2. VarResource 新增 `BuildSnapshot()` 方法（含类型转换）
3. VarManager 新增 `BuildOM2VarResource()` 方法

**验证**：单元测试验证快照构建正确性

### 阶段二：集成编译期

1. GraphManager 新增 `var_resource_` 成员 + `Get/Set/Has`
2. CompileGraph 完成后调用 `BuildOM2VarResource()` 存入 GraphManager

**验证**：多图编译场景验证快照累积正确性

### 阶段三：OM2RtVarManager 实现

1. 新增 `om2_rt_var_manager.h`/`.cc`：完整类定义与实现
2. 全局访问点（Create/Get/Destroy）
3. LoadOm2Graph 中懒创建 OM2RtVarManager
4. Session Finalize 中销毁 OM2RtVarManager

**验证**：端到端 OM2 推理验证

## 文件组织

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

## 风险与缓解

| 风险 | 缓解 |
|------|------|
| 快照与 VarResource 不一致 | 每次 CompileGraph 后覆盖构建，LoadGraph 时取到最新完整数据 |
| VarKey 生成逻辑不一致 | 内部复制实现，单元测试对比验证相同输入产生相同 key |
| 多图编译中间快照不完整 | 快照仅在首次 LoadOm2Graph 时使用，此时所有相关图已编译完成 |
| 线程池并行 TransVarData 与 GetVarMemoryAddr 竞争 | recursive_mutex 保护所有可变状态 |
| 快照深拷贝开销 | 仅在 CompileGraph 和 LoadOm2Graph 时拷贝一次，变量数通常 < 1000 |
| 回退路径依赖 MemManager | 通过 Init 注入 fallback_mem_manager_，不直接依赖单例 |

## 与现有模块的关系

| 模块 | 关系 |
|------|------|
| VarManager（OM1） | 并行共存，不修改现有代码 |
| VarManagerPool | 管理 VarManager 实例（编译期），不受影响 |
| ModelRtVarManager（OM1） | 并行共存，OM2 不迁移调用方 |
| RtVarManager 抽象接口 | OM2RtVarManager 不继承，独立实现 |
| TransVarDataUtils（OM1） | 并行共存，OM2 使用自己的 TransVarDataIfNeeded |
| Om2ModelManager | OM2RtVarManager 在 LoadOm2Graph 中创建，生命周期更长 |
| Om2ModelExecutor | OM2RtVarManager 提供变量管理服务，生命周期更长 |
