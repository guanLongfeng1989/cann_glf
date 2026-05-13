# MiniDAG Stream 多流算法移植设计文档

## 简介

### 目的

本文档描述将 PR 2218（基于 minidag 的 stream 多流算法 pass）移植到 dev_dag_alg 分支的软件需求和设计方案。读者为 GE 团队开发人员。

### 范围

本文档包括：
- 算法核心移植（路径覆盖算法、流合并策略）
- Pass 集成（MiniDAGStreamPass 注册和环境变量支持）
- 测试用例设计（聚焦算法正确性）

本文档不包括：
- minidag 基础框架重构（dag_graph、dag_node、dag_edge 基础结构保持现有实现）
- UT 测试文件移植（测试用例重新设计）
- 与 develop 分支的合并策略讨论

---

# 总体概述

## 软件概述

### 项目介绍

本项目是将 PR 2218 中的基于 minidag 的 stream 多流算法 pass 移植到 dev_dag_alg 分支。PR 2218 在 minidag 框架上新增了路径覆盖算法（Hopcroft_Karp）和流合并策略（CvStreamMerger Strategy3/Strategy4），实现了更高效的物理流分配。

当前 dev_dag_alg 分支已有基础的 minidag DAG 框架（dag_graph、dag_node、dag_edge 等），但缺少核心多流算法。本次移植将填补这一能力缺口。

### 产品环境介绍

本移植工作是 GE 图编译器的一部分，涉及：
- **编译器模块**：`compiler/graph/build/dag/`（minidag 算法层）、`compiler/graph/build/stream/`（Pass 集成）
- **运行时模块**：不直接涉及，但流分配结果影响运行时执行
- **外部依赖**：依赖 GE Pass 注册机制、环境变量读取接口

系统架构关系图：

```mermaid
flowchart TB
    subgraph GECompiler["GE 编译器"]
        A[LogicalStreamAllocator] --> B[MiniDAGStreamPass<br/>移植目标]
        B --> C[其他 Stream Passes]
    end

    subgraph MiniDAG["minidag 算法层<br/>移植范围"]
        D[DagStreamAllocator<br/>ByPathCover]
        E[Hopcroft_Karp<br/>路径覆盖]
        F[CvStreamMerger<br/>流合并]
    end

    B --> D
    D --> E
    D --> F
```

## 软件功能

本次移植实现以下核心功能：

### 功能列表

| 功能编号 | 功能名称 | 功能描述 |
|---------|---------|---------|
| F1 | 路径覆盖算法 | 基于 Hopcroft_Karp 二分图匹配求解 DAG 最小路径覆盖 |
| F2 | 流合并策略 | Strategy3（基于冲突窗口）和 Strategy4（全局负载均衡）两种流合并算法 |
| F3 | MiniDAGStreamPass 集成 | GE Pass 注册、环境变量读取、base_stream_id 管理 |
| F4 | 算法测试框架 | 聚焦算法正确性的 UT 测试用例设计 |

### 功能关系图

```mermaid
graph LR
    F3[Pass 集成] --> F1[路径覆盖]
    F1 --> F2[流合并]
    F4[测试框架] --> F1
    F4 --> F2
```

## 设计约束

1. **代码风格约束**：新增文件以 `dag_` 开头（如 `dag_stream_devide.h`、`dag_cv_stream_merger.h`），算法实现完全保持 PR 2218 原样，仅修改文件命名。

2. **架构约束**：遵循 GE 流分配 Pass 链架构，不破坏图结构稳定性原则（见 `docs/architecture/constraints/stream_allocator.md`）。

3. **兼容性约束**：
   - 对齐 pr_2126 的 `base_stream_id` 机制
   - 动态 while body NetOutput 处理逻辑对齐 pr_2126
   - 不影响现有 Pass 链执行顺序

4. **测试约束**：不移植原有测试文件，重新设计聚焦算法正确性的测试用例。

5. **能力不支持**：
   - 不支持动态 Shape 模型的编译期多流优化（minidag 仅适用于静态 Shape）
   - 不支持用户自定义流合并策略（仅支持内置 Strategy3/Strategy4）

## 假设和依赖关系

### 依赖关系

| 依赖项 | 依赖类型 | 说明 |
|--------|---------|------|
| dev_dag_alg 现有 minidag 框架 | 内部依赖 | dag_graph、dag_node、dag_edge 等基础结构必须存在 |
| GE Pass 注册机制 | 框架依赖 | REGISTER_CUSTOM_PASS 机制可用 |
| ge::GetContext().GetOption() | 框架依赖 | 配置项读取接口可用 |
| context.AllocateNextStreamId() | 框架依赖 | base_stream_id 分配接口可用 |

### 假设

1. 当前分支的 `dag_adapter.h/cc` 文件存在，且 `FromGEGraph` 接口可修改返回值类型为 `graphStatus`。
2. PR 2218 的算法实现正确且稳定，移植后无需修改逻辑。
3. 环境变量机制（`std::getenv`）在目标编译环境中可用。

---

# 特性1：路径覆盖算法移植

## 整体介绍

路径覆盖算法用于计算 DAG 的最小路径覆盖数，是 ByPathCover 流分配策略的核心。算法基于二分图匹配原理：将 DAG 节点拆分为出点和入点，使用 Hopcroft_Karp 算法求解最大匹配，最小路径覆盖数 = 节点数 - 最大匹配数。

## 功能需求

### FR1.1：Hopcroft_Karp 算法实现

**介绍**：
提供标准 Hopcroft_Karp 算法实现，用于求解二分图最大匹配。

**输入**：
- `Nnodes`：DAG 节点数量
- `add_edge(from, to, cap)`：添加边（from→to）

**处理**：
1. 构建二分图：源点 s→左点（1..Nnodes），左点→右点（Nnodes+1..2*Nnodes），右点→汇点 t
2. BFS 构建层次图
3. DFS 多路增广，求解最大流
4. 提取匹配结果，构建路径列表

**输出**：
- `min_stream()`：返回最小路径覆盖数
- `get_route()`：返回路径列表（`vector<vector<int>>`）

---

### FR1.2：路径覆盖计算流程

**介绍**：
ByPathCover 方法集成 Hopcroft_Karp 算法，完成从 DAGGraph 到逻辑流路径的转换。

**输入**：
- `DAGGraph& graph`：输入 DAG
- `StreamAllocConfig& config`：配置（max_stream_id、base_stream_id、merge_strategy）

**处理**：
1. 构建节点 ID 映射（1-based 索引，适配 Hopcroft_Karp）
2. 构建二分图，添加边
3. 调用 `hk.min_stream()` 计算最小路径覆盖
4. 获取路径列表 `get_route()`
5. 转换为 0-based 索引路由（适配 CvStreamMerger）
6. 调用 CvStreamMerger 进行流合并
7. 分配 stream_id（base_stream_id + 物理流索引）

**输出**：
- `config.required_streams`：实际使用的物理流数量
- 节点 `stream_id`：每个节点分配的流 ID

---

## 非功能需求

### NFR1.1：算法正确性

- 最小路径覆盖数计算正确（验证：节点数 - 最大匹配数）
- 路径提取正确（验证：路径覆盖所有节点，无交叉）
- 算法在边界情况下不崩溃（空图、单节点、无边图）

### NFR1.2：性能要求

- 编译时长影响：小规模图（<50节点）<10ms，中规模图（50-500节点）<100ms
- 不影响 GE 整体编译性能（Pass 为可选开关，默认关闭）

---

## 软件设计

### 关键数据结构

**Hopcroft_Karp 内部结构**：
```cpp
struct Edge {
  int from, to, cap, flow;
};

// 成员变量
vector<Edge> edges;          // 边列表
vector<vector<int>> G;       // 邻接表
vector<bool> vis;            // BFS 访问标记
vector<int> dis;             // 距离标记
vector<int> cur;             // 当前弧优化
vector<vector<int>> route;   // 输出路径列表
```

### 关键技术/算法

**Hopcroft_Karp 算法流程**：
1. BFS：构建层次图，标记距离
2. DFS：多路增广，使用当前弧优化
3. 路径提取：从入点无前驱的节点开始，沿着匹配边提取路径

### 流程设计

```mermaid
flowchart TB
    A[输入 DAGGraph] --> B[构建节点ID映射<br/>1-based索引]
    B --> C[构建二分图<br/>添加边 add_edge]
    C --> D[Hopcroft_Karp<br/>BFS + DFS]
    D --> E[计算最大匹配]
    E --> F[提取路径<br/>get_route]
    F --> G[转换为0-based索引]
    G --> H[输出逻辑流路径]
```

### 对子模块的修改

| 文件 | 修改类型 | 修改内容 |
|------|---------|---------|
| `dag_stream_devide.h` | 新增 | Hopcroft_Karp 算法实现（原 `stream_devide.h`） |

---

# 特性2：流合并策略移植

## 整体介绍

流合并策略用于将逻辑流路径合并为物理流，在物理流数量受限时优化流分配效果。提供两种策略：Strategy3（基于冲突窗口）和 Strategy4（全局负载均衡）。

## 功能需求

### FR2.1：流合并接口

**介绍**：
CvStreamMerger 提供统一的流合并接口，根据配置选择 Strategy3 或 Strategy4。

**输入**：
- `DAGGraph& dag`：输入 DAG
- `logical_stream_routes`：逻辑流路径列表
- `CvStreamMergeOptions`：配置参数

**处理**：
- Strategy3：基于冲突窗口的贪心合并
- Strategy4：全局负载均衡 + 冲突优化

**输出**：
- `logical_to_physical_stream`：逻辑流 → 物理流映射
- `graphStatus`：执行结果

---

### FR2.2：Strategy3 实现

**介绍**：
基于冲突窗口的贪心合并策略，适合小规模图（<50节点）。

**输入**：
- 逻辑流路径列表
- 窗口宽度（`window_width=6`）

**处理**：
1. 按 earliest_level 排序逻辑流
2. 遍历每个逻辑流，计算候选物理流的冲突分数
3. 选择冲突最小的物理流（优先复用已有流）
4. 窗口内冲突低（<low_conflict_limit）则合并

**输出**：
- 物理流数量通常 ≤ window_width

---

### FR2.3：Strategy4 实现

**介绍**：
全局负载均衡策略，适合大规模图（>50节点）。

**输入**：
- 逻辑流路径列表
- 权重参数（event_local_weight、window_balance_weight 等）

**处理**：
1. 构建 unit dependency graph（节点依赖图）
2. 计算全局 level loads（每层的流负载）
3. 按 earliest_level 排序，选择最优物理流
4. 评分依据：事件局部性、窗口均衡、总负载、并行冲突、新流惩罚、主流奖励

**输出**：
- 物理流数量在限制范围内，负载均衡

---

## 非功能需求

### NFR2.1：策略正确性

- 物理流数量不超过限制（physical_stream_limit）
- 流合并后无并行冲突（验证：依赖节点不在同一物理流）
- 负载均衡（Strategy4）：流间负载差异 < 20%

### NFR2.2：性能要求

- Strategy3：小图（<50节点）<10ms
- Strategy4：中图（50-500节点）<50ms

---

## 软件设计

### 关键数据结构

**CvStreamMergeOptions**：
```cpp
struct CvStreamMergeOptions {
  CvStreamMergeStrategy strategy = CvStreamMergeStrategy::kStrategy4;
  int32_t physical_stream_limit = 8;
  int32_t window_width = 6;
  int32_t candidate_limit = 6;
  int32_t low_conflict_limit = 3;
  // Strategy4 权重参数
  double event_local_weight = 3.0;
  double window_balance_weight = 4.0;
  double total_load_weight = 1.0;
  double parallel_conflict_weight = 4.0;
};
```

**CvUnitProfile**（内部）：
```cpp
struct CvUnitProfile {
  int32_t unit_id = -1;
  std::vector<int32_t> node_indices;
  int32_t earliest_level = 0;
  int32_t peak_level_load = 0;
};
```

### 流程设计

```mermaid
flowchart TB
    A[输入逻辑流路径] --> B{策略选择}
    B -->|Strategy3| C[冲突窗口合并]
    B -->|Strategy4| D[全局负载均衡]
    C --> E[计算候选流冲突分数]
    E --> F[选择最优物理流]
    D --> G[计算全局level loads]
    G --> H[评分并选择物理流]
    F --> I[输出物理流映射]
    H --> I
```

### 对子模块的修改

| 文件 | 修改类型 | 修改内容 |
|------|---------|---------|
| `dag_cv_stream_merger.h` | 新增 | CvStreamMerger 类声明（原 `cv_stream_merger.h`） |
| `dag_cv_stream_merger.cc` | 新增 | CvStreamMerger 实现（原 `cv_stream_merger.cc`） |

---

# 特性3：Pass 集成与环境变量支持

## 整体介绍

MiniDAGStreamPass 作为 GE 编译器的一个 Pass 注册到 LogicalStreamAllocator 的 Pass 链中，提供环境变量配置接口和 base_stream_id 管理机制。

## 功能需求

### FR3.1：Pass 注册

**介绍**：
通过 REGISTER_CUSTOM_PASS 注册 MiniDAGStreamPass，作为可选 Pass。

**输入**：
- `ge.autoMultistreamParallelMode`：开关配置（"dag_multi_stream" 时启用）

**处理**：
1. 检查配置项，非 "dag_multi_stream" 时跳过
2. 读取环境变量（MINIDAG_STREAM_LIMIT、MINIDAG_MERGE_STRATEGY）
3. 获取 base_stream_id
4. 调用 DAGAdapter::FromGEGraph 构建 DAG
5. 调用 DagStreamAllocator::ByPathCover 分配流
6. 设置节点 stream_id

**输出**：
- `graphStatus`：执行结果
- 节点 stream_id：更新到 GE Graph

---

### FR3.2：环境变量支持

**介绍**：
提供环境变量配置接口，支持物理流上限和策略选择。

**输入**：
- `MINIDAG_STREAM_LIMIT`：物理流上限（如 8 表示 8 个物理流）
- `MINIDAG_MERGE_STRATEGY`：策略选择（3=Strategy3, 4=Strategy4）

**处理**：
- 优先级：环境变量 > 入参配置
- 未设置时使用默认值

**输出**：
- `effective_max_stream_id`：有效物理流上限
- `merge_strategy`：有效策略

---

### FR3.3：base_stream_id 对齐 pr_2126

**介绍**：
对齐 pr_2126 的 base_stream_id 机制，确保 minidag 分配的流 ID 不与主流冲突。

**输入**：
- `context.AllocateNextStreamId()`：获取基准流 ID

**处理**：
- 所有 minidag 分配的流 ID = base_stream_id + 物理流索引

**输出**：
- `base_stream_id`：基准流 ID（配置字段）

---

### FR3.4：动态 while body NetOutput 处理

**介绍**：
对齐 pr_2126，动态图上 while 算子的静态 body 子图的 NetOutput 需固定在 stream 0。

**输入**：
- 节点类型判断：IsDynamicWhileBodyNetOutput

**处理**：
- 判断节点是否为动态 while body 的 NetOutput
- 固定分配 stream 0

**输出**：
- 特殊节点的 stream_id = 0

---

## 非功能需求

### NFR3.1：兼容性

- 不影响现有 Pass 链执行顺序
- 开关关闭时（默认）不影响编译流程
- base_stream_id 对齐 pr_2126，确保与主流无冲突

### NFR3.2：可配置性

- 环境变量优先级高于入参配置
- 未配置时使用默认值，保持向后兼容

---

## 软件设计

### 关键数据结构

**StreamAllocConfig 扩展**：
```cpp
struct StreamAllocConfig {
  int64_t max_stream_id = -1;      // 入参：-1 无上限，>=0 上限
  int64_t required_streams = 0;    // 出参：实际使用流数量
  int64_t base_stream_id = 0;      // 入参：基准流 ID（新增）
  CvStreamMergeStrategy merge_strategy = CvStreamMergeStrategy::kStrategy3;  // 新增
};
```

### 流程设计

```mermaid
flowchart TB
    A[检查开关<br/>ge.autoMultistreamParallelMode] -->|dag_multi_stream| B[读取环境变量<br/>MINIDAG_STREAM_LIMIT]
    A -->|其他| C[跳过 Pass<br/>return SUCCESS]
    B --> D[读取环境变量<br/>MINIDAG_MERGE_STRATEGY]
    D --> E[获取 base_stream_id<br/>context.AllocateNextStreamId]
    E --> F[构建 DAG<br/>DAGAdapter::FromGEGraph]
    F --> G[执行 ByPathCover<br/>路径覆盖 + 流合并]
    G --> H[分配 stream_id<br/>base + 物理流索引]
    H --> I[返回 required_streams]
```

### 对子模块的修改

| 文件 | 修改类型 | 修改内容 |
|------|---------|---------|
| `dag_stream_allocator.h` | 修改 | 新增 base_stream_id、merge_strategy 字段，ByPathCover 方法，IsDataOrOutputNode |
| `dag_stream_allocator.cc` | 修改 | 新增 ByPathCover 实现、IsDataOrOutputNode 实现 |
| `dag_stream_allocator_pass.cc` | 修改 | 环境变量读取、base_stream_id、动态 while body NetOutput 处理 |

---

# 特性4：测试框架设计

## 整体介绍

重新设计测试用例，聚焦算法正确性，覆盖路径覆盖算法、流合并策略、Pass 集成等核心场景。

## 测试边界

**测试入口**：
- DagStreamAllocator::ByPathCover
- CvStreamMerger::Merge
- Hopcroft_Karp 算法接口

**测试出口**：
- 路径覆盖数正确性
- 物理流数量限制
- 流合并无冲突
- stream_id 分配正确

**打桩模块**：
- DAGGraph 构造（手动构造测试图）
- StreamAllocConfig 配置

---

## 测试设计

### 测试场景矩阵

| 测试类 | 测试场景 | 图拓扑 | 验证要点 | 用例类型 |
|--------|---------|--------|---------|---------|
| DagStreamAllocatorTest | 简单线性图 | 1→2→3→4→5 | required_streams=1 | UT |
| | 多分支汇合图 | 1→{2,3}→4 | 路径覆盖数=2，需合并 | UT |
| | 独立并行图 | 1→{2,3}→{4,5} | 物理流数≤限制 | UT |
| | 空图 | 无节点 | required_streams=0 | UT |
| | Data/NetOutput节点 | 包含特殊节点 | stream_id=0 | UT |
| CvStreamMergerTest | 流限制测试 | 逻辑流=10，limit=4 | 物理流≤4 | UT |
| | Strategy3 vs Strategy4 | 同图对比 | 对比物理流数和负载 | UT |
| HopcroftKarpTest | 基础匹配测试 | 简单二分图 | 最大匹配正确 | UT |
| | 路径提取测试 | DAG 转二分图 | get_route()正确 | UT |

---

## 测试框架设计

使用 GoogleTest（gtest）框架，与 GE 项目现有 UT 测试框架一致。

**测试文件命名**：
- `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_test.cc`
- `tests/ge/ut/ge/graph/build/dag/dag_cv_stream_merger_test.cc`
- `tests/ge/ut/ge/graph/build/dag/dag_stream_devide_test.cc`

---

# 特性交叉分析

根据 `docs/guidelines/cross_feature_check.md` 的指引，逐项分析本需求与核心场景的关系：

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| **静态 Shape** | **适用** | MiniDAG 多流算法专为静态 Shape 设计，在编译期完成流分配优化。影响 LogicalStreamAllocator Pass 链，新增可选 Pass（开关控制）。不涉及 runtime/v1/ 路径，流分配结果通过 OM 文件下沉到 DavinciModel。 |
| **动态 Shape** | **不适用** | MiniDAG 算法不适用于动态 Shape（算法依赖完整图拓扑）。动态 Shape 场景下，Pass 开关默认关闭（ge.autoMultistreamParallelMode != "dag_multi_stream"），不影响 runtime/v2/ 路径。 |
| **动态 Shape 静态子图（图拆分）** | **适用** | 动态图中的静态子图（如 While body）走 v1 路径。本需求新增 `IsDynamicWhileBodyNetOutput` 函数，特殊处理动态 while body 的 NetOutput 节点（固定 stream 0），对齐 pr_2126。不涉及数据跨越 v2→v1 边界（无新增 LoweringGlobalData 数据）。 |
| **离线场景（atc 编译）** | **适用** | 影响离线编译流程，新增可选 Pass（MiniDAGStreamPass）。流分配结果序列化到 OM 文件（stream_id 字段），不改变 OM 文件格式结构。 |
| **在线场景（框架适配）** | **适用** | 影响在线编译流程（session 级别），新增可选 Pass。不影响与前端框架适配层的交互接口。 |

---

# 关键特性设计原则和软件约束检查

根据 `docs/architecture/constraints/stream_allocator.md` 的约束，检查设计方案的一致性：

## 检查结果

### 1. 图结构稳定性原则

**约束**：GE 逻辑流分流时依赖 topo 排序、topo id 连续，图结构不能发生变化。

**设计方案**：
- ✅ **符合**：MiniDAG 算法在独立 DAGGraph 结构上运行，不修改 GE ComputeGraph 结构
- ✅ dag_graph 维护 node_order_（拓扑序），算法依赖拓扑序分配流
- ✅ 流分配完成后，仅更新节点的 stream_id 属性，不改图结构

### 2. 分流模式区分

**约束**：
- 静态 shape：默认多流，支持单流特殊场景
- 动态 shape：默认单流，可通过配置开启多流

**设计方案**：
- ✅ **符合**：MiniDAG Pass 仅适用于静态 shape（开关控制）
- ✅ 动态 shape 场景下，Pass 默认跳过（ge.autoMultistreamParallelMode != "dag_multi_stream"）
- ✅ 特殊节点（Data、NetOutput、动态 while body NetOutput）固定 stream 0，符合约束

### 3. Pass 架构设计

**约束**：流分配采用 Pass 链式处理架构，各 Pass 按优先级依次执行。

**设计方案**：
- ✅ **符合**：MiniDAGStreamPass 通过 REGISTER_CUSTOM_PASS 注册，遵循 Pass 链架构
- ✅ Pass 为可选开关（默认关闭），不破坏现有 Pass 执行顺序
- ✅ Pass 执行时机：在 LogicalStreamAllocator Pass 链中，由开关控制是否执行

### 4. 动态图特殊处理

**约束**：动态图上的 While 算子的静态 body 子图的 NetOutput 需要在 stream id 0 上。

**设计方案**：
- ✅ **符合**：新增 `IsDynamicWhileBodyNetOutput` 函数，对齐 pr_2126
- ✅ 特殊处理逻辑：动态 while body 的 NetOutput 固定分配 stream 0

---

## 输出格式

### 设计文档检查结果

```markdown
- [x] 跨特性交叉影响：已按 cross_feature_check.md 逐场景分析，
      方案涉及 compiler/graph/build/stream/（Pass 集成），
      不涉及 runtime/v1/ 或 runtime/v2/ 路径（算法在编译期运行），
      已检查 stream_allocator.md 约束，方案符合图结构稳定性、分流模式区分、Pass 架构设计约束，
      不影响 RT2 动态 shape 执行流程（Pass 默认关闭）
- [x] 关键特性设计原则：已加载 stream_allocator.md，方案遵循 Pass 链架构、图结构稳定性约束，
      无突破已有设计原则
```

---

# 性能评估

## 模型编译时长

**影响阶段**：build 阶段（LogicalStreamAllocator Pass 链）

**性能评估**：
- MiniDAG Pass 为可选开关（默认关闭），不影响默认编译流程
- 启用时：
  - 小规模图（<50节点）：ByPathCover + CvStreamMerger <10ms
  - 中规模图（50-500节点）：ByPathCover + CvStreamMerger <100ms
  - 大规模图（>500节点）：需评估，建议 Strategy4

**影响评估**：
- 默认关闭时：无影响
- 启用时：编译时长增加 <100ms（中规模图）

---

## OM 大小和加载占用内存

**影响评估**：
- 流分配结果序列化到 OM 文件（节点 stream_id 字段）
- 不新增 OM 文件字段，不增加内存占用
- 物理流数量可能减少（合并优化），可能减少运行时流创建开销

---

## 执行性能

**影响评估**：
- 流分配优化可能提升并行执行效率（多流场景）
- Event/同步开销取决于物理流数量（合并后可能减少）
- 不影响运行时调度路径（流分配在编译期完成）

---

# 接口设计

## 新增/修改接口描述

### 新增接口

| 接口名称 | 文件路径 | 功能描述 |
|---------|---------|---------|
| `DagStreamAllocator::ByPathCover` | `dag_stream_allocator.h` | 路径覆盖流分配方法 |
| `CvStreamMerger::Merge` | `dag_cv_stream_merger.h` | 流合并接口 |
| `Hopcroft_Karp::min_stream` | `dag_stream_devide.h` | 最小路径覆盖计算 |

### 修改接口

| 接口名称 | 文件路径 | 修改内容 |
|---------|---------|---------|
| `StreamAllocConfig` | `dag_stream_allocator.h` | 新增 base_stream_id、merge_strategy 字段 |
| `DAGAdapter::FromGEGraph` | `dag_adapter.h` | 返回值改为 graphStatus（错误处理增强） |

---

## 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|---------|---------|
| **接口说明** | 接口是否需要评审 | 不涉及（内部算法接口） |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值 | 涉及（需在代码注释中明确） |
| **接口兼容** | 接口行为兼容性，修改前后行为是否发生变化 | 不涉及（新增接口） |
| **接口兼容** | 新接口在老版本上是否能正常工作 | 不涉及（可选 Pass） |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | 涉及（错误处理设计） |

---

# 错误处理

## 系统错误

| 错误场景 | 错误类型 | 处理方式 |
|---------|---------|---------|
| DAGAdapter::FromGEGraph 失败 | graphStatus::FAILED | 返回 FAILED，日志记录 "FromGEGraph error" |
| CvStreamMerger::Merge 失败 | graphStatus::FAILED | fallback 到 ByTopological，日志警告 |
| 空图输入 | 正常情况 | required_streams=0，返回 SUCCESS |

---

## 接口错误

| 接口 | 错误码 | 错误说明 |
|------|--------|---------|
| FromGEGraph | graphStatus::FAILED | GE Graph 转 DAG 失败 |
| Merge | graphStatus::FAILED | 流合并失败（fallback） |
| ByPathCover | 无错误码 | 出参 required_streams 返回实际流数 |

---

# 安全检查

## 编码检查项

| 检查项 | 是否涉及 | 说明 |
|--------|---------|------|
| 是否涉及资源生命周期管理 | 不涉及 | 算法无资源池、线程池等长期资源 |
| 是否创建新线程 | 不涉及 | 算法在编译期单线程执行 |

---

# 兼容性检查

## OM 文件兼容性

**老 OM 在新版本执行**：
- ✅ 无影响：老 OM 文件无 minidag 相关字段，新版本运行时可正常加载

**新 OM 在老版本执行**：
- ⚠️ 部分兼容：新 OM 文件可能有 minidag 分配的 stream_id，老版本运行时可正常解析（stream_id 字段通用）
- ✅ 不强制要求：minidag 为可选 Pass，新 OM 在老版本可执行

---

# DT 设计

## 测试边界

**测试入口**：
- `DagStreamAllocator::ByPathCover(graph, config)`
- `CvStreamMerger::Merge(dag, routes, logical_to_physical)`
- `Hopcroft_Karp::min_stream()`

**测试出口**：
- `config.required_streams` 数值验证
- `logical_to_physical` 映射正确性
- `get_route()` 路径覆盖验证

**打桩模块**：
- DAGGraph 手动构造
- StreamAllocConfig 配置注入

---

## 测试设计

**用例类型：UT**

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|---------|-----------|---------|---------|
| **功能** | 路径覆盖正确性 | 构造测试图，验证覆盖数 | UT |
| **功能** | 流合并正确性 | 构造逻辑流，验证物理流数 | UT |
| **功能** | 流限制有效性 | 设置 limit，验证不超过限制 | UT |
| **性能** | 小图性能 | 节点数<50，验证耗时<10ms | UT |
| **兼容性** | Data/NetOutput处理 | 包含特殊节点，验证 stream=0 | UT |
| **特性交叉** | 空图边界 | 无节点，验证不崩溃 | UT |

---

## 测试框架设计

使用 GoogleTest 框架，测试类设计：

```cpp
class DagStreamAllocatorTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test");
  }
  DAGGraphPtr graph_;
};

class CvStreamMergerTest : public testing::Test {
 protected:
  void SetUp() override {
    dag_ = std::make_shared<DAGGraph>("test");
    options_.physical_stream_limit = 8;
  }
  DAGGraphPtr dag_;
  CvStreamMergeOptions options_;
};
```

---

# 验收标准

| 验收项 | 验收标准 | 验证方法 |
|--------|---------|---------|
| **算法移植完成** | 所有新增文件编译通过 | 编译验证：bash build.sh --ge_compiler |
| **算法正确性** | UT 测试全部通过 | 测试验证：运行 dag_*_test |
| **Pass 集成完成** | MiniDAGStreamPass 注册成功 | Pass 链验证：检查 Pass 执行日志 |
| **环境变量支持** | MINIDAG_STREAM_LIMIT、MINIDAG_MERGE_STRATEGY 读取正确 | 配置验证：设置环境变量，检查日志 |
| **兼容性** | 不影响现有编译流程 | 回归测试：现有 UT/ST 全部通过 |
| **性能达标** | 中规模图编译时长增加 <100ms | 性能测试：对比启用前后编译时长 |

---

# 附录

## A. 文件清单

### 新增文件

| 文件路径 | 文件说明 |
|---------|---------|
| `compiler/graph/build/dag/dag_stream_devide.h` | Hopcroft_Karp 算法（原 stream_devide.h） |
| `compiler/graph/build/dag/dag_cv_stream_merger.h` | CvStreamMerger 头文件（原 cv_stream_merger.h） |
| `compiler/graph/build/dag/dag_cv_stream_merger.cc` | CvStreamMerger 实现（原 cv_stream_merger.cc） |

### 修改文件

| 文件路径 | 修改说明 |
|---------|---------|
| `compiler/graph/build/dag/dag_stream_allocator.h` | 新增 ByPathCover、base_stream_id、merge_strategy、IsDataOrOutputNode |
| `compiler/graph/build/dag/dag_stream_allocator.cc` | 新增 ByPathCover 实现、IsDataOrOutputNode 实现 |
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | 环境变量支持、base_stream_id、动态 while body NetOutput 处理 |
| `compiler/graph/build/dag/dag_graph.h/cc` | FromGEGraph 返回 graphStatus（错误处理增强） |
| `compiler/graph/build/dag/dag_node.h/cc` | 新增 topo_id 字段、GetTopoId/SetTopoId |
| `compiler/graph/build/dag/dag_log.h/cc` | 新增 MINIDAG_LOG_INFO/WARN 等日志宏 |

---

## B. 环境变量说明

| 环境变量 | 类型 | 默认值 | 说明 |
|---------|------|--------|------|
| `MINIDAG_STREAM_LIMIT` | int | 无上限（-1） | 物理流上限，如 8 表示 8 个物理流 |
| `MINIDAG_MERGE_STRATEGY` | int | 3（Strategy3） | 流合并策略：3=Strategy3, 4=Strategy4 |

---

## C. 配置项说明

| 配置项 | 配置路径 | 默认值 | 说明 |
|--------|---------|--------|------|
| `ge.autoMultistreamParallelMode` | GE context | 未设置 | 开关控制："dag_multi_stream" 时启用 |

---