# MiniDAG Stream Allocation 设计文档

## 1. 目的

为 GE（Graph Engine）编译 pipeline 提供一套独立的、轻量级的 DAG 流分配（Stream Allocation）机制，通过图论中的最小路径覆盖算法，自动将计算节点划分到最少数量的逻辑流中，并在物理流数量受限时通过流合并策略进行收敛，以实现多流并行执行加速。

## 2. 范围

| 维度 | 说明 |
|------|------|
| 纳入范围 | DAG 数据结构定义、图转换适配、最小路径覆盖算法、流合并策略、Custom Pass 注册与入口 |
| 不纳入范围 | 原有 GE 流分配逻辑不变，MiniDAG 仅在用户显式配置后作为替代方案生效；不涉及算子级代码生成或调度器实现 |

## 3. 软件概述

### 3.1 项目背景

GE 编译 pipeline 中有一个关键阶段——AssignLogicStream，负责将计算图节点分配到不同 stream 以实现并行执行。原有的流分配策略在复杂图场景下存在流数量过多或负载不均的问题。MiniDAG 模块通过构建一个轻量级内部 DAG 表示，运用图论算法进行最优路径覆盖计算，并结合流合并策略，在满足物理流上限约束的同时最大化并行度。

### 3.2 项目介绍

MiniDAG 是 GE 编译框架中的一个 Custom Pass 模块，位于 `compiler/graph/build/dag/` 和 `compiler/graph/build/stream/` 目录下。它作为 `AssignLogicStream` 阶段之后的替代流分配方案，通过 `ge.autoMultistreamParallelMode` 配置项进行激活。

### 3.3 命名空间

所有 MiniDAG 核心数据结构与算法定义在 `minidag` 命名空间下，GE 集成层定义在 `ge` 命名空间下。

## 4. 设计约束

| 约束项 | 说明 |
|--------|------|
| 语言/标准 | C++17，与 GE 项目保持一致 |
| 内存约束 | DAG 内部节点和边使用 `shared_ptr`/`weak_ptr` 管理，避免循环引用导致内存泄漏 |
| 线程安全 | 单线程执行（在 GE 编译 pipeline 中顺序运行），不保证多线程安全 |
| 节点规模 | Hopcroft-Karp 算法支持最大节点数 `kMaxNode = 1,000,000` |
| 物理流上限 | 默认上限 8 条物理流，用户可通过配置项调整 |
| 无外部依赖 | 仅依赖 GE 框架内部头文件和标准库 |

## 5. 依赖关系

```
MiniDAGStreamPass
├── DAGAdapter (GE Graph <-> DAGGraph 转换)
│   ├── DAGGraph
│   ├── DAGNode
│   └── DAGEdge
├── DagStreamAllocator::ByPathCover
│   ├── HopcroftKarp (最小路径覆盖)
│   └── StreamMerger (流合并)
│       └── StreamMergeSolver (求解器)
└── Custom Pass 注册框架 (register_custom_pass.h)
```

- **上游依赖**：`AssignLogicStream` 阶段完成后的 GE 计算图
- **下游依赖**：无（将 stream ID 写回 GE 节点后，由后续 pass 继续处理）
- **框架依赖**：`ge::StreamPassContext`、`ge::ConstGraphPtr`、`ge::Register` 机制

## 6. 整体架构

### 6.1 模块分层

```
+-------------------------------------------------------------+
|                    GE Compilation Pipeline                    |
|  ... -> AssignLogicStream -> MiniDAGStreamPass -> ...        |
+-------------------------------------------------------------+
|                     Pass Entry Layer                          |
|  RunMiniDAGStreamPass()                                       |
|  - 解析 ge.autoMultistreamParallelMode 配置                    |
|  - 获取 base_stream_id                                        |
|  - 调用 DAGAdapter / DagStreamAllocator                       |
+-------------------------------------------------------------+
|                    Adapter Layer                              |
|  DAGAdapter::FromGEGraph()       GE Graph -> DAGGraph         |
|  DAGAdapter::RefreshStreamIds()  DAGGraph -> GE Graph         |
+-------------------------------------------------------------+
|                   Core Algorithm Layer                        |
|  DagStreamAllocator::ByPathCover()                            |
|  ├── HopcroftKarp::MinStreamCover()   最小路径覆盖             |
|  └── StreamMerger::Merge()           流合并                    |
+-------------------------------------------------------------+
|                  Data Structure Layer                         |
|  DAGGraph ──> DAGNode ──> DAGEdge ──> NodeCost                |
+-------------------------------------------------------------+
```

### 6.2 执行流程

```
GE Graph ──┐
           │
           ▼
  +-------------------+
  |  DAGAdapter       |  步骤1: GE Graph -> DAGGraph 转换
  |  FromGEGraph()    |  - 复制所有节点，分配 topo_id
  +-------------------+  - 复制数据边和控制边
           │
           ▼
  +-------------------+
  | DagStreamAllocator|  步骤2: 执行 ByPathCover 算法
  | ::ByPathCover()   |  - HopcroftKarp 最小路径覆盖
  +-------------------+  - StreamMerger 流合并
           │
           ▼
  +-------------------+
  |  DAGAdapter       |  步骤3: DAGGraph -> GE Graph 写回
  |  RefreshStreamIds |  - 按节点名匹配，调用 context.SetStreamId()
  +-------------------+
           │
           ▼
  GE Graph (with stream IDs assigned)
```

## 7. 功能需求

### 7.1 功能列表

| 编号 | 功能 | 描述 |
|------|------|------|
| F-01 | GE-DAG 转换 | 将 GE 计算图转换为轻量级 MiniDAG 内部表示，包括节点、数据边、控制边 |
| F-02 | 拓扑编号分配 | 为每个 DAG 节点分配唯一的拓扑序号（topo_id），按节点插入顺序从 0 递增 |
| F-03 | 最小路径覆盖 | 基于 Hopcroft-Karp 最大流算法，计算覆盖 DAG 所需的最少路径数量 |
| F-04 | 流合并（LoadBalance） | 在物理流数量受限时，通过负载均衡策略将多条逻辑流合并到少量物理流 |
| F-05 | 流合并（MainStream） | 在物理流数量受限时，优先将负载集中到指定的主流 |
| F-06 | 流 ID 写回 | 将分配好的流 ID 写回 GE 节点，通过 `context.SetStreamId()` 持久化 |
| F-07 | 条件激活 | 仅在 `ge.autoMultistreamParallelMode` 配置匹配时执行，否则跳过 |

### 7.2 激活条件

Pass 的注册层（`register_custom_pass.cpp`）在运行时检查配置项：

| `ge.autoMultistreamParallelMode` 值 | 行为 |
|--------------------------------------|------|
| `LoadBalance:N` | 激活，使用 LoadBalance 合并策略，物理流上限为 N |
| `MainStream:N` | 激活，使用 MainStream 合并策略，物理流上限为 N |
| 其他值或未设置 | Pass 跳过，走原有流分配逻辑 |

## 8. 接口设计

### 8.1 核心数据结构

#### 8.1.1 graphStatus 枚举

```cpp
enum class graphStatus {
  SUCCESS = 0,
  FAILED = 1,
  INVALID_NODE = 2,
  INVALID_EDGE = 3,
  DUPLICATE_NODE = 4,
  NODE_NOT_FOUND = 5
};
```

#### 8.1.2 NodeCost 结构体

```cpp
struct NodeCost {
  size_t compute_cycles = 0;    // 计算周期数
  size_t memory_usage = 0;       // 内存用量
  size_t bandwidth_usage = 0;    // 带宽用量
  float execution_time = 0.0f;   // 执行时间
  size_t cube_block_num = 0;     // Cube Block 数量
  size_t vec_block_num = 0;      // Vec Block 数量
};
```

#### 8.1.3 StreamAllocConfig 结构体

```cpp
struct StreamAllocConfig {
  int64_t max_stream_id = -1;                    // 入参：stream ID 上限，-1 表示无上限
  int64_t required_streams = 0;                  // 出参：策略实际使用的 stream 数量
  int64_t base_stream_id = 0;                    // 入参：基准流 ID
  StreamMergeStrategy merge_strategy = kLoadBalance;  // 合并策略
};
```

#### 8.1.4 StreamMergeOptions 结构体

```cpp
struct StreamMergeOptions {
  StreamMergeStrategy strategy = kMainStream;  // 合并策略
  int32_t physical_stream_limit = 8;            // 物理流上限
  int32_t window_width = 6;                     // 滑动窗口宽度
  int32_t candidate_limit = 6;                  // 候选集上限
  int32_t low_conflict_limit = 3;               // 低冲突上限
  int32_t light_stream_limit = 3;               // 轻量流上限
  int32_t repair_moves = 0;                     // 修复移动次数
  double event_local_weight = 3.0;              // 事件局部性权重
  double window_balance_weight = 4.0;           // 窗口负载均衡权重
  double total_load_weight = 1.0;               // 总负载权重
  double parallel_conflict_weight = 4.0;        // 并行冲突权重
  double new_flow_penalty_weight = 2.0;         // 新流惩罚权重
  double main_stream_bonus_weight = 4.0;        // 主流奖励权重
  int32_t main_stream = 0;                      // 主流 ID
};
```

### 8.2 核心类接口

#### 8.2.1 DAGGraph

| 方法 | 签名 | 说明 |
|------|------|------|
| AddNode | `shared_ptr<DAGNode> AddNode(name, type)` | 添加节点，重名返回 nullptr |
| FindNode | `shared_ptr<DAGNode> FindNode(name)` | 按名称查找节点 |
| GetAllNodes | `vector<shared_ptr<DAGNode>> GetAllNodes()` | 获取所有节点（按插入顺序） |
| AddEdge | `graphStatus AddEdge(src, src_port, dst, dst_port)` | 添加边 |
| GetAllEdges | `vector<shared_ptr<DAGEdge>> GetAllEdges()` | 获取所有边 |
| GetName | `string GetName()` | 获取图名称 |
| GetNodeCount | `size_t GetNodeCount()` | 获取节点数量 |
| GetEdgeCount | `size_t GetEdgeCount()` | 获取边数量 |

#### 8.2.2 DAGNode

| 方法 | 签名 | 说明 |
|------|------|------|
| GetName | `string GetName()` | 获取节点名称 |
| GetType | `string GetType()` | 获取节点类型 |
| Get/SetStreamId | `int64_t GetStreamId()` / `void SetStreamId(int64_t)` | 获取/设置流 ID |
| Get/SetTopoId | `int64_t GetTopoId()` / `void SetTopoId(int64_t)` | 获取/设置拓扑序号 |
| Get/SetCost | `const NodeCost& GetCost()` / `void SetCost(const NodeCost&)` | 获取/设置节点代价 |
| GetInputCount | `size_t GetInputCount()` | 获取输入边数量 |
| GetOutputCount | `size_t GetOutputCount()` | 获取输出边数量 |
| GetInputEdges | `vector<shared_ptr<DAGEdge>> GetInputEdges()` | 获取所有输入边 |
| GetOutputEdges | `vector<shared_ptr<DAGEdge>> GetOutputEdges()` | 获取所有输出边 |
| GetInputNodes | `vector<shared_ptr<DAGNode>> GetInputNodes()` | 获取所有上游节点 |
| GetOutputNodes | `vector<shared_ptr<DAGNode>> GetOutputNodes()` | 获取所有下游节点 |

#### 8.2.3 DAGEdge

| 方法 | 签名 | 说明 |
|------|------|------|
| GetSrcNode | `shared_ptr<DAGNode> GetSrcNode()` | 获取源节点 |
| GetSrcPort | `int32_t GetSrcPort()` | 获取源端口 |
| GetDstNode | `shared_ptr<DAGNode> GetDstNode()` | 获取目标节点 |
| GetDstPort | `int32_t GetDstPort()` | 获取目标端口 |

**控制边约定**：控制边的 src_port 和 dst_port 均为 `-1`，用于区分数据边。

#### 8.2.4 DagStreamAllocator

| 方法 | 签名 | 说明 |
|------|------|------|
| ByPathCover | `static void ByPathCover(DAGGraph& graph, StreamAllocConfig& config)` | 执行路径覆盖 + 流合并 |

#### 8.2.5 StreamMerger

| 方法 | 签名 | 说明 |
|------|------|------|
| Merge | `graphStatus Merge(const DAGGraph& dag, const vector<vector<int32_t>>& logical_stream_routes, vector<int32_t>& logical_to_physical_stream)` | 将逻辑流合并为物理流 |

#### 8.2.6 DAGAdapter

| 方法 | 签名 | 说明 |
|------|------|------|
| FromGEGraph | `static ge::graphStatus FromGEGraph(const ge::ConstGraphPtr& ge_graph, shared_ptr<DAGGraph>& dag)` | GE Graph -> DAGGraph |
| RefreshStreamIdsToGE | `static ge::graphStatus RefreshStreamIdsToGE(const DAGGraph& dag, const ge::ConstGraphPtr& ge_graph, ge::StreamPassContext& context)` | DAGGraph stream ID -> GE Graph |
| ToGEStatus | `static ge::graphStatus ToGEStatus(graphStatus status)` | MiniDAG status -> GE status |

#### 8.2.7 Pass 入口

```cpp
Status RunMiniDAGStreamPass(const ConstGraphPtr &graph, StreamPassContext &context);
```

### 8.3 Pass 注册

```cpp
REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr &graph,
                                    ge::StreamPassContext &context) -> ge::Status {
        return ge::RunMiniDAGStreamPass(graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

## 9. 实现设计

### 9.1 DAG 数据结构设计

#### 9.1.1 为什么需要独立的 DAG 表示

GE 内部的 `Graph`/`Node` 结构承载了大量编译期元数据，直接在其上进行图论算法操作成本高且容易引入副作用。MiniDAG 采用精简的三件套（DAGGraph / DAGNode / DAGEdge）作为算法层的专用数据结构：

- 节点仅保留 name、type、stream_id、topo_id、cost 等核心字段
- 边仅保留 src_node、dst_node、src_port、dst_port
- 使用 `shared_ptr` 管理节点生命周期，`weak_ptr` 存储边引用，避免循环引用

#### 9.1.2 节点关系

```
DAGGraph
├── nodes_: unordered_map<string, shared_ptr<DAGNode>>   // 名称 -> 节点映射
├── edges_: vector<shared_ptr<DAGEdge>>                    // 所有边
└── node_order_: vector<string>                            // 插入顺序（用于有序遍历）

DAGNode
├── in_edges_:  vector<weak_ptr<DAGEdge>>  // 输入边
└── out_edges_: vector<weak_ptr<DAGEdge>>  // 输出边

DAGEdge
├── src_node_: weak_ptr<DAGNode>   // 源节点（弱引用，不构成所有权环）
├── dst_node_: weak_ptr<DAGNode>   // 目标节点
├── src_port_: int32_t
└── dst_port_: int32_t
```

### 9.2 GE-DAG 转换设计

#### 9.2.1 节点转换（ConvertNodes）

1. 遍历 `ge_graph->GetDirectNode()` 获取所有直接节点
2. 对每个 GNode 提取 name 和 type
3. 调用 `dag.AddNode(name, type)` 创建 DAGNode
4. 按遍历顺序分配递增的 topo_id（从 0 开始）
5. 若遇到重名节点，返回 `DUPLICATE_NODE` 错误

#### 9.2.2 数据边转换（ConvertDataEdges）

1. 对每个 GNode，遍历其所有输出端口（`GetOutputsSize()`）
2. 对每个输出端口，调用 `GetOutDataNodesAndPortIndexs(port)` 获取目标节点和目标端口
3. 调用 `dag.AddEdge(src_node, port_index, dst_node, dst_port)` 添加数据边
4. 跳过 `dst_gnode == nullptr` 的边

#### 9.2.3 控制边转换（ConvertControlEdges）

1. 对每个 GNode，调用 `GetOutControlNodes()` 获取所有控制依赖目标
2. 调用 `dag.AddEdge(src_node, -1, dst_node, -1)` 添加控制边
3. 端口值使用 `-1` 标记控制边

#### 9.2.4 流 ID 写回（RefreshStreamIdsToGE）

1. 遍历 DAGGraph 中所有节点
2. 通过节点名称在原始 GE Graph 中查找对应 GNode
3. 若 DAG 节点的 stream_id 为 `INVALID_STREAM_ID`（-1），跳过
4. 调用 `context.SetStreamId(gnode, stream_id)` 写回

### 9.3 最小路径覆盖算法设计

#### 9.3.1 算法原理

最小路径覆盖问题是：在有向无环图（DAG）中，用最少的路径覆盖所有节点，使得每个节点恰好属于一条路径。

**关键定理**：DAG 的最小路径覆盖数 = 节点数 - 拆点二分图的最大匹配数

#### 9.3.2 拆点建图

HopcroftKarp 类将每个 DAG 节点拆分为两个点（入点和出点），构造一个流网络：

```
原始 DAG 节点 i → 拆分为：入点 i 和 出点 (i + node_num)

源点 S ──(容量1)──> 所有入点 i
所有出点 (i + node_num) ──(容量1)──> 汇点 T
若 DAG 中存在边 i→j，则建边：入点 i ──(容量1)──> 出点 (j + node_num)
```

#### 9.3.3 Dinic 最大流算法

1. **BFS 构建层次图**：从源点出发，按层遍历可达节点，记录每个节点的距离
2. **DFS 寻找增广路**：在层次图上从源点到汇点寻找增广路径，更新流量
3. 重复 BFS + DFS 直到无法增广

#### 9.3.4 路径提取

最大流完成后，遍历所有入点 i 的出边，若流量为 1 则表示匹配了节点 `to[i] = e.to_ - node_num_`。然后：

1. 找出所有入度为 0 的节点（`from[i] == 0`）作为路径起点
2. 沿匹配关系 `to[i]` 向后追踪，形成完整路径
3. 剩余未被访问的节点各自形成单节点路径

最终路径数量 = `node_num - max_flow`

### 9.4 流合并策略设计

#### 9.4.1 为什么需要流合并

最小路径覆盖算法计算出的路径数是最优的理论下界，但实际硬件可能只有有限数量的物理 stream（如 8 个）。流合并策略将多条逻辑流合并到少量物理流中。

#### 9.4.2 两种合并策略

| 策略 | 枚举值 | 适用场景 |
|------|--------|----------|
| LoadBalance | `kLoadBalance = 0` | 负载均衡，将单元均匀分配到多个物理流 |
| MainStream | `kMainStream = 1` | 主流优先，尽量将负载集中到主流，其他流仅处理必需单元 |

#### 9.4.3 StreamMergeSolver 求解流程

两种策略共享同一求解框架，差异仅在评分函数：

```
BuildNodeOrder()          // 拓扑排序确定节点处理顺序
    ↓
BuildEdges()              // 构建单元间的依赖边
    ↓
BuildLevels()             // Kahn 算法 + 层级分配
    ↓
BuildUnits()              // 将节点分组为执行单元
    ↓
BuildUnitDependencyGraph() // 构建单元依赖图
    ↓
BuildUnitsByEarliestLevel() // 按最早可执行层级重新分组
    ↓
Solve()                   // 执行具体策略（LoadBalance 或 MainStream）
```

#### 9.4.4 LoadBalance 策略评分

使用 `LiteScore` 评分函数，综合考虑以下因素：

| 因素 | 权重 | 说明 |
|------|------|------|
| 事件局部性 | 3.0 | 优先将相邻单元分配到同一流，减少 stream 间同步 |
| 窗口负载均衡 | 4.0 | 在滑动窗口内保持各流负载均衡 |
| 总负载均衡 | 1.0 | 整体流之间的负载均衡 |
| 新流惩罚 | 2.0 | 避免创建新的流，倾向复用已有流 |

候选选择策略：
1. 从相邻流中选择候选
2. 从轻量流（当前负载较小的流）中选择候选
3. 选取评分最高的候选分配

#### 9.4.5 MainStream 策略评分

使用 `ConcurrentScore` 评分函数，在 LoadBalance 基础上增加：

| 因素 | 权重 | 说明 |
|------|------|------|
| 并行冲突 | 4.0 | 避免将存在并行冲突的单元分配到同一流 |
| 主流奖励 | 4.0 | 优先将单元分配到主流（main_stream） |

### 9.5 ByPathCover 完整流程

```
DagStreamAllocator::ByPathCover(DAGGraph &graph, StreamAllocConfig &config)
│
├─ 1. 构建节点 <-> 整数 ID 的双向映射
│     └─ node_to_id_: string -> int32_t
│     └─ id_to_node_: int32_t -> string
│
├─ 2. 构建 HopcroftKarp 流网络
│     └─ 为每个 DAG 节点创建拆点
│     └─ 为每条 DAG 边创建网络边
│
├─ 3. 执行 MinStreamCover()
│     └─ 返回最少路径数 num_streams
│     └─ 获取 logical_stream_routes: vector<vector<int32_t>>
│
├─ 4. 路径 ID 转换为 0-based 索引
│
├─ 5. 执行 StreamMerger::Merge()
│     └─ 输入: logical_stream_routes
│     └─ 输出: logical_to_physical_stream 映射
│
├─ 6. 将物理流 ID 写回 DAGNode
│     └─ 遍历每个节点，根据配置中的 base_stream_id 计算最终流 ID
│     └─ node.stream_id = base_stream_id + physical_stream_index
│
└─ 7. 更新 config.required_streams 为实际使用的流数量
```

### 9.6 日志系统

MiniDAG 使用独立的日志宏，通过 `dlog_pub.h` 输出：

| 宏 | 级别 | 用途 |
|----|------|------|
| `MINIDAG_LOG_DEBUG` | DEBUG | 算法内部状态调试信息 |
| `MINIDAG_LOG_INFO` | INFO | 关键步骤完成情况 |
| `MINIDAG_LOG_WARN` | WARN | 非致命异常 |
| `MINIDAG_LOG_ERROR` | ERROR | 致命错误 |

## 10. 文件清单

| 文件路径 | 类型 | 说明 |
|---------|------|------|
| `compiler/graph/build/dag/dag_types.h` | 头文件 | 基础类型定义（graphStatus 枚举、常量） |
| `compiler/graph/build/dag/dag_node.h` | 头文件 | DAGNode 类、NodeCost 结构体 |
| `compiler/graph/build/dag/dag_node.cc` | 源文件 | DAGNode 实现 |
| `compiler/graph/build/dag/dag_edge.h` | 头文件 | DAGEdge 类 |
| `compiler/graph/build/dag/dag_edge.cc` | 源文件 | DAGEdge 实现 |
| `compiler/graph/build/dag/dag_graph.h` | 头文件 | DAGGraph 类 |
| `compiler/graph/build/dag/dag_graph.cc` | 源文件 | DAGGraph 实现 |
| `compiler/graph/build/dag/dag_log.h` | 头文件 | 日志宏定义 |
| `compiler/graph/build/dag/dag_stream_divide.h` | 头文件 | HopcroftKarp 最大流算法（纯模板头文件） |
| `compiler/graph/build/dag/dag_stream_allocator.h` | 头文件 | DagStreamAllocator 类、StreamAllocConfig |
| `compiler/graph/build/dag/dag_stream_allocator.cc` | 源文件 | ByPathCover 流程实现 |
| `compiler/graph/build/dag/dag_stream_merger.h` | 头文件 | StreamMerger 类、StreamMergeOptions |
| `compiler/graph/build/dag/dag_stream_merger.cc` | 源文件 | StreamMergeSolver 求解器（约 1020 行） |
| `compiler/graph/build/stream/dag_adapter.h` | 头文件 | DAGAdapter 适配器类 |
| `compiler/graph/build/stream/dag_adapter.cc` | 源文件 | GE-DAG 双向转换实现 |
| `compiler/graph/build/stream/dag_stream_allocator_pass.h` | 头文件 | Pass 入口函数声明 |
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | 源文件 | Pass 实现与注册 |
| `graph_metadef/register/register_custom_pass.cpp` | 源文件 | Custom Pass 框架与激活条件检查 |

## 11. 测试覆盖

### 11.1 单元测试

| 测试文件 | 覆盖范围 |
|---------|---------|
| `tests/ge/ut/ge/graph/build/dag/dag_test.cc` | DAGNode、DAGEdge、DAGGraph 基础操作 |
| `tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc` | DAGAdapter GE-DAG 转换 |
| `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_test.cc` | ByPathCover 算法正确性 |
| `tests/ge/ut/ge/graph/build/dag/dag_stream_divide_test.cc` | HopcroftKarp 最大流算法 |
| `tests/ge/ut/ge/graph/build/dag/dag_stream_merger_test.cc` | StreamMerger 合并策略 |
| `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_ut_test.cc` | Pass 入口函数 |
| `tests/ge/ut/ge/graph/build/dag/dag_log_test.cc` | 日志宏 |

### 11.2 系统测试

| 测试文件 | 覆盖范围 |
|---------|---------|
| `tests/ge/st/testcase/graph/build/dag/dag_stream_allocator_pass_test.cc` | Pass 端到端集成测试 |
| `tests/ge/st/testcase/graph/build/dag/dag_adapter_integration_test.cc` | Adapter 集成测试 |

## 12. 配置说明

### 12.1 激活方式

通过环境变量或配置 API 设置 `ge.autoMultistreamParallelMode`：

| 配置值 | 含义 |
|--------|------|
| `LoadBalance:8` | 使用负载均衡策略，最多 8 条物理流 |
| `MainStream:4` | 使用主流优先策略，最多 4 条物理流 |
| 未设置或其他值 | 不激活 MiniDAG Pass，使用原有流分配逻辑 |

### 12.2 配置解析规则

```
配置值格式: "Strategy:N"
          ↑        ↑
          |        └─ 物理流数量上限 N（正整数）
          └─ LoadBalance 或 MainStream

解析结果:
  max_stream_id = N - 1    （转换为 0-based）
  merge_strategy = 对应枚举值
```

## 13. 错误处理

| 错误场景 | 处理方式 |
|---------|---------|
| 输入 graph 为空 | 返回 FAILED，记录错误日志 |
| DAGAdapter 转换失败 | 返回 FAILED，传递底层错误码 |
| 节点重名 | 返回 DUPLICATE_NODE 状态 |
| 边指向不存在的节点 | 返回 NODE_NOT_FOUND 状态 |
| DAG 节点无有效 stream_id | 跳过该节点，不计入失败 |
| 写回 GE Graph 失败 | 返回 FAILED，终止 Pass |

## 14. 性能特征

| 指标 | 说明 |
|------|------|
| 最小路径覆盖时间复杂度 | O(E * sqrt(V))，其中 E 为边数，V 为节点数（Hopcroft-Karp 算法） |
| 流合并时间复杂度 | 取决于图规模和配置的窗口宽度，最坏情况 O(V^2) |
| 空间复杂度 | O(V + E)，用于存储 DAG 和流网络 |
| 最大支持节点数 | 1,000,000（由 `kMaxNode` 常量限制） |
