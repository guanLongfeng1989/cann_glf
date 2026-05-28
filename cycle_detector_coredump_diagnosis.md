# Pattern Fusion 中 CycleDetector 的 coredump 诊断与最小修复

## 现象

- `dc8bd4ea comment cycly detector`：临时把 `compiler/graph/fusion/pass/pattern_fusion_run.cc` 中的
  `FusionUtils::WillCauseCycleIfFuse` 与 `FusionUtils::UpdateToCycleDetector` 两个调用注释掉，避开 coredump。
- 注释只是把症状掩掉，根因都在 cycle detector 与 fusion 调用链的耦合上，且会引入正确性退化（应被拦截的成环融合不会被拦截）。

## 调用链

`compiler/graph/fusion/pass/pattern_fusion_run.cc:40-67`（注释前版本）：

```cpp
while ((match_result = matcher.MatchNext()) != nullptr) {
  if (FusionUtils::WillCauseCycleIfFuse(match_result)) { continue; }
  ...
  SubgraphRewriter::Replace(*boundary, *replacement_graph);
  FusionUtils::UpdateToCycleDetector(GraphUtilsEx::GetComputeGraph(*graph), match_result, replacement_graph);
}
```

- `FusionUtils::graph_2_cycle_detectors_`：`ComputeGraphPtr -> CycleDetectorSharedPtr` 的**静态** map（`fusion_utils.cc:100`）。
- 仅在 `FusionPassExecutor::RunPasses` 入口与 guard 退出时 `ResetCycleDetectors`（`fusion_pass_executor.cc:55-56`），单次 RunPasses 内**跨多个 pass、跨多次 Replace 持续复用**同一份 detector。

## 5 个真实可触发的崩溃 / 数据错位链路

### 1. `WillCauseCycleIfFuse` 在 owner_graph 为 null 时崩溃

`fusion_utils.cc:180-194`：

```cpp
const auto owner_graph = (*matched_nodes.begin())->GetOwnerComputeGraph();
GE_ASSERT_NOTNULL(owner_graph);
auto detector = GetOrCreateCycleDetector(owner_graph);
```

触发：上一次 `SubgraphRewriter::Replace` 走 `PruneUnusedNodes` 调用 `node->ClearOwnerGraph(nullptr)`
（`graph_rewriter.cc:184`）。若当次 matched_nodes 的首元素是上一轮被孤立但 shared_ptr 仍存活的旧节点，
`GetOwnerComputeGraph()` 返回 null，`GetOrCreateCycleDetector(null)` 内 `curr_graph->TopologicalSorting()` 解空指针。

### 2. `ConnectionMatrixImpl::Update` 不向 `name_to_index_` 注册新节点（最关键）

`connection_matrix.cc:129-156`：`Update` 只对**已在矩阵中**的节点位图做 OR，从未调用 `AddNode`。
而 `UpdateToCycleDetector` 传入的 `replacement_nodes` 全部是融合后**新生成**的节点：

- `GetBitMap(fusion_nodes[i])` → `GetIndex(name)` 命中不到 → 返回 0（仅 WARN）。
- 永远操作 `bit_maps_[0]`（第一个原始节点的位图），多次融合后 `bit_maps_[0]` 被无关连通信息 OR 污染。

后果：下次 `WillCauseCycleIfFuse` 的判环结果不可信 —— **漏掉真环**或误报无环。漏报的环在 Replace 后真的拼成环时，
后续 pass 假设 DAG 做拓扑排序 / DFS，触发远端 coredump。这是注释 detector 后 dt 能跑过的最直接原因。

### 3. `HasDetectedCycle` 内对 peer_out 不做 null 检查

`cycle_detector.cc:27-49`：

```cpp
for (const auto &peer_out : node->GetOutAllNodes()) {
  if (scope_nodes_set.count(peer_out) > 0) continue;
  for (const auto &node_temp : scope_nodes) {
    ...
    GELOGD("Check %s and %s.", peer_out->GetName().c_str(), ...);
    if (connectivity->IsConnected(peer_out, node_temp)) { ... }
```

当 detector 持有的是旧拓扑、当前图已融合改写：`node->GetOutAllNodes()` 可能返回已被
`IsolateNode` + `ClearOwnerGraph(nullptr)` 但 shared_ptr 仍存活的"半死"节点；
对其 `GetName()` / anchor 的访问是 UAF 类风险，ASan 下必报。

### 4. `WillCauseCycleIfFuse` 与 `UpdateToCycleDetector` 用的不是同一张图

- `pattern_fusion_run.cc:67` 更新用：`GraphUtilsEx::GetComputeGraph(*graph)`（`RunPatternFusion` 当前层图）。
- `fusion_utils.cc:186` 判环用：`(*matched_nodes.begin())->GetOwnerComputeGraph()`（节点实际所属图）。

当匹配节点位于嵌套子图（PartitionedCall 内含等场景），两侧 key 不同 → 缓存里同时存在两份 detector，
**判环用一份，更新用另一份**，两份都越来越脏。是 #2 的放大器。

### 5. `GetOrCreateCycleDetector` 在脏图上 `TopologicalSorting` 失败

`fusion_utils.cc:169-178`：

```cpp
GE_ASSERT_SUCCESS(curr_graph->TopologicalSorting());
auto detector = GraphUtils::CreateSharedCycleDetector(curr_graph);
```

若前序 pass 经由 #2 漏报放过了一次环融合，本次首次为该图建 detector 时 `TopologicalSorting` 失败，
最坏路径 abort，最好路径 detector 半初始化后被缓存继续用。

## 最小修复方案（方案 1 + 4）

修复目标：**保住判环语义、消除已知崩溃路径**。`ConnectionMatrixImpl::Update` 的语义性 bug（#2）属于
graph_metadef 改造，留到后续单独修复。

### 方案 1：detector 作用域缩到单次匹配-融合循环

- `pattern_fusion_run.cc` 取消 `WillCauseCycleIfFuse` 调用的注释，把判环启回去。
- `UpdateToCycleDetector` 保持注释（因为 #2 未修，更新是脏的，反而比不更新更糟）。
- 在 `RunPatternFusion` 进入与 `Replace` 成功之后调用 `FusionUtils::ResetCycleDetectors()`：
  让下一次 `WillCauseCycleIfFuse` 重建 detector，避免脏缓存被复用。
- 代价：单 pass 内 N 次成功融合 → N+1 次重建 detector，时间复杂度 `O(N · M²)`（M 为图节点数）；
  pattern fusion 单 pass 命中次数通常远小于图规模，可接受。

### 方案 4：null 防御加固

- `cycle_detector.cc::CheckEachPeerOut`：跳过 `peer_out == nullptr`。
- `cycle_detector.cc::DetectOneScope`：保持现有 `node == nullptr` 跳过逻辑。
- `cycle_detector.cc::Update` 已有 `connectivity_ == nullptr` 检查。
- `fusion_utils.cc::WillCauseCycleIfFuse`：
  - matched_nodes 首元素若 null → 直接返回 false（保守：让上层正常走 Replace）。
  - owner_graph 若 null → 直接返回 false。
- `fusion_utils.cc::GetOrCreateCycleDetector`：curr_graph 若 null → 返回 nullptr；
  调用方已有 `GE_ASSERT_NOTNULL(detector)` 兜底。

## 后续待办（不在本次最小修复内）

1. **修 `ConnectionMatrixImpl::Update`**：对 fusion_nodes 中新增的节点先 `AddNode` 再 OR；
   对 `bit_maps_` / `name_to_index_` 中已被移除的旧节点做清理。
2. **统一 detector 的 graph key**：让 `UpdateToCycleDetector` 也走
   `(*matched_nodes.begin())->GetOwnerComputeGraph()`，避免 #4 缓存分裂。
3. 完成 1 + 2 后再恢复 `UpdateToCycleDetector` 调用，detector 才有跨匹配复用的资格。

---

# 二次问题：PatternMatcherImpl::Initialize 在 `GetDirectNodePtr` 处崩溃

## 现象

接上一轮（detector 注释 + per-iteration reset 之后），coredump 移位到
`compiler/graph/fusion/pattern_matcher.cc` 内 `PatternMatcherImpl::Initialize()`
调用链上：

```
Initialize()
  → UpdateAllMatchCoordinates(target_graph_, ...)            [pattern_matcher.cc:271]
  → GetMatchCoordinatesByIdx(t_graph, p_out_node, ...)       [pattern_matcher.cc:386/389]
  → CollectDirectOpTypeToNodes(t_graph, ...)                 [pattern_matcher.cc:399]
  → compute_graph->GetDirectNodePtr()                        [pattern_matcher.cc:171]
  → GetOpType(node->shared_from_this())                      [pattern_matcher.cc:172]
  → ConstantUtils::IsConstant(node->GetOpDesc())             [constant_utils.cc:24/28]
  → op_desc->GetType()    // op_desc 为 nullptr
  → SEGV
```

## 为什么是现在才暴露

`a3684071` + `dc8bd4ea` 把 detector 路径剪掉后：
1. `WillCauseCycleIfFuse` 不再先于 matcher abort，循环跑得更深。
2. `FusionUtils::ResetCycleDetectors()` 让 detector 不再脏，但 matcher 内部
   `idx_2_coordinate_seqs_` **没有同步 reset**——状态错位换了一个壳子继续累积。
3. 累积到首个 op_desc=null 的"半死节点"被 `Initialize()` 重新扫到，崩在
   `GetDirectNodePtr` 返回的指针上。

## 3 层崩溃面（按可能性递减）

### 层 1：空 OpDesc 节点解引用（直接 SEGV）

`pattern_matcher.cc:170-173`：

```cpp
void CollectDirectOpTypeToNodes(const ge::ComputeGraphPtr &compute_graph, OpType2Nodes &optype_2_nodes) {
  for (const auto node : compute_graph->GetDirectNodePtr()) {
    optype_2_nodes[GetOpType(node->shared_from_this())].emplace_back(node);
  }
}
```

- `GetDirectNodePtr()`（`compute_graph.cc:588-595`）对 `nodes_` 内的 `NodePtr.get()`
  **不做 null 过滤**，仍能塞进结果 vector。
- `GetOpType` → `ConstantUtils::IsConstant(node)` →
  `IsConstant(node->GetOpDesc())` → `op_desc->GetType()`，整条链**没有任何 null 检查**
  （`constant_utils.cc:23-42`）。
- `Node::GetTypePtr()` 内部 `op_==nullptr` 会返回 nullptr，但 caller `GetOpType` 把
  这个 nullptr 直接构造 `std::string`，仍 UB。

### 层 2：`idx_2_coordinate_seqs_` 跨匹配累积"僵尸坐标"

`pattern_matcher.cc:256-275`：`Initialize()` 在每次 `MatchNext()` 都重跑
`UpdateAllMatchCoordinates`，但传入的是**类成员** `idx_2_coordinate_seqs_`。

`UpdateAllMatchCoordinates`（`pattern_matcher.cc:380-393`）在
`matched_cor_seq.size() > i` 时**复用**旧 `cor_seq`；
`GetMatchCoordinatesByIdx`（`pattern_matcher.cc:408-414`）只 append、不 clear；
`MatchCoordinateSeq::AppendCoordinate`（`pattern_matcher.cc:132-136`）按 `NodePtr` 去重。

后果：
- 上一轮被 `PruneUnusedNodes` / `ClearOwnerGraph(nullptr)` 剪掉的旧节点的
  `NodePtr` 永远卡在 `coordinates_sets_` 和 `coordinates_` 里（shared_ptr 续命）。
- `sliding_cursor_` 不回退，要先翻完一堆僵尸坐标才到新坐标。
- `MatchCoordinate::IsValid()` 看 owner_graph，能拦掉一部分；但只要僵尸节点是
  Replace 时被复用并刷了状态的，IsValid 不一定假——直接喂回层 1。

### 层 3：matcher 的 target_graph_ 与 Replace 输出图 key 不一致

`PatternMatcher` 构造时拿的是 `GraphUtilsEx::GetComputeGraph(*target_graph)`
（顶层图）。嵌套子图命中时，Replace 落到节点实际所属的子图，而 matcher 仍在
顶层图扫——本身不直接 segfault，但把"该死的节点没死掉"留进 matcher 缓存，
再喂回层 2。与上一轮 #4 同源。

## 最小修复方案（修 A + 修 B）

### 修 A：null 防御

`compiler/graph/fusion/pattern_matcher.cc::CollectDirectOpTypeToNodes`：
跳过 null Node、跳过 null OpDesc。

`compiler/graph/fusion/pattern_matcher.cc::GetOpType`：保守路径——
node 为 null 时返回空字符串；`GetTypePtr` 返回 nullptr 时返回空字符串。

`graph_metadef/graph/utils/constant_utils.cc`：
`IsConstant(const OpDescPtr&)` / `IsRealConst` / `IsPotentialConst` 三处补
`op_desc == nullptr → return false` 兜底。这是 graph_metadef 侧通用 hardening。

### 修 B：去除 matcher 状态泄漏

`Initialize()` 重新匹配前清空 `idx_2_coordinate_seqs_`：

```cpp
idx_2_coordinate_seqs_.clear();
GE_ASSERT_SUCCESS(UpdateAllMatchCoordinates(target_graph_, pattern_out_anchors_, idx_2_coordinate_seqs_));
```

`UpdateAllMatchCoordinates` 内删除 `matched_cor_seq.size() > i` 的复用分支，
统一走 `emplace_back(cor_seq)`。

代价：每次 `MatchNext()` 都重扫 `nodes_` 收集 op_type → O(M)，原路径
`CollectDirectOpTypeToNodes` 本就 O(M)，量级不变。

## 后续待办（不在本次最小修复内）

1. **统一 matcher 与 Replace 的 graph key**：matcher 内部 `target_graph_` 改成
   从 `(*matched_nodes.begin())->GetOwnerComputeGraph()` 反查，消层 3。
2. 配套追加 ST：构造"连续 N 次成功 Replace + 中途出现 op_desc=null 节点"
   的 graph，确认 `MatchNext()` 不再 SEGV、不会把僵尸坐标当 main coordinate。

---

# 三次问题：Initialize 已加 null 防御后，崩点仍在 `pattern_matcher.cc:197`

## 现象

`Initialize → UpdateAllMatchCoordinates → GetMatchCoordinatesByIdx → CollectDirectOpTypeToNodes`
入口已加 `compute_graph == nullptr` 兜底，仍崩在：

```cpp
// compiler/graph/fusion/pattern_matcher.cc:197
for (const auto node : compute_graph->GetDirectNodePtr()) {
```

含义：`compute_graph` 自身**对象状态已坏**——shared_ptr 还活，但其 `impl_` 已被 reset
或 `nodes_` list 的不变量被破坏，`compute_graph->GetDirectNodePtr()` 内部裸调
`impl_->GetDirectNodePtr()` 触发 SEGV。

## 排除项（Explore agent 已确认）

- `SubgraphRewriter::Replace`（`compiler/graph/fusion/graph_rewriter.cc:282`）**不**会
  swap 外层 Graph 的 ComputeGraph，只改 `nodes_` 与节点 owner 关系。
- `FusionPassExecutor::RunPasses`（`compiler/graph/fusion/pass/fusion_pass_executor.cc:54`）
  跨 pass 不替换 ComputeGraph。
- `RunPatternFusion` 不递归子图，子图由 FusionPassExecutor 单独调度
  （`fusion_pass_executor.cc:75-87`）。

**因此**：matcher 缓存的 `target_graph_` 在单次 `RunPatternFusion` 内**对象身份不变**，
stale 不来自"ComputeGraph 被换"，而来自下面两类。

## 真正的两类根因

### A. 子图被顶层 pass Replace 孤立后仍被 FusionPassExecutor 调度

`fusion_pass_executor.cc:75-81`：跑完顶层 pass 后用
`compute_graph->GetAllSubgraphs()` 拿子图列表逐个调度。如果顶层 pass 把某个
PartitionedCall 节点 Replace 掉了，对应的子图 ComputeGraph **仍在父图的 `sub_graph_` 列表里**
（GetAllSubgraphs 来自这个列表，不会因为节点被换就自动清理），但它的 parent_node 已悬空、
`nodes_` 也可能被 inline 进父图。此时为这个子图新建 `PatternMatcher` 拿到的就是一个半死的
ComputeGraph，调 `GetDirectNodePtr()` 触发 SEGV。

### B. matcher 跨 Replace 复用，内部 stale 状态累积

`pattern_matcher.cc:506` `PatternMatcher` 构造时把 `GraphUtilsEx::GetComputeGraph(*target_graph)`
缓存到 `PatternMatcherImpl::target_graph_`。`RunPatternFusion` 在 while 循环里反复
`MatchNext` + `Replace`，matcher 不会重建。Replace 期间 `nodes_` 增删，旧节点通过
`idx_2_coordinate_seqs_` 内 `MatchCoordinateSeq::coordinates_sets_` 的 `NodePtr` 续命变成
僵尸坐标；下一次 `Initialize` 走 stale 坐标的 owner 链时触发对损坏 ComputeGraph 状态的访问。

之前已在 `Initialize` 入口加 `idx_2_coordinate_seqs_.clear()`，但只清坐标不足以解决——
Replace 之后整个 matcher 的"假设"都已失效，需要把 `target_graph_` 也强制重新指向最新的
ComputeGraphPtr。

## 修复方案

### 修 C：`PatternMatcher::ResetForGraph`，Replace 后调用

`Pattern` 是 move-only（`pattern.h:27` 只有 `Graph &&` ctor，无 Clone），在循环里
无法销毁/重建整个 matcher。改为暴露 `ResetForGraph` 接口，语义等价于"用最新 graph
重新构造 matcher"：

- `inc/external/ge/fusion/pattern_matcher.h`：`PatternMatcher` 新增
  `void ResetForGraph(const GraphPtr &target_graph);`
- `compiler/graph/fusion/pattern_matcher.cc`：
  - `PatternMatcherImpl::ResetForGraph(const ComputeGraphPtr &)`：
    `target_graph_ = new_compute_graph;` + `idx_2_coordinate_seqs_.clear();`，
    不动 `has_inited` / `pattern_out_anchors_` / node_matchers（这些只依赖 pattern）。
  - `PatternMatcher::ResetForGraph(const GraphPtr &)`：从 `GraphUtilsEx::GetComputeGraph`
    现取 ComputeGraphPtr，转发给 impl_。
- `compiler/graph/fusion/pass/pattern_fusion_run.cc`：`SubgraphRewriter::Replace` 成功且
  `FusionUtils::ResetCycleDetectors()` 之后调 `matcher.ResetForGraph(graph)`。

### 修 D：FusionPassExecutor 子图调度前做有效性检查

`compiler/graph/fusion/pass/fusion_pass_executor.cc:75` 之后追加：

```cpp
const auto parent_node = sub_compute_graph->GetParentNode();
if (parent_node == nullptr || parent_node->GetOwnerComputeGraph() == nullptr) {
  GELOGI("[FusionPassExec] Skip orphan subgraph[%s] for pass[%s].", ...);
  continue;
}
```

跳过被顶层 pass Replace 孤立的子图，从源头避免把半死的 ComputeGraph 喂给 matcher。

### 修 E：撤销 graph_metadef 上一轮误加的 `impl_` 判空

`graph_metadef/graph/normal_graph/compute_graph.cc` 中 `GetDirectNodesSize` /
`GetDirectNode` / `GetDirectNodePtr` 三个 API 不应在基础数据结构层加 `impl_ == nullptr`
判空——那是用基础库掩盖 fusion 层的 bug。恢复成原版裸调。

## 验证

1. 编译 `ut_libge_others_utest` target，确认 fusion 三个改动文件 + graph_base 都 syntax 通过。
2. 重跑触发原 coredump 的用例，确认 `pattern_matcher.cc:197` 不再 SEGV。
3. 跑 `tests/ge/ut/ge/fusion/pattern_matcher_unittest.cc` / `fusion_component_test.cc`
   等回归 UT 无 regression。

---

# 四次诊断方向：多线程竞争（用户实测线索倒推）

## 用户给出的关键反证

经轮次 6 修复后再次实测，用户反馈两条**反推前述根因**的线索：

1. **注释 cycle detector 也仍然 core**——前几轮"detector 脏拓扑/状态泄漏"虽是真实 bug，但
   **不是触发本次 core 的必要条件**，注释之后该 core 仍可复现。
2. **编译速度变慢的时候不出 core，速度快的时候 core**——典型的**时序敏感**特征。
   编译/运行变慢拉开线程时序 → 竞争窗口被错开 → 不 core；
   速度快 → 多线程几乎同时访问同一资源 → 撞窗口 → SEGV。

这两条联合指向：**真正根因是多线程竞争，前几轮的 null 防御与状态泄漏修复都只是消除了
"碰巧暴露在竞争窗口边沿的次要 SEGV 表面"**。最初的崩点在 `pattern_matcher.cc:197`
是因为 `compute_graph` 这个对象**在另一个线程被并发修改/释放**，不是 fusion 单线程内
自身状态退化。

## 待排查的并发热点候选

按可能性排序，待 Explore agent 与代码审视确认：

### C1. FusionPassExecutor 跨 pass 并发？

`compiler/graph/fusion/pass/fusion_pass_executor.cc:60` 起的 `for (auto &pass_pair : names_to_fusion_passes_)`
表面看是顺序，但若高层调用方（如 stage 级调度）把多个 stage 同时丢给线程池，
则 `compute_graph` 会被多个 RunPasses 实例并发持有。

### C2. 父图 pass 与子图调度交错

`fusion_pass_executor.cc:75-87` 子图调度发生在父图 pass 跑完之后，但若 pass 内部
异步触发了子任务（不等同步返回），父子调度会重叠。

### C3. CycleDetector `graph_2_cycle_detectors_` static map 无锁

`compiler/graph/fusion/fusion_utils.cc:100`：`graph_2_cycle_detectors_` 是 file-level static
`unordered_map<ComputeGraphPtr, CycleDetectorSharedPtr>`，**没有 mutex 保护**。
多线程同时 `GetOrCreateCycleDetector` → `emplace` 触发 rehash → 另一线程 iterator
失效 → 访问 freed 内存 → SEGV。这条很容易因编译速度（GELOG 行数）改变 timing。

### C4. ComputeGraph::nodes_ 无并发保护

`graph_metadef/graph/normal_graph/compute_graph_impl.h:307` `nodes_` 是 `std::list<NodePtr>`
裸成员，所有 `Add/Remove/Insert/Erase` 操作都不带锁。多线程同时迭代+修改 →
list iterator 失效 / SEGV。

### C5. PatternMatcher 跨线程共享

PatternMatcher 在单次 RunPatternFusion 内是 local 对象，**应该**不跨线程，但若上层
存在线程池调度同一个 pass 多次（罕见但需排查），可能并发。

## 排查指南

启动 Explore agent 搜索：
- `std::thread`、`std::async`、`pthread_create`、`thread_pool`、`tbb::`、`#pragma omp`、
  `std::execution::par`、`ThreadPool`、`AsyncRun`、`ParallelFor`
- `std::mutex`、`std::lock_guard`、`std::atomic`（确认热点资源**没有**保护）
- `partition` / `dynamic_shape_partition` 目录是否把 fusion 拉到 worker thread

确认热点候选后，对应修复方向：
- C3 / C4：加 `std::mutex` 保护，或改用线程安全容器
- C1 / C2：检查调用方调度，若确为并发，需 serialize 或加锁
- C5：matcher 内部加锁（最后兜底，性能代价大）

## 已查明事实（Explore agent 回报，2026-05-28）

> 状态：**多线程竞争路径已确认存在**，证据如下。前面 C1-C5 候选中 **C4 已坐实，C3 高度可疑、C1/C2/C5 暂未发现路径**。

### 多线程入口

`compiler/graph/manager/graph_manager.cc:993` `OptimizeSubGraphWithMultiThreads`：
- 创建 **16 线程的 ThreadPool**。
- 第 1007 / 1025 行 `executor.commit()` 把多个子图分发到 worker 线程。
- 每个 worker 调用 `ProcessSubGraphWithMultiThreads()`（`graph_manager.cc:3642-3643`），
  worker 内最终走 `(*iter)->OptimizeFusedGraph()`，**触发 fusion pattern matching**。

### 共享但无保护的资源

- `ComputeGraph::nodes_`（`graph_metadef/graph/normal_graph/compute_graph_impl.h:307`）：
  `std::list<NodePtr>` 裸成员，**无 mutex / atomic**。所有 `Add/Remove/Insert/Erase/Iterate`
  操作无并发保护。
- `FusionUtils::graph_2_cycle_detectors_`（`compiler/graph/fusion/fusion_utils.cc:101`）：
  static `unordered_map<ComputeGraphPtr, CycleDetectorSharedPtr>`，**无 mutex**。
  `GetOrCreateCycleDetector`（`fusion_utils.cc:170-182`）多线程并发 `emplace` 会触发
  rehash，让另一线程的 iterator / 引用失效。

### 竞争场景重构

`OptimizeSubGraphWithMultiThreads` 把若干子图分给 worker，但这些子图通常**共享同一个父
`compute_graph`**（root graph）。多个 worker 同时：

1. 一个线程在父图上跑 fusion，调 `compute_graph->GetDirectNodePtr()` 遍历父图 `nodes_`
   （`pattern_matcher.cc:197`、底层 `compute_graph.cc:588-595`）。
2. 另一个线程在子图上跑 fusion，触发 `SubgraphRewriter::Replace` →
   `MoveNodesToGraphAfterTargetNode` 写父图 `nodes_`（`graph_utils.cc:2478` InsertToNodeList）
   或 `PruneUnusedNodes` 删父图 `nodes_`（`graph_rewriter.cc:183`）。

`std::list` 的 iterator 不保证并发安全，写线程 erase / splice 会让读线程的迭代器/`.size()`
读到撕裂状态：可能崩在 `direct_nodes.reserve(nodes_.size())` 后的 for-each，也可能崩在
访问 NodePtr 控制块时。

**慢编译**（debug 模式 / GELOG 行数多 / sleep）让 worker 之间步调错开，撞不到 critical
window；**快编译**让 worker 几乎同时进 critical section，必撞。

### 与前几轮修复的关系

轮次 1–6 的修复**降低了竞争发生时的崩溃概率**：
- null 防御能挡掉部分撕裂读到的"空指针"
- matcher `ResetForGraph` 能减少跨 Replace 的状态泄漏
- 孤儿子图跳过能避免一类无效访问

但它们**都不是根治**。真正根治必须封堵并发写共享 ComputeGraph 这条路径。

### 真正修复方向（待决策）

按改动面 / 代价递增：

**修 F-1（推荐起点）**：`graph_2_cycle_detectors_` 加 `std::mutex` 保护
- 文件：`compiler/graph/fusion/fusion_utils.cc`
- 在 `GetOrCreateCycleDetector` / `ResetCycleDetectors` / `UpdateToCycleDetector`
  外面套 lock_guard
- 代价：小；正确性：消 C3

**修 F-2**：`ComputeGraph::nodes_` 加锁
- 文件：`graph_metadef/graph/normal_graph/compute_graph_impl.h` + `.cc`
- 给 nodes_ 操作加 reader-writer lock（`std::shared_mutex`）
- 代价：大；侵入基础库；性能影响要 benchmark；可能与现有非线程安全调用冲突

**修 F-3（最干净，推荐）**：让 `OptimizeSubGraphWithMultiThreads` **不并发改父图**
- 文件：`compiler/graph/manager/graph_manager.cc:993` 起
- 选项 a：仅在 root 图上 serialize，子图本身并发不变
- 选项 b：worker 在子图上操作时，对 parent compute_graph 的任何 read/write 走串行段
- 代价：中等；需要审视 OptimizeFusedGraph 内部到底动了哪些父图状态

**修 F-4（兜底）**：把 `OptimizeSubGraphWithMultiThreads` 临时改成单线程跑
- 验证多线程竞争是否就是根因，无需大改
- 用于先确认，再决定 F-1/F-2/F-3 哪个落地

### 与轮次 6 修复的去留

- 轮次 6-4 `matcher.ResetForGraph(graph)` —— 与根因无关，但确实修复了独立 bug（matcher
  跨 Replace 状态泄漏），**保留**。
- 轮次 6-5 FusionPassExecutor 孤儿子图跳过 —— 同上，**保留**。
- 轮次 6-1 撤销 `graph_metadef` 误加的 `impl_` 判空 —— 已撤销，保持。
- 轮次 6-2/6-3 external header 加 `ResetForGraph` —— 待用户决策是否走方案 X 撤销
  external 改动改用 internal header。

## 待办

1. **首要**：用户实测 F-4（单线程跑 OptimizeSubGraphWithMultiThreads）确认根因
2. F-1 落地（fusion_utils 加 mutex）
3. F-3 设计与落地（graph_manager 层并发改写隔离）
4. F-2 评估是否必须做（性能 benchmark）
