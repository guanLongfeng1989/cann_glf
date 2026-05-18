# 简介

## 目的

本文档描述 GE 编译器中 `TensorMoveDeletePass` 新增两种 TensorMove 消除场景的软件需求和设计。目标读者为 GE 编译器开发人员和测试人员。

## 范围

**包括**：
- 修改 `Rule 1 (CheckPathToSourceNodeValid)`：放宽对 variable/const 等特殊源节点的硬拒绝，增加覆写判断
- 修改 `Rule 3 (CheckSinglePath)`：移除对旁路消费者为 TensorMove 的硬拒绝
- 新增 `Rule 4`：调用 `mem_rw_conflict_optimize` 对外接口，判断删除 TM 是否导致读写冲突
- 新增 `Rule 5`：基于符号表 + `IsGraphExistMemConflictSymbol` 判断删除 TM 是否导致内存排布冲突
- `mem_rw_conflict_optimize.cc` 新增对外接口 `InitRWConflictCheck`、`WouldDeleteTensorMoveCauseRWConflict`、`IsNodeInputWritable`
- `WillNodeOverwriteSourceMemory` 叠加 RW 类型判定（`IsNodeInputWritable`），原有 `HasInplaceWriteFromInput` + `HasAtomicWriteFromInput` 保留
- 将 `ConstructSingleNodeSymbolTable` 从 `mem_inplace.cc` 匿名空间抽取为 `mem_layout_conflict_util` 公共函数
- `graph_manager.cc` 增加 RW 冲突初始化调用、构建符号表并传递给 TensorMoveDeletePass
- TM 删除后维护 `anchor_to_symbol` 和 `symbol_to_anchors`（合并输入/输出符号）

**不包括**：
- 修改现有 O3 以下优化级别的 TM 消除行为
- 修改 `CheckSourceNodeReuse (Rule 2)` 的逻辑
- 新增独立 Pass
- 对 `mem_layout_conflict_optimize` 全图级 checker 逻辑的变更

# 总体概述

## 软件概述

### 项目介绍

GE (Graph Engine) 是华为 CANN 的图编译器。本需求是对现有 `TensorMoveDeletePass`（图编译 O3 优化 Pass）的增强，扩展可消除的 TensorMove 场景。

### 产品环境介绍

本特性涉及以下组件：

```
┌─────────────────────────────────────────────────────┐
│  图编译管线 (GraphManager::PreRunAfterOptimizeSubGraph)  │
│                                                      │
│  1. OptimizeWholeGraph                                │
│  2. Optimize2                                         │
│  3. OptimizeGraphBeforeBuild                          │
│  4. OptimizeTensorMove  ← TensorMoveDeletePass        │
│     ┌─ InitRWConflictCheck  (新增)                    │
│     └─ TensorMoveDeletePass::Run                      │
│          ├─ Rule1 (修改)                               │
│          ├─ Rule2 (不变)                               │
│          ├─ Rule3 (修改)                               │
│          ├─ Rule4 (新增) ─→ mem_rw_conflict_optimize   │
│          └─ Rule5 (新增) ─→ IsGraphExistMemConflictSymbol│
│  5. MemConflictProc                                   │
│                                                      │
└─────────────────────────────────────────────────────┘
```

- 对外依赖：`mem_rw_conflict_optimize.cc` 的 RW 类型判定、`mem_layout_conflict_util.h` 的排布冲突判定
- 执行时序：TensorMoveDeletePass 在 `MemConflictProc` 之前运行

## 软件功能

新增两类 TensorMove 消除场景：

1. **场景一：特殊源节点的 TensorMove 消除**
   - 当前：variable/const/constant/带 REF_VAR_SRC_VAR_NAME 属性的源节点一律不消除
   - 新增：当 tensor_move 后继节点不会覆写源内存时，允许消除

2. **场景二：单源节点多 TensorMove 消费**
   - 当前：源节点输出被多个 TensorMove 消费时，一律不消除
   - 新增：旁路 TensorMove 作为只读消费者处理，允许逐 TM 决策删除（不尝试同时删除多个 TM）

3. **删除前安全检查**
   - 新增调用 `mem_rw_conflict_optimize` 接口，防止删除 TM 后产生读写冲突
   - 新增调用 `mem_layout_conflict_util` 接口，防止删除 TM 后产生内存排布冲突

## 设计约束

| 约束项 | 说明 |
|--------|------|
| 不突破内存复用约束 | 删除 TM 后不引入新的内存复用冲突，通过新增的 RW/排布冲突检查保证 |
| 不改变执行时序 | 保持 `TensorMoveDeletePass` 在 `MemConflictProc` 之前的执行顺序 |
| 不影响非 O3 优化层级 | 修改仅影响 `TensorMoveDeletePass`（注册于 O3） |
| 可回滚 | 新增的控制边在规则不通过时不落地图（利用现有 pending_control_edges 机制） |
| 不支持场景 | 兄弟 TM 不协同消除（方向A），只做单 TM 决策；兄弟 TM 后继覆写源内存时无法消融 |

## 假设和依赖关系

**依赖**：
- `mem_rw_conflict_optimize.cc` 的 `GetOutputRWTypeByIndex`、`GetInputRWTypeByIndex`、`GetConflictResultBetweenNode` 等函数可复用
- `mem_layout_conflict_util.h` 的 `IsGraphExistMemConflictSymbol` 可复用为冲突判断权威来源
- `GraphUtils::GetRefMapping` 构建 `anchor_to_symbol` 和 `symbol_to_anchors`，供 Rule5 使用
- `mem_inplace.cc` 的 `ConstructSingleNodeSymbolTable` 逻辑抽取为公共函数
- `tensor_move_delete_pass.cc` 现有 `WillNodeOverwriteSourceMemory`（叠加 `IsNodeInputWritable` + `HasInplaceWriteFromInput` + `HasAtomicWriteFromInput`）、`TryHandleBasicMultiRefBranch`、`pending_control_edges` 等机制可复用

**假设**：
- TensorMove 只有单个输入和单个输出（index=0），这是现有 Pass 已依赖的假设
- 编译期可准确判定节点的 InputRWType 和 OutputRWType（与现有冲突检测 Pass 一致假设）

# 特性1需求分析&设计

## 整体介绍

本特性对 `TensorMoveDeletePass` 的规则链做以下变更：

```
现有规则链:
  Rule1(路径有效) → Rule2(内存复用) → Rule3(单通路) → 删除TM

新规则链:
  Rule1'(放宽特殊源) → Rule2(不变) → Rule3'(扩展多TM) → Rule4(RW冲突检查) → Rule5(排布冲突检查) → 删除TM
```

## 功能需求

### 功能需求1：放宽特殊源节点限制

1. 介绍

当前 `CheckPathToSourceNodeValid` 中的 `IsSourceNodeSpecial` 对 variable/const/constant/REF_VAR_SRC_VAR_NAME 节点一律返回 false（拒绝删除）。新逻辑：仅当删除 TM 后 tm_succ 会覆写源内存时才拒绝。

2. 输入

- `ctx.tensor_move`：当前处理的 TensorMove 节点
- `ctx.path_to_source_node`：回溯到源节点的路径

3. 处理

```
修改后的 CheckPathToSourceNodeValid：
  1. 路径为空 → 拒绝
  2. 源节点是多分支控制流算子 → 拒绝
  3. 源节点是特殊节点 (IsSourceNodeSpecial)：
     a. 遍历 TM 的所有后继节点
     b. 对每个后继，检查三种覆写情形：
         - `IsNodeInputWritable`：RW 类型为 kWriteable / kScopeWriteable → 覆写
         - `HasInplaceWriteFromInput`：INPLACE_SUPPORT_INPUT_INDEX 指向该输入端口 → 覆写
         - `HasAtomicWriteFromInput`：ATOMIC_ATTR_OUTPUT_INDEX 且输出引用该输入端口 → 覆写
      c. 任一后继会覆写 → 拒绝删除
      d. 所有后继都不会覆写 → 放行，由后续 Rule4/Rule5 进一步把关
   4. 其他情况 → 放行
```

关键函数复用现有 `WillNodeOverwriteSourceMemory`（`tensor_move_delete_pass.cc:379`），该函数依次调用 `IsNodeInputWritable`、`HasInplaceWriteFromInput`、`HasAtomicWriteFromInput` 做短路判断。

4. 输出

- 返回 `true`：允许继续后续规则判断
- 返回 `false`：保留 TensorMove

### 功能需求2：扩展旁路 TensorMove 消费者处理

1. 介绍

当前 `IsSiblingConsumerDeletable` 中 `IsTensorMove(sibling_node)` 硬拒绝旁路 TM。新逻辑：旁路 TM 作为只读消费者处理（TM 自身只读源内存，不覆写），按正常流程添加控制边保序。

2. 输入

- `tensor_move_node`：当前 TM
- `sibling_in_anchor`：旁路消费者的输入锚点

3. 处理

```
修改后的 IsSiblingConsumerDeletable：
  移除行: if (IsTensorMove(sibling_node) || ...) return false;
  
  保留检查：
    - 旁路与 TM 不在同一 ComputeGraph → 拒绝
    - 旁路是 NetOutput → 拒绝
    - 旁路是多分支控制流算子 → 拒绝
    - 旁路输出复用输入 → 拒绝
  
  新增行为：
    当旁路是 TM 时 → 放行（不拒绝），由后续 CheckSiblingAgainstSuccessors 
    正常处理：
      - WillNodeOverwriteSourceMemory(sibling_TM, idx) → TM 本身不会覆写，返回 false
      - 添加 pending 控制边: sibling_TM → tm_succ（经成环检查）
```

4. 输出

- 返回 `true`：旁路 TM 不阻塞消除决策
- 返回 `false`：其他硬约束不满足

### 功能需求3：读写冲突检查接口

1. 介绍

新增对外接口供 `tensor_move_delete_pass.cc` 调用，判断删除 TM 是否会导致读写冲突。

2. 输入

**初始化接口**：
```cpp
Status InitRWConflictCheck(const ComputeGraphPtr &compute_graph);
```
- 入参：根图 ComputeGraphPtr
- 调用时机：`OptimizeTensorMove` 开始时调用一次

**判断接口**：
```cpp
bool WouldDeleteTensorMoveCauseRWConflict(
    const NodePtr &src_node, uint32_t src_out_idx,
    const NodePtr &tm_succ, uint32_t tm_succ_in_idx);
```
- `src_node`：TM 的直接前驱节点
- `src_out_idx`：src_node 连到 TM 的输出端口索引
- `tm_succ`：TM 的后继节点
- `tm_succ_in_idx`：tm_succ 连到 TM 输出的输入端口索引

3. 处理

```
初始化流程 (InitRWConflictCheck):
  1. ReInit() 清理 thread_local 状态
  2. MarkRefRelations(compute_graph) 标记所有节点 Ref 关系
  3. MarkRWTypeForAllSubgraph(sub_graph_vec) 自底向上遍历子图

判断流程 (WouldDeleteTensorMoveCauseRWConflict):
  1. GetOutputRWTypeByIndex(src_node, src_out_idx, use_cache=true) → out_type
  2. GetInputRWTypeByIndex(tm_succ, tm_succ_in_idx, use_cache=true) → in_type
  3. GetConflictResultBetweenNode(out_type, in_type) → result
  4. result != DO_NOTHING → 有冲突，返回 true
  5. result == DO_NOTHING → 无冲突，返回 false
```

冲突矩阵：

| OutType | InType=ReadOnly | InType=Writeable | InType=ScopeWriteable |
|---------|:---:|:---:|:---:|
| ReadOnlyConst | 无冲突 | **冲突** | **冲突** |
| ReadOnly | 无冲突 | 无冲突 | **冲突** |
| SoftRead | 无冲突 | 无冲突 | 无冲突 |
| Writeable | 无冲突 | 无冲突 | **冲突** |

4. 输出

- `InitRWConflictCheck`：SUCCESS/FAILED
- `WouldDeleteTensorMoveCauseRWConflict`：true(有冲突，不可删) / false(无冲突，可删除)

5. 放置位置

- 声明：`compiler/graph/optimize/mem_rw_conflict_optimize.h`
- 实现：`compiler/graph/optimize/mem_rw_conflict_optimize.cc`

**辅助接口 `IsNodeInputWritable`**：

```
文件: compiler/graph/optimize/mem_rw_conflict_optimize.h/.cc
签名: bool IsNodeInputWritable(const NodePtr &node, uint32_t index);
功能: 封装 GetInputRWTypeByIndex，返回 true 当输入 RW 类型为 kWriteable 或 kScopeWriteable
调用方: tensor_move_delete_pass.cc 的 WillNodeOverwriteSourceMemory
```

### 功能需求4：内存排布冲突检查接口

1. 介绍

判断删除 TM 是否会导致内存排布冲突。**核心原理**：内存排布冲突的本质是同一符号内的 anchor 之间存在类型对冲突。删除 TM 后，TM 输入侧和输出侧的 anchor 将合并到同一符号，需判断合并后是否引入冲突。

方案不同于功能需求3（单独构建类型→冲突的枚举逻辑），而是复用现有 `Checker` 框架的注册表模式（`RegAllAbsoluteConflict` + `REGISTER_FUNC`），通过符号表合并 + `IsGraphExistMemConflictSymbol` 统一判断。新增锚点类型时仅需在注册表一处新增记录，Rule5 零修改。

2. 输入

- `ctx.anchor_to_symbol`：原始图所有 anchor 到符号的映射（`GraphUtils::GetRefMapping` 构建，由 `OptimizeTensorMove` 传入）
- `ctx.symbol_to_anchors`：各符号下的 anchor 列表
- `ctx.tensor_move`：当前处理的 TensorMove 节点
- `ctx.compute_graph`：当前图

3. 处理

**前置步骤**（在 `OptimizeTensorMove` 中，Rule5 开始前执行一次）：

```
1. 对 compute_graph 做一次 TopologicalSorting（如果尚未排好序）
2. 调用 GraphUtils::GetRefMapping(compute_graph, symbol_to_anchors, anchor_to_symbol)
   构建原始符号表
```
   
**判断流程** (`CheckMemLayoutConflictOnDelete`)：

```
对 TM 的每个后继节点 tm_succ:
  1. 获取 TM 输入锚点对应的符号: input_symbol = anchor_to_symbol[NodeIndexIO(tm, 0, kIn).ToString()]
  2. 获取 TM 输出锚点对应的符号: output_symbol = anchor_to_symbol[NodeIndexIO(tm, 0, kOut).ToString()]
  3. 若 input_symbol == output_symbol: 同符号，删除不引入新冲突 → 继续下一后继
  4. 调用 ConstructSingleNodeSymbolTable(input_symbol, output_symbol,
     anchor_to_symbol, symbol_to_anchors, tmp_anchor, tmp_symbol):
     - 提取 input_symbol 和 output_symbol 对应的所有 anchor
     - 将 output_symbol 下所有 anchor 合并到 input_symbol（模拟 TM 被删除）
     - 删除 output_symbol
  5. 调用 IsGraphExistMemConflictSymbol(compute_graph, tmp_anchor, tmp_symbol, has_conflict)
     - 内部遍历合并后符号的所有 anchor，通过 Checker 框架（注册表）检查类型对冲突
  6. 若 has_conflict == true: TM 不可删除
  7. 所有后继无冲突 → 放行
```

**TM 删除后的符号维护**：

```
在 TensorMoveDeletePass::Run 中，成功删除 TM 后:
  1. 找到 input_symbol 和 output_symbol
  2. 若二者不同：
     a. 遍历 anchor_to_symbol，将所有值为 output_symbol 的条目改为 input_symbol
     b. 将 symbol_to_anchors[output_symbol] 的内容合并到 symbol_to_anchors[input_symbol]
     c. 擦除 symbol_to_anchors[output_symbol]
```

**`ConstructSingleNodeSymbolTable` 抽取**：

```
现有位置: compiler/graph/build/memory/mem_inplace.cc 匿名命名空间 (行 53-75)
目标位置: compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.h/.cc
          公共静态方法 MemLayoutConflictUtil::ConstructSingleNodeSymbolTable

签名变更: 将 MemAssistInfo 参数展开为 const AnchorToSymbol& 和 const SymbolToAnchors&
```

4. 输出

- Rule5 返回 `true`：允许删除 TM
- Rule5 返回 `false`：保留 TM（存在内存排布冲突）

5. 放置位置

- 修改：`compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.h`（新增 `ConstructSingleNodeSymbolTable` 声明）
- 修改：`compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.cc`（新增实现）
- 修改：`compiler/graph/build/memory/mem_inplace.cc`（删除匿名空间中的原函数，改为调用新公共函数）
- 修改：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc`（Rule5 逻辑改为符号表方式）
- 修改：`compiler/graph/manager/graph_manager.cc`（传入符号表）

## 非功能需求

### 可维护性

- 新增接口遵循现有代码风格，函数命名与现有 `MemLayoutConflictUtil::IsGraphExistMemConflictSymbol` 风格一致
- 新增规则沿用 `DeleteRule` 函数对象类型，与现有规则链一致

### 可测试性

- 每个新增规则可独立单测验证
- 新增接口可独立单测验证（mock 节点和图）

### 可移植性

无平台相关代码，纯图结构分析。

### 可靠性

- 保守原则：任一规则判断不确定时，保留 TM（不删除）
- `WouldDeleteTensorMoveCauseRWConflict` 在 `kInvalidRWType` 时返回 true（保守保留）
- 新增控制边通过成环检查后方可落地
- `IsGraphExistMemConflictSymbol` 调用失败时保守保留 TM

### 平台化要求

不涉及芯片区分，不涉及 RTS 接口调用，纯编译器 Pass 层逻辑。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | `TensorMoveDeletePass` 在 O3 优化层级运行，对静态和动态 shape 均生效。新增规则基于图拓扑分析（非 shape 相关），静态 shape 下可直接受益 |
| 动态 Shape | 适用 | 同静态 Shape，规则不依赖 shape 信息 |
| 动态 Shape 静态子图（图拆分） | 适用 | 现有 `TraceRealSourceNode` 已支持跨子图边界回溯。新增规则复用相同的路径信息。新增 Rule4/5 的 RW/排布冲突检查中，`GetOutputRWTypeByIndex`/`GetInputRWTypeByIndex` 已通过 thread_local 缓存正确处理子图边界穿透。删除 TM 不影响子图拆分边界 |
| 离线场景（atc 编译） | 适用 | 新增逻辑仅在编译期（O3 Pass）执行，不改变 OM 产物结构 |
| 在线场景（框架适配） | 适用 | 同上，编译期 Pass，不改变与 Adapter 的交互 |

## 性能

### 模型编译时长

涉及 `optimizeStage1` 阶段（`OptimizeTensorMove` 在此阶段执行）：

| 操作 | 性能影响 |
|------|---------|
| `InitRWConflictCheck` | 与现有 `HandleMemoryRWConflict` 前半部分相同：一次全图遍历 + 子图遍历，O(N) 耗时。在 O3 级别下可接受 |
| `WouldDeleteTensorMoveCauseRWConflict` | 两次哈希查找 + 一次数组索引，O(1)，与 TM 数量成正比 |
| `IsGraphExistMemConflictSymbol` (Rule5) | 构建临时符号表 + 遍历符号内 anchor 进行注册表查表，O(M×C) M=符号内 anchor 数 C=类型对数 |
| Rule 1/3 修改 | 无额外遍历，只是移除硬拒绝条件，性能持平或更优（更多 TM 被删除） |

**总体评估**：新增代码不改变算法复杂度层级，仅增加与 TM 候选数量成正比的开销。不会导致编译时长显著上涨。

### OM大小和加载占用内存

无新增数据结构驻留 OM，无新增加载时内存占用。

### 执行性能

无新增执行态代码，不影响运行时性能。

## 接口设计

### 新增/修改接口描述

**接口1**：`InitRWConflictCheck`
```
文件: compiler/graph/optimize/mem_rw_conflict_optimize.h/.cc
签名: Status InitRWConflictCheck(const ComputeGraphPtr &compute_graph);
功能: 初始化 RW 冲突检测所需的 thread_local 缓存（node_rwtype_map_等）
调用方: graph_manager.cc 的 OptimizeTensorMove 函数
```

**接口2**：`WouldDeleteTensorMoveCauseRWConflict`
```
文件: compiler/graph/optimize/mem_rw_conflict_optimize.h/.cc
签名: bool WouldDeleteTensorMoveCauseRWConflict(
          const NodePtr &src_node, uint32_t src_out_idx,
          const NodePtr &tm_succ, uint32_t tm_succ_in_idx);
功能: 判断删除 TM（src→tm_succ 直接连接）是否产生读写冲突
调用方: tensor_move_delete_pass.cc 的 Rule 4
```

**接口2.1**：`IsNodeInputWritable`
```
文件: compiler/graph/optimize/mem_rw_conflict_optimize.h/.cc
签名: bool IsNodeInputWritable(const NodePtr &node, uint32_t index);
功能: 封装 GetInputRWTypeByIndex，判断节点指定输入端口的 RW 类型是否为
      kWriteable 或 kScopeWriteable
调用方: tensor_move_delete_pass.cc 的 WillNodeOverwriteSourceMemory
```

**接口3**：`ConstructSingleNodeSymbolTable`
```
文件: compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.h/.cc
签名: static void ConstructSingleNodeSymbolTable(
          const std::string &input_symbol,
          const std::string &output_symbol,
          const AnchorToSymbol &orig_anchor_to_symbol,
          const SymbolToAnchors &orig_symbol_to_anchors,
          AnchorToSymbol &out_anchor_to_symbol,
          SymbolToAnchors &out_symbol_to_anchors);
功能: 提取 input_symbol/output_symbol 对应的 anchor，合并到 input_symbol（模拟 input→output 边被删除）
调用方: Rule5 (CheckMemLayoutConflictOnDelete)、mem_inplace.cc (RemoveSymbolConflicts，替换原有匿名空间实现)
```

**接口4**：`IsGraphExistMemConflictSymbol`（已有，复用）
```
文件: compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.h/.cc
签名: static Status IsGraphExistMemConflictSymbol(
          const ComputeGraphPtr &graph,
          const AnchorToSymbol &anchor_to_symbol,
          const SymbolToAnchors &symbol_to_anchors,
          bool &has_conflict);
功能: 遍历符号表中每个符号内的 anchor，通过 Checker 注册表判断是否存在类型对冲突
调用方: Rule5（传入合并后的临时符号表）
```

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
| ------------ | ------------------------------------------------------------ | :----------- |
| **接口说明** | 接口是否需要评审 | 是（内部接口） |
| **接口说明** | 是否需要补充资料说明 | 否 |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等的说明 | 是 |
| **接口兼容** | 接口行为兼容性 | 不涉及，新增接口 |
| **接口兼容** | 接口有无兼容性 | 不适用，新增 |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | 是：InitRWConflictCheck 必须在所有 TM 检查前调用一次 |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | 是：空指针等异常通过 GELOGW 日志 + 保守返回 true 处理 |
| **接口约束** | 是否需要设计单独的测试用例 | 是 |

## 软件设计

### 关键数据结构

无新增数据结构。复用/扩展：

- `TensorMoveDeleteContext`：封装 TM 消除决策上下文（`tensor_move_delete_pass.cc:28`），新增 `anchor_to_symbol` 和 `symbol_to_anchors` 引用字段
- `NodeInputOutputRWType`：节点输入输出读写类型（`mem_rw_conflict_optimize.cc:57`）
- `AnchorAttribute`：锚点属性枚举（`checker/checker.h`）
- `AnchorToSymbol / SymbolToAnchors`：符号表，由 `GraphUtils::GetRefMapping` 构建，传入 `TensorMoveDeletePass`

### 关键技术/算法

| 模块 | 算法 | 复杂度 |
|------|------|--------|
| Rule1' 覆写判断 | `WillNodeOverwriteSourceMemory`：`IsNodeInputWritable` → `HasInplaceWriteFromInput` → `HasAtomicWriteFromInput` 短路 | O(out_degree_of_TM) |
| Rule3' 兄弟 TM 处理 | 移除硬拒绝条件，复用现有保序逻辑 | O(1) |
| Rule4 RW冲突 | `GetOutputRWTypeByIndex` + `GetInputRWTypeByIndex` + 矩阵查表 | O(1) |
| Rule5 排布冲突 | `ConstructSingleNodeSymbolTable` 构造临时符号表 → `IsGraphExistMemConflictSymbol` 通过注册表判断 | O(M×C) M=符号内anchor数 C=类型对数 |
| InitRWConflictCheck | `MarkRefRelations` + `MarkRWTypeForAllSubgraph` | O(N+M) N=节点数 M=子图数 |

### 流程设计

```
OptimizeTensorMove(compute_graph)
  │
  ├── InitRWConflictCheck(compute_graph)  ← 新增：初始化 thread_local 缓存
  ├── TopologicalSorting(compute_graph)   ← 新增：确保符号表构建前图已排序
  ├── GetRefMapping → anchor_to_symbol, symbol_to_anchors  ← 新增：构建符号表
  │
  ├── TensorMoveDeletePass::Run(node)     ← 传入符号表引用
  │     │
  │     ├── IsTensorMove / HasReservedAttr → return
  │     │
  │     ├── TraceRealSourceNode → path_to_source_node
  │     │
  │     ├── Rule 1': CheckPathToSourceNodeValid (修改)
  │     │     ├── 路径为空 → 拒绝
  │     │     ├── 源是控制流 → 拒绝
  │     │     ├── 源是特殊节点 → WouldTMSuccessorsOverwriteSource?
  │     │     │     ├── 会覆写 → 拒绝
  │     │     │     └── 不覆写 → 放行
  │     │     └── 其他 → 放行
  │     │
  │     ├── Rule 2: CheckSourceNodeReuse (不变)
  │     │
  │     ├── Rule 3': CheckSinglePath (修改)
  │     │     └── TryHandleBasicMultiRefBranch
  │     │           └── IsSiblingConsumerDeletable
  │     │                 └── 移除 IsTensorMove(sibling) 拒绝 ← 修改点
  │     │
  │     ├── Rule 4: CheckRWConflictOnDelete (新增)
  │     │     └── 遍历 TM 所有后继:
  │     │           └── WouldDeleteTensorMoveCauseRWConflict(src, idx, succ, idx)?
  │     │                 ├── true → 拒绝
  │     │                 └── false → 继续
  │     │
│     ├── Rule 5: CheckMemLayoutConflictOnDelete (新增)
│     │     └── 遍历 TM 所有后继:
│     │           ├── 获取 TM 输入/输出 anchor 对应符号
│     │           ├── 若同符号 → 继续
│     │           ├── ConstructSingleNodeSymbolTable 构造临时合并符号表
│     │           ├── IsGraphExistMemConflictSymbol 判断冲突
│     │           │     ├── true → 拒绝
│     │           │     └── false → 继续
│     │
│     ├── ApplyPendingControlEdges → 落地控制边
│     ├── 更新 anchor_to_symbol / symbol_to_anchors（合并 input/output 符号）
│     ├── IsolateAndDeleteNode → 删除 TM
│     └── LogTensorMoveDeleted → 日志
```

### 对子模块的修改

| 子模块 | 修改内容 |
|--------|---------|
| `tensor_move_delete_pass.cc` | 修改 Rule1/3 逻辑，新增 Rule4/5 |
| `mem_rw_conflict_optimize.cc` | 暴露 `InitRWConflictCheck`、`WouldDeleteTensorMoveCauseRWConflict`、`IsNodeInputWritable` |
| `mem_rw_conflict_optimize.h` | 新增上述三个函数声明 |
| `mem_layout_conflict_util.h/.cc` | 抽取 `ConstructSingleNodeSymbolTable` 公共函数；删除 `WouldDeleteTensorMoveCauseMemConflict` 及其辅助函数 |
| `mem_inplace.cc` | 删除匿名空间中的原 `ConstructSingleNodeSymbolTable`，改为调用公共版本 |
| `graph_manager.cc` | `OptimizeTensorMove` 中构建符号表、传入 TensorMoveDeletePass |

### 错误处理

#### 系统错误

- `MarkRefRelations` 或 `MarkRWTypeForAllSubgraph` 失败：`InitRWConflictCheck` 返回 FAILED，`OptimizeTensorMove` 整体失败
- 空指针（src_node、tm_succ 等）：`WouldDeleteTensorMoveCauseRWConflict` 等接口保守返回 true（保留 TM）

#### 接口错误

无对外接口（本特性为内部 Pass 逻辑），无需新增错误码。

## 安全检查

### 编码军规

参考编码军规.md，无特殊安全关注点。

### 编码检查项

| **检查项** | **是否涉及** |
| -------------------------------------------------- | ------------ |
| **是否涉及资源生命周期管理** | 否 |
| **是否创建新线程** | 否 |

## 兼容性检查

- 老 OM 在新版本下执行：不涉及（纯编译期 Pass，不影响 OM 产物）
- 新 Pass 行为变化：仅 O3 级别，会在更多场景下删除 TensorMove，图结构等价（拓扑等价 + 数据流等价）

## DT设计

### 测试边界

- **测试入口**：`TensorMoveDeletePass::Run`
- **测试出口**：图中 TM 节点是否被删除、新增控制边是否正确
- **打桩模块**：`mem_rw_conflict_optimize`、`IsGraphExistMemConflictSymbol` 接口可 mock

### 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
| ------------ | -------------- | ------------ | ------------ |
| **功能** | variable→TM→纯读后继，TM 可消除 | 构造图，运行 Pass，验证 TM 被删除 | UT |
| **功能** | variable→TM→Inplace 后继，TM 保留 | 构造图，运行 Pass，验证 TM 未被删除 | UT |
| **功能** | relu[0]→TM_A→op1, relu[0]→TM_B→op2，TM_A 可消除 | 构造图，运行 Pass，验证 TM_A 被删除 | UT |
| **功能** | 删除 TM 后 src(ReadOnly)→succ(Writeable) 读写冲突检查拒绝 | 构造冲突图，调用接口，验证返回 true | UT |
| **功能** | variable→TM→PhonyConcat 内存排布冲突检查拒绝 | 构造冲突图，调用 IsGraphExistMemConflictSymbol，验证返回 true | UT |
| **功能** | 后继 `_input_mutable=true` 阻止 TM 删除 | 构造 kScopeWriteable 后继图，运行 Pass，验证 TM 保留 | UT |
| **性能** | 编译时长不显著增加 | 构造大图（含大量 TM），对比优化前后编译耗时 | ST |
| **兼容性** | 不改变非 O3 级别行为 | O2 级别运行验证 TM 数目不变 | UT |
| **特性交叉** | 子图内 TM 消除 | 构造含 PartitionedCall 的图，验证跨子图 TM 被正确处理 | UT |

### 测试框架设计

现有 `tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc` 测试框架可复用，新增测试用例即可。

## 验收标准

1. `variable → TM → op(纯读)` 场景：TM 被删除
2. `variable → TM → op(INPLACE写回)` 场景：TM 保留
3. `relu[0] → TM_A → op1, relu[0] → TM_B → op2` 场景：TM_A 可被删除（op1 纯读时）
4. 删除 TM 后产生读写冲突 → `WouldDeleteTensorMoveCauseRWConflict` 返回 true，TM 保留
5. 后继 `_input_mutable=true`（kScopeWriteable）→ `WillNodeOverwriteSourceMemory` 返回 true，TM 保留
6. 删除 TM 后合并符号产生内存排布冲突 → `IsGraphExistMemConflictSymbol` 返回 true，TM 保留
7. 非 O3 优化级别不受影响
8. 现有 UT 全部通过，无回归
