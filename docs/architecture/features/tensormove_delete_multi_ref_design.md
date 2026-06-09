# 简介

## 目的

本文档描述 `TensorMoveDeletePass` 对“单输出多引用”场景的删除优化需求与设计，读者包括 GE 编译优化、内存规划、DT 测试和代码检视人员。该特性目标是在保证源内存生命周期和读写顺序安全的前提下，删除更多冗余 `TensorMove` 节点，减少设备侧无效 memcpy。

设计依据包括：

- 对应提交：`c19e631f3`（`【PR】: 支持TensorMove多消费者删除并补充保守校验`）
- 参考说明：`/home/zhouchen/Story/TensorMove优化支持单输出多引用场景.md`
- 设计模板：`docs/guidelines/design_document_template.md`
- 现有特性文档：`docs/architecture/features/tensormove_delete.md`
- 关键实现：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc`
- UT/ST：`tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc`、`tests/ge/st/testcase/test_tensor_move.cc`

## 范围

本文档覆盖以下内容：

- `TensorMoveDeletePass` 在源节点某个输出同时连接 `TensorMove` 和其他消费者时的删除判定。
- 旁路消费者、`TensorMove` 后继节点的读写行为判定。
- 为保证删除后内存访问顺序而新增或复用控制边的规则。
- 成环防护、失败回滚、测试覆盖、性能和兼容性分析。

本文档不覆盖以下内容：

- 新增外部 API、配置项或 OM 格式字段。
- 跨 ComputeGraph 的控制边语义扩展。
- `Source -> RefOp -> TensorMove` 这类间接多引用链路的生命周期证明。
- 两个或多个兄弟 `TensorMove` 的协同删除。

# 总体概述

## 软件概述

### 项目介绍

GE 是 CANN 图编译和执行框架中的图引擎组件，负责图优化、引擎分区、内存规划、任务生成和模型下沉。`TensorMoveDeletePass` 是 GE 标准优化链路中的节点级 Pass，用于删除冗余 `TensorMove` 拷贝节点，减少图编译产物中的无效内存搬运。

该优化已集成在 `GraphManager::OptimizeTensorMove` 中，通过 `GEPass` 以节点遍历方式执行：`compiler/graph/manager/graph_manager.cc:419`。Pass 本体注册为 O3 优化级别：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:937`。

### 产品环境介绍

该特性属于 GE 编译优化阶段的内部图变换能力，处在图构建和内存规划之前，对外表现为编译期自动优化。

```mermaid
flowchart LR
    A[前端/Adapter 生成图] --> B[OptimizeStage2]
    B --> C[OptimizeGraphBeforeBuild]
    C --> D[OptimizeTensorMove]
    D --> E[MemConflictProc]
    E --> F[Build: 流分配/内存规划/任务生成]
```

关键环境关系：

- `OptimizeTensorMove` 在 `PreRunAfterOptimizeSubGraph` 内执行，顺序位于 `OptimizeGraphBeforeBuild` 之后、`MemConflictProc` 之前：`compiler/graph/manager/graph_manager.cc:1200`、`compiler/graph/manager/graph_manager.cc:1214`、`compiler/graph/manager/graph_manager.cc:1215`。
- 特性只修改 `ComputeGraph` 内部拓扑和控制边，不修改 runtime 执行接口，不修改模型加载接口。
- 新增控制边会进入后续拓扑排序、内存冲突处理、内存规划流程，作为删除 `TensorMove` 后的读写顺序约束。

## 软件功能

该特性在原 `TensorMove` 单通路删除规则基础上扩展一类常见拓扑：

```mermaid
graph LR
    S[Source.out] --> Sib[Sibling consumer]
    S --> TM[TensorMove]
    TM --> Succ[TensorMove successor]
```

主要功能包括：

1. 识别源节点单个输出被多个消费者引用，且 `TensorMove` 是该输出直接消费者的基础多引用形态。
2. 对旁路消费者做结构硬约束检查，排除跨图、`NetOutput`、控制流、兄弟 `TensorMove`、输出复用输入等无法证明生命周期的场景。
3. 判断旁路消费者和 `TensorMove` 后继是否会覆写源内存，覆盖 inplace 写回和 atomic 输出复用输入两类场景。
4. 对纯读旁路，仅当 `TensorMove successor` 会覆写源内存时才登记 `Sibling -> TensorMove successor` 控制边，保证旁路先读完源内存、后继再覆写；后继同为纯读时两个读之间无读写冒险，不补控制边。
5. 对覆写旁路，仅在图中已有 `TensorMove successor -> Sibling` 直接控制边时放行，避免 Pass 自行猜测语义方向。
6. 对主动新增控制边做自环和反向可达检查，避免把 DAG 改成有环图。
7. 在删除失败或补边失败时回滚本轮新增控制边，避免留下多余控制依赖。

## 设计约束

| 约束 | 设计要求 |
|------|----------|
| 内存语义优先 | 删除 `TensorMove` 后不得改变源内存快照语义，任何无法证明的读写关系均保守保留。 |
| 单图内处理 | 主动新增控制边只在同一 `ComputeGraph` 内处理，跨图场景不放行。 |
| 不新增接口 | 不增加用户可见 API、配置项、OM 字段或 runtime 数据结构。 |
| 不依赖全局复杂证明 | 对外部已有保序只认直接控制边，不用多跳可达作为放行证据。 |
| 编译期性能可控 | 新增遍历只发生在候选 `TensorMove` 的局部路径和待补边成环检查上，避免全图无边界扫描。 |
| 内存规划前完成改图 | 该 Pass 在 `MemConflictProc` 和 Build 前执行，符合 `docs/architecture/constraints/memory-constraints.md` 中“内存复用处理阶段禁止改图”的约束。 |

不支持能力：

- 不支持 `TensorMove` 不是源输出直接消费者的间接多引用链。
- 不支持兄弟消费者为 `NetOutput`、控制流算子、兄弟 `TensorMove`、输出复用输入算子。
- 不支持跨子图控制边补偿。
- 不主动为“旁路覆写、后继纯读、缺少外部控制边”的场景补 `Successor -> Sibling`，避免改变原图语义方向。

## 假设和依赖关系

- `GraphUtils::IsRefFromInput` 能准确表达输出复用输入关系。
- `INPLACE_SUPPORT_INPUT_INDEX` 表达节点输出是否 inplace 复用某个输入；该属性由前序流程或算子侧设置。
- `ATOMIC_ATTR_OUTPUT_INDEX` 表达 atomic 输出索引；仅当 atomic 输出同时通过 Ref/ReuseInput 复用源输入时，才视为覆写源内存。
- `GraphUtils::AddEdge`、`GraphUtils::RemoveEdge`、`IsolateAndDeleteNode` 提供基础拓扑修改能力。
- 后续拓扑排序、内存冲突处理和内存规划会消费新增控制边，保证执行顺序约束生效。
- 该特性复用现有 O3 优化开关，不新增独立启停选项。

# 特性1需求分析&设计

## 整体介绍

该特性将 `TensorMoveDeletePass` 的“单通路”安全证明扩展为“基础单输出多引用”安全证明。核心思想是：当源输出同时供给普通旁路和 `TensorMove` 时，如果删除 `TensorMove` 后各消费者访问同一源内存的顺序仍可由现有或新增控制边保证，则允许删除；否则保持原图。

原保守逻辑遇到 `out_data_anchor->GetPeerInDataAnchorsPtr().size() > 1` 时保留 `TensorMove`。当前设计在该分支调用 `TryHandleBasicMultiRefBranch` 做更细粒度判断：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:695`。

## 功能需求

### 功能需求1：识别基础多引用形态

1. 介绍

当源节点某个输出同时连接 `TensorMove` 和至少一个其他消费者时，Pass 应识别该形态，并仅在 `TensorMove` 是该源输出直接消费者时进入多引用优化逻辑。若 `TensorMove` 挂在 RefOp 或其他透传链之后，当前特性不证明该中间链生命周期，必须保留。

典型可处理结构如下，`TensorMove` 与 sibling 直接共享同一个 `Source.out0`：

```mermaid
graph LR
    S[Source.out0] --> Sib[Sibling consumer]
    S --> TM[TensorMove]
    TM --> Succ[TM successor]
```

当前不支持的间接结构如下，`TensorMove` 不是 `Source.out0` 的直接消费者，`RefOp` 后续生命周期无法仅靠一条 sibling 控制边证明：

```mermaid
graph LR
    S[Source.out0] --> Sib[Sibling consumer]
    S --> Ref[RefOp<br/>output reuses input]
    Ref --> TM[TensorMove]
    TM --> Succ[TM successor]
```

2. 输入

| 输入 | 来源 | 数量 | 有效范围 |
|------|------|------|----------|
| 当前 `TensorMove` 节点 | GEPass 节点遍历 | 1 个 | 类型为 `TENSORMOVE` 且无保留属性 |
| 回溯路径 `path_to_source_node` | `TraceRealSourceNode` | 1 条路径 | 非空，路径节点包含 `NodePtr` 和对应 `OutDataAnchorPtr` |
| 源输出锚点消费者列表 | `OutDataAnchor::GetPeerInDataAnchors` | 1..N | N > 1 时进入多引用分支 |

3. 处理

- 从 `TensorMove` 输入 0 逆向回溯真实源头。
- 在 `IsSourceNodeWithSinglePath` 中遍历回溯路径。
- 当某个输出锚点消费者数大于 1 时，调用 `TryHandleBasicMultiRefBranch`。
- `CollectSiblingConsumers` 必须确认：
  - 当前 `TensorMove` 是该输出锚点直接消费者；
  - 除 `TensorMove` 外至少存在一个 sibling 输入锚点。
- 不满足上述条件则返回 false，保留 `TensorMove`。

4. 输出

- 若识别并通过后续规则，则允许继续删除流程。
- 若识别失败或不支持，则输出状态为 `SUCCESS`，但图保持不变。

### 功能需求2：旁路消费者结构校验

1. 介绍

旁路消费者必须是生命周期可局部证明的图内节点。若其真实生命周期跨出当前图，或通过输出复用输入继续传播源内存，当前规则无法保证删除后安全，应保留 `TensorMove`。

可放行的 sibling 应是普通图内消费者，生命周期在该节点执行后即可由控制边约束：

```mermaid
graph LR
    S[Source.out0] --> Add[Add / Indexer<br/>普通消费者]
    Add --> Down[Downstream]
    S --> TM[TensorMove]
    TM --> Succ[TM successor]
```

必须保留的典型结构包括 sibling 为 `NetOutput` 或输出复用输入算子。前者真实生命周期跨出图边界，后者会把源内存继续传播给下游：

```mermaid
graph LR
    S[Source.out0] --> NO[NetOutput<br/>对外输出]
    S --> TM[TensorMove]
    TM --> Succ[TM successor]
```

```mermaid
graph LR
    S[Source.out0] --> RefSib[Sibling RefOp<br/>output reuses input]
    RefSib --> Down[Downstream still uses Source memory]
    S --> TM[TensorMove]
    TM --> Succ[TM successor]
```

2. 输入

| 输入 | 来源 | 有效范围 |
|------|------|----------|
| `tensor_move_node` | 当前待删除节点 | 非空 |
| `sibling_in_anchor` | 源输出的其他消费者输入锚点 | 非空 |
| sibling 节点类型和图归属 | `Node` / `ComputeGraph` | 同图、非特殊类型 |
| sibling 输出复用输入属性 | `GraphUtils::IsRefFromInput` | 不允许复用当前输入 |

3. 处理

`IsSiblingConsumerDeletable` 执行硬约束检查：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:378`。

- sibling 必须与 `TensorMove` 位于同一 `ComputeGraph`。
- sibling 不能是 `TensorMove`、`NetOutput`、IF/CASE/WHILE 等多分支控制流。
- sibling 不能存在输出复用当前输入的关系。

4. 输出

- 通过：继续分析 sibling 与所有 `TensorMove` 后继的读写关系。
- 不通过：保留 `TensorMove`，不新增控制边。

### 功能需求3：源内存覆写判定

1. 介绍

删除 `TensorMove` 后，原本读写拷贝内存的后继节点会直接访问源内存。因此必须判断 sibling 和 `TensorMove` 后继是否会通过对应输入端口覆写源内存。判定结果同时用于 sibling 和后继：仅当存在“读 + 写”关系时才需要补控制边保序，两个纯读之间无需任何控制边。

纯读旁路不会改写 `Source.out0`；若 `TensorMove` 后继也是纯读，删除后两个读之间无读写冒险，无需控制边：

```mermaid
graph LR
    S[Source.out0] --> Reader[Sibling reader<br/>no inplace/ref atomic]
    S --> TM[TensorMove]
    TM --> Succ[TM successor]
```

inplace 或 atomic 输出复用输入会改写 `Source.out0`，这类 sibling 需要已有 reader-before-writer 直接控制边才能放行：

```mermaid
graph LR
    S[Source.out0] --> Writer[Sibling writer<br/>INPLACE_SUPPORT_INPUT_INDEX=0]
    S --> TM[TensorMove]
    TM --> Reader[TM successor reader]
    Reader -.existing ctrl.-> Writer
```

2. 输入

| 输入 | 来源 | 有效范围 |
|------|------|----------|
| 节点 | sibling 或 `TensorMove` 后继 | 非空且有 `OpDesc` |
| 输入索引 | 对应连接源内存的输入端口 | int32 范围内 |
| `INPLACE_SUPPORT_INPUT_INDEX` | 输出 TensorDesc 属性 | 可选 |
| `ATOMIC_ATTR_OUTPUT_INDEX` | OpDesc 属性 | 可选 |
| 输出复用输入关系 | `GraphUtils::IsRefFromInput` | 可选 |

3. 处理

`WillNodeOverwriteSourceMemory` 统一判断节点是否覆写源内存：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:422`。

- 若任一输出描述带 `INPLACE_SUPPORT_INPUT_INDEX == source_input_idx`，视为覆写。
- 若节点带 `ATOMIC_ATTR_OUTPUT_INDEX`，且对应 atomic 输出通过 Ref/ReuseInput 复用 `source_input_idx`，视为覆写。
- atomic 属性解析失败、输出索引非法或输出锚点缺失时，为安全起见视为覆写。
- atomic 输出不复用输入时，不视为覆写源内存。

4. 输出

- `true`：节点会覆写源内存。
- `false`：节点按当前证据视为纯读，不覆写源内存。

### 功能需求4：控制边保序与删除决策

1. 介绍

当 sibling 和 `TensorMove` 后继共享源内存时，删除 `TensorMove` 后必须保证读写顺序不变。该特性仅在 `TensorMove successor` 会覆写源内存时主动新增 `Sibling -> TensorMove successor` 控制边；当 sibling 与后继都只是纯读时，两个读之间不存在任何读写冒险，删除后源内存生命周期已由 `Source -> successor` 数据边保证，不补控制边。对需要反向保序的场景，只接受图中已有直接控制边。

2. 输入

| 输入 | 来源 | 有效范围 |
|------|------|----------|
| sibling 节点 | 源输出旁路消费者 | 已通过结构校验 |
| `TensorMove` 后继节点 | `TensorMove.out(0)` 消费者 | 非空 |
| sibling 覆写结果 | `WillNodeOverwriteSourceMemory` | true/false |
| 后继覆写结果 | `WillNodeOverwriteSourceMemory` | true/false |
| 既有控制边 | `HasDirectControlOrdering` | 仅检查直接边 |

3. 处理

决策矩阵：

**可删除示例 1a：sibling 纯读 + 后继纯读**，两个读之间无读写冒险，Pass 直接删除 `TensorMove`，不新增控制边（删除后源内存生命周期由 `Source -> successor` 数据边保证）。

```mermaid
graph LR
    S[Source.out0] --> Sib[Sibling reader]
    S --> TM[TensorMove]
    TM --> Succ[Successor reader]
```

优化后图结构（无新增控制边）：

```mermaid
graph LR
    S[Source.out0] --> Sib[Sibling reader]
    S --> Succ[Successor reader]
```

**可删除示例 1b：sibling 纯读 + 后继覆写源内存**，Pass 删除 `TensorMove` 后补 `sibling -> successor` 控制边，保证旁路先读完源内存、后继再覆写。

```mermaid
graph LR
    S[Source.out0] --> Sib[Sibling reader]
    S --> TM[TensorMove]
    TM --> Succ[Successor writer]
    Sib -.new ctrl.-> Succ
```

**可删除示例 2：sibling 覆写源内存，但图中已有 `successor -> sibling` 直接控制边，证明后继先读、旁路后写。**

```mermaid
graph LR
    S[Source.out0] --> Writer[Sibling writer]
    S --> TM[TensorMove]
    TM --> Reader[Successor reader]
    Reader -.existing ctrl.-> Writer
```

**必须保留示例：sibling 覆写源内存且无既有 `successor -> sibling` 控制边，Pass 不主动猜测语义方向。**

```mermaid
graph LR
    S[Source.out0] --> Writer[Sibling writer]
    S --> TM[TensorMove]
    TM --> Reader[Successor reader]
```

| sibling 行为 | `TensorMove` 后继行为 | 控制边要求 | 结论 |
|---------------|-------------------------|------------|------|
| 纯读 | 纯读 | 无需控制边 | 可删除 |
| 纯读 | 覆写 | 新增或复用 `sibling -> successor` | 可删除 |
| 覆写 | 纯读 | 必须已有 `successor -> sibling` 直接控制边 | 可删除 |
| 覆写 | 纯读 | 无既有直接控制边 | 保留 |
| 覆写 | 覆写 | 任意 | 保留 |

设计取舍：

- 对纯读 sibling + 纯读后继，两个读之间不存在 RAW/WAR/WAW 冒险，谁先谁后都读到同一份未被改写的源数据；删除 `TensorMove` 后源内存的存活期已由 `Source -> successor` 数据边推算，补控制边对正确性零贡献，反而会收窄调度并发，因此不补边。
- 对纯读 sibling + 覆写后继，补 `sibling -> successor` 保证 sibling 先完成对源内存的读取，再允许后继覆写删除后的源内存。
- 对覆写 sibling，Pass 不主动补 `successor -> sibling`，因为这会假设原图语义是“后继读旧值、旁路后写”；若真实语义相反，主动补边会改变计算结果。
- 对后继输出复用源输入且 sibling 覆写的场景，即使已有 `successor -> sibling` 控制边也保留，因为控制边只能保证后继节点本身先执行，不能保证后继下游生命周期结束。

4. 输出

- 可删除：将需要新增的控制边登记到 `ctx.pending_control_edges`，待所有规则通过后统一落图。
- 不可删除：返回 false，保留 `TensorMove`。

### 功能需求5：成环防护与失败回滚

1. 介绍

主动新增控制边前必须保证不会破坏 DAG。补边或删除失败时，必须回滚本轮已经新增的控制边，避免在图中遗留非必要控制依赖。

自环风险示例：同一节点既是 sibling 又是 `TensorMove` 后继，若补 `ConsumerB -> ConsumerB` 会形成自环，因此必须保留 `TensorMove`。

```mermaid
graph LR
    S[Source.out0] --> B[ConsumerB.in0]
    S --> TM[TensorMove]
    TM --> B2[ConsumerB.in1]
    B --> NO[NetOutput]
```

反向可达风险示例：`successor` 覆写源内存需要补 `sibling -> successor` 保序，但 `successor` 已经通过数据或控制路径到达 sibling，再补 `sibling -> successor` 会闭合成环（仅在需要补边、即后继覆写源内存时才触发此检查）。

```mermaid
graph LR
    S[Source.out0] --> TM[TensorMove]
    TM --> Succ[Successor writer]
    Succ --> X[Middle]
    X --> Sib[Sibling reader]
    S --> Sib
    Sib -.would add ctrl.-> Succ
```

2. 输入

| 输入 | 来源 | 有效范围 |
|------|------|----------|
| 待新增控制边 `(from, to)` | `AddPendingControlEdge` | 节点非空 |
| 当前图数据/控制可达关系 | `GetOutAllNodes` | 当前 ComputeGraph 内 |
| 已成功落图控制边 | `ApplyPendingControlEdges` | 0..N 条 |

3. 处理

- 登记前调用 `WouldCreateControlCycle(from, to)`。
- 若 `from == to`，新增边会形成自环，保留 `TensorMove`。
- 若当前图中 `to` 已通过数据边或控制边可达 `from`，新增 `from -> to` 会闭合成环，保留 `TensorMove`。
- 所有删除规则都通过后，`ApplyPendingControlEdges` 统一落地 pending 控制边。
- 若控制锚点为空或 `GraphUtils::AddEdge` 失败，回滚已新增边并保留 `TensorMove`。
- 若 `IsolateAndDeleteNode` 失败，回滚本轮新增控制边并返回错误。

相关实现：

- 成环检查：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:460`、`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:496`
- pending 登记：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:509`
- 控制边落地：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:857`
- 回滚：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:823`
- 删除入口：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:892`

4. 输出

- 成功：新增必要控制边，删除 `TensorMove`，记录删除日志。
- 失败但可保守处理：回滚新增控制边，返回 `SUCCESS`，图保持可继续编译。
- 删除函数返回错误：回滚新增控制边，并将错误码返回上层。

## 非功能需求

### 可维护性

- 多引用逻辑拆分为 `CollectSiblingConsumers`、`IsSiblingConsumerDeletable`、`WillNodeOverwriteSourceMemory`、`CheckSiblingAgainstSuccessors`、`TryHandleBasicMultiRefBranch` 等小函数，避免把所有判断堆叠在 `Run` 中。
- 所有新增控制边先存入 `pending_control_edges`，只有规则全部通过后才落图，降低中间状态复杂度。
- 规则失败均采用“保留 `TensorMove`”策略，便于问题定位和回滚。

### 可测试性

- UT 覆盖基础纯读旁路、多旁路、间接 RefOp 链拒绝、自环拒绝、反向可达拒绝、inplace 拒绝、后继输出复用拒绝、atomic 独立输出放行等场景。
- ST 覆盖基础端到端拓扑、MLA dump/KV-cache 类真实拓扑、inplace 有/无外部保序、atomic 分支、双写拒绝等场景。
- 控制边是否新增、`TensorMove` 是否删除均可通过图结构断言验证。

### 可移植性

该特性仅使用 GE 图结构、Anchor、OpDesc 属性和 Pass 基础设施，不依赖芯片型号、OS 特性或 runtime 设备接口。符合 GE onetrack 不区分芯片的平台化要求。

### 可靠性

- 默认保守：任一结构证明失败、属性异常、成环风险或补边失败均保留 `TensorMove`。
- 新增控制边落图失败不会导致编译失败，而是回退为不优化该节点。
- `IsolateAndDeleteNode` 失败会按原错误码返回，避免静默吞掉真实图变换错误。

### 平台化要求

该特性不调用 RTS/driver/HCCL 接口，不涉及底层接口在不同平台下的支持差异。所有逻辑发生在编译期图结构层，对芯片类型透明。

### 特性交叉分析

已按 `docs/guidelines/cross_feature_check.md` 逐项评估：

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | Pass 在编译期删除冗余 `TensorMove`，影响静态图后续内存规划和任务生成；新增控制边会被拓扑排序和内存规划吸收。 |
| 动态 Shape | 适用 | 动态 Shape 图同样会经过 GE 编译优化；本特性不依赖静态 shape 数值，不新增 runtime 动态内存接口。 |
| 动态 Shape 静态子图（图拆分） | 适用 | Pass 支持 `PartitionedCall`/子图路径回溯；但多引用新增控制边仅限同一 `ComputeGraph`，跨图 sibling 不放行，不修改 `DavinciModelCreate` 输入。 |
| 离线场景（atc 编译） | 适用 | 影响 atc 编译期图拓扑和最终 OM 中是否包含部分 `TensorMove` task；不修改 OM 文件格式和序列化字段。 |
| 在线场景（框架适配） | 适用 | 在线编译同样执行该 Pass；不改变 Adapter 交互接口，只减少符合条件的图内拷贝节点。 |

关键特性约束检查：

- 已加载 `docs/architecture/constraints/memory-constraints.md`。该特性在 Build/内存复用前完成图结构修改，未违反“内存复用处理阶段禁止改图”约束。
- 已加载 `docs/architecture/modules/compiler/compiler.md`。该特性保持在 GE 编译优化 Pass 体系内，不改变编译阶段职责边界。
- 已加载 `docs/architecture/features/tensormove_delete.md`。该设计是原 TensorMove 消除特性的增量扩展，未引入新的用户入口。

## 性能

### 模型编译时长

该特性新增的编译期开销来自以下路径：

- 仅当路径输出锚点存在多消费者时触发 `TryHandleBasicMultiRefBranch`。
- 对每个 sibling 与每个 `TensorMove` 后继组合做常数级属性判断。
- 对主动新增的 `sibling -> successor` 控制边做一次 BFS 成环检查，遍历范围为当前图从 `successor` 可达的后继集合。

影响评估：

- `OptimizeTensorMove` 本身在 `PreRunAfterOptimizeSubGraph` 中执行，属于 optimizeStage2/build 前关键路径。
- 常规单通路 `TensorMove` 不进入多引用复杂逻辑，性能影响很小。
- MLA/KV-cache 等多分支模型会增加局部成环检查开销，但可换取删除多个 `TensorMove` 后的执行期收益。
- 不引入全图预处理索引或缓存结构，避免常驻编译内存上涨。

### OM大小和加载占用内存

- 删除符合条件的 `TensorMove` 后，OM 中相关 memcpy task 数量减少或保持不变。
- 新增控制边只影响图调度依赖，不新增模型权重、常量数据或 runtime 大对象。
- OM 格式不变，加载侧无新增内存占用字段。

### 执行性能

- 正向收益：减少冗余 `TensorMove` 对应的设备 memcpy，降低带宽占用和执行耗时。
- 潜在代价：新增控制边可能降低部分分支并发度；设计仅在“纯读 sibling + 覆写后继”这类必须保序的场景补边，且补边方向用于保护共享源内存读写顺序。
- 对纯读 + 纯读场景，删除 `TensorMove` 后不再补控制边，既消除冗余拷贝又不收窄调度自由度。该场景已通过 UT/ST 验证图结构（删除且无控制边）正确性。
- 对无法证明收益或安全性的写冲突场景，保留 `TensorMove`，不引入执行期风险。

## 接口设计

### 新增/修改接口描述

本特性不新增或修改对外 API、C API、Python API、配置项、环境变量、OM 字段或 runtime 接口。内部仅修改 `TensorMoveDeletePass` 的判定逻辑和局部辅助函数。

内部涉及的数据结构变化：

| 数据结构/函数 | 变更 | 位置 |
|---------------|------|------|
| `TensorMoveDeleteContext` | 新增 `pending_control_edges`，记录待落地控制边 | `compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:28` |
| `TryHandleBasicMultiRefBranch` | 新增多消费者场景主判定入口 | `compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:634` |
| `ApplyPendingControlEdges` | 新增 pending 控制边统一落地逻辑 | `compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc:857` |

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
| ------------ | ------------------------------------------------------------ | :----------- |
| **接口说明** | 接口是否需要评审，评审需关注接口兼容和接口约束（模块间可选，组件间必选） | 不涉及，对外接口不变 |
| **接口说明** | 是否需要补充资料说明 | 涉及，本文档补充内部设计说明 |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等的说明 | 不涉及，无新增接口原型 |
| **接口兼容** | 接口行为兼容性，修改前后行为是否发生变化，是否要通知相关组件 | 不涉及接口；图优化行为增强，对用户透明 |
| **接口兼容** | 接口有无兼容性，新接口在老版本上是否能正常工作，涉及本组件和外组件新增接口 | 不涉及，无新增接口 |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | 不涉及外部调用时序；内部 Pass 顺序保持不变 |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | 不涉及 |
| **接口约束** | 是否需要设计单独的测试用例 | 不涉及接口测试；需要 UT/ST 覆盖图优化行为 |

## 软件设计

### 关键数据结构

```cpp
struct TensorMoveDeleteContext {
  NodePtr tensor_move;
  std::vector<std::pair<NodePtr, OutDataAnchorPtr>> path_to_source_node;
  std::vector<std::pair<NodePtr, NodePtr>> pending_control_edges;
};
```

字段说明：

- `tensor_move`：当前待判定的 `TensorMove`。
- `path_to_source_node`：从当前 `TensorMove` 输入向真实源节点回溯得到的路径。
- `pending_control_edges`：规则阶段登记的待新增控制边，只有所有删除规则通过后才统一落图。

### 关键技术/算法

#### 1. 多引用角色切分

`CollectSiblingConsumers` 将同一个源输出的消费者分为：

- 当前待删除的 `TensorMove` 直接消费者。
- 除 `TensorMove` 外的 sibling 输入锚点集合。

只有“`TensorMove` 是直接消费者 + sibling 非空”才进入优化。该限制避免把 `Source -> RefOp -> TensorMove` 间接链误判为可控生命周期。

#### 2. 旁路结构硬约束

`sibling` 必须满足同图、非特殊类型、无输出复用输入。该规则把生命周期无法由单条控制边覆盖的场景排除在外。

#### 3. 覆写源内存判定

`WillNodeOverwriteSourceMemory` 统一检测 inplace 和 atomic 两类写回：

```mermaid
flowchart TD
    A[Node + source_input_idx] --> B{输出 desc 标记 inplace 到该输入?}
    B -- 是 --> W[覆写源内存]
    B -- 否 --> C{存在 atomic 输出属性?}
    C -- 否 --> R[纯读]
    C -- 是 --> D{atomic 输出是否复用该输入?}
    D -- 是 --> W
    D -- 否 --> R
    D -- 属性异常 --> W
```

#### 4. 控制边策略

```mermaid
flowchart TD
    A[Sibling 与 TM successor 共享源内存] --> B{Sibling 覆写源内存?}
    B -- 否 --> N{successor 覆写源内存?}
    N -- 否 --> P[纯读+纯读，不补控制边，允许删除]
    N -- 是 --> C{新增 sibling -> successor 会成环?}
    C -- 是 --> K[保留 TensorMove]
    C -- 否 --> D[登记 sibling -> successor]
    B -- 是 --> E{successor 输出复用源输入?}
    E -- 是 --> K
    E -- 否 --> F{successor 覆写源内存?}
    F -- 是 --> K
    F -- 否 --> G{已有 successor -> sibling 直接控制边?}
    G -- 是 --> H[不新增边，允许删除]
    G -- 否 --> K
```

#### 5. 成环检查

`WouldCreateControlCycle(from, to)` 通过“当前图中 `to` 是否已可达 `from`”判断新增 `from -> to` 是否会成环。可达性使用 `GetOutAllNodes()`，覆盖数据边和控制边。

### 流程设计

```mermaid
flowchart TD
    A[TensorMoveDeletePass::Run] --> B{节点是 TensorMove 且无保留属性?}
    B -- 否 --> Z[SUCCESS 不修改]
    B -- 是 --> C[TraceRealSourceNode]
    C --> D[CheckPathToSourceNodeValid]
    D -- 失败 --> Z
    D -- 通过 --> E[CheckSourceNodeReuse]
    E -- 失败 --> Z
    E -- 通过 --> F[CheckSinglePath]
    F --> G{路径上有单输出多引用?}
    G -- 否 --> I[ApplyPendingControlEdges 空操作]
    G -- 是 --> H[TryHandleBasicMultiRefBranch]
    H -- 失败 --> Z
    H -- 通过 --> I[ApplyPendingControlEdges]
    I -- 失败 --> R[回滚新增控制边并保留]
    I -- 成功 --> J[IsolateAndDeleteNode]
    J -- 失败 --> R2[回滚新增控制边并返回错误]
    J -- 成功 --> S[删除 TensorMove]
```

### 对子模块的修改

本特性只修改编译优化子模块内的 `TensorMoveDeletePass`：

- 文件：`compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc`
- 影响范围：GE 编译阶段的标准优化 Pass。
- 不修改 runtime、parser、graph_metadef 公共接口、内存分配器、模型序列化模块。

如需同步模块级设计文档，建议更新 `docs/architecture/features/tensormove_delete.md` 中关于上游 `TensorMove` 回溯和多引用删除规则的描述，确保与当前实现一致。

### 错误处理

#### 系统错误

- `TraceRealSourceNode` 中锚点、子图映射、`NetOutput` parent index 等基础图结构异常会通过 `GE_ASSERT_*` 返回失败。
- `ApplyPendingControlEdges` 遇到控制锚点为空或 `AddEdge` 失败，回滚已新增控制边，并返回 `SUCCESS` 给上层继续编译，相当于放弃本次优化。
- `IsolateAndDeleteNode` 失败时，回滚已新增控制边，并用 `GELOGE` 记录错误，将错误码透传给上层。

#### 接口错误

不涉及外部接口错误码。内部错误处理沿用 GE Pass 现有 `Status`、`GELOG*`、`GE_ASSERT_*` 机制。

## 安全检查

### 编码军规

本特性遵循现有 GE C++ 编码风格和 Pass 开发模式：

- 不新增裸资源生命周期管理。
- 不新增线程、异步任务、全局可变状态或静态缓存。
- 不处理用户输入字符串，不涉及命令执行、文件路径拼接、网络访问或权限校验。
- 图结构修改失败时不静默继续删除，确保不产生不完整控制依赖。

### 编码检查项

| **检查项** | **检查项说明** | **是否涉及** |
| -------------------------------------------------- | ------------------------------------------------------------ | ------------ |
| **是否涉及资源生命周期管理（如线程池、内存池等）** | 资源生命周期过长可能导致资源不足、响应变慢、系统崩溃等严重系统稳定性和可靠性问题。明确资源的生命周期（进程级/Session级/Graph级等）可以帮助我们更好地控制资源的使用，确保资源的有效利用和及时释放。对于使用生命周期较长的资源，需要上代码设计会议评审或考虑其他技术手段。 | 不涉及，不新增线程池/内存池/句柄资源 |
| **是否创建新线程** | 1）新创建的线程需要拷贝ThreadLocalContext、ErrorContext等上下文信息。性能场景作为特例单独分析，如果不用可以不拷贝。 2）新创建线程需要设置线程名称。 | 不涉及 |

补充安全检查：

| 检查项 | 是否涉及 | 说明 |
|--------|----------|------|
| 内存越界 | 不涉及 | 不直接访问 Tensor 数据内容，只读写图结构和属性。 |
| 悬空引用 | 低风险 | pending 控制边使用 `NodePtr` 持有节点；落边发生在删除当前 `TensorMove` 前。 |
| 图成环 | 涉及 | 通过 `WouldCreateControlCycle` 拦截自环和反向可达成环。 |
| 静默失败 | 已规避 | 补边失败保留 `TensorMove`，删除失败返回错误。 |

## 兼容性检查

- 老 OM 在新版本下执行：本特性发生在新模型编译期，不改变旧 OM 加载和执行路径。
- 新 OM 在老版本下执行：不新增 OM 字段，理论上不引入格式兼容问题；但新版本编译出的 OM 可能缺少旧版本会保留的部分 `TensorMove` task，这是优化结果差异，不是格式差异。
- 对外 API：无变化。
- 配置项：复用原 `TensorMoveDeletePass` 和 O3 优化机制，无新增配置。
- 行为兼容：满足安全证明的图会删除更多 `TensorMove`，性能和调度依赖可能变化；不满足证明的图保持原行为。

## DT设计

### 测试边界

- 测试入口：`TensorMoveDeletePass` 通过 `GEPass` 运行，UT/ST 直接构造 `ComputeGraph` 并执行 Pass。
- 测试出口：检查 `TensorMove` 节点是否删除、源节点是否直连原 `TensorMove` 后继、必要控制边是否存在、不应新增的控制边是否不存在。
- 打桩模块：使用 UT/ST 图构造工具设置节点类型、数据边、控制边、`INPLACE_SUPPORT_INPUT_INDEX`、`ATOMIC_ATTR_OUTPUT_INDEX`、Ref 输出属性等。

### 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
| ------------ | -------------- | ------------ | ------------ |
| **功能** | 纯读旁路+纯读后继删除且不补控制边 | 构造 `Relu -> Add` 与 `Relu -> TensorMove -> NetOutput`，断言 TM 删除且无控制边 | UT、ST |
| **功能** | 纯读旁路+覆写后继删除并补 `sibling -> successor` 控制边 | 构造 `Relu -> Add` 与 `Relu -> TensorMove -> Succ(inplace)`，断言 TM 删除且控制边存在 | UT |
| **功能** | 多个纯读旁路+纯读后继删除且均不补控制边 | 构造两个 sibling，断言无控制边 | UT、ST |
| **功能** | 中间计算节点分叉场景删除（后继覆写补边） | 构造 `ScatterNDUpdate0` 分叉到旁路和 `TensorMove1`、后继 `ScatterNDUpdate1` inplace，断言删除并补边 | UT、ST |
| **功能** | 间接 RefOp 链拒绝 | 构造 `Source -> RefOp -> TensorMove`，断言保留 TM | UT |
| **功能** | sibling 为后继导致自环拒绝 | 构造同一节点同时消费源输出和 TM 输出，断言保留 TM 且无自控制边 | UT |
| **功能** | 后继覆写且已可达 sibling 导致成环拒绝 | 构造 `successor(inplace) -> sibling` 数据路径，断言保留 TM | UT |
| **功能** | inplace 旁路无外部保序拒绝 | 设置 sibling inplace 输出，断言 TM 保留 | UT、ST |
| **功能** | inplace 旁路有外部 reader-before-writer 控制边放行 | 预置 `successor -> sibling` 控制边，断言 TM 删除且原控制边保留 | ST |
| **功能** | sibling 和后继均覆写源内存拒绝 | 两侧均设置 inplace，断言 TM 保留 | ST |
| **功能** | atomic 独立输出不误判覆写 | 设置 atomic 输出但不复用输入，断言 TM 删除 | UT、ST |
| **性能** | 多分支模型删除更多 TM | 使用 MLA dump/KV-cache 类拓扑，统计 TM 数量减少 | ST |
| **精度** | 删除后读写顺序不变 | 对写冲突场景保留 TM；对放行场景通过控制边验证顺序 | ST/模型回归 |
| **兼容性** | Data 源复用配置仍生效 | 覆盖 `ge.exec.outputReuseInputMemIndexes` / `ge.exec.inputReuseMemIndexes` 原有路径 | UT |
| **特性交叉** | 子图/PartitionedCall 路径 | 构造嵌套子图回溯场景，验证跨子图路径不破坏 | UT |

已有代表用例：

- `TensorMoveFromComputeNode_WithBasicMultiRefBranch_DeletedWithoutControlEdge`：`tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc`（纯读+纯读，删除且无控制边）
- `TensorMoveFromComputeNode_SuccessorOverwritesSource_DeletedAndAddControlEdge`：`tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc`（纯读旁路+inplace 后继，删除并补边）
- `TensorMoveBehindRefConsumer_WithBasicMultiRefBranch_Kept`：`tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc`
- `TensorMoveFromComputeNode_SiblingEqualsSuccessor_Kept`：`tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc`
- `TensorMoveFromComputeNode_SuccessorReachesSiblingViaDataPath_Kept`：`tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc`（后继 inplace，反向可达成环拒绝）
- `TensorMoveFromIntermediateSource_WithScatterBranch_DeletedAndAddControlEdge`：`tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc`（后继 ScatterNDUpdate inplace，删除并补边）
- `TensorMove_InplaceBranchWithExistingReaderCtrl_Deleted`：`tests/ge/st/testcase/test_tensor_move.cc`
- `TensorMove_InplaceBranchWithoutReaderCtrl_Kept`：`tests/ge/st/testcase/test_tensor_move.cc`
- `TensorMove_BothTmSuccAndSiblingOverwriteSource_Kept`：`tests/ge/st/testcase/test_tensor_move.cc`

### 测试框架设计

当前 UT/ST 框架满足本特性测试要求，不需要新增测试框架类。现有图构造工具可完成节点、数据边、控制边和属性注入；现有 `GEPass` 运行方式可直接验证 `TensorMoveDeletePass` 的图变换结果。

## 验收标准

- [ ] 基础纯读单输出多引用场景中，符合条件的 `TensorMove` 被删除；后继纯读时不补控制边，后继覆写源内存时补 sibling 到后继的控制边。
- [ ] 多 sibling 场景中，每个需要保序（后继覆写源内存）的 sibling 均补充控制边，重复边不会重复添加。
- [ ] 间接 RefOp 链、跨图、`NetOutput`、控制流、输出复用输入等不支持场景均保留 `TensorMove`。
- [ ] inplace/atomic 覆写源内存场景按决策矩阵处理，无外部保序不删除，双写不删除。
- [ ] 自环和反向可达成环场景保留 `TensorMove`，不新增非法控制边。
- [ ] 补边失败时回滚新增边并保留 `TensorMove`；删除失败时回滚新增边并返回错误。
- [ ] UT/ST 覆盖上述正反向场景并通过。
- [ ] 不新增对外接口、OM 字段、runtime 接口或平台差异逻辑。

# 设计文档检查结果

- [x] 已读取并按 `docs/guidelines/design_document_template.md` 覆盖模板章节。
- [x] 跨特性交叉影响：已按 `docs/guidelines/cross_feature_check.md` 逐项分析静态 Shape、动态 Shape、动态 Shape 静态子图、离线和在线场景。
- [x] 关键特性设计原则：已加载 `docs/architecture/features/tensormove_delete.md`、`docs/architecture/modules/compiler/compiler.md`、`docs/architecture/constraints/memory-constraints.md`，方案与现有编译优化阶段和内存约束兼容。
- [x] 风险边界：已明确不支持间接多引用链、跨图控制边、兄弟 `TensorMove`、`NetOutput`、控制流和输出复用输入传播场景。
- [x] 验证设计：已列出 UT/ST 覆盖点和代表用例路径。
