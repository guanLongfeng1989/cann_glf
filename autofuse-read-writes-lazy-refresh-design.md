# 简介

## 目的

本文描述 GE 自动融合求解器中 `FusingNode::read_writes_` 临时缓存的懒刷新优化方案。读者包括 GE 编译器维护者、自动融合开发者、代码检视人员和性能问题定位人员。文档说明本次修改做了什么、影响了哪些流程、如何规避缓存更新不及时风险，以及当前验证结果。

## 范围

本文覆盖 `compiler/graph/optimize/autofuse/autofuse/can_fuse/` 内自动融合求解阶段的缓存刷新策略，不覆盖后端 `AscBackendFusionDecider` 的子图 merge、axis 反推补轴、代码生成、运行时执行和 OM 序列化格式。

# 总体概述

## 软件概述

### 项目介绍

GE 自动融合在编译优化阶段对可融合算子进行候选生成、可融合性判断、融合排序和实际融合。`FusionStrategySolver` 使用 `FusingNode` 保存融合求解过程中的临时状态，包括拓扑范围、祖先集合、原始节点数和读写内存集合。

### 产品环境介绍

本优化位于编译器图优化阶段，只影响编译时自动融合求解器内部临时缓存。其输入是 lowering/fallback 后的 `ComputeGraph`，输出仍是融合后的 `ComputeGraph`。不新增外部接口，不修改 runtime/v1、runtime/v2、模型加载、执行态任务和序列化数据结构。

## 软件功能

本方案实现以下能力：

- 融合后不再立即刷新所有输出 peer 的 `read_writes_`。
- 对受影响 peer 仅标记 `read_writes_dirty_`。
- 在候选分组和融合收益评分读取 `read_writes_` 前按需刷新。
- 收口读取接口，禁止外部绕过刷新直接访问裸缓存。

## 设计约束

- 不改变自动融合合法性判断语义。
- 不改变后端融合、axis 映射、反推补轴和图结构修改逻辑。
- 不新增跨模块公共接口。
- 缓存刷新失败时采用保守策略，返回零融合收益或中止当前流程，避免错误融合。
- 仍需满足 64 节点融合上限约束。

## 假设和依赖关系

- `read_writes_` 是 `FusionStrategySolver` 内部临时缓存，不是持久化图属性。
- 当前 `read_writes_` 只用于候选分组和 `ScoreFusionMemory()` 评分。
- 融合后输出 peer 的连接关系可能变化，因此 peer 缓存必须在下一次读取前刷新。

# 特性1需求分析&设计

## 整体介绍

1000 个同源 fan-out `Relu` 场景在默认 64 融合上限下，原始融合阶段耗时约 42.94 分钟。函数级 profile 显示主要耗时不是后端真实子图 merge，而是 `FusingNode::Fuse()` 中对输出 peer 反复调用 `UpdateReadsAndWrites()`。该调用在 1000 fan-out 场景中累计约 514300 次，耗时约 34.49 分钟。

本方案将“融合后立即刷新输出 peer 读写集合”改为“融合后标记 dirty，读取前按需刷新”。这样减少同一轮融合链中对相同 peer 的重复读写集合计算，同时保持所有实际决策读取到最新缓存。

## 功能需求

### 功能需求1：read_writes 懒刷新

1. 介绍

`FusingNode::read_writes_` 用于候选分组和融合收益评分。融合后若输出 peer 受影响，旧实现立即刷新 peer 的读写集合；新实现仅标记 dirty，在下一次读取前刷新。

2. 输入

- 输入来源：`FusionStrategySolver` 当前求解轮次中的 `FusingNode`。
- 数量：每个参与自动融合的 `AscBackend` 或 `FusedAscBackend` 节点对应一个 `FusingNode`。
- 有效范围：已初始化且参与自动融合求解的节点。

3. 处理

- `FusingNode` 构造时 `read_writes_dirty_` 初始化为 `true`。
- `Init()` 调用 `EnsureReadWritesUpdated()` 完成首次刷新。
- `UpdateReadsAndWrites()` 刷新成功后将 dirty 置为 `false`。
- `Fuse()` 更新输出 peer 的 ancestor 后调用 `MarkReadWritesDirty()`，不立即刷新 peer 的读写集合。
- `GetUpdatedReadWrites()` 作为唯一对外读接口，内部先调用 `EnsureReadWritesUpdated()`，成功后返回缓存指针。
- `ScoreFusionMemory()` 和 `GetPossibleFusions()` 均通过 `GetUpdatedReadWrites()` 读取缓存。

4. 输出

- 输出仍为融合后的 `ComputeGraph`。
- 不新增图属性，不新增日志，不改变 OM 产物。
- 如果刷新失败，`ScoreFusionMemory()` 返回零收益，避免基于无效缓存进行融合。

## 非功能需求

### 可维护性

`GetReadWrites()` 被移入 `private`，只允许 `FusingNode` 内部实现访问裸缓存；外部只能通过 `GetUpdatedReadWrites()` 获取已刷新缓存，降低后续开发忘记刷新导致的风险。

### 可测试性

通过现有 `LoweringAndCanfuseUT.ReluFanoutWithControlEdgesCompileTime` 验证功能和性能。该用例构造同源 fan-out 图，并在 `FusionStrategySolver::Fuse()` 前后记录阶段耗时。

### 可移植性

本方案仅使用 C++ 类成员和现有 GE 状态码，不依赖芯片、OS、编译器扩展或运行时接口。

### 可靠性

刷新失败时不使用旧缓存继续决策。候选分组路径使用 `GE_ASSERT_NOTNULL(read_writes)` 保护，评分路径返回零收益，整体保持保守行为。

### 平台化要求

不涉及芯片区分，不调用 RTS 或平台特定底层接口。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 自动融合在编译期处理静态 shape 图时会使用该求解器；方案只改变临时缓存刷新时机，不影响模型执行。 |
| 动态 Shape | 适用 | 动态 shape lowering 后若进入自动融合，同样使用该缓存；不修改 shape 表达式、tiling、runtime/v2 流程。 |
| 动态 Shape 静态子图（图拆分） | 不适用 | 不修改图拆分边界、DavinciModel 创建接口或 v2 到 v1 数据传递。 |
| 离线场景（atc 编译） | 适用 | 影响 atc 编译时自动融合耗时，不修改 OM 格式和序列化字段。 |
| 在线场景（框架适配） | 适用 | 在线编译若走同一自动融合流程可受益；不修改前端 Adapter 接口。 |

## 性能

### 模型编译时长

1000 fan-out `Relu` 场景实测：

| 方案 | fuse_ms | total_ms | 说明 |
|------|---------|----------|------|
| 默认 64 上限基线 | 2574356 | 2576536 | 约 42.94 分钟。 |
| 临时直接删除 peer 刷新 | 465352 | 467514 | 约 7.79 分钟，风险较高，仅作上界参考。 |
| 本方案：dirty/lazy + 接口收口 | 761246 | 763389 | 约 12.72 分钟，提速约 3.38 倍。 |

100 fan-out `Relu` 门禁用例实测：`fuse_ms=4778 ms`，`total_ms=4969 ms`，用例通过。

### OM大小和加载占用内存

不修改 OM 结构和模型序列化字段。`FusingNode` 新增一个 `bool` 成员，仅在编译期求解器临时对象中存在，对 OM 大小和加载内存无影响。

### 执行性能

不修改执行图运行时语义，不影响执行态 kernel、task、stream、runtime 调度。

## 接口设计

### 新增/修改接口描述

修改 `FusingNode` 内部接口：

- 新增 `EnsureReadWritesUpdated() const`：确保临时读写集合已刷新。
- 新增 `GetUpdatedReadWrites() const`：对外读取入口，返回已刷新缓存。
- 新增 `MarkReadWritesDirty()`：融合后标记输出 peer 缓存失效。
- 将原裸读 `GetReadWrites()` 移入 `private`。

这些接口仅在 `FusionStrategySolver` 内部使用，不是跨组件公共接口。

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 是否需要评审 | 不涉及跨组件接口；仅 solver 内部类接口。 |
| 接口说明 | 是否需要补充资料说明 | 已在本文和 `compiler.md` 补充说明。 |
| 接口兼容 | 行为是否变化 | 对外编译结果语义不变，内部缓存刷新时机变化。 |
| 接口兼容 | 新接口在老版本上是否能正常工作 | 不涉及外部版本兼容。 |
| 接口约束 | 不满足约束是否清晰报错 | 刷新失败走 GE_ASSERT 或返回零收益。 |
| 接口约束 | 是否需要设计单独测试用例 | 复用 fan-out 性能/功能 UT。 |

## 软件设计

### 关键数据结构

`FusingNode` 新增：

- `mutable bool read_writes_dirty_ = true`：标识 `read_writes_` 是否需要刷新。
- `mutable std::set<MemoryBuffer> read_writes_`：允许 const 读取入口执行懒刷新。

### 关键技术/算法

懒刷新流程：

1. 初始化阶段，`Init()` 调用 `EnsureReadWritesUpdated()`。
2. 融合成功后，新融合节点自身仍立即 `UpdateReadsAndWrites()`，因为当前融合节点后续会立即参与同轮决策。
3. 对输出 peer 只标记 dirty，避免重复刷新。
4. 候选分组和评分读取前通过 `GetUpdatedReadWrites()` 触发刷新。
5. 裸 `GetReadWrites()` 私有化，防止新增代码绕过刷新。

### 流程设计

旧流程：

```text
Fuse(node1, node2)
  -> 更新融合节点 read_writes_
  -> 遍历输出 peer
  -> 更新 peer ancestors
  -> 立即 UpdateReadsAndWrites(peer)
```

新流程：

```text
Fuse(node1, node2)
  -> 更新融合节点 read_writes_
  -> 遍历输出 peer
  -> 更新 peer ancestors
  -> MarkReadWritesDirty(peer)

GetPossibleFusions / ScoreFusionMemory
  -> GetUpdatedReadWrites()
  -> dirty 时刷新 read_writes_
```

### 对子模块的修改

- `fusion_strategy_solver.h`：收口 `read_writes_` 访问接口，新增 dirty/lazy 相关方法。
- `fusion_strategy_solver.cpp`：实现 dirty/lazy 刷新，替换候选分组和评分读取路径。
- `docs/architecture/modules/compiler/compiler.md`：补充自动融合临时缓存懒刷新说明。

### 错误处理

#### 系统错误

内存分配失败或图结构异常仍通过既有 `GE_ASSERT_SUCCESS`、`GE_ASSERT_NOTNULL` 处理。

#### 接口错误

不新增外部错误码。`GetUpdatedReadWrites()` 返回 `nullptr` 表示刷新失败，调用方按保守策略处理。

## 安全检查

### 编码军规

不新增线程、不新增全局可变状态、不新增资源生命周期管理对象。不涉及裸指针所有权转移。

### 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| 是否涉及资源生命周期管理 | 仅新增编译期临时对象成员，不涉及资源生命周期。 | 否 |
| 是否创建新线程 | 不创建线程。 | 否 |
| 是否涉及内存安全 | 返回内部缓存指针，生命周期绑定 `FusingNode`；调用点同步使用，不跨作用域保存。 | 低风险 |

## 兼容性检查

不修改 OM 格式，不影响老 OM 在新版本执行，也不影响新 OM 在老版本执行。该修改只影响编译期融合求解效率和内部决策缓存刷新时机。

## DT设计

### 测试边界

- 测试入口：`FusionStrategySolver::Fuse()`。
- 测试出口：`LoweringAndCanfuseUT.ReluFanoutWithControlEdgesCompileTime` 的返回状态和耗时输出。
- 打桩模块：无新增打桩。

### 测试设计

| 用例 | 场景 | 期望 |
|------|------|------|
| 100 fan-out Relu | 常规门禁规模 | 用例通过，融合流程成功。 |
| 1000 fan-out Relu | 大 fan-out 性能验证 | 用例通过，编译耗时较基线显著下降。 |

### 测试结果

- 编译命令：`make -C /tmp/opencode/ge_fanout_pr/build autofusion_ut -j20`
- 编译结果：`[100%] Built target autofusion_ut`
- 100 fan-out：`fuse_ms=4778 ms`，`total_ms=4969 ms`，`[ PASSED ] 1 test`
- 1000 fan-out：`fuse_ms=761246 ms`，`total_ms=763389 ms`，`[ PASSED ] 1 test`

## 设计文档检查结果

- [x] 跨特性交叉影响：已按 `cross_feature_check.md` 分析静态 shape、动态 shape、动态 shape 静态子图、离线场景和在线场景；本方案只改变编译期自动融合求解器临时缓存，不影响 runtime/v1/v2、图拆分边界、OM 序列化和执行态任务。
- [x] 关键特性设计原则：已加载 `docs/architecture/modules/compiler/compiler.md`，方案保持自动融合位于编译优化阶段，遵循现有 `FusionStrategySolver` 和 `AscBackendFusionDecider` 分层，不突破后端融合、axis 处理和模型构建约束。
- [x] 模板覆盖：已覆盖目的、范围、总体概述、需求分析、非功能、性能、接口、软件设计、安全、兼容性和 DT 设计章节。
