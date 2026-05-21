# 静态 Shape 输入 H2D 分批并行拷贝设计

## 设计文档检查结果

- [x] 已按 `docs/guidelines/design_document_template.md` 覆盖目的、范围、需求、设计、性能、接口、兼容性、测试设计。
- [x] 已按 `docs/guidelines/cross_feature_check.md` 分析静态 Shape、动态 Shape、动态 Shape 静态子图、离线、在线场景。
- [x] 已加载并检查 `known_shape_executor.md`、`known_shape_runtime.md`、`zero_copy.md`、`stream_allocator.md`、`memory-constraints.md`、`rt2_runtime.md`，方案与现有静态执行、流分配、内存和 RT2 约束一致。

## 简介

### 目的

本文描述静态 Shape 模型输入 H2D 分批并行拷贝的需求和设计，用于外部方案评审。目标是在模型存在大量 host 输入时，减少 `DavinciModel` 执行前全量输入拷贝导致的串行耗时。

### 范围

首期仅支持静态 Shape v1 `DavinciModel` 执行流程，且仅处理 host 输入。动态 Shape 执行流程不在首期范围内，但编译期输入依赖分析需要设计为可复用模块，便于后续 RT2 lowering 或动态 Shape 静态子图消费。

## 总体概述

### 软件概述

GE 静态 Shape 执行器采用 Task Sink 模式，加载阶段预下发模型 task，执行阶段通过 `rtModelExecute` 触发设备侧任务链。当前 `DavinciModel::NnExecute` 在 `rtModelExecute` 前先调用 `CopyModelData` 完成输入 H2D，导致所有非零拷贝输入串行拷贝完成后才开始计算。

### 软件功能

本特性新增编译期输入依赖分析和运行时分批 H2D 调度能力：

1. 编译期分析每个模型输入的 first consumer。
2. 按 first consumer 时序、输入大小和内存连续性生成 `InputCopyPlan`。
3. 运行时在 GE 内部 copy stream 上按 group 发起异步 H2D。
4. 模型内部在 first consumer 前等待对应 event，使后续输入拷贝可与前序计算并行。

### 设计约束

- 默认关闭，通过 option 开启。
- 不新增用户 API，不要求用户传入额外 stream。
- 执行热路径不动态创建 stream/event，不做非必要日志和内存分配。
- copy stream、event、plan 在模型加载阶段准备，随 `DavinciModel` 生命周期释放。
- 首期不支持 device 输入、zero-copy 输入、no-tiling 输入、控制流、HCCL/AICPU 依赖不明确等场景，命中时回退旧路径。
- 首期限制同一模型实例单 in-flight execute；多次异步并发执行需后续引入 event/plan slot 或 ring 机制。

### 假设和依赖关系

- 用户输入均为 host 输入，且在模型执行完成前不会释放。
- 允许修改静态 Shape 模型 task/event 结构。
- 运行时可创建 GE 内部 copy stream，并通过 event 与模型内部 compute stream 建立依赖。

## 特性需求分析与设计

### 整体介绍

当前流程：

```text
NnExecute
  -> CopyModelData
     -> CopyInputForNoZeroCopy: 全量输入 H2D
  -> rtModelExecute
  -> CopyOutputData
```

优化后流程：

```text
Load/Build:
  -> 生成 InputCopyPlan
  -> 为 wait point 分配 event
  -> 在模型 task 中 first consumer 前插 EventWait
  -> DavinciModel 创建内部 copy stream

Execute:
  -> 刷新模型参数
  -> 在 copy stream 上按 group enqueue H2D
  -> 每个 group 完成后 record event
  -> rtModelExecute
  -> compute stream 在 first consumer 前 wait event
```

`rtModelExecute` 仍是整模型触发入口。并行关系由模型执行前已排队的 copy stream H2D 和模型内部 first consumer 前的局部 wait 保证，不在 host 侧拆分或多次调用 `rtModelExecute`。

### 功能需求

#### 输入依赖分析

输入：`ComputeGraph`、模型输入 index 到 Data/RefData 节点的映射、节点拓扑、节点 stream id。

处理：

1. 从每个模型输入节点的输出 anchor 向后遍历。
2. 跳过纯透传、无 task 或不真正消费数据的节点。
3. 找到每条 compute stream 上首个真实消费该输入的 task。
4. 生成 `InputCopyPlan`，记录 input、目标内存 slice、copy group 和 wait point。

输出：编译产物中的 `InputCopyPlan`，以及模型 task 中新增的 wait event 信息。

#### 分批 H2D 调度

输入：运行时用户传入的 host 输入地址、`InputCopyPlan`、当前模型 active memory base。

处理：

1. 对 plan 中支持优化的输入，按 group 在内部 copy stream 上发起异步 H2D。
2. group 内小输入优先 batch/merge，大输入直接异步拷贝。
3. group 拷贝完成后 record 对应 event。
4. 未纳入 plan 或命中回退条件的输入继续走旧 H2D 路径。

输出：模型输入数据按依赖就绪，供模型内部 first consumer 消费。

#### 局部等待

输入：copy group 完成事件、first consumer wait point。

处理：

1. 在 first consumer 前插入 EventWait。
2. 同一 group 若被多个 compute stream 首次消费，需要为每个 consumer stream 使用独立 event。
3. 同一 stream 上多个 consumer 只需在最早 consumer 前 wait 一次，后续由 stream 顺序保证。

输出：compute stream 在使用输入前等待对应 H2D 完成。

### 非功能需求

#### 可维护性

输入依赖分析实现为独立编译期模块，不绑定 v1 runtime 细节。v1 静态执行和后续 RT2 lowering 通过同一个 plan 数据结构消费。

#### 可测试性

analyzer、plan 序列化、runtime H2D 调度、event wait 插入分别测试。性能收益通过 msprof timeline 验证 H2D 与 compute overlap。

#### 可移植性

不按芯片类型分支。若 RTS/ACL 接口能力存在平台差异，通过能力检测或回退旧路径处理。

#### 可靠性

stream/event 创建失败、plan 缺失、unsupported 输入、H2D enqueue 失败均有明确错误处理或回退策略。异步执行要求输入生命周期覆盖模型执行全过程。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
| --- | --- | --- |
| 静态 Shape | 适用 | 首期主场景，影响 v1 `DavinciModel` 输入 H2D 和模型内部 event wait。 |
| 动态 Shape | 不适用 | 首期不改 runtime/v2 执行，仅要求编译期 analyzer 可复用。 |
| 动态 Shape 静态子图 | 暂不适用 | 后续若启用，需确认 `DavinciModelCreate`/`DavinciModelCreateV2` 是否传递 plan。 |
| 离线场景（atc 编译） | 适用 | option 开启后 OM 需携带 plan 和 wait event 信息。 |
| 在线场景（框架适配） | 适用 | 通过 GE option 控制，Adapter 无接口变更。 |

## 性能

### 模型编译时长

新增 analyzer 复杂度控制为 `O(V+E)`。仅 option 开启时执行，默认不影响现有编译流程。

### OM 大小和加载占用内存

option 开启时 OM 增加 `InputCopyPlan` 和 event/wait task 信息。加载阶段新增 copy stream、event 和 plan 常驻内存。默认关闭，不增加现有模型内存。

### 执行性能

收益来自后续输入 H2D 与前序 compute overlap。风险来自额外 event、copy stream 调度和 group 管理开销。需要设置启用阈值：

- 输入数量和 H2D 总量不足时不启用。
- first consumer 过早或全部输入汇聚到首个算子时不启用。
- event 数量超限或 copy group 过碎时回退或合并。

## 接口设计

### 新增/修改接口描述

不新增用户 API。新增 GE option，名称待定：

```text
ge.exec.inputH2DOverlap=1
```

内部新增：

- `InputCopyPlan`：编译期生成，运行时消费。
- `DavinciModel` 内部 copy stream 管理。
- `DavinciModel` 输入 H2D plan 调度入口，例如 `LaunchPlannedInputH2D`。

### 接口检查项

| 检查项 | 结论 |
| --- | --- |
| 是否需要接口评审 | 需要，新增 option 和 OM 内部数据。 |
| 是否影响接口兼容 | 默认关闭，不影响现有用户 API；新 OM 老 runtime 不保证支持，需版本/option 保护。 |
| 是否需要补充资料说明 | 需要说明 async 执行时输入生命周期约束。 |
| 是否需要测试用例 | 需要覆盖 option 开关、回退、同步/异步执行。 |

## 软件设计

### 关键数据结构

```cpp
struct InputCopyItem {
  uint32_t input_index;
  uint32_t allocation_id;
  uint64_t offset;
  uint64_t size;
};

struct WaitPoint {
  uint32_t stream_id;
  uint32_t consumer_op_id;
  uint32_t event_id;
};

struct InputCopyGroup {
  std::vector<InputCopyItem> inputs;
  std::vector<WaitPoint> wait_points;
};

struct InputCopyPlan {
  std::vector<InputCopyGroup> groups;
};
```

### 关键技术/算法

输入依赖分析按 Data 输出向后遍历，找到各 compute stream 的 first consumer。分组策略优先保证正确性，再基于输入大小和内存连续性优化 copy 粒度。

### 流程设计

```text
compiler:
  InputDependencyAnalyzer
    -> InputCopyPlan
    -> event/wait 插入
    -> task gen / model serialization

runtime load:
  DavinciModel 解析 InputCopyPlan
  创建 copy stream 和 events

runtime execute:
  刷新模型参数
  对 planned inputs 发异步 H2D
  record group events
  rtModelExecute
```

### 对子模块的修改

- `compiler/graph`：新增输入依赖 analyzer 和 plan 生成。
- `compiler/graph/build/stream`：复用 event id 管理，插入 first consumer wait。
- `runtime/v1/graph/load/model_manager`：`DavinciModel` 解析 plan、管理 copy stream/event、执行 planned H2D。
- `graph_metadef/proto` 或等效模型序列化结构：新增 plan 数据。

### 错误处理

#### 系统错误

copy stream/event 创建失败时回退旧路径并打印一次 WARN。H2D enqueue 失败返回现有 runtime 错误。内存不足或 plan 解析失败回退旧路径。

#### 接口错误

option 非法值按未开启处理或返回配置错误，待接口评审确定。异步输入生命周期不满足属于用户调用约束，文档明确说明。

## 安全检查

### 编码检查项

| 检查项 | 是否涉及 | 说明 |
| --- | --- | --- |
| 资源生命周期管理 | 是 | copy stream/event 随 `DavinciModel` 生命周期创建和释放。 |
| 是否创建新线程 | 否 | 不新增线程。 |
| 高频日志 | 是 | 执行热路径不新增逐 input INFO 日志，必要信息使用 DLOG 或一次性日志。 |

## 兼容性检查

- 老 OM + 新 runtime：保持旧路径执行。
- 新 OM + 老 runtime：不强制兼容，需要模型版本或 option 控制避免误加载。
- option 默认关闭，现有行为不变。

## DT 设计

### 测试边界

入口：GE 静态 Shape 模型加载和 `NnExecute`。出口：结果正确、H2D 调度顺序正确、event wait 正确、资源释放正确、性能 timeline 可观察 overlap。

### 测试设计

- Analyzer UT：单输入、多输入、多 consumer、多 stream、透传节点、unsupported 节点。
- Runtime UT：plan 解析、copy stream/event 创建、planned input 跳过旧 H2D、fallback。
- ST：同步执行、异步执行、小输入 batch/merge、大输入、多 stream first consumer。
- 性能测试：构造多输入分阶段消费模型，比较开启/关闭 option 的端到端耗时和 msprof timeline。

## 开放问题

1. 首期是否明确限制同一模型实例单 in-flight async execute；若不限制，需要 event/plan slot 机制。
2. 新增 option 名称和 OM 内部 plan 序列化字段需要接口评审确认。
3. `EventWaitTaskInfo` wait 后 reset event，因此多 consumer stream 需要独立 event；后续可评估 RTS 是否支持无需 reset 的 wait 语义以减少 event 数量。
