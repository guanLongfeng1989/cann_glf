## Context

RT2 多线程拓扑执行器当前在 `TaskScheduler::ExecuteTasks` 中通过 `ExecTaskType` 选择 worker group，再在 group 内轮询 worker。`TaskWorkerImpl` 内部多个 `TaskThread` 共享同一个 pending queue，因此当前实现无法保证某个 task 落到指定线程上执行。

本变更将调度决策前移到 producer：producer 在 `Prepare()` 阶段为每个 `ExecTask` 设置全局 `logical_thread_id`，scheduler 仅根据该 ID 投递到对应的单线程 worker。这样可以让 task 到线程的映射稳定、可验证，并避免 scheduler 继续理解 `MEMORY`、`LAUNCH`、`NORMAL` 等业务标签。

涉及目录为 `runtime/v2/core/executor/multi_thread_topological/`。设计遵循 RT2 约束：构造执行器过程中不修改计算图；执行时避免动态申请内存；不新增对外 option、环境变量、OM 字段或公开 API。

## Goals / Non-Goals

**Goals:**

- producer 在 `Prepare()` 阶段必须为每个 `ExecTask` 设置合法 `logical_thread_id`。
- scheduler 按 `logical_thread_id` 精确投递到对应逻辑线程。
- 每个逻辑线程对应一个 `thread_count=1` 的 worker，复用现有 `TaskWorker`/`TaskThread` 生命周期管理。
- 提供 producer 公共分配能力，默认复刻当前 `ExecTaskType` 线程划分效果。
- `KernelTaskProducer` 提供独立子类或策略，用于覆盖默认线程分配逻辑。
- 未设置或越界的 `logical_thread_id` 必须直接失败，不做静默 fallback。

**Non-Goals:**

- 不修改 ExecuteGraph 拓扑、node 依赖或 lowering 产物格式。
- 不新增外部配置项、环境变量、公共 API 或 OM 序列化字段。
- 不实现 OS 线程绑核或物理核亲和性。
- 不深改 `TaskWorkerImpl` 为每个 `TaskThread` 建独立队列。
- 不移除 `ExecTaskType`，它仍可作为 producer 侧分配策略的输入标签。

## Decisions

### 逻辑线程建模为单线程 worker

为 `thread_num=N` 创建 `N` 个 `thread_count=1` 的 worker，每个 worker 对应一个全局 `logical_thread_id`，取值范围为 `[0, N)`。scheduler 通过 `logical_thread_id` 直接选择 worker。

选择该方案是因为当前 `TaskWorkerImpl` 多线程模式共享 pending queue，无法精确指定某个 `TaskThread`。把逻辑线程建模为单线程 worker 后，可以复用现有 `TaskWorkerGroup::ExecuteTask(task, workerId)`、结果回收、线程上下文复制、stream resource limit 绑定、subscriber 和 profiling 逻辑。

替代方案是改造 `TaskWorkerImpl`，为每个 `TaskThread` 增加独立 queue 和 `Submit(task, thread_id)`。该方案语义直接，但会扩大停止、回收、泄露任务处理和队列类型选择的改动面，因此不采用。

### scheduler 只认 logical_thread_id

`ExecTask` 新增逻辑线程 ID 字段，默认值为 invalid。scheduler 调度时读取该字段，校验是否已设置且小于 `thread_num`。校验失败直接返回错误。

`ExecTaskType` 不再作为 scheduler 路由依据，避免一个字段同时承载“资源标签”和“线程路由”两类语义。`ExecTaskType` 仍保留在 producer 侧，用于默认分配策略判断 task 应该落在哪个逻辑线程。

### 默认分配策略复刻当前 ExecTaskType 行为

在 producer 公共能力中提供默认 `ExecTaskType` 到逻辑线程的映射：

- `thread_num=2`：`MEMORY -> 0`，`NORMAL -> 1`，`LAUNCH` 不单独预留，按默认策略并入 `NORMAL`。
- `thread_num>=3`：`MEMORY -> 0`，`LAUNCH -> 1`，`NORMAL -> [2, thread_num)` 轮询。

该策略保留当前多线程执行器的线程分工效果，同时让最终调度统一收敛到 `logical_thread_id`。

### KernelTaskProducer 使用独立策略

`KernelTaskProducer` 当前依赖 `KernelTags` 识别 memory、launch、normal 等标签，并包含线程数相关的断流水规则。设计上为 kernel producer 增加独立子类或策略，使其可以覆盖公共默认分配能力，将 kernel tag、断流水规则、优先级或其他节点特征映射为任意 `logical_thread_id`。

默认 producer 能力负责提供与旧行为一致的基础分配；kernel 特化能力负责表达更细粒度的 kernel 线程调度策略。

## Risks / Trade-offs

- 调度路径更严格，旧 producer 未设置 `logical_thread_id` 会失败。缓解：实现阶段同步改造所有 multi-thread producer，并增加 UT 覆盖未设置和越界场景。
- 每个逻辑线程一个 worker 可能增加 worker 对象数量。缓解：线程总数不增加，仍等于 `thread_num`；worker 对象为轻量封装，执行态不引入额外线程。
- 默认策略改变代码结构但应保持行为一致。缓解：使用 `thread_num=2` 和 `thread_num>=3` 场景验证 MEMORY、LAUNCH、NORMAL 的映射。
- kernel producer 策略与公共策略边界可能不清。缓解：公共策略只提供 tag 到 thread 的默认映射，kernel 特化策略只覆盖分配逻辑，不影响 scheduler。

## Migration Plan

1. 为 `ExecTask` 增加 `logical_thread_id` 读写接口和 invalid 默认值。
2. 修改 scheduler config 构造逻辑，创建 `thread_num` 个单线程 worker。
3. 修改 scheduler 调度逻辑，按 `logical_thread_id` 投递并移除 `ExecTaskType` 路由依赖。
4. 在 producer 公共层实现默认逻辑线程分配能力。
5. 改造 `ChainTaskProducer`、`OpTaskProducer` 等默认 producer，使其在 `Prepare()` 或 task 创建阶段设置 logical thread。
6. 为 `KernelTaskProducer` 增加独立分配策略或子类，并在创建 task 时设置 logical thread。
7. 增加 UT 覆盖合法分配、未设置失败、越界失败、`thread_num=2` 和 `thread_num>=3` 默认映射。

回滚策略：保留本变更在内部代码范围内；若验证失败，可回退 scheduler 的 logical thread 投递和 producer 分配改造，不涉及外部接口或模型格式迁移。

## 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 不适用 | 本变更仅影响 RT2 多线程拓扑执行器，不修改 `runtime/v1/` DavinciModel 静态 shape sink 执行路径。 |
| 动态 Shape | 适用 | RT2 动态 shape/Hybrid 主执行路径可能使用 multi-thread topological executor。变更只影响 ExecuteGraph task 的 host 侧线程路由，不修改 shape 推导、tiling、内存分配或 node 依赖。 |
| 动态 Shape 静态子图（图拆分） | 不适用 | 不新增 v2 到 v1 的数据字段，不修改 `DavinciModelCreate`/`DavinciModelCreateV2` 参数，不影响静态子图 DavinciModel 创建流程。 |
| 离线场景（atc 编译） | 不适用 | 不修改离线编译流程、OM 结构、序列化或反序列化字段。 |
| 在线场景（框架适配） | 适用 | 在线执行选择 RT2 多线程拓扑执行器时，task 线程路由由 producer 决定；不改变 Adapter 交互接口。 |

### 设计文档检查结果

- [x] 跨特性交叉影响：已按 `docs/guidelines/cross_feature_check.md` 逐场景分析，方案涉及 `runtime/v2/core/executor/multi_thread_topological/`，不影响 v1 静态 shape sink 路径、OM 格式或 v2 到 v1 静态子图边界。
- [x] 关键特性设计原则：已加载 `docs/architecture/constraints/rt2_runtime.md`，方案遵循 RT2 构造期不修改计算图、执行期避免动态申请内存、对外接口兼容的约束。
