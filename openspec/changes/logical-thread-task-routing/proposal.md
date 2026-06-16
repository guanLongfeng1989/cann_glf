## Why

RT2 多线程拓扑执行器当前通过 `ExecTaskType` 路由 task，producer 只能选择 memory、launch、normal 等粗粒度任务类型。现在需要支持 producer 在 `Prepare()` 阶段为每个 task 指定确定的逻辑线程，使 task 可以稳定地落到指定线程执行。

## What Changes

- 为多线程拓扑执行器的 `ExecTask` 调度增加逻辑线程路由能力。
- 要求 producer 在 task 进入调度前为每个 task 设置合法逻辑线程 ID。
- 将 scheduler 侧基于 `ExecTaskType` 的路由替换为基于逻辑线程 ID 的直接投递。
- 在 producer 公共层增加默认分配能力，默认效果复刻当前 `ExecTaskType` 的线程划分行为。
- 为 kernel producer 增加独立子类或策略，使 kernel task 可以覆盖默认分配逻辑。
- **BREAKING**：task 未设置逻辑线程 ID 或 ID 越界时，调度直接失败，不再 fallback 到 `ExecTaskType` 路由。

## Capabilities

### New Capabilities

- `rt2-logical-thread-routing`：RT2 多线程拓扑执行器支持 producer 为 task 指定明确的逻辑执行线程。

### Modified Capabilities

- 无。

## Impact

- 影响代码：`runtime/v2/core/executor/multi_thread_topological/` 下的 scheduler、worker 配置、task 模型和 producer。
- 内部接口：`ExecTask`、`TaskProducer`、`TaggedTaskProducer`、`KernelTaskProducer`、`TaskSchedulerConfig` 和 `TaskScheduler` 需要内部接口调整。
- 运行时行为：多线程 task 投递由 producer 设置的逻辑线程 ID 决定；`ExecTaskType` 仅保留为 producer 侧分配策略的输入标签。
- 兼容性：不计划新增或修改外部 option、环境变量、OM 格式或公开 API。
