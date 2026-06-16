## ADDED Requirements

### Requirement: Producer 分配逻辑线程 ID

RT2 多线程拓扑执行器的 task producer 必须在调度开始前，于 `Prepare()` 或 task 构造阶段为每个 `ExecTask` 分配合法逻辑线程 ID。

#### Scenario: 所有 task 均具备逻辑线程 ID
- **WHEN** producer 完成多线程拓扑执行图的 `Prepare()`
- **THEN** 所有可被 producer 产出并进入调度的 task 都具备 `[0, thread_num)` 范围内的逻辑线程 ID

#### Scenario: 缺失逻辑线程 ID
- **WHEN** scheduler 接收到未设置逻辑线程 ID 的 task
- **THEN** 调度返回错误，不使用 `ExecTaskType` fallback 路由

#### Scenario: 逻辑线程 ID 越界
- **WHEN** scheduler 接收到逻辑线程 ID 大于等于 `thread_num` 的 task
- **THEN** 调度返回错误，不投递该 task

### Requirement: Scheduler 按逻辑线程 ID 投递

多线程拓扑 scheduler 必须按 task 的逻辑线程 ID 投递 task，不得使用 `ExecTaskType` 作为调度路由键。

#### Scenario: 合法逻辑线程投递
- **WHEN** task 的 `logical_thread_id = K` 且 `K < thread_num`
- **THEN** scheduler 将该 task 投递到逻辑线程 `K` 对应的单线程 worker

#### Scenario: Scheduler 路由忽略 ExecTaskType
- **WHEN** 两个 task 的 `ExecTaskType` 不同但合法逻辑线程 ID 相同
- **THEN** scheduler 将两个 task 投递到同一个逻辑线程 worker

### Requirement: 逻辑线程由单线程 worker 表示

执行器必须使用仅包含一个 `TaskThread` 的 worker 表示一个逻辑线程。

#### Scenario: 创建逻辑线程 worker
- **WHEN** 多线程执行器以 `thread_num = N` 构建
- **THEN** scheduler 创建 `N` 个逻辑 worker，且每个逻辑 worker 只拥有一个 task thread

### Requirement: 默认 producer 映射保持现有类型行为

producer 公共逻辑线程分配能力必须提供默认映射，以保持当前 `ExecTaskType` 的线程划分行为。

#### Scenario: 两线程默认映射
- **WHEN** `thread_num = 2`
- **THEN** `MEMORY` task 映射到逻辑线程 `0`，`NORMAL` task 映射到逻辑线程 `1`，`LAUNCH` task 按 normal 逻辑线程策略处理

#### Scenario: 三线程及以上默认映射
- **WHEN** `thread_num >= 3`
- **THEN** `MEMORY` task 映射到逻辑线程 `0`，`LAUNCH` task 映射到逻辑线程 `1`，`NORMAL` task 在逻辑线程 `[2, thread_num)` 范围内分配

### Requirement: Kernel producer 可覆盖默认分配

kernel task producer 必须支持 kernel 专用分配子类或策略，可独立于默认 `ExecTaskType` 映射为 task 分配任意合法逻辑线程 ID。

#### Scenario: Kernel 专用逻辑线程分配
- **WHEN** kernel producer 策略为 task 分配合法逻辑线程 ID
- **THEN** scheduler 将该 task 投递到指定逻辑线程，即使该 task 的 `ExecTaskType` 在默认策略下会映射到其他逻辑线程
