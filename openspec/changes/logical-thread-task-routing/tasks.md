## 1. Task 模型与配置

- [x] 1.1 为 `ExecTask` 增加 `logical_thread_id` 字段、invalid 默认值、设置接口和读取接口
- [x] 1.2 在 `TaskSchedulerConfig` 或相关配置中保存逻辑线程总数，用于 scheduler 校验和 worker 创建
- [x] 1.3 调整多线程执行数据构建逻辑，按 `thread_num` 创建等量单线程 worker

## 2. Scheduler 路由改造

- [x] 2.1 移除 scheduler 调度路径中基于 `ExecTaskType` 的 worker group 路由依赖
- [x] 2.2 在 `TaskScheduler::ExecuteTasks` 中按 `logical_thread_id` 选择对应单线程 worker
- [x] 2.3 增加未设置 `logical_thread_id` 的错误处理，确保调度直接失败
- [x] 2.4 增加 `logical_thread_id` 越界的错误处理，确保 task 不被投递
- [x] 2.5 保持 worker 启停、结果回收、stream 绑定、subscriber 和 profiling 行为不变

## 3. Producer 默认分配能力

- [x] 3.1 在 producer 公共层增加默认逻辑线程分配能力
- [x] 3.2 实现 `thread_num=2` 默认映射：`MEMORY -> 0`，`NORMAL -> 1`，`LAUNCH` 并入 normal 策略
- [x] 3.3 实现 `thread_num>=3` 默认映射：`MEMORY -> 0`，`LAUNCH -> 1`，`NORMAL -> [2, thread_num)` 轮询
- [x] 3.4 改造默认 producer，使其在 `Prepare()` 或 task 构造阶段为所有 task 设置逻辑线程 ID

## 4. Kernel Producer 特化

- [x] 4.1 为 `KernelTaskProducer` 增加独立逻辑线程分配子类或策略
- [x] 4.2 将 `KernelTags` 产生的 memory、launch、normal 标签映射为合法逻辑线程 ID
- [x] 4.3 保留 kernel producer 现有断流水和优先级相关行为
- [x] 4.4 确保 kernel producer 产出的所有 task 在进入调度前已设置逻辑线程 ID

## 5. 测试与验证

- [x] 5.1 增加 UT 覆盖合法逻辑线程 ID 能正确投递到对应 worker
- [x] 5.2 增加 UT 覆盖未设置逻辑线程 ID 时调度失败
- [x] 5.3 增加 UT 覆盖逻辑线程 ID 越界时调度失败
- [x] 5.4 增加 UT 覆盖 `thread_num=2` 默认映射
- [x] 5.5 增加 UT 覆盖 `thread_num>=3` 默认映射
- [x] 5.6 运行相关 RT2 多线程拓扑执行器 UT，确认现有 producer 路径不回归

## 6. 文档同步

- [x] 6.1 更新 `docs/architecture/modules/runtime/runtime.md` 中 RT2 多线程拓扑执行器调度说明
- [x] 6.2 如现有模块文档包含多线程拓扑调度细节，同步更新对应文档
