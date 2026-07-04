# 静态 Shape 输入 H2D 分批并行拷贝简化设计

# 简介

## 目的

本文用于外部方案评审，说明静态 Shape 模型输入 H2D 分批并行拷贝要解决的问题、首期支持范围、用户使能方式，以及对 RunGraph 类执行接口的影响。

设计基线：2026-06-11，分支 `feat/input-h2d-overlap-develop`，提交 `315180e44`。

## 范围

首期只处理静态 Shape v1 `DavinciModel` 的 host 输入 H2D。目标是减少 host 输入 H2D 在模型执行前集中发生的串行耗时，让后续输入拷贝可以和前序计算并行。

支持范围：

- 离线 atc 编译生成的静态 Shape OM。
- 在线编译加载的静态 Shape v1 模型。
- `RunGraph`、`RunGraphWithStreamAsync`、`RunGraphAsync` 三类 GE Session 执行入口。
- 执行期 placement 为 host 的模型输入；host buffer 需要按本章 Run 接口生命周期要求保持有效。

不支持范围：

- 动态 Shape RT2 主执行流程。
- 动态 Shape 中的静态子图透传本特性 plan。
- device placement 输入的 D2D overlap。
- 模型首个消费点过早、关键同步链上没有足够前序计算覆盖 H2D 的场景不承诺收益；这类模型需要结合 profiling 通过配置收窄 planned 输入或关闭特性。

首期实现选择：

- 用户 host 输入 H2D 不表达为模型内 memcpy task；本次执行的 host src 由 `DavinciModel` 在执行期取得。
- 加载期解析到有效 plan 后创建常驻 H2D worker。
- 执行期主线程处理未 planned 输入后提交 worker 请求并触发模型执行；worker 按 copy group 执行同步 H2D，完成后在内部 copy stream 上 record event，模型内 `EventWait` 保证消费前等待。

## 实现路径取舍

围绕 host 输入 H2D 与模型计算流水，当前评估过三种路径：

| 方案 | 核心流程 | 优点 | 当前限制 |
| --- | --- | --- | --- |
| 全下沉 | 编译期把 H2D copy 表达为模型内 copy task；加载时随模型 task 下发；执行期只刷新本轮输入地址并调用 `rtModelExecute`。 | 最接近 Task Sink 语义，H2D task 和 compute task 都由模型流调度，host 主线程不逐个下发 H2D API。 | 现有 GE/runtime 的可刷新 memcpy task 只支持 D2D 地址刷新，无法完成每轮 host src 的 H2D 二级地址刷新；需要 runtime 提供 H2D refreshable memcpy task。 |
| 未采用：执行期单线程下发 | 执行线程先在内部 copy stream 调 `aclrtMemcpyAsync`/batch copy 和 record event，再调用 `rtModelExecute`。 | 不依赖新增 runtime task 类型；page-locked host 输入下具备 copy stream 与 compute stream 流水的基础。 | host 侧 H2D enqueue 和 record event 仍串在 `rtModelExecute` 前；若模型很快到首个 wait，device 侧 copy/compute overlap 窗口不足，端到端收益可能被抵消。普通 `malloc/new` pageable host 输入还可能让 async H2D 在 RTS API 层退化为同步行为。 |
| 执行期双线程 worker | 加载期创建常驻 H2D worker；执行期主线程提交模型执行，worker 按 copy group 负责同步 H2D copy 和 record event，模型内 wait 保证依赖。 | H2D API 阻塞主要发生在 worker，主执行线程可以更早触发模型；普通 pageable host 输入也不会把主执行线程卡在逐个 H2D API 上。 | 增加线程生命周期、错误回传、event 顺序和输入生命周期管理复杂度；收益仍取决于模型内 wait 前是否有足够 compute 覆盖 H2D。 |

当前方案选择执行期双线程 worker。第一种方案依赖 runtime 补齐 H2D 可刷新模型 task 能力；第二种方案实现简单但未并发 host 侧下发链路，仅作为已评估对比方案保留数据结论。

# 总体概述

## 软件概述

### 项目介绍

GE 静态 Shape v1 执行器采用 Task Sink 模式。模型加载时 task 已经下沉到设备，执行时通过一次 `rtModelExecute` 触发模型运行。

当前非 zero-copy host 输入通常在 `rtModelExecute` 前完成 H2D 拷贝。若 H2D 成本集中在执行前，模型计算必须等待输入准备结束后才能开始。

## 软件功能

本特性在编译、加载、执行三个阶段配合完成：

| 阶段 | 功能 |
| --- | --- |
| 编译期 | 分析输入 first consumer，按消费时机划分 copy group，插入模型内 `EventWait`，写入 `_ge_input_h2d_overlap_plan`。 |
| 加载期 | `DavinciModel` 解析 plan，校验 copy stream、event、wait task 和输入目标内存，并创建常驻 H2D worker。 |
| 执行期 | 主线程先按原路径处理未 planned 输入，再提交 planned H2D 请求并触发模型执行；worker 按 group 完成同步 H2D，并在 copy stream 上 record event。 |

## 设计约束

- 默认关闭，用户必须通过编译期 option 允许生成优化计划。
- 不新增用户 Run API，不要求用户传入额外 stream。
- `rtModelExecute` 仍然只调用一次。
- copy stream、event 和 H2D worker 随模型资源统一创建和释放。
- plan 一旦写入 OM，执行期不能静默忽略；加载或执行发现不一致时直接报错。
- planned 输入执行期必须是 host placement。

## 假设和依赖关系

- 编译期能够证明某个输入的 first consumer，并能在该 consumer 之前插入 `EventWait`。
- 输入目标 device slice 能在加载期解析到稳定的模型内存位置。
- planned host 输入需要保持到用户可见的模型执行完成边界：`RunGraphWithStreamAsync` 为用户对传入执行 stream 调用 `aclrtSynchronizeStream` 成功返回；`RunGraphAsync` 为本次 callback 触发。
- 首期正式支持 GE Session 前端；page-locked host 内存通常能降低 H2D API 开销，但不是正确性前提。
- 老 runtime 不承诺加载带本特性 plan 的 feature OM。

# 特性1需求分析&设计

## 整体介绍

```text
现有路径：
  CopyModelData 全部准备输入 -> rtModelExecute

优化路径：
  编译期写入 plan 和 EventWait
  加载期创建 H2D worker
  执行期先处理未 planned 输入
  主线程提交 planned H2D 请求
  rtModelExecute 触发模型
  worker 完成 planned H2D 后 record event
  compute stream 在 first consumer 前 wait event
```

并行关系如下：

```mermaid
sequenceDiagram
    participant Host
    participant Worker as H2D worker
    participant Copy as copy stream
    participant Compute as compute stream

    Host->>Host: 处理未 planned 输入
    Host->>Worker: 提交 planned H2D groups
    Host->>Compute: rtModelExecute

    par worker H2D
        Worker-->>Worker: aclrtMemcpy(group0)
        Worker->>Copy: record(event0)
    and 前序计算
        Compute-->>Compute: compute stage0
    end

    Compute-->>Compute: wait(event0)
    Compute-->>Compute: consume group0

    par 后续 worker H2D
        Worker-->>Worker: aclrtMemcpy(group1)
        Worker->>Copy: record(event1)
    and 后续前序计算
        Compute-->>Compute: compute stage1
    end

    Compute-->>Compute: wait(event1)
    Compute-->>Compute: consume group1
```

收益来自 worker 线程中的 H2D 与模型前序 compute 并行。它不是让多个 H2D 互相并行，也不是把多个输入合成一段连续 memcpy；多输入 group 通过 batch API 一次处理多个 copy item。

## 功能需求

| 需求 | 设计 | 边界 |
| --- | --- | --- |
| 输入依赖分析 | 从模型输入向后追踪，找到真正读取该输入 device 数据的 first consumer；同一 stream 只保留最早 wait point。 | 若编译期追踪不到会读取该输入 device 数据的具体模型 task，或不能把 `EventWait` 插到该 task 之前，该输入不进入 plan。 |
| 分批 H2D 调度 | 按 first consumer 时机划分 copy group；执行期 worker 按 group 顺序发起 H2D。 | group 是同步单位和 H2D API 调用单位；单输入 group 调同步 `aclrtMemcpy`，多输入 group 调同步 `aclrtMemcpyBatch`，若同步 batch copy 不支持则回退为逐输入同步 `aclrtMemcpy`。 |
| 局部等待 | 在 first consumer 前插入 `EventWait`，让未消费该输入的前序计算先执行。 | 不同 compute stream 使用独立 event，避免 event reset 互相影响。 |

## 非功能需求

| 类型 | 要求 |
| --- | --- |
| 可维护性 | 编译期 plan 生成、模型内 wait 插入、运行期 H2D 调度分层实现；运行期不持有编译期图对象。 |
| 可测试性 | 依赖分析、plan 序列化、runtime plan 解析、H2D 入队、event wait、错误路径分别测试；性能收益通过端到端耗时和 msprof timeline 验证。 |
| 可移植性 | 不按芯片型号写分支；平台能力不足或用户配置筛选后没有有效 plan 时不生成 feature OM。 |
| 可靠性 | plan 解析失败、stream/event 索引非法、wait task 不匹配、worker H2D 或 record event 失败都直接报错，不降级成普通 OM 执行。 |
| 平台化要求 | 同步 H2D、同步 batch H2D 和 event record 的可用性以 ACL/RTS 正式契约和性能验证为准。 |

### 特性交叉分析

| 场景 | 适用性 | 说明 |
| --- | --- | --- |
| 静态 Shape | 适用 | 首期主场景，影响 v1 `DavinciModel` 输入准备和模型内等待。 |
| 动态 Shape | 不适用 | 首期不改 RT2 主执行流程。 |
| 动态 Shape 静态子图 | 暂不适用 | 首期不跨 v2 到 v1 传递 plan；后续扩展需补充边界传递。 |
| 离线场景 | 适用 | 编译 option 开启且 plan 通过准入后，OM 携带 plan attr、wait task、copy stream/event 资源。 |
| 在线场景 | 适用 | GE Session 在线编译执行路径适用；框架 Adapter 若要纳入首期正式支持，需要透传编译 option，并保证 planned host 输入生命周期满足 Run 接口要求。 |

# 性能

### 模型编译时长

新增分析只在 option 开启时运行，复杂度按图规模线性控制。默认关闭时不影响现有编译流程。

### OM大小和加载占用内存

feature OM 会增加 plan attr、`EventWait` task、event 和一条 copy stream 资源。默认关闭时没有新增占用。

### 执行性能

开启 option 后，编译器尝试为 eligible host 输入生成 feature OM。默认策略不做精确 cost model，而是借鉴 DAG 多流在无 profiling cost 时的思路，用静态结构信号做启发式评分：first consumer 拓扑位置越靠后、依赖 level 越深，越可能被前序 compute 覆盖；input/wait/bytes 越多，H2D 和同步成本越高；过早 wait、低 level 和多 wait point 增加风险分。只有评分通过的 group 进入默认 plan。用户可通过 config 覆盖默认评分，显式收窄或放开 planned 范围。硬件资源上限仍然不能绕过。

| 指标 | 当前约束 | 不满足时的处理 |
| --- | --- | --- |
| 默认评分 | `cover_score > cost_score + risk_score` | group 不进入默认 plan；可通过配置文件显式选择 planned 范围。 |
| `copy_stream_record_count` | 不超过 normal stream 单流 task 上限 | 不生成 feature OM；该硬件资源上限不能绕过。 |

其中 `copy_stream_record_count = event_wait_count`。运行期以 copy group 为 H2D API 调用单元：单输入 group 调同步 `aclrtMemcpy`，多输入 group 调同步 `aclrtMemcpyBatch`；每个 wait point 对应一次 copy stream 上的 record event。当前编译期会对单 wait point、同 logical stream、距离较近且规模受控的相邻 copy group 做保守合并，减少 event/wait 数。配置文件可进一步选择 include/exclude 输入或按 topo/bytes 过滤 group，并跳过默认评分，用于基于 profiling 收窄 planned 范围；正确性检查和可查询硬件限制不能绕过。

相邻 copy group 合并约束如下：

| 合并参数 | 当前取值 | 说明 |
| --- | --- | --- |
| wait point 数 | 仅支持单 wait point group | 不合并多 stream 或多 wait point group。 |
| logical stream | 必须相同 | 合并后仍只在同一 consumer stream 的最早 wait point 等待。 |
| consumer topo span | 不超过 64 | 避免把消费时机相距太远的输入强行放到同一 group。 |
| merged input count | 不超过 8 | 限制单次 batch copy item 数和等待范围。 |
| merged group bytes | 不超过 1 MB | 避免较早 consumer 被过大的后续 H2D 一起阻塞。 |

最终执行路径使用 worker 同步 H2D。`HOST_TO_BUF_TO_DEVICE` staging 能缩短 host 输入生命周期要求，但可能把主要耗时压到模型执行触发前的 API 调用阶段，不作为当前方案。

### 数据展示

本节展示两类数据：一个是构造的 overlap-friendly example，用于说明方案在具备覆盖窗口时可以收益；另一个是真实 PB1 网络，用于说明开启 option 不等于收益承诺，收益取决于模型消费位置、copy group 切分和 H2D 是否被前序 compute 覆盖。

#### RunGraphAsync pipeline example

`examples/gesession/input_h2d_overlap/v1` 的 `RunGraphAsync pipeline` 样例使用 4 个 host 输入，每个输入 16 MiB，输入 buffer 由 `aclrtMallocHost` 申请。测试在同一进程内执行 200 轮，跳过前 100 轮 warmup，统计后 100 轮从 `RunGraphAsync` 调用前到 callback 触发的平均耗时：

| 模式 | 关键设置 | 平均耗时 |
| --- | --- | --- |
| 不开启 overlap | 关闭 option | 7127 us |
| 未采用对比：单线程 direct async | 开启 option，H2D API 在主执行线程下发 | 7162 us |
| worker 方案 | 开启 option，H2D API 在常驻 worker 下发 | 5565 us |

该样例说明：即使输入来自 page-locked host 内存，未采用的单线程 direct async 路径也可能因为 H2D enqueue 和 record event 串在模型执行触发前、以及模型内 wait 前 compute 覆盖窗口不足，端到端收益不明显。worker 方案通过并发 host 侧 H2D 下发和模型执行触发，在该样例上相对不开 overlap 约降低 21.9% callback 耗时。该结论是方案选择的重要依据，但不代表 worker 对所有模型都有收益；真实模型仍需结合执行期 summary 和 profiling timeline 判断 H2D 是否被前序 compute 覆盖。

#### PB1 网络

PB1 是 TensorFlow 前端真实网络，输入数量多。该网络开启 worker 方案后可以生成并执行 H2D overlap plan，但端到端表现为劣化：

| 模式 | TF `session.run` 平均耗时 | profiling 汇总 `h2d+d2h+execute` | H2D/InputCopy 区间 | ModelExecute/NN 区间 | D2H 区间 |
| --- | --- | --- | --- | --- | --- |
| 不开启 overlap | 36.181 ms | 13.188 ms | 约 4.7-5.0 ms | 约 8.0 ms | 约 0.25 ms |
| worker 方案 | 39.569 ms | 16.750 ms | 约 0.73-0.80 ms | 约 15.2-16.2 ms | 约 0.25 ms |

执行期 TEMP_DFX summary 显示该网络 planned 输入和 worker 成本如下：

| 指标 | 观测值 |
| --- | --- |
| `group_count` | 63 |
| `input_count` | 377 |
| `copy_call_count` | 63 |
| `single_copy_call_count` | 8 |
| `batch_copy_call_count` | 55 |
| `batch_copy_item_count` | 369 |
| `planned_bytes / copy_bytes` | 20855072 / 20843008 |
| `record_event_count` | 63 |
| 主执行线程 `host_launch_us` | 约 0.6 ms |
| worker `host_launch_us` | 约 6.6-6.8 ms |
| worker `host_memcpy_sync_us` | 约 6.0-6.1 ms |
| worker `host_record_event_us` | 约 0.5-0.6 ms |
| `src_attr_unregistered_count` | 377 |

分析结论：

- worker 方案下 copy stream 上主要承载 record event；同步 H2D 在 worker 线程通过 `aclrtMemcpy`/`aclrtMemcpyBatch` 完成，不表现为 copy stream 上的 `MEMCPY_ASYNC` task。
- 开启后 H2D/InputCopy 区间明显下降，但 ModelExecute/NN 区间增加更多，说明 planned H2D 成本被模型内 `EventWait` 吃回到模型执行时间里。
- worker H2D + record 约 6.6 ms，没有被 wait 前的 compute 覆盖；同时 planned 路径为了按消费时机同步，把原本更聚合的输入准备拆成 63 个 copy group 和 63 个 record event，这是 overlap 的结构性成本。
- PB1 当前不适合默认全量 planned overlap。后续优化重点不是继续微调单次 H2D API，而是提供 profiling 驱动的配置能力：用户基于开启和关闭两份 profiling 对比，排除拖慢关键同步链的输入或 group，保留能被前序 compute 覆盖的部分。

#### 基于 profiling 配置 planned 范围的方法

配置调优的目标不是让编译器静态预测所有收益，而是把“全量 planned 后拖慢关键同步链”的输入排除掉，只保留能被前序计算覆盖的 planned 输入。建议流程：

1. 先不开 config 跑一次 overlap，打开 INFO 日志查看 plan summary，或查看 build dump 中的 `_ge_input_h2d_overlap_plan`，记录 `first_consumer_topo`、`bytes`、`inputs` 和 `wait_points`。日志中的 `plan group[n]` 只用于人工定位，不作为对外配置字段。
2. 用相同迭代范围分别采集关闭 overlap 和开启 overlap 的 msprof timeline，对比 `Model@InputCopy`、`Model@ModelExecute`、device `EVENT_WAIT`、compute task 和端到端 `session.run` 耗时。
3. 找出开启后新增或明显变长的 `EVENT_WAIT` 节点，再用 wait point 节点名反查 plan summary 中对应的 planned 输入。
4. 若某个 wait point 位于模型很早位置，或该 wait 的增量接近 worker H2D/record 成本，说明对应 planned 输入没被前序 compute 覆盖，优先用 `exclude_wait_points` 或 `exclude_input_indexes` 排除。
5. 若收益主要来自后段大输入，优先用 `min_first_consumer_topo`、`min_group_bytes`、`include_wait_points` 或 `include_input_indexes` 只保留后段大输入。
6. 每次改 config 后重新编译 OM，再用同一套 profiling 脚本比较端到端耗时和关键 `EVENT_WAIT` 增量。

PB1 的现有数据支撑需要 config：全量 planned 时 `Model@InputCopy` 下降，但 `Model@ModelExecute` 上涨更多；`EVENT_WAIT` 对比显示既有等待点和新增等待点各贡献一部分劣化。这类模型很难靠单一静态阈值判断全部输入是否收益，需要用户根据 profiling 保留能被覆盖的 group。

PB1 采用 config 收窄 planned 范围后，端到端已有收益，但 profiling 执行段仍有轻微劣化。以下数据中 Target3 使用
`min_first_consumer_topo=1300`，并启用 worker 方案：

| 场景 | 配置 | TF `session.run` 平均耗时 | profiling 汇总 `h2d+d2h+execute` | EVENT_WAIT 总量 | 有 WAIT 节点数 | 中位迭代 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline off4 | 关闭 overlap | 35.529 ms | 11.829 ms | 2,614 ms | 295 | 8,316 us |
| Target3 | `min_first_consumer_topo=1300` | 34.771 ms | 12.293 ms | 2,859 ms | 313 | 8,532 us |

Target3 相比 Baseline off4：端到端 `session.run` 约收益 `0.76 ms`，但 `h2d+d2h+execute` 仍劣化约
`0.46 ms`，EVENT_WAIT 总量增加约 `9%`。这说明按 topo 截断能规避全量 planned 的主要劣化，但仍需排除少数拖慢关键同步链的 wait point。

Target3 执行期 summary：

| 指标 | 观测值 |
| --- | --- |
| `group_count` | 19 |
| `input_count` | 58 |
| `copy_call_count` | 19 |
| `single_copy_call_count` | 6 |
| `batch_copy_call_count` | 13 |
| `batch_copy_item_count` | 52 |
| `planned_bytes / copy_bytes` | 17034560 / 17032704 |
| `record_event_count` | 19 |
| worker `host_launch_us` | 约 3.5 ms |
| worker `host_memcpy_sync_us` | 约 3.2 ms |
| worker `host_record_event_us` | 约 0.24 ms |

Target3 中新增或劣化较明显的 EVENT_WAIT：

| 排名 | 节点名 | Baseline Wait | Target3 Wait | 增量 | 说明 |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | `imported/VxZF4oyTQG` | 26,365 us | 78,220 us | +51,855 us | 原有 WAIT 变长 |
| 2 | `imported/B3tRd1q9z6` | 0 | 23,623 us | +23,623 us | 新插入 planned WAIT |
| 3 | `imported/tdQ48ZNG7W` | 140,091 us | 161,372 us | +21,281 us | 原有 WAIT 变长 |
| 4 | `imported/c3GvBIMxSP` | 0 | 18,647 us | +18,647 us | 新插入 planned WAIT |
| 5 | `imported/OWiR1vboGa` | 0 | 8,826 us | +8,826 us | 新插入 planned WAIT |
| 6 | `imported/VoYkaFzsSR` | 2,634 us | 10,452 us | +7,818 us | 原有 WAIT 变长 |
| 7 | `imported/FipJSslhAv` | 0 | 7,612 us | +7,612 us | 新插入 planned WAIT |
| 8 | `imported/Pa0SAXZsqJ` | 0 | 4,306 us | +4,306 us | 新插入 planned WAIT |
| 9 | `imported/Yr3Hkzp6m1` | 0 | 3,852 us | +3,852 us | 新插入 planned WAIT |
| 10 | `imported/SsoeuQnxtf` | 0 | 1,902 us | +1,902 us | 新插入 planned WAIT |

其中“新插入 planned WAIT”的节点名就是 plan summary 中的 `wait_points` consumer 节点名，可直接用于
`exclude_wait_points`。例如下一步可先排除新增 WAIT 中增量最大的几个：

```json
{
  "min_first_consumer_topo": 1300,
  "exclude_wait_points": [
    "imported/B3tRd1q9z6",
    "imported/c3GvBIMxSP",
    "imported/OWiR1vboGa"
  ]
}
```

同时建议用 `min_first_consumer_topo=1440` 做边界实验，判断 `imported/VxZF4oyTQG`、
`imported/tdQ48ZNG7W`、`imported/VoYkaFzsSR` 这类原有 WAIT 变长是否由 `1300~1440`
区间 planned group 间接触发。

PB1 后续引入默认 DP 选择 planned 输入，并修正 merge-H2D 与 planned 输入交叉时的执行策略：planned
非 merge 输入由 worker 拷贝，planned merge 输入仍随原 merge-H2D 整块同步拷贝到 device，并标记为
legacy prepared，worker 不再重复拷贝这些输入。该策略避免旧实现把 333 个 merge input 中的 planned
input 跳过后切碎 legacy merge-H2D。

最新版代码在 PB1 上的 off/on 对比如下：

| 场景 | 配置 | profiling 汇总 `h2d+d2h+execute` | H2D/InputCopy 区间 | ModelExecute/NN 区间 | D2H 区间 |
| --- | --- | ---: | --- | --- | --- |
| Baseline | 关闭 overlap | 12.584 ms | 约 3.3-3.5 ms | 约 9.0 ms | 约 0.15-0.20 ms |
| Default DP + merge-H2D prepared | `ge.compile.inputH2DOverlap=1` | 10.720 ms | 约 1.4-1.6 ms | 约 9.0 ms | 约 0.16-0.22 ms |

相比关闭 overlap，最新版默认策略在该次实测中 `h2d+d2h+execute` 下降约 `1.864 ms`，收益约
`14.8%`。关键变化不是继续扩大 planned 范围，而是保留 baseline 中高效的整块 merge-H2D，同时只把
非 merge planned 输入移到 worker：

| 指标 | 观测值 | 说明 |
| --- | ---: | --- |
| `merge_input_count` | 333 | PB1 中参与原 merge-H2D 的输入数。 |
| `planned_merge_input_count` | 28 | 这些 input 在 plan 内，但仍随整块 merge-H2D 预拷贝。 |
| `legacy_range_count` | 1 | legacy merge-H2D 保持一整段，没有被 planned input 切碎。 |
| `full_merge_bytes / legacy_range_bytes` | 4,767,776 / 4,767,776 | 保留完整 merge-H2D 数据量。 |
| `planned_prepared_bytes` | 1,944,448 | 已由 legacy merge-H2D 准备、worker 跳过的数据量。 |
| `group_count / input_count` | 8 / 72 | 默认 DP 选中的 planned group 和 input 数。 |
| `copy_input_count / skip_prepared_input_count` | 44 / 28 | worker 实际拷贝 44 个非 merge input，跳过 28 个 merge prepared input。 |
| `copy_bytes / planned_bytes` | 16,245,248 / 18,191,104 | worker 只承担非 merge planned H2D。 |
| `copy_call_count` | 7 | worker 实际 H2D API 调用次数。 |
| `record_event_count` | 8 | 模型内需要等待的 planned group 数。 |
| worker `host_memcpy_sync_us` | 约 1.69 ms | planned 非 merge 输入的 worker 同步 H2D 耗时。 |

该数据说明：PB1 的有效收益来自减少模型执行前同步 H2D 中的非 merge 输入拷贝；对原本已经被
merge-H2D 高效处理的输入，不能为了 overlap 打碎 merge block，也不能让 worker 重复拷贝。
当前编译期默认 DP 并未显式识别 runtime merge-H2D 输入集合，但它按 H2D 成本和 compute 覆盖窗口选择
planned 输入；而 merge-H2D 本身倾向把小输入按 `input_fusion_size` 聚合，大输入通常留在非 merge
路径。两者在 PB1 上形成自然互补：大输入更容易被 DP 放入 worker 与计算并行，小输入继续走整块
merge-H2D；运行期 `prepared` 机制兜住少量同时命中 plan 和 merge-H2D 的输入，保证不打碎 merge block、
不重复 worker 拷贝。

#### JD model1 网络

JD model1 是基于 `ExecuteGraphWithStreamAsync` 的真实网络用例，本轮使用 host placement 输入验证
worker 方案。测试执行 100 轮，`DebugFreq=100`，单线程执行，`MaxQPS=20000`，对比关闭 overlap 与
默认 DP 开启 overlap 的端到端耗时和 profiling 汇总。

| 场景 | 配置 | 平均 session run time | profiling 汇总 `h2d+d2h+execute` | H2D/InputCopy 区间 | ModelExecute/NN 区间 | D2H 区间 |
| --- | --- | ---: | ---: | --- | --- | --- |
| Baseline | 关闭 overlap | 9.390 ms | 2.817 ms | 约 2.65-2.94 ms | 稳态约 14-35 us，首轮约 256 us | 稳态约 0.14-0.27 us |
| Default DP | `ge.compile.inputH2DOverlap=1` | 8.353 ms | 1.714 ms | 约 1.63-1.84 ms | 稳态约 16-35 us，首轮约 214 us | 稳态约 0.12-0.28 us |

相比关闭 overlap，默认 DP 在该次实测中端到端 `avg session run time` 下降约 `1.037 ms`，收益约
`11.0%`。该用例使用 `ExecuteGraphWithStreamAsync`，用户代码在接口返回后自行同步执行流；这个口径
等价于 `RunGraphAsync` 中 `DavinciModel` 执行加内部同步的完成边界。profiling 汇总
`h2d+d2h+execute` 只作为阶段拆分观测，不作为跨接口收益口径。`ModelExecute/NN` 区间在该用例中
只有几十微秒量级，不能单独代表用户可见模型执行完成时间；端到端结论应以
`ExecuteGraphWithStreamAsync` 调用到用户执行流同步完成的 session run time 为准。

默认 DP 选择和执行期 worker summary 如下：

| 指标 | 观测值 | 说明 |
| --- | ---: | --- |
| `base_group_count / input_count` | 377 / 377 | 编译期输入 copy base group 数。 |
| `planned_group_count / planned_base_group_count` | 4 / 163 | DP 选择 4 段 planned range，覆盖 163 个 base group。 |
| legacy group/input | 214 / 214 | 未 planned 输入仍在模型执行前走 legacy 同步 H2D。 |
| legacy bytes | 828,096 B | 约 808.7 KiB，占 legacy + planned copy bytes 约 80.1%。 |
| `planned_bytes / copy_bytes` | 211,552 / 206,336 B | worker 实际拷贝约 201.5 KiB planned 输入。 |
| `copy_call_count` | 4 | worker 侧 4 次 batch H2D。 |
| `batch_copy_call_count / batch_copy_item_count` | 4 / 163 | 4 个 planned group 均通过 batch copy 覆盖。 |
| `record_event_count` | 4 | 模型内需要等待的 planned group 数。 |
| worker `host_memcpy_sync_us` | 约 3.17-3.35 ms | worker 线程内同步 H2D 耗时，大部分未暴露到端到端。 |
| worker `max_copy_bytes` | 56,320 B | 单个 planned group 的最大实际拷贝字节数。 |

该数据说明：JD model1 上默认 DP 已经拿到正向收益，但当前 planned 数据量并不大。收益主要来自把
163 个小输入从主执行线程模型执行前的 legacy copy 中移到 worker，降低主线程 H2D/InputCopy 区间；
worker 侧约 `3.2 ms` 的 H2D 成本大部分被模型执行期间的等待窗口覆盖。另一方面，legacy 仍保留
214 个 input、约 `0.79 MiB`，说明默认 DP 仍偏保守，后续还有通过配置扩大 planned 后段范围的空间。

当前日志中的建模参数为：

| 参数 | 取值 | 含义 |
| --- | ---: | --- |
| `h2d_small_threshold` | 65,536 B | 小于该阈值的 group 按固定小拷贝成本估计。 |
| `h2d_small_us` | 6 us | 小 group legacy H2D 固定估值。 |
| `h2d_item_us` | 16 us | planned/worker 路径 per item 固定额外成本估值。 |
| `event_us` | 1 us | planned group record/wait 相关固定事件成本估值。 |

该用例中很多单 input group 为 1056 B 或 544 B，小于 `h2d_small_threshold`，legacy 估值为 `6 us`，
planned 估值约为 `h2d_small_us + h2d_item_us = 22 us`。实测正收益说明这批小输入放到 worker 后，
虽然 worker 侧累计耗时不低，但主执行线程的同步 H2D 减少能够转化为端到端收益。

建议后续配置实验优先做 planned 起点 A/B，而不是一开始全量 planned：

| 方案 | 配置思路 | 预期观察 |
| --- | --- | --- |
| A | 默认 DP | 作为当前基线。 |
| B | manual plan 覆盖 `[200,377)` | 比默认 DP 多纳入一段后段输入，观察 session run time 是否继续下降。 |
| C | manual plan 覆盖 `[180,377)` | 进一步扩大 planned 后缀，观察是否出现 wait 拖尾。 |
| D | manual plan 覆盖 `[160,377)` | 验证更激进 planned 后缀的边界。 |

若不使用 manual plan，而是调默认 DP 建模参数，优先尝试降低 `h2d_item_us` 到 `10 us` 或 `8 us`，
也可以小幅提高 `compute_op_us` 到 `3-4 us`。这会让 DP 对小输入 planned 更积极。调参后仍需同时观察
`avg session run time`、`h2d+d2h+execute`、worker `host_memcpy_sync_us` 和新增 `EVENT_WAIT`，避免把
首批 consumer 过早的输入纳入 planned 后造成同步链拖尾。

#### JD model7 网络

JD model7 是另一个基于 `ExecuteGraphWithStreamAsync` 的真实网络用例，本轮同样使用 host placement
输入验证 worker 方案。测试执行 100 轮，单线程执行，对比关闭 overlap 与默认 DP 开启 overlap 的端到端
耗时和 profiling 阶段拆分。

| 场景 | 配置 | 平均 session run time | H2D/InputCopy 区间 | ModelExecute/NN 区间 | D2H 区间 |
| --- | --- | ---: | --- | --- | --- |
| Baseline | 关闭 overlap | 5.523 ms | 稳态约 0.52-0.62 ms，首轮约 0.71 ms | 稳态约 14-56 us，首轮约 236 us | 稳态约 0.16-0.28 us |
| Default DP | `ge.compile.inputH2DOverlap=1` | 5.473 ms | 稳态约 0.41-0.55 ms，首轮约 0.57 ms | 稳态约 16-56 us，首轮约 250 us | 稳态约 0.18-0.35 us |

相比关闭 overlap，默认 DP 在该次实测中端到端 `avg session run time` 下降约 `0.050 ms`，收益约
`0.9%`。该网络本身 H2D/InputCopy 区间较短，默认 overlap 能降低主执行线程 H2D，但端到端收益被较小的
绝对 H2D 占比限制，整体表现为轻微正收益、接近持平。

默认 DP 选择和执行期 worker summary 如下：

| 指标 | 观测值 | 说明 |
| --- | ---: | --- |
| `base_group_count / input_count` | 68 / 68 | 编译期输入 copy base group 数。 |
| `planned_group_count / planned_base_group_count` | 2 / 24 | DP 选择 2 段 planned range，覆盖 24 个 base group。 |
| legacy group/input | 44 / 44 | 未 planned 输入仍在模型执行前走 legacy 同步 H2D。 |
| legacy bytes | 276,032 B | 约 269.6 KiB。 |
| `planned_bytes / copy_bytes` | 488,544 / 487,776 B | worker 实际拷贝约 476.3 KiB planned 输入。 |
| `copy_call_count` | 2 | worker 侧 2 次 batch H2D。 |
| `batch_copy_call_count / batch_copy_item_count` | 2 / 24 | 2 个 planned group 均通过 batch copy 覆盖。 |
| `record_event_count` | 2 | 模型内需要等待的 planned group 数。 |
| worker `host_memcpy_sync_us` | 约 0.47-0.68 ms | worker 线程内同步 H2D 耗时。 |
| worker `max_copy_bytes` | 422,240 B | 单个 planned group 的最大实际拷贝字节数。 |

编译期默认 DP 选择的 planned range 为：

| planned range | base group range | input count | bytes | wait point | 建模结论 |
| --- | --- | ---: | ---: | --- | --- |
| 0 | `[44,64)` | 20 | 422,880 B | `lambda_2/concat` | `estimate_exposed_delay_us=0`，预计可被前序计算覆盖。 |
| 1 | `[64,68)` | 4 | 65,664 B | `lambda_1/concat_replace` | `estimate_exposed_delay_us=6 us`，存在轻微暴露延迟。 |

该数据说明：JD model7 的默认 DP 已经把后段较大的 embedding 输入放入 worker，模型执行前 H2D 区间从约
`0.56 ms` 降到约 `0.46 ms`。但 baseline H2D 总量不大，且 planned worker H2D 本身约 `0.5-0.7 ms`，
收益窗口有限。后续配置调优应以 no-regression 为主，不建议大幅扩大 planned 范围到早期 consumer；
如果要验证边界，可以优先排除第二段 `[64,68)` 或提高 planned 起点，只保留 `[44,64)`，观察
`lambda_1/concat_replace` 对应 wait 是否消失且端到端是否更稳定。

#### 单流 DP 默认策略

默认策略在单 compute stream 场景下使用 DP，自动决定哪些输入保留模型执行前同步 H2D，哪些输入进入 planned H2D，以及 planned 输入如何成组。配置文件仍可用于 profiling 后人工收窄 planned 范围，也可只配置 `dp_estimation` 调整估算参数。

DP 的目标函数：

```text
Minimize:
  sync_h2d_us(legacy_inputs)
  + compute1_us
  + sum(max(0, planned_h2d_us(group_i) - cover_compute_us(group_i)))
  + event_us(planned_groups)
```

约束：

- Compute1 依赖模型执行前同步 H2D，不能遮盖自身依赖的输入拷贝。
- H2Dgroup_i 只能被其 first consumer 之前的 Compute_i 遮盖。
- default DP 使用编译期 `stream_num_ <= 1` 作为保守单流判断；多流或含附属流场景打印 warning 并回退 legacy，不生成 planned plan。
- planned wait point 必须在单 logical stream 上；manual plan 不受 default DP 的单流建模限制，由用户基于 profiling 配置。
- batch copy 仍按 item 粒度估算成本，不按 group 总字节一次性估算，避免低估小块多 item 网络。

可配置的估计值包括：

| 参数 | 初始值 | 说明 |
| --- | ---: | --- |
| `compute_op_us` | 2 us/op | 无 profiling cost 时，单流 compute window 内每个可执行算子的估计耗时。 |
| `compute_scale` | `1/2`、`1/3`、`1/4`、`1/5` 扫描 | 保守压低 compute 估计，用于校准默认值。 |
| `h2d_peak_bandwidth_gbps` | A2/A3: 32, A5: 64 | 平台 H2D 峰值带宽估计。 |
| `h2d_large_alpha` | 0.31 | item 大于 8 MB 时的有效带宽系数。 |
| `h2d_mid_alpha` | 0.15 | item 64 KB 到 8 MB 时的有效带宽系数。 |
| `h2d_small_us` | 6 us/item | item 小于 64 KB 时的固定耗时。 |
| `event_us` | 1 us/event | 每个 planned wait point 的 record/wait 额外开销。 |
| `batch_copy_base_us` | 待校准 | `aclrtMemcpyBatch` 单次 API 固定成本。 |

这些参数首期只作为内部穿刺配置；只配置 `dp_estimation` 时仍走默认 DP。稳定后应固化默认值，避免把过多调参项暴露给普通用户。

# 接口设计

### 新增/修改接口描述

不新增用户 Run API。新增编译期 GE option：

```text
ge.compile.inputH2DOverlap=1
```

ATC 命令行对应参数：

```text
--input_h2d_overlap=1
```

取值语义：

| 取值 | 语义 |
| --- | --- |
| `0` / 空值 | 关闭，不生成 feature OM。 |
| `1` | 开启，编译期尝试生成 feature OM；开启不承诺性能收益。 |
| 文件路径 | 开启，并使用该 JSON 配置文件过滤 planned 范围。 |

ATC 命令行可以直接传同一个参数：

```text
--input_h2d_overlap=1
--input_h2d_overlap=/path/to/input_h2d_overlap.json
```

raw options 示例：

```json
{
  "compile options": {
    "global": {
      "ge.compile.inputH2DOverlap": "/path/to/input_h2d_overlap.json"
    }
  }
}
```

正式加载执行阶段不提供单独 runtime 开关。OM 携带 `_ge_input_h2d_overlap_plan` 时启用；没有该 attr 时走旧路径。

配置文件只影响编译期 planned 输入选择，不影响单输入正确性检查和硬件资源上限。过滤分两层：先在 candidate input 阶段按 input 和 wait point 条件筛选 planned 输入，再在 copy group 合并后按 topo/bytes 条件筛选 group。`copy_stream_record_count` 等可查询硬件上限不能绕过。worker sync 方案下，H2D 由常驻 host worker 调同步拷贝 API，copy stream 上动态入队的是 record event，因此该硬件 task 上限按 `record_event_count` 检查，不把 H2D API 调用次数计入 copy stream task。

配置文件字段如下：

| 字段 | 类型 | 语义 |
| --- | --- | --- |
| `include_input_indexes` | 整数数组 | input 白名单。命中输入 index 的 input 允许进入 plan。 |
| `exclude_input_indexes` | 整数数组 | input 黑名单。命中输入 index 的 input 不进入 plan。 |
| `include_input_names` | 字符串数组 | input 白名单。命中 Data 节点名的 input 允许进入 plan。 |
| `exclude_input_names` | 字符串数组 | input 黑名单。命中 Data 节点名的 input 不进入 plan。 |
| `include_wait_points` | 字符串数组 | wait point 白名单。若某 input 的任一 first consumer 节点名命中，则该 input 允许进入 plan；该 input 的所有 first consumer wait 仍完整保留。 |
| `exclude_wait_points` | 字符串数组 | wait point 黑名单。若某 input 的任一 first consumer 节点名命中，则该 input 整体不进入 plan。 |
| `min_first_consumer_topo` / `max_first_consumer_topo` | 非负整数 | group 范围过滤。保留 first consumer topo 在范围内的 group。 |
| `min_group_bytes` / `max_group_bytes` | 非负整数 | group 字节数过滤；`max_group_bytes=0` 表示不限制。 |
| `manual_plan.planned_ranges` | 对象数组 | 专家模式完整计划。每个 range 使用 `[begin,end)` 指定连续 base group 合并为一个 planned group；未覆盖的 base group 保持 legacy。 |

组合规则：

- input 黑名单和 wait point 黑名单优先；任一命中都会剔除对应 input。
- 未配置任何 include 字段时，所有未命中黑名单的 input 都可进入 plan。
- 配置任一 include 字段时，input 需要命中 input 白名单或 wait point 白名单之一，才可进入 plan。
- wait point 白名单只决定 input 是否进入 plan，不会裁剪 wait point 集合；一个 input 进入 plan 后，其所有 first consumer 都会添加 wait，保证正确性。
- topo/bytes 范围字段在重新成组后生效，与 input/wait 过滤结果为“与”关系。
- 配置 `manual_plan` 时，跳过默认 DP，完全按 `planned_ranges` 生成 planned group；range 之外的 base group 不进入 planned plan。
- `manual_plan.planned_ranges` 的 group index 对应 DFX 日志中的 `default dp group[i]` 或 plan 构建前 base group 顺序。range 必须满足 `begin < end`、边界不超过 base group 数、不同 range 不重叠；运行期仍保留 merge-H2D prepared 保护。

示例配置：

```json
{
  "min_first_consumer_topo": 1300,
  "min_group_bytes": 262144,
  "exclude_wait_points": ["imported/Vn7qBHdZzK"],
  "include_input_indexes": [181, 254, 250],
  "exclude_input_names": ["_arg_imported/fsm0Ck1QGl_0_254_0_arg"]
}
```

专家模式完整计划示例：

```json
{
  "manual_plan": {
    "planned_ranges": [
      { "begin": 0, "end": 2 },
      { "begin": 4, "end": 5 }
    ]
  }
}
```

该配置表示：

```text
base group 0,1 合并为一个 planned group；
base group 4 单独作为一个 planned group；
base group 2,3 保持模型执行前 legacy 同步 H2D。
```

### Run 接口影响

| 接口 | 内部路径 | planned H2D 行为 | host 输入生命周期 |
| --- | --- | --- | --- |
| `RunGraph` | `NnExecute(async_mode=false)` | 主执行线程先处理未 planned 输入，再提交 worker 请求并触发模型执行；worker 完成 H2D 后 record event | 保持到 `RunGraph` 返回 |
| `RunGraphWithStreamAsync` | `NnExecute(async_mode=true)` | 主执行线程先处理未 planned 输入，再提交 worker 请求并触发模型执行；copy stream 仅用于 record event，不复用用户传入 stream 做 H2D | 保持到用户对传入执行 stream 调用 `aclrtSynchronizeStream` 成功返回 |
| `RunGraphAsync` | 后台 `DavinciModel::Run` | 后台执行线程先处理未 planned 输入，再提交 worker 请求并触发模型执行；callback 前模型执行完成 | 保持到 callback |

ACL 同步/异步模型执行入口最终也会进入 `NnExecute`，按同步或异步完成边界处理。worker 按 group 完成同步 H2D 后 record event，模型内 `EventWait` 保证消费前等待 H2D 完成；host 输入生命周期仍按上表的用户可见完成边界要求。

### 接口检查项

| 检查项 | 结论 |
| --- | --- |
| 是否需要接口评审 | 需要，涉及新增编译期 option 和 OM 内部 attr。 |
| 是否改变用户 API | 不改变。 |
| 是否改变用户输入生命周期 | 只在 planned host 输入的异步接口上需要明确到异步完成边界。 |
| 是否需要资料说明 | 需要说明 option、支持范围、异步 host 输入生命周期。 |
| 是否需要测试用例 | 需要覆盖 option、三类 RunGraph 接口、错误路径和性能负向场景。 |

# 软件设计

### 关键数据结构

```cpp
struct InputCopyItem {
  uint32_t input_index;
  uint32_t allocation_id;
  uint64_t allocation_offset;
  uint64_t size;
};

struct WaitPoint {
  uint32_t stream_id;
  uint32_t event_id;
  uint32_t wait_task_id;
};

struct InputCopyGroup {
  std::vector<InputCopyItem> inputs;
  std::vector<WaitPoint> wait_points;
};

struct InputH2DOverlapPlan {
  uint32_t version;
  uint32_t copy_stream_id;
  std::vector<InputCopyGroup> groups;
};
```

plan 只保存模型内逻辑资源索引和输入 index，不保存用户 host 指针、运行期 stream handle 或 event handle。

### 关键技术/算法

核心取舍有三点：

1. H2D 下发在执行期完成。用户 host src 每次执行才知道，首期由 `DavinciModel` 在执行期下发 H2D，模型内 task 只负责等待 ready event。
2. 等待点放在 first consumer 前。这样未消费到该输入的前序计算可以先执行。
3. 开启 option 不等于收益承诺。编译期只保证依赖和资源检查，真实收益依赖模型结构，必要时通过配置收窄 planned 范围。
4. worker 不改变编译期 plan，只替换执行期 H2D API 所在线程。

### 流程设计

```text
Build:
  first consumer 分析
  生成 pending plan
  登记 external wait request
  插入 EventWait
  追加 copy stream
  写 _ge_input_h2d_overlap_plan

Load:
  创建模型 stream/event
  解析和校验 runtime plan
  创建常驻 H2D worker

Execute:
  刷新模型参数
  原路径处理未 planned 输入
  提交 planned H2D 请求给 worker
  rtModelExecute
```

worker 按 copy group 执行同步 `aclrtMemcpy` 或同步 `aclrtMemcpyBatch`，完成 H2D 后 record event，模型内 wait task 负责依赖同步。

### 对子模块的修改

- `compiler/graph`：新增输入依赖分析和 plan 生成。
- `compiler/graph/build/stream`：复用 event 管理机制插入 first consumer wait，保证 event id 连续。
- `runtime/v1/graph/load/model_manager`：`DavinciModel` 解析 runtime plan，并在执行前调度 planned H2D。
- `graph_metadef/proto/task.proto`：不新增字段，plan 通过 `ge::Model` 通用 attr 承载。

### 错误处理

#### 系统错误

- 编译期单输入不满足正确性条件：该输入不进 plan。
- 整图不满足收益或资源条件：不生成 feature OM。
- feature OM 加载期校验失败：加载失败。
- worker 内部 H2D 或 record event 失败：记录错误并阻止后续请求继续提交；异步入口在用户同步执行 stream 或 callback 前返回失败。

#### 接口错误

- option 值非法：按现有 option 校验返回错误。
- planned 输入执行期不是 host placement：返回参数错误，不做 fallback。
- 异步接口中用户提前释放 planned host 输入：属于用户未满足接口约束。

# 安全检查

### 编码军规

实现需遵循仓内 C++ 编码规则，执行热路径避免无必要的动态分配、字符串构造、时间戳和高频日志。

### 编码检查项

| 检查项 | 是否涉及 | 说明 |
| --- | --- | --- |
| 资源生命周期管理 | 是 | copy stream/event 随 `DavinciModel` 资源创建和释放。 |
| 新线程 | 是 | feature OM 加载期创建常驻 H2D worker；worker 生命周期绑定 `DavinciModel`，执行失败需要回传到对应 Run 调用。 |
| 高频日志 | 是 | 执行期不按 input 打 INFO；每轮 planned H2D summary 使用 DEBUG；编译期只在 plan 准入时打印摘要。 |
| 数值安全 | 是 | plan 字段解析需校验范围和溢出。 |

# 兼容性检查

- 老 OM + 新 runtime：没有 plan attr，保持旧路径。
- feature OM + 新 runtime：解析并强校验 plan。
- feature OM + 老 runtime：不承诺前向兼容。
- option 默认关闭，现有模型行为不变。

# DT设计

### 测试边界

入口覆盖静态 Shape 模型编译、加载、`RunGraph`、`RunGraphWithStreamAsync`、`RunGraphAsync`。出口检查结果正确、worker H2D 顺序正确、event wait 生效、worker 错误能回传。

### 测试设计

- Analyzer UT：多输入、多 consumer、多 stream、透传节点、无法证明 first consumer。
- Builder UT：option off/on、单 group/小 planned 字节可生成 plan、event/wait 超过资源上限、copy stream record 超过 normal stream 单流 task 上限、配置 include/exclude input 和 wait point 生效、plan attr 写出。
- Runtime UT：plan 解析、planned 输入跳过旧 H2D、非 host placement 报错、worker H2D/record 失败可回传、多次顺序执行。
- ST：三类 RunGraph 接口、同步和异步输入生命周期、大输入可 overlap、配置收窄 planned 范围。
- 性能：比较 option 开关下端到端耗时，结合 ACL API timeline、worker summary 和 msprof device timeline 判断是否真实 overlap；覆盖收益样例和 PB1 这类负收益样例。

# 一致性校验

- 概念一致性：planned H2D、copy group、copy stream、wait point 在全文含义一致。
- 状态完备性：普通 OM、feature OM、加载失败、worker 执行失败都有明确处理。
- 接口完备性：编译 option、OM attr、三类 RunGraph 入口、异步输入生命周期均已说明。
- 层次一致性：编译期负责分析和生成 plan，运行期只消费 plan 和本次输入地址，不反向依赖 `ComputeGraph`。
- 交叉特性：静态执行、流分配、zero-copy、内存约束、RT2 边界均已检查。

# 设计文档检查结果

- [x] 已按 `docs/guidelines/design_document_template.md` 覆盖目的、范围、需求、性能、接口、软件设计、安全、兼容性和 DT。
- [x] 已按 `docs/guidelines/cross_feature_check.md` 覆盖静态 Shape、动态 Shape、动态 Shape 静态子图、离线和在线场景。
- [x] 已检查 `known_shape_runtime.md`、`known_shape_executor.md`、`zero_copy.md`、`memory-constraints.md`、`stream_allocator.md`、`rt2_runtime.md` 和 `graph_split.md` 的相关约束。
- [x] 本简化版保留外部评审需要的信息，省略实现切片、代码证据和性能观测明细。

# 附录：单流 DP 状态转移示例

本节用 5 个候选 H2D group 说明默认 DP 如何同时支持“多段 planned”和“中间夹 legacy”，以及剪枝如何影响状态集合。

假设候选 group 为：

```text
g0, g1, g2, g3, g4
```

DP 桶含义：

```text
dp[i] = 已经处理完前 i 个 group 后，保留下来的候选状态集合
```

每个状态记录：

```text
sync_us               主线程 legacy 同步 H2D 累计耗时
worker_us             worker planned H2D + event 累计耗时
max_delay_us          planned H2D 到 wait point 时暴露出的最大拖尾
planned_group_ranges  已选择的 planned 连续区间
```

初始状态：

```text
dp[0] = { sync=0, worker=0, max_delay=0, ranges=[] }
```

从 `dp[0]` 出发，可以生成：

```text
legacy g0      -> dp[1]
planned [0,1)  -> dp[1]
planned [0,2)  -> dp[2]
planned [0,3)  -> dp[3]
planned [0,4)  -> dp[4]
planned [0,5)  -> dp[5]
```

如果目标路径选择 `planned [0,2)`，则状态进入 `dp[2]`：

```text
sync=0
worker=cost([0,2)) + event([0,2))
ranges=[[0,2)]
```

当外层循环走到 `g2` 时，DP 会遍历 `dp[2]` 中所有未被剪枝的状态。对上述状态继续转移：

```text
legacy g2      -> dp[3]
planned [2,3)  -> dp[3]
planned [2,4)  -> dp[4]
planned [2,5)  -> dp[5]
```

若选择 `legacy g2`，进入 `dp[3]`：

```text
sync=cost(g2)
worker=cost([0,2)) + event([0,2))
ranges=[[0,2)]
```

继续选择 `legacy g3`，进入 `dp[4]`：

```text
sync=cost(g2) + cost(g3)
worker=cost([0,2)) + event([0,2))
ranges=[[0,2)]
```

最后从 `dp[4]` 选择 `planned [4,5)`，进入 `dp[5]`：

```text
sync=cost(g2) + cost(g3)
worker=cost([0,2)) + event([0,2)) + cost([4,5)) + event([4,5))
ranges=[[0,2), [4,5)]
```

因此，当前 DP 支持如下解：

```text
planned [0,2) + legacy g2 + legacy g3 + planned [4,5)
```

但不支持把不连续 group 合成同一个 planned group，例如：

```text
planned group = g0 + g2 + g4
```

#### 多状态和剪枝

`dp[i]` 通常不是唯一状态，而是一组 Pareto 状态。外层循环到 `i` 时，代码会对 `dp[i]` 中每个状态分别执行转移，生成新状态后放入目标桶并立即剪枝。

例如 `dp[2]` 中同时存在：

```text
状态 A:
sync=0
worker=120
max_delay=0
ranges=[[0,2)]

状态 B:
sync=40
worker=60
max_delay=0
ranges=[[0,1)]
```

对 `g2` 转移时，A 和 B 都会继续扩展：

```text
A + legacy g2      -> dp[3]
A + planned [2,3)  -> dp[3]
A + planned [2,4)  -> dp[4]

B + legacy g2      -> dp[3]
B + planned [2,3)  -> dp[3]
B + planned [2,4)  -> dp[4]
```

新状态加入目标桶时按三维支配关系剪枝：

```text
lhs.sync_us >= rhs.sync_us
lhs.worker_us >= rhs.worker_us
lhs.max_delay_us >= rhs.max_delay_us
```

如果新状态三项都不优于已有状态，则丢弃；如果新状态三项都不差于某些旧状态，则删除旧状态。若目标桶状态数超过上限，再按当前目标函数：

```text
sync_us + max_delay_us
```

保留成本较小的前 N 个状态。这样可以在 `sync_us`、`worker_us` 和 `max_delay_us` 之间保留必要 tradeoff，同时避免状态数爆炸。

# 变更历史

## 377 输入实测记录

- 场景：实际网络在 group 合并和 batch H2D 优化前，开启后生成 377 个 copy group、377 个 planned input、377 个 wait point，planned H2D 约 20.9 MB。
- 现象：运行期 plan 加载成功，执行期下发 377 次 H2D API 和 377 次 record event；未采用的单线程 direct async 对比路径 host 侧 launch 约 61.7 ms，其中 memcpy async API 累计约 42.2 ms，record event 累计约 13.9 ms。
- 指针属性：summary 诊断显示 377 个 planned src 全部为 `ACL_MEM_LOCATION_TYPE_UNREGISTERED`，`host/host_numa/device` 计数均为 0。
- mbuf 观测：`ENABLE_MBUF_ALLOCATOR=1` 后 TF adapter 有大块 `MbufAllocator` 分配，但 GE 收到的 planned src 仍全部 unregistered。
- pinned 验证：adapter 侧临时 `aclrtMallocHost` 后，377 个 planned src 全部变为 `ACL_MEM_LOCATION_TYPE_HOST`；host launch 降至约 31.4 ms，memcpy async API 累计降至约 17.9 ms，record event 仍约 12.7 ms。
- group 合并和 batch H2D 验证：替换 `libge_compiler.so` 和 `libdavinci_executor.so` 后，同一网络 `group_count` 从 377 降至 63，`record_event_count` 降至 63。未采用的单线程 direct async 对比路径执行期 H2D API `copy_call_count` 降至 63，其中 8 次单输入 `aclrtMemcpyAsync`，55 次 `aclrtMemcpyBatchAsync` 覆盖 369 个 input item；host launch 约 17.7 ms，memcpy async API 累计约 15.2 ms，record event 约 2.2 ms。
- 判断：这不是 GE load/DoTaskSink 未完成导致的毛刺；planned H2D 路径已工作。unregistered/pageable host 输入是 memcpy async API 偏慢的重要原因；group 合并显著降低 record event 固定开销，batch H2D 继续减少 H2D API 次数，但 batch API 自身仍有固定开销，收益不按调用次数线性下降。
- 跟进：最终方案采用 worker 同步 H2D；GE 侧已按 copy group 接入 batch H2D，并先落地受限同 stream 相邻 copy group 合并以减少 event/wait 数。PB1 当前建议先用 `ge.compile.inputH2DOverlap=/path/to/config.json` 收窄中后段 group，例如 `min_first_consumer_topo` 从 1316、1442、1492 三档逐步试验，避免把关键同步链变慢。
- 最新状态：PB1 已补默认 DP 和 merge-H2D prepared 策略。planned merge input 不再打碎原 merge-H2D，也不再由 worker 重复拷贝；最新实测中 `legacy_range_count=1`、`copy_input_count=44`、`skip_prepared_input_count=28`，`h2d+d2h+execute` 从关闭 overlap 的 `12.584 ms` 降至开启后的 `10.720 ms`。

| 日期 | 变更内容 | 原因 |
| --- | --- | --- |
| 2026-06-11 | 新增外部评审简化版 | 原设计文档信息较全，但实现细节偏多，不适合评审快速阅读 |
| 2026-06-11 | 精简重复段落，明确默认准入阈值 | 避免“太少/太小”等不可验证表述 |
| 2026-06-11 | 增加 planned H2D 与 compute stream 并行时序图 | 说明 copy group 与 first consumer wait 的关系 |
| 2026-06-17 | 记录 377 输入实测 case | 补充大输入数场景下的 profiling 现象和后续诊断口径 |
| 2026-06-18 | 更新 pinned host 验证结论 | 确认 pageable host 与 copy/event 数量分别对应 memcpy API 和固定调度开销 |
| 2026-06-18 | 增加受限相邻 group 合并说明 | 先减少同 stream 小跨度 group 的 event/wait 调度开销 |
| 2026-06-22 | 增加按 copy group 的 batch async H2D 说明 | 使 copy group 同时作为同步单元和 H2D API 调用单元 |
| 2026-06-22 | 补充 377 输入 group 合并和 batch H2D 实测结果 | 确认 copy/event 次数下降和 host 侧耗时变化 |
| 2026-06-23 | 补充全下沉、未采用单线程下发、worker 三种实现路径取舍 | 明确 H2D 二级地址刷新和 pageable host fallback 对方案选择的影响 |
| 2026-06-24 | 外部口径收敛到 worker 方案，移除策略分层描述 | 当前处于临时代码开发阶段，无历史兼容包袱，接口语义收敛为关闭/开启/配置调优 |
| 2026-07-01 | 补充 PB1 最新默认 DP 和 merge-H2D prepared 实测 | 说明保留整块 merge-H2D、worker 只拷贝非 merge planned 输入后的正向收益 |
