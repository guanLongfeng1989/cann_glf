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
- 执行期 placement 为 host 的模型输入；正式性能路径要求源地址来自 page-locked host 内存，典型方式是用户通过 `aclrtMallocHost` 申请输入 buffer，并按本章 Run 接口生命周期要求保持有效。

不支持范围：

- 动态 Shape RT2 主执行流程。
- 动态 Shape 中的静态子图透传本特性 plan。
- device placement 输入的 D2D overlap。
- 普通 `malloc/new` 或框架默认 pageable host buffer 的正式性能路径；这类地址可能让 async H2D 在 RTS API 层退化为同步拷贝，不承诺 overlap 收益。

首期实现选择：

- 用户 host 输入 H2D 不表达为模型内 memcpy task；本次执行的 host src 由 `DavinciModel` 在执行期取得。
- 执行期单线程 direct async H2D 路径：执行线程在模型执行触发前，将 planned H2D 和 record event 入队到内部 copy stream。
- 双线程 sync worker 路径由临时环境变量控制，用于验证 host 侧 H2D 下发与模型执行触发并行化是否能改善端到端耗时。

## 实现路径取舍

围绕 host 输入 H2D 与模型计算流水，当前评估过三种路径：

| 方案 | 核心流程 | 优点 | 当前限制 |
| --- | --- | --- | --- |
| 全下沉 | 编译期把 H2D copy 表达为模型内 copy task；加载时随模型 task 下发；执行期只刷新本轮输入地址并调用 `rtModelExecute`。 | 最接近 Task Sink 语义，H2D task 和 compute task 都由模型流调度，host 主线程不逐个下发 H2D API。 | 现有 GE/runtime 的可刷新 memcpy task 只支持 D2D 地址刷新，无法完成每轮 host src 的 H2D 二级地址刷新；需要 runtime 提供 H2D refreshable memcpy task。 |
| 执行期单线程下发 | 执行线程先在内部 copy stream 调 `aclrtMemcpyAsync`/batch copy 和 record event，再调用 `rtModelExecute`。 | 不依赖新增 runtime task 类型；page-locked host 输入下具备 copy stream 与 compute stream 流水的基础。 | host 侧 H2D enqueue 和 record event 仍串在 `rtModelExecute` 前；若模型很快到首个 wait，device 侧 copy/compute overlap 窗口不足，端到端收益可能被抵消。普通 `malloc/new` pageable host 输入还可能让 async H2D 在 RTS API 层退化为同步行为。 |
| 执行期双线程 | 加载期创建常驻 H2D worker；执行期主线程提交模型执行，worker 线程按 copy group 负责同步 H2D copy 和 record event，模型内 wait 保证依赖。 | H2D API 阻塞主要发生在 worker，主执行线程可以更早触发模型；可验证 host 侧 H2D 下发与模型执行触发并行化的收益。 | 增加线程生命周期、错误回传、event 顺序和输入生命周期管理复杂度；收益仍取决于模型内 wait 前是否有足够 compute 覆盖 H2D。 |

当前阶段以第二、第三种方案的数据对比作为收敛依据。第一种方案依赖 runtime 补齐 H2D 可刷新模型 task 能力；第二种方案实现简单但未并发 host 侧下发链路；第三种方案需要补齐工程化约束，但在样例上已经体现出验证价值。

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
| 加载期 | `DavinciModel` 解析 plan，校验 copy stream、event、wait task 和输入目标内存。 |
| 执行期 | 未 planned 输入走原路径；正式 direct async 路径在内部 copy stream 上按 group 入队 H2D 和 record event；sync worker 穿刺路径由 worker 完成 H2D 后再 record event。 |

## 设计约束

- 默认关闭，用户必须通过编译期 option 允许生成优化计划。
- 不新增用户 Run API，不要求用户传入额外 stream。
- `rtModelExecute` 仍然只调用一次。
- copy stream 和 event 随模型资源统一创建和释放。
- plan 一旦写入 OM，执行期不能静默忽略；加载或执行发现不一致时直接报错。
- planned 输入执行期必须是 host placement。

## 假设和依赖关系

- 编译期能够证明某个输入的 first consumer，并能在该 consumer 之前插入 `EventWait`。
- 输入目标 device slice 能在加载期解析到稳定的模型内存位置。
- planned host 输入需要保持到用户可见的模型执行完成边界：`RunGraphWithStreamAsync` 为用户对传入执行 stream 调用 `aclrtSynchronizeStream` 成功返回；`RunGraphAsync` 为本次 callback 触发。
- 首期正式支持 GE Session 前端，并要求 planned host 输入来自 page-locked host 内存，例如用户通过 `aclrtMallocHost` 申请的地址。
- sync worker 为临时验证路径，不改变对外生命周期要求，也不替代正式 pinned host 性能路径。
- 老 runtime 不承诺加载带本特性 plan 的 feature OM。

# 特性1需求分析&设计

## 整体介绍

```text
现有路径：
  CopyModelData 全部准备输入 -> rtModelExecute

优化路径：
  编译期写入 plan 和 EventWait
  执行期先处理未 planned 输入
  direct async 路径：copy stream 入队 planned H2D 和 record event
  rtModelExecute 触发模型
  compute stream 在 first consumer 前 wait event
```

并行关系如下：

```mermaid
sequenceDiagram
    participant Host
    participant Copy as copy stream
    participant Compute as compute stream

    Host->>Host: 处理未 planned 输入
    Host->>Copy: 入队 H2D(group0)
    Host->>Copy: 入队 record(event0)
    Host->>Copy: 入队 H2D(group1)
    Host->>Copy: 入队 record(event1)
    Host->>Compute: rtModelExecute

    Copy-->>Copy: H2D(group0)
    Copy-->>Copy: record(event0)
    Compute-->>Compute: wait(event0)
    Compute-->>Compute: consume group0

    par 后续输入 H2D
        Copy-->>Copy: H2D(group1)
        Copy-->>Copy: record(event1)
    and 前序计算
        Compute-->>Compute: compute stage0
    end

    Compute-->>Compute: wait(event1)
    Compute-->>Compute: consume group1
```

收益来自后续 copy group 的 H2D 与前序 compute 并行。它不是让多个 H2D 互相并行，也不是把多个输入合成一段连续 memcpy；多输入 group 通过 batch API 一次入队多个 copy item。

sync worker 穿刺路径保持相同的模型内 wait 依赖，但 H2D API 在 worker 线程执行；单输入 group 调同步 `aclrtMemcpy`，多输入 group 调同步 `aclrtMemcpyBatch`，主要用于验证 pageable host 输入下 host API 并发是否有效。

## 功能需求

| 需求 | 设计 | 边界 |
| --- | --- | --- |
| 输入依赖分析 | 从模型输入向后追踪，找到真正读取该输入 device 数据的 first consumer；同一 stream 只保留最早 wait point。 | 若编译期追踪不到会读取该输入 device 数据的具体模型 task，或不能把 `EventWait` 插到该 task 之前，该输入不进入 plan。 |
| 分批 H2D 调度 | 按 first consumer 时机划分 copy group；正式 direct async 路径在内部 copy stream 上按 group 顺序入队。 | group 是同步单位和 H2D API 调用单位；direct async 路径单输入 group 调 `aclrtMemcpyAsync`、多输入 group 调 `aclrtMemcpyBatchAsync`；sync worker 穿刺路径单输入 group 调同步 `aclrtMemcpy`、多输入 group 调同步 `aclrtMemcpyBatch`。 |
| 局部等待 | 在 first consumer 前插入 `EventWait`，让未消费该输入的前序计算先执行。 | 不同 compute stream 使用独立 event，避免 event reset 互相影响。 |

## 非功能需求

| 类型 | 要求 |
| --- | --- |
| 可维护性 | 编译期 plan 生成、模型内 wait 插入、运行期 H2D 调度分层实现；运行期不持有编译期图对象。 |
| 可测试性 | 依赖分析、plan 序列化、runtime plan 解析、H2D 入队、event wait、错误路径分别测试；性能收益通过端到端耗时和 msprof timeline 验证。 |
| 可移植性 | 不按芯片型号写分支；平台能力不足或 `auto` 准入失败时不生成 feature OM。 |
| 可靠性 | plan 解析失败、stream/event 索引非法、wait task 不匹配、direct async planned H2D 入队失败都直接报错，不降级成普通 OM 执行。 |
| 平台化要求 | direct async H2D 与 staging H2D 的可用性和性能差异以 ACL/RTS 正式契约和性能验证为准。 |

### 特性交叉分析

| 场景 | 适用性 | 说明 |
| --- | --- | --- |
| 静态 Shape | 适用 | 首期主场景，影响 v1 `DavinciModel` 输入准备和模型内等待。 |
| 动态 Shape | 不适用 | 首期不改 RT2 主执行流程。 |
| 动态 Shape 静态子图 | 暂不适用 | 首期不跨 v2 到 v1 传递 plan；后续扩展需补充边界传递。 |
| 离线场景 | 适用 | 编译 option 开启且 plan 通过准入后，OM 携带 plan attr、wait task、copy stream/event 资源。 |
| 在线场景 | 适用 | GE Session 在线编译执行路径适用；框架 Adapter 若要纳入首期正式支持，需要透传编译 option，并向 GE 传入 page-locked host 输入。 |

# 性能

### 模型编译时长

新增分析只在 option 开启时运行，复杂度按图规模线性控制。默认关闭时不影响现有编译流程。

### OM大小和加载占用内存

feature OM 会增加 plan attr、`EventWait` task、event 和一条 copy stream 资源。默认关闭时没有新增占用。

### 执行性能

`auto` 策略按固定准入规则决定是否生成 feature OM。当前没有单独的 `planned_input_count` 阈值；输入个数只通过 copy group 数、总字节数和 copy stream 入队数间接影响准入。

| 指标 | 当前阈值 | 不满足时的处理 |
| --- | --- | --- |
| `copy_group_count` | 至少 2 个 | 不生成 feature OM，保持原输入准备路径。 |
| `planned_total_bytes` | 至少 128 bytes | 不生成 feature OM。 |
| `non_first_group_bytes` | 至少 128 bytes | 不生成 feature OM。 |
| `first_group_bytes / planned_total_bytes` | 不超过 75% | 不生成 feature OM。 |
| `event_wait_count` | `auto` 不超过 512 | `auto` 不生成 feature OM；`force` 可绕过该策略阈值。 |
| `copy_stream_enqueue_count` | 不超过 normal stream 单流 task 上限 | 不生成 feature OM；`force` 也不能绕过。 |

其中 `copy_stream_enqueue_count = copy_group_count + event_wait_count`。运行期以 copy group 为 H2D API 调用单元：单输入 group 调 `aclrtMemcpyAsync`，多输入 group 调 `aclrtMemcpyBatchAsync`；每个 wait point 对应一次 record event。当前编译期会对单 wait point、同 logical stream、距离较近且规模受控的相邻 copy group 做保守合并，减少 event/wait 数。`force` 只绕过收益阈值和 512 个 event/wait 的 `auto` 策略阈值，不绕过正确性检查和可查询硬件限制。

相邻 copy group 合并约束如下：

| 合并参数 | 当前取值 | 说明 |
| --- | --- | --- |
| wait point 数 | 仅支持单 wait point group | 不合并多 stream 或多 wait point group。 |
| logical stream | 必须相同 | 合并后仍只在同一 consumer stream 的最早 wait point 等待。 |
| consumer topo span | 不超过 64 | 避免把消费时机相距太远的输入强行放到同一 group。 |
| merged input count | 不超过 8 | 限制单次 batch copy item 数和等待范围。 |
| merged group bytes | 不超过 1 MB | 避免较早 consumer 被过大的后续 H2D 一起阻塞。 |

正式路径默认使用 `ACL_MEMCPY_HOST_TO_DEVICE` direct async H2D。`HOST_TO_BUF_TO_DEVICE` staging 能缩短 host 输入生命周期要求，但可能把主要耗时压到 `rtModelExecute` 前的 API 调用阶段，不作为 `auto` 默认性能路径。sync worker 路径使用临时环境变量打开，仅用于验证 pageable host 场景，不进入 `auto` 准入语义。

### 数据展示

本节展示两类数据：一个是构造的 overlap-friendly example，用于说明方案在具备覆盖窗口时可以收益；另一个是真实 PB1 网络，用于说明开启 option 不等于收益承诺，收益取决于模型消费位置、copy group 切分和 H2D 是否被前序 compute 覆盖。

#### RunGraphAsync pipeline example

`examples/gesession/input_h2d_overlap/v1` 的 `RunGraphAsync pipeline` 样例使用 4 个 host 输入，每个输入 16 MiB，输入 buffer 由 `aclrtMallocHost` 申请。测试在同一进程内执行 200 轮，跳过前 100 轮 warmup，统计后 100 轮从 `RunGraphAsync` 调用前到 callback 触发的平均耗时：

| 模式 | 关键设置 | 平均耗时 |
| --- | --- | --- |
| 不开启 overlap | `INPUTH2D_OVERLAP=0` | 7127 us |
| direct async | `INPUTH2D_OVERLAP=force` | 7162 us |
| sync worker | `INPUTH2D_OVERLAP=force INPUTH2D_OVERLAP_SYNC_WORKER=1` | 5565 us |

该样例说明：即使输入来自 page-locked host 内存，当前 direct async 路径也可能因为 H2D enqueue 和 record event 串在模型执行触发前、以及模型内 wait 前 compute 覆盖窗口不足，端到端收益不明显。sync worker 通过并发 host 侧 H2D 下发和模型执行触发，在该样例上相对不开 overlap 约降低 21.9% callback 耗时。该结论是方案选择的重要依据，但不代表 sync worker 对所有模型都有收益；真实模型仍需结合执行期 summary 和 profiling timeline 判断 H2D 是否被前序 compute 覆盖。

#### PB1 网络

PB1 是 TensorFlow 前端真实网络，输入数量多。该网络在 `force + sync worker` 下可以生成并执行 H2D overlap plan，但端到端表现为劣化：

| 模式 | TF `session.run` 平均耗时 | profiling 汇总 `h2d+d2h+execute` | H2D/InputCopy 区间 | ModelExecute/NN 区间 | D2H 区间 |
| --- | --- | --- | --- | --- | --- |
| 不开启 overlap | 36.181 ms | 13.188 ms | 约 4.7-5.0 ms | 约 8.0 ms | 约 0.25 ms |
| `force + sync worker` | 39.569 ms | 16.750 ms | 约 0.73-0.80 ms | 约 15.2-16.2 ms | 约 0.25 ms |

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

- sync worker 路径下 copy stream 上主要承载 record event；同步 H2D 在 worker 线程通过 `aclrtMemcpy`/`aclrtMemcpyBatch` 完成，不表现为 copy stream 上的 `MEMCPY_ASYNC` task。
- 开启后 H2D/InputCopy 区间明显下降，但 ModelExecute/NN 区间增加更多，说明 planned H2D 成本被模型内 `EventWait` 吃回到模型执行时间里。
- worker H2D + record 约 6.6 ms，没有被 wait 前的 compute 覆盖；同时 planned 路径为了按消费时机同步，把原本更聚合的输入准备拆成 63 个 copy group 和 63 个 record event，这是 overlap 的结构性成本。
- PB1 当前不适合 `force` 全量 planned overlap。后续优化重点不是继续微调单次 H2D API，而是改进 `auto` 准入和 plan 策略：对早消费 group 保持 legacy InputCopy，或只 plan 能被前序 compute 覆盖的后续 group。

# 接口设计

### 新增/修改接口描述

不新增用户 Run API。新增编译期 GE option：

```text
ge.compile.inputH2DOverlap=auto
```

ATC 命令行对应参数：

```text
--input_h2d_overlap=auto
```

兼容写法：

```text
ge.compile.inputH2DOverlap=1
```

`1` 按 `auto` 语义处理。`force` 可作为专家调试策略保留：只绕过收益阈值，不绕过正确性检查和资源硬上限。

正式加载执行阶段不提供单独 runtime 开关。OM 携带 `_ge_input_h2d_overlap_plan` 时启用；没有该 attr 时走旧路径。sync worker 使用临时环境变量，仅用于穿刺验证。

### Run 接口影响

| 接口 | 内部路径 | planned H2D 行为 | host 输入生命周期 |
| --- | --- | --- | --- |
| `RunGraph` | `NnExecute(async_mode=false)` | direct async 路径在 `rtModelExecute` 前入队 H2D 和 record event | 保持到 `RunGraph` 返回 |
| `RunGraphWithStreamAsync` | `NnExecute(async_mode=true)` | 使用内部 copy stream，不复用用户传入 stream 做 H2D | 保持到用户对传入执行 stream 调用 `aclrtSynchronizeStream` 成功返回 |
| `RunGraphAsync` | 后台 `DavinciModel::Run` | 后台线程触发 planned H2D；callback 前模型执行完成 | 保持到 callback |

ACL 同步/异步模型执行入口最终也会进入 `NnExecute`，按同步或异步完成边界处理。

sync worker 穿刺路径下，主线程提交 worker 请求后触发模型执行，worker 按 group 完成同步 H2D 后 record event，模型内 `EventWait` 保证消费前等待 H2D 完成；host 输入生命周期仍按上表的用户可见完成边界要求。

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
3. `auto` 不是强制优化。只有通过收益阈值和资源上限后才生成 feature OM。
4. sync worker 不改变编译期 plan，只替换执行期 H2D API 所在线程。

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

Execute:
  刷新模型参数
  原路径处理未 planned 输入
  direct async 路径下发 planned H2D 和 record event
  rtModelExecute
```

sync worker 穿刺路径在 Execute 阶段把 planned H2D 请求提交给 worker，worker 按 copy group 执行同步 `aclrtMemcpy` 或同步 `aclrtMemcpyBatch`，完成 H2D 后 record event，模型内 wait task 负责依赖同步。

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
- direct async 路径中 planned H2D 或 record event 入队失败：本次执行失败，不触发模型执行。
- sync worker 穿刺路径的 worker 内部 H2D 或 record event 失败：记录错误并阻止后续请求继续提交；该路径不作为正式错误语义。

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
| 新线程 | 条件涉及 | 正式单线程路径不新增线程；双线程穿刺方案会新增加载期常驻 H2D worker，需独立评估生命周期和错误回传。 |
| 高频日志 | 是 | 执行期不按 input 打 INFO；每轮 planned H2D summary 使用 DEBUG；编译期只在 plan 准入时打印摘要。 |
| 数值安全 | 是 | plan 字段解析需校验范围和溢出。 |

# 兼容性检查

- 老 OM + 新 runtime：没有 plan attr，保持旧路径。
- feature OM + 新 runtime：解析并强校验 plan。
- feature OM + 老 runtime：不承诺前向兼容。
- option 默认关闭，现有模型行为不变。

# DT设计

### 测试边界

入口覆盖静态 Shape 模型编译、加载、`RunGraph`、`RunGraphWithStreamAsync`、`RunGraphAsync`。出口检查结果正确、direct async H2D 入队顺序正确、event wait 生效、direct async 错误路径不触发模型执行。

### 测试设计

- Analyzer UT：多输入、多 consumer、多 stream、透传节点、无法证明 first consumer、收益不满足。
- Builder UT：option off、copy group 少于 2、总 planned 字节小于 128、非首批字节小于 128、首批占比超过 75%、`auto` event/wait 超过 512、copy stream 入队超过 normal stream 单流 task 上限、`force` 绕过收益阈值但不绕过资源上限、plan attr 写出。
- Runtime UT：plan 解析、planned 输入跳过旧 H2D、非 host placement 报错、direct async H2D/record 失败不执行模型、多次顺序执行。
- ST：三类 RunGraph 接口、同步和异步输入生命周期、大输入可 overlap、首批次占比过高不生成 feature OM。
- 性能：比较 option 开关下端到端耗时，结合 ACL API timeline 和 msprof device timeline 判断是否真实 overlap；sync worker 只作为 pageable host 对照实验。

# 一致性校验

- 概念一致性：planned H2D、copy group、copy stream、wait point 在全文含义一致。
- 状态完备性：普通 OM、feature OM、加载失败、direct async 执行失败都有明确处理；sync worker 明确为穿刺验证路径。
- 接口完备性：编译 option、OM attr、三类 RunGraph 入口、异步输入生命周期均已说明。
- 层次一致性：编译期负责分析和生成 plan，运行期只消费 plan 和本次输入地址，不反向依赖 `ComputeGraph`。
- 交叉特性：静态执行、流分配、zero-copy、内存约束、RT2 边界均已检查。

# 设计文档检查结果

- [x] 已按 `docs/guidelines/design_document_template.md` 覆盖目的、范围、需求、性能、接口、软件设计、安全、兼容性和 DT。
- [x] 已按 `docs/guidelines/cross_feature_check.md` 覆盖静态 Shape、动态 Shape、动态 Shape 静态子图、离线和在线场景。
- [x] 已检查 `known_shape_runtime.md`、`known_shape_executor.md`、`zero_copy.md`、`memory-constraints.md`、`stream_allocator.md`、`rt2_runtime.md` 和 `graph_split.md` 的相关约束。
- [x] 本简化版保留外部评审需要的信息，省略实现切片、代码证据和性能观测明细。

# 变更历史

## 377 输入实测记录

- 场景：实际网络在 group 合并和 batch H2D 优化前，`force` 使能后生成 377 个 copy group、377 个 planned input、377 个 wait point，planned H2D 约 20.9 MB。
- 现象：运行期 plan 加载成功，执行期下发 377 次 H2D API 和 377 次 record event；host 侧 launch 约 61.7 ms，其中 memcpy async API 累计约 42.2 ms，record event 累计约 13.9 ms。
- 指针属性：summary 诊断显示 377 个 planned src 全部为 `ACL_MEM_LOCATION_TYPE_UNREGISTERED`，`host/host_numa/device` 计数均为 0。
- mbuf 观测：`ENABLE_MBUF_ALLOCATOR=1` 后 TF adapter 有大块 `MbufAllocator` 分配，但 GE 收到的 planned src 仍全部 unregistered。
- pinned 验证：adapter 侧临时 `aclrtMallocHost` 后，377 个 planned src 全部变为 `ACL_MEM_LOCATION_TYPE_HOST`；host launch 降至约 31.4 ms，memcpy async API 累计降至约 17.9 ms，record event 仍约 12.7 ms。
- group 合并和 batch H2D 验证：替换 `libge_compiler.so` 和 `libdavinci_executor.so` 后，同一网络 `group_count` 从 377 降至 63，`record_event_count` 降至 63，执行期 H2D API `copy_call_count` 降至 63，其中 8 次单输入 `aclrtMemcpyAsync`，55 次 `aclrtMemcpyBatchAsync` 覆盖 369 个 input item；host launch 约 17.7 ms，memcpy async API 累计约 15.2 ms，record event 约 2.2 ms。
- 判断：这不是 GE load/DoTaskSink 未完成导致的毛刺；planned H2D 路径已工作。unregistered/pageable host 输入是 memcpy async API 偏慢的重要原因；group 合并显著降低 record event 固定开销，batch H2D 继续减少 H2D API 次数，但 batch API 自身仍有固定开销，收益不按调用次数线性下降。
- 跟进：正式方案优先评估 adapter/前端侧 pinned buffer 池，避免每轮 malloc/free；GE 侧已按 copy group 接入 batch async H2D，并先落地受限同 stream 相邻 copy group 合并以减少 event/wait 数。后续继续根据实测评估是否需要更强的 wait/event 数量削减。

| 日期 | 变更内容 | 原因 |
| --- | --- | --- |
| 2026-06-11 | 新增外部评审简化版 | 原设计文档信息较全，但实现细节偏多，不适合评审快速阅读 |
| 2026-06-11 | 精简重复段落，明确 `auto` 准入阈值 | 避免“太少/太小”等不可验证表述 |
| 2026-06-11 | 增加 planned H2D 与 compute stream 并行时序图 | 说明 copy group 与 first consumer wait 的关系 |
| 2026-06-17 | 记录 377 输入实测 case | 补充大输入数场景下的 profiling 现象和后续诊断口径 |
| 2026-06-18 | 更新 pinned host 验证结论 | 确认 pageable host 与 copy/event 数量分别对应 memcpy API 和固定调度开销 |
| 2026-06-18 | 增加受限相邻 group 合并说明 | 先减少同 stream 小跨度 group 的 event/wait 调度开销 |
| 2026-06-22 | 增加按 copy group 的 batch async H2D 说明 | 使 copy group 同时作为同步单元和 H2D API 调用单元 |
| 2026-06-22 | 补充 377 输入 group 合并和 batch H2D 实测结果 | 确认 copy/event 次数下降和 host 侧耗时变化 |
| 2026-06-23 | 补充全下沉、单线程下发、双线程下发三种实现路径取舍 | 明确 H2D 二级地址刷新和 pageable host fallback 对方案选择的影响 |
