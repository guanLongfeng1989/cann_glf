# 静态 Shape 输入 H2D Overlap 对外评审材料

# 简介

## 目的

本文用于说明静态 Shape 输入 H2D overlap 最终方案：要解决的问题、默认 DP 策略、worker 运行时执行方式、实测效果，以及面向调优的配置接口。

读者包括 GE 编译期、GE known-shape runtime、框架适配和性能评审人员。

## 范围

本文只描述当前收敛方案：

- 编译期默认 DP 选择 planned 输入。
- 运行期使用常驻 worker 线程执行 planned H2D。
- 配置优先级为 `manual_plan > default DP`。

不讨论未纳入最终方案的历史验证路径。

# 总体概述

## 要解决的问题

静态 Shape v1 `DavinciModel` 的模型 task 已经在加载期下沉。执行时，非 zero-copy 的 host 输入通常需要在模型执行前完成 H2D 拷贝：

```text
legacy input H2D -> rtModelExecute
```

当模型输入多、H2D 开销集中时，模型计算会等待所有输入准备完成后才开始。实际图中很多输入的 first consumer 出现较晚，如果这些输入仍在模型执行前同步拷贝，就会浪费前序计算阶段可用于覆盖 H2D 的时间窗口。

本方案的目标是：

- 保留早期 consumer 依赖的输入在模型执行前同步准备。
- 将较晚 consumer 的输入放到 worker 线程执行 H2D。
- 在 first consumer 前插入 wait，保证正确性。
- 默认策略以 no-regression first 为原则，无法确认收益时回退 legacy。

## 算法思想

编译期先为每个 host 输入找到 first consumer，并按 first consumer topo 排序形成 base group。默认 DP 在单流建模假设下决定每个 base group：

- 留在 legacy：模型执行前同步 H2D。
- 放入 planned：执行期提交给 worker，在模型执行期间 H2D。

planned group 完成 H2D 后在内部 copy stream 上 record event，模型执行流在 first consumer 前 wait event：

```text
主执行线程:
  legacy input H2D
  submit planned groups to worker
  rtModelExecute

worker:
  sync H2D planned group
  record event on copy stream

model stream:
  execute early compute
  wait event before first consumer
  consume planned input
```

DP 的核心判断是：planned H2D 能否被 first consumer 前的计算覆盖。

简化目标函数如下：

```text
Minimize:
  sync_h2d_us(legacy_inputs)
  + sum(max(0, planned_h2d_us(group_i) - cover_compute_us(group_i)))
  + event_us(planned_groups)
```

其中：

- `sync_h2d_us` 是留在模型执行前的 H2D 估值。
- `planned_h2d_us` 是 worker 执行 H2D 的估值。
- `cover_compute_us` 是 first consumer 前可覆盖 planned H2D 的计算窗口估值。
- `event_us` 是 planned group 引入的 record/wait 成本。

默认 DP 只在编译期 `stream_num_ <= 1` 时启用。多流或含附属流场景下，当前代价模型不保证准确，编译期打印 warning 并回退 legacy，不生成 planned plan。manual plan 属于用户基于 profiling 的显式配置，不受 default DP 单流建模限制。

# 数据展示

本文选取五个模型/用例展示默认 DP + worker 的效果。`RunGraphAsync pipeline`、`RunGraphWithStreamAsync` example 和 JD 网络使用用户可见端到端口径；PB1 采用 profiling 分段数据，展示 `h2d+d2h+execute` 口径。profiling 中的 `ModelExecute/NN` 区间只作为阶段拆分参考，不能单独代表用户可见执行完成时间。

汇总如下。数据量为本文日志中可直接观测到的 H2D 输入数据量，不等同于模型所有输入 tensor 的总字节数。

| 用例 | 调用接口/完成口径 | 输入个数、数据量、host 内存 | H2D + 模型执行收益 |
| --- | --- | --- | ---: |
| RunGraphAsync pipeline example | `RunGraphAsync`，callback 完成 | 4 个输入；约 64 MiB；`aclrtMallocHost` pinned host 输入 | 21.9% |
| RunGraphWithStreamAsync example | `RunGraphWithStreamAsync` + 用户同步执行流 | 4 个输入；约 64 MiB；`aclrtMallocHost` pinned host 输入；设置 `ge.exec.hostInputIndexes` | 52.2% |
| PB1 | TF `session.run`，profiling `h2d+d2h+execute` 分段 | 377 个输入；merge-H2D 约 4.55 MiB，worker copy 约 15.49 MiB；非 pinned host 输入 | 14.8% |
| JD model1 | `ExecuteGraphWithStreamAsync` + 用户同步执行流 | 377 个输入；legacy + worker copy 约 0.99 MiB；pinned host 输入 | 11.0% |
| JD model7 | `ExecuteGraphWithStreamAsync` + 用户同步执行流 | 68 个输入；legacy + worker copy 约 0.73 MiB；pinned host 输入 | 0.9% |

## RunGraphAsync pipeline example

该 example 使用 4 个 host 输入，每个输入 16 MiB，总输入约 64 MiB。默认 DP 选择后 2 个输入进入 worker，前 2 个输入保持 legacy。

| 场景 | 接口/完成口径 | 输入数 | 平均耗时 | H2D/InputCopy 区间 | 说明 |
| --- | --- | ---: | ---: | --- | --- |
| Baseline | `RunGraphAsync`，callback 完成 | 4 | 7.127 ms | 约 3.06 ms legacy H2D | 4 个输入均在模型执行前准备。 |
| Default DP | `RunGraphAsync`，callback 完成 | 4 | 5.565 ms | 约 1.59 ms 主线程 H2D | 后 2 个输入由 worker 执行。 |

default DP 的分步结果：

| 类型 | group/input | 字节数 | 执行位置 |
| --- | ---: | ---: | --- |
| legacy | 2 / 2 | 约 33.55 MiB | 模型执行前同步 H2D。 |
| worker planned | 1 / 2 | 约 33.55 MiB | worker 线程同步 H2D，copy stream record event。 |

该 example 的 first consumer 前存在较明确的覆盖窗口，因此 default DP 能拿到明显收益。

## RunGraphWithStreamAsync example

该 example 与 pipeline example 使用相同规模输入：4 个 host 输入，每个输入 16 MiB，总输入约 64 MiB。`RunGraphWithStreamAsync` 入口使用 `ge::Tensor` 输入，样例显式设置 `ge.exec.hostInputIndexes=0;1;2;3`，使 runtime 按 host input 处理。用户可见耗时采用样例脚本 `timing summary`，即 `RunGraphWithStreamAsync` 接口调用加用户同步传入 stream 完成的总时间。

| 场景 | 接口/完成口径 | 输入数 | 平均耗时 | profiling `h2d+d2h+execute` | 说明 |
| --- | --- | ---: | ---: | --- | --- |
| Baseline | `RunGraphWithStreamAsync` + 用户同步执行流 | 4 | 59.677 ms | 44.800 ms | 4 个输入均在模型执行前准备。 |
| Default DP | `RunGraphWithStreamAsync` + 用户同步执行流 | 4 | 28.551 ms | 23.270 ms | 后 2 个输入由 worker 执行。 |

default DP 的分步结果：

| 类型 | group/input | 字节数 | 执行位置 |
| --- | ---: | ---: | --- |
| legacy | 2 / 2 | 约 33.55 MiB | 模型执行前同步 H2D。 |
| worker planned | 2 / 2 | 33,554,432 B 实际 copy | worker 线程同步 H2D，copy stream record event。 |

编译期 DP 将 `host_input_0`、`host_input_1` 保持 legacy，将 `host_input_2`、`host_input_3` 放入 planned。运行期 worker summary 显示每轮 planned H2D 约 1.4-1.6 ms，`record_event_count=2`。该组用户可见耗时下降约 31.126 ms，收益约 52.2%。profiling 分段 `h2d+d2h+execute` 从 44.800 ms 下降到 23.270 ms，只用于解释 H2D/InputCopy 区间变化，不单独作为端到端收益口径。

## PB1

PB1 是 TensorFlow 前端真实网络，输入数量多，同时存在 merge-H2D。当前默认策略保留原 merge-H2D 整块拷贝，对非 merge planned 输入使用 worker。

| 场景 | 接口/完成口径 | 输入数 | profiling `h2d+d2h+execute` | H2D/InputCopy 区间 | 说明 |
| --- | --- | ---: | ---: | --- | --- |
| Baseline | TF `session.run`，profiling 分段 | 377 | 12.584 ms | 约 3.3-3.5 ms | 原 merge-H2D 保持整块同步拷贝。 |
| Default DP + prepared | TF `session.run`，profiling 分段 | 377 | 10.720 ms | 约 1.4-1.6 ms | 非 merge planned 输入由 worker 执行；merge planned 输入由 legacy merge-H2D 准备。 |

default DP 的分步结果：

| 类型 | group/input | 字节数 | 执行位置 |
| --- | ---: | ---: | --- |
| legacy merge-H2D | 1 range / 333 merge inputs | 4,767,776 B | 模型执行前整块 merge-H2D。 |
| worker planned | 8 / 72 planned inputs | 16,245,248 B 实际 copy | worker 只拷贝 44 个非 merge input。 |
| prepared planned | 28 inputs | 1,944,448 B | 已由 legacy merge-H2D 准备，worker 跳过真实 H2D。 |

该网络上 `h2d+d2h+execute` 下降约 1.864 ms。关键点不是全量扩大 planned，而是保持 baseline 中高效的整块 merge-H2D，同时把适合 overlap 的非 merge 输入移到 worker。

## JD model1

JD model1 输入数量较多，默认 DP 能把一部分后段小输入移到 worker，端到端收益明显。

| 场景 | 接口/完成口径 | 输入数 | 平均 session run time | H2D/InputCopy 区间 | 说明 |
| --- | --- | ---: | ---: | --- | --- |
| Baseline | `ExecuteGraphWithStreamAsync` + 用户同步执行流 | 377 | 9.390 ms | 约 2.65-2.94 ms | 全部 host 输入在模型执行前准备。 |
| Default DP | `ExecuteGraphWithStreamAsync` + 用户同步执行流 | 377 | 8.353 ms | 约 1.63-1.84 ms | 后段 planned 输入由 worker 执行。 |

default DP 的分步结果：

| 类型 | group/input | 字节数 | 执行位置 |
| --- | ---: | ---: | --- |
| legacy | 214 / 214 | 828,096 B | 模型执行前同步 H2D。 |
| worker planned | 4 / 163 | 206,336 B 实际 copy | worker 线程同步 H2D，copy stream record event。 |

worker 侧观测到 `host_memcpy_sync_us` 约 3.17-3.35 ms，说明 planned H2D 本身仍有成本，但大部分没有暴露到端到端耗时中。该网络上 default DP 将端到端耗时降低约 1.037 ms，收益约 11.0%。

## JD model7

JD model7 的 H2D 占比较小，默认 DP 仍能降低主执行线程 H2D，但端到端收益较小。

| 场景 | 接口/完成口径 | 输入数 | 平均 session run time | H2D/InputCopy 区间 | 说明 |
| --- | --- | ---: | ---: | --- | --- |
| Baseline | `ExecuteGraphWithStreamAsync` + 用户同步执行流 | 68 | 5.523 ms | 约 0.52-0.62 ms | H2D 总量较小。 |
| Default DP | `ExecuteGraphWithStreamAsync` + 用户同步执行流 | 68 | 5.473 ms | 约 0.41-0.55 ms | 后段 embedding 输入由 worker 执行。 |

default DP 的分步结果：

| 类型 | group/input | 字节数 | 执行位置 |
| --- | ---: | ---: | --- |
| legacy | 44 / 44 | 276,032 B | 模型执行前同步 H2D。 |
| worker planned | 2 / 24 | 487,776 B 实际 copy | worker 线程同步 H2D，copy stream record event。 |

该网络上 default DP 将端到端耗时降低约 0.050 ms，收益约 0.9%。这类数据说明：默认 DP 通常可以拿到一些收益，但收益大小取决于 H2D 占比、first consumer 位置和前序计算窗口。

# 局限性与配置

## 算法局限性

default DP 使用编译期静态结构和估值参数做选择，不依赖 profiling 数据。它有以下限制：

- 只在单流建模假设下启用；多流场景默认回退 legacy。
- first consumer 很早、前序计算窗口不足时，planned H2D 可能暴露为 wait。
- H2D 成本估值受输入大小、host 内存状态、batch copy item 数和平台带宽影响。
- 对小输入较多的网络，per item 固定成本会显著影响 DP 选择。
- 动态 Shape / RT2 主执行流程不在当前支持范围。

因此，默认 DP 是保守策略：能确认收益时生成 planned plan；无法确认收益时留在 legacy。对于关键网络，可以通过 config 做进一步调优。

## 配置思路

config 支持两类调优方式。

### 面向结果的调优：manual plan

manual plan 直接描述最终 planned ranges。用户根据编译期 DFX 和 profiling 观察 wait point，如果某段 planned range 实际造成 wait 拖尾，可以把它移回 legacy；如果后段输入有更大覆盖窗口，也可以扩大 planned range。

语义：

- `planned_ranges` 使用 base group index。
- 每个 range 为 `[begin,end)`。
- range 内连续 base group 合并成一个 planned group。
- 未覆盖 base group 保持 legacy。
- 配置 `manual_plan` 后跳过 default DP。

示例：

```json
{
  "manual_plan": {
    "planned_ranges": [
      { "begin": 44, "end": 64 },
      { "begin": 64, "end": 68 }
    ]
  }
}
```

该配置表示：

```text
base group [44,64) 合并为一个 planned group；
base group [64,68) 合并为一个 planned group；
其它 base group 保持 legacy。
```

### 面向建模指标的调优：dp_estimation

`dp_estimation` 用于调整 default DP 的估值参数。它不直接指定哪些 group planned，而是影响 DP 对 H2D 成本、计算覆盖窗口和 event 成本的判断。

示例：

```json
{
  "dp_estimation": {
    "compute_op_us": 2.0,
    "h2d_peak_bandwidth_gbps": 32.0,
    "h2d_large_alpha": 0.31,
    "h2d_mid_alpha": 0.15,
    "h2d_small_us": 6.0,
    "h2d_small_threshold": 65536,
    "h2d_large_threshold": 8388608,
    "batch_copy_base_us": 0.0,
    "h2d_item_us": 16.0,
    "event_us": 1.0
  }
}
```

字段说明：

| 字段 | 默认值示例 | 说明 | 调整影响 |
| --- | ---: | --- | --- |
| `compute_op_us` | 2.0 | 无 profiling cost 时，first consumer topo 窗口内每个计算节点的估计耗时。 | 提高后，DP 认为可覆盖 H2D 的计算窗口更大，会更积极 planned；降低后更保守。 |
| `h2d_peak_bandwidth_gbps` | 32.0 | 平台 H2D 峰值带宽估计，作为中大块输入 H2D 成本计算的基准。 | 提高后，中大块 H2D 估值下降；降低后，中大块输入更倾向留在 legacy。 |
| `h2d_large_alpha` | 0.31 | 大于 `h2d_large_threshold` 的输入按峰值带宽折算时使用的有效带宽系数。 | 提高后，大输入 planned 成本估计下降；降低后更保守。 |
| `h2d_mid_alpha` | 0.15 | 位于小/大阈值之间的输入按峰值带宽折算时使用的有效带宽系数。 | 提高后，中等大小输入 planned 成本估计下降；降低后更保守。 |
| `h2d_small_us` | 6.0 | 小于 `h2d_small_threshold` 的输入使用固定 H2D 成本，不按带宽折算。 | 提高后，小输入 legacy H2D 估值上升，DP 更可能认为小输入值得优化。 |
| `h2d_small_threshold` | 65536 | 小输入阈值，单位 byte。低于该阈值走 `h2d_small_us` 固定估值。 | 提高后，更多输入按小输入固定成本建模；降低后，更多输入按带宽建模。 |
| `h2d_large_threshold` | 8388608 | 大输入阈值，单位 byte。高于该阈值使用 `h2d_large_alpha`。 | 提高后，较多输入仍按 mid 档估值；降低后，更多输入按 large 档估值。 |
| `batch_copy_base_us` | 0.0 | 每次 batch copy 调用的固定成本估计。 | 提高后，DP 会减少 planned group 或更倾向合并/保留 legacy；当前默认按 0 处理。 |
| `h2d_item_us` | 16.0 | planned worker 路径中每个 copy item 的固定额外成本估计，用于刻画多小输入 batch copy 的 per-item 开销。 | 降低后，小输入更容易进入 worker；提高后，DP 对小输入 planned 更保守。 |
| `event_us` | 1.0 | 每个 planned group 引入的 record/wait event 固定成本估计。 | 提高后，DP 会减少 planned group 数；降低后，DP 更容易接受多段 planned。 |

## 对外 option

不新增 Run API。通过编译期 option 控制是否尝试生成 feature OM：

```text
ge.compile.inputH2DOverlap=0
ge.compile.inputH2DOverlap=1
ge.compile.inputH2DOverlap=/path/to/input_h2d_overlap.json
```

ATC 命令行对应参数：

```text
--input_h2d_overlap=0
--input_h2d_overlap=1
--input_h2d_overlap=/path/to/input_h2d_overlap.json
```

取值语义：

| 取值 | 语义 |
| --- | --- |
| `0` / 空值 | 关闭，不生成 feature OM。 |
| `1` | 开启，编译期使用 default DP 尝试生成 feature OM；不承诺一定收益。 |
| 文件路径 | 开启，并读取 JSON 配置。配置含 `manual_plan` 时使用 manual plan，否则使用 default DP 和可选 `dp_estimation`。 |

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

加载和执行阶段不提供额外 runtime 开关。OM 携带 `_ge_input_h2d_overlap_plan` 时启用 worker；没有该 attr 时走原 legacy 输入准备路径。

# 特性交叉分析

| 场景 | 适用性 | 说明 |
| --- | --- | --- |
| 静态 Shape | 适用 | 影响 v1 `DavinciModel` 输入准备、worker H2D 和模型内 wait。 |
| 动态 Shape | 不适用 | 当前不修改 RT2 主执行流程。 |
| 动态 Shape 静态子图 | 不适用 | 当前不跨 v2 到 v1 传递 input H2D overlap plan。 |
| 离线场景 | 适用 | option 开启且通过准入后，OM 携带 plan attr、wait task、copy stream/event 资源。 |
| 在线场景 | 适用 | 在线编译同样通过 compile option 或 config path 控制。 |

# 设计文档检查结果

- [x] 跨特性交叉影响：已按 `cross_feature_check.md` 覆盖静态 Shape、动态 Shape、动态 Shape 静态子图、离线和在线场景。
- [x] 关键特性设计原则：已检查 `known_shape_runtime.md`，方案遵循 `DavinciModel::NnExecute` 热路径性能和内部 copy stream 完成语义约束。
- [x] 模板覆盖：本文按对外评审材料裁剪模板内容，覆盖目的、范围、总体概述、算法、性能数据、接口配置、局限性和特性交叉分析。
