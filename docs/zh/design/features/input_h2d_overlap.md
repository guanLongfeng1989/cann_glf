# 简介

## 目的

本文描述 GE 静态 Shape V1 执行器中输入 H2D Overlap 特性的需求和设计。读者包括 GE 编译期、运行时、测试和维护人员。

该特性的目标是在不改变图计算语义的前提下，将部分 host 输入从模型执行前的同步 H2D 拷贝路径中拆出，由运行时 worker 执行 H2D，并通过 event 保证模型流在首次消费输入前等待拷贝完成。

## 范围

本文覆盖：

- 编译期识别输入、生成 planned copy group、插入 wait、扩展 stream/event、序列化 plan。
- 加载期解析 plan、启动 runtime worker。
- 执行期区分 legacy input 和 planned input，完成 H2D copy 与 event wait。
- default DP 策略、manual config、错误处理、兼容性和测试设计。

本文不覆盖：

- 动态 Shape / RT2 主执行路径的 H2D overlap。
- device 输入的 D2D overlap。
- zero-copy device 输入优化。
- 网络实测数据展示。

# 总体概述

## 软件概述

### 项目介绍

GE 静态 Shape V1 执行器以 `DavinciModel` 为核心，在模型加载期完成 task sink，执行期通过触发模型流完成推理或训练子图执行。原有 host 输入在模型执行前由主线程完成 H2D 拷贝，输入数量多或输入数据量大时，会增加模型执行前的同步等待。

输入 H2D Overlap 特性通过编译期 plan 和运行时 worker，将部分输入拷贝移动到独立 copy stream，并在输入首次消费节点前插入 wait。这样模型流可以先执行不依赖 planned input 的前序计算，worker 同时完成 planned H2D。

### 产品环境介绍

该特性属于 GE 编译器和 V1 静态执行器协同能力：

- 编译期在 `compiler/graph/build/` 生成 H2D overlap plan。
- OM 通过 `_ge_input_h2d_overlap_plan` 保存 plan。
- 运行时在 `runtime/v1/graph/load/model_manager/` 解析 plan 并执行。
- ATC 和 GE session 通过 `ge.compile.h2dOverlappedWithCompute` 控制是否启用。

整体关系：

```text
Graph Build
  Analyze input / Select base group / DP or manual plan
       |
       v
Insert wait + append copy stream/event
       |
       v
OM attr: _ge_input_h2d_overlap_plan
       |
       v
DavinciModel Load
  Parse plan / Start worker / Mark planned input
       |
       v
DavinciModel Execute
  Legacy copy + worker planned H2D + model stream event wait
```

## 软件功能

主要功能：

- 通过编译期 option 控制特性开关。
- 自动生成 default DP plan。
- 支持 manual config 直接指定 planned base group range。
- 在模型中追加 copy stream 和 event。
- 在 planned input 首次消费前插入 event wait。
- 加载期解析 plan，并启动模型级 H2D worker。
- 执行期 planned input 跳过原有 H2D，由 worker 拷贝。
- planned input 非 host 输入时报错。
- 提供编译期和运行时 DFX 日志。

## 设计约束

- 默认关闭；未显式启用时不改变 OM 和运行时行为。
- 仅支持静态 Shape V1 `DavinciModel` 路径。
- default DP 仅支持单 logical stream 建模，多流默认不自动生成 plan。
- planned input 必须是 host placement。
- 运行时不做 planned input 非 host 输入的静默 fallback。
- 执行热路径避免不必要日志和临时动态分配。
- 新增 copy stream 和 event 必须满足 stream/event 资源连续性和 runtime 校验。
- worker 线程生命周期绑定 `DavinciModel`，模型卸载时停止。
- 异步执行场景下，host 输入生命周期必须覆盖到模型执行完成边界。

## 假设和依赖关系

- 编译期输入图已经完成 topo 排序，直接消费者遍历顺序与 topo 预期一致。
- stream/event 资源由现有 stream allocator 和 task 生成流程维护。
- runtime 能通过输入 tensor placement 判断 host/device。
- runtime 能根据 plan 中 input index 找到目标 device buffer。
- 用户通过 DFX 日志获取 base group index，再编写 manual config。

# 输入 H2D Overlap 需求分析&设计

## 整体介绍

原始路径中，host 输入在模型执行前由主线程完成 H2D：

```text
main thread: copy all host inputs -> execute model -> wait model
```

引入 H2D overlap 后，输入被分为两类：

```text
main thread: copy legacy inputs -> submit planned copy request -> execute model
worker     : copy planned inputs -> record event
model flow : run early tasks -> wait event before first consumer
```

该设计的关键是编译期知道每个输入的首次消费点，因此可以把 wait 插在正确位置，保证 planned input 在被消费前已经拷贝完成。

## 功能需求

### 开关控制

1. 介绍

支持通过编译期 option 控制是否生成 H2D overlap plan。

2. 输入

- option 名称：`ge.compile.h2dOverlappedWithCompute`。
- ATC 参数：`--h2d_overlapped_with_compute`。
- 取值：
  - 空或 `0`：关闭。
  - `1`：开启 default DP。
  - 其他非空字符串：按 manual config 字符串解析。

3. 处理

- 关闭时不分析、不改 task、不写 plan attr。
- 开启 default DP 时，编译期自动选择 planned group。
- 指定 manual config 时，编译期按用户指定 range 生成 plan。

4. 输出

- 无 plan 时 OM 不携带 `_ge_input_h2d_overlap_plan`。
- 有 plan 时 OM 携带 `_ge_input_h2d_overlap_plan`。

### 编译期 Plan 生成

1. 介绍

编译期生成 planned input、copy group、wait point、copy stream 和 event 信息。

2. 输入

- 已完成 stream 分配和 topo 排序的 ComputeGraph。
- 模型输入 Data 节点。
- 输入 size、first consumer、logical stream id。
- option 或 manual config。

3. 处理

- 分析每个输入的首次消费者。
- 生成 base group。
- default DP 或 manual config 选择 planned base group range。
- 生成 copy group。
- 为每个 copy group 创建 wait request。
- 追加 copy stream 和 event。
- 重新生成 task 信息并记录 wait task id。
- 序列化 plan attr。

4. 输出

- `_ge_input_h2d_overlap_plan`。
- 更新后的 stream/event/task 信息。
- 编译期 INFO DFX 日志。

### 运行时 Plan 执行

1. 介绍

运行时解析 plan，启动 worker，并在执行期完成 planned H2D。

2. 输入

- OM 中的 `_ge_input_h2d_overlap_plan`。
- 用户输入 tensor。
- 模型输入 device buffer。
- runtime stream/event/task 信息。

3. 处理

- 加载期解析并校验 plan。
- 记录 planned input index。
- 启动 worker。
- 执行期 legacy input 继续走原路径。
- planned input 跳过原路径 H2D，由 worker 执行 H2D。
- worker 完成 copy group 后 record event。
- 模型流 wait event 后消费 planned input。

4. 输出

- 模型输出语义不变。
- runtime INFO DFX 日志。
- 输入非法或 worker 失败时返回错误。

## 非功能需求

### 可维护性

- 编译期 plan 构建与策略选择分离。
- 运行时 plan 解析、worker、launch 逻辑分层。
- manual config 只暴露 planned range，避免维护外部建模参数。

### 可测试性

- 编译期可通过 UT 验证 base group、planned range、wait request、stream/event 写入。
- 运行时可通过 UT 验证 plan 解析、planned input 跳过、worker copy、错误路径。
- default DP 和 manual config 可分别测试。

### 可移植性

- 不区分芯片型号。
- 依赖 ACL/RT 已有 H2D copy、stream、event 接口。

### 可靠性

- plan 解析严格校验字段范围。
- planned input 非 host placement 时报错。
- worker copy 或 record event 失败后记录错误并阻止后续正常执行。
- 模型卸载时停止 worker，避免线程悬挂。

### 平台化要求

GE 是 onetrack 部件，特性不按芯片做分支。copy 能力和 event 能力通过现有 runtime 接口承载。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 特性落在 V1 `DavinciModel`，编译期生成 plan，运行时执行 planned H2D。 |
| 动态 Shape | 不适用 | RT2 主执行路径不解析该 plan，不插入该特性的 wait。 |
| 动态 Shape 静态子图 | 谨慎适用 | 如果静态子图最终创建 `DavinciModel` 并携带 plan，可按 V1 路径执行；不新增 v2 到 v1 的接口参数。 |
| 离线场景 | 适用 | ATC 可通过 `--h2d_overlapped_with_compute` 生成带 plan 的 OM。 |
| 在线场景 | 适用 | 在线编译使用同一 compile option；执行仍落到 V1 静态模型路径。 |

## 性能

### 模型编译时长

编译期开启后新增输入分析、DP 或 config 解析、wait request 生成和一次 task 信息刷新。默认关闭时无额外开销。

default DP 的复杂度与 base group 数量相关。当前 base group 以输入为粒度，输入数量通常远小于图节点数量；计算覆盖前缀通过预处理统计，避免在 DP 转移中反复遍历图。

### OM大小和加载占用内存

开启后 OM 增加 `_ge_input_h2d_overlap_plan`，内容包括 planned input、copy group 和 wait point 元数据。加载期每个模型增加一个 runtime plan 和 worker 线程对象。

默认关闭时 OM 和加载内存不变化。

### 执行性能

开启后执行期变化：

- planned input 从主线程同步拷贝中移出。
- worker 执行 planned H2D。
- 模型流在 planned input 首次消费前增加 event wait。
- 多一个模型级 worker 线程和 copy stream。

收益取决于输入首次消费位置、planned copy 耗时和模型前序计算覆盖量。如果 planned copy 无法被模型流前序执行覆盖，wait 会暴露，可能无收益。default DP 只在单流模型中自动生成 plan；多流场景需要 manual config。

## 接口设计

### 新增/修改接口描述

编译期 option：

```text
ge.compile.h2dOverlappedWithCompute
```

ATC 参数：

```bash
--h2d_overlapped_with_compute=1
--h2d_overlapped_with_compute=44,64,68
--h2d_overlapped_with_compute=44-64,80-81
```

manual config 支持两种写法：

```text
44,64,68      # boundaries，表示 [44,64)、[64,68)
44-64,80-81   # ranges，表示 [44,64)、[80,81)
```

配置规则：

- range 起点为闭区间，终点为开区间。
- boundaries 必须至少包含两个 index，且严格递增。
- range 基于编译期 DFX 日志中的 base group index。
- range 不允许重叠。
- range 必须在 base group 数量范围内。
- 不支持建模参数配置。

临时环境变量：

```bash
INPUTH2D_OVERLAP=1
INPUTH2D_OVERLAP=44,64,68
INPUTH2D_OVERLAP=44-64,80-81
```

环境变量仅用于开发验证，不作为推荐正式入口。

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 是否需要评审 | 涉及，新增编译 option 和 ATC 参数 |
| 接口说明 | 是否需要补充资料说明 | 涉及，本文说明 option 和 config |
| 接口说明 | 是否明确接口原型、功能、返回值 | 涉及，manual config 格式和 option 取值已说明 |
| 接口兼容 | 修改前后行为是否变化 | 涉及，默认关闭保持兼容 |
| 接口兼容 | 新接口在老版本是否可用 | 涉及，带 plan 的新 OM 需要新 runtime |
| 接口约束 | 不满足约束时是否清晰报错 | 涉及，config 非法和 planned input 非 host 报错 |
| 接口约束 | 是否需要测试用例 | 涉及，config、开关、运行时非法输入均需测试 |

## 软件设计

### 关键数据结构

编译期数据结构：

- `InputH2DOverlapInputDesc`：单个输入的 index、size、wait point。
- `InputH2DOverlapCopyGroup`：planned copy group，包含多个输入和 wait point。
- `InputH2DOverlapPendingPlan`：等待写入模型 task 的中间 plan。
- `InputH2DOverlapFinalPlan`：包含 stream/event/task id 的最终 plan。

运行时数据结构：

- `InputH2DOverlapRuntimePlan`：从 OM 解析出的 runtime plan。
- `InputH2DOverlapCopyRequest`：单次执行提交给 worker 的请求。
- `InputH2DOverlapCopyGroupRuntimeInfo`：运行时 copy group 及其 wait point。
- `InputH2DOverlapSyncCopyWorker`：模型级 worker，负责处理 copy request。

OM 属性：

```text
_ge_input_h2d_overlap_plan
```

核心字段：

- `version`
- `copy_stream_id`
- `inputs`
- `groups`
- `wait_points`

### 关键技术/算法

#### 输入分析

输入分析从模型输入 Data 节点出发，查找该输入的首次消费者。首次消费者决定：

- wait point 插入位置。
- base group topo 排序。
- default DP 估计模型流覆盖时间的位置。

入口图在业务流程中已经经过 topo 排序，因此编译期按现有直接消费者遍历顺序选取首次消费者。UT 构造多消费者场景时，需要让构造顺序符合 topo 预期。

#### base group

`SelectInputs` 将候选输入整理为 base group：

- 按首次消费者 topo 排序。
- 当前每个 base group 对应一个输入。
- 不在 `SelectInputs` 阶段主动合并相同 stream 或相同 wait point 的 group。
- 后续由 default DP 或 manual config 决定最终 copy group。

#### default DP

default DP 在单 logical stream 模型上自动选择 planned range。多流模型中，流间并发和 wait 暴露成本无法用当前公式稳定估计，因此 default DP 不自动生成 plan。

DP 状态：

```text
State {
  sync_us,        // 已保留在 legacy 路径的输入拷贝估计耗时
  worker_us,      // 已放入 worker 路径的 planned copy 累计估计耗时
  max_delay_us,   // worker 相对模型流进度的最大暴露等待
  ranges          // 已选 planned range
}
```

总代价：

```text
estimate_total_us = sync_us + max_delay_us
```

其中 `max_delay_us` 使用最大值而不是累加值。原因是前一个 wait 的暴露等待会把后续模型流整体推迟，后续 wait 只有在 worker 落后更多时才增加总等待。

#### DP 示例

假设有 3 个 base group：`g0`、`g1`、`g2`。每个 group 可以选择 legacy，也可以与后续连续 group 合成 planned range。

定义：

```text
L0/L1/L2：g0/g1/g2 走 legacy 的 H2D 估计耗时
P01：planned [0,1) 的 worker copy 估计耗时
P12：planned [1,2) 的 worker copy 估计耗时
P02：planned [0,2) 的 worker copy 估计耗时
E：copy group record event 估计耗时
C0/C1/C2：模型流到对应 wait point 前可覆盖的估计计算耗时
```

初始化：

```text
dp[0] = { sync_us = 0, worker_us = 0, max_delay_us = 0, ranges = [] }
```

从 `dp[0]` 出发：

```text
legacy g0:
  dp[1] <- { sync_us = L0, worker_us = 0, max_delay_us = 0, ranges = [] }

planned [0,1):
  worker_after = P01 + E
  delay = max(0, worker_after - C0)
  dp[1] <- { sync_us = 0, worker_us = worker_after, max_delay_us = delay, ranges = [[0,1)] }

planned [0,2):
  worker_after = P02 + E
  delay = max(0, worker_after - C0)
  dp[2] <- { sync_us = 0, worker_us = worker_after, max_delay_us = delay, ranges = [[0,2)] }
```

继续从 `legacy g0` 的状态转移：

```text
legacy g0 + legacy g1:
  sync_us = L0 + L1
  worker_us = 0
  max_delay_us = 0

legacy g0 + planned [1,2):
  sync_us = L0
  worker_after = P12 + E
  delay = max(0, worker_after - C1)
  max_delay_us = delay
```

继续从 `planned [0,1)` 的状态转移：

```text
planned [0,1) + legacy g1:
  sync_us = L1
  worker_us = P01 + E
  max_delay_us = previous_max_delay

planned [0,1) + planned [1,2):
  worker_after = P01 + E + P12 + E
  delay_at_second_wait = max(0, worker_after - C1)
  max_delay_us = max(previous_max_delay, delay_at_second_wait)
```

这里不把两个 delay 相加。举例：

```text
worker 完成第一个 copy group 的时间 W1 = 8
模型流不等待时到第一个 wait 的时间 C1 = 5
第一个 wait 暴露等待 D1 = max(0, 8 - 5) = 3

worker 完成第二个 copy group 的时间 W2 = 14
模型流不等待时到第二个 wait 的时间 C2 = 12
第二个 wait 相对原始模型流落后 W2 - C2 = 2
```

如果第一个 wait 已经让模型流整体推迟 3us，则模型实际到第二个 wait 的时间是 `C2 + 3 = 15`。worker 在 14us 已完成第二个 copy group，因此第二个 wait 不再新增等待。总暴露等待是：

```text
max(3, 2) = 3
```

不是：

```text
3 + 2 = 5
```

这就是 DP 状态维护 `max_delay_us` 的原因。

#### 计算覆盖估计

default DP 估计两个 wait point 之间可被 planned H2D 覆盖的模型流时间。当前只统计：

- 同一 logical stream 上的节点。
- 会生成实际 task 的节点。

不统计：

- Data / NetOutput。
- no task 节点。
- GE Local 虚拟节点。

该策略避免把无 task 节点当作可覆盖计算，降低过度乐观的风险。

#### H2D 成本估计

H2D 成本根据 input size 和内部固定参数估计：

- 小输入按固定小包耗时估计。
- 中等输入按线性模型估计。
- 大输入按带宽模型估计。
- 每个 input 叠加一次 item 调度成本。
- 每个 copy group 叠加一次 event 成本。

这些参数不对外暴露。需要人工调优时使用 manual config 直接控制 planned range。

### 流程设计

编译期流程：

```text
BuildPendingPlanIfEnabled
  Parse option
  AnalyzeInputs
  SelectInputs
  if option == manual config:
    ApplyManualPlan
  else:
    ApplyDefaultDp
  BuildPendingPlan
  RegisterWaits
  AddCopyStream
  ReGetTaskInfo
  SaveFinalPlanToModel
```

加载期流程：

```text
DavinciModel::Init
  Parse _ge_input_h2d_overlap_plan
  Validate copy stream / event / wait task
  Load planned input indexes
  Start worker
```

执行期流程：

```text
CopyModelData
  Copy legacy input
  Build planned copy request
  Submit request to worker

NnExecute
  Trigger model execution
  Model stream waits event before planned input first consumer
```

### 对子模块的修改

编译期：

- `compiler/graph/build/input_h2d_overlap_constants.h`
- `compiler/graph/build/input_h2d_overlap_plan.h`
- `compiler/graph/build/input_h2d_overlap_plan.cc`
- `compiler/graph/build/input_h2d_overlap_planner.h`
- `compiler/graph/build/input_h2d_overlap_planner.cc`

运行时：

- `runtime/v1/graph/load/model_manager/davinci_model_input_h2d_overlap_plan.h`
- `runtime/v1/graph/load/model_manager/davinci_model_input_h2d_overlap_plan.cc`
- `runtime/v1/graph/load/model_manager/davinci_model.cc`

接口：

- `inc/external/ge/ge_api_types.h`
- `api/atc/main_impl.cc`

### 错误处理

#### 系统错误

- 内存申请失败：返回失败，加载或执行终止。
- worker 启动失败：runtime plan 初始化失败。
- worker H2D copy 失败：记录 group/input/size 信息，并阻止后续正常执行。
- record event 失败：记录 event 和 stream 信息，并返回失败。

#### 接口错误

- option 非法：编译期返回参数错误。
- config JSON 解析失败：编译期返回参数错误。
- planned range 越界或重叠：编译期返回参数错误。
- plan attr 字段缺失或越界：加载期返回失败。
- planned input 非 host placement：执行期返回参数错误。

## 安全检查

### 编码军规

- 新增线程由模型生命周期管理，卸载时停止。
- 执行热路径不打印逐输入高频日志。
- 数组访问、stream id、event id、task id 均做边界校验。
- config 解析不接受未知字段，避免用户误配无效。

### 编码检查项

| 检查项 | 是否涉及 | 说明 |
|--------|----------|------|
| 是否涉及资源生命周期管理 | 是 | copy stream/event 属于模型资源，worker 属于模型生命周期 |
| 是否创建新线程 | 是 | 每个带 plan 的 `DavinciModel` 启动一个 H2D worker |
| 是否涉及输入地址生命周期 | 是 | planned host 输入在异步执行边界前必须保持有效 |
| 是否涉及越界风险 | 是 | plan 解析、input index、stream id、event id 均校验 |

## 兼容性检查

- 老 OM 在新 runtime 上：无 `_ge_input_h2d_overlap_plan`，保持原路径。
- 新 OM 在新 runtime 上：解析 plan 并启用特性。
- 新 OM 在老 runtime 上：老 runtime 不识别 plan，不作为强兼容目标。
- 默认关闭时：编译和执行行为保持不变。
- plan 非法时：加载或执行报错，不静默降级。

## DT设计

### 测试边界

编译期测试入口：

- option 解析。
- input 分析。
- base group 生成。
- default DP。
- manual config。
- wait request 注册。
- plan attr 序列化。

运行时测试入口：

- plan attr 解析。
- worker 启停。
- planned input 跳过 legacy copy。
- planned H2D copy。
- event record。
- 非法输入和 worker 失败路径。

测试出口：

- plan 内容与预期一致。
- stream/event/task id 校验通过。
- planned input index 正确。
- 错误路径返回值和日志符合预期。
- 模型卸载后 worker 退出。

### 测试设计

编译期用例：

- option 关闭时不生成 plan。
- default DP 单流生成 planned group。
- default DP 多流不自动生成 plan。
- manual config 生成指定 planned range。
- manual config range 越界、重叠、非法 token 报错。
- wait request 和 final plan 中 wait task id 正确。

运行时用例：

- 无 plan attr 时 runtime plan 不启用。
- 有 plan attr 时加载 planned input index。
- planned input host placement 时 worker 正常拷贝。
- planned input device placement 时报错。
- worker copy 失败路径。
- record event 失败路径。
- 模型析构时 worker 正常退出。

# 设计文档检查结果

- [x] 跨特性交叉影响：已按 `cross_feature_check.md` 检查静态 Shape、动态 Shape、动态 Shape 静态子图、离线和在线场景。
- [x] 关键特性设计原则：已加载 `known_shape_runtime.md`，设计遵循 V1 静态执行热路径约束，默认关闭，执行期避免无关日志和额外复杂逻辑。
- [x] 流资源约束：已加载 `stream_allocator.md`，设计通过现有 stream/event 机制追加 copy stream 和 wait event，保持 stream/event 资源由编译期统一写入。
- [x] 模块设计文档：已加载 `known_shape_executor.md` 和 `stream_allocator.md`，方案与 `DavinciModel` task sink 和流同步机制保持一致。

# 后续演进
- 支持动态shape
- 支持多流
