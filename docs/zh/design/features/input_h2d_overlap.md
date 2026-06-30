# 静态 Shape 输入 H2D 分批并行拷贝设计

## 简介

### 目的

本文描述静态 Shape 模型输入 H2D 分批并行拷贝的需求和设计，用于外部方案评审。目标是在模型存在大量 host 输入时，减少模型执行前全量输入拷贝导致的串行耗时。

### 范围

首期仅支持离线和在线静态 Shape v1 `DavinciModel` 执行流程，且仅处理 host 输入；该限制的背景见 [host-only 范围说明](#host-only-范围说明)。动态 Shape 执行流程不在首期范围内，但编译期输入依赖分析需要设计为可复用模块，便于后续 RT2 lowering 或动态 Shape 静态子图消费。

### 概念说明

- planned H2D：本特性接管并按计划调度的 host 输入到 device 输入内存的 H2D 拷贝；未纳入计划的输入仍走原有输入准备流程。
- 拷贝批次（copy group）：运行时 H2D 调度和 record event 的基本单位，对应结构体中的 `InputCopyGroup`。一个批次可以包含多个模型输入，这些输入作为一个整体发起 H2D：direct async 路径中多输入批次使用 `aclrtMemcpyBatchAsync`，sync worker 穿刺路径中多输入批次使用同步 `aclrtMemcpyBatch`；单输入批次分别使用 `aclrtMemcpyAsync` 或同步 `aclrtMemcpy`。不要求输入之间的 host buffer 连续，也不要求目标 device slice 连续。
- copy stream：编译期追加的一条无模型 task stream，计入 `ATTR_MODEL_STREAM_NUM`，加载期进入 `stream_list_`，执行期由 `InputH2DOverlapRuntimePlan::Launch` 使用。它不承载模型 task，也不由 `rtModelExecute` 触发。
- direct async H2D：planned H2D 当前采用的默认性能路径，执行期在内部 copy stream 上调用 `aclrtMemcpyAsync` 或 `aclrtMemcpyBatchAsync`，copy 属性为 host-to-device。该路径不做 `HOST_TO_BUF_TO_DEVICE` staging 快照，因此异步接口的 planned host 输入必须保持到用户可见的模型执行完成边界。
- `HOST_TO_BUF_TO_DEVICE`：ACL 异步 H2D 的 staging copy kind，对应 RTS `HOST_TO_DEVICE_EX`。该 copy kind 的语义是：`aclrtMemcpyAsync` 成功返回时已经完成用户 host 输入的内部暂存，后续 stream 上的 H2D 不再直接依赖用户原始 host 指针；调用方可以在接口成功返回后释放或复用该 host buffer。性能分析结论是：它可以闭合 host 输入生命周期，但不适合作为 H2D overlap 默认性能路径，原因见 [关键发现：staging copy kind 与性能目标冲突](#关键发现staging-copy-kind-与性能目标冲突)。
- wait point：模型内部插入 `EventWait` 的位置，放在某个输入的 first consumer 之前，保证计算 task 真正读该输入前 H2D 已完成。
- 一对多消费：同一个 Data/RefData 输出被多个下游节点读取。若这些下游节点最终落在多个 compute stream 上，每条 stream 都需要在本 stream 的最早读取 task 前插入 wait point。
- feature OM：携带 `_ge_input_h2d_overlap_plan` model attr 和模型内 wait task 的 OM。没有任何输入进入优化计划时不生成 feature OM。
- plan attr：写入 `ge::Model` 通用 attr 的 `NamedAttrs` 计划，attr 名称为 `_ge_input_h2d_overlap_plan`，通过 `AttrUtils::SetNamedAttrs/GetNamedAttrs` 传递。
- 目标内存 slice：一个输入在模型 device 内存中的目标区域，用 `allocation_id + allocation_offset + size` 描述；这里的 offset 是 device 侧目标内存偏移，不是用户 host buffer 偏移。
- 目标内存连续性：只用于后续性能优化判断，不是首期正确性条件。若同一批次内多个输入的目标 device slice 属于同一 `allocation_id`，且 `allocation_offset + size` 首尾相接，则认为目标 device slice 连续；但只要 host 侧输入 buffer 不连续，仍不能合成一次普通 H2D memcpy。首期不依赖连续性做合并拷贝。

## 总体概述

### 软件概述

GE 静态 Shape 执行器采用 Task Sink 模式，加载阶段预下发模型 task，执行阶段通过 `rtModelExecute` 触发设备侧任务链。当前 `DavinciModel::NnExecute` 在 `rtModelExecute` 前先调用 `CopyModelData` 完成非 zero-copy 输入拷贝；对 host 输入表现为 H2D 串行拷贝，导致所有待拷贝 host 输入完成后才开始计算。

### 软件功能

本特性新增编译期输入依赖分析和运行时分批 H2D 调度能力：

1. 编译期分析每个模型输入的 first consumer。
2. 生成可序列化的 input H2D overlap plan，记录每个输入要拷贝到的模型内存位置，以及模型内哪些计算流需要等待该输入就绪。
3. 编译期按最早被消费的时机划分拷贝批次；运行时按 plan attr 在 copy stream 上异步发起 planned H2D。
4. 模型内部在 first consumer 前等待对应 event，使后续输入拷贝可与前序计算并行。

性能收益和退化保护是本特性的核心判断标准。编译期 option 只表示允许尝试优化，不表示必然生成 feature OM；只有满足正确性条件和收益准入条件时才生成 plan attr，否则模型保持原有输入准备流程。

### 设计约束

- 默认关闭，通过编译期 option 开启；加载执行阶段根据 OM 是否携带 `_ge_input_h2d_overlap_plan` plan attr 决定是否启用。
- 编译期 option 表示允许生成 H2D overlap 优化计划，不表示强制优化所有输入；不满足 [plan 准入条件](#plan-准入条件不满足优化条件) 的输入保留原有输入准备流程。
- 不新增用户 API，不要求用户传入额外 stream。
- `NnExecute` 每次调用不创建或销毁 stream/event，不做非必要日志和内存分配。
- copy stream 和 event 在编译期进入模型资源计数，加载阶段通过现有 stream/event 创建流程统一创建，随 `DavinciModel` 生命周期释放。
- 首期采用外部 copy stream + 模型内 `EventWait`：用户 host 输入 H2D 由 `DavinciModel` 在执行期下发，模型内 task 只负责等待 ready event；RTS 地址模式限制见 [RTS 能力与 host 内存限制](#rts-能力与-host-内存限制)。
- 运行期 planned host H2D 始终在内部 copy stream 上异步入队，不使用地址模式 memcpy。每次执行由 host 代码从本次 host placement 输入取得 host src，并根据当前模型输入 device 内存计算 device dst 后下发 direct async H2D；planned 输入执行期不是 host placement 时直接返回 `PARAM_INVALID`，不做运行时 fallback。同步/异步模式只决定用户可见的完成边界，不改变 planned host H2D 的 copy stream 调度方式。接口细节见 [RTS 能力与 host 内存限制](#rts-能力与-host-内存限制)。
- 当前实现使用 direct async H2D 作为默认性能路径，不再依赖 `HOST_TO_BUF_TO_DEVICE` staging 契约闭合异步输入生命周期。同步接口的 host 输入保持到接口返回；`RunGraphWithStreamAsync` 的 planned host 输入保持到用户对传入执行 stream 调用 `aclrtSynchronizeStream` 成功返回；`RunGraphAsync` 的 planned host 输入保持到本次 callback 触发。staging 路径的性能问题见 [关键发现：staging copy kind 与性能目标冲突](#关键发现staging-copy-kind-与性能目标冲突)。
- 首期 planned H2D 只处理执行期 host placement 输入；编译期 plan 可覆盖 copy-only 输入和 refreshable 输入，但纳入 plan 的输入执行期必须传入 host placement。device copy-only 输入的 D2D overlap 仍不属于本特性范围。device 输入与 zero-copy/copy-only 输入路径的关系见 [host-only 范围说明](#host-only-范围说明)。
- 未纳入优化计划的输入继续走原有输入准备流程，不插入 `EventWait`，不写入 plan attr。对纳入计划的 host 输入，编译期必须确认首个读取该输入 device 数据的下沉 task，并能在该 task 前插入参与 GenTask 和流分配的模型内 `EventWait`；否则该输入不进入优化计划。若没有任何输入可纳入计划，则不生成 feature OM，模型保持原有输入准备流程。

### 假设和依赖关系

- 纳入本特性优化计划的输入在执行期必须为 host placement，并由 planned H2D 负责。同步接口的 host 输入生命周期仍到接口返回为止；异步接口的 planned host 输入需要保持到用户可见的模型执行完成边界，具体见 [host 输入 copy kind 与生命周期](#host-输入-copy-kind-与生命周期)。
- 允许在 feature OM 的模型 task 列表中新增 `EventWait` task，并配套 `_ge_input_h2d_overlap_plan` plan attr；新 runtime 加载时必须解析并校验该 attr。当前未发现可复用的旧 runtime 必拒绝机制，不新增专门前向兼容保护；老 runtime 不承诺加载新 feature OM。
- 编译期可追加一条不承载模型 task 的 copy stream 资源，并将对应 stream 数、event 数和 wait task 一并写入 OM；加载期通过现有 `ATTR_MODEL_STREAM_NUM`、`ATTR_MODEL_EVENT_NUM` 资源流程统一创建 stream/event。

## 评审项

1. 编译期 option 名称按 `ge.compile.inputH2DOverlap` 描述；取值为 `0`、`1` 或配置文件路径。event 数、copy group 数、入队数量、字节规模等默认阈值属于内部默认策略，不作为独立 option。
2. 不新增或修改 `graph_metadef/proto/task.proto` 中的 `ModelTaskDef` 结构；plan 通过 `ge::Model` 通用 `NamedAttrs` attr 承载。

### 当前实现切片

当前代码已落地首期运行时、序列化基础、编译期 option gate、候选 plan 分析、copy-only 准入、默认单 feature map copy-info 桥接、分段 feature map runtime-resolved 目标解析、按最早 consumer topo index 排序的单输入 base group、默认策略下的单流 DP 与 cost model、DP 输出区间到最终 copy group 的合并、按 copy group 的执行期 batch H2D 下发、plan summary 日志、pending plan、wait request 登记、copy stream 追加、最终 plan 回填、正常 known-shape 构建路径接线，以及 copy stream record event 硬件 task 上限拦截。不代表完整收益准入和系统级端到端验证已经完成：

- `ModelTaskDef` 不新增 typed 字段；plan 使用 `_ge_input_h2d_overlap_plan` `NamedAttrs` attr 承载，内部 `copy_group` 表示运行时调度批次。
- 为控制主流程文件复杂度，编译期公共常量已集中到 `compiler/graph/build/input_h2d_overlap_constants.h`；编译期 plan 分析、准入、wait 登记和最终 attr 写入逻辑已收敛到 `compiler/graph/build/input_h2d_overlap_plan.cc` 与 `compiler/graph/build/input_h2d_overlap_planner.cc`；`DavinciModel` 侧 plan 初始化、planned input buffer 获取和 planned H2D 下发逻辑已收敛到 `runtime/v1/graph/load/model_manager/davinci_model_input_h2d_overlap_plan.cc`。
- `DavinciModel::Init` 已通过 `InputH2DOverlapRuntimePlan::Init` 解析并校验 `_ge_input_h2d_overlap_plan`、copy stream、event wait task、copy-only 输入目标 slice，以及 refreshable 输入运行期 allocation 解析结果的一致性。
- `NnExecute` 已在原有输入准备路径中跳过 planned 非 merge 输入，先完成 legacy 拷贝，再通过 `InputH2DOverlapRuntimePlan::Launch` 提交 planned H2D worker 请求并触发模型执行；V1 `RunGraphWithStreamAsync(ge::Tensor)` 设置 `ge.exec.hostInputIndexes` 时，planned 输入只复用该 option 识别 host placement，不再进入 legacy host-input staging 链路；`RunGraphAsync` 的后台队列执行路径不走 `NnExecute`，已在 `DavinciModel::Run` 中接入同一 runtime plan 调度：legacy 输入准备路径跳过 planned 非 merge 输入，先处理 legacy 输入，再提交 planned H2D worker 请求并触发模型执行，随后同步模型 stream 后触发 callback。若原路径已启用 merge-H2D，merge block 仍保持原整块 H2D；planned merge 输入随 legacy merge-H2D 准备好后会传给 runtime plan，worker 跳过这些 input 的 H2D，但仍按 group record event，避免为了 planned slice 打碎原有 merge-H2D。
- `ge.compile.inputH2DOverlap` 已作为公共 option 和内部校验项接入，支持 `""/0/1/配置文件路径`；缺省、空值和 `0` 保持关闭，`1` 表示按默认策略尝试生成 plan，非 `0/1` 非空值按 JSON 配置文件路径解析。当前为前端接入前的临时验证需求，编译期同时支持 `INPUTH2D_OVERLAP` 环境变量覆盖该 option，取值语义相同。
- `ModelBuilder::BuildModelForGetTask` 已在 `CompileSingleOp` 之后、`InsertSyncNodesByLogicStream` 之前接入 feature gate。option 开启时会构建 pending plan，并把 wait request 登记到 `StreamAllocator`。
- 动态 shape 和 unknown shape 不支持本特性。`GraphBuilder::Build` 在动态根图入口显式返回 `UNSUPPORTED`；动态根图拆出的 known 子图若进入 known-shape build，`InputH2DOverlapPlanner` 会沿父图链路识别动态标记并返回 `UNSUPPORTED`，避免生成运行时才失败的 feature OM。
- compiler plan builder 基于 Data index、Data output offset/size、下游 consumer 逻辑 stream 和拓扑顺序，筛选每条 consumer stream 的最早 wait point；显式 `_no_task=true` 和 `kEngineNameGeLocal` 节点会作为透明节点继续向后查找真实消费点，避免 wait 落在不生成 task 的节点上。
- copy-only 目标映射已覆盖默认单 feature map 场景；带 `sub_mem_offsets_` 的分段 feature map 场景不在编译期写死 allocation id/offset，因为加载期 `logical_mem_allocations_` 顺序可能与编译期分段信息不一致，planned 输入会作为 runtime-resolved 输入写入 plan，由加载期从 `input_index_to_allocation_ids_` 或 `input_indexes_to_copy_info_` 解析真实目标 allocation/slice。编译期先按单输入生成 base group，再按最早 `consumer_topo_index` 升序排列；`1` 模式默认用单流 DP 估算 legacy 同步 H2D、planned worker H2D、可覆盖 compute 窗口和 event 成本，由 DP 决定哪些 base group 保持 legacy、哪些连续 base group 合并为最终 planned copy group。该合并是 DP 输出结果，不是 DP 前的固定预处理；它减少 event/wait 数，并让运行期以合并后的 group 作为 batch H2D 单元，但不会把多个 host buffer 或 device slice 合成一段连续 memcpy。若 wait point 涉及多条 logical stream，默认 DP 不生成 plan。copy stream record count 复用 `rtGetMaxStreamAndTask(RT_NORMAL_STREAM)` 返回的 normal stream 单流 task 上限做硬件拦截。配置文件路径中若包含 include/exclude、topo 或 bytes 过滤规则，则按显式配置选择 plan；只配置 `dp_estimation` 时仍走默认 DP。配置不能绕过正确性准入和可查询硬件限制。真实 `wait_task_id` 位置校准仍未实现。
- `StreamAllocator` 已提供通用 external wait request：外部调用可登记 consumer node，由 `InsertSyncNodesByLogicStream` 分配连续 event id，并在生成同步节点阶段只插入 standalone `Recv` wait 节点，不生成配对 `Send`。
- `ModelBuilder::RefreshRealStream` 已在 stream split 刷新后追加一条无模型 task 的 copy stream，并把 `copy_stream_id` 保存到 builder 内 pending plan。
- `GraphBuilder::BuildForKnownShapeGraph` 已在 `ReGetTaskInfo` 之后、`SaveDataToModel` 之前调用 `ModelBuilder::SaveInputH2DOverlapPlan`，基于最终 `ModelTaskDef` 回填 plan attr。
- `ModelBuilder` 已在 plan 通过准入后打印一次编译期 INFO summary，日志前缀为 `[InputH2DOverlap] plan admitted` 和 `[InputH2DOverlap] plan group[...]`，用于观察实际采用的 group 顺序、输入、字节数、最早 consumer topo index、wait point、planned total bytes、non-first group bytes 和 copy stream record count。INFO 级别保留 option、准入/拒绝、copy group 合并前后数量、pending plan、copy stream、save/load plan、sync worker 线程启动/退出等低频状态日志；执行期每轮 planned H2D launch summary 为 DEBUG，不在 `NnExecute` 每次执行路径逐 input 打印 INFO。
- option 关闭、没有可准入 plan，或默认 DP 没有留下 planned group 时，编译期保持 no-op；一旦编译期已经插入本特性 wait 并追加 copy stream，final plan 构建或序列化失败直接返回错误，不再做 late rollback。
- 已补 builder 级 option-on 最小 feature plan LLT，覆盖 pending plan、standalone `Recv` wait 插入、copy stream id 追加和 plan attr 写出；已补 copy group deadline-aware 排序 LLT，覆盖 input index 顺序与 first consumer 拓扑顺序不一致时按更早 consumer group 先拷贝；已补 full `GraphBuilder` 级正向 LLT，覆盖正常 `GraphBuilder::Build` 自动写出 feature OM；已补 compiler 生成 feature OM 到 runtime loader 的最小契约 LLT，覆盖 `GraphBuilder::Build` 产出的 plan attr 可被 `InputH2DOverlapRuntimePlan::Init` 初始化；已补 `GraphBuilder` option-off、compiler no-plan 到 runtime loader no-op 契约、配置文件路径正向和 no-wait no-op LLT，覆盖 option 关闭或默认策略过滤后不写 plan attr，no-plan `ModelTaskDef` 可被 runtime loader 按 disabled plan 接受，配置文件路径可写出 feature OM，但不能在无真实 wait point 时写 feature OM；已补 `ModelBuilder` 默认策略和 copy stream record 硬件 task 上限 LLT，覆盖默认策略选择 planned group、配置文件显式过滤规则跳过默认 DP，但超过 normal stream 单流 task 上限时保持 no-op；已补 `ModelBuilder` finalization 缺失 wait task 失败 LLT；已补 runtime `NnExecute` no-plan 和 feature plan 执行路径 LLT，覆盖空 `ModelTaskDef` 初始化后沿用原 copy-only 拷贝到 compute stream，copy-only planned H2D 和 refreshable host planned H2D 在 `rtModelExecute` 前入队、planned 输入非 host placement 直接失败、同一 plan 可重复执行、H2D/record event 入队失败时不调用 `rtModelExecute`，且不污染后续执行。系统级端到端执行验证仍待补齐。

## 性能

性能收益和退化保护是本特性的核心判断标准，因此本节前置说明执行收益、退化风险和收益准入策略。

### 执行性能

收益来自后续输入 H2D 与前序 compute overlap。风险来自额外 event、copy stream 调度和拷贝批次管理开销。默认策略采用单流 DP：

- 每个 input 的 H2D 成本按 item 粒度估算；小于 64 KB 的 item 按固定耗时估算，较大 item 按平台带宽和有效带宽系数估算。
- 多输入 planned group 按 `aclrtMemcpyBatch` 单次基础成本加组内 item 成本求和，不按 group 总字节一次性估算。
- 每个 wait point 额外计算 event 成本。
- DP 在单输入 base group 上选择 legacy 同步 H2D 或 planned worker H2D 区间，预计目标为 `sync_h2d_us + max_exposed_wait_us`；配置文件中若包含显式过滤规则，则跳过默认 DP，用于 profiling 调优。
- copy stream record event 数超出 `rtGetMaxStreamAndTask(RT_NORMAL_STREAM)` 返回的 normal stream 单流 task 上限时不生成 feature OM；该硬件上限不能绕过。
- 用户输入 staging 成本过高时不作为预期收益场景；RTS `HOST_TO_BUF_TO_DEVICE` 的 H2H 快照成本见 [RTS 能力与 host 内存限制](#rts-能力与-host-内存限制)。

#### 关键发现：staging copy kind 与性能目标冲突

H2D overlap 的性能目标是把输入 H2D 推迟到模型执行期，并用前序 compute 覆盖后续输入的 DMA 时间。该目标要求 planned H2D 的 host API 调用本身接近轻量入队；如果 API 调用阶段已经完成大块 host staging，则模型执行还没有启动，主要输入准备成本已经发生，后续 device timeline 上看到的 `MEMCPY_ASYNC` 只剩内部暂存区到 device 的 DMA。

结合 ACL API 统计和 device task timeline，`ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE` 可能把大部分耗时放在 `aclrtMemcpyAsync` 调用内部的用户 host 快照和内部 buffer 管理上；真正出现在 copy stream 上的 device DMA 反而较短。planned H2D 又必须在调用 `rtModelExecute` 前顺序下发 H2D API 和 record event，因此如果 planned 路径使用 staging copy kind，staging API 耗时会直接推迟模型启动，不能被模型 compute 覆盖。仅看 device timeline 容易误判为 H2D 已经异步化；评估本特性必须同时看 ACL API timeline、device task timeline 和端到端耗时。

一次 input H2D overlap 样例观测如下，数据只用于说明量级，不作为固定准入阈值。样例配置为 `dim=2048`、`DT_FLOAT`、4 个 host input；单个用户输入数据量为 `2048 * 2048 * 4 = 16,777,216 bytes`，即 16 MiB，4 个输入合计 64 MiB。编译期 plan 日志中的单 input bytes 可能显示为 16,777,248 bytes，这是 GE 内部按 slice 对齐后的统计值，比用户 tensor 数据多 32 bytes。

同样约 16 MiB/input 的 profiling 对比摘要如下：

| 路径 | 单 input 数据量 | API 侧耗时 | device DMA 耗时 |
| --- | --- | --- | --- |
| `HOST_TO_BUF_TO_DEVICE` staging | 约 16 MiB | 约 11 ms/input | 约 1.2 ms/input |
| direct `HOST_TO_DEVICE` async | 约 16 MiB | 约 45 us/input | 约 0.72 ms/input |

因此 staging 不适合作为默认性能路径，核心瓶颈不是 device 上约 1 ms 的 DMA，而是 `aclrtMemcpyAsync(..., HOST_TO_BUF_TO_DEVICE)` API 本身对 16 MiB input 产生约 11 ms 级别的 host 侧快照/暂存成本，而且该成本发生在 `rtModelExecute` 前，基本无法被模型计算掩盖。

| 指标 | 观测值 | 结论 |
| --- | --- | --- |
| `aclrtMemcpyAsync(..., HOST_TO_BUF_TO_DEVICE)` API | 4 次合计约 45.38 ms，平均约 11.34 ms，单次约 10.92-11.69 ms | staging 成本主要发生在 host API 调用内 |
| copy stream 上的 `MEMCPY_ASYNC` device task | 4 次单次约 1.19-1.26 ms，合计约 4.90 ms | device timeline 看到的 DMA 远小于 host API 耗时 |
| legacy 同步 `aclrtMemcpy` API | 6 次合计约 7.24 ms，平均约 1.21 ms；其中最大单次约 6.96 ms | 与 staging async API 相比，API 侧耗时量级更小 |
| profiling `InputCopy` 汇总 | 约 46.00 ms | 与 4 次 staging async API 合计接近，说明主要输入准备耗时压在 staging API 阶段 |

同样数据量下，direct `HOST_TO_DEVICE` planned H2D 的一组观测为：`aclrtMemcpyAsync(..., HOST_TO_DEVICE)` API 4 次合计约 180.83 us，平均约 45.21 us；copy stream 上的 `MEMCPY_ASYNC` device task 单次约 0.72-0.75 ms。该对比说明 direct 路径的 host API 调用更接近轻量入队，模型可以更早触发；实际 DMA 仍在 copy stream 上执行，并可与模型 compute 形成流水。

该样例中 staging async API 的单次平均耗时约为 staging device DMA task 的 9 倍，且这些 API 调用发生在 `rtModelExecute` 之前；即使 device 侧出现 `MEMCPY_ASYNC`，主要成本也已经无法与模型 compute overlap。direct async H2D 虽然要求异步接口的 host buffer 保持到执行完成边界，但避免了 16 MiB 级输入在 API 调用内发生约 11 ms 的 staging 快照成本，因此更符合本特性的性能目标。

结论：`HOST_TO_BUF_TO_DEVICE` 能简化生命周期正确性，但与本特性的默认性能目标冲突，不应作为默认性能路径。当前 planned H2D 默认路径使用 direct async H2D（普通 `HOST_TO_DEVICE` 异步拷贝），异步接口的 planned host 输入需要保持到用户可见的本次模型执行完成边界：`RunGraphWithStreamAsync` 对应用户同步传入执行 stream，`RunGraphAsync` 对应本次 callback 触发。使能 H2D overlap 的异步接口可以比未使能或 staging 实现要求更长的 host 输入生命周期；这是换取真实 overlap 收益的用户契约变化，需要在接口资料中显式说明。

#### Profiling 归因口径

评估 `RunGraphAsync` 和 `RunGraphWithStreamAsync` 时，不能只用 API summary 的 max/avg 归因。需要在同一份 JSON trace 中按同一 iteration 对齐 `aclrtMemcpyAsync`、`aclrtRecordEvent`、`aclmdlRIExecuteAsync`、`aclrtSynchronizeStreamWithTimeout`、`Model@OutputCopy`、device `MEMCPY_ASYNC`、`EVENT_WAIT` 和 compute task 的 `ts/dur`。如果已经进入 `DavinciModel::Run` 的 `HandleInputData`、`InputH2DOverlapRuntimePlan::Launch` 或 `aclmdlRIExecuteAsync`，编译、模型加载、`DoTaskSink` 已完成；此后出现在多个 planned H2D group 之间的 100ms 级 host/API 毛刺不应再解释为加载线程未完成，而应优先按某次 `aclrtMemcpyAsync`、RTS/profiling lazy 初始化或 runtime enqueue 阻塞排查。

`examples/gesession/input_h2d_overlap` 样例支持 `--iterations N` 和脚本环境变量 `H2D_OVERLAP_ITERATIONS`，用于在同一进程内采集多次执行。pipeline 样例构造更深的计算链，适合观察 copy stream 与 compute stream 的流水关系；建议 profiling 时至少采集 2 到 3 次执行。若 100ms 级毛刺只出现在第 1 次执行，更可能是首次执行或 profiling lazy 行为；若后续 iteration 仍稳定落在 planned H2D enqueue 阶段，再继续分析 direct H2D API 或 RTS 行为。

### 收益保护与退化场景

本特性的目标是性能优化，不是改变正确性路径。因此编译期 option 只表示“允许尝试生成优化计划”，不能理解为只要 analyzer 找到 first consumer 就一定生成 `InputH2DOverlapPlan`。首期采用保守准入：收益不明确或额外开销过高时不生成 feature OM，模型保持原有输入准备流程。

典型可能退化的场景如下：

| 场景 | 退化原因 | 首期处理 |
| --- | --- | --- |
| 大部分输入都被首个可执行 task 消费 | planned H2D 基本都落在首批次，模型启动后马上 wait，后续可 overlap 的 H2D 很少 | 默认 DP 会把不能被前序 compute 覆盖的输入留在 legacy 同步 H2D |
| 首批次字节数占比过高 | 即使后续还有批次，主要拷贝耗时仍发生在模型计算前或第一个 wait 前 | 默认 DP 按输入顺序切分 legacy/planned，不用整图比例硬拒绝后段输入 |
| 输入很多但单个输入很小 | H2D API 调用、event record、wait task 的固定开销可能超过 overlap 收益 | cost model 按 item 和 event 计成本，DP 只在收益更好时合并连续 planned 区间 |
| 同一个输入被很多 compute stream 消费 | 同一批次需要多个独立 event，EventWait 数量增加，调度开销上升 | 默认 DP 只支持单 logical stream，跨多流场景保持 no-op 或交给显式配置 |
| copy group 数量过多 | copy stream 串行提交大量 record event，host 下发和设备调度开销上升 | DP 可把连续 planned base group 合并为更少的最终 copy group；硬件上限按 record event 数检查 |
| copy stream record event 过多 | worker sync 方案下 H2D 由常驻 host worker 调同步拷贝 API，copy stream 上执行期动态入队的是 record event；record 过多可能触发 runtime 资源限制或增加调度开销 | 复用 `rtGetMaxStreamAndTask(RT_NORMAL_STREAM)` 获取 normal stream 单流 task 上限；record 数超限时不生成 feature OM，配置文件路径也不能绕过 |
| 用户输入 staging 成本过高 | `HOST_TO_BUF_TO_DEVICE` 会在调用返回前完成用户 host 输入的暂存快照，再由 copy stream 执行 H2D；H2H 快照和内部 buffer 管理会进入执行期下发成本，且可能直接推迟模型启动 | 默认路径不依赖 staging copy kind；若无法使用 direct async H2D，不承诺 overlap 性能收益 |

#### Plan 准入条件（不满足优化条件）

“不满足优化条件”指输入或整图 plan 没有通过以下准入检查。未通过准入的输入不写入 plan，不插入 `EventWait`，执行期继续走原有输入准备流程；已经写入 plan 的输入执行期不再做运行时 fallback。

单输入正确性准入：

1. 输入属于首期范围内的静态 shape v1 known-shape `DavinciModel` 普通模型输入；动态 shape 和 unknown shape 显式开启本特性时报 `UNSUPPORTED`，控制流、no-tiling 等场景不纳入首期 plan。
2. 输入必须能在加载期解析出稳定的目标 device slice：copy-only 输入使用 `input_indexes_to_copy_info_` 中的 `allocation_id + offset + size`；refreshable 输入使用 `input_index_to_allocation_ids_` 指向的输入 allocation，offset 固定为 0。若两者都无法解析，则 feature OM 加载失败。
3. Analyzer 能证明该输入的 first consumer，即首个真正读取该输入 device 数据的模型 task；仅修改元数据、无 device task 或不读输入数据的节点不能作为 first consumer。
4. 能在 first consumer 前插入参与 GenTask、流分配和资源统计的模型内 `EventWait`；如果 wait 插入点无法证明早于真实读取，则该输入不进入 plan。
5. 输入在一个 plan 中只能出现一次，且能映射到稳定的目标 device slice，即 `allocation_id + allocation_offset + size`。

整图收益和资源准入：

1. `1` 默认策略用单流 DP 和 cost model 决定 plan。base group 是按 first consumer topo 排序后的单输入 group；DP 自己决定哪些输入走 legacy，同一段连续 planned base group 是否合并为最终 copy group。
2. 该思路借鉴 DAG 多流默认策略：没有 profiling cost 时，不做精确性能承诺，而是用拓扑顺序、估算负载和同步开销等静态信号做启发式选择；有真实 profiling 后仍建议通过配置文件收窄或放开输入范围。
3. `copy_stream_record_count` 不超过 `rtGetMaxStreamAndTask(RT_NORMAL_STREAM)` 返回的 normal stream 单流 task 上限；worker sync 方案下 copy stream 执行期动态入队的是 record event，H2D 同步 API 发生在 host worker 线程，不计入 copy stream task 数。该硬件上限不能被配置文件路径覆盖。

配置文件路径只跳过默认 DP，不绕过正确性准入和资源硬上限。执行期如果 planned 输入不是 host placement，属于已经生成 feature OM 后的接口错误，`InputH2DOverlapRuntimePlan::Launch` 返回 `PARAM_INVALID`，不属于本节的编译期 no-op 回退。

收益准入指标说明如下：

| 指标 | 含义 | 编译期来源 | 性能意义 |
| --- | --- | --- | --- |
| `planned_input_count` | 纳入 plan 的输入个数 | 输入依赖分析结果 | 输入过少时，额外 stream/event/wait 开销难以被摊薄。 |
| `planned_total_bytes` | 纳入 plan 的输入总字节数 | 模型输入描述和内存分配结果 | 总拷贝量影响 planned worker 成本；字节越大越需要更靠后的 first consumer 才容易被遮盖。 |
| `copy_group_count` | planned H2D 拆成的拷贝批次数 | 拷贝批次划分结果 | 过少表示缺少后续批次可并行，过多表示 record/wait 和小拷贝开销过大。 |
| `copy_group_order` | copy stream 上各批次的 H2D 入队顺序 | 每个 group 的最早 first consumer | 更早消费的 group 应更早拷贝，避免 compute stream 先到 wait 后才发现对应 H2D 排在 copy stream 后面。当前实现用最早 `consumer_topo_index` 升序作为初始 EDF 代理。 |
| `first_group_bytes` | 首批次输入总字节数 | 拷贝批次划分结果 | 首批次通常会阻塞模型最早消费点，字节数过大时难以被计算遮盖。 |
| `non_first_group_bytes` | 除首批次外的输入总字节数 | `planned_total_bytes - first_group_bytes` | 用于 plan summary 和调优观察；默认策略不再用固定阈值硬拒绝。 |
| `first_group_bytes / planned_total_bytes` | 首批次字节占比 | 由前两个字节数计算 | 用于 plan summary 和调优观察；默认策略改为 DP 切分，避免首批次比例把后段大输入整体误拒绝。 |
| `first_consumer_task_index` | 首批次最早 wait point 对应的模型 task list 位置 | wait 节点插入和 GenTask 结果 | 位置越靠前，模型启动后越早等待 H2D，可用于遮盖首批次的计算越少。当前实现不再把 analyzer 阶段的 `first_consumer_topo_index` 作为独立拒绝条件，仅保留在 plan summary 中用于排障和后续真实 `wait_task_id` 阈值校准。 |
| `new_event_count` | 本特性新增 event 数 | 每个 copy group 的去重 consumer stream 集合 | event 多会增加 record/wait/reset 开销，并消耗模型 event 资源；cost model 按最终 group 内 logical stream 数计 planned event 成本，硬件上限仍按 record 数检查。 |
| `new_wait_task_count` | 新增 `EventWait` task 数 | 最终 copy group 的 wait point 数量 | wait task 多会增加模型 task 数和调度开销；默认单流 DP 下一个 planned group 只保留最早 wait point，因此 wait task 数等于 planned group 数。 |
| `planned_h2d_call_count` | 执行期 planned H2D API 调用次数 | copy group 数；direct async 路径单输入 group 调 `aclrtMemcpyAsync`、多输入 group 调 `aclrtMemcpyBatchAsync`；sync worker 路径单输入 group 调同步 `aclrtMemcpy`、多输入 group 调同步 `aclrtMemcpyBatch` | 调用次数过多时，host 下发和 runtime 调度固定开销变高。 |
| `planned_h2d_item_count` | 执行期 planned H2D item 数 | plan 中输入数 | batch copy 后 item 数不等于 API 调用次数，用于观察实际 planned 输入规模。 |
| `record_event_count` | 执行期 copy stream 上 record event 调用次数 | `new_event_count` | record 太多会增加 copy stream 动态入队数量和 event 调度开销。 |
| `copy_stream_record_count` | 每次执行向 copy stream 入队的 record event 数 | `record_event_count` | worker sync 方案下 copy stream 上只有 record event 需要受 normal stream 单流 task 上限控制；H2D 同步 API 调用发生在 host worker 线程，不按 copy stream task 计数。 |
| `avg_h2d_bytes` | 平均单次 planned H2D 字节数 | `planned_total_bytes / planned_h2d_call_count` | 平均值过小表示大量小拷贝，容易被 API 调用和 event 开销抵消。 |

这些指标在编译期可获得：输入大小来自模型输入描述和内存分配结果，first consumer 和 wait point 来自依赖分析，最终 stream/event 信息在 `RefreshRealStream` 后回填，wait task 信息在 `ReGetTaskInfo` 补齐或更新 task def 后回填，copy group、新增 event 数、planned H2D 调用数和 copy stream record 数在序列化 plan 前已经确定。当前实现先把单输入 base group 按最早 `consumer_topo_index` 升序排列；`1` 默认策略在此基础上用 cost model 估算 legacy 同步 H2D、planned worker H2D、first consumer 之间可覆盖的 compute 窗口和 event 成本，再由 DP 同时决定 legacy/planned 切分和 planned 区间合并。合并后的 group 对每条 logical stream 只保留最早 wait point，默认单流 DP 下一个 planned group 只对应一个 record/wait。配置文件路径跳过默认 DP，用于 profiling 调优。资源硬上限方面，当前实现用 `rtGetMaxStreamAndTask(RT_NORMAL_STREAM)` 获取 normal stream 单流 task 上限，并要求 `copy_stream_record_count = record_event_count` 不超过该上限，配置文件路径也不能绕过该硬件限制。当前尚未接入可靠的编译期 event 总数硬件查询。

首期不能给出“生成 plan 必然收益”的绝对保证，因为实际收益还受用户 host 内存类型、PCIe/HCCS 带宽竞争、算子真实执行时长和运行时调度影响；其中用户 host 内存类型只有执行期才能判断。设计目标是通过默认策略把明显不收益的模型排除掉，使生成 feature OM 的场景大概率满足：拷贝总量足够大、后续批次占比足够高、首批次占比不过高、同步开销受控。`HOST_TO_BUF_TO_DEVICE` staging 成本不是单纯编译期阈值能可靠判断的问题；最终阈值和 copy kind 策略需要用 ACL API timeline、msprof device timeline 和端到端耗时一起校准，并作为默认策略的内部实现参数固化。

#### 单流 DP 收益模型（默认策略）

当前 `1` 默认策略在单 compute stream 场景下用动态规划和 cost model，统一决定哪些输入保留 legacy 同步 H2D、哪些输入进入 planned H2D、planned 输入如何成组。多 compute stream 暂不进入 DP 默认策略，因为跨流同步链和关键路径难以用单调窗口估算；若 planned wait point 涉及多条 logical stream，默认 DP 策略保持 no-op，用户可使用配置文件显式选择。

单流 DP 的核心假设：

1. 输入按 first consumer 顺序排列。
2. Compute1 依赖模型执行前 legacy 同步 H2D，不能遮盖自身依赖的输入拷贝。
3. H2Dgroup_i 只能被其 first consumer 之前的 Compute_i 遮盖；若 `estimated_h2d_us(group_i) <= estimated_compute_us(window_i)`，该 group 的 H2D 成本可近似被完全覆盖，否则只把差额计入执行耗时。
4. planned group 的 wait point 必须位于同一 logical stream，且 consumer 顺序单调；否则不使用 DP 默认策略。

目标函数：

```text
Minimize:
  sync_h2d_us(legacy_inputs)
  + max_exposed_wait_us(planned_worker_h2d + event - sync_h2d - cover_compute)
```

DP 状态：

```text
dp[pos] 保存处理完前 pos 个 base group 后的一组 Pareto 状态：
  sync_us:   主线程 legacy 同步 H2D 累计耗时
  worker_us: worker planned H2D + record event 累计耗时
  max_delay_us: 当前 planned worker 进度在各 wait point 暴露出来的最大等待

状态总代价为 sync_us + max_delay_us。
```

转移：

```text
1. base_group[pos] 走 legacy 同步 H2D:
   dp[pos + 1] <- state.sync_us + legacy_h2d_us(base_group[pos])

2. base_group[pos..end) 组成一个 planned group:
   worker_us' = state.worker_us + planned_h2d_us(pos..end) + event_us(pos..end)
   exposed_wait_us = max(0, worker_us' - state.sync_us - cover_compute_us(pos))
   dp[end] <- max_delay_us' = max(state.max_delay_us, exposed_wait_us)
```

这样“最开始的同步拷贝放哪些输入”也由同一个 DP 决定，而不是单独做 1/2、1/3、1/4、1/5 的固定切分。早消费、太碎或不能被前序 compute 覆盖的输入会自然留在 legacy 同步 H2D；后段能被覆盖的输入会进入 planned group。

估计值初始规则：

| 参数 | 初始估计 | 说明 |
| --- | --- | --- |
| `compute_op_us` | 2 us/op | 在没有 profiling cost 时，把单流 compute window 内每个可执行算子按 2 us 估算。 |
| `h2d_peak_bandwidth_gbps` | 32 GB/s | A2 形态 H2D 峰值带宽估计；A5 等平台可在配置文件中调大。 |
| `h2d_large_alpha` | 0.31 | 单 item 大于 8 MB 时的有效带宽系数。 |
| `h2d_mid_alpha` | 0.15 | 单 item 64 KB 到 8 MB 时的有效带宽系数。 |
| `h2d_small_us` | 6 us/item | 单 item 小于 64 KB 时按固定耗时估计。 |
| `h2d_small_threshold` | 64 KB | 小 item 阈值。 |
| `h2d_large_threshold` | 8 MB | 大 item 阈值。 |
| `batch_copy_base_us` | 待校准 | `aclrtMemcpyBatch` 的单次 API 固定成本；首版可先置 0 或从 example/PB1 日志拟合。 |
| `h2d_item_us` | 16 us/item | planned worker 路径中每个 batch item 的额外固定成本，用于覆盖 batch 内逐 item 校验、描述构造、unregistered host staging 等非字节带宽开销；legacy sync 路径不套用该项。 |
| `event_us` | 1 us/event | 每个 planned wait point 对应一次 record/wait 额外开销。 |

legacy sync H2D 估计只按每个输入的字节成本累加；planned worker H2D 估计不按 group 总字节一次性除以带宽计算，而是：

```text
legacy_h2d_us(group) =
  sum(bytes_cost(input_k))

planned_h2d_us(group) =
  batch_copy_base_us
  + sum(bytes_cost(input_k) + h2d_item_us)
```

原因是执行期虽然调用 `aclrtMemcpyBatch`，但 batch 内仍是多个 src/dst item，runtime/driver 内部仍可能逐 item 校验、建描述和调度 DMA。PB1 这类小块多 item 网络若按总字节估算，会明显低估 planned H2D 成本。`h2d_item_us` 只修正新增 worker planned 路径；原有 legacy `InputCopy` 路径内部实现不同，暂不共用该固定成本。

这些估计值不建议全部暴露为正式 GE option。首期可在配置文件中增加一个内部 `dp_estimation` 节点用于穿刺验证；只配置 `dp_estimation` 时仍走默认 DP，只配置 include/exclude、topo、bytes 过滤规则时才进入显式配置选择模式。

```json
{
  "dp_estimation": {
    "compute_op_us": 2,
    "h2d_peak_bandwidth_gbps": 32,
    "h2d_large_alpha": 0.31,
    "h2d_mid_alpha": 0.15,
    "h2d_small_us": 6,
    "h2d_small_threshold": 65536,
    "h2d_large_threshold": 8388608,
    "batch_copy_base_us": 0,
    "h2d_item_us": 16,
    "event_us": 1
  }
}
```

后续若 DP 在 PB1、example 和更多模型上稳定，再把默认估计值固化为内部策略，只保留必要的 profiling/config 调优入口。

#### Profiling 驱动配置

真实网络可能出现全量 planned overlap 负收益：`Model@InputCopy` 下降，但模型内 `EVENT_WAIT` 和 `Model@ModelExecute` 上涨更多，说明 worker H2D 没有被 first consumer 前的 compute 覆盖。为支持这类网络调优，`ge.compile.inputH2DOverlap` 可直接配置为 JSON 文件路径：

```text
ge.compile.inputH2DOverlap=/path/to/input_h2d_overlap.json
```

配置只在编译期过滤 base group，不影响单输入正确性检查和 `rtGetMaxStreamAndTask(RT_NORMAL_STREAM)` 等硬件上限。过滤发生在单输入 base group 生成之后、默认 DP 之前；显式配置时跳过默认 DP，便于定位某个输入或某段 first consumer topo 对性能的影响。

支持字段：

| 字段 | 类型 | 语义 |
| --- | --- | --- |
| `min_first_consumer_topo` / `max_first_consumer_topo` | 非负整数 | 过滤 first consumer topo 范围。 |
| `min_group_bytes` / `max_group_bytes` | 非负整数 | 过滤 group 字节数范围；`max_group_bytes=0` 表示不限制。 |
| `include_input_indexes` / `exclude_input_indexes` | 整数数组 | 按 group 内 input index 保留或排除。 |
| `include_wait_points` / `exclude_wait_points` | 字符串数组 | 按 wait point 节点名保留或排除。 |

exclude 优先级高于 include。include 为空表示不按 include 收窄；多个 include 字段之间任一命中即可。min/max 范围字段与 include/exclude 结果为“与”关系。配置按输入对应的 base group 生效，最终是否合并为 copy group 由显式过滤后的 group 列表决定。日志中的 `plan group[n]` 只用于人工定位，不作为配置接口，避免过滤后重编号导致配置漂移。

示例：

```json
{
  "min_first_consumer_topo": 1300,
  "min_group_bytes": 262144,
  "exclude_wait_points": ["imported/Vn7qBHdZzK"],
  "include_input_indexes": [181, 254, 250]
}
```

## 特性需求分析与设计

### 整体介绍

当前流程：

```text
RunGraph / GeSession::RunGraphWithStreamAsync(gert::Tensor):
NnExecute
  -> CopyModelData
     -> CopyInputForNoZeroCopy: 非 zero-copy 输入拷贝，host 输入为 H2D，device 输入为 D2D
  -> rtModelExecute
  -> CopyOutputData

RunGraphAsync:
DavinciModel::Run
  -> HandleInputData
     -> CopyInputData / CopyInputDataWithMergeH2D: legacy 强制输入拷贝
  -> aclmdlRIExecuteAsync
  -> aclrtSynchronizeStreamWithTimeout
  -> callback
```

优化后流程：

```text
Build:
  -> 通过 input H2D overlap plan builder helpers 生成 pending plan 和 wait request
  -> 通过 StreamAllocator 分配 event 并插入 wait 节点
  -> wait 节点参与 GenTask 和后续流拆分
  -> RefreshRealStream 后追加 copy stream 资源
  -> ReGetTaskInfo 补齐或更新 task def
  -> SaveInputH2DOverlapPlan 写入 _ge_input_h2d_overlap_plan attr
  -> 模型序列化

Load:
  -> DavinciModel 在 InitIoNodes 前预读 _ge_input_h2d_overlap_plan 的 planned input index
  -> planned hostInputIndexes 输入不进入 legacy host-input staging allocation
  -> 按模型 stream/event 资源计数统一创建 stream 和 event
  -> DavinciModel 持有的 InputH2DOverlapRuntimePlan 解析 _ge_input_h2d_overlap_plan

Execute:
  -> 刷新模型参数
  -> 原有输入准备路径处理未纳入 plan 的输入
  -> 以 HOST_TO_DEVICE direct async H2D 下发 planned host H2D 并在 copy stream 上 record event
  -> 异步接口要求 planned host 输入保持到执行完成
  -> 每个 planned 输入批次后继续 enqueue record event
  -> rtModelExecute
  -> compute stream 在 first consumer 前 wait event
```

`rtModelExecute` 仍是整模型触发入口。并行关系由模型执行前已排队的 copy stream H2D 和模型内部 first consumer 前的局部 wait 保证，不在 host 侧拆分或多次调用 `rtModelExecute`。

#### Host 侧执行时序

copy stream 占用一个模型 stream id，并由加载期统一创建到 `stream_list_` 中；但它不承载模型 task，不进入 `stream_to_first_task_id_`，也不应被 `aclmdlRIBindStream` 绑定为 `rtModelExecute` 触发的模型执行流。因此 host 侧必须保证如下固定顺序：

1. `NnExecute` 或 `DavinciModel::Run` 先完成现有模型参数刷新；planned H2D 不依赖模型内 H2D copy task 地址刷新，而是在执行期由 host 代码获取本次 host src 和 device dst。
2. 原有输入准备路径只处理未纳入 plan 的输入，保证这些输入在 `rtModelExecute` 前已就绪；纳入 plan 的输入必须从原有路径跳过，避免重复拷贝。
3. `InputH2DOverlapRuntimePlan::Launch` 根据 `copy_stream_id` 从 `stream_list_` 取得 copy stream，并按拷贝批次处理 planned 输入。一个批次可以包含多个模型输入；direct async 路径中单输入批次调用 `aclrtMemcpyAsync(..., ACL_MEMCPY_HOST_TO_DEVICE, copy_stream)`，多输入批次把每个输入的 host src、device dst 和 size 作为 batch item，调用一次 `aclrtMemcpyBatchAsync(..., copy_stream)`。sync worker 穿刺路径中，主执行线程提交请求后由常驻 worker 按 group 调同步 H2D：单输入 group 调 `aclrtMemcpy`，多输入 group 调 `aclrtMemcpyBatch`，不支持同步 batch 时回退为逐输入同步 `aclrtMemcpy`。planned 输入执行期不是 host placement 时直接失败。该批次 planned host H2D 下发成功后，再为需要等待该批次的 compute stream 逐个调用 `aclrtRecordEvent(event, copy_stream)`。
4. 只有未纳入 plan 的输入拷贝完成，且所有 planned H2D 和 record event 都成功入队后，才允许调用 `rtModelExecute`。

#### Host 输入 copy kind 与生命周期

当前 planned host H2D 使用 direct async H2D，不再依赖 `HOST_TO_BUF_TO_DEVICE` staging 契约。API 下发返回不代表 copy stream 已经读取完用户 host buffer；模型 stream 通过 `EventWait` 纳入 copy stream 的 ready event 依赖。因此 H2D overlap 不新增用户需要感知或同步的内部 copy stream，但会明确异步接口的 planned host 输入生命周期：`RunGraphWithStreamAsync` 下 host buffer 需要保持到用户对传入执行 stream 调用 `aclrtSynchronizeStream` 成功返回；`RunGraphAsync` 下保持到本次 callback 触发。

`HOST_TO_BUF_TO_DEVICE` staging 只作为性能对比和备选路径讨论，关键结论见 [关键发现：staging copy kind 与性能目标冲突](#关键发现staging-copy-kind-与性能目标冲突)：staging 能闭合较短的 host 输入生命周期，但可能让 `aclrtMemcpyAsync` API 自身承担大块 host 快照成本，使模型执行在启动前被阻塞，因此不作为当前默认路径。

首期正式支持的前端调用范围是：使用 GE session 接口，planned host 输入的源地址来自 page-locked host 内存，例如用户通过 `aclrtMallocHost` 申请并在执行完成边界前保持有效。若前端把普通 `malloc/new` 或框架默认 pageable host buffer 直接传给 GE，ACL/RT 的 async H2D 可能退化为同步拷贝；这类场景即使编译期生成 feature OM，也不承诺 overlap 性能收益。当前 TF adapter 默认 host 输入链路不改代码时不满足该前提，需前端或 adapter 侧显式提供 pinned host buffer 池后再纳入首期支持范围。

接口行为与未使能 overlap 的对比如下。这里的生命周期描述的是用户直接管理的 host buffer/raw pointer；如果输入本身是 GE 管理并持有数据生命周期的 tensor 对象，还需要同时遵守对应 tensor 对象的生命周期规则。

| 接口 | 执行语义 | 未使能 H2D overlap 的 host 输入拷贝行为 | 未使能 H2D overlap 的 host 输入生命周期 | 使能 H2D overlap 后的 planned host 输入拷贝行为 | planned host 输入生命周期 |
| --- | --- | --- | --- | --- | --- |
| `RunGraph` | 同步执行，内部 `async_mode=false` | `NnExecute` 在模型执行前走原有输入准备路径；copy-only/host-placement 输入通过同步 `aclrtMemcpy` 完成 H2D，copy kind 由原有路径选择，典型 copy-only 路径为 `HOST_TO_BUF_TO_DEVICE` | 保持到 `RunGraph` 返回即可；内部输入 copy 和模型执行都在返回前完成 | 在内部 copy stream 上调用 `aclrtMemcpyAsync(..., ACL_MEMCPY_HOST_TO_DEVICE, copy_stream)`，再触发模型执行；GE 在接口返回前保证模型执行完成 | 保持到 `RunGraph` 返回，和同步接口语义一致 |
| V1 `Session::RunGraphWithStreamAsync(ge::Tensor)` | 异步执行，用户传入执行 stream，内部 `async_mode=true`；host 输入识别依赖 `ge.exec.hostInputIndexes` | 设置 `ge.exec.hostInputIndexes` 后，host placement 的输入走原有 host-input staging 或 `CopyInputForNoZeroCopy`，在模型 stream 上调用 `aclrtMemcpyAsync(..., HOST_TO_BUF_TO_DEVICE, rt_model_stream_)`；未设置时该入口默认按 device 输入处理 | 设置 `hostInputIndexes` 时，接口成功返回后不再依赖用户 host 指针；未设置时不应作为 host 输入使用 | 设置 `ge.exec.hostInputIndexes` 后，runtime 读取 `TensorDesc` placement；planned 输入跳过 legacy host-input staging 和 copy-only 输入拷贝，在内部 copy stream 上调用 direct async H2D；未设置时该入口默认按 device 输入处理，planned host H2D 会 fail-fast | 保持到用户对传入执行 stream 调用 `aclrtSynchronizeStream` 成功返回 |
| V2 `GeSession::RunGraphWithStreamAsync(gert::Tensor)` | 异步执行，用户传入执行 stream，内部 `async_mode=true` | `gert::Tensor` 自带 runtime placement；host placement 的 copy-only 输入走原有 `CopyInputForNoZeroCopy`，在模型 stream 上调用 `aclrtMemcpyAsync(..., HOST_TO_BUF_TO_DEVICE, rt_model_stream_)` | 接口成功返回后不再依赖用户 host 指针 | `gert::Tensor` 自带 runtime placement，不需要 `hostInputIndexes`；在内部 copy stream 上调用 direct async H2D，模型 stream 通过 event 等待 copy stream 上的 H2D 完成 | 保持到用户对传入执行 stream 调用 `aclrtSynchronizeStream` 成功返回 |
| `RunGraphAsync` | GE 内部异步队列和 callback，真正执行发生在 `DavinciModel::Run` 后台线程 | API 层只把输入转成 tensor view/share 并放入异步队列；后台线程在 `HandleInputData` 中走 `CopyInputData` 或 merge-H2D，host placement 使用同步 `aclrtMemcpy(..., HOST_TO_DEVICE)`，merge-H2D 路径先 H2H 合并再同步 H2D；该 legacy 路径没有 `HOST_TO_BUF_TO_DEVICE` staging | 内部同步 copy 完成后不再依赖该 host buffer，但 copy 发生在后台线程，用户无法从 `RunGraphAsync` 返回判断 copy 是否完成；保守可见边界是 callback | 后台线程在内部 copy stream 上调用 direct async H2D；模型 stream 等待 copy event，并在 callback 前同步完成 | 需要保持到 callback；用户无法观察 worker 何时开始或完成读取输入 |

V1 `Session::RunGraphWithStreamAsync(ge::Tensor)` 的 `hostInputIndexes` 是既有 host-input 随路拷贝链路的 legacy gate，不是 input H2D overlap plan 的编译期准入条件。该入口在未设置 `ge.exec.hostInputIndexes` 时不会读取 `TensorDesc` placement，host buffer 会被按 device placement 处理；若编译期生成了 input H2D overlap plan，执行期会按接口错误 fail-fast。设置 `hostInputIndexes` 后，planned 输入只借用 `TensorDesc` placement 判断本次输入是否为 host，不再把用户 host 输入复制到 GE 内部 host staging buffer，也不再触发 `KUpdateHostInput` 的 `HOST_TO_BUF_TO_DEVICE` 整块 staging；未纳入 plan 的 host 输入继续走原有 staging/copy-only 路径。V2 `GeSession::RunGraphWithStreamAsync(gert::Tensor)` 直接使用 `gert::Tensor` placement，不需要该 option。

加载阶段也按同一规则处理：DavinciModel 会在 `InitIoNodes` 前预读 plan 中的 planned input index，使 `GenInputMemAllocations` 不为这些输入累计 `host_input_size_`、不分配 legacy host-input staging slice，也不在 `InitCopyHostInputInfos` 中把 active base 改向 staging device segment。因此，profiling 或日志中的 `GenKernelLaunchArgs ... host input size` 只应统计未纳入 plan 的 `hostInputIndexes` 输入；如果所有 hostInputIndexes 都被纳入 plan，该值应为 0。

未纳入 plan 的 host 输入仍按原有输入准备路径处理：`NnExecute` copy-only 路径在模型执行前处理未 planned host 输入，`RunGraphAsync` legacy `CopyInputData` 路径按 placement 使用同步 `aclrtMemcpy`，merge-H2D 路径先 H2H 合并再同步 H2D。开启本特性后不整体禁用 merge-H2D，也不为了 planned slice 打碎 merge block：planned 非 merge 输入跳过 legacy H2D，planned merge 输入仍参与原 merge host buffer 的 H2H 准备并随整块 merge-H2D 拷到 device，runtime plan 将这些输入视为 legacy prepared，worker 不再重复拷贝，只在 group 末尾 record event。该策略保留 off 基线中一次大 merge-H2D 的性能形态，收益主要来自原本不在 merge-H2D 中的 planned 输入。

`rtModelExecute` 不插入到 copy stream 队列中间。当前 host 侧先让未纳入 plan 的输入走完原有输入准备流程，再把所有 planned H2D 和 record event 入队到 copy stream，最后调用一次 `rtModelExecute` 触发模型 stream。设备侧执行时，copy stream 和模型 compute stream 独立调度：compute stream 执行到某批次对应的 `EventWait` 前会阻塞；该批次 record event 完成后 wait 放行；copy stream 则继续执行后续批次 H2D。因此，收益来自“后续批次 H2D 与已放行 compute 的并行”，不是来自多个 H2D 之间并行。这个入队顺序只有在 planned H2D API 是轻量入队时才符合性能目标；如果使用 staging copy kind，API 内部快照成本会发生在 `rtModelExecute` 之前，不能被 compute 覆盖。

当前不采用“先触发 `rtModelExecute`，再下发 planned H2D”的顺序。该顺序理论上可以让模型先跑到首个 `EventWait`，再由 host 补充 copy stream H2D；但它要求 event 在每次执行开始前一定处于未触发状态。现有错误处理不维护额外执行状态机，也不在失败路径隐式 reset event；如果上一轮在部分 record event 后失败且没有执行模型，下一轮先触发模型可能让 `EventWait` 看到旧 event 放行，早于本轮 H2D 读取输入。同时，部分同步/forbidden stream 分支可能在执行接口内部等待模型完成，先执行再拷贝存在死等风险。因此首期保持“本轮 H2D/record 全部入队成功后再触发模型”，用 direct async H2D 降低 host API 阻塞成本。

模型 task 仍然在 build/GenTask 阶段确定，本方案只新增模型内的 `EventWait` task。这里的 record event 不作为 `EventRecordTaskInfo` 写入模型 task 列表，而是和本次 H2D 一样，在每次 `NnExecute` 或 `DavinciModel::Run` 迭代中由 host 调用 `aclrtRecordEvent(event, copy_stream)` 入队到 copy stream。这样做的原因是 record 必须排在本次 H2D 之后，而 H2D 的源地址来自本次执行的用户输入，只能在执行期确定。设备侧 compute stream 如果先执行到模型内 `EventWait`，会等待 copy stream 上对应 record event 完成，不会读取未完成拷贝的数据。

如果任一 H2D 或 record event 入队失败，`NnExecute` 或 `DavinciModel::Run` 不触发模型执行，模型计算不会启动；执行期不做隐式恢复或运行时 fallback，见“错误处理”。

#### 方案选择边界

首期选择“外部 copy stream + 模型内 `EventWait`”：H2D 由 `DavinciModel` 在执行期根据本次 host 输入地址下发，模型 task 只负责在 first consumer 前等待。device copy-only 输入 D2D 下沉等扩展方向见 [RTS 能力与 host 内存限制](#rts-能力与-host-内存限制) 和 [host-only 范围说明](#host-only-范围说明)。

#### 编译落点与任务生成时序

静态 shape 构建的关键顺序为：

```text
BuildModelForGetTask:
  AssignLogicalStreams
    -> 常规逻辑流分配 pass
    -> RunCustomStreamPass / MiniDAGStreamPass(dag_stream_allocator_pass.cc)
    -> AssignAttachedStreamPass
  AssignMemory
  SetInputOutputOffset
  CompileSingleOp
  InsertSyncNodesByLogicStream
  BuildModelDefForMem
GraphBuilder:
  GetTaskInfo
  RefreshRealStream
  BuildModelDefForStream
  ReGetTaskInfo
```

本特性按两阶段接入：

1. input H2D overlap plan builder helpers 生成的 pending plan 和 wait request 放在 `BuildModelForGetTask` 中 `CompileSingleOp` 之后、`InsertSyncNodesByLogicStream` 之前。此时完整逻辑流分配已经结束，包含 `dag_stream_allocator_pass.cc` 注册的 `MiniDAGStreamPass`；输入输出 offset 和算子 task 属性也已基本稳定，可以基于节点逻辑 stream 分析 first consumer。analyzer 只登记外部 copy wait 请求，不直接分配 event id，也不固化最终物理 stream id。
2. 模型侧只生成 `EventWait` task，不在首版生成 H2D copy task。wait 节点必须在第一次 `GetTaskInfo` 前进入图，保证对应 task 参与正常 GenTask 和后续物理流拆分计数。
3. 外部 copy wait 请求交给 `StreamAllocator` 统一生成 wait 节点和 event id，并标记为不可被普通同步 event 复用。这样 event id 连续性、`ATTR_MODEL_EVENT_NUM` 和现有同步节点生成流程保持一致。
4. `RefreshRealStream` 后追加一条无模型 task 的 copy stream 资源，更新 `ATTR_MODEL_STREAM_NUM`，并在 `InputH2DOverlapPlan` 中记录 `copy_stream_id`。该 stream 不参与 GenTask，不进入模型 first task 绑定关系，只用于 `NnExecute` 或 `DavinciModel::Run` host 侧下发 H2D 和 record event。
5. `InputH2DOverlapPlan` 最终序列化放在 `RefreshRealStream` 之后，并在 `ReGetTaskInfo` 补齐或更新 task def 后由 `SaveInputH2DOverlapPlan` 写入 `_ge_input_h2d_overlap_plan` attr。物理流拆分可能刷新 stream/event 信息，并插入新的同步节点；`ReGetTaskInfo` 会为这些新增节点补 task def，也会更新受 first/last 标记、stream 刷新等影响的 task def。序列化 plan 时必须通过 wait 节点回查最终 `event_id`、wait task 所在 `stream_id`、`wait_task_id` 和 wait 节点绑定关系，并写入最终 `copy_stream_id`。

因此，wait 插入点是在完整逻辑流分配之后、`InsertSyncNodesByLogicStream` 之前；不是 `dag_stream_allocator_pass.cc` 之前，也不是物理流拆分之后。前者无法拿到稳定的逻辑 consumer stream；后者会绕过 GenTask 和流拆分的 task 计数，带来单流 task 数、`op_index`、`event_num` 与最终模型不一致的风险。copy stream 只在物理 stream 稳定后追加资源计数，不反向参与流拆分。

### 功能需求

#### 输入依赖分析

输入：`ComputeGraph`、模型输入 index 到 Data/RefData 节点的映射、节点拓扑、节点逻辑 stream id。

处理：

1. 从每个模型输入节点的输出 anchor 向后遍历。
2. 对无 device task 的 GE Local/NoTask 节点、仅改元数据节点、已确认不读取输入 device 数据的透传节点继续向后追踪，不能把这类节点直接当作 first consumer。
3. 对生成 device task 的节点，结合最终 task 信息确认该 task 是否会读取该输入数据；只要会读取，就按真实 consumer 处理。
4. 若一个输入被多个下游节点消费，并且这些消费者落在多个 consumer 逻辑 stream 上，则分别找到每条逻辑 stream 上最早读取该输入的 task，并为每条逻辑 stream 生成 wait point；同一逻辑 stream 上只保留最早 consumer。
5. 生成 input H2D overlap plan，记录 input、目标内存 slice、拷贝批次和 wait point。

输出：wait 节点绑定关系和最终编译产物中的 `InputH2DOverlapPlan`。分析阶段先以 wait 节点绑定关系保存；待 `RefreshRealStream` 后回填最终 `stream_id` 和 `event_id`，再在 `ReGetTaskInfo` 补齐或更新 task def 后回填最终 `wait_task_id`。

首期不按算子 type 做宽泛透传白名单。`Identity`、`Reshape` 只有在已被优化成无 device task 或明确不读输入 device 数据时才跳过；`Cast`、`Transpose` 等只要生成 device task，就按真实 consumer 处理。单输出多引用、多 stream 并发消费属于必须支持的正常一对多消费场景，不属于不支持场景。

首期也不限定 first consumer 必须是 AICore 节点。只要 analyzer 能确认某个 task 会读取该输入的 device 数据，并且能在该 task 所在 stream 的消费点前插入 `EventWait`，就可以作为 first consumer。AICPU、HCCL 或其他系统 task 不按类型直接排除；只有在完成上述追踪后仍无法把输入依赖映射到确定的模型 task，或无法保证 `EventWait` 插在该 task 读取输入之前时，才把该输入排除在优化计划外，保持原有输入准备流程。

无法映射或无法保证 wait 位置是兜底保护，不包括常规一对多消费、透传或可回溯的融合场景。只有完成依赖追踪后仍无法证明“`EventWait` 一定早于真实读取”的输入，才排除在优化计划外；具体边界见 [first consumer 映射边界](#first-consumer-映射边界)。

#### 分批 H2D 调度

输入：运行时用户传入的 host 输入地址、`InputH2DOverlapRuntimePlan`、当前模型 active memory base。

处理：

1. 非 merge-H2D 输入必须且只能有一个准备责任方：纳入 plan 的非 merge 输入由 planned H2D 负责，未纳入 plan 的输入由原有输入准备路径负责，不能漏处理，也不能重复拷贝。
2. 对未纳入 plan 的输入，沿用原有输入准备路径，保证没有 wait 保护的 consumer 在 `rtModelExecute` 后也能直接读取已就绪数据。对原有 merge-H2D block 中的 planned 输入，为避免打碎整块 merge-H2D，legacy merge 仍会先拷贝该输入，并把该 input 标记为本次执行已准备。
3. 对 plan 中支持优化的 host placement 输入，按拷贝批次在 `copy_stream_id` 对应的 stream 上发起异步 H2D；planned 非 merge 输入跳过原有输入准备路径中的 H2D 拷贝，planned merge 输入不跳过原 merge-H2D，worker 收到 legacy prepared 标记后跳过其 H2D。planned 输入执行期不是 host placement 时返回 `PARAM_INVALID`。
4. 同一个 `input_index` 在 `InputH2DOverlapPlan` 中只能归属一个拷贝批次，执行期只发起一次 planned H2D；单输出多引用只增加 wait point/event，不增加 H2D 次数。
5. 批次是调度单位、同步单位和 H2D API 调用单位，不是连续内存拷贝单位。direct async 路径中单输入批次调用一次 `aclrtMemcpyAsync`，多输入批次调用一次 `aclrtMemcpyBatchAsync`；sync worker 路径中单输入批次调用一次同步 `aclrtMemcpy`，多输入批次调用一次同步 `aclrtMemcpyBatch`，batch item 与输入一一对应。每个 item 的 host src 来自该输入本次用户传入的 buffer，device dst 来自该输入的目标 slice；copy-only 输入的目标 slice 来自 runtime copy-info，refreshable host 输入的目标 slice 来自输入 allocation。输入之间的 host buffer 和 device slice 都不要求连续。
6. 在每个拷贝批次的 H2D 之后 enqueue 对应的 record event。
7. 加载或执行阶段发现 plan 与模型不一致时直接报错，不能静默忽略已经下沉的 wait task。
8. 每次执行在 copy stream 上 enqueue 的 H2D 和 record event 总数必须满足资源上限；该上限在编译期作为 plan 准入条件检查，执行期 enqueue 失败时按运行时错误处理。

输出：模型输入数据按依赖就绪，供模型内部 first consumer 消费。

planned H2D 的收益需要覆盖 H2D 入队和 event 调度成本；如果使用 RTS staging copy kind，还必须覆盖用户 host 快照和内部 buffer 管理成本。当前关键结论是 staging 成本可能直接破坏 overlap 收益，默认路径不应依赖该 copy kind；背景见 [RTS 能力与 host 内存限制](#rts-能力与-host-内存限制)。

#### 拷贝批次划分策略

首期使用可解释的单流 DP 策略：

1. 对每个输入计算 `earliest_consumer_topo_id`，即该输入所有 first consumer 中最早的拓扑位置。
2. 按 `earliest_consumer_topo_id` 从小到大排序输入，形成单输入 base group。
3. 默认 `1` 策略在 base group 上运行 DP：每个 base group 可以保留 legacy 同步 H2D，也可以与后续连续 base group 组成一个 planned group。
4. “合并批次”是 DP 输出的结果，只把多个调度批次合成一个更大的调度批次，不表示把多个输入合成一次连续 memcpy。
5. 首批次为最早 consumer 对应的批次。首批次字节数和首批次占比只作为诊断信息，不作为当前默认策略的硬拒绝条件；即使第一个输入很早被消费，后续输入仍可能由 DP 选择进入 planned group，与前序计算形成流水。

这里的“最前面的可执行 task”不是指图上的 Data 输入节点，而是指模型 task list 中 `rtModelExecute` 触发后最早会执行的计算或系统 task。Data/RefData 本身通常不生成设备 task；如果首个 wait point 已经挡在模型最早的可执行 task 前，模型启动后会立即等待首批 H2D，缺少可用于遮盖首批拷贝的前序计算。但这不能推出整图没有收益，因为后续输入仍可能在首批输入相关计算期间完成 H2D。

cost model 使用编译期可获得的代理指标，例如 input 字节数、first consumer 拓扑位置、batch item 成本和新增 event 数。默认 DP 不影响正确性，按性能基准结论落入实现；用户资料只说明 `1` 会按默认策略选择 planned group，不要求用户配置这些细粒度参数。

#### 局部等待

输入：拷贝批次完成事件、first consumer wait point。

处理：

1. 在 first consumer 前插入 EventWait。
2. 同一拷贝批次若被多个 compute stream 首次消费，需要为每个 consumer stream 使用独立 event。
3. 同一 stream 上多个 consumer 只需在最早 consumer 前 wait 一次，后续由 stream 顺序保证。

输出：compute stream 在使用输入前等待对应 H2D 完成。

批次 event 的语义是“这个批次内所有 planned H2D 都已完成”，不是“某一个 input 已完成”。因此同一个 compute stream 上，若一个批次包含 `input0/input1/input2`，且这些输入最终都在 stream 0 上被消费，首期可以只在该 stream 最早读取这批输入的位置插入一个 wait：

```text
copy stream:
  h2d(input0)
  h2d(input1)
  h2d(input2)
  record(event_g0_s0)

compute stream 0:
  wait(event_g0_s0)
  task_a(read input0)
  ...
  task_b(read input1)
  ...
  task_c(read input2)
```

这里一个 `record(event_g0_s0)` 就够，是因为它排在三个 H2D 之后；`wait(event_g0_s0)` 通过后可以证明 `input0/input1/input2` 都已 ready。`task_b`、`task_c` 在同一条 compute stream 上晚于 `task_a`，由 stream 顺序保证它们也晚于这个 wait，不需要再各自插 wait。

如果不做批次合并，而是每个 input 独立成组，同一条流上会变成：

```text
copy stream:
  h2d(input0)
  record(event_0_s0)
  h2d(input1)
  record(event_1_s0)
  h2d(input2)
  record(event_2_s0)

compute stream 0:
  wait(event_0_s0)
  task_a(read input0)
  ...
  wait(event_1_s0)
  task_b(read input1)
  ...
  wait(event_2_s0)
  task_c(read input2)
```

这样 event record 和 EventWait 数量都更高。批次合并减少的是同步点数量和 H2D API 调用次数；组内输入仍是独立 batch item，不要求合成连续内存。

这个优化也有代价：第一个例子里 `task_a` 只读取 `input0`，但它会被 `input1/input2` 的 H2D 一起阻塞。因此只有当这些输入的 first consumer 足够接近、输入较小、或 event/wait 数量需要受控时才合并批次；否则会降低 overlap。收益准入和批次合并阈值就是为了避免把不该等在一起的输入强行放进同一个 group。

当前实现不在 DP 前做固定 group 合并。编译期先生成单输入 base group，并按 `consumer_topo_index` 升序排列；默认 DP 决定哪些连续 base group 合成最终 copy group。合并后每条 logical stream 只保留最早 wait point：同一条计算流上，最早 wait 之后的后续 consumer 由流内顺序自然保护；默认单流 DP 下一个最终 group 只需要一个 record/wait。这个合并会让较晚 consumer 对应输入提前到更早 wait 前完成 H2D；是否值得合并由 cost model 和 DP 决定。

如果一个批次被多个 compute stream 消费，则每个 consumer stream 仍需要自己的 event 和 wait：

```text
copy stream:
  h2d(input0)
  h2d(input1)
  record(event_g0_s0)
  record(event_g0_s1)

compute stream 0:
  wait(event_g0_s0)
  task_a(read input0)

compute stream 1:
  wait(event_g0_s1)
  task_b(read input1)
```

这里不能让 stream 0 和 stream 1 共享同一个 event，原因见下文 `EventWaitTaskInfo::Distribute` 的 reset 语义。

当前 `EventWaitTaskInfo::Distribute` 会在等待流上依次下发 `aclrtStreamWaitEvent(event)` 和 `aclrtResetEvent(event, stream)`，因此模型内一个 `EventWait` task 实际包含 wait 和 reset 两个运行时动作。这里不需要额外新增 reset task，也不是要求设计 record/wait/reset 三类模型 task。

但这个语义要求同一个 event 不能被多个 compute stream 共享：如果多个 stream 等同一个 event，其中一个 stream 的 wait 通过后可能先执行 reset，另一个 stream 后续再 wait 同一个 event 时就可能等待不到本次 record。为避免跨 stream reset 竞争，同一拷贝批次被多个 compute stream 消费时，需要在 copy stream 上为每个 consumer stream 分别 record 一个独立 event。新增 event 数量按下式估算：

```text
new_event_count = sum(|unique_wait_streams(group)| for group in copy_groups)
new_event_count <= copy_group_count * compute_stream_num
```

含义是：每个拷贝批次 `group` 可能被一个或多个 compute stream 首次消费；由于每个 consumer stream 需要独立 event，所以该批次新增 event 数等于这个批次涉及的去重 consumer stream 数。所有批次求和就是本特性新增 event 数。上界里 `compute_stream_num` 表示承载模型 task 的 stream 数，不包含 copy stream；一个批次最多被所有 compute stream 消费，因此得到 `copy_group_count * compute_stream_num`。

编译期可以知道 planned event/wait 数量。原因是 wait point 在 `RefreshRealStream` 后已回填最终 stream/event 信息，序列化 `InputH2DOverlapPlan` 前已经知道 copy group 数、每个 group 的 consumer stream 集合、已有 `ATTR_MODEL_EVENT_NUM` 和本特性新增 event 数。当前尚未接入可靠的编译期 event 总数硬件查询，因此 cost model 把最终 group 内 logical stream 数作为 planned event 成本输入；默认单流 DP 下每个 planned group 只计一个 event。后续仍需补充 runtime event 总数硬件上限查询或等价能力。

worker sync 方案下，planned H2D 由常驻 host worker 调同步 `aclrtMemcpy` 或 `aclrtMemcpyBatch`；copy stream 上动态入队的是 record event，不属于模型 task list，也不参与 `StreamAllocator` 基于模型 task 数的单流拆分。因此还需要单独控制每次执行在 copy stream 上的 record event 数量：

```text
planned_h2d_call_count = copy_group_count
planned_h2d_item_count = sum(|inputs(group)| for group in copy_groups)
record_event_count = new_event_count
copy_stream_record_count = record_event_count
```

运行期以 copy group 为 H2D API 调用单元：worker 路径中单输入 group 调一次同步 `aclrtMemcpy`，多输入 group 调一次同步 `aclrtMemcpyBatch`，batch item 数等于该 group 的输入数。每个独立 event 需要在 copy stream 上 record 一次，所以 `record_event_count` 等于 `new_event_count`。默认单流 DP 下 `record_event_count = copy_group_count`；若配置文件显式形成跨多条 consumer stream 的 group，则每条 logical stream 各自保留一个最早 wait point，`record_event_count` 可能大于 `copy_group_count`。编译期需要用 `copy_stream_record_count` 对比 normal stream 单流 task 上限；该上限通过现有 `rtGetMaxStreamAndTask(RT_NORMAL_STREAM)` 查询，查询失败时返回错误，避免在未知硬件能力下生成 feature OM。收益策略方面，当前 `1` 默认策略采用单流 DP，由 DP 决定连续 planned base group 是否合并，从而控制 record event 数；后续还需要继续基于真实 `wait_task_id` 做位置校准。

## 接口设计

### 新增/修改接口描述

不新增用户 API。新增编译期 GE option：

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

取值语义为：缺省、空值和 `0` 关闭；`1` 按默认策略尝试生成 plan；非 `0/1` 非空值按 JSON 配置文件路径解析，开启并按配置过滤 planned group。细粒度收益阈值和资源阈值不作为独立用户可配 option。

加载执行阶段不再通过运行期 option 关闭已生成的能力，而是根据 OM 是否携带 `_ge_input_h2d_overlap_plan` plan attr 决定是否启用。

内部新增：

- input H2D overlap plan builder helpers：编译期内部 helper，只用于依赖分析和 wait point 生成。
- `InputH2DOverlapPlan`：模型序列化元数据，保存 input index、目标 slice、拷贝批次、copy stream id 和最终 wait event id，通过 `_ge_input_h2d_overlap_plan` attr 承载。
- `InputH2DOverlapRuntimePlan`：`DavinciModel` 加载期持有的执行期计划对象，负责从 plan attr 解析、校验目标 slice，并在每次执行时调度 planned H2D。

### 接口检查项

| 检查项 | 结论 |
| --- | --- |
| 是否需要接口评审 | 需要，新增编译期 option 和 OM 内部数据。 |
| 是否影响接口兼容 | 默认关闭，不影响现有用户 API；不新增 OM task proto 字段。feature OM 不承诺被老 runtime 前向兼容加载。 |
| 是否需要补充资料说明 | 需要说明 `HOST_TO_BUF_TO_DEVICE` staging 语义、direct async H2D 目标路径，以及异步接口 planned host 输入在 overlap 使能后需要保持到执行完成边界。 |
| 是否需要测试用例 | 需要覆盖 option 开关、错误场景、同步/异步执行。 |

## 软件设计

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

`allocation_id + allocation_offset + size` 表示目标 device 内存 slice：`allocation_id` 标识当前模型内存管理中的一段 logical allocation，`allocation_offset` 是该 allocation 内的字节偏移，运行期目标地址由 `DavinciModel` 根据当前 active base 计算。它不是用户 host 输入 buffer 的偏移，也不是编译进程中的真实 device 指针。copy-only 输入可在编译期写入具体 allocation id 和 offset；refreshable 输入的目标 allocation 需要加载期根据 input index 解析。

`allocation_id == 0xFFFFFFFF` 在本 plan 中表示 runtime-resolved 目标，`allocation_offset` 必须为 0。加载期 `DavinciModel` 优先从 `input_index_to_allocation_ids_` 解析 refreshable 输入 allocation；如果该输入运行期被识别为 copy-only，也可退回 `input_indexes_to_copy_info_` 中的 slice。两者都不存在、解析出的 allocation 越界或 `size` 超过 allocation 范围时，加载失败。

#### 序列化方式

首版不修改 `graph_metadef/proto/task.proto`、`task_mobile.proto` 或 HCCL adaptor 私有 proto。最终 plan 通过 `ge::Model` 通用 `NamedAttrs` attr 保存：

- attr 名称：`_ge_input_h2d_overlap_plan`
- 写入：`AttrUtils::SetNamedAttrs(model, kInputH2DOverlapPlanAttrName, plan_attr)`
- 读取：`AttrUtils::GetNamedAttrs(ge_model_, kInputH2DOverlapPlanAttrName, plan_attr)`

当前 attr schema 为：

```text
NamedAttrs input_h2d_overlap_plan:
  int64 version
  int64 copy_stream_id
  list<NamedAttrs> groups:
    NamedAttrs copy_group:
      list<NamedAttrs> inputs:
        NamedAttrs input:
          int64 input_index
          int64 allocation_id
          int64 allocation_offset
          int64 size
      list<NamedAttrs> wait_points:
        NamedAttrs wait_point:
          int64 stream_id
          int64 event_id
          int64 wait_task_id
```

所有整数 attr 均写为非负 `int64`；加载期按字段语义再校验为 `uint32` 或 `uint64` 范围，其中 `allocation_offset` 和 `size` 不能超过 `int64` 正数范围。

`InputH2DOverlapPlan` 至少包含：

- plan version。
- `copy_stream_id`，必须小于 `ATTR_MODEL_STREAM_NUM`，且对应 stream 不承载模型 task。
- 拷贝批次列表。
- 每个输入的 `input_index`、`allocation_id`、`allocation_offset`、`size`。
- 每个 wait point 的最终 `event_id`、`stream_id` 和关联的 `wait_task_id`。

当前仓内未看到可复用的 OM required feature、最小 runtime version 或未知 feature 统一拒绝机制。本特性不新增专门前向兼容保护，默认老 runtime 不支持新 feature OM；新 runtime 必须在 `InputH2DOverlapRuntimePlan::Init` 中解析并强校验 plan attr，attr 缺失时只表示普通 OM 或未生成计划。

#### 生命周期

编译期 plan builder helpers 生成的 pending plan 不作为对象跨到加载执行态：

1. 编译期：plan builder helpers 基于稳定后的 `ComputeGraph` 做依赖分析，请求插入 wait 节点；在 `RefreshRealStream` 后拿到最终 event/stream 信息，在 `ReGetTaskInfo` 补齐或更新 task def 后拿到最终 wait task 信息。
2. 序列化：只把执行需要的字段写入 `_ge_input_h2d_overlap_plan` plan attr，并把 copy stream 和 wait event 计入模型 stream/event 资源。该结构不保存 `NodePtr`、`OpDescPtr`、拓扑边等编译期对象。
3. 加载期：`DavinciModel::Init` 在 `Shrink` 释放 `GeModel` 前调用 `InputH2DOverlapRuntimePlan::Init` 解析 plan attr，校验 `copy_stream_id`、`event_id` 索引、wait task 和输入目标 slice；runtime plan 会把 runtime-resolved 输入解析成最终 allocation slice。随后按 `ATTR_MODEL_STREAM_NUM` 和 `ATTR_MODEL_EVENT_NUM` 统一创建 stream/event。
4. 执行期：`DavinciModel::NnExecute` 或 `DavinciModel::Run` 根据用户本次传入的输入地址和 `InputH2DOverlapRuntimePlan` 调度 planned 输入；`RunGraph`、V1 `Session::RunGraphWithStreamAsync(ge::Tensor)`（需设置 `ge.exec.hostInputIndexes`）、V2 `GeSession::RunGraphWithStreamAsync(gert::Tensor)` 和 `RunGraphAsync` 对 planned host placement 输入均按 copy group 调度 H2D。direct async 路径在 `stream_list_[copy_stream_id]` 上下发：单输入 group 调 `aclrtMemcpyAsync(..., ACL_MEMCPY_HOST_TO_DEVICE, copy_stream)`，多输入 group 调 `aclrtMemcpyBatchAsync(..., copy_stream)`；sync worker 穿刺路径由 worker 按 group 调同步 `aclrtMemcpy` 或 `aclrtMemcpyBatch`，成功后 record event。planned 输入执行期不是 host placement 时直接失败。模型 task 中的 `EventWait` 只负责等待这些 event。
5. 卸载期：随 `DavinciModel` 释放 runtime plan；copy stream 和 event 随现有 `stream_list_`、`event_list_` 统一释放。

因此加载执行侧不是继续消费编译期 plan。它只看到已下沉的 `EventWait` task，以及一份 host 侧拷贝调度必须使用的模型元数据。如果严格要求执行侧只能依赖 task list，则首版方案无法完成分批 H2D，因为 task 中没有本次用户输入 host 地址，也无法表达拷贝批次到 input index 的映射。

#### 一次加载多次执行

该方案支持模型加载一次后多次顺序执行。`InputH2DOverlapRuntimePlan`、copy stream 和 event 在加载期准备后复用；每次 `NnExecute` 或 `DavinciModel::Run` 迭代都重新从本次 host placement 输入取 host src，重新计算当前 active base 对应的 device dst，并重新下发 H2D 和 record event。

同一组 event 可在多次顺序执行间复用：每次执行都会重新 record event，模型内的 `EventWait` 在消费前等待本次 record 的 event。模型实例按当前执行语义顺序复用 runtime plan、copy stream、event 和模型输入 device 内存。

首期每个 feature OM 追加一条 copy stream 资源，加载期由现有 `ReusableStreamAllocator` 创建或复用，对 `DavinciModel` 表现为 `stream_list_[copy_stream_id]`。多模型并发时不新增额外的跨模型 copy 调度机制，行为与现有多 stream 模型一致。

#### 在线/离线与跨进程

在线编译加载和离线 OM 加载必须走同一份 `InputH2DOverlapPlan` 语义，不能在线路径私有传递编译期临时对象、helper 指针或 `ComputeGraph` 对象。

离线跨进程场景下，`InputH2DOverlapPlan` 只能保存进程无关的数据：

- 用户可见的 `input_index`。
- 目标 device 内存的逻辑描述，例如 allocation id、allocation offset、size；不能保存编译进程中的 host/device 指针。
- `copy_stream_id`，只表示加载后 `stream_list_` 中的索引，不能保存运行期 stream handle。
- 拷贝批次顺序和批次内输入列表。
- wait event 的 event id 索引，必须与模型 task 中 `EventWait` 使用的 event id 以及 `ATTR_MODEL_EVENT_NUM` 保持一致；不能保存运行期 event handle。

加载进程负责把 `InputH2DOverlapPlan` 解析成 `InputH2DOverlapRuntimePlan`：

- 根据当前模型内存基址和 allocation offset 计算每次执行的 device dst。
- 根据用户本次传入的 `InputData` 取得 host src。
- 根据 `copy_stream_id` 从 `stream_list_` 取得运行期 copy stream handle。
- 根据 event id 从 `DavinciModel` 创建的 `event_list_` 取得运行期 event handle。

兼容性上不能把 feature OM 当作普通 OM 加载。旧 runtime 如果只执行 `EventWait` 而不解析 plan attr、不 record event，模型可能死等。当前实现未新增旧 runtime 可识别的拒绝机制，默认老 runtime 不支持新 feature OM；新 runtime 加载时必须在解析 plan 和分发 task 前完成强校验。

### 关键技术/算法

输入依赖分析按 Data 输出向后遍历，先基于逻辑 stream 找到各 consumer stream 的 first consumer，再在序列化前回填最终物理 stream 和 task 信息。分批策略优先保证正确性，再基于输入大小、first consumer 位置、event 成本和估算 compute 覆盖窗口，由单流 DP 决定 legacy/planned 切分和最终 copy group 合并。首期不把目标内存连续性作为合并 H2D 的依据；连续性只作为后续优化可评估信息。

### 流程设计

```text
compiler:
  InputDependencyAnalyzer
    -> input H2D overlap plan builder helpers 生成 pending plan
    -> 通过 StreamAllocator 插入 wait 节点
    -> GetTaskInfo 生成 EventWait task
    -> RefreshRealStream 后追加 copy stream 资源
    -> ReGetTaskInfo 补齐或更新 task def
    -> SaveInputH2DOverlapPlan 写入 _ge_input_h2d_overlap_plan attr
    -> model serialization

runtime load:
  按 ATTR_MODEL_STREAM_NUM/ATTR_MODEL_EVENT_NUM 统一创建 stream 和 event
  DavinciModel 持有的 InputH2DOverlapRuntimePlan 解析 _ge_input_h2d_overlap_plan

runtime execute:
  刷新模型参数
  原有输入准备路径处理未纳入 plan 的输入
  InputH2DOverlapRuntimePlan::Launch: launch planned H2D and record events
  rtModelExecute
```

### 对子模块的修改

- `compiler/graph`：新增输入依赖 analyzer 和 plan 生成。
- `compiler/graph/build/stream`：通过通用 external wait request 复用 event id 管理，插入 first consumer standalone wait，并在物理 stream 稳定后追加 copy stream 资源计数。
- `runtime/v1/graph/load/model_manager`：`DavinciModel` 持有 runtime plan 对象，由该对象解析 plan、校验 `copy_stream_id` 和 event 索引，并执行 planned H2D。
- `graph_metadef/proto/task.proto`：不新增或修改字段；plan 通过 `ge::Model` 通用 attr 传递。

### 错误处理

#### 系统错误

编译期 option 开启后，如果整图或父图链路属于 dynamic/unknown shape，编译期直接返回 `UNSUPPORTED`，不生成普通 OM 或 feature OM。单个输入未通过 [plan 准入条件](#plan-准入条件不满足优化条件) 时，该输入不进入优化计划，不插入 wait task，也不写入 plan attr，执行期仍由原有输入准备路径处理。若没有任何输入进入优化计划，则不生成带 wait task 的 feature OM，模型沿用原有输入准备流程。已经纳入 plan 的输入在执行期必须是 host placement 普通输入；如果用户本次执行传入 device placement 或其他非 host placement，`InputH2DOverlapRuntimePlan::Launch` 直接返回 `PARAM_INVALID`，不做运行时 fallback。原因是模型内已经存在对应 `EventWait`，不能简单跳过 planned H2D；若后续要支持 device/zero-copy fallback，必须额外保证 event record、地址刷新或 D2D copy 语义完整。新 runtime 加载期发现 plan attr 解析失败、`copy_stream_id` 或 event 索引非法，wait task 与 plan 不一致，或统一 stream/event 资源创建失败时直接加载失败；这类错误不能回退，否则模型内已有 wait task 可能死等或读取未完成拷贝的数据。

执行期 `InputH2DOverlapRuntimePlan::Launch` 必须在模型执行触发前完成所有 planned H2D 和 record event 入队。若某个 planned H2D 批次或 record event 入队失败，直接返回现有 runtime 错误，不调用 `rtModelExecute`/`aclmdlRIExecuteAsync`，也不尝试回退到原有输入准备路径或隐式恢复 copy stream/event 状态。失败只影响本次调用，不维护额外的模型实例失败状态；下一次执行按新的调用重新入队 planned H2D 和 record event。

由于模型执行只在全部入队成功后触发，不存在“模型已启动后后续批次才入队失败”的场景。若 H2D 已成功入队但设备侧异步执行异常，按现有 ACL/RT 异步错误和模型执行错误处理。

#### 接口错误

编译期 option 非法值按现有 GE option 规则返回配置错误。当前 direct async H2D 实现下，V1 `Session::RunGraphWithStreamAsync(ge::Tensor)`（需设置 `ge.exec.hostInputIndexes`）和 V2 `GeSession::RunGraphWithStreamAsync(gert::Tensor)` 的 planned host 输入必须保持到用户对传入执行 stream 调用 `aclrtSynchronizeStream` 成功返回；`RunGraphAsync` 的 planned host 输入必须保持到本次 callback 触发；`RunGraph` 的 planned host 输入保持到接口返回。不满足时属于用户调用约束错误。V1 `Session::RunGraphWithStreamAsync(ge::Tensor)` 未设置 `ge.exec.hostInputIndexes` 时不支持 planned host H2D overlap。

## 安全检查

### 编码检查项

| 检查项 | 是否涉及 | 说明 |
| --- | --- | --- |
| 资源生命周期管理 | 是 | copy stream/event 通过现有 `stream_list_`、`event_list_` 生命周期创建和释放。 |
| 是否创建新线程 | 否 | 不新增线程。 |
| 高频日志 | 是 | `NnExecute` 每次调用路径不新增逐 input INFO 日志；当前编译期 plan 准入路径输出一次 INFO plan summary 和逐 copy group summary，执行期每轮 planned H2D launch summary 仍使用 DEBUG，避免 INFO 日志影响 FPS 统计。 |

## 兼容性检查

- 老 OM + 新 runtime：没有 `_ge_input_h2d_overlap_plan` 时保持旧路径执行。
- feature OM + 新 runtime：解析并强校验 plan attr，校验失败直接加载失败。
- feature OM + 老 runtime：不承诺前向兼容；默认老 runtime 不支持新 feature OM。
- 编译期 option 默认关闭，现有行为不变。

## 影响分析

### 模型编译时长

新增 analyzer 复杂度控制为 `O(V+E)`。仅编译期 option 开启时执行，默认不影响现有编译流程。

### OM 大小和加载占用内存

编译期 option 开启时 OM 增加轻量 `_ge_input_h2d_overlap_plan` 元数据、event/wait task 信息，以及一条 copy stream 资源计数。加载阶段将该元数据解析为 `DavinciModel` 内部 runtime plan，copy stream 和 event 通过现有模型资源流程统一创建。默认关闭，不增加现有模型内存。

## DT 设计

### 测试边界

入口：GE 静态 Shape 模型加载、`NnExecute` 和 `DavinciModel::Run`。出口：结果正确、H2D 调度顺序正确、event wait 正确、资源释放正确、性能 timeline 可观察 overlap。

### 测试设计

- Analyzer UT：单输入、多输入、多 consumer、多 stream、无 task 节点、device task 节点、unsupported 节点、event 数量超限、copy stream 入队数量超限、收益准入不满足时不生成 plan。
- Runtime UT：plan 解析、`copy_stream_id` 校验、统一 stream/event 创建、planned 非 merge input 跳过原有路径 H2D、merge-H2D mixed block 保留原整块 merge-H2D、H2D/record 入队失败后不触发模型执行、event reset、多次顺序执行。
- ST：同步执行、异步执行、同一模型多次顺序执行、小输入批次合并、大输入、多 stream first consumer。
- 性能测试：构造多输入分阶段消费模型，比较开启/关闭 option 的端到端耗时和 msprof timeline；同时构造首批次占比过高、小输入过碎、全部输入首个 task 消费等负向场景，验证不会生成 feature OM 或不会被纳入收益用例。

## 附录

### 非功能需求

#### 可维护性

输入依赖分析实现为独立编译期模块，不绑定 v1 runtime 细节。v1 静态执行和后续 RT2 lowering 通过同一个 plan 数据结构消费。

#### 可测试性

analyzer、plan 序列化、runtime H2D 调度、event wait 插入分别测试。性能收益通过 msprof timeline 验证 H2D 与 compute overlap。

#### 可移植性

不按芯片类型分支。若 RTS/ACL 接口能力存在平台差异，编译阶段能力不足时不生成 feature OM，普通模型仍走原有输入准备流程；新 runtime 加载阶段遇到 plan attr 非法的 feature OM 时必须加载失败，不能降级成普通 OM 执行。

#### 可靠性

携带本特性 plan attr 的 OM，如果 attr 解析失败、`copy_stream_id` 或 event 索引非法、stream/event 创建失败，加载阶段直接报错；planned H2D enqueue 失败时执行阶段直接报错。单个输入未通过 plan 准入条件不属于错误，该输入继续走原有输入准备流程。H2D overlap 不新增用户可见的 copy stream 同步责任；若采用 direct async H2D，用户按 GE API 暴露的执行完成边界保持 planned host 输入有效。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
| --- | --- | --- |
| 静态 Shape | 适用 | 首期主场景，影响 v1 `DavinciModel` 输入 H2D 和模型内部 event wait。 |
| 动态 Shape | 不适用 | 首期不改 runtime/v2 执行，仅要求编译期 analyzer 可复用。 |
| 动态 Shape 静态子图 | 暂不适用 | 首期不传递 plan；后续扩展时由 RT2 静态子图加载路径补充 plan 传递和 wait 语义。 |
| 离线场景（atc 编译） | 适用 | 编译期 option 开启后 OM 需携带 `_ge_input_h2d_overlap_plan`、wait event 信息和 copy stream/event 资源计数。 |
| 在线场景（框架适配） | 适用 | 通过编译期 GE option 控制，Adapter 无接口变更；加载执行仍以 OM 内容为准。 |

### first consumer 映射边界

这里的“不支持”不是按节点类型或特性名称一刀切，而是按证明能力判断：只要 analyzer 能确认某个模型 task 会读取该输入 device 数据，并能把 `EventWait` 插到该 task 真实读取之前，就可以纳入优化计划；只有缺少必要映射信息或 wait 插入点无法证明正确时，才排除该输入。

有现实机制基础、需要重点防护的边界如下：

- 子图、engine cluster 或外部编译产物：GE 存在 `PartitionedCall`、`EnginePartitioner`、HCCL adaptor、外部 engine/plugin 等机制。若外层图无法获取内部首个读取输入的模型 task，且内部编译产物没有回传可插 wait 的 consumer 信息，则该输入不能纳入计划；若能回传确定 task 或 wait point，则可以支持。
- 融合或多节点生成单 task：融合、superkernel 等场景可能让一个模型 task 对应多个原图节点。若 task 信息保留了可回溯的 op/node 标识或输入读集合，可以继续判断 first consumer；若无法证明该 task 是否读取目标模型输入，则该输入不进入优化计划。
- ref、alias、inplace 或共享内存：GE 存在 RefData、`ATTR_NAME_REFERENCE`、`INPLACE_SUPPORT_INPUT_INDEX`、HCCL mutable input、memory conflict 等相关机制。遇到这些机制本身不代表不支持；只有编译期无法把间接读取关系完整追踪回原始模型输入，或无法证明 wait 位于所有真实读取之前时，才排除该输入。

首期范围外但需要在文档中明确的场景如下：

- 控制流或运行时选择路径决定 consumer 的场景首期整体不支持，已在范围约束中排除；这里不再把它作为静态 first consumer 追踪失败的典型例子展开。

不作为首期典型场景单列的情况如下：

- “task 只是启动内部异步流程，真实读取发生在 runtime 内部 stream、内部线程或二级调度中”属于保守兜底假设。首期不把它作为独立典型场景描述；只有后续确认某类 task 的真实读取不受模型 stream 上该 task 顺序约束，导致 task 前 `EventWait` 仍不能证明早于读取时，才按上述兜底规则排除。

### host-only 范围说明

#### 现有输入路径

GE 静态 Shape 当前不是按“用户传入 device 地址即零拷贝”判断输入路径，而是先看模型输入是否具备可刷新的 model-io 地址关系。

支持零拷贝的输入需要在加载期被规划为独立输入 allocation，并进入 `refreshable_input_index_and_allocation_ids_` 等刷新列表。执行期如果用户传入 device placement，`DavinciModel` 将该输入 allocation 的 active base 更新为用户本次传入的 device 地址，再通过参数刷新让模型 task 直接读取该地址；这类 device placement 输入不需要执行前 D2D 拷贝。执行期如果用户对 refreshable 输入传入 host placement，现有路径会把 active base 指回模型管理的输入 allocation，并把该输入加入 host placement copy-info；本特性可接管这部分 host H2D，把它从模型执行前的原有拷贝路径挪到 copy stream + `EventWait` 保护下执行。

不支持零拷贝的输入会记录到 `input_indexes_to_copy_info_`，该信息只描述目标模型内存位置：`allocation_id + offset + size`。执行期 `CopyInputForNoZeroCopy` 根据用户输入 placement 选择拷贝方向：host 输入走 H2D，device 输入走 D2D，目标地址是当前 active base 加 offset。典型原因是 Data 逻辑地址已经落在已有 feature map allocation 内，只能作为该 allocation 的一个 slice 使用；当前实现不会为这个 slice 建立独立的输入地址刷新关系，因此必须把用户输入拷贝到该 slice 后再执行模型。

部分 task 或模型场景也会主动禁用零拷贝，例如未标记 `ATTR_IS_ZERO_COPY_BLOCK` 的复用零拷贝块、部分不支持 zero-copy flag 的 HCCL 输入输出、非地址刷新模式的 memcpy task、控制流相关条件地址等。这些场景进入 copy-only 路径后，同样由原有输入准备流程保证数据在模型执行前就绪。

GE 侧代码证据：

- `runtime/v1/graph/load/model_manager/davinci_model.cc:2452-2458`：Data 逻辑地址命中已有 allocation 时写入 `input_indexes_to_copy_info_`，日志直接标记 `not support zero copy`。
- `runtime/v1/graph/load/model_manager/davinci_model.cc:2474-2493`：未命中已有 allocation 时创建 `MemAllocation::Type::INPUT`，写入 `refreshable_input_index_and_allocation_ids_` 和 `zero_copy_input_indexes_`。
- `runtime/v1/graph/load/model_manager/davinci_model.cc:6716-6728`：`CopyInputForNoZeroCopy` 按 placement 选择 `ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE` 或 `ACL_MEMCPY_DEVICE_TO_DEVICE`，并执行 `aclrtMemcpyAsync/aclrtMemcpy`。
- `runtime/v1/graph/load/model_manager/davinci_model.cc:6868-6870`：device placement 的 zero-copy 输入将 active base 更新为用户传入的 device 地址。
- `runtime/v1/graph/load/model_manager/davinci_model.cc:6483-6504`：`SetZeroCopyAddr` 记录 task args 中引用 IO 逻辑地址的位置，供执行期地址刷新。

#### 首期仅处理 host placement H2D 的原因

本特性的目标是减少大量 host 输入的 H2D 串行耗时，并让后续 H2D 与前序计算并行。host 输入的 src 地址来自每次执行的用户输入，且是 host 指针；首期采用“执行期 host 侧下发普通 H2D + 模型内 `EventWait`”方案，模型内 task 只保存 wait，不保存本次用户 host 指针。相关 RTS 能力限制见 [RTS 能力与 host 内存限制](#rts-能力与-host-内存限制)。

纳入 plan 的输入执行期必须是 host placement：planned H2D 从用户 host buffer 拷到该输入的模型管理 allocation，并在 copy stream 上 record event。refreshable 输入可以进入 plan，但本特性只接管它的 host placement H2D；如果本次执行传入 device placement，则按 planned input 契约错误处理。

device copy-only 输入虽然仍有拷贝，但它是 D2D，不是 H2D；要优化这类输入，需要的是另一类 D2D overlap 方案：在模型内生成可刷新 src 的 D2D copy task，并保证该 copy task 在真实 consumer 前完成。这个方向可以复用 `RT_MEMCPY_ADDR_DEVICE_TO_DEVICE` 的地址刷新能力，但需要新增执行约束和序列化信息，包括：

1. 明确纳入该路径的输入执行期必须为 device placement，不能在不同执行间切换为 host placement。
2. 为用户本次 device 输入地址建立可刷新的外部 src 地址槽位，而不是只记录目标 `allocation_id + offset + size`。
3. 生成模型内 D2D copy task，dst 指向原 copy-only slice，并让该 task 参与 GenTask、流分配和 first consumer 前同步。
4. 明确用户 device 输入的生命周期和生产 stream 同步责任，避免 copy task 读取尚未就绪或已释放的 device buffer。

上述 D2D copy-only 输入优化和本特性的 host H2D overlap 目标不同。首期不为 copy-only 或 refreshable 的 device placement 输入做 overlap；未纳入 plan 的 device 输入继续由原有输入准备或 zero-copy 地址刷新路径处理。若 planned 输入执行期传入 device placement，当前按接口错误 fail-fast。

### RTS 能力与 host 内存限制

GE 现有 `MemcpyAsyncTaskInfo` 的地址刷新能力是面向逻辑地址刷新建立的。当 task 进入地址刷新模式时，GE 会把 memcpy kind 切换为 `RT_MEMCPY_ADDR_DEVICE_TO_DEVICE`。`MemcpyAddrAsyncTaskInfo` 最终调用 `rtMemcpyAsyncPtr`，该路径只表达地址模式 D2D 拷贝，要求二级地址描述符位于 device 内存，不能表达“src 是本次执行用户传入的 host 指针、dst 是模型 device 输入 slice”的 H2D 拷贝。

因此首期 H2D 的地址处理边界是：

1. device dst 由 `DavinciModel` 按当前 active base 和 `InputH2DOverlapPlan` 中的目标 slice 在执行期计算。
2. host src 从本次 `InputData` 取得，并作为普通 H2D 接口参数传入。
3. 模型内 task 不保存本次用户 host src，也不负责发起 H2D。

用户 host 输入 H2D 不表达为模型内 memcpy task，原因是当前地址模式 memcpy 不能表达“src 是本次执行用户传入的 host 指针、dst 是模型 device 输入 slice”的 H2D 拷贝；若先拷到 GE 管理的 host staging buffer 或 device 可见中转区，再由模型内 copy task 拷贝，又会新增 H2H 或中转拷贝，可能抵消收益。

当前实现的 planned host H2D 使用 direct async H2D：单输入 group 调 `aclrtMemcpyAsync(..., ACL_MEMCPY_HOST_TO_DEVICE, copy_stream)`，多输入 group 调 `aclrtMemcpyBatchAsync(..., copy_stream)`，不使用 `HOST_TO_BUF_TO_DEVICE` 的 host-to-device staging 语义来缩短用户 host 输入生命周期。planned 输入执行期不是 host placement 时直接失败。同步/异步模式只决定用户可见的完成边界：同步接口返回前需要满足既有模型完成语义；`RunGraphWithStreamAsync` 由用户对传入执行 stream 调用 `aclrtSynchronizeStream` 成功返回界定完成；`RunGraphAsync` 由 callback 触发界定本次执行完成。由于 direct async H2D 可能在 API 返回后才从用户 host buffer 读取数据，异步接口的 planned host 输入需要保持到上述完成边界；用户仍不需要感知或同步内部 copy stream。后续如果 RTS 提供 `ADDR_HOST_TO_DEVICE` 或等价 refreshable H2D 地址模式，并明确支持用户 host 指针作为源地址，可以重新评估模型内 H2D copy task 方案。

若使用 `HOST_TO_BUF_TO_DEVICE`，staging 语义可以闭合正确性，但也意味着每个 planned H2D 在执行期下发时都会产生一次用户 host 到 RTS 内部 host buffer 或等价暂存区的快照成本。用户 host 内存是否 pinned 不再决定本次 device DMA 是否能异步入队；真正进入 copy stream 的 DMA 源应当是 RTS 内部暂存后的地址。性能收益需要同时覆盖 H2H 快照、内部 buffer 管理、H2D 入队和 event 调度成本。关键结论是：该 staging 路径可能把主要输入准备耗时压在 `aclrtMemcpyAsync` API 调用内，并发生在 `rtModelExecute` 前，不能被模型 compute 覆盖。因此它不应作为默认性能路径；当前默认路径使用 direct async H2D，并按上述 RunGraph 接口边界约束 host 输入生命周期。

GE 侧代码证据：

- GE `runtime/v1/graph/load/model_manager/task_info/rts/memcpy_async_task_info.cc:51-65`：`MemcpyAsyncTaskInfo` 进入地址刷新模式时将 `kind_` 固定为 `RT_MEMCPY_ADDR_DEVICE_TO_DEVICE`，并通过 `SetZeroCopyAddr` 登记可刷新 IO 地址。
- GE `runtime/v1/graph/load/model_manager/task_info/rts/memcpy_addr_async_task_info.cc:142-143`：`MemcpyAddrAsyncTaskInfo` 下发 `rtMemcpyAsyncPtr`。
- GE `runtime/v1/graph/load/model_manager/davinci_model_input_h2d_overlap_plan.cc`：planned host H2D 使用 `ACL_MEMCPY_HOST_TO_DEVICE` 在 copy stream 上入队，planned input 非 host placement 直接返回 `PARAM_INVALID`。
- GE `runtime/v1/graph/load/model_manager/davinci_model.cc`：`RunGraphAsync` 的 legacy no-overlap host 输入路径使用同步 `ACL_MEMCPY_HOST_TO_DEVICE`，merge-H2D 路径先 H2H 合并再同步 H2D；该路径没有 `HOST_TO_BUF_TO_DEVICE` staging。

本文按 `ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE` 成功返回后用户 host 指针脱钩的 staging 语义描述原有路径，不引用本地绝对路径源码作为稳定依据。当前 planned H2D 不依赖该 staging 语义；若后续重新引入 staging 作为平台特化路径，必须重新评估性能收益和用户生命周期说明。

## 设计文档检查结果

- [x] 已按 `docs/guidelines/design_document_template.md` 覆盖目的、范围、需求、设计、性能、接口、兼容性、测试设计。
- [x] 已按 `docs/guidelines/cross_feature_check.md` 分析静态 Shape、动态 Shape、动态 Shape 静态子图、离线、在线场景。
- [x] 已加载并检查 `known_shape_executor.md`、`known_shape_runtime.md`、`zero_copy.md`、`stream_allocator.md`、`memory-constraints.md`、`rt2_runtime.md`，方案与现有静态执行、流分配、内存和 RT2 约束一致。
