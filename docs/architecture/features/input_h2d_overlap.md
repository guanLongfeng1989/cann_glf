# 静态 Shape 输入 H2D 分批并行拷贝设计

## 设计文档检查结果

- [x] 已按 `docs/guidelines/design_document_template.md` 覆盖目的、范围、需求、设计、性能、接口、兼容性、测试设计。
- [x] 已按 `docs/guidelines/cross_feature_check.md` 分析静态 Shape、动态 Shape、动态 Shape 静态子图、离线、在线场景。
- [x] 已加载并检查 `known_shape_executor.md`、`known_shape_runtime.md`、`zero_copy.md`、`stream_allocator.md`、`memory-constraints.md`、`rt2_runtime.md`，方案与现有静态执行、流分配、内存和 RT2 约束一致。

## 简介

### 目的

本文描述静态 Shape 模型输入 H2D 分批并行拷贝的需求和设计，用于外部方案评审。目标是在模型存在大量 host 输入时，减少 `DavinciModel` 执行前全量输入拷贝导致的串行耗时。

### 范围

首期仅支持离线和在线静态 Shape v1 `DavinciModel` 执行流程，且仅处理 host 输入。动态 Shape 执行流程不在首期范围内，但编译期输入依赖分析需要设计为可复用模块，便于后续 RT2 lowering 或动态 Shape 静态子图消费。

## 总体概述

### 软件概述

GE 静态 Shape 执行器采用 Task Sink 模式，加载阶段预下发模型 task，执行阶段通过 `rtModelExecute` 触发设备侧任务链。当前 `DavinciModel::NnExecute` 在 `rtModelExecute` 前先调用 `CopyModelData` 完成输入 H2D，导致所有非零拷贝输入串行拷贝完成后才开始计算。

### 软件功能

本特性新增编译期输入依赖分析和运行时分批 H2D 调度能力：

1. 编译期分析每个模型输入的 first consumer。
2. 生成可序列化的 `InputCopyPlanDef`，记录每个输入要拷贝到的模型内存位置，以及模型内哪些计算流需要等待该输入就绪。
3. 运行时把输入按最早被消费的时机划分为若干拷贝批次，在 GE 内部 copy stream 上异步发起 H2D。
4. 模型内部在 first consumer 前等待对应 event，使后续输入拷贝可与前序计算并行。

### 设计约束

- 默认关闭，通过编译期 option 开启；加载执行阶段根据 OM 中的能力标记和 `InputCopyPlanDef` 决定是否启用。
- 不新增用户 API，不要求用户传入额外 stream。
- 执行热路径不动态创建 stream/event，不做非必要日志和内存分配。
- copy stream、event、plan 在模型加载阶段准备，随 `DavinciModel` 生命周期释放。
- 首期不采用 H2D copy task 全下沉方案。当前 RTS 地址模式 memcpy 只支持 D2D 语义，不能把本次执行的用户 host 输入地址作为模型内 copy task 的 refresh src 直接完成 H2D。
- 运行期 planned H2D 使用普通 `rtMemcpyAsync`/`rtMemcpyAsyncWithCfg` 的 `RT_MEMCPY_HOST_TO_DEVICE` 路径，由 GE 内部 copy stream 承载，不使用 `rtMemcpyAsyncPtr` 地址模式。
- 若用户输入是普通 pageable host 内存，RT 可能把异步 H2D 退化为 stream 同步加同步拷贝，导致无法与计算 overlap，甚至引入额外同步开销；性能收益需要依赖输入内存可被 RT 识别为适合异步 H2D 的 host/pinned 内存。
- 首期不支持 device 输入、zero-copy 输入、no-tiling 输入、控制流。对每个 host 输入，编译期必须能从图和 task 信息确认首个读取该输入 device 数据的下沉 task，并能在该 task 前插入参与 GenTask 和流分配的模型内 `EventWait`；否则直接编译失败，不生成带 wait task 的 OM。

### 假设和依赖关系

- 用户输入均为 host 输入，且在模型执行完成前不会释放。
- 允许在 feature OM 的模型 task 列表中新增 `EventWait` task，并配套 required feature/version 标记，避免旧 runtime 误加载。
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
Build:
  -> 生成 InputCopyPlanBuilder 草案和 wait point
  -> 通过 StreamAllocator 分配 event 并插入 wait 节点
  -> wait 节点参与 GenTask 和后续流拆分
  -> RefreshRealStream 后生成 InputCopyPlanDef
  -> 模型序列化

Load:
  -> DavinciModel 解析 InputCopyPlanDef 为 InputCopyRuntimePlan
  -> DavinciModel 创建内部 copy stream

Execute:
  -> 刷新模型参数
  -> 在 copy stream 上按拷贝批次 enqueue H2D
  -> 每个拷贝批次的 H2D 后继续 enqueue record event
  -> rtModelExecute
  -> compute stream 在 first consumer 前 wait event
```

`rtModelExecute` 仍是整模型触发入口。并行关系由模型执行前已排队的 copy stream H2D 和模型内部 first consumer 前的局部 wait 保证，不在 host 侧拆分或多次调用 `rtModelExecute`。

#### Host 侧执行时序

copy stream 不属于 `rtModelExecute` 触发的模型 stream 集合，因此 host 侧必须保证如下固定顺序：

1. `NnExecute` 先完成模型参数和地址刷新。
2. `LaunchPlannedInputH2D` 在内部 copy stream 上按拷贝批次 enqueue H2D。copy stream 首期只有一个，同一批次内的 H2D 按输入顺序串行入队；该批次所有 H2D 入队后，再为需要等待该批次的 compute stream 逐个调用 `aclrtRecordEvent(event, copy_stream)`。
3. 只有所有 H2D 和 record event 都成功入队后，才允许调用 `rtModelExecute`。

`rtModelExecute` 不插入到 copy stream 队列中间。host 侧先把所有 H2D 和 record event 入队到 copy stream，再调用一次 `rtModelExecute` 触发模型 stream。设备侧执行时，copy stream 和模型 compute stream 独立调度：compute stream 执行到某批次对应的 `EventWait` 前会阻塞；该批次 record event 完成后 wait 放行；copy stream 则继续执行后续批次 H2D。因此，首期收益来自“后续批次 H2D 与已放行 compute 的并行”，不是来自多个 H2D 之间并行。

模型 task 仍然在 build/GenTask 阶段确定，本方案只新增模型内的 `EventWait` task。这里的 record event 不作为 `EventRecordTaskInfo` 写入模型 task 列表，而是和本次 H2D 一样，在每次 `NnExecute` 中由 host 调用 `aclrtRecordEvent(event, copy_stream)` 入队到内部 copy stream。这样做的原因是 record 必须排在本次 H2D 之后，而 H2D 的源地址来自本次执行的用户输入，只能在执行期确定。设备侧 compute stream 如果先执行到模型内 `EventWait`，会等待 copy stream 上对应 record event 完成，不会读取未完成拷贝的数据。

如果任一 H2D 或 record event 入队失败，`NnExecute` 不调用 `rtModelExecute`，模型计算不会启动。此时需要清理本次已经入队到 copy stream 的 H2D/record event，见“错误处理”。

#### RTS 接口限制与方案选择

首期选择“外部 copy stream + 模型内 EventWait”的原因是 RTS 当前缺少可直接下沉的 refreshable H2D copy task 语义。

GE 现有 `MemcpyAsyncTaskInfo` 的地址刷新能力是面向逻辑地址刷新建立的。当 task 进入地址刷新模式时，GE 会把 memcpy kind 切换为 `RT_MEMCPY_ADDR_DEVICE_TO_DEVICE`，即 RTS 地址模式 memcpy。RTS 侧 `rtMemcpyAsyncPtr` 只接受 `RT_MEMCPY_ADDR_DEVICE_TO_DEVICE`，内部 copy type 是 `RT_MEMCPY_ADDR_D2D_SDMA`，能力位和代码路径均按 D2D addr async 处理；该模式要求二级地址描述符位于 device 内存，不能表达“src 是本次执行用户传入的 host 指针、dst 是模型 device 输入 slice”的 H2D 拷贝。

因此，全下沉方案在当前 RTS 能力下有两个问题：

1. 若直接把用户 host 指针写入地址模式 memcpy 描述符，RTS 语义不匹配，不能作为可靠设计。
2. 若为了适配地址模式先把用户输入拷到 GE 管理的 host staging buffer 或 device 可见中转区，再由模型内 copy task 拷贝，会新增一次 H2H 或中转拷贝，可能抵消本特性的性能收益。

本设计采用普通 H2D 异步拷贝接口：ACL 层对应 `aclrtMemcpyAsync(..., ACL_MEMCPY_HOST_TO_DEVICE, copy_stream)`，RTS 层对应 `rtMemcpyAsync`/`rtMemcpyAsyncWithCfg(..., RT_MEMCPY_HOST_TO_DEVICE, copy_stream)`。该路径语义上支持 host src 和 device dst，适合在执行期直接使用用户本次输入地址。模型内只下沉 `EventWait`，等待 copy stream 上本次 H2D 后 record 的 event。

后续如果 RTS 提供 `ADDR_HOST_TO_DEVICE` 或等价的 refreshable H2D 地址模式，并明确支持用户 host 指针作为源地址，则可以重新评估全下沉 copy task 方案。

#### 编译落点与任务生成时序

静态 shape 构建的关键顺序为：

```text
BuildModelForGetTask:
  AssignLogicalStreams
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

1. `InputCopyPlanBuilder` 草案和 wait point 请求放在 `BuildModelForGetTask` 中 `CompileSingleOp` 之后、`InsertSyncNodesByLogicStream` 之前。此时逻辑流、输入输出 offset 和算子 task 属性已基本稳定，可以分析 first consumer；analyzer 只登记外部 copy wait 请求，不直接分配 event id。
2. 模型侧只生成 `EventWait` task，不在首版生成 H2D copy task。wait 节点必须在第一次 `GetTaskInfo` 前进入图，保证对应 task 参与正常 GenTask 和后续物理流拆分计数。
3. 外部 copy wait 请求交给 `StreamAllocator` 统一生成 wait 节点和 event id，并标记为不可被普通同步 event 复用。这样 event id 连续性、`ATTR_MODEL_EVENT_NUM` 和现有同步节点生成流程保持一致。
4. `InputCopyPlanDef` 生成放在 `RefreshRealStream` 之后、模型序列化之前。物理流拆分可能刷新 stream/event 信息，序列化 plan 时必须通过 wait 节点回查最终 event id、stream id 和 wait 节点绑定关系。

因此，插入点不是逻辑流分配之前，也不是 GenTask 之后。前者会扰动流分配结果；后者会绕过流拆分的 task 计数，带来单流 task 数、`op_index`、`event_num` 与最终模型不一致的风险。

### 功能需求

#### 输入依赖分析

输入：`ComputeGraph`、模型输入 index 到 Data/RefData 节点的映射、节点拓扑、节点 stream id。

处理：

1. 从每个模型输入节点的输出 anchor 向后遍历。
2. 对无 device task 的 GE Local/NoTask 节点、仅改元数据节点、已确认不读取输入 device 数据的透传节点继续向后追踪，不能把这类节点直接当作 first consumer。
3. 对生成 device task 的节点，结合最终 task 信息确认该 task 是否会读取该输入数据；只要会读取，就按真实 consumer 处理。
4. 若一个输入 fanout 到多个 consumer stream，则分别找到每条 stream 上最早读取该输入的 task，并为每条 stream 生成 wait point；同一 stream 上只保留最早 consumer。
5. 生成 `InputCopyPlanBuilder` 草案，记录 input、目标内存 slice、拷贝批次和 wait point。

输出：编译产物中的 `InputCopyPlanDef`，以及模型 task 中新增的 wait event 信息。分析结果先以 wait 节点绑定关系保存，待 `RefreshRealStream` 后再落最终 stream/event id。

首期不按算子 type 做宽泛透传白名单。`Identity`、`Reshape` 只有在已被优化成无 device task 或明确不读输入 device 数据时才跳过；`Cast`、`Transpose` 等只要生成 device task，就按真实 consumer 处理。单输出多引用、多 stream 并发消费属于必须支持的正常 fanout 场景，不属于不支持场景。

首期也不限定 first consumer 必须是 AICore 节点。只要 analyzer 能确认某个 task 会读取该输入的 device 数据，并且能在该 task 所在 stream 的消费点前插入 `EventWait`，就可以作为 first consumer。AICPU、HCCL 或其他系统 task 不按类型直接排除；只有在完成上述追踪后仍无法把输入依赖映射到确定的模型 task，或无法保证 `EventWait` 插在该 task 读取输入之前时，才按“不支持路径”处理并编译失败。

无法映射或无法保证 wait 位置的场景是兜底保护，不包括常规 fanout、透传或融合。典型场景包括：

- 输入进入 opaque 子图、自定义 engine cluster 或外部编译产物，外层图无法获取内部首个读取输入的模型 task，且内部没有回传可用于插 wait 的 consumer 信息。
- 某个模型 task 由多个原图节点合并生成，但 task 信息中缺少可回溯的 op/node 标识或输入读集合，无法证明它是否读取该模型输入。
- task 只是启动内部异步流程，真实读取发生在 runtime 内部 stream、内部线程或二级调度中，模型内 `EventWait` 插在该 task 前仍不能证明早于真实读取。
- 输入通过 ref、alias、inplace 或共享内存被间接读取，但编译期别名关系无法完整追踪到原始模型输入。
- 控制流或运行时选择路径决定哪个 task 读取输入，编译期无法枚举完整 first consumer 集合。

#### 分批 H2D 调度

输入：运行时用户传入的 host 输入地址、`InputCopyRuntimePlan`、当前模型 active memory base。

处理：

1. 对 plan 中支持优化的输入，按拷贝批次在内部 copy stream 上发起异步 H2D。
2. 批次内输入逐个或批量提交 H2D；小输入的合并或批量化作为性能优化策略，不影响正确性。
3. 在每个拷贝批次的 H2D 之后 enqueue 对应的 record event。
4. 编译期开关开启后要求目标输入均可被 plan 覆盖；加载或执行阶段发现 plan 与模型不一致时直接报错。

输出：模型输入数据按依赖就绪，供模型内部 first consumer 消费。

RTS 通过指针属性判断 host 输入是否适合异步 H2D：`aclrtMallocHost` 申请的 host 内存，以及通过 `aclrtHostRegister`/`aclrtHostRegisterV2` 注册后的 host 内存，会被识别为 host/registered 内存；普通 `malloc/new` 内存可能被识别为 unregistered/pageable；`aclrtMalloc` 申请的是 device 内存，不属于 host 输入 H2D 场景。如果 RT 在执行期判断用户 host 输入属于 pageable/unregistered 内存，普通 H2D 异步接口可能退化为同步拷贝以避免异步访问 pageable 内存风险。该场景下 copy stream 上的 H2D 无法与模型计算有效 overlap，且可能额外引入 stream 同步开销。首期不在 GE 内部额外 staging 普通 host 内存，性能基准和用户资料需要明确建议使用 RT 可识别的 pinned/registered host 输入内存。

#### 拷贝批次划分策略

首期使用可解释的保守策略：

1. 对每个输入计算 `earliest_consumer_topo_id`，即该输入所有 first consumer 中最早的拓扑位置。
2. 按 `earliest_consumer_topo_id` 从小到大排序输入。
3. 初始批次按相同 `earliest_consumer_topo_id` 归并；若 event 数量超限或批次过碎，再合并相邻批次。
4. 合并批次只能让部分输入更早 enqueue H2D 或让较早输入的 ready event 变晚，不能改变正确性；合并后仍按最终批次顺序在 copy stream 上入队。
5. 首批次为最早 consumer 对应的批次。若首批次字节数占 planned input 总字节数比例过高，或首个 consumer 离模型入口过近，则认为 overlap 收益不足，编译期直接报错，不生成 feature OM。

阈值使用编译期可获得的代理指标，例如 input 字节数、首批次字节占比、first consumer 拓扑距离、批次数和新增 event 数。具体默认值需在接口评审和性能基准后确定。

#### 局部等待

输入：拷贝批次完成事件、first consumer wait point。

处理：

1. 在 first consumer 前插入 EventWait。
2. 同一拷贝批次若被多个 compute stream 首次消费，需要为每个 consumer stream 使用独立 event。
3. 同一 stream 上多个 consumer 只需在最早 consumer 前 wait 一次，后续由 stream 顺序保证。

输出：compute stream 在使用输入前等待对应 H2D 完成。

由于 `EventWaitTaskInfo` wait 后会 reset event，不能让多个 compute stream 共享同一个被 wait/reset 的 event。新增 event 数量按下式估算：

```text
new_event_count = sum(distinct consumer streams per copy batch)
new_event_count <= copy_batch_count * model_stream_num
```

编译期需要设置硬上限，例如 `ge.compile.inputH2DOverlapMaxEvents`。当批次合并后仍超过上限时，编译失败。

### 非功能需求

#### 可维护性

输入依赖分析实现为独立编译期模块，不绑定 v1 runtime 细节。v1 静态执行和后续 RT2 lowering 通过同一个 plan 数据结构消费。

#### 可测试性

analyzer、plan 序列化、runtime H2D 调度、event wait 插入分别测试。性能收益通过 msprof timeline 验证 H2D 与 compute overlap。

#### 可移植性

不按芯片类型分支。若 RTS/ACL 接口能力存在平台差异，编译或加载阶段通过能力检测直接报错，不生成或不执行不完整的优化模型。

#### 可靠性

stream/event 创建失败、feature OM 缺少 plan、unsupported 输入、H2D enqueue 失败均直接报错。异步执行要求输入生命周期覆盖模型执行全过程。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
| --- | --- | --- |
| 静态 Shape | 适用 | 首期主场景，影响 v1 `DavinciModel` 输入 H2D 和模型内部 event wait。 |
| 动态 Shape | 不适用 | 首期不改 runtime/v2 执行，仅要求编译期 analyzer 可复用。 |
| 动态 Shape 静态子图 | 暂不适用 | 后续若启用，需确认 `DavinciModelCreate`/`DavinciModelCreateV2` 是否传递 plan。 |
| 离线场景（atc 编译） | 适用 | 编译期 option 开启后 OM 需携带 plan、wait event 信息和 required feature/version 标记。 |
| 在线场景（框架适配） | 适用 | 通过编译期 GE option 控制，Adapter 无接口变更；加载执行仍以 OM 内容为准。 |

## 性能

### 模型编译时长

新增 analyzer 复杂度控制为 `O(V+E)`。仅编译期 option 开启时执行，默认不影响现有编译流程。

### OM 大小和加载占用内存

编译期 option 开启时 OM 增加轻量 `InputCopyPlanDef` 元数据和 event/wait task 信息。加载阶段将该元数据解析为 `DavinciModel` 内部 runtime plan，并新增 copy stream、event 等常驻资源。默认关闭，不增加现有模型内存。

### 执行性能

收益来自后续输入 H2D 与前序 compute overlap。风险来自额外 event、copy stream 调度和拷贝批次管理开销。需要设置启用阈值：

- 输入数量和 H2D 总量不足时不生成 feature OM；若用户显式开启编译期 option，则编译报错。
- first consumer 过早、首批次字节占比过高，或全部输入汇聚到首个算子时不生成 feature OM；若用户显式开启编译期 option，则编译报错。
- event 数量超限或拷贝批次过碎时编译报错或合并批次，不能生成不一致的 feature OM。
- 用户输入若为普通 pageable host 内存，RT 可能将异步 H2D 转为同步 stream + 同步拷贝，导致 overlap 不成立并增加同步开销；该场景应在启用说明和性能测试中单独标注，不作为预期收益场景。

## 接口设计

### 新增/修改接口描述

不新增用户 API。新增编译期 GE option，建议名称：

```text
ge.compile.inputH2DOverlap=1
```

备选名称为 `ge.inputH2DOverlap`。最终名称和是否需要配套阈值 option 由接口评审确认。

加载执行阶段不再通过运行期 option 关闭已生成的能力，而是根据 OM 是否携带 `InputCopyPlanDef`、wait task 和 required feature/version 标记决定是否启用。

内部新增：

- `InputCopyPlanBuilder`：编译期临时对象，只用于依赖分析和 wait point 生成。
- `InputCopyPlanDef`：模型序列化元数据，保存 input index、目标 slice、拷贝批次和最终 wait event id。
- `InputCopyRuntimePlan`：`DavinciModel` 加载期从 `InputCopyPlanDef` 解析出的执行期描述，供每次执行调度 H2D 使用。
- `DavinciModel` 内部 copy stream 管理。
- `DavinciModel` 输入 H2D plan 调度入口，例如 `LaunchPlannedInputH2D`。

### 接口检查项

| 检查项 | 结论 |
| --- | --- |
| 是否需要接口评审 | 需要，新增编译期 option 和 OM 内部数据。 |
| 是否影响接口兼容 | 默认关闭，不影响现有用户 API；新 OM 老 runtime 必须通过 OM 版本或 required feature 保护，不能静默加载。 |
| 是否需要补充资料说明 | 需要说明 async 执行时输入生命周期约束。 |
| 是否需要测试用例 | 需要覆盖 option 开关、错误场景、同步/异步执行。 |

## 软件设计

### 核心概念

- 拷贝批次：运行时 H2D 调度的基本单位，对应结构体中的 `InputCopyGroup`。一个批次包含若干模型输入，这些输入可以在同一阶段先发起 H2D；该批次的 H2D 入队后，在 copy stream 上继续入队 record event，模型内的 wait point 等这些 event。它不是图上的 node group，也不是 stream 分组。
- wait point：模型内部插入的 `EventWait` 位置，放在某个输入的 first consumer 之前，保证计算 task 真正读该输入前 H2D 已完成。
- 目标内存连续性：只用于性能优化判断，不是正确性条件。若同一批次内多个输入的目标 device slice 属于同一 `allocation_id`，且 `allocation_offset + size` 首尾相接，则认为目标内存连续；这表示后续可以考虑 batch/merge 优化。它不表示用户传入的 host input buffer 连续，也不要求 host 侧输入连续。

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
  uint32_t consumer_op_id;
  uint32_t event_id;
};

struct InputCopyGroup {
  std::vector<InputCopyItem> inputs;
  std::vector<WaitPoint> wait_points;
};

struct InputCopyPlanDef {
  uint32_t version;
  std::vector<InputCopyGroup> groups;
};
```

`allocation_id + allocation_offset + size` 表示目标 device 内存 slice：`allocation_id` 标识当前模型内存管理中的一段 logical allocation，`allocation_offset` 是该 allocation 内的字节偏移，运行期目标地址由 `DavinciModel` 根据当前 active base 计算。它不是用户 host 输入 buffer 的偏移，也不是编译进程中的真实 device 指针。首期只支持默认模型 feature map allocation；后续若支持多 memory type，需要扩展 plan 字段。

`allocation_id == 0xFFFFFFFF` 是现有 `MemAllocationSlice` 中表示末尾 logical allocation 的特殊值。`InputCopyPlanDef` 序列化前必须把该值归一化为实际 allocation id，即 `logical_mem_allocations.size() - 1`；加载期若仍读到 `0xFFFFFFFF` 或越界 id，直接判定 plan 非法并加载失败。

#### 序列化方式

建议在 `graph_metadef/proto/task.proto` 的 `ModelTaskDef` 中新增 typed proto 字段保存 `InputCopyPlanDef`，并同步更新移动端/镜像 proto（如适用）。不建议仅放入 `ModelTaskDef.attr` 字符串字段，避免二进制编码、版本和必选字段校验不清晰。

`InputCopyPlanDef` 至少包含：

- plan version。
- 拷贝批次列表。
- 每个输入的 `input_index`、`allocation_id`、`allocation_offset`、`size`。
- 每个 wait point 的最终 `event_id`、`stream_id` 和关联的 wait 节点标识。

带 `InputCopyPlanDef` 和 wait task 的 OM 必须同时写入 required feature/version 标记。加载期先检查 required feature/version，再解析 plan；不支持该 feature 的 runtime 必须拒绝加载，不能忽略 plan 后继续执行 wait task。

#### 生命周期

编译期 `InputCopyPlanBuilder` 不作为对象跨到加载执行态：

1. 编译期：`InputCopyPlanBuilder` 基于稳定后的 `ComputeGraph` 做依赖分析，请求插入 wait 节点，并在 `RefreshRealStream` 后拿到最终 event/stream 信息。
2. 序列化：只把执行需要的字段写入 `InputCopyPlanDef`。该结构不保存 `NodePtr`、`OpDescPtr`、拓扑边等编译期对象。
3. 加载期：`DavinciModel::Init` 在 `Shrink` 释放 `GeModel` 前解析 `InputCopyPlanDef`，生成 `InputCopyRuntimePlan` 成员，并创建 copy stream/event 资源。
4. 执行期：`DavinciModel::NnExecute` 根据用户本次传入的 host 输入地址和 `InputCopyRuntimePlan` 发起异步 H2D，并在 copy stream 上 enqueue record event；模型 task 中的 `EventWait` 只负责等待这些 event。
5. 卸载期：随 `DavinciModel` 释放 runtime plan、copy stream 和 event 资源。

因此加载执行侧不是继续消费编译期 plan。它只看到已下沉的 `EventWait` task，以及一份 host 侧拷贝调度必须使用的模型元数据。如果严格要求执行侧只能依赖 task list，则首版方案无法完成分批 H2D，因为 task 中没有本次用户输入 host 地址，也无法表达拷贝批次到 input index 的映射。

#### 一次加载多次执行

该方案支持模型加载一次后多次顺序执行。`InputCopyRuntimePlan`、copy stream 和 event 在加载期创建后复用；每次 `NnExecute` 都重新从本次 `InputData` 取 host src，重新计算当前 active base 对应的 device dst，并在 copy stream 上重新 enqueue H2D 和 record event。

同一组 event 可在多次顺序执行间复用：每次执行都会重新 record event，模型内的 `EventWait` 在消费前等待本次 record 的 event。模型实例按当前执行语义顺序复用 runtime plan、copy stream、event 和模型输入 device 内存。

首期每个 `DavinciModel` 实例创建一个内部 copy stream，且该 stream 与模型 compute stream 位于同一 device context。多模型并发时不引入全局 copy stream 池，PCIe/HCCS 带宽竞争交给运行时调度和性能阈值控制；是否需要全局 copy stream 池作为后续性能优化评估。

#### 在线/离线与跨进程

在线编译加载和离线 OM 加载必须走同一份 `InputCopyPlanDef` 语义，不能在线路径私有传递 `InputCopyPlanBuilder` 指针或 `ComputeGraph` 对象。

离线跨进程场景下，`InputCopyPlanDef` 只能保存进程无关的数据：

- 用户可见的 `input_index`。
- 目标 device 内存的逻辑描述，例如 allocation id、allocation offset、size；不能保存编译进程中的 host/device 指针。
- 拷贝批次顺序和批次内输入列表。
- wait event 的 event id 索引，必须与模型 task 中 `EventWait` 使用的 event id 以及 `ATTR_MODEL_EVENT_NUM` 保持一致；不能保存运行期 event handle。

加载进程负责把 `InputCopyPlanDef` 解析成 `InputCopyRuntimePlan`：

- 根据当前模型内存基址和 allocation offset 计算每次执行的 device dst。
- 根据用户本次传入的 `InputData` 取得 host src。
- 根据 event id 从 `DavinciModel` 创建的 `event_list_` 取得运行期 event handle。
- 创建内部 copy stream，并在模型卸载时释放。

兼容性上不能把带 wait task 的新 OM 当作普通旧 OM 加载。旧 runtime 如果只执行 `EventWait` 而不解析 `InputCopyPlanDef`、不 record event，模型可能死等。因此需要确认并使用现有 OM 版本或 required feature 机制；如果没有可靠机制，离线场景下该特性不能默认产出带 wait task 的 OM，只能先限制为在线同版本路径或引入可让旧 runtime 明确拒绝的新能力标记。

### 关键技术/算法

输入依赖分析按 Data 输出向后遍历，找到各 compute stream 的 first consumer。分批策略优先保证正确性，再基于输入大小和目标内存连续性优化 copy 粒度。

### 流程设计

```text
compiler:
  InputDependencyAnalyzer
    -> InputCopyPlanBuilder 草案
    -> 通过 StreamAllocator 插入 wait 节点
    -> GetTaskInfo 生成 EventWait task
    -> RefreshRealStream 后生成 InputCopyPlanDef
    -> model serialization

runtime load:
  DavinciModel 解析 InputCopyPlanDef 为 InputCopyRuntimePlan
  创建 copy stream 和 events

runtime execute:
  刷新模型参数
  LaunchPlannedInputH2D: enqueue all H2D and record events
  rtModelExecute
```

### 对子模块的修改

- `compiler/graph`：新增输入依赖 analyzer 和 plan 生成。
- `compiler/graph/build/stream`：复用 event id 管理，插入 first consumer wait，并将外部 copy wait event 标记为不可被普通同步 event 复用。
- `runtime/v1/graph/load/model_manager`：`DavinciModel` 解析 plan、管理 copy stream/event、执行 planned H2D。
- `graph_metadef/proto/task.proto`：建议在 `ModelTaskDef` 中新增 typed plan 字段，并配套 required feature/version 标记。

### 错误处理

#### 系统错误

编译期 option 开启后发现不支持场景时直接编译失败，不生成带 wait task 的 OM。加载期发现 feature OM 的 `InputCopyPlanDef` 缺失、解析失败、required feature 不支持，或 copy stream/event 创建失败时直接加载失败。

执行期 `LaunchPlannedInputH2D` 必须在 `rtModelExecute` 前完成所有 H2D 和 record event 入队。若某个批次的 H2D 或 record event 入队失败，直接返回现有 runtime 错误，且不调用 `rtModelExecute`。在允许下一次执行前，需要 drain copy stream，并 reset 本 plan 涉及的所有 event；如果 drain 或 reset 失败，则该模型实例进入不可继续执行状态，需要卸载后重新加载。

由于 `rtModelExecute` 只在全部入队成功后调用，不存在“模型已启动后后续批次才入队失败”的场景。若 H2D 已成功入队但设备侧异步执行异常，按现有 ACL/RT 异步错误和模型执行错误处理。

#### 接口错误

编译期 option 非法值按未开启处理或返回配置错误，待接口评审确定。异步输入生命周期不满足属于用户调用约束，文档明确说明。

## 安全检查

### 编码检查项

| 检查项 | 是否涉及 | 说明 |
| --- | --- | --- |
| 资源生命周期管理 | 是 | copy stream/event 随 `DavinciModel` 生命周期创建和释放。 |
| 是否创建新线程 | 否 | 不新增线程。 |
| 高频日志 | 是 | 执行热路径不新增逐 input INFO 日志，必要信息使用 DLOG 或一次性日志。 |

## 兼容性检查

- 老 OM + 新 runtime：保持旧路径执行。
- 新 OM + 老 runtime：不强制兼容，需要模型版本或 required feature 标记避免误加载。
- 编译期 option 默认关闭，现有行为不变。

## DT 设计

### 测试边界

入口：GE 静态 Shape 模型加载和 `NnExecute`。出口：结果正确、H2D 调度顺序正确、event wait 正确、资源释放正确、性能 timeline 可观察 overlap。

### 测试设计

- Analyzer UT：单输入、多输入、多 consumer、多 stream、无 task 节点、device task 节点、unsupported 节点、event 数量超限。
- Runtime UT：plan 解析、copy stream/event 创建、planned input 跳过旧 H2D、H2D/record 入队失败清理、event reset、多次顺序执行。
- ST：同步执行、异步执行、同一模型多次顺序执行、小输入 batch/merge、大输入、多 stream first consumer。
- 性能测试：构造多输入分阶段消费模型，比较开启/关闭 option 的端到端耗时和 msprof timeline。

## 开放问题

1. 编译期 option 名称、阈值 option 名称和默认阈值需要接口评审确认。
2. OM required feature/version 机制需要实现前确认；若现有机制无法保证旧 runtime 拒绝 feature OM，离线场景不能启用该特性。
3. `EventWaitTaskInfo` wait 后 reset event，因此多 consumer stream 首期使用独立 event；后续可评估 RTS 是否支持无需 reset 的 wait 语义以减少 event 数量。
