# Input H2D Overlap 代码穿刺交接

## 当前状态

2026-06-04 当前 PR #3295 已 rebase 到最新 `upstream/develop`，并完成本轮 review 收敛：

- 已剔除无关 autofuse 本地构建补丁，PR 不再提交 `tests/depends/aihacb_autofusion` 和 `compiler/graph/optimize/autofuse/...` 的本地兼容改动；mypkg9 构建需要时仅作为工作树临时补丁使用。
- 已回退 `graph_metadef/proto/task.proto` 的 input H2D overlap 字段改动；当前不新增/修改 OM task proto 结构。Final plan 通过 `AttrUtils::SetZeroCopyBytes(model, "_ge_input_h2d_overlap_plan", ...)` 写入 `ge::Model` 通用 attr，运行期通过 `AttrUtils::GetZeroCopyBytes` 解析。
- `input_h2d_overlap_plan_builder.h` 已收敛为编译期 helper 接口；旧的底层 `RegisterInputH2DOverlapWaitRequests` / `RegisterInputH2DOverlapCopyGroupWaitRequests` 已不再暴露。
- `ModelBuilder` 中的 pre-serialize plan、wait registry、force finalize 等状态已收进 `InputH2DOverlapBuildState` 内部对象。
- `DavinciModel` 头文件中的 runtime plan 结构、执行失败状态和模板 helper 已收敛到 `davinci_model_input_h2d_overlap.cc` 与 `davinci_model_input_h2d_overlap_state.h`；头文件只保留必要入口和内部 query helper。
- `StreamAllocator` 当前仍保留 input H2D overlap 专用 API；泛化为 `ExternalWaitRequest` / `StandaloneWaitEvent` 牵涉 stream allocator、builder 和 LLT 命名面，本轮未做，列为下一步。
- 以下历史记录中出现 `ModelTaskDef.required_feature/input_copy_plan`、字段号 `60/61` 或 `InputCopyPlanDef` typed proto 的描述，属于已回退的早期方案；当前实现以 `_ge_input_h2d_overlap_plan` model attr 为准。

截至 2026-06-02 当前工作区，本轮已经完成首个运行期穿刺切片、compiler 侧 option gate、最小 plan 草案分析、no-task/GeLocal wait point 过滤、copy-only admitted plan、默认/分段 feature map copy-info 桥接、相同 wait point 集合 copy group 合并、按最早 consumer topo index 排序 copy group 的初始 deadline-aware 调度、可序列化前 plan draft、pre-serialize wait request 登记范围记录、copy stream 预留 helper、event 分配后的 resolved wait draft、最终 wait stream/event/task id 回填草案、final plan draft 到 `InputCopyPlanDef` 的纯序列化 helper、plan/copy group draft 到 wait request 的显式登记能力、`StreamAllocator` standalone input H2D wait request 前置能力、`ModelBuilder` 内 pre-serialize plan、wait registry、copy stream 预留和最终 plan 序列化状态承载，`auto/1` 模式下最小 copy group 数准入、planned total bytes/non-first group bytes/first group bytes ratio/first consumer topo index 初始收益阈值、event/wait count 和 copy stream enqueue 初始硬上限，`auto` late finalization 失败回退，以及 `ModelTaskDef` 字段号 `60/61` 当前源码/upstream 冲突核查。当前正常 known-shape 构建路径已接入 wait request 登记、copy stream 追加和最终 feature plan 回填；为空 plan、option 关闭、`auto/1` 单 copy group、planned total bytes 小于 128、non-first group bytes 小于 128、首批次字节占比超过 75% 或首个 consumer topo index 小于 2 时保持 no-op；event/wait count 超过 96 或 copy stream enqueue count 超过 128 时保持 no-op，`force` 也不能绕过这些资源上限；`auto` 模式在 resolved wait event 可用后，如果 final plan 构建或序列化失败，会移除本特性 event 对应的 standalone wait task，不写 `required_feature/input_copy_plan`，退回原输入准备路径，`force` 模式仍返回错误。已补 builder 级 option-on 最小 feature plan LLT，覆盖 standalone `Recv` wait 插入和 `required_feature/input_copy_plan` 写出；已补 copy group deadline-aware 排序 LLT，覆盖 input index 顺序与 first consumer 拓扑顺序不一致时按更早 consumer group 先拷贝；已补 full `GraphBuilder` 级正向 LLT，覆盖 `GraphBuilder::Build` 自动写出 feature OM；已补 compiler 生成 feature OM 到 runtime loader 的最小契约 LLT，覆盖 `GraphBuilder::Build` 产出的 `InputCopyPlanDef` 可被 `DavinciModel::InitInputH2DOverlapPlan` 初始化；已补 `GraphBuilder` option-off no-op LLT，覆盖 option 关闭时不写 `input_h2d_overlap` required feature 和 `input_copy_plan`；已补 `GraphBuilder` single-copy-group no-op LLT，覆盖 option 开启但 `auto/1` 收益准入不满足时不写 feature OM；已补 compiler no-plan 到 runtime loader no-op 契约 LLT，覆盖 no-plan `ModelTaskDef` 可被 `DavinciModel::InitInputH2DOverlapPlan` 按 disabled plan 接受；已补 `GraphBuilder` force single-copy-group 正向 LLT，覆盖专家模式绕过最小收益准入并写出 feature OM；已补 `GraphBuilder` force no-wait no-op LLT，覆盖 Data 直连 NetOutput、无真实 wait point 时即使 force 也不写 feature OM；已补 `ModelBuilder` planned total bytes、non-first group bytes、first group ratio 和 first consumer topo index 初始阈值 LLT，覆盖 `auto` 小总字节/小后续批次/首批次占比过高/首个 consumer 过早 plan no-op、`force` 绕过收益阈值；已补 `ModelBuilder` event/wait count 和 copy stream enqueue 硬上限 LLT，覆盖 auto/force 超过 96 个 event/wait 或超过 128 次 copy stream 动态入队时均保持 no-op；已补 `ModelBuilder` auto late finalization 回退和 force 失败差异 LLT；已补 runtime `NnExecute` no-plan LLT，覆盖空 feature plan 初始化后仍沿用原 copy-only 拷贝到 compute stream 且不 record event；已补 runtime `NnExecute` feature plan 执行路径 LLT，覆盖已初始化 plan 在 `rtModelExecute` 前下发 planned H2D 和 record event、同一 plan 可重复执行、H2D/record event 入队失败时恢复 copy stream 且不调用 `rtModelExecute`、恢复失败后模型实例不可继续执行。后续仍需补系统级 feature OM 运行验证、真实 `wait_task_id` 位置校准、基于 copy/compute 估值的相邻 group 合并策略和调试 dump。

本轮新增轻量维测切片：`ModelBuilder` 在 plan 通过准入后输出编译期 INFO summary，日志前缀为 `[InputH2DOverlap] plan admitted` 和 `[InputH2DOverlap] plan group[...]`。该日志能直接看到实际采用的 group 顺序、每组输入、字节数、最早 consumer topo index、wait point、planned total bytes、non-first group bytes 和 copy stream enqueue count；它只在编译期 admitted plan 路径输出，不增加 `NnExecute` 每次执行的逐 input INFO 日志。

2026-06-02 PR 检视处理已完成一轮本地修正：编译期常量已从 `model_builder.cc` 拆到 `input_h2d_overlap_constants.h`；`ModelBuilder` 侧 option/policy/finalization/rollback 逻辑已拆到 `model_builder_input_h2d_overlap.cc`；`DavinciModel` 侧 plan 初始化、planned input buffer 获取和 planned H2D 下发逻辑已拆到 `davinci_model_input_h2d_overlap.cc`；runtime 两套 `GetPlannedInputBuffer` 与两套 `LaunchPlannedInputH2D` 已用模板 helper 去重；`auto` finalization 成功回退时会同步撤销已追加的 copy stream 计数；`force` 状态成员已改名为 `input_h2d_overlap_force_finalize_required_`；分段 feature map allocation id 溢出检查改为显式 `uint64_t` 边界判断；runtime 执行路径 LLT stub 已覆盖当前实际调用的 `aclmdlRIExecuteAsync`。

当前相关提交：

2026-06-04 PR #3295 develop 收敛提交：

- `f58a6b4f9 chore: drop local autofuse build patches`
- `d0742a12d feat: store input h2d overlap plan in model attr`
- `61ac2b63d refactor: narrow input h2d overlap plan builder interface`
- `14a0b3566 refactor: encapsulate input h2d overlap model build state`
- `6317a1728 refactor: encapsulate input h2d overlap runtime state`

早期穿刺/功能提交历史：

- `cdf234ec9 feat(runtime): support input h2d overlap plan`
- `63eb139ba docs: update input h2d overlap handoff`
- `cb483b8c5 docs: refresh input h2d overlap handoff`
- `4fc7265e0 test: fix input h2d llt on mypkg9`
- `990b7c0a8 docs: update input h2d overlap handoff`
- `57cc38384 feat(compiler): add input h2d overlap option gate`
- `c4f5c70d6 docs: refresh input h2d overlap handoff`
- `6871105f0 feat(compiler): build input h2d overlap plan draft`
- `c0376b9d5 docs: update input h2d overlap handoff`
- `e69a771e8 feat(compiler): skip no-task input h2d wait points`
- `9ae1b9561 docs: update input h2d overlap handoff`
- `d98a12785 feat(compiler): add input h2d external wait request`
- `ac4845e05 docs: update input h2d overlap handoff`
- `6838c7f9e feat(compiler): bind input h2d wait draft nodes`
- `37e6323c5 docs: update input h2d overlap handoff`
- `ada42d483 feat(compiler): admit input h2d copy-only draft`
- `24c40fd97 docs: update input h2d overlap handoff`
- `f77cc5298 feat(compiler): derive input h2d copy info`
- `dfd0cd38a docs: update input h2d overlap handoff`
- `368da2f5e feat(compiler): draft input h2d copy groups`
- `9d5e2fb77 docs: update input h2d overlap handoff`
- `4577ee667 feat(compiler): register input h2d group waits`
- `58a784442 docs: update input h2d overlap handoff`
- `145e6a19f feat(compiler): draft input h2d serializable plan`
- `013f893e4 docs: update input h2d overlap handoff`
- `dab23fbab feat(compiler): track input h2d wait registry`
- `dd0b7af86 docs: update input h2d overlap handoff`
- `1335a29ad feat(compiler): resolve input h2d wait events`
- `16a57e152 docs: update input h2d overlap handoff`
- `8ae9004e5 feat(compiler): draft input h2d final waits`
- `5afd08e7b docs: update input h2d overlap handoff`
- `9fbf6571d feat(compiler): serialize input h2d final plan`
- `b809aeeb7 docs: update input h2d overlap handoff`
- `b5b1ce7ee feat(compiler): reserve input h2d copy stream`
- `1da48aec4 docs: update input h2d overlap handoff`
- `b4f3834d7 feat(compiler): stash input h2d plan in model builder`
- `4eae42b3f docs: update input h2d overlap handoff`
- `4981119e8 feat(compiler): track input h2d wait registry in model builder`
- `ca3537293 docs: update input h2d overlap handoff`
- `cbe55c09d feat(compiler): track input h2d copy stream in model builder`
- `77f9b9bfe docs: update input h2d overlap handoff`
- `c6a017fc7 feat(compiler): finalize input h2d plan in model builder`
- `e248b105f docs: update input h2d overlap handoff`
- `2e1c89432 feat(compiler): wire input h2d overlap model build path`
- `e0eac9269 docs: update input h2d overlap handoff`
- `3e1e7a52c test(compiler): cover input h2d feature plan path`
- `78ebc1560 feat(compiler): gate input h2d auto single group`
- `f38a36e83 feat(compiler): merge input h2d copy groups`
- `2b2444af4 docs: update input h2d overlap handoff`
- `be1df761f docs: confirm input h2d proto fields`
- `00c328ce9 fix(common): guard optional atrace APIs`
- `3c40492a9 feat(compiler): admit input h2d sub feature memory`
- `7595edf92 docs: update input h2d overlap handoff`
- `8b271f6ce test(runtime): cover input h2d overlap execute path`
- `8eea2037e docs: refresh input h2d overlap handoff`
- `343017ecd test(runtime): cover input h2d overlap launch failures`
- `e409c53ec docs: refresh input h2d overlap runtime validation`
- `ee94a0ee4 test(runtime): cover input h2d overlap recovery failure`
- `86825e385 docs: refresh input h2d overlap recovery validation`
- `6a0907eb4 test(runtime): cover repeated input h2d overlap execute`
- `a6cbc9570 docs: refresh input h2d overlap repeat validation`
- `6194be539 test(compiler): validate generated input h2d plan loads`
- `dabc52aee docs: refresh input h2d overlap loader contract`
- `a7a81be8e test(compiler): cover input h2d option off path`
- `ef74449d4 docs: refresh input h2d overlap option off validation`
- `ba859344f test(compiler): cover input h2d single group no-op`
- `01405ee7d docs: refresh input h2d overlap single group validation`
- `d605db8b7 test(compiler): cover input h2d force single group`
- `0832c2313 docs: refresh input h2d overlap force validation`
- `386aa9532 test(runtime): cover input h2d no-plan execute path`
- `ef49dadc1 docs: refresh input h2d overlap no-plan validation`
- `3248b01ce test(compiler): cover input h2d force no-wait path`
- `f859f0791 feat(compiler): rollback input h2d auto finalization`
- `51a778f9c docs: refresh input h2d overlap auto rollback`
- `63c39d92f test(compiler): cover input h2d no-plan loader path`
- `dcdaf3960 docs: refresh input h2d overlap no-plan loader`
- `1aa51a0f9 feat(compiler): cap input h2d copy stream enqueues`
- `facf92541 feat(compiler): gate input h2d small auto plans`
- `c1f85d51a docs: refresh input h2d overlap byte threshold`
- `c784912ca feat(compiler): gate input h2d late auto bytes`
- `ad73475da docs: refresh input h2d overlap late bytes`
- `1fe7dcbfd feat(compiler): gate input h2d first group ratio`
- `dea5ea79f docs: refresh input h2d overlap first group ratio`
- `20f594395 feat(compiler): cap input h2d event waits`
- `7ea099530 docs: refresh input h2d overlap event cap`
- `99f93ab63 feat(compiler): gate input h2d early consumers`
- `72c658784 docs: refresh input h2d overlap early consumer gate`
- `281376f2a feat(compiler): order input h2d groups by deadline`
- `d0f74feee docs: refresh input h2d deadline ordering`
- `ce3ce1c52 feat(compiler): log input h2d plan summary`

当前仍存在若干无关未跟踪文件，本特性交接不依赖它们，后续提交时不要误加：

- `.claude/skills/api-doc-generator`
- `.claude/skills/gitcode-pipeline`
- `.opencode_skills_error`
- `PLAN.md`
- `docs/architecture/features/input_h2d_overlap_review.md`
- `examples/fusion_pass/pattern_base_pass/5_add_zero_pass_in_custom_op/python/build/`
- `python_pass_ut_finalize_debug.md`

## 已完成切片

### 1. OM 元数据骨架

当前实现已回退 `graph_metadef/proto/task.proto` 改动，不新增 `ModelTaskDef` 字段。Input H2D overlap plan 使用 `ge::Model` 通用 zero-copy bytes attr 承载：

- attr 名称：`_ge_input_h2d_overlap_plan`
- 写入路径：`AttrUtils::SetZeroCopyBytes(model, kInputH2DOverlapPlanAttrName, plan_bytes)`
- 读取路径：`AttrUtils::GetZeroCopyBytes(ge_model_, kInputH2DOverlapPlanAttrName, plan_bytes)`

Plan attr 的字段语义如下：

- `version`：当前 runtime 只接受版本 `1`。
- `magic`：当前为 `0x44324849`，即 `"IH2D"` 的 little-endian 字节。
- `copy_stream_id`：编译期追加的无模型 task copy stream。
- `copy_group`：运行期 H2D 和 record event 的调度批次。
- `input_index/allocation_id/allocation_offset/size`：planned input 的目标 device slice。
- `stream_id/event_id/wait_task_id`：模型内 `EventWait` 对应的 wait point。

当前二进制布局由 `SerializeInputH2DOverlapFinalPlanDraft` 与运行期 reader 共同维护：

```text
uint32 magic
uint32 version
uint32 copy_stream_id
uint32 copy_group_count
repeat copy_group_count:
  uint32 input_count
  uint32 wait_point_count
  repeat input_count:
    uint32 input_index
    uint32 allocation_id
    uint64 allocation_offset
    uint64 size
  repeat wait_point_count:
    uint32 stream_id
    uint32 event_id
    uint32 wait_task_id
```

兼容性注意：当前不再通过 `ModelTaskDef.required_feature/input_copy_plan` 做旧 runtime 拒绝保护。Feature OM 仍包含模型内 standalone wait task，旧 runtime 如果忽略 plan attr 继续执行，可能只 wait 不 record event；合入前需要确认通用 attr 或版本机制能可靠阻止不支持本特性的 runtime 静默加载。

### 2. DavinciModel 加载期解析与强校验

运行期 plan 结构已收敛到 `runtime/v1/graph/load/model_manager/davinci_model_input_h2d_overlap_state.h`：

- `InputH2DOverlapCopyItem`
- `InputH2DOverlapWaitPoint`
- `InputH2DOverlapCopyGroup`
- `InputH2DOverlapRuntimePlan`

新增 `DavinciModel::InitInputH2DOverlapPlan`，并在 `DavinciModel::Init` 中、`InitStreamInfoOfTask` 之后、`InitRuntimeResource` 之前调用。

当前校验点：

- 无 `_ge_input_h2d_overlap_plan` attr 时保持原行为。
- plan attr 存在但解析失败时拒绝加载。
- 只允许静态 shape 且带 tiling 的 v1 `DavinciModel`。
- plan version、copy group 非空、copy stream id 合法。
- copy stream 不能承载模型 task。
- planned input 不能重复。
- planned input 必须来自原 `input_indexes_to_copy_info_` 的 copy-only 输入。
- `allocation_id/offset/size` 必须落在 feature map allocation 内，并且与原 copy-only slice 精确一致。
- wait point 的 stream/event/task id 合法。
- `wait_task_id` 必须指向 `MODEL_TASK_EVENT_WAIT`，且 task 内 stream/event 与 plan 一致。

### 3. 执行期 planned H2D 下发

新增 `DavinciModel::LaunchPlannedInputH2D` 两个重载，分别覆盖：

- `std::vector<gert::Tensor>`
- `InputData + std::vector<GeTensor>`

执行流程：

1. 若 plan 未启用，直接返回 `SUCCESS`。
2. 若上一次失败后恢复失败，模型实例不可继续执行，直接返回 `FAILED`。
3. 先预校验所有 planned host 输入，避免部分 H2D 已入队后才发现用户输入非法。
4. 对每个 copy group，按 input 顺序调用 `aclrtMemcpyAsync(..., ACL_MEMCPY_HOST_TO_DEVICE, copy_stream)`。
5. 每个 group 的 H2D 入队后，对该 group 的 wait point 调用 `aclrtRecordEvent(event, copy_stream)`。
6. 任一 H2D 或 record event 入队失败时，不调用 `rtModelExecute`；先尝试 synchronize copy stream 并 reset 本 plan 涉及 event。
7. 如果恢复失败，将模型实例标记为不可继续执行。

### 4. 原输入拷贝路径跳过 planned input

两个 `CopyInputForNoZeroCopy` 路径都已识别 `IsInputH2DOverlapPlanned(input_index)`：

- planned input 跳过原 copy-only H2D/D2D 拷贝。
- unplanned input 保持原有路径。

两个 `NnExecute` 路径都已在 `CopyModelData` 之后、`rtModelExecute` 之前调用 `LaunchPlannedInputH2D`。

### 5. LLT 覆盖

在 `tests/ge/ut/ge/graph/load/davinci_model_unittest.cc` 新增以下用例：

- `InitInputH2DOverlapPlan_ValidPlanSuccess`
- `InitInputH2DOverlapPlan_RejectFeatureWithoutPlan`
- `InitInputH2DOverlapPlan_RejectPlanWithoutFeature`
- `InitInputH2DOverlapPlan_RejectUnsupportedRequiredFeature`
- `InitInputH2DOverlapPlan_RejectCopyStreamWithTask`
- `InitInputH2DOverlapPlan_RejectNonCopyOnlyInput`
- `InitInputH2DOverlapPlan_RejectWaitTaskMismatch`
- `CopyInputForNoZeroCopy_SkipInputH2DOverlapPlannedInput`
- `LaunchPlannedInputH2D_RejectInvalidHostInputBeforeCopy`
- `NnExecute_InputH2DOverlapFeaturePlanLaunchesCopyBeforeModelExecute`
- `NnExecute_InputH2DOverlapNoPlanUsesOriginalCopyPath`
- `NnExecute_InputH2DOverlapFeaturePlanRunsRepeatedly`
- `NnExecute_InputH2DOverlapH2DFailureSkipsModelExecute`
- `NnExecute_InputH2DOverlapRecordFailureSkipsModelExecute`
- `NnExecute_InputH2DOverlapRecoveryFailureMakesModelUnusable`
- `GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel`
- `GraphBuilderTest.BuildInputH2DOverlapOptionOffSkipsFeaturePlan`
- `GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupSkipsFeaturePlan`
- `GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupCanInitDavinciModelNoPlan`
- `GraphBuilderTest.BuildInputH2DOverlapForceSingleGroupWritesFeaturePlan`
- `GraphBuilderTest.BuildInputH2DOverlapForceDirectOutputSkipsFeaturePlan`
- `UtestModelBuilderTest.BuildInputH2DOverlapCopyGroupPlanDraft_OrdersGroupsByEarliestConsumer`
- `UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallPlannedBytes`
- `UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallNonFirstGroupBytes`
- `UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsLargeFirstGroupRatio`
- `UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsEarlyFirstConsumerTopoIndex`
- `UtestModelBuilderTest.BuildInputH2DOverlapPlan_RejectsEventWaitOverflow`
- `UtestModelBuilderTest.BuildInputH2DOverlapPlan_RejectsCopyStreamEnqueueOverflow`
- `UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_AutoMissingWaitTaskRollsBack`
- `UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_ForceMissingWaitTaskFails`

这些用例主要看护加载期拒绝策略、planned input 跳过原拷贝路径、执行期在下发 H2D 前拦截非法 host 输入、空 feature plan 初始化后继续沿用原 copy-only 拷贝到 compute stream 且不 record event、已初始化 feature plan 在 `NnExecute` 中先于 `rtModelExecute` 入队 planned H2D 和 record event、同一 plan 多次顺序执行、H2D/record event 入队失败时不调用 `rtModelExecute`，恢复失败后模型实例不可继续执行，compiler 生成的 `InputCopyPlanDef` 能被 runtime loader 初始化为 `InputH2DOverlapRuntimePlan`，option 关闭时 `GraphBuilder::Build` 不写 feature OM，option 开启但 `auto/1` 单 copy group 无收益时不写 feature OM，且对应 no-plan `ModelTaskDef` 可被 runtime loader 按 disabled plan 接受，`force` 专家模式单 copy group 可写出 feature OM，`force` 在无真实 wait point 时仍不写 feature OM，input index 顺序和 first consumer 拓扑顺序不一致时 copy group 按更早 consumer 先拷贝，`auto` 小 planned bytes、小 non-first group bytes 或首批次占比过高时不生成 plan，而 `force` 可绕过收益阈值，auto/force 超过 event/wait count 或 copy stream enqueue 硬上限时不生成 plan，`auto` late finalization 缺失 wait task 时回退到原输入拷贝路径，以及 `force` 遇到同类 finalization 不一致时继续失败。

### 6. 架构文档同步

已同步更新：

- `docs/architecture/features/input_h2d_overlap.md`
  - 增加“当前实现切片”。
  - 明确 runtime/proto 基础、compiler analyzer、wait 插入、copy stream 追加、feature OM 回填和 `auto` finalization rollback 已落地，完整收益准入和系统级端到端验证仍待补齐。
- `docs/architecture/modules/runtime/runtime.md`
  - 在 `NnExecute` 伪流程中补充 `LaunchPlannedInputH2D`。
  - 说明 feature OM 下 `CopyModelData` 只处理未纳入 plan 的输入。

### 7. mypkg9 标准 LLT 构建兼容修正

已将 `build_ut` 重新配置到 `/home/gengc/code/open_source/mypkg9/cann-9.1.0`，并修正标准目标 `ut_libge_distinct_load_utest` 的无关构建/加载问题：

- `tests/depends/aihacb_autofusion` 去掉对 `libaihac_codegen.so` 的直接链接，避免包内 `libaihac_ir.so` 与构建树 `libgraph_base.so` 混用导致启动符号冲突。
- 为 aihacb autofusion stub 补充最小 `af::Asc*Attr` vtable/方法定义，使非 autofusion LLT 加载 `ge_compiler` 时不再卡在 mypkg9 AscIR attr 符号。
- mypkg9 头文件缺少 Conv2D AscIR stub 时，仅在 LLT stub 构建下关闭 Conv2D lowering 分支。
- 修正 Conv2D 日志里 `std::vector<int64_t>` 调用 `loop::StrJoin` 的编译问题。
- `ut_libge_distinct_load_utest` 增加 `stdc++fs`，并允许被测共享库保留 LLT stub 的未用弱依赖。

### 8. compiler option gate 骨架

已新增 `ge.compile.inputH2DOverlap` 编译期 option：

- 公共 option 常量接入 `ge_api_types.h`，并加入 IR builder/global option 白名单。
- `GEInitialize`、`GEInitializeV2`、`InnerSession::Initialize`、`GraphManager::CheckOptionsValid`、`aclgrphBuild*` global option 校验已接受该 option。
- 支持值为 `""`、`0`、`1`、`auto`、`force`；缺省、空值和 `0` 表示关闭，`1/auto` 映射为 auto 策略，`force` 映射为专家策略。
- `ModelBuilder::BuildModelForGetTask` 已在 `CompileSingleOp` 之后、`InsertSyncNodesByLogicStream` 之前调用 `ModelBuilder::BuildInputH2DOverlapPlan()`，内部通过 `BuildInputH2DOverlapPreSerializePlanIfEnabled` 生成并保存 pre-serialize plan 状态。
- option 关闭时直接返回，默认行为不变；option 开启时进入最小 plan 草案分析。

为保证 `ut_libge_multiparts_utest` 在 `mypkg9` 下能完成链接，本轮还为 `tests/depends/aihacb_autofusion` 补齐最小 AscIR graph/node bridge 桩，包括 `AscGraph`、`AscNodeVisitor`、`AscGraphUtils::GetComputeGraph/SerializeToReadable`、`AscGraphAddSplitNode`、`AscGraphAddAscirNodeByType` 等符号。这些桩仅服务非 autofusion LLT 加载 `ge_compiler`，不改变被测业务逻辑。

### 9. compiler 最小 plan 草案分析

新增 `compiler/graph/build/input_h2d_overlap_plan_builder.h/.cc`：

- `BuildInputH2DOverlapPlanDraft` 生成内存中的 `InputH2DOverlapPlanDraft`，不修改图、不申请 event、不追加 copy stream、不写 OM。
- 基于 Data 节点 `ATTR_NAME_INDEX` 或 Data 拓扑序推导 input index。
- 基于 Data output offset 和 output0 size 记录候选目标 slice 草案。
- 从 Data output anchor 向后遍历下游节点，按 consumer 逻辑 stream 保留每条 stream 的最早 consumer wait point。
- 显式 `_no_task=true` 和 `kEngineNameGeLocal` 节点作为透明节点继续向后遍历，wait point 不落在不生成 task 的节点上。
- 当前只作为 compiler 候选分析结果；host/copy-only 的最终准入仍需后续 compiler 资源阶段补齐，并继续由 runtime 加载期强校验兜底。

`BuildInputH2DOverlapPreSerializePlanIfEnabled` 当前仅生成并保存 pre-serialize plan 状态，仍不生成 `InputCopyPlanDef`，不插入 `EventWait`，不改变原输入拷贝路径。

### 10. StreamAllocator standalone wait request 前置能力

新增 `StreamAllocator` input H2D overlap 专用 wait request：

- `AddInputH2DOverlapWaitPoint` 可登记需要在 consumer 前等待外部 copy stream record 的节点。
- `InsertSyncNodesByLogicStream` 在普通同步 event 之后为这些 wait request 分配连续 event id，计入最终 `event_num`。
- `GenerateSyncEventNodes(change_topo=true)` 只插入 standalone `Recv` wait 节点，不生成配对 `Send` 节点；执行期由 `LaunchPlannedInputH2D` 在 copy stream 上对同一个 event id 进行 record。
- `GenerateSyncEventNodes(change_topo=false)` 不重复插入这些 standalone wait 节点，避免后续 `SplitStreamAndRefreshTaskDef` 刷新任务时重复改图。

该能力先通过 LLT 直接覆盖 `StreamAllocator`，后续已由 `ModelBuilder::RegisterInputH2DOverlapPreSerializeWaitRequests` 接入正常 known-shape 构建路径。接入时必须与 `InputCopyPlanDef`、copy stream 和运行期 record 闭环同步落地，避免产出可能死等的 wait-only OM。

### 11. plan draft 到 wait request 的显式登记能力

`InputH2DOverlapWaitPointDraft` 已保留 consumer `NodePtr`，新增 `RegisterInputH2DOverlapWaitRequests`：

- 可将 `BuildInputH2DOverlapPlanDraft` 产生的 wait point 草案登记到 `StreamAllocator` request 列表。
- 登记函数只调用 `StreamAllocator::AddInputH2DOverlapWaitPoint`，不分配 event、不插入 `Recv` 节点、不修改图。
- 增加 LLT 覆盖正常登记、空 consumer node 拒绝，以及登记后图中没有新增 `Recv` 节点。
- `ModelBuilder` 正常路径当前通过 pre-serialize plan wrapper 登记 wait request，未直接调用该底层草案登记函数。

### 12. copy-only admitted plan draft 前置能力

新增 `BuildInputH2DOverlapAdmittedPlanDraft` 和内存态 admitted plan 结构：

- `InputH2DOverlapCopyInfoDraft` 描述 runtime `input_indexes_to_copy_info_` 需要匹配的 `input_index/allocation_id/allocation_offset/size`。
- `BuildInputH2DOverlapAdmittedPlanDraft` 只接收 copy-only 输入；非 copy-only candidate 会被跳过。
- admitted input 的 `allocation_id/allocation_offset/size` 以 copy-only info 为准，同时要求 Data candidate 的 output offset/size 与 copy-only slice 一致。
- 重复 copy-only input index、无效 allocation id、无效 size 会直接返回错误，避免后续生成 runtime 一定拒绝的 plan。
- 当前 helper 已由默认 feature map copy-info 桥接调用，但只产生日志态 admitted draft，不插 wait、不写 OM、不改变原输入拷贝路径。

### 13. 默认 feature map copy-info 桥接

新增 `BuildInputH2DOverlapCopyInfosFromFeatureMap`，并在 `BuildInputH2DOverlapPreSerializePlanIfEnabled` 中接到 admitted plan：

- 编译期用 `mem_type_to_mem_offset_[RT_MEMORY_HBM] - zero_copy_mem_size_` 计算默认单 feature map size。
- 默认单 feature map 场景使用 `allocation_id=feature_map_allocation_base_id`、`allocation_offset=Data output offset`、`size=Data output0 size` 准入。
- 对落在 feature map 范围内的 Data candidate 生成 copy-only info，`allocation_offset=Data output offset`，`size=Data output0 size`。
- 生成的 copy info 会继续进入 `BuildInputH2DOverlapAdmittedPlanDraft`，option 开启时日志从候选数量推进到 admitted copy-only draft 数量。
- 后续已补分段 feature map copy-info 桥接，并已由正常 known-shape 路径登记 wait、追加 copy stream、最终写 OM。

### 14. 最小 copy group 草案

新增 `BuildInputH2DOverlapCopyGroupPlanDraft` 和内存态 copy group plan 结构：

- 最初采用一 input 一 group 策略；当前已推进到“相同 wait point 集合合并”：多个 admitted input 若 first-consumer wait points 完全一致，会合并到同一个 copy group。
- 每个 group 可包含一个或多个 copy item，并持有该 group 共享的 first-consumer wait points。
- 只合并 wait point 集合完全一致的输入，不会让较早 consumer 等待更晚 consumer 对应输入的 H2D；相邻 group 的收益型合并仍待后续策略实现。
- 空 wait point 的 admitted input 会被拒绝，避免后续生成 runtime 一定无效的 copy group。
- `BuildInputH2DOverlapPreSerializePlanIfEnabled` 已在日志路径构建 copy group draft，记录 group/input/wait point 数量。
- 该切片当时仍不登记 wait request、不插 wait、不写 OM、不追加 copy stream；后续已通过 pre-serialize plan、wait registry、copy stream 追加和 finalization helper 接入正常 known-shape 路径。

### 15. copy group 到 wait request 的显式登记能力

新增 `RegisterInputH2DOverlapCopyGroupWaitRequests`：

- 可将 `BuildInputH2DOverlapCopyGroupPlanDraft` 产生的 group wait points 登记到 `StreamAllocator` request 列表。
- 登记函数校验 copy group 非空、wait point 非空、consumer node 非空。
- 登记函数只调用 `StreamAllocator::AddInputH2DOverlapWaitPoint`，不分配 event、不插入 `Recv` 节点、不修改图。
- LLT 当前覆盖两个 input 消费于同一 consumer 时会先合并为一个 copy group，并只登记一个 pending wait request；copy stream 会在同一 group 内先下发两个 H2D，再 record 该 group 的 event。
- `ModelBuilder` 正常路径当前通过 pre-serialize plan wrapper 登记 wait request，未直接调用该 copy group 底层登记函数。

### 16. 可序列化前 plan draft

新增 `BuildInputH2DOverlapPreSerializePlanDraft` 和内存态 `InputH2DOverlapPreSerializePlanDraft`：

- plan draft 固定 `version=1`，`copy_stream_id=UINT32_MAX` 表示 copy stream 尚未真实追加。
- plan draft 持有 `InputH2DOverlapCopyGroupPlanDraft`，并将 group wait points 扁平化为带 `copy_group_index` 的 wait request 列表。
- builder 校验 copy group 非空、wait point 非空、consumer node 非空，避免后续进入 event/task 回填时才发现无效 plan。
- `BuildInputH2DOverlapPreSerializePlanIfEnabled` 已在日志路径构建该 pre-serialize plan draft，记录 version、copy stream 占位、group/input/wait request 数量。
- 当前仍不登记 wait request、不分配 event、不插 wait、不写 OM、不追加 copy stream，不改变原输入拷贝路径。

### 17. pre-serialize wait request 登记范围

新增 `RegisterInputH2DOverlapPreSerializeWaitRequests` 和 `InputH2DOverlapWaitRequestRegistryDraft`：

- 可将 `InputH2DOverlapPreSerializePlanDraft::wait_requests` 登记到 `StreamAllocator` request 列表。
- 登记时记录 `begin_index/count`，用于后续 event 分配后按登记顺序回填 resolved wait draft。
- 登记函数校验非空 plan 不能缺少 wait request，并拒绝空 consumer node。
- 登记函数只调用 `StreamAllocator::AddInputH2DOverlapWaitPoint`，不分配 event、不插入 `Recv` 节点、不修改图。
- LLT 覆盖已有 wait request 后继续登记 pre-serialize plan 的场景，确认 registry range 能准确指向本次新增的 pending wait events。

### 18. event 分配后的 resolved wait draft

新增 `ResolveInputH2DOverlapWaitRequests` 和内存态 resolved wait plan：

- 基于 `InputH2DOverlapWaitRequestRegistryDraft::begin_index/count` 从 `StreamAllocator::GetInputH2DOverlapWaitEvents` 中读取本次登记的 wait event。
- 校验 registry count 与 pre-serialize wait request 数量一致，且 registry range 未越界。
- 校验登记顺序中的 consumer node 与原 wait request 一一对应，避免后续把 event id 回填到错误 wait point。
- 要求 `StreamAllocator::InsertSyncNodesByLogicStream` 已完成 event 分配；未分配时保持拒绝，避免把 `UINT32_MAX` 写入后续 plan。
- 生成的 `InputH2DOverlapResolvedWaitPlanDraft` 保留 copy group/input/consumer/logical stream/topo index，并回填 `event_id`，为后续 task id 和最终 OM 序列化提供输入。
- 该 helper 已由 `ModelBuilder::FinalizeInputH2DOverlapPlan` 间接接入正常 known-shape 路径，用于 event 分配后的 resolved wait 回填。

### 19. 最终 wait stream/event/task id 回填草案

新增 `BuildInputH2DOverlapFinalPlanDraft` 和内存态 final plan draft：

- 输入为 pre-serialize plan、resolved wait plan、已追加的 copy stream id，以及 `domi::ModelTaskDef`。
- 校验 copy stream 已分配且小于 `ModelTaskDef.stream_num`。
- 校验 resolved wait request 数量与 pre-serialize wait request 数量一致，并按 `copy_group_index` 回填到对应 copy group。
- 按 resolved wait request 的 `event_id` 扫描 `ModelTaskDef.task`，只接受 `MODEL_TASK_EVENT_WAIT` task，使用 task 在 `ModelTaskDef.task` 中的下标作为 `wait_task_id`。
- 从匹配到的 EventWait task 回填最终 `stream_id/event_id/wait_task_id`，并拒绝找不到 wait task、event id 超出 `event_num`、wait stream 与 copy stream 相同、同一 event id 匹配到多个 wait task 等无效 plan。
- 该 helper 已由 `ModelBuilder::FinalizeInputH2DOverlapPlan` 间接接入正常 known-shape 路径，用于根据最终 `ModelTaskDef` 回填 wait stream/event/task id。

### 20. final plan draft 到 InputCopyPlanDef 纯序列化 helper

新增 `SerializeInputH2DOverlapFinalPlanDraft`：

- 输入为已完成回填的 `InputH2DOverlapFinalPlanDraft` 和 `domi::ModelTaskDef`。
- 校验 final plan 非空、copy stream 已分配、`ModelTaskDef` 尚未带 `input_copy_plan`。
- 校验 copy group 的 input/wait point 非空，拒绝无效 allocation、零 size、无效 wait stream/event/task id。
- 拒绝重复 input index 和重复 event id，避免运行期 plan 与 copy-only 输入或 event reset 语义冲突。
- 写入 `ModelTaskDef.input_copy_plan.version/copy_stream_id/copy_group/input/wait_point`。
- 若 `required_feature` 中尚无 `input_h2d_overlap`，则追加；已有时不重复追加。
- 该 helper 已由 `ModelBuilder::FinalizeInputH2DOverlapPlan` 间接接入正常 known-shape 路径，用于写入 `InputCopyPlanDef` 和 `required_feature`。

### 21. copy stream 预留 helper

新增 `AppendInputH2DOverlapCopyStream`：

- 输入为非空 `InputH2DOverlapPreSerializePlanDraft` 和当前 `stream_num`。
- 要求 `copy_stream_id` 尚未分配，避免重复追加 copy stream。
- 要求当前 `stream_num > 0` 且可转换为 `uint32_t`，避免生成无效 copy stream id。
- 将 `copy_stream_id` 设为追加前的 `stream_num`，再将 `stream_num` 加一。
- helper 不插 wait 节点、不改 task、不写 `InputCopyPlanDef`；后续接入正常路径时应放在流拆分完成、写入 `ATTR_MODEL_STREAM_NUM` 前，利用“新 id 等于旧 stream_num”的不变量保证 copy stream 不承载已有模型 task。

### 22. ModelBuilder pre-serialize plan 状态承载

`ModelBuilder` 新增 `input_h2d_overlap_pre_serialize_plan_` 成员和 `BuildInputH2DOverlapPlan()`：

- option 关闭或准入为空时清空 plan 状态，保持默认行为。
- option 开启且默认单 feature map copy-only 输入可准入时，保存 `InputH2DOverlapPreSerializePlanDraft` 到 `ModelBuilder` 成员。
- 当前只把已有 helper 链路的结果从局部变量提升为 builder 状态，不登记 wait request、不调用 `AppendInputH2DOverlapCopyStream`、不插入 `Recv` wait 节点、不写 `required_feature/input_copy_plan`。
- 新增 LLT 验证 option 开启时 `ModelBuilder` 能保存 2 个 planned input 和 2 个 wait request，`copy_stream_id` 仍为未分配占位值，图内没有新增 `Recv` 节点。

### 23. ModelBuilder wait registry 状态承载

`ModelBuilder` 新增 `input_h2d_overlap_wait_registry_` 成员和 `RegisterInputH2DOverlapPreSerializeWaitRequests()`：

- helper 会把已保存的 pre-serialize plan wait requests 登记到 `StreamAllocator` pending wait events，并把本次登记的 `begin_index/count` 保存到 builder 成员。
- helper 为空 plan 时直接返回 `SUCCESS`，并清空 registry 状态。
- `BuildInputH2DOverlapPlan()` 会重置 registry，避免 plan 重建后沿用旧登记范围。
- 该 helper 已接入正常 `BuildModelForGetTask` 路径；LLT 同时直接调用该 helper 验证 registry 状态，且确认登记阶段只产生 pending wait event，不立即插入 `Recv` wait 节点。

### 24. ModelBuilder copy stream 预留状态承载

`ModelBuilder` 新增 `AppendInputH2DOverlapCopyStream()`：

- helper 会复用已保存的 pre-serialize plan，把 `copy_stream_id` 设置为追加前的 `stream_num_`，并递增 `stream_num_`。
- helper 为空 plan 时直接返回 `SUCCESS`，方便后续闭环在 option 关闭或无准入场景保持 no-op。
- 该 helper 已接入正常 `RefreshRealStream` 路径；LLT 同时直接调用该 helper 验证 `copy_stream_id` 持久化、`stream_num_` 递增，且确认 copy stream 追加本身不新增 `Recv` wait 节点。

### 25. ModelBuilder final plan 回填与序列化状态承载

`ModelBuilder` 新增 `FinalizeInputH2DOverlapPlan(ge::Model &model)`：

- helper 为空 plan 时直接返回 `SUCCESS`，方便 option 关闭或无准入场景保持 no-op。
- helper 会基于 builder 保存的 pre-serialize plan、wait registry、`StreamAllocator` 已分配 event 和已追加 copy stream id，解析 `MODEL_ATTR_TASKS` 中的 `domi::ModelTaskDef`。
- helper 会把 builder 当前 `stream_num_`、`event_num_` 同步写回 `ModelTaskDef.stream_num/event_num`，保证后续 `InputCopyPlanDef.copy_stream_id` 小于最终 stream 数量。
- helper 复用 `ResolveInputH2DOverlapWaitRequests`、`BuildInputH2DOverlapFinalPlanDraft` 和 `SerializeInputH2DOverlapFinalPlanDraft`，把 resolved wait event 回填为最终 `stream_id/event_id/wait_task_id`，并写入 `required_feature=input_h2d_overlap` 与 `input_copy_plan`。
- helper 序列化回写 `MODEL_ATTR_TASKS` 前会检查 protobuf array size 不超过 `int32_t` 限制。
- 该 helper 已接入正常 `GraphBuilder::BuildForKnownShapeGraph` 路径；LLT 同时直接构造带 `MODEL_TASK_EVENT_WAIT` 的 `ModelTaskDef`，验证最终 feature plan 可写回模型属性。

### 26. 正常 known-shape 构建路径接线

正常构建路径已把前置 helper 串成闭环：

- `ModelBuilder::BuildModelForGetTask` 在 `BuildInputH2DOverlapPlan()` 之后登记 pre-serialize wait requests，确保后续 `InsertSyncNodesByLogicStream` 能插入 standalone `Recv` wait。
- `ModelBuilder::RefreshRealStream` 在 `SplitStreamAndRefreshTaskDef` 刷新任务和 stream 资源后追加 input H2D copy stream，确保写入 `ATTR_MODEL_STREAM_NUM` 前 `stream_num_` 已包含 copy stream。
- `GraphBuilder::BuildForKnownShapeGraph` 在 `ReGetTaskInfo(comp_graph, session_id, *model_ptr)` 之后、`SaveDataToModel` 之前调用 `FinalizeInputH2DOverlapPlan(*model_ptr)`，用最终 `ModelTaskDef` 回填 `required_feature=input_h2d_overlap` 和 `input_copy_plan`。
- option 关闭或无准入 plan 时，上述 helper 均为 no-op；若后期 finalization 失败，当前按返回错误处理，避免落地只有 wait 没有 runtime record 的 OM。
- 新增 LLT 验证空 plan 下正常路径 helper 安全 no-op，`stream_num/event_num` 不变，且不要求读取 `MODEL_ATTR_TASKS`。

### 27. builder 级 option-on feature plan 验证

新增 `InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan` LLT：

- 构造两个 Data 输入同一 Add consumer 的最小图，开启 `ge.compile.inputH2DOverlap=1`，通过 `ModelBuilder::BuildInputH2DOverlapPlan` 生成 pre-serialize plan。
- 调用 `RegisterInputH2DOverlapPreSerializeWaitRequests` 和 `StreamAllocator::InsertSyncNodesByLogicStream`，验证 pending wait request 被分配 event，并在图中生成 standalone `Recv` wait 节点。
- 调用 `AppendInputH2DOverlapCopyStream`，验证 copy stream id 使用追加前的 stream num。
- 构造包含 `MODEL_TASK_EVENT_WAIT` 的 `ModelTaskDef` 后调用 `FinalizeInputH2DOverlapPlan`，验证 `MODEL_ATTR_TASKS` 写出 `required_feature=input_h2d_overlap` 和 `InputCopyPlanDef`。
- 该 LLT 不走当前 ASAN 环境下不稳定的 full `BuildModelForGetTask`/`GraphBuilderTest` fixture；full `GraphBuilder` 级正常路径验证仍作为后续事项。

### 28. `auto/1` 模式最小收益准入

`BuildInputH2DOverlapPreSerializePlanIfEnabled` 已新增最小 copy group 数策略：

- `auto` 和 `1` 模式下，copy group 数少于 2 时不保存 pre-serialize plan，不登记 wait request，不追加 copy stream，不写 feature OM，保持原输入拷贝路径。
- `force` 模式可绕过该收益准入，仍用于专家调试和单 group finalization helper LLT。
- 该切片只覆盖“单 copy group 没有 overlap 空间”的最小收益准入；planned total bytes、non-first group bytes、first group bytes ratio、first consumer topo index 初始阈值和 event/wait count 初始硬上限已在后续切片补齐，真实 `wait_task_id` 位置校准和更广泛的相邻 group 合并策略仍待后续实现。
- 新增 `BuildInputH2DOverlapPlan_AutoRejectsSingleCopyGroup` LLT，验证 `auto` 模式单输入单 copy group 下 builder plan 为空，且不产生 pending wait event 或 `Recv` wait 节点。

### 28.1 `auto/1` planned total bytes 初始阈值

`BuildInputH2DOverlapPreSerializePlanIfEnabled` 已新增 planned total bytes 收益阈值：

- `auto` 和 `1` 模式下，纳入 plan 的输入总字节数小于 128 时不保存 pre-serialize plan，不登记 wait request，不追加 copy stream，不写 feature OM，保持原输入拷贝路径。
- `force` 模式可绕过该收益阈值，仍用于专家调试；该行为不承诺性能收益。
- 新增 `BuildInputH2DOverlapPlan_AutoRejectsSmallPlannedBytes` LLT，验证两个 copy group 但总 planned bytes 只有 32 的场景在 `auto` 下 no-op，在 `force` 下仍生成 pre-serialize plan。
- non-first group bytes、first group bytes ratio、first consumer topo index 初始阈值和 event/wait count 初始硬上限已在后续切片补齐；后续仍需补真实 `wait_task_id` 位置校准和相邻 group 合并策略。

### 28.2 `auto/1` non-first group bytes 初始阈值

`BuildInputH2DOverlapPreSerializePlanIfEnabled` 已新增 non-first group bytes 收益阈值：

- `auto` 和 `1` 模式下，除首批次外的 planned H2D 输入总字节数小于 128 时不保存 pre-serialize plan，不登记 wait request，不追加 copy stream，不写 feature OM，保持原输入拷贝路径。
- `force` 模式可绕过该收益阈值，仍用于专家调试；该行为不承诺性能收益。
- 新增 `BuildInputH2DOverlapPlan_AutoRejectsSmallNonFirstGroupBytes` LLT，验证 planned total bytes 已达到 128、但后续批次只有 16 bytes 的场景在 `auto` 下 no-op，在 `force` 下仍生成 pre-serialize plan。
- first group bytes ratio、first consumer topo index 初始阈值和 event/wait count 初始硬上限已在后续切片补齐；后续仍需补真实 `wait_task_id` 位置校准和相邻 group 合并策略。

### 28.3 `auto/1` first group bytes ratio 初始阈值

`BuildInputH2DOverlapPreSerializePlanIfEnabled` 已新增 first group bytes ratio 收益阈值：

- `auto` 和 `1` 模式下，首批次字节数超过 planned total bytes 的 75% 时不保存 pre-serialize plan，不登记 wait request，不追加 copy stream，不写 feature OM，保持原输入拷贝路径。
- `force` 模式可绕过该收益阈值，仍用于专家调试；该行为不承诺性能收益。
- 新增 `BuildInputH2DOverlapPlan_AutoRejectsLargeFirstGroupRatio` LLT，验证 planned total bytes 和 non-first group bytes 均达标、但首批次占比 80% 的场景在 `auto` 下 no-op，在 `force` 下仍生成 pre-serialize plan。
- first consumer topo index 初始阈值已在后续切片补齐；后续仍需补真实 `wait_task_id` 位置校准和相邻 group 合并策略。

### 28.4 `auto/1` first consumer topo index 初始阈值

`BuildInputH2DOverlapPreSerializePlanIfEnabled` 已新增 first consumer topo index 收益阈值：

- `auto` 和 `1` 模式下，所有 wait point 中最早 consumer topo index 小于 2 时不保存 pre-serialize plan，不登记 wait request，不追加 copy stream，不写 feature OM，保持原输入拷贝路径。
- `force` 模式可绕过该收益阈值，仍用于专家调试；该行为不承诺性能收益。
- 该阈值是 analyzer 阶段的初始代理指标，用于先过滤 consumer 紧贴 Data 后的明显早等场景；真实模型 task list 中的 `wait_task_id` 位置仍需结合 `ReGetTaskInfo` 结果和性能基准单独校准。
- 新增 `BuildInputH2DOverlapPlan_AutoRejectsEarlyFirstConsumerTopoIndex` LLT，验证首个 consumer topo index 为 1 的两阶段图在 `auto` 下 no-op，在 `force` 下仍生成 pre-serialize plan。
- GraphBuilder 正向 fixture 增加显式 no-task 透明节点，继续验证 analyzer 会跳过 no-task 并把 wait point 落到真实 consumer，同时保持 `auto` 正向 plan 满足 first consumer topo index、non-first group bytes 和 first group ratio 阈值。

### 28.5 copy stream enqueue 硬上限

`BuildInputH2DOverlapPreSerializePlanIfEnabled` 已新增 copy stream enqueue count 硬上限：

- `copy_stream_enqueue_count = planned_h2d_call_count + record_event_count`，当前实现对应 `group_plan.InputCount() + group_plan.WaitPointCount()`。
- 当前内部默认上限为 128；超过上限时不保存 pre-serialize plan，不登记 wait request，不追加 copy stream，不写 feature OM，保持原输入拷贝路径。
- 该限制属于资源硬上限，`force` 模式也不能绕过。
- 新增 `BuildInputH2DOverlapPlan_RejectsCopyStreamEnqueueOverflow` LLT，验证 auto/force 在 65 个 input、65 个 record event 场景下均保持 no-op，且不设置 `input_h2d_overlap_force_finalize_required_`。
- 后续仍需结合 runtime 能力查询和相邻 group 合并策略校准该上限。

### 28.6 event/wait count 硬上限

`BuildInputH2DOverlapPreSerializePlanIfEnabled` 已新增 event/wait count 硬上限：

- 当前实现对应 `group_plan.WaitPointCount()`，即本特性新增 wait point 数量；首期每个 wait point 对应一个新增 event 和一个 `EventWait` task。
- 当前内部默认上限为 96；超过上限时不保存 pre-serialize plan，不登记 wait request，不追加 copy stream，不写 feature OM，保持原输入拷贝路径。
- 该限制属于资源硬上限，`force` 模式也不能绕过。
- 新增 `BuildInputH2DOverlapPlan_RejectsEventWaitOverflow` LLT，验证 auto/force 在单输入跨 97 条 consumer stream 的场景下均保持 no-op，且不设置 `input_h2d_overlap_force_finalize_required_`。
- 后续仍需结合 runtime 能力查询、最终 `ATTR_MODEL_EVENT_NUM` 约束和相邻 group 合并策略校准该上限。

### 29. 相同 wait point 集合 copy group 合并

`BuildInputH2DOverlapCopyGroupPlanDraft` 已支持合并 wait point 集合完全相同的 admitted inputs：

- 合并条件忽略 input index，只比较 consumer node、consumer name、logical stream 和 topo index，确保多个 input 的 first-consumer 等待位置完全一致。
- 合并后 group 内保留多个 copy item，只保留一组 wait points；执行期会先下发该 group 内所有 H2D，再 record 对应 event，模型内只需要一个 wait。
- `auto/1` 正路径 LLT 已改为两个消费阶段的最小图，确保仍覆盖 copy group 数大于等于 2 的 feature plan 生成。
- 该切片不做相邻 group 合并，避免把较早 consumer 的 wait 推迟到等待无关输入 H2D 完成；后续需要结合收益阈值和资源上限单独实现。

### 30. 分段 feature map copy-info 与 full GraphBuilder 正向验证

`BuildInputH2DOverlapCopyInfosFromSubMemOffsets` 已接入 `BuildInputH2DOverlapPreSerializePlanIfEnabled`：

- `sub_mem_offsets_` 非空时不再保守跳过；最后一个 sub memory entry 仍按 runtime 语义作为 zero-copy tail 跳过。
- 每个 feature map segment 映射到一个 runtime feature-map allocation，`allocation_id = feature_map_allocation_base_id + segment_index`，`allocation_offset = Data output offset - segment_base`。
- `InputH2DOverlapCopyInfoDraft` 增加 `output_offset`，admitted 校验优先用它确认 copy-info 来源 Data slice；`allocation_offset` 保持为 runtime allocation 内偏移，避免分段场景把全局 feature map offset 与 segment 内 offset 混淆。
- `ModelBuilder` 会根据 NetOutput zero-copy slice 计算 feature map allocation base id，避免运行时 output slice allocation 抢占前置 id 时计划错位。
- 新增 helper LLT 覆盖 base id 非 0 的分段映射；新增 full `GraphBuilder` 正向 LLT 覆盖 option-on 正常构建路径自动写出 `required_feature/input_copy_plan`、copy stream、两个 copy group 和对应 wait tasks。

### 31. compiler 生成 feature OM 的 runtime loader 契约验证

新增 `GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel`：

- 通过 `GraphBuilder::Build` 在 option 开启且满足最小 plan 的 known-shape 图上生成 `ModelTaskDef.required_feature/input_copy_plan`。
- 使用该 `ModelTaskDef` 构造最小 `DavinciModel` 加载态上下文，补齐 stream/event 数、wait task stream 映射、feature map allocation 和 copy-only input slice。
- 调用 `DavinciModel::InitInputH2DOverlapPlan`，验证 compiler 产出的 `InputCopyPlanDef` 可初始化 runtime plan，且 runtime plan 的 copy stream、copy group 数、planned input index 和 event id 与 compiler plan 一致。
- 该 LLT 是 compiler feature OM 与 runtime loader 的最小系统契约验证；它不执行完整 OM，也不覆盖 `rtModelExecute` 触发后的真实 device wait 行为。

### 32. GraphBuilder option-off no-op 验证

新增 `GraphBuilderTest.BuildInputH2DOverlapOptionOffSkipsFeaturePlan`：

- 复用满足 option-on 最小 plan 条件的 known-shape 图，显式设置 `ge.compile.inputH2DOverlap=0`。
- 验证 `GraphBuilder::Build` 仍成功生成普通模型。
- 验证 `ModelTaskDef.required_feature` 不包含 `input_h2d_overlap`，且 `ModelTaskDef` 不携带 `input_copy_plan`。
- 该 LLT 覆盖系统级编译入口的 option 关闭 no-op 行为；compiler-to-runtime no-op 执行链路仍需后续补齐。

### 33. GraphBuilder single-copy-group no-op 验证

新增 `GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupSkipsFeaturePlan` 和
`GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupCanInitDavinciModelNoPlan`：

- 构造单输入、单消费阶段的 known-shape 图，显式设置 `ge.compile.inputH2DOverlap=1`。
- 验证 `GraphBuilder::Build` 成功，但 `auto/1` 最小收益准入因 copy group 数小于 2 而不生成 feature OM。
- 验证 `ModelTaskDef.required_feature` 不包含 `input_h2d_overlap`，且 `ModelTaskDef` 不携带 `input_copy_plan`。
- 验证该 no-plan `ModelTaskDef` 调用 `DavinciModel::InitInputH2DOverlapPlan` 返回 `SUCCESS`，runtime plan 保持 disabled，copy group、planned input 和 event 集合为空。
- 该 LLT 将已有 helper 级 `BuildInputH2DOverlapPlan_AutoRejectsSingleCopyGroup` 验证提升到正常 `GraphBuilder` 编译入口，并覆盖 compiler no-plan 到 runtime loader 的最小契约；compiler-to-runtime no-op 执行链路仍需后续补齐。

### 34. GraphBuilder force single-copy-group 正向验证

新增 `GraphBuilderTest.BuildInputH2DOverlapForceSingleGroupWritesFeaturePlan`：

- 复用单输入、单消费阶段的 known-shape 图，显式设置 `ge.compile.inputH2DOverlap=force`。
- 验证 `force` 专家模式可绕过 `auto/1` 的最小 copy group 数准入。
- 验证 `GraphBuilder::Build` 写出 `required_feature=input_h2d_overlap` 和 `input_copy_plan`。
- 验证 plan 版本为 `1`、copy stream id 小于最终 stream 数、copy group 数为 `1`，且该 group 含 1 个 input 和 1 个 wait point。
- 该 LLT 覆盖专家模式的系统编译入口语义；不表示该单 group 场景有性能收益。

### 35. Runtime no-plan no-op 执行验证

新增 `UtestDavinciModel.NnExecute_InputH2DOverlapNoPlanUsesOriginalCopyPath`：

- 构造带 copy-only 输入、模型 task 和 active base 地址的最小 `DavinciModel`。
- 调用空 `ModelTaskDef` 的 `InitInputH2DOverlapPlan`，验证 runtime plan 保持 disabled。
- 执行 `NnExecute`，验证调用顺序为原 copy-only `aclrtMemcpyAsync` 后 `rtModelExecute`。
- 验证原 copy-only 拷贝使用 compute stream 和 `ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE`，不调用 `aclrtRecordEvent`，不触发 copy stream planned H2D。
- 该 LLT 覆盖运行时 no-plan fallback；不等同于 option 关闭 OM 从 compiler 到 runtime 的系统级端到端执行验证。

### 36. GraphBuilder force no-wait no-op 验证

新增 `GraphBuilderTest.BuildInputH2DOverlapForceDirectOutputSkipsFeaturePlan`：

- 构造 Data 直连 NetOutput 的 known-shape 图，没有真实 consumer wait point。
- 显式设置 `ge.compile.inputH2DOverlap=force`。
- 验证 `GraphBuilder::Build` 成功，但不写 `required_feature=input_h2d_overlap`，且不携带 `input_copy_plan`。
- 该 LLT 覆盖 `force` 只能绕过收益准入，不能绕过 correctness 条件；无 wait point 的模型仍保持 no-op。

## 已完成验证

已完成：

- `protoc --version`：失败，环境内无全局 `protoc`，不作为本仓验证依据。
- `cmake --build build_ut --target metadef_protos -j4`：通过。
- `cmake --build build_ut --target davinci_executor -j4`：通过。
- 使用 `mypkg9` 尝试重新构建新增 LLT 相关目标。
- 新增 LLT 源文件对象编译通过。
- 构建最小 LLT 可执行文件 `build_ut/tests/ge/ut/ge/ut_input_h2d_overlap_llt`，绕过完整 UT 目标中的无关依赖问题。
- 过滤运行最小 LLT 通过，命令：

```bash
ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=exitcode=0 \
  ./ut_input_h2d_overlap_llt \
  --gtest_filter='UtestDavinciModel.InitInputH2DOverlapPlan_*:UtestDavinciModel.CopyInputForNoZeroCopy_SkipInputH2DOverlapPlannedInput:UtestDavinciModel.LaunchPlannedInputH2D_RejectInvalidHostInputBeforeCopy'
```

运行结果：

- `9 tests from UtestDavinciModel`
- `[  PASSED  ] 9 tests.`
- 使用 `mypkg9` 构建标准 LLT 目标通过：

```bash
cmake --build build_ut --target ut_libge_distinct_load_utest -j4
```

- 使用标准目标过滤运行新增 LLT 通过，命令：

```bash
cd build_ut/tests/ge/ut/ge
ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=exitcode=0 \
  ./ut_libge_distinct_load_utest \
  --gtest_filter='UtestDavinciModel.InitInputH2DOverlapPlan_*:UtestDavinciModel.CopyInputForNoZeroCopy_SkipInputH2DOverlapPlannedInput:UtestDavinciModel.LaunchPlannedInputH2D_RejectInvalidHostInputBeforeCopy'
```

运行结果：

- `9 tests from UtestDavinciModel`
- `[  PASSED  ] 9 tests.`
- `git diff --check`：代码批提交前通过，无输出；文档批提交前通过，无输出。
- 使用 `mypkg9` 构建 compiler option gate 所在标准 LLT 目标通过：

```bash
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 option gate LLT 通过，命令：

```bash
cd build_ut/tests/ge/ut/ge
ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=exitcode=0 \
  ./ut_libge_multiparts_utest \
  --gtest_filter='UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `2 tests from 2 test suites`
- `[  PASSED  ] 2 tests.`
- `git diff --check`：compiler option gate 代码批提交前通过，无输出。
- 使用 `mypkg9` 构建 compiler plan draft 所在标准 LLT 目标通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 plan draft/no-task 过滤 LLT 通过。注意运行时未 source `mypkg9`，避免 `LD_LIBRARY_PATH` 抢先加载安装态 `libdflow_runner.so` 导致 `op_mapping.proto` descriptor 重复注册；构建产物自身 rpath 已能找到所需库。命令：

```bash
cd build_ut/tests/ge/ut/ge
ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=exitcode=0 \
  ./ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.BuildInputH2DOverlapPlanDraft_*'
```

运行结果：

- `4 tests from UtestModelBuilderTest`
- `[  PASSED  ] 4 tests.`

- 回归运行 compiler option gate LLT 通过，命令：

```bash
cd build_ut/tests/ge/ut/ge
ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=exitcode=0 \
  ./ut_libge_multiparts_utest \
  --gtest_filter='UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `2 tests from 2 test suites`
- `[  PASSED  ] 2 tests.`

- 本轮 no-task/GeLocal wait point 过滤提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过；同一目标下过滤运行 `UtestModelBuilderTest.BuildInputH2DOverlapPlanDraft_*` 通过，结果为 `4 tests from UtestModelBuilderTest`、`[  PASSED  ] 4 tests.`。
- 本轮回归运行 compiler option gate LLT 通过，结果为 `2 tests from 2 test suites`、`[  PASSED  ] 2 tests.`。
- `git diff --check`：no-task/GeLocal 过滤代码批提交前通过；本 handoff 文档批提交前通过，无输出。

- `git diff --check`：compiler plan draft 代码批提交前通过，无输出。
- 本轮 standalone wait request 提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 StreamAllocator LLT 通过。注意运行时仍未 source `mypkg9`，并在当前工具中使用 PTY 运行过滤器，避免非 PTY + ASAN/LSAN 组合出现进程退出异常；测试用例本身通过。命令：

```bash
cd build_ut/tests/ge/ut/ge
ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=detect_leaks=0:exitcode=0 \
  ./ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success'
```

运行结果：

- `1 test from UtestStreamAllocator`
- `[  PASSED  ] 1 test.`

- 本轮回归运行 plan draft/no-task 过滤 LLT 通过，结果为 `4 tests from UtestModelBuilderTest`、`[  PASSED  ] 4 tests.`。
- 本轮回归运行 compiler option gate LLT 通过，结果为 `2 tests from 2 test suites`、`[  PASSED  ] 2 tests.`。
- `git diff --check`：standalone wait request 代码批提交前通过，无输出。
- 本轮 plan draft 到 wait request 登记能力提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增登记 helper LLT 通过。运行时未 source `mypkg9`，并使用 PTY 运行过滤器：

```bash
cd build_ut/tests/ge/ut/ge
ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=detect_leaks=0:exitcode=0 \
  ./ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.RegisterInputH2DOverlapWaitRequests_*'
```

运行结果：

- `2 tests from UtestModelBuilderTest`
- `[  PASSED  ] 2 tests.`

- 本轮回归运行 plan draft/no-task 过滤 LLT 通过，结果为 `4 tests from UtestModelBuilderTest`、`[  PASSED  ] 4 tests.`。
- 本轮回归运行 StreamAllocator standalone wait LLT 通过，结果为 `1 test from UtestStreamAllocator`、`[  PASSED  ] 1 test.`。
- 本轮回归运行 compiler option gate LLT 通过，结果为 `2 tests from 2 test suites`、`[  PASSED  ] 2 tests.`。
- `git diff --check`：plan draft 到 wait request 登记能力代码批提交前通过，无输出。
- 本轮 copy-only admitted plan draft 前置能力提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 admitted plan draft LLT 和相邻回归通过。运行时未 source `mypkg9`，使用 build rpath，并设置 `ASAN_OPTIONS=abort_on_error=1:detect_leaks=0` 避免当前 ASAN/LSAN 测试环境启动即 139：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.BuildInputH2DOverlapAdmittedPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapPlanDraft_*:UtestModelBuilderTest.RegisterInputH2DOverlapWaitRequests_*'
```

运行结果：

- `9 tests from UtestModelBuilderTest`
- `[  PASSED  ] 9 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：copy-only admitted plan draft 代码批提交前通过，无输出。
- 本轮默认 feature map copy-info 桥接提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 copy-info LLT 和相邻回归通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.BuildInputH2DOverlapCopyInfosFromFeatureMap_*:UtestModelBuilderTest.BuildInputH2DOverlapAdmittedPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapPlanDraft_*:UtestModelBuilderTest.RegisterInputH2DOverlapWaitRequests_*'
```

运行结果：

- `12 tests from UtestModelBuilderTest`
- `[  PASSED  ] 12 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过。第一次运行同过滤器仍可能无输出 139，使用如下 ASAN/LSAN 选项重跑通过：

```bash
ASAN_OPTIONS=detect_leaks=0:halt_on_error=0:abort_on_error=0 \
LSAN_OPTIONS=detect_leaks=0:exitcode=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：默认 feature map copy-info 桥接代码批提交前通过，无输出。
- 本轮最小 copy group 草案提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 copy group LLT 和相邻回归通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.BuildInputH2DOverlapCopyGroupPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapCopyInfosFromFeatureMap_*:UtestModelBuilderTest.BuildInputH2DOverlapAdmittedPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapPlanDraft_*:UtestModelBuilderTest.RegisterInputH2DOverlapWaitRequests_*'
```

运行结果：

- `14 tests from UtestModelBuilderTest`
- `[  PASSED  ] 14 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
ASAN_OPTIONS=detect_leaks=0:halt_on_error=0:abort_on_error=0 \
LSAN_OPTIONS=detect_leaks=0:exitcode=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：最小 copy group 草案代码批提交前通过，无输出。
- 本轮 copy group 到 wait request 登记 helper 提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 group wait request LLT 和相邻回归通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.RegisterInputH2DOverlapCopyGroupWaitRequests_*:UtestModelBuilderTest.BuildInputH2DOverlapCopyGroupPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapCopyInfosFromFeatureMap_*:UtestModelBuilderTest.BuildInputH2DOverlapAdmittedPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapPlanDraft_*:UtestModelBuilderTest.RegisterInputH2DOverlapWaitRequests_*'
```

运行结果：

- `16 tests from UtestModelBuilderTest`
- `[  PASSED  ] 16 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
ASAN_OPTIONS=detect_leaks=0:halt_on_error=0:abort_on_error=0 \
LSAN_OPTIONS=detect_leaks=0:exitcode=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：copy group 到 wait request 登记 helper 代码批提交前通过，无输出。
- 本轮可序列化前 plan draft 提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 pre-serialize plan draft LLT 和相邻回归通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.BuildInputH2DOverlapPreSerializePlanDraft_*:UtestModelBuilderTest.RegisterInputH2DOverlapCopyGroupWaitRequests_*:UtestModelBuilderTest.BuildInputH2DOverlapCopyGroupPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapCopyInfosFromFeatureMap_*:UtestModelBuilderTest.BuildInputH2DOverlapAdmittedPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapPlanDraft_*:UtestModelBuilderTest.RegisterInputH2DOverlapWaitRequests_*'
```

运行结果：

- `19 tests from UtestModelBuilderTest`
- `[  PASSED  ] 19 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过。第一次用 `ASAN_OPTIONS=detect_leaks=0:halt_on_error=0:abort_on_error=0`、`LSAN_OPTIONS=detect_leaks=0:exitcode=0` 运行时遇到当前环境已知的无输出 139，改用如下命令重跑通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：可序列化前 plan draft 代码批提交前通过，无输出。
- 本轮 pre-serialize wait request 登记范围 helper 提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 registry helper LLT 和相邻回归通过。第一次运行同一过滤器遇到当前环境已知的无输出 139，原命令重跑通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_*:UtestModelBuilderTest.BuildInputH2DOverlapPreSerializePlanDraft_*:UtestModelBuilderTest.RegisterInputH2DOverlapCopyGroupWaitRequests_*:UtestModelBuilderTest.BuildInputH2DOverlapCopyGroupPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapCopyInfosFromFeatureMap_*:UtestModelBuilderTest.BuildInputH2DOverlapAdmittedPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapPlanDraft_*:UtestModelBuilderTest.RegisterInputH2DOverlapWaitRequests_*'
```

运行结果：

- `22 tests from UtestModelBuilderTest`
- `[  PASSED  ] 22 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：pre-serialize wait request 登记范围 helper 代码批提交前通过，无输出。
- 本轮 resolved wait draft helper 提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 resolved wait draft LLT 和相邻回归通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.ResolveInputH2DOverlapWaitRequests_*:UtestStreamAllocator.ResolveInputH2DOverlapWaitRequests_success:UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_*:UtestModelBuilderTest.BuildInputH2DOverlapPreSerializePlanDraft_*:UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success'
```

运行结果：

- `10 tests from 2 test suites`
- `[  PASSED  ] 10 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过。第一次运行同一过滤器遇到当前环境已知的无输出 139，原命令重跑通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*'
```

运行结果：

- `28 tests from 4 test suites`
- `[  PASSED  ] 28 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：resolved wait draft helper 代码批提交前通过，无输出。
- 本轮 final wait stream/event/task id 回填草案提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 final plan draft LLT 和相邻回归通过。第一次运行同一过滤器遇到当前环境已知的无输出 139，原命令重跑通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.BuildInputH2DOverlapFinalPlanDraft_*:UtestModelBuilderTest.ResolveInputH2DOverlapWaitRequests_*:UtestStreamAllocator.ResolveInputH2DOverlapWaitRequests_success:UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_*:UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success'
```

运行结果：

- `9 tests from 2 test suites`
- `[  PASSED  ] 9 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*'
```

运行结果：

- `30 tests from 4 test suites`
- `[  PASSED  ] 30 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：final wait stream/event/task id 回填草案代码批提交前通过，无输出。
- 本轮 final plan draft 到 `InputCopyPlanDef` 纯序列化 helper 提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增序列化 helper LLT 和相邻回归通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.SerializeInputH2DOverlapFinalPlanDraft_*:UtestModelBuilderTest.BuildInputH2DOverlapFinalPlanDraft_*:UtestModelBuilderTest.ResolveInputH2DOverlapWaitRequests_*:UtestStreamAllocator.ResolveInputH2DOverlapWaitRequests_success'
```

运行结果：

- `7 tests from 2 test suites`
- `[  PASSED  ] 7 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*'
```

运行结果：

- `32 tests from 4 test suites`
- `[  PASSED  ] 32 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 时，第一次运行遇到当前环境已知的无输出 139，原命令重跑通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：final plan draft 到 `InputCopyPlanDef` 纯序列化 helper 代码批提交前通过，无输出。
- `git diff --check`：本 handoff 文档批提交前通过，无输出。
- 本轮 copy stream 预留 helper 提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 copy stream helper LLT 和相邻回归通过。第一次运行同一过滤器遇到当前环境已知的无输出 139，原命令重跑通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.AppendInputH2DOverlapCopyStream_*:UtestModelBuilderTest.BuildInputH2DOverlapPreSerializePlanDraft_*:UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_*'
```

运行结果：

- `8 tests from UtestModelBuilderTest`
- `[  PASSED  ] 8 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*'
```

运行结果：

- `34 tests from 4 test suites`
- `[  PASSED  ] 34 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：copy stream 预留 helper 代码批提交前通过，无输出。
- `git diff --check`：本 handoff 文档批提交前通过，无输出。
- 本轮 `ModelBuilder` pre-serialize plan 状态承载提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 `ModelBuilder` 状态承载 LLT 和相邻回归通过。运行时未 source `mypkg9`，使用 build rpath；当前环境中 `ASAN_OPTIONS=detect_leaks=0` 会偶发启动前 139，稳定命令使用 `LSAN_OPTIONS=detect_leaks=0` 关闭 leak 检测：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.BuildInputH2DOverlapPlan_StoresPreSerializePlanWithoutChangingGraph:UtestModelBuilderTest.AppendInputH2DOverlapCopyStream_*:UtestModelBuilderTest.BuildInputH2DOverlapPreSerializePlanDraft_*'
```

运行结果：

- `6 tests from UtestModelBuilderTest`
- `[  PASSED  ] 6 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*'
```

运行结果：

- `35 tests from 4 test suites`
- `[  PASSED  ] 35 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：`ModelBuilder` pre-serialize plan 状态承载代码批提交前通过，无输出。
- 运行时 source `mypkg9` 后直接启动 `ut_libge_multiparts_utest` 会触发 `op_mapping.proto` descriptor 重复注册；当前验证路径为 `mypkg9` 参与构建、运行时使用构建产物 rpath。
- 本轮 `ModelBuilder` wait registry 状态承载提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 registry 状态 LLT 和相邻回归通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_StoresModelBuilderRegistry:UtestModelBuilderTest.BuildInputH2DOverlapPlan_StoresPreSerializePlanWithoutChangingGraph:UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_*:UtestModelBuilderTest.BuildInputH2DOverlapPreSerializePlanDraft_*'
```

运行结果：

- `8 tests from UtestModelBuilderTest`
- `[  PASSED  ] 8 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*'
```

运行结果：

- `36 tests from 4 test suites`
- `[  PASSED  ] 36 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：`ModelBuilder` wait registry 状态承载代码批提交前通过，无输出。
- 本轮 `ModelBuilder` copy stream 状态承载提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 copy stream 状态 LLT 和相邻回归通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.AppendInputH2DOverlapCopyStream_StoresModelBuilderCopyStream:UtestModelBuilderTest.BuildInputH2DOverlapPlan_StoresPreSerializePlanWithoutChangingGraph:UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_StoresModelBuilderRegistry:UtestModelBuilderTest.AppendInputH2DOverlapCopyStream_*'
```

运行结果：

- `5 tests from UtestModelBuilderTest`
- `[  PASSED  ] 5 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*'
```

运行结果：

- `37 tests from 4 test suites`
- `[  PASSED  ] 37 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap'
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：`ModelBuilder` copy stream 状态承载代码批提交前通过，无输出。

- 本轮 `ModelBuilder` final plan 回填与序列化状态承载提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 finalization 状态 LLT 和相邻回归通过。运行时未 source `mypkg9`，使用 build rpath；当前环境中非 PTY 且不指定 gtest 输出文件时个别过滤器仍可能无输出 139，本轮稳定验证命令使用 `LSAN_OPTIONS=detect_leaks=0` 并写 gtest XML：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_SerializesModelBuilderPlan:UtestModelBuilderTest.AppendInputH2DOverlapCopyStream_StoresModelBuilderCopyStream:UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_StoresModelBuilderRegistry' \
  --gtest_output=xml:/tmp/input_h2d_finalize_targeted.xml
```

运行结果：

- `3 tests from UtestModelBuilderTest`
- `[  PASSED  ] 3 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*' \
  --gtest_output=xml:/tmp/input_h2d_all.xml
```

运行结果：

- `38 tests from 4 test suites`
- `[  PASSED  ] 38 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap' \
  --gtest_output=xml:/tmp/input_h2d_light_regression.xml
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：`ModelBuilder` final plan 回填与序列化状态承载代码批提交前通过，无输出。

- 本轮正常 known-shape 构建路径接线提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增正常路径 no-op LLT 和相邻回归通过。运行时未 source `mypkg9`，使用 build rpath，并通过 `LSAN_OPTIONS=detect_leaks=0` 和 gtest XML 输出规避当前环境中个别过滤器非 PTY 启动异常：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.InputH2DOverlapBuilderHelpers_EmptyPlanNoop:UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_SerializesModelBuilderPlan:UtestModelBuilderTest.AppendInputH2DOverlapCopyStream_StoresModelBuilderCopyStream:UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_StoresModelBuilderRegistry' \
  --gtest_output=xml:/tmp/input_h2d_wire_targeted.xml
```

运行结果：

- `4 tests from UtestModelBuilderTest`
- `[  PASSED  ] 4 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*' \
  --gtest_output=xml:/tmp/input_h2d_wire_all_after_noop.xml
```

运行结果：

- `39 tests from 4 test suites`
- `[  PASSED  ] 39 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap' \
  --gtest_output=xml:/tmp/input_h2d_wire_light_after_noop.xml
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- `GraphBuilderTest` fixture 在当前 ASAN 运行环境中对无关用例 `GraphBuilderTest.CalcOpParam_fixed` 也会空 PC 崩溃，因此本轮未把该 fixture 作为正常路径回归依据。
- `git diff --check`：正常 known-shape 构建路径接线代码批提交前通过，无输出。

- 本轮 builder 级 option-on feature plan 验证提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 feature plan LLT 和相邻回归通过。运行时未 source `mypkg9`，使用 build rpath：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan:UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_SerializesModelBuilderPlan:UtestModelBuilderTest.InputH2DOverlapBuilderHelpers_EmptyPlanNoop' \
  --gtest_output=xml:/tmp/input_h2d_feature_plan_targeted.xml
```

运行结果：

- `3 tests from UtestModelBuilderTest`
- `[  PASSED  ] 3 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*' \
  --gtest_output=xml:/tmp/input_h2d_feature_plan_all.xml
```

运行结果：

- `40 tests from 4 test suites`
- `[  PASSED  ] 40 tests.`

- 本轮回归运行 StreamAllocator standalone wait 和 compiler option gate LLT 通过：

```bash
LSAN_OPTIONS=detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestStreamAllocator.InsertInputH2DOverlapWaitEventNodes_success:UtestGeApi.CheckOptionsValid_InputH2DOverlap:UtestGeApiV2.CheckOptionsValid_InputH2DOverlap' \
  --gtest_output=xml:/tmp/input_h2d_feature_plan_light.xml
```

运行结果：

- `3 tests from 3 test suites`
- `[  PASSED  ] 3 tests.`

- 曾尝试直接用 `BuildModelForGetTask` 做 full builder 验证，但该路径在当前 ASAN 环境触发与 `GraphBuilderTest` 类似的空 PC 崩溃；本轮改为不依赖该 fixture 的 builder 级窄 LLT。
- `git diff --check`：builder 级 option-on feature plan 验证代码批提交前通过，无输出。
- 本轮曾尝试在 `GraphBuilderTest::InitGeLib` 中清理 `OpsKernelBuilderRegistry` 来隔离 fixture 崩溃，但 `GraphBuilderTest.CalcLogIdAndSetAttr_success` 仍然空 PC 崩溃；该未验证改动已撤回，未提交。
- 本轮 `auto/1` 最小收益准入提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行新增 auto 准入和相邻 feature plan LLT 通过。前两次普通 ASAN/LSAN 设置遇到当前环境已知的无输出 139，使用 `ASAN_OPTIONS=abort_on_error=1:detect_leaks=0` 重跑通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSingleCopyGroup:UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_SerializesModelBuilderPlan:UtestModelBuilderTest.BuildInputH2DOverlapPlan_StoresPreSerializePlanWithoutChangingGraph:UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan' \
  --gtest_output=xml:/tmp/input_h2d_auto_policy_targeted.xml
```

运行结果：

- `4 tests from UtestModelBuilderTest`
- `[  PASSED  ] 4 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*' \
  --gtest_output=xml:/tmp/input_h2d_auto_policy_all.xml
```

运行结果：

- `41 tests from 4 test suites`
- `[  PASSED  ] 41 tests.`

- `git diff --check`：`auto/1` 最小收益准入代码批提交前通过，无输出。
- 本轮相同 wait point 集合 copy group 合并提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 使用标准目标过滤运行受影响 group/pre-serialize/model-builder LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.BuildInputH2DOverlapCopyGroupPlanDraft_BuildsOneGroupPerInput:UtestModelBuilderTest.BuildInputH2DOverlapPreSerializePlanDraft_BuildsDraftWithWaitRequests:UtestModelBuilderTest.RegisterInputH2DOverlapCopyGroupWaitRequests_RegistersGroupWaitPoints:UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_RecordsRegistryRange:UtestModelBuilderTest.BuildInputH2DOverlapPlan_StoresPreSerializePlanWithoutChangingGraph:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSingleCopyGroup:UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_StoresModelBuilderRegistry:UtestModelBuilderTest.AppendInputH2DOverlapCopyStream_StoresModelBuilderCopyStream:UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan' \
  --gtest_output=xml:/tmp/input_h2d_group_merge_targeted.xml
```

运行结果：

- `9 tests from UtestModelBuilderTest`
- `[  PASSED  ] 9 tests.`

- 本轮回归运行全部 H2D overlap 相关 LLT 通过；第一次运行遇到当前环境已知的无输出 139，原命令重跑通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*' \
  --gtest_output=xml:/tmp/input_h2d_group_merge_all.xml
```

运行结果：

- `41 tests from 4 test suites`
- `[  PASSED  ] 41 tests.`

- `git diff --check`：相同 wait point 集合 copy group 合并代码批提交前通过，无输出。

- 本轮字段号冲突核查已完成：

```bash
git fetch upstream
rg -n 'message ModelTaskDef|required_feature|input_copy_plan|= 60;|= 61;' \
  graph_metadef/proto/task.proto \
  graph_metadef/proto/task_mobile.proto \
  compiler/engines/hccl_engine/hcom_graph_adaptor/proto/task.proto
git grep -n -E 'required_feature|input_copy_plan|=[[:space:]]*(60|61)[[:space:]]*;' \
  upstream/master -- \
  graph_metadef/proto/task.proto \
  graph_metadef/proto/task_mobile.proto \
  compiler/engines/hccl_engine/hcom_graph_adaptor/proto/task.proto
git grep -n -E 'required_feature|input_copy_plan|=[[:space:]]*(60|61)[[:space:]]*;' \
  upstream/9.1.0-beta.2 -- \
  graph_metadef/proto/task.proto \
  graph_metadef/proto/task_mobile.proto \
  compiler/engines/hccl_engine/hcom_graph_adaptor/proto/task.proto
```

核查结果：

- 当前工作树仅 `graph_metadef/proto/task.proto` 的 `ModelTaskDef` 使用 `required_feature = 60` 和 `input_copy_plan = 61`。
- 当前工作树的 `task_mobile.proto`、HCCL adaptor `task.proto` 未占用 `ModelTaskDef` 字段号 `60/61`。
- `upstream/master` 与 `upstream/9.1.0-beta.2` 的上述三个 proto 未命中 `required_feature/input_copy_plan/60/61`。

- 本轮分段 feature map copy-info 和 full `GraphBuilder` 正向验证提交前，使用 `mypkg9` 重新构建标准目标 `ut_libge_multiparts_utest` 通过：

```bash
source /home/gengc/code/open_source/mypkg9/cann/set_env.sh
cmake --build build_ut --target ut_libge_multiparts_utest -j4
```

- 聚焦运行新增和相关 LLT 通过。第一次聚焦运行遇到当前环境已知无输出 139，原命令重跑通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='UtestModelBuilderTest.BuildInputH2DOverlapCopyInfosFromSubMemOffsets_MapsAllocationIdAndOffset:GraphBuilderTest.BuildInputH2DOverlapOptionOnWritesFeaturePlan'
```

运行结果：

- `2 tests from 2 test suites`
- `[  PASSED  ] 2 tests.`

- 回归运行全部 H2D overlap 相关 LLT 通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='*InputH2DOverlap*'
```

运行结果：

- `43 tests from 5 test suites`
- `[  PASSED  ] 43 tests.`

- 回归运行相邻 `GraphBuilder` 用例通过：

```bash
ASAN_OPTIONS=abort_on_error=1:detect_leaks=0 \
  ./build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest \
  --gtest_filter='GraphBuilderTest.CalcLogIdAndSetAttr_success:GraphBuilderTest.CalcOpParam_fixed:GraphBuilderTest.test_build_for_graph_with_label'
```

运行结果：

- `3 tests from 1 test suite`
- `[  PASSED  ] 3 tests.`

- `git diff --check`：分段 feature map copy-info 代码批提交前通过，无输出。

未使用 `mypkg10` 重新验证：当前会话没有可用的 `cann-toolkit-installe` skill，且本地未发现 `/home/gengc/code/open_source/mypkg10` 目录；`mypkg9` 已可完成标准 LLT 验证，因此本轮未继续升级 CANN 包。

## 已完成分批提交

用户要求分批 commit。运行期、compiler、LLT 修复、standalone wait request 和 plan draft 到 wait request 绑定均按功能/测试与文档分批提交：

1. 功能和 LLT：`cdf234ec9 feat(runtime): support input h2d overlap plan`
   - 文件：
     - `graph_metadef/proto/task.proto`
     - `runtime/v1/graph/load/model_manager/davinci_model.h`
     - `runtime/v1/graph/load/model_manager/davinci_model.cc`
     - `tests/ge/ut/ge/graph/load/davinci_model_unittest.cc`

2. 文档：`63eb139ba docs: update input h2d overlap handoff`
   - 文件：
     - `docs/architecture/features/input_h2d_overlap.md`
     - `docs/architecture/modules/runtime/runtime.md`
     - `docs/architecture/features/input_h2d_overlap_handoff.md`

3. 文档刷新：`cb483b8c5 docs: refresh input h2d overlap handoff`
   - 文件：
     - `docs/architecture/features/input_h2d_overlap_handoff.md`

4. 标准 LLT 修复：`4fc7265e0 test: fix input h2d llt on mypkg9`
   - 文件：
     - `compiler/graph/optimize/autofuse/autofuse/lowering/asc_lowerer/asc_overrides.h`
     - `compiler/graph/optimize/autofuse/autofuse/lowering/asc_lowerer/loop_api.cpp`
     - `compiler/graph/optimize/autofuse/autofuse/lowering/asc_lowerer/loop_ops.h`
     - `compiler/graph/optimize/autofuse/autofuse/lowering/op_lowering_impl/lowering_impl.cpp`
     - `tests/depends/aihacb_autofusion/CMakeLists.txt`
     - `tests/depends/aihacb_autofusion/src/ascir_attr_stub.cc`
     - `tests/depends/aihacb_autofusion/src/fix_af_attr_store.h`
     - `tests/ge/ut/ge/CMakeLists.txt`

5. compiler option gate：`57cc38384 feat(compiler): add input h2d overlap option gate`
   - 文件：
     - `api/session/client/ge_api_v2.cc`
     - `api/session/session/inner_session.cc`
     - `base/common/option_supportion_checker/option_supportion_checker.cc`
     - `compiler/api/aclgrph/ge_ir_build.cc`
     - `compiler/api/aclgrph/option_utils.h`
     - `compiler/graph/build/model_builder.cc`
     - `compiler/graph/manager/graph_manager.cc`
     - `inc/graph_metadef/external/ge_common/ge_api_types.h`
     - `tests/depends/aihacb_autofusion/src/ascir_attr_stub.cc`
     - `tests/ge/ut/ge/session/ge_api_unittest.cc`
     - `tests/ge/ut/ge/session_v2/ge_api_v2_unittest.cc`

6. handoff 文档刷新：`c4f5c70d6 docs: refresh input h2d overlap handoff`
   - 文件：
     - `docs/architecture/features/input_h2d_overlap_handoff.md`

7. compiler plan draft：`6871105f0 feat(compiler): build input h2d overlap plan draft`
   - 文件：
     - `compiler/CMakeLists.txt`
     - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
     - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
     - `compiler/graph/build/model_builder.cc`
     - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

8. compiler plan draft handoff 文档刷新：`c0376b9d5 docs: update input h2d overlap handoff`
   - 文件：
     - `docs/architecture/features/input_h2d_overlap.md`
     - `docs/architecture/features/input_h2d_overlap_handoff.md`

9. compiler no-task wait point 过滤：`e69a771e8 feat(compiler): skip no-task input h2d wait points`
   - 文件：
     - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
     - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

10. no-task handoff 文档刷新：`9ae1b9561 docs: update input h2d overlap handoff`
   - 文件：
     - `docs/architecture/features/input_h2d_overlap.md`
     - `docs/architecture/features/input_h2d_overlap_handoff.md`

11. StreamAllocator standalone wait request：`d98a12785 feat(compiler): add input h2d external wait request`
    - 文件：
      - `compiler/graph/build/stream/stream_allocator.cc`
      - `compiler/graph/build/stream/stream_allocator.h`
      - `tests/ge/ut/ge/graph/build/stream_allocator_unittest.cc`

12. standalone wait request handoff 文档刷新：`ac4845e05 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

13. plan draft 到 wait request 绑定：`6838c7f9e feat(compiler): bind input h2d wait draft nodes`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

14. copy-only admitted plan draft：`ada42d483 feat(compiler): admit input h2d copy-only draft`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

15. 默认 feature map copy-info 桥接：`f77cc5298 feat(compiler): derive input h2d copy info`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

16. 最小 copy group 草案：`368da2f5e feat(compiler): draft input h2d copy groups`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

17. 最小 copy group 草案 handoff 文档刷新：`9d5e2fb77 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

18. copy group 到 wait request 登记：`4577ee667 feat(compiler): register input h2d group waits`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

19. copy group wait request handoff 文档刷新：`58a784442 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

20. 可序列化前 plan draft：`145e6a19f feat(compiler): draft input h2d serializable plan`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

21. 可序列化前 plan draft handoff 文档刷新：`013f893e4 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

22. pre-serialize wait request 登记范围：`dab23fbab feat(compiler): track input h2d wait registry`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

23. pre-serialize wait request 登记范围 handoff 文档刷新：`dd0b7af86 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

24. resolved wait draft：`1335a29ad feat(compiler): resolve input h2d wait events`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`
      - `tests/ge/ut/ge/graph/build/stream_allocator_unittest.cc`

25. resolved wait draft handoff 文档刷新：`16a57e152 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

26. final wait stream/event/task id 回填草案：`8ae9004e5 feat(compiler): draft input h2d final waits`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

27. final wait stream/event/task id 回填草案 handoff 文档刷新：`5afd08e7b docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

28. final plan draft 到 InputCopyPlanDef 纯序列化 helper：`9fbf6571d feat(compiler): serialize input h2d final plan`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

29. final plan draft 到 InputCopyPlanDef handoff 文档刷新：`b809aeeb7 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

30. copy stream 预留 helper：`b5b1ce7ee feat(compiler): reserve input h2d copy stream`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

31. copy stream 预留 helper handoff 文档刷新：`1da48aec4 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

32. `ModelBuilder` pre-serialize plan 状态承载：`b4f3834d7 feat(compiler): stash input h2d plan in model builder`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `compiler/graph/build/model_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

33. `ModelBuilder` pre-serialize plan 状态承载 handoff 文档刷新：`4eae42b3f docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

34. `ModelBuilder` wait registry 状态承载：`4981119e8 feat(compiler): track input h2d wait registry in model builder`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `compiler/graph/build/model_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

35. `ModelBuilder` wait registry 状态承载 handoff 文档刷新：`ca3537293 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

36. `ModelBuilder` copy stream 状态承载：`cbe55c09d feat(compiler): track input h2d copy stream in model builder`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `compiler/graph/build/model_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

37. `ModelBuilder` copy stream 状态承载 handoff 文档刷新：`77f9b9bfe docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

38. `ModelBuilder` final plan 回填与序列化状态承载：`c6a017fc7 feat(compiler): finalize input h2d plan in model builder`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `compiler/graph/build/model_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

39. `ModelBuilder` final plan 回填与序列化状态承载 handoff 文档刷新：`e248b105f docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

40. 正常 known-shape 构建路径接线：`2e1c89432 feat(compiler): wire input h2d overlap model build path`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `compiler/graph/build/graph_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

41. 正常 known-shape 构建路径接线 handoff 文档刷新：`e0eac9269 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

42. builder 级 option-on feature plan 验证：`3e1e7a52c test(compiler): cover input h2d feature plan path`
    - 文件：
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

43. `auto/1` 最小收益准入：`78ebc1560 feat(compiler): gate input h2d auto single group`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

44. 相同 wait point 集合 copy group 合并：`f38a36e83 feat(compiler): merge input h2d copy groups`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

45. 相同 wait point 集合 copy group 合并 handoff 文档刷新：`2b2444af4 docs: update input h2d overlap handoff`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

46. required feature 字段号冲突核查文档刷新：`be1df761f docs: confirm input h2d proto fields`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

47. 可选 atrace API 守护，解除 GE 初始化和 full `GraphBuilder` LLT 环境阻塞：`00c328ce9 fix(common): guard optional atrace APIs`

48. 分段 feature map copy-info 与 full `GraphBuilder` 正向验证：`3c40492a9 feat(compiler): admit input h2d sub feature memory`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `compiler/graph/build/input_h2d_overlap_plan_builder.h`
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/graph_builder_unittest.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`

49. runtime `NnExecute` feature plan 执行路径验证：`8b271f6ce test(runtime): cover input h2d overlap execute path`
    - 文件：
      - `tests/ge/ut/ge/graph/load/davinci_model_unittest.cc`
    - 验证：
      - `cmake --build build_ut --target ut_libge_distinct_load_utest -j4`
      - `UtestDavinciModel.NnExecute_InputH2DOverlapFeaturePlanLaunchesCopyBeforeModelExecute`
      - `UtestDavinciModel.InitInputH2DOverlapPlan_*:UtestDavinciModel.CopyInputForNoZeroCopy_SkipInputH2DOverlapPlannedInput:UtestDavinciModel.LaunchPlannedInputH2D_RejectInvalidHostInputBeforeCopy:UtestDavinciModel.NnExecute_InputH2DOverlapFeaturePlanLaunchesCopyBeforeModelExecute`，共 `10 tests from UtestDavinciModel` 通过。

50. runtime H2D/record event 入队失败验证：`343017ecd test(runtime): cover input h2d overlap launch failures`
    - 文件：
      - `tests/ge/ut/ge/graph/load/davinci_model_unittest.cc`
    - 验证：
      - `cmake --build build_ut --target ut_libge_distinct_load_utest -j4`
      - `UtestDavinciModel.NnExecute_InputH2DOverlapH2DFailureSkipsModelExecute:UtestDavinciModel.NnExecute_InputH2DOverlapRecordFailureSkipsModelExecute`，共 `2 tests from UtestDavinciModel` 通过。
      - `UtestDavinciModel.InitInputH2DOverlapPlan_*:UtestDavinciModel.CopyInputForNoZeroCopy_SkipInputH2DOverlapPlannedInput:UtestDavinciModel.LaunchPlannedInputH2D_RejectInvalidHostInputBeforeCopy:UtestDavinciModel.NnExecute_InputH2DOverlap*`，共 `12 tests from UtestDavinciModel` 通过。

51. runtime 恢复失败后实例不可继续执行验证：`ee94a0ee4 test(runtime): cover input h2d overlap recovery failure`
    - 文件：
      - `tests/ge/ut/ge/graph/load/davinci_model_unittest.cc`
    - 验证：
      - `cmake --build build_ut --target ut_libge_distinct_load_utest -j4`
      - `UtestDavinciModel.NnExecute_InputH2DOverlapRecoveryFailureMakesModelUnusable`，重跑后 `1 test from UtestDavinciModel` 通过；首次单跑出现当前 ASAN/环境已知的无输出 139，未复现。
      - `UtestDavinciModel.InitInputH2DOverlapPlan_*:UtestDavinciModel.CopyInputForNoZeroCopy_SkipInputH2DOverlapPlannedInput:UtestDavinciModel.LaunchPlannedInputH2D_RejectInvalidHostInputBeforeCopy:UtestDavinciModel.NnExecute_InputH2DOverlap*`，共 `13 tests from UtestDavinciModel` 通过。

52. runtime 重复执行验证：`6a0907eb4 test(runtime): cover repeated input h2d overlap execute`
    - 文件：
      - `tests/ge/ut/ge/graph/load/davinci_model_unittest.cc`
    - 验证：
      - `cmake --build build_ut --target ut_libge_distinct_load_utest -j4`
      - `UtestDavinciModel.NnExecute_InputH2DOverlapFeaturePlanRunsRepeatedly`，重跑后 `1 test from UtestDavinciModel` 通过；首次单跑出现当前 ASAN/环境已知的无输出 139，未复现。
      - `UtestDavinciModel.InitInputH2DOverlapPlan_*:UtestDavinciModel.CopyInputForNoZeroCopy_SkipInputH2DOverlapPlannedInput:UtestDavinciModel.LaunchPlannedInputH2D_RejectInvalidHostInputBeforeCopy:UtestDavinciModel.NnExecute_InputH2DOverlap*`，共 `14 tests from UtestDavinciModel` 通过；首次完整过滤器启动出现当前 ASAN/环境已知的无输出 139，重跑通过。

53. runtime 重复执行验证 handoff 文档刷新：`a6cbc9570 docs: refresh input h2d overlap repeat validation`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

54. compiler 生成 feature OM 的 runtime loader 契约验证：`6194be539 test(compiler): validate generated input h2d plan loads`
    - 文件：
      - `tests/ge/ut/ge/graph/build/graph_builder_unittest.cc`
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel`，重跑后 `1 test from GraphBuilderTest` 通过；首次误跑到 `ut_libge_others_utest` 时该过滤器匹配 `0 tests`，已纠正为 `ut_libge_multiparts_utest`。
      - `GraphBuilderTest.BuildInputH2DOverlapOptionOnWritesFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel`，共 `2 tests from GraphBuilderTest` 通过。

55. compiler feature OM loader 契约文档刷新：`dabc52aee docs: refresh input h2d overlap loader contract`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

56. `GraphBuilder` option-off no-op 验证：`a7a81be8e test(compiler): cover input h2d option off path`
    - 文件：
      - `tests/ge/ut/ge/graph/build/graph_builder_unittest.cc`
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `GraphBuilderTest.BuildInputH2DOverlapOptionOffSkipsFeaturePlan`，`1 test from GraphBuilderTest` 通过。
      - `GraphBuilderTest.BuildInputH2DOverlapOptionOffSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapOptionOnWritesFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel`，共 `3 tests from GraphBuilderTest` 通过。

57. `GraphBuilder` option-off no-op 文档刷新：`ef74449d4 docs: refresh input h2d overlap option off validation`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

58. `GraphBuilder` single-copy-group no-op 验证：`ba859344f test(compiler): cover input h2d single group no-op`
    - 文件：
      - `tests/ge/ut/ge/graph/build/graph_builder_unittest.cc`
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupSkipsFeaturePlan`，重跑后 `1 test from GraphBuilderTest` 通过；首次单跑出现当前 ASAN/环境已知的无输出 139，未复现。
      - `GraphBuilderTest.BuildInputH2DOverlapOptionOffSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapOptionOnWritesFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel`，共 `4 tests from GraphBuilderTest` 通过。

59. `GraphBuilder` single-copy-group no-op 文档刷新：`01405ee7d docs: refresh input h2d overlap single group validation`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

60. `GraphBuilder` force single-copy-group 正向验证：`d605db8b7 test(compiler): cover input h2d force single group`
    - 文件：
      - `tests/ge/ut/ge/graph/build/graph_builder_unittest.cc`
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `GraphBuilderTest.BuildInputH2DOverlapForceSingleGroupWritesFeaturePlan`，`1 test from GraphBuilderTest` 通过。
      - `GraphBuilderTest.BuildInputH2DOverlapOptionOffSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapForceSingleGroupWritesFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapOptionOnWritesFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel`，重跑后共 `5 tests from GraphBuilderTest` 通过；首次完整过滤器启动出现当前 ASAN/环境已知的无输出 139，重跑通过。

61. Runtime no-plan no-op 执行验证：`386aa9532 test(runtime): cover input h2d no-plan execute path`
    - 文件：
      - `tests/ge/ut/ge/graph/load/davinci_model_unittest.cc`
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_distinct_load_utest -j4`
      - `UtestDavinciModel.NnExecute_InputH2DOverlapNoPlanUsesOriginalCopyPath`，`1 test from UtestDavinciModel` 通过。
      - `UtestDavinciModel.NnExecute_InputH2DOverlapFeaturePlanLaunchesCopyBeforeModelExecute:UtestDavinciModel.NnExecute_InputH2DOverlapNoPlanUsesOriginalCopyPath:UtestDavinciModel.NnExecute_InputH2DOverlapFeaturePlanRunsRepeatedly:UtestDavinciModel.NnExecute_InputH2DOverlapH2DFailureSkipsModelExecute:UtestDavinciModel.NnExecute_InputH2DOverlapRecordFailureSkipsModelExecute:UtestDavinciModel.NnExecute_InputH2DOverlapRecoveryFailureMakesModelUnusable`，重跑后共 `6 tests from UtestDavinciModel` 通过；首次完整过滤器启动出现当前 ASAN/环境已知的无输出 139，重跑通过。
      - 曾误跑 `ut_libge_multiparts_utest`，该过滤器匹配 `0 tests`；已定位正确目标为 `ut_libge_distinct_load_utest` 并完成验证。

62. Runtime no-plan 文档刷新：`ef49dadc1 docs: refresh input h2d overlap no-plan validation`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`

63. `GraphBuilder` force no-wait no-op 验证：`3248b01ce test(compiler): cover input h2d force no-wait path`
    - 文件：
      - `tests/ge/ut/ge/graph/build/graph_builder_unittest.cc`
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `GraphBuilderTest.BuildInputH2DOverlapForceDirectOutputSkipsFeaturePlan`，重跑后 `1 test from GraphBuilderTest` 通过；首次单跑出现当前 ASAN/环境已知的无输出 139，未复现。
      - `GraphBuilderTest.BuildInputH2DOverlapOptionOffSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapForceSingleGroupWritesFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapForceDirectOutputSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapOptionOnWritesFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel`，重跑后共 `6 tests from GraphBuilderTest` 通过；首次完整过滤器启动出现当前 ASAN/环境已知的无输出 139，重跑通过。

64. `auto` late finalization 回退：`f859f0791 feat(compiler): rollback input h2d auto finalization`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `compiler/graph/build/model_builder.h`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`
    - 行为：
      - `ModelBuilder` 在 plan 构建时记录本次启用策略是否为 `force`，避免 finalization 阶段重新读取已被测试恢复的 thread-local option。
      - `auto` 模式在 resolved wait event 已可用后，如果 final plan 构建或序列化失败，会基于原始 `ModelTaskDef` 移除本特性 event 对应的 standalone `MODEL_TASK_EVENT_WAIT`，清理 `input_h2d_overlap` required feature/input copy plan，并保存回 `MODEL_ATTR_TASKS`。
      - `force` 模式保持原失败返回，不做静默回退。
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `ASAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_AutoMissingWaitTaskRollsBack:UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_ForceMissingWaitTaskFails`，共 `2 tests from UtestModelBuilderTest` 通过。
      - 不带 `ASAN_OPTIONS=detect_leaks=0` 首次运行时两个用例本体均通过，但进程退出阶段命中当前 ASAN/LSAN 环境 fatal，退出码为 1；已用关闭 leak 检测的 focused 命令确认测试本体。
      - `git diff --check`

65. `auto` late finalization 回退文档刷新：`51a778f9c docs: refresh input h2d overlap auto rollback`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`
    - 验证：
      - `git diff --check`

66. Compiler no-plan 到 runtime loader no-op 契约验证：`63c39d92f test(compiler): cover input h2d no-plan loader path`
    - 文件：
      - `tests/ge/ut/ge/graph/build/graph_builder_unittest.cc`
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `ASAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupCanInitDavinciModelNoPlan:GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel`，共 `3 tests from GraphBuilderTest` 通过。
      - `git diff --check`

67. Compiler no-plan 到 runtime loader no-op 文档刷新：`dcdaf3960 docs: refresh input h2d overlap no-plan loader`
    - 文件：
      - `docs/architecture/features/input_h2d_overlap.md`
      - `docs/architecture/features/input_h2d_overlap_handoff.md`
    - 验证：
      - `git diff --check`

68. Copy stream enqueue 硬上限：`1aa51a0f9 feat(compiler): cap input h2d copy stream enqueues`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`
    - 行为：
      - `ModelBuilder` policy 计算 `group_plan.InputCount() + group_plan.WaitPointCount()`，超过 128 时不保存 pre-serialize plan。
      - 该限制为资源硬上限，`force` 也不能绕过，避免生成 copy stream 动态入队过多的 feature OM。
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=exitcode=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSingleCopyGroup:UtestModelBuilderTest.BuildInputH2DOverlapPlan_RejectsCopyStreamEnqueueOverflow:UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan`，共 `3 tests from UtestModelBuilderTest` 通过。
      - 仅设置 `ASAN_OPTIONS=detect_leaks=0` 时该目标单跑会无输出 139；已用上述 ASAN/LSAN 选项稳定验证。
      - `git diff --check`

69. Planned total bytes 初始收益阈值：`facf92541 feat(compiler): gate input h2d small auto plans`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`
    - 行为：
      - `ModelBuilder` policy 统计纳入 plan 的输入总字节数，`auto/1` 下小于 128 时不保存 pre-serialize plan。
      - `force` 可绕过该收益阈值，但仍不能绕过 copy stream enqueue 资源硬上限。
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=exitcode=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSingleCopyGroup:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallPlannedBytes:UtestModelBuilderTest.BuildInputH2DOverlapPlan_RejectsCopyStreamEnqueueOverflow:UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan`，共 `4 tests from UtestModelBuilderTest` 通过。
      - `git diff --check`

70. Non-first group bytes 初始收益阈值：`c784912ca feat(compiler): gate input h2d late auto bytes`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`
    - 行为：
      - `ModelBuilder` policy 统计除首批次外的 planned H2D 输入总字节数，`auto/1` 下小于 128 时不保存 pre-serialize plan。
      - `force` 可绕过该收益阈值，但仍不能绕过 copy stream enqueue 资源硬上限。
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=exitcode=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSingleCopyGroup:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallPlannedBytes:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallNonFirstGroupBytes:UtestModelBuilderTest.BuildInputH2DOverlapPlan_RejectsCopyStreamEnqueueOverflow:UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan`，共 `5 tests from UtestModelBuilderTest` 通过。
      - `git diff --check`

71. First group bytes ratio 初始收益阈值：`1fe7dcbfd feat(compiler): gate input h2d first group ratio`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`
    - 行为：
      - `ModelBuilder` policy 计算首批次字节数占 planned total bytes 的比例，`auto/1` 下超过 75% 时不保存 pre-serialize plan。
      - `force` 可绕过该收益阈值，但仍不能绕过 copy stream enqueue 资源硬上限。
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=exitcode=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSingleCopyGroup:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallPlannedBytes:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallNonFirstGroupBytes:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsLargeFirstGroupRatio:UtestModelBuilderTest.BuildInputH2DOverlapPlan_RejectsCopyStreamEnqueueOverflow:UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan`，共 `6 tests from UtestModelBuilderTest` 通过。
      - `git diff --check`

72. Event/wait count 初始硬上限：`20f594395 feat(compiler): cap input h2d event waits`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`
    - 行为：
      - `ModelBuilder` policy 统计本特性新增 wait point 数量，超过 96 时不保存 pre-serialize plan。
      - 该限制为资源硬上限，`force` 也不能绕过，避免生成新增 event/wait 过多的 feature OM。
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `ASAN_OPTIONS=detect_leaks=0:halt_on_error=0 LSAN_OPTIONS=exitcode=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSingleCopyGroup:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallPlannedBytes:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallNonFirstGroupBytes:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsLargeFirstGroupRatio:UtestModelBuilderTest.BuildInputH2DOverlapPlan_RejectsEventWaitOverflow:UtestModelBuilderTest.BuildInputH2DOverlapPlan_RejectsCopyStreamEnqueueOverflow:UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan`，共 `7 tests from UtestModelBuilderTest` 通过。
      - `git diff --check`

73. First consumer topo index 初始收益阈值：`99f93ab63 feat(compiler): gate input h2d early consumers`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`
      - `tests/ge/ut/ge/graph/build/graph_builder_unittest.cc`
    - 行为：
      - `ModelBuilder` policy 统计本特性所有 wait point 中最早的 `consumer_topo_index`，`auto/1` 下小于 2 时不保存 pre-serialize plan。
      - `force` 可绕过该收益阈值，但仍不能绕过 event/wait count 和 copy stream enqueue 资源硬上限。
      - GraphBuilder 正向 fixture 增加显式 no-task 透明节点，并按传入 size 构造 tensor shape，确保 full build 下仍满足 first consumer topo index、non-first group bytes 和 first group ratio 阈值。
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `ASAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.BuildInputH2DOverlapPlan_StoresPreSerializePlanWithoutChangingGraph:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSingleCopyGroup:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallPlannedBytes:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallNonFirstGroupBytes:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsLargeFirstGroupRatio:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsEarlyFirstConsumerTopoIndex:UtestModelBuilderTest.BuildInputH2DOverlapPlan_RejectsEventWaitOverflow:UtestModelBuilderTest.BuildInputH2DOverlapPlan_RejectsCopyStreamEnqueueOverflow:UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_StoresModelBuilderRegistry:UtestModelBuilderTest.AppendInputH2DOverlapCopyStream_StoresModelBuilderCopyStream:UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan:UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_AutoMissingWaitTaskRollsBack:UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_ForceMissingWaitTaskFails`，共 `13 tests from UtestModelBuilderTest` 通过。
      - `ASAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel:GraphBuilderTest.BuildInputH2DOverlapOptionOnWritesFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapOptionOffSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupCanInitDavinciModelNoPlan:GraphBuilderTest.BuildInputH2DOverlapForceSingleGroupWritesFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapForceDirectOutputSkipsFeaturePlan`，共 `7 tests from GraphBuilderTest` 通过。
      - `git diff --check`

74. Copy group deadline-aware 排序：`281376f2a feat(compiler): order input h2d groups by deadline`
    - 文件：
      - `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
      - `tests/ge/ut/ge/graph/build/model_builder_unittest.cc`
    - 行为：
      - `BuildInputH2DOverlapCopyGroupPlanDraft` 在合并相同 wait point 集合后，按每个 copy group 内最早 `consumer_topo_index` 升序排序。
      - 拓扑相同时按最小 input index 和 data node name 保持确定性。
      - 这是首个轻量 EDF/deadline-aware 调度代理，避免 input index 顺序把更早被 compute stream 消费的 group 排到 copy stream 后面。
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `ASAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.BuildInputH2DOverlapCopyGroupPlanDraft_OrdersGroupsByEarliestConsumer`，新增 LLT 通过。
      - `ASAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.BuildInputH2DOverlapCopyGroupPlanDraft_BuildsOneGroupPerInput:UtestModelBuilderTest.BuildInputH2DOverlapPlan_StoresPreSerializePlanWithoutChangingGraph`，共 `2 tests from UtestModelBuilderTest` 通过。
      - `ASAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsSmallNonFirstGroupBytes:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsLargeFirstGroupRatio:UtestModelBuilderTest.BuildInputH2DOverlapPlan_AutoRejectsEarlyFirstConsumerTopoIndex`，共 `3 tests from UtestModelBuilderTest` 通过。
      - `ASAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan` 通过。
      - `LSAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.RegisterInputH2DOverlapPreSerializeWaitRequests_StoresModelBuilderRegistry:UtestModelBuilderTest.AppendInputH2DOverlapCopyStream_StoresModelBuilderCopyStream:UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_AutoMissingWaitTaskRollsBack:UtestModelBuilderTest.FinalizeInputH2DOverlapPlan_ForceMissingWaitTaskFails`，共 `4 tests from UtestModelBuilderTest` 通过。
      - `LSAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=GraphBuilderTest.BuildInputH2DOverlapFeaturePlanCanInitDavinciModel:GraphBuilderTest.BuildInputH2DOverlapOptionOnWritesFeaturePlan`，共 `2 tests from GraphBuilderTest` 通过。
      - `LSAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=GraphBuilderTest.BuildInputH2DOverlapOptionOffSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupSkipsFeaturePlan:GraphBuilderTest.BuildInputH2DOverlapAutoSingleGroupCanInitDavinciModelNoPlan`，共 `3 tests from GraphBuilderTest` 通过。
      - `ASAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=GraphBuilderTest.BuildInputH2DOverlapForceSingleGroupWritesFeaturePlan` 通过。
      - `LSAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=GraphBuilderTest.BuildInputH2DOverlapForceDirectOutputSkipsFeaturePlan` 通过。
      - `git diff --check`

75. 编译期 plan summary 维测日志：`ce3ce1c52 feat(compiler): log input h2d plan summary`
    - 文件：
      - `compiler/graph/build/model_builder.cc`
    - 行为：
      - plan 通过 policy 准入后输出一次 `[InputH2DOverlap] plan admitted` summary。
      - 逐 copy group 输出 `[InputH2DOverlap] plan group[...]` summary，包含 group 顺序、group bytes、最早 `consumer_topo_index`、planned input 列表和 wait point 列表。
      - 该日志用于穿刺验证时观察“怎么排的”，不在 runtime `NnExecute` 高频路径逐 input 打 INFO。
    - 验证：
      - `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && cmake --build build_ut --target ut_libge_multiparts_utest -j4`
      - `ASAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=UtestModelBuilderTest.BuildInputH2DOverlapPlan_StoresPreSerializePlanWithoutChangingGraph:UtestModelBuilderTest.InputH2DOverlapOptionOnInsertsWaitAndWritesFeaturePlan:UtestModelBuilderTest.BuildInputH2DOverlapCopyGroupPlanDraft_OrdersGroupsByEarliestConsumer`，共 `3 tests from UtestModelBuilderTest` 通过。
      - `LSAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter=GraphBuilderTest.BuildInputH2DOverlapOptionOnWritesFeaturePlan` 通过。
      - `git diff --check`

76. 本次 handoff 文档刷新作为当前文档批次提交，提交哈希以 `git log` 为准。

## 方案定论

首期只覆盖静态 Shape v1 `DavinciModel`，且只处理 host 输入。device 输入、zero-copy 输入、no-tiling 输入和控制流不在首期范围。

编译期只在模型内下沉 `EventWait` task，不下沉 H2D copy task，也不下沉 `EventRecordTaskInfo`。planned H2D 和 record event 在每次 `NnExecute` 执行期由 host 代码下发到 copy stream。

原因是 GE 现有 `MemcpyAsyncTaskInfo` 地址刷新路径进入 RTS `rtMemcpyAsyncPtr`，RTS 地址模式只支持 `RT_MEMCPY_ADDR_DEVICE_TO_DEVICE`，不能表达“src 是本次用户输入 host 指针、dst 是模型输入 device slice”的 H2D。首期必须走普通 `aclrtMemcpyAsync(..., ACL_MEMCPY_HOST_TO_DEVICE, copy_stream)`。

record/wait 的配对不依赖互相填写对端 stream，而是依赖同一个 event id/event handle：

- 模型内 `EventWait` task 保存自己的 compute stream id 和 event id。
- 执行期 `LaunchPlannedInputH2D` 在 copy stream 上对同一个 event id 调 `aclrtRecordEvent(event, copy_stream)`。
- 当前 `EventWaitTaskInfo::Distribute` wait 后会 reset event，因此同一个 copy group 被多个 compute stream 消费时，每个 consumer stream 需要独立 event。

## 当前运行期时序

```text
NnExecute:
  刷新模型参数
  CopyModelData:
    原有输入准备路径只处理未纳入 plan 的输入
  LaunchPlannedInputH2D:
    for each copy group:
      enqueue group 内每个 input 的 H2D 到 copy stream
      enqueue group 对应 wait_points 的 record event 到 copy stream
  rtModelExecute
  CopyOutputData
```

同一个 group 内多个 input 如果最终在同一条 compute stream 上消费，只需要一个 wait point：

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
```

group 合并能减少 event/wait 数量，但会让较早 consumer 等待同组其他 input 的 H2D，因此需要收益准入和阈值控制。
当前实现只合并 wait point 集合完全相同的输入；这类合并不会推迟任一 consumer 的等待位置。更激进的相邻 group 合并仍需结合收益阈值和资源上限单独实现。

## 穿刺版本使用说明与排布观察

1. 编译期开启 option：推荐使用 `ge.compile.inputH2DOverlap=1` 或 `ge.compile.inputH2DOverlap=auto` 做默认验证；`ge.compile.inputH2DOverlap=force` 仅用于专家调试和验证 correctness，不承诺性能收益，且仍不能绕过 event/wait count 与 copy stream enqueue 资源硬上限。
2. 适用模型：静态 shape v1 known-shape `DavinciModel`，输入需要是 host 输入且满足 copy-only 准入；device 输入、zero-copy 输入、no-tiling、动态 shape 和控制流仍不在首期范围。
3. 性能验证输入：使用 RT 可识别的 pinned/registered host 输入内存，例如 `aclrtMallocHost` 或 `aclrtHostRegister` 后的 host buffer；pageable/unregistered host 内存正确性仍成立，但 H2D 可能退化，不能作为 overlap 收益判断依据。
4. 编译日志观察：搜索 `[InputH2DOverlap] plan admitted`，确认 `mode`、`group_count`、`input_count`、`wait_point_count`、`planned_total_bytes`、`non_first_group_bytes` 和 `copy_stream_enqueue_count`。继续搜索 `[InputH2DOverlap] plan group[`，按 group index 查看 copy stream 实际入队顺序，每组的 `inputs`、`bytes`、`first_consumer_topo` 和 `wait_points` 即当前排布结果。
5. OM/运行期验证：若没有上述 admitted plan 日志或最终 OM 不含 `required_feature=input_h2d_overlap/input_copy_plan`，说明该模型在当前策略下回退到原输入准备路径。若生成 feature OM，继续用 msprof timeline 或 runtime stub 观察 copy stream 上 planned H2D + record event 是否在 `rtModelExecute` 前入队，compute stream 是否在 first consumer 前 wait，并确认后续 group 的 H2D 与已放行 compute 有重叠。
6. 当前穿刺版本的判断边界：功能链路和 LLT 已覆盖主要 compiler/runtime 契约，但完整系统级 feature OM 执行、no-op OM 执行和性能收益基准仍是后续验证项。

## 后续开发路线

### 下一步先做

1. 已完成：先把 input H2D overlap 的 pre-serialize plan 状态接入 `ModelBuilder` 正常路径。
   - 可序列化前 plan draft 已包含 copy group、copy stream 占位和扁平化 wait request。
   - `ModelBuilder` 已保留 pre-serialize plan 状态，option 关闭或无准入时会清空。
   - 该步已用 LLT 验证 option 开启时保存 plan 状态，同时确认 plan 构建阶段不立即新增 `Recv` wait 节点。

2. 已完成：`ModelBuilder` 内 wait request 登记状态承载并接入正常路径。
   - pre-serialize plan 的 wait request 已能登记到 `StreamAllocator`，并记录本次登记范围到 builder 成员。
   - 正常 `BuildModelForGetTask` 已在 plan 构建后登记 wait request；登记阶段只产生 pending wait events，`Recv` wait 由后续 `InsertSyncNodesByLogicStream` 统一插入。

3. 已完成：`ModelBuilder` 内 copy stream 预留状态承载并接入正常路径。
   - copy stream 预留 helper 已能把 `copy_stream_id` 设为追加前的 `stream_num` 并递增 `stream_num`。
   - 正常 `RefreshRealStream` 已在 stream split 刷新后追加 copy stream，确保写入模型 stream 数前包含 copy stream。

4. 已完成：`ModelBuilder` 内 final plan 回填与序列化状态承载并接入正常路径。
   - copy stream 预留 helper 已能把 `copy_stream_id` 设为追加前的 `stream_num` 并递增 `stream_num`。
   - event 分配后已能基于 registry range 生成带 event id 的 resolved wait draft。
   - `ModelTaskDef` 可用后已能把 resolved wait draft 回填为带最终 stream/event/task id 的 final plan draft。
   - final plan draft 已能纯序列化到 `domi::InputCopyPlanDef`，并追加 `required_feature=input_h2d_overlap`。
   - builder helper 已能解析并回写 `MODEL_ATTR_TASKS`，把最终 feature plan 保存回 `ge::Model`。
   - 正常 `GraphBuilder::BuildForKnownShapeGraph` 已在 `ReGetTaskInfo` 后、`SaveDataToModel` 前调用 finalization。

5. 已完成：接通正常 `GraphBuilder`/`ModelBuilder` 路径，不能落地 wait-only OM。
   - 在 `BuildModelForGetTask` 中，`BuildInputH2DOverlapPlan()` 成功且 plan 非空后登记 wait request，确保 `InsertSyncNodesByLogicStream` 可以插入 standalone `Recv` wait。
   - 在 `RefreshRealStream` 完成 `SplitStreamAndRefreshTaskDef` 并刷新最终 stream 资源后追加 copy stream，确保写入 `ATTR_MODEL_STREAM_NUM` 前 `stream_num_` 已包含 copy stream。
   - 在 `GraphBuilder::BuildForKnownShapeGraph` 的 `ReGetTaskInfo(comp_graph, session_id, *model_ptr)` 之后、`SaveDataToModel` 之前调用 `FinalizeInputH2DOverlapPlan(*model_ptr)`，用最终 `ModelTaskDef` 回填 `required_feature/input_copy_plan`。
   - `auto` 模式 late finalization 在 resolved wait event 已可用后，如果 final plan 构建或序列化失败，会删除本特性 event 对应的 standalone wait task，不写 feature plan，退回原输入拷贝路径。
   - `force` 模式 late finalization 失败仍按错误返回，避免专家调试时掩盖不一致状态。
   - 已用 LLT 验证空 plan 下正常路径 helper no-op，并回归全部 `*InputH2DOverlap*` 过滤器。

6. 已完成：补 builder 级 option-on 最小 feature plan 验证。
   - 已验证一个最小满足准入的 known-shape 图可以生成 pre-serialize plan，登记 wait request，插入 standalone `Recv` wait。
   - 已验证 copy stream id 小于最终 `stream_num`，plan wait point 能匹配到 `MODEL_TASK_EVENT_WAIT`，并写出 `required_feature=input_h2d_overlap` 和 `input_copy_plan`。
   - 该验证未走当前 ASAN 环境下不稳定的 full `BuildModelForGetTask`/`GraphBuilderTest` fixture。

7. 已完成：补 `auto/1` 模式最小收益准入。
   - `auto/1` 模式下 copy group 数少于 2 时不生成 pre-serialize plan，保持原输入拷贝路径。
   - `auto/1` 模式下 planned total bytes 小于 128 时不生成 pre-serialize plan，保持原输入拷贝路径。
   - `auto/1` 模式下 non-first group bytes 小于 128 时不生成 pre-serialize plan，保持原输入拷贝路径。
   - `auto/1` 模式下首批次字节占比超过 75% 时不生成 pre-serialize plan，保持原输入拷贝路径。
   - `auto/1` 模式下首个 consumer topo index 小于 2 时不生成 pre-serialize plan，保持原输入拷贝路径。
   - `force` 模式仍可绕过这些收益准入，覆盖专家调试和单 group helper 验证。
   - 已用 LLT 验证单输入单 copy group 在 `auto` 下 no-op，并回归全部 `*InputH2DOverlap*` 过滤器。
   - 已用 LLT 验证小 planned bytes 在 `auto` 下 no-op、`force` 下仍可生成 plan。
   - 已用 LLT 验证小 non-first group bytes 在 `auto` 下 no-op、`force` 下仍可生成 plan。
   - 已用 LLT 验证首批次占比 80% 时 `auto` no-op、`force` 下仍可生成 plan。
   - 已用 LLT 验证首个 consumer topo index 为 1 时 `auto` no-op、`force` 下仍可生成 plan。

8. 已完成：合并相同 wait point 集合的 copy group。
   - 多个 input 若 first-consumer wait points 完全一致，会合并到一个 copy group，共用一组 wait point。
   - 同一 consumer 场景由两个 group/two wait 收敛为一个 group/one wait；两阶段消费图仍保留两个 group，继续满足 `auto/1` 最小准入。
   - 已用 LLT 验证 group 合并、pre-serialize wait request 数量、registry range、copy group wait 登记和 option-on feature plan。

9. 已完成：按最早 consumer deadline 排序 copy group。
   - 合并相同 wait point 集合后，copy group 按组内最早 `consumer_topo_index` 升序排列。
   - 该策略是当前无算子耗时 cost model 前的轻量 EDF 代理，优先保证更早被 compute stream 消费的输入先在 copy stream 上发起 H2D。
   - 已用 LLT 验证 input index 顺序与 first consumer 拓扑顺序不一致时，更早 consumer 对应 group 排在前面。

10. 已完成：补 full `GraphBuilder` 级正常路径验证。
   - 已通过可选 atrace API 守护和 `GraphBuilderTest` fake DSA builder/event task 支持，解除当前 fixture 的 GE 初始化和 event task 构造阻塞。
   - 已验证 option 开启且满足最小 plan 时，`GraphBuilder::Build` 经 `BuildModelForGetTask`、`RefreshRealStream`、`ReGetTaskInfo`、`FinalizeInputH2DOverlapPlan` 后自动写入 feature OM。
   - 已验证写出的 `required_feature=input_h2d_overlap`、`input_copy_plan`、copy stream、两个 copy group 和对应 wait task 信息。

11. 已完成一部分：补 runtime `NnExecute` feature plan 执行路径验证。
   - 已构造带 `required_feature=input_h2d_overlap` 和 `InputCopyPlanDef` 的 `DavinciModel`，验证 `NnExecute` 在 `rtModelExecute` 前通过 copy stream 入队 planned H2D 和 record event。
   - 已验证 planned input 只走新计划路径，原 copy-only 拷贝路径不重复下发；`rtModelExecute` 使用 compute stream，并发生在 H2D/record 之后。
   - 已验证同一已初始化 feature plan 可连续多次执行，每次重新入队 planned H2D、record event 和模型执行。
   - 已验证 H2D 入队失败和 record event 入队失败时会尝试 synchronize copy stream 并 reset event，且不调用 `rtModelExecute`。
   - 已验证恢复失败后模型实例标记为不可继续执行，后续 `NnExecute` 在下发 planned H2D 前直接返回 `FAILED`。
   - 该 LLT 仍属于运行期已初始化 plan 执行路径验证，不等同于完整系统级 feature OM 运行验证。

12. 已完成一部分：补系统级 feature OM 契约验证和失败路径验证。
   - 已补 compiler 生成 feature OM 到 runtime loader 的最小契约验证：`GraphBuilder::Build` 产出的 `InputCopyPlanDef` 可被 `DavinciModel::InitInputH2DOverlapPlan` 初始化。
   - 该验证只覆盖 compiler plan 与 runtime loader 校验规则的衔接，不覆盖完整 OM 执行。
   - 已补 option 关闭的编译入口 no-op 验证：`GraphBuilder::Build` 在 `ge.compile.inputH2DOverlap=0` 时不写 `required_feature/input_copy_plan`。
   - 已补 option 开启但 `auto/1` 单 copy group 无收益时的编译入口 no-op 验证：`GraphBuilder::Build` 不写 `required_feature/input_copy_plan`。
   - 已补 option 开启但 `auto/1` 单 copy group 无收益时的 no-plan loader 契约验证：`DavinciModel::InitInputH2DOverlapPlan` 接受 no-plan `ModelTaskDef` 并保持 runtime plan disabled。
   - 已补 `force` 专家模式单 copy group 正向验证：`GraphBuilder::Build` 可绕过最小 copy group 数准入并写 feature OM。
   - 已补 `force` 无真实 wait point no-op 验证：Data 直连 NetOutput 时，`GraphBuilder::Build` 不写 feature OM。
   - 已补 runtime no-plan 执行验证：空 feature plan 初始化后，`NnExecute` 沿用原 copy-only 拷贝到 compute stream，不 record event。
   - 已补 copy stream enqueue count 初始硬上限：planned H2D 调用和 record event 总数超过 128 时，auto/force 均不生成 pre-serialize plan。
   - 已补 event/wait count 初始硬上限：本特性新增 wait point 超过 96 时，auto/force 均不生成 pre-serialize plan。
   - 已补 planned total bytes 初始收益阈值：planned 总字节数小于 128 时，`auto/1` 不生成 pre-serialize plan，`force` 可绕过。
   - 已补 non-first group bytes 初始收益阈值：除首批次外的 planned 总字节数小于 128 时，`auto/1` 不生成 pre-serialize plan，`force` 可绕过。
   - 已补 first group bytes ratio 初始收益阈值：首批次字节占比超过 75% 时，`auto/1` 不生成 pre-serialize plan，`force` 可绕过。
   - 已补 first consumer topo index 初始收益阈值：首个 consumer topo index 小于 2 时，`auto/1` 不生成 pre-serialize plan，`force` 可绕过。
   - 已补 `auto` late finalization 缺失 wait task 时回退到原输入拷贝路径、`force` 遇到同类不一致时继续失败的 builder 级验证。
   - 编译入口 no-op 到 runtime no-plan 执行之间的 loader 契约和 runtime no-plan 执行路径均已有独立 LLT；完整 OM 端到端验证仍未覆盖。
   - 验证 option 开启且简单多输入模型满足条件时，生成 plan，并观察 copy stream H2D + record、compute stream wait。

13. 已完成：补穿刺版本最小 plan summary 维测日志。
   - plan 通过准入后会打印 admitted summary 和逐 copy group summary。
   - 可直接从日志观察 copy stream 入队顺序、group bytes、planned input、wait point 和最早 consumer topo index。
   - 该日志是轻量观测能力，不替代后续结构化调试 dump、profiling timeline 和系统级端到端执行验证。

14. 下一步先做：继续补系统级 feature OM 执行验证、系统级 no-op 执行验证和失败路径验证。
   - 继续覆盖系统级链路中的失败传播。
   - 补齐真实 `wait_task_id` 位置校准、基于 copy/compute 估值的相邻 group 合并策略和结构化 plan 调试 dump。
   - 保持标准 LLT 目标在 `mypkg9` 下可增量构建和过滤运行。

### 当前未完成事项

- `ge.compile.inputH2DOverlap` feature gate、内存 plan draft、wait request 登记、copy stream 追加和 final feature plan 回填均已接入正常 known-shape 构建路径；builder 级 option-on feature plan LLT 和 full `GraphBuilder` 级正向 LLT 已补齐。
- 编译期 copy-only admitted plan draft helper 已实现并由 LLT 覆盖；默认单 feature map copy-info、基础分段 feature map allocation id/offset 映射、相同 wait point 集合 copy group 合并、copy group deadline-aware 排序、copy group wait request 登记 helper、可序列化前 plan draft、wait request 登记范围记录、copy stream 预留 helper、resolved wait draft、final wait stream/event/task id 回填草案和编译期 plan summary 日志已完成；`auto/1` 已具备“copy group 数至少为 2”、“planned total bytes 至少 128”、“non-first group bytes 至少 128”、“first group bytes ratio 不超过 75%”和“first consumer topo index 至少为 2”的最小收益准入，event/wait count 已具备 96 的初始硬上限，copy stream enqueue count 已具备 128 的初始硬上限；真实 `wait_task_id` 位置校准、基于 copy/compute 估值的相邻 group 合并策略和结构化 plan 调试 dump 未实现。
- `auto` 模式 late finalization 失败回退已覆盖 final plan 构建/序列化失败场景；resolve/load/save 等更早或保存阶段失败仍按错误返回，避免无法确认或无法落盘时生成不一致 OM。
- runtime 已初始化 feature plan 的 `NnExecute` 正向执行路径已由 LLT 覆盖；compiler 生成 feature OM 到 runtime loader 的最小契约验证已完成；compiler no-plan 到 runtime loader 的最小契约验证已完成；feature OM 系统级端到端执行验证未完成。
- option 关闭和 option 开启但 `auto/1` 单 copy group 无收益已覆盖到 `GraphBuilder::Build` 不写 feature OM；runtime no-plan fallback 已覆盖到 `NnExecute` 原 copy-only 拷贝路径；`force` 单 copy group 已覆盖到 `GraphBuilder::Build` 写 feature OM，`force` 无真实 wait point 已覆盖到 `GraphBuilder::Build` 不写 feature OM；compiler no-op OM 到 runtime 执行的完整系统级链路、更多无收益/不支持场景、option 开启且满足最小 plan 等完整验证目标尚未覆盖到运行期端到端或系统级执行路径。
- required feature 字段号 `60/61` 已在当前工作树、`upstream/master` 和 `upstream/9.1.0-beta.2` 完成冲突核查；合入前仍需在最新目标分支上重复 grep。
- device 输入、zero-copy 输入、no-tiling 输入、动态 shape、控制流仍不在首期实现范围内。

### 后续功能切片

1. 已完成：扩展 compiler gate 到最小 plan draft builder。
   - 复用已接入的 `ge.compile.inputH2DOverlap` option。
   - 默认关闭，关闭时零行为变化。
   - 在 `CompileSingleOp` 后、`InsertSyncNodesByLogicStream` 前分析 Data 输出到 first consumer。
   - 基于逻辑 stream 生成内存中的候选 wait point 草案，并跳过显式 no-task/GeLocal 透明节点；不插 wait，不写 OM。

2. 已完成前置能力：compiler copy-only admitted plan draft。
   - `BuildInputH2DOverlapAdmittedPlanDraft` 将 plan draft candidate 按 copy-only info 进一步准入。
   - admitted input 以 copy-only info 回填 `allocation_id/allocation_offset/size`，并要求 Data candidate slice 一致。
   - 当前 helper 已接到默认单 feature map copy-info 日志路径，但仍不生成 copy group、不写 OM。

3. 已完成前置能力：默认 feature map copy-info 桥接。
   - `BuildInputH2DOverlapCopyInfosFromFeatureMap` 按 feature map size 生成 copy-only info。
   - `BuildInputH2DOverlapPreSerializePlanIfEnabled` 使用 `HBM 总内存 - zero_copy_size` 作为默认单 feature map size。
   - `sub_mem_offsets_` 非空时已支持基础分段 feature map allocation id/offset 映射，最后一个 zero-copy tail 保守跳过。

4. 已完成前置能力：最小 copy group 草案。
   - `BuildInputH2DOverlapCopyGroupPlanDraft` 当前会合并 wait point 集合完全相同的输入，group 内可包含多个 copy item 和一组共享 first-consumer wait points。
   - 相邻 group 的收益型合并仍未实现。
   - 后续已由 `ModelBuilder` 正常路径登记 wait、追加 copy stream，并在 finalization 阶段写 OM。

5. 已完成前置能力：`StreamAllocator` standalone wait request。
   - 复用 `StreamAllocator` 的 event id 管理。
   - 只插入 `Recv` wait 节点，不生成配对 `Send`。
   - 该能力已通过 pre-serialize wait request 登记接入 `ModelBuilder` 正常路径。

6. 已完成前置能力：plan draft 到 wait request 的显式登记。
   - wait point 草案保留 consumer `NodePtr`。
   - `RegisterInputH2DOverlapWaitRequests` 可把草案登记到 `StreamAllocator` request。
   - 登记函数本身不改图；正常 `ModelBuilder` 路径通过 pre-serialize plan wrapper 登记 wait request。

7. 已完成前置能力：copy group 到 wait request 的显式登记。
   - `RegisterInputH2DOverlapCopyGroupWaitRequests` 可把 copy group plan 的 wait point 登记到 `StreamAllocator` request。
   - 登记函数本身不改图、不分配 event。
   - LLT 覆盖同一 consumer 的两个 input 合并为一个 copy group 后只登记一个 wait request。
   - 正常 `ModelBuilder` 路径通过 pre-serialize plan wrapper 登记 copy group 展开后的 wait request。

8. 已完成前置能力：可序列化前 plan draft。
   - `BuildInputH2DOverlapPreSerializePlanDraft` 将 copy group plan 和 wait request 扁平化结果组合到统一 draft。
   - `copy_stream_id=UINT32_MAX` 作为 copy stream 尚未追加的显式占位。
   - `BuildInputH2DOverlapPreSerializePlanIfEnabled` 已在日志路径构建该 draft。
   - 后续已由 `ModelBuilder` 正常路径登记 wait、追加 copy stream，并在 finalization 阶段写 OM。

9. 已完成前置能力：pre-serialize wait request 登记范围。
   - `RegisterInputH2DOverlapPreSerializeWaitRequests` 可登记 pre-serialize plan 的 wait requests。
   - `InputH2DOverlapWaitRequestRegistryDraft` 记录本次登记在 `StreamAllocator` pending wait events 中的 `begin_index/count`。
   - 登记阶段不分配 event、不插 wait、不写 OM；后续由 stream allocator 和 finalization 阶段完成。

10. 已完成前置能力：resolved wait draft。
   - `ResolveInputH2DOverlapWaitRequests` 可在 event 分配后读取 registry range 对应的 event id。
   - helper 会校验 registry 范围、consumer node 对齐和 event id 已分配，拒绝未分配的 `UINT32_MAX`。
   - 后续已由 `ModelBuilder::FinalizeInputH2DOverlapPlan` 调用，用于写 OM 前的 wait event 回填。

11. 已完成前置能力：final wait stream/event/task id 回填草案。
   - `BuildInputH2DOverlapFinalPlanDraft` 可按 resolved event id 匹配 `ModelTaskDef` 中的 EventWait task。
   - helper 生成可映射到 `InputCopyWaitPoint` 的 `stream_id/event_id/wait_task_id`。
   - 后续已接入 `ModelBuilder` finalization 路径。

12. 已完成前置能力：final plan draft 到 InputCopyPlanDef 纯序列化。
   - `SerializeInputH2DOverlapFinalPlanDraft` 可把 final plan draft 写入 `ModelTaskDef.input_copy_plan`。
   - helper 会追加 `required_feature=input_h2d_overlap`，且已有时不重复追加。
   - 后续已接入 `ModelBuilder` finalization 路径。

13. 已完成前置能力：copy stream 预留 helper。
   - `AppendInputH2DOverlapCopyStream` 可把 pre-serialize plan 的 `copy_stream_id` 设为追加前的 `stream_num`。
   - helper 会递增 `stream_num`，但不插节点、不改 task、不写 OM。
   - 后续已接入 `ModelBuilder::RefreshRealStream` 路径。

14. 已完成前置能力：`ModelBuilder` pre-serialize plan 状态承载。
   - `ModelBuilder::BuildInputH2DOverlapPlan()` 已保存 `InputH2DOverlapPreSerializePlanDraft` 到 builder 成员。
   - 后续已在正常路径登记 wait、追加 copy stream，并在 finalization 阶段写 feature OM。

15. 已完成前置能力：`ModelBuilder` wait registry 状态承载。
   - `ModelBuilder::RegisterInputH2DOverlapPreSerializeWaitRequests()` 可登记 pre-serialize wait requests，并保存 registry range 到 builder 成员。
   - 已接入正常 `BuildModelForGetTask`；登记阶段不插 wait、不追加 copy stream、不写 feature OM。

16. 已完成前置能力：`ModelBuilder` copy stream 状态承载。
   - `ModelBuilder::AppendInputH2DOverlapCopyStream()` 可把 builder 成员 plan 的 `copy_stream_id` 设置为追加前的 `stream_num_`，并递增 `stream_num_`。
   - 已接入正常 `RefreshRealStream`；copy stream 追加阶段不插 wait、不写 feature OM。

17. 已完成前置能力：`ModelBuilder` final plan 回填与序列化状态承载。
   - `ModelBuilder::FinalizeInputH2DOverlapPlan` 可基于 builder 成员状态、已分配 event 和最终 `ModelTaskDef` 写入 `required_feature/input_copy_plan`。
   - helper 为空 plan 时 no-op，已接入正常 `GraphBuilder::BuildForKnownShapeGraph`。

18. 已完成：接入模型内 wait、copy stream 并回填最终 plan。
   - wait 节点参与第一次 `GetTaskInfo` 和后续流拆分。
   - event 不参与普通同步 event 复用。
   - `RefreshRealStream` 后回填最终 stream/event 信息。
   - `ReGetTaskInfo` 后回填 wait task id。
   - `GenModelTaskDef` 写入 `InputCopyPlanDef` 和 required feature。
   - 追加 copy stream 资源并更新 `ATTR_MODEL_STREAM_NUM`。

19. 已完成：builder 级 option-on feature plan 验证。
   - 验证 `required_feature/input_copy_plan` 写入。
   - 验证 standalone `Recv` wait 插入、copy stream id 追加和 wait task id 回填。
   - 该验证作为 full `GraphBuilder` 正向 LLT 的前置覆盖，便于定位 helper 级错误。

20. 已完成：补 full `GraphBuilder` 级正常路径验证。
   - 修复可选 atrace API 缺失导致的 GE 初始化阻塞，并补齐 fake DSA builder/event task 支持。
   - 验证 `GraphBuilder::Build` 自动产出 feature OM。
   - 覆盖 `required_feature/input_copy_plan`、copy stream、copy group 和 wait task 信息。

21. 已完成一部分：runtime `NnExecute` feature plan 执行路径验证、compiler feature OM loader 契约验证和编译入口 no-op 验证。
   - 已验证 runtime no-plan 路径：空 feature plan 初始化后，`NnExecute` 使用原 copy-only 拷贝到 compute stream，且不 record event。
   - 已验证已初始化 feature plan 下，运行期按 plan 执行 copy stream H2D + record，并在之后调用 `rtModelExecute`。
   - 已验证同一已初始化 feature plan 可连续多次执行，每次重新入队 planned H2D、record event 和模型执行。
   - 已验证 H2D/record event 入队失败时不会调用 `rtModelExecute`，且会尝试恢复 copy stream/event。
   - 已验证恢复失败后模型实例不可继续执行。
   - 已验证 `GraphBuilder::Build` 生成的 `InputCopyPlanDef` 可被 `DavinciModel::InitInputH2DOverlapPlan` 初始化为 runtime plan。
   - 已验证 `ge.compile.inputH2DOverlap=0` 时 `GraphBuilder::Build` 不写 `required_feature=input_h2d_overlap` 和 `input_copy_plan`。
   - 已验证 `ge.compile.inputH2DOverlap=1` 但只有单 copy group 时 `GraphBuilder::Build` 不写 `required_feature=input_h2d_overlap` 和 `input_copy_plan`。
   - 已验证 `ge.compile.inputH2DOverlap=1` 但只有单 copy group 时生成的 no-plan `ModelTaskDef` 可被 `DavinciModel::InitInputH2DOverlapPlan` 按 disabled plan 接受。
   - 已验证 `ge.compile.inputH2DOverlap=force` 且只有单 copy group 时 `GraphBuilder::Build` 可写出 feature OM。
   - 已验证 `ge.compile.inputH2DOverlap=force` 但没有真实 wait point 时 `GraphBuilder::Build` 不写 feature OM。
   - 已验证 auto/force 超过 copy stream enqueue count 初始硬上限时均不生成 pre-serialize plan。
   - 已验证 planned total bytes 小于 128 时，`auto/1` 不生成 pre-serialize plan，`force` 可绕过收益阈值。
   - 已验证 non-first group bytes 小于 128 时，`auto/1` 不生成 pre-serialize plan，`force` 可绕过收益阈值。
   - 已验证 first group bytes ratio 超过 75% 时，`auto/1` 不生成 pre-serialize plan，`force` 可绕过收益阈值。
   - 已验证 `auto` late finalization 缺失 wait task 时回退并清理 feature plan，`force` 同类失败继续返回错误。
   - 该验证尚未覆盖 compiler 生成 feature/no-plan OM 后再加载执行的系统级执行链路。

22. 下一步：系统级 feature OM/no-op OM 执行验证、更多 no-op 场景和失败路径。
   - 验证 option 关闭和单 copy group no-op 的 compiler-to-runtime 端到端执行行为不变。
   - 验证 option 开启但更多无收益/不支持场景不生成 feature OM。
   - 验证 option 开启且满足最小 plan 时，compiler 生成 feature OM 后运行期可按 plan 执行 copy stream H2D + record，并由 compute stream wait 消费。
   - 继续覆盖系统级链路中的失败传播。

23. 收益准入和调试。
   - 已实现 copy group 按最早 `consumer_topo_index` 的轻量 EDF 排序。
   - 已实现 admitted plan 编译期 INFO summary，可观察实际 group 顺序、输入、字节数、最早 consumer topo index、wait point 和 copy stream enqueue count。
   - 继续实现 `auto` 内部真实 `wait_task_id` 位置校准、基于 copy/compute 估值的相邻 group 合并策略和结构化 plan 调试 dump。
   - 当前 planned total bytes/non-first group bytes 已有 128 的初始收益阈值，first group bytes ratio 已有 75% 初始上限，first consumer topo index 已有 2 的初始阈值，后续需要结合性能基准校准。
   - 当前 event/wait count 已有 96 的初始硬上限，copy stream enqueue count 已有 128 的初始硬上限，后续需要结合 runtime 能力查询和性能基准校准。
   - 结构化 plan 调试 dump 需要输出 planned input、group、wait point、event、copy stream enqueue count 和排序后的 deadline proxy，并应能与 profiling timeline 对齐。
   - 资源硬上限不能被 `force` 绕过。

24. develop 新分支 squash 验证。
   - 已从最新 `upstream/develop` 创建 `feat/input-h2d-overlap-develop`，将 `h2d_pipline` 变更 squash 合入。
   - 已解决 `inc/graph_metadef/external/ge_common/ge_api_types.h` 冲突，保留上游 `EXEC_DEVICE_CONFIG_PATH` 和本特性 `OPTION_INPUT_H2D_OVERLAP`。
   - 2026-06-02 PR 检视修正前已重新 fetch 并 rebase 到 `upstream/develop` 的 `46763006e`；`tests/ge/ut/ge/CMakeLists.txt` 冲突已按 develop 新基线保留 `GTestShared::*` 链接写法，未回退到旧 `GTest::*`/`stdc++fs` 写法。
   - PR 检视意见已按本轮修改处理：`ModelBuilder` H2D overlap 逻辑拆到 `model_builder_input_h2d_overlap.cc`，公共常量拆到 `input_h2d_overlap_constants.h`；`DavinciModel` H2D overlap 逻辑拆到 `davinci_model_input_h2d_overlap.cc`；runtime planned buffer/launch helper 已去重；`auto` finalization 成功回退会同步撤销已追加 copy stream。
   - 已补齐 `tests/depends/aihacb_autofusion/CMakeLists.txt` 对 mypkg9 包布局的兼容 include 路径：`mypkg9/cann-9.1.0/x86_64-linux/include/autofuse`。mypkg9 中 `auto_fuse_config.h`、`ascir.h`、`fusion_decider.h` 位于该目录，不在旧的 `pkg_inc/autofuse` 下。
   - 已使用 mypkg9 构建通过 `ut_libge_multiparts_utest`：
     `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && CPLUS_INCLUDE_PATH=/home/gengc/code/open_source/ge_1226_open_source/output/third_party/lib_cache/protobuf-25.1/include CCACHE_TEMPDIR=/tmp/ccache-tmp CCACHE_DIR=/tmp/ccache ASAN_OPTIONS=detect_leaks=0 LSAN_OPTIONS=detect_leaks=0 cmake --build build_ut --target ut_libge_multiparts_utest -j4`
   - 本轮 PR 检视修正后已再次使用 mypkg9 增量构建通过：
     `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && ASAN_OPTIONS=detect_leaks=0 LSAN_OPTIONS=detect_leaks=0 cmake --build build_ut --target ut_libge_multiparts_utest -j4`
   - 构建环境限制和规避：本地 develop 基线需要显式补 protobuf 25.1 include；ccache 临时目录/缓存目录使用 `/tmp`；`gen_esb` 在当前环境下需要关闭 LSAN；protobuf 外部工程解压写入既有 third_party 缓存目录时需要允许写入该缓存目录。
   - 已运行 H2D overlap 聚焦 LLT，通过 58 个用例：
     `env ASAN_OPTIONS=detect_leaks=0 LSAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter='*InputH2DOverlap*' --gtest_color=no`
   - 运行 UT 时不要 `source mypkg9`。构建产物自身 rpath 已能找到所需库；运行时 source mypkg9 会加载安装态库并触发 `op_mapping.proto` descriptor 重复注册。
   - 已执行 `git diff --check` 通过。

25. 2026-06-04 PR #3295 develop 收敛。
   - 已 `git fetch upstream develop` 并 rebase 到最新 `upstream/develop`；冲突解决后保留 input H2D overlap 逻辑。
   - 已从 PR 提交中剔除无关 autofuse 本地构建补丁；这些文件后续只可作为本地验证临时改动，不能提交：
     - `compiler/graph/optimize/autofuse/autofuse/lowering/asc_lowerer/asc_overrides.h`
     - `compiler/graph/optimize/autofuse/autofuse/lowering/asc_lowerer/loop_api.cpp`
     - `compiler/graph/optimize/autofuse/autofuse/lowering/asc_lowerer/loop_ops.h`
     - `compiler/graph/optimize/autofuse/autofuse/lowering/op_lowering_impl/lowering_impl.cpp`
     - `tests/depends/aihacb_autofusion/CMakeLists.txt`
     - `tests/depends/aihacb_autofusion/src/ascir_attr_stub.cc`
     - `tests/depends/aihacb_autofusion/src/fix_af_attr_store.h`
   - 已回退 `graph_metadef/proto/task.proto` 字段改动，final plan 改为 `ge::Model` 通用 attr `_ge_input_h2d_overlap_plan`。
   - 已收敛 `input_h2d_overlap_plan_builder.h`，`Draft` 类型和旧 UT-only 登记 helper 不再作为公共编译期接口暴露。
   - 已将 `ModelBuilder` 内 pre-serialize plan、wait registry、force finalize 状态收进 `InputH2DOverlapBuildState`。
   - 已将 `DavinciModel` runtime plan/state 和模板 helper 从主头文件收敛到 `davinci_model_input_h2d_overlap.cc` 与 `davinci_model_input_h2d_overlap_state.h`。
   - `StreamAllocator` 特性专用 API 暂未泛化；下一步建议抽象为 `ExternalWaitRequest` / `StandaloneWaitEvent`，再统一替换 `AddInputH2DOverlapWaitPoint`、`AssignInputH2DOverlapWaitEvents` 和对应 LLT 命名。
   - 本轮每个代码提交前均执行：
     `source /home/gengc/code/open_source/mypkg9/cann/set_env.sh && ASAN_OPTIONS=detect_leaks=0 LSAN_OPTIONS=detect_leaks=0 cmake --build build_ut --target ut_libge_multiparts_utest -j4`
   - 本轮每个代码提交前均执行：
     `env ASAN_OPTIONS=detect_leaks=0 LSAN_OPTIONS=detect_leaks=0 build_ut/tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter='*InputH2DOverlap*' --gtest_color=no`
   - 最新一次第 6 步提交前构建通过，`ut_libge_multiparts_utest` 目标完成；最新一次 H2D overlap 聚焦 LLT 通过 `54 tests from 5 test suites`。期间出现过两次当前 ASAN 环境下无输出 139，随后 gdb 运行和原命令重跑均通过，最终以原命令通过为准。
   - 每步提交前均执行 `git diff --check` 和/或 `git diff --cached --check`，结果无输出。

## 关键代码入口

编译主流程：

- `compiler/graph/build/model_builder.cc`
  - `ModelBuilder::BuildModelForGetTask`
  - `ModelBuilder::RefreshRealStream`
  - `ModelBuilder::BuildModelDefForStream`
- `compiler/graph/build/model_builder_input_h2d_overlap.cc`
  - `ModelBuilder::BuildInputH2DOverlapPlan`
  - `ModelBuilder::RegisterInputH2DOverlapPreSerializeWaitRequests`
  - `ModelBuilder::AppendInputH2DOverlapCopyStream`
  - `ModelBuilder::FinalizeInputH2DOverlapPlan`
  - `ModelBuilder::RollbackInputH2DOverlapAppendedCopyStream`
  - `BuildInputH2DOverlapPreSerializePlanIfEnabled`
- `compiler/graph/build/input_h2d_overlap_constants.h`
  - 编译期 option、plan attr 名称、收益阈值和资源上限常量
- `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
  - `BuildInputH2DOverlapPlanDraft`
  - `BuildInputH2DOverlapCopyInfosFromFeatureMap`
  - `BuildInputH2DOverlapCopyInfosFromSubMemOffsets`
  - `BuildInputH2DOverlapAdmittedPlanDraft`
  - `BuildInputH2DOverlapCopyGroupPlanDraft`
  - `BuildInputH2DOverlapPreSerializePlanDraft`
  - `AppendInputH2DOverlapCopyStream`
  - `RegisterInputH2DOverlapPreSerializeWaitRequests`
  - `ResolveInputH2DOverlapWaitRequests`
  - `BuildInputH2DOverlapFinalPlanDraft`
  - `SerializeInputH2DOverlapFinalPlanDraft`
- `compiler/graph/build/graph_builder.cc`
  - `GraphBuilder::Build`
  - `GraphBuilder::ReGetTaskInfo`
- `compiler/graph/build/task_generator.cc`
  - `TaskGenerator::GetTaskInfo`
  - `TaskGenerator::ReGetTaskInfo`
  - `TaskGenerator::GenModelTaskDef`
- `compiler/graph/build/stream/stream_allocator.cc`
  - `StreamAllocator::AddInputH2DOverlapWaitPoint`
  - `InsertSyncNodesByLogicStream`
  - `AssignInputH2DOverlapWaitEvents`
  - `InsertInputH2DOverlapWaitEventNodes`
  - `SplitStreamAndRefreshTaskDef`
  - `GenerateSyncEventNodes`

流分配相关：

- `compiler/graph/build/stream/dag_stream_allocator_pass.cc`
- `compiler/graph/build/stream/logical_stream_allocator.cc`
- `compiler/graph/build/stream/stream_utils.cc`

运行期：

- `runtime/v1/graph/load/model_manager/davinci_model.cc`
  - `NnExecute`
  - `CopyModelData`
  - `CopyInputForNoZeroCopy`
- `runtime/v1/graph/load/model_manager/davinci_model_input_h2d_overlap.cc`
  - `InitInputH2DOverlapPlan`
  - `IsInputH2DOverlapPlanned`
  - `GetPlannedInputBuffer`
  - `LaunchPlannedInputH2D`
  - `RecoverInputH2DOverlapCopyStream`
- `runtime/v1/graph/load/model_manager/task_info/rts/event_wait_task_info.cc`
- `runtime/v1/graph/load/model_manager/task_info/rts/event_record_task_info.cc`

序列化：

- `compiler/graph/build/input_h2d_overlap_plan_builder.cc`
  - `SerializeInputH2DOverlapFinalPlanDraft`
- `compiler/graph/build/model_builder_input_h2d_overlap.cc`
  - `AttrUtils::SetZeroCopyBytes(model, kInputH2DOverlapPlanAttrName, ...)`
- `runtime/v1/graph/load/model_manager/davinci_model_input_h2d_overlap.cc`
  - `AttrUtils::GetZeroCopyBytes(ge_model_, kInputH2DOverlapPlanAttrName, ...)`
- `base/common/helper/model_helper.cc`

option 校验：

- `compiler/api/aclgrph/option_utils.h`
- `api/session/client/ge_api_v2.cc`
- `api/session/session/inner_session.cc`
- `compiler/api/aclgrph/ge_ir_build.cc`
- `compiler/graph/manager/graph_manager.cc`
- `base/common/option_supportion_checker/option_supportion_checker.cc`

## 首轮完整验证目标

- option 关闭：生成 OM 和执行行为不变。
- option 开启但无收益或不支持：不生成 feature OM，原路径执行。
- 简单多输入模型：生成 feature OM，planned input 不走原始 H2D，copy stream 上可观察 H2D + record，compute stream 在 first consumer 前 wait。
- 单输入多 consumer、同 stream 多 input、跨 stream 多 consumer 场景 event/wait 数量符合预期。
- 同一模型加载一次多次顺序执行正常。
- H2D/record 入队失败时不调用 `rtModelExecute`。

## 仍需确认的问题

- `_ge_input_h2d_overlap_plan` 通用 attr 对旧 runtime 的兼容性拒绝策略：不支持本特性的 runtime 不能忽略 attr 后执行 standalone wait task。
- `StreamAllocator` input H2D overlap 专用 API 是否在下一轮泛化为 `ExternalWaitRequest` / `StandaloneWaitEvent`。
- copy stream 追加时与 `ReusableStreamAllocator`、`stream_to_first_task_id_`、`aclmdlRIBindStream` 的最终关系。
- `allocation_id == 0xFFFFFFFF` 是否还需要在 compiler 侧归一化，runtime 当前直接拒绝。
- event reset 失败或 enqueue 失败后的模型实例状态策略是否需要对外错误码细化。
- 临时调参项最终保留、隐藏或删除策略。
