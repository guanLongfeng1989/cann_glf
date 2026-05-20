# autofuse 支持离线推理 — 设计方案 v2

> 本文档遵循 `docs/guidelines/design_document_template.md` 模板章节排布。
> "整体介绍"段承载"现状机制走读 + 端到端流程设计"两部分。
> 关联资料：`docs/autofuse_offline/autofuse支持离线推理需求`；产出过程稿见 `_v2_draft.md`。

---

# 简介

## 目的

本文档描述 GE 项目 autofuse 特性从在线（Session）场景扩展到离线（ATC + ACL）场景的需求与设计，作为评审、编码、UT/ST 开发与验收依据。读者：GE 编译器 / Runtime / ATC-ACL 接口 / 测试开发同学；评审方：GE 架构组、graph-autofusion 仓 owner。

## 范围

**包括**：
- ATC 编译期产出"兜底原始路径 + autofuse 优化路径"双能力 om
- ACL 加载期识别 om 内 guard so / 子图 so 集合并组织成节点级查询表
- ACL 执行期 autofuse 节点 miss 时整图切兜底（C1 实现位置）
- 跨特性影响分析、五类风险、UT/ST 设计
- D5 数据采集打点（为 v1.1 节点级降级决策准备）

**不包括**：
- autofuse 自身 codegen 后端实现（属于 `graph-autofusion/` 仓）
- arm 目标交叉编译能力（MVP 退化为只产兜底 om）
- 区间 hint_shape 语法（`B:1~16@4`）—— v1.1 透明升级
- `--max_om_size` 等用户对 om 大小细粒度控制接口
- 算子级 / 节点级降级（Phase 2 独立排期）

---

# 总体概述

## 软件概述

### 项目介绍

autofuse 当前只在 **在线场景**（应用调用 GE Session 接口）下可用：用户传入真实输入数据，GE 在第一次执行时用这次的形状做符号泛化、生成融合优化的执行代码并缓存；后续推理输入只要落在已缓存的形状空间内就能命中加速路径，否则会**在线重新编译**。

业务团队希望把同样的优化收益带到 **离线场景**：用户通过 ATC 把模型编译成 om 文件，部署到端侧 / 车载 / 数据中心，由 ACL 推理引擎加载执行。离线场景的根本约束是**运行时不允许重新编译**——所有可能用到的执行路径都必须在 ATC 编译期完成。

需求来源：`docs/autofuse_offline/autofuse支持离线推理需求`。对标对象（需求文档明确）：autofuse 本身对标 PyTorch Inductor；GE 离线场景对标 AOT Inductor (AOTI) + TensorRT。

### 产品环境介绍

本特性是 GE 编译器与 Runtime 的组合特性，与外部组件关系：

```
                   ┌─────────────────────────┐
                   │  graph-autofusion 仓    │
                   │  (autofuse codegen 后端) │
                   └────────────┬────────────┘
                                │ 提供 codegen API
                                ▼
┌──────────┐    ┌─────────────────────────────┐    ┌──────────┐
│  ATC 工具 │ → │  GE 编译器                   │ → │  om 文件  │
│  (CLI)   │    │  - 产出兜底原始路径           │    │ (1 file)  │
└──────────┘    │  - 调用 autofuse 产 guard so │    └─────┬────┘
                │    + 子图 so                 │          │
                │  - 用 SoBinType::kAutofuse  │          │
                │    通道打包                  │          │
                └─────────────────────────────┘          │
                                                          ▼
                                              ┌─────────────────────┐
                                              │  ACL Runtime (RT2.0) │
                                              │  - 识别双路径        │
                                              │  - 节点级 guard match│
                                              │  - miss 切兜底       │
                                              └──────────┬──────────┘
                                                         │
                                                         ▼
                                                   用户推理结果
```

外部依赖：
- **graph-autofusion 仓**：提供 autofuse codegen 后端能力。本特性所依赖能力 = "ATC 上下文（无 session、无 device stream、无运行时内存分配）下能跑通 codegen 并产出 guard so + 子图 so"（阻塞项 B1）
- **ATC 工具链**：本仓 `api/atc/main_impl.cc` 入口（已有 `--input_hint_shape` 命令行解析能力）
- **ACL Runtime**：本仓 `runtime/v2/`（基于 RT2.0 / ModelV2Executor / Hybrid 路径）
- **om 容器**：本仓 `base/common/model/`、`base/common/helper/`（复用现有 `GeRootModel.subgraph_instance_name_to_model_` 承载双模型）

**目标硬件**：Atlas A3 训练系列产品 / Atlas A3 推理系列产品 / Atlas A2 训练系列产品 / Atlas A2 推理系列产品

## 软件功能

业务目标：**让 ATC 编译出的 om 文件，在 ACL 加载执行时也能享受 autofuse 的融合优化收益；并且保证无论运行时输入是什么合法形状，推理都不会失败。**

软件功能高层列表（详细见"功能需求"章节）：

| 编号 | 功能名（业务语言） |
|---|---|
| F1 | ATC 编译期产出双路径 om（兜底 + autofuse） |
| F2 | om 内承载兜底 + autofuse 双模型（不引入新文件） |
| F3 | guard so 进 om 并通过现有 SoBin 通道收发 |
| F4 | ACL 加载期组织节点级 DispatcherTable |
| F5 | 执行期节点级 guard match + miss 切兜底（C1 实现位置） |
| F6 | arm cross-compile 退化为只产兜底（不阻塞特性） |
| F7 | D5 数据采集：hit/miss 比例与浪费量上报 msprof |

## 设计约束

| 编号 | 约束 | 来源 |
|------|------|------|
| **C1** | guard miss 必须 fallback 到兜底子模型整图执行，**不允许报错** | 业务侧不能接受推理报错；hint_shape 只能覆盖典型形状 |
| **C2** | autofuse codegen 的 arm 交叉编译能力 **TBD**（MVP 不实现） | 依赖 graph-autofusion 仓后端能力，时间未对齐 |
| **C3** | om 体积可配置上限暂不支持；用户通过 hint_shape 范围控制 om 大小 | priority 是运行时统计量，编译期不存在；任何"按 priority 裁剪"方案在 ATC 期无数据来源 |
| **C4** | GE 执行链路统一走 RT2.0；本特性所有运行时逻辑挂在 `runtime/v2/` | 项目级约束（`docs/architecture/constraints/rt2_runtime.md`） |
| **C5** | `inc/graph_metadef/` 不做未授权改动；本特性所有元数据扩展走"复用现有字段 + 命名约定"路线 | AGENTS.md `graph_metadef.md` 约束 |
| **C6** | 旧 om（无 `kAutofuse` SoBin）100% 向后兼容；旧 ATC 脚本（无 hint_shape）100% 兼容 | 兼容性硬要求 |
| **C7** | 离线场景禁止运行时编译；所有可能用到的执行路径必须 ATC 期编完入 om | 离线场景固有约束 |

## 假设和依赖关系

**前置阻塞项**（详细行动方案见"软件设计 / 错误处理"段中"详细设计阶段未决项"）：

| 编号 | 阻塞问题 | 状态 |
|---|---|---|
| **B1** | autofuse codegen 在 ATC 上下文（无 session、无 device stream、无 aclrtMalloc）能否跑通 | **未确认，必须 spike** |
| **B2** | autofuse codegen 用 hint_shape 构造的符号化 GeTensor 作为输入时的行为 | **未确认，与 B1 同 spike** |
| **B3** | guard so 是否真的可以脱离 ComputeGraph 上下文独立加载（落盘成文件后再 dlopen） | **未确认，GE 侧可自验** |
| **B4** | `GeRootModel.subgraph_instance_name_to_model_` save/load 路径是否支持任意 instance_name key | **未确认，GE 侧可自验** |

**已就绪依赖**：

| 依赖 | 状态 |
|------|------|
| `SoBinType::kAutofuse` 通道（save/load 链路） | 已就绪（`op_so_bin.h:30`、`ge_root_model.cc:451-467`） |
| `GuardCheckFunc` ABI（不依赖 stream / session_id / 内存分配器） | 已就绪（`guard_codegen.h:20-25`） |
| `GuardCheckFuncCaller::Match` 实现 | 已就绪（`guarded_execution_point.cc:37-58`，可 100% 复用） |
| ATC `--input_hint_shape` 解析 | 已就绪（`api/atc/main_impl.cc:1892`） |
| 离线 ST 入口 | 已就绪但注释（`tests/ge/st/testcase/test_autofuse_offline.cc::CheckLoadAutofuseSo`，注释说"两仓合并时再打开"） |

---

# 特性 1：autofuse 离线推理 — 需求分析与设计

## 整体介绍

> 本段把"被扩展能力的现状机制走读"与"本特性引入的端到端流程"合并描述，作为后续功能需求与软件设计的引子。

### 现状：autofuse 在线场景三阶段机制

**用户接口**：`UserGraphsManager::AddGraph()` / `RunGraphAsync()` @ `api/session/jit_execution/user_graphs_manager.h:24,28,30`。**关键事实**：Session 不接受 hint_shape——`user_graphs_manager.h` / `compile_context.h` / `jit_executor.h` 均无 hint_shape 字段。在线场景 autofuse 看到的是**真实输入 tensor**，由真实 tensor 的 shape 触发符号泛化。

**编译期**（步骤序列）：

| 步骤 | 位置 | 做什么 |
|---|---|---|
| C-S1 接收用户调用 | `jit_executor.cc:355` `ProcessAndExecuteGraphAsync()` | 用户首次 Run，进入编译路径 |
| C-S2 构造编译输入 | `jit_executor.cc:113-127` `BuildCompileInputs()` | 真实 `gert::Tensor` → `Tensor` |
| C-S3 查/建 GEP | `guard_cache.cc:47` `FindOrCreateGuarded()` | 在 cache（10 槽 LRU）里查；miss 则 new GEP |
| C-S4 编译子图 | `jit_executor.cc:441-449` `compile_context_.Compile()` | autofuse codegen 产生子图 so，落盘到节点 `bin_file_path` 属性 |
| C-S5 生成 guard 代码 | `compiler/graph/optimize/symbolic/codegen/guard_codegen.h:35` | 符号推导阶段把不可推导点生成 guard 表达式 → codegen 成 guard so → 存入 `ComputeGraph` 属性 `_guard_check_so_data` |
| C-S6 加载 guard so | `guarded_execution_point.cc:60-81` | memfd_create → dlopen → dlsym `GuardCheckFunc` |
| C-S7 加载子图 so | `jit_executor.cc:454,461` `compile_context_.Load()` | 子图 so 注册到 GraphManager |

**加载期**：在线场景下"加载期"与"编译期"是连续的（JIT），无独立加载步骤。Session 不涉及 `ModelV2Executor`，直接对接 `GraphManager`。**离线场景需要新设计的就是这一段**。

**执行期**：

| 步骤 | 位置 | 做什么 |
|---|---|---|
| E-S1 用户 Run | `RunGraphAsync()` | 用户传真实输入 |
| E-S2 查 GEP cache | `guard_cache.cc:25-41` `FindGuardedExecutionPoint()` | 对每个缓存的 GEP 调 `Match`；hit 则 `priority++` 并返回 |
| E-S3 调 guard | `guarded_execution_point.cc:37-58` `GuardCheckFuncCaller::Match()` | 调 dlsym 得到的 `GuardCheckFunc(tensors, num, reason, reason_size)` |
| E-S4a hit | `jit_executor.cc:384` `ExecuteGraphWithStreamAsync()` | 走对应已编译子图 |
| E-S4b miss | `jit_executor.cc:441-449` `CompileAndLoad()` | **运行时重新编译**——这能力不能搬到离线 |

**关键事实**：
- `GuardCheckFunc` ABI（`guard_codegen.h:20-25`）= `bool (gert::Tensor**, size_t, char_t*, size_t)`，**不依赖** `aclrtStream` / `session_id` / 内存分配器，guard match 是纯计算 → **离线可 100% 复用**
- `priority_`（`guarded_execution_point.h:71`）是**运行时 hit 自增**的统计量，**编译期不存在** → 任何"按 priority 裁剪 om"方案在 ATC 期无数据来源

### 本特性引入的端到端流程

**编译流程（ATC）**：

```
[C1] 解析 ATC 命令行 (复用 api/atc/main_impl.cc)
      ↓ 输出：解析后的 hint_shape / target arch
[C2] 编译兜底原始路径 ★ 新增
      ↓ 关闭 autofuse 走原 GE 编译流程产兜底 GeModel（覆盖所有合法输入）
      ↓ rationale: C1 要求 miss 时必须有可执行体兜底
[C3] 编译 autofuse 路径 ★ 新增（依赖 B1/B2 确认）
      ↓ 在 ATC 上下文调 autofuse codegen，hint_shape 中每个点产出 (guard so + 子图 so)
      ↓ 失败处理：若 graph-autofusion 不支持 ATC 上下文，本节点跳过 → 走 [C6] 退化
[C4] 收集 SoBin (复用 CheckAndSetAutofuseSo + 扩展收集 guard so)
[C5] 写 om 文件 (复用 GeRootModel.subgraph_instance_name_to_model_["__fallback__"] 承载兜底)
[C6] arm 退化 (target=arm 时 [C3] 跳过)
      ↓ 输出：om（含或不含 autofuse 路径）
```

**加载流程（ACL）**：

```
[L1] aclmdlLoadFromFile (复用)
[L2] 反序列化 GeRootModel (复用 + 扩展识别 guard so 子类)
[L3] 构造两份 ModelV2Executor ★ 新增 (兜底 + autofuse)
[L4] 加载 guard so → DispatcherTable ★ 新增 (复用 GuardCheckFuncCaller::LoadGuardCheckFunc)
[L5] 注册子图 so 到 AscBackend kernel (复用 autofuse_op_kernel.cc:57)
```

**执行流程（ACL Infer）**：

```
[E1] aclmdlExecute (复用)
[E2] 走 autofuse_executor (复用 RT2.0)
[E3] 节点级 guard match ★ 新增 (复用 GuardCheckFuncCaller::Match @ guarded_execution_point.cc:37)
      ↓ 按 guard_func_list 顺序逐个调 GuardCheckFunc；命中即停止；全 miss 标记切兜底
[E4a] hit → 走对应子图 so (复用 autofuse_op_kernel.cc:57)
[E4b] miss_signal → 立即切兜底 ★ 新增 ★ C1 实现位置
      ↓ 放弃 autofuse_executor 中间状态；切到 fallback_executor 整图重跑
[E5] 数据采集 ★ 新增 (F7)
      ↓ msprof 打点：hit_index / total_guard_count / fallback_trigger_node_id / nodes_executed_before_switch
```

**流程闭环检查**：编译产物 om 文件被加载流程 [L1] 接住；加载产物（两份 ModelV2Executor + DispatcherTable）被执行流程 [E2]/[E3]/[E4b] 接住；用户输入 → [E1] → [E2] → [E3] → (E4a 或 E4b) → 用户输出。无悬空节点。

## 功能需求

### F1 — ATC 编译期产出双路径 om

1. **介绍**：保证任意一次 ATC 调用都至少产出兜底路径；当用户传入 `--input_hint_shape` 且 target arch 支持时额外产出 autofuse 路径。**来源流程节点**：C2、C3、C5。

2. **输入**：
   - 来源：ATC 命令行参数（`--input_hint_shape`、`--host_env_cpu` 等已有选项）+ 原始模型文件
   - 数量：1 份原始模型；hint_shape 维度数等于模型动态维度数
   - 度量单位：维度大小（整数）
   - 时间要求：编译期（非运行时）
   - 有效范围：hint_shape 中每个值 ≥ 1；非法直接报错退出

3. **处理**：
   - A. 输入有效性：fail-fast 校验 hint_shape 整数有效性；hint_shape 与 `--dynamic_dims` 同时指定时 fail-fast
   - B. 操作次序：先编译兜底原始路径（C2）→ 后调用 autofuse 编译 autofuse 路径（C3）。**次序硬约束**：兜底必须先成功才能进 autofuse；autofuse 失败不影响兜底
   - C. 异常处理：
     - autofuse 编译失败 → 记录 WARNING，om 只含兜底（与 arm 退化等价）
     - 兜底编译失败 → ATC 报错退出（兜底是 C1 必需）
   - D. 算法：C2 走现有 GE Pass 链；C3 走 graph-autofusion 仓 codegen
   - E. 输出有效性：om 序列化前校验"至少包含兜底 GeModel"

4. **输出**：
   - 输出到何处：标准 om 文件（用户指定路径）
   - 数量：1 个 om 文件
   - 时序：ATC 命令结束时
   - 错误消息：`[ATC ERROR] autofuse offline: fallback model compile failed`（兜底失败）/ `[ATC WARNING] autofuse offline: optimization path skipped (reason: <...>)`（仅 autofuse 失败）

### F2 — om 内承载兜底 + autofuse 双模型

1. **介绍**：用一个 om 文件同时承载两份执行能力，对用户透明。**来源流程节点**：C5、L2。

2. **输入**：兜底 GeModel + autofuse GeModel（可选）+ SoBin 列表

3. **处理**：
   - A. 双模型承载方式：复用 `GeRootModel.subgraph_instance_name_to_model_`，约定 key `"__fallback__"` 承载兜底；现有 root_graph 承载 autofuse 版本
   - B. **不修改** `inc/graph_metadef/`（C5）；仅在 GE 内部约定 key 名
   - C. 异常处理：load 时若 `__fallback__` key 不存在 → 视为旧 om（C6）；若仅 `__fallback__` 存在 → 视为退化 om（无 autofuse），dispatcher 不启用
   - D. SoBin 元数据扩展走 so_name 命名约定（不改 OpSoBin 结构）：`<node>_guard.so` vs `<node>_subgraph.so`

4. **输出**：标准 om 文件；旧 om reader 不感知 `__fallback__` key 的特殊语义

### F3 — guard so 进 om 并通过 SoBin 通道收发

1. **介绍**：当前 guard so 只存活于 ComputeGraph 属性 `_guard_check_so_data` 内存中，需要让它跨进程跨设备。**来源流程节点**：C4、C5、L2。

2. **输入**：编译期产出的 guard so 字节流 + autofuse 节点 id

3. **处理**：
   - A. ATC 期收集：扩展 `CheckAndSetAutofuseSo` @ `ge_root_model.cc:451`，同时扫描节点的 `bin_file_path`（子图 so）与 ComputeGraph 属性 `_guard_check_so_data`（guard so）来源
   - B. 命名约定：guard so → `<autofuse_node_id>_guard.so`；子图 so → `<autofuse_node_id>_subgraph.so`
   - C. 容器：复用现有 `SoBinType::kAutofuse` 枚举值，不新增类型
   - D. ACL 期识别：扩展 `model_helper.cc` 的 LoadOpSoBin 路径，按 so_name 后缀区分 guard / 子图

4. **输出**：om 内 SoBin 列表多了 guard so 子集；旧 ACL 不识别新命名约定时退化为"只识别子图 so"（dispatcher 不启用）

### F4 — ACL 加载期组织节点级 DispatcherTable

1. **介绍**：把 guard so 集合按 autofuse 节点组织起来，供执行期 O(1) 查找。**来源流程节点**：L4。

2. **输入**：F3 解析出的 guard so 集合（含 `autofuse_node_id` 元信息）

3. **处理**：
   - A. 内存数据结构：`map<autofuse_node_id, vector<GuardCheckFunc>>`
   - B. guard so 加载：复用 `GuardCheckFuncCaller::LoadGuardCheckFunc` @ `guarded_execution_point.cc:60`（memfd_create + dlopen + dlsym）
   - C. 异常处理：单个 guard so 加载失败 → 跳过该 guard，WARNING 日志；若 autofuse 节点的所有 guard so 都失败 → 该节点退化为永远 miss（自然走兜底）
   - D. 注册位置：`runtime/v2/engine/aicore/autofuse_dispatcher/`（新增子模块）

4. **输出**：DispatcherTable 内存对象；profiling 打点 `DispatcherTable.LoadTime`

### F5 — 执行期节点级 guard match + miss 切兜底（C1 实现位置）

1. **介绍**：核心运行时行为。**来源流程节点**：E3、E4a、E4b。

2. **输入**：每个 autofuse 节点的输入 tensor + DispatcherTable 中该节点对应的 guard 列表

3. **处理**：
   - A. 节点级 match：执行到 autofuse 节点时，按 DispatcherTable[node_id] 的 guard 列表顺序逐个调 `GuardCheckFunc(tensors, num, reason, reason_size)`
   - B. 命中策略：第一个返回 true 的 guard 即命中，停止遍历，跳到对应子图 so 执行
   - C. **全 miss 处理（C1）**：抛 `miss_signal` 到 RT2.0 ExecuteGraph 主循环 → 主循环放弃 autofuse_executor 中间状态 → 切到 fallback_executor 整图重跑
   - D. 异常处理：guard so handle 失效 → 跳过该 guard 继续；所有 guard 失效 → 触发 miss_signal（自然走兜底）
   - E. **禁止任何 return error 路径**（C1）

4. **输出**：节点执行结果（hit 时）或 miss_signal（miss 时）；最终用户拿到的推理结果数值与原始 om 一致（误差 ≤ 1e-5）

### F6 — arm cross-compile 退化为只产兜底

1. **介绍**：让 arm 目标不阻塞特性。**来源流程节点**：C6。

2. **输入**：ATC 命令行 `--host_env_cpu` 参数

3. **处理**：
   - A. 识别 `--host_env_cpu=arm` → 置位 `skip_autofuse` 标记
   - B. C3 节点检查标记 → 跳过 autofuse 编译，记录 WARNING

4. **输出**：om 只含兜底；与 graph-autofusion 仓支持 arm 后端后透明升级

### F7 — D5 数据采集：hit/miss 比例与浪费量上报

1. **介绍**：为 v1.1 节点级降级决策准备数据。**来源流程节点**：E5。

2. **输入**：DispatcherTable 节点级 match 结果 + RT2.0 主循环 fallback 触发事件

3. **处理**：
   - A. 每次节点级 match：复用现有 profiling 通道（参考 `docs/architecture/features/profiling.md`），打点 `{node_id, guard_count, hit_index_or_-1_miss, latency_ns}`
   - B. 每次 fallback 触发：打点 `{trigger_node_id, nodes_executed_before_switch, total_autofuse_nodes_in_graph}`
   - C. 上线后定期分析：hit 比例 > 90% A 永久化 / 70-90% v1.1 评估 B / < 70% 紧急启动 B

4. **输出**：msprof 数据通道；不直接影响推理结果

## 非功能需求

### 可维护性

- DispatcherTable 是独立组件（`runtime/v2/engine/aicore/autofuse_dispatcher/`），与 `autofuse_op_kernel` 解耦
- 双模型承载用约定 key（`"__fallback__"`），不破 `subgraph_instance_name_to_model_` 现有协议
- 不修改 `inc/graph_metadef/`（C5 硬约束）

### 可测试性

- DispatcherTable、guard so 加载、F5 切兜底逻辑均有清晰接口，便于 UT 覆盖
- ST 入口已存在：`tests/ge/st/testcase/test_autofuse_offline.cc::CheckLoadAutofuseSo`（打开当前注释即可承载新用例）

### 可移植性

- **Atlas A3 / A2 训练 + 推理系列产品**：本特性所有逻辑（双模型承载、guard 链遍历、整图切兜底）与硬件型号无关
- **arm 目标**：F6 退化为只产兜底 om；与 C1 兜底机制天然兼容

### 可靠性

- C1 全 miss 兜底是核心可靠性保证：业务侧任何合法 shape 输入都不会推理报错
- guard so 加载失败容错：跳过单个 guard，不影响其它 guard 与兜底
- autofuse 模型加载失败：降级为兜底单模型 + WARNING；兜底模型加载失败：ACL 加载 fail-fast（无降级路径）

### 平台化要求

GE 是 onetrack 部件，本特性不区分芯片型号。所有逻辑作用于 om 容器、Runtime RT2.0 通用路径，不依赖底层 RTS 接口的型号差异。

### 特性交叉分析

按 `docs/guidelines/cross_feature_check.md` 五场景：

| 场景 | 适用 | 影响 | 处理 |
|---|---|---|---|
| 静态 Shape | 适用 | 用户不传 hint_shape → C3 跳过 → om 只含兜底，与原行为一致 | ST：纯静态模型 ATC + ACL 加载回归 |
| 动态 Shape | **核心场景** | F1-F7 全部命中 | UT + ST 全覆盖 |
| 动态 Shape 静态子图（图拆分） | 适用（**重点关注**） | autofuse 路径与现有图拆分共存；兜底路径走原图拆分逻辑。详细设计阶段需勘察 `LoweringGlobalData` 在双 ModelV2Executor 间的传递 | ST：含图拆分点的模型 |
| 离线场景（ATC 编译） | **核心场景** | F1-F7 全部 | UT + ST 全覆盖 |
| 在线场景（Session） | 不适用 | F1-F7 不触达 Session 路径；在线 `GuardCheckCache` 行为不变 | ST：Session autofuse 行为回归 |

**额外回归点**：

| 特性 | 回归点 | 处理 |
|---|---|---|
| external_weight / FileConstant | autofuse 子图 so 与外置权重加载顺序 | ST：autofuse + 外置权重组合 |
| model_cache | hint_shape 进入缓存键 | UT |
| dump / 溢出 | 命中 autofuse vs 命中兜底的 dump 标识 | dispatcher 打点 + dump 元数据增加 `path_tag` 字段 |
| profiling | host 侧 guard match 开销可见；F7 数据采集 | msprof 增加 `DispatcherTable.Dispatch` / `FallbackTriggered` 打点 |
| dynamic_gear | `--input_hint_shape` 与 `--dynamic_dims` 互斥 | ATC fail-fast |
| memory_conflict | 双 ModelV2Executor 加载内存峰值 ≈ 2× 单模型 | 性能 ST 数据采集 |

## 性能

本特性涉及 `optimizeStage1 / optimizeStage2 / build / loadmodelonline` 四阶段，**逐项影响评估**：

### 模型编译时长

| 阶段 | 影响 | 评估 |
|---|---|---|
| `optimizeStage1` | C2 兜底编译走原 GE Pass 链 | **无新增开销**（与现有 ATC 一致） |
| `optimizeStage2` | C3 autofuse 编译（依赖 graph-autofusion 仓） | **新增**：与 hint_shape 中枚举点数成正比；单点编译约 X 秒（B1 spike 后给出实测） |
| `build` | C4 收集 SoBin + C5 写双模型 om | **新增**：O(SoBin 数量) 收集 + 1 次额外 GeModel 序列化；估算 < 5% 基线 |
| `loadmodelonline` | 本特性是离线场景；在线 loadmodelonline 路径不受影响 | **无影响** |

### OM 大小和加载占用内存

- **OM 大小**：用户通过 hint_shape 范围控制；hint_shape 越大 om 越大。MVP 不引入 `--max_om_size` 旋钮（C3）
- **加载占用内存**：双 ModelV2Executor 共存意味着 ≈ 2× 单模型加载内存（**新增上涨**）
- **风险**：对端侧 / 车载等内存敏感场景，hint_shape 范围建议偏保守
- **缓解**：F2 加载逻辑识别"只含兜底 om" → 自动单模型加载，无 2× 上涨
- **默认行为**：用户不指定 hint_shape 时不引入 autofuse 路径，加载内存与基线一致

### 执行性能

| 场景 | 影响 | 评估 |
|---|---|---|
| 命中 autofuse 路径 | F5 节点级 match 新增 host 侧 guard 链遍历 | 单次推理新增开销 ≈ Σ(node_i 的 guard 数 × 单次 match 耗时)；典型 guard 数 < 10、单次 match < 100 ns → **总 host 开销 < 几 μs** |
| 全 miss 切兜底 | E4b 放弃中间状态 + 整图重跑 | **整图浪费**：autofuse 已执行节点的计算结果丢弃。这是方案 A 的代价；F7 数据采集即为评估这部分代价 |
| Stream 编排 | 不受影响（host 侧 dispatcher，子图 so 复用现有 stream） | **无影响** |
| 固定 shape 场景流分配 | 用户不传 hint_shape → autofuse 路径不启用 → 流分配与基线一致 | **无影响** |

## 接口设计

### 新增/修改接口描述

#### ATC 命令行选项

| 选项 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--input_hint_shape` | string | 沿用现有 | **MVP 不扩展语法**，沿用现有点枚举（`B:1,4,8,16`）；区间语法（`B:1~16@4`）留 v1.1 |

**本特性不新增 ATC 命令行选项**。

#### DispatcherTable 内部接口（不对外暴露）

```cpp
namespace ge {
namespace autofuse_dispatcher {

class DispatcherTable {
 public:
  Status RegisterGuard(uint64_t autofuse_node_id,
                       const OpSoBin& guard_so);
  Status RegisterSubgraph(uint64_t autofuse_node_id,
                          const OpSoBin& subgraph_so);

  // 返回 hit 的子图 so id 或 kMissSignal
  uint64_t Match(uint64_t autofuse_node_id,
                 const std::vector<gert::Tensor*>& inputs,
                 char_t* reason, size_t reason_size);
};

}  // namespace autofuse_dispatcher
}  // namespace ge
```

#### GeRootModel 约定 key

- 约定字符串常量：`constexpr char kFallbackModelKey[] = "__fallback__";`
- 位置：`base/common/model/ge_root_model.h`（已存在文件，仅新增常量定义）

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| **接口说明** | 接口是否需要评审，评审需关注接口兼容和接口约束（模块间可选，组件间必选） | **不涉及**：本特性不新增对外 ATC / ACL 接口；DispatcherTable 是 GE 内部接口（runtime/v2/ 内），模块间接口走 GE 架构组评审 |
| **接口说明** | 是否需要补充资料说明 | **涉及**：新增特性文档 `docs/architecture/features/autofuse_offline.md` |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等的说明 | **涉及**：特性文档与代码注释中明确 DispatcherTable 接口 |
| **接口兼容** | 接口行为兼容性，修改前后行为是否发生变化，是否要通知相关组件 | **涉及**：`CheckAndSetAutofuseSo` 行为扩展（同时收集 guard so），需通知 autofuse 在线场景同学确认无副作用 |
| **接口兼容** | 接口有无兼容性，新接口在老版本上是否能正常工作 | **涉及**：旧 om 加载到新 Runtime 100% 兼容（C6）；新 om 加载到旧 Runtime 不强制（沿用 GE 兼容性策略，建议加载 fail-fast） |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | **涉及**：F1 编译次序硬约束（先 C2 兜底后 C3 autofuse） |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | **涉及**：兜底编译失败 fail-fast；autofuse 失败仅 WARNING |
| **接口约束** | 是否需要设计单独的测试用例 | **涉及**：UT 覆盖 DispatcherTable / save/load / 切兜底逻辑；ST 覆盖 8 类用例 |

## 软件设计

### 关键数据结构

#### om 内的双模型 + SoBin 链

```
GeRootModel
  ├─ root_graph + root_model: ComputeGraph + GeModel  // autofuse 优化版（可选）
  ├─ subgraph_instance_name_to_model_["__fallback__"]: GeModel  // ★ 兜底，必须存在
  └─ op_so_store: vector<OpSoBin>                      // SoBinType::kAutofuse
       OpSoBin {
         so_name,     // 命名约定区分：<node>_guard.so | <node>_subgraph.so
         vendor,
         data,
         so_bin_type = SoBinType::kAutofuse,  // 已存在，不新增
       }
```

#### DispatcherTable 内部状态

```cpp
class DispatcherTable {
  struct GuardEntry {
    void* guard_so_handle;     // dlopen 返回
    GuardCheckFunc func;       // dlsym 返回
    int32_t file_handle;       // memfd_create
  };
  std::map<uint64_t /*autofuse_node_id*/,
           std::vector<GuardEntry>> guard_chain_;
  std::map<uint64_t /*autofuse_node_id*/,
           std::map<uint64_t /*subgraph_id*/, void* /*so_handle*/>> subgraph_handles_;
};
```

### 关键技术 / 算法

#### A1 — 双模型 om 序列化与反序列化

- **策略**：复用 `GeRootModel.subgraph_instance_name_to_model_` 现有 save/load 路径，约定 key `__fallback__`
- **复杂度**：O(双模型大小)，与基线"单模型 + 子图 map"路径一致
- **边界**：旧 om 不含 `__fallback__` key → 视为退化 om，dispatcher 不启用

#### A2 — guard so / 子图 so 路由

- **策略**：so_name 命名约定（`<node>_guard.so` vs `<node>_subgraph.so`），LoadOpSoBin 期按后缀分流到 DispatcherTable.guard_chain_ 或 subgraph_handles_
- **复杂度**：O(SoBin 数量) 线性扫描
- **边界**：so_name 不符合命名约定 → 当作未知 so，跳过 + WARNING

#### A3 — 节点级 guard match

- **策略**：host 侧顺序遍历该节点的 guard 列表，第一个 hit 即停
- **复杂度**：O(guard_count_per_node) per autofuse node；典型 < 10
- **边界**：guard 列表空 → 直接 miss；guard 全失效 → 自然 miss

#### A4 — miss 切兜底

- **策略**：autofuse_executor 抛 `miss_signal` 给 RT2.0 ExecuteGraph 主循环 → 主循环捕获 → 放弃中间状态（清理已分配的中间内存）→ 用同一输入调 fallback_executor.Execute 整图重跑
- **复杂度**：浪费 = autofuse_executor 已执行节点的计算时间
- **边界**：切兜底过程中若 fallback_executor 也失败 → ACL 错误码上抛（极小概率，由兜底编译 fail-fast 保证）

#### A5 — F7 数据采集

- **策略**：复用 msprof 通道，DispatcherTable.Match 与 miss 触发点埋点；不在关键路径上做同步上报，仅写入 ringbuffer
- **复杂度**：单次 match 增加 ≈ 1 次原子写，ns 级
- **边界**：profiling 关闭时打点路径短路

### 流程设计

参见"整体介绍 / 本特性引入的端到端流程"段。本节不重复绘制；以下补充关键时序约束：

- C2 必须在 C3 之前完成（F1 编译次序硬约束）
- L3 双 ModelV2Executor 构造可并行
- E4b 切兜底前必须先回收 autofuse_executor 中间状态（避免内存泄漏）

### 对子模块的修改

| 子模块 | 修改类型 | 说明 |
|--------|----------|------|
| `api/atc/main_impl.cc` | 修改 | 串接 C2 → C3 编译次序；识别 `--host_env_cpu=arm` 置位 skip_autofuse |
| `compiler/graph/manager/graph_manager.cc:1587` `ConstructInputTensors` | 修改 | 用 hint_shape 构造符号化 GeTensor 供 C3 使用 |
| `compiler/graph/optimize/autofuse/*` | 修改 | ATC 上下文适配（**依赖 B1/B2 确认**——graph-autofusion 仓） |
| `base/common/model/ge_root_model.{h,cc}` | 修改 | 新增 `kFallbackModelKey` 常量；扩展 `CheckAndSetAutofuseSo` 同时收集 guard so |
| `base/common/helper/model_helper.cc:589,1517` | 修改 | LoadOpSoBin 按 so_name 后缀分流到 guard / 子图 |
| `runtime/v2/engine/aicore/autofuse_dispatcher/dispatcher_table.{h,cc}` | **新增** | DispatcherTable 实现 |
| `runtime/v2/engine/aicore/kernel/autofuse_op_kernel.cc:57` | 修改 | 离线场景从 DispatcherTable 取 so handle；触发 miss_signal |
| `runtime/v2/executor/<ExecuteGraph 主循环>` | 修改 | 捕获 miss_signal → 切 fallback_executor |
| `tests/ge/st/testcase/test_autofuse_offline.cc` | 修改 | 打开 `CheckLoadAutofuseSo`（当前 `#if 0`） |

**直接复用（不改）**：
- `inc/graph_metadef/graph/op_so_bin.h:30` `SoBinType::kAutofuse`（C5）
- `api/session/jit_execution/exe_points/guarded_execution_point.h:27,37` `GuardCheckFuncCaller::Match` / `LoadGuardCheckFunc`
- `compiler/graph/optimize/symbolic/codegen/guard_codegen.h:20-25` `GuardCheckFunc` ABI
- `runtime/v2/engine/aicore/converter/autofuse_node_converter.cc:168-217` `LoweringAutofuseNode`

### 错误处理

#### 系统错误

| 场景 | 处理 |
|------|------|
| autofuse 编译失败（ATC 期） | WARNING + om 只含兜底；不阻塞 ATC |
| 兜底编译失败（ATC 期） | ATC 报错退出（兜底是 C1 必需，无降级） |
| SaveToOm 内存不足 | 沿用现有 ModelHelper 错误处理 |
| ACL 加载时 SoBin 反序列化失败 | 跳过该 SoBin + WARNING；若所有 autofuse SoBin 都失败 → 降级为兜底单模型 |
| autofuse ModelV2Executor 构造失败 | 降级为兜底单模型 + WARNING；dispatcher 不启用 |
| 兜底 ModelV2Executor 构造失败 | ACL 加载 fail-fast（C1 底座，无降级） |
| 执行期 guard so handle 失效 | 跳过该 guard，继续下一条；全失效 → 自然 miss → 切兜底 |
| 执行期 miss_signal 切兜底 | 回收 autofuse_executor 中间状态后调 fallback_executor；切换过程任何错误向用户上抛 ACL 错误码（保留诊断能力，不静默） |

#### 接口错误

| 错误 | 错误码 | 触发条件 |
|------|--------|----------|
| `ACL_ERROR_INVALID_PARAM` | 现有 | `--input_hint_shape` 语法非法 |
| `ACL_ERROR_INVALID_PARAM` | 现有 | `--input_hint_shape` 与 `--dynamic_dims` 同时指定 |
| `GE_ERROR_FALLBACK_MODEL_COMPILE` | **新增** | 兜底模型编译失败；日志附建议（检查原始模型可编译性） |
| `GE_ERROR_AUTOFUSE_INVALID_CONTEXT` | **新增** | autofuse 在 ATC 上下文跑不通（B1/B2 触发）；日志附建议（联系 graph-autofusion 仓 owner） |

#### 详细设计阶段未决项（B1-B4 跟踪）

| 编号 | 阻塞问题 | 下一步动作 |
|---|---|---|
| **B1** | autofuse codegen 在 ATC 上下文能否跑通 | 启动 spike：找最简模型在 ATC 路径下尝试调用 autofuse codegen，看最早卡在哪 |
| **B2** | autofuse codegen 用符号化 GeTensor 作为输入的行为 | 与 B1 同 spike 验证 |
| **B3** | guard so 落盘后再 dlopen 是否行为一致 | 写最小 ST：autofuse 编译完成后落盘 guard so，再从文件加载 dlopen 验证 GuardCheckFunc 行为一致 |
| **B4** | `subgraph_instance_name_to_model_` 是否支持任意 instance_name key | 读 `base/common/helper/model_helper.cc` save/load 逻辑，确认 instance_name 未被硬编码消费 |

## 安全检查

### 编码军规

遵循项目根目录 `docs/guidelines/编码红线.md`。PR 检视由 `ge-code-reviewer` 强制核对。

### 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| **是否涉及资源生命周期管理（如线程池、内存池等）** | DispatcherTable 持有 so handle、ModelV2Executor 引用；guard_chain_ / subgraph_handles_ 容器需明确生命周期 | **涉及**：DispatcherTable 生命周期对齐 Model 级（Model 卸载时 DispatcherTable 析构，自动 dlclose 所有 so handle、释放 fallback executor 引用、关闭 memfd file_handle）；需上代码设计会议评审 |
| **是否创建新线程** | DispatcherTable.Match 在调用线程同步执行 guard 链；不新建线程。F7 msprof 打点走现有 profiling ringbuffer，不引入新线程 | **不涉及** |

## 兼容性检查

| 兼容场景 | 处理 |
|----------|------|
| **旧 om 在新版本 GE 上执行** | **100% 兼容**——旧 om 无 `kAutofuse` SoBin、无 `__fallback__` key，LoadOpSoBin 路径不识别即跳过；GeRootModel 只构造 root_model 单模型；dispatcher 不启用 |
| **新 om 在老版本 GE 上执行** | 不强制（沿用 GE 兼容性策略）；老版本无 DispatcherTable、不识别 `__fallback__` key → 建议加载 fail-fast（避免静默错误） |
| **旧 ATC 脚本（无 hint_shape）** | **100% 兼容**——C3 不触发，om 只含兜底 |
| **`--input_hint_shape` 与 `--dynamic_dims` 同时指定** | fail-fast 互斥 |

## DT 设计

### 测试边界

- **测试入口**：
  - UT：直接调 `DispatcherTable` / `CheckAndSetAutofuseSo` / `ConstructInputTensors` 接口
  - ST：ATC + acl 端到端，入口 `tests/ge/st/testcase/test_autofuse_offline.cc`
- **测试出口**：
  - UT：函数返回 + 数据结构断言
  - ST：推理输出数值正确性 + om 内容校验 + path_tag 打点
- **打桩模块**：
  - autofuse codegen 后端打桩（B1 确认前用 mock；B1 通过后逐步替换为真实调用）
  - device 端 stream / kernel 执行使用现有 ST 框架的 mock

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| **功能** | F1 双路径编译（兜底成功 + autofuse 成功）| ATC 端到端 | ST |
| **功能** | F1 autofuse 编译失败仅 WARNING、om 含兜底 | 注入 autofuse mock 失败 | UT + ST |
| **功能** | F1 兜底编译失败 → ATC fail-fast | 注入兜底 mock 失败 | UT |
| **功能** | F2 双模型 save/load（约定 key `__fallback__`）| UT + ST | UT + ST |
| **功能** | F3 guard so 命名约定区分（guard / 子图）| UT | UT |
| **功能** | F4 DispatcherTable 加载（单 guard / 多 guard / 全失败容错）| UT | UT |
| **功能** | F5 节点级 hit | acl 推理 + 输出对比 | ST |
| **功能** | F5 全 miss → 切兜底（C1）不报错且数值正确 | acl 推理 + 输出对比 | ST |
| **功能** | F6 `--host_env_cpu=arm` → om 只含兜底 | ATC 命令行 | ST |
| **功能** | F7 msprof 打点数据完整 | msprof 数据校验 | ST |
| **性能** | hit 路径 host 侧 guard 链遍历开销 | profiling 打点测量 | ST |
| **性能** | miss 切兜底浪费量（F7 数据）| 真实小模型端到端 benchmark | ST / BBIT |
| **性能** | 双 ModelV2Executor 加载内存峰值 | 内存监控 | ST |
| **精度** | hit autofuse 路径与兜底路径输出数值一致性 | acl 双路径输出对比，误差 ≤ 1e-5 | ST |
| **兼容性** | 旧 om（无 autofuse SoBin）加载执行 | 用旧 om 跑新 Runtime | ST |
| **兼容性** | 旧 ATC 脚本（无 hint_shape）| ATC 端到端 | ST |
| **兼容性** | session 场景 autofuse 回归 | 在线 session 端到端 | ST |
| **特性交叉** | external_weight + autofuse 组合 | ST 端到端 | ST |
| **特性交叉** | model_cache 缓存键含 hint_shape | UT + ST | UT + ST |
| **特性交叉** | dump 数据 `path_tag` 标识 | ST + dump 数据校验 | ST |
| **特性交叉** | profiling 命中 vs 兜底分别上报 | ST + msprof 数据校验 | ST |
| **特性交叉** | dynamic_gear 与 hint_shape 互斥 fail-fast | ATC 命令行 | ST |
| **特性交叉** | 动态+静态子图混合在双 ModelV2Executor 切换下的行为 | ST 端到端 | ST |

### 测试框架设计

当前测试框架（`tests/ge/st/testcase/test_autofuse_offline.cc` 已有 `CheckSaveAutofuseSo`）满足需求；**仅需打开当前被 `#if 0` 注释的 `CheckLoadAutofuseSo`** 并按上表扩展。无需新增类设计。

## 验收标准

| 标准 | 阈值 |
|------|------|
| 功能正确性 | hit autofuse / 全 miss 切兜底两路径输出与原 om 误差 ≤ 1e-5 |
| C1 兜底强制 | 所有 ST 用例中 DispatcherTable 0 次 return error 到用户 |
| 性能 — host 侧 guard 链遍历 | 典型 guard 数量下单次推理新增 < 10 μs |
| 性能 — 加载内存 | 双模型加载内存峰值 ≤ 2.2× 单模型 |
| 性能 — miss 浪费 | F7 上线后数据采集就位；hit 比例 / 浪费量数据周期性输出报告 |
| 向后兼容 | 旧 om 100% 加载执行；旧 ATC 脚本 100% 兼容 |
| UT 覆盖率 | 本次新增 / 修改代码 ≥ 80% |
| ST 通过率 | 100% |
| 跨特性回归 | external_weight / model_cache / dump / profiling / dynamic_gear / session 回归无新增失败 |
| 编码红线 | 无违反（`ge-code-reviewer` 强制） |
| `graph_metadef/` 改动 | 无（C5） |
| 文档齐备 | 新增 `docs/architecture/features/autofuse_offline.md`；更新 `compiler.md` / `runtime.md` autofuse 章节 |

---

## 设计文档检查结果

- [x] 需求分析层级校验：业务范围（in_scope / out_of_scope）未混入 Pass / IR / SoBin / stream / engine / dispatcher 等内部术语
- [x] 扩展特性现状机制：已在"整体介绍"完整走读 autofuse 在线场景三阶段机制
- [x] 流程优先校验："整体介绍 / 本特性引入的端到端流程"已闭环；功能需求每条反向追溯到流程节点
- [x] 模板对齐：按 `docs/guidelines/design_document_template.md` 章节排布；接口检查项 8 子项、编码检查项 2 子项均填实
- [x] 性能影响评估：optimizeStage1 / optimizeStage2 / build / loadmodelonline 四阶段已逐项评估
- [x] 关键特性设计原则：已加载 `docs/architecture/constraints/rt2_runtime.md`（C4）；本特性运行时全部挂 RT2.0
- [x] 跨特性交叉影响：已按 `cross_feature_check.md` 五场景逐项分析
- [x] graph_metadef/ 改动：无（D3 / D4 通过命名约定与复用现有字段实现）
- [x] 前置阻塞项：B1-B4 在"假设和依赖关系"显式列出
- [x] 下游串接：本特性 ATC 不新增对外选项，无需 api-doc-generator；特性文档待 Phase 1 落地后产出
