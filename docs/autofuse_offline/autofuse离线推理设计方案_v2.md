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

软件功能按优先级分两层，**P0 是 MVP 必备闭环；P1 在 P0 基础上叠加断图场景能力**。详细见"功能需求"章节。

| 优先级 | 编号 | 场景前提 | 功能名（业务语言） |
|---|---|---|---|
| **P0** | F0.1 | 无二三类算子整图场景 | ATC 整图双路径编译（hint_shape 触发 autofuse 优化版 + 原始兜底版） |
| **P0** | F0.2 | 无二三类算子整图场景 | om 内承载兜底 GeModel + autofuse GeModel（不引入新文件） |
| **P0** | F0.3 | 无二三类算子整图场景 | guard so 进 om 并通过现有 SoBin 通道收发 |
| **P0** | F0.4 | 无二三类算子整图场景 | ACL 加载期组织 DispatcherTable（P0 单 EP 索引）|
| **P0** | F0.5 | 无二三类算子整图场景 | 执行期 guard match + 全 miss 整图回退兜底（C1a 实现位置） |
| **P0** | F0.6 | 无二三类算子整图场景 | arm cross-compile 退化为只产兜底（不阻塞特性） |
| **P0** | F0.7 | 无二三类算子整图场景 | D5 数据采集：hit/miss 比例与整图回退浪费量上报 msprof |
| **P1** | F1.1 | 有二三类算子断图场景 | ATC 期按 hint_shape 模拟在线 jit 推导 **预切 EP 序列**，per-EP 双路径编译 |
| **P1** | F1.2 | 有二三类算子断图场景 | om 内承载多 EP 的 **ep/gep 元信息**（EP 顺序 + 每 EP 的 guard 链 / autofuse so / 兜底 GeModel 三元组）|
| **P1** | F1.3 | 有二三类算子断图场景 | 执行期 **EP 级模型选择**（每进入一个 EP 先 guard match）|
| **P1** | F1.4 | 有二三类算子断图场景 | **中间 EP guard miss = 策略 β**：该 EP 整段切兜底；前面已 hit 的 EP 保留 device 中间结果不回退（C1b 实现位置）|

> **P1 详细软件设计、性能、DT、验收推到 v3 或 P1 Phase 2 文档**；本次 v2 中 P1 只到功能需求层。
> 业界对照与策略选型论证见 [`autofuse离线推理竞品调研.md`](./autofuse离线推理竞品调研.md)。

## 设计约束

| 编号 | 约束 | 来源 |
|------|------|------|
| **C1a** | **P0 场景**：guard miss 必须 fallback 到兜底 GeModel 整图执行，**不允许报错** | 业务侧不能接受推理报错；hint_shape 只能覆盖典型形状 |
| **C1b** | **P1 场景**：中间 EP guard miss 时该 EP 整段 fallback 到原始 GeModel；前面已 hit 的 EP 保留 device 中间结果不回退；**不允许报错** | 离线场景执行已走过若干 EP 时状态不可逆，整图回退不可行；竞品调研（[`autofuse离线推理竞品调研.md`](./autofuse离线推理竞品调研.md) 借鉴建议 4）支撑该策略 |
| **C2** | autofuse codegen 的 arm 交叉编译能力 **TBD**（MVP 不实现） | 依赖 graph-autofusion 仓后端能力，时间未对齐 |
| **C3** | om 体积可配置上限暂不支持；用户通过 hint_shape 范围控制 om 大小 | priority 是运行时统计量，编译期不存在；任何"按 priority 裁剪"方案在 ATC 期无数据来源 |
| **C4** | GE 执行链路统一走 RT2.0；本特性所有运行时逻辑挂在 `runtime/v2/` | 项目级约束（`docs/architecture/constraints/rt2_runtime.md`） |
| **C5** | `inc/graph_metadef/` 不做未授权改动；本特性所有元数据扩展走"复用现有字段 + 命名约定"路线 | AGENTS.md `graph_metadef.md` 约束 |
| **C6** | 旧 om（无 `kAutofuse` SoBin）100% 向后兼容；旧 ATC 脚本（无 hint_shape）100% 兼容 | 兼容性硬要求 |
| **C7** | 离线场景禁止运行时编译；所有可能用到的执行路径必须 ATC 期编完入 om | 离线场景固有约束 |
| **C8** | 关闭动态 shape 多流场景下，加载期 unfold 必须保留根图 `bin_file_buffer` ExtAttr | 前置缺陷修复节缺陷 1 / 方案 A 落地保证；不修则默认场景 autofuse so 落盘失败 |
| **C9** | repack 路径（`aclgrphSaveModel` / `aclgrphBundleSaveModel`）下，autofuse so 必须正确序列化进新 om 的 SoBin 段 | 前置缺陷修复节缺陷 2 / 方案 C 落地保证；不修则 IR 构图离线场景下 autofuse 离线能力完全失效 |
| **C10** | **P1 场景**：EP 切片必须在 ATC 编译期完成（"方案 A 预切"）；运行期禁止切片 | 与 C7 一致；竞品调研显示业界（AOTI / TRT / Relax）都不在 AOT 路径上做运行期切片；唯一相容选项 |

## 假设和依赖关系

**前置阻塞项**（详细行动方案见"软件设计 / 错误处理"段中"详细设计阶段未决项"）：

| 编号 | 阻塞问题 | 状态 |
|---|---|---|
| **B1** | autofuse codegen 在 ATC 上下文（无 session、无 device stream、无 aclrtMalloc）能否跑通 | **未确认，必须 spike** |
| **B2** | autofuse codegen 用 hint_shape 构造的符号化 GeTensor 作为输入时的行为 | **未确认，与 B1 同 spike** |
| **B3** | guard so 是否真的可以脱离 ComputeGraph 上下文独立加载（落盘成文件后再 dlopen） | **未确认，GE 侧可自验** |
| **B4** | `GeRootModel.subgraph_instance_name_to_model_` save/load 路径是否支持任意 instance_name key | **未确认，GE 侧可自验** |
| **B5** | 前置缺陷修复缺陷 1 方案 A（unfold 时显式拷贝 `bin_file_buffer` ExtAttr）实施 owner 与时间表 | **待对齐**；不落地则本特性默认场景不可用，详见「前置缺陷修复 / 缺陷 1」 |
| **B6** | 前置缺陷修复缺陷 2 方案 C（`SaveAutofuseSoBin` 改为从 ExtAttr 填充 `ModelHelper::op_so_store_`）实施 owner 与时间表 | **待对齐**；不落地则 IR 构图 + `aclgrphSaveModel` / `aclgrphBundleSaveModel` repack 路径下 autofuse 离线能力完全失效，详见「前置缺陷修复 / 缺陷 2」 |
| **B7** | **P1 前提**：ATC 期模拟在线 jit 推导（`JitInferUtils::InferSymbolForGraph` + `BinaryPartitioner::Partition`）的能力可在 ATC 上下文（无 session、按 hint_shape 替代真实输入）跑通 | **待与 jit_executor / ExecutionOrder owner 对齐**；当前两个组件挂在 `api/session/jit_execution/` 下；不通则方案 A（ATC 期预切 EP 序列）不成立，P1 整段需求需要重新设计 |

**已就绪依赖**：

| 依赖 | 状态 |
|------|------|
| `SoBinType::kAutofuse` 通道（save/load 链路） | 已就绪（`op_so_bin.h:30`、`ge_root_model.cc:451-467`） |
| `GuardCheckFunc` ABI（不依赖 stream / session_id / 内存分配器） | 已就绪（`guard_codegen.h:20-25`） |
| `GuardCheckFuncCaller::Match` 实现 | 已就绪（`guarded_execution_point.cc:37-58`，可 100% 复用） |
| ATC `--input_hint_shape` 解析 | 已就绪（`api/atc/main_impl.cc:1892`） |
| 离线 ST 入口 | 已就绪但注释（`tests/ge/st/testcase/test_autofuse_offline.cc::CheckLoadAutofuseSo`，注释说"两仓合并时再打开"） |

---

# 前置缺陷修复

> 本节是 **特性 1 的前置条件**：当前 autofuse so 在两条独立路径上已有缺陷，离线推理在主流场景下不可用。必须先修这两条路径，特性 1 的 F0.2 / F0.3 / F0.4 才有意义。
>
> 已识别两个独立缺陷：
> - **缺陷 1**：关闭动态 shape 多流时，加载期 unfold 漏继承根图 `bin_file_buffer` ExtAttr → `CreateSoPathHolder` 报错
> - **缺陷 2**：IR 构图 + `aclgrphSaveModel` 路径下，`SaveAutofuseSoBin` 因 `bin_file_buffer` ExtAttr 存在而早退 → autofuse so 段不进 om

## 缺陷 1：unfold 期 `bin_file_buffer` 漏继承

### 问题描述

**现状机制（autofuse so 进 om → 落盘 → 加载）**：

| 阶段 | 关键位置 | 做什么 |
|---|---|---|
| ATC 编译期 | `base/common/model/ge_root_model.cc:451-467` `CheckAndSetAutofuseSo` | 遍历根图节点，读节点 `bin_file_path` 属性收集 autofuse so 字节，打 `SoBinType::kAutofuse` 标，进 om SoBin 段 |
| ACL 加载期 | `base/common/helper/model_helper.cc:1517-1526` | 反序列化 SoBin，把 `<vendor/soname → OpSoBinPtr>` map 通过 `SetExtAttr("bin_file_buffer")` 挂到**根图 ExtAttr** |
| RT2.0 OnInitRoot | `runtime/v2/engine/aicore/converter/autofuse_node_converter.cc:86,125` `CreateSoPathHolder` | 读节点 `bin_file_path` 属性 → 查根图 `bin_file_buffer` ExtAttr → `SaveBinToFile` 落盘到 so 路径 |

**unfold 时机与触发开关**（`compiler/graph/manager/graph_manager.cc:1245-1288` `GraphManager::UnfoldDynamicShapeGraph`）：

```cpp
// 临时方案：动态shape多实例并行, 则需要在编译阶段做图展开。
// 原因是：多实例并行时，第一个实例在加载时会改原图，进而导致第二个实例拿到的原图有问题。
// 正式方案需要实现原图进入rt2加载时只读、图展开默认前移
if (!(StreamUtils::EnableDynamicShapeMultiStream() || (max_parallel_num > 1))) {
  return SUCCESS;  // 默认情况下编译期跳过 unfold，留到 RT2.0 加载期
}
```

| 开关状态 | unfold 时机 | `bin_file_buffer` 路径 | 结果 |
|---|---|---|---|
| **默认**（多流关 + `max_parallel_num ≤ 1`）| 编译期跳过 → RT2.0 加载期 unfold | 加载期先 `SetExtAttr` 到原 root_graph → unfold 产新 `merged_graph` → `CreateSoPathHolder` 在 merged_graph 查不到 ExtAttr | **报错** |
| 多流开 / 多实例并行 | 编译期 unfold | 编译期 unfold 产 merged_graph → om 直接写 merged_graph → 加载期 `SetExtAttr` 挂到 merged_graph 上 | 正常 |

**漏继承根因**：`base/graph/unfold/graph_unfolder.cc:187-191` `UnfoldSubgraphs` 调 `ge::GraphUtils::InheritOriginalAttr(origin_sub_graph, merged_graph)`；该函数 `graph_metadef/graph/utils/graph_utils.cc:4073-4081` 只拷贝 `GetAllAttrs()` 返回的常规 proto attr，**不拷 `ext_attrs_`**（`inc/graph_metadef/graph/detail/attributes_holder.h:258`）。`bin_file_buffer` 走 `SetExtAttr/GetExtAttr`，恰好落在漏拷范围。

**报错点**：`runtime/v2/engine/aicore/converter/autofuse_node_converter.cc:105`

```cpp
GELOGE(ge::FAILED, "Not exist autofuse so in bin_file_buffer, key:%s.", so_path.c_str());
```

**影响面**：所有「关闭动态 shape 多流 + 含 autofuse 节点」的离线推理场景全部失败。这是 autofuse 离线特性能 work 的基础前提。

### 修复方案

#### 方案 A — unfold 时显式拷贝 `bin_file_buffer` ExtAttr（**MVP 推荐**）

在 `GraphUnfolder::UnfoldSubgraphs` 完成 merged_graph 构造、`InheritOriginalAttr` 调用之后，显式从原 root_graph 取 `bin_file_buffer` ExtAttr 写到 merged_graph 上。

**改动点**：
- `base/graph/unfold/graph_unfolder.cc`：unfold 主流程内紧邻 `InheritOriginalAttr` 处增加 `bin_file_buffer` 显式拷贝
- 配套 UT：构造含 autofuse so 的根图 → 触发 unfold → 断言 merged_graph 的 `bin_file_buffer` ExtAttr 非空且内容一致

**优点**：
- 改动局部、风险可控；只动 `base/graph/unfold/`，**不动 `inc/graph_metadef/`**（严格遵守 C5 约束）
- 对其它 ExtAttr 语义无侵入：不存在「过度继承导致未预期 ExtAttr 被拷贝」的风险
- 与本特性主线工作量解耦，1-2 个 UT 即可验证

**缺点**：
- 治标不治本：将来若有其它 ExtAttr（如新的元数据通道）需要跨 unfold 继承，仍要逐个补显式拷贝
- 与代码注释明确指向的「正式方案」长期方向不一致

**实施工作量**：小（单点修改 + 1-2 UT + 1 ST 回归）

#### 方案 B — unfold 默认前移到编译期（**长期方向**）

直接去掉 `UnfoldDynamicShapeGraph` 中的临时开关，让所有动态 shape 图在编译期完成 unfold；om 落地形态统一为 merged_graph；RT2.0 加载期不再 unfold。与代码注释「正式方案需要实现原图进入 rt2 加载时只读、图展开默认前移」对齐。

**改动点**：
- `compiler/graph/manager/graph_manager.cc:1251` 去掉临时分支
- 加载期 unfold 调用链整体下线（RT2.0 / hybrid 路径）
- om 兼容性策略评估：旧 om（含未 unfold 子图层级）的加载语义
- dump / profiling / 子图调度等依赖原图层级的特性逐项回归

**优点**：
- 根因消除：merged_graph 在 ATC 期成型，加载期 `bin_file_buffer` 直接挂在 merged_graph，**不存在跨 unfold 拷贝问题**
- 一次性消除所有「加载期 unfold 漏拷 ExtAttr」类隐患（不限 `bin_file_buffer`）
- 同时对齐「原图 rt2 只读」的长期目标

**缺点**：
- 改动面大：所有原本依赖「加载期 unfold」的路径都要回归
- om 内容形态变化，旧消费者若假设「om 内根图含子图层级」可能受影响
- 与本特性主线（autofuse 离线 dispatcher / 切兜底）平行但独立；范围超出本特性 MVP

**实施工作量**：中-大（unfold 调用链下线 + 老路径回归 + 兼容性评估）

### 决策

- **本特性 MVP 采用方案 A**：风险可控、不挤占主线工作量、与 C5 约束相容
- **方案 B 列为长期方向、本特性不承担**：建议由「原图 rt2 只读」专项独立排期；本文档仅记录方向不实施

## 缺陷 2：IR 构图 `SaveModel` 路径下 autofuse so 丢失

### 问题描述

**触发场景**：用户使用 IR 构图能力，先 `aclgrphBuildModel(graph, options, model)` 得到内存 `ModelBufferData`，再 `aclgrphSaveModel(output_file, model)` 把 om 写到磁盘。等价的 repack 路径还包括 `aclgrphBundleSaveModel`。

**调用链**（`compiler/api/aclgrph/ge_ir_build.cc:1523-1548` `aclgrphSaveModelImpl`）：

```
aclgrphSaveModelImpl
  ├─ model_helper.SetRepackSoFlag(true)
  ├─ model_helper.LoadRootModel(model_data)
  │   └─ GenerateGeRootModel @ base/common/helper/model_helper.cc:1327
  │       └─ LoadOpSoBin  @ base/common/helper/model_helper.cc:1500
  │           ├─ ge_root_model->LoadSoBinData(...)            // 字节进 GeRootModel::op_so_store_
  │           └─ root_graph->SetExtAttr("bin_file_buffer", map)   ★ 此处打 ExtAttr
  └─ model_helper.PackSoToModelData(...)
      └─ SaveToOmRootModel → SaveSoStoreModelPartitionInfo  @ base/common/helper/model_helper.cc:610
          ├─ SaveAutofuseSoBin  @ base/common/helper/model_helper.cc:580
          │   ├─ 看到 root_graph->GetExtAttr("bin_file_buffer") != nullptr
          │   │   → "No need to save autofuse so to om" → return SUCCESS  ★★ BUG
          └─ ModelHelper::op_so_store_.Build()  // 此 store ≠ GeRootModel::op_so_store_,空的
              → 写出的 om SoBin 段不含 autofuse 子段
```

**根因**：`ModelHelper::op_so_store_`（`inc/framework/common/helper/model_helper.h:187`）和 `GeRootModel::op_so_store_`（`base/common/model/ge_root_model.cc:197-210`）是**两个独立对象**。`LoadOpSoBin` 阶段把字节加进 GeRootModel 的 store 并复制成 map 写到根图 ExtAttr；`SaveAutofuseSoBin` 看到 ExtAttr 就早退、不调 `LoadAndStoreOppSo` 把数据填进 ModelHelper 的 store；最终 `op_so_store_.Build()` @ `base/common/helper/model_helper.cc:621` 用的是 ModelHelper 自己的空 store。

**原意推测**：早退分支注释 `"No need to save autofuse so to om, since bin_file_buffer already exists"`（`model_helper.cc:586`）暗示作者**误以为**「ExtAttr 存在 ⇒ so 已在 om 里 / 已在 op_so_store_ 里」；但 ExtAttr 与 ModelHelper::op_so_store_ 状态**无任何因果关系**。在线 Session 路径不走 SaveAutofuseSoBin，「避免重复打包」一说在线场景上其实不成立；命中早退的恰是 IR 构图 + SaveModel 的 repack 路径，导致 autofuse so 丢失。

### 关键证据

- `compiler/api/aclgrph/ge_ir_build.cc:1542-1545` `aclgrphSaveModelImpl`：`SetRepackSoFlag(true)` → `LoadRootModel(model_data)` → `PackSoToModelData(...)`
- `compiler/api/aclgrph/ge_ir_build.cc:1596-1607` `aclgrphBundleSaveModelImpl`：相同 repack 模式
- `base/common/helper/model_helper.cc:1500-1538` `LoadOpSoBin`：load 后调 `SetExtAttr("bin_file_buffer", ...)`
- `base/common/helper/model_helper.cc:580-595` `SaveAutofuseSoBin`：早退分支
- `base/common/helper/model_helper.cc:610-621` `SaveSoStoreModelPartitionInfo` + `op_so_store_.Build()`：用 ModelHelper 自己的 store
- `inc/framework/common/helper/model_helper.h:187`、`base/common/model/ge_root_model.cc:197-210`：两个 `op_so_store_` 独立对象

### 影响范围

| 触发路径 | `bin_file_buffer` ExtAttr 是否被设 | `SaveAutofuseSoBin` 行为 | autofuse so 是否丢 |
|---|---|---|---|
| ATC 一站式（不走 LoadRootModel）| 否 | 走 `LoadAndStoreOppSo` 正常打包 | 不丢 |
| IR 构图 + `aclgrphSaveModel` | **是**（LoadRootModel + SetRepackSoFlag）| 早退 | **丢** |
| `aclgrphBundleSaveModel` repack | 是 | 早退 | **丢** |

### 修复方案

#### 方案 C — SaveAutofuseSoBin 改为从 ExtAttr 读取并填充（**MVP 推荐**）

去掉「`bin_file_buffer != nullptr` ⇒ return」的早退分支；改为：

- 若 ExtAttr `bin_file_buffer` 存在：遍历 map 取 `OpSoBinPtr`，依次写入 `ModelHelper::op_so_store_`（复用现有 `op_so_store_.AddSoBin` 或等价接口，对齐 `LoadAndStoreOppSo` 的 store-add 语义）
- 若 ExtAttr 不存在：维持原有 `LoadAndStoreOppSo` 路径

**优点**：
- 严格解决「repack 路径 autofuse so 丢失」根因；不依赖路径标志（如 `is_repack_so_`）
- 不破坏 ATC 一站式路径（ExtAttr 不存在 → 走原 LoadAndStoreOppSo）
- 改动局部：只动 `SaveAutofuseSoBin` 一个函数；新增 UT 覆盖 ExtAttr → op_so_store_ 填充正确性

**缺点**：
- `ModelHelper::op_so_store_` 与 `GeRootModel::op_so_store_` 仍是两个对象，问题表面化解决但结构性二元体保留
- 若将来出现新的 SoBinType 类似走 ExtAttr 缓存的，需要在对应 Save 函数都补一遍

**实施工作量**：小（单函数修改 + 1-2 UT + 1 ST 覆盖 IR 构图 + SaveModel 端到端）

#### 方案 D — 按 repack 标志区分，从 GeRootModel store 迁移到 ModelHelper store

在 `SaveAutofuseSoBin` 内（或 `SaveSoStoreModelPartitionInfo` 入口）判定 `is_repack_so_`：若为 true，从 `ge_root_model->GetAllSoBin()` 拉所有 `SoBinType::kAutofuse` 项写进 `ModelHelper::op_so_store_`；其它路径走原逻辑。

**优点**：
- 与 repack 语义对齐，意图清晰
- 不依赖 ExtAttr，对将来 ExtAttr 缓存策略变化不敏感

**缺点**：
- 引入新的路径分支判断，增加心智负担；如果将来还有其它非 repack 的「先 Load 再 Save」组合，需要继续打补丁
- 同样未消解两个 op_so_store_ 的结构性问题
- `is_repack_so_` 与 ExtAttr 的设值不是严格 1:1 对应，分支条件容易跑偏

**实施工作量**：小（与方案 C 相当）

#### 方案 E — 统一 `op_so_store_`（结构重构，长期方向）

把 `ModelHelper::op_so_store_` 与 `GeRootModel::op_so_store_` 合并为单一对象，由 GeRootModel 持有、ModelHelper 引用使用。Save 路径直接基于 GeRootModel 的 store 序列化，从源头杜绝「两个 store 状态不一致」类问题。

**优点**：
- 根因消除：所有 SoBin 类型（含 autofuse、空间注册、OpMasterDevice、CustomOp）的 repack 一致性都得到保证
- 与「`bin_file_buffer` ExtAttr 是 GeRootModel store 的视图」的语义自洽
- 长远降低维护成本

**缺点**：
- 改动面大：`ModelHelper::op_so_store_` 当前的 Save 路径、Load 路径、Repack 路径都要联动调整
- 影响多个 SoBinType 的所有调用方，回归面广
- 与本特性主线（autofuse 离线 dispatcher / 切兜底）平行；建议由独立专项承接

**实施工作量**：大（结构重构 + 全 SoBinType 路径回归）

### 决策

- **本特性 MVP 采用方案 C**：单函数局部改、覆盖 IR 构图与 BundleSaveModel 两条 repack 路径，无新增分支判定
- **方案 D 不采用**：相对方案 C 没有结构优势，反而引入 `is_repack_so_` 隐式耦合
- **方案 E 列为长期方向、本特性不承担**：建议由「op_so_store 结构统一」专项承接

## 对 v2 主体的影响（回填项）

| 回填位置 | 内容 |
|---|---|
| 「设计约束」表 | 新增 **C8**：关闭动态 shape 多流场景下，加载期 unfold 必须保留根图 `bin_file_buffer` ExtAttr（缺陷 1 / 方案 A 保证）|
| 「设计约束」表 | 新增 **C9**：repack 路径（`aclgrphSaveModel` / `aclgrphBundleSaveModel`）下，autofuse so 必须正确序列化进新 om 的 SoBin 段（缺陷 2 / 方案 C 保证）|
| 「假设和依赖关系」前置阻塞项表 | 新增 **B5**：缺陷 1 方案 A 实施 owner / 时间表对齐 |
| 「假设和依赖关系」前置阻塞项表 | 新增 **B6**：缺陷 2 方案 C 实施 owner / 时间表对齐；缺陷 2 不修，IR 构图离线场景下 autofuse 离线特性完全失效 |
| F0.3「guard so 进 om 并通过 SoBin 通道收发」 | guard so 与 autofuse 子图 so 在加载期均依赖 `bin_file_buffer` ExtAttr；缺陷 1 修复覆盖加载侧；缺陷 2 修复覆盖 repack 落盘侧，guard so 与子图 so 同一通道同步生效 |
| 「DT 设计」 | 新增 UT：缺陷 1 — unfold 后 merged_graph `bin_file_buffer` 完整性；缺陷 2 — `SaveAutofuseSoBin` 在 `bin_file_buffer` 存在时正确填充 `ModelHelper::op_so_store_` |
| 「DT 设计」 | 新增 ST：缺陷 1 — 关闭动态多流场景下 autofuse so 端到端落盘；缺陷 2 — IR 构图 + `aclgrphSaveModel` 端到端，重打包后的 om 内 SoBin 段含 autofuse 子段、可加载执行 |
| 「验收标准」 | 缺陷 1：关闭动态 shape 多流场景下 autofuse so 落盘正常，`CreateSoPathHolder` 不报 `Not exist autofuse so in bin_file_buffer` 错误 |
| 「验收标准」 | 缺陷 2：IR 构图 + `aclgrphSaveModel`（及 BundleSaveModel）路径下，重打包的 om 与一站式 ATC 路径产物在 SoBin 段（含 autofuse 子段）结构等价，可加载执行 |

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
[E5] 数据采集 ★ 新增 (F0.7)
      ↓ msprof 打点：hit_index / total_guard_count / fallback_trigger_node_id / nodes_executed_before_switch
```

**流程闭环检查**：编译产物 om 文件被加载流程 [L1] 接住；加载产物（两份 ModelV2Executor + DispatcherTable）被执行流程 [E2]/[E3]/[E4b] 接住；用户输入 → [E1] → [E2] → [E3] → (E4a 或 E4b) → 用户输出。无悬空节点。

**P1 分支注解（断图场景）**：

P1 在 P0 流程基础上叠加 EP 序列调度。关键节点变化：

- **编译流程**：`[C0']` 新增 EP 预切节点（ATC 期按 hint_shape 模拟在线 jit 推导，调用 `JitInferUtils::InferSymbolForGraph` + `BinaryPartitioner::Partition`，切出 N 个 sliced_graph）；然后 `[C2]-[C5]` 对每个 EP 各跑一遍。最终产出 N 组 (兜底 GeModel, autofuse GeModel, guard so, 子图 so) + EP 序列元信息
- **加载流程**：`[L2]` 扩展识别多 EP key 命名约定（`ep_{idx}_autofuse` / `ep_{idx}_fallback`）；`[L3]` 构造 2N 份 ModelV2Executor；`[L4]` DispatcherTable 索引键扩为 `<ep_id, autofuse_node_id>`
- **执行流程**：`[E2]` 按 om 内固定 EP 序列循环；每进入一个 EP，先在 EP 入口做 guard match（`[E3]`）；hit 走该 EP 的 autofuse_executor，miss 走 `[E4b']`（**C1b**：本 EP 整段切兜底版 GeModel，前后 EP 保留 device 中间结果不回退）；后续 EP 按原序列继续
- **EP 间边界**：依赖 RT2.0 已有 stream + event 同步；前一个 EP 的输出 tensor 直接作为下一个 EP 的输入（含 shape，参考 IREE runtime shape resolve 思路，见竞品调研借鉴建议 3）

## 功能需求

> 功能需求按 P0 / P1 分两段。**P0（F0.1-F0.7）= 无二三类算子整图场景**，是本特性 MVP 必备的完整闭环。**P1（F1.1-F1.4）= 有二三类算子断图场景**，本文档仅展开到功能需求层；P1 详细软件设计、性能、DT、验收推到 v3 或 P1 Phase 2 文档。
>
> P0 是 P1 退化到单 EP 的特例：二者共享 om 承载、SoBin 通道、guard 加载机制；P1 在 P0 之上叠加"多 EP 元信息打包 + 跨 EP 调度 + 中间 miss 策略 β"。

---

### P0 — 无二三类算子整图场景（MVP 必备闭环）

#### F0.1 — ATC 整图双路径编译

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

#### F0.2 — om 内承载兜底 + autofuse 双模型

1. **介绍**：用一个 om 文件同时承载两份执行能力，对用户透明。**来源流程节点**：C5、L2。

2. **输入**：兜底 GeModel + autofuse GeModel（可选）+ SoBin 列表

3. **处理**：
   - A. 双模型承载方式：复用 `GeRootModel.subgraph_instance_name_to_model_`，约定 key `"__fallback__"` 承载兜底；现有 root_graph 承载 autofuse 版本
   - B. **不修改** `inc/graph_metadef/`（C5）；仅在 GE 内部约定 key 名
   - C. 异常处理：load 时若 `__fallback__` key 不存在 → 视为旧 om（C6）；若仅 `__fallback__` 存在 → 视为退化 om（无 autofuse），dispatcher 不启用
   - D. SoBin 元数据扩展走 so_name 命名约定（不改 OpSoBin 结构）：`<node>_guard.so` vs `<node>_subgraph.so`

4. **输出**：标准 om 文件；旧 om reader 不感知 `__fallback__` key 的特殊语义

#### F0.3 — guard so 进 om 并通过 SoBin 通道收发

1. **介绍**：当前 guard so 只存活于 ComputeGraph 属性 `_guard_check_so_data` 内存中，需要让它跨进程跨设备。**来源流程节点**：C4、C5、L2。

2. **输入**：编译期产出的 guard so 字节流 + autofuse 节点 id

3. **处理**：
   - A. ATC 期收集：扩展 `CheckAndSetAutofuseSo` @ `ge_root_model.cc:451`，同时扫描节点的 `bin_file_path`（子图 so）与 ComputeGraph 属性 `_guard_check_so_data`（guard so）来源
   - B. 命名约定：guard so → `<autofuse_node_id>_guard.so`；子图 so → `<autofuse_node_id>_subgraph.so`
   - C. 容器：复用现有 `SoBinType::kAutofuse` 枚举值，不新增类型
   - D. ACL 期识别：扩展 `model_helper.cc` 的 LoadOpSoBin 路径，按 so_name 后缀区分 guard / 子图

4. **输出**：om 内 SoBin 列表多了 guard so 子集；旧 ACL 不识别新命名约定时退化为"只识别子图 so"（dispatcher 不启用）

#### F0.4 — ACL 加载期组织 DispatcherTable

1. **介绍**：把 guard so 集合按 autofuse 节点组织起来，供执行期 O(1) 查找。P0 单 EP 场景下索引键为 `autofuse_node_id`（P1 会扩为 `<ep_id, autofuse_node_id>`）。**来源流程节点**：L4。

2. **输入**：F0.3 解析出的 guard so 集合（含 `autofuse_node_id` 元信息）

3. **处理**：
   - A. 内存数据结构：`map<autofuse_node_id, vector<GuardCheckFunc>>`
   - B. guard so 加载：复用 `GuardCheckFuncCaller::LoadGuardCheckFunc` @ `guarded_execution_point.cc:60`（memfd_create + dlopen + dlsym）
   - C. 异常处理：单个 guard so 加载失败 → 跳过该 guard，WARNING 日志；若 autofuse 节点的所有 guard so 都失败 → 该节点退化为永远 miss（自然走兜底）
   - D. 注册位置：`runtime/v2/engine/aicore/autofuse_dispatcher/`（新增子模块）

4. **输出**：DispatcherTable 内存对象；profiling 打点 `DispatcherTable.LoadTime`

#### F0.5 — 执行期 guard match + 全 miss 整图回退兜底（C1a 实现位置）

1. **介绍**：P0 核心运行时行为。**来源流程节点**：E3、E4a、E4b。

2. **输入**：每个 autofuse 节点的输入 tensor + DispatcherTable 中该节点对应的 guard 列表

3. **处理**：
   - A. 节点级 match：执行到 autofuse 节点时，按 DispatcherTable[node_id] 的 guard 列表顺序逐个调 `GuardCheckFunc(tensors, num, reason, reason_size)`
   - B. 命中策略：第一个返回 true 的 guard 即命中，停止遍历，跳到对应子图 so 执行
   - C. **全 miss 处理（C1a）**：抛 `miss_signal` 到 RT2.0 ExecuteGraph 主循环 → 主循环放弃 autofuse_executor 中间状态 → 切到 fallback_executor 整图重跑
   - D. 异常处理：guard so handle 失效 → 跳过该 guard 继续；所有 guard 失效 → 触发 miss_signal（自然走兜底）
   - E. **禁止任何 return error 路径**（C1a）

4. **输出**：节点执行结果（hit 时）或 miss_signal（miss 时）；最终用户拿到的推理结果数值与原始 om 一致（误差 ≤ 1e-5）

#### F0.6 — arm cross-compile 退化为只产兜底

1. **介绍**：让 arm 目标不阻塞特性。**来源流程节点**：C6。

2. **输入**：ATC 命令行 `--host_env_cpu` 参数

3. **处理**：
   - A. 识别 `--host_env_cpu=arm` → 置位 `skip_autofuse` 标记
   - B. C3 节点检查标记 → 跳过 autofuse 编译，记录 WARNING

4. **输出**：om 只含兜底；与 graph-autofusion 仓支持 arm 后端后透明升级

#### F0.7 — D5 数据采集：hit/miss 比例与浪费量上报

1. **介绍**：为 v1.1 节点级降级决策准备数据。**来源流程节点**：E5。

2. **输入**：DispatcherTable 节点级 match 结果 + RT2.0 主循环 fallback 触发事件

3. **处理**：
   - A. 每次节点级 match：复用现有 profiling 通道（参考 `docs/architecture/features/profiling.md`），打点 `{node_id, guard_count, hit_index_or_-1_miss, latency_ns}`
   - B. 每次 fallback 触发：打点 `{trigger_node_id, nodes_executed_before_switch, total_autofuse_nodes_in_graph}`
   - C. 上线后定期分析：hit 比例 > 90% A 永久化 / 70-90% v1.1 评估 B / < 70% 紧急启动 B

4. **输出**：msprof 数据通道；不直接影响推理结果

---

### P1 — 有二三类算子断图场景（在 P0 之上叠加；本文档仅展开到功能需求层）

> P1 详细软件设计、性能、DT、验收推到 v3 或 P1 Phase 2 文档。本节描述每个功能点的"介绍 / 输入 / 处理大纲 / 输出"，业界对照与策略选型论证见 [`autofuse离线推理竞品调研.md`](./autofuse离线推理竞品调研.md)。

#### F1.1 — ATC 期按 hint_shape 预切 EP 序列，per-EP 双路径编译

1. **介绍**：含二三类算子（值依赖 / 运行时 shape）的图，在线 jit 场景下 `jit_executor.cc` + `ExecutionOrder::AddNewSlice` 会运行时切片成 EP 序列。离线场景禁运行时编译（C7 / C10），需要在 ATC 期按 hint_shape 模拟该过程，把图**一次性预切**成固定 N 个 EP，每个 EP 各自走 P0 的 F0.1 流程产出 (兜底 GeModel, autofuse GeModel, guard so, 子图 so)。**来源流程节点**：C2'（新增 ATC 期预切节点）。

2. **输入**：原始模型 + ATC 命令行 `--input_hint_shape` + jit_executor 风格的符号推导能力（B7 阻塞项确认）

3. **处理大纲**：
   - 调用 `JitInferUtils::InferSymbolForGraph` + `BinaryPartitioner::Partition`（需对齐能否在 ATC 上下文无 session 跑通）按 hint_shape 模拟运行时切片
   - 切出固定 N 个 sliced_graph，每个对应一个 EP；EP 间的边界 tensor 形状以符号表达式描述
   - 每个 EP 独立调用 F0.1（兜底原始版 + autofuse 版双路径编译）
   - **次序硬约束**：所有 EP 必须先成功完成兜底版编译，才进入 autofuse 路径；任一 EP 兜底失败 → ATC 报错退出

4. **输出**：N 组 (兜底 GeModel, autofuse GeModel, guard so, 子图 so)；外加 EP 序列元信息（顺序、边界 tensor 描述）

#### F1.2 — om 内承载多 EP 的 ep/gep 元信息

1. **介绍**：扩展 F0.2 单 EP 双模型承载，扩到"N 个 EP × (兜底, autofuse) 双模型 + N 组 guard 链 / 子图 so"。在 om 内承载 EP 顺序、EP 边界、每个 EP 的 (guard 链, autofuse so, 兜底 GeModel) 三元组。**来源流程节点**：C5'（新增 EP 序列元信息落 om）、L2'（新增多 EP 元信息加载）。

2. **输入**：F1.1 产出的 N 组编译产物 + EP 序列元信息

3. **处理大纲**：
   - 复用 `GeRootModel.subgraph_instance_name_to_model_` 多 key 承载多 EP：key 命名约定 `ep_{idx}_autofuse` 与 `ep_{idx}_fallback`；P0 退化时 `ep_0_fallback` = `__fallback__`、`ep_0_autofuse` = root_graph
   - guard so / 子图 so 命名约定扩展：`ep_{idx}_node_{nid}_guard.so` / `ep_{idx}_node_{nid}_subgraph.so`
   - EP 顺序元信息通过 GeRootModel 新增 ExtAttr `_ep_order_metadata` 承载（不破 `inc/graph_metadef/`，复用 ExtAttr 机制）
   - **不修改** `inc/graph_metadef/`（C5）

4. **输出**：扩展后的 om 文件；旧 om reader（不识别新 key 约定）自动退化为 P0 单 EP 行为（向后兼容）

#### F1.3 — 执行期 EP 级模型选择

1. **介绍**：ACL 加载期建立 EP 级 DispatcherTable（索引键扩为 `<ep_id, autofuse_node_id>`）；执行期按 om 内固定 EP 序列逐个进入，每进入一个 EP 先在 EP 入口 guard match，hit 走该 EP 的 autofuse 版、miss 走 F1.4 行为。**来源流程节点**：L4'、E3'、E4a'。

2. **输入**：F1.2 加载产出的多 EP 元信息 + 每个 EP 的输入 tensor（边界 tensor 由前一个 EP 的执行结果给出，shape 在 device/host 侧完成 runtime resolve 后供本 EP guard 使用，参考竞品调研借鉴建议 3）

3. **处理大纲**：
   - DispatcherTable 索引键扩展：`map<ep_id, map<autofuse_node_id, vector<GuardEntry>>>`
   - 每进入一个 EP：先做 EP 入口 guard match；然后按 F0.5 的 autofuse 节点级 guard match 流程走 EP 内部
   - EP 间数据流通过 RT2.0 已有 stream + event 同步机制保留中间结果

4. **输出**：完整推理结果；profiling 打点含 EP 序列调度信息

#### F1.4 — 中间 EP guard miss = 策略 β（EP 级回退）

1. **介绍**：**核心可靠性保证（C1b）**。某个中间 EP guard 全 miss 时，**该 EP 整段切兜底 GeModel** 执行；前面已 hit 的 EP 保留 device 中间结果不回退；后续 EP 按 om 内固定序列继续 guard check。**禁止报错**（与 C1a 同语义）。**来源流程节点**：E4b'。

2. **输入**：当前 miss 的 EP 入口输入 tensor

3. **处理大纲**：
   - 该 EP 整段切兜底版 GeModel 执行（即该 EP 的 fallback executor）
   - 前面已执行的 EP 的中间 tensor 直接作为本 EP 兜底版的输入
   - 切兜底过程中若兜底版也失败 → ACL 错误码上抛（极小概率，由 ATC 期兜底强制编译保证）
   - **禁止任何 return error 路径**（C1b）

4. **输出**：本 EP 的兜底版执行结果；最终用户拿到的推理结果数值与原始 om 一致（误差 ≤ 1e-5）

5. **策略选型决策**：
   - 已采纳：**策略 β（EP 级回退）**。竞品调研支撑（与 TensorRT-RTX 双层 kernel 思路同构，区别仅在 specialized 是 AOT 而非 JIT）
   - P2 优化方向：策略 α（autofuse 节点级回退）。颗粒度更细但实现复杂度高、业界无对应实践
   - 已排除：策略 γ（报错返回）。与 C1b 硬冲突；竞品（AOTI / Relax / TRT）虽然都走抛错，但都不在"业务侧不能接受推理报错"的约束下设计

## 非功能需求

### 可维护性

- DispatcherTable 是独立组件（`runtime/v2/engine/aicore/autofuse_dispatcher/`），与 `autofuse_op_kernel` 解耦
- 双模型承载用约定 key（`"__fallback__"`），不破 `subgraph_instance_name_to_model_` 现有协议
- 不修改 `inc/graph_metadef/`（C5 硬约束）

### 可测试性

- DispatcherTable、guard so 加载、F0.5 切兜底逻辑均有清晰接口，便于 UT 覆盖
- ST 入口已存在：`tests/ge/st/testcase/test_autofuse_offline.cc::CheckLoadAutofuseSo`（打开当前注释即可承载新用例）

### 可移植性

- **Atlas A3 / A2 训练 + 推理系列产品**：本特性所有逻辑（双模型承载、guard 链遍历、整图切兜底）与硬件型号无关
- **arm 目标**：F0.6 退化为只产兜底 om；与 C1a 兜底机制天然兼容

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
| 动态 Shape | **核心场景** | F0.1-F0.7（P0 全集） 全部命中 | UT + ST 全覆盖 |
| 动态 Shape 静态子图（图拆分） | 适用（**P1 范围**） | 此场景本质是含二三类算子触发 ATC 期 EP 预切（P1 F1.1）；多 EP 元信息打包（P1 F1.2）、EP 级模型选择（P1 F1.3）、中间 EP miss 策略 β（P1 F1.4）正是本行的设计响应。详细设计阶段需勘察 `LoweringGlobalData` 在多 EP ModelV2Executor 间的传递 | P1 详细 DT 推到 v3；本次 v2 仅在 P1 功能需求段标记 |
| 离线场景（ATC 编译） | **核心场景** | F0.1-F0.7（P0 全集） 全部 | UT + ST 全覆盖 |
| 在线场景（Session） | 不适用 | F0.1-F0.7（P0 全集） 不触达 Session 路径；在线 `GuardCheckCache` 行为不变 | ST：Session autofuse 行为回归 |

**额外回归点**：

| 特性 | 回归点 | 处理 |
|---|---|---|
| external_weight / FileConstant | autofuse 子图 so 与外置权重加载顺序 | ST：autofuse + 外置权重组合 |
| model_cache | hint_shape 进入缓存键 | UT |
| dump / 溢出 | 命中 autofuse vs 命中兜底的 dump 标识 | dispatcher 打点 + dump 元数据增加 `path_tag` 字段 |
| profiling | host 侧 guard match 开销可见；F0.7 数据采集 | msprof 增加 `DispatcherTable.Dispatch` / `FallbackTriggered` 打点 |
| dynamic_gear | `--input_hint_shape` 与 `--dynamic_dims` 互斥 | ATC fail-fast |
| memory_conflict | 双 ModelV2Executor 加载内存峰值 ≈ 2× 单模型 | 性能 ST 数据采集 |

## 性能

> 本节为 **P0 性能评估**。P1 详细性能（多 EP 加载内存、EP 序列调度开销、EP 入口 guard match 累积开销）推到 v3 / Phase 2 文档。
>
> P1 占位估算：加载内存按 EP 数线性扩展（约 2 × N × 单模型）；EP 入口 guard match 累积开销 ≈ N × P0 单次 guard 链遍历开销；中间 miss 切兜底浪费量 ≈ 单 EP 量级（不是整图），优于 P0 整图切兜底。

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
- **缓解**：F0.2 加载逻辑识别"只含兜底 om" → 自动单模型加载，无 2× 上涨
- **默认行为**：用户不指定 hint_shape 时不引入 autofuse 路径，加载内存与基线一致

### 执行性能

| 场景 | 影响 | 评估 |
|---|---|---|
| 命中 autofuse 路径 | F0.5 节点级 match 新增 host 侧 guard 链遍历 | 单次推理新增开销 ≈ Σ(node_i 的 guard 数 × 单次 match 耗时)；典型 guard 数 < 10、单次 match < 100 ns → **总 host 开销 < 几 μs** |
| 全 miss 切兜底 | E4b 放弃中间状态 + 整图重跑 | **整图浪费**：autofuse 已执行节点的计算结果丢弃。这是方案 A 的代价；F0.7 数据采集即为评估这部分代价 |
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
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | **涉及**：F0.1 编译次序硬约束（先 C2 兜底后 C3 autofuse） |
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

#### A5 — F0.7 数据采集

- **策略**：复用 msprof 通道，DispatcherTable.Match 与 miss 触发点埋点；不在关键路径上做同步上报，仅写入 ringbuffer
- **复杂度**：单次 match 增加 ≈ 1 次原子写，ns 级
- **边界**：profiling 关闭时打点路径短路

### 流程设计

参见"整体介绍 / 本特性引入的端到端流程"段。本节不重复绘制；以下补充关键时序约束：

- C2 必须在 C3 之前完成（F0.1 编译次序硬约束）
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
| 兜底编译失败（ATC 期） | ATC 报错退出（兜底是 C1a/C1b 必需，无降级） |
| **P1**：ATC 期 EP 预切失败 | ATC 报错退出（B7 阻塞项确认前为已知风险）；F1.1 异常路径 |
| **P1**：某个 EP autofuse 编译失败 | WARNING + 该 EP 只含兜底；其它 EP 保留 autofuse 路径 |
| **P1**：某个 EP 兜底编译失败 | ATC 报错退出（兜底是 C1b 必需，无降级） |
| SaveToOm 内存不足 | 沿用现有 ModelHelper 错误处理 |
| ACL 加载时 SoBin 反序列化失败 | 跳过该 SoBin + WARNING；若所有 autofuse SoBin 都失败 → 降级为兜底单模型 |
| autofuse ModelV2Executor 构造失败 | 降级为兜底单模型 + WARNING；dispatcher 不启用 |
| 兜底 ModelV2Executor 构造失败 | ACL 加载 fail-fast（C1a/C1b 底座，无降级） |
| 执行期 guard so handle 失效 | 跳过该 guard，继续下一条；全失效 → 自然 miss → 切兜底 |
| 执行期 miss_signal 切兜底（P0）| 回收 autofuse_executor 中间状态后调 fallback_executor 整图重跑；切换过程任何错误向用户上抛 ACL 错误码（保留诊断能力，不静默） |
| **P1**：中间 EP 全 miss（策略 β）| 该 EP 切兜底版执行；前面已 hit 的 EP 保留 device 中间结果不回退；C1b 实现位置 |
| **P1**：中间 EP 切兜底过程中兜底版也失败 | ACL 错误码上抛（极小概率，由 ATC 期兜底编译 fail-fast 保证）|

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
| **是否创建新线程** | DispatcherTable.Match 在调用线程同步执行 guard 链；不新建线程。F0.7 msprof 打点走现有 profiling ringbuffer，不引入新线程 | **不涉及** |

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
| **前置修复（缺陷 1）** | unfold 后 merged_graph `bin_file_buffer` ExtAttr 完整性（方案 A）| 构造含 autofuse so 的根图触发 unfold + 断言 | UT |
| **前置修复（缺陷 1）** | 关闭动态 shape 多流场景下 autofuse so 端到端落盘 | ATC + ACL 端到端，覆盖 `CreateSoPathHolder` 路径 | ST |
| **前置修复（缺陷 2）** | `SaveAutofuseSoBin` 在 `bin_file_buffer` ExtAttr 存在时正确填充 `ModelHelper::op_so_store_`（方案 C）| 构造 LoadOpSoBin 之后状态调用 `SaveAutofuseSoBin`，断言 `op_so_store_` 含 autofuse SoBin 项 | UT |
| **前置修复（缺陷 2）** | IR 构图 + `aclgrphSaveModel` repack 后 om SoBin 段含 autofuse 子段且可加载执行 | IR 构图端到端，build → save → 反序列化校验 SoBin 段 | ST |
| **前置修复（缺陷 2）** | `aclgrphBundleSaveModel` repack 路径同语义 | Bundle save 端到端 + 反序列化校验 | ST |
| **P0 功能** | F0.1 双路径编译（兜底成功 + autofuse 成功）| ATC 端到端 | ST |
| **P0 功能** | F0.1 autofuse 编译失败仅 WARNING、om 含兜底 | 注入 autofuse mock 失败 | UT + ST |
| **P0 功能** | F0.1 兜底编译失败 → ATC fail-fast | 注入兜底 mock 失败 | UT |
| **P0 功能** | F0.2 双模型 save/load（约定 key `__fallback__`）| UT + ST | UT + ST |
| **P0 功能** | F0.3 guard so 命名约定区分（guard / 子图）| UT | UT |
| **P0 功能** | F0.4 DispatcherTable 加载（单 guard / 多 guard / 全失败容错）| UT | UT |
| **P0 功能** | F0.5 节点级 hit | acl 推理 + 输出对比 | ST |
| **P0 功能** | F0.5 全 miss → 切兜底（C1a）不报错且数值正确 | acl 推理 + 输出对比 | ST |
| **P0 功能** | F0.6 `--host_env_cpu=arm` → om 只含兜底 | ATC 命令行 | ST |
| **P0 功能** | F0.7 msprof 打点数据完整 | msprof 数据校验 | ST |
| **性能** | hit 路径 host 侧 guard 链遍历开销 | profiling 打点测量 | ST |
| **性能** | miss 切兜底浪费量（F0.7 数据）| 真实小模型端到端 benchmark | ST / BBIT |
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

> **P1 详细 DT 推到 v3 / Phase 2 文档**。本文档 P1 只到功能需求层，DT 计划占位如下：
>
> | P1 占位 | 关键测试项 | 留待 v3/Phase 2 展开 |
> |---|---|---|
> | F1.1 | ATC 期 EP 预切正确性（含二三类算子的图切出预期 EP 序列）| 接口签名 + 用例集 |
> | F1.2 | 多 EP 元信息 save/load 完整性；旧 om 退化为单 EP 加载 | 兼容性矩阵 |
> | F1.3 | EP 级 DispatcherTable 加载、EP 入口 guard match 调度 | 接口签名 + 用例集 |
> | F1.4 | 中间 EP miss 策略 β：该 EP 切兜底、前后 EP 保留中间结果、输出数值正确 | 多 EP 端到端 ST + 数值精度校验 |

### 测试框架设计

当前测试框架（`tests/ge/st/testcase/test_autofuse_offline.cc` 已有 `CheckSaveAutofuseSo`）满足需求；**仅需打开当前被 `#if 0` 注释的 `CheckLoadAutofuseSo`** 并按上表扩展。无需新增类设计。

## 验收标准

| 标准 | 阈值 |
|------|------|
| **P0** 功能正确性 | hit autofuse / 全 miss 整图切兜底两路径输出与原 om 误差 ≤ 1e-5 |
| **P0** C1a 兜底强制 | 所有 P0 ST 用例中 DispatcherTable 0 次 return error 到用户 |
| 性能 — host 侧 guard 链遍历 | 典型 guard 数量下单次推理新增 < 10 μs |
| 性能 — 加载内存 | 双模型加载内存峰值 ≤ 2.2× 单模型 |
| 性能 — miss 浪费 | F0.7 上线后数据采集就位；hit 比例 / 浪费量数据周期性输出报告 |
| 向后兼容 | 旧 om 100% 加载执行；旧 ATC 脚本 100% 兼容 |
| UT 覆盖率 | 本次新增 / 修改代码 ≥ 80% |
| ST 通过率 | 100% |
| 跨特性回归 | external_weight / model_cache / dump / profiling / dynamic_gear / session 回归无新增失败 |
| 编码红线 | 无违反（`ge-code-reviewer` 强制） |
| `graph_metadef/` 改动 | 无（C5） |
| 前置缺陷修复缺陷 1 落地 | 关闭动态 shape 多流场景下 autofuse so 落盘正常，`CreateSoPathHolder` 不报 `Not exist autofuse so in bin_file_buffer` 错误（C8 / B5） |
| 前置缺陷修复缺陷 2 落地 | IR 构图 + `aclgrphSaveModel`（及 `aclgrphBundleSaveModel`）路径下，重打包 om 与一站式 ATC 路径产物在 SoBin 段（含 autofuse 子段）结构等价，可加载执行（C9 / B6）|
| **P1 占位** | P1 详细验收标准推到 v3 / Phase 2 文档。核心要求：①ATC 期 EP 预切产物正确性；②多 EP 端到端推理数值精度 ≤ 1e-5；③中间 EP miss 走策略 β、`CreateSoPathHolder` 与 EP 入口 guard match 不报错（C1b 强制）；④B7 阻塞项落地 |
| 文档齐备 | 新增 `docs/architecture/features/autofuse_offline.md`；更新 `compiler.md` / `runtime.md` autofuse 章节 |

---

## 设计文档检查结果

- [x] 需求分析层级校验：业务范围（in_scope / out_of_scope）未混入 Pass / IR / SoBin / stream / engine / dispatcher 等内部术语
- [x] 扩展特性现状机制：已在"整体介绍"完整走读 autofuse 在线场景三阶段机制
- [x] 流程优先校验："整体介绍 / 本特性引入的端到端流程"已闭环；功能需求每条反向追溯到流程节点
- [x] 模板对齐：按 `docs/guidelines/design_document_template.md` 章节排布；接口检查项 8 子项、编码检查项 2 子项均填实
- [x] 性能影响评估：optimizeStage1 / optimizeStage2 / build / loadmodelonline 四阶段已逐项评估
- [x] 关键特性设计原则：已加载 `docs/architecture/constraints/rt2_runtime.md`（C4）；本特性运行时全部挂 RT2.0
- [x] 跨特性交叉影响：已按 `cross_feature_check.md` 五场景逐项分析；"动态 Shape 静态子图（图拆分）" 行归入 P1 范围
- [x] graph_metadef/ 改动：无（D3 / D4 通过命名约定与复用现有字段实现）
- [x] 前置阻塞项：B1-B7 在"假设和依赖关系"显式列出（B5/B6 由前置缺陷修复节、B7 由 P1 ATC 期 EP 预切引入）
- [x] **功能层级化**：功能需求按 P0（F0.1-F0.7 必备闭环）/ P1（F1.1-F1.4 仅功能需求层）分层
- [x] **竞品调研**：已产出独立文档 [`autofuse离线推理竞品调研.md`](./autofuse离线推理竞品调研.md)，对标 PyTorch AOTI / TensorRT / TVM Relax / IREE+XLA；C1b 与 F1.4 策略 β 选型有竞品借鉴论证
- [x] 下游串接：本特性 ATC 不新增对外选项，无需 api-doc-generator；特性文档待 Phase 1 落地后产出
