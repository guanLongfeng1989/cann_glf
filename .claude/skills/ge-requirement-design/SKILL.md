---
name: ge-requirement-design
description: GE (Graph Engine) 特性需求设计全流程，包含需求分析、竞品调研、实现设计三段式产出。当用户提到需求设计、特性预研、特性方案、写设计文档、设计 spec、design document、写设计、技术方案、TDD、架构设计、竞品分析、对标 TensorRT/Inductor/XLA 等场景时使用此 skill。覆盖 GE 4 阶段编译流程（Parse → Preprocess → GraphOptimize/Partition → Build）、AscendIR 数据模型、Ascend 硬件约束（Ascend 950PR/950DT、Atlas A3、Atlas A2、Ascend 310/Lite）、om 模型产物约束、Pass 体系扩展、RT1.0/RT2.0 运行时选型。
---

# GE 特性需求设计

面向 GE 项目特性研发的三段式需求设计 skill：**需求分析 → 竞品调研 → 实现设计**。产出可直接用于评审的中间 JSON 文档和最终设计草案，并自动衔接下游 `api-doc-generator`、`docs/guidelines/cross_feature_check.md` 和 `docs/guidelines/design_document_template.md`。

## 触发场景

- 新特性预研（如 autofuse、tiling 下沉、新引擎接入、新执行器）
- 写详细设计文档前的方案调研
- 竞品分析（对标 Inductor / TensorRT / XLA / TVM / OpenXLA / ExecuTorch 等外部图编译器）
- 改造既有 GE 模块（Pass 体系、内存规划、引擎分区、Runtime）前的需求梳理

## 工作流程

### 步骤 1：上下文加载（强制）

触发后**必须**先读取下列文件，再开始分析：

| 文件 | 用途 |
|------|------|
| `/home/hugo/code/ge_open/AGENTS.md` | 项目级总览、架构文档索引表（"架构文档加载"和"关键特性设计原则和软件约束"两张表） |
| `.claude/skills/ge-requirement-design/references/ge_glossary.md` | GE 术语 ↔ 通用图编译器术语映射 |
| `docs/guidelines/design_document_template.md` | 设计文档模板（实现设计阶段对齐） |
| `docs/guidelines/cross_feature_check.md` | 跨特性检查清单 |

根据 `requirement_text` 命中的触发词，**按需**加载 AGENTS.md 表中对应的架构文档（如涉及内存就加载 `memory-constraints.md`，涉及 RT2.0 就加载 `rt2_runtime.md`），不要一次性全加载。

### 步骤 2：解析输入

输入参数：

| 参数 | 必填 | 说明 |
|------|------|------|
| `requirement_text` | 是 | 原始需求描述（如"做一个 autofuse 离线推理特性，guard miss 必须 fallback 原始 om"） |
| `focus_area` | 否 | `analysis` / `competitor` / `implementation` / `all`，默认 `all` |
| `previous_output` | 否 | 上次执行的部分结果，用于断点续传，含 `completed_steps` 和 `step_outputs` |
| `user_confirmation` | 否 | 每步完成后是否暂停确认，默认 `true` |
| `constraints` | 否 | 显式约束，见下表 |

`constraints` 字段：

| 子字段 | 示例 |
|--------|------|
| `timeline` | "6个月内 GA" |
| `team_size` | 5 |
| `target_hardware` | `["Ascend 950PR/Ascend 950DT", "Atlas A3 训练系列产品", "Atlas A2 训练系列产品"]` |
| `runtime_version` | `RT1.0` / `RT2.0` / `both` |
| `om_size_limit` | "≤ 2 GB" |
| `compat` | `{guard_miss_fallback: true, om_backward_compat: true}` |
| `affected_modules` | `["compiler/graph/optimize/", "runtime/v1/"]` |

### 步骤 3：执行三段式（扩展场景为四段）

根据 `focus_area` 和 `previous_output.completed_steps` 决定执行哪些子流程，依次调用：

1. **需求分析** → `analysis.md`：先产出黑盒 `requirement_analysis`（背景 / 业务目标 / 业务范围 / feature_type），再产出 `technical_decomposition`（设计衍生层），最后产出 `blockers`
2. **现状机制走读**（仅当 `analysis_output.requirement_analysis.feature_type == "extension"` 时执行） → `existing_mechanism.md`：走读被扩展能力在编译/加载/执行三阶段的现状机制，产出 `phases.*.key_steps`、`key_data_structures`、`key_abi`、`current_boundary`，最后给 `design_inputs_for_extension` 作为下游 implementation 的输入
3. **竞品调研** → `competitor.md`：对外部图编译器（Inductor、TensorRT、XLA、TVM 等）做对比，每条产出 `implications_for_ge` 和 `ge_equivalent` 双字段
4. **实现设计** → `implementation.md`：**先 `flow_design`（端到端三段流程）→ 再 `functional_points`（从流程抽取，反向追溯到流程节点与 business_scope）→ 再 `architecture` / `pass_design` / `runtime_design` 等承载层细节**。同时产出 `blocking_prerequisites`

每完成一步：
- 如 `user_confirmation = true`，展示该步骤摘要并询问"是否继续下一步"
- 将该步骤输出存入 `step_outputs[step_name]`

### 步骤 4：领域规则触发

在解析 `requirement_text` 时主动匹配关键词，将匹配结果作为隐式约束注入到所有子步骤：

| 关键词 | 触发动作 |
|--------|----------|
| `om` / `离线` / `ATC` | `deployment_mode = offline`；加载 om 大小约束子流程 |
| `autofuse` / `融合 Pass` | 加载 `compiler/graph/passes/fusion/` 模块；提示梳理融合 pattern、cost model、回退策略 |
| `RT2.0` / `动态 shape` / `dynamic` | `runtime_version = RT2.0`；加载 `docs/architecture/constraints/rt2_runtime.md` |
| `静态 shape` / `known shape` | 加载 `docs/architecture/constraints/known_shape_runtime.md` |
| `内存` / `block_mem` / `零拷贝` | 加载 `docs/architecture/constraints/memory-constraints.md` |
| `图拆分` / `cluster` / `partition` | 加载 `docs/architecture/constraints/graph_split.md` |
| `流` / `stream` / `多流` | 加载 `docs/architecture/constraints/stream_allocator.md` |
| `集合通信` / `allreduce` / `HCCL` | 标记 HCCL 引擎 + Stream 编排路径 |
| `Tiling` / `tiling sink` | 加载 `docs/architecture/features/tiling_sink.md` |
| `InferShape` / `符号化` | 加载 `docs/architecture/features/infer_shape.md` |
| `Format` / `TransData` | 加载 `docs/architecture/features/infer_format.md` |
| `引擎` / `EnginePlacer` | 加载 `docs/architecture/features/engine.md` |
| `dump` / `溢出` | 加载 `docs/architecture/features/datadump.md` |

### 步骤 5：聚合与下游串接

所有子步骤完成后产出最终结构：

```json
{
  "status": "completed | partial | need_clarification",
  "completed_steps": ["analysis", "existing_mechanism", "competitor", "implementation"],
  "outputs": {
    "analysis": { ... },
    "existing_mechanism": { ... },   // 仅 extension 场景非空
    "competitor": { ... },
    "implementation": { ... }
  },
  "summary": "本次需求设计的核心结论摘要（不超过 500 字）",
  "next_actions": [],
  "risk_flags": [],
  "blocking_prerequisites": []        // 来自 implementation.blocking_prerequisites
}
```

`next_actions` 的自动填充规则：

| 触发条件 | 自动加入的下一步 |
|----------|------------------|
| `implementation.integration_strategy.acl_integration` 非空 | "调用 `api-doc-generator` 生成对外接口文档" |
| `implementation.risk_mitigation` 含跨特性风险 | "对照 `docs/guidelines/cross_feature_check.md` 补齐影响清单" |
| 任意 | "按 `docs/guidelines/design_document_template.md` 模板产出最终设计 spec" |
| 触发了"关键特性设计原则和软件约束"中的文档 | "在设计 spec 中显式声明对应约束文档已加载并对齐" |

### 步骤 6：交付检查清单（实现设计阶段必走）

实现设计完成后，输出 `### 需求设计检查结果` 区块，按以下格式：

```
### 需求设计检查结果
- [x] 需求分析层级校验：requirement_analysis.business_scope 未混入 Pass / IR / SoBin / stream / engine / dispatcher 等内部术语
- [x] 扩展特性现状机制：已产出 existing_mechanism（feature_type=extension） / 不适用（feature_type=new）
- [x] 流程优先校验：implementation.flow_design 三段流程已闭环，所有 functional_points 反向可追溯到流程节点与 business_scope.in_scope
- [x] 架构文档加载：已加载 rt2_runtime.md / memory-constraints.md
- [x] 跨特性交叉影响：已按 cross_feature_check.md 逐场景分析，影响清单见 implementation.cross_feature_impacts
- [x] 设计文档模板对齐：已按 design_document_template.md 章节填充
- [x] 前置阻塞项：blocking_prerequisites 显式列出（含空数组场景）
- [x] om 约束（如触发）：列出 constraints 中声明的 om 大小上限、向后兼容、fallback 策略等并逐项校验
- [x] 下游串接：已建议调用 api-doc-generator 生成对外接口文档（如有 ACL/ATC 暴露）
```

## 断点续传

当 `previous_output.completed_steps` 非空时，跳过已完成步骤，仅执行剩余步骤。`step_outputs` 中已有的中间产物作为下游步骤的输入。

示例：
- 输入 `completed_steps: ["analysis", "competitor"]`，`focus_area: "implementation"` → 直接基于已有 analysis/competitor 输出执行 implementation
- 输入 `focus_area: "competitor"` → 仅执行竞品分析

## 子文档独立调用

`analysis.md` / `existing_mechanism.md` / `competitor.md` / `implementation.md` 四个文档均可独立调用（每个文档顶部都标记了 `standalone: true`）。但独立调用时**仍需先读取步骤 1 列出的强制上下文文件**。

`existing_mechanism.md` 独立调用时需手动提供 `existing_capability` 参数（业务语言描述要走读的能力）。

## 输出格式约定

- 中间产物：JSON（便于断点续传和机器后处理）
- 最终设计 spec：Markdown，按 `docs/guidelines/design_document_template.md` 模板章节填充
- 摘要：中文，简洁，不超过 500 字

## 注意事项

- 触发本 skill 时**不要**自动调用 `superpower brainstorming skill`（AGENTS.md 中的"需求开发"触发词）。两个 skill 定位不同：brainstorming 偏发散，本 skill 偏收敛和结构化产出。如果用户需要发散讨论，先用 brainstorming，再用本 skill 收敛。
- 涉及 `graph_metadef/` 的需求要特别警示：除非显式新增类型定义，否则不要修改 `graph_metadef/`（参考 AGENTS.md）
- 产品型号命名必须使用规范名称（Ascend 950PR/Ascend 950DT、Atlas A3 训练系列产品 等），参考 `api-doc-generator` SKILL.md 中的规则 #2
- 输出 GE 内部模块路径时使用真实路径（`compiler/graph/build/`、`compiler/graph/passes/`、`runtime/v1/`、`runtime/v2/`），不要使用通用术语（"frontend"、"middle-end"）作为主语
