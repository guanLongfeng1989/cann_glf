# 子文档：GE 实现设计

## 描述

基于 `analysis.md` 和 `competitor.md` 的输出，给出 GE 内部的实现方案：编译管线落点、模块改动清单、关键算法、里程碑、风险管控、跨特性影响、对外接口治理。产物对齐 `docs/guidelines/design_document_template.md` 模板。

可独立调用，也可被 `SKILL.md` 主入口编排。

standalone: true

## 上下文加载（强制）

调用前必须先读取：
- `references/ge_glossary.md`
- `/home/hugo/code/ge_open/docs/guidelines/design_document_template.md`（设计文档模板，最终 spec 输出对齐）
- `/home/hugo/code/ge_open/docs/guidelines/cross_feature_check.md`（跨特性检查清单）
- `/home/hugo/code/ge_open/docs/guidelines/编码红线.md`（编码红线）
- 根据 `analysis_output.runtime_requirements`、`memory_requirements`、`pass_requirements` 命中的约束文档（`docs/architecture/constraints/*.md`）

## 参数

| 参数 | 必填 | 说明 |
|------|------|------|
| `analysis_output` | 是 | `analysis.md` 输出 |
| `competitor_output` | 否 | `competitor.md` 输出，用于借鉴外部经验 |
| `constraints` | 否 | 显式约束（timeline、team_size、affected_modules 等） |
| `design_depth` | 否 | `overview` / `architecture` / `detailed`，默认 `architecture` |

## 输出格式（标准 JSON）

```json
{
  "version": "1.0",
  "domain": "GE / Graph Engine on Ascend",

  "architecture": {
    "summary": "一句话方案概要",
    "compilation_pipeline": [
      {
        "stage": "Parse",
        "input": "ONNX / Caffe / TF PB / MindSpore",
        "output": "AscendIR ComputeGraph",
        "key_components": ["parser/onnx", "parser/caffe", "parser/tensorflow", "parser/mindspore"],
        "module_path": "parser/",
        "this_feature_impact": "本特性是否在此阶段有改动"
      },
      {
        "stage": "Preprocess",
        "input": "ComputeGraph",
        "output": "Normalized ComputeGraph",
        "key_components": ["GraphPrepare", "InferShape", "InferFormat", "InsertTransData"],
        "module_path": "compiler/graph/preprocess/",
        "this_feature_impact": "..."
      },
      {
        "stage": "GraphOptimize / Partition",
        "input": "Normalized Graph",
        "output": "Optimized + Partitioned Graph",
        "key_components": ["PreRunOptimizeOriginalGraph", "EnginePartition (EnginePlacer + Cluster)", "PreRunOptimizeSubGraph", "PreRunAfterOptimizeSubGraph", "Pattern Matcher", "Pass Registry"],
        "module_path": "compiler/graph/optimize/ + compiler/graph/partition/ + compiler/graph/passes/",
        "this_feature_impact": "..."
      },
      {
        "stage": "Build",
        "input": "Optimized Graph",
        "output": "om Model",
        "key_components": ["StreamAllocator", "MemoryPlanner (SymbolToAnchors + block_mem)", "TaskBuilder", "ModelSerializer"],
        "module_path": "compiler/graph/build/",
        "this_feature_impact": "..."
      },
      {
        "stage": "Runtime Load & Execute",
        "input": "om Model + 用户输入",
        "output": "Tensor Outputs",
        "key_components": ["RT1.0 Known Shape Executor (DavinciModel / 模型下沉)", "RT2.0 Unknown Shape Executor (Hybrid / Lowering / ModelV2Executor)", "HCCL", "ACL"],
        "module_path": "runtime/v1/ + runtime/v2/",
        "this_feature_impact": "..."
      }
    ],

    "modules": [
      {
        "name": "<新增/修改的模块>",
        "responsibility": "...",
        "module_path": "compiler/graph/.../...",
        "interfaces": ["公共类/函数签名"],
        "dependencies": ["graph_metadef/", "base/", "其他模块"],
        "is_new": false,
        "constraints_to_obey": ["docs/architecture/constraints/<对应约束文档>"]
      }
    ],

    "data_model": {
      "ascend_ir_changes": "本特性是否新增/修改 AscendIR 对象（OpDesc、TensorDesc、Attr）；如改动 graph_metadef/ 必须有明确理由",
      "anchor_usage_changes": "是否新增 Anchor 类型或改变现有 Anchor 语义",
      "om_format_changes": "om 模型格式是否变更；如变更需保证向后兼容",
      "cache_format_changes": "model_cache / JIT 缓存格式变更"
    }
  },

  "key_algorithms": {
    "<algorithm_name>": {
      "purpose": "...",
      "strategy": "...",
      "ge_module": "对应实现位置",
      "borrowed_from": "竞品对应做法（来自 competitor_output.borrow_and_avoid.borrow）",
      "complexity": "时间/空间复杂度",
      "edge_cases": ["边界场景"]
    }
  },

  "pass_design": {
    "new_passes": [
      {
        "name": "...",
        "type": "GraphPass | NodePass",
        "stage": "PreRunOptimizeOriginalGraph | PreRunOptimizeSubGraph | PreRunAfterOptimizeSubGraph",
        "module_path": "compiler/graph/passes/<sub>/",
        "registration": "如何注册到 Pass Registry",
        "pattern": "如使用 Pattern Matcher，列出模式骨架",
        "rerun_policy": "立即重遍历 / 延迟重遍历 / 不重遍历",
        "interaction_with_others": "与现有 Pass 的执行顺序约束"
      }
    ],
    "modified_passes": [
      {"name": "...", "module_path": "...", "change": "..."}
    ]
  },

  "engine_and_partition_design": {
    "engines_affected": ["AICore", "AICPU", "VectorEngine", "HCCL", "GE Local Engine"],
    "engine_placer_changes": "如有",
    "partition_algorithm": "Cluster-based / DynamicShapePartition / 自定义；HasSecondPath 校验",
    "subgraph_strategy": "子图切分策略"
  },

  "memory_and_stream_design": {
    "memory_planner_changes": "是否影响 SymbolToAnchors / block_mem / zero_copy",
    "stream_allocator_changes": "是否影响多流编排、流复用、event 同步",
    "memory_conflict_handling": "新增 Inplace / 连续内存场景的冲突处理",
    "om_size_strategy": "om 大小控制策略（如有上限，列出超限处理：拆分 / 降级 / 失败）"
  },

  "runtime_design": {
    "v1_changes": "Known Shape Executor / DavinciModel / 模型下沉 / 地址刷新 改动",
    "v2_changes": "Unknown Shape Executor / Lowering / ExecuteGraph 改动",
    "guard_design": "guard 注入点、guard 校验时机、guard miss 时的 fallback 策略（必须 fallback 原始 om 时显式声明）",
    "cross_runtime_compat": "RT1.0 / RT2.0 共存策略"
  },

  "external_interface_design": {
    "acl_api_changes": [
      {"name": "新增/修改的 ACL 接口", "header": "对应头文件", "doc_action": "需要 api-doc-generator 生成对外接口文档"}
    ],
    "atc_options": ["新增 ATC 命令行选项及默认值"],
    "session_api_changes": "Session 接口变更",
    "ascend_ir_external_changes": "对外暴露的 AscendIR 结构变更（如有，需 parser/ 同步）"
  },

  "milestones": [
    {
      "phase": "特性预研",
      "deliverables": ["需求/竞品/实现设计三份 JSON 产出", "设计 spec 草案（按 design_document_template.md）"],
      "exit_criteria": "评审通过"
    },
    {
      "phase": "详细设计",
      "deliverables": ["详细设计文档（含本节所有字段）", "跨特性影响清单（cross_feature_check.md 逐场景分析）", "对外接口草案"],
      "exit_criteria": "评审通过 + 接口冻结"
    },
    {
      "phase": "编码",
      "deliverables": ["源码 PR（遵循编码红线）", "Pass 注册与单测桩"],
      "exit_criteria": "通过 ge-code-reviewer 检视"
    },
    {
      "phase": "UT",
      "deliverables": ["UT 用例（覆盖率目标 ≥ X%）"],
      "exit_criteria": "ge-dt-runner --ut 全通过"
    },
    {
      "phase": "ST",
      "deliverables": ["ST 用例（关键场景 + 边界场景）"],
      "exit_criteria": "ge-dt-runner --st 全通过"
    },
    {
      "phase": "跨特性回归",
      "deliverables": ["跨特性 ST 回归报告（覆盖 cross_feature_check.md 中影响的特性）"],
      "exit_criteria": "无回归"
    },
    {
      "phase": "验收",
      "deliverables": ["性能数据 vs 基线", "对外文档（api-doc-generator 生成）", "特性文档（docs/architecture/features/ 下新增）"],
      "exit_criteria": "性能达标 + 文档齐备"
    }
  ],

  "risk_mitigation": [
    {
      "risk": "om 产物约束未对齐（大小、向后兼容、产物自包含）",
      "category": "om_constraint",
      "probability": "medium",
      "impact": "high",
      "mitigation": "在详细设计中明确 om 大小上限、超限策略、向后兼容承诺",
      "contingency": "降级或失败返回，并在 release notes 中显式说明"
    },
    {
      "risk": "Runtime 兼容性问题（guard 失配、RT1.0/RT2.0 共存）",
      "category": "runtime_compat",
      "probability": "medium",
      "impact": "high",
      "mitigation": "明确 guard 注入点、校验时机和失配处理路径；走 ST 回归",
      "contingency": "Runtime 显式日志 + 安全降级"
    },
    {
      "risk": "跨特性影响遗漏",
      "category": "cross_feature",
      "probability": "high",
      "impact": "medium",
      "mitigation": "强制按 docs/guidelines/cross_feature_check.md 逐场景分析",
      "contingency": "上线前补充跨特性 ST"
    },
    {
      "risk": "graph_metadef/ 未授权改动",
      "category": "metadef_constraint",
      "probability": "low",
      "impact": "high",
      "mitigation": "除新增类型定义外，禁止修改 graph_metadef/（参考 AGENTS.md）",
      "contingency": "如确需改动需走 graph_metadef.md 约束评审"
    },
    {
      "risk": "编码红线违反",
      "category": "code_red_line",
      "probability": "low",
      "impact": "high",
      "mitigation": "PR 检视必走 docs/guidelines/编码红线.md（ge-code-reviewer 已强制）",
      "contingency": "PR 整改"
    }
  ],

  "integration_strategy": {
    "parser_integration": "parser/<format>/ 接入路径（如需要）",
    "runtime_integration": "RT1.0 / RT2.0 适配（runtime/v1/ / runtime/v2/）",
    "acl_integration": "对外 ACL/ATC API 暴露（如非空，触发 api-doc-generator）",
    "session_integration": "Session 层适配（如需要）",
    "cross_feature_integration": "必须填写 docs/guidelines/cross_feature_check.md 清单",
    "feature_documentation": "新增 docs/architecture/features/<feature>.md 文档"
  },

  "cross_feature_impacts": {
    "method": "按 docs/guidelines/cross_feature_check.md 逐场景分析",
    "scenarios": [
      {"scenario": "动态 shape", "affected": "yes/no", "impact": "...", "mitigation": "..."},
      {"scenario": "内存复用", "affected": "yes/no", "impact": "...", "mitigation": "..."},
      {"scenario": "流分配", "affected": "yes/no", "impact": "...", "mitigation": "..."},
      {"scenario": "零拷贝", "affected": "yes/no", "impact": "...", "mitigation": "..."},
      {"scenario": "external weight", "affected": "yes/no", "impact": "...", "mitigation": "..."},
      {"scenario": "dump / 溢出", "affected": "yes/no", "impact": "...", "mitigation": "..."},
      {"scenario": "model cache", "affected": "yes/no", "impact": "...", "mitigation": "..."},
      {"scenario": "profiling", "affected": "yes/no", "impact": "...", "mitigation": "..."}
    ]
  },

  "test_strategy": {
    "ut_plan": [
      {"target": "tests/ut/<sub>/...", "scenarios": ["..."]}
    ],
    "st_plan": [
      {"target": "tests/st/<sub>/...", "scenarios": ["关键场景", "边界场景", "异常场景（如 guard miss）"]}
    ],
    "regression_st": ["跨特性回归列表"],
    "performance_benchmark": "性能基线 + 验收阈值"
  },

  "success_criteria": [
    "功能正确性：与基线数值误差 ≤ X",
    "性能：throughput/latency 达到 analysis.performance_requirements.metrics",
    "om 大小：≤ 设定上限",
    "UT 覆盖率：≥ X%",
    "ST 通过率：100%",
    "跨特性回归：无新增失败",
    "对外接口文档：齐备（api-doc-generator 产出）",
    "编码红线：无违反",
    "无 graph_metadef/ 未授权改动"
  ],

  "next_actions": [
    "（自动填充）调用 api-doc-generator 生成对外接口文档",
    "（自动填充）对照 docs/guidelines/cross_feature_check.md 补齐影响清单",
    "（自动填充）按 docs/guidelines/design_document_template.md 模板产出最终设计 spec",
    "（自动填充）在 docs/architecture/features/ 下新增特性文档"
  ]
}
```

## 执行逻辑

1. **管线映射**：从 `analysis_output` 的字段反推哪些 GE 阶段受影响：
   - `ir_requirements.metadef_impact` → Parse + graph_metadef/
   - `pass_requirements` → GraphOptimize（按 stage 字段定位）
   - `engine_partition_requirements` → EnginePartition
   - `memory_requirements` / `stream_impact` → Build
   - `runtime_requirements.v1_impact` / `v2_impact` → Runtime
2. **模块改动清单**：将管线映射结果细化为具体模块路径（必须用真实路径，参考 `references/ge_glossary.md`）
3. **算法选择**：从 `competitor_output.borrow_and_avoid.borrow` 中挑选可借鉴的外部经验，落到 `key_algorithms.borrowed_from`
4. **里程碑**：固定按 `特性预研 → 详细设计 → 编码 → UT → ST → 跨特性回归 → 验收` 七阶段产出（不要自创节奏）
5. **风险管控**：必须包含 `om_constraint` / `runtime_compat` / `cross_feature` / `metadef_constraint` / `code_red_line` 五大固定类别的风险评估，缺一不可
6. **跨特性影响**：必须填 `cross_feature_impacts.scenarios`，按 `cross_feature_check.md` 逐场景标记
7. **next_actions 自动填充**（参见 SKILL.md 步骤 5 规则）
8. 按 `design_depth` 控制粒度：
   - `overview`：仅 architecture + milestones + risk_mitigation
   - `architecture`：增加 modules + key_algorithms + cross_feature_impacts
   - `detailed`：增加 pass_design + memory_and_stream_design + runtime_design + test_strategy 全部细节

## 交付检查清单

实现设计完成后**必须**输出以下格式的检查结果（与 SKILL.md 步骤 6 一致）：

```
### 需求设计检查结果
- [x] 架构文档加载：已加载 <列出加载的 docs/architecture/*.md 文件>
- [x] 跨特性交叉影响：已按 cross_feature_check.md 逐场景分析，影响清单见 cross_feature_impacts.scenarios
- [x] 设计文档模板对齐：已按 design_document_template.md 章节填充
- [x] 编码红线：已加载 docs/guidelines/编码红线.md，方案不违反红线
- [x] om 约束（如触发）：列出 analysis.constraints 中声明的 om 大小上限、向后兼容、guard/fallback 等并逐项校验
- [x] graph_metadef/ 改动：<无 / 仅新增类型定义，理由 ...>
- [x] 下游串接：已建议调用 api-doc-generator 生成对外接口文档
```

## 注意事项

- `architecture.modules` 中所有模块路径**必须**是真实路径；编造路径会导致后续编码阶段卡死
- `pass_design.new_passes[].stage` 字段只能取 `PreRunOptimizeOriginalGraph` / `PreRunOptimizeSubGraph` / `PreRunAfterOptimizeSubGraph` 三个值（参考 AscendIR 编译管线）
- 涉及对外接口时，`integration_strategy.acl_integration` **必须**非空，且 `next_actions` 必须包含调用 `api-doc-generator`
- 涉及 `runtime_requirements.v2_impact` 时，**必须**在 `runtime_design.guard_design` 中明确 guard miss fallback 策略
- 涉及 om 产物的所有特性，**必须**在 `risk_mitigation` 中包含 `om_constraint` 风险条目
- 产品型号命名规范同 SKILL.md（Ascend 950PR/Ascend 950DT、Atlas A3 训练系列产品 等）
