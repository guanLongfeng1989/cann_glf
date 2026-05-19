# 子文档：GE 需求分析

## 描述

深度解析 GE (Graph Engine) 特性需求，提取编译目标、AscendIR 层级影响、引擎分区与 Pass 体系改动、内存与 om 约束、运行时版本选型。可独立调用，也可被 `SKILL.md` 主入口编排。

standalone: true

## 上下文加载（强制）

调用前必须先读取：
- `/home/hugo/code/ge_open/AGENTS.md` 的"架构文档加载"和"关键特性设计原则和软件约束"两张表
- `references/ge_glossary.md`

并根据 `requirement_text` 命中的触发词，按需加载 AGENTS.md 表中对应的特性/约束文档。

## 参数

| 参数 | 必填 | 说明 |
|------|------|------|
| `requirement_text` | 是 | 原始需求描述 |
| `existing_analysis` | 否 | 已有分析的部分结果（用于补充或修正） |
| `depth` | 否 | `light` / `standard` / `deep`，默认 `standard` |
| `constraints` | 否 | 显式约束（参见 SKILL.md 中的 constraints 表） |

`depth` 含义：
- `light`：仅提取核心编译目标和 P0 需求
- `standard`：完整覆盖 AscendIR 影响、Pass、引擎分区、内存、兼容性
- `deep`：增加 InferShape/Format 推导细节、Tiling 策略、跨进程通信影响、性能建模

## 输出格式（标准 JSON）

```json
{
  "version": "1.0",
  "domain": "GE / Graph Engine on Ascend",
  "confidence": "high | medium | low",

  "compilation_target": {
    "source_framework": "ONNX | Caffe | TensorFlow PB | MindSpore | 直接构造 AscendIR",
    "target_hardware": ["Ascend 950PR/Ascend 950DT", "Atlas A3 训练系列产品", "Atlas A3 推理系列产品", "Atlas A2 训练系列产品", "Atlas A2 推理系列产品", "Ascend 310", "Ascend Lite"],
    "execution_mode": "training | inference | both",
    "deployment_mode": "online (ATC + Runtime) | offline (om) | cloud-edge mixed",
    "runtime_version": "RT1.0 (Known Shape) | RT2.0 (Unknown Shape / Hybrid) | both"
  },

  "ir_requirements": {
    "ascend_ir_scope": ["ComputeGraph", "SubGraph", "Node", "OpDesc", "GeTensorDesc"],
    "anchor_usage": ["DataAnchor (InData/OutData)", "ControlAnchor (InCtrl/OutCtrl)"],
    "metadef_impact": "本特性是否新增 OpDesc / TensorDesc / 属性定义；若需修改 graph_metadef/ 必须显式声明并提供原因",
    "shape_inference": "static | symbolic (符号化推导) | dynamic with RT2.0",
    "format_inference": "OriginFormat / StorageFormat 处理；NCHW / NHWC / FRACTAL_NZ / FRACTAL_Z / NC1HWC0；TransData 插入与消除策略"
  },

  "engine_partition_requirements": {
    "engines_involved": ["AICore", "AICPU", "VectorEngine", "HCCL", "host_cpu_engine", "GE Local Engine"],
    "partition_strategy": "Cluster-based (EnginePartitioner) | DynamicShapePartition | 自定义",
    "engine_placer_impact": "是否影响 EnginePlacer 决策逻辑",
    "tiling_strategy": "static tiling | dynamic tiling | online tiling | tiling sink",
    "stream_impact": "是否影响 StreamAllocator（多流、流复用、event 同步）"
  },

  "pass_requirements": {
    "new_passes": [
      {
        "name": "PassName",
        "type": "GraphPass | NodePass",
        "stage": "PreRunOptimizeOriginalGraph | PreRunOptimizeSubGraph | PreRunAfterOptimizeSubGraph",
        "purpose": "做什么变换",
        "module_path": "compiler/graph/passes/<sub-category>/"
      }
    ],
    "affected_existing_passes": ["compiler/graph/passes/shape_optimize/", "compiler/graph/passes/format_optimize/", "compiler/graph/passes/fusion/", "compiler/graph/passes/memory_optimize/", "compiler/graph/passes/memory_conflict/", "compiler/graph/passes/multi_batch/", "compiler/graph/passes/variable_optimize/", "compiler/graph/passes/symbolic/", "compiler/graph/passes/control_flow_and_stream/", "compiler/graph/passes/standard_optimize/", "compiler/graph/passes/feature/"],
    "pattern_matcher_usage": "是否新增融合 Pattern；列出 pattern 形态、benefit 排序、与现有融合 Pass 的执行顺序"
  },

  "memory_requirements": {
    "symbol_to_anchors_impact": false,
    "block_mem_impact": "是否影响 block_mem 内存分配",
    "zero_copy_impact": "是否影响零拷贝路径（用户输入/输出地址）",
    "memory_conflict_impact": "是否产生新的内存读写冲突场景（Inplace、连续内存、子图地址隔离）",
    "peak_memory_target": "如有：< X GB",
    "om_size_constraint": "如有，给出 om 大小上限和超限策略"
  },

  "compat_requirements": {
    "om_backward_compat": "是否需要兼容旧 om",
    "guard_miss_fallback": "guard 失配时是否需要 fallback 策略（如有，描述目标）",
    "cross_compilation": "是否需要交叉编译能力",
    "ascend_ir_compat": "是否对外暴露 AscendIR 结构变更（影响下游 parser/）",
    "acl_atc_api_change": "是否新增/修改 ACL / ATC 对外接口（需 api-doc-generator 串接）"
  },

  "runtime_requirements": {
    "v1_impact": "是否影响 Known Shape Executor / DavinciModel / 模型下沉 / 地址刷新",
    "v2_impact": "是否影响 Unknown Shape Executor / Lowering / ExecuteGraph / ModelV2Executor",
    "hccl_integration": "是否涉及集合通信",
    "acl_integration": "是否新增/修改 ACL 接口"
  },

  "performance_requirements": {
    "metrics": [
      {"name": "compilation_time", "target": "< 5min", "scenario": "cold compile / warm compile", "priority": "P1"},
      {"name": "throughput", "target": "+X% vs baseline", "baseline": "<指定基线>", "priority": "P0"},
      {"name": "latency", "target": "< X ms", "scenario": "<指定场景>", "priority": "P0"},
      {"name": "om_size", "target": "< X MB", "priority": "P1"},
      {"name": "peak_memory", "target": "< X GB", "priority": "P1"}
    ]
  },

  "feature_documentation_required": {
    "new_feature_doc": "是否需要在 docs/architecture/features/ 下新增特性文档（如 autofuse.md）",
    "new_constraint_doc": "是否需要在 docs/architecture/constraints/ 下新增约束文档",
    "module_doc_update": "需要更新的 docs/architecture/modules/ 文档"
  },

  "test_strategy_hints": {
    "ut_modules": ["对应 tests/ut/ 子目录"],
    "st_modules": ["对应 tests/st/ 子目录"],
    "cross_feature_regression": "需要回归的其他特性 ST（参考 cross_feature_check.md）"
  },

  "assumptions": ["设计假设"],
  "open_questions": ["待澄清问题（confidence < high 时必填）"],
  "risk_indicators": ["高风险点"]
}
```

## 执行逻辑

1. 解析 `requirement_text`，识别显性和隐性技术约束
2. 按 GE 4 阶段编译管线（Parse → Preprocess → Optimize/Partition → Build → Runtime）逐层评估影响
3. 根据下方关键词映射表自动推断技术字段
4. 加载 AGENTS.md 中命中的特性/约束文档，将其设计原则映射为 `assumptions` 或 `risk_indicators`
5. 如 `confidence < high`，必须输出 `open_questions` 请求补充
6. 按 `depth` 控制输出粒度

## 关键词 → GE 字段映射

| 关键词 | 推断字段 |
|--------|----------|
| `om` / `离线` / `ATC` / `pb` 加载 | `compilation_target.deployment_mode = offline` |
| `RT2.0` / `动态 shape` / `dynamic` / `hybrid` | `runtime_version = RT2.0`，加载 `rt2_runtime.md` |
| `静态 shape` / `known shape` / `davinci model` / `sink` | `runtime_version = RT1.0`，加载 `known_shape_runtime.md` |
| `autofuse` / `融合` / `fuse` / `fusion engine` | `pass_requirements.new_passes` 类型为融合 Pass；定位到 `compiler/graph/passes/fusion/` |
| `Tiling` / `tiling sink` / `aicpu tiling` | `tiling_strategy`；加载 `tiling_sink.md` |
| `内存` / `block_mem` / `内存复用` / `零拷贝` / `连续内存` | `memory_requirements`；加载 `memory-constraints.md` |
| `流` / `stream` / `多流` / `event` | `stream_impact = true`；加载 `stream_allocator.md` |
| `图拆分` / `cluster` / `partition` / `动静拆分` | `partition_strategy`；加载 `graph_split.md` 和 `graph_spliter.md` |
| `集合通信` / `allreduce` / `HCCL` | `engines_involved` 含 `HCCL`；`hccl_integration = true` |
| `InferShape` / `符号化推导` / `OriginShape` / `StorageShape` | `shape_inference`；加载 `infer_shape.md` |
| `Format` / `TransData` / `OriginFormat` / `StorageFormat` | `format_inference`；加载 `infer_format.md` |
| `引擎` / `EnginePlacer` / `DNNEngine` / `OpsKernelInfoStore` | `engines_involved`；`engine_placer_impact`；加载 `engine.md` |
| `dump` / `溢出` / `落盘` | 加载 `datadump.md` |
| `external weight` / `FileConstant` / `权重分离` | 加载 `external_weight.md` |
| `多 batch` / `动态分档` / `dynamic_dims` | 加载 `dynamic_gear.md` |
| `常量折叠` | 加载 `constant_folding.md` |
| `Variable` / `变量管理` | 加载 `variable_manager.md` |
| `model cache` / `编译缓存` / `JIT 缓存` | 加载 `model_cache.md` |
| `profiling` / `msprof` / `性能调优` | 加载 `profiling.md` |
| `SO in OM` / `算子打包` | 加载 `so_in_om.md` |
| `TensorMove` / `冗余拷贝` | 加载 `tensormove_delete.md` |
| `zero copy` / `用户内存` | 加载 `zero_copy.md` |
| `concat` / `虚拟算子` / `不生成 Task` | 加载 `concat_no_task.md` |
| `GE Local` / `NoOp` / `PhonyConcat` / `PhonySplit` | 加载 `ge_local_operator.md` |
| `ACL` / `ATC` / `Session` / `对外接口` | `acl_atc_api_change = true`；后续触发 `api-doc-generator` |

## 示例

**输入**：

```json
{
  "requirement_text": "扩展 TensorMove 消除特性，识别更多冗余拷贝场景（跨子图边界、控制流入口），减少端到端 om 大小并降低 Runtime 拷贝开销。目标硬件 Atlas A3 训练系列产品 / Atlas A2 训练系列产品。",
  "depth": "standard"
}
```

**关键输出片段**：

```json
{
  "compilation_target": {
    "deployment_mode": "online (ATC + Runtime)",
    "target_hardware": ["Atlas A3 训练系列产品", "Atlas A2 训练系列产品"],
    "execution_mode": "training",
    "runtime_version": "both"
  },
  "pass_requirements": {
    "new_passes": [],
    "affected_existing_passes": ["compiler/graph/passes/standard_optimize/", "compiler/graph/passes/memory_optimize/"]
  },
  "memory_requirements": {
    "block_mem_impact": "潜在减少 block_mem 申请次数",
    "zero_copy_impact": "需评估对零拷贝路径的影响"
  },
  "compat_requirements": {
    "om_backward_compat": true,
    "acl_atc_api_change": false
  },
  "risk_indicators": [
    "跨子图边界识别可能与图拆分逻辑耦合，需走 graph_split 评审",
    "控制流入口的 TensorMove 消除需保证语义等价"
  ],
  "open_questions": [
    "扩展规则是否需要对外暴露开关？",
    "是否影响 dump / profiling 观测点？"
  ]
}
```
