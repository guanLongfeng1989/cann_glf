# Unknown Graph根因分析与定位完全指南

本文档介绍GE编译阶段Unknown Graph（动态Shape）的触发场景、根因算子定位方法及解决方案，适用于模型编译过程中动态Shape相关问题的分析与排查。

**核心说明**：**动态Shape（Unknown Shape）指编译期无法推导出固定维度信息（Shape中包含-1或-2）**。问题排查的核心思路是：定位第一个输出变为Unknown Shape的算子，该算子即为触发动态Shape的根因算子。

---

## 一、核心概念

### 1.1 Unknown Graph

**定义**: 图被标记为 `ATTR_NAME_GRAPH_UNKNOWN_FLAG=true`，表示该图需要动态shape调度。

**影响**:
- 图会被拆分为known子图和unknown子图
- unknown子图使用HyDavinciModel执行（动态调度）
- known子图使用DavinciModel执行（静态编译）

### 1.2 Unknown Shape Node

**定义**: 算子被判定为需要动态执行，满足以下任一条件：
- 被设置 `ATTR_NAME_FORCE_UNKNOWN_SHAPE=true`
- 被设置 `ATTR_NAME_IS_UNKNOWN_SHAPE=true`
- Shape包含-1/-2且不支持no tiling
- OpEngine为HostCpu
- 子图unknown
- Dynamic TilingDepend不支持tiling sink
- 不支持地址刷新

### 1.3 No Tiling机制

**定义**: 算子虽然shape unknown，但可以在编译时确定tiling参数，无需运行时计算。

**判断条件**（`IsNodeSupportNoTiling`）:
```
1. 算子类型支持export shape（如Data、OpTiling等）
2. 输入节点的引擎支持export shape
3. 存在ATTR_NAME_OP_EXPORT_SHAPE_ENGINE属性包含输入节点引擎名
```

**意义**:
- shape unknown + 支持no tiling → 可静态编译（known子图）
- shape unknown + 不支持no tiling → 必须动态调度（unknown子图）

### 1.4 Unknown Shape判断

**函数**: `GeShape::IsUnknownShape`

**文件**: `graph_metadef/graph/normal_graph/ge_tensor.cc`

**判定条件**:
```c++
return std::any_of(dims.begin(), dims.end(), [](const int64_t &dim) {
    return (dim == UNKNOWN_DIM) ||      // -1: 单个维度未知
           (dim == UNKNOWN_DIM_NUM) ||  // -2: 维度数量未知
           (dim < 0);                   // 维度小于0
});
```

---

## 二、根因分类

Unknown Graph的根本原因是图中存在unknown shape算子。算子被判定为unknown有两类场景：

**设置属性场景**：FE或GE在优化阶段设置 `ATTR_NAME_FORCE_UNKNOWN_SHAPE=true`

**判定场景**：GE在判定阶段根据条件直接标记为unknown，不设置属性

### 2.1 原始模型动态Shape

原始模型的输入/输出Shape包含动态维度（-1/-2），属于原生动态模型，编译时直接触发动态调度。

**排查方法**：可通过 [Netron](https://github.com/lutzroeder/netron) 工具查看模型原始输入、输出Shape信息，确认是否存在-1/-2动态维度。

### 2.2 FE设置场景

FE在engines目录的优化阶段设置属性：

| 场景 | 触发条件 | GE日志关键词 | FE日志关键词 |
|------|----------|--------------|--------------|
| DT_STRING类型 | 算子输入/输出为DT_STRING类型 | `marked force unknown node forcibly` | `DT_STRING`, `data_type is DT_STRING` |
| HCCL算子限制 | AllToAllV/AllToAll/AllToAllVC/AllGatherV/ReduceScatterV算子 | `marked force unknown node forcibly` | `HCCL.*unknown`, `AllToAll`, `unknown shape value is set` |
| HCCL内存超限 | 通信内存超过CCL buffer限制 | `marked force unknown node forcibly` | `memory size exceeds CCL buffer` |
| HCCL任务数超限 | 任务数超过最大限制 | `marked force unknown node forcibly` | `taskNum >= taskMaxNum` |
| DVPP算子 | DVPP预处理算子 | `marked force unknown node forcibly` | `DVPP`, `强制设置为动态算子` |
| ACLNN算子 | ACLNN_ONLY类型或fallback到ACLNN | `marked force unknown node forcibly` | `ACLNN`, `aclnn_only`, `is an aclnn_only operation` |
| TF融合DT_STRING | TensorFlow融合图包含DT_STRING | `marked force unknown node forcibly` | `TfOptimizer`, `spec_string_flag` |

### 2.3 GE设置场景

GE在compiler/graph目录的动态拆分阶段设置属性：

| 场景 | 触发条件 | GE日志关键词 |
|------|----------|--------------|
| Stage分割 | 节点被标记为Stage分割节点 | `marked force unknown node forcibly`, `Stage`, `ATTR_STAGE_LEVEL` |
| Data Flow算子 | 动态数据流算子 | `marked force unknown node forcibly`, `DataFlow`, `MarkDataFlowOpAttr` |
| TilingDepend不支持sink | Dynamic TilingDepend算子不支持tiling sink | `force unknown as dynamic tilingDependent` |
| 不支持地址刷新 | 算子不支持地址刷新机制 | `force unknown as it does not support address refresh` |

### 2.4 GE判定场景

GE在判定阶段根据条件直接标记为unknown：

| 场景 | 判定条件 | GE日志关键词 |
|------|----------|--------------|
| Shape unknown且不支持no tiling | 算子输入/输出shape包含-1/-2，且不支持no tiling机制 | `cannot support no tiling` |
| HostCpu引擎算子 | 算子引擎名为"DNN_VM_HOST_CPU" | `Mark host cpu node.*unknown as host engine` |
| 子图unknown传播 | 子图包含unknown算子，导致父节点unknown | `Mark node.*unknown as subgraph unknown` |
| 纯Data+NetOutput图 | 图中只有Data(-1)和NetOutput(-1)，无中间算子 | `Graph.*do not need dynamic shape partition` |
| 纯常量无输入子图 | 子图仅包含NetOutput，无外部数据输入，只有无入边的Const/ConstOp/Variable | 后续补充日志关键词 |

**纯常量无输入子图示例**：

```
┌─────────────────────────────────┐
│  Const(无入边)                   │
│         ↓                       │
│  Variable(无入边)                │
│         ↓                       │
│  NetOutput                      │
└─────────────────────────────────┘
```

GE会将其标记为Unknown Graph，强制走动态调度。

---

## 三、排查流程

### 3.1 定位思路

**核心思路**：逐个场景搜索日志关键词，找到匹配场景即可定位根因算子和具体原因。

第二章已列出所有场景及对应的日志关键词，排查时按场景优先级逐个搜索：
- 搜索场景1关键词 → 没找到 → 不是场景1
- 搜索场景2关键词 → 找到了 → 确认是场景2，日志中包含算子名称和具体原因

### 3.2 日志开启方式

```bash
# 开启日志打屏
export ASCEND_SLOG_PRINT_TO_STDOUT=1

# 日志级别
atc --log=info
```

日志路径：`$HOME/ascend/log`

### 3.3 排查步骤

**第一步：确认图被标记为unknown**

```bash
grep -E "SetGraphUnknownFlag|mark graph.*unknown" ge_compiler.log
```

**第二步：逐场景搜索日志关键词**

按以下优先级搜索，找到匹配场景即可确定根因：

| 序号 | 搜索命令 | 场景 | 搜索结果说明 |
|------|---------|------|-------------|
| 1 | `grep "force unknown as dynamic tilingDependent"` | TilingDepend不支持sink | 搜到即确定根因算子 |
| 2 | `grep "force unknown as it does not support address refresh"` | 不支持地址刷新 | 搜到即确定根因算子 |
| 3 | `grep "Mark host cpu node.*unknown"` | HostCpu引擎算子 | 搜到即确定根因算子 |
| 4 | `grep "Graph.*do not need dynamic shape partition"` | 纯Data+NetOutput图/纯常量子图 | 搜到即确定根因 |
| 5 | `grep "cannot support no tiling"` | Shape unknown | 搜到即确定根因算子，需检查模型输入shape配置 |
| 6 | `grep "marked force unknown node forcibly"` | FE/GE设置属性 | 搜到需继续第三步追溯 |

**第三步：追溯属性设置源（仅针对序号6场景）**

如果第二步搜到"marked force unknown node forcibly"，说明FE或GE在优化阶段设置了属性，继续搜索以下关键词定位具体场景：

```bash
# 搜索FE场景关键词
grep -E "DT_STRING|data_type is DT_STRING" ge_compiler.log         # DT_STRING类型
grep -E "HCCL.*unknown|AllToAll|unknown shape value is set" ge_compiler.log  # HCCL算子
grep -E "DVPP|强制设置为动态算子" ge_compiler.log                    # DVPP算子
grep -E "ACLNN|aclnn_only" ge_compiler.log                          # ACLNN算子
grep -E "TfOptimizer|spec_string_flag" ge_compiler.log              # TF融合DT_STRING

# 搜索GE场景关键词
grep -E "Stage|ATTR_STAGE_LEVEL" ge_compiler.log                    # Stage分割
grep -E "DataFlow|MarkDataFlowOpAttr" ge_compiler.log               # Data Flow算子
```

每个场景搜到后，日志中会包含算子名称和具体触发原因，直接定位问题。

### 3.4 辅助定位方法

如果日志关键词搜索无法定位（如日志不完整），可使用以下辅助方法：

#### 方法一：InferShape日志追踪

GE在InferShape执行前后会打印算子shape信息，可追踪shape变化定位根因算子。

```bash
grep -E "before_infer|after_infer" ge_compiler.log
```

**定位方法**：
1. 按日志顺序从上至下遍历
2. 定位**第一个**输出shape包含-1/-2的算子
3. 该算子即为根因算子

#### 方法二：Dump图可视化

使用ATC `--dump_mode`生成JSON，可视化查看算子shape。

```bash
# 原始模型
atc --mode=1 --om=model.pb --json=out.json --framework=3 --dump_mode=1

# 离线模型
atc --mode=1 --om=model.om --json=out.json --dump_mode=1

# GE Dump图
atc --mode=5 --om=ge_proto_x.txt --json=out.json --dump_mode=1
```

**定位方法**：
1. 打开JSON文件
2. 遍历算子列表，查看输入/输出Shape
3. 定位**第一个**输出Shape包含-1或-2的算子

> 更多功能参考：[--dump_mode](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/devaids/atctool/atlasatcparam_16_0081.html)

### 3.5 快速定位命令

```bash
# 一键搜索所有场景关键词（推荐）
grep -E "SetGraphUnknownFlag|force unknown|Mark.*unknown|Collect.*as unknown|DT_STRING|HCCL|ACLNN|DVPP" ge_compiler.log | tail -100
```

### 3.6 常见场景示例

#### 场景一：DT_STRING类型算子

**GE日志**：
```
Collect node xxx as unknown as it was marked force unknown node forcibly
```

**FE日志**：
```
Op [xxx], data_type is DT_STRING, set attr[_force_unknown_shape] success
```

**根因**：算子输入/输出为DT_STRING类型

**解决方案**：
- 检查模型是否真的需要DT_STRING类型
- 考虑转换为INT32等可静态编译的类型

#### 场景二：Shape unknown算子

**GE日志**：
```
Mark node xxx unknown as shape unknown, and cannot support no tiling
```

**根因**：算子shape包含-1/-2，且不支持no tiling

**解决方案**：
- 使用`--input_shape`指定具体shape
- 使用`--dynamic_batch_size`或`--dynamic_dims`配置多档位

#### 场景三：HostCpu引擎算子

**GE日志**：
```
Mark host cpu node xxx unknown as host engine as it relies on the runtime scheduler for execution
```

**根因**：算子引擎为"DNN_VM_HOST_CPU"

**解决方案**：
- 检查是否可以切换到其他引擎
- 某些算子必须HostCpu执行，无法避免

#### 场景四：HCCL算子限制

**GE日志**：
```
Collect node xxx as unknown as it was marked force unknown node forcibly
```

**FE日志**：
```
graph[xxx]: node [xxx] op type [AllToAllV] unknown shape value is set
```

**根因**：AllToAllV等HCCL算子不支持动态shape下沉

**解决方案**：
- 考虑使用AllReduce等替代算子
- 优化内存使用避免超限

---

## 四、开发参考

### 4.1 关键文件索引

> **说明**：行号仅供参考，代码版本更新后行号可能变化，请通过函数名定位具体代码位置。

**GE核心文件**：

| 文件 | 关键函数 | 功能 |
|------|----------|------|
| `compiler/graph/partition/dynamic_shape_partition.cc` | IsUnknownShapeNode | 算子unknown判定主入口 |
| `compiler/graph/partition/dynamic_shape_partition.cc` | IsNodeSupportNoTiling | No tiling支持判定 |
| `compiler/graph/partition/dynamic_shape_partition.cc` | JudgeUnknownShapeForTilingDependNode | TilingDepend判定 |
| `compiler/graph/partition/dynamic_shape_partition.cc` | IsNodeSupportAddrRefresh | 地址刷新支持判定 |
| `compiler/graph/partition/dynamic_shape_partition.cc` | Partition | 动态shape拆分主流程 |
| `compiler/graph/partition/stage_partitioner.cc` | Partition | Stage分割节点标记 |
| `compiler/graph/partition/optimizer/dynamic_data_flow_partitioner_pass.cc` | MarkDataFlowOpAttr | Data Flow算子标记 |
| `graph_metadef/graph/utils/node_utils.cc` | GetNodeUnknownShapeStatus | Shape unknown基础查询 |
| `graph_metadef/graph/normal_graph/ge_tensor.cc` | GeShape::IsUnknownShape | Shape维度检查 |

**FE核心文件**：

| 文件 | 关键函数 | 功能 |
|------|----------|------|
| `engines/cpu_engine/common/aicpu_graph_optimizer/aicpu_graph_optimizer.cc` | AddDtStringUnknownAttr | DT_STRING类型标记 |
| `engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_graph_optimizer.cc` | SetUnknownShapeAttr | HCCL算子限制标记 |
| `engines/dvpp_engine/common/dvpp_optimizer.cc` | SetDvppOpAttr/SetAiCpuOpAttr | DVPP算子标记 |
| `engines/nn_engine/optimizer/graph_optimizer/op_setter/op_setter.cc` | SetAclnnAttr | ACLNN算子标记 |
| `engines/cpu_engine/tf_engine/tf_optimizer/tf_optimizer.cc` | OptimizeFusedGraph | TF融合DT_STRING标记 |

### 4.2 属性定义

**算子属性**：

| 属性名 | 设置者 | 含义 |
|--------|--------|------|
| `ATTR_NAME_FORCE_UNKNOWN_SHAPE` | FE/GE | 强制标记为unknown shape算子 |
| `ATTR_NAME_IS_UNKNOWN_SHAPE` | GE | 标记为unknown shape算子 |
| `ATTR_NAME_DYNAMIC_TILING_DEPEND_OP` | GE | 标记为Dynamic TilingDepend算子 |
| `ATTR_NAME_OP_NO_TILING` | GE | 标记为支持no tiling算子 |
| `ATTR_NAME_IS_SUPPORT_ADDR_REFRESH` | - | 是否支持地址刷新 |

**图属性**：

| 属性名 | 含义 |
|--------|------|
| `ATTR_NAME_GRAPH_UNKNOWN_FLAG` | 图是否为unknown graph |
| `ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED` | 图是否需要动态shape拆分 |

**Shape Unknown常量**：

| 常量 | 值 | 含义 |
|------|-----|------|
| `UNKNOWN_DIM` | -1 | 单个维度未知 |
| `UNKNOWN_DIM_NUM` | -2 | 维度数量未知 |

---

## 五、重要说明

- **动态Shape传导逻辑**：当首个根因算子输出为unknown shape后，所有依赖该算子的下游算子会被级联标记为动态shape。因此**找到第一个触发节点，即可定位整条动态链**。
- **强制标记场景**：即使图中不存在unknown shape算子（无-1/-2），GE仍可根据编译策略将图或子图强制标记为unknown graph，使其走动态shape调度流程。

---

## 附录

### 参考资料

- Skill文档：`ge_agent/skill/ge-dynamic-shape-finder/SKILL.md`