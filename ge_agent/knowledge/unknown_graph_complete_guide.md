# Unknown Graph根因分析与定位完全指南

本文档为开发者提供Unknown Graph的完整技术指南，涵盖原理理解、问题排查和开发参考三个层面。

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

### 2.1 FE设置场景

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

### 2.2 GE设置场景

GE在compiler/graph目录的动态拆分阶段设置属性：

| 场景 | 触发条件 | GE日志关键词 |
|------|----------|--------------|
| Stage分割 | 节点被标记为Stage分割节点 | `marked force unknown node forcibly`, `Stage`, `ATTR_STAGE_LEVEL` |
| Data Flow算子 | 动态数据流算子 | `marked force unknown node forcibly`, `DataFlow`, `MarkDataFlowOpAttr` |
| TilingDepend不支持sink | Dynamic TilingDepend算子不支持tiling sink | `force unknown as dynamic tilingDependent` |
| 不支持地址刷新 | 算子不支持地址刷新机制 | `force unknown as it does not support address refresh` |

### 2.3 GE判定场景

GE在判定阶段根据条件直接标记为unknown：

| 场景 | 判定条件 | GE日志关键词 |
|------|----------|--------------|
| Shape unknown且不支持no tiling | 算子输入/输出shape包含-1/-2，且不支持no tiling机制 | `cannot support no tiling` |
| HostCpu引擎算子 | 算子引擎名为"DNN_VM_HOST_CPU" | `Mark host cpu node.*unknown as host engine` |
| 子图unknown传播 | 子图包含unknown算子，导致父节点unknown | `Mark node.*unknown as subgraph unknown` |
| 纯Data+NetOutput图 | 图中只有Data(-1)和NetOutput(-1)，无中间算子 | `Graph.*do not need dynamic shape partition` |

---

## 三、排查流程

### 3.1 标准排查步骤

**第一步：确认图被标记为unknown**

```bash
grep -E "SetGraphUnknownFlag|mark graph.*unknown|Graph.*do not need dynamic shape partition" ge_compiler.log
```

**第二步：搜索算子判定日志，确定根因类型**

使用以下对照表快速定位：

| GE日志关键词匹配命令 | 根因类型 | 追溯步骤 |
|----------------------|----------|----------|
| `grep "marked force unknown node forcibly"` | FE/GE设置属性 | 搜索FE日志关键词（见第三步） |
| `grep "force unknown as dynamic tilingDependent"` | GE-TilingDepend | 根因已确定，无需追溯 |
| `grep "force unknown as it does not support address refresh"` | GE-地址刷新 | 根因已确定，无需追溯 |
| `grep "Mark host cpu node.*unknown"` | HostCpu引擎 | 根因已确定，无需追溯 |
| `grep "cannot support no tiling"` | Shape unknown | 检查模型输入shape配置 |
| `grep "Mark node.*unknown as subgraph unknown"` | 子图unknown | 递归检查子图算子 |
| `grep "Graph.*do not need dynamic shape partition"` | 纯Data-NetOutput | 检查图结构 |

**第三步：追溯属性设置源（仅针对"marked force unknown node forcibly"场景）**

搜索FE日志关键词确定具体设置源：

```bash
# DT_STRING类型
grep -E "DT_STRING|data_type is DT_STRING" ge_compiler.log

# HCCL算子
grep -E "HCCL.*unknown|AllToAll|AllGather|ReduceScatter|unknown shape value is set|memory size exceeds|taskNum" ge_compiler.log

# DVPP算子
grep -E "DVPP|强制设置为动态算子" ge_compiler.log

# ACLNN算子
grep -E "ACLNN|aclnn_only|is an aclnn_only operation" ge_compiler.log

# TF融合DT_STRING
grep -E "TfOptimizer|spec_string_flag" ge_compiler.log

# GE-Stage分割
grep -E "Stage|ATTR_STAGE_LEVEL" ge_compiler.log

# GE-Data Flow
grep -E "DataFlow|MarkDataFlowOpAttr" ge_compiler.log
```

**第四步：确认根因并制定解决方案**

参考3.3节常见场景示例制定解决方案。

### 3.2 快速定位命令

```bash
# 一键定位unknown graph根因（推荐）
grep -E "SetGraphUnknownFlag|mark graph.*unknown|Mark.*unknown|Collect.*as unknown|force unknown|DT_STRING|HCCL|ACLNN|DVPP" ge_compiler.log | tail -100
```

### 3.3 常见场景示例

#### 场景一：DT_STRING类型算子

**GE日志**：
```
Collect node xxx as unknown as it was marked force unknown node forcibly
```

**FE日志**：
```
Op [xxx], data_type is DT_STRING, set attr[_force_unknown_shape] and attr[_input_output_dt_string] success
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
| `engines/cpu_engine/common/aicpu_graph_optimizer/aicpu_graph_optimizer.cc:225-296` | AddDtStringUnknownAttr | DT_STRING类型标记 |
| `engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_graph_optimizer.cc:526-537` | SetUnknownShapeAttr | HCCL算子限制标记 |
| `engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_graph_optimizer.cc:578-590` | SetUnknownShapeAttr | HCCL内存超限标记 |
| `engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_graph_optimizer.cc:1134-1141` | SetUnknownShapeAttr | HCCL任务数超限标记 |
| `engines/dvpp_engine/common/dvpp_optimizer.cc:260-262,296-298` | SetDvppOpAttr/SetAiCpuOpAttr | DVPP算子标记 |
| `engines/nn_engine/optimizer/graph_optimizer/op_setter/op_setter.cc:414,428` | SetAclnnAttr | ACLNN算子标记 |
| `engines/cpu_engine/tf_engine/tf_optimizer/tf_optimizer.cc:1327` | OptimizeFusedGraph | TF融合DT_STRING标记 |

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

## 附录

### 参考资料

- Skill文档：`ge_agent/skill/ge-dynamic-shape-finder/SKILL.md`