---
name: ge-dynamic-shape-finder
description: '定位 GE 动态 shape（Unknown Graph）的引入算子。当用户提到 Unknown Graph 或动态 shape 问题时使用此技能。

**必须触发此 skill 的场景**：
- Unknown Graph相关：unknown graph根因、动态shape定位、为什么是动态模型、动态图根因
- 属性关键词：ATTR_NAME_GRAPH_UNKNOWN_FLAG、SetGraphUnknownFlag、_force_unknown_shape
- 日志分析：查找动态shape原因、分析动态图根因、定位动态shape引入算子
- 编译问题：为什么编译后是动态模型、ATC转模型得到动态模型

**重要**：用户需要提供日志文件路径，默认查找 ge_compiler.log。'
---

# Unknown Graph根因自动定位Skill

## 执行流程

### 步骤1: 确认日志文件路径

**操作**:
- 检查是否提供了日志文件路径
- 如果未提供，询问用户日志文件位置
- 默认路径：`ge_compiler.log`、`ge.log`

**输出**: 确认日志文件路径

---

### 步骤2: 搜索图级别unknown标记日志

**搜索命令**:
```bash
grep "SetGraphUnknownFlag\|mark graph.*unknown\|Graph.*do not need dynamic shape partition" <日志文件>
```

**分析逻辑**:
```
如果找到日志：
    → 确认图被标记为unknown
    
如果日志包含"host_flag = 1"：
    → 根因：ge.exec.placement=HOST
    
如果日志包含"static_model_ops_lower_limit"：
    → 根因：静态小图阈值优化（在线推理场景）
    
否则：
    → 继续步骤3
```

---

### 步骤3: 搜索算子级别判定日志

**搜索命令**:
```bash
grep "Mark.*unknown\|Collect.*as unknown\|force unknown\|Mark host cpu" <日志文件> | head -50
```

**分析逻辑**:
```
遍历每条日志，根据关键词识别判定条件：

关键词："marked force unknown node forcibly"
    → 判定条件1：属性标记
    → 继续步骤4追溯
    
关键词："marked unknown forcibly"
    → 判定条件1：ATTR_NAME_IS_UNKNOWN_SHAPE已设置
    → GE第一阶段设置
    
关键词："Mark host cpu node"
    → 判定条件2：HostCpu引擎
    → 直接根因，无需追溯
    
关键词："cannot support no tiling"
    → 判定条件3：Shape unknown且不支持no tiling
    → 直接根因，无需追溯
    
关键词："force unknown as subgraph unknown"
    → 判定条件4：子图unknown传播
    → 需检查子图
    
关键词："force unknown as dynamic tilingDepend"
    → 判定条件5：TilingDepend不支持sink
    → GE设置，文件：compiler/graph/partition/dynamic_shape_partition.cc
    
关键词："force unknown as it does not support address refresh"
    → 判定条件6：不支持地址刷新
    → GE设置，文件：compiler/graph/partition/dynamic_shape_partition.cc
```

---

### 步骤4: 追溯属性设置源（FE/GE）

**如果步骤3发现"marked force unknown node forcibly"**，执行追溯：

#### 4.1 搜索FE设置场景

**命令**:
```bash
grep "DT_STRING\|data_type is DT_STRING\|set attr.*_force_unknown_shape" <日志文件>
```

**分析**:
```
找到"DT_STRING"：
    → 根因：DT_STRING类型数据流
    → 文件：engines/cpu_engine/common/aicpu_graph_optimizer/aicpu_graph_optimizer.cc
    → 解决方案：检查模型输入输出类型，考虑转换为INT32等
```

**命令**:
```bash
grep "HCCL.*unknown\|AllToAll\|AllGather\|ReduceScatter\|unknown shape value is set" <日志文件>
```

**分析**:
```
找到HCCL日志：
    → 根因：HCCL算子限制
    → 细分场景：
        - 特定算子（AllToAllV等）→ 使用替代算子
        - 内存超限 → 优化内存使用
        - 任务数超限 → 减少任务数量
    → 文件：engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_graph_optimizer.cc
```

**命令**:
```bash
grep "DVPP\|强制设置为动态算子" <日志文件>
```

**分析**:
```
找到DVPP日志：
    → 根因：DVPP/AiCpu解码算子
    → 文件：engines/dvpp_engine/common/dvpp_optimizer.cc
    → 解决方案：检查是否必须使用DVPP算子
```

**命令**:
```bash
grep "ACLNN\|aclnn_only\|fallback" <日志文件>
```

**分析**:
```
找到ACLNN日志：
    → 根因：ACLNN算子（ACLNN_ONLY或fallback）
    → 文件：engines/nn_engine/optimizer/graph_optimizer/op_setter/op_setter.cc
    → 解决方案：检查算子实现，配置不fallback到ACLNN
```

#### 4.2 搜索GE设置场景

**命令**:
```bash
grep "Stage\|ATTR_STAGE_LEVEL" <日志文件>
```

**分析**:
```
找到Stage日志：
    → 根因：Stage分割节点
    → 文件：compiler/graph/partition/stage_partitioner.cc
    → 解决方案：检查多阶段流水线配置
```

**命令**:
```bash
grep "DataFlow\|MarkDataFlowOpAttr" <日志文件>
```

**分析**:
```
找到DataFlow日志：
    → 根因：Data Flow算子
    → 文件：compiler/graph/partition/optimizer/dynamic_data_flow_partitioner_pass.cc
    → 解决方案：检查数据流算子配置
```

---

### 步骤5: 检查Shape Unknown场景

**如果步骤3未找到算子日志，检查Shape Unknown**：

**命令**:
```bash
grep "shape.*-1\|shape.*-2\|UNKNOWN_DIM\|IsUnknownShape" <日志文件> | head -20
```

**分析**:
```
找到shape unknown日志：
    → 根因：输入输出shape包含-1/-2
    → 需进一步判断：
        - 是否支持no tiling？
        - 如果不支持 → 必须动态调度
        - 如果支持 → 可静态编译（但可能有其他限制）
```

---

### 步骤6: 检查特殊场景

#### 6.1 纯Data+NetOutput图

**命令**:
```bash
grep "do not need dynamic shape partition\|IsUnknownGraphOnlyContainDataNetOutput" <日志文件>
```

**分析**:
```
找到日志：
    → 根因：图只有Data(-1)→NetOutput(-1)，无中间算子
    → 必须动态调度（静态图无法处理unknown shape）
```

#### 6.2 子图unknown传播

**命令**:
```bash
grep "subgraph unknown\|IsUnknownShapeGraph" <日志文件>
```

**分析**:
```
找到日志：
    → 根因：子图存在unknown算子，传播到父节点
    → 需递归检查子图根因
```

---

### 步骤7: 生成诊断报告

**输出格式**:

```
## Unknown Graph根因诊断报告

### 一、诊断概述

- 日志文件：<文件路径>
- 图名称：<图名称>
- 标记时间：<时间戳>

### 二、根因分析

#### 主要根因：<根因名称>

**判定条件**：<具体判定条件>

**触发算子**：<算子名称>

**文件位置**：<文件路径>

**日志证据**：
```
<相关日志片段>
```

#### 详细分析：
<详细分析内容>

### 三、解决方案建议

1. **根本解决**：
   - <解决方案1>
   - <解决方案2>

2. **临时方案**：
   - <临时方案>

### 四、相关文档

- 知识库文档：`ge_agent/knowledge/unknown_graph_complete_guide.md`

### 五、下一步建议

- 如需更详细分析，请查看知识库文档
- 如需修改配置，请参考解决方案建议
```

---

## 使用示例

### 示例1: DT_STRING类型根因

**用户输入**:
```
帮我分析为什么这个模型编译后是动态模型，日志在 ge_compiler.log
```

**Skill执行**:

```
步骤1: 确认日志文件 → ge_compiler.log

步骤2: 搜索图级别日志 → 找到 "SetGraphUnknownFlag"

步骤3: 搜索算子日志 → 找到 "marked force unknown node forcibly"

步骤4: 追溯设置源 → 搜索 "DT_STRING" → 找到 "data_type is DT_STRING"

步骤5: 生成报告
```

**输出**:
```
## Unknown Graph根因诊断报告

### 二、根因分析

#### 主要根因：DT_STRING类型数据流

**判定条件**：算子输入/输出为DT_STRING类型

**触发算子**：Data节点xxx、算子yyy

**文件位置**：engines/cpu_engine/common/aicpu_graph_optimizer/aicpu_graph_optimizer.cc:225-296

**日志证据**：
```
Op [xxx], data_type is DT_STRING, set attr[_force_unknown_shape] success
Collect node xxx as unknown as it was marked force unknown node forcibly
```

#### 详细分析：
该算子的输入/输出tensor类型为DT_STRING，FE优化器在AicpuGraphOptimizer中将其标记为强制动态算子。DT_STRING类型的tensor大小无法在编译时确定，必须运行时动态处理，因此被强制标记为unknown shape。

### 三、解决方案建议

1. **根本解决**：
   - 检查模型输入是否真的需要DT_STRING类型
   - 考虑将DT_STRING转换为INT32等可静态编译的类型

2. **临时方案**：
   - 如必须使用DT_STRING，接受动态调度（性能影响较小）
```

---

### 示例2: HCCL算子根因

**用户输入**:
```
查找为什么出现unknown graph，日志在 build/ge_compiler.log
```

**Skill执行**:

```
步骤1: 确认日志 → build/ge_compiler.log

步骤2: 搜索图级别 → 找到 "SetGraphUnknownFlag"

步骤3: 搜索算子 → 找到 "marked force unknown node forcibly"

步骤4: 追溯 → 搜索HCCL → 找到 "AllToAllV unknown shape value is set"

步骤5: 生成报告
```

---

## 交互式诊断模式

当日志分析无法确定唯一根因时，提供交互式诊断：

### 场景：多个unknown算子

**输出**:
```
检测到多个unknown shape算子，请选择需要详细分析的算子：

1. 算子A（判定条件：DT_STRING）
2. 算子B（判定条件：Shape unknown不支持no tiling）
3. 算子C（判定条件：HostCpu引擎）

请输入序号选择算子，或输入"all"查看所有算子详细分析。
```

### 场景：子图unknown传播

**输出**:
```
检测到子图unknown传播，父节点xxx因子图yyy unknown而标记为unknown。

是否需要递归分析子图yyy的根因？
- 输入"yes"继续分析子图
- 输入"no"停止分析，输出当前报告
```

---

## 技术细节

### 日志搜索优化

**并行搜索**:
```bash
# 同时搜索多个关键词，提高效率
grep -E "SetGraphUnknownFlag|Mark.*unknown|DT_STRING|HCCL.*unknown|ACLNN" <日志文件>
```

**增量搜索**:
```
先搜索图级别 → 如果找到，继续算子级别
先搜索主要关键词 → 如果找到，继续追溯
```

### 日志文件处理

**大文件处理**:
```bash
# 使用head/tail限制输出行数
grep "关键词" <日志文件> | head -50
```

**多个日志文件**:
```
如果存在多个日志文件：
    ge_compiler.log  → 主日志
    fe.log           → FE优化日志
    ge.log           → GE运行日志

搜索顺序：ge_compiler.log → fe.log → ge.log
```

---

## 依赖文档

- 知识库文档：`ge_agent/knowledge/unknown_graph_complete_guide.md`
- 关键代码索引：知识库文档第四部分

---

## Skill限制

1. **日志完整性依赖**：需要完整的编译日志，缺少关键日志可能导致误判
2. **时序分析限制**：无法分析日志时序，依赖用户提供的日志顺序
3. **复杂场景限制**：多根因混合场景需用户交互选择

---

## Skill维护

**更新频率**: 
- GE代码更新时同步更新关键词列表
- 新增unknown场景时更新判定逻辑

**测试验证**:
- 使用真实编译日志测试
- 覆盖所有已知unknown场景
- 验证解决方案建议有效性