# SRS: 非Transpose FuseType隐式轴补位（AxisPadding）需求规格说明书

## 1. 需求概述

### 1.1 需求名称
Autofuse Post Process 隐式Transpose补轴Pass（AxisPadding）

### 1.2 需求背景
在Autofuse后处理流程中，当AscBackend/FusedAscBackend的FuseType不含kTranspose时，TransposeBackward流程不会为其插入Transpose ViewOp节点。但某些场景下（如reshape1+reshape2直连），虽然FuseType不含kTranspose，却存在隐式的轴位置交换：

- reshape1（squeeze）在位置P1减少一根轴
- reshape2（unsqueeze/expanddims）在位置P2增加一根轴（P2 ≠ P1）
- 等效于一个transpose将轴从P1移到P2

由于后端codegen限制，此类AscBackend不能插入Transpose节点。需要通过"补轴"方式处理：根据反推出的transpose_info定位缺失轴位置，在该位置插入repeat=1、stride=0的虚拟轴，而非做轴交换。

### 1.3 需求目标
为Autofuse Post Process pipeline新增AxisPadding adaption步骤，对非kTranspose但存在隐式transpose的AscBackend/FusedAscBackend进行补轴处理，使轴排布在不做交换的前提下满足codegen约束。

### 1.4 需求范围
- 模块：`compiler/graph/optimize/autofuse/autofuse/post_process/scheduler_adapter/`
- 影响接口：`AscBackendSchedulerAdapter::DoBeforePass()` pipeline
- 涉及数据结构：`ViewOpAttrInfo`（transpose_info）、`TensorAttrInfo`（axis/repeats/strides）、`AutoFuseAttrs`（FuseType）

## 2. 功能需求

### 2.1 FR-01：触发条件判断
**描述**：对每个AscBackend/FusedAscBackend节点，判断是否需要补轴处理。

**触发条件**：
- AscBackend的FuseType不含kTranspose（`!autofuse_attr->HasFuseType(FuseType::kTranspose)`）
- 通过`BackendUtils::BackSteppingViewOp`或`PostProBackSteppingViewOp`反推出的`transpose_info`（swap pairs）非空

**不触发条件**：
- FuseType含kTranspose → 由TransposeBackward流程处理
- transpose_info为空 → 无隐式轴交换，无需补轴
- FuseType含kConcat → concat场景不处理（与现有OptimizedFallback逻辑一致）

### 2.2 FR-02：缺失轴推导
**描述**：从transpose_info中的swap pairs推导出哪些轴在哪些位置缺失。

**推导规则**：
对于swap pair `(A, B)`：
- A和B是需要交换位置的两个轴ID
- 不做交换时，轴A留在原位置，但该位置"应该"有轴B
- 轴B的期望位置处"缺失"了轴B
- 补轴操作：在轴B的期望位置插入轴B，repeat=1，stride=0

**示例**：
```
原始: axis = [0, 1, 2, 3], sched_axis = [0, 1, 2, 3]
reshape1 squeeze axis 1 → axis = [0, 2, 3]
reshape2 unsqueeze at pos 2 → axis = [0, 2, 1', 3]
transpose_info = [(1, 2)] 表示 axis 1 和 axis 2 位置需要交换

不做交换，补轴:
- 在axis 1的期望位置(pos 1)补一根 repeat=1 stride=0 的轴
- 保持axis 2在当前位置(pos 2)不动
```

### 2.3 FR-03：补轴执行
**描述**：对AscGraph中所有相关节点的TensorAttrInfo执行补轴操作。

**操作规则**：
- 在节点的axis向量中，于缺失位置插入对应的axis_id
- 在repeats向量中，于相同位置插入`Expression(1)`（repeat=1）
- 在strides向量中，于相同位置插入`Expression(0)`（stride=0）
- 保持其他轴的顺序、repeat、stride不变
- 补轴后无需重新计算整体strides（因为插入的轴stride=0不影响连续性）

**补轴对象**：AscGraph中所有相关节点（包括Data、Load、Compute、Store等），而非仅Load节点。

### 2.4 FR-04：FusedAscBackend处理
**描述**：对FusedAscBackend内部每个子AscBackend单独判断和补轴。

**处理规则**：
- 使用`ProcessAscBackendNodes`模板函数遍历FusedAscBackend的`fuse_compute_graph`
- 对每个子AscBackend分别判断触发条件和执行补轴
- 不对FusedAscBackend整体做统一处理

### 2.5 FR-05：Pipeline位置
**描述**：AxisPadding在DoBeforePass pipeline中的执行位置。

**Pipeline顺序**：
```
DoBeforePass:
  1. OptimizeTransposeCount      — 选择最优loop axis
  2. CompleteNodeAttrs            — 补齐节点到graph sched_axis维度
  3. AxisPadding                  — 【新增】非transpose隐式轴补位
  4. TransposeBackwardForCodegen  — kTranspose节点transpose后移
  5. OptimizedFallback            — 广播ViewOp插入
  6. ImprovePrecisionToFp32       — 精度提升
```

**位置选择理由**：
- 在CompleteNodeAttrs之后：节点已补齐到sched_axis维度，axis向量完整，便于定位缺失位置
- 在TransposeBackward之前：补轴先处理非transpose场景，TransposeBackward再处理kTranspose场景，职责不重叠

## 3. 接口规格

### 3.1 新增接口

#### `AxisPaddingPro`
```cpp
inline Status AxisPaddingPro(AscGraph &asc_graph, const NodePtr &asc_node);
```
- **输入**：asc_graph（AscBackend内部的子计算图），asc_node（AscBackend/FusedAscBackend节点）
- **输出**：SUCCESS或错误状态
- **逻辑**：
  1. 获取autofuse_attr，判断FuseType是否不含kTranspose
  2. 若含kTranspose或kConcat，返回SUCCESS（跳过）
  3. 遍历asc_graph中所有Load-Data对，调用BackSteppingViewOp获取transpose_info
  4. 若transpose_info非空，推导缺失轴位置
  5. 对asc_graph中所有相关节点执行补轴

#### `AxisPadding`
```cpp
inline Status AxisPadding(const ComputeGraphPtr &graph);
```
- **输入**：graph（GE计算图或FusedAscBackend的fuse_compute_graph）
- **输出**：SUCCESS或错误状态
- **逻辑**：调用`ProcessAscBackendNodes(graph, AxisPaddingPro, "axis_padding")`

### 3.2 修改接口

#### `AscBackendSchedulerAdapter::DoBeforePass`
```cpp
Status DoBeforePass(const ComputeGraphPtr &graph) const {
  GE_ASSERT_SUCCESS(asc_adapt::OptimizeTransposeCount(graph));
  GE_ASSERT_SUCCESS(asc_adapt::CompleteNodeAttrsOnAscGraphForSched(graph));
  GE_ASSERT_SUCCESS(asc_adapt::AxisPadding(graph));           // 新增
  GE_ASSERT_SUCCESS(asc_adapt::TransposeBackwardForCodegen(graph));
  GE_ASSERT_SUCCESS(asc_adapt::OptimizedFallback(graph));
  GE_ASSERT_SUCCESS(PrecisionImprover::ImprovePrecisionToFp32(graph));
  return SUCCESS;
}
```

## 4. 数据规格

### 4.1 输入数据
| 数据 | 类型 | 来源 | 说明 |
|------|------|------|------|
| asc_graph | AscGraph | AutoFuseAttrs | AscBackend内部子计算图 |
| autofuse_attr | AutoFuseAttrsPtr | 节点属性 | FuseType信息 |
| transpose_info | vector<pair<int64_t,int64_t>> | BackSteppingViewOp反推 | 轴交换pair列表 |
| node TensorAttrInfo | TensorAttrInfo | 节点属性 | axis/repeats/strides |

### 4.2 输出数据
| 数据 | 类型 | 修改方式 | 说明 |
|------|------|----------|------|
| axis | vector<int64_t> | 缺失位置插入axis_id | 补轴后的轴ID列表 |
| repeats | vector<Expression> | 缺失位置插入Expression(1) | 补轴后repeat列表 |
| strides | vector<Expression> | 缺失位置插入Expression(0) | 补轴后stride列表 |

### 4.3 补轴前后对比示例

**场景**：reshape1 squeeze(pos 1) + reshape2 unsqueeze(pos 2)，sched_axis=[0,1,2,3]

| 节点 | 补轴前axis | 补轴前repeats | 补轴后axis | 补轴后repeats |
|------|-----------|--------------|-----------|--------------|
| Data | [0,2,3] | [r0,r2,r3] | [0,**1**,2,3] | [r0,**1**,r2,r3] |
| Load | [0,2,1',3] | [r0,r2,1,r3] | [0,2,**1'**,1',3] → [0,1,2,3] | [r0,**1**,r2,r3] |

注：具体axis_id映射取决于graph sched_axis的实际值，上表以逻辑位置示意。

## 5. 约束与假设

### 5.1 约束
- C01：不能插入Transpose ViewOp节点（后端codegen限制）
- C02：补轴只针对非kTranspose FuseType的AscBackend/FusedAscBackend
- C03：补轴位置必须在CompleteNodeAttrs之后、TransposeBackward之前
- C04：FusedAscBackend需逐个子AscBackend单独处理
- C05：kConcat FuseType不执行补轴（与OptimizedFallback逻辑一致）

### 5.2 假设
- A01：CompleteNodeAttrs已完成节点补齐，sched_axis已确定
- A02：BackSteppingViewOp接口可正确反推transpose_info
- A03：补轴后的repeat=1/stride=0轴在codegen中被正确处理为虚拟维度
- A04：单个swap pair对应单根缺失轴；多个swap pair对应多根缺失轴

### 5.3 前置依赖
- D01：OptimizeTransposeCount已完成最优loop axis选择
- D02：CompleteNodeAttrs已完成节点补齐和无效轴移除

## 6. 成功标准

| 编号 | 标准 | 验证方式 |
|------|------|----------|
| S01 | 非kTranspose但有隐式transpose的AscBackend，补轴后所有节点axis向量包含sched_axis中所有有效轴ID | 检查节点TensorAttrInfo |
| S02 | 补轴插入的轴repeat=1且stride=0 | 检查repeats和strides向量 |
| S03 | 补轴不改变其他轴的顺序、repeat和stride值 | 对比补轴前后未受影响轴的属性 |
| S04 | kTranspose FuseType的AscBackend不执行补轴 | 检查kTranspose节点TensorAttrInfo未变 |
| S05 | FusedAscBackend中每个子AscBackend独立判断和处理 | 检查FusedAscBackend内各子AscBackend补轴结果 |
| S06 | 补轴后codegen生成正确的kernel | UT/ST测试验证 |

## 7. 异常处理

| 异常场景 | 处理方式 |
|----------|----------|
| BackSteppingViewOp返回失败 | 返回错误状态，不执行补轴 |
| AscGraph无Load/Data节点 | 跳过，无transpose_info可推导 |
| swap pair中axis_id不在sched_axis中 | 跳过该swap pair，记录warning日志 |
| 补轴位置与已有轴冲突 | 不执行补轴，记录warning日志 |

## 8. 文件变更清单

| 文件路径 | 变更类型 | 说明 |
|----------|----------|------|
| `autofuse/post_process/scheduler_adapter/adaption_axis_padding.h` | 新增 | AxisPaddingPro和AxisPadding实现 |
| `autofuse/post_process/scheduler_adapter/asc_backend_scheduler_adapter.cpp` | 修改 | DoBeforePass增加AxisPadding调用 |