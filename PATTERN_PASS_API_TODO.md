# Pattern Fusion Pass Python 化 API 补齐清单

本文档基于 `examples/fusion_pass/pattern_base_pass` 目录下的 6 个 C++ 用例分析，列出只支持 PatternFusionPass 和 DecomposePass Python 化所需的 API。

**说明**: graph_base_pass 使用的 Graph 直接改图接口（AddNodeByOp、RemoveEdge、SubgraphBoundary 等）不在本清单范围内。

---

## 一、pattern_base_pass 用例 API 分析

| 用例 | 使用的关键 API | API 归属 |
|------|----------------|----------|
| **#1 fuse_matmul_add_pass** | EsGraphBuilder、MatMul/Add/GEMM ops、Pattern 构造 | `ge.es` + PLAN.md |
| **#2 fuse_matmul_add_pass_with_capture_tensor** | CaptureTensor、MatchResult.GetCapturedTensor、Node.GetInputDesc、TensorDesc.GetDataType、Node.GetAttr | **本文档** + PLAN.md |
| **#3 fuse_matmul_add_pass_with_pattern_matcher_config** | PatternMatcherConfigBuilder.EnableConstValueMatch/EnableIrAttrMatch、CreateConst(vector+shape) | PLAN.md + **本文档** |
| **#4 add_zero_pass** | Node.GetType、Node.GetAttr("value", Tensor)、Tensor.GetTensorDesc.GetDataType、Tensor.GetData、Tensor.GetSize | **本文档** |
| **#5 add_zero_pass_in_custom_op** | AddCustom/TensorMove/Identity ops、Pattern 构造 | `ge.es` + PLAN.md |
| **#6 decompose_grouped_conv_to_splited_pass** | Node.GetAttr、TensorDesc 构造、Node.UpdateInputDesc、Node.UpdateOutputDesc、GeUtils.InferShape/CheckNodeSupportOnAicore | **本文档** |

---

## 二、ge.graph 需新增的模块

### 1. TensorDesc 模块 (`ge/graph/tensor_desc.py`) - **必需**

**使用场景**:
- #2: MeetRequirements 中校验 dtype
- #4: IsTensorValueEqualToZero 中获取 dtype
- #6: Replacement 中构造 TensorDesc 并更新节点输入输出

```cpp
// #2 fuse_matmul_add_pass_with_capture_tensor.cpp:67-72
TensorDesc add_input0_desc;
add_node.node.GetInputDesc(0, add_input0_desc);
TensorDesc add_input1_desc;
add_node.node.GetInputDesc(1, add_input1_desc);
if (add_input0_desc.GetDataType() != DT_FLOAT) { return false; }

// #6 decompose_grouped_conv_to_splited_pass.cpp:92-96
TensorDesc conv2d_data_desc(Shape(), FORMAT_NCHW, DT_FLOAT);
conv2d_data_desc.SetOriginFormat(FORMAT_NCHW);
r_conv.GetProducer()->UpdateInputDesc(0, conv2d_data_desc);
r_conv.GetProducer()->UpdateOutputDesc(0, conv2d_data_desc);
```

**需要实现的接口**:

| 方法 | 说明 | 使用用例 | 优先级 |
|------|------|----------|--------|
| `TensorDesc(shape, format, data_type)` | 构造函数 | #6 | P0 |
| `GetShape() -> Shape` | 获取形状 | 通用 | P0 |
| `SetShape(shape) -> None` | 设置形状 | 通用 | P0 |
| `GetDataType() -> DataType` | 获取数据类型 | #2, #4 | P0 |
| `SetDataType(dtype) -> None` | 设置数据类型 | 通用 | P0 |
| `GetFormat() -> Format` | 获取格式 | #6 | P0 |
| `SetFormat(format) -> None` | 设置格式 | 通用 | P0 |
| `SetOriginFormat(format) -> None` | 设置原始格式 | #6 | P1 |

---

### 2. Shape 模块 (`ge/graph/shape.py`) - **必需**

TensorDesc 构造函数依赖 Shape。

**需要实现的接口**:

| 方法 | 说明 | 优先级 |
|------|------|--------|
| `Shape(dims: List[int])` | 构造函数，dims=[] 表示 scalar | P0 |
| `GetDims() -> List[int]` | 获取维度列表 | P0 |

---

### 3. NodeIo 结构体 - **必需**

**使用场景**: #2 CaptureTensor 参数

```cpp
// #2 fuse_matmul_add_pass_with_capture_tensor.cpp:46-47
pattern0->CaptureTensor({*matmul0.GetProducer(),0})
        .CaptureTensor({*add0.GetProducer(),0});
```

**实现方式**: 可放在 `ge/graph/node.py` 中作为辅助类，包含 `node: Node` 和 `index: int`。

---

## 三、ge.graph 需补齐的接口

### 1. Node 模块 (`ge/graph/node.py`)

**当前已有**: `get_attr`, `type`, `name` 等

**需要补齐**:

| 方法 | 说明 | 使用用例 | 优先级 |
|------|------|----------|--------|
| `get_input_desc(index) -> TensorDesc` | 获取输入 TensorDesc | #2 | P0 |
| `update_input_desc(index, tensor_desc)` | 更新输入 TensorDesc | #6 | P0 |
| `get_output_desc(index) -> TensorDesc` | 获取输出 TensorDesc | 通用 | P0 |
| `update_output_desc(index, tensor_desc)` | 更新输出 TensorDesc | #6 | P0 |

---

### 2. Tensor 模块 (`ge/graph/tensor.py`)

**当前已有**: `get_data`, `get_data_type` 等

**需要补齐**:

| 方法 | 说明 | 使用用例 | 优先级 |
|------|------|----------|--------|
| `get_tensor_desc() -> TensorDesc` | 获取 TensorDesc | #4 | P0 |
| `get_size() -> int` | 获取数据字节数 | #4 | P1 |

```cpp
// #4 add_zero_pass.cpp:91-96
auto tensor_dtype = tensor.GetTensorDesc().GetDataType();
switch (tensor_dtype) {
  case DT_FLOAT:
    if (std::fabs(*reinterpret_cast<const float *>(tensor.GetData())) < 1e-6) { ... }
```

---

### 3. GraphBuilder 模块 (`ge/es/graph_builder.py`)

**当前已有**: `create_const_float([values], shape)` 等类型特定方法

**需要补齐**:

| 方法 | 说明 | 使用用例 | 优先级 |
|------|------|----------|--------|
| `create_const(data: List, shape: List[int], dtype: DataType) -> TensorHolder` | 通用常量创建 | #3 | P0 |

```cpp
// #3 fuse_matmul_add_pass_with_pattern_matcher_config.cpp:42-45
auto z = graph_builder.CreateConst(
    std::vector<float>{0.1f, 0.1f, 0.1f, 0.1f},
    std::vector<int64_t>{2,2}
);
```

---

### 4. TensorHolder 模块 (`ge/es/tensor_holder.py`)

**当前已有**: `_get_node_snapshot()` 内部方法

**需要补齐**:

| 方法 | 说明 | 使用用例 | 优先级 |
|------|------|----------|--------|
| `get_producer() -> Node` | 获取生产者节点（公开 API） | CaptureTensor 参数 | P0 |

---

## 四、PLAN.md 已规划的内容（不在此清单）

以下能力由 `ge.passes` 模块负责，已在 PLAN.md 中规划：

| 能力 | PLAN.md 章节 |
|------|--------------|
| `_ge_pass_native.so` Pattern binding | 阶段 5.3 B 子目标 |
| `_ge_pass_native.so` MatchResult binding | 阶段 5.3 B 子目标 |
| `_ge_pass_native.so` PatternMatcherConfig binding | 阶段 5.3 B 子目标 |
| `base.py` MatchResult 正式接口 | 阶段 5.3 B 子目标 |
| `passes/pattern.py` Pattern 构建辅助 | 阶段 5.3 B 子目标 |
| `passes/replacement.py` Replacement 构建辅助 | 阶段 5.3 B 子目标 |
| `_bridge.py` PatternFusionPass 桥接协议 | 阶段 5.3 B 子目标 |
| PassContext 正式接口 | 阶段 4.3 B 子目标 |
| GeUtils.InferShape/CheckNodeSupportOnAicore | #6 特有，可延后 |

---

## 五、优先级汇总（仅 pattern_base_pass）

### P0 - 立即实现

| 模块 | 接口 | 使用用例 |
|------|------|----------|
| **TensorDesc** | 构造函数、GetDataType、GetFormat、SetFormat、SetOriginFormat | #2, #4, #6 |
| **Shape** | 构造函数、GetDims | TensorDesc 依赖 |
| **Node** | get_input_desc、update_input_desc、update_output_desc | #2, #6 |
| **Tensor** | get_tensor_desc | #4 |
| **TensorHolder** | get_producer | CaptureTensor 参数 |
| **GraphBuilder** | create_const (通用版) | #3 |
| **NodeIo** | 结构体定义 | CaptureTensor 参数 |

### P1 - 重要

| 模块 | 接口 | 使用用例 |
|------|------|----------|
| **Tensor** | get_size | #4 |

---

## 六、不需要补齐的接口（graph_base_pass 特有）

以下接口仅在 graph_base_pass 中使用，pattern_base_pass 不需要：

| 接口 | 使用用例 |
|------|----------|
| `Graph.add_node_by_op(op)` | graph_base_pass #1 |
| `Graph.remove_node(node)` | graph_base_pass #1 |
| `Graph.remove_edge(...)` | graph_base_pass #1 |
| `Node.get_input_const_data(index)` | graph_base_pass #3 |
| `SubgraphBoundary` | graph_base_pass #2 |
| `SubgraphRewriter.Replace` | graph_base_pass #2 |
| `Node.get_out_data_nodes_and_port_indexes` 深度遍历 | graph_base_pass #3 |

---

## 七、实现顺序建议

1. **Shape** → **TensorDesc** → 基础数据结构
2. **Node.get_input_desc/update_input_desc** → MeetRequirements 可工作
3. **Tensor.get_tensor_desc** → #4 可工作
4. **TensorHolder.get_producer** + **NodeIo** → CaptureTensor 可工作
5. **GraphBuilder.create_const 通用版** → #3 pattern 定义可工作

完成后，配合 PLAN.md 中的 `ge.passes` 模块，即可实现全部 6 个 pattern_base_pass 用例的 Python 化。