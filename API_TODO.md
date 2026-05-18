# Fusion Pass Python 化 API 补齐清单

本文档基于 `examples/fusion_pass` 目录下的 C++ 用例分析，列出为支持 Fusion Pass Python 化开发，`ge.graph` 目录下需要新增的模块和需要补齐的接口。

**注意**: Fusion Pass 相关的 `ge.passes` 模块能力已在 `PLAN.md` 中规划，本文档聚焦于 `ge.graph` 目录下需要补齐的**基础数据结构和接口**。

---

## 一、新增模块

### 1. TensorDesc 模块 (`ge/graph/tensor_desc.py`)

**必须新增**。当前 Python 没有 TensorDesc 类，但 C++ fusion pass 中大量使用。

**参考 C++ 用例**:
- `pattern_base_pass/2_fuse_matmul_add_pass_with_capture_tensor/src/fuse_matmul_add_pass.cpp:67-70`
- `pattern_base_pass/6_decompose_grouped_conv_to_splited_pass/src/decompose_grouped_conv_to_splited_pass.cpp:92-96`

```cpp
TensorDesc add_input0_desc;
add_node.node.GetInputDesc(0, add_input0_desc);
if (add_input0_desc.GetDataType() != DT_FLOAT) { ... }

TensorDesc conv2d_data_desc(Shape(), FORMAT_NCHW, DT_FLOAT);
conv2d_data_desc.SetOriginFormat(FORMAT_NCHW);
r_conv.GetProducer()->UpdateInputDesc(0, conv2d_data_desc);
```

**需要实现的接口**:

| 方法 | 说明 | 优先级 |
|------|------|--------|
| `TensorDesc(shape, format, data_type)` | 构造函数，接收 Shape/Format/DataType | P0 |
| `GetShape() -> Shape` | 获取形状 | P0 |
| `SetShape(shape) -> None` | 设置形状 | P0 |
| `GetDataType() -> DataType` | 获取数据类型 | P0 |
| `SetDataType(dtype) -> None` | 设置数据类型 | P0 |
| `GetFormat() -> Format` | 获取格式 | P0 |
| `SetFormat(format) -> None` | 设置格式 | P0 |
| `GetOriginFormat() -> Format` | 获取原始格式 | P1 |
| `SetOriginFormat(format) -> None` | 设置原始格式 | P1 |
| `GetOriginShape() -> Shape` | 获取原始形状 | P1 |
| `SetOriginShape(shape) -> None` | 设置原始形状 | P1 |
| `GetShapeSize() -> int` | 获取形状大小（-1 表示动态 shape） | P0 |

---

### 2. Shape 模块 (`ge/graph/shape.py`)

**必须新增**。TensorDesc 依赖 Shape 类。

**参考 C++ 用例**:
- `pattern_base_pass/6_decompose_grouped_conv_to_splited_pass.cpp:115-121`

```cpp
std::vector<Shape> input_shapes;
TensorDesc tensor_desc;
matched_node.GetInputDesc(i, tensor_desc);
input_shapes.emplace_back(tensor_desc.GetShape());
```

**需要实现的接口**:

| 方法 | 说明 | 优先级 |
|------|------|--------|
| `Shape(dims: List[int])` | 构造函数 | P0 |
| `GetDims() -> List[int]` | 获取维度列表 | P0 |
| `GetShapeSize() -> int` | 获取元素总数（-1 表示动态） | P0 |
| `IsUnknownShape() -> bool` | 是否为未知形状 | P1 |

---

### 3. NodeIo 结构体 (`ge/graph/node_io.py`)

**必须新增**。用于表示节点的输入/输出索引，是 Pattern、MatchResult、SubgraphBoundary 等的基础数据结构。

**参考 C++ 定义**: `inc/external/ge/fusion/subgraph_boundary.h:23-26`

```cpp
struct NodeIo {
  GNode node;
  int64_t index;
};
```

**在 C++ 用例中的使用**:
- `pattern_base_pass/2:46-47` - CaptureTensor 接收 NodeIo
- `graph_base_pass/2:93` - SubgraphInput.AddInput 接收 NodeIo

**需要实现**:
- 简单的数据类，包含 `node: Node` 和 `index: int` 两个字段
- 可直接放在 `ge/graph/node.py` 中作为辅助类，或单独模块

---

## 二、已有模块需补齐的接口

### 1. Node 模块 (`ge/graph/node.py`)

**当前已有**:
- `get_attr`, `set_attr` (基本属性操作)
- `get_in_data_nodes_and_port_indexes`, `get_out_data_nodes_and_port_indexes`
- `get_inputs_size`, `get_outputs_size`
- `get_in_control_nodes`, `get_out_control_nodes`
- `type`, `name` 属性

**需要补齐**:

| 方法 | 说明 | C++ 参考 | 优先级 |
|------|------|----------|--------|
| `get_input_desc(index) -> TensorDesc` | 获取输入 TensorDesc | `gnode.h:67` | P0 |
| `update_input_desc(index, tensor_desc) -> None` | 更新输入 TensorDesc | `gnode.h:69` | P0 |
| `get_output_desc(index) -> TensorDesc` | 获取输出 TensorDesc | `gnode.h:71` | P0 |
| `update_output_desc(index, tensor_desc) -> None` | 更新输出 TensorDesc | `gnode.h:73` | P0 |
| `get_input_const_data(index) -> Tensor` | 获取常量输入数据 | `gnode.h:53` | P1 |
| `get_subgraph(index) -> Graph` | 获取子图 | `gnode.h:123` | P2 |
| `get_all_subgraphs() -> List[Graph]` | 获取所有子图 | `gnode.h:125` | P2 |
| `set_subgraph(name, graph) -> None` | 设置子图 | `gnode.h:133` | P2 |

---

### 2. Graph 模块 (`ge/graph/graph.py`)

**当前已有**:
- `get_all_nodes`, `get_direct_nodes`
- `add_data_edge`, `add_control_edge`, `remove_edge`, `remove_node`
- `get_attr`, `set_attr`
- `find_node_by_name`
- `get_subgraph`, `add_subgraph`, `remove_subgraph`

**需要补齐**:

| 方法 | 说明 | C++ 参考 | 优先级 |
|------|------|----------|--------|
| `add_node_by_op(op) -> Node` | 根据 Op 对象添加节点 | `graph_base_pass/1:82-84` | P1 |

**示例用法**:
```cpp
// graph_base_pass/1_fuse_matmul_add_pass.cpp:82-84
auto node_alpha = graph->AddNodeByOp(alpha);
auto node_beta = graph->AddNodeByOp(beta);
node_gemm = graph->AddNodeByOp(gemm);
```

---

### 3. Tensor 模块 (`ge/graph/tensor.py`)

**当前已有**:
- `get_shape`, `get_format`, `get_data_type`
- `get_data`, `get_placement`
- `to_host`, `to_device`
- `shape`, `format`, `data_type`, `data` 属性

**需要补齐**:

| 方法 | 说明 | C++ 参考 | 优先级 |
|------|------|----------|--------|
| `get_tensor_desc() -> TensorDesc` | 获取 TensorDesc | `pattern_base_pass/4:92` | P0 |
| `get_size() -> int` | 获取数据大小（字节） | `graph_base_pass/3:71` | P1 |

**示例用法**:
```cpp
// pattern_base_pass/4_add_zero_pass.cpp:92-95
auto tensor_dtype = tensor.GetTensorDesc().GetDataType();
uint8_t *const_data = tensor.GetData();
size_t data_len = tensor.GetSize();
```

---

### 4. GraphBuilder 模块 (`ge/es/graph_builder.py`)

**当前已有**:
- `create_input`, `create_inputs`
- `create_const_int64`, `create_const_float`, etc.
- `create_scalar_*`, `create_vector_*`
- `create_variable`
- `set_graph_output`, `build_and_reset`
- 属性设置接口
- `attr_scope`, `control_dependency_scope` 上下文管理器

**需要补齐**:

| 方法 | 说明 | C++ 参考 | 优先级 |
|------|------|----------|--------|
| `create_const(data: List, shape: List[int], dtype: DataType) -> TensorHolder` | 通用常量创建，支持任意数据 | `pattern_base_pass/3:42-45` | P0 |

**示例用法**:
```cpp
// pattern_base_pass/3:42-45
auto z = graph_builder.CreateConst(
    std::vector<float>{0.1f, 0.1f, 0.1f, 0.1f},
    std::vector<int64_t>{2,2}
);
```

---

### 5. TensorHolder 模块 (`ge/es/tensor_holder.py`)

**当前已有**:
- `set_data_type`, `set_format`, `set_shape`
- `_get_node_snapshot` (内部获取 producer node)
- 数学运算符重载 (`__add__`, `__sub__`, `__mul__`, `__truediv__`)
- `add`, `sub`, `mul`, `div` 方法

**需要补齐**:

| 方法 | 说明 | C++ 参考 | 优先级 |
|------|------|----------|--------|
| `get_producer() -> Node` | 获取生产者节点（公开 API） | 多处使用 | P0 |

**说明**: 当前已有 `_get_node_snapshot()` 内部方法，需提供公开 API `get_producer()`。

---

## 三、ge.passes 模块相关（参考 PLAN.md）

以下能力已在 `PLAN.md` 中规划，本文档仅列出**依赖的 ge.graph 接口**供参考：

### PLAN.md 已规划的内容

| 模块 | PLAN.md 对应章节 |
|------|------------------|
| `_ge_pass_native.so` Pattern/MatchResult binding | 阶段 5.3 B 子目标 |
| `_ge_pass_native.so` PatternMatcherConfig binding | 阶段 5.3 B 子目标 |
| `base.py` MatchResult 正式接口 | 阶段 5.3 B 子目标 |
| `api/python/ge/ge/passes/pattern.py` | 阶段 5.3 B 子目标 |
| `api/python/ge/ge/passes/replacement.py` | 阶段 5.3 B 子目标 |
| `_bridge.py` PatternFusionPass 桥接协议 | 阶段 5.3 B 子目标 |
| PassContext 正式接口 | 阶段 4.3 B 子目标 |

### ge.passes 依赖的 ge.graph 接口

为了让 `ge.passes` 模块的 Pattern/MatchResult/SubgraphBoundary 等正常工作，需要以下 `ge.graph` 接口：

| ge.graph 接口 | 被谁依赖 |
|---------------|----------|
| `Node.get_input_desc/get_output_desc` | MatchResult.GetCapturedTensor 后获取 TensorDesc |
| `TensorDesc.GetDataType/GetShape` | MeetRequirements 中校验 dtype/shape |
| `NodeIo` 结构体 | Pattern.CaptureTensor、SubgraphBoundary |
| `Graph.add_node_by_op` | graph_base_pass 场景 |

---

## 四、优先级汇总

### P0 - 必须立即实现（fusion pass 核心依赖）

| 模块 | 接口 |
|------|------|
| **TensorDesc** | 构造函数、GetShape/SetShape、GetDataType/SetDataType、GetFormat/SetFormat、GetShapeSize |
| **Shape** | 构造函数、GetDims、GetShapeSize |
| **Node** | get_input_desc、update_input_desc、get_output_desc、update_output_desc |
| **Tensor** | get_tensor_desc |
| **NodeIo** | 结构体定义 |
| **TensorHolder** | get_producer (公开 API) |
| **GraphBuilder** | create_const (通用版本) |

### P1 - 重要接口（部分 pass 需要）

| 模块 | 接口 |
|------|------|
| **TensorDesc** | GetOriginFormat/SetOriginFormat、GetOriginShape/SetOriginShape |
| **Tensor** | get_size |
| **Node** | get_input_const_data |
| **Graph** | add_node_by_op |

### P2 - 可延后实现

| 模块 | 接口 |
|------|------|
| **Node** | get_subgraph、get_all_subgraphs、set_subgraph |

---

## 五、C++ 用例 API 使用统计

| 用例 | 使用的 ge.graph 相关 API |
|------|--------------------------|
| `pattern_base_pass/1` | EsGraphBuilder (已有)、Pattern (PLAN.md) |
| `pattern_base_pass/2` | CaptureTensor、Node.GetInputDesc、TensorDesc.GetDataType、Node.GetAttr (已有) |
| `pattern_base_pass/3` | PatternMatcherConfigBuilder (PLAN.md)、CreateConst(vector+shape) (**需补齐**) |
| `pattern_base_pass/4` | Node.GetType (已有)、Node.GetAttr("value", Tensor) (已有)、Tensor.GetTensorDesc (**需新增**)、Tensor.GetData (已有) |
| `pattern_base_pass/5` | AddCustom/TensorMove/Identity (es ops，已有) |
| `pattern_base_pass/6` | Node.GetAttr (已有)、TensorDesc构造 (**需新增**)、UpdateInputDesc/UpdateOutputDesc (**需补齐**) |
| `graph_base_pass/1` | GetAllNodes (已有)、GetOutDataNodesAndPortIndexs (已有)、AddNodeByOp (**需补齐**)、AddDataEdge (已有)、RemoveEdge (已有)、RemoveNode (已有)、GetInputDesc (**需补齐**)、UpdateInputDesc (**需补齐**) |
| `graph_base_pass/2` | GetDirectNode (已有)、GetType (已有)、GetAttr (已有)、GetInputsSize (已有)、SubgraphBoundary (PLAN.md) |
| `graph_base_pass/3` | GetDirectNode (已有)、GetType (已有)、GetAttr (已有)、SetAttr (已有)、GetInputConstData (**需补齐**)、Tensor.GetData (已有)、Tensor.GetSize (**需补齐**)、TensorDesc.GetDataType (**需新增**) |

---

## 六、与 PLAN.md 的关系

| 内容 | 归属 | 说明 |
|------|------|------|
| Pattern/MatchResult/PatternMatcherConfig Python binding | PLAN.md 阶段 5.3 | `_ge_pass_native.so` 负责 |
| SubgraphBoundary/SubgraphRewriter | PLAN.md 阶段 5.3 | 可放在 `ge.passes` 或单独模块 |
| PassContext 正式接口 | PLAN.md 阶段 4.3 | `base.py` + `_ge_pass_native.so` |
| TensorDesc/Shape 模块 | **本文档** | `ge.graph` 基础数据结构 |
| Node 的 TensorDesc 接口 | **本文档** | `ge.graph.node.py` 补齐 |
| Tensor.get_tensor_desc/get_size | **本文档** | `ge.graph.tensor.py` 补齐 |
| Graph.add_node_by_op | **本文档** | `ge.graph.graph.py` 补齐 |
| GraphBuilder.create_const 通用版 | **本文档** | `ge.es.graph_builder.py` 补齐 |

---

## 七、实现建议

1. **先实现 TensorDesc 和 Shape**：这是 Node.get_input_desc/update_input_desc 的前置依赖。

2. **补齐 Node 的 TensorDesc 接口**：这是 MeetRequirements 中校验 dtype/shape 的核心依赖。

3. **补齐 Tensor.get_tensor_desc**：用于从 Tensor 获取 TensorDesc。

4. **补齐 GraphBuilder.create_const 通用版**：支持 pattern 定义中的常量创建。

5. **NodeIo 结构体**：可在 `ge/graph/node.py` 中作为辅助类添加。

---

## 八、测试验证

实现后应能用 Python 重写以下 C++ 用例（配合 PLAN.md 中的 `ge.passes` 模块）：

1. `pattern_base_pass/1_fuse_matmul_add_pass` - 最简单的 pattern fusion
2. `pattern_base_pass/4_add_zero_pass` - 验证 Tensor/TensorDesc 接口
3. `graph_base_pass/1_fuse_matmul_add_pass` - 验证 Graph 改图接口