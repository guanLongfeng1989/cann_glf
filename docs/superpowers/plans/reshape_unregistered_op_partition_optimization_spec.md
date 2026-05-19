# Reshape与未注册算子切图优化完整设计方案

---

## 1. 问题概述

### 场景背景

GE (Graph Engine) 在 JIT 执行场景中，针对动态 shape 的图会进行符号化推导和切图。当前存在两个需要优化的场景：

| 场景 | 问题 | 影响 |
|------|------|------|
| 场景1 | 值依赖边界算子因缺少 value 符号导致切图 | Reshape 等算子频繁切图，影响执行效率 |
| 场景2 | 连续未注册符号化推导算子逐个切图 | 自定义算子场景切图次数过多 |

---

## 2. 场景1：值依赖边界算子优化方案

### 2.1 问题详细分析

**图结构：**

```mermaid
flowchart LR
    Data1 --> Reshape
    Data2 -->|shape输入| Reshape
    Reshape --> Relu
    Relu --> NetOutput
```

**当前行为：**

| 节点 | Shape符号 | Value符号 | 推导结果 |
|------|----------|-----------|---------|
| Data1 | ✅ 有 | ❌ 无 | - |
| Data2（边缘输入） | ✅ 有 | ❌ 无 | - |
| Reshape | - | - | ❌ 失败（需要shape tensor的value） |

**失败原因分析：**

1. **GetInputConstData 成功 vs Data 获取失败：**
   - Const：`GetInputConstData(op, anchor, data)` → 成功获取静态数据 → 动态创建符号
   - Data：`GetInputConstData` → 失败（DATA节点无静态数据） → 无法创建 value 符号

2. **符号化推导失败：**
   - Reshape 的 shape 推导需要：输入 tensor 的实际值（或 value 符号）
   - 只有 shape 符号，无 value 符号 → 无法推导 → 切图边界在此算子处

---

### 2.2 Const 成功机制分析

**关键函数：** `GetInputSymbolTensorHolder` (symbolic_shape_inference.cc:136-243)

```cpp
Status GetInputSymbolTensorHolder(const NodePtr &node, uint32_t index, 
                                  SymbolTensorHolderPtr &tensor_holder) {
    // 1. 尝试 GetInputConstData
    if (GetInputConstData(node, index, data) == SUCCESS) {
        // 2. 成功 → 动态创建 shape 和 value 符号
        CreateSymbolFromConstData(data, tensor_holder);
        return SUCCESS;
    }
    
    // 3. 失败 → 尝试其他方式...
    return FAILED;
}
```

**Const 成功要素：**
- `GetInputConstData` 能获取静态数据
- 动态创建符号，无需预处理标记

---

### 2.3 Repeat 成功机制参考

**流程：**

```mermaid
flowchart LR
    A[标记阶段] --> B[符号化阶段] --> C[执行阶段]
```

**关键函数：**

| 函数 | 文件位置 | 作用 |
|------|---------|------|
| MarkSymbolizeRepeatInputValue | symbolic_shape_symbolizer.cc:87-105 | 标记重复输入 |
| SymbolizeInputValueForRepeat | symbolic_shape_symbolizer.cc:130-179 | 创建求和符号 |
| InputValueSumSource | symbolic_shape_symbolizer.h:38- | 生成 Guard 代码 |

**核心机制：**

1. **标记属性：** `ATTR::_SYMBOLIZE_REPEAT_INPUT_VALUE = SYMBOLIZE_VALUE_TYPE_SUM`
2. **检查属性：** `SymbolizeRootGraph` 检查是否有标记
3. **创建符号：** `SymbolizeInputValueForRepeat(tensor, attr, shape_env)`
4. **生成 Guard：** `InputValueSumSource::GenerateGuardCode(...)` 检查重复次数

---

### 2.4 方案设计

**方案名称：** Value Dependency Input Symbolization（值依赖输入符号化）

**方案核心思路**

参考 Repeat 机制，为边缘输入 DATA 创建 value 符号，使 Reshape 推导成功。

**方案流程**

```mermaid
flowchart TB
    subgraph Stage1[1. 标记阶段]
        A[MarkSymbolizeValueDependencyInput<br/>算子编译时识别] --> B[设置属性<br/>SYMBOLIZE_VALUE_DEPENDENCY_INPUT]
    end
    
    subgraph Stage2[2. 符号化阶段]
        C[SymbolizeRootGraph<br/>检查属性] --> D[调用<br/>SymbolizeInputValueForValueDependency]
    end
    
    subgraph Stage3[3. 执行阶段]
        E[InputValueSource<br/>GenerateGuardCode] --> F[检查输入 tensor<br/>的实际值]
    end
    
    Stage1 --> Stage2 --> Stage3
```

**方案与 Repeat 的区别**

| 对比项 | Repeat 机制 | 值依赖机制 |
|--------|------------|-------------------|
| 标记类型 | SYMBOLIZE_VALUE_TYPE_SUM | SYMBOLIZE_VALUE_TYPE_ONLY |
| 符号创建 | 求和符号（InputValueSumSource） | 每个元素的符号 |
| Guard 生成 | 检查重复次数 | 检查输入 tensor 的实际值 |
| 适用场景 | 重复输入（如 Repeat 算子） | 值依赖输入（如 Reshape 的 shape 输入） |

---

### 2.5 详细设计

#### 2.5.1 标记阶段

**新增函数：** `MarkSymbolizeValueDependencyInput`

**文件位置：** `compiler/graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_symbolizer.cc`

**实现思路：**

```cpp
void MarkSymbolizeValueDependencyInput(const NodePtr &node) {
    if (node == nullptr || node->GetOpDesc() == nullptr) {
        return;
    }
    
    // 检查算子类型（如 Reshape）
    if (node->GetType() == RESHAPE) {
        // 检查输入是否为 DATA 节点
        auto shape_input_node = node->GetInDataNode(1);  // shape 输入
        if (shape_input_node != nullptr && 
            OpTypeUtils::IsDataNode(shape_input_node->GetType())) {
            // 设置属性
            (void)AttrUtils::SetInt(shape_input_node->GetOpDesc(), 
                                   ATTR::_SYMBOLIZE_VALUE_DEPENDENCY_INPUT, 
                                   SYMBOLIZE_VALUE_TYPE_ONLY);
        }
    }
}
```

**调用时机：**
- 在算子编译阶段（OpCompiler 或类似流程）
- 或在图预处理阶段识别值依赖输入

---

#### 2.5.2 符号化阶段

**新增函数：** `SymbolizeInputValueForValueDependency`

**文件位置：** `compiler/graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_symbolizer.cc`

**实现思路：**

```cpp
Status SymbolizeInputValueForValueDependency(const GeTensor &tensor, 
                                              SymbolicDescAttr *attr,
                                              ShapeEnvAttr *shape_env_attr) {
    // 1. 获取 tensor 的 shape
    auto shape = tensor.GetTensorDesc().GetShape();
    
    // 2. 为每个元素创建 value 符号
    std::vector<SymbolPtr> value_symbols;
    for (size_t i = 0; i < shape.GetShapeSize(); ++i) {
        auto symbol = shape_env_attr->CreateSymbol<DimSymbol>();
        value_symbols.emplace_back(symbol);
    }
    
    // 3. 创建 InputValueSource
    auto source = MakeShared<InputValueSource>(value_symbols);
    attr->SetValueSource(source);
    
    return SUCCESS;
}
```

**修改 SymbolizeRootGraph：**

```cpp
Status SymbolizeRootGraph(const ComputeGraphPtr &graph, 
                          const std::vector<GeTensor> &graph_inputs) {
    // ... 原有逻辑 ...
    
    // 检查值依赖输入标记
    for (auto &node : graph->GetDirectNode()) {
        if (AttrUtils::HasAttr(node->GetOpDesc(), ATTR::_SYMBOLIZE_VALUE_DEPENDENCY_INPUT)) {
            // 调用新函数创建 value 符号
            SymbolizeInputValueForValueDependency(...);
        }
    }
    
    // ... 原有逻辑 ...
}
```

---

#### 2.5.3 执行阶段

**新增类：** `InputValueSource`

**文件位置：** `compiler/graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_symbolizer.h`

**实现思路：**

```cpp
class InputValueSource : public ValueSource {
public:
    explicit InputValueSource(const std::vector<SymbolPtr> &value_symbols)
        : value_symbols_(value_symbols) {}
    
    Status GenerateGuardCode(GuardGenerator &generator) override {
        // 为每个 value 符号生成检查代码
        for (size_t i = 0; i < value_symbols_.size(); ++i) {
            generator.GenerateValueCheck(value_symbols_[i], i);
        }
        return SUCCESS;
    }
    
private:
    std::vector<SymbolPtr> value_symbols_;
};
```

---

### 2.6 验证方法

#### 2.6.1 测试用例验证

**现有测试：** `reshape_with_data_shape_input_test`

| 指标 | 当前结果 | 优化后预期 |
|------|---------|-----------|
| 符号化 | 失败 | 成功 |
| 切图次数 | ep_count=2 | ep_count=1 |

**验证要点：**
1. 检查 value 符号是否创建成功
2. 检查 Reshape 推导是否成功
3. 检查切图是否发生

#### 2.6.2 对比测试

| 测试用例 | Const shape 输入 | Data shape 输入（优化前） | Data shape 输入（优化后） |
|---------|----------------|----------------------|----------------------|
| Reshape | 不切图 | 切图 | 不切图 |

---

## 3. 场景2：连续未注册符号化推导算子切图优化方案

### 3.1 问题详细分析

**图结构：**

```mermaid
flowchart LR
    Data --> CustomOp1 --> CustomOp2 --> CustomOp3 --> NetOutput
```

**当前行为：**

| 指标 | 当前值 |
|------|-------|
| 切图次数 | ep_count = 3 |
| 切图方式 | 逐个切图，每次切一个未推导节点 |

**切图过程动态变化：**

| 切图次数 | 剩余图状态 | 推导结果 |
|---------|-----------|---------------------|
| 第1次 | Data → CustomOp1 → CustomOp2 → CustomOp3 → NetOutput | Data 推导成功，CustomOp1,2,3 推导失败 |
| 第2次 | CustomOp1 → CustomOp2 → CustomOp3 → NetOutput | 上一张 EP 执行后，Data 的 shape 确定，CustomOp1 输入有实际 shape，但仍推导失败（未注册） |
| 第3次 | CustomOp2 → CustomOp3 → NetOutput | 同上，逐个切图 |

**问题根源：**

1. **CustomOp 未注册符号化推导函数** → 输出无符号（**静态特征**）
2. 但切图逻辑根据"推导结果"判断（**动态特征**）
3. 导致逐个切图，而不是批量切图

---

### 3.2 方案设计

**方案名称：** Merge Consecutive Unregistered-Op Operators（合并连续未注册符号化推导算子）

**方案核心思路**

基于静态特征识别未注册算子，发现连续未注册算子链后合并切图，而非基于动态推导结果逐个切图。

| 方案类型 | 特征识别 | 切图策略 |
|------|---------|---------|
| 基于动态推导结果 | 推导失败与否 | 根据推导结果逐个切图 |
| **基于静态特征** | 是否注册符号化推导函数 | 发现连续未注册算子 → 合并切图 |

**方案目标对比**

| 对比项 | 当前行为 | 优化后行为 |
|--------|---------|-----------|
| 特征识别 | 动态推导结果 | 静态未注册符号化推导 |
| 切图次数 | ep_count = 3 | ep_count = 2 |
| 切图方式 | 逐个切图 | 连续未注册算子合并切图 |
| sliced_graph1 | [CustomOp1] | [CustomOp1,2,3] |

---

### 3.3 详细设计

#### 3.3.1 接口重构：输出三类节点

**问题分析：**

当前 `InferGraphAndGetInferredNodes` 仅输出二类节点，无法区分：
1. **推导成功**：输出有符号
2. **未注册算子**：无实现且 `UseStaticShapeIfWeCan` 失败
3. **暂未推导**：有实现但输入依赖未满足

**新增结构体：**

```cpp
// jit_infer_utils.h
struct InferResult {
  std::vector<NodePtr> infered_nodes;       // 推导成功节点
  std::vector<NodePtr> unregistered_nodes;  // 未注册算子节点
  std::vector<NodePtr> pending_nodes;       // 暂未推导节点
  
  bool HasUnregistered() const { return !unregistered_nodes.empty(); }
  bool HasPending() const { return !pending_nodes.empty(); }
  bool AllInfered() const { 
    return unregistered_nodes.empty() && pending_nodes.empty(); 
  }
};
```

**修改接口：**

```cpp
// 旧接口
static Status InferGraphAndGetInferredNodes(
    const ComputeGraphPtr &graph,
    const std::vector<GeTensor> &inputs,
    std::vector<NodePtr> &infered_nodes);

// 新接口
static Status InferGraphAndGetInferredNodes(
    const ComputeGraphPtr &graph,
    const std::vector<GeTensor> &inputs,
    InferResult &result);
```

---

#### 3.3.2 静态识别未注册符号化推导算子

**新增函数：** `IsUnregisteredSymbolicInferenceOp`

**文件位置：** `api/session/jit_execution/utils/jit_infer_utils.cc`

**实现思路：**

```cpp
bool IsUnregisteredSymbolicInferenceOp(const NodePtr &node) {
    if (node == nullptr || node->GetOpDesc() == nullptr) {
        return false;
    }
    
    auto op_type = node->GetType();
    
    // 查询符号化推导函数注册表
    auto kernel_func = SymbolicKernelFactory::GetInstance().Create(op_type);
    if (kernel_func != nullptr) {
        return false;  // 有实现
    }
    
    auto functions = gert::OpImplInferSymbolShapeRegistry::GetInstance().GetOpImpl(op_type.c_str());
    if (functions != nullptr && functions->infer_symbol_shape != nullptr) {
        return false;  // 有实现
    }
    
    // 未注册符号化推导
    return true;
}
```

---

#### 3.3.3 收集连续未注册符号化推导算子

**新增函数：** `CollectConsecutiveUnregisteredOps`

**文件位置：** `api/session/jit_execution/utils/partitioner/binary_partitioner.cc`

**实现思路：**

```cpp
std::vector<std::vector<NodePtr>> CollectConsecutiveUnregisteredOps(
    const ComputeGraphPtr &graph) {
    
    std::vector<std::vector<NodePtr>> consecutive_groups;
    std::vector<NodePtr> current_group;
    
    // 按拓扑顺序遍历图
    for (const auto &node : graph->GetDirectNode()) {
        // 检查是否是未注册符号化推导算子（静态特征）
        if (IsUnregisteredSymbolicInferenceOp(node)) {
            // 检查是否与前一个节点连续（输出连接到输入）
            if (!current_group.empty() && 
                IsConnected(current_group.back(), node)) {
                // 连续 → 加入当前组
                current_group.emplace_back(node);
            } else {
                // 不连续 → 结束当前组，开始新组
                if (!current_group.empty()) {
                    consecutive_groups.emplace_back(current_group);
                }
                current_group.clear();
                current_group.emplace_back(node);
            }
        } else {
            // 不是未注册算子 → 结束当前组
            if (!current_group.empty()) {
                consecutive_groups.emplace_back(current_group);
            }
            current_group.clear();
        }
    }
    
    // 处理最后一组
    if (!current_group.empty()) {
        consecutive_groups.emplace_back(current_group);
    }
    
    return consecutive_groups;
}
```

---

#### 3.3.4 合并连续未注册算子切图策略

**修改函数：** `BinaryPartitioner::Partition`

**文件位置：** `api/session/jit_execution/utils/partitioner/binary_partitioner.cc`

**实现思路：**

```cpp
Status BinaryPartitioner::Partition(const ComputeGraphPtr &graph, 
                                    const InferResult &result,
                                    PartionResult &p_ret) {
    // 1. 获取推导成功节点
    auto infered_nodes = result.infered_nodes;
    
    // 2. 收集连续未注册符号化推导算子
    auto consecutive_groups = CollectConsecutiveUnregisteredOps(graph);
    
    // 3. 找到第一个连续未注册算子组（与 infered_nodes 相邻）
    for (const auto &group : consecutive_groups) {
        if (IsAdjacentToInferedNodes(group, infered_nodes)) {
            // 将 infered_nodes + 该组合并切图
            std::vector<NodePtr> merged_nodes = infered_nodes;
            merged_nodes.insert(merged_nodes.end(), group.begin(), group.end());
            
            // 构建 sliced_graph
            p_ret.sliced_graph = graph_builder_.BuildGraph(merged_nodes, SLICED_GRAPH_NAME);
            
            // 构建 remaining_graph
            auto remaining_nodes = GetNodesAfterGroup(result.pending_nodes, group);
            p_ret.remaining_graph = graph_builder_.BuildGraph(remaining_nodes, REMAINING_GRAPH_NAME);
            
            // 建立 IO 连接
            BinaryGraphIOLinkage io_link;
            io_link.sliced_graph = p_ret.sliced_graph;
            io_link.remaining_graph = p_ret.remaining_graph;
            io_link.infered_nodes = merged_nodes;
            io_link.uninfer_nodes = remaining_nodes;
            GE_ASSERT_SUCCESS(graph_builder_.GetIOMapping(io_link));
            GE_ASSERT_SUCCESS(graph_builder_.ReplaceInputNode(io_link));
            
            return SUCCESS;
        }
    }
    
    // 4. 如果没有找到连续组，使用原有逻辑
    // ... 原有切图逻辑 ...
}
```

---

#### 3.3.5 辅助函数实现

**新增函数：** `IsAdjacentToInferedNodes`

```cpp
bool IsAdjacentToInferedNodes(const std::vector<NodePtr> &group,
                               const std::vector<NodePtr> &infered_nodes) {
    if (group.empty() || infered_nodes.empty()) {
        return false;
    }
    
    auto first_node = group.front();
    for (const auto &input_node : first_node->GetInDataNodes()) {
        if (std::find(infered_nodes.begin(), infered_nodes.end(), input_node) 
            != infered_nodes.end()) {
            return true;
        }
    }
    
    return false;
}
```

**新增函数：** `IsConnected`

```cpp
bool IsConnected(const NodePtr &src_node, const NodePtr &dst_node) {
    for (const auto &out_anchor : src_node->GetAllOutDataAnchors()) {
        for (const auto &in_anchor : out_anchor->GetPeerInDataAnchors()) {
            if (in_anchor->GetOwnerNode() == dst_node) {
                return true;
            }
        }
    }
    return false;
}
```

---

### 3.4 验证方法

#### 3.4.1 测试用例验证

**现有测试：** `multiple_unregistered_ops_progressive_slice_test`

| 指标 | 当前结果 | 优化后预期 |
|------|---------|-----------|
| 切图次数 | ep_count = 3 | ep_count = 2 |

**验证要点：**
1. 检查是否正确识别未注册符号化推导算子（静态特征）
2. 检查是否发现连续未注册算子组
3. 检查合并切图是否生效
4. 检查三类节点分类是否正确

---

## 4. 改动点汇总

### 4.1 新增文件/函数

| 文件位置 | 新增函数/类 | 作用 |
|---------|-----------|------|
| symbolic_shape_symbolizer.cc | MarkSymbolizeValueDependencyInput | 标记值依赖输入 |
| symbolic_shape_symbolizer.cc | SymbolizeInputValueForValueDependency | 创建 value 符号 |
| symbolic_shape_symbolizer.h | InputValueSource | 生成 Guard 代码 |
| jit_infer_utils.h | InferResult | 三类节点输出结构体 |
| jit_infer_utils.cc | IsUnregisteredSymbolicInferenceOp | 静态识别未注册符号化推导算子 |
| binary_partitioner.cc | CollectConsecutiveUnregisteredOps | 收集连续未注册算子组 |
| binary_partitioner.cc | IsAdjacentToInferedNodes | 检查组与推导节点的相邻关系 |
| binary_partitioner.cc | IsConnected | 检查节点连接关系 |

### 4.2 修改文件

| 文件位置 | 改动点 | 改动说明 |
|---------|--------|---------|
| symbolic_shape_symbolizer.cc | SymbolizeRootGraph | 新增检查值依赖输入标记的逻辑 |
| jit_infer_utils.cc | InferGraphAndGetInferredNodes | 输出改为 InferResult 结构体 |
| binary_partitioner.cc | Partition | 接口改为接收 InferResult，新增合并连续未注册算子切图逻辑 |
| execution_order.cc | AddNewSlice | 适配新接口 |

---

## 5. 风险与约束

### 5.1 系统约束分析

| 约束 | 说明 | 解决方案 |
|------|------|---------|
| 符号化推导依赖 TensorHolder | 需创建有效的 SymbolTensorHolder | 参考 Const 的动态创建机制 |
| Guard 代码生成依赖 ValueSource | 需实现 InputValueSource | 参考 InputValueSumSource 实现 |
| 接口变更影响调用方 | InferResult 结构体变化 | 提供兼容层，旧调用方可继续使用 |

### 5.2 潜在风险

| 风险 | 影响 | 解决方案 |
|------|------|---------|
| 符号创建失败 | 推导仍然失败 | 增加错误处理和日志 |
| 批量切图导致图复杂度增加 | 执行效率下降 | 评估批量切图的收益和代价 |
| 未注册算子识别不准确 | 切图结果错误 | 增加 UT 验证识别准确性 |

---

## 6. 实施计划

### 6.1 优先级

| 优先级 | 场景 | 原因 |
|--------|------|------|
| 高 | 场景1：值依赖边界算子 | 影响常用算子 Reshape，影响面广 |
| 中 | 场景2：连续未注册算子 | 影响自定义算子场景，相对特殊 |

### 6.2 实施步骤

**场景1实施步骤：**

| 步骤 | 内容 | 时间 |
|------|------|------|
| 1 | 实现 MarkSymbolizeValueDependencyInput | 0.5天 |
| 2 | 实现 SymbolizeInputValueForValueDependency | 1天 |
| 3 | 实现 InputValueSource | 1天 |
| 4 | 修改 SymbolizeRootGraph | 0.5天 |
| 5 | 测试验证 | 1天 |

**场景2实施步骤：**

| 步骤 | 内容 | 时间 |
|------|------|------|
| 1 | 定义 InferResult 结构体 | 0.5天 |
| 2 | 实现 IsUnregisteredSymbolicInferenceOp | 0.5天 |
| 3 | 修改 InferGraphAndGetInferredNodes | 1天 |
| 4 | 实现 CollectConsecutiveUnregisteredOps | 0.5天 |
| 5 | 修改 BinaryPartitioner::Partition | 1天 |
| 6 | 适配调用方（execution_order.cc） | 0.5天 |
| 7 | 测试验证 | 1天 |

---

## 7. 参考文档

| 文档 | 内容 |
|------|------|
| docs/architecture/features/dynamic_gear.md | 动态分档机制 |
| docs/architecture/features/infer_shape.md | 符号化推导机制 |
| docs/architecture/constraints/graph_split.md | 图拆分约束 |
| symbolic_shape_symbolizer.cc | Repeat 机制实现 |
| symbolic_shape_inference.cc | Const 成功机制 |
| jit_infer_utils.cc | 未推导节点判断逻辑 |
| binary_partitioner.cc | 切图逻辑 |

---

### 设计文档检查结果

- [x] 跨特性交叉影响：已按 cross_feature_check.md 逐场景分析，方案涉及 JIT 执行引擎和符号化推导模块，已检查 infer_shape.md 和 graph_split.md，方案与现有切图约束兼容，不破坏拓扑闭包
- [x] 关键特性设计原则：已加载 graph_split.md，方案遵循"规则显式化"、"拓扑闭包"原则，未注册算子聚合需保证 DAG 正确性，连续算子组检查拓扑连续性