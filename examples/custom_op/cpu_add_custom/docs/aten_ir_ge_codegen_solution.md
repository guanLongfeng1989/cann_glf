# 基于 ATen IR 的 GE 自定义算子自动生成框架 - 完整方案设计

## 一、核心目标

### 主要目标

1. **降低接入门槛**：用户只需编写 PyTorch 算子（通过 `TORCH_LIBRARY` 注册）
2. **自动代码生成**：框架自动生成 GE 入图交付件代码
3. **Dispatcher 回调**：支持通过 Dispatcher 回调 ATen IR 执行
4. **异常处理**：Dispatcher 调用失败时正确报错，由 Python 层面处理 fallback
5. **零拷贝优化**：NPU 计算场景下避免设备间拷贝，性能最优
6. **混合精度支持**：自动处理类型提升和转换
7. **Inplace 支持**：正确处理 inplace 语义和内存管理

---

## 二、Fallback 机制设计

### 2.1 工作前提

**用户必须满足的最低要求：**

1. **已注册的 PyTorch 算子**：用户必须使用 `TORCH_LIBRARY` 宏注册算子 schema
   ```cpp
   TORCH_LIBRARY(my_ops, m) {
       m.def("my_op(Tensor x, Tensor y, float alpha=1.0) -> Tensor");
   }
   ```

2. **至少一个 dispatch key 实现**：必须实现至少一个可用的 dispatch key（推荐实现多个以支持不同场景）
   ```cpp
   // Primary Dispatch Key（如 PrivateUse1，用于 NPU 计算）
   TORCH_LIBRARY_IMPL(my_ops, PrivateUse1, m) {
       m.impl("my_op", TORCH_FN(my_ops::my_op_npu));
   }

   // 可选的 Fallback Dispatch Key（如 CPU，用于 CPU tensor）
   TORCH_LIBRARY_IMPL(my_ops, CPU, m) {
       m.impl("my_op", TORCH_FN(my_ops::my_op_cpu));
   }
   ```

3. **Meta key 实现（可选但推荐）**：用于图模式形状推导
   ```cpp
   TORCH_LIBRARY_IMPL(my_ops, Meta, m) {
       m.impl("my_op", [](const at::Tensor& x, const at::Tensor& y, float alpha) {
           return at::empty_like(x);
       });
   }
   ```

### 2.2 Fallback 工作流程

**注意：Dispatcher 调用失败就直接失败，不在 C++ 侧尝试更多的 dispatch key。Fallback 机制由 Python 层面负责。**

```
用户调用 torch.ops.my_ops.my_op(x, y)
    ↓
torchair converter 尝试转换为 GE 算子
    ↓
GE Execute 执行
    ↓
1. 通过 Dispatcher 调用 ATen IR
    ↓
2. 如果成功 → 返回结果
    ↓
3. 如果失败 → 返回错误
    ↓
Python 层面捕获错误
    ↓
4. 触发 Fallback 到 eager 模式
    ↓
5. Python 直接调用原始 PyTorch 算子
    ↓
6. 跳过 GE 优化，使用 eager 执行
```

**职责划分：**
- **C++ 层面（GE Execute）**：通过 Dispatcher 调用 ATen IR，失败则返回错误
- **Python 层面**：捕获 GE Execute 错误，自动 fallback 到 eager 模式

### 2.3 自动生成的 GE 入图交付件

框架自动生成 `AutoGenCustomOp` 类：

```cpp
class AutoGenCustomOp : public EagerExecuteOp {
public:
    graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
        try {
            // 1. 将 GE Tensor 转换为 ATen Tensor
            auto inputs = ConvertGeToAten(ctx);

            // 2. 通过 Dispatcher 调用原始算子
            auto outputs = CallDispatcher(inputs);

            // 3. 将 ATen Tensor 转换回 GE Tensor
            return ConvertAtenToGe(ctx, outputs);
        } catch (const std::exception& e) {
            GELOGE(ge::FAILED, "Execute failed: %s", e.what());
            return GRAPH_FAILED;  // 直接报错，让 Python 层面处理 fallback
        }
    }
};
```

**设计说明：**
- C++ 层面只负责通过 Dispatcher 调用 ATen IR
- 如果调用失败，捕获异常并返回错误码
- 不需要实现额外的 fallback 函数或尝试其他 dispatch key
- Python 层面负责捕获错误并回退到 eager 模式

---

## 三、Codegen 规则描述

### 3.1 Schema 信息获取策略

**优先级顺序：**

1. **从 libtorch API 获取（首选）**
   ```python
   import torch
   schema = torch.ops.my_ops.my_op._schema
   # 获取参数类型、返回类型、默认值等
   ```

2. **从 FX Graph 节点获取（备选）**
   ```python
   for node in fx_graph.nodes:
       if node.op == 'call_function':
           schema = node.target._schema
   ```

3. **静态解析 TORCH_LIBRARY 宏（最后手段）**
   - 使用 clang 解析 C++ 源码
   - 提取 schema 定义

### 3.2 Schema 特性检测

**从 schema 中提取的关键信息：**

```cpp
struct SchemaInfo {
    std::string name;
    std::vector<Argument> inputs;
    std::vector<Argument> outputs;
    bool is_inplace = false;
    std::vector<size_t> inplace_input_indices;  // 哪些输入是 inplace 的
    bool supports_mixed_precision = false;
    // ...
};

struct Argument {
    std::string name;
    c10::TypePtr type;
    bool is_mutable = false;  // Tensor(a!) 标注
    bool has_default = false;
    c10::IValue default_value;
};
```

**Inplace 检测逻辑：**
```cpp
bool IsInplaceOp(const c10::FunctionSchema& schema) {
    // 方法1: 检查函数名后缀
    if (schema.name().find('_') == schema.name().length() - 1) {
        return true;
    }

    // 方法2: 检查参数标注
    for (const auto& arg : schema.arguments()) {
        if (arg.is_mutable()) {  // Tensor(a!)
            return true;
        }
    }

    // 方法3: 检查返回值标注
    for (const auto& ret : schema.returns()) {
        if (ret.is_mutable()) {
            return true;
        }
    }

    return false;
}
```

### 3.3 Schema 到 GE 代码的映射规则

| Schema 特性 | GE 代码生成规则 | 示例 |
|------------|----------------|------|
| **基础类型** | 映射到 ge::DataType | `Tensor` → `ge::DT_FLOAT` |
| **固定形状** | 使用 `StorageShape` | `shape: [8, 2048]` → `StorageShape({8, 2048})` |
| **广播语义** | 生成 InferShape 函数 | 推导输出形状 |
| **可选参数** | 使用 `OPTIONAL_INPUT` | `Tensor? x` → `OPTIONAL_INPUT(x)` |
| **默认值** | 从 schema 读取默认值 | `float alpha=1.0` → `alpha=1.0` |
| **变长参数** | 使用 `DYNAMIC_INPUT` | `Tensor[] inputs` → `DYNAMIC_INPUT(inputs)` |
| **多输出** | 多个 `OUTPUT` 定义 | `(Tensor, Tensor)` → `OUTPUT(x), OUTPUT(y)` |
| **Inplace 标注** | 使用 `MakeOutputRefInput` | `Tensor(a!)` → 输出引用输入 |
| **混合精度** | 动态类型推导 | 不同类型输入 → 提升到公共类型 |

### 3.4 混合精度处理规则

**类型提升策略：**

```cpp
class TypePromotion {
public:
    static at::ScalarType GetPromotedType(at::ScalarType type1, at::ScalarType type2) {
        // PyTorch 类型提升规则
        if (type1 == type2) return type1;

        // 优先级：float64 > float32 > float16 > bfloat16
        if (type1 == at::kDouble || || type2 == at::kDouble) return at::kDouble;
        if (type1 == at::kFloat || || type2 == at::kFloat) return at::kFloat;
        if (type1 == at::kHalf || || type2 == at::kHalf) return at::kHalf;
        if (type1 == at::kBFloat16 || || type2 == at::kBFloat16) return at::kBFloat16;

        return at::kFloat;  // 默认
    }

    static bool NeedsPromotion的一面(at::ScalarType type1, at::ScalarType type2) {
        return type1 != type2;
    }
};
```

**混合精度代码生成模板：**

```cpp
// 生成的 Execute 函数
graphStatus Execute(gert::EagerOpExecutionContext *ctx) {
    // 1. 获取输入（保持各自的原始类型）
    const gert::Tensor *input_x = ctx->GetInputTensor(0);
    const gert::Tensor *input_y = ctx->GetInputTensor(1);

    // 2. 获取各自的类型
    at::ScalarType torch_x_type = MapGeDtypeToTorch(input_x->GetDataType());
    at::ScalarType torch_y_type = MapGeDtypeToTorch(input_y->GetDataType());

    // 3. D2H（保持原始类型）
    std::vector<uint8_t> x_host(input_x->GetSize());
    std::vector<uint8_t> y_host(input_y->GetSize());

    aclrtMemcpy(x_host.data(), input_x->GetSize(), input_x->GetAddr(),
                ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(y_host.data(), input_y->GetSize(), input_y->GetAddr(),
                ACL_MEMCPY_DEVICE_TO_HOST);

    // 4. 创建 ATen Tensor（保持原始类型）
    auto sizes = GetShape(input_x);
    at::Tensor torch_x = torch::from_blob(x_host.data(), sizes, torch_x_type);
    at::Tensor torch_y = torch::from_blob(y_host.data(), sizes, torch_y_type);

    // 5. 动态 Dispatcher 调用（让 PyTorch 处理类型提升）
    c10::OperatorHandle op = torch::Dispatcher::singleton()
        .findSchemaOrThrow("my_ops::my_op", "");

    c10::Stack stack = {torch_x, torch_y};
    op.callBoxed(&stack);

    at::Tensor torch_z = stack[0].toTensor();

    // 6. 从实际输出推导正确的 GE 类型
    at::ScalarType output_torch_type = torch_z.scalar_type();
    DataType output_ge_type = MapTorchDtypeToGe(output_torch_type);

    // 7. 处理 inplace 语义
    if (schema_info.is_inplace) {
        // Inplace: 输出引用输入内存
        auto* output_z = ctx->MakeOutputRefInput(0, 0);
        // 直接拷贝数据到输入内存
        aclrtMemcpy(input_x->GetAddr(), input_x->GetSize(),
                   torch_z.data_ptr(), torch_z.nbytes(),
                   ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        // 非 inplace: 分配新内存
        auto* output_z = ctx->MallocOutputTensor(0,
                                                 input_x->GetShape(),
                                                 input_x->GetFormat(),
                                                 output_ge_type);
        aclrtMemcpy(output_z->GetAddr(), output_z->GetSize(),
                   torch_z.data_ptr(), torch_z.nbytes(),
                   ACL_MEMCPY_HOST_TO_DEVICE);
    }

    return GRAPH_SUCCESS;
}
```

### 3.5 Inplace 算子处理规则

**Inplace 算子特征检测：**

```cpp
struct InplaceInfo {
    bool is_inplace = false;
    std::vector<size_t> mutable_input_indices;  // 可变输入的索引
    std::vector<size_t> output_ref_input_indices;  // 输出引用哪个输入
};

InplaceInfo AnalyzeInplace(const c10::FunctionSchema& schema) {
    InplaceInfo info;

    // 检查参数的可变标注
    for (size_t i = 0; i < schema.arguments().size(); ++i) {
        if (schema.arguments()[i].is_mutable()) {
            info.mutable_input_indices.push_back(i);
        }
    }

    // 检查返回值的可变标注
    for (size_t i = 0; i < schema.returns().size(); ++i) {
        if (schema.returns()[i].is_mutable()) {
            // 返回值标注为 Tensor(a!)，引用对应的输入
            // PyTorch schema 中，a 对应第一个参数
            info.output_ref_input_indices.push_back(0);
        }
    }

    info.is_inplace = !info.mutable_input_indices.empty();
    return info;
}
```

**Inplace 算子代码生成：**

```cpp
// 算子注册（inplace 算子特殊处理）
REG_OP(MyInplaceOp)
    .INPUT(x, "T")      // 可变输入
    .INPUT(y, "T")      // 不可变输入
    .OUTPUT(x, "T")     // 输出与输入同名，表示 inplace
    .DATATYPE(T, TensorType({DT_FLOAT, DT_DOUBLE, ...}))
    .OP_END_FACTORY_REG(MyInplaceOp);

// InferShape（inplace 算子输出形状与可变输入相同）
graphStatus InferShapeForMyInplace(gert::InferShapeContext *context) {
    const auto *input_shape = context->GetInputShape(0);  // 第一个输入
    auto *output_shape = context->GetOutputShape(0);
    if (input_shape == nullptr || output_shape == nullptr) {
        return GRAPH_FAILED;
    }
    *output_shape = *input_shape;  // 输出形状与输入相同
    return GRAPH_SUCCESS;
}

// Execute（inplace 算子特殊处理）
graphStatus Execute(gert::EagerOpExecutionContext *ctx) {
    const gert::Tensor *input_x = ctx->GetInputTensor(0);  // 可变输入
    const gert::Tensor *input_y = ctx->GetInputTensor(1);

    // ... 转换为 ATen Tensor

    // Dispatcher 调用
    c10::OperatorHandle op = torch::Dispatcher::singleton()
        .findSchemaOrThrow("my_ops::my_inplace_op", "");

    c10::Stack stack = {torch_x, torch_y};
    op.callBoxed(&stack);

    at::Tensor torch_result = stack[0].toTensor();

    // Inplace: 输出引用输入内存
    auto* output = ctx->MakeOutputRefInput(0, 0);  // 输出引用输入 0

    // 将结果写回输入内存
    aclrtMemcpy(input_x->GetAddr(), input_x->GetSize(),
               torch_result.data_ptr(), torch_result.nbytes(),
               ACL_MEMCPY_HOST_TO_DEVICE);

    return GRAPH_SUCCESS;
}
```

---

## 四、PyTorch Dispatch 机制问题参考

### 4.1 Dispatch 机制核心原理

**调度流程：**
```
用户调用 torch.ops.namespace.op_name(args)
    ↓
Dispatcher 查找 OperatorHandle（包含 schema）
    ↓
根据输入 tensor 的 device 和其他属性构建 DispatchKeySet
    ↓
按照优先级匹配已注册的 kernel 实现
    ↓
调用匹配的 kernel 函数
```

**关键概念：**
- **OperatorHandle**：算子句柄，包含 schema 和所有注册的 kernel
- **DispatchKey**：调度键，标识设备类型、功能特性（CPU, CUDA, PrivateUse1, Meta, Autograd 等）
- **DispatchKeySet**：调度键集合，支持 fallback 链
- **Schema**：算子类型签名，包含参数类型、返回类型、默认值、可变标注等
- **typed<>()**：编译时类型检查的调用包装器
- **callBoxed()**：运行时动态调用接口，基于 c10::Stack

### 4.2 Dispatch Key 优先级机制

PyTorch 按照 fallback 链进行匹配，例如：
```
PrivateUse1 → AutogradPrivateUse1 → PrivateUse1Backend → ... → CPU
```

如果高优先级的 key 没有注册实现，自动 fallback 到低优先级。

### 4.3 GE 自定义算子中的 Dispatch 问题分析

#### 必须运行时解决的问题

| 问题 | 解决思路 |
|------|----------|
| 混合精度类型处理 | 保持原始类型，动态推导输出 |
| Inplace 语义处理 | Schema 分析 + 内存引用 |
| 异常传播和 Fallback | Try-catch + 正确报错 |
| 复杂参数类型支持 | Schema 驱动的参数栈构建 |

#### 可以通过编译时/用户限制解决的问题

| 问题 | 解决时机 | 策略 |
|------|----------|------|
| 硬编码类型签名 | 编译时 | Codegen 自动生成或使用 callBoxed |
| Schema 查找性能 | 编译时 | 静态缓存 OperatorHandle |
| 线程安全 | 编译时 | Magic static |
| 设备匹配冲突 | 用户限制 | 限制只使用 CPU key 或显式指定 |
| 内存格式转换 | 用户限制 | 限制标准格式 |
| 梯度计算支持 | 用户限制 | 明确不支持 |

### 4.4 Dispatcher 调用最佳实践

**关键原则：**
1. **使用 `callBoxed` 动态调用**：避免硬编码类型签名
2. **静态缓存 OperatorHandle**：提升性能，使用 C++11 magic static 保证线程安全
3. **完善的异常处理**：捕获所有异常，正确报错
4. **Schema 驱动的参数栈构建**：支持复杂参数类型

> **详细说明请参考：** [PyTorch Dispatch 机制详细分析](./pytorch_dispatch_mechanism.md)

---

## 五、ATen Tensor 和 GE Tensor 生命周期管理（NPU 场景）

### 5.1 零拷贝优化方案

**目标场景：**
```
GE Tensor (NPU) → ATen Tensor (NPU) → ATen IR → GE Tensor (NPU)
```

**方案对比：**

| 方案 | 描述 | 拷贝次数 | 用户修改 | 推荐度 |
|------|------|----------|----------|----------|
| 方案 A：包装 NPU 指针 | 直接包装，避免 D2H | 0 | 无需 | ⭐⭐⭐ |
| 方案 B：预分配输出 | GE 预分配，算子写入 | 0 | 必须 | ⭐⭐⭐⭐ |
| 方案 C：内存分配器桥接 | PyTorch 使用 GE allocator | 0 | 无需 | ⭐⭐ |

### 5.2 推荐的零拷贝方案

**组合策略：**

1. **输入侧**：使用方案 A（包装 NPU 指针）
   ```cpp
   at::Tensor WrapNpuTensor(const gert::Tensor* ge_tensor) {
       auto sizes = GetShape(ge_tensor);
       auto dtype = MapGeDtypeToTorch(ge_tensor->GetDataType());
       int32_t device_id = GetDeviceId(ge_tensor);

       return torch::from_blob(
           ge_tensor->GetAddr(),  // NPU 指针
           sizes,
           dtype,
           c10::nullopt,                    // strides
           c10::nullopt,                    // storage offset
           torch::Device(c10::DeviceType::PrivateUse1, device_id)  // NPU 设备
       );
   }
   ```

2. **输出侧**：使用方案 B（（预分配输出）
   - 提供 `my_op_with_output` 接口
   - GE 预分配输出内存
   - 算子直接写入预分配的输出

### 5.3 预分配输出的 Schema 设计

**推荐方案：函数重载 + 显式接口**

```cpp
// ========== 内部实现 ==========
namespace detail {
    at::Tensor my_op_impl(
        const at::Tensor& x,
        const at::Tensor& y,
        at::Tensor* preallocated_output) {

        at::Tensor output;
        if (preallocated_output != nullptr) {
            output = *preallocated_output;
        } else {
            output = at::empty_like(x);
        }

        // 计算...
        return output;
    }
}

// ========== 标准接口 ==========
at::Tensor my_op(const at::Tensor& x, const at::Tensor& y) {
    return detail::my_op_impl(x, y, nullptr);
}

// ========== 高级接口（可选）==========
at::Tensor my_op_with_output(
    const at::Tensor& x,
    const at::Tensor& y,
    at::Tensor& output) {
    return detail::my_op_impl(x, y, &output);
}

// ========== Schema 定义 ==========
TORCH_LIBRARY(my_ops, m) {
    m.def("my_op(Tensor x, Tensor y) -> Tensor");
    m.def("my_op_with_output(Tensor x, Tensor y, Tensor(a!) output) -> Tensor");
}

// ========== Dispatch 注册 ==========
TORCH_LIBRARY_IMPL(my_ops, PrivateUse1, m) {
    m.impl("my_op", TORCH_FN(my_op));
    m.impl("my_op_with_output", TORCH_FN(my_op_with_output));
}
```

**GE Execute 调用：**
```cpp
graphStatus Execute(gert::EagerOpExecutionContext *ctx) {
    // 零拷贝包装输入
    at::Tensor torch_x = WrapNpuTensor(ctx->GetInputTensor(0));
    at::Tensor torch_y = WrapNpuTensor(ctx->GetInputTensor(1));

    // 预分配 GE 输出
    auto* ge_output = ctx->MallocOutputTensor(0, ...);
    at::Tensor torch_output = WrapNpuTensor(ge_output);

    // 优先使用高级接口
    try {
        my_op_with_output(torch_x, torch_y, torch_output);
    } catch (...) {
        // Fallback 到标准接口（有拷贝）
        at::Tensor result = my_op(torch_x, torch_y);
        // 拷贝到预分配的输出
        torch_output.copy_(result);
    }

    return GRAPH_SUCCESS;
}
```

### 5.4 生命周期保证

**关键原则：**
- `from_blob` 包装的 tensor 不拥有内存
- 确保 GE Tensor 在 ATen Tensor 使用期间有效
- GE Execute 期间 GE Tensor 生命周期由 GE 保证
- GE 管理的 NPU 内存由 GE allocator 管理，用户无需释放

---

## 六、完整工作流程

### 6.1 编译时流程

```
1. 用户定义 PyTorch 算子（TORCH_LIBRARY）
   ↓
2. Codegen 工具扫描并提取 schema
   ↓
3. 生成 GE 入图交付件代码
   - AutoGenCustomOp 类
   - REG_OP 注册
   - InferShape 函数
   ↓
4. 编译生成 libcust_opapi.so
```

### 6.2 运行时流程（NPU 零拷贝）

```
GE Execute
    ↓
1. 零拷贝包装输入（GE Tensor → ATen Tensor）
    ↓
2. 预分配 GE 输出内存
    ↓
3. 零拷贝包装输出（GE Tensor → ATen Tensor）
    ↓
4. Dispatcher 调用（PrivateUse1 key）
    ↓
5. 算子直接（写入预分配的输出）
    ↓
6. 无需拷贝，结果已在 GE 管理的内存中
```

### 6.3 Fallback 流程

```
GE Execute 失败
    ↓
返回错误
    ↓
Python 层面捕获错误
    ↓
触发 Fallback 到 eager 模式
    ↓
Python 直接调用原始 PyTorch 算子
    ↓
跳过 GE 优化，使用 eager 执行
```

---

## 七、用户使用示例

### 7.1 最小化用户代码

**用户只需提供：**
```cpp
// my_op_impl.cpp
#include <torch/extension.h>

at::Tensor my_op_npu(const at::Tensor& x, const at::Tensor& y) {
    // NPU 计算实现
    at::Tensor z = at::empty_like(x);
    // ... 计算
    return z;
}

TORCH_LIBRARY(my_ops, m) {
    m.def("my_op(Tensor x, Tensor y) -> Tensor");
}

TORCH_LIBRARY_IMPL(my_ops, PrivateUse1, m) {
    m.impl("my_op", TORCH_FN(my_ops::my_op_npu));
}
```

### 7.2 Python 端使用

```python
import torch
import torchair

# 加载自动生成的库
torch.ops.load_library("libcust_opapi.so")

# 自动注册 converter
@register_fx_node_ge_converter(torch.ops.my_ops.my_op.default)
def convert_my_ops_my_op(x, y, meta_outputs=None):
    return torchair.ge.custom_op(
        "MyAutoGenOp",
        inputs={"x": x, "y": y},
        outputs=["z"],
    )

# 直接使用
model = torch.compile(MyModel(), backend=npu_backend, fullgraph=True)
result = model(x, y)  # 自动 fallback + 零拷贝支持
```

---

## 八、优势总结

1. **降低接入门槛**：用户只需编写 PyTorch 算子，无需了解 GE 细节
2. **异常处理**：Dispatcher 调用失败时正确报错，由 Python 层面处理 fallback
3. **零拷贝优化**：NPU 场景下避免设备间拷贝，性能最优
4. **混合精度支持**：自动处理类型提升和转换
5. **Inplace 支持**：正确处理 inplace 语义和内存管理
6. **生命周期自动化**：内存管理完全自动化，避免泄漏
7. **完整 schema 支持**：支持复杂 PyTorch schema 特性

---

## 九、实施优先级

| 优先级 | 功能 | 复杂度 | 价值 |
|--------|------|--------|------|
| P0 | 基础 Codegen + Dispatcher 调用 | 中 | 高 |
| P0 | 异常处理 | 低 | 高 |
| P0 | 混合精度支持 | 中 | 高 |
| P1 | Inplace 算子支持 | 中 | 中 |
| P1 | 输入零拷贝（包装 NPU 指针） | 中 | 高 |
| P2 | 输出零拷贝（预分配输出） | 高 | 高 |
| P3 | 复杂参数类型支持 | 高 | 中 |
| P4 | 性能监控和调试 | 低 | 低 |

---

## 十、关键设计原则

1. **信任 PyTorch 的类型系统**：让 Dispatcher 处理类型提升，而非强制转换
2. **从实际输出推导**：输出类型从实际结果获取，而非假设
3. **Schema 驱动**：所有代码生成基于 schema 分析，而非硬编码
4. **异常处理**：C++ 层面正确报错，Python 层面处理 fallback
5. **最小化用户限制**：只在必要时限制用户，优先通过编译时解决
6. **零拷贝优先**：NPU 场景下优先使用零拷贝方案
