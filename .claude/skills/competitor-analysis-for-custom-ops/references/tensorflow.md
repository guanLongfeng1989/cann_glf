# TensorFlow Custom Op 详细分析

## 核心设计

**Kernel Registry + TFRT Runtime**

TensorFlow 采用 Kernel Registry + TFRT 设计，核心特点：

- **OP_DEF 定义**：C++ 定义算子 schema
- **Kernel Registration**：`REGISTER_KERNEL_BUILDER()` 注册具体实现
- **Shape Function**：`SetShapeFn()` 定义 shape 推导
- **TFRT Runtime**：新一代高性能 runtime（替代 legacy runtime）

## 接口示例（C++）

```cpp
// 1. OP_DEF 定义
REGISTER_OP("MyOp")
    .Input("x: T")
    .Attr("dim: int")
    .Output("y: T")
    .SetShapeFn([](InferenceContext* c) {
        c->set_output(0, c->input(0));
        return Status::OK();
    });

// 2. Kernel Registration
REGISTER_KERNEL_BUILDER(Name("MyOp")
                        .Device(DEVICE_GPU)
                        .TypeConstraint<float>("T"),
                        MyOpKernel);

// 3. Kernel 实现
class MyOpKernel : public OpKernel {
public:
    void Compute(OpKernelContext* context) override {
        // 实现逻辑
    }
};
```

## 设计借鉴点（GE 方案参考）

| 借鉴点 | 说明 |
|--------|------|
| ✅ **OP_DEF + Kernel 分离** | TensorFlow 的 schema 定义与 Kernel 实现分离，GE REG_OP + IMPL_OP 设计类似 |
| ✅ **SetShapeFn** | TensorFlow 的 Shape Function 机制，GE 可借鉴（类似 Meta Key） |
| ✅ **TFRT Runtime** | TensorFlow 的 TFRT 提供高性能 runtime，GE v2 runtime 可借鉴 |
| ⚠️ **C++ 约束** | TensorFlow 强制 C++ 实现，对用户门槛较高 |

## OP_DEF + Kernel 分离机制

TensorFlow 的设计模式：

```
REGISTER_OP("MyOp")          ← Schema 定义（OP_DEF）
    .Input("x: T")
    .Output("y: T")
    .SetShapeFn(...);

REGISTER_KERNEL_BUILDER()    ← Kernel 实现（分离）
    .Device(DEVICE_GPU)
    .TypeConstraint<float>("T"),
    MyOpKernel;
```

GE 类似设计：

```
REG_OP(MyOp)                 ← Schema 定义
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL());

IMPL_OP(MyOp)                ← Kernel 实现（分离）
    .InputsDataDependency({...});
```

## 关键对比维度

| 维度 | TensorFlow | GE |
|------|------------|-----|
| **注册机制** | Kernel Registry | Operator Factory |
| **Schema 定义** | C++ OP_DEF | ATen schema 解析 |
| **Shape 推导** | SetShapeFn | Meta key（复用 PyTorch） |
| **执行模式** | TFRT/CPU | Dispatcher 回调 |
| **序列化** | Bundle 打包 | OM 文件 |
| **版本兼容** | OpVersion | 待增强 |

## 适用场景

- ✅ **生产部署**：TensorFlow 专为生产部署设计
- ✅ **大规模部署**：TFRT Runtime 支持高性能
- ⚠️ **易用性**：C++ 约束，用户门槛较高
- ✅ **离线部署**：Bundle 打包支持离线部署

## 参考文献

- [TensorFlow Custom Op](https://www.tensorflow.org/guide/create_op)
- [TensorFlow TFRT Runtime](https://github.com/tensorflow/runtime)