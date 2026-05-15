# PyTorch TORCH_LIBRARY 详细分析

## 核心设计

**Dispatcher + Meta Key**

PyTorch 2.0+ 采用 Dispatcher 机制，核心特点：

- **Schema 定义**：字符串格式 `"op(Tensor x, int dim) -> Tensor"`
- **Meta Key**：编译期 shape 推导，必须实现
- **Dispatcher 调用**：运行时按 DispatchKey 路由到具体实现
- **多后端支持**：Meta / CPU / CUDA / PrivateUse1（自定义后端）

## 接口示例（Python/C++）

```python
# 1. Schema 定义
TORCH_LIBRARY(my_ops, m) {
    m.def("my_op(Tensor x, int dim) -> Tensor");
}

# 2. Meta 实现（必须）
TORCH_LIBRARY_IMPL(my_ops, Meta, m) {
    m.impl("my_op", [](const Tensor& x, int dim) {
        return at::empty_like(x);  # 形状推导
    });
}

# 3. 计算实现
TORCH_LIBRARY_IMPL(my_ops, CUDA, m) {
    m.impl("my_op", my_cuda_impl);
}

# PrivateUse1 用于自定义后端（如昇腾 NPU）
TORCH_LIBRARY_IMPL(my_ops, PrivateUse1, m) {
    m.impl("my_op", my_npu_impl);
}
```

## 设计借鉴点（GE 方案参考）

| 借鉴点 | 说明 |
|--------|------|
| ✅ **Meta Key 强制要求** | PyTorch 强制要求 Meta 实现，GE 方案已采用此设计 |
| ✅ **Dispatcher 多后端路由** | PyTorch 的 Dispatcher 可路由到不同后端，GE 借鉴 PrivateUse1 key 设计 |
| ✅ **Schema 字符串定义** | 简洁的 schema 定义方式，GE CodeGen 可解析 ATen schema |
| ⚠️ **无序列化机制** | PyTorch 运行时注册，无持久化机制，GE OM 文件需要算子序列化支持 |

## Dispatcher 机制详解

DispatchKey 路由表：

| DispatchKey | 用途 | 说明 |
|-------------|------|------|
| Meta | Shape 推导 | 编译期调用，推导输出形状 |
| CPU | CPU 实现 | CPU 后端计算 |
| CUDA | CUDA 实现 | GPU 后端计算 |
| PrivateUse1 | 自定义后端 | 用户自定义后端（如 NPU） |

## 关键对比维度

| 维度 | PyTorch | GE |
|------|---------|-----|
| **注册机制** | Dispatcher | Operator Factory + Dispatcher 回调 |
| **Schema 定义** | Python def 字符串 | ATen schema 解析 |
| **Shape 推导** | Meta key（强制） | Meta key（强制，复用 PyTorch） |
| **执行模式** | Host Dispatch | Dispatcher 回调 |
| **序列化** | 无（运行时注册） | OM 文件 |
| **版本兼容** | 无约束 | 待增强 |

## 适用场景

- ✅ **训练+推理**：PyTorch 支持训练和推理全流程
- ✅ **动态 shape**：Dispatcher 支持动态 shape 场景
- ⚠️ **离线部署**：无序列化机制，不支持离线部署

## 参考文献

- [PyTorch Custom Operators](https://pytorch.org/docs/stable/library.html)
- [PyTorch Dispatcher](https://pytorch.org/docs/stable/developer_dispatch.html)