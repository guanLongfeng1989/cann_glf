# torch注册CPU自定义算子入GE图样例

## 概述

本样例在 `ascendc_add_custom` 的基础上，将核函数实现替换为**纯 CPU 计算逻辑**，演示以下三个设计目标：

1. **目标1**：将 `ascendc_add` 的 AscendC 核函数实现改为 host CPU 逐元素循环，注册到 `PrivateUse1`（昇腾）dispatch key，使 NPU 张量可在 Python eager 模式下调用
2. **目标2**：`AddCustom` 类（GE 算子执行类）内部通过 **libtorch Dispatcher** 调用 `cpu_ops::cpu_add`，而非直接调用函数，保持与 PyTorch 算子体系的一致性
3. **目标3**：Python 测试脚本使用 `torch.compile(fullgraph=True)` + torchair NPU backend 进行**图模式**端到端验证

## 算子描述

- 算子功能：两个张量逐元素相加，数学表达式为 `z = x + y`

- 算子规格：
  <table>
  <tr><td rowspan="1" align="center">算子类型(OpType)</td><td colspan="4" align="center">AddCustom</td></tr>
  <tr><td rowspan="3" align="center">算子输入</td><td align="center">name</td><td align="center">shape</td><td align="center">data type</td><td align="center">format</td></tr>
  <tr><td align="center">x</td><td align="center">8 * 2048</td><td align="center">float32</td><td align="center">ND</td></tr>
  <tr><td align="center">y</td><td align="center">8 * 2048</td><td align="center">float32</td><td align="center">ND</td></tr>
  <tr><td rowspan="1" align="center">算子输出</td><td align="center">z</td><td align="center">8 * 2048</td><td align="center">float32</td><td align="center">ND</td></tr>
  </table>

## 关键设计点

### 1. 三个 dispatch key 注册（`cpu_add_impl.cpp`）

同一个算子 `cpu_ops::cpu_add` 注册三个 dispatch key，分别服务不同调用场景：

| dispatch key | 调用场景 | 实现逻辑 |
|---|---|---|
| `CPU` | GE `AddCustom::Execute` 在 host 侧调用 | 直接对 CPU 张量做逐元素循环计算 |
| `PrivateUse1` | Python eager 模式传入 NPU 张量时 | `.to(cpu)` → 循环计算 → `.to(npu)` |
| `Meta` | `torch.compile(fullgraph=True)` 图捕获阶段形状推导 | 返回与输入同形状的空张量 |

```cpp
// CPU key：供 Execute 在 host 侧直接调用
TORCH_LIBRARY_IMPL(cpu_ops, CPU, m) {
    m.impl("cpu_add", TORCH_FN(cpu_ops::cpu_add_cpu));
}
// PrivateUse1 key：供 Python eager 模式 NPU 张量调用
TORCH_LIBRARY_IMPL(cpu_ops, PrivateUse1, m) {
    m.impl("cpu_add", TORCH_FN(cpu_ops::cpu_add_npu));
}
// Meta key：图模式形状推导
TORCH_LIBRARY_IMPL(cpu_ops, Meta, m) {
    m.impl("cpu_add", [](const at::Tensor& x, const at::Tensor& y) {
        return at::empty_like(x);
    });
}
```

### 2. AddCustom 通过 Dispatcher 调用自定义算子（`custom_op.cpp`）

`AddCustom::Execute` 不直接调用计算函数，而是通过 `torch::Dispatcher` 在运行时查找并调用 `cpu_ops::cpu_add`，体现 libtorch 算子调度机制的使用：

```
gert::Tensor (NPU)
  │  aclrtMemcpy D2H
  ▼
CPU 缓冲 → torch::from_blob → CPU at::Tensor
  │  Dispatcher::findSchemaOrThrow("cpu_ops::cpu_add")
  │  op.call(cpu_tensor)  ← 自动 dispatch 到 CPU key
  ▼
cpu_add_cpu → cpu_add_host（循环计算）
  │  aclrtMemcpy H2D
  ▼
gert::Tensor output (NPU)
```

`Meta` key 的注册是 `fullgraph=True` 能成功捕获完整 FX 图的前提——缺少 Meta 实现时 dynamo 无法推导输出形状，会触发 graph break 并报错。

### 3. torchair converter 与图模式调用链（`add_custom_test.py`）

Python 图模式下，torchair 捕获 FX 图后，converter 将 `cpu_ops.cpu_add` FX 节点转换为 GE `AddCustom` 算子节点：

```python
@register_fx_node_ge_converter(torch.ops.cpu_ops.cpu_add.default)
def convert_cpu_ops_cpu_add(x, y, meta_outputs=None):
    return torchair.ge.custom_op("AddCustom", inputs={"x": x, "y": y}, outputs=["z"])
```

完整图模式调用链：

```
torch.compile(fullgraph=True) + torchair NPU backend
  → dynamo 捕获完整 FX 图（Meta key 提供形状推导）
  → torchair converter 生成 GE AddCustom 节点
  → GE 执行 AddCustom::Execute
  → Dispatcher(CPU key) → cpu_add_cpu → cpu_add_host
```

## 编译运行

- 安装 CANN 软件，通过[安装指导](../../../docs/build.md#2-安装软件包)正确安装 toolkit 和 ops 包，并正确配置环境变量

- 安装 PyTorch 及昇腾扩展（torch-npu、torchair）：
  参考 [Ascend Extension for PyTorch](https://gitcode.com/Ascend/pytorch)，完成 `torch`、`torch-npu`、`torchair` 的安装

- 安装前置依赖

  ```bash
  pip3 install expecttest
  ```

- 编译并运行样例

  在 `cpu_add_custom` 目录下执行：

  ```bash
  mkdir -p build && cd build
  cmake .. && make -j
  python3 ../script/add_custom_test.py
  ```

  屏幕上若显示如下内容则表示用例执行成功：

  ```
  Ran 2 tests in **s
  OK
  ```

## 生成产物

- `libcust_opapi.so`：自定义算子共享库，加载后完成 `TORCH_LIBRARY` 注册和 GE 算子注册
  路径：`${cpu_add_custom}/build/libcust_opapi.so`

## 目录结构

```
cpu_add_custom
├── cpu_add_kernel
│   ├── cpu_add_impl.cpp      // CPU 加法实现，注册 CPU / PrivateUse1 / Meta dispatch key
│   └── custom_op.cpp         // GE AddCustom 算子，通过 Dispatcher 调用 cpu_ops::cpu_add
├── script
│   └── add_custom_test.py    // 测试脚本：eager 模式 + torch.compile 图模式
├── CMakeLists.txt
└── README.md
```
