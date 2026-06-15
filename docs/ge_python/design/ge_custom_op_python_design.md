# 自定义算子 Python 化设计文档

## 1. 背景

当前 GE 已具备三类自定义算子样例：
- `ascendc_add_custom`：PyTorch + TorchAir + Ascend C kernel
- `triton_add_custom`：TensorFlow + Triton kernel  
- `compilable_add_custom`：GE构图 + ATC离线编译 + RTC算子运行时编译

这些样例的交付件（custom_op.cpp）需要用 C++ 编写。本设计的目标是让用户可以通过 Python 编写自定义算子的交付件，类似 Python Pass 的方式。

## 2. 目标与范围

### 2.1 目标

- 支持用户使用 Python 开发自定义算子交付件（Execute、Compile、Serialize、InferShape 等）
- 复用现有 Python Pass 的版本兼容性机制（多版本矩阵 + fallback codegen）
- 复用现有 Python Pass 的 bridge 架构和生命周期管理
- 为现有 3 个 custom_op sample 提供 Python 版本

### 2.2 V1 范围

- 支持以下自定义算子接口：
  - `EagerExecuteOp`：算子执行接口
  - `CompilableOp`：算子编译接口
  - `ShapeInferOp`：Shape/DataType 推导接口
  - `PortableOp`：序列化/反序列化接口

- 复用 Python Pass 的发现机制：
  - 环境变量 `ASCEND_GE_PY_PASS_PATH`（主路径）
  - 后续补 `entry_points`

- 提供 3 个 Python 版 sample：
  - ascendc_add_custom Python 版
  - triton_add_custom Python 版
  - compilable_add_custom Python 版

### 2.3 非目标

- V1 不封装算子定义（REG_OP）部分，用户仍需用 C++ 或现有 proto 定义
- V1 不封装 kernel 实现（Ascend C / Triton），用户仍需用现有语言编写 kernel
- V1 不新建第二套 Python bridge，复用现有 `libge_python_pass_bridge.so`

## 3. 用户体验设计

### 3.1 开发态

用户安装 CANN 提供的 `ge_py` 后，通过继承 Python 类并使用装饰器定义自定义算子：

```python
from ge.custom_op import (
    EagerExecuteOp, 
    ShapeInferOp,
    register_custom_op,
    EagerOpExecutionContext,
    InferShapeContext,
)

@register_custom_op(op_type="AddCustom")
class MyAddOp(EagerExecuteOp, ShapeInferOp):
    def execute(self, ctx: EagerOpExecutionContext) -> bool:
        # 获取输入 Tensor
        input_x = ctx.get_input_tensor(0)
        input_y = ctx.get_input_tensor(1)
        
        # 申请输出内存
        output_z = ctx.malloc_output_tensor(0, input_x.shape, input_x.format, input_x.data_type)
        
        # 调用 kernel
        launch_add_custom(input_x.addr, input_y.addr, output_z.addr, input_x.size, stream=ctx.stream)
        
        return True
    
    def infer_shape(self, ctx: InferShapeContext) -> bool:
        # 实现 Shape 推导
        input_shape_0 = ctx.get_input_shape(0)
        input_shape_1 = ctx.get_input_shape(1)
        output_shape = ctx.get_output_shape(0)
        
        # 广播语义
        output_shape.set_shape(broadcast_shape(input_shape_0, input_shape_1))
        return True
```

通过环境变量指定 Python 文件路径：

```bash
export ASCEND_GE_PY_PASS_PATH=/path/to/my_custom_op.py
```

### 3.2 与 Python Pass 的关系

- 自定义算子和 Python Pass 共享同一套发现机制、bridge 架构和版本兼容性方案
- 用户可在同一文件中定义 Pass 和 Custom Op
- 通过 descriptor 的 `kind` 字段区分类型

## 4. 整体架构

### 4.1 架构原则

- **复用 Python Pass bridge**：不自建第二套版本敏感产物
- **复用版本兼容性机制**：多版本矩阵（cp39-cp312）+ fallback codegen
- **复用生命周期管理**：descriptor_key + instance_id + holder + session
- **复用发现机制**：bootstrap + registry + 环境变量

### 4.2 模块组织

```
api/python/ge/ge/custom_op/
├── __init__.py              # 导出公共 API
├── base.py                  # BaseCustomOp, EagerExecuteOp, CompilableOp, ShapeInferOp, PortableOp
├── context.py               # Context 对象 Python 接口定义
├── registry.py              # @register_custom_op 装饰器 + _CustomOpRegistry
├── bootstrap.py             # 复用 ge.passes.bootstrap（无需新增）
└── _bridge.py               # 扩展 custom op 回调函数
```

### 4.3 核心组件

| 组件 | 位置 | 职责 | 复用/新增 |
|------|------|------|----------|
| `_ge_pass_native.so` | Python extension | Context wrapper + Tensor 扩展 | **扩展**（新增 4 个 Context） |
| `libge_python_pass_bridge.so` | Bridge so | 回调函数 + holder 管理 | **扩展**（新增 4 个回调） |
| `ge.custom_op.base` | Python | 用户可继承的基类 | **新增** |
| `ge.custom_op.registry` | Python | 装饰器 + 注册表 | **新增** |
| `ge.passes.bootstrap` | Python | 插件发现 | **复用** |
| PythonCustomOpAdapter + CustomOpCast | C++ | 调用 Python 方法，并把 Python descriptor 的能力声明接入现有 C++ 能力检测语义 | **新增** |

### 4.4 Native 绑定策略

采用与 Python Pass 相同的"两层绑定"策略：

- **ge.graph / ge.es**：继续复用现有 ctypes/C wrapper 路线
- **Custom Op bridge/adapter**：采用 pybind11（复用现有 bridge）
- **版本发布**：复用主 wheel + cp39-cp312 native 子 wheel + fallback

## 5. Python API 设计

### 5.1 基类定义（base.py）

```python
from abc import ABC, abstractmethod

class BaseCustomOp(ABC):
    """自定义算子基类"""
    pass

class EagerExecuteOp(BaseCustomOp):
    @abstractmethod
    def execute(self, ctx: 'EagerOpExecutionContext') -> bool:
        """算子执行接口"""
        raise NotImplementedError

class CompilableOp(BaseCustomOp):
    @abstractmethod
    def compile(self, ctx: 'OpCompileContext') -> bool:
        """算子编译接口"""
        raise NotImplementedError

class ShapeInferOp(BaseCustomOp):
    @abstractmethod
    def infer_shape(self, ctx: 'InferShapeContext') -> bool:
        """Shape推导接口"""
        raise NotImplementedError
    
    @abstractmethod
    def infer_datatype(self, ctx: 'InferDataTypeContext') -> bool:
        """DataType推导接口"""
        raise NotImplementedError

class PortableOp(BaseCustomOp):
    @abstractmethod
    def serialize(self) -> bytes:
        """序列化接口"""
        raise NotImplementedError
    
    @abstractmethod
    def deserialize(self, buffer: bytes) -> bool:
        """反序列化接口"""
        raise NotImplementedError
```

### 5.2 Context 定义（context.py）

```python
class EagerOpExecutionContext:
    """算子执行上下文"""
    
    def get_input_tensor(self, index: int) -> 'Tensor':
        """获取输入Tensor"""
        pass
    
    def malloc_output_tensor(self, index: int, shape: 'Shape', 
                            format: 'Format', dtype: 'DataType') -> 'Tensor':
        """申请输出Tensor内存"""
        pass
    
    def get_stream(self) -> 'aclrtStream':
        """获取执行流"""
        pass

class InferShapeContext:
    """Shape推导上下文"""
    
    def get_input_shape(self, index: int) -> 'StorageShape':
        """获取输入Shape"""
        pass
    
    def get_output_shape(self, index: int) -> 'StorageShape':
        """获取输出Shape"""
        pass
    
    def set_output_shape(self, index: int, shape: 'StorageShape') -> None:
        """设置输出Shape"""
        pass
```

### 5.3 注册机制（registry.py）

```python
@register_custom_op(op_type="AddCustom")
class MyAddOp(EagerExecuteOp, ShapeInferOp):
    def execute(self, ctx):
        pass
    
    def infer_shape(self, ctx):
        pass
```

装饰器实现逻辑：
1. 检查类是否继承 `BaseCustomOp`
2. 确定支持的接口列表（通过 `issubclass` 检查）
3. 创建 `CustomOpDescriptor`（包含 op_type、interfaces 等）
4. 注册到 `_CustomOpRegistry`

`interfaces` 字段表示 Python 自定义算子声明支持的 C++ 能力接口，而不是 Python 方法名或类名列表。Python 侧以继承关系作为能力声明来源，保持和 C++ 自定义算子"继承某个能力接口才会被 GE 回调"的语义一致。

```python
@dataclass(frozen=True)
class CustomOpDescriptor:
    descriptor_key: str
    op_type: str
    module_name: str
    class_name: str
    interfaces: list[str]

    def to_bridge_dict(self) -> dict:
        return {
            "kind": "custom_op",
            "descriptor_key": self.descriptor_key,
            "op_type": self.op_type,
            "module_name": self.module_name,
            "class_name": self.class_name,
            "interfaces": self.interfaces,
        }

_INTERFACE_SPECS = (
    ("eager_execute", EagerExecuteOp),
    ("compilable", CompilableOp),
    ("shape_infer", ShapeInferOp),
    ("portable", PortableOp),
)

def _collect_interfaces(cls: type[BaseCustomOp]) -> list[str]:
    return [name for name, base_cls in _INTERFACE_SPECS if issubclass(cls, base_cls)]
```

示例：

```python
@register_custom_op(op_type="AddCustom")
class MyAddOp(EagerExecuteOp, ShapeInferOp):
    ...
```

生成的 descriptor 中 `interfaces = ["eager_execute", "shape_infer"]`。C++ bridge 解析该字段后转换为 capability bitmask，供 adapter 和能力检测 helper 使用。

## 6. C++ Native 封装设计

### 6.1 Context Wrapper（pybind11）

每个 Context 类通过 pybind11 封装，代码量约 40-80 行/类：

```cpp
// EagerOpExecutionContext 封装示例
py::class_<EagerOpExecutionContext>(m, "EagerOpExecutionContext")
    .def("get_input_tensor", [](EagerOpExecutionContext &ctx, int idx) {
        return ctx.GetInputTensor(idx);
    })
    .def("malloc_output_tensor", [](EagerOpExecutionContext &ctx, int idx, ...) {
        return ctx.MallocOutputTensor(idx, ...);
    })
    .def("get_stream", &EagerOpExecutionContext::GetStream);
```

### 6.2 Adapter 与能力检测

C++ 自定义算子通过 `dynamic_cast` 判断用户类是否继承了某个能力接口。Python 自定义算子如果按继承组合生成 adapter，会出现组合数量膨胀：4 个能力接口有 15 种非空组合，后续加入 `ArgsUpdater` 后会变成 31 种。V1 不按组合写 adapter 类，而是采用"单一全能力 adapter + 显式 capability 检测"。

核心原则：
- C++ RTTI 只用于识别这是一个 Python adapter，Python 算子真实能力以 descriptor 中的 `interfaces` 为准。
- `PythonCustomOpAdapter` 继承所有 V1 能力接口，内部保存 capability bitmask，并在各回调入口二次校验。后续若启用 `ArgsUpdater`，只需新增 bit、trait、回调和对应调用点替换，不引入组合 adapter 类。
- GE 内部能力检测点统一从裸 `dynamic_cast<T *>` 改为 `CustomOpCast<T>()`。普通 C++ 自定义算子仍退化为原 `dynamic_cast`；Python adapter 会先检查 bitmask，不支持则返回 `nullptr`。
- 不能只让 `PythonCustomOpAdapter` 继承所有能力接口后继续使用裸 `dynamic_cast`，否则未实现 `PortableOp` / `CompilableOp` 的 Python 算子也会被误判为支持对应能力；后续启用 `ArgsUpdater` 时同理。

能力 bitmask：

```cpp
enum class CustomOpCapability : uint32_t {
  kEagerExecute = 1U << 0,
  kCompilable = 1U << 1,
  kShapeInfer = 1U << 2,
  kPortable = 1U << 3,
  kArgsUpdater = 1U << 4,  // V1 可预留，支持该接口时启用
};

using CustomOpCapabilityMask = uint32_t;
```

统一 adapter：

```cpp
class PythonCustomOpCapabilityProvider {
 public:
  virtual ~PythonCustomOpCapabilityProvider() = default;
  virtual bool HasCapability(CustomOpCapability capability) const = 0;
};

class PythonCustomOpAdapter final
    : public EagerExecuteOp,
      public CompilableOp,
      public ShapeInferOp,
      public PortableOp,
      public PythonCustomOpCapabilityProvider {
 public:
  explicit PythonCustomOpAdapter(CustomOpCapabilityMask capabilities)
      : capabilities_(capabilities) {}

  bool HasCapability(CustomOpCapability capability) const override {
    return (capabilities_ & static_cast<uint32_t>(capability)) != 0U;
  }

  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    if (!HasCapability(CustomOpCapability::kEagerExecute)) {
      return GRAPH_FAILED;
    }
    return bridge_->CallExecute(instance_id_, ctx);
  }

  graphStatus Compile(gert::OpCompileContext *ctx) override {
    if (!HasCapability(CustomOpCapability::kCompilable)) {
      return GRAPH_FAILED;
    }
    return bridge_->CallCompile(instance_id_, ctx);
  }

  // InferShape / InferDataType / Serialize / Deserialize 同理。

 private:
  CustomOpCapabilityMask capabilities_{0U};
};
```

能力检测 helper：

```cpp
template <typename T>
struct CustomOpCapabilityTrait;

template <>
struct CustomOpCapabilityTrait<EagerExecuteOp> {
  static constexpr CustomOpCapability kCapability = CustomOpCapability::kEagerExecute;
};

template <>
struct CustomOpCapabilityTrait<CompilableOp> {
  static constexpr CustomOpCapability kCapability = CustomOpCapability::kCompilable;
};

template <>
struct CustomOpCapabilityTrait<ShapeInferOp> {
  static constexpr CustomOpCapability kCapability = CustomOpCapability::kShapeInfer;
};

template <>
struct CustomOpCapabilityTrait<PortableOp> {
  static constexpr CustomOpCapability kCapability = CustomOpCapability::kPortable;
};

template <typename T>
T *CustomOpCast(BaseCustomOp *op) {
  if (op == nullptr) {
    return nullptr;
  }
  auto *provider = dynamic_cast<PythonCustomOpCapabilityProvider *>(op);
  if ((provider != nullptr) && !provider->HasCapability(CustomOpCapabilityTrait<T>::kCapability)) {
    return nullptr;
  }
  return dynamic_cast<T *>(op);
}
```

调用点示例：

```cpp
auto *compilable_op_ptr = CustomOpCast<ge::CompilableOp>(base_custom_op_ptr);
if (compilable_op_ptr == nullptr) {
  return ge::SUCCESS;
}
```

需要统一替换的能力检测点包括 `CompilableOp`、`EagerExecuteOp`、`ShapeInferOp`、`PortableOp`，以及后续启用时的 `ArgsUpdater`。这部分修改属于内部能力检测语义收敛，不改变 C++ 自定义算子的对外继承接口。

### 6.3 Bridge 回调扩展

在现有 `python_pass_pybind_bridge.cc` 中新增回调函数：

```cpp
Status CallExecute(const PythonBridgeHolder *holder, gert::EagerOpExecutionContext *ctx) {
    py::gil_scoped_acquire gil;
    py::object result = bridge_module_.attr("call_execute")(holder->instance_id, ctx_handle);
    return result.cast<bool>() ? SUCCESS : FAILED;
}
```

## 7. 版本兼容性方案

### 7.1 复用 Python Pass 的版本兼容性机制

| 组件 | 复用程度 | 说明 |
|------|---------|------|
| 多版本矩阵 | 100% | 沿用 cp39-cp312 预编译 |
| Fallback Codegen | 90% | 共享框架，新增 Context 封装模板 |
| Bridge 架构 | 100% | 共享 `libge_python_pass_bridge.so`，通过 kind 扩展 |
| 发现机制 | 100% | 共享 `ASCEND_GE_PY_PASS_PATH` 和 bootstrap |
| 生命周期管理 | 100% | 复用 descriptor_key + instance_id + holder + session |
| GIL/锁策略 | 100% | 复用管理锁 + session 锁 + GIL 精确包围 |

### 7.2 版本敏感产物管理

**核心原则**：不自建第二套版本敏感产物

- `_ge_pass_native.so`：新增 4 个 Context wrapper，纳入现有预编译
- `libge_python_pass_bridge.so`：新增 4 个回调，纳入现有预编译
- fallback codegen：生成整套 bridge artifact set（pass + custom op）

### 7.3 环境变量策略

推荐方案：
- 保持单一环境变量 `ASCEND_GE_PY_PASS_PATH`
- Python 文件中可同时包含 pass 和 custom op 定义
- bootstrap 加载时统一发现所有 Python 插件

可选扩展（后续阶段）：
- 新增 `ASCEND_GE_CUSTOM_OP_PATH` 用于仅加载算子
- 但不建议在 V1 阶段引入

## 8. Examples 设计

### 8.1 ascendc_add_custom Python 版

**目标**：替代 `custom_op.cpp`，通过 Python 实现 Execute + InferShape

**实现要点**：
- 继承 `EagerExecuteOp` + `ShapeInferOp`
- `execute` 中调用 Ascend C kernel（kernel 仍用 .asc 文件）
- `infer_shape` 中实现广播语义

**文件**：
- `examples/custom_op/ascendc_add_custom/python/my_add_op.py`（100-150 行）
- `examples/custom_op/ascendc_add_custom/python/test_add_custom.py`（50-80 行）

### 8.2 triton_add_custom Python 版

**目标**：替代 `custom_op.cpp`，通过 Python 实现 Execute

**实现要点**：
- 继承 `EagerExecuteOp`
- `execute` 中调用 Triton kernel（kernel 仍用 .py 文件）

**文件**：
- `examples/custom_op/triton_add_custom/python/my_add_op.py`（100-150 行）
- `examples/custom_op/triton_add_custom/python/test_add_custom.py`（50-80 行）

### 8.3 compilable_add_custom Python 版

**目标**：替代 `custom_op.cpp`，通过 Python 实现 Compile + Serialize + Deserialize + Execute

**实现要点**：
- 继承 `CompilableOp` + `PortableOp` + `EagerExecuteOp` + `ShapeInferOp`
- `compile` 中通过 Python 调用 aclrtc
- `serialize` / `deserialize` 中管理多份 kernel binary

**文件**：
- `examples/custom_op/compilable_add_custom/python/my_add_op.py`（150-200 行）
- `examples/custom_op/compilable_add_custom/python/test_add_custom.py`（50-80 行）

## 9. 代码量估算

### 9.1 详细估算（含注释空行）

| 模块 | 代码量 | 说明 |
|------|---------------|------|
| **Python API 封装** | 500-620 | base.py(~100行) + context.py(~80行) + registry.py(~180行) + _bridge.py(~220行) + __init__.py(~40行) |
| **C++ Native 封装** | 720-1050 | Context wrapper(~380行) + 单一 adapter/capability helper(~260行) + dynamic_cast 检测点替换(~100行) + bridge回调(~180行) + C API/CMake(~70行) |
| **测试代码** | 900-1200 | Python单测(~400行) + C++单测(~500行) + 集成测试(~300行) |
| **Examples** | 600-850 | 3个Python实现(~450行) + 测试脚本(~200行) + README(~200行) |
| **文档** | 2000-2700 | 设计文档(~1000行) + 开发指南(~700行) + API文档(~600行) + 迁移指导(~400行) |
| **总计** | **3680-5330 行** | **约 3.7-5.3k** |

### 9.2 纯代码估算

纯代码 ≈ 总行数 × 60-70%

| 模块 | 纯代码量 |
|------|---------|
| Python API 封装 | 300-430 行 |
| C++ Native 封装 | 450-720 行 |
| 测试 | 550-850 行 |
| Examples | 360-590 行 |
| 文档 | 1200-1900 行 |
| **总计** | **2820-4450 行** | **约 2.2-3.7k 纯代码** |

### 9.3 C++ Native 封装细分

| 组件 | 代码量 | 说明 |
|------|--------|------|
| pybind Context wrapper | 250-380 行 | 4个Context + Tensor扩展 + borrow helper |
| adapter + capability helper | 180-260 行 | 单一 `PythonCustomOpAdapter` + capability bitmask + `CustomOpCast` trait |
| 能力检测点替换 | 60-120 行 | 将内部 `dynamic_cast<能力接口 *>` 收敛为 `CustomOpCast<能力接口>()` |
| bridge 回调 | 140-190 行 | 4个回调（每个30-40行）+ descriptor capability 解析 |
| C API | 20-30 行 | 复用现有或扩展 |
| CMake | 30-50 行 | 新增源文件 |
| **总计** | **720-1050 行** | **约 0.72-1.05k** |

## 10. 工作量估算

### 10.1 人天标准

| 工作类型 | 人天标准 | 说明 |
|---------|---------|------|
| 新写代码 | 500-800 行/人天 | 包含设计、编码、调试、单测 |
| 封装/适配代码 | 300-500 行/人天 | 需理解现有架构，复用模式 |
| 测试代码 | 400-600 行/人天 | 需理解业务，设计测试场景 |
| 技术文档 | 1000-1500 行/人天 | 设计文档、开发指南等 |

### 10.2 纯编码工作量

| 模块 | 纯代码量 | 工作量 |
|------|---------|--------|
| Python API 封装 | 300-430 行 | **0.4-0.9 人天** |
| C++ Native 封装 | 450-720 行 | **0.6-1.4 人天** |
| 测试 | 550-850 行 | **0.7-1.7 人天** |
| Examples | 360-590 行 | **0.5-1.2 人天** |
| 文档 | 1200-1900 行 | **1.2-2.5 人天** |
| **总计** | **2820-4450 行** | **3.3-7.6 人天** |

### 10.3 含联调/验证的实际工作量

| 模块 | 编码 | 联调/验证 | 总计 |
|------|------|---------|------|
| Python API 封装 | 0.5 人天 | 1 人天 | **1.5 人天** |
| C++ Native 封装 | 1 人天 | 1-2 人天 | **2-3 人天** |
| 测试 | 1 人天 | 2 人天 | **3 人天** |
| Examples | 1 人天 | 3-4 人天 | **4-5 人天** |
| 文档 | 2 人天 | 0 | **2 人天** |
| **总计** | **5.5 人天** | **6-9 人天** | **11.5-14.5 人天** |

### 10.4 工作量总结

| 维度 | 数值 |
|------|------|
| 总代码量（含注释空行） | **3.7-5.3k** |
| 纯代码量 | **2.2-3.7k** |
| C++ 代码量（含注释） | **0.72-1.05k**（约 720-1050 行） |
| 纯编码工作量 | **3.3-7.6 人天**（约 1 人周） |
| 实际工作量（含联调） | **11.5-14.5 人天**（约 1-1.5 人周） |
| 推荐排期 | **1 人 2 周** 或 **2 人 1 周** |

## 11. 开发计划

### 11.1 Phase 1：基础框架（第 1 周）

**目标**：搭建 Python API 框架 + C++ adapter 框架

| 任务 | 工作内容 | 工作量 |
|------|---------|--------|
| 1.1 | Python base.py + registry.py + __init__.py | 1 人天 |
| 1.2 | C++ 单一 adapter + capability bitmask + `CustomOpCast` 框架 | 1 人天 |
| 1.3 | _ge_pass_native.so Context wrapper 框架 | 1 人天 |
| 1.4 | libge_python_pass_bridge.so 回调函数框架 | 1 人天 |
| 1.5 | Python 单测（registry + decorator） | 1 人天 |
| 1.6 | C++ 单测（adapter + holder） | 1 人天 |

**验收标准**：
- Python 端可通过 `@register_custom_op` 注册算子类
- C++ 端可通过 descriptor 创建 adapter 和 holder，并按 interfaces 正确暴露能力
- 单测通过

---

### 11.2 Phase 2：核心能力实现（第 1.5-2 周）

**目标**：完成 EagerExecuteOp + ShapeInferOp，跑通 ascendc_add_custom Python 版

| 任务 | 工作内容 | 工作量 |
|------|---------|--------|
| 2.1 | EagerOpExecutionContext wrapper 完整实现 | 2 人天 |
| 2.2 | InferShapeContext wrapper 完整实现 | 1 人天 |
| 2.3 | `PythonCustomOpAdapter::Execute()` + `CustomOpCast<EagerExecuteOp>` 路径实现 | 1 人天 |
| 2.4 | `PythonCustomOpAdapter::InferShape()` + `CustomOpCast<ShapeInferOp>` 路径实现 | 1 人天 |
| 2.5 | Tensor 扩展（addr, size, format 属性） | 1 人天 |
| 2.6 | ascendc_add_custom Python 版实现 | 2 人天 |
| 2.7 | 集成测试（端到端验证） | 1 人天 |

**验收标准**：
- ascendc_add_custom Python 版可通过 TorchAir 入图执行
- Shape 推导正确
- 数值结果与 C++ 版一致

---

### 11.3 Phase 3：扩展能力实现（第 2.5-3 周）

**目标**：完成 CompilableOp + PortableOp，跑通 compilable_add_custom Python 版

| 任务 | 工作内容 | 工作量 |
|------|---------|--------|
| 3.1 | OpCompileContext wrapper 完整实现 | 1 人天 |
| 3.2 | `PythonCustomOpAdapter::Compile()` + `CustomOpCast<CompilableOp>` 路径实现 | 1 人天 |
| 3.3 | `PythonCustomOpAdapter::Serialize/Deserialize()` + `CustomOpCast<PortableOp>` 路径实现 | 1 人天 |
| 3.4 | compilable_add_custom Python 版实现 | 3 人天 |
| 3.5 | 集成测试（含 om 下沉） | 1 人天 |
| 3.6 | triton_add_custom Python 版实现 | 2 人天 |

**验收标准**：
- compilable_add_custom Python 版可完成 Compile + Serialize + om 下沉
- triton_add_custom Python 版可通过 TensorFlow 入图

---

### 11.4 Phase 4：测试、文档、交付（第 3.5-4 周）

**目标**：完善测试、文档和交付

| 任务 | 工作内容 | 工作量 |
|------|---------|--------|
| 4.1 | 版本兼容性测试（多 Python 版本 + fallback） | 2 人天 |
| 4.2 | 异常隔离测试 | 1 人天 |
| 4.3 | 设计文档 + API 文档 | 4 人天 |
| 4.4 | 开发指南 + 迁移指导 | 2 人天 |
| 4.5 | Examples README 更新 | 0.5 人天 |

**验收标准**：
- cp39-cp312 全版本通过（或 fallback 成功）
- 文档完整，用户可按文档开发
- 3 个 sample 全部通过

---

### 11.5 关键里程碑

| 里程碑 | 时间 | 验收标准 |
|--------|------|---------|
| M1：框架搭建 | 第 1 周末 | Python 注册 + C++ adapter 创建成功，capability 检测单测通过 |
| M2：Eager 能力 | 第 2 周末 | ascendc_add_custom Python 版端到端通过 |
| M3：Compile 能力 | 第 3 周末 | compilable_add_custom Python 版端到端通过（含 om 下沉） |
| M4：交付完成 | 第 4 周末 | 全版本通过 + 文档完整 + 3 个 sample 通过 |

## 12. 风险与应对

| 风险 | 影响 | 应对方案 |
|------|------|---------|
| Context 对象封装复杂度高 | 延期 1-2 天 | 优先完成 EagerOpExecutionContext，其他 Context 按需补齐 |
| Fallback codegen 模板维护困难 | 增加维护成本 | 复用现有 pass 的模板，只新增 Context 封装代码 |
| Triton sample TensorFlow 版本依赖复杂 | 测试环境搭建困难 | Triton sample 作为可选验收项，不阻塞主链路 |
| Python 性能损失较大 | 用户接受度低 | 文档明确说明性能损失，提供性能对比数据 |

## 13. 交付物清单

1. **Python 包**：`ge.custom_op` 模块（5 个文件，约 0.5-0.6k）
2. **Native 扩展**：`_ge_pass_native.so` 扩展（约 0.25-0.38k）
3. **Bridge 扩展**：`libge_python_pass_bridge.so` 扩展（约 0.12-0.16k）
4. **Adapter 与能力检测**：单一 `PythonCustomOpAdapter` + capability helper + `CustomOpCast` 调用点改造（约 0.24-0.38k）
5. **测试用例**：Python 单测 + C++ 单测 + 集成测试（约 0.9-1.2k）
6. **Examples**：3 个 Python 版 sample + README（约 0.6-0.85k）
7. **文档**：设计文档 + 开发指南 + API 文档 + 迁移指导（约 2-2.7k）
8. **版本兼容性**：复用 cp39-cp312 预编译 + fallback codegen

## 14. 与 Python Pass 的复用边界

### 14.1 可直接复用的能力（100%）

- Python 插件发现协议（bootstrap + 环境变量）
- 主 wheel + native 子 wheel + fallback codegen
- Bridge 生命周期管理（解释器初始化、GIL、卸载顺序）
- 执行期 session / holder 模型
- descriptor_key + instance_id 模型
- borrowed view + stale check 机制

### 14.2 需要扩展的能力

| 能力 | 扩展内容 | 复用程度 |
|------|---------|---------|
| `_ge_pass_native.so` | 新增 4 个 Context wrapper | 90% |
| `libge_python_pass_bridge.so` | 新增 4 个回调函数 | 95% |
| registry | 新增 custom op descriptor kind | 95% |
| adapter | 新增单一 `PythonCustomOpAdapter`、capability bitmask 和 `CustomOpCast` helper，避免按接口组合生成 adapter 类 | 新增 |

### 14.3 复用结论

自定义算子 Python 化应该作为 Python Pass 框架的**扩展能力**，而不是独立系统：

- 版本敏感的 bridge artifact set 完全复用
- Fallback codegen 框架完全复用
- 只需新增算子专属的 Context wrapper、基类定义和内部 capability 检测适配层
- 基础设施层复用度预估可达 **90-95%**

## 15. 特性交叉分析与设计检查结果

### 15.1 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 静态执行器 `CustomTaskInfo::Distribute()` 会检测 `EagerExecuteOp` 和后续 `ArgsUpdater`。Python adapter 必须通过 `CustomOpCast` 保持未实现能力返回空指针，避免未声明能力进入执行或地址刷新流程。 |
| 动态 Shape | 适用 | RT2 自定义算子 kernel 会检测 `EagerExecuteOp`，并在需要时调用 shape 推导路径。capability bitmask 不改变 kernel 时序，只收敛能力检测语义。 |
| 动态 Shape 静态子图（图拆分） | 适用 | 静态子图通过 `DavinciModelKernel` 进入 v1 `DavinciModel` 路径，能力检测规则与静态 Shape 一致；本方案不新增跨 v2 到 v1 的 KernelContext 输入，不改变拆分边界。 |
| 离线场景（atc 编译） | 适用 | `CompilableOp` 和 `PortableOp` 分别影响编译和 OM 序列化/反序列化。`CustomOpCast` 必须保证未继承 `PortableOp` 的 Python 算子不被误判为可序列化，维持现有序列化互斥约束。 |
| 在线场景（框架适配） | 适用 | TorchAir/TF Adapter 入图后的 op type 仍走 GE 自定义算子注册与工厂路径。Python descriptor 的 `interfaces` 只影响 GE 内部能力检测，不改变前端映射协议。 |

### 15.2 设计文档检查结果

- [x] 跨特性交叉影响：已按 `cross_feature_check.md` 覆盖静态 Shape、动态 Shape、动态 Shape 静态子图、离线 atc、在线框架适配场景；方案只收敛 Python adapter 能力检测，不改变图拆分边界、OM 格式和前端映射协议。
- [x] 关键特性设计原则：已检查 `graph_metadef.md`、`rt2_runtime.md`、`known_shape_runtime.md` 约束；方案遵循接口兼容、执行热路径低开销和 RT2 kernel 语义稳定要求。
