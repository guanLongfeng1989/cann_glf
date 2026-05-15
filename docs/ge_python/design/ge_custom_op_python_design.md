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
| Python adapter 类 | C++ | 调用 Python 方法 | **新增** |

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

### 6.2 Adapter 类

每个 adapter 类继承对应的 C++ 基类，在方法中回调 Python：

```cpp
class PythonEagerExecuteOpAdapter : public EagerExecuteOp {
public:
    graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
        return bridge_->CallExecute(instance_id_, ctx);
    }
};
```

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
| **C++ Native 封装** | 680-960 | Context wrapper(~380行) + adapter类(~340行) + bridge回调(~160行) + C API(~30行) + CMake(~50行) |
| **测试代码** | 900-1200 | Python单测(~400行) + C++单测(~500行) + 集成测试(~300行) |
| **Examples** | 600-850 | 3个Python实现(~450行) + 测试脚本(~200行) + README(~200行) |
| **文档** | 2000-2700 | 设计文档(~1000行) + 开发指南(~700行) + API文档(~600行) + 迁移指导(~400行) |
| **总计** | **3680-5330 行** | **约 3.7-5.3k** |

### 9.2 纯代码估算

纯代码 ≈ 总行数 × 60-70%

| 模块 | 纯代码量 |
|------|---------|
| Python API 封装 | 300-430 行 |
| C++ Native 封装 | 410-670 行 |
| 测试 | 550-850 行 |
| Examples | 360-590 行 |
| 文档 | 1200-1900 行 |
| **总计** | **2820-4450 行** | **约 2.2-3.7k 纯代码** |

### 9.3 C++ Native 封装细分

| 组件 | 代码量 | 说明 |
|------|--------|------|
| pybind Context wrapper | 250-380 行 | 4个Context + Tensor扩展 + borrow helper |
| adapter 类 | 260-340 行 | 4个adapter（每个60-80行） |
| bridge 回调 | 120-160 行 | 4个回调（每个30-40行） |
| C API | 20-30 行 | 复用现有或扩展 |
| CMake | 30-50 行 | 新增源文件 |
| **总计** | **680-960 行** | **约 0.68-0.96k** |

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
| C++ Native 封装 | 410-670 行 | **0.5-1.3 人天** |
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
| C++ 代码量（含注释） | **0.68-0.96k**（约 700-1000 行） |
| 纯编码工作量 | **3.3-7.6 人天**（约 1 人周） |
| 实际工作量（含联调） | **11.5-14.5 人天**（约 1-1.5 人周） |
| 推荐排期 | **1 人 2 周** 或 **2 人 1 周** |

## 11. 开发计划

### 11.1 Phase 1：基础框架（第 1 周）

**目标**：搭建 Python API 框架 + C++ adapter 框架

| 任务 | 工作内容 | 工作量 |
|------|---------|--------|
| 1.1 | Python base.py + registry.py + __init__.py | 1 人天 |
| 1.2 | C++ adapter 类框架（4个空类） | 1 人天 |
| 1.3 | _ge_pass_native.so Context wrapper 框架 | 1 人天 |
| 1.4 | libge_python_pass_bridge.so 回调函数框架 | 1 人天 |
| 1.5 | Python 单测（registry + decorator） | 1 人天 |
| 1.6 | C++ 单测（adapter + holder） | 1 人天 |

**验收标准**：
- Python 端可通过 `@register_custom_op` 注册算子类
- C++ 端可通过 descriptor 创建 adapter 和 holder
- 单测通过

---

### 11.2 Phase 2：核心能力实现（第 1.5-2 周）

**目标**：完成 EagerExecuteOp + ShapeInferOp，跑通 ascendc_add_custom Python 版

| 任务 | 工作内容 | 工作量 |
|------|---------|--------|
| 2.1 | EagerOpExecutionContext wrapper 完整实现 | 2 人天 |
| 2.2 | InferShapeContext wrapper 完整实现 | 1 人天 |
| 2.3 | PythonEagerExecuteOpAdapter Execute() 实现 | 1 人天 |
| 2.4 | PythonShapeInferOpAdapter InferShape() 实现 | 1 人天 |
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
| 3.2 | PythonCompilableOpAdapter Compile() 实现 | 1 人天 |
| 3.3 | PythonPortableOpAdapter Serialize/Deserialize 实现 | 1 人天 |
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
| M1：框架搭建 | 第 1 周末 | Python 注册 + C++ adapter 创建成功，单测通过 |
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
4. **Adapter 类**：4 个 adapter 类（约 0.26-0.34k）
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
| adapter | 新增 4 个 adapter 类 | 新增 |

### 14.3 复用结论

自定义算子 Python 化应该作为 Python Pass 框架的**扩展能力**，而不是独立系统：

- 版本敏感的 bridge artifact set 完全复用
- Fallback codegen 框架完全复用
- 只需新增算子专属的 Context wrapper 和基类定义
- 基础设施层复用度预估可达 **90-95%**