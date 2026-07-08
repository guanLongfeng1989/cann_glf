# Python EagerExecuteOp 自定义算子设计文档

## 1. 背景

当前 GE 已具备四个自定义算子样例：
- `ascendc_add_custom`：PyTorch + TorchAir + Ascend C kernel
- `triton_add_custom`：TensorFlow + Triton kernel
- `compilable_add_custom`：GE构图 + ATC离线编译 + RTC算子运行时编译
- `data_dependent_shape_custom`：unknown graph 动态执行 + 数据依赖 shape + shape buffer 回写

现有 C++ 自定义算子框架已经覆盖以下能力：

- 实现类：用户在 `custom_op.cpp` 中定义 C++ 类，按需继承 `BaseCustomOp`、`EagerExecuteOp`、`ShapeInferOp`、`CompilableOp`、`PortableOp`、`ArgsUpdater` 等接口，分别承载在线执行、shape/dtype 推导、编译、序列化/反序列化和 host args 更新能力。
- 注册：用户通过 `REGISTER_CUSTOM_OP` / `CustomOpCreatorRegister` 注册 creator，最终写入 `CustomOpFactory` / `CustomOpRegistry`，GE 运行时按 op type 创建对应自定义算子实例。
- 在线执行：RT2/V1 custom op kernel 通过 registry 获取自定义算子实例，并调用 `EagerExecuteOp::Execute(gert::EagerOpExecutionContext *)` 完成 host 侧执行和 kernel launch。
- 离线与模型加载：ATC/GE 离线编译、OM 保存和加载场景依赖 C++ 自定义算子的编译产物、creator 注册和 `PortableOp` 序列化/反序列化能力，运行环境需要能够加载对应 custom op 产物。

这些能力当前都以 C++ 交付件实现。本设计的目标是让用户可以通过 Python 编写自定义算子的交付件，类似 Python Pass 的方式。
本迭代先只打通 `EagerExecuteOp` 在线执行闭环，不改变 op proto、device kernel、C++ 自定义算子注册和离线模型保存加载的既有机制。

## 2. 目标与范围

### 2.1 目标

- 支持用户使用 Python 开发自定义算子 `EagerExecuteOp` 交付件，并为后续 `Compile`、`Serialize`、`InferShape` 能力扩展预留架构
- 复用现有 Python Pass 的 native SO、bridge SO、生命周期管理和后续版本兼容性设计
- 为现有部分 custom_op sample 提供 Python 版本

### 2.2 当前迭代范围

当前迭代只支持：

- Python API：
  - `BaseCustomOp`
  - `EagerExecuteOp`
  - `register_custom_op`
  - `EagerOpExecutionContext` borrowed view，以及其当前 C++ 对外方法的 Python 访问接口
  - `Tensor` / `Shape` / `StorageShape` / `StorageFormat` / `KernelArgs` 等 context 返回对象的最小访问能力
- Python native module：
  - 新增 `_ge_custom_op_native.so`
  - 通过 `ge.custom_op._native` 加载和 re-export
  - 封装 `EagerOpExecutionContext`、Tensor/Shape/StorageShape/StorageFormat/KernelArgs 等 Python 可见 native 类型
- C++ 能力检测与 adapter 基础设施：
  - 单一 `PythonCustomOpAdapter`
  - capability bitmask
  - `CustomOpCast<T>` 能力检测 helper
  - 当前只设置 `EagerExecuteOp` capability
- C++ bridge：
  - 独立 bridge SO，不复用 Python pass bridge SO
  - bridge 源码放在 `runtime/custom_ops`
  - bridge target 打入 `ge-executor` run 包
- 注册路径：
  - Python 自定义算子模块由上层 Python 进程提前 import
  - GE 初始化阶段读取 Python registry 并注册到 `CustomOpFactory`
- Example：
  - 新增只实现 `EagerExecuteOp` 的 Python example，优先基于 `examples/custom_op/ascendc_add_custom`

### 2.3 非目标

- `ShapeInferOp` `CompilableOp` `PortableOp` `ArgsUpdater` Python 化。
- Python 自定义算子随 OM 保存与加载。
- Python 自定义算子 bridge/native SO 的版本兼容机制。该问题与 Python pass 类似，涉及 Python 版本、pybind、libpython、artifact matrix 和 fallback codegen，后续单独设计。
- 不新增产品级环境变量或开关。
- 不封装算子定义，即 `REG_OP`、op proto、shape infer、dtype infer 仍沿用现有 C++/算子定义机制。
- 不封装 kernel 实现，Ascend C、Triton 等 device kernel 仍由用户按现有方式提供。

## 3. 用户体验设计

### 3.1 开发态

用户在上层 Python 进程中定义并注册自定义算子：

```python
from ge.custom_op import (
  EagerExecuteOp,
  register_custom_op,
  EagerOpExecutionContext,
)


@register_custom_op(op_type="AddCustom")
class AddCustom(EagerExecuteOp):
    def execute(self, ctx: EagerOpExecutionContext) -> "StatusLike":
        # 获取输入 Tensor
        input_x = ctx.get_input_tensor(0)
        input_y = ctx.get_input_tensor(1)

        # 申请输出内存
        output_z = ctx.malloc_output_tensor(0, input_x.shape, input_x.format, input_x.data_type)

        # 调用 kernel
        launch_add_custom(input_x.addr, input_y.addr, output_z.addr, input_x.size, stream=ctx.get_stream())

        return True
```

通过环境变量指定 Python 文件路径：

```bash
export ASCEND_CUSTOM_OPP_PATH=/path/to/my_custom_op.py
```

## 4. 整体架构

### 4.1 架构原则

- **对齐 Python Pass 以下相关设计**：
  - native SO：Python 侧通过 `_native.py` 按 artifact manifest 加载 `_ge_custom_op_native.so`，导出 Python 可见 native wrapper
  - bridge SO：GE 侧通过独立 `libge_python_custom_op_bridge.so` 读取 registry、注册 creator、回调 Python 对象
  - 版本兼容性机制：产物路径对齐 Python pass，使用 `python_custom_op_artifacts/<python_tag>-<platform>/manifest.json` 作为多版本扩展点
  - 生命周期管理：descriptor_key + instance_id + holder + session
  - 发现机制：bootstrap + registry + 环境变量
- Python custom op 产物与 Python pass 对齐，拆分为 `_ge_custom_op_native.so` 和 `libge_python_custom_op_bridge.so`。
- `ge_py` 包内不再复制扁平根目录 native SO，native/bridge 统一归档到版本子目录。
- 当前阶段允许 Python pass 与 Python custom op 存在少量重复实现，避免过早抽象影响接口稳定性。需求完成后统一评估是否抽取公共模块。

### 4.2 模块组织

Python 侧放入当前 `ge_py`：

```text
api/python/ge/ge/custom_op/
├── __init__.py              # 导出公共 API
├── base.py                  # BaseCustomOp, EagerExecuteOp, CompilableOp, ShapeInferOp, PortableOp
├── registry.py              # @register_custom_op 装饰器 + _CustomOpRegistry
├── _bridge.py               # C++ bridge 调用入口，创建 holder，执行 execute
├── _artifact_utils.py       # 解析 python_custom_op_artifacts 下的版本化产物 manifest
├── _native.py               # 加载并 re-export 版本匹配的 _ge_custom_op_native.so
├── _ge_custom_op_native.pyi  # native module 类型桩
├── python_custom_op_artifacts/
│   └── cp3x-linux-x86_64/
│       ├── manifest.json
│       ├── libge_python_custom_op_bridge.so
│       └── _ge_custom_op_native.so
├── CMakeLists.txt           # 构建 _ge_custom_op_native.so
└── native_bindings/
    ├── module.cc            # PYBIND11_MODULE(_ge_custom_op_native, m)
    ├── context_binding.cc   # EagerOpExecutionContext borrowed view 绑定
    ├── runtime_type_binding.cc  # Tensor/Shape/KernelArgs borrowed view 绑定
    ├── binding_common.h     # pybind 公共 include 和命名空间
    ├── binding_utils.h      # 参数校验、异常转换等公共工具
    └── bindings.h           # 各 binding 声明
```

C++ 侧放入运行时目录：

```text
runtime/custom_ops/
├── python_custom_op_adapter.h              # PythonCustomOpDescriptor、PythonCustomOpCallbacks、PythonCustomOpAdapter 声明
├── python_custom_op_adapter.cc             # adapter holder 创建/销毁、capability 校验、Execute 转发实现
├── python_custom_op_bridge_c_api.h         # bridge 独立 SO 对外 C ABI、ABI version、registrar/callback 结构定义
├── python_custom_op_bridge_loader.h        # GE 侧 loader 入口声明，如 LoadPythonCustomOps
├── python_custom_op_bridge_loader.cc       # dlopen bridge SO、dlsym C API、注册 Python custom op creator
├── python_custom_op_pybind_bridge.h        # pybind bridge 入口声明
├── python_custom_op_pybind_bridge.cc       # pybind/Python.h 相关实现，加载 native module，导入 ge.custom_op._bridge 并调用 Python 回调
└── CMakeLists.txt                          # 独立 bridge target 构建与依赖配置
```

通用 capability helper 不包含 Python 依赖，供 `graph_metadef`、`base/common`、`compiler`、`runtime` 共用：

```text
inc/graph_metadef/graph/custom_op_cast.h
```

### 4.3 核心组件

| 组件 | 位置 | 职责                                                          |
|------|------|-------------------------------------------------------------|
| `ge.custom_op.base` | `api/python/ge/ge/custom_op/base.py` | Python 用户继承的基类，本期只开放 `EagerExecuteOp`                       |
| `ge.custom_op.registry` | `api/python/ge/ge/custom_op/registry.py` | 装饰器 + 注册表 管理                                                |
| `ge.custom_op.bootstrap` | `api/python/ge/ge/custom_op/bootstrap.py` | 插件发现，语义对齐 Python pass bootstrap，环境变量使用 `ASCEND_CUSTOM_OPP_PATH` |
| `_ge_custom_op_native.so` | `api/python/ge/ge/custom_op/native_bindings` target | Python import 的 native module，提供 Context/Tensor wrapper     |
| `libge_python_custom_op_bridge.so` | `runtime/custom_ops` target | pybind bridge，解析 descriptor，执行 Python 回调                    |
| `PythonCustomOpAdapter` | `runtime/custom_ops` | C++ `BaseCustomOp` adapter，继承能力接口并按 capability 转发           |
| `CustomOpCast<T>` | `inc/graph_metadef/graph/custom_op_cast.h` | 普通 C++ op 退化为 `dynamic_cast`，Python adapter 按 capability 过滤 |
| Python custom op loader | `runtime/custom_ops` | 接入 custom op preprocess 阶段，加载 bridge 并注册 creator             |

### 4.4 注册和执行总流程

```text
用户 import Python custom op 模块
  -> @register_custom_op
  -> ge.custom_op.registry 保存 descriptor

GEInitialize
  -> GePythonRuntimeManager::EnsureReady()
  -> OpLibRegistry::PreProcessForCustomOp()
       -> 加载 C++ custom op SO / OPP
       -> 可选调用 GeLoadPythonCustomOps
       -> 校验当前进程 Python runtime 已加载并初始化
       -> LoadPythonCustomOps
       -> 扫描 python_custom_op_artifacts/<python_tag>-<platform>/manifest.json
       -> dlopen 版本匹配的 libge_python_custom_op_bridge.so
       -> 配置版本匹配的 _ge_custom_op_native.so 路径
       -> bridge 加载 ge.custom_op._ge_custom_op_native
       -> bridge 调 ge.custom_op._bridge.load_and_get_custom_op_descriptors()
       -> 注册 creator 到 CustomOpFactory
  -> 加载 op proto
  -> LoadPassPlugins
  -> GELib::Initialize
       -> CustomOpsKernelInfoStore::Initialize
       -> CustomOpFactory::GetAllRegisteredOps

运行时
  -> CustomOpRegistry::CreateOrGetCustomOp(op_type)
  -> CustomOpCast<EagerExecuteOp>(base)
  -> PythonCustomOpAdapter::Execute(ctx)
  -> Python instance.execute(ctx)
```

`LoadPythonCustomOps` 语义上归入 `OpLibRegistry::PreProcessForCustomOp` 阶段，和 `ASCEND_CUSTOM_OPP_PATH` 下 C++ custom op SO 加载共用同一个自定义算子发现入口。它必须在 `GELib::Initialize` 前执行，保证 `CustomOpsKernelInfoStore::Initialize` 能看到 Python custom op 的 op type。

由于 `OpLibRegistry::PreProcessForCustomOp` 位于 `graph_metadef/register`，该模块不能直接依赖 Python runtime 或 pybind。实现上由 `runtime/custom_ops` 导出 `GeLoadPythonCustomOps` C 符号，`PreProcessForCustomOp` 通过运行时符号查询可选调用该符号；若当前进程未加载 `ge_python_custom_op_runtime`，则跳过 Python custom op 加载。Python runtime 初始化由 GE/ATC 等入口在调用 `PreProcessForCustomOp` 前执行，loader 仅在 `ASCEND_CUSTOM_OPP_PATH` 指向 `.py` 文件，或目录下一层存在非 `_` 开头 `.py` 文件/带 `__init__.py` 的包目录时，校验当前进程已有 `Py_*` 符号且解释器已初始化；若存在 Python custom op 入口但解释器未 ready，则按初始化错误返回失败。

### 4.5 与 Python Pass 重复实现统计

当前阶段先保持 Python custom op 与 Python pass 的代码边界独立，仅复用设计语义，不直接复用 Python pass 模块。原因如下：

- `ge.passes.bootstrap` 不能被 `ge.custom_op.bootstrap` 直接 import。Python import 子模块前会先执行 `ge.passes.__init__`，当前 `ge.passes.__init__` 会引入 pattern/graph/native 相关依赖，容易在仅使用 custom op API 的场景下触发不必要的 native SO 加载。
- Python custom op 使用独立环境变量 `ASCEND_CUSTOM_OPP_PATH`，Python pass 使用 `ASCEND_GE_PY_PASS_PATH`，二者发现入口、错误提示和动态模块名前缀需要区分。
- Python custom op 后续会有独立 native SO 与 bridge SO，当前保持目录内局部实现有利于阶段二到阶段四快速演进。

已识别的重复实现如下：

| 重复点 | Python pass 位置 | Python custom op 位置 | 当前处理 | 后续评估点 |
|--------|------------------|-----------------------|----------|------------|
| 插件路径解析与模块加载 | `api/python/ge/ge/passes/bootstrap.py` | `api/python/ge/ge/custom_op/bootstrap.py` | 逻辑保持一致，环境变量和模块前缀独立 | 需求完成后评估是否抽取不依赖 `ge.passes` 包初始化的轻量公共 loader |
| descriptor 注册表骨架 | `api/python/ge/ge/passes/registry.py` | `api/python/ge/ge/custom_op/registry.py` | 保持独立，字段和唯一性约束不同 | 如 registry 生命周期、锁和字典管理继续重复，可抽通用 registry helper |
| bridge holder 生命周期 | `api/python/ge/ge/passes/_bridge.py` | `api/python/ge/ge/custom_op/_bridge.py` | 保持独立，回调类型和 native 对象不同 | 如 holder 创建/销毁/清理模式稳定，可抽 holder 管理小工具 |
| `StatusLike` 返回语义 | `api/python/ge/ge/passes/base.py` | `api/python/ge/ge/custom_op/base.py` | 保持同名语义，避免跨包依赖 | 后续若 Python 侧状态码协议统一，可迁移到公共 typing 模块 |
| 动态加载模块清理 | `api/python/ge/ge/passes/_bridge.py` | `api/python/ge/ge/custom_op/_bridge.py` | 使用不同模块名前缀分别清理 | 若公共 loader 抽取，可统一提供 unload/clear 接口 |

阶段性结论：当前不新增公共模块。待 Python custom op 阶段一到阶段四闭环完成后，再基于实际稳定接口分析是否在 `ge` 包下新增轻量公共模块承载 plugin loader、holder 管理或状态码类型，避免现在为未稳定的 custom op bridge/native 设计过早抽象。

## 5. Python API 设计

### 5.1 基类定义（base.py）

当前迭代只开放 `EagerExecuteOp`：

```python
from abc import ABC, abstractmethod
from typing import Optional, Union


StatusLike = Optional[Union[bool, int]]


class BaseCustomOp(ABC):
    pass


class EagerExecuteOp(BaseCustomOp):
    @abstractmethod
    def execute(self, ctx: "EagerOpExecutionContext") -> StatusLike:
        raise NotImplementedError
```

后续接口类可按同一模式新增：

```python
class ShapeInferOp(BaseCustomOp):
    ...


class CompilableOp(BaseCustomOp):
    ...


class PortableOp(BaseCustomOp):
    ...
```

### 5.2 Context 定义（_native.py）

`EagerOpExecutionContext` 是 C++ `gert::EagerOpExecutionContext` 的 borrowed view，由 native so 把 C++ context 包装为 Python 对象：

```python
from typing import Optional


class EagerOpExecutionContext:
  """算子执行上下文"""

  def get_input_tensor(self, index: int) -> 'Tensor':
    """获取输入Tensor"""
    pass

  def get_required_input_tensor(self, ir_index: int) -> 'Tensor':
    """按 IR 原型 index 获取 REQUIRED_INPUT Tensor"""
    pass

  def get_optional_input_tensor(self, ir_index: int) -> Optional['Tensor']:
    """按 IR 原型 index 获取 OPTIONAL_INPUT Tensor"""
    pass

  def get_dynamic_input_tensor(self, ir_index: int, relative_index: int) -> 'Tensor':
    """按 IR 原型 index 和相对 index 获取 DYNAMIC_INPUT Tensor"""
    pass

  def malloc_output_tensor(self, index: int, shape: 'StorageShape',
                           format: 'StorageFormat', dtype: 'DataType') -> 'Tensor':
    """申请输出Tensor内存"""
    pass

  def make_output_ref_input(self, output_index: int, input_index: int) -> 'Tensor':
    """指定输出 Tensor 复用输入 Tensor 内存"""
    pass

  def malloc_workspace(self, size: int) -> int:
    """申请 workspace device 内存，返回地址整数"""
    pass

  def get_output_tensor(self, index: int) -> 'Tensor':
    """获取输出 Tensor"""
    pass

  def malloc_read_only_dev_args(self, host_args: bytes) -> 'KernelArgs':
    """复制 host args 到只读 device args，并返回 KernelArgs"""
    pass

  def get_stream(self) -> 'aclrtStream':
    """获取执行流"""
    pass

  ...
```

实现上对齐 `ge.passes._native`：native 类型由 `ge.custom_op._native` 加载并导出，`base.py` 从 `_native` 引入 `EagerOpExecutionContext`、`Tensor`、`Shape`、`KernelArgs` 等类型，避免新增独立 `context.py` 占位层。

这里涉及 tensor / args 不是要新增一套独立 Tensor 或 KernelArgs API，而是因为 `EagerOpExecutionContext` 的核心 C++ 接口本身就是获取输入 `gert::Tensor`、申请输出 `gert::Tensor`、申请 workspace 和只读 device args。Python `execute` 至少需要从这些 borrowed view 中读取 device 地址、大小、shape、format、dtype，并把输出 tensor 或 args 地址传给用户 kernel launcher。因此本迭代只提供 context 方法返回对象的最小 borrowed/owned view。

Context 方法返回语义：`get_optional_input_tensor()` 将底层 C++ 返回的 `nullptr` 表示为 `None`；其他 context 方法如果底层 C++ 返回非预期 `nullptr`，Python 侧转为异常，避免把索引错误、内存申请失败或 context 异常伪装成正常空值。

`Tensor` 对应 C++ `gert::Tensor`。从 `EagerOpExecutionContext` 返回时是 borrowed view，本阶段不开放 Python
显式构造 `Tensor`。其中 `TensorPlacement` 对应 C++ `gert::TensorPlacement`，不是 `ge.graph.types.Placement`。枚举值包括
`ON_DEVICE_HBM`、`ON_HOST`、`FOLLOWING`、`ON_DEVICE_P2P`、`END`。

`Tensor` 的最小属性：

| 属性 | 说明 |
|------|------|
| `addr` | device 地址，Python 侧以整数表示 |
| `size` | tensor 字节数 |
| `shape` | origin/storage shape 完整信息，返回 `StorageShape` |
| `storage_shape` | storage shape borrowed view，返回 `Shape` |
| `origin_shape` | origin shape borrowed view |
| `format` | origin/storage format 完整信息，返回 `StorageFormat` |
| `storage_format` | storage format 的 `ge.graph.types.Format` 枚举值 |
| `origin_format` | origin format 的 `ge.graph.types.Format` 枚举值 |
| `data_type` | `ge.graph.types.DataType` 枚举值 |
| `placement` | `TensorPlacement` 枚举值 |

`KernelArgs` 的最小属性：

| 属性 | 说明 |
|------|------|
| `args_data` | device 侧 args 地址，Python 侧以整数表示 |
| `args_size` | args 字节数 |
| `placement` | `ge.graph.types.Placement` 枚举值 |

`StorageShape` 用于表示 tensor 的 origin/storage shape。本阶段不提供 Python 侧 `StorageShape` 显式构造方法；
`Tensor.shape` 返回完整 borrowed `StorageShape`，可直接作为 `malloc_output_tensor` 的 shape 入参；
`Tensor.storage_shape` / `Tensor.origin_shape` 仅返回拆开的 `Shape` view。
`Shape` 提供 `dims`、`dim_num`、`size` 属性，并提供 `get_dim(index)` 对应 C++ `gert::Shape::GetDim(index)`；
Python 侧在 `index >= dim_num` 时抛出 `ValueError`。

`StorageFormat` 用于表示 tensor 的 origin/storage format。本阶段不提供 Python 侧 `StorageFormat` 显式构造方法；
`Tensor.format` 返回完整 borrowed `StorageFormat`，可直接作为 `malloc_output_tensor` 的 format 入参；
`Tensor.storage_format` / `Tensor.origin_format` 仅返回拆开的 `Format` 枚举。

约束：

- Context 和通过 Context 返回的 Tensor、Shape、StorageShape、StorageFormat、KernelArgs 均为 borrowed view。
- 用户不得跨回调保存 Context 返回的 Tensor、Shape、StorageShape、StorageFormat、KernelArgs 对象。
- `EagerOpExecutionContext` 暴露内部 `_invalidate()`，`ge.custom_op._bridge.call_execute` 在回调结束后统一调用；Context 返回的 Tensor、Shape、StorageShape、StorageFormat、KernelArgs 不单独暴露失效入口，但共享 context 的 validity。

### 5.3 注册机制（registry.py）

Descriptor：

```python
@dataclass(frozen=True)
class CustomOpDescriptor:
    descriptor_key: str
    op_type: str
    module_name: str
    class_name: str
    interfaces: List[str]

    def to_bridge_dict(self) -> dict:
        return {
            "kind": "custom_op",
            "descriptor_key": self.descriptor_key,
            "op_type": self.op_type,
            "module_name": self.module_name,
            "class_name": self.class_name,
            "interfaces": list(self.interfaces),
        }
```

```python
@register_custom_op(op_type="AddCustom")
class MyAddOp(EagerExecuteOp):
    def execute(self, ctx):
        pass
```
装饰器实现逻辑：
1. 检查类是否继承 `BaseCustomOp`
2. 检查 `op_type` 是否为非空字符串。
3. 确定支持的接口列表（通过 `issubclass` 检查）
4. 创建 `CustomOpDescriptor`（包含 op_type、interfaces 等）
5. 注册到 `_CustomOpRegistry`

### 5.4 Bridge helper（_bridge.py）

`ge.custom_op._bridge` 提供 C++ bridge 调用的 Python 函数：

```python
def load_and_get_custom_op_descriptors() -> List[dict]:
    return get_registered_custom_op_dicts()


def create_custom_op_holder(instance_id: str, descriptor_key: str) -> bool:
    ...


def destroy_custom_op_holder(instance_id: str) -> bool:
    ...


def call_execute(instance_id: str, ctx) -> StatusLike:
    ...
```

## 6. Native 封装与 Bridge 设计

### 6.1 Native SO 分工

Python custom op 与 Python pass 保持一致，拆分为两个 native 产物：

| 产物 | 加载方 | 主要职责 |
|------|--------|----------|
| `_ge_custom_op_native.so` | Python `ge.custom_op._native` | 提供 Python 可见的 native 类型，如 `EagerOpExecutionContext`、Tensor/Shape/KernelArgs borrowed view |
| `libge_python_custom_op_bridge.so` | GE C++ loader `dlopen` | 读取 Python registry、注册 `CustomOpFactory` creator、创建 holder、回调 Python |

`_ge_custom_op_native.so` 的源码放在 `api/python/ge/ge/custom_op/native_bindings/`，与 Python pass 的 `_ge_pass_native.so` 对齐。

`libge_python_custom_op_bridge.so` 的源码放在 `runtime/custom_ops/`，随 executor 包交付。

### 6.2 Context Wrapper

`api/python/ge/ge/custom_op/native_bindings/` 负责把 C++ context 包装为 Python 对象。`EagerOpExecutionContext` 对齐 C++ 当前公开方法，并提供该 context 方法返回对象的最小访问能力。

示意：

```cpp
py::class_<BorrowedEagerOpExecutionContext>(m, "EagerOpExecutionContext")
    .def("get_input_tensor", &BorrowedEagerOpExecutionContext::GetInputTensor)
    .def("get_required_input_tensor", &BorrowedEagerOpExecutionContext::GetRequiredInputTensor)
    .def("get_optional_input_tensor", &BorrowedEagerOpExecutionContext::GetOptionalInputTensor)
    .def("get_dynamic_input_tensor", &BorrowedEagerOpExecutionContext::GetDynamicInputTensor)
    .def("malloc_output_tensor", &BorrowedEagerOpExecutionContext::MallocOutputTensor)
    .def("make_output_ref_input", &BorrowedEagerOpExecutionContext::MakeOutputRefInput)
    .def("malloc_workspace", &BorrowedEagerOpExecutionContext::MallocWorkspace)
    .def("get_output_tensor", &BorrowedEagerOpExecutionContext::GetOutputTensor)
    .def("malloc_read_only_dev_args", &BorrowedEagerOpExecutionContext::MallocReadOnlyDevArgs)
    .def("get_stream", &BorrowedEagerOpExecutionContext::GetStream)
    ...;
```

### 6.3 Adapter 与能力检测

#### 6.3.1 设计动机

现有 C++ 自定义算子以接口继承表达能力，调用点通过 `dynamic_cast` 判断某个 op 是否实现了对应能力。例如：

```cpp
auto *eager_execute_op = dynamic_cast<EagerExecuteOp *>(custom_op);
auto *shape_infer_op = dynamic_cast<ShapeInferOp *>(custom_op);
auto *portable_op = dynamic_cast<PortableOp *>(custom_op);
```

普通 C++ 自定义算子只继承自己实际实现的接口，因此 `dynamic_cast` 的结果等价于能力声明：cast 成功表示该能力可用，cast 失败表示该能力不可用。

如果 Python adapter 按 C++ 接口组合生成真实类型，长期会出现组合数量膨胀。例如 `EagerExecuteOp`、`ShapeInferOp`、`CompilableOp`、`PortableOp` 四个能力已有 15 种非空组合；未来加入 `ArgsUpdater` 后组合数变成 31。

如果改为单一 Python adapter 类型并让它继承所有规划能力接口，裸 `dynamic_cast` 会失去能力判断语义：Python 类只声明 `EagerExecuteOp`，`dynamic_cast<ShapeInferOp *>` 也会因为 C++ adapter 继承了 `ShapeInferOp` 而返回非空。因此需要在 `dynamic_cast` 前增加 capability 过滤。

本设计采用单一 adapter 类型：

- `PythonCustomOpAdapter` 继承所有可规划支持的 C++ 自定义算子能力接口。
- adapter 内部保存 capability bitmask。
- GE 内部能力检测点统一从裸 `dynamic_cast<T *>` 改为 `CustomOpCast<T>()`。普通 C++ 自定义算子仍退化为原 `dynamic_cast`；Python adapter 会先检查 bitmask，不支持则返回 `nullptr`。

#### 6.3.2 通用 capability 定义

`custom_op_cast.h` ：

能力 bitmask：
```cpp
enum class CustomOpCapability : uint32_t {
  kEagerExecute = 1U << 0,
  kCompilable = 1U << 1,
  kShapeInfer = 1U << 2,
  kPortable = 1U << 3,
  kArgsUpdater = 1U << 4,
};

using CustomOpCapabilityMask = uint32_t;

class CustomOpCapabilityProvider {
 public:
  virtual ~CustomOpCapabilityProvider() = default;
  virtual bool HasCapability(CustomOpCapability capability) const = 0;
};
```

Trait：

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

template <>
struct CustomOpCapabilityTrait<ArgsUpdater> {
  static constexpr CustomOpCapability kCapability = CustomOpCapability::kArgsUpdater;
};
```

Cast helper：

```cpp
template <typename T>
T *CustomOpCast(BaseCustomOp *op) {
  if (op == nullptr) {
    return nullptr;
  }
  auto *provider = dynamic_cast<CustomOpCapabilityProvider *>(op);
  if ((provider != nullptr) && !provider->HasCapability(CustomOpCapabilityTrait<T>::kCapability)) {
    return nullptr;
  }
  return dynamic_cast<T *>(op);
}

template <typename T>
const T *CustomOpCast(const BaseCustomOp *op) {
  if (op == nullptr) {
    return nullptr;
  }
  auto *provider = dynamic_cast<const CustomOpCapabilityProvider *>(op);
  if ((provider != nullptr) && !provider->HasCapability(CustomOpCapabilityTrait<T>::kCapability)) {
    return nullptr;
  }
  return dynamic_cast<const T *>(op);
}
```

#### 6.3.3 PythonCustomOpAdapter

`CustomOpCapabilityProvider`、`CustomOpCast<T>`、`PythonCustomOpAdapter` 都是 GE C++ 内部实现，用于承载 Python 公开 API 的运行时接入，不作为 Python 用户可见 API 暴露。

```cpp
class PythonCustomOpAdapter final
    : public EagerExecuteOp,
      public CompilableOp,
      public ShapeInferOp,
      public PortableOp,
      public ArgsUpdater,
      public CustomOpCapabilityProvider {
 public:
  explicit PythonCustomOpAdapter(PythonCustomOpDescriptor desc);
  ~PythonCustomOpAdapter() override;

  bool IsValid() const;
  bool HasCapability(CustomOpCapability capability) const override;

  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override;
  graphStatus Compile(gert::OpCompileContext *ctx) override;
  graphStatus InferShape(gert::InferShapeContext *ctx) override;
  graphStatus InferDataType(gert::InferDataTypeContext *ctx) override;
  graphStatus Serialize(std::vector<uint8_t> &buffer) override;
  graphStatus Deserialize(const std::vector<uint8_t> &buffer) override;
  graphStatus UpdateHostArgs(gert::UpdateArgsContext *ctx) override;

 private:
  graphStatus ReportUnsupported(CustomOpCapability capability, const char *method_name) const;

  PythonCustomOpDescriptor desc_;
  std::unique_ptr<PythonCustomOpHolder> holder_;
};
```

`PythonCustomOpDescriptor` 内携带 `descriptor_key`、`op_type` 和 capability bitmask。当前阶段只允许注册 `kEagerExecute` capability，非 eager capability 由 runtime registry 拒绝；`Execute` 通过 holder 回调 bridge；`Compile`、`InferShape`、`InferDataType`、`Serialize`、`Deserialize`、`UpdateHostArgs` 保留 override 是为了匹配 C++ 能力接口，但默认返回 `GRAPH_FAILED` 并记录不支持能力。正常调用路径必须先经过 `CustomOpCast<T>` capability 过滤，避免把单一 adapter 误判为支持未声明能力。

生命周期参考 Python pass 的 registry/holder 模式：

- bridge 在后续阶段按 descriptor 注册 callbacks，registry 以 `descriptor_key` 为 key 保存回调。
- `CustomOpFactory` creator 创建 `PythonCustomOpAdapter` 时同步创建 `PythonCustomOpHolder`，holder acquire registry entry 并创建 Python holder。
- adapter 析构时 holder destroy Python holder 并 release registry entry。
- registry 维护 active adapter 计数，存在 active adapter 时不允许 unregister/clear。
- adapter 单例、生命周期和并发调用语义沿用现有 `CustomOpRegistry::CreateOrGetCustomOp` 机制；Python execute 实现不应依赖跨 callback 的 borrowed context/tensor 生命周期。

#### 6.3.4 需要替换的能力检测点

需要把 GE 内部自定义算子能力检测从裸 `dynamic_cast` 替换为 `CustomOpCast`。当前识别到的主要位置：

```text
graph_metadef/graph/normal_graph/custom_op_registry.cc
graph_metadef/graph/utils/op_desc_utils_ex.cc
base/common/model/ge_root_model.cc
base/common/helper/model_custom_kernels_helper.cc
compiler/engines/custom_engine/custom_graph_optimizer.cc
runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc
runtime/v2/engine/custom/kernel/custom_op_kernel.cc
runtime/v2/graph_builder/bg_infer_shape.cc
runtime/v2/kernel/common_kernel_impl/infer_shape.h
```

替换示例：

```cpp
auto *eager_execute_op_ptr = CustomOpCast<ge::EagerExecuteOp>(custom_op_ptr);
```

普通 C++ 自定义算子没有继承 `CustomOpCapabilityProvider`，`CustomOpCast<T>` 退化为 `dynamic_cast<T *>`，因此不存在历史兼容问题。

### 6.4 Bridge C API

独立 bridge SO 对外暴露 C ABI，loader 通过 `dlsym` 获取：

```cpp
constexpr uint32_t kPythonCustomOpBridgeAbiVersion = 1U;
constexpr const char *kPythonCustomOpBridgeGetApiSymbol = "GeGetPythonCustomOpBridgeApi";

struct PythonCustomOpBridgeApi {
  uint32_t abi_version;
  Status (*set_artifact_config)(const PythonCustomOpBridgeArtifactConfig *config);
  Status (*register_custom_ops)(const PythonCustomOpRegistrar *registrar);
  void (*reset_bridge_state)();
  void (*shutdown_bridge)();
};

extern "C" __attribute__((visibility("default")))
const PythonCustomOpBridgeApi *GeGetPythonCustomOpBridgeApi();
```

registrar 由 GE 侧提供，用于 bridge 回调注册 descriptor：

```cpp
struct PythonCustomOpRegistrar {
  bool (*register_custom_op)(const PythonCustomOpDescriptor *desc,
                             const PythonCustomOpCallbacks *callbacks);
};
```

artifact config 用于把 native module 路径传给 bridge：

```cpp
struct PythonCustomOpBridgeArtifactConfig {
  const char *artifact_root;
  const char *native_module_path;  // 指向 _ge_custom_op_native.so
};
```

本迭代 callbacks 至少包含：

```cpp
struct PythonCustomOpCallbacks {
  void *(*create)(const PythonCustomOpDescriptor *desc);
  void (*destroy)(void *holder);
  graphStatus (*execute)(const void *holder, gert::EagerOpExecutionContext *ctx);
};
```

### 6.5 Loader

`python_custom_op_bridge_loader.cc` 负责：

1. 在 `ASCEND_CUSTOM_OPP_PATH` 指向 `.py` 文件，或目录下一层存在非 `_` 开头 `.py` 文件/带 `__init__.py` 的包目录时校验当前进程 Python runtime 已由入口侧初始化。
2. 扫描 `python_custom_op_artifacts/<python_tag>-<platform>/manifest.json`，筛选 Python tag、platform tag 和 bridge ABI 匹配的产物。
3. 加载 manifest 指定的 `libge_python_custom_op_bridge.so`。
4. 定位 manifest 指定的 `_ge_custom_op_native.so` 并通过 `set_artifact_config` 传给 bridge。
5. 校验 bridge ABI 版本。
6. 调用 `register_custom_ops`。
7. 将 descriptor 注册为 `CustomOpFactory` creator。
8. 加载失败时回滚 bridge 状态，不在 loader 内启动或关闭 Python 解释器；GE finalize 或进程退出阶段清理 bridge 状态。

## 7. 版本兼容性方案

Python custom op bridge/native SO 与 Python pass 一样存在 SO 版本兼容问题，包括：

- Python 版本差异。
- pybind11 ABI 差异。
- libpython 链接和符号解析差异。
- bridge/native SO 与 `ge_py` Python 代码版本匹配。
- 多 Python 版本预编译产物选择。
- fallback codegen。

当前迭代不解决上述问题，先作为非目标处理。当前实现只保证在构建和运行使用同一 Python 环境、同一 `ge_py` 包和同一 bridge/native SO 组合的场景下工作。

后续可参考 Python pass 的多版本 matrix 和 artifact selector，但 Python custom op native/bridge 是独立 SO，不直接复用 `_ge_pass_native.so` 和 `libge_python_pass_bridge.so`。

## 8. Examples 设计

### 8.1 ascendc_add_custom Python 版

本迭代只新增一个 example，基于 `examples/custom_op/ascendc_add_custom`：

- 保留 Ascend C kernel。
- 保留 op proto 和 shape infer。
- Python 实现 `EagerExecuteOp.execute`。
- 运行脚本在 GE 初始化前 import Python custom op 模块。
- 执行结果与现有 C++ `custom_op.cpp` 版本一致。

建议新增文件：

```text
examples/custom_op/ascendc_add_custom/python/custom_op.py
examples/custom_op/ascendc_add_custom/python/run_python_custom_op.py
examples/custom_op/ascendc_add_custom/python/README.md
```

## 9. 代码量估算

| 模块 | 代码量估算 | 说明 |
|------|------------|------|
| Python API | 250-400 行 | base、context、registry、bridge helper |
| Python native module | 250-400 行 | `_native.py`、`_ge_custom_op_native.so`、context/tensor binding |
| C++ bridge/loader | 450-700 行 | C API、loader、pybind bridge |
| C++ adapter/cast | 250-400 行 | `PythonCustomOpAdapter`、`CustomOpCast`、调用点替换 |
| Example | 150-250 行 | Python custom op 和运行脚本 |
| UT/ST | 600-900 行 | Python registry、C++ cast/helper、adapter、注册流程 |

## 10. 实施计划

### 阶段一：Python API 和 descriptor

- 新增 `ge.custom_op` 包。
- 实现 `BaseCustomOp`、`EagerExecuteOp`。
- 实现 `register_custom_op`。
- 实现 `get_registered_custom_op_dicts`。
- Python UT 覆盖合法注册、重复注册、非法能力声明。

### 阶段二：Python native module
[FE_TBE_图编译与执行分析.md](../../../../projects/ge/docs/ai_gen/FE_TBE_%E5%9B%BE%E7%BC%96%E8%AF%91%E4%B8%8E%E6%89%A7%E8%A1%8C%E5%88%86%E6%9E%90.md)
- 新增 `_ge_custom_op_native.so` target。
- 新增 `ge.custom_op._native` facade。
- 实现 `EagerOpExecutionContext`、Tensor/Shape/KernelArgs borrowed view binding。
- Python UT 覆盖 native module 可加载、borrowed view 基本属性可访问、回调后访问失效。

### 阶段三：C++ capability 和 adapter

- 新增 `custom_op_cast.h`。
- 实现 `CustomOpCapabilityProvider`、capability trait、`CustomOpCast<T>`。
- 实现 `PythonCustomOpAdapter`。
- 替换内部自定义算子能力检测点。
- C++ UT 覆盖普通 C++ custom op fallback 和 Python adapter capability 过滤。

### 阶段四：bridge 和初始化注册

- 新增 `libge_python_custom_op_bridge.so` target。
- 实现 bridge C API。
- 实现版本化 artifact manifest，向 bridge 传入匹配版本的 `_ge_custom_op_native.so` 路径。
- 实现 pybind bridge 和 Python holder。
- 将 `LoadPythonCustomOps` 接入 `PreProcessForCustomOp` 阶段，复用 `ASCEND_CUSTOM_OPP_PATH` 自定义算子发现入口。
- 通过 `GeLoadPythonCustomOps` 可选 C 符号从 `PreProcessForCustomOp` 内部触发 Python custom op loader，避免各 GE 初始化入口重复注册 hook。
- 确保 Python custom op 注册发生在 `GELib::Initialize` 前。

#### 阶段四入口职责边界

当前实现新增 `ge::custom_op::LoadCustomOps()` 作为统一自定义算子预处理入口。该入口位于 `runtime/custom_ops`，按顺序调用 `OpLibRegistry::GetInstance().PreProcessForCustomOp()` 和 `LoadPythonCustomOps()`，确保 C++ custom op so 加载与 Python custom op 注册都发生在 `GELib::Initialize()` 前。

`OpLibRegistry::PreProcessForCustomOp()` 仍只负责 C++/OPP 自定义算子 lib path 预处理与 so 加载，不再从 `graph_metadef/register` 通过 `mmDlsym` 反向触发 Python custom op 注册。Python custom op 的发现、注册、业务态 unload 和进程级 bridge shutdown 由 `runtime/custom_ops` 下的 loader 统一管理。

`OpLibRegistry::InitAndGetCustomOpLibPath()` 保留原有语义，只负责 C++ custom op lib path 懒初始化，不隐式触发 Python custom op 加载。各 GE/ATC/aclgrph/GeGenerator/GeExecutor 初始化入口应统一调用 `ge::custom_op::LoadCustomOps()`，避免遗漏 Python custom op 注册入口。

凡是内部调用 `ge::custom_op::LoadCustomOps()` 的入口都需要先执行 `GePythonRuntimeManager::EnsureReady()`。`GeExecutor::Initialize()` 也需要自持该前置条件，以覆盖 ACL model init callback 等只初始化 GeExecutor 的路径。`GeExecutor::FinalizeEx()` 只执行业务态 `UnloadCustomOps()`；`GeGenerator::Finalize()` 在 `GraphManager::Finalize()` 后执行 `ShutdownCustomOpsForProcess()`，释放 Python custom op bridge/runtime registry 关系；`GePythonRuntimeManager::ShutdownProcess()` 仍由 GE/ATC/aclgrph 等外层生命周期入口按顺序执行。

### 阶段五：example 和验证

- 新增 `ascendc_add_custom` Python example。
- 验证 Python `execute` 被调用。
- 对比 C++ example 输出结果。
- 验证未使用 Python custom op 时现有 C++ custom op 不受影响。

## 11. 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | Python EagerExecuteOp 注册 | 构造测试类，检查 descriptor | UT |
| 功能 | `_ge_custom_op_native.so` 加载 | import `ge.custom_op._native`，检查导出类型 | UT |
| 功能 | 非法 capability 声明 | 声明非 Eager 能力，runtime registry 拒绝注册 | UT |
| 功能 | `CustomOpCast` 普通 C++ op 兼容 | 普通 C++ op 不继承 provider，结果等同 `dynamic_cast` | UT |
| 功能 | `CustomOpCast` Python adapter capability 过滤 | 只设置 eager bit，检查 portable/compile/shape 返回空 | UT |
| 功能 | bridge 注册 creator | mock descriptor，检查 `CustomOpFactory` | UT |
| 功能 | bridge 加载 native module | 配置 `_ge_custom_op_native.so` 路径，检查 bridge import 成功 | UT |
| 功能 | adapter Execute 转发 bridge callback | mock callback，检查 holder 回调 | UT |
| 功能 | Python example | 运行 AddCustom Python 版，对比输出 | ST |
| 兼容性 | 现有 C++ custom op | 运行已有 custom op UT/ST | ST |
| 初始化顺序 | Python runtime ready 早于 custom op preprocess | 覆盖 GEInitialize、GeGenerator、aclgrph、ATC single op 等入口 | UT/ST |
| 性能 | 无 Python 解释器 no-op | GE 初始化不加载 bridge | UT/ST |

## 12. 涉及文件列表

### 12.1 新增文件

```text
api/python/ge/ge/custom_op/__init__.py
api/python/ge/ge/custom_op/base.py
api/python/ge/ge/custom_op/registry.py
api/python/ge/ge/custom_op/_bridge.py
api/python/ge/ge/custom_op/_native.py
api/python/ge/ge/custom_op/_ge_custom_op_native.pyi
api/python/ge/ge/custom_op/CMakeLists.txt
api/python/ge/ge/custom_op/native_bindings/module.cc
api/python/ge/ge/custom_op/native_bindings/context_binding.cc
api/python/ge/ge/custom_op/native_bindings/runtime_type_binding.cc
api/python/ge/ge/custom_op/native_bindings/binding_common.h
api/python/ge/ge/custom_op/native_bindings/binding_utils.h
api/python/ge/ge/custom_op/native_bindings/bindings.h

inc/graph_metadef/graph/custom_op_cast.h

runtime/custom_ops/python_custom_op_adapter.h
runtime/custom_ops/python_custom_op_adapter.cc
runtime/custom_ops/python_custom_op_bridge_c_api.h
runtime/custom_ops/python_custom_op_bridge_loader.h
runtime/custom_ops/python_custom_op_bridge_loader.cc
runtime/custom_ops/python_custom_op_pybind_bridge.h
runtime/custom_ops/python_custom_op_pybind_bridge.cc
runtime/custom_ops/CMakeLists.txt

examples/custom_op/ascendc_add_custom/python/custom_op.py
examples/custom_op/ascendc_add_custom/python/run_python_custom_op.py
examples/custom_op/ascendc_add_custom/python/README.md
```

### 12.2 修改文件

```text
api/session/client/ge_api_v2.cc
runtime/v2/CMakeLists.txt
CMakeLists.txt
cmake/package.cmake
api/python/ge/CMakeLists.txt

graph_metadef/graph/normal_graph/custom_op_registry.cc
graph_metadef/graph/utils/op_desc_utils_ex.cc
base/common/model/ge_root_model.cc
base/common/helper/model_custom_kernels_helper.cc
compiler/engines/custom_engine/custom_graph_optimizer.cc
runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc
runtime/v2/engine/custom/kernel/custom_op_kernel.cc
runtime/v2/graph_builder/bg_infer_shape.cc
runtime/v2/kernel/common_kernel_impl/infer_shape.h

examples/custom_op/ascendc_add_custom/CMakeLists.txt
examples/custom_op/ascendc_add_custom/README.md
```

### 12.3 测试文件

```text
tests/ge/ut/ge/python_custom_op/
tests/ge/ut/runtime/custom_ops/
tests/ge/ut/ge/graph_ir/ge_custom_op_factory_unittest.cc
```

## 13. 风险与约束

| 风险 | 影响 | 应对 |
|------|------|------|
| bridge/native SO 版本不匹配 | Python callback 无法加载或运行 | 当前迭代明确非目标，后续参考 Python pass 设计 |
| 漏改 `dynamic_cast` 调用点 | Python adapter 被误判支持未声明能力 | 用 `rg dynamic_cast<.*CustomOp` 检查并加 UT |
| Python callback 性能开销 | 高频小算子性能下降 | 当前能力定位为功能扩展，不作为高性能路径 |
| holder 生命周期错误 | Python 对象提前释放或悬空 | adapter 持有 holder，Context/Tensor borrowed view 回调后失效 |
| GE 初始化顺序错误 | custom engine 初始化时看不到 Python op，或 preprocess 阶段 Python runtime 未 ready | `LoadPythonCustomOps` 通过可选 C 符号接入 `PreProcessForCustomOp`，各初始化入口先执行 `GePythonRuntimeManager::EnsureReady()`，loader 只校验解释器已 ready，避免掩盖入口顺序错误 |

## 14. 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | v1 `CustomTaskInfo` 通过 `CustomOpCast<EagerExecuteOp>` 获取执行接口，普通 C++ custom op 行为保持不变。 |
| 动态 Shape | 适用 | RT2 custom op kernel 通过 `CustomOpCast<EagerExecuteOp>` 调用 Python adapter，不改变 context 输入输出语义。 |
| 动态 Shape 静态子图 | 适用 | 不新增 `LoweringGlobalData` 字段，不改变 DavinciModel 创建参数。静态子图内 custom op 仍依赖已有 registry 传递。 |
| 离线场景（atc 编译） | 不适用 | 当前不支持 `CompilableOp`、`PortableOp`、OM 保存与加载。 |
| 在线场景（框架适配） | 适用 | 目标场景是 torchair 等上层 Python 进程在 GE 初始化前注册 Python custom op。 |

## 15. 设计文档检查结果

- [x] 跨特性交叉影响：已按 `cross_feature_check.md` 覆盖静态 Shape、动态 Shape、动态 Shape 静态子图、离线 atc、在线框架适配场景。当前迭代不改变 OM 格式，不支持离线保存和加载 Python custom op。
- [x] 关键特性设计原则：已检查 `architecture.md`、`ascend-ir.md`、`compiler.md`、`runtime.md`、`engine.md`、`rt2_runtime.md`、`graph_metadef.md`、`unknown_shape_executor.md`。方案不向 `graph_metadef` 和 `base/common` 引入 Python/pybind 依赖，`CustomOpCast` 为 Python 无关 helper。

## 16. 验收标准

- Python 用户可以通过 `@register_custom_op(op_type="AddCustom")` 注册继承 `EagerExecuteOp` 的类。
- 新增 Python example 可以完成 AddCustom 端到端执行，结果与现有 C++ example 一致。
