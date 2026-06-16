# Passes API 参考

本文档以 API 参考形式描述 `ge.passes` 模块的全部公共接口，内容源为 [Passes.md](./Passes.md)。每个类（或函数/装饰器/枚举）为一个章节，类的每个方法为一个小章节，每个方法下固定包含产品支持情况、功能说明、函数原型、参数说明、返回值说明、约束说明、调用示例（可选）等子章节。

## PassStage

Pass 执行阶段枚举，用于指定 Pass 在 GE 编译流程中的注册时机。

### 枚举值

| 枚举值 | 说明 |
| :----------------------------------------------------------- | :----------------------------------------------------------- |
| `BEFORE_INFER_SHAPE` | 推理形状之前 |
| `AFTER_INFER_SHAPE` | 推理形状之后 |
| `AFTER_BUILTIN_FUSION_PASS` | 内置融合 Pass 之后 |
| `AFTER_ORIGIN_GRAPH_OPTIMIZE` | 原始图优化之后 |

---

## PassContext

编译期 Pass 上下文，为 C++ 侧 `CustomPassContext` 的 Python 视图。由引擎注入到 `FusionBasePass.run(graph, context)` 中，用于查询或设置 Pass 名称、错误信息以及编译选项。

### get_pass_name

#### 产品支持情况

全量芯片支持

#### 功能说明

返回当前 Pass 名称。

#### 函数原型

```python
get_pass_name() -> str
```

#### 参数说明

无

#### 返回值说明

返回当前 Pass 名称，类型为字符串。

#### 约束说明

- 仅可在当前 `run` 调用栈（或其他引擎定义的同步回调）内使用，不要保存到 `self` 上供其他线程使用。

#### 调用示例

```python
from ge.passes import FusionBasePass, PassContext


class MyPass(FusionBasePass):
    def run(self, graph, context: PassContext):
        # 在 run() 中获取当前 Pass 名称
        name = context.get_pass_name()
        return True
```

更多用法可参考 https://gitcode.com/cann/ge/tree/master/examples/fusion_pass 。

### get_error_message

#### 产品支持情况

全量芯片支持

#### 功能说明

返回由引擎或 Pass 设置的错误信息（未设置时返回空字符串）。

#### 函数原型

```python
get_error_message() -> str
```

#### 参数说明

无

#### 返回值说明

返回错误信息字符串；未设置时返回空字符串。

#### 约束说明

- 仅可在当前 `run` 调用栈内使用。

#### 调用示例

```python
from ge.passes import FusionBasePass, PassContext


class MyPass(FusionBasePass):
    def run(self, graph, context: PassContext):
        # 在 run() 中读取错误信息
        msg = context.get_error_message()
        return True
```

更多用法可参考 https://gitcode.com/cann/ge/tree/master/examples/fusion_pass 。

### set_error_message

#### 产品支持情况

全量芯片支持

#### 功能说明

设置错误信息，供 GE 记录或上报。

#### 函数原型

```python
set_error_message(message: str) -> None
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :------- | :-------- | :---- |
| message | 输入 | 待设置的错误信息，字符串类型。 |

#### 返回值说明

无

#### 约束说明

- 仅可在当前 `run` 调用栈内使用。

#### 调用示例

```python
from ge.passes import FusionBasePass, PassContext


class MyPass(FusionBasePass):
    def run(self, graph, context: PassContext):
        # self._ok 为用户自定义的图校验方法；校验失败时设置错误信息
        if not self._ok(graph):
            context.set_error_message("my pass: invariant violated")
            return False
        return True
```

更多用法可参考 https://gitcode.com/cann/ge/tree/master/examples/fusion_pass 。

### set_pass_name

#### 产品支持情况

全量芯片支持

#### 功能说明

设置 Pass 名称。通常由引擎管理，一般无需调用。

#### 函数原型

```python
set_pass_name(name: str) -> None
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :----- | :-------- | :---- |
| name | 输入 | Pass 名称，字符串类型。 |

#### 返回值说明

无

#### 约束说明

- 通常由引擎拥有，一般无需调用。

### get_option_value

#### 产品支持情况

全量芯片支持

#### 功能说明

返回 `key` 对应的编译选项字符串值。

#### 函数原型

```python
get_option_value(key: str) -> str
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :--- | :-------- | :---- |
| key | 输入 | 编译选项键名，字符串类型。 |

#### 返回值说明

返回 `key` 对应的编译选项字符串值。

#### 约束说明

- `key` 必须存在且可读，否则抛出 `RuntimeError`。
- 仅可在当前 `run` 调用栈内使用。

#### 调用示例

```python
from ge.passes import FusionBasePass, PassContext


class MyPass(FusionBasePass):
    def run(self, graph, context: PassContext):
        # 在 run() 中读取编译选项
        opt = context.get_option_value("some.option.key")
        return True
```

更多用法可参考 https://gitcode.com/cann/ge/tree/master/examples/fusion_pass 。

---

## FusionBasePass

所有自定义融合 Pass 的基类。用户通过继承该类并实现 `run()` 方法来定义图优化 Pass。

### run

#### 产品支持情况

全量芯片支持

#### 功能说明

Pass 执行入口，由引擎在对应编译阶段调用，对计算图执行优化逻辑。

#### 函数原型

```python
run(graph: Graph, context: PassContext) -> StatusLike
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :------- | :-------- | :---- |
| graph | 输入 | 待优化的计算图对象，类型为 `ge.graph.Graph`。 |
| context | 输入 | Pass 执行上下文，类型为 `PassContext`，提供当前编译环境信息。 |

#### 返回值说明

返回 `None`、`bool` 或 `int`。返回 `None` 或真值表示执行成功，返回假值（`False` 或 `0`）表示执行失败。

#### 约束说明

- 子类必须实现该方法。

---

## PatternFusionPass

基于模式匹配的融合 Pass，继承自 `FusionBasePass`。执行引擎会调用 `patterns()`、`meet_requirements()` 和 `replacement()` 三个钩子方法，而非 `run()` 方法。

### 约束说明

- **不得重写 `run()` 方法**：如果子类中定义了 `run()` 方法，将在类定义时抛出 `TypeError`。
- 必须实现 `patterns()` 或至少一个 `@pattern` 方法，并实现 `replacement()` 方法；`meet_requirements()` 为可选实现（默认返回 `True`）。
- `@pattern` 方法不能和 `patterns()` 方法同时使用。
- 不支持 `patterns(self, inputs)` 写法；表达式式模式请使用 `@pattern` 方法。

### patterns

#### 产品支持情况

全量芯片支持

#### 功能说明

定义需要匹配的模式列表，为 legacy 显式构图入口，适合直接返回一个或多个 `Pattern` / `Graph` 对象。

#### 函数原型

```python
patterns(self) -> Iterable[PatternOrGraph]
```

#### 参数说明

无

#### 返回值说明

返回一个可迭代对象，其中每个元素为 `Pattern` 或 `Graph` 类型，表示需要匹配的子图模式。

#### 约束说明

- 不能与 `@pattern` 方法同时使用。
- 不支持 `patterns(self, inputs)` 写法。

### @pattern 方法

#### 产品支持情况

全量芯片支持

#### 功能说明

使用 Python 表达式定义一个模式。一个 `@pattern` 方法对应一个 pattern，多个 pattern 可声明多个 `@pattern` 方法。

#### 函数原型

```python
@pattern
def add_zero(self, inputs):
    return inputs[0] + 0
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :----- | :-------- | :--- |
| inputs | 输入 | 表达式式 pattern 输入集合。`inputs[i]` 表示第 `i` 个图输入；`inputs[:N]` 用于显式声明连续的多个图输入。 |

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `TensorHolder` | 返回单输出 pattern 表达式。 |
| `list[TensorHolder]` / `tuple[TensorHolder, ...]` | 返回一个多输出 pattern；该列表或元组不表示多个 pattern。 |

#### 约束说明

- `@pattern` 方法只负责声明 pattern，不接收 `match_result`。
- 多 pattern pass 通过多个 `@pattern` 方法声明，不通过一个方法返回多个 `Pattern` / `Graph`。
- `inputs` 的输入数量未知，因此不能直接迭代；多输入场景请使用 `inputs[:N]`。
- Python 层会自动创建 `GraphBuilder`、图输入、图输出，并自动 capture 已访问的 `inputs` 和 `@pattern` 返回的 pattern 输出。
- 自动 capture 顺序固定为：先按输入序号 capture 已访问的 `inputs`，再按 `return` 结构顺序 capture pattern 输出。同一个 Tensor 同时作为输入和输出时，会按这两个角色各 capture 一次。

#### 调用示例

```python
from ge.passes import PatternFusionPass, pattern


class AlgebraicPass(PatternFusionPass):
    @pattern
    def add_zero(self, inputs):
        return inputs[0] + 0

    @pattern
    def mul_one(self, inputs):
        return inputs[0] * 1

    def replacement(self, inputs):
        return inputs[0]
```

更多用法可参考 https://gitcode.com/cann/ge/tree/master/examples/fusion_pass 。

### meet_requirements

#### 产品支持情况

全量芯片支持

#### 功能说明

判断匹配结果是否满足替换条件。为可选实现，默认返回 `True`。

#### 函数原型

```python
meet_requirements(self, match_result: MatchResult) -> bool
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :---------- | :-------- | :---- |
| match_result | 输入 | 模式匹配结果，类型为 `MatchResult`，包含匹配到的节点和边信息。 |

#### 返回值说明

返回 `True` 表示满足替换条件，将执行替换；返回 `False` 表示不满足，跳过本次替换。默认返回 `True`。

### replacement

#### 产品支持情况

全量芯片支持

#### 功能说明

生成替换子图。

#### 函数原型

```python
replacement(self, match_result: MatchResult) -> Graph
```

表达式式 pattern 也可使用以下写法：

```python
def replacement(self, inputs) -> TensorHolder: ...
def replacement(self, inputs, match_result) -> TensorHolder: ...
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :---------- | :-------- | :---- |
| match_result | 输入 | 模式匹配结果，类型为 `MatchResult`，包含匹配到的节点和边信息。 |

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `Graph` | 返回替换后的子图，类型为 `ge.graph.Graph`。 |

#### 约束说明

- 表达式式 `replacement(self, inputs)` 可返回 `TensorHolder` 或非空 `TensorHolder` 列表 / 元组，Python 层会自动构造替换图；需要读取匹配详情时可增加 `match_result` 参数。

---

## PatternMatcherConfig

模式匹配器行为配置，用于控制常量值匹配、IR 属性匹配等匹配行为。通过 `PatternMatcherConfigBuilder` 构造，并在 `PatternFusionPass` 的构造函数中传入。

### is_enable_const_value_match

#### 产品支持情况

全量芯片支持

#### 功能说明

返回是否启用常量值匹配。

#### 函数原型

```python
is_enable_const_value_match() -> bool
```

#### 参数说明

无

#### 返回值说明

返回 `True` 表示已启用常量值匹配，`False` 表示未启用。

### is_enable_ir_attr_match

#### 产品支持情况

全量芯片支持

#### 功能说明

返回是否启用 IR 属性匹配。

#### 函数原型

```python
is_enable_ir_attr_match() -> bool
```

#### 参数说明

无

#### 返回值说明

返回 `True` 表示已启用 IR 属性匹配，`False` 表示未启用。

---

## PatternMatcherConfigBuilder

`PatternMatcherConfig` 的流式构造器，通过链式调用配置匹配选项后调用 `build()` 生成配置实例。

### \_\_init\_\_

#### 产品支持情况

全量芯片支持

#### 功能说明

创建一个空的构造器。

#### 函数原型

```python
__init__() -> None
```

#### 参数说明

无

#### 返回值说明

无

### enable_const_value_match

#### 产品支持情况

全量芯片支持

#### 功能说明

启用常量值匹配。

#### 函数原型

```python
enable_const_value_match() -> PatternMatcherConfigBuilder
```

#### 参数说明

无

#### 返回值说明

返回 `self`（`PatternMatcherConfigBuilder`），支持链式调用。

### enable_ir_attr_match

#### 产品支持情况

全量芯片支持

#### 功能说明

启用 IR 属性匹配。

#### 函数原型

```python
enable_ir_attr_match() -> PatternMatcherConfigBuilder
```

#### 参数说明

无

#### 返回值说明

返回 `self`（`PatternMatcherConfigBuilder`），支持链式调用。

### build

#### 产品支持情况

全量芯片支持

#### 功能说明

构造并返回 `PatternMatcherConfig` 实例。

#### 函数原型

```python
build() -> PatternMatcherConfig
```

#### 参数说明

无

#### 返回值说明

返回构造好的 `PatternMatcherConfig` 实例。

#### 约束说明

- 若 C++ 侧构建失败，将抛出 `RuntimeError`。

#### 调用示例

```python
from ge.passes import PatternFusionPass, PatternMatcherConfigBuilder


class TestPass(PatternFusionPass):
    def __init__(self):
        super().__init__(
            PatternMatcherConfigBuilder()
            .enable_const_value_match()
            .enable_ir_attr_match()
            .build()
        )
```

更多用法可参考 https://gitcode.com/cann/ge/tree/master/examples/fusion_pass 。

---

## pattern

标记 `PatternFusionPass` 的一个方法为表达式式 pattern 声明的装饰器。

#### 产品支持情况

全量芯片支持

#### 功能说明

将 `PatternFusionPass` 子类中的实例方法收集为 pattern 声明。

#### 函数原型

```python
pattern(method: Callable[..., object]) -> Callable[..., object]
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :----- | :-------- | :--- |
| method | 输入 | `PatternFusionPass` 子类中的实例方法，签名应为 `method(self, inputs)`。 |

#### 返回值说明

返回原方法对象，并在类定义阶段由 `PatternFusionPass` 收集为 pattern。

---

## DecomposePass

算子分解 Pass，继承自 `FusionBasePass`。执行引擎会对匹配到的节点调用 `meet_requirements()` 和 `replacement()` 方法，而非 `run()` 方法。

### 约束说明

- **不得重写 `run()` 方法**：如果子类中定义了 `run()` 方法，将在类定义时抛出 `TypeError`。
- 必须实现 `replacement()` 方法，`meet_requirements()` 为可选实现（默认返回 `True`）。
- 子类可定义类属性 `op_types: Optional[List[str]]`，用于指定需要分解的算子类型列表。使用 `register_decompose_pass` 装饰器时会自动设置该属性。

### meet_requirements

#### 产品支持情况

全量芯片支持

#### 功能说明

判断节点是否需要分解。为可选实现，默认返回 `True`。

#### 函数原型

```python
meet_requirements(self, node: Node) -> bool
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :---- | :-------- | :---- |
| node | 输入 | 待判断的节点，类型为 `ge.graph.Node`。 |

#### 返回值说明

返回 `True` 表示需要分解，将执行替换；返回 `False` 表示不需要分解，跳过。默认返回 `True`。

### replacement

#### 产品支持情况

全量芯片支持

#### 功能说明

生成分解子图。

#### 函数原型

```python
replacement(self, node: Node) -> Graph
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :---- | :-------- | :---- |
| node | 输入 | 待分解的节点，类型为 `ge.graph.Node`。 |

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `Graph` | 返回分解后的子图，类型为 `ge.graph.Graph`。 |

---

## register_fusion_pass

注册融合 Pass 的类装饰器，用于将 `FusionBasePass` 或 `PatternFusionPass` 子类注册到 GE 编译流程中。

#### 产品支持情况

全量芯片支持

#### 功能说明

将被装饰的 `FusionBasePass` / `PatternFusionPass` 子类注册到 Pass 注册表中。

#### 函数原型

```python
register_fusion_pass(*, name: str, stage: PassStage, kind: Optional[str] = None) -> callable
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :----- | :-------- | :---- |
| name | 输入 | Pass 名称，字符串类型，必须唯一，不可与已注册的 Pass 名称重复。 |
| stage | 输入 | Pass 执行阶段，类型为 `PassStage` 枚举。 |
| kind | 输入 | Pass 类型标识，可选参数。若不指定，当被装饰类为 `PatternFusionPass` 子类时自动设为 `"pattern_fusion"`，否则设为 `"fusion_base"`。 |

#### 返回值说明

返回类装饰器函数，被装饰的类会被注册到 Pass 注册表中，并附加 `__ge_pass_descriptor__` 属性。

---

## register_decompose_pass

注册分解 Pass 的类装饰器，用于将 `DecomposePass` 子类注册到 GE 编译流程中。

#### 产品支持情况

全量芯片支持

#### 功能说明

将被装饰的 `DecomposePass` 子类注册到 Pass 注册表中，同时将 `op_types` 设置为类的属性。

#### 函数原型

```python
register_decompose_pass(*, name: str, stage: PassStage, op_types: Iterable[str]) -> callable
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :------- | :-------- | :---- |
| name | 输入 | Pass 名称，字符串类型，必须唯一，不可与已注册的 Pass 名称重复。 |
| stage | 输入 | Pass 执行阶段，类型为 `PassStage` 枚举。 |
| op_types | 输入 | 需要分解的算子类型列表，类型为字符串的可迭代对象，不可为空，且每个元素必须为非空字符串。 |

#### 返回值说明

返回类装饰器函数，被装饰的类会被注册到 Pass 注册表中，同时将 `op_types` 设置为类的属性。

---

## create_pattern

从模式图构建原生 Pattern 对象。

#### 产品支持情况

全量芯片支持

#### 功能说明

将传入的模式图包装为原生 `Pattern` 对象，用于在目标图中匹配子图。

#### 函数原型

```python
create_pattern(graph: Graph) -> Pattern
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :---- | :-------- | :---- |
| graph | 输入 | 模式图，类型为 `ge.graph.Graph`。 |

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `Pattern` | 返回构建好的原生 `Pattern` 对象。 |

---

## Pattern

模式图包装器，用于在目标图中匹配子图。通常通过 `create_pattern` 构造。

### 约束说明

- `__init__(graph)` 会将 `graph` 从 Python 包装器中 **move** 出去并使其失效，构造完成后不要继续使用该 `Graph` 变量。
- `release()` 为 GE 桥接层内部方法，Python Pass 开发者无需直接调用。框架在 `patterns()` 返回 `Pattern` 后会自动调用 `release()` 将原生 `Pattern*` 交给 C++ 侧流水线。
- `capture_tensor` 接受 `TensorHolder` / `Node` 配合 `index`，或一个 `NodeIo` 风格对象（具备 `node` / `index` 属性），此时 `index` 参数留空（`None`）。

### \_\_init\_\_

#### 产品支持情况

全量芯片支持

#### 功能说明

从模式图构造 `Pattern` 对象。构造后原 `graph` 句柄会被失效。

#### 函数原型

```python
__init__(graph: Graph) -> None
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :---- | :-------- | :---- |
| graph | 输入 | 模式图，类型为 `ge.graph.Graph`。构造后该 `graph` 句柄会被失效。 |

#### 返回值说明

无

#### 约束说明

- 构造完成后不要继续使用该 `Graph` 变量。

### capture_tensor

#### 产品支持情况

全量芯片支持

#### 功能说明

在模式图中标记需要捕获的 Tensor。被捕获的 Tensor 会按调用顺序保存，后续可通过 `match_result.get_captured_tensor(index)` 读取。

#### 函数原型

```python
capture_tensor(source: Union[TensorHolder, Node, NodeIo], index: Optional[int] = None) -> Pattern
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :----- | :-------- | :---- |
| source | 输入 | 需要捕获的 Tensor 来源。支持 `TensorHolder`、`Node` 或 `NodeIo`。 |
| index | 输入 | 输出索引。当 `source` 为 `TensorHolder` 或 `Node` 时可指定输出索引，未指定时默认为 `0`；当 `source` 为 `NodeIo` 时不需要传入。 |

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `Pattern` | 返回当前 `Pattern`，支持链式调用。 |

#### 调用示例

```python
from ge.passes import create_pattern

# builder 为模式图构造器，add、matmul 为模式图中已构建的节点
pat = create_pattern(builder.build_and_reset([add]))
pat.capture_tensor(matmul)
pat.capture_tensor(add)
```

更多用法可参考 https://gitcode.com/cann/ge/tree/master/examples/fusion_pass 。

### get_captured_tensors

#### 产品支持情况

全量芯片支持

#### 功能说明

返回已捕获的 Tensor 列表。

#### 函数原型

```python
get_captured_tensors() -> list[NodeIo]
```

#### 参数说明

无

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `list[NodeIo]` | 以 `NodeIo`（包含 `node` 与 `index`）形式返回已捕获的 Tensor 列表。 |

### is_valid

#### 产品支持情况

全量芯片支持

#### 功能说明

判断当前对象是否仍持有未释放的原生 `Pattern`。

#### 函数原型

```python
is_valid() -> bool
```

#### 参数说明

无

#### 返回值说明

返回 `True` 表示仍持有未释放的原生 `Pattern`，`False` 表示已释放。

### release

#### 产品支持情况

全量芯片支持

#### 功能说明

释放 Python 侧所有权，并将 C++ `Pattern*` 句柄以整数形式返回。

#### 函数原型

```python
release() -> int
```

#### 参数说明

无

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `int` | 返回 C++ `Pattern*` 句柄对应的整数值。 |

#### 约束说明

- 该方法为 GE 桥接层内部使用，Python Pass 开发者无需直接调用。框架在 `patterns()` 返回 `Pattern` 后会自动调用 `release()`。
- 成功的 `release` 每个实例最多只能调用一次。
- 调用后除 `is_valid` / `release` 外的其他方法将抛出 `RuntimeError`。

---

## MatchResult

一次模式匹配的结果，为借用的 C++ 侧 `MatchResult`，其生命周期由引擎/桥接层持有。在 `PatternFusionPass.meet_requirements` 与 `replacement` 中作为入参使用。

### 约束说明

- 不要在当前 `meet_requirements` / `replacement` 调用之外保留 `MatchResult`。
- 桥接层在 `finally` 中调用 `_invalidate()` 后，后续方法调用可能失败。
- `get_captured_tensor(i)`：`i` 必须与 `capture_tensor` 的顺序一致，否则 C++ 层会失败并抛出异常。
- `_invalidate()` 仅供 GE 桥接层调用，Pass 代码中不要调用。

### get_matched_nodes

#### 产品支持情况

全量芯片支持

#### 功能说明

按 pattern 顺序返回匹配到的节点列表。

#### 函数原型

```python
get_matched_nodes() -> list[Node]
```

#### 参数说明

无

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `list[Node]` | 按 pattern 顺序返回匹配到的 `Node` 实例列表。 |

### get_captured_tensor

#### 产品支持情况

全量芯片支持

#### 功能说明

按 `capture_tensor` 顺序返回第 `capture_index` 个捕获的 Tensor。

#### 函数原型

```python
get_captured_tensor(capture_index: int) -> NodeIo
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :------------- | :-------- | :---- |
| capture_index | 输入 | 捕获序号，需与 `capture_tensor` 的调用顺序一致。 |

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `NodeIo` | 返回对应的捕获 Tensor，包含 `node` 与 `index` 属性。 |

#### 约束说明

- `capture_index` 必须与 `capture_tensor` 的顺序一致，否则 C++ 层会失败并抛出异常。

#### 调用示例

```python
# match_result 为 replacement(self, match_result) 或
# meet_requirements(self, match_result) 的入参
nodes = match_result.get_matched_nodes()
tensor0 = match_result.get_captured_tensor(0)  # NodeIo
n0, idx0 = tensor0.node, tensor0.index
```

更多用法可参考 https://gitcode.com/cann/ge/tree/master/examples/fusion_pass 。

### get_pattern_graph_name

#### 产品支持情况

全量芯片支持

#### 功能说明

返回模式图名称。

#### 函数原型

```python
get_pattern_graph_name() -> str
```

#### 参数说明

无

#### 返回值说明

返回模式图名称字符串。

### \_\_str\_\_

#### 产品支持情况

全量芯片支持

#### 功能说明

返回人类可读的调试字符串（来自 C++ `ToAscendString`）。

#### 函数原型

```python
__str__() -> str
```

#### 参数说明

无

#### 返回值说明

返回人类可读的调试字符串。

---

## NodeIo

描述一个节点输出锚点，包含 `node` 与 `index` 两个属性。在 `Pattern.capture_tensor` 中作为可选输入类型，在 `MatchResult.get_captured_tensor` 中作为返回值类型。

#### 产品支持情况

全量芯片支持

#### 功能说明

以冻结数据类形式描述一个节点输出锚点。

#### 函数原型

```python
@dataclass(frozen=True)
class NodeIo:
    node: Node
    index: int = 0
```

#### 属性说明

| 属性 | 类型 | 说明 |
| :--- | :--- | :--- |
| `node` | `Node` | 节点对象，类型为 `ge.graph.Node`。 |
| `index` | `int` | 节点输出索引，默认为 `0`。 |

---

## create_replacement

创建替换图，用于在模式融合或算子分解中提供替换子图。

#### 产品支持情况

全量芯片支持

#### 功能说明

将传入的图登记为替换图，供后续替换流程使用。

#### 函数原型

```python
create_replacement(graph: Graph) -> Graph
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :---- | :-------- | :---- |
| graph | 输入 | 替换图，类型为 `ge.graph.Graph`。 |

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `Graph` | 返回传入的替换图对象。若输入不是 `ge.graph.Graph` 类型，将抛出 `TypeError`。 |

---

## SubgraphInput

一个逻辑边界输入，表示一组主图锚点（允许多对一）。用于描述待替换子图的输入边界。

### \_\_init\_\_

#### 产品支持情况

全量芯片支持

#### 功能说明

构造 `SubgraphInput`。支持两种构造方式：构造空输入（随后通过 `add_input` 追加锚点），或从 `(node, out_index)` 可迭代对象构造。

#### 函数原型

```python
__init__() -> None
__init__(node_inputs: Iterable[tuple[Node, int]]) -> None
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :--------- | :-------- | :---- |
| node_inputs | 输入 | 可选。`(node, out_index)` 可迭代对象；每个元素必须是 2 元组，否则 C++ 层抛出 `RuntimeError`。 |

#### 返回值说明

无

#### 约束说明

- 当传入 `node_inputs` 时，每个元素必须是 2 元组，否则 C++ 层抛出 `RuntimeError`。

### add_input

#### 产品支持情况

全量芯片支持

#### 功能说明

追加一个输入锚点（节点输出索引）。

#### 函数原型

```python
add_input(node: Node, out_index: int) -> int
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :-------- | :-------- | :---- |
| node | 输入 | 主图节点，类型为 `ge.graph.Node`。 |
| out_index | 输入 | 节点输出索引。 |

#### 返回值说明

返回内部索引（`uint32` 语义）。

---

## SubgraphOutput

一个逻辑边界输出，表示单个主图节点输出锚点。

### \_\_init\_\_

#### 产品支持情况

全量芯片支持

#### 功能说明

构造 `SubgraphOutput`。支持两种构造方式：构造空输出（随后调用 `set_output` 设置），或直接绑定一个输出锚点。

#### 函数原型

```python
__init__() -> None
__init__(node: Node, out_index: int) -> None
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :-------- | :-------- | :---- |
| node | 输入 | 可选。主图节点，类型为 `ge.graph.Node`。 |
| out_index | 输入 | 可选。节点输出索引。 |

#### 返回值说明

无

### set_output

#### 产品支持情况

全量芯片支持

#### 功能说明

设置输出锚点。

#### 函数原型

```python
set_output(node: Node, out_index: int) -> int
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :-------- | :-------- | :---- |
| node | 输入 | 主图节点，类型为 `ge.graph.Node`。 |
| out_index | 输入 | 节点输出索引。 |

#### 返回值说明

返回内部状态（`uint32` 语义）。

---

## SubgraphBoundary

主图中待替换子图的输入/输出边界。传入 `add_input` / `add_output` 的索引为 **逻辑** 边界槽位，必须与替换图的输入/输出顺序对齐。

### \_\_init\_\_

#### 产品支持情况

全量芯片支持

#### 功能说明

创建一个空的边界。

#### 函数原型

```python
__init__() -> None
```

#### 参数说明

无

#### 返回值说明

无

### add_input

#### 产品支持情况

全量芯片支持

#### 功能说明

将第 `index` 个边界输入绑定到 `SubgraphInput`。

#### 函数原型

```python
add_input(index: int, input: SubgraphInput) -> int
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :----- | :-------- | :---- |
| index | 输入 | 逻辑边界槽位序号，需与替换图输入顺序对齐。 |
| input | 输入 | 边界输入，类型为 `SubgraphInput`。 |

#### 返回值说明

返回内部状态（`uint32` 语义）。

### add_output

#### 产品支持情况

全量芯片支持

#### 功能说明

将第 `index` 个边界输出绑定到 `SubgraphOutput`。

#### 函数原型

```python
add_output(index: int, output: SubgraphOutput) -> int
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :----- | :-------- | :---- |
| index | 输入 | 逻辑边界槽位序号，需与替换图输出顺序对齐。 |
| output | 输入 | 边界输出，类型为 `SubgraphOutput`。 |

#### 返回值说明

返回内部状态（`uint32` 语义）。

---

## SubgraphRewriter

在主图上执行整子图替换。

### replace

#### 产品支持情况

全量芯片支持

#### 功能说明

用 `replacement` 替换 `boundary` 描述的子图。为静态方法。

#### 函数原型

```python
@staticmethod
replace(boundary: SubgraphBoundary, replacement: Graph) -> int
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :----------- | :-------- | :---- |
| boundary | 输入 | 子图边界，类型为 `SubgraphBoundary`，描述待替换子图的输入/输出。 |
| replacement | 输入 | 替换图，类型为 `ge.graph.Graph`。 |

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `int` | 返回 C++ `Status` 的整数形式。失败时可查看日志中关于边界完整性与索引对齐的信息。 |

#### 约束说明

- `replacement` 必须是非空的图包装器；该图会在 C++ 侧被 **拷贝**，但仍需遵循 GE 对 Python `Graph` 所有权的规则。

#### 调用示例

```python
from ge.passes import SubgraphBoundary, SubgraphInput, SubgraphOutput, SubgraphRewriter

# n0、out_node 为主图中已存在的节点，replacement_graph 为已构建好的替换图
b = SubgraphBoundary()
b.add_input(0, SubgraphInput([(n0, 0), (n0, 1)]))
b.add_output(0, SubgraphOutput(out_node, 0))
ret = SubgraphRewriter.replace(b, replacement_graph)
```

更多用法可参考 https://gitcode.com/cann/ge/tree/master/examples/fusion_pass 。

---

## get_registered_passes

获取所有已注册 Pass 的描述符列表。

#### 产品支持情况

全量芯片支持

#### 功能说明

返回当前 Pass 注册表中所有已注册 Pass 的 `PassDescriptor` 对象列表。

#### 函数原型

```python
get_registered_passes() -> List[PassDescriptor]
```

#### 参数说明

无

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `List[PassDescriptor]` | 返回已注册的 `PassDescriptor` 对象列表。 |

---

## get_registered_pass_dicts

获取所有已注册 Pass 的字典表示列表。

#### 产品支持情况

全量芯片支持

#### 功能说明

返回当前 Pass 注册表中所有已注册 Pass 的字典列表。

#### 函数原型

```python
get_registered_pass_dicts() -> List[dict]
```

#### 参数说明

无

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `List[dict]` | 返回已注册 Pass 的字典列表，每个字典包含 `descriptor_key`、`pass_name`、`module_name`、`class_name`、`stage`、`kind`、`op_types` 等字段。 |

---

## get_registered_pass_by_descriptor_key

根据描述符键获取已注册的 Pass 描述符。

#### 产品支持情况

全量芯片支持

#### 功能说明

按描述符键查询并返回对应的 `PassDescriptor`。

#### 函数原型

```python
get_registered_pass_by_descriptor_key(descriptor_key: str) -> Optional[PassDescriptor]
```

#### 参数说明

| 参数名 | 输入/输出 | 说明 |
| :------------- | :-------- | :---- |
| descriptor_key | 输入 | Pass 描述符键，字符串类型，格式为 `{module_name}:{class_name}:{pass_name}`。 |

#### 返回值说明

| 类型 | 说明 |
| :--- | :--- |
| `Optional[PassDescriptor]` | 返回匹配的 `PassDescriptor` 对象；若未找到则返回 `None`。 |

---

## clear_registered_passes

清除所有已注册的 Pass。

#### 产品支持情况

全量芯片支持

#### 功能说明

清空整个 Pass 注册表。

#### 函数原型

```python
clear_registered_passes() -> None
```

#### 参数说明

无

#### 返回值说明

无

#### 约束说明

- 此操作会清空整个 Pass 注册表，清除后所有已注册的 Pass 将不再可用。
