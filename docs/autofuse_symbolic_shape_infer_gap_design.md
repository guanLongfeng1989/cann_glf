# AutoFuse Lowering 对应符号化 Shape 推导补齐设计

## 1. 目标

本文档根据以下两类 GE lowering 入口，检查
`compiler/graph/optimize/symbolic/infer_symbolic_shape/infer` 中是否存在对应的
符号化 shape 推导：

1. `lowering_impl.cpp` 当前已经注册的 109 个 GE 算子类型。
2. `autofuse_ascir_lowering_gap_analysis.md` 中计划补齐的 58 个 GE 候选入口。

目标是保证算子进入 AutoFuse lowering 前，动态 shape 能够被符号化推导。
本文档只设计 symbolic infer，不修改 lowering 和 ASCIR 实现。

## 2. 统计口径

### 2.1 Lowering 集合

当前 lowering 集合来自：

```text
compiler/graph/optimize/autofuse/autofuse/lowering/
  op_lowering_impl/lowering_impl.cpp
```

统计以下注册宏中的 GE op type：

```text
REGISTER_POINTWISE_LOWER
REGISTER_REDUCTION_LOWER
REGISTER_LOWERING_WITH_EXISTED
REGISTER_LOWERING
```

待补 lowering 集合采用
`docs/autofuse_ascir_lowering_gap_analysis.md` 中的 58 个主入口名称，不展开
`Floor2Int/Round2Int/Trunc2Int` 等尚未确认的别名。

### 2.2 Symbolic infer 集合

符号化推导支持范围按以下注册项统计：

```cpp
IMPL_OP_INFER_SYMBOL_SHAPE_INNER(OpType).InferSymbolShape(Func);
```

只存在同名 `.cc` 文件、普通 host InferShape 或测试构图接口，不视为已经支持
symbolic infer。

### 2.3 统计结果

| 范围 | GE 类型数 | 已有 symbolic infer | 缺失 |
|---|---:|---:|---:|
| 当前已经注册的 lowering | 109 | 107 | 2 |
| 计划补齐的 lowering 候选入口 | 58 | 9 | 49 |
| 合并后的目标范围 | 167 | 116 | **51** |

当前 109 个 lowering 中只缺：

```text
BatchMatMul
MatMulV3
```

58 个待补入口中已经存在 symbolic infer 的 9 个算子为：

```text
Ceil Cos Round Sin FloorMod
ReduceAny ReduceAnyD ReduceAll ReduceAllD
```

这些已有推导不需要重复实现，但应在新增 lowering 后补充端到端回归。

## 3. GE 入口确认状态

符号化推导注册的是 GE op type，不是 ASCIR 原语。不能因为 ASCIR 中存在
`AiryAi`，就直接假设输入图中的 GE 类型也叫 `AiryAi`。

### 3.1 可以按当前仓库接口实施：30 个

以下包含当前 lowering 已支持但缺 symbolic 的 2 个入口，以及测试 proto 或
测试构图接口中已有明确入口的 28 个待补 lowering：

```text
BatchMatMul MatMulV3

Acos Acosh Asin Asinh Atan Atan2 Atanh
BitwiseOr BitwiseXor Cosh Digamma Erfc Erfinv Expm1 Floor
FusedMulAdd Invert LeftShift Lgamma RightShift
Sinh Tan Trunc TruncateDiv TruncateMod

Mod ArgMaxD ArgMaxV2
```

测试桩只能证明当前测试环境可以构造这些类型。实际提交前仍要用生产 ops
proto 和 host InferShape 核对输入、属性顺序及 shape 语义。

### 3.2 需要先确认正式 GE 入口：21 个

当前仓库没有找到明确的正式 GE proto，或上一份 lowering 文档已标记入口名
待确认：

```text
ArgMax Fmod

AiryAi Ceil2Int CopySign Erfcx Exp2 FloorToInt Hypot
LaguerrePolynomialL LegendrePolynomialP Log10 Log2 LogicalXor
ModifiedBesselI0 ModifiedBesselI1 ModifiedBesselK0 ModifiedBesselK1
RoundToInt TruncToInt Xor
```

这些算子的 shape 方案可以预先设计，但只有在生产图中的 `Node::GetType()`、
正式 `REG_OP` 和 host InferShape 三者确认后才能注册。若真实入口名称不同，
symbolic infer 必须注册真实 GE 类型。

## 4. 缺失的 51 个推导分类

### 4.1 当前 lowering 已支持但缺 symbolic：2 个

| GE 算子 | 推导方式 | 计划修改 |
|---|---|---|
| `BatchMatMul` | 复用 `InferShape4BatchMatMulV2` | 在 `matmul_ops.cc` 增加同函数注册 |
| `MatMulV3` | 复用 `InferShape4MatMul` | 在 `matmul_ops.cc` 增加同函数注册 |

`BatchMatMul` 的前两个属性为 `adj_x1/adj_x2`，与现有
`BatchMatMulV2/V3` 推导读取顺序一致。

`MatMulV3` 的前两个属性为 `transpose_x1/transpose_x2`，与现有
`MatMul/MatMulV2` 推导读取顺序一致。`bias`、`offset_w`、`offset_x` 和
`enable_hf32` 不改变矩阵乘输出 shape。

建议注册：

```cpp
IMPL_OP_INFER_SYMBOL_SHAPE_INNER(BatchMatMul)
    .InferSymbolShape(InferShape4BatchMatMulV2);
IMPL_OP_INFER_SYMBOL_SHAPE_INNER(MatMulV3)
    .InferSymbolShape(InferShape4MatMul);
```

### 4.2 输出 shape 等于输入 0：30 个

| 类别 | 算子 |
|---|---|
| 普通一元 | `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan`, `Atanh`, `Cosh`, `Digamma`, `Erfc`, `Erfinv`, `Expm1`, `Floor`, `Invert`, `Lgamma`, `Sinh`, `Tan`, `Trunc` |
| 待确认的一元特殊函数 | `AiryAi`, `Erfcx`, `Exp2`, `Log10`, `Log2`, `ModifiedBesselI0`, `ModifiedBesselI1`, `ModifiedBesselK0`, `ModifiedBesselK1` |
| 输入输出 dtype 不同但 shape 相同 | `Ceil2Int`, `FloorToInt`, `RoundToInt`, `TruncToInt` |

统一公式：

```text
output_shape = input0_shape
```

dtype 转换不会改变 shape，因此 `Ceil2Int/FloorToInt/RoundToInt/TruncToInt`
仍可以复用 `elewise.cc` 中的 `InferShape4ElementWise`。

建议在 `elewise.cc` 中增加注册，不为每个算子复制一份函数。`Round` 的
`decimals` 等计算属性不影响 shape，也不需要进入 symbolic 公式。

### 4.3 二输入广播：13 个

```text
Atan2 BitwiseOr BitwiseXor
LeftShift RightShift
TruncateDiv TruncateMod Mod
Fmod CopySign Hypot LogicalXor Xor
```

统一公式：

```text
output_shape = Broadcast(input0_shape, input1_shape)
```

建议复用 `broadcast.cc` 中的 `InferShape4BroadcastCommon`。符号维不确定时，
继续由 `SymbolicInferUtil::Broadcast` 生成相等或等于 1 的 guard；确定不满足
广播规则时返回失败。

取模方式、移位方向、输出 dtype 以及 `Atan2` 的输入数值顺序不影响 shape
公式，但仍由 lowering 和 ASCIR dtype 推导负责语义校验。

### 4.4 三输入广播：1 个

`FusedMulAdd` 的测试 proto 明确声明三个输入支持广播：

```text
output_shape = Broadcast(x1_shape, x2_shape, x3_shape)
```

不能复用当前 `FusedMulAddN` 的 symbolic infer。当前 `FusedMulAddN` 直接令
输出 shape 等于输入 0，而 `FusedMulAdd` 必须计算三输入共同广播 shape。

建议在 `broadcast.cc` 中新增固定三输入 helper，内部一次调用：

```cpp
SymbolicInferUtil::Broadcast(
    {x1_shape->GetDims(), x2_shape->GetDims(), x3_shape->GetDims()},
    out_shape->MutableDims());
```

### 4.5 输出跟随 x、辅助输入不广播：2 个

```text
LaguerrePolynomialL
LegendrePolynomialP
```

ASCIR 实现只使用 `n[0]` 作为整个 `x` Tensor 的阶数，因此 symbolic shape
规则是：

```text
output_shape = x_shape
```

不能对 `x` 和 `n` 做二元广播。建议增加专用函数
`InferShapeLikeInput0WithScalarOrder`：

1. 读取输入 0 的 symbolic shape 并复制到输出。
2. 校验输入 1 的 rank 为 0，或 rank 为 1 且长度为 1。
3. `n` 的数值不影响 shape，不声明数据依赖。

是否允许 rank 0、`[1]` 或两者都允许，最终必须与正式 host InferShape
一致。ASCIR codegen 当前拒绝 Scalar 节点是 lowering/ASCIR 输入表达方式
限制，不应直接替代 GE shape 语义。

### 4.6 ArgMax：3 个

```text
ArgMax
ArgMaxD
ArgMaxV2
```

三者都输出去掉归约轴后的 shape，当前候选 lowering 不支持 `keep_dims`：

```text
axis = NormalizeAxis(dimension, rank(x))
output_shape = x_shape 删除 axis 对应维
```

#### ArgMaxD

- 输入：`x`
- 属性 0：`dimension`
- 属性 1：`dtype`，不影响 shape
- `dimension` 必须满足 `-rank <= dimension < rank`

可直接构造单轴数组并复用：

```cpp
SymbolicInferUtil::ReduceDimsWithoutKeepDims(
    x_shape, std::vector<int64_t>{dimension}, 1, out_shape);
```

#### ArgMaxV2

- 输入 0：`x`
- 输入 1：`dimension`
- 属性 0：`dtype`，不影响 shape
- `dimension` 必须是包含一个 `INT32` 或 `INT64` 常量值的 scalar/[1] Tensor

实现需要：

```text
GetInputSymbolTensor(1)
GetConstInt(...)
ReduceDimsWithoutKeepDims(...)
```

还必须在正式 op implementation 和测试桩中声明：

```cpp
IMPL_OP(ArgMaxV2).InputsDataDependency({1});
```

否则图级 symbolic inference 不会把 dimension 的符号值放入 context。

#### ArgMax

当前仓库没有找到 `REG_OP(ArgMax)` 或对应测试构图入口，不能确定 dimension
来自属性还是输入。确认正式 proto 后：

- 属性形式复用 `ArgMaxD`。
- Tensor 输入形式复用 `ArgMaxV2`，并声明对应输入的数据依赖。

建议新增 `infer/arg_max.cc`，不要直接复用
`arg_max_with_value.cc` 的现有函数。后者读取 `dimension/keep_dims` 两个属性并
写两个输出，与单输出 `ArgMaxD/V2` 的 IR 契约不同。

## 5. 源码修改设计

| 文件 | 修改内容 |
|---|---|
| `infer/elewise.cc` | 注册 30 个 input0 同 shape 算子 |
| `infer/broadcast.cc` | 注册 13 个二输入广播算子，新增并注册 `FusedMulAdd` 三输入广播 |
| `infer/matmul_ops.cc` | 注册 `BatchMatMul` 和 `MatMulV3` |
| `infer/arg_max.cc` | 新增 `ArgMaxD/V2` 推导；`ArgMax` 待正式 proto 确认 |
| `infer/elewise.cc` 或独立特殊函数文件 | 增加两个多项式的 input0 shape 复制和 order shape 校验 |
| 测试 op implementation | 为 `ArgMaxV2` 增加输入 1 数据依赖；补齐新增测试类型所需 IR 定义 |

不建议为每个数学函数创建独立 `.cc`。shape 语义相同的算子应共享同一推导
函数，注册名负责区分 GE 算子类型。

## 6. 返回值和约束策略

| 场景 | 返回值 |
|---|---|
| 输入 symbolic shape 尚不可取得 | `UNSUPPORTED` |
| ArgMaxV2 dimension 不是常量 | `UNSUPPORTED` |
| axis 越界、order shape 非法、确定的广播冲突 | `PARAM_INVALID` 或现有公共函数返回的失败码 |
| 符号维可能相等或可能为 1 | 推导成功并保留 guard |
| 正常推导 | `GRAPH_SUCCESS` |

具体错误码应与对应 host InferShape 保持一致。当前仓库未包含这些新增入口的
完整生产 op_host 实现，因此落地前必须补做一次 host 语义核对。

## 7. UT 设计

目标文件：

```text
tests/ge/ut/ge/graph/optimize/symbolic/
  symbolic_shape_infer_func_unittest.cc
```

### 7.1 同 shape 算子

每个新增正式 GE op type 至少调用一次现有：

```cpp
TestForElementWise(op_name, op_type);
```

需要验证：

- infer 函数已注册。
- 输出 symbol 与输入 0 完全一致。
- dtype 不同的转换算子仍保持 shape。

### 7.2 二输入广播

每个新增正式 GE op type复用：

```cpp
TestForBroadCast(op_name, op_type);
```

覆盖：

- 相同 shape。
- scalar 与 Tensor。
- rank 不同。
- 维度为 1 的广播。
- 符号维 guard。
- 确定无法广播的负例。

### 7.3 FusedMulAdd

新增三输入广播 helper 用例：

```text
[s0, 1, s2], [1, s1, s2], [s0, s1, 1] -> [s0, s1, s2]
```

再增加一个三输入中任意两者确定冲突的失败用例。

### 7.4 多项式

覆盖：

- `x=[s0,s1]`、`n=[]`，输出 `[s0,s1]`。
- `x=[s0,s1]`、`n=[1]`，输出 `[s0,s1]`。
- `n=[2]` 或 rank 大于 1 的非法输入。
- 明确验证 `n` 不与 `x` 广播。

### 7.5 ArgMax

覆盖：

- 正 axis 和负 axis。
- rank 1 输入归约后得到 scalar。
- axis 越界。
- `ArgMaxV2` dimension 为 `INT32/INT64` 常量。
- `ArgMaxV2` dimension 无 symbolic value 时返回 `UNSUPPORTED`。
- 校验 `inputs_dependency` 包含输入 1。

### 7.6 MatMul 别名

- `MatMulV3`：普通矩阵乘、转置、K 维符号相等 guard、K 维确定冲突。
- `BatchMatMul`：batch 相同、batch 广播、rank 1 补维、K 维冲突。

## 8. ST 设计

目标文件：

```text
tests/ge/st/testcase/autofuse/test_symbolic_shape_inference.cc
```

每个确认的 GE op type 至少增加一个图级 smoke case，执行：

```text
SymbolicShapeSymbolizer::Symbolize
SymbolicShapeInference::Infer
```

并检查：

- 输出 symbolic shape。
- 广播产生的关键 `guard_infos`。
- `ArgMaxV2` dimension 常量能够进入 symbolic context。
- 新增 symbolic infer 后，对应动态 shape 节点不再退化到静态 shape 回填。

对于 ES builder 尚不能创建的算子，应先补测试 proto；如果
`OperatorFactory` 无法恢复 IR 定义，则在 ST 中按正式 proto 手动补：

```text
AppendIrInput
AppendIrOutput
AppendIrAttrName
```

属性顺序必须与 infer 函数中的 `GetAttrPointer(index)` 完全一致。

## 9. 实施顺序

### P0：修复当前 lowering 的覆盖缺口

```text
BatchMatMul
MatMulV3
```

这两个算子已经可能进入 lowering，应优先避免动态 shape 图在 symbolic 阶段
缺少推导。

### P1：明确 GE 入口的普通同 shape 和广播算子

```text
Acos Acosh Asin Asinh Atan Atan2 Atanh
BitwiseOr BitwiseXor Cosh Digamma Erfc Erfinv Expm1 Floor
FusedMulAdd Invert LeftShift Lgamma RightShift
Sinh Tan Trunc TruncateDiv TruncateMod Mod
```

其中 `FusedMulAdd` 使用三输入广播，其余按 4.2 或 4.3 分类实现。

### P2：ArgMax

```text
ArgMaxD
ArgMaxV2
```

同时补 `ArgMaxV2` 输入数据依赖。`ArgMax` 等正式 proto 确认后再接入。

### P3：入口名称待确认的特殊函数

```text
ArgMax Fmod
AiryAi Ceil2Int CopySign Erfcx Exp2 FloorToInt Hypot
LaguerrePolynomialL LegendrePolynomialP Log10 Log2 LogicalXor
ModifiedBesselI0 ModifiedBesselI1 ModifiedBesselK0 ModifiedBesselK1
RoundToInt TruncToInt Xor
```

只有正式 GE 入口确认后才增加注册和测试，避免注册永远不会出现在输入图中的
ASCIR 名称。

## 10. 验收标准

1. 当前 109 个 lowering 的 symbolic infer 覆盖从 107/109 提升到 109/109。
2. 每增加一个正式 lowering 入口，同一提交中必须存在对应 symbolic infer。
3. 目标 58 个 lowering 全部落地且入口名称确认后，合并目标范围达到
   167/167 覆盖。
4. 所有新增注册均有 infer-func UT；正式 GE 入口均有图级 ST。
5. 广播算子保留必要 guard，非法广播不静默选择某个输入 shape。
6. `ArgMaxV2` 正确声明 dimension 输入的数据依赖。
7. 新增推导与正式 host InferShape 的输入、属性顺序、axis 和错误语义一致。
