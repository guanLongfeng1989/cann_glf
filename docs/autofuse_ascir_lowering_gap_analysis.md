# ASCIR 算子 Lowering 补齐清单

## 1. 统计口径

本次不区分设备版本，取以下两个文件中 `REG_ASC_IR` 注册算子的并集：

- `graph-autofusion/autofuse/ascir/generator/ascir_builtin_ops_v1.cpp`
- `graph-autofusion/autofuse/v35/ascir/generator/ascir_builtin_ops_v2.cpp`

然后与以下 lowering 实现进行语义比较：

- `ge_6130/compiler/graph/optimize/autofuse/autofuse/lowering/op_lowering_impl/lowering_impl.cpp`
- `ge_6130/compiler/graph/optimize/autofuse/autofuse/lowering/asc_lowerer/loop_api.h`
- `ge_6130/compiler/graph/optimize/autofuse/autofuse/lowering/asc_lowerer/asc_overrides.h`

比较时不只检查同名注册。例如：

- GE `Invert` 对应 ASCIR `BitwiseNot`。
- GE `Expm1` 对应 ASCIR `Expm`。
- GE `LeftShift` 对应 ASCIR `LShift`。
- GE `Mod`、`FloorMod` 对应 ASCIR `Remainder`。

结论：

- ASCIR 注册并集中共有 134 个原语。
- 排除基础设施、调度内部节点，以及已经有 lowering 的算子后，有 **53 个 ASCIR 计算原语缺少有效 lowering**。
- 按测试构图接口中的 GE op type、别名和 `D` 变体展开后，得到 **58 个候选 lowering 注册名**。

这里的 58 不能直接解释为“正式 GE 产品已经支持 58 个算子”。本仓库中的依据
主要来自：

- `tests/depends/op_stub/op_proto/inc/*.h`：测试使用的 `REG_OP` 桩定义。
- `tests/autofuse/framework/eager_style_graph_builder/all_ops_cpp.h`：测试构图接口。
- `tests/autofuse/framework/eager_style_graph_builder/all_ops.cpp`：通过
  `CompliantOpDescBuilder().OpType(...)` 创建测试节点。

这些文件可以证明测试环境能够构造相应 op type，但不能代替正式产品 ops
proto。正式 GE 算子入口应以实际集成的 ops proto 包或真实输入图中的
`Node::GetType()` 为准。

## 2. 建议补齐的 GE Lowering 入口

### 2.1 测试环境中已有明确构图接口

以下 29 个 GE op type 在 AutoFuse 测试构图接口中可以直接创建，可以作为
优先核对和补齐对象。其中部分同时存在于测试 `REG_OP` 桩中，但是否属于正式
产品入口仍需用生产 ops proto 确认。

| GE 算子 | ASCIR 原语 | Lowering 方式 |
|---|---|---|
| `Acos` | `Acos` | 普通一元 pointwise |
| `Acosh` | `Acosh` | 普通一元 pointwise |
| `Asin` | `Asin` | 普通一元 pointwise |
| `Asinh` | `Asinh` | 普通一元 pointwise |
| `Atan` | `Atan` | 普通一元 pointwise |
| `Atan2` | `Atan2` | 二元 pointwise；支持广播，但需按 ASCIR 实际 `atan2(x2,x1)` 语义核对并交换输入 |
| `Atanh` | `Atanh` | 普通一元 pointwise |
| `BitwiseOr` | `BitwiseOr` | 普通二元 pointwise |
| `BitwiseXor` | `BitwiseXor` | 普通二元 pointwise |
| `Ceil` | `Ceil` | 普通一元 pointwise |
| `Cos` | `Cos` | 普通一元 pointwise |
| `Cosh` | `Cosh` | 普通一元 pointwise |
| `Digamma` | `Digamma` | 普通一元 pointwise |
| `Erfc` | `Erfc` | 普通一元 pointwise |
| `Erfinv` | `Erfinv` | 普通一元 pointwise |
| `Expm1` | `Expm` | 非同名映射 |
| `Floor` | `Floor` | 普通一元 pointwise |
| `FusedMulAdd` | `Fma` | 三元 pointwise |
| `Invert` | `BitwiseNot` | 非同名映射 |
| `LeftShift` | `LShift` | 非同名映射 |
| `Lgamma` | `Lgamma` | 普通一元 pointwise |
| `RightShift` | `RShift` | 非同名映射 |
| `Round` | `Round` | 需要检查 `decimals` 属性 |
| `Sin` | `Sin` | 普通一元 pointwise |
| `Sinh` | `Sinh` | 普通一元 pointwise |
| `Tan` | `Tan` | 普通一元 pointwise |
| `Trunc` | `Trunc` | 普通一元 pointwise |
| `TruncateDiv` | `TruncDiv` | 非同名映射 |
| `TruncateMod` | `Mod` | 截断取模语义 |

### 2.2 归约和取模类入口

以下 10 个入口需要专用 lowering 或额外语义处理。

| GE 算子 | ASCIR 原语 | 处理要求 |
|---|---|---|
| `Mod` | `Remainder` | TensorFlow/Floor Mod 语义 |
| `FloorMod` | `Remainder` | Floor Mod 语义 |
| `Fmod` | `Fmod` | 浮点截断取模；需确认上游是否直接产生该算子名 |
| `ReduceAny` | `Any` | 常量 axes；BOOL 输入需做 dtype 适配 |
| `ReduceAnyD` | `Any` | 从 `axes` 属性读取归约轴 |
| `ReduceAll` | `All` | 常量 axes；BOOL 输入需做 dtype 适配 |
| `ReduceAllD` | `All` | 从 `axes` 属性读取归约轴 |
| `ArgMax` | `ArgMax` | dimension 必须可静态确定 |
| `ArgMaxD` | `ArgMax` | 从 `dimension` 属性读取单轴 |
| `ArgMaxV2` | `ArgMax` | dimension 输入必须是常量 |

### 2.3 ASCIR 已支持，但测试环境中暂无明确标准入口

以下 19 个 ASCIR 原语在当前测试 `REG_OP` 桩和测试构图接口中没有找到明确入口。
如果上游图中可能直接出现这些算子类型，应补同名 lowering；否则先确认前端
算子名称，再增加映射。

| 建议 GE 入口 | ASCIR 原语 | Lowering 方式 |
|---|---|---|
| `AiryAi` | `AiryAi` | 一元 pointwise |
| `Ceil2Int` | `Ceil2Int` | 使用输出 Tensor dtype 创建节点 |
| `CopySign` | `CopySign` | 二元 pointwise |
| `Erfcx` | `Erfcx` | 一元 pointwise |
| `Exp2` | `Exp2` | 一元 pointwise |
| `FloorToInt` / `Floor2Int` | `FloorToInt` | 使用输出 Tensor dtype |
| `Hypot` | `Hypot` | 二元 pointwise |
| `LaguerrePolynomialL` | `LaguerrePolynomialL` | 专用二输入 lowering；`n` 不决定输出 shape，单元素校验后映射为 `n[0]` 的零步长访问 |
| `LegendrePolynomialP` | `LegendrePolynomialP` | 专用二输入 lowering；`n` 不决定输出 shape，单元素校验后映射为 `n[0]` 的零步长访问 |
| `Log10` | `Log10` | 一元 pointwise |
| `Log2` | `Log2` | 一元 pointwise |
| `LogicalXor` | `LogicalXor` | 二元 pointwise |
| `ModifiedBesselI0` | `ModifiedBesselI0` | 一元 pointwise |
| `ModifiedBesselI1` | `ModifiedBesselI1` | 一元 pointwise |
| `ModifiedBesselK0` | `ModifiedBesselK0` | 一元 pointwise |
| `ModifiedBesselK1` | `ModifiedBesselK1` | 一元 pointwise |
| `RoundToInt` / `Round2Int` | `RoundToInt` | 使用输出 Tensor dtype |
| `TruncToInt` / `Trunc2Int` | `TruncToInt` | 使用输出 Tensor dtype |
| `Xor` | `Xor` | 二元 pointwise |

## 3. 缺失的 53 个 ASCIR 计算原语

### 3.1 一元算子：30 个

```text
Acos Acosh AiryAi Asin Asinh Atan Atanh
BitwiseNot Ceil Cos Cosh Digamma
Erfc Erfcx Erfinv Exp2 Expm Floor Lgamma Log10 Log2
ModifiedBesselI0 ModifiedBesselI1 ModifiedBesselK0 ModifiedBesselK1
Round Sin Sinh Tan Trunc
```

### 3.2 二元算子：15 个

```text
Atan2 BitwiseOr BitwiseXor CopySign Fmod Hypot
LaguerrePolynomialL LegendrePolynomialP
LogicalXor LShift Mod Remainder RShift TruncDiv Xor
```

### 3.3 三元算子：1 个

```text
Fma
```

### 3.4 转换算子：4 个

```text
Ceil2Int FloorToInt RoundToInt TruncToInt
```

### 3.5 归约算子：3 个

```text
Any All ArgMax
```

## 4. Lowering 实现方式

### 4.1 普通逐元素算子

这 46 个 ASCIR 原语在数学语义上都属于逐元素计算，但当前 Lowering
基础设施的完备程度不同，不能统一理解为“把 `loop_api.h` 中的
`UNIMPLEMENT` 改掉即可”。实现前必须先区分以下四类：

1. 已有同名 Loop 接口，仅缺 ASCIR 实现。
2. ASCIR 原语存在，但 Loop 调用链完全缺失。
3. Loop 接口名与 ASCIR 原语名不同。
4. 具有特殊输入语义，不能使用普通 `LowerPointwise`。

普通二元和三元输入仍由 `LowerPointwise` 负责广播；只有第 4 类使用专用
lowering。

#### 4.1.1 按当前 Loop 基础设施分类

| 类别 | 数量 | ASCIR 原语 | 需要补充的内容 |
|---|---:|---|---|
| 已有同名 Loop 接口，但当前为 `UNIMPLEMENT` | 35 | 见下方清单 | 启用 ASCIR dtype 推导，实现 `asc_overrides`，注册 GE lowering |
| 完全缺少普通 Loop 调用链 | 6 | `AiryAi`, `Digamma`, `ModifiedBesselK0`, `ModifiedBesselK1`, `Mod`, `Xor` | 新增 `OpOverrides` 虚接口、Loop API、ASCIR override 和 GE lowering |
| Loop/ASCIR 异名 | 3 | `Expm`, `LShift`, `RShift` | 保留现有 Loop 名称，但显式映射到不同名称的 ASCIR dtype 推导和 ASCIR 节点 |
| 缺少调用链且需要专用 lowering | 2 | `LaguerrePolynomialL`, `LegendrePolynomialP` | 新增专用 Loop/override 接口，不使用普通二元广播 |

四类合计 46 个原语，与本节统计口径一致。

已有同名 Loop 接口但当前为 `UNIMPLEMENT` 的 35 个原语为：

```text
Acos Acosh Asin Asinh Atan Atanh BitwiseNot Ceil Cos Cosh
Erfc Erfcx Erfinv Exp2 Floor Lgamma Log10 Log2
ModifiedBesselI0 ModifiedBesselI1 Round Sin Sinh Tan Trunc
Atan2 BitwiseOr BitwiseXor CopySign Fmod Hypot LogicalXor
Remainder TruncDiv Fma
```

##### 4.1.1.1 已有同名 Loop 接口

这类算子已经在 `loop_op_overrides.h` 和 `loop_api.h` 中声明，只是
`loop_api.h` 使用了 `MAKE_POINTWISE_UNIMPLEMENT_INSTn`，并且
`asc_overrides.h` 中仍通过 `GE_WARN_ASSERT(false, ...)` 拒绝创建节点。

以 `Acos` 为例，需要完成三步：

```cpp
// loop_api.h：启用 ASCIR dtype 推导
MAKE_POINTWISE_INST1(Acos);

// asc_overrides.h：创建 ASCIR 节点
CseVar Acos(const CseVar &x) override {
  return AscOp<ascir_op::Acos>(x);
}

// lowering_impl.cpp：注册 GE -> Loop 映射
REGISTER_POINTWISE_LOWER(Acos, loop::Acos);
```

二元、三元算子分别使用 `MAKE_POINTWISE_INST2`、
`MAKE_POINTWISE_INST3`，并继续通过 `LowerPointwise` 完成输入广播。
存在属性或输入顺序差异的算子仍需使用专用注册函数校验语义，不能只增加宏
注册，例如 `Round.decimals` 和 `Atan2` 的输入顺序。

##### 4.1.1.2 完全缺少普通 Loop 调用链

以下 6 个原语在 ASCIR 中已经注册，但当前
`loop_op_overrides.h`、`loop_api.h` 和 `asc_overrides.h` 中没有对应的同名
接口：

```text
AiryAi Digamma ModifiedBesselK0 ModifiedBesselK1 Mod Xor
```

这类算子需要补齐四层调用链：

```text
GE op
  -> LowerPointwise
  -> loop::OP
  -> Ops()->OP
  -> ascir_op::OP
```

以 `AiryAi` 为例：

```cpp
// loop_op_overrides.h
virtual CseVar AiryAi(const CseVar &x) = 0;

// loop_api.h
MAKE_POINTWISE_INST1(AiryAi);

// asc_overrides.h
CseVar AiryAi(const CseVar &x) override {
  return AscOp<ascir_op::AiryAi>(x);
}

// lowering_impl.cpp
REGISTER_POINTWISE_LOWER(AiryAi, loop::AiryAi);
```

其中 `MAKE_POINTWISE_INST1(AiryAi)` 会调用 ASCIR 的 dtype 推导，保证只接受
`DT_FLOAT`。不能使用 `MAKE_POINTWISE_UNIMPLEMENT_INST1(AiryAi)` 绕过该
约束。

`Mod` 和 `Xor` 同理需要新增二元 Loop 接口。不能直接复用
`loop::Fmod` 或 `loop::BitwiseXor` 来代替，因为这样创建的是 ASCIR
`Fmod` 或 `BitwiseXor` 节点，无法使用 `Mod`、`Xor` 各自的 dtype 注册范围。

这里的 GE 注册名只是示例。正式增加 `REGISTER_POINTWISE_LOWER` 前，仍需从
生产 ops proto 或实际输入图确认 GE op type；ASCIR 名称不能直接证明 GE
入口也使用同名。

##### 4.1.1.3 Loop 与 ASCIR 异名

当前已有以下 Loop 接口，但 ASCIR 使用不同名称：

| GE 入口 | Loop API | ASCIR 原语 |
|---|---|---|
| `Expm1` | `loop::Expm1` | `Expm` |
| `LeftShift` | `loop::BitwiseLeftshift` | `LShift` |
| `RightShift` | `loop::BitwiseRightshift` | `RShift` |

这类算子不能简单把 `UNIMPLEMENT` 改为同名的
`MAKE_POINTWISE_INSTn`，否则 dtype 推导会查找不存在或不对应的 ASCIR
类型。应显式指定 ASCIR dtype 推导目标，并在 override 中创建目标 ASCIR
节点。例如：

```cpp
// loop_api.h
MAKE_POINTWISE_BASE_INST1(
    Expm1, ASCIR_INFERDTYPE_2_OP_INFERDTYPE(Expm));
MAKE_POINTWISE_BASE_INST2(
    BitwiseLeftshift, ASCIR_INFERDTYPE_2_OP_INFERDTYPE(LShift));
MAKE_POINTWISE_BASE_INST2(
    BitwiseRightshift, ASCIR_INFERDTYPE_2_OP_INFERDTYPE(RShift));

// asc_overrides.h
CseVar Expm1(const CseVar &x) override {
  return AscOp<ascir_op::Expm>(x);
}
```

`BitwiseLeftshift` 和 `BitwiseRightshift` 的 override 分别创建
`ascir_op::LShift`、`ascir_op::RShift`。GE lowering 仍注册到现有 Loop
接口，不需要为了 ASCIR 名称再新增一套重复的 Loop 接口。

##### 4.1.1.4 缺少调用链且需要专用 lowering

`LaguerrePolynomialL` 和 `LegendrePolynomialP` 当前也缺少
`OpOverrides`、Loop API 和 ASCIR override，但它们不能归入普通二元
pointwise：

- `x` 是逐元素数据输入。
- `n` 是整个 `x` Tensor 共用的单元素阶数输入。
- `n` 不参与和 `x` 相同的广播。

因此需要新增专用的 Loop/override 接口，并通过
`REGISTER_LOWERING` 编写专用 lowering；不能使用
`REGISTER_POINTWISE_LOWER`。详细输入约束见 4.1.5。

#### 4.1.2 公共约束

本节共包含 46 个 ASCIR 计算原语：30 个一元、15 个二元和 1 个三元
原语。ASCIR 注册中的输入、输出和 dtype 是 lowering 必须满足的硬约束。

- 下表中的所有原语在 `REG_ASC_IR` 中都没有声明算子语义 `.Attr`，即 ASCIR
  属性均为“无”。GE 算子的属性仍要在 lowering 入口单独校验，例如 GE
  `Round.decimals` 不是 ASCIR `Round` 的属性。
- 一元算子的输出 shape 与输入 `x` 相同。
- 普通二元和三元算子的 ASCIR codegen 按已经对齐的 shape 工作。若 GE 输入
  shape 不同，必须先由 `LowerPointwise` 完成广播，再创建 ASCIR 节点；不能
  把广播规则交给对应数学原语。
- 多个 codegen 显式拒绝 `Scalar` 输入。lowering 应传入广播或物化后的
  `LoopVar/Tensor`，不能假定所有 ASCIR 原语都支持 tensor-scalar API。
- 除 `LogicalXor` 和移位算子外，本节算子的输出 dtype 与数据输入 dtype
  相同。`LogicalXor` 固定输出 `DT_UINT8`；移位算子输出 dtype 与 `x1`
  相同。

为缩短表格，dtype 集合记号如下：

| 记号 | dtype 集合 |
|---|---|
| `F` | `DT_FLOAT16, DT_FLOAT, DT_BF16` |
| `BIT` | `DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64` |
| `XOR3` | `DT_INT16, DT_UINT16, DT_UINT8` |
| `MOD6` | `DT_FLOAT16, DT_FLOAT, DT_BF16, DT_INT8, DT_INT16, DT_UINT8` |
| `LOGIC` | `DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64` |
| `ORDER` | `DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64` |

#### 4.1.3 一元算子

| ASCIR 原语 | 输入 | 输出 | 逐元素公式 | dtype | ASCIR 属性与限制 |
|---|---|---|---|---|---|
| `Acos` | `x:T` | `y:T` | `y = arccos(x)` | `T in F` | 无；实数域通常要求 `-1 <= x <= 1` |
| `Acosh` | `x:T` | `y:T` | `y = arcosh(x) = ln(x + sqrt(x^2 - 1))` | `T in F` | 无；实数域要求 `x >= 1` |
| `AiryAi` | `x:T` | `y:T` | `y = Ai(x)`，满足 `y'' - x*y = 0` 且在正无穷方向衰减 | `T = DT_FLOAT` | 无；codegen 不接受 Scalar 输入 |
| `Asin` | `x:T` | `y:T` | `y = arcsin(x)` | `T in F` | 无；实数域通常要求 `-1 <= x <= 1` |
| `Asinh` | `x:T` | `y:T` | `y = arsinh(x) = ln(x + sqrt(x^2 + 1))` | `T in F` | 无 |
| `Atan` | `x:T` | `y:T` | `y = arctan(x)` | `T in F` | 无 |
| `Atanh` | `x:T` | `y:T` | `y = artanh(x) = 0.5 * ln((1+x)/(1-x))` | `T in F` | 无；实数域要求 `-1 < x < 1` |
| `BitwiseNot` | `x:T` | `y:T` | `y = ~x` | `T in BIT` | 无 |
| `Ceil` | `x:T` | `y:T` | `y = ceil(x)` | `T in F` | 无 |
| `Cos` | `x:T` | `y:T` | `y = cos(x)` | `T in F` | 无 |
| `Cosh` | `x:T` | `y:T` | `y = (exp(x) + exp(-x)) / 2` | `T in F` | 无 |
| `Digamma` | `x:T` | `y:T` | `y = psi(x) = d(ln Gamma(x))/dx = Gamma'(x)/Gamma(x)` | `T in F` | 无；非正整数为极点 |
| `Erfc` | `x:T` | `y:T` | `y = erfc(x) = 1 - erf(x)` | `T in F` | 无 |
| `Erfcx` | `x:T` | `y:T` | `y = exp(x^2) * erfc(x)` | `T in F` | 无 |
| `Erfinv` | `x:T` | `y:T` | `y = erf^(-1)(x)`，即 `erf(y) = x` | `T = DT_FLOAT` | 无；实数域通常要求 `-1 <= x <= 1` |
| `Exp2` | `x:T` | `y:T` | `y = 2^x` | `T in F` | 无 |
| `Expm` | `x:T` | `y:T` | `y = exp(x) - 1` | `T in F` | 无；当前实现显式执行 `Exp` 后减 `1` |
| `Floor` | `x:T` | `y:T` | `y = floor(x)` | `T in F` | 无 |
| `Lgamma` | `x:T` | `y:T` | `y = ln(abs(Gamma(x)))` | `T in F` | 无；非正整数为极点 |
| `Log10` | `x:T` | `y:T` | `y = log10(x)` | `T in F` | 无；实数域要求 `x > 0` |
| `Log2` | `x:T` | `y:T` | `y = log2(x)` | `T in F` | 无；实数域要求 `x > 0` |
| `ModifiedBesselI0` | `x:T` | `y:T` | `y = I_0(x)`，零阶第一类修正贝塞尔函数 | `T = DT_FLOAT` | 无；codegen 不接受 Scalar 输入 |
| `ModifiedBesselI1` | `x:T` | `y:T` | `y = I_1(x)`，一阶第一类修正贝塞尔函数 | `T = DT_FLOAT` | 无；codegen 不接受 Scalar 输入 |
| `ModifiedBesselK0` | `x:T` | `y:T` | `y = K_0(x)`，零阶第二类修正贝塞尔函数 | `T = DT_FLOAT` | 无；实数主值域通常为 `x > 0`；不接受 Scalar 输入 |
| `ModifiedBesselK1` | `x:T` | `y:T` | `y = K_1(x)`，一阶第二类修正贝塞尔函数 | `T = DT_FLOAT` | 无；实数主值域通常为 `x > 0`；不接受 Scalar 输入 |
| `Round` | `x:T` | `y:T` | `y = round(x)`，舍入到最近整数 | `T in F` | 无；e2e 参考使用 `std::rint`；GE `decimals` 必须由 lowering 校验 |
| `Sin` | `x:T` | `y:T` | `y = sin(x)` | `T in F` | 无 |
| `Sinh` | `x:T` | `y:T` | `y = (exp(x) - exp(-x)) / 2` | `T in F` | 无 |
| `Tan` | `x:T` | `y:T` | `y = tan(x) = sin(x)/cos(x)` | `T in F` | 无；`cos(x) = 0` 时存在极点 |
| `Trunc` | `x:T` | `y:T` | `y = trunc(x)`，向 0 截断小数部分 | `T in F` | 无 |

#### 4.1.4 二元和三元算子

对于下表中的普通二元和三元算子，GE lowering 应先把输入广播到共同输出
shape，ASCIR 数学原语本身接收的是已经对齐的输入。

| ASCIR 原语 | 输入 | 输出 | 逐元素公式 | dtype | ASCIR 属性与 lowering 限制 |
|---|---|---|---|---|---|
| `Atan2` | `x1:T, x2:T` | `y:T` | **当前实现为** `y = atan2(x2, x1)` | `T in F` | 无；ASCIR 第一输入是横坐标、第二输入是纵坐标，且 `(0,0)` 输出 NaN；若 GE 定义为 `atan2(y,x)`，lowering 必须交换输入 |
| `BitwiseOr` | `x1:T, x2:T` | `y:T` | `y = x1 \| x2` | `T in BIT` | 无；输入 dtype 必须相同 |
| `BitwiseXor` | `x1:T, x2:T` | `y:T` | `y = x1 ^ x2` | `T in BIT` | 无；输入 dtype 必须相同 |
| `CopySign` | `x1:T, x2:T` | `y:T` | `y = abs(x1)` 并复制 `x2` 的符号位 | `T in F` | 无；按位保留 `x2` 的正负零符号 |
| `Fmod` | `x1:T, x2:T` | `y:T` | `y = x1 - trunc(x1/x2) * x2` | `T in F` | 无；商向 0 截断 |
| `Hypot` | `x1:T, x2:T` | `y:T` | `y = sqrt(x1^2 + x2^2)` | `T in F` | 无；由底层 `Hypot` API 处理数值稳定性 |
| `LaguerrePolynomialL` | `x:T, n:U` | `y:T` | `y = L_n(x)`，递推式见 4.1.5 | `T = DT_FLOAT; U in ORDER` | 无；`n` 不是普通逐元素输入，当前实现只读取 `n[0]` |
| `LegendrePolynomialP` | `x:T, n:U` | `y:T` | `y = P_n(x)`，递推式见 4.1.5 | `T = DT_FLOAT; U in ORDER` | 无；`n` 不是普通逐元素输入，当前实现只读取 `n[0]` |
| `LogicalXor` | `x1:T1, x2:T1` | `y:DT_UINT8` | `y = (x1 != 0) XOR (x2 != 0)` | `T1 in LOGIC` | 无；输出以 `DT_UINT8` 承载 bool；不注册 `DT_BOOL` 输入 |
| `LShift` | `x1:T1, x2:T2` | `y:T1` | `y = x1 << x2` | 配对见下表 | 无；负移位、超位宽移位等边界语义不应由 lowering 猜测 |
| `Mod` | `x1:T, x2:T` | `y:T` | `y = x1 - trunc(x1/x2) * x2` | `T in MOD6` | 无；实际调用 `FmodExtend`，不是 floor-mod |
| `Remainder` | `x1:T, x2:T` | `y:T` | `y = x1 - floor(x1/x2) * x2` | `T in F` 或 `DT_INT32` | 无；对应 floor remainder |
| `RShift` | `x1:T1, x2:T2` | `y:T1` | `y = x1 >> x2` | 配对见下表 | 无；有符号负数右移和非法 shift 值应在入口约束或回退 |
| `TruncDiv` | `x1:T, x2:T` | `y:T` | `y = trunc(x1/x2)` | `T in F` | 无；当前实现对 `x2 == 0` 选择输出 `0` |
| `Xor` | `x1:T, x2:T` | `y:T` | `y = x1 ^ x2` | `T in XOR3` | 无；与 `BitwiseXor` 语义相同但注册 dtype 更窄 |
| `Fma` | `x1:T, x2:T, x3:T` | `y:T` | `y = x1 * x2 + x3` | `T in MOD6` | 无；三输入先广播到同一 shape；具体中间精度和舍入由底层 `Fma` API 决定 |

`LShift` 和 `RShift` 只注册以下 dtype 配对，输出 dtype 为左输入 `T1`：

| `T1` value dtype | `T2` shift dtype |
|---|---|
| `DT_INT8` | `DT_INT8` |
| `DT_INT16` | `DT_INT16` |
| `DT_INT32` | `DT_INT32` |
| `DT_INT64` | `DT_INT64` |
| `DT_UINT8` | `DT_INT8` |
| `DT_UINT16` | `DT_INT16` |
| `DT_UINT32` | `DT_INT32` |
| `DT_UINT64` | `DT_INT64` |

#### 4.1.5 多项式原语的特殊输入语义

`LaguerrePolynomialL` 和 `LegendrePolynomialP` 虽然在 ASCIR 中注册为两个输入，
但不能按普通二元逐元素算子处理：

- 输出 shape 只与 `x` 一致。
- codegen 的 shape 校验只要求输入 `x` 与输出一致。
- 实现通过 `n.GetValue(0)` 读取 `n` 的第一个元素，整个 `x` Tensor 共用同一
  个阶数；`n` 不是每个元素一个阶数。
- codegen 同时拒绝 `Scalar` 节点，因此 lowering 最好要求 `n` 是恰好包含
  一个元素的 Tensor，或者先把静态阶数物化为单元素 Tensor。
- 实现会把 `n` 转为 `int32_t`。对 `DT_UINT32/DT_INT64/DT_UINT64` 输入，
  lowering 应校验数值能安全表示为 `int32_t`，否则回退。

Laguerre 多项式公式：

```text
n < 0: L_n(x) = 0
L_0(x) = 1
L_1(x) = 1 - x
L_k(x) = ((2k - 1 - x) * L_(k-1)(x) - (k - 1) * L_(k-2)(x)) / k
```

Legendre 多项式公式：

```text
n < 0: P_n(x) = 0
P_0(x) = 1
P_1(x) = x
P_k(x) = ((2k - 1) * x * P_(k-1)(x) - (k - 1) * P_(k-2)(x)) / k
```

因此这两个算子应使用专用 lowering，而不是直接套普通
`LowerPointwise`：

1. 校验 `x` 为 `DT_FLOAT`。
2. 校验 `n` dtype 属于 `ORDER`，并限制为静态可证明的单元素 Tensor。
3. 输出 shape 必须与 `x` 一致，不能使用 `x` 与 `n` 的普通广播结果作为输出
   shape。
4. 为了适配 Loop 的统一循环索引，可以把单元素 `n` 先 squeeze 为零维索引，
   再广播到 `x` 的循环 shape。这里的 Broadcast 只是生成对 `n[0]` 的零步长
   访问，不表示每个 `x` 元素拥有不同的阶数。
5. 创建 ASCIR 节点后令输出 shape 继承 `x`。

不能直接写成：

```cpp
loop::LaguerrePolynomialL(loop::Load(x_anchor), loop::Load(n_anchor));
```

`PointwiseOp` 默认会把输出循环索引原样传给两个输入。当 `x` 为高阶 Tensor、
`n` 为 `[1]` 时，`Load(n)` 接收到的索引 rank 与 `n` 的 rank 不一致，无法
正确生成 Load。

建议按以下方式补齐调用链。

第一步，增加 Loop 接口和 ASCIR override：

```cpp
// loop_op_overrides.h
virtual CseVar LaguerrePolynomialL(const CseVar &x, const CseVar &n) = 0;

// loop_api.h
MAKE_POINTWISE_INST2(LaguerrePolynomialL);

// asc_overrides.h
CseVar LaguerrePolynomialL(const CseVar &x, const CseVar &n) override {
  return AscOp<ascir_op::LaguerrePolynomialL>(x, n);
}
```

第二步，使用专用 GE lowering 校验 `n`，并显式构造它的循环索引：

```cpp
REGISTER_LOWERING(LaguerrePolynomialL) {
  const auto x_anchor = node->GetInDataAnchor(0);
  const auto n_anchor = node->GetInDataAnchor(1);
  const auto out_anchor = node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(x_anchor);
  GE_ASSERT_NOTNULL(n_anchor);
  GE_ASSERT_NOTNULL(out_anchor);

  std::vector<Expression> x_dims;
  std::vector<Expression> n_dims;
  std::vector<Expression> out_dims;
  LOWERING_WARN_RECORD_REASON(
      loop::GetBufferShape(x_anchor, x_dims) == GRAPH_SUCCESS,
      node, "Failed to get x symbolic shape.");
  LOWERING_WARN_RECORD_REASON(
      loop::GetBufferShape(n_anchor, n_dims) == GRAPH_SUCCESS,
      node, "Failed to get n symbolic shape.");
  LOWERING_WARN_RECORD_REASON(
      loop::GetBufferShape(out_anchor, out_dims) == GRAPH_SUCCESS,
      node, "Failed to get output symbolic shape.");

  bool output_matches_x = x_dims.size() == out_dims.size();
  for (size_t i = 0U; output_matches_x && i < x_dims.size(); ++i) {
    output_matches_x =
        SymbolicUtils::StaticCheckEq(x_dims[i], out_dims[i]) == TriBool::kTrue;
  }
  LOWERING_WARN_RECORD_REASON(
      output_matches_x, node, "Output shape must equal x shape.");

  const bool n_is_single_element =
      std::all_of(n_dims.begin(), n_dims.end(), [](const Expression &dim) {
        return SymbolicUtils::StaticCheckEq(dim, Symbol(1)) == TriBool::kTrue;
      });
  LOWERING_WARN_RECORD_REASON(
      n_is_single_element, node, "Order input n must contain one element.");

  auto x = loop::Load(x_anchor);
  auto n = loop::Load(n_anchor);

  // [1, ..., 1] -> scalar-shaped tensor index. This remains a Load, not
  // an ASCIR Scalar node.
  for (size_t i = 0U; i < n_dims.size(); ++i) {
    n = loop::Squeeze(n, 0);
  }

  // Reindex every x iteration to n[0]. BroadcastOp only changes the load
  // index here and does not create per-element polynomial orders.
  n = loop::Broadcast(n, {}, x_dims);
  LOWERING_WARN_RECORD_REASON(
      n.IsValid(), node, "Failed to broadcast order input n.");

  (void)loop::Store(
      out_anchor, loop::LaguerrePolynomialL(x, n));
  return GRAPH_SUCCESS;
}
```

该实现允许 `n` 是运行时单元素 Tensor，不要求它必须是 Const。不能把 `n`
改成 `loop::Scalar`，因为当前 ASCIR codegen 显式拒绝 Scalar 输入。

上面的代码主要展示 shape 和循环索引处理，正式实现还要补 `n` 的 dtype/值域
策略：

- `DT_INT8/DT_UINT8/DT_INT16/DT_UINT16/DT_INT32` 可以直接进入当前
  `static_cast<int32_t>` 实现。
- `DT_UINT32/DT_INT64/DT_UINT64` 只有在常量值可证明落入 `int32_t` 范围时
  才能保证不改变阶数语义。
- 如果宽整数 `n` 是运行时输入且无法证明值域，首期应回退，而不是静默截断。

`LegendrePolynomialP` 使用相同结构，只需将 Loop API、override 和最终创建的
ASCIR 节点替换为 `LegendrePolynomialP`。

#### 4.1.6 Lowering 接线时必须额外核对的语义

| GE 入口 | ASCIR 原语 | lowering 处理 |
|---|---|---|
| `Atan2` | `Atan2` | 先确认 GE proto 的参数顺序。若 GE 输入为 `(y, x)`，创建 ASCIR 时传 `(x, y)` |
| `Expm1` | `Expm` | 可直接映射公式，但当前 ASCIR 实现也是 `Exp - 1`，不能额外宣称接近 0 时具有 `expm1` 的高精度保证 |
| `Invert` | `BitwiseNot` | 非同名直接映射 |
| `LeftShift` | `LShift` | 校验 `T1/T2` dtype 配对 |
| `RightShift` | `RShift` | 校验 `T1/T2` dtype 配对 |
| `TruncateDiv` | `TruncDiv` | 需要确认 GE 对除零的定义是否允许 ASCIR 当前返回 `0` 的行为 |
| `TruncateMod` | `Mod` | 使用向 0 截断的余数语义 |
| `Mod` / `FloorMod` | `Remainder` | 使用向负无穷取整的 floor remainder 语义 |
| `Round` | `Round` | 仅在 `decimals == 0` 时直接映射 |
| `FusedMulAdd` | `Fma` | 核对输入顺序为 `x1 * x2 + x3` |

### 4.2 输出 dtype 不同的转换算子

以下算子的输出 dtype 不能从输入 dtype 直接继承：

```text
Ceil2Int FloorToInt RoundToInt TruncToInt
```

lowering 应从 GE 输出 TensorDesc 获取目标 dtype，并将目标 dtype 显式传给
ASCIR 节点。不能使用只接收输入 `LoopVar` 的普通 pointwise 注册宏。

建议别名：

```text
Floor2Int -> FloorToInt
Round2Int -> RoundToInt
Trunc2Int -> TruncToInt
```

### 4.3 Any 和 All

形状、axes 和 `keep_dims` 可以复用现有 reduction lowering。

ASCIR `Any`、`All` 当前只接受 `DT_FLOAT`，而 GE 通常使用 `DT_BOOL`。建议：

```text
BOOL/UINT8 input -> Cast(FLOAT) -> Any/All -> Cast(output dtype)
```

如果 axes 不是常量，或 dtype 不在 ASCIR 支持范围内，应保持原 GE 算子回退。

### 4.4 ArgMax

ArgMax 应直接生成 ASCIR `ArgMax`，不能降级成 `Max` 后再查找相等位置。
后者无法保证重复最大值、NaN 和多核归约时的 index 语义。

首期建议限制：

- 只支持单个归约轴。
- `ArgMaxD` 的 `dimension` 必须是静态属性。
- `ArgMaxV2` 的 dimension 输入必须是常量。
- 输入和输出 dtype 必须满足 ASCIR 注册约束。
- 输出 shape 沿用现有 reduction loop 描述。

## 5. 需要特殊处理的算子语义

### 5.1 Mod、FloorMod、TruncateMod 和 Fmod

不能根据名称直接互相替换。

建议映射：

| GE 算子 | ASCIR 原语 | 语义 |
|---|---|---|
| `Mod` | `Remainder` | `x - y * floor(x / y)` |
| `FloorMod` | `Remainder` | `x - y * floor(x / y)` |
| `TruncateMod` | `Mod` | 商向 0 截断 |
| `Fmod` | `Fmod` | 浮点 fmod |

特别注意：ASCIR `Mod` 最终调用 `FmodExtend`，不能用于 GE `Mod` 的
TensorFlow/Floor Mod 语义。

各 ASCIR 原语支持的 dtype 不完全相同。GE 算子声明支持但 ASCIR 未注册的
dtype，例如部分 `int32`、`int64`、`double`，必须回退。

### 5.2 Round

GE `Round` 带 `decimals` 属性，ASCIR `Round` 只表示逐元素取整。

建议：

- `decimals == 0`：直接生成 ASCIR `Round`。
- `decimals != 0`：暂不组合实现，直接回退。

不建议首期使用 `pow(10, decimals)` 组合降级，因为会引入溢出、精度和特殊值
差异。

### 5.3 FusedMulAdd

应确认 GE 输入顺序后生成：

```text
Fma(x1, x2, x3) = x1 * x2 + x3
```

不能直接复用现有 `FusedMulAddN` lowering，因为它的输入组织和计算顺序不同。

### 5.4 LeftShift 和 RightShift

直接映射：

```text
LeftShift  -> LShift
RightShift -> RShift
```

应依赖 ASCIR dtype 推导检查 value dtype 与 shift dtype 的合法配对。以下情况
不能在 lowering 中自行猜测语义：

- shift 为负数。
- shift 大于等于类型位宽。
- 有符号负数右移。
- 两个输入 dtype 不满足 ASCIR 配对表。

不满足约束时直接回退。

### 5.5 Expm1

ASCIR 中对应原语名称为 `Expm`：

```text
Expm1 -> Expm
```

从公式和接线关系看不需要在 lowering 中组合额外节点。但当前
`ExpmExtend` 的实现本身就是先执行 `Exp` 再减 `1`，因此这里不能承诺标准
`expm1` 在接近 0 时通常具备的额外数值精度。若 GE `Expm1` 对精度有更严格
要求，应先补充精度用例再决定是否直接映射。

## 6. 不需要补 GE Lowering 的 ASCIR 节点

以下节点属于 ASCIR 图基础设施、数据搬运、调度阶段或内部多阶段实现，不应
为了名称对齐而增加同名 GE lowering：

```text
Data Load Store Output Scalar ScalarData IndexExpr Workspace
Broadcast Concat Split Gather Transpose Cast Select Where
RemovePad Pad Nop Ub2ub Nddma VectorFunc
ArgMaxMultiRPhase1 ArgMaxMultiRPhase2
FlashSoftmax
```

其中 `Broadcast`、`Concat`、`Split`、`Gather`、`Transpose`、`Cast`、
`Select`、`Where` 已经通过现有 GE lowering 或 Loop 内部逻辑生成。

## 7. 建议实施顺序

### P0：普通 pointwise 接线

```text
Acos Acosh Asin Asinh Atan Atan2 Atanh
BitwiseOr BitwiseXor Ceil Cos Cosh Digamma Erfc Erfinv
Floor Lgamma Sin Sinh Tan Trunc
```

### P1：非同名映射

```text
Expm1 -> Expm
Invert -> BitwiseNot
LeftShift -> LShift
RightShift -> RShift
TruncateDiv -> TruncDiv
FusedMulAdd -> Fma
```

### P2：归约和取模

```text
ReduceAny ReduceAnyD ReduceAll ReduceAllD
ArgMax ArgMaxD ArgMaxV2
Mod FloorMod TruncateMod Fmod
```

### P3：需要确认上游 GE 算子名称

```text
AiryAi Ceil2Int CopySign Erfcx Exp2 FloorToInt Hypot
LaguerrePolynomialL LegendrePolynomialP Log10 Log2 LogicalXor
ModifiedBesselI0 ModifiedBesselI1 ModifiedBesselK0 ModifiedBesselK1
RoundToInt TruncToInt Xor
```

## 8. 最终结论

按照 ASCIR 支持范围补齐 lowering，核心需要覆盖 **53 个 ASCIR 计算原语**。

按当前测试接口名称展开，候选 lowering 注册名为：

- 29 个测试构图接口可直接创建的 GE op type。
- 10 个归约、取模及其变体入口。
- 19 个需要确认前端名称的 ASCIR 同名入口。

合计 **58 个候选注册名**，不是正式 GE 支持数量。最终需要注册哪些名称，应
先从生产 ops proto 或实际输入图中确认，再与 ASCIR 原语建立映射。
