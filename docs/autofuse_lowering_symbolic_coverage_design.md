# 基于 AscIR 内建算子能力的 AutoFuse Lowering 扩展设计

## 简介

### 目的

本文档用于确定 AutoFuse Lowering 的可扩展范围，并给出候选算子的 Lowering 公式、边界
条件、符号化 shape 配套要求和测试方案。

Lowering 范围以以下两个 AscIR 注册文件为能力源：

- `compiler/graph/optimize/autofuse/ascir/generator/ascir_builtin_ops_v1.cpp`
- `compiler/graph/optimize/autofuse/v35/ascir/generator/ascir_builtin_ops_v2.cpp`

不再通过“符号化推导支持了哪些算子”反推 Lowering 范围。符号化推导只在某个算子已经
通过 AscIR、Loop、语义和收益评审后，作为动态 shape Lowering 的配套能力检查；缺失时
随该算子的 Lowering 一并补齐。

### 范围

本文档涉及：

- AscIR V1/V2 内建算子注册及其 SoC、dtype 和 codegen 实现；
- `compiler/graph/optimize/autofuse/autofuse/lowering/` 下的 Loop 和 Lowering；
- `compiler/graph/optimize/symbolic/infer_symbolic_shape/infer/` 下的配套符号化推导；
- `tests/autofuse/` 和 `tests/ge/st/testcase/autofuse/` 下的验证。

本文档不要求将全部 AscIR 原语注册为 GE Lowering，不修改 OM 格式、运行时执行器、内存
分配器、通信引擎和算子原型。

## 总体概述

### 软件概述

#### 项目介绍

AutoFuse 先将 GE 算子转换为 Loop 表达，再由 AscLowerer 生成 AscIR 图并交给后端
codegen。三层职责如下：

1. **GE Lowering**：把 GE 算子语义转换为 Loop 计算和索引。
2. **Loop/AscLowerer**：把 Loop 运算映射为具体 AscIR 节点。
3. **AscIR Codegen**：在指定 SoC 和 dtype 上生成可执行 Kernel。

因此，AscIR 注册能力是新增 Lowering 的后端上限，但不是充分条件。AscIR 中还包含数据
搬运、调度、内部多阶段节点和专用算子，这些节点不对应独立 GE Lowering。

#### 产品环境介绍

V1 注册面向 SoC `2201`，V2 注册面向 SoC `3510`、`5102`。同名 AscIR 算子在两个版本
中的 dtype 矩阵可能不同；只出现在 V2 的算子不得无条件开放到 V1，反之亦然。

### 软件功能

本设计提供：

1. 以 `REG_ASC_IR(...).Impl(...)` 为准建立 AscIR V1/V2 原语基线。
2. 区分直接 GE 映射、复合分解、内部基础设施、专用 Cube/Conv 和不应 Lowering 的算子。
3. 为真正需要新增 Lowering 的候选给出公式、AscIR 映射和边界条件。
4. 对 V1/V2 差异、dtype 差异和特殊值语义执行受限注册或回退。
5. 对选定 Lowering 检查动态 shape 所需的符号化推导，缺失时同步补齐。

### 设计约束

1. AscIR 能力必须同时满足目标 SoC 存在 `.Impl`、codegen creator 非空、dtype 在注册矩阵
   中；仅有 `REG_ASC_IR` 名称不表示可生成 Kernel。
2. Lowering 生成的每一个 AscIR 节点都必须满足上述条件，复合子图还必须整体通过编译和
   精度验证。
3. V2 独有原语必须在 Lowering 前完成 SoC 判定，不能让 V1 在 codegen 阶段失败。
4. GE 算子名和 AscIR 算子名相同不代表语义相同。例如 AscIR `Pad` 可能是内部对齐节点，
   不能据此直接实现 GE `Pad`。
5. 不得把 ref、inplace、随机状态、通信、内存隔离或控制语义转换为普通纯计算。
6. 不支持的 dtype、rank、属性、动态值和平台组合必须在修改图前回退，并通过
   `LOWERING_WARN_RECORD_REASON` 记录原因。
7. 动态 shape Lowering 需要正确的符号 shape、Assert 和 Guard；这是一项配套约束，不是
   Lowering 候选来源。
8. 新增 Lowering 必须有模型命中和融合收益，不能以扩大注册数量为目标。

### 假设和依赖关系

1. AscIR 注册统计以两个内建算子文件中的唯一 `REG_ASC_IR` 为口径。
2. 具体平台能力以对应 `.Impl` 的 SoC 列表、codegen creator 和 dtype 声明为准。
3. GE 算子语义以生产 `REG_OP` 和 Host InferShape/Kernel 语义为准，测试 stub 仅用于构图。
4. 当前 Loop API 中部分运算已声明但使用 `MAKE_POINTWISE_UNIMPLEMENT_*`，这些运算仍需
   补 dtype 推导和 `AscOverrides`，不能直接注册 GE Lowering。
5. 符号化推导实现遵循生产属性顺序，并与 Host InferShape 对齐。

## AutoFuse Lowering 范围分析和设计

### 整体介绍

#### AscIR 注册基线

| 版本 | SoC | 唯一注册数 | 说明 |
|---|---|---:|---|
| V1 | `2201` | 82 | `VectorFunc` 的 V1 `.Impl` 为 `nullptr`，不能视为 V1 codegen 能力 |
| V2 | `3510`、`5102` | 123 | 包含 44 个 V2 独有原语 |
| 并集 | - | 126 | 原语并集，不是 GE Lowering 数量 |

V1 独有 3 个原语：

`ArgMax`、`ArgMaxMultiRPhase1`、`ArgMaxMultiRPhase2`。

V2 独有 44 个原语：

`Acos`、`Acosh`、`Asin`、`Asinh`、`Atan`、`Atan2`、`Atanh`、`BitwiseNot`、
`BitwiseOr`、`BitwiseXor`、`Ceil`、`Ceil2Int`、`CopySign`、`Cos`、`Cosh`、
`Digamma`、`Erfc`、`Erfcx`、`Exp2`、`Expm`、`Floor`、`FloorToInt`、`Fma`、
`Fmod`、`Hypot`、`LShift`、`Lgamma`、`Log10`、`Log1p`、`Log2`、`LogicalXor`、
`Mod`、`Nddma`、`RShift`、`Round`、`RoundToInt`、`Sin`、`Sinh`、`Square`、
`Tan`、`Trunc`、`TruncDiv`、`TruncToInt`、`Xor`。

两个版本共有 79 个原语：

`Data`、`VectorFunc`、`Scalar`、`ScalarData`、`IndexExpr`、`Output`、`Workspace`、
`Load`、`Store`、`Broadcast`、`RemovePad`、`Pad`、`Nop`、`Cast`、`Abs`、`Exp`、
`Ln`、`Sqrt`、`Rsqrt`、`Reciprocal`、`Erf`、`Sign`、`Tanh`、`Isnan`、`IsFinite`、
`Relu`、`Neg`、`LogicalNot`、`Max`、`Sum`、`Min`、`Mean`、`Prod`、`Sigmoid`、
`Any`、`All`、`Add`、`Sub`、`Div`、`Mul`、`Minimum`、`Maximum`、`TrueDiv`、
`Remainder`、`LogicalOr`、`LogicalAnd`、`Pow`、`ClipByValue`、`Ge`、`Eq`、`Ne`、
`Gt`、`Le`、`Lt`、`Concat`、`Select`、`Where`、`Ub2ub`、`LeakyRelu`、
`BitwiseAnd`、`Gather`、`Transpose`、`FlashSoftmax`、`FloorDiv`、`Gelu`、`Axpy`、
`MatMul`、`MatMulBias`、`MatMulOffset`、`MatMulOffsetBias`、`BatchMatMul`、
`BatchMatMulBias`、`BatchMatMulOffset`、`BatchMatMulOffsetBias`、`Conv2D`、
`Conv2DBias`、`Conv2DOffset`、`Conv2DOffsetBias`、`Split`。

特殊项说明：

- V1 `VectorFunc` 的 att/codegen creator 均为空，只有 V2 可作为真实能力。
- `FlashSoftmax` 使用空 SoC 列表和通用 `AscIrCodegen`，注释表明其主要用于前端 DT
  构图，不能作为通用 GE Softmax Lowering 的依据。
- `ArgMaxMultiRPhase1/2` 是后端分核阶段节点，不对应两个 GE 算子。
- `Data/Load/Store/Output/Workspace/Ub2ub/Nddma` 是图和搬运基础设施，不应注册同名
  GE Lowering。

#### Lowering 范围推导顺序

新增算子按以下顺序判断：

1. **AscIR 原语可用**：目标 SoC 有非空 codegen `.Impl`，请求 dtype 在矩阵中。
2. **语义可映射**：GE 语义与 AscIR 原语完全一致，或可由多个 AscIR 原语精确组合。
3. **Loop 可落图**：Loop API、dtype 推导、`AscOverrides` 和索引表达均已实现。
4. **副作用安全**：算子是纯计算，不承担状态、通信、随机或内存隔离职责。
5. **动态 shape 可用**：需要动态 shape 时已有正确符号化推导；没有则随本项补齐。
6. **模型有收益**：算子实际阻断可融合链，新增后能减少 Kernel 或中间 Tensor 访问。

符号化推导不参与第 1 步候选生成，也不做全量集合对比。

#### 范围分类

| 分类 | 是否新增 GE Lowering | 典型 AscIR 原语 | 原因 |
|---|:---:|---|---|
| 直接计算原语 | 条件新增 | `Ceil`、`Sin`、`Acos`、`Fmod` 等 | GE 与 AscIR 语义可一一对应，但需补 Loop 和 SoC 门控 |
| 复合表达式 | 条件新增 | `Add/Mul/Ln/Exp/Where/Broadcast` 的组合 | AscIR 无同名原语，但组合可精确表达 GE 算子 |
| Reduction/索引 | 条件新增 | `Any/All/ArgMax/Gather/Split` | 还受 axis、空归约、输出 dtype、rank 和平台限制 |
| Cube/Conv 专用原语 | 沿用已有专用 Lowering | `MatMul*`、`BatchMatMul*`、`Conv2D*` | 不能降成普通 pointwise；已有 `StoreMatMul/StoreConv2D` |
| 内部基础设施 | 不新增 | `Data/Load/Store/Pad/Nop/Nddma` | 由 AscLowerer 或调度阶段生成，不是 GE 计算语义 |
| 专用/测试节点 | 不新增通用 Lowering | `FlashSoftmax`、`VectorFunc` | 需要专用子图或平台实现，不能按同名 GE 算子处理 |
| 副作用或内存语义算子 | 不新增 | `Assign/Hcom/TensorMove/Random*` | 即使基础原语可组合，也不能破坏外部可见语义 |

### 功能需求

#### FR-1：V2 直接逐元素原语接入

**介绍**

V2 独有的数学和逻辑原语是新增 Lowering 的主要候选。它们只能在 `3510/5102` 上按注册
dtype 开放；若产品要求同一图同时覆盖 `2201`，必须保留现有算子路径或使用经验证的 V1
复合公式。

**输入**

GE 算子节点、输入符号 shape、dtype、属性和目标 SoC。

**处理**

| GE/语义候选 | Lowering 公式或 AscIR 映射 | 关键边界 |
|---|---|---|
| `Ceil` | `y[i] = ceil(x[i]) -> AscIR Ceil` | 仅 V2 注册浮点 dtype；保持 NaN、Inf、正负零 |
| `Floor` | `y[i] = floor(x[i]) -> AscIR Floor` | 仅 V2；负数必须向负无穷取整 |
| `Round` | `y[i] = round(x[i]) -> AscIR Round` | 必须核对中点舍入模式；非零 `decimals` 不能直接映射 |
| `Trunc` | `y[i] = trunc(x[i]) -> AscIR Trunc` | 向零取整；覆盖小于 1 的负数和特殊值 |
| `Sin` | `y[i] = sin(x[i]) -> AscIR Sin` | 大输入范围约简精度、NaN/Inf、正负零 |
| `Cos` | `y[i] = cos(x[i]) -> AscIR Cos` | 大输入范围约简精度和 NaN/Inf |
| `Tan` | `y[i] = tan(x[i]) -> AscIR Tan` | 接近 `pi/2+k*pi` 时的溢出和误差 |
| `Sinh` | `y[i] = sinh(x[i]) -> AscIR Sinh` | 大绝对值溢出；不能用低精度 `exp` 组合替代 |
| `Cosh` | `y[i] = cosh(x[i]) -> AscIR Cosh` | 大绝对值溢出，结果非负 |
| `Asin` | `y[i] = asin(x[i]) -> AscIR Asin` | 实数域 `x in [-1,1]`，域外 NaN 行为 |
| `Acos` | `y[i] = acos(x[i]) -> AscIR Acos` | 实数域 `x in [-1,1]`，端点精度 |
| `Atan` | `y[i] = atan(x[i]) -> AscIR Atan` | NaN/Inf、正负零 |
| `Asinh` | `y[i] = asinh(x[i]) -> AscIR Asinh` | 全实数域；大数不能因中间平方溢出 |
| `Acosh` | `y[i] = acosh(x[i]) -> AscIR Acosh` | 实数域 `x >= 1`，`x=1` 和域外行为 |
| `Atanh` | `y[i] = atanh(x[i]) -> AscIR Atanh` | `|x|<1` 有限，`x=+-1` 为 Inf，域外 NaN |
| `Atan2` | `y[i] = atan2(x1[i], x2[i]) -> AscIR Atan2` | 参数顺序、象限、`+-0` 和 Inf 组合 |
| `Exp2` | `y[i] = 2^x[i] -> AscIR Exp2` | 上溢、下溢和低精度次正规数 |
| `Expm1` | `y[i] = exp(x[i])-1 -> AscIR Expm` | AscIR 名称为 `Expm`；接近 0 时必须保留消去精度 |
| `Log2` | `y[i] = log2(x[i]) -> AscIR Log2` | `x=0`、负数、Inf、NaN |
| `Log10` | `y[i] = log10(x[i]) -> AscIR Log10` | 定义域和特殊值同对数语义 |
| `Log1p` | `y[i] = ln(1+x[i]) -> AscIR Log1p` | `x=-1`、`x<-1`、接近 0 的消去精度；现有复合实现可保留给 V1 |
| `Erfc` | `y[i] = 1-erf(x[i]) -> AscIR Erfc` | 必须使用直接原语，不能在大正数区间用 `1-erf` 丢失精度 |
| `Erfcx` | `y[i] = exp(x[i]^2)*erfc(x[i]) -> AscIR Erfcx` | 必须直接映射，禁止显式平方和指数分解 |
| `Lgamma` | `y[i] = ln(abs(Gamma(x[i]))) -> AscIR Lgamma` | 非正整数极点、符号信息不在单输出中 |
| `Digamma` | `y[i] = d(ln Gamma(x))/dx -> AscIR Digamma` | 非正整数极点；需先确认生产 GE 算子原型 |
| `Hypot` | `y[i] = hypot(x1[i],x2[i]) -> AscIR Hypot` | 语义等价于 `sqrt(x1^2+x2^2)`，但必须直接映射以避免溢出/下溢 |
| `Fmod`/`TruncateMod` | `q=trunc(x1/x2); y=x1-q*x2 -> AscIR Fmod` | 除零、符号、整数溢出；不得与 floor-mod 混用 |
| `TruncateDiv` | `y[i] = trunc(x1[i]/x2[i]) -> AscIR TruncDiv` | 负数方向、除零、`INT_MIN/-1` |
| `CopySign` | `y=copysign(abs(x1),x2) -> AscIR CopySign` | 必须按位复制符号，包括 `-0` 和 NaN 符号位；不能改写成普通乘法 |
| `BitwiseNot` | `y = ~x -> AscIR BitwiseNot` | 仅整数 dtype，按位宽截断 |
| `BitwiseOr` | `y = x1 \| x2 -> AscIR BitwiseOr` | 广播、整数 dtype 和有符号位模式 |
| `BitwiseXor` | `y = x1 xor x2 -> AscIR BitwiseXor` | 不能映射到逻辑异或 |
| `LeftShift` | `y = x1 << x2 -> AscIR LShift` | 负移位、移位量大于位宽和有符号溢出语义 |
| `RightShift` | `y = x1 >> x2 -> AscIR RShift` | 有符号数是算术还是逻辑右移必须与 GE 对齐 |
| `LogicalXor` | `y = bool(x1) xor bool(x2) -> AscIR LogicalXor` | 输出为 bool/`UINT8` 的内部表示，非零真值规则 |
| `Fma` | `y = fma(x1,x2,x3) -> AscIR Fma` | FMA 只舍入一次，不能无条件改写为 `x1*x2+x3` |
| `Ceil2Int` | `y = cast_int(ceil(x)) -> AscIR Ceil2Int` | 目标 dtype、NaN/Inf 和越界转换 |
| `Floor2Int` | `y = cast_int(floor(x)) -> AscIR FloorToInt` | AscIR 名称不同，需显式映射目标 dtype |
| `Round2Int` | `y = cast_int(round(x)) -> AscIR RoundToInt` | 中点舍入模式和越界 |
| `Trunc2Int` | `y = cast_int(trunc(x)) -> AscIR TruncToInt` | 向零取整和越界 |

以下 V2 原语不能仅按名字直接接入：

- `Mod`、`Remainder`、`Fmod` 必须先分别对齐 floor、trunc 和语言余数语义。
- `Xor`、`BitwiseXor`、`LogicalXor` 必须按输入输出 dtype 区分。
- `Square` 已有 `x*x` Lowering；是否改用 V2 `Square` 只属于平台优化，不需要新增注册。
- `Log1p` 已有跨平台复合 Lowering；V2 直接原语可作为后续平台特化，不能破坏 V1。

**输出**

通过准入的算子生成单个对应 AscIR 计算节点；平台或 dtype 不匹配时保留原 GE 算子。

#### FR-2：AscIR 组合表达的 GE 算子

**介绍**

AscIR 不要求存在同名节点。只要组成原语在目标平台均可 codegen，且组合语义精确，可新增
复合 Lowering。

**处理**

| GE 候选 | Lowering 公式 | 最终 AscIR 原语 | 边界 |
|---|---|---|---|
| `Adds` | `y=x+cast(value,dtype(x))` | `Scalar/Broadcast + Add` | 属性存在且可转换；整数溢出语义一致 |
| `FloorMod` | `q=floor(x/y); y_out=x-q*y` | `FloorDiv + Mul + Sub` | 除零、负数、`INT_MIN/-1`、NaN/Inf |
| `Softplus` | `max(x,0)+ln(1+exp(-abs(x)))` | `Abs/Neg/Exp/Add/Ln/Maximum` | 浮点；大正负数、NaN/Inf；禁止直接 `ln(1+exp(x))` |
| `Swish` | `y=x*sigmoid(scale*x)` | `Scalar/Mul/Sigmoid/Mul` | `scale` 为有限标量；低精度饱和 |
| `Expand` | 广播轴输入索引为 `0`，等长轴沿用输出索引 | `Broadcast` | target shape 可取得；右对齐广播合法 |
| `MaskedFill` | `y=mask?value:x` | `Broadcast + Where` | mask dtype、三输入广播、未选分支 NaN |
| `SqueezeV3` | 删除指定且等于 1 的轴 | Loop view/index | axes 常量；负轴、重复轴、动态 1 判定 |
| `UnsqueezeV3` | 在指定位置插入大小为 1 的轴 | Loop view/index | axes 常量；按输出 rank 归一化 |
| `StridedSliceV3` | `input_index=begin+output_index*stride` | `Load/Store` 索引表达 | stride 非零；首期不支持负 stride；axes 长度一致 |

这些候选来自 AscIR 组合表达能力和实际 GE 语义，不来自符号化推导清单。

**输出**

生成由多个 AscIR 节点组成的子图。每种 dtype 的完整组合必须通过 codegen 和精度测试。

#### FR-3：Reduction、索引和专用算子

**处理**

| 算子类别 | 结论 | 公式或原因 |
|---|---|---|
| `ReduceAny/ReduceAnyD` | 条件候选 | `y[o]=OR_r(bool(x[o,r]))`；AscIR `Any` 已有 `.Impl`，但 V1/V2 注册 dtype 不含 bool，且 Loop dtype 推导未接通 |
| `ReduceAll/ReduceAllD` | 条件候选 | `y[o]=AND_r(bool(x[o,r]))`；空归约单位元为 `true`，同样需解决 bool 表示 |
| `ArgMax` | 暂不做跨平台通用 Lowering | `argmax_r x[o,r]`；仅 V1 注册，V2 无对应内建原语 |
| `ArgMaxMultiRPhase1/2` | 不注册 GE Lowering | 后端多核归约的内部阶段节点 |
| `Gather/Concat/Split/Transpose` | 沿用已有 Lowering | 已有专用索引和 Store 路径；不能退化为普通 pointwise |
| `MatMul*`/`BatchMatMul*` | 沿用 `StoreMatMul` | `Y[...,m,n]=sum_k(A'[...,m,k]*B'[...,k,n])+bias` |
| `Conv2D*` | 沿用 `StoreConv2D` | 按 stride/pad/dilation/group 执行卷积累加 |
| `FlashSoftmax` | 不新增通用 Softmax Lowering | 注册用途和 codegen 形式是专用/测试路径，不能证明通用 Softmax 语义 |
| AscIR `Pad/RemovePad/Nop` | 不按同名 GE 算子注册 | 属于后端布局、对齐或空操作节点，语义不等于 GE `Pad/Identity` |

`ReduceAny/All` 只有在 bool 输入到 AscIR 注册 dtype 的表示转换、输出 bool 恢复、空归约和
所有目标平台精度均验证后才能注册。

#### FR-4：符号化 shape 配套

**介绍**

当某个候选通过 FR-1 至 FR-3 并准备注册 Lowering 时，检查其动态 shape 路径。缺少符号化
推导时，按该算子的实际 Lowering 支持域补齐；不扫描符号化目录来扩大 Lowering 范围。

**处理**

- 纯一元算子：`shape(y)=shape(x)`。
- 二元/三元逐元素算子：输出 shape 为输入的右对齐广播结果，并生成广播 Guard。
- Reduction：按 axes 和 `keep_dims` 删除或保留归约轴。
- View/索引算子：按实际索引公式生成输出符号维。
- MatMul：断言 K 相等，批次维按右对齐广播。

已确认的现有 Lowering 配套项仍需单独处理：

| 算子 | 符号 shape 公式 | 边界 |
|---|---|---|
| `BatchMatMul` | `out=broadcast(batch(A),batch(B))+[M,N]`，`Ka==Kb` | `adj_x1/adj_x2`、一维补维/降维、rank 1 到 8、批次广播 Guard |
| `MatMulV3` | 二维主路径输出 `[M,N]`，`Ka==Kb`，Bias 最后一维等于 N | 生产属性顺序、一维输入、私有物理格式和 RNN 属性首期回退 |

这两项是具体调用链上的动态 shape 配套修正，不用于定义其他 Lowering 候选。

**输出**

符号 shape、Assert 和 Guard 与 Host InferShape 一致；无法安全表达的输入域返回
`UNSUPPORTED` 并保留原算子。

#### FR-5：不需要通用 Lowering 的算子

以下算子即使可由部分 AscIR 原语组合，也不应新增通用 Lowering：

| 原因 | 算子示例 |
|---|---|
| 前置 Pass 应删除 | `Identity`、`StopGradient` |
| 状态写入/ref/inplace | `Assign`、`AssignAdd`、`Scatter*`、`InplaceIndexAdd` |
| 通信 | `HcomAllReduce` |
| 随机状态 | `RandomUniform*`、`TruncatedNormal` |
| 内存别名和隔离 | `TensorMove`、`ViewCopy` |
| 已有专用高性能路径 | `FlashAttentionScore`、`FusedInferAttentionScore` |

`TensorMove` 和 `ViewCopy` 可能承担生命周期隔离和地址别名语义，不能转换为普通
`Load/Store`。`Identity` 在前置 Pass 后仍保留时，通常也具有控制或边界语义。

#### FR-6：失败回退和可观测性

所有 SoC、dtype、rank、属性、常量输入、符号 shape 和语义检查必须在提交 Loop Kernel
前完成。失败时记录算子名、类型和具体原因，不产生半完成 AscIR 图。

### 非功能需求

#### 可维护性

1. AscIR 能力表从两个注册文件生成或校验，不手工维护另一份无来源清单。
2. GE 到 AscIR 的别名映射显式维护，如 `Expm1 -> Expm`、`LeftShift -> LShift`。
3. 不将 `Mod/Remainder/Fmod`、三种 Xor 等语义不同的原语合并为一个模糊 helper。
4. 同步更新 `docs/autofuse_lowering_supported_operators.md`。

#### 可测试性

每个新增算子至少包含：成功 Lowering、平台或 dtype 回退、特殊值精度、动态 shape 或广播
边界四类用例。

#### 可移植性和平台化要求

GE 公共代码不以芯片宏硬编码分支。通过 AscIR 注册查询或已有后端能力接口判断 SoC 和
dtype。V2 独有原语的 Lowering 在 V1 必须稳定回退。

#### 可靠性

1. 复合公式不得改变 NaN、Inf、正负零、溢出、舍入和除法语义。
2. 不能证明安全的动态关系一律回退。
3. 所有图修改保持原子性。

#### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|---|---|---|
| 静态 Shape | 适用 | 直接按静态 shape、dtype 和 SoC 判定，失败保留原算子 |
| 动态 Shape | 适用 | 使用符号 shape 和 Guard；不把动态维强制转常量 |
| 动态 Shape 静态子图 | 适用 | 只改变子图内 AutoFuse，不修改 v2 到 v1 的数据接口和拆图边界 |
| 离线 ATC | 适用 | 影响编译期融合结果，不修改 OM schema |
| 在线场景 | 适用 | 使用同一注册和回退逻辑，不新增 Session 状态 |
| 存储格式 | 适用 | 物理格式特殊路径未证明等价时回退 |
| 内存冲突 | 适用 | 不 Lowering 内存隔离节点，不绕过 TensorMove 安全判定 |

## 性能

### 模型编译时长

单节点准入检查复杂度为 O(input_num + rank)。能力查询应缓存或使用现有注册表，1000 个
候选节点的合成图编译时长相对基线回退不超过 3%。

### OM 大小和加载占用内存

不新增 OM 字段和常驻运行时数据。成功融合后 OM 大小预期持平或下降，目标回退不超过 1%。

### 执行性能

只有能减少 Kernel 数或中间 Tensor 访问的候选才默认开启。直接原语和复合子图均需与原
算子比较，执行性能不得回退超过 3%。

## 接口设计

### 新增/修改接口描述

不新增公共接口。内部修改点：

| 位置 | 修改 |
|---|---|
| `loop_api.h` | 将选定的 V2 原语从 unimplemented 声明切换为真实 dtype 推导 |
| `asc_overrides.h` | 创建对应 `ascir_op::Xxx`，处理 GE/AscIR 别名 |
| `loop_ops.cpp` | 条件补充 `Any/All` dtype 推导 |
| `lowering_impl.cpp` | 仅注册通过 SoC、dtype、语义、符号 shape 和收益评审的 GE 算子 |
| `infer/*.cc` | 仅为实际选定 Lowering 补配套符号化推导 |

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|---|---|:---:|
| 接口说明 | 是否新增公共接口 | 否 |
| 接口说明 | 是否更新支持清单 | 是 |
| 接口兼容 | 是否改变已有成功路径 | 条件涉及，需回归 |
| 接口兼容 | 老版本是否可执行 | 无新外部接口 |
| 接口约束 | 不满足能力时是否清晰回退 | 是 |
| 接口约束 | 是否需要独立测试 | 是 |

## 软件设计

### 关键数据结构

不新增持久化数据结构。复用 `loop::LoopVar`、`loop::Index`、`Expression`、
`LoweringManager` 和 AscIR 注册表。

建议内部使用只读能力描述：

```text
AscIrCapability {
  op_type,
  soc_versions,
  input_output_dtype_matrix,
  has_att_impl,
  has_codegen_impl
}
```

该结构如已有等价查询接口则直接复用，不新增重复注册表。

### 关键技术和算法

#### AscIR 能力判定

```text
CanUseAscIr(op, soc, dtypes) =
    HasRegistration(op)
 && HasImplForSoc(op, soc)
 && CodegenCreatorIsNotNull(op, soc)
 && DtypesMatchRegisteredMatrix(op, soc, dtypes)
```

复合 Lowering 对最终子图中的每个原语执行该判定。

#### Loop 桥接

选定直接原语后，同时修改 Loop dtype 推导和 `AscOverrides`。只修改 GE 注册而不补这两层
会在 AscLowerer 阶段失败；只补 Loop 桥接而无模型收益，也不应自动增加 GE 注册。

#### 平台回退

V2 独有原语在 `2201` 返回 not-lowering；不得先生成 `ascir_op::Xxx` 再等待 codegen 报错。
`Square`、`Log1p` 等已有 V1 复合公式的算子可继续使用跨平台实现。

#### 流程设计

```mermaid
flowchart TD
    A[读取 AscIR V1/V2 注册和 Impl] --> B[按目标 SoC/dtype 建立原语能力]
    B --> C[从 GE 语义映射直接原语或复合子图]
    C --> D{Loop dtype 和 AscOverrides 已接通}
    D -->|否| D1[补 Loop 桥接]
    D -->|是| E{纯计算且语义完全一致}
    D1 --> E
    E -->|否| Z[保持原算子]
    E -->|是| F{动态 shape 配套是否完整}
    F -->|否| F1[按本算子语义补符号化推导]
    F -->|是| G{目标模型是否有融合收益}
    F1 --> G
    G -->|否| Z
    G -->|是| H[注册受限 Lowering]
    H --> I{当前节点输入组合位于已验证能力矩阵}
    I -->|否| Y[记录原因并回退]
    I -->|是| J[生成 Loop和AscIR子图]
```

### 对子模块的修改

| 子模块 | 修改 |
|---|---|
| AscIR generator | 本需求只读取能力；缺失原语属于独立后端需求 |
| AutoFuse Loop/AscLowerer | 接通被选中的直接原语 |
| AutoFuse Lowering | 增加受限注册、公式实现和回退 |
| Symbolic infer | 只补实际新增/已确认 Lowering 的动态 shape 配套 |
| Tests | 增加 V1/V2、dtype、特殊值、动态 shape 和收益验证 |
| Docs | 更新支持清单及 compiler/infer_shape 架构说明 |

### 错误处理

#### 系统错误

内存分配失败、图损坏等系统错误沿用 `GE_ASSERT` 和现有错误码，不降级为普通回退。

#### 接口错误

平台、dtype、rank、属性或后端能力不满足属于 Lowering 不支持，记录原因并保留原算子。
输入本身非法则按 Host 语义返回错误，不能伪装成能力回退。

## 安全检查

### 编码军规

遵循 Google C++ 风格；控制语句使用大括号；只读访问优先使用不构造智能指针的接口。

### 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|---|---|:---:|
| 资源生命周期 | 不新增线程池、内存池或长期缓存 | 否 |
| 创建新线程 | 全部逻辑运行在现有编译线程 | 否 |

## 兼容性检查

1. 老 OM 加载和执行不受影响。
2. V2 独有 Lowering 在 V1 自动回退，不产生不可 codegen 的 AscIR。
3. 已有 `Square`、`Log1p` 等复合 Lowering 不因 V2 直接原语而失去 V1 支持。
4. 不支持组合继续保留原算子路径。
5. 不修改内存隔离、通信、随机和状态算子的处理方式。

## DT 设计

### 测试边界

测试入口包括 AscIR 注册能力查询、Loop API、`AscOverrides`、
`LoweringManager::Lowering`、符号化推导函数和 AutoFuse 端到端编译。

测试出口校验：

- 目标 SoC 和 dtype 是否命中正确 `.Impl`；
- V2 独有原语在 V1 是否稳定回退；
- Loop 是否生成预期 AscIR 节点；
- 公式、shape、dtype、特殊值和广播是否与原算子一致；
- 复合子图是否整体 codegen；
- 失败时是否保留原算子并输出明确原因。

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|---|---|---|---|
| 功能 | 直接 V2 原语 Lowering | 校验 AscIR 类型、输入关系和 dtype | UT/ST |
| 功能 | 复合 Lowering | 校验完整 AscIR 子图和输出 | UT/ST |
| 平台 | V1/V2 差异 | V2 成功、V1 回退；V1 独有 ArgMax 不误开放 V2 | UT/ST |
| 异常 | dtype/rank/属性不支持 | 校验 not-lowering reason 和原子回退 | UT |
| 精度 | NaN/Inf/正负零/边界/大数 | 与原算子结果比较 | UT/ST |
| 动态 Shape | 广播、Reduction、MatMul Guard | 校验符号 shape、Assert 和回退 | UT/ST |
| 兼容性 | 已有 Lowering 全量回归 | 运行现有 AutoFuse UT/ST | UT/ST |
| 性能 | Kernel 数、编译时长、执行时长 | 代表性模型前后对比 | ST/性能测试 |

重点用例：

1. V1 `VectorFunc` 不得因存在注册名被判定为 codegen 可用。
2. `FlashSoftmax` 不得自动映射通用 `SoftmaxV2`。
3. `Pad/Nop` 不得按名称自动映射 GE `Pad/Identity`。
4. `Mod/Remainder/Fmod/FloorMod` 覆盖正负数和除零，确认商的取整方向。
5. `BitwiseXor/LogicalXor/Xor` 覆盖 dtype 区分。
6. `Round` 覆盖正负半整数，确认中点舍入模式。
7. `Atan2/CopySign` 覆盖 `+-0` 和象限。
8. `Erfc/Erfcx/Hypot/Expm1/Log1p` 覆盖数值稳定区间。
9. `ReduceAny/All` 在 bool 表示问题解决前保持回退。
10. `BatchMatMul/MatMulV3` 覆盖动态 K、批次广播和一维输入。

### 测试框架设计

复用现有 AutoFuse UT/ST、AscIR 直接图测试、符号 shape 函数级 UT 和 eager graph builder，
不新增测试框架。

## 验收标准

1. Lowering 范围来源明确为 `ascir_builtin_ops_v1.cpp` 和
   `ascir_builtin_ops_v2.cpp` 的 `.Impl` 能力，不再使用符号化算子集合定义范围。
2. 文档和实现能区分 V1 82、V2 123、并集 126 个注册原语，并正确处理 V1/V2 独有项。
3. `REG_ASC_IR` 名称、空 creator、SoC 和 dtype 四项均参与能力判定。
4. 每个实际新增 GE Lowering 都有明确公式、最终 AscIR 节点、支持矩阵和边界条件。
5. 内部基础设施、后端阶段节点和专用节点不被机械注册为同名 GE Lowering。
6. V2 独有原语在 V1 稳定回退，不能延迟到 codegen 阶段失败。
7. `Any/All` 在 bool 语义和 Loop dtype 未打通前不注册 Reduction Lowering。
8. 实际新增 Lowering 若缺少动态 shape 配套，则同步补符号化推导；符号化不用于产生候选。
9. 所有新增算子通过成功、平台回退、边界精度和动态 shape 测试。
10. 已有 AutoFuse Lowering UT/ST 无回归，性能满足本文档门限。
11. 实现合入时同步更新 Lowering 支持清单和相关架构文档。

### 设计文档检查结果

- [x] 模板章节：已覆盖简介、总体概述、功能和非功能需求、性能、接口、软件设计、安全、
      兼容性、DT 和验收标准。
- [x] 跨特性交叉影响：已按 `cross_feature_check.md` 分析静态 shape、动态 shape、动态
      shape 静态子图、离线 ATC 和在线场景。
- [x] 关键特性设计原则：已加载 `compiler.md`、`ascend-ir.md`、`infer_shape.md`、
      `tensormove_delete.md`、`memory_conflict.md` 和 `memory-constraints.md`；方案不修改
      运行时和内存分配流程，不突破内存隔离和动态 shape 约束。
