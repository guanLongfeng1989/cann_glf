# AutoFuse Lowering 与符号化推导双向覆盖分析及补齐设计

## 简介

### 目的

本文档对比符号化 shape 推导和 AutoFuse lowering 的算子注册范围，给出双向覆盖原则、
lowering 必要性判断、符号化推导补齐方案、实现公式、边界条件和测试方案。

设计目标不是将所有支持符号化推导的算子无条件注册 lowering，而是从中筛选确实会阻断
高价值融合链、能够由现有 Loop/AscIR 表达、不会破坏状态写入和内存隔离语义的算子。
符号化推导仅说明输出 shape 可推导，不构成新增 lowering 的充分条件。

反向关系采用更严格的规则：已经注册 lowering 的算子必须具有符号化推导，否则 AutoFuse
在动态 shape 下无法可靠取得 Loop 索引所需的输入输出符号 shape。当前反向差集中的
`BatchMatMul` 和 `MatMulV3` 必须补齐符号化推导，但实现范围仍需与 Host InferShape 和
实际 lowering 能力对齐，不通过简单复用注册掩盖 rank、属性或 Bias 语义差异。

### 范围

本文档涉及以下目录：

- `compiler/graph/optimize/symbolic/infer_symbolic_shape/infer/`
- `compiler/graph/optimize/autofuse/autofuse/lowering/`
- `tests/autofuse/`
- `tests/ge/st/testcase/autofuse/`

本文档新增 `BatchMatMul` 和 `MatMulV3` 的符号化 shape 推导，并修正共用矩阵乘 helper
中与 Host InferShape 不一致的输出清空和一维输入降维行为。本文档不修改运行时执行器、
内存分配器、HCCL 引擎和算子原型，不在本期实现复杂训练算子、状态写算子、通信算子和
随机数算子的 lowering。

## 总体概述

### 软件概述

#### 项目介绍

AutoFuse 在 GE 编译阶段将满足条件的原始算子转换为 Loop 表达，并进一步生成 AscendIR
和融合 Kernel。符号化 shape 推导为动态 shape 场景提供符号表达式和 guard，是 lowering
能够取得输入、输出符号 shape 的前置能力。

当前 lowering 注册入口位于
`compiler/graph/optimize/autofuse/autofuse/lowering/op_lowering_impl/lowering_impl.cpp`，
符号化推导注册入口分布在
`compiler/graph/optimize/symbolic/infer_symbolic_shape/infer/*.cc`。

#### 产品环境介绍

本设计适用于开启 AutoFuse 的离线 ATC 编译和在线图编译场景，覆盖静态 shape、动态
shape 以及动静子图混合场景。实现只改变编译期可融合算子范围，不引入新的运行时组件或
设备依赖。

### 软件功能

本设计提供以下能力：

1. 建立符号化推导与 lowering 注册范围的可追溯基线。
2. 将“已支持 lowering 但缺少符号化推导”的反向差集清零，补齐 `BatchMatMul` 和
   `MatMulV3` 的符号化 shape 公式、Guard 和回退边界。
3. 给出 13 个有明确必要性的 lowering 候选，并逐个定义表达公式和支持边界。
4. 对需要模型收益证据、复杂分解、基础能力缺失和不适合通用 lowering 的算子分别给出
   后续路线。
5. 保留 lowering 和符号化推导失败回退机制，任何不满足 shape、dtype、常量输入或后端
   能力约束的节点
   均保持原算子执行。
6. 明确 `Identity`、`StopGradient` 等应由前置优化处理，不新增通用 lowering。

### 设计约束

1. lowering 依赖节点已经完成符号化 shape 推导，无法取得符号 shape 时必须回退。
2. 新增 lowering 必须复用 `LOWERING_WARN_RECORD_REASON` 记录不可 lowering 原因。
3. 不得改变算子对外 shape、dtype、属性、输入输出数量和异常语义。
4. 不得将 ref、inplace、随机状态、通信或内存隔离语义转换为普通纯计算表达式。
5. 不新增公共接口，不修改 OM 格式，不修改运行时内存管理流程。
6. 动态 shape 只使用符号表达式和已有 guard，不在 lowering 中将动态维度强制转为常量。
7. AscIR 后端不支持的 dtype、rank 或索引模式必须在 lowering 阶段显式回退。
8. 每个新增 lowering 必须先证明：该算子在目标模型中实际出现、前后存在可融合节点、
   注册后能减少 Kernel 或中间内存访问，并且没有更合适的前置删除或专用算子路径。
9. 每个已注册 lowering 的算子必须存在符号化推导注册；不能完整对齐 Host InferShape 的
   特殊输入域必须返回 `UNSUPPORTED`，不得生成错误符号 shape。
10. 符号化推导读取属性时必须按生产 IR 属性顺序处理，不以测试图构造器的属性名称或顺序
    代替生产算子原型。

### 假设和依赖关系

1. 假设符号化推导注册集合以
   `IMPL_OP_INFER_SYMBOL_SHAPE_INNER(...)` 为统计口径。
2. 假设 lowering 注册集合以 `REGISTER_POINTWISE_LOWER`、
   `REGISTER_REDUCTION_LOWER`、`REGISTER_LOWERING_WITH_EXISTED` 和
   `REGISTER_LOWERING` 为统计口径。
3. 依赖现有 Loop 的 pointwise、broadcast、reduce、squeeze、unsqueeze 和
   strided-slice 表达能力。
4. 依赖 AscIR 已提供或同步提供 `Ceil`、`Cos`、`Round`、`Sin`、`Any` 和 `All`
   的数据类型推导及后端生成能力。
5. 依赖符号化推导产出的输出 shape 与算子 host InferShape 语义一致。
6. 假设未知秩图输入在进入单算子符号化推导前，已由 symbolizer 根据本次输入实例转换为
   确定 rank 的符号 shape，并由 rank guard 保护。

## AutoFuse Lowering 与符号化推导补齐需求分析和设计

### 整体介绍

#### 现状统计

以当前代码为基线，集合统计如下：

| 统计项 | 数量 | 说明 |
|---|---:|---|
| 支持符号化推导 | 184 | `infer/*.cc` 中的唯一注册算子 |
| 已注册 lowering | 109 | `lowering_impl.cpp` 中的唯一注册算子 |
| 两侧交集 | 107 | 同时支持符号化推导和 lowering |
| 仅符号化推导支持 | 77 | 本设计的分析对象 |
| 仅 lowering 支持 | 2 | `BatchMatMul`、`MatMulV3` |

本设计不以“注册数追平”为目标，也不设置一次性补齐数量。新增算子数量由目标模型命中、
融合链阻断情况、后端支持和性能收益共同决定。但反向差集必须清零：当前
`lowering - symbolic = {BatchMatMul, MatMulV3}`，这两个算子均需补符号化推导。

#### 双向覆盖原则

两个集合的差异不能采用同一种补齐策略：

1. `symbolic - lowering`：符号化推导只证明 shape 可表达。是否新增 lowering 还要判断
   副作用、索引能力、后端支持和模型收益，因此按 A/B/C/D 类评估，不要求差集清零。
2. `lowering - symbolic`：lowering 已声明该算子可进入 AutoFuse，而动态 shape lowering
   依赖符号 shape 构造 Loop。缺少符号化推导属于能力链断点，必须补齐，验收要求差集为空。
3. “补齐符号化推导”不等于无条件接受全部输入。实现必须覆盖 lowering 实际支持且 Host
   InferShape 已定义的输入域；对存储格式私有维度、内部属性或 Loop 后端尚未证明支持的
   组合，应显式返回 `UNSUPPORTED` 并保持原算子路径。
4. 共用 helper 只能复用数学主体，rank 上限、一维补维、输出降维、Bias 约束和属性顺序
   必须按具体算子核对，不能仅增加一条注册宏。

#### 准入原则

算子进入通用 AutoFuse lowering 范围必须同时满足：

1. **shape 可表达**：输出 shape 已有符号化推导，Loop 能使用该符号 shape 建立索引。
2. **语义纯净**：无变量写入、输入原地修改、跨节点可见副作用和随机状态。
3. **索引可表达**：现有 Loop 能表达 pointwise、broadcast、reduce 或规则切片索引。
4. **dtype 可推导**：AscIR 能正确推导输出 dtype，且后端支持目标 dtype。
5. **回退可判定**：不支持的属性、rank、dtype 和动态值可以在改图前被识别。
6. **内存语义安全**：不会消除为冲突隔离、连续内存、子图边界或引用关系保留的拷贝。
7. **存在实际收益**：至少有一个目标模型中，该节点两侧均存在可 lowering 节点，且新增
   lowering 能减少 Kernel 数、中间 Tensor 读写或调度开销。
8. **无更合适路径**：不会被前置 Pass 删除，也不是应由 HCCL、随机数、专用高性能算子
   或内存优化 Pass 处理的节点。

以上准入原则适用于从符号化推导侧新增 lowering。对已经存在 lowering 注册的
`BatchMatMul` 和 `MatMulV3`，新增符号化推导是正确性补齐，不要求额外提供性能收益证据。

#### 差异算子分类

**A 类：有明确必要性的 lowering 候选，共 13 个**

| 子类 | 算子 |
|---|---|
| 标量/逐元素 | `Adds`, `Ceil`, `Cos`, `FloorMod`, `Round`, `Sin`, `Softplus`, `Swish` |
| 广播 | `Expand`, `MaskedFill` |
| 维度和切片 | `SqueezeV3`, `UnsqueezeV3`, `StridedSliceV3` |

这些算子是常见逐元素、广播或已有算子 V3 变体，未注册时会把前后可融合链切成两个
Kernel；其语义能够直接映射到已有 Loop/AscIR。实际编码前仍需从目标模型的
`No lowering registered` 日志中确认命中和链路收益。

**B 类：技术可行但必须先验证收益，共 4 个**

| 子类 | 算子 |
|---|---|
| 布尔归约 | `ReduceAll`, `ReduceAllD`, `ReduceAny`, `ReduceAnyD` |

Loop 和 AscIR 已具有 `ANY`、`ALL` 基础能力，但布尔归约常用于控制判断或图输出，未必
连接可融合计算链。只有目标模型证明确实减少 Kernel 或与前后布尔逐元素算子融合时才实现。

**C 类：按独立需求设计，不纳入本次补齐，共 42 个**

复杂分解类，共 17 个：

| 子类 | 算子 |
|---|---|
| LayerNorm | `AddLayerNorm`, `LayerNorm`, `LayerNormV3`, `LayerNormV4`, `LayerNormXBackpropV2`, `LayerNormXBackpropV3` |
| BatchNorm 训练 | `BNTrainingReduce`, `BNTrainingReduceGrad`, `BNTrainingUpdate`, `BNTrainingUpdateGrad`, `BNTrainingUpdateV3` |
| Softmax 及损失 | `ConfusionSoftmaxGrad`, `SoftmaxCrossEntropyWithLogits`, `SoftmaxGrad`, `SoftmaxGradExt`, `SoftmaxV2`, `SparseSoftmaxCrossEntropyWithLogits` |

这些算子理论上可由 pointwise、reduce 和多输出表达组合实现，但需要单独验证累加 dtype、
epsilon、数值稳定性、多输出关联、训练精度和融合后性能，不纳入首期。

依赖新增 Loop/索引基础能力类，共 25 个：

| 能力缺口 | 算子 |
|---|---|
| ArgReduce/TopK | `ArgMaxWithValue`, `ArgMinWithValue`, `TopKV2` |
| 任意索引读取和拼装 | `DiagPartD`, `DynamicStitch`, `GatherElements`, `GatherNd`, `GatherShapes`, `Index`, `MatrixDiagV2`, `MultisliceConcat`, `SparseToDense` |
| Padding/序列生成 | `Pad`, `PadD`, `PadV3`, `Range`, `Repeat` |
| 广义收缩和卷积反向 | `Einsum`, `Conv2DBackpropFilterD`, `Conv2DBackpropInputD` |
| 变维和多输出 | `FlattenV2`, `Unpack` |
| Segment Reduce | `UnsortedSegmentMax`, `UnsortedSegmentMin`, `UnsortedSegmentSum` |

`Unpack` 不能直接复用当前 `StoreSplit`，因为 `StoreSplit` 要求输入输出 rank 相同，而
`Unpack` 输出 rank 比输入少 1。该类算子应先扩展 Loop 索引和 Store 能力，再逐项设计。

**D 类：明确不需要通用 AutoFuse lowering，共 18 个**

| 排除原因 | 算子 |
|---|---|
| 前置 Pass 应消除 | `Identity`, `StopGradient` |
| 状态写入/ref/inplace | `Assign`, `AssignAdd`, `EmbeddingHashTableLookupOrInsert`, `InplaceIndexAdd`, `ScatterAdd`, `ScatterElements`, `ScatterNdAdd`, `ScatterNdUpdate` |
| 通信 | `HcomAllReduce` |
| 随机状态 | `RandomUniform`, `RandomUniformV2`, `TruncatedNormal` |
| 内存别名和隔离 | `TensorMove`, `ViewCopy` |
| 专用高性能融合算子 | `FlashAttentionScore`, `FusedInferAttentionScore` |

`TensorMove` 和 `ViewCopy` 可能承担生命周期隔离、地址别名或 stride 语义。尤其是内存冲突
处理后保留下来的拷贝节点不能转换为普通 Load/Store。安全删除由现有
`TensorMoveDeletePass` 和内存冲突机制负责。

普通 `Identity` 由 `IdentityPass` 删除，`StopGradient` 由 `StopGradientPass` 删除。仍被
保留的 `Identity` 通常承载控制依赖、子图边界、变量缓存或内存隔离语义，因此不应通过
lowering 绕过前置 Pass 的安全判定。

#### 新增 lowering 的证据门槛

每个候选算子进入开发前必须提供以下证据：

1. 目标模型日志中存在该类型的 `No lowering registered`。
2. 至少一个命中节点的前驱或后继已经 lowering，当前节点确实形成融合边界。
3. 给出新增前后的预计 Kernel 数和中间 Tensor 读写变化。
4. 单算子及融合链精度语义能够与原实现对齐。
5. 后端支持目标 dtype、shape、rank 和对应 AscIR Op。
6. 完成实现后以性能数据决定默认开启、受限开启或不合入。

### 功能需求

#### FR-1：逐元素算子补齐

**功能介绍**

补齐 8 个标量或逐元素算子，并复用现有 pointwise lowering 和广播索引机制。

**输入**

算子节点、输入符号 shape、输入 dtype，以及 `Adds.value`、`Swish.scale` 等属性。

**处理公式和边界**

| 算子 | 数学表达或 AscIR 映射 | 需要 lowering 的原因 | 首期支持边界和回退条件 |
|---|---|---|---|
| `Adds` | `y[i] = x[i] + cast(value, dtype(x))` | 常见标量逐元素算子，可直接接入前后 pointwise 链 | `value` 必须存在且能按原算子规则转换为输入 dtype；不增加 `alpha` 等属性别名；后端不支持的整数、BF16 或量化 dtype 回退 |
| `Ceil` | `y[i] = ceil(x[i])`，映射 AscIR `Ceil` | 单一逐元素原语，未注册会无必要地切断融合链 | 仅开放 AscIR 和代码生成已验证的浮点 dtype；NaN、正负 Inf、正负零行为必须与原算子一致；整数输入不通过“结果不变”推测支持 |
| `Cos` | `y[i] = cos(x[i])`，映射 AscIR `Cos` | 激活和位置编码链中的典型逐元素算子 | 仅开放已验证浮点 dtype；覆盖 NaN/Inf 和大绝对值输入；大输入的范围约简误差超过原算子标准时回退或不默认开启 |
| `FloorMod` | `q = floor(x / y)`，`r = x - q * y`，输出 `r` | 二元广播算子，可与地址计算和逐元素链融合 | 广播必须合法；静态常量除数为 0 时回退；动态除数为 0、`INT_MIN / -1`、浮点 NaN/Inf 的行为必须先证明与原实现一致；不能用截断除法替代 floor 除法 |
| `Round` | `decimals=0` 时映射 AscIR `Round`；概念上 `decimals=d` 为 `round(x*10^d)/10^d` | 常见逐元素算子，直接原语成本低 | 首期仅支持 `decimals=0`；ties-to-even、ties-away 等中点舍入模式必须与原算子一致；非零 `decimals` 存在缩放溢出和精度损失，未有原生支持时回退 |
| `Sin` | `y[i] = sin(x[i])`，映射 AscIR `Sin` | 与 `Cos` 相同，常出现在同一可融合计算链 | 仅开放已验证浮点 dtype；覆盖 NaN/Inf、大绝对值和正负零；范围约简精度不满足标准时不默认开启 |
| `Softplus` | `y = max(x, 0) + ln(1 + exp(-abs(x)))` | 激活链中的复合逐元素算子，分解后可与上下游融合 | 仅支持浮点 dtype；必须验证 `x=+Inf/-Inf/NaN`、大正数、大负数和接近 0 的精度；不能实现为直接 `ln(1+exp(x))`，否则大正数溢出 |
| `Swish` | `y = x * sigmoid(scale * x)` | 典型激活算子，可消除独立激活 Kernel 和中间 Tensor | `scale` 必须存在并能转换为输入 dtype；首期限制为有限标量；验证 `x=0`、大正负数、NaN/Inf 以及低精度下 sigmoid 饱和行为 |

`Adds` 必须读取生产算子定义中的 `value` 属性。`Softplus` 和 `Swish` 仅对后端支持的
浮点 dtype 开放。

现有 `Log1p` lowering 可作为边界处理参考。其数学公式是 `log1p(x)=ln(1+x)`，但当前
实现还针对 `1+x` 舍入为 1、输入为 Inf 等情况增加补偿分支。这说明数学公式等价并不足以
证明 lowering 可用，每个分解算子都必须覆盖浮点消去、溢出和特殊值。

**输出**

输出一个与原节点 shape、dtype 一致的 Loop Store，并允许与相邻 Loop 节点融合。

#### FR-2：广播算子补齐

**功能介绍**

补齐 `Expand` 和 `MaskedFill`。

**输入**

`Expand` 的输入和目标 shape 常量/符号值；`MaskedFill` 的数据、mask 和 value。

**处理公式和边界**

| 算子 | 数学表达或索引映射 | 需要 lowering 的原因 | 首期支持边界和回退条件 |
|---|---|---|---|
| `Expand` | 设输入 rank 为 `r`、输出 rank 为 `R`、右对齐偏移为 `d=R-r`。对输出索引 `o`，输入索引 `p[k] = 0`（输入维 `x[k]=1`）或 `p[k]=o[k+d]`（维度相等） | 与 `BroadcastTo` 同属广播视图，常位于逐元素链前，独立执行会产生多余读写 | target shape 必须有编译期符号值；每个右对齐维必须满足 `x[k]=1` 或 `x[k]=out[k+d]`；目标 rank、前导维和目标值 `0/-1` 的语义必须严格对齐 host InferShape，不能套用 BroadcastTo 规则 |
| `MaskedFill` | 广播后 `y[i] = mask[i] ? value[i] : x[i]`，映射 `Where(mask, value, x)` | Transformer mask 链中的典型逐元素边界，可与前后算子融合 | `mask` 必须为后端支持的布尔类型；`x`、`mask`、`value` 必须可广播到同一输出 shape；value 为标量或 Tensor 时均按原 dtype 转换；NaN value 不得被提前计算或错误传播到未选分支 |

**输出**

生成与符号化推导输出 shape 一致的 Loop Store。

#### FR-3：维度变换和切片算子补齐

**功能介绍**

补齐 `SqueezeV3`、`UnsqueezeV3` 和 `StridedSliceV3`。

**输入**

常量或具有常量符号值的 axes、begin、end、strides，以及输入输出符号 shape。

**处理公式和边界**

| 算子 | 数学表达或索引映射 | 需要 lowering 的原因 | 首期支持边界和回退条件 |
|---|---|---|---|
| `SqueezeV3` | 删除 axes 指定且大小为 1 的维度。输出索引 `o` 映射到输入索引 `p` 时，在被删除轴插入常量 0，其余轴顺序保持不变 | 旧版 `Squeeze` 已支持，V3 仅将 axes 改为输入 Tensor；缺失 V3 会使同一语义因版本不同而切断融合 | axes 缺省时仅删除能够静态证明为 1 的维；axes 必须为常量 `INT32/INT64`；负轴按输入 rank 归一化；重复轴、越界轴、指定维无法证明为 1 时回退 |
| `UnsqueezeV3` | 在 axes 指定位置插入大小为 1 的维度。输入索引等于删除输出索引中新增轴后的剩余部分 | 旧版 `Unsqueeze` 已支持，V3 是等价的输入形式变化 | axes 必须为常量 `INT32/INT64`；负轴按输出 rank 归一化；空 axes 保持原 shape；重复轴、越界轴或输出 rank 超上限时回退 |
| `StridedSliceV3` | 对被切片轴 `a_j`：`p[a_j] = normalize(begin[j]) + o[a_j] * stride[j]`；未列入 axes 的轴 `p[k]=o[k]` | 旧版 `StridedSlice/D/V2` 已支持，V3 增加稀疏 axes 和可选 strides，适合复用现有 slice 融合能力 | begin/end/axes/strides 必须有常量或符号常量值；负 axes 归一化；首期不支持负 stride，沿用末轴 stride 必须为 1 的后端限制；stride=0、轴重复、长度不一致、越界和输出 shape 不一致时回退 |

**输出**

生成与符号化推导输出 shape 一致的 Squeeze、Unsqueeze 或 StoreStridedSlice。实现时还需将
`SqueezeV3`、`UnsqueezeV3` 加入 AutoFuse 的 view 类型集合，避免纯 view 节点被误认为
计算节点而单独生成 Kernel。

#### FR-4：条件候选布尔归约

**功能介绍**

`ReduceAll`、`ReduceAllD`、`ReduceAny` 和 `ReduceAnyD` 仅在目标模型收益验证通过后
进入实现。

**输入**

布尔输入、axis 输入或属性、`keep_dims` 属性和符号 shape。

**处理公式和边界**

| 算子 | 归约公式 | 实现前置条件 | 边界情况 |
|---|---|---|---|
| `ReduceAll`, `ReduceAllD` | `y[o] = AND(x[o,r])`，`r` 遍历被归约轴 | 目标模型中与布尔 pointwise 链相邻且能减少 Kernel | 输入和输出为 bool；空归约集合的单位元为 `true`；空 axes、负轴、重复轴、`keep_dims` 和动态维必须与 host 语义一致 |
| `ReduceAny`, `ReduceAnyD` | `y[o] = OR(x[o,r])`，`r` 遍历被归约轴 | 同上 | 输入和输出为 bool；空归约集合的单位元为 `false`；其余 axis 边界与 `ReduceAll` 一致 |

**输出**

收益成立时复用现有 reduction lowering；否则继续作为外部算子边界，不以注册数量为目标。

#### FR-5：补齐 Lowering 反向差集的符号化推导

**功能介绍**

为已注册 lowering 但缺少符号化推导的 `BatchMatMul`、`MatMulV3` 增加注册和实现。
这两项是必做正确性补齐，不受新增 lowering 的模型收益门槛限制。

**输入**

输入符号 shape、生产 IR 属性、可选 Bias/offset 输入，以及 symbolizer 已生成的 rank/dim
Guard 环境。

**处理公式和 Lowering 对应关系**

设转置或伴随属性处理后的矩阵为 `A'`、`B'`。

| 算子 | 已有 Lowering 计算公式 | 符号 shape 公式 | 实现策略 |
|---|---|---|---|
| `BatchMatMul` | `Y[...,m,n] = sum(k, A'[...,m,k] * B'[...,k,n])`，由 `BatchLowerMatMul` 生成 `StoreMatMul`；批次维按右对齐广播 | 对补维后的 `A`：`M=adj_x1?a[-1]:a[-2]`，`Ka=adj_x1?a[-2]:a[-1]`；对 `B`：`Kb=adj_x2?b[-1]:b[-2]`，`N=adj_x2?b[-2]:b[-1]`；`Ka==Kb`；`out_batch=broadcast(a[:-2],b[:-2])`；输出为 `out_batch+[M,N]`，再按一维输入规则降维 | 抽取/复用 `BatchMatMulV2/V3` 公共 helper，新增 `BatchMatMul` 注册；公共 helper 同步修正输出清空和一维输入后处理 |
| `MatMulV3` | `Y[m,n] = sum(k, A'[m,k] * B'[k,n])`；存在 Bias 时为 `Y[m,n] += bias[n]`；`offset_x`、`offset_w` 和 `opImplMode` 继续作为 `StoreMatMul` 属性/输入传递，不在 lowering 中展开量化修正公式 | 二维主路径：`M=transpose_x1?a[1]:a[0]`，`Ka=transpose_x1?a[0]:a[1]`，`Kb=transpose_x2?b[1]:b[0]`，`N=transpose_x2?b[0]:b[1]`；断言 `Ka==Kb`，输出 `[M,N]`；Bias 非空时断言 `bias[-1]==N` | 新增独立 `InferShape4MatMulV3`，复用二维矩阵乘维度选择 helper，但单独处理生产属性顺序、一维补维、Bias 和私有属性回退 |

**`BatchMatMul` 边界**

1. 输入 rank 与 Host InferShape 对齐为 1 到 8；rank 为 1 时，左输入 `[K]` 补为
   `[1,K]`，右输入 `[K]` 补为 `[K,1]`。
2. 仅左输入为一维时，先得到 `[...,1,N]`，再删除倒数第二维，输出 `[...,N]`；仅右输入
   为一维时删除末维，输出 `[...,M]`；两侧均为一维时按当前 Host 行为保留 `[1,1]`，
   不推测为标量。
3. `Ka`、`Kb` 使用 `ASSERT_SYMBOL_EQ`。批次维从右向左广播：相等时取该维，一侧为 1
   时取另一侧；均为符号且不能静态确定时生成“相等或一侧为 1”的 Guard；静态冲突失败。
4. `adj_x1`、`adj_x2` 必须按生产 IR 的第 0、1 个属性读取，覆盖四种组合。
5. 每次推导前必须 `clear()` 输出维，避免上下文复用时在旧 shape 后追加。
6. `BatchMatMul` 原型没有 Bias，不能因为公共 lowering helper 能收集可选输入而引入
   `BatchMatMulV2/V3` 的 Bias 语义。
7. 零维大小允许按矩阵乘和广播规则传播；rank 0、rank 大于 8、K 静态不等和批次维静态
   不可广播返回失败，不生成错误 Guard。

**`MatMulV3` 边界**

1. 首期必须覆盖公共逻辑 shape 的二维主路径和 Host 已支持的一维补维路径。左一维
   `[K]` 补为 `[1,K]`，右一维 `[K]` 补为 `[K,1]`；仅左一维输出 `[N]`，仅右一维输出
   `[M]`，两侧均一维按 Host 当前行为输出 `[1,1]`。
2. Host 仅在一维长度大于 0 时补维。静态 0 长度和无法证明大于 0 的一维符号维不得直接
   套用补维公式；无法构造等价大于零 Guard 时返回 `UNSUPPORTED`。
3. 生产属性顺序为 `transpose_x1`、`transpose_x2`、`offset_x`、`opImplMode`。shape
   只受前两个属性影响；测试图中使用的 `enable_hf32` 别名不能改变属性索引判断。
4. Bias 只约束最后一维 `N`。Bias 最后一维和 `N` 均可确定且不等时失败；含符号时添加
   相等 Assert。Bias 的其余维不参与输出 shape，保持与 Host 当前实现一致。
5. `offset_w`、`offset_x`、`opImplMode` 不改变输出 shape，但仍由 lowering 原样传递。
6. Host 中存在 x1 三维切片、四维存储格式以及私有 `input_size/hidden_size` 改写权重
   维度的路径。这些路径超出公共逻辑二维原型，且当前 AutoFuse `StoreMatMul` 未证明与
   其物理格式语义等价；首期检测到后返回 `UNSUPPORTED`。后续只有在补充格式和数值
   对齐测试后才能开放，不能按普通二维公式静默推导。
7. 图输入原始 shape 为未知秩时，由 symbolizer 根据本次输入实例生成确定 rank 的符号
   shape 和 rank Guard；单算子函数不自行构造 `[-2]` 输出。
8. 输出维在写入前清空。K 静态不等、Bias N 静态冲突、属性缺失和不支持 rank 返回失败
   或 `UNSUPPORTED`，不得继续进入 lowering。

**输出**

两项新增符号化推导注册成功后，当前基线的 `lowering - symbolic` 差集为空。支持输入域
产出与 Host InferShape 一致的符号 shape、Assert 和 Guard；不支持的特殊域保留原算子
路径。

#### FR-6：失败回退和可观测性

**功能介绍**

确保扩大注册范围后不把不支持场景变成编译失败。

**输入**

无法满足常量、dtype、rank、属性、内存语义或后端能力约束的节点。

**处理**

所有限制在修改图结构和提交 Loop Kernel 前检查，使用
`LOWERING_WARN_RECORD_REASON` 记录节点名、算子类型和具体原因。

**输出**

返回现有 lowering 不支持路径，由后续引擎选择原算子实现，不产生半完成的 Loop 图。

### 非功能需求

#### 可维护性

1. 同类算子复用现有注册宏和 helper，不为单个算子建立新的管理框架。
2. V3 算子参数解析与现有 Squeeze、Unsqueeze、StridedSlice helper 共用归一化逻辑。
3. 每个新增注册项至少有一个成功用例和一个回退用例。
4. 同步更新 `docs/autofuse_lowering_supported_operators.md`。
5. 矩阵乘公共 helper 只承载共享维度计算，具体算子的属性、rank 和可选输入策略由包装
   函数显式给出。

#### 可靠性

1. 所有常量输入均检查输入存在性、dtype、元素个数和轴范围。
2. 分解表达式必须与算子定义的 NaN、Inf、取整和除法语义一致。
3. 不能证明安全的动态关系一律回退，不通过猜测生成索引。
4. 已注册 lowering 的算子不得因缺少符号化推导而跳过动态 shape 能力链；新增矩阵乘
   推导必须产生 K 相等 Assert 和批次广播 Guard。

#### 特性交叉影响

| 场景 | 分析结论 | 验证方式 |
|---|---|---|
| 静态 shape | 直接使用静态符号值，不改变常规 InferShape 结果 | UT 覆盖固定 rank、空轴、负轴和广播 |
| 动态 shape | 使用符号 shape 和已有 guard，不固化动态维度；矩阵乘增加 K 相等 Assert、Batch 广播 Guard 和输入 rank Guard | ST 覆盖动态 batch/动态非尾轴、动态 M/K/N 和动态批次广播 |
| 动静子图 | 不为 `Identity` 注册 lowering；其余候选按子图内独立图处理 | 验证前置 Pass 保留的 Identity 不进入 AutoFuse，覆盖动静切图 ST |
| 离线 ATC | 不依赖设备运行态，不修改 OM 格式 | ATC 编译和 OM 加载回归 |
| 在线场景 | 不新增全局状态和缓存，注册行为与离线一致 | 在线图编译和执行回归 |
| 存储格式 | `MatMulV3` 三维切片、四维物理格式和私有 RNN 属性首期显式回退，不将物理 shape 当逻辑二维 shape | 构造特殊 rank/私有属性用例，校验返回 `UNSUPPORTED` 且原算子保留 |

本设计不修改符号 shape guard 生成、不修改图拆分边界、不修改格式推导。新增 Loop 节点仍在
AutoFuse 原有阶段内处理，无法融合时走现有回退路径。

## 性能

### 模型编译时长

新增检查均为单节点局部处理，复杂度为 O(rank) 或 O(input_num)，不增加全图扫描。以
1000 个候选节点的合成图验证编译时长，目标相对基线回退不超过 3%。

### OM 大小和加载占用内存

不新增 OM 数据结构和常驻表。成功融合时原算子数量减少，OM 大小预期持平或下降。代表性
模型的 OM 大小和加载 Host 内存目标相对基线回退不超过 1%。

### 执行性能

本设计不增加运行时 GE 调度逻辑。成功 lowering 的算子进入融合 Kernel，可减少 Kernel
下发和中间张量读写。单算子和融合链均需对比原算子路径，执行性能目标是不出现超过 3%
的回退；若分解后的 `Softplus`、`Swish` 或 `FloorMod` 慢于原高性能实现，则通过后端能力
或收益门槛限制 lowering。

## 接口设计

### 新增/修改接口描述

不新增公共接口。内部修改如下：

| 接口/位置 | 修改内容 |
|---|---|
| `loop_api.h` | 将 `Ceil`、`Cos`、`Round`、`Sin` 从未实现 pointwise 声明切换为可推导声明 |
| `asc_overrides.h` | 将上述算子映射到对应 AscIR Op |
| `loop_ops.cpp::ReduceInferDataType` | 仅在布尔归约收益验证通过后增加 `ANY`、`ALL` dtype 推导 |
| `lowerings.h::reduce_types` | 仅在布尔归约实现时增加四个算子类型 |
| `lowering_impl.cpp` | 只增加通过证据门槛的 A 类候选注册和局部参数检查，最多 13 个 |
| StridedSlice helper | 增加 V3 axes/strides 归一化能力，保持已有接口兼容 |
| `infer/matmul_ops.cc` | 新增 `BatchMatMul`、`MatMulV3` 符号推导注册；抽取矩阵乘公共维度 helper，并修正批量矩阵乘输出清空和一维降维 |

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
|---|---|:---:|
| **接口说明** | 接口是否需要评审，评审需关注接口兼容和接口约束 | 否，无公共接口 |
| **接口说明** | 是否需要补充资料说明 | 是，更新 lowering 支持清单 |
| **接口说明** | 是否明确接口原型、功能、返回值 | 是，内部接口沿用现有约定 |
| **接口兼容** | 修改前后行为是否发生变化，是否通知相关组件 | 是，仅扩大成功 lowering 范围 |
| **接口兼容** | 新接口在老版本上是否能正常工作 | 否，无新外部接口 |
| **接口兼容** | 是否涉及使用场景、调用时序约束 | 是，必须位于符号化推导之后 |
| **接口约束** | 不满足约束时是否能清晰报错 | 是，记录 not-lowering reason |
| **接口约束** | 是否需要单独测试用例 | 是，见 DT 设计 |

## 软件设计

### 关键数据结构

不新增持久化数据结构。复用以下结构：

| 数据结构 | 用途 |
|---|---|
| `loop::LoopVar` | 表达逐元素、广播和复合计算 |
| `loop::ReduceType` | 条件候选布尔归约复用已有 `ANY`、`ALL` 枚举 |
| `loop::Index` / `Expression` | 表达动态 shape 下的索引和维度 |
| `StrdedSliceIndexInputs` | 保存归一化后的 begin、end 和 stride |
| `StridedSliceMaskAttr` | 继续服务旧版 StridedSlice，不用于 V3 axes 语义 |

### 关键技术/算法

#### Pointwise 后端接入

`Ceil`、`Cos`、`Round`、`Sin` 当前 Loop API 和 `AscOverrides` 中为未实现占位。实现时将
其数据类型推导切换为对应 AscIR Op，并在 `AscOverrides` 中调用
`AscOp<ascir_op::Xxx>`。注册 lowering 前必须先验证 AscIR 注册、后端代码生成和 dtype
矩阵完整。

#### 数值稳定分解

`Softplus` 不使用直接 `ln(1 + exp(x))`，避免大正数溢出。计算式为：

```text
max(x, 0) + ln(1 + exp(-abs(x)))
```

`FloorMod` 使用 `x - FloorDiv(x, y) * y`，要求 `FloorDiv` 的符号和 dtype 语义与原算子
一致。除数为零、整数溢出和浮点特殊值行为通过精度用例与原算子对齐。

#### 不实现 Identity 和 StopGradient Lowering

`IdentityPass` 和 `StopGradientPass` 已负责删除无语义负担的节点。前置 Pass 后仍存在的
`Identity` 需要按控制依赖、子图边界、变量缓存或内存隔离节点处理，不再增加第二套
`IsPureIdentityForLowering` 判断，避免两个模块的安全标准不一致。

#### V3 轴归一化

对 axes 输入统一执行：

1. 从常量 Tensor 或符号常量值读取 `INT32`/`INT64` 数据。
2. 负轴按目标 rank 归一化。
3. 检查越界和重复。
4. `UnsqueezeV3` 按输出 rank 归一化，`SqueezeV3` 按输入 rank 归一化。
5. `StridedSliceV3` 将稀疏 axes 映射为完整 rank 的 start 和 stride。

#### BatchMatMul 符号 shape 算法

实现将当前 `InferShape4BatchMatMulV2` 重构为“公共主体 + 算子注册”：

1. 保存左右输入是否为一维，并按 Host 规则分别补为 `[1,K]` 和 `[K,1]`。
2. 根据 `adj_x1/adj_x2` 选择 `M/Ka/Kb/N`，对 `Ka==Kb` 添加 Assert。
3. 将较短 rank 的批次维右对齐，逐维执行相等/一侧为 1 的广播判断并添加 Guard。
4. 清空输出后写入批次维、`M`、`N`。
5. 按保存的一维标志执行输出降维；两侧均一维时不降维，保持 Host 的 `[1,1]`。
6. `BatchMatMul`、`BatchMatMulV2`、`BatchMatMulV3` 注册到同一公共主体；如果三者后续
   Host 语义分化，再通过薄包装函数传入策略，不在主体中按字符串猜测类型。

该修改会修正当前公共函数只补输入维、不执行一侧一维输出降维，以及复用输出上下文时
未先清空的风险。

#### MatMulV3 符号 shape 算法

`MatMulV3` 不直接注册到现有 `InferShape4MatMul`，按以下顺序实现独立包装函数：

1. 校验生产 IR 前两个属性为 `transpose_x1/transpose_x2`。
2. 对公共二维路径调用共享的 `InferMatMul2DDims`，获得 `M/Ka/Kb/N`。
3. 对 Host 支持且能证明长度大于 0 的一维输入执行补维，并在输出后执行一侧降维。
4. 对 `Ka==Kb` 和 Bias 最后一维等于 `N` 添加 Assert；输出总是优先使用矩阵输入得到的
   `M/N` 表达式，Bias 只提供约束，不替换表达式来源。
5. 检测三维切片、四维物理格式、`input_size/hidden_size` 私有属性；首期返回
   `UNSUPPORTED`，避免符号 shape 与 `StoreMatMul` 实际索引域不一致。
6. `offset_x`、`opImplMode` 和 `offset_w` 不参与 shape 计算。

二维维度选择 helper 可供 `MatMul`、`MatMulV2`、`MatMulV3` 复用，但现有
`MatMul/MatMulV2` 的支持范围不在本次扩展，避免顺带改变既有行为。

#### 回退原子性

lowering 检查阶段不得先改边或写入部分 Loop Kernel。所有输入解析、约束检查和后端能力
检查成功后，再调用 `loop::Store` 或 `SetLoopKernel` 提交结果。

### 流程设计

```mermaid
flowchart TD
    A[目标模型统计 No lowering registered] --> B{确实阻断可融合链且有收益}
    B -->|否| Z[保持原算子]
    B -->|是| C{语义纯净且无更合适处理路径}
    C -->|否| Z
    C -->|是| D[注册受限 lowering]
    D --> E[读取符号 shape/dtype/属性/常量输入]
    E --> F{Loop/AscIR 和后端能力满足}
    F -->|否| Y[记录 not-lowering reason]
    F -->|是| G[按公式构建 Loop 表达和索引]
    G --> H{输出 shape/dtype 和边界校验通过}
    H -->|否| Y
    H -->|是| I[提交 Loop Store/Kernel]
    Y --> Z
```

反向差集补齐流程：

```mermaid
flowchart TD
    A[扫描 lowering 注册集合] --> B[扫描符号化推导注册集合]
    B --> C[计算 lowering - symbolic]
    C --> D{差集是否为空}
    D -->|是| Z[覆盖校验通过]
    D -->|否| E[核对 REG_OP 与 Host InferShape]
    E --> F[定义公式/属性顺序/Guard/回退域]
    F --> G[实现符号化推导并增加 UT/ST]
    G --> H{支持域与 Host 一致且特殊域安全回退}
    H -->|否| E
    H -->|是| I[重新计算集合差异]
    I --> D
```

### 对子模块的修改

| 子模块/文件 | 修改 |
|---|---|
| `lowering/op_lowering_impl/lowering_impl.cpp` | 为通过证据门槛的 A 类候选新增注册、分解实现和准入检查 |
| `lowering/asc_lowerer/loop_api.h` | 开放 4 个 pointwise Loop API |
| `lowering/asc_lowerer/asc_overrides.h` | 实现 4 个 AscIR 映射 |
| `lowering/asc_lowerer/loop_ops.cpp` | 布尔归约收益成立时完善 dtype 推导 |
| `lowering/lowerings.h` | 布尔归约收益成立时完善 reduce 类型集合 |
| `lowering/op_helper/stridedslice.*` | 增加 V3 参数归一化 helper |
| `symbolic/infer_symbolic_shape/infer/matmul_ops.cc` | 新增 `BatchMatMul`、`MatMulV3` 注册和实现，修正公共 BatchMatMul 一维后处理 |
| `tests/ge/ut/ge/graph/optimize/symbolic/symbolic_shape_infer_func_unittest.cc` | 增加两个算子的符号 shape、Assert、Guard 和回退 UT |
| `tests/autofuse/` | 增加 lowering、Loop API 和 AscBackend UT |
| `tests/ge/st/testcase/autofuse/` | 增加端到端融合及动态 shape ST |
| `docs/autofuse_lowering_supported_operators.md` | 更新支持数量、算子和限制 |
| `docs/architecture/modules/compiler/compiler.md` | 实现完成后补充 AutoFuse lowering 范围说明 |
| `docs/architecture/features/infer_shape.md` | 实现完成后补充符号推导与 lowering 的边界关系 |

### 错误处理

#### 系统错误

本设计不新增资源分配和线程。内存分配失败、图结构为空等系统错误沿用现有
`GE_ASSERT`/`GE_WARN_ASSERT_GRAPH_SUCCESS` 处理。不得将系统错误降级为普通回退。

#### 接口错误

无外部接口错误码。常量缺失、dtype 不支持、轴越界、重复轴、后端能力不足和内存语义
不安全属于 lowering 不支持条件，记录明确原因后回退，不影响整图编译。

符号化推导中，静态非法输入如 K 不相等、批次维不可广播、Bias N 冲突返回失败；Host
支持但首期 AutoFuse 尚未证明安全的物理格式或私有属性路径返回 `UNSUPPORTED`。两者
不得混用：非法输入不能伪装成能力回退，能力缺口也不能升级为整图编译失败。

## 安全检查

### 编码军规

遵循项目现有 Google C++ 风格、错误处理宏和日志规范。所有 `if`、`for`、`while` 使用
大括号，优先使用不构造智能指针的只读访问接口。

### 编码检查项

| **检查项** | **检查项说明** | **是否涉及** |
|---|---|:---:|
| **是否涉及资源生命周期管理** | 不新增线程池、内存池、缓存或长期资源 | 否 |
| **是否创建新线程** | 全部逻辑运行在现有编译线程 | 否 |

## 兼容性检查

1. 老 OM 在新版本中的加载和执行不受影响。
2. 不修改 OM schema、AscBackend 节点外部契约和运行时接口。
3. 同一模型在新版本重新编译时可能产生更多融合 Kernel，这是预期行为。
4. 不支持组合继续保留原算子路径，保证编译行为向后兼容。
5. `Identity`、`StopGradient`、`TensorMove`、HCCL 和状态写算子不新增通用 lowering，
   确保控制、内存和副作用语义不因扩大范围而变化。
6. `BatchMatMulV2/V3` 共享 helper 的一维输出降维修正需要与 Host InferShape 对齐验证；
   该变化修复错误符号 shape，不保留旧的错误输出作为兼容行为。

## DT 设计

### 测试边界

测试入口包括符号化 shape 注册函数、`LoweringManager::Lowering`、Loop API 的
dtype/shape 推导和 AutoFuse 端到端编译。测试出口校验：

- Lowering 注册集合是否全部包含在符号化推导注册集合中。
- 矩阵乘输出符号 shape、Assert 和 Guard 是否与 Host InferShape 对齐。
- lowering 是否按预期成功或回退。
- 生成的 Loop/AscIR 类型和输入关系是否正确。
- 输出 shape、dtype 和数值结果是否与原算子一致。
- 动态 shape guard、融合节点数量和原算子回退路径是否正确。

外部算子 Kernel 和 HCCL 不打桩；UT 使用现有图构造器和后端 stub。

### 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
|---|---|---|---|
| **功能** | 经收益评审批准的 A 类候选正常 lowering | 静态 shape、动态 shape、常量轴、负轴、多轴、广播 | UT/ST |
| **功能** | `BatchMatMul`、`MatMulV3` 符号化推导 | 四种转置组合、一维补维/降维、动态 M/K/N、批次广播、Bias | UT/ST |
| **异常** | 非常量轴、重复/越界轴、不支持 dtype/rank/stride | 校验回退和 not-lowering reason | UT |
| **异常** | 矩阵乘 K/Bias 冲突、非法广播、特殊物理 rank/私有属性 | 校验失败或 `UNSUPPORTED` 分类正确，原算子不被错误 lowering | UT/ST |
| **精度** | `FloorMod`、`Softplus`、`Swish`、布尔归约 | 对比原算子，覆盖零、负数、NaN、Inf、边界值 | UT/ST |
| **兼容性** | 已有 109 个 lowering 全部具备符号推导且无回归 | 集合扫描加现有 AutoFuse lowering 全量 UT/ST | UT/ST |
| **特性交叉** | 动态 shape、子图、内存隔离、离线和在线 | 验证前置 Pass 保留的 Identity 不注册 lowering、动态轴回退、ATC/在线编译 | UT/ST |
| **性能** | 编译时长、OM 大小、融合链执行性能 | 1000 节点合成图和代表性网络对比 | ST/性能测试 |

重点用例：

1. `Identity`、`StopGradient` 不存在 lowering 注册；验证普通节点由前置 Pass 消除，
   保留节点仍走原算子路径。
2. `SqueezeV3` axes 缺省、空 Tensor、负轴和动态值场景。
3. `UnsqueezeV3` 空 axes、重复轴、负轴和多轴乱序场景。
4. `StridedSliceV3` axes/strides 缺省、稀疏 axes、负 begin 和不支持负 stride。
5. 布尔归约只有收益评审通过后才增加 keep_dims、空 axis、D/非 D 变体和 bool dtype 用例。
6. `Expand` 目标 rank 大于、小于和等于输入 rank，以及不兼容维度。
7. `MaskedFill` mask/value 广播和不支持 mask dtype。
8. `Ceil`、`Cos`、`Round`、`Sin` 的 AscIR dtype 推导和后端生成。
9. `BatchMatMul` 覆盖 rank 1/2/多批次、左右单独一维、两侧一维、四种 `adj`、批次维
   相等/一侧为 1/符号 Guard/静态冲突、K Assert 和输出上下文复用。
10. `BatchMatMulV2/V3` 增加单侧一维回归用例，确认共享 helper 修正后分别得到 `[N]`
    和 `[M]`，两侧一维仍为 `[1,1]`。
11. `MatMulV3` 覆盖二维四种 transpose、一维左右补维、动态 K Assert、Bias N Assert、
    无 Bias、`offset_w` 存在但不影响 shape，以及 rank 3/4 和私有属性的回退。
12. 端到端构造 `BatchMatMul`、`MatMulV3` 动态 shape 图，确认节点取得符号输出 shape，
    满足 lowering 条件时进入 AutoFuse，不满足特殊域条件时保留原节点。

### 测试框架设计

现有 AutoFuse UT/ST 框架满足测试要求，不新增测试框架。复用：

- lowering manager 节点级 UT。
- `symbolic_shape_infer_func_unittest.cc` 符号 shape 函数级 UT。
- Loop API 和 AscBackend UT。
- `tests/autofuse/framework/eager_style_graph_builder/` 图构造器。
- `tests/ge/st/testcase/autofuse/` 端到端测试入口。

## 验收标准

1. 77 个仅符号化算子均完成“需要、条件需要、独立需求、不需要”分类，分类总数无遗漏。
2. 当前 2 个仅 lowering 算子 `BatchMatMul`、`MatMulV3` 均完成符号化推导注册、公式、
   Guard、边界和 UT/ST，`lowering - symbolic` 差集为 0。
3. 以当前快照且尚未新增 A/B 类 lowering 为前提，补齐后统计应为：符号化推导 186、
   lowering 109、交集 109、仅符号化 77、仅 lowering 0；后续数量变化仍必须保持
   `lowering ⊆ symbolic`。
4. 每个实际新增 lowering 的算子都有目标模型命中、融合链阻断和预期收益证据，不以注册
   总数作为验收目标。
5. 13 个 A 类候选均给出公式或索引映射、dtype/shape/属性限制和特殊值边界；实际只实现
   通过收益评审的子集。
6. 所有新增算子至少包含成功、动态 shape 或边界、回退三类用例。
7. 不支持场景不导致整图编译失败，日志可定位具体回退原因。
8. `Identity`、`StopGradient`、`TensorMove`、`ViewCopy` 不新增通用 lowering。
9. 现有 AutoFuse lowering UT/ST 全量通过，已有 109 个算子无行为回归。
10. 精度用例与原算子结果满足现有测试误差标准。
11. 编译时长、OM 大小和执行性能满足本文档性能门限。
12. 实现合入时同步更新 lowering 支持清单和相关架构文档。

### 设计文档检查结果

- [x] 模板章节：已按 `docs/guidelines/design_document_template.md` 覆盖简介、总体概述、
      功能和非功能需求、性能、接口、软件设计、安全、兼容性、DT 和验收标准。
- [x] 跨特性交叉影响：已按 `docs/guidelines/cross_feature_check.md` 分析静态 shape、
      动态 shape、动静子图、存储格式、离线 ATC 和在线场景。
- [x] 关键特性设计原则：已加载 `infer_shape.md`、`compiler.md`、`ascend-ir.md`、
      `tensormove_delete.md`、`memory_conflict.md` 和 `memory-constraints.md`。方案不修改
      内存分配阶段，不突破符号推导、AutoFuse 阶段顺序和内存隔离约束。
