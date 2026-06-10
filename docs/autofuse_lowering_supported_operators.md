# AutoFuse Lowering 支持算子清单

## 1. 统计说明

本文档根据
[`lowering_impl.cpp`](../compiler/graph/optimize/autofuse/autofuse/lowering/op_lowering_impl/lowering_impl.cpp)
中的算子注册项整理。

- 统计口径：通过 `REGISTER_POINTWISE_LOWER`、`REGISTER_REDUCTION_LOWER`、
  `REGISTER_LOWERING_WITH_EXISTED` 或 `REGISTER_LOWERING` 注册到
  `LoweringManager` 的算子类型。
- 当前共注册 **109 个算子类型**。
- “已注册”表示算子存在 lowering 实现，不表示该算子的所有 shape、dtype 和属性组合均能完成 lowering。

## 2. 算子清单

### 2.1 Pointwise 算子

共 **35 个**：

| 算子 | 算子 | 算子 | 算子 |
|---|---|---|---|
| `Abs` | `Add` | `AddV2` | `BitwiseAnd` |
| `Div` | `Equal` | `Erf` | `Exp` |
| `GreaterEqual` | `Greater` | `Less` | `IsNan` |
| `IsFinite` | `LessEqual` | `LogicalAnd` | `LogicalOr` |
| `LogicalNot` | `Maximum` | `Minimum` | `Mul` |
| `NotEqual` | `Neg` | `Pow` | `RealDiv` |
| `Reciprocal` | `Relu` | `Rsqrt` | `Sigmoid` |
| `Sign` | `Sqrt` | `Sub` | `Tanh` |
| `SelectV2` | `FloorDiv` | `Gelu` | |

### 2.2 Reduction 算子

共 **10 个**：

| Reduction 类型 | 算子 |
|---|---|
| Sum | `ReduceSum`, `ReduceSumD` |
| Mean | `ReduceMean`, `ReduceMeanD` |
| Max | `ReduceMax`, `ReduceMaxD` |
| Min | `ReduceMin`, `ReduceMinD` |
| Prod | `ReduceProd`, `ReduceProdD` |

### 2.3 数据变换与索引算子

共 **19 个**：

| 类型 | 算子 |
|---|---|
| Concat | `Concat`, `ConcatD`, `ConcatV2`, `ConcatV2D` |
| Gather | `Gather`, `GatherV2` |
| Tile | `Tile`, `TileD` |
| Slice | `Slice`, `SliceD`, `StridedSlice`, `StridedSliceD`, `StridedSliceV2` |
| Split | `Split`, `SplitD`, `SplitV`, `SplitVD` |
| Transpose | `Transpose`, `TransposeD` |

### 2.4 矩阵乘与卷积算子

共 **8 个**：

| 类型 | 算子 |
|---|---|
| MatMul | `MatMul`, `MatMulV2`, `MatMulV3` |
| BatchMatMul | `BatchMatMul`, `BatchMatMulV2`, `BatchMatMulV3` |
| Conv2D | `Conv2D`, `Conv2DV2` |

### 2.5 其他自定义 Lowering 算子

共 **37 个**：

| 算子 | 算子 | 算子 |
|---|---|---|
| `ClipByValue` | `BiasAdd` | `ZerosLike` |
| `SigmoidGrad` | `Fill` | `AddN` |
| `Square` | `SquaredDifference` | `Cast` |
| `BiasAddGrad` | `BroadcastTo` | `LayerNormBetaGammaBackpropV2` |
| `ReluGrad` | `RsqrtGrad` | `Muls` |
| `SquareSumV1` | `Unsqueeze` | `Squeeze` |
| `DivNoNan` | `LeakyRelu` | `LeakyReluGrad` |
| `Log` | `Pack` | `Reshape` |
| `ExpandDims` | `Select` | `ApplyAdagradD` |
| `ApplyAdamD` | `ApplyGradientDescent` | `Elu` |
| `EluGrad` | `TanhGrad` | `FusedMulAddN` |
| `L2Loss` | `BNInferenceD` | `Axpy` |
| `Log1p` | | |

## 3. 主要限制

以下限制来自 `lowering_impl.cpp` 中的检查逻辑，仅列出影响范围较大的条件。

### 3.1 Reduction

- Reduce axis 必须能从属性或常量输入中取得。
- Axis 输入仅支持 `INT32` 或 `INT64`。
- Reduce axis 必须在输入 rank 范围内。
- 输入 rank 大于 1，且最后两轴的 reduce 状态不一致时，如果尾轴字节数小于 64，
  会跳过 lowering。

### 3.2 Transpose

- 需要启用实验性 transpose lowering。
- 输入 dtype 仅支持 `FLOAT16` 和 `FLOAT32`。
- Normal 模式只支持代码中列出的部分 2D、3D 和 4D permutation。
- Unnormal 模式当前限制 permutation rank 不超过 5。

### 3.3 Gather

- `batch_dims` 必须为 0。
- 不支持 high-performance 模式。
- `GatherV2` 的 axis 必须是常量。
- 非尾轴 Gather 是否支持由后端 `enable_non_tail_gather` 能力决定。

### 3.4 Tile

- `multiples` 必须来自属性或常量输入，dtype 为 `INT32` 或 `INT64`。
- 优先转换为 Broadcast。
- 无法转换为 Broadcast 时，仅支持在一个轴上转换为 Concat。
- 存在动态维度时，Concat multiple 不能超过 6。

### 3.5 Concat

- Concat axis 必须合法并且能够在编译期取得。
- 输出 concat 轴包含的自由符号数量不能超过 16。
- 动态输入数量通常不能超过 32，具体还受后端最大输入数配置影响。

### 3.6 Slice、StridedSlice 与 Split

- Slice、StridedSlice 的切片参数需要满足对应的常量和 stride 限制。
- StridedSlice 当前要求最后一个 stride 为 1，且 stride 不能为负数。
- Split 会根据后端配置转换为 StridedSlice 或普通 Split。
- 普通 Split 对输出数量、输入来源以及尾轴 shape 存在额外限制。

### 3.7 Reshape、Pack 与 ExpandDims

- Reshape 要求 `axis=0`、`num_axes=-1`，主要支持可以表达为 Squeeze 或
  Unsqueeze 的 reshape。
- Pack 在尾轴执行且输入数量超过 16 时不支持 lowering。
- ExpandDims 的 axis 必须是 `INT32` 或 `INT64` 常量输入。

### 3.8 MatMul 与 Conv2D

- MatMul 和 BatchMatMul 可以直接生成对应 loop 操作。
- 当 MatMul 满足 `N=1`、K 为常量且不超过配置上限等条件时，可以转换为
  Pointwise 加 Reduction。
- Conv2D 的输入和 filter 必须均为 4 维。

### 3.9 其他限制示例

- `Cast` 的目标 dtype 不支持 `BOOL`。
- `BiasAdd`、`BiasAddGrad` 的 `data_format` 仅支持 `NHWC` 或 `NCHW`。
- `Log1p` 的输入 dtype 仅支持 `FLOAT16` 和 `FLOAT32`。
- `ZerosLike`、`Fill` 在后继为 Reduction 算子等场景下会跳过 lowering。

## 4. 数量汇总

| 类别 | 数量 |
|---|---:|
| Pointwise | 35 |
| Reduction | 10 |
| 数据变换与索引 | 19 |
| 矩阵乘与卷积 | 8 |
| 其他自定义 Lowering | 37 |
| **合计** | **109** |
