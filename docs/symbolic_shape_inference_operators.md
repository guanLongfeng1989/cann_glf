# 符号化 Shape 推导算子统计

## 概览

- **总数**: 184 个算子
- **实现路径**: `compiler/graph/optimize/symbolic/infer_symbolic_shape/infer/`
- **更新日期**: 2026-05-18

## 按类别统计

| 类别 | 数量 | 算子列表 |
|------|------|----------|
| 广播类 (BroadcastCommon) | 29 | Add, Pow, AddV2, Mul, Less, Sub, RealDiv, Equal, NotEqual, Greater, Maximum, Minimum, LogicalAnd, LogicalOr, Div, LessEqual, SquaredDifference, GreaterEqual, DivNoNan, LeakyReluGrad, ReluGrad, ConfusionSoftmaxGrad, BitwiseAnd, FloorDiv, FloorMod, EluGrad, SoftmaxGrad, TanhGrad, Axpy |
| 元素级操作 (ElementWise) | 52 | Abs, SoftmaxV2, Relu, Elu, HcomAllReduce, SigmoidGrad, IsNan, Sign, Exp, Cast, LogicalNot, Neg, Sqrt, Rsqrt, ZerosLike, Sigmoid, BiasAdd, Square, Erf, Reciprocal, LeakyRelu, Tanh, RsqrtGrad, Muls, Identity, TensorMove, Log, Log1p, SoftmaxGradExt, IsFinite, StopGradient, ApplyGradientDescent, AssignAdd, BNTrainingReduceGrad, Gelu, FusedMulAddN, Softplus, BNInferenceD, Adds, Round, ScatterAdd, ScatterNdAdd, ScatterNdUpdate, InplaceIndexAdd, ViewCopy, Cos, ScatterElements, Swish, Sin, MaskedFill, Ceil |
| Reduce类 | 14 | ReduceSum, ReduceMax, ReduceMin, ReduceProd, ReduceMean, ReduceAll, ReduceAny, ReduceSumD, ReduceMaxD, ReduceMinD, ReduceProdD, ReduceMeanD, ReduceAllD, ReduceAnyD |
| 维度操作 (Dim Manipulation) | 5 | Squeeze, SqueezeV3, Unsqueeze, UnsqueezeV3, ExpandDims |
| Concat类 | 4 | Concat, ConcatD, ConcatV2, ConcatV2D |
| 卷积类 (Conv) | 4 | Conv2DBackpropInputD, Conv2DBackpropFilterD, Conv2D, Conv2DV2 |
| Gather类 | 5 | GatherShapes, GatherV2, Gather, GatherNd, GatherElements |
| LayerNorm类 | 7 | LayerNorm, AddLayerNorm, SoftmaxCrossEntropyWithLogits, LayerNormXBackpropV3, LayerNormXBackpropV2, LayerNormBetaGammaBackpropV2, LayerNormV3 |
| MatMul类 | 4 | MatMul, MatMulV2, BatchMatMulV2, BatchMatMulV3 |
| Split类 | 4 | Split, SplitV, SplitD, SplitVD |
| StridedSlice类 | 4 | StridedSliceD, StridedSlice, StridedSliceV2, StridedSliceV3 |
| BN类 | 5 | BNTrainingReduce, BNTrainingUpdate, BNTrainingUpdateV3, BNTrainingUpdateGrad, AddN |
| 其他 | 47 | ArgMaxWithValue, ArgMinWithValue, DiagPartD, DynamicStitch, Einsum, ClipByValue, EmbeddingHashTableLookupOrInsert, Expand, BroadcastTo, Fill, FlashAttentionScore, FlattenV2, FusedInferAttentionScore, Index, MatrixDiagV2, MultisliceConcat, ApplyAdagradD, ApplyAdamD, SquareSumV1, Pack, Unpack, Pad, PadD, PadV3, Range, Repeat, Reshape, Select, SelectV2, Slice, SliceD, SparseSoftmaxCrossEntropyWithLogits, SparseToDense, Tile, TileD, TopKV2, Transpose, TransposeD, TransposeV2, UnsortedSegmentMax, UnsortedSegmentMin, UnsortedSegmentSum, Assign, L2Loss, RandomUniform, TruncatedNormal, BiasAddGrad, LayerNormV4 |

## 完整算子列表

| 序号 | 算子名称 | 推导函数 | 源文件 |
|------|----------|----------|--------|
| 1 | AddN | InferShape4DynamicBroadcast | addn.cc |
| 2 | ArgMaxWithValue | InferShape4ArgWithValue | arg_max_with_value.cc |
| 3 | ArgMinWithValue | InferShape4ArgWithValue | arg_max_with_value.cc |
| 4 | BNTrainingReduce | InferShape4BNTrainingReduce | bn_ops.cc |
| 5 | BNTrainingUpdate | InferShape4BNTrainingUpdate | bn_ops.cc |
| 6 | BNTrainingUpdateV3 | InferShape4BNTrainingUpdate | bn_ops.cc |
| 7 | Add | InferShape4BroadcastCommon | broadcast.cc |
| 8 | Pow | InferShape4BroadcastCommon | broadcast.cc |
| 9 | AddV2 | InferShape4BroadcastCommon | broadcast.cc |
| 10 | Mul | InferShape4BroadcastCommon | broadcast.cc |
| 11 | Less | InferShape4BroadcastCommon | broadcast.cc |
| 12 | Sub | InferShape4BroadcastCommon | broadcast.cc |
| 13 | RealDiv | InferShape4BroadcastCommon | broadcast.cc |
| 14 | Equal | InferShape4BroadcastCommon | broadcast.cc |
| 15 | NotEqual | InferShape4BroadcastCommon | broadcast.cc |
| 16 | Greater | InferShape4BroadcastCommon | broadcast.cc |
| 17 | Maximum | InferShape4BroadcastCommon | broadcast.cc |
| 18 | Minimum | InferShape4BroadcastCommon | broadcast.cc |
| 19 | LogicalAnd | InferShape4BroadcastCommon | broadcast.cc |
| 20 | LogicalOr | InferShape4BroadcastCommon | broadcast.cc |
| 21 | Div | InferShape4BroadcastCommon | broadcast.cc |
| 22 | LessEqual | InferShape4BroadcastCommon | broadcast.cc |
| 23 | SquaredDifference | InferShape4BroadcastCommon | broadcast.cc |
| 24 | GreaterEqual | InferShape4BroadcastCommon | broadcast.cc |
| 25 | DivNoNan | InferShape4BroadcastCommon | broadcast.cc |
| 26 | LeakyReluGrad | InferShape4BroadcastCommon | broadcast.cc |
| 27 | ReluGrad | InferShape4BroadcastCommon | broadcast.cc |
| 28 | ConfusionSoftmaxGrad | InferShape4BroadcastCommon | broadcast.cc |
| 29 | BitwiseAnd | InferShape4BroadcastCommon | broadcast.cc |
| 30 | FloorDiv | InferShape4BroadcastCommon | broadcast.cc |
| 31 | FloorMod | InferShape4BroadcastCommon | broadcast.cc |
| 32 | EluGrad | InferShape4BroadcastCommon | broadcast.cc |
| 33 | SoftmaxGrad | InferShape4BroadcastCommon | broadcast.cc |
| 34 | TanhGrad | InferShape4BroadcastCommon | broadcast.cc |
| 35 | Axpy | InferShape4BroadcastCommon | broadcast.cc |
| 36 | ClipByValue | InferShape4BroadcastInputThree | clipbyvalue.cc |
| 37 | Concat | InferShape4Concat | concatv2d.cc |
| 38 | ConcatD | InferShape4ConcatV2D | concatv2d.cc |
| 39 | ConcatV2 | InferShape4ConcatV2 | concatv2d.cc |
| 40 | ConcatV2D | InferShape4ConcatV2D | concatv2d.cc |
| 41 | Conv2DBackpropInputD | InferShapeForConv2DBackpropD | conv2dbackprop.cc |
| 42 | Conv2DBackpropFilterD | InferShapeForConv2DBackpropD | conv2dbackprop.cc |
| 43 | Conv2D | InferShape4Conv2D | conv2d.cc |
| 44 | Conv2DV2 | InferShape4Conv2D | conv2d.cc |
| 45 | DiagPartD | InferShape4DiagPartD | diag_partd.cc |
| 46 | Squeeze | InferShape4Squeeze | dim_manipulation_ops.cc |
| 47 | SqueezeV3 | InferShape4SqueezeV3 | dim_manipulation_ops.cc |
| 48 | Unsqueeze | InferShape4UnSqueeze | dim_manipulation_ops.cc |
| 49 | UnsqueezeV3 | InferShape4UnsqueezeV3 | dim_manipulation_ops.cc |
| 50 | ExpandDims | InferShape4ExpandDims | dim_manipulation_ops.cc |
| 51 | DynamicStitch | InferShapeForDynamicStitch | dynamic_stitch.cc |
| 52 | Einsum | InferShape4Einsum | einsum.cc |
| 53 | Abs | InferShape4ElementWise | elewise.cc |
| 54 | SoftmaxV2 | InferShape4ElementWise | elewise.cc |
| 55 | Relu | InferShape4ElementWise | elewise.cc |
| 56 | Elu | InferShape4ElementWise | elewise.cc |
| 57 | HcomAllReduce | InferShape4ElementWise | elewise.cc |
| 58 | SigmoidGrad | InferShape4ElementWise | elewise.cc |
| 59 | IsNan | InferShape4ElementWise | elewise.cc |
| 60 | Sign | InferShape4ElementWise | elewise.cc |
| 61 | Exp | InferShape4ElementWise | elewise.cc |
| 62 | Cast | InferShape4ElementWise | elewise.cc |
| 63 | LogicalNot | InferShape4ElementWise | elewise.cc |
| 64 | Neg | InferShape4ElementWise | elewise.cc |
| 65 | Sqrt | InferShape4ElementWise | elewise.cc |
| 66 | Rsqrt | InferShape4ElementWise | elewise.cc |
| 67 | ZerosLike | InferShape4ElementWise | elewise.cc |
| 68 | Sigmoid | InferShape4ElementWise | elewise.cc |
| 69 | BiasAdd | InferShape4ElementWise | elewise.cc |
| 70 | Square | InferShape4ElementWise | elewise.cc |
| 71 | Erf | InferShape4ElementWise | elewise.cc |
| 72 | Reciprocal | InferShape4ElementWise | elewise.cc |
| 73 | LeakyRelu | InferShape4ElementWise | elewise.cc |
| 74 | Tanh | InferShape4ElementWise | elewise.cc |
| 75 | RsqrtGrad | InferShape4ElementWise | elewise.cc |
| 76 | Muls | InferShape4ElementWise | elewise.cc |
| 77 | Identity | InferShape4ElementWise | elewise.cc |
| 78 | TensorMove | InferShape4ElementWise | elewise.cc |
| 79 | Log | InferShape4ElementWise | elewise.cc |
| 80 | Log1p | InferShape4ElementWise | elewise.cc |
| 81 | SoftmaxGradExt | InferShape4ElementWise | elewise.cc |
| 82 | IsFinite | InferShape4ElementWise | elewise.cc |
| 83 | StopGradient | InferShape4ElementWise | elewise.cc |
| 84 | ApplyGradientDescent | InferShape4ElementWise | elewise.cc |
| 85 | AssignAdd | InferShape4ElementWise | elewise.cc |
| 86 | BNTrainingReduceGrad | InferShape4ElementWise | elewise.cc |
| 87 | Gelu | InferShape4ElementWise | elewise.cc |
| 88 | FusedMulAddN | InferShape4ElementWise | elewise.cc |
| 89 | Softplus | InferShape4ElementWise | elewise.cc |
| 90 | BNInferenceD | InferShape4ElementWise | elewise.cc |
| 91 | Adds | InferShape4ElementWise | elewise.cc |
| 92 | Round | InferShape4ElementWise | elewise.cc |
| 93 | ScatterAdd | InferShape4ElementWise | elewise.cc |
| 94 | ScatterNdAdd | InferShape4ElementWise | elewise.cc |
| 95 | ScatterNdUpdate | InferShape4ElementWise | elewise.cc |
| 96 | InplaceIndexAdd | InferShape4ElementWise | elewise.cc |
| 97 | ViewCopy | InferShape4ElementWise | elewise.cc |
| 98 | Cos | InferShape4ElementWise | elewise.cc |
| 99 | ScatterElements | InferShape4ElementWise | elewise.cc |
| 100 | Swish | InferShape4ElementWise | elewise.cc |
| 101 | Sin | InferShape4ElementWise | elewise.cc |
| 102 | MaskedFill | InferShape4ElementWise | elewise.cc |
| 103 | Ceil | InferShape4ElementWise | elewise.cc |
| 104 | EmbeddingHashTableLookupOrInsert | - | embedding_hashtable_lookup_or_insert.cc |
| 105 | Expand | InferShape4Expand | expand_ops.cc |
| 106 | BroadcastTo | InferShape4BroadcastTo | expand_ops.cc |
| 107 | Fill | InferShape4Fill | fill.cc |
| 108 | FlashAttentionScore | InferShape4FlashAttentionScore | flash_attention_score.cc |
| 109 | FlattenV2 | InferShape4FlattenV2 | flattenV2.cc |
| 110 | FusedInferAttentionScore | InferShape4FusedInferAttentionScore | fused_inferattention_score.cc |
| 111 | GatherShapes | InferShape4GatherShapes | gathershapes.cc |
| 112 | GatherV2 | InferShape4GatherV2 | gatherv2.cc |
| 113 | Gather | InferShape4Gather | gatherv2.cc |
| 114 | GatherNd | InferShape4GatherNd | gatherv2.cc |
| 115 | GatherElements | InferShape4GatherEles | gatherv2.cc |
| 116 | Index | InferShape4Index | index.cc |
| 117 | LayerNorm | InferShape4LayerNorm | layernorm_ops.cc |
| 118 | AddLayerNorm | InferShape4AddLayerNorm | layernorm_ops.cc |
| 119 | SoftmaxCrossEntropyWithLogits | InferShape4SoftmaxCrossEntropyWithLogits | layernorm_ops.cc |
| 120 | LayerNormXBackpropV3 | InferShape4LayerNormXBackpropCommon | layernorm_ops.cc |
| 121 | LayerNormXBackpropV2 | InferShape4LayerNormXBackpropCommon | layernorm_ops.cc |
| 122 | MatMul | InferShape4MatMul | matmul_ops.cc |
| 123 | MatMulV2 | InferShape4MatMul | matmul_ops.cc |
| 124 | BatchMatMulV2 | InferShape4BatchMatMulV2 | matmul_ops.cc |
| 125 | BatchMatMulV3 | InferShape4BatchMatMulV2 | matmul_ops.cc |
| 126 | MatrixDiagV2 | InferShape4MatrixDiagV2 | matrix_diag_v2.cc |
| 127 | MultisliceConcat | InferShape4MultisliceConcat | multisliceconcat.cc |
| 128 | ApplyAdagradD | InferShape4ApplyAdagradD | optimizer_ops.cc |
| 129 | ApplyAdamD | InferShape4ApplyAdamD | optimizer_ops.cc |
| 130 | SquareSumV1 | InferShape4SquareSumV1 | optimizer_ops.cc |
| 131 | Pack | InferShape4Pack | pack_ops.cc |
| 132 | Unpack | InferShape4Unpack | pack_ops.cc |
| 133 | Pad | InferShape4Pad | pad_ops.cc |
| 134 | PadD | InferShape4PadD | pad_ops.cc |
| 135 | PadV3 | InferShape4PadV3 | pad_ops.cc |
| 136 | Range | InferShape4Range | range.cc |
| 137 | BNTrainingUpdateGrad | InferShapeForBNTrainingUpdateGrad | bn_ops.cc |
| 138 | ReduceSum | InferShape4ReduceCommon | reduce.cc |
| 139 | ReduceMax | InferShape4ReduceCommon | reduce.cc |
| 140 | ReduceMin | InferShape4ReduceCommon | reduce.cc |
| 141 | ReduceProd | InferShape4ReduceCommon | reduce.cc |
| 142 | ReduceMean | InferShape4ReduceCommon | reduce.cc |
| 143 | ReduceAll | InferShape4ReduceCommon | reduce.cc |
| 144 | ReduceAny | InferShape4ReduceCommon | reduce.cc |
| 145 | ReduceSumD | InferShape4ReduceDCommon | reduce.cc |
| 146 | ReduceMaxD | InferShape4ReduceDCommon | reduce.cc |
| 147 | ReduceMinD | InferShape4ReduceDCommon | reduce.cc |
| 148 | ReduceProdD | InferShape4ReduceDCommon | reduce.cc |
| 149 | ReduceMeanD | InferShape4ReduceDCommon | reduce.cc |
| 150 | ReduceAllD | InferShape4ReduceDCommon | reduce.cc |
| 151 | ReduceAnyD | InferShape4ReduceDCommon | reduce.cc |
| 152 | BiasAddGrad | InferShape4BiasAddGrad | reduce.cc |
| 153 | LayerNormBetaGammaBackpropV2 | InferShape4LayerNormBetaGammaBackpropV2 | layernorm_ops.cc |
| 154 | LayerNormV3 | InferShape4LayerNormV3 | layernorm_ops.cc |
| 155 | LayerNormV4 | InferShape4LayerNormV4 | layernorm_ops.cc |
| 156 | Repeat | InferShape4Repeat | repeat.cc |
| 157 | Reshape | InferShape4Reshape | reshape.cc |
| 158 | Select | InferShape4Select | select_ops.cc |
| 159 | SelectV2 | InferShape4SelectV2 | select_ops.cc |
| 160 | Slice | InferShape4Slice | slice.cc |
| 161 | SliceD | InferShape4SliceD | slice.cc |
| 162 | SparseSoftmaxCrossEntropyWithLogits | InferShapeSparseSoftmaxCrossEntropyWithLogits | sparsesoftmaxcrossentropywithlogits.cc |
| 163 | SparseToDense | InferShape4SparseToDense | sparsetodense.cc |
| 164 | Split | InferShape4Split | split.cc |
| 165 | SplitV | InferShape4SplitV | split.cc |
| 166 | SplitD | InferShape4SplitD | split.cc |
| 167 | SplitVD | InferShape4SplitVD | split.cc |
| 168 | StridedSliceD | InferShape4StridedSlice | stridedslice.cc |
| 169 | StridedSlice | InferShape4StridedSlice | stridedslice.cc |
| 170 | StridedSliceV2 | InferShape4StridedSlice | stridedslice.cc |
| 171 | StridedSliceV3 | InferShape4StridedSliceV3 | stridedslice.cc |
| 172 | Tile | InferShape4Tile | tile.cc |
| 173 | TileD | InferShape4TileD | tile.cc |
| 174 | TopKV2 | InferShape4TopKV2 | topkv2.cc |
| 175 | Transpose | InferShape4Transpose | transpose_ops.cc |
| 176 | TransposeD | InferShape4TransposeD | transpose_ops.cc |
| 177 | TransposeV2 | InferShape4Transpose | transpose_ops.cc |
| 178 | UnsortedSegmentMax | InferShape4UnsortedSegment | unsortedsegment.cc |
| 179 | UnsortedSegmentMin | InferShape4UnsortedSegment | unsortedsegment.cc |
| 180 | UnsortedSegmentSum | InferShape4UnsortedSegment | unsortedsegment.cc |
| 181 | Assign | InferShape4Assign | index.cc |
| 182 | L2Loss | InferShape4L2Loss | index.cc |
| 183 | RandomUniform | InferSymbolicShapeFunc | index.cc |
| 184 | TruncatedNormal | InferSymbolicShapeFunc | index.cc |

## 源文件分布

| 源文件 | 算子数量 |
|--------|----------|
| elewise.cc | 51 |
| broadcast.cc | 29 |
| reduce.cc | 15 |
| layernorm_ops.cc | 7 |
| dim_manipulation_ops.cc | 5 |
| gatherv2.cc | 4 |
| concatv2d.cc | 4 |
| conv2d.cc | 2 |
| conv2dbackprop.cc | 2 |
| split.cc | 4 |
| stridedslice.cc | 4 |
| matmul_ops.cc | 4 |
| bn_ops.cc | 5 |
| index.cc | 5 |
| pad_ops.cc | 3 |
| expand_ops.cc | 2 |
| arg_max_with_value.cc | 2 |
| transpose_ops.cc | 3 |
| tile.cc | 2 |
| slice.cc | 2 |
| unsortedsegment.cc | 3 |
| pack_ops.cc | 2 |
| topkv2.cc | 1 |
| range.cc | 1 |
| repeat.cc | 1 |
| reshape.cc | 1 |
| select_ops.cc | 2 |
| sparsesoftmaxcrossentropywithlogits.cc | 1 |
| sparsetodense.cc | 1 |
| addn.cc | 1 |
| clipbyvalue.cc | 1 |
| diag_partd.cc | 1 |
| dynamic_stitch.cc | 1 |
| einsum.cc | 1 |
| embedding_hashtable_lookup_or_insert.cc | 1 |
| fill.cc | 1 |
| flash_attention_score.cc | 1 |
| flattenV2.cc | 1 |
| fused_inferattention_score.cc | 1 |
| gathershapes.cc | 1 |
| identity_like_ops.cc | 1 |
| matrix_diag_v2.cc | 1 |
| multisliceconcat.cc | 1 |
| optimizer_ops.cc | 3 |