# aclblas 下线分析文档 —— 面向 aclnn SE 对齐讨论

日期: 2026-05-15
状态: 草案
作者: AI Assistant
目标读者: aclnn SE / 迁移方案决策者

---

## 目录

1. [背景与目标](#1-背景与目标)
2. [aclblas 接口逐一分析](#2-aclblas-接口逐一分析)
   - 2.0 公共类型定义
   - 2.1 aclblasGemmEx
   - 2.2 aclblasCreateHandleForGemmEx
   - 2.3 aclblasHgemm
   - 2.4 aclblasCreateHandleForHgemm
   - 2.5 aclblasS8gemm
   - 2.6 aclblasCreateHandleForS8gemm
   - 2.7 aclblasGemvEx
   - 2.8 aclblasCreateHandleForGemvEx
   - 2.9 aclblasHgemv
   - 2.10 aclblasCreateHandleForHgemv
   - 2.11 aclblasS8gemv
   - 2.12 aclblasCreateHandleForS8gemv
3. [aclblas 接口之间的关系分析](#3-aclblas-接口之间的关系分析)
   - 3.1 调用依赖图
   - 3.2 泛化与特例化
   - 3.3 Handle 接口与执行接口配对
4. [aclnn 候选替换接口分析](#4-aclnn-候选替换接口分析)
   - 4.1 aclnnGemm
   - 4.2 aclnnMv
   - 4.3 aclnnAddmv
   - 4.4 aclnnGemm vs aclnnAddmv vs aclnnMv 对比
5. [替换方案分析](#5-替换方案分析)
   - 5.1 可替换接口映射表
   - 5.2 不可替换接口及原因
   - 5.3 差异点汇总
   - 5.4 疑问与待确认事项
   - 5.5 GEMV 替换方案对比：aclnnGemm(n=1) vs aclnnAddmv
   - 5.6 接口使用示例
6. [补充：与 aclnn SE 讨论的议题](#6-补充与-aclnn-se-讨论的议题)
   - 6.1 CANN 路线图
   - 6.2 性能对比数据需求
   - 6.3 兼容性承诺
   - 6.4 测试验证方案

---

## 1. 背景与目标

### 1.1 背景

当前项目（ge_9079）中的 aclblas 模块提供了一套基于 `aclopExecuteV2` 的 BLAS 风格接口，包括 GEMM（矩阵-矩阵乘法）和 GEMV（矩阵-向量乘法）两类操作，共 **12 个接口**（6 个执行接口 + 6 个 Handle 预编译接口）。所有接口内部统一走 `aclopExecuteV2("GEMM", ...)`。

CANN 官方已提供更现代化的 aclnn 接口（位于 `aclnn/ops-nn/matmul/`），采用**两段式执行模型**（GetWorkspaceSize + Execute），支持 executor 复用，性能更优且为后续标准方向。

### 1.2 目标

- 逐一分析每个 aclblas 接口的功能、参数、约束、内部实现
- 梳理 aclblas 接口之间的关系：泛化/特例化、调用依赖、配对关系
- 识别 aclnn 中功能相似的候选接口，逐一分析其能力边界
- 给出替换方案、差异点、疑问和待确认事项
- 整理与 aclnn SE 对齐讨论的议题清单

### 1.3 源码位置

| 模块 | 路径 |
|------|------|
| aclblas 头文件 | `inc/external/acl/ops/acl_cblas.h` |
| aclblas GEMM 实现 | `api/acl/acl_cblas/single_op/blas/gemm_ops.cpp` |
| aclblas GEMV 实现 | `api/acl/acl_cblas/single_op/blas/gemv_ops.cpp` |
| aclnn GEMM | `aclnn/ops-nn/matmul/gemm/op_host/op_api/aclnn_gemm.{h,cpp}` |
| aclnn MV | `aclnn/ops-nn/matmul/mv/op_host/op_api/aclnn_mv.{h,cpp}` |
| aclnn Addmv | `aclnn/ops-nn/matmul/addmv/op_host/op_api/aclnn_addmv.{h,cpp}` |

---

## 2. aclblas 接口逐一分析

### 2.0 公共类型定义

以下枚举类型为所有 aclblas 接口共用，在此统一说明：

**aclTransType（转置类型枚举，定义于 `acl_cblas.h:22-27`）：**

| 枚举值 | 数值 | 说明 |
|--------|------|------|
| `ACL_TRANS_N` | 0 | 不转置（默认） |
| `ACL_TRANS_T` | 1 | 转置 |
| `ACL_TRANS_NZ` | 2 | NZ（Fractal NZ）格式数据 |
| `ACL_TRANS_NZ_T` | 3 | NZ 格式数据的转置（**当前所有接口均不支持**） |

**aclComputeType（计算精度枚举，定义于 `acl_cblas.h:29-32`）：**

| 枚举值 | 数值 | 说明 |
|--------|------|------|
| `ACL_COMPUTE_HIGH_PRECISION` | 0 | 高精度模式：FP16/BF16 输入内部升级到 FP32 计算。**当前所有接口仅支持此值** |
| `ACL_COMPUTE_LOW_PRECISION` | 1 | 低精度模式（**当前不支持**） |

---

### 2.1 aclblasGemmEx

**接口签名：**
```c
aclError aclblasGemmEx(
    aclTransType transA, aclTransType transB, aclTransType transC,
    int m, int n, int k,
    const void *alpha, const void *matrixA, int lda, aclDataType dataTypeA,
    const void *matrixB, int ldb, aclDataType dataTypeB,
    const void *beta, void *matrixC, int ldc, aclDataType dataTypeC,
    aclComputeType type, aclrtStream stream);
```

**功能：** 通用矩阵-矩阵乘法 `C = alpha * op(A) @ op(B) + beta * C`。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | A 矩阵是否转置的标记。支持 `ACL_TRANS_N`（不转置）、`ACL_TRANS_T`（转置）、`ACL_TRANS_NZ`（NZ 格式），**不支持 `ACL_TRANS_NZ_T`** |
| `transB` | 输入 | `aclTransType` | B 矩阵是否转置的标记。支持范围同 `transA` |
| `transC` | 输入 | `aclTransType` | C 矩阵的标记。**官方文档标注仅支持 `ACL_TRANS_N`**，实际源码（`gemm_ops.cpp:193`）同时支持 `ACL_TRANS_N` 和 `ACL_TRANS_NZ` |
| `m` | 输入 | `int` | 矩阵 A 的行数与矩阵 C 的行数。约束：`m > 0`，否则返回 `ACL_ERROR_INVALID_PARAM` |
| `n` | 输入 | `int` | 矩阵 B 的列数与矩阵 C 的列数。约束：`n > 0`，否则返回 `ACL_ERROR_INVALID_PARAM` |
| `k` | 输入 | `int` | 矩阵 A 的列数与矩阵 B 的行数。约束：`k > 0`，否则返回 `ACL_ERROR_INVALID_PARAM` |
| `alpha` | 输入 | `const void*` | 用于执行乘操作的标量 α 的指针，类型与 `dataTypeC` 一致。约束：**设备指针**，不可为 NULL |
| `matrixA` | 输入 | `const void*` | 矩阵 A 的指针。约束：**设备指针**，不可为 NULL |
| `lda` | 输入 | `int` | A 矩阵的主维，此时选择转置，按行优先，则 lda 为 A 的列数。**预留参数，当前仅支持 -1**（连续内存） |
| `dataTypeA` | 输入 | `aclDataType` | 矩阵 A 的数据类型，支持任意 `aclDataType` |
| `matrixB` | 输入 | `const void*` | 矩阵 B 的指针。约束：**设备指针**，不可为 NULL |
| `ldb` | 输入 | `int` | B 矩阵的主维，此时选择转置，按行优先，则 ldb 为 B 的列数。**预留参数，当前仅支持 -1**（连续内存） |
| `dataTypeB` | 输入 | `aclDataType` | 矩阵 B 的数据类型，支持任意 `aclDataType` |
| `beta` | 输入 | `const void*` | 用于执行乘操作的标量 β 的指针，类型与 `dataTypeC` 一致。约束：**设备指针**，不可为 NULL |
| `matrixC` | 输入/输出 | `void*` | 矩阵 C 的指针，既作为 bias 输入也作为结果输出（in-place 写回）。约束：**设备指针**，不可为 NULL |
| `ldc` | 输入 | `int` | C 矩阵的主维。**预留参数，当前仅支持 -1**（连续内存） |
| `dataTypeC` | 输入 | `aclDataType` | 矩阵 C 的数据类型，支持任意 `aclDataType` |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`**（高精度模式，FP16/BF16 输入内部升级到 FP32 计算） |
| `stream` | 输入 | `aclrtStream` | 执行算子所在的 Stream |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**关键约束汇总（源码 `gemm_ops.cpp:171-216` 验证）：**
- `m, n, k > 0`，否则返回 `ACL_ERROR_INVALID_PARAM`
- `transA, transB` 仅支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ`，**不支持 `ACL_TRANS_NZ_T`**
- `transC` 仅支持 `ACL_TRANS_N` 和 `ACL_TRANS_NZ`（源码实际支持 NZ，**官方文档仅标注 N**）
- `lda, ldb, ldc` **仅支持 -1**（连续内存）
- `type` **仅支持 `ACL_COMPUTE_HIGH_PRECISION`**
- `alpha, beta, matrixA, matrixB, matrixC` 均为**设备指针**，不可 NULL

**数据类型支持：** 泛型 `void*` + `dataType` 参数，实际支持任意 `aclDataType`。实际业务中主要使用：
- FP16（通过 `aclblasHgemm` 调用）
- INT8→INT32（通过 `aclblasS8gemm` 调用）
- 任意类型（通过外部直接调用）

**NZ 格式实现细节（源码 `gemm_ops.cpp:38-96`）：**
`MatMulTemplate` 构造函数根据 `transA/transB/transC` 自动转换 shape 和 format：

| trans 类型 | 非 INT8 | INT8 |
|-----------|---------|------|
| `transA = NZ` | `{Ceil(k,16), Ceil(m,16), 16, 16}` format=FractalNZ | `{Ceil(k,32), Ceil(m,16), 16, 32}` format=FractalNZ |
| `transB = NZ` | `{Ceil(n,16), Ceil(k,16), 16, 16}` format=FractalNZ | `{Ceil(k,32), Ceil(n,16), 16, 32}` format=**FractalZ** |
| `transC = NZ` | `{Ceil(n,16), Ceil(m,16), 16, 16}` format=FractalNZ | 同左 |

**执行路径：**
```
aclblasGemmEx -> MatMulTemplate::ExecuteAsync -> aclopExecuteV2("GEMM", 5inputs, 1output, attr, stream)
```
其中 5 个输入为：matrixA, matrixB, matrixC(bias), alpha, beta；1 个输出为 matrixC（原地写）。

---

### 2.2 aclblasCreateHandleForGemmEx

**接口签名：**
```c
aclError aclblasCreateHandleForGemmEx(
    aclTransType transA, aclTransType transB, aclTransType transC,
    int m, int n, int k,
    aclDataType dataTypeA, aclDataType dataTypeB, aclDataType dataTypeC,
    aclComputeType type, aclopHandle **handle);
```

**功能：** 预编译 GEMM 操作的句柄，后续通过 `aclopExecWithHandle` 执行，避免每次执行时的运行时编译开销。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | A 矩阵是否转置的标记。**官方文档标注仅支持 `ACL_TRANS_N`**，实际源码支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `transB` | 输入 | `aclTransType` | B 矩阵是否转置的标记。支持范围同 `transA` |
| `transC` | 输入 | `aclTransType` | C 矩阵的标记。**官方文档标注仅支持 `ACL_TRANS_N`**，实际源码同时支持 `ACL_TRANS_N` 和 `ACL_TRANS_NZ` |
| `m` | 输入 | `int` | 矩阵 A 的行数与矩阵 C 的行数。约束：`m > 0` |
| `n` | 输入 | `int` | 矩阵 B 的列数与矩阵 C 的列数。约束：`n > 0` |
| `k` | 输入 | `int` | 矩阵 A 的列数与矩阵 B 的行数。约束：`k > 0` |
| `dataTypeA` | 输入 | `aclDataType` | 矩阵 A 的数据类型 |
| `dataTypeB` | 输入 | `aclDataType` | 矩阵 B 的数据类型 |
| `dataTypeC` | 输入 | `aclDataType` | 矩阵 C 的数据类型 |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `handle` | 输出 | `aclopHandle**` | 算子执行 handle 的指针的指针。约束：不可为 NULL |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemm_ops.cpp:223-273`）：** 与 `aclblasGemmEx` 相同的参数校验，创建 `MatMulTemplate` 后调用 `matMul.CreateHandle(handle)`，内部走 `aclopCreateHandle("GEMM", ...)`。

**与执行接口的关系：** Handle 包含 opType、input/output TensorDesc、attr（transpose_a/b），不含数据指针。执行时需额外传入 alpha/beta/data pointers。

---

### 2.3 aclblasHgemm

**接口签名：**
```c
aclError aclblasHgemm(
    aclTransType transA, aclTransType transB, aclTransType transC,
    int m, int n, int k,
    const aclFloat16 *alpha, const aclFloat16 *matrixA, int lda,
    const aclFloat16 *matrixB, int ldb,
    const aclFloat16 *beta, aclFloat16 *matrixC, int ldc,
    aclComputeType type, aclrtStream stream);
```

**功能：** FP16 版本的 GEMM，公式同上：`C = alpha * op(A) @ op(B) + beta * C`。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | A 矩阵是否转置的标记。支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `transB` | 输入 | `aclTransType` | B 矩阵是否转置的标记。支持范围同 `transA` |
| `transC` | 输入 | `aclTransType` | C 矩阵的标记。**官方文档标注仅支持 `ACL_TRANS_N`** |
| `m` | 输入 | `int` | 矩阵 A 的行数与矩阵 C 的行数。约束：`m > 0` |
| `n` | 输入 | `int` | 矩阵 B 的列数与矩阵 C 的列数。约束：`n > 0` |
| `k` | 输入 | `int` | 矩阵 A 的列数与矩阵 B 的行数。约束：`k > 0` |
| `alpha` | 输入 | `const aclFloat16*` | 用于执行乘操作的标量 α 的指针。约束：**设备指针**，不可为 NULL |
| `matrixA` | 输入 | `const aclFloat16*` | 矩阵 A 的指针。约束：**设备指针**，不可为 NULL |
| `lda` | 输入 | `int` | A 矩阵的主维。**预留参数，当前仅支持 -1**（连续内存） |
| `matrixB` | 输入 | `const aclFloat16*` | 矩阵 B 的指针。约束：**设备指针**，不可为 NULL |
| `ldb` | 输入 | `int` | B 矩阵的主维。**预留参数，当前仅支持 -1**（连续内存） |
| `beta` | 输入 | `const aclFloat16*` | 用于执行乘操作的标量 β 的指针。约束：**设备指针**，不可为 NULL |
| `matrixC` | 输入/输出 | `aclFloat16*` | 矩阵 C 的指针，既作为 bias 输入也作为结果输出（in-place 写回）。约束：**设备指针**，不可为 NULL |
| `ldc` | 输入 | `int` | C 矩阵的主维。**预留参数，当前仅支持 -1**（连续内存） |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `stream` | 输入 | `aclrtStream` | 执行算子所在的 Stream |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemm_ops.cpp:294-308`）：** 直接调用 `aclblasGemmEx`，dataTypeA=dataTypeB=dataTypeC=ACL_FLOAT16。

**约束：** 与 aclblasGemmEx 完全一致，额外限制数据类型固定为 FP16。

---

### 2.4 aclblasCreateHandleForHgemm

**接口签名：**
```c
aclError aclblasCreateHandleForHgemm(
    aclTransType transA, aclTransType transB, aclTransType transC,
    int m, int n, int k, aclComputeType type, aclopHandle **handle);
```

**功能：** FP16 GEMM 的预编译句柄。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | A 矩阵是否转置的标记。**官方文档标注仅支持 `ACL_TRANS_N`**，实际源码支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `transB` | 输入 | `aclTransType` | B 矩阵是否转置的标记。支持范围同 `transA` |
| `transC` | 输入 | `aclTransType` | C 矩阵的标记，**官方文档标注仅支持 `ACL_TRANS_N`** |
| `m` | 输入 | `int` | 矩阵 A 的行数与矩阵 C 的行数。约束：`m > 0` |
| `n` | 输入 | `int` | 矩阵 B 的列数与矩阵 C 的列数。约束：`n > 0` |
| `k` | 输入 | `int` | 矩阵 A 的列数与矩阵 B 的行数。约束：`k > 0` |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `handle` | 输出 | `aclopHandle**` | 算子执行 handle 的指针的指针。约束：不可为 NULL |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemm_ops.cpp:275-292`）：** 调用 `aclblasCreateHandleForGemmEx`，dataType 固定为 ACL_FLOAT16。

---

### 2.5 aclblasS8gemm

**接口签名：**
```c
aclError aclblasS8gemm(
    aclTransType transA, aclTransType transB, aclTransType transC,
    int m, int n, int k,
    const int32_t *alpha, const int8_t *matrixA, int lda,
    const int8_t *matrixB, int ldb,
    const int32_t *beta, int32_t *matrixC, int ldc,
    aclComputeType type, aclrtStream stream);
```

**功能：** INT8 量化 GEMM：`C(INT32) = alpha(INT32) * op(A(INT8)) @ op(B(INT8)) + beta(INT32) * C(INT32)`。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | A 矩阵是否转置的标记。支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `transB` | 输入 | `aclTransType` | B 矩阵是否转置的标记。支持范围同 `transA` |
| `transC` | 输入 | `aclTransType` | C 矩阵的标记。**官方文档标注仅支持 `ACL_TRANS_N`** |
| `m` | 输入 | `int` | 矩阵 A 的行数与矩阵 C 的行数。约束：`m > 0` |
| `n` | 输入 | `int` | 矩阵 B 的列数与矩阵 C 的列数。约束：`n > 0` |
| `k` | 输入 | `int` | 矩阵 A 的列数与矩阵 B 的行数。约束：`k > 0` |
| `alpha` | 输入 | `const int32_t*` | 用于执行乘操作的标量 α 的指针（INT32 类型）。约束：**设备指针**，不可为 NULL |
| `matrixA` | 输入 | `const int8_t*` | 矩阵 A 的指针（INT8 类型）。约束：**设备指针**，不可为 NULL |
| `lda` | 输入 | `int` | A 矩阵的主维。**预留参数，当前仅支持 -1**（连续内存） |
| `matrixB` | 输入 | `const int8_t*` | 矩阵 B 的指针（INT8 类型）。约束：**设备指针**，不可为 NULL |
| `ldb` | 输入 | `int` | B 矩阵的主维。**预留参数，当前仅支持 -1**（连续内存） |
| `beta` | 输入 | `const int32_t*` | 用于执行乘操作的标量 β 的指针（INT32 类型）。约束：**设备指针**，不可为 NULL |
| `matrixC` | 输入/输出 | `int32_t*` | 矩阵 C 的指针（INT32 类型），既作为 bias 输入也作为结果输出（in-place 写回）。约束：**设备指针**，不可为 NULL |
| `ldc` | 输入 | `int` | C 矩阵的主维。**预留参数，当前仅支持 -1**（连续内存） |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `stream` | 输入 | `aclrtStream` | 执行算子所在的 Stream |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemm_ops.cpp:310-324`）：** 调用 `aclblasGemmEx`，dataTypeA=ACL_INT8, dataTypeB=ACL_INT8, dataTypeC=ACL_INT32。

**NZ 格式特殊行为：** INT8 场景下 `transB=NZ` 时，format 变为 `ACL_FORMAT_FRACTAL_Z`（而非 FractalNZ），shape 也不同。

---

### 2.6 aclblasCreateHandleForS8gemm

**接口签名：**
```c
aclError aclblasCreateHandleForS8gemm(
    aclTransType transA, aclTransType transB, aclTransType transC,
    int m, int n, int k, aclComputeType type, aclopHandle **handle);
```

**功能：** INT8 GEMM 的预编译句柄。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | A 矩阵是否转置的标记。**官方文档标注仅支持 `ACL_TRANS_N`**，实际源码支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `transB` | 输入 | `aclTransType` | B 矩阵是否转置的标记。支持范围同 `transA` |
| `transC` | 输入 | `aclTransType` | C 矩阵的标记。**官方文档标注仅支持 `ACL_TRANS_N`** |
| `m` | 输入 | `int` | 矩阵 A 的行数与矩阵 C 的行数。约束：`m > 0` |
| `n` | 输入 | `int` | 矩阵 B 的列数与矩阵 C 的列数。约束：`n > 0` |
| `k` | 输入 | `int` | 矩阵 A 的列数与矩阵 B 的行数。约束：`k > 0` |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `handle` | 输出 | `aclopHandle**` | 算子执行 handle 的指针的指针。约束：不可为 NULL |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemm_ops.cpp:326-338`）：** 调用 `aclblasCreateHandleForGemmEx`，dataTypeA=INT8, dataTypeB=INT8, dataTypeC=INT32。

---

### 2.7 aclblasGemvEx

**接口签名：**
```c
aclError aclblasGemvEx(
    aclTransType transA, int m, int n,
    const void *alpha, const void *a, int lda, aclDataType dataTypeA,
    const void *x, int incx, aclDataType dataTypeX,
    const void *beta, void *y, int incy, aclDataType dataTypeY,
    aclComputeType type, aclrtStream stream);
```

**功能：** 矩阵-向量乘法：`y = alpha * op(A) @ x + beta * y`。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | 矩阵 A 是否转置的标记。支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `m` | 输入 | `int` | 矩阵 A 的行数。约束：`m > 0`（由内部 GEMM 的 m 参数校验保证） |
| `n` | 输入 | `int` | 矩阵 A 的列数。约束：`n > 0`（由内部 GEMM 的 k 参数校验保证） |
| `alpha` | 输入 | `const void*` | 用于执行乘操作的标量 α 的指针，类型与 `dataTypeY` 一致。约束：**设备指针**，不可为 NULL |
| `a` | 输入 | `const void*` | 矩阵 A 的指针。约束：**设备指针**，不可为 NULL |
| `lda` | 输入 | `int` | 矩阵 A 的主维。**预留参数，当前仅支持 -1**（连续内存），内部映射为 GEMM 的 `lda` 参数 |
| `dataTypeA` | 输入 | `aclDataType` | 矩阵 A 的数据类型，支持任意 `aclDataType` |
| `x` | 输入 | `const void*` | 向量 x 的指针。约束：**设备指针**，不可为 NULL |
| `incx` | 输入 | `int` | 向量 x 中连续元素之间的步长。**预留参数，当前仅支持 -1**（连续内存），内部映射为 GEMM 的 `ldb` 参数 |
| `dataTypeX` | 输入 | `aclDataType` | 向量 x 的数据类型，支持任意 `aclDataType` |
| `beta` | 输入 | `const void*` | 用于执行乘操作的标量 β 的指针，类型与 `dataTypeY` 一致。约束：**设备指针**，不可为 NULL |
| `y` | 输入/输出 | `void*` | 向量 y 的指针，既作为 bias 输入也作为结果输出（in-place 写回）。约束：**设备指针**，不可为 NULL |
| `incy` | 输入 | `int` | 向量 y 中连续元素之间的步长。**预留参数，当前仅支持 -1**（连续内存），内部映射为 GEMM 的 `ldc` 参数 |
| `dataTypeY` | 输入 | `aclDataType` | 向量 y 的数据类型，支持任意 `aclDataType` |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `stream` | 输入 | `aclrtStream` | 执行算子所在的 Stream |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemv_ops.cpp:15-26`）：** 退化为 `aclblasGemmEx(transA, ACL_TRANS_N, ACL_TRANS_N, m, 1, n, alpha, a, lda, dataTypeA, x, incx, dataTypeX, beta, y, incy, dataTypeY, type, stream)`。

将向量 x 视为 n×1 矩阵，y 视为 m×1 矩阵。`incx` 作为 `ldb` 传入，`incy` 作为 `ldc` 传入（但两者均仅支持 -1）。

**数据类型支持：** 泛型，与 aclblasGemmEx 一致。

---

### 2.8 aclblasCreateHandleForGemvEx

**接口签名：**
```c
aclError aclblasCreateHandleForGemvEx(
    aclTransType transA, int m, int n,
    aclDataType dataTypeA, aclDataType dataTypeX, aclDataType dataTypeY,
    aclComputeType type, aclopHandle **handle);
```

**功能：** GEMV 的预编译句柄。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | 矩阵 A 是否转置的标记。支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `m` | 输入 | `int` | 矩阵 A 的行数。约束：`m > 0` |
| `n` | 输入 | `int` | 矩阵 A 的列数。约束：`n > 0` |
| `dataTypeA` | 输入 | `aclDataType` | 矩阵 A 的数据类型 |
| `dataTypeX` | 输入 | `aclDataType` | 向量 x 的数据类型 |
| `dataTypeY` | 输入 | `aclDataType` | 向量 y 的数据类型 |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `handle` | 输出 | `aclopHandle**` | 算子执行 handle 的指针的指针。约束：不可为 NULL |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemv_ops.cpp:28-39`）：** 调用 `aclblasCreateHandleForGemmEx(transA, ACL_TRANS_N, ACL_TRANS_N, m, 1, n, dataTypeA, dataTypeX, dataTypeY, type, handle)`。

---

### 2.9 aclblasHgemv

**接口签名：**
```c
aclError aclblasHgemv(
    aclTransType transA, int m, int n,
    const aclFloat16 *alpha, const aclFloat16 *a, int lda,
    const aclFloat16 *x, int incx,
    const aclFloat16 *beta, aclFloat16 *y, int incy,
    aclComputeType type, aclrtStream stream);
```

**功能：** FP16 版本的 GEMV：`y = alpha * op(A) @ x + beta * y`。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | 矩阵 A 是否转置的标记。支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `m` | 输入 | `int` | 矩阵 A 的行数。约束：`m > 0` |
| `n` | 输入 | `int` | 矩阵 A 的列数。约束：`n > 0` |
| `alpha` | 输入 | `const aclFloat16*` | 用于执行乘操作的标量 α 的指针。约束：**设备指针**，不可为 NULL |
| `a` | 输入 | `const aclFloat16*` | 矩阵 A 的指针。约束：**设备指针**，不可为 NULL |
| `lda` | 输入 | `int` | 矩阵 A 的主维。**预留参数，当前仅支持 -1**（连续内存） |
| `x` | 输入 | `const aclFloat16*` | 向量 x 的指针。约束：**设备指针**，不可为 NULL |
| `incx` | 输入 | `int` | 向量 x 中连续元素之间的步长。**预留参数，当前仅支持 -1**（连续内存） |
| `beta` | 输入 | `const aclFloat16*` | 用于执行乘操作的标量 β 的指针。约束：**设备指针**，不可为 NULL |
| `y` | 输入/输出 | `aclFloat16*` | 向量 y 的指针，既作为 bias 输入也作为结果输出（in-place 写回）。约束：**设备指针**，不可为 NULL |
| `incy` | 输入 | `int` | 向量 y 中连续元素之间的步长。**预留参数，当前仅支持 -1**（连续内存） |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `stream` | 输入 | `aclrtStream` | 执行算子所在的 Stream |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemv_ops.cpp:41-50`）：** 调用 `aclblasGemvEx`，dataTypeA=dataTypeX=dataTypeY=ACL_FLOAT16。

---

### 2.10 aclblasCreateHandleForHgemv

**接口签名：**
```c
aclError aclblasCreateHandleForHgemv(
    aclTransType transA, int m, int n, aclComputeType type, aclopHandle **handle);
```

**功能：** FP16 GEMV 的预编译句柄。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | 矩阵 A 是否转置的标记。支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `m` | 输入 | `int` | 矩阵 A 的行数。约束：`m > 0` |
| `n` | 输入 | `int` | 矩阵 A 的列数。约束：`n > 0` |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `handle` | 输出 | `aclopHandle**` | 算子执行 handle 的指针的指针。约束：不可为 NULL |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemv_ops.cpp:52-61`）：** 调用 `aclblasCreateHandleForGemvEx`，dataType 固定为 ACL_FLOAT16。

---

### 2.11 aclblasS8gemv

**接口签名：**
```c
aclError aclblasS8gemv(
    aclTransType transA, int m, int n,
    const int32_t *alpha, const int8_t *a, int lda,
    const int8_t *x, int incx,
    const int32_t *beta, int32_t *y, int incy,
    aclComputeType type, aclrtStream stream);
```

**功能：** INT8 版本的 GEMV：`y(INT32) = alpha(INT32) * op(A(INT8)) @ x(INT8) + beta(INT32) * y(INT32)`。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | 矩阵 A 是否转置的标记。支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `m` | 输入 | `int` | 矩阵 A 的行数。约束：`m > 0` |
| `n` | 输入 | `int` | 矩阵 A 的列数。约束：`n > 0` |
| `alpha` | 输入 | `const int32_t*` | 用于执行乘操作的标量 α 的指针（INT32 类型）。约束：**设备指针**，不可为 NULL |
| `a` | 输入 | `const int8_t*` | 矩阵 A 的指针（INT8 类型）。约束：**设备指针**，不可为 NULL |
| `lda` | 输入 | `int` | 矩阵 A 的主维。**预留参数，当前仅支持 -1**（连续内存） |
| `x` | 输入 | `const int8_t*` | 向量 x 的指针（INT8 类型）。约束：**设备指针**，不可为 NULL |
| `incx` | 输入 | `int` | 向量 x 中连续元素之间的步长。**预留参数，当前仅支持 -1**（连续内存） |
| `beta` | 输入 | `const int32_t*` | 用于执行乘操作的标量 β 的指针（INT32 类型）。约束：**设备指针**，不可为 NULL |
| `y` | 输入/输出 | `int32_t*` | 向量 y 的指针（INT32 类型），既作为 bias 输入也作为结果输出（in-place 写回）。约束：**设备指针**，不可为 NULL |
| `incy` | 输入 | `int` | 向量 y 中连续元素之间的步长。**预留参数，当前仅支持 -1**（连续内存） |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `stream` | 输入 | `aclrtStream` | 执行算子所在的 Stream |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemv_ops.cpp:74-83`）：** 调用 `aclblasGemvEx`，dataTypeA=INT8, dataTypeX=INT8, dataTypeY=INT32。

---

### 2.12 aclblasCreateHandleForS8gemv

**接口签名：**
```c
aclError aclblasCreateHandleForS8gemv(
    aclTransType transA, int m, int n, aclComputeType type, aclopHandle **handle);
```

**功能：** INT8 GEMV 的预编译句柄。

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `transA` | 输入 | `aclTransType` | 矩阵 A 是否转置的标记。支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ` |
| `m` | 输入 | `int` | 矩阵 A 的行数。约束：`m > 0` |
| `n` | 输入 | `int` | 矩阵 A 的列数。约束：`n > 0` |
| `type` | 输入 | `aclComputeType` | 计算精度。**当前仅支持 `ACL_COMPUTE_HIGH_PRECISION`** |
| `handle` | 输出 | `aclopHandle**` | 算子执行 handle 的指针的指针。约束：不可为 NULL |

**返回值：** 返回 `ACL_SUCCESS`（0）表示成功，返回其他值表示失败，详见 `aclError`。

**内部实现（源码 `gemv_ops.cpp:63-72`）：** 调用 `aclblasCreateHandleForGemvEx`，dataTypeA=INT8, dataTypeX=INT8, dataTypeY=INT32。

---

## 3. aclblas 接口之间的关系分析

### 3.1 调用依赖图

```
                    ┌──────────────────────────┐
                    │  aclblasGemmEx (核心接口)  │
                    │  aclopExecuteV2("GEMM")   │
                    └──────┬───────┬───────┬────┘
                           │       │       │
              ┌────────────┘       │       └────────────┐
              │                    │                    │
      ┌───────▼────────┐  ┌───────▼───────┐  ┌────────▼─────────┐
      │  aclblasHgemm  │  │ aclblasS8gemm │  │ (外部直接调用泛型) │
      │  dataType=FP16 │  │ A/B=INT8      │  │                  │
      │                │  │ C=INT32       │  │                  │
      └────────────────┘  └───────────────┘  └──────────────────┘

                    ┌──────────────────────────┐
                    │  aclblasCreateHandleFor   │
                    │  GemmEx (核心 Handle 接口) │
                    │  aclopCreateHandle("GEMM") │
                    └──────┬───────┬───────┬────┘
                           │       │       │
              ┌────────────┘       │       └────────────┐
              │                    │                    │
      ┌───────▼────────┐  ┌───────▼────────┐  ┌────────▼─────────┐
      │ CreateHandle   │  │ CreateHandle   │  │ (外部直接调用泛型) │
      │ ForHgemm       │  │ ForS8gemm      │  │                  │
      └────────────────┘  └────────────────┘  └──────────────────┘

                    ┌──────────────────────────┐
                    │  aclblasGemvEx           │
                    │  -> aclblasGemmEx(m,1,n)  │
                    └──────┬───────┬───────┬────┘
                           │       │       │
              ┌────────────┘       │       └────────────┐
              │                    │                    │
      ┌───────▼────────┐  ┌───────▼───────┐  ┌────────▼─────────┐
      │  aclblasHgemv  │  │ aclblasS8gemv │  │ (外部直接调用泛型) │
      │  -> GemvEx     │  │ -> GemvEx     │  │                  │
      │  dataType=FP16 │  │ A/X=INT8      │  │                  │
      │                │  │ Y=INT32       │  │                  │
      └────────────────┘  └───────────────┘  └──────────────────┘

                    ┌──────────────────────────┐
                    │  aclblasCreateHandleFor   │
                    │  GemvEx                   │
                    │  -> CreateHandleGemmEx    │
                    └──────┬───────┬───────┬────┘
                           │       │       │
              ┌────────────┘       │       └────────────┐
              │                    │                    │
      ┌───────▼────────┐  ┌───────▼────────┐  ┌────────▼─────────┐
      │ CreateHandle   │  │ CreateHandle   │  │ (外部直接调用泛型) │
      │ ForHgemv       │  │ ForS8gemv      │  │                  │
      └────────────────┘  └────────────────┘  └──────────────────┘
```

### 3.2 泛化与特例化

| 接口 | 角色 | 关系 |
|------|------|------|
| `aclblasGemmEx` | **最泛化**的 GEMM 接口 | 接受任意 `void*` + `aclDataType` |
| `aclblasHgemm` | aclblasGemmEx 的**特例化** | 数据类型固定为 FP16 |
| `aclblasS8gemm` | aclblasGemmEx 的**特例化** | A/B 固定为 INT8, C 固定为 INT32 |
| `aclblasGemvEx` | **最泛化**的 GEMV 接口 | 接受任意 `void*` + `aclDataType` |
| `aclblasHgemv` | aclblasGemvEx 的**特例化** | 数据类型固定为 FP16 |
| `aclblasS8gemv` | aclblasGemvEx 的**特例化** | A/X 固定为 INT8, Y 固定为 INT32 |
| GEMV vs GEMM | GEMV 是 GEMM 的**特例化**（n=1） | 所有 GEMV 内部退化为 GEMM |

**GEMV 退化关系：**
```
aclblasGemvEx(m, n) ≡ aclblasGemmEx(transA, N, N, m, 1, n)
```
即：GEMV = GEMM 的 n=1 退化场景。

### 3.3 Handle 接口与执行接口配对

每个执行接口都有对应的 Handle 预编译接口：

| 执行接口 | Handle 接口 | Handle 复用方式 |
|---------|------------|----------------|
| `aclblasGemmEx` | `aclblasCreateHandleForGemmEx` | `aclopExecWithHandle(handle, ...)` |
| `aclblasHgemm` | `aclblasCreateHandleForHgemm` | 同上 |
| `aclblasS8gemm` | `aclblasCreateHandleForS8gemm` | 同上 |
| `aclblasGemvEx` | `aclblasCreateHandleForGemvEx` | 同上 |
| `aclblasHgemv` | `aclblasCreateHandleForHgemv` | 同上 |
| `aclblasS8gemv` | `aclblasCreateHandleForS8gemv` | 同上 |

Handle 接口不包含 alpha/beta/data 参数，仅包含 shape/type/trans 信息。执行时通过 `aclopExecWithHandle` 传入数据和标量。

### 3.4 数据类型族分类

| 族 | GEMM 执行 | GEMM Handle | GEMV 执行 | GEMV Handle | 数据类型 |
|---|----------|------------|----------|------------|---------|
| **泛型族** | GemmEx | CreateHandleForGemmEx | GemvEx | CreateHandleForGemvEx | void* + dataType |
| **FP16 族** | Hgemm | CreateHandleForHgemm | Hgemv | CreateHandleForHgemv | aclFloat16 |
| **INT8 族** | S8gemm | CreateHandleForS8gemm | S8gemv | CreateHandleForS8gemv | int8_t/int32_t |

---

## 4. aclnn 候选替换接口分析

本节基于 aclnn 源码仓库（`aclnn/ops-nn/matmul/`）分析功能相似的接口。

### 4.1 aclnnGemm

**头文件：** `aclnn/ops-nn/matmul/gemm/op_host/op_api/aclnn_gemm.h`

**功能：** 两段式 GEMM 接口，`out = alpha * op(A) @ op(B) + beta * C`。

**计算公式：** `out = alpha * op(A) @ op(B) + beta * C`

---

#### 4.1.1 aclnnGemmGetWorkspaceSize（第一段：计算 workspace 大小）

**接口签名：**
```c
aclnnStatus aclnnGemmGetWorkspaceSize(
    const aclTensor* A, const aclTensor* B, const aclTensor* C,
    float alpha, float beta, int64_t transA, int64_t transB,
    aclTensor* out, int8_t cubeMathType,
    uint64_t* workspaceSize, aclOpExecutor** executor);
```

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `A` | 输入 | `const aclTensor*` | 左矩阵（m×k）。约束：**2 维**，device 侧，不可为 NULL。数据格式仅支持 ND |
| `B` | 输入 | `const aclTensor*` | 右矩阵（k×n）。约束：**2 维**，device 侧，不可为 NULL。数据格式仅支持 ND |
| `C` | 输入 | `const aclTensor*` | bias 矩阵。约束：shape 必须能与 A@B 结果 **broadcast**，device 侧，不可为 NULL。数据格式仅支持 ND |
| `alpha` | 输入 | `float` | 标量 α（**host 值**），类型固定为 float |
| `beta` | 输入 | `float` | 标量 β（**host 值**），类型固定为 float |
| `transA` | 输入 | `int64_t` | A 矩阵转置标记：`0` = 不转置，`1` = 转置。**不支持 NZ 对应值** |
| `transB` | 输入 | `int64_t` | B 矩阵转置标记：`0` = 不转置，`1` = 转置。**不支持 NZ 对应值** |
| `out` | 输出 | `aclTensor*` | 输出矩阵（m×n）。约束：shape 必须与 A@B 结果**完全一致**，不可为 NULL |
| `cubeMathType` | 输入 | `int8_t` | Cube 单元计算精度模式：`0`（KEEP_DTYPE）= FP16/BF16 直接在 Cube 单元以原始类型计算；`1`（ALLOW_FP32_DOWN_PRECISION）= FP32 降级到 FP16 计算 |
| `workspaceSize` | 输出 | `uint64_t*` | 返回需要在 device 侧申请的 workspace 字节大小 |
| `executor` | 输出 | `aclOpExecutor**` | 返回算子执行器，可在多次执行中复用，等价于 aclblas 的 `aclopHandle` |

**返回值：** 返回 `ACLNN_SUCCESS`（0）表示成功，返回其他值表示失败。

---

#### 4.1.2 aclnnGemm（第二段：执行计算）

**接口签名：**
```c
aclnnStatus aclnnGemm(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `workspace` | 输入 | `void*` | device 侧 workspace 内存地址。由调用方通过 `aclrtMalloc` 申请 |
| `workspaceSize` | 输入 | `uint64_t` | workspace 字节大小，由 `aclnnGemmGetWorkspaceSize` 返回 |
| `executor` | 输入 | `aclOpExecutor*` | 算子执行器，由 `aclnnGemmGetWorkspaceSize` 返回，可复用 |
| `stream` | 输入 | `aclrtStream` | 执行算子所在的 Stream |

**返回值：** 返回 `ACLNN_SUCCESS`（0）表示成功，返回其他值表示失败。

---

#### 4.1.3 数据类型与格式约束

**数据类型支持（源码 `aclnn_gemm.cpp:39`）：**

| 数据类型 | 支持状态 | 备注 |
|---------|---------|------|
| `DT_FLOAT`（FP32） | 支持 | — |
| `DT_FLOAT16`（FP16） | 支持 | — |
| `DT_BF16`（BFLOAT16） | 支持 | 需 DAV_2201 / DAV_3510 架构（源码 `aclnn_gemm.cpp:51-55`） |
| `DT_INT8` / `DT_INT32` | **不支持** | — |

**格式约束（源码 `aclnn_gemm.cpp:57-65`）：**
- A/B/C/out **仅支持 `FORMAT_ND`**，不支持 `FORMAT_FRACTAL_NZ` / `FORMAT_FRACTAL_Z`
- A/B 必须为 **2 维** tensor（源码 `CheckMatmul`）
- C 的 shape 必须能与 A@B 结果 **broadcast**（源码 `CheckBroadcast`）
- out 的 shape 必须与 A@B 结果**完全一致**（源码 `CheckOutShape`）

**关键约束汇总（源码 `CheckParams` 验证顺序）：**
1. A/B/C/out 不可为 NULL
2. 数据类型限于 `DT_FLOAT` / `DT_FLOAT16` / `DT_BF16`
3. A/B 必须为 2 维且满足矩阵乘法维度约束
4. C 的 shape 必须能与 A@B 结果 broadcast
5. out 的 shape 必须与 A@B 结果完全一致
6. `cubeMathType` 必须与数据类型兼容
7. 所有 tensor 格式必须为 `FORMAT_ND`

**计算精度语义（`cubeMathType`）：**

| cubeMathType | 含义 | FP16/BF16 行为 | FP32 行为 |
|-------------|------|---------------|----------|
| `0`（KEEP_DTYPE） | 保持输入类型计算 | 直接在 Cube 单元以原始类型计算 | 直接在 Cube 单元以 FP32 计算 |
| `1`（ALLOW_FP32_DOWN_PRECISION） | 允许降精度 | 同 KEEP_DTYPE | 降级到 FP16 计算 |

**executor 复用：** `GetWorkspaceSize` 返回的 `aclOpExecutor*` 可在多次执行中复用，等价于 aclblas 的 `aclopHandle`。

#### 4.1.4 Executor 输入缓存限制（实测验证）

**验证结论：** `aclnnGemm` 的 executor 在 `GetWorkspaceSize` 阶段 **内部缓存了输入张量 C 的数据**。复用 executor 多次调用时，每次计算使用的 C 值均为创建时的初始值，而非 device 内存中更新后的值。

**验证数据（FP16, 512x512x512, C=0, alpha=1, beta=1, 3 次连续调用）：**
```
iter 0: CIn=0 → COut=11.3984 (= 0 + A*B)
iter 1: CIn 显式拷回 11.3984，但 COut=11.3984 (executor 仍使用缓存 C=0)
iter 2: 同 iter 1，COut=11.3984
```

**影响分析：**
- In-place 累加（`C += A*B`）无法通过 executor 复用来实现
- 即使用独立输出缓冲 + `aclrtMemcpy DeviceToDevice` 拷回输入也不生效
- aclblas `aclblasGemmEx` 每次调用重新读取 matrixC 设备内存，无此限制

**建议：**
- 性能对比采用单次调用、C 初始化为零的方式
- 多 batch 独立推理场景（每次 C 重新初始化）可正常复用 executor
- 若需要累加语义，需每次重建 executor（但 GetWorkspaceSize ~440ms 开销不适用于高频场景）

---

### 4.2 aclnnMv

**头文件：** `aclnn/ops-nn/matmul/mv/op_host/op_api/aclnn_mv.h`

**功能：** 两段式矩阵-向量乘法接口，`out = self @ vec`。

**计算公式：** `out = self @ vec`

---

#### 4.2.1 aclnnMvGetWorkspaceSize（第一段：计算 workspace 大小）

**接口签名：**
```c
aclnnStatus aclnnMvGetWorkspaceSize(
    const aclTensor* self, const aclTensor* vec, aclTensor* out,
    int8_t cubeMathType,
    uint64_t* workspaceSize, aclOpExecutor** executor);
```

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `self` | 输入 | `const aclTensor*` | 输入矩阵（n×m）。约束：**2 维**，device 侧，不可为 NULL。数据格式支持 ND |
| `vec` | 输入 | `const aclTensor*` | 输入向量（长度为 m）。约束：**1 维**，device 侧，不可为 NULL。数据类型与 self 一致 |
| `out` | 输出 | `aclTensor*` | 输出向量（长度为 n）。约束：**1 维**，不可为 NULL。数据类型与 self 一致 |
| `cubeMathType` | 输入 | `int8_t` | Cube 单元计算精度模式：`0`（KEEP_DTYPE）= 保持输入数据类型计算，`1`（ALLOW_FP32_DOWN_PRECISION）= 允许降精度（FP32→FP16/HF16） |
| `workspaceSize` | 输出 | `uint64_t*` | 返回需要在 device 侧申请的 workspace 字节大小 |
| `executor` | 输出 | `aclOpExecutor**` | 返回算子执行器，可在多次执行中复用 |

**返回值：** 返回 `ACLNN_SUCCESS`（0）表示成功，返回其他值表示失败。

---

#### 4.2.2 aclnnMv（第二段：执行计算）

**接口签名：**
```c
aclnnStatus aclnnMv(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `workspace` | 输入 | `void*` | device 侧 workspace 内存地址。由调用方通过 `aclrtMalloc` 申请 |
| `workspaceSize` | 输入 | `uint64_t` | workspace 字节大小，由 `aclnnMvGetWorkspaceSize` 返回 |
| `executor` | 输入 | `aclOpExecutor*` | 算子执行器，由 `aclnnMvGetWorkspaceSize` 返回，可复用 |
| `stream` | 输入 | `aclrtStream` | 执行算子所在的 Stream |

**返回值：** 返回 `ACLNN_SUCCESS`（0）表示成功，返回其他值表示失败。

---

#### 4.2.3 数据类型与约束

**数据类型支持（源码 `aclnn_mv.cpp:34-35`）：**

| 数据类型 | 支持状态 | 备注 |
|---------|---------|------|
| `DT_FLOAT16`（FP16） | 支持 | — |
| `DT_FLOAT`（FP32） | 支持 | — |
| `DT_BF16`（BFLOAT16） | 支持 | — |
| `DT_INT8` / `DT_INT32` | **不支持** | — |

**关键约束汇总（源码 `CheckInputParams` 验证顺序）：**
1. self/vec/out 不可为 NULL
2. vec、out 的数据类型必须与 self 一致（源码 `CheckDtypeSame`）
3. 数据类型通过 arch rule 校验（含 SOC 架构兼容性）
4. shape：self 必须为 2 维（n×m），vec 必须为 1 维（长度为 m），out 必须为 1 维（长度为 n）
5. 仅支持 ND 格式

**特点：**
- **无 alpha/beta 参数**，纯矩阵向量乘法
- 内部实现：将 vec 通过 `UnsqueezeNd` 转为 2 维矩阵后走 matmul，结果再 `Reshape` 回 1 维向量

---

### 4.3 aclnnAddmv

**头文件：** `aclnn/ops-nn/matmul/addmv/op_host/op_api/aclnn_addmv.h`

**功能：** 两段式矩阵-向量乘法接口，语义与 GEMV 完全一致：`out = beta * self + alpha * (mat @ vec)`。

**计算公式：** `out = beta * self + alpha * (mat @ vec)`

---

#### 4.3.1 aclnnAddmvGetWorkspaceSize（第一段：计算 workspace 大小）

**接口签名：**
```c
aclnnStatus aclnnAddmvGetWorkspaceSize(
    const aclTensor* self, const aclTensor* mat, const aclTensor* vec,
    const aclScalar* alpha, const aclScalar* beta,
    aclTensor* out, int8_t cubeMathType,
    uint64_t* workspaceSize, aclOpExecutor** executor);
```

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `self` | 输入 | `const aclTensor*` | bias 向量（长度为 n 或标量）。约束：**≤1 维**（0 维或 1 维），device 侧，不可为 NULL |
| `mat` | 输入 | `const aclTensor*` | 输入矩阵（n×m）。约束：**2 维**，device 侧，不可为 NULL |
| `vec` | 输入 | `const aclTensor*` | 输入向量（长度为 m）。约束：**1 维**，device 侧，不可为 NULL |
| `alpha` | 输入 | `const aclScalar*` | 标量 α（**host 侧 aclScalar**）。约束：不可为 NULL，数据类型需满足 promote type 兼容性 |
| `beta` | 输入 | `const aclScalar*` | 标量 β（**host 侧 aclScalar**）。约束：不可为 NULL，数据类型需满足 promote type 兼容性 |
| `out` | 输出 | `aclTensor*` | 输出向量（长度为 n）。约束：**1 维**，不可为 NULL。shape[0] 需与 mat 行数一致 |
| `cubeMathType` | 输入 | `int8_t` | Cube 单元计算精度模式：`0`（KEEP_DTYPE）= 保持输入数据类型计算，`1`（ALLOW_FP32_DOWN_PRECISION）= 允许降精度 |
| `workspaceSize` | 输出 | `uint64_t*` | 返回需要在 device 侧申请的 workspace 字节大小 |
| `executor` | 输出 | `aclOpExecutor**` | 返回算子执行器，可在多次执行中复用 |

**返回值：** 返回 `ACLNN_SUCCESS`（0）表示成功，返回其他值表示失败。

---

#### 4.3.2 aclnnAddmv（第二段：执行计算）

**接口签名：**
```c
aclnnStatus aclnnAddmv(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

**参数说明：**

| 参数名 | 输入/输出 | 类型 | 说明 |
|--------|----------|------|------|
| `workspace` | 输入 | `void*` | device 侧 workspace 内存地址。由调用方通过 `aclrtMalloc` 申请 |
| `workspaceSize` | 输入 | `uint64_t` | workspace 字节大小，由 `aclnnAddmvGetWorkspaceSize` 返回 |
| `executor` | 输入 | `aclOpExecutor*` | 算子执行器，由 `aclnnAddmvGetWorkspaceSize` 返回，可复用 |
| `stream` | 输入 | `aclrtStream` | 执行算子所在的 Stream |

**返回值：** 返回 `ACLNN_SUCCESS`（0）表示成功，返回其他值表示失败。

---

#### 4.3.3 数据类型与约束

**数据类型支持（源码 `aclnn_addmv.cpp:39-41`）：**

| 数据类型 | 支持状态 | 备注 |
|---------|---------|------|
| `DT_FLOAT`（FP32） | 支持 | — |
| `DT_FLOAT16`（FP16） | 支持 | — |
| `DT_BF16`（BFLOAT16） | 支持 | — |
| `DT_DOUBLE`（FP64） | 支持 | — |
| `DT_INT32` | 支持 | — |
| `DT_INT64` | 支持 | — |
| `DT_INT16` | 支持 | — |
| `DT_INT8` | 支持 | 但 matmul 路径不支持，走 Mul+ReduceSum 路径 |
| `DT_UINT8` | 支持 | 同 INT8 |
| `DT_BOOL` | 支持 | 走 LogicalAnd/LogicalOr 路径 |

**promote type 推导机制（源码 `CheckPromoteType`）：**

| 推导步骤 | 参与方 | 说明 |
|---------|--------|------|
| step 1 | mat ↔ vec | 推导 mat 与 vec 的 promote type |
| step 2 | alpha ↔ promoteType(step1) | 若 alpha≠1，推导 alpha 与 step1 结果的 promote type |
| step 3 | beta ↔ self | 若 beta≠1，推导 beta 与 self 的 promote type |
| step 4 | promoteType(step3) ↔ promoteType(step2) | 推导两部分结果的最终 promote type |
| step 5 | promoteType(final) → out | 校验最终类型能否 cast 到 out 的数据类型 |

**关键约束汇总（源码 `CheckParams` 验证顺序）：**
1. self/mat/vec/alpha/beta/out 不可为 NULL（源码 `CheckNotNull`）
2. 所有参数数据类型在 `addmvDtypeSupportList` 范围内（源码 `CheckDtypeValid`）
3. 满足 promote type 推导兼容性（源码 `CheckPromoteType`）
4. 维度约束：self ≤ 1 维，mat = 2 维，vec = 1 维，out = 1 维；mat 列数 = vec 长度，mat 行数 = out 长度（源码 `CheckTensorDimAndSize`）
5. `cubeMathType` 兼容性校验（源码 `CheckMathType`）
6. **不支持 `FORMAT_FRACTAL_NZ`**（源码 `CheckFormat`）
7. **不支持 mat 转置**（无 transA 参数）

**matmul 路径 vs Mul+ReduceSum 路径（源码 `aclnn_addmv.cpp:331-366`）：**

| 路径 | 触发条件 | 内部实现 |
|------|---------|---------|
| **matmul 路径** | mat/vec 的 promote type 在 `matmulDtypeSupportList`（FLOAT/FP16/BF16）中 | 走 `GetMatMulResult`，vec unsqueeze 为 2 维后走 Cube matmul |
| **Mul+ReduceSum 路径** | mat/vec 的 promote type 不支持 matmul（如 INT8/UINT8/BOOL） | 走 `GetMulResult`，逐元素乘法后沿第 1 维 ReduceSum |

---

### 4.4 aclnnGemm vs aclnnAddmv vs aclnnMv 对比

| 维度 | aclnnGemm | aclnnAddmv | aclnnMv |
|------|-----------|------------|---------|
| **公式** | `alpha*A@B + beta*C` | `beta*self + alpha*(mat@vec)` | `self@vec` |
| **适用场景** | GEMM（矩阵-矩阵） | GEMV（矩阵-向量） | GEMV 无 alpha/beta |
| **A/B 维度** | 均 2 维 | mat 2 维, vec 1 维 | self 2 维, vec 1 维 |
| **输出维度** | 2 维 | 1 维 | 1 维 |
| **alpha/beta** | float 值 | aclScalar | 无 |
| **transA/transB** | 支持 (0/1) | 不支持 | 不支持 |
| **数据类型** | FLOAT, FP16, BF16 | 广泛（需 promote type 兼容） | FP16, FLOAT, BF16, COMPLEX |
| **NZ 格式** | 不支持 | 不支持 | 不支持 |
| **两段式** | 是 | 是 | 是 |
| **executor 复用** | 是 | 是 | 是 |

---

## 5. 替换方案分析

### 5.1 可替换接口映射表

| # | aclblas 接口 | 推荐 aclnn 替代 | 可行性 | 替代方式 |
|---|-------------|----------------|--------|---------|
| 1 | `aclblasGemmEx` (FP16/FLOAT/BF16) | `aclnnGemm` | **可替换** | 构建 Tensor 描述符，alpha/beta 从设备指针转为 host float 值 |
| 2 | `aclblasCreateHandleForGemmEx` | `aclnnGemmGetWorkspaceSize` | **可替换** | executor 等价于 aclopHandle，可复用 |
| 3 | `aclblasHgemm` | `aclnnGemm` | **可替换** | 同 #1，数据类型固定 FP16 |
| 4 | `aclblasCreateHandleForHgemm` | `aclnnGemmGetWorkspaceSize` | **可替换** | 同 #2 |
| 5 | `aclblasGemvEx` (FP16/FLOAT/BF16) | `aclnnGemm` (n=1) | **可替换** | GEMV 退化为 GEMM，n=1 |
| 5a | `aclblasGemvEx` (FP16/FLOAT/BF16) | `aclnnAddmv` | **可替换** | alpha/beta/scalar 直接透传；保持 aclScalar* 传参；数据类型支持更广泛（含 INT8/UINT8/BOOL 等），详见 5.5 |
| 6 | `aclblasCreateHandleForGemvEx` | `aclnnGemmGetWorkspaceSize` (n=1) | **可替换** | 同 #2 |
| 6a | `aclblasCreateHandleForGemvEx` | `aclnnAddmvGetWorkspaceSize` | **可替换** | 同 #5a |
| 7 | `aclblasHgemv` | `aclnnGemm` (n=1) | **可替换** | 同 #3 |
| 7a | `aclblasHgemv` | `aclnnAddmv` | **可替换** | 同 #5a，数据类型固定 FP16 |
| 8 | `aclblasCreateHandleForHgemv` | `aclnnGemmGetWorkspaceSize` (n=1) | **可替换** | 同 #4 |
| 8a | `aclblasCreateHandleForHgemv` | `aclnnAddmvGetWorkspaceSize` | **可替换** | 同 #7a |
| 11 | `aclblasS8gemv` | `aclnnAddmv` | **可替换** | 通过 aclnnAddmv 的 Mul+ReduceSum 路径支持 INT8×INT8→INT32，详见 5.5 |
| 12 | `aclblasCreateHandleForS8gemv` | `aclnnAddmvGetWorkspaceSize` | **可替换** | 同 #11 |

### 5.1a 逐接口替换方案详解

#### 5.1a.1 GEMM 类：aclblasGemmEx / aclblasHgemm → aclnnGemm

**接口签名对比：**

| | aclblas（一段式） | aclnn（两段式） |
|--|-------------------|----------------|
| 阶段 1 | `aclblasCreateHandleForGemmEx(transA, transB, transC, m, n, k, dataTypeA, dataTypeB, dataTypeC, type, &handle)` | `aclnnGemmGetWorkspaceSize(A, B, C, alpha, beta, transA, transB, out, cubeMathType, &workspaceSize, &executor)` |
| 阶段 2 | `aclblasGemmEx(transA, transB, transC, m, n, k, alpha, matrixA, lda, dataTypeA, matrixB, ldb, dataTypeB, beta, matrixC, ldc, dataTypeC, type, stream)` | `aclnnGemm(workspace, workspaceSize, executor, stream)` |
| Handle 复用 | `aclopExecWithHandle(handle, ...)` 多组数据复用 handle | `executor` 内部状态不可变，相同 shape 需重建 |

**参数映射：**

| aclblas 参数 | aclnn 参数 | 映射说明 |
|-------------|-----------|---------|
| `transA`/`transB` | `transA`/`transB` | `ACL_TRANS_N`→0, `ACL_TRANS_T`→1；`ACL_TRANS_NZ`/`ACL_TRANS_NZ_T` **不支持**（见 5.3.4） |
| `transC` | 无 | aclnn 无 transC，输出格式由 `out` Tensor 的 format 隐式决定 |
| `m`, `n`, `k` | 无（由 shape 推导） | A shape = `{m, k}`（transA=N）或 `{k, m}`（transA=T）<br/>B shape = `{k, n}`（transB=N）或 `{n, k}`（transB=T） |
| `alpha`, `beta`（device ptr） | `alpha`, `beta`（float） | 从设备指针读取 host float 值，简化内存管理 |
| `matrixA`, `lda`, `dataTypeA` | `A`（aclTensor*） | 构造 `aclCreateTensor({m,k}, dataTypeA, ...)` 绑定 matrixA 内存<br/>lda=-1→ strides=nullptr（连续） |
| `matrixB`, `ldb`, `dataTypeB` | `B`（aclTensor*） | 同上，shape 为 `{k,n}` |
| `matrixC`, `ldc`, `dataTypeC` | `C`（aclTensor*） | Bias 输入 Tensor，shape 为 `{m,n}` |
| — | `out`（aclTensor*） | **新增参数**。aclblas 原地写 matrixC，aclnn 需额外 out Tensor（可指向同一设备内存） |
| `type`（aclComputeType） | `cubeMathType`（int8_t） | 精度模式枚举需转换为 CubeMathType 值；`HIGH_PRECISION` 不等价于 `KEEP_DTYPE`（见 5.3.3） |

**关键差异点：**
1. **两段式执行**：aclnn 分离 Workspace 查询和执行，调用方需管理 workspace 内存（`aclrtMalloc`/`aclrtFree`）
2. **alpha/beta 类型**：aclnn 使用 host float 值，无需设备内存分配和拷贝
3. **形状隐式化**：m/n/k 由 Tensor shape 推导，避免参数不一致
4. **out Tensor 分离**：aclnn 输入（C）和输出（out）分离，C 仅作 bias 输入；可让 out 与 C 指向同一设备内存实现类似 in-place
5. **数据类型嵌入**：dtype 绑定在 aclTensor 中，无需单独传递
6. **A/B 不支持 INT8**：aclnnGemm 的 A/B matrix **仅支持 DT_FLOAT/DT_FLOAT16/DT_BF16**，不支持 INT8。aclblasS8gemm 的 INT8×INT8→INT32 场景无法替换为 aclnnGemm

**迁移模式（伪代码）：**
```cpp
// ===== 替换前（aclblas） =====
float hAlpha = 1.0f, hBeta = 0.0f;
void *dAlpha, *dBeta;
aclrtMalloc(&dAlpha, sizeof(float), ...);
aclrtMemcpy(dAlpha, &hAlpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
// ... 同样处理 dBeta
aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    m, n, k, dAlpha, dA, -1, ACL_FLOAT, dB, -1, ACL_FLOAT,
    dBeta, dC, -1, ACL_FLOAT, ACL_COMPUTE_HIGH_PRECISION, stream);
aclrtFree(dAlpha); aclrtFree(dBeta);

// ===== 替换后（aclnn） =====
auto tensorA = aclCreateTensor({m, k}, ACL_FLOAT, ...);
auto tensorB = aclCreateTensor({k, n}, ACL_FLOAT, ...);
auto tensorC = aclCreateTensor({m, n}, ACL_FLOAT, ...);
auto tensorOut = aclCreateTensor({m, n}, ACL_FLOAT, ...);
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnGemmGetWorkspaceSize(tensorA, tensorB, tensorC,
    1.0f, 0.0f, 0, 0, tensorOut, 0, &workspaceSize, &executor);
void *workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ...);
aclnnGemm(workspace, workspaceSize, executor, stream);
```

**aclblasHgemm 特例：** 与 GemmEx 映射方式相同，差异仅在于数据类型固定为 ACL_FLOAT16。迁移到 aclnnGemm 后，类型由 aclTensor 指定，不再受限。

---

#### 5.1a.2 GEMV 类（方案 A）：aclblasGemvEx / aclblasHgemv → aclnnGemm(n=1)

**适用场景：** 数据类型在 {FLOAT, FP16, BF16} 范围内，或需要 transA 支持。

**接口签名对比：**

| | aclblas | aclnn |
|--|---------|-------|
| 阶段 1 | `aclblasCreateHandleForGemvEx(transA, m, n, dataTypeA, dataTypeX, dataTypeY, type, &handle)` | `aclnnGemmGetWorkspaceSize(A, B, C, alpha, beta, transA, transB, out, cubeMathType, &workspaceSize, &executor)` |
| 阶段 2 | `aclblasGemvEx(transA, m, n, alpha, a, lda, dataTypeA, x, incx, dataTypeX, beta, y, incy, dataTypeY, type, stream)` | `aclnnGemm(workspace, workspaceSize, executor, stream)` |

**参数映射：**

| aclblas GemvEx | aclnn Gemm(n=1) | 映射说明 |
|----------------|-----------------|---------|
| `transA` | `transA`，`transB`=0 | ACL_TRANS_N→0, ACL_TRANS_T→1<br/>B 无需转置 |
| `m`, `n` | 无（由 shape 推导） | A shape = `{m, n}`（transA=N）或 `{n, m}`（transA=T）<br/>B shape = `{n, 1}`（vec unsqueeze 为列向量） |
| `alpha`, `beta`（device ptr） | `alpha`, `beta`（float） | 从设备指针读出 host float 值 |
| `a`, `lda`, `dataTypeA` | `A`（aclTensor*） | 构造 2D Tensor，shape = `{m, n}` |
| `x`, `incx`, `dataTypeX` | `B`（aclTensor*） | 构造 2D Tensor，shape = `{n, 1}`<br/>需先将 vec unsqueeze 为列矩阵 |
| `y`（输入/输出） | `C`（aclTensor*） | bias/old 结果，shape = `{m, 1}` |
| — | `out`（aclTensor*） | 输出 Tensor，shape = `{m, 1}`，需 squeeze 回 1D |
| `type`（aclComputeType） | `cubeMathType`（int8_t） | 同 5.1a.1 |

**关键差异点（除 5.1a.1 已列出的通用差异外）：**
1. **维度变换开销**：vec 需 unsqueeze 为 `{n,1}`（`l0op::UnsqueezeNd`），out 需 squeeze 回 1D
2. **incx/incy 丢失**：aclblas 支持非连续向量（incx≠1），aclnn 仅支持连续 Tensor；非连续场景需先 `Contiguous` 转换
3. **GEMV 语义模糊**：使用 GEMM 接口做 GEMV 降低代码可读性

**迁移模式：**
```cpp
// ===== 替换前 =====
aclblasGemvEx(ACL_TRANS_N, m, n, &hAlpha, dA, -1, ACL_FLOAT,
    dX, 1, ACL_FLOAT, &hBeta, dY, 1, ACL_FLOAT, ACL_COMPUTE_HIGH_PRECISION, stream);

// ===== 替换后 =====
// 方案 A: aclnnGemm(n=1)
auto tensorA = aclCreateTensor({m, n}, ACL_FLOAT, ...);
auto tensorB = aclCreateTensor({n, 1}, ACL_FLOAT, ...); // vec → 列矩阵
auto tensorC = aclCreateTensor({m, 1}, ACL_FLOAT, ...);
auto tensorOut = aclCreateTensor({m, 1}, ACL_FLOAT, ...);
aclnnGemmGetWorkspaceSize(tensorA, tensorB, tensorC, alpha, beta,
    0, 0, tensorOut, 0, &workspaceSize, &executor);
aclnnGemm(workspace, workspaceSize, executor, stream);
// 结果在 tensorOut 中，squeeze 为 1D 使用
```

---

#### 5.1a.3 GEMV 类（方案 B）：aclblasGemvEx / aclblasHgemv / aclblasS8gemv → aclnnAddmv

**适用场景：** 所有 GEMV 场景，尤其推荐。支持更广的数据类型，语义直接对应。

**接口签名对比：**

| | aclblas（一段式） | aclnn（两段式） |
|--|-------------------|----------------|
| 阶段 1 | `aclblasCreateHandleForGemvEx(transA, m, n, dataTypeA, dataTypeX, dataTypeY, type, &handle)` | `aclnnAddmvGetWorkspaceSize(self, mat, vec, alpha, beta, out, cubeMathType, &workspaceSize, &executor)` |
| 阶段 2 | `aclblasGemvEx(transA, m, n, alpha, a, lda, dataTypeA, x, incx, dataTypeX, beta, y, incy, dataTypeY, type, stream)` | `aclnnAddmv(workspace, workspaceSize, executor, stream)` |

**参数映射：**

| aclblas GemvEx | aclnn Addmv | 映射说明 |
|----------------|-------------|---------|
| `transA` | 无 | **aclnnAddmv 不支持 transA**。如需转置，请使用方案 A（aclnnGemm）或手动转置 |
| `m`, `n` | 无（由 shape 推导） | mat shape = `{m, n}`，vec shape = `{n}`，self/out shape = `{m}` |
| `alpha`（device ptr） | `alpha`（aclScalar*） | **保持指针传参**，构造 host 侧 aclScalar |
| `beta`（device ptr） | `beta`（aclScalar*） | 同上 |
| `a`, `lda`, `dataTypeA` | `mat`（aclTensor*） | 构造 2D Tensor `{m, n}`，lda=-1→连续 |
| `x`, `incx`, `dataTypeX` | `vec`（aclTensor*） | 构造 1D Tensor `{n}`，incx≠1 需先 Contiguous |
| `y`（输入） | `self`（aclTensor*） | Bias 输入，1D Tensor `{m}` |
| `y`（输出） | `out`（aclTensor*） | 输出，1D Tensor `{m}`，可与 self 指向同一内存 |
| `type`（aclComputeType） | `cubeMathType`（int8_t） | 同 5.1a.1 |

**关键差异点（除 5.1a.1 中 #1-#5 通用差异外）：**
1. **无需维度变换**：所有操作在 1D/2D 原生语义中进行，无需 unsqueeze/squeeze
2. **transA 不支持**：`aclnnAddmv` 没有转置参数，transA=T 场景只能用方案 A 或手动转置
3. **incx/incy 丢失**：同 5.1a.2
4. **alpha/beta 类型**：aclnnAddmv 使用 `aclScalar*`（host 侧），相比 aclnnGemm 的 float 更接近 aclblas 原语义
5. **异构类型自动推导**：mat/vec/self/alpha/beta 可不全同类型，通过 promote type 统一
6. **双计算路径**（相比 GEMM 固定 Cube 路径）：
   - promote type ∈ {FLOAT, FP16, BF16} → Cube matmul（高性能）
   - promote type ∈ 其他（INT8/BOOL 等）→ Mul + ReduceSum（通用）

**迁移模式：**
```cpp
// ===== 替换前（aclblasGemvEx） =====
aclError status = aclblasGemvEx(ACL_TRANS_N, m, n, dAlpha, dA, -1, ACL_FLOAT,
    dX, 1, ACL_FLOAT, dBeta, dY, 1, ACL_FLOAT, ACL_COMPUTE_HIGH_PRECISION, stream);

// ===== 替换后（aclnnAddmv） =====
auto tensorMat = aclCreateTensor({m, n}, ACL_FLOAT, ...);    // mat
auto tensorVec = aclCreateTensor({n}, ACL_FLOAT, ...);        // vec
auto tensorSelf = aclCreateTensor({m}, ACL_FLOAT, ...);       // self
auto tensorOut = aclCreateTensor({m}, ACL_FLOAT, ...);        // out
auto scalarAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
auto scalarBeta = aclCreateScalar(&hBeta, ACL_FLOAT);
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnAddmvGetWorkspaceSize(tensorSelf, tensorMat, tensorVec,
    scalarAlpha, scalarBeta, tensorOut, 0, &workspaceSize, &executor);
void *workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ...);
aclnnAddmv(workspace, workspaceSize, executor, stream);
```

**各 aclblas 接口的 Addmv 迁移要点：**

| aclblas 接口 | aclnnAddmv 参数 | 特别说明 |
|-------------|----------------|---------|
| `aclblasGemvEx`（通用） | mat/vec/self/out 按 dtype 分别构造 aclTensor | alpha/beta 构造 aclScalar 时需匹配实际数据类型 |
| `aclblasHgemv`（FP16） | 同上，固定 ACL_FLOAT16 | 迁移后类型不再受限，可支持其他类型输入 |
| `aclblasS8gemv`（INT8） | mat/vec 用 ACL_INT8，self/out 用 ACL_INT32 | alpha/beta 构造 aclScalar 用 ACL_INT32<br/>内部走 Mul+ReduceSum 路径 |

---

#### 5.1a.4 Handle 创建类通用模式：aclblasCreateHandleForXxx → aclnnXxxGetWorkspaceSize

所有 `aclblasCreateHandleFor*` 接口遵循一致的替换模式：

| aclblas | aclnn |
|---------|-------|
| `aclblasCreateHandleForGemmEx(...)` → `aclopHandle* handle` | `aclnnGemmGetWorkspaceSize(...)` → `aclOpExecutor* executor` |
| `aclopExecWithHandle(handle, ...)` 执行 | `aclnnGemm(workspace, workspaceSize, executor, stream)` 执行 |
| `aclopDestroyHandle(handle)` 销毁 | executor 无需显式销毁（执行完毕后自动释放） |

**差异：**
1. **executor 不可重复使用**：aclnn 的 executor 是单次执行对象，相同 shape 需重新创建
2. **无参数绑定**：aclblas handle 可绑定形状/类型参数后多组数据复用，aclnn 所有参数在 GetWorkspaceSize 时传入
3. **workspace 管理**：aclnn 需调用方管理 workspace 内存，aclblas handle 内部管理

### 5.2 不可替换接口及原因

| # | aclblas 接口 | 不可替换原因 | 建议处理 |
|---|-------------|-------------|---------|
| 9 | `aclblasS8gemm` | aclnnGemm 不支持 INT8/INT32 数据类型；aclnnAddmv 仅支持 GEMV 非 GEMM | 方案 A：直接删除（仅 UT 使用）；方案 B：保留 deprecated fallback |
| 10 | `aclblasCreateHandleForS8gemm` | 同上 | 同上 |

### 5.3 差异点汇总

#### 5.3.1 执行模型差异

| 维度 | aclblas | aclnn |
|------|---------|-------|
| **调用方式** | 一段式（直接执行） | 两段式（GetWorkspaceSize + Execute） |
| **预编译复用** | `aclopHandle` + `aclopExecWithHandle` | `aclOpExecutor` 复用 |
| **Workspace 管理** | 内部处理 | 调用方管理（`aclrtMalloc`/`aclrtFree`） |

#### 5.3.2 参数传递差异

| 维度 | aclblas | aclnn |
|------|---------|-------|
| **alpha/beta** | 设备指针（需 `aclrtMalloc` + `aclrtMemcpy`） | **host 标量值**（float / aclScalar） |
| **形状参数** | `m`/`n`/`k` 显式传入行列数 | **由 aclTensor shape 隐式推导** |
| **数据类型传递** | 显式传入 `dataTypeA`/`dataTypeX`/`dataTypeY` | **由 aclTensor 的 `GetDataType()` 隐式获取** |
| **异构类型输入** | GemvEx 支持 A/x/y 使用不同数据类型，各自独立指定 | **通过 promote type 推导统一为公共类型**，无需额外参数 |
| **leading dimension** | `lda/ldb/ldc`（仅支持 -1） | `aclTensor strides`（传 nullptr 即连续） |
| **向量步长 incx/incy** | `incx`/`incy` 控制向量元素间距，支持非连续向量 | **仅支持连续 Tensor**；非连续需先调用 `Contiguous` 转换 |
| **矩阵转置控制** | GemvEx/GemmEx 通过 `transA`/`transB` 控制转置，支持 `N/T/NZ/NZ_T` | aclnnAddmv **不支持 transA**；aclnnGemm 支持 transA/transB |
| **计算精度控制** | `aclComputeType` 枚举（`HIGH_PRECISION` / `LOW_PRECISION`） | `int8_t cubeMathType`（`0`=KEEP_DTYPE，其他值对应不同精度模式） |
| **输入输出方式** | matrixC/y 原地写（in-place），y 同时是输入和输出 | **需单独创建 out Tensor**，self 和 out 可指向同一内存实现类似 in-place |

#### 5.3.3 计算精度语义差异（重要！）

**Cube matmul 路径（aclnnGemm / aclnnAddmv 的 Cube 路径）：**

| 输入数据类型 | aclblas (`HIGH_PRECISION`) | aclnn (`cubeMathType=0`, KEEP_DTYPE) | 是否等价 |
|-------------|---------------------------|-------------------------------------|---------|
| **FP32** | 内部 FP32 计算 | cubeMathType=0：内部 FP32 计算 | **等价** |
| **FP16** | **内部升级到 FP32** 计算 | **直接使用 FP16** 在 Cube 单元计算 | **不等价** |
| **BF16** | **内部升级到 FP32** 计算 | **直接使用 BF16** 在 Cube 单元计算 | **不等价** |

**核心差异：**
- `ACL_COMPUTE_HIGH_PRECISION`：牺牲性能换精度，FP16/BF16 输入内部升级到 FP32
- `KEEP_DTYPE (0)`：牺牲精度换性能，FP16/BF16 输入直接在 Cube 硬件上以原始类型计算
- 迁移建议：传 `cubeMathType=0`，FP16/BF16 场景虽然精度行为不等价，但 aclnn 利用 Cube 硬件加速获得显著性能优势

**aclnnAddmv 的 Mul+ReduceSum 路径（INT8/UINT8/BOOL/INT16 等非 Cube 类型）：**
- 不涉及 Cube 硬件，使用逐元素 Mul + ReduceSum（或 BOOL 路径的 LogicalAnd + ReduceAny）
- 精度行为等同于逐元素标量运算，**与 aclblas 行为等价**（均为精确整数/布尔运算）
- `cubeMathType` 参数在该路径下不生效

#### 5.3.4 NZ 格式差异

| aclblas 场景 | aclnn 迁移方案 | 额外开销 |
|-------------|---------------|---------|
| `transA=N, transB=N, transC=N`（全 ND） | `aclnnGemm` 直接替换 | 无 |
| `transA=NZ` 或 `transB=NZ` | 需 `aclnnTransData` NZ→ND 转换 | 5-15% 开销 |
| `transC=NZ` | `aclnnGemm` 计算后 ND→NZ 转换 | 5-15% 开销 |
| 全 NZ 链路 | 继续使用 `aclopExecuteV2` 或等待 CANN 支持 | - |

**关键结论：** `aclnnGemm` 源码 `CheckFormat` 强制要求 A/B/C/out 全部为 `FORMAT_ND`。任何 NZ 场景均无法直接使用。

#### 5.3.5 transC 概念差异

- **aclblas**：`transC` 控制输出矩阵的格式（N 或 NZ）
- **aclnn**：无 `transC` 概念，输出格式由 `out` Tensor 的 format 隐式决定
- 由于 `aclnnGemm` 仅支持 ND 输出，`transC=NZ` 场景无法直接替换

#### 5.3.6 数据类型支持差异

| 场景 | aclblas 接口 | 支持的数据类型 | aclnn 替代接口 | 支持的数据类型 |
|------|-------------|--------------|----------------|--------------|
| GEMM（通用） | `aclblasGemmEx` | DT_FLOAT, DT_FLOAT16, DT_BF16（3 种） | `aclnnGemm` | DT_FLOAT, DT_FLOAT16, DT_BF16（等价） |
| GEMM（FP16） | `aclblasHgemm` | DT_FLOAT16（仅 1 种） | `aclnnGemm` | DT_FLOAT, DT_FLOAT16, DT_BF16（覆盖更广） |
| GEMM（INT8） | `aclblasS8gemm` | DT_INT8（A/B）→ DT_INT32（C） | 无可替代 | — |
| GEMV（通用） | `aclblasGemvEx` | DT_FLOAT, DT_FLOAT16, DT_BF16（3 种） | `aclnnAddmv` | DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, DT_UINT8, DT_INT16, DT_INT32, DT_INT64, DT_DOUBLE, DT_BOOL（**10 种**） |
| GEMV（FP16） | `aclblasHgemv` | DT_FLOAT16（仅 1 种） | `aclnnAddmv` | 同上 10 种（覆盖更广） |
| GEMV（INT8） | `aclblasS8gemv` | DT_INT8（A/x）→ DT_INT32（y） | `aclnnAddmv` | 同上 10 种，INT8 走 Mul+ReduceSum 路径 |

**结论：** `aclnnAddmv` 的类型覆盖显著优于 aclblas 各 GEMV 接口。对于原本仅支持 FP16 的 `aclblasHgemv` 和支持 FP16/FLOAT/BF16 的 `aclblasGemvEx`，迁移到 `aclnnAddmv` 后无需做类型转换。而原本"不可替换"的 `aclblasS8gemv`，通过 `aclnnAddmv` 的 Mul+ReduceSum 路径获得替换能力。

### 5.4 疑问与待确认事项

#### 疑问 1：是否有外部业务代码调用 aclblas？

**当前状态：** 仅 `tests/acl_ut/ut/acl/testcase/acl_blas_unittest.cpp` 使用。

**待确认：** 是否有项目外部（非本仓库）的业务代码依赖 `libacl_cblas.so`？如有，迁移计划需与相关业务方协调。

#### 疑问 2：CANN 是否计划提供 INT8 GEMM 的 aclnn 接口？

**当前状态：** aclnn 不支持 INT8xINT8→INT32。

**待确认：** CANN 路线图中是否有 INT8 GEMM 的 aclnn 接口计划？时间窗口？如果有近期计划，可考虑保留 deprecated fallback。

#### 疑问 3：aclnnGemmV3 是否适用于本项目？

`aclnnGemmV3` 与 `aclnnGemm` 功能相同，但不支持 FLOAT 类型，且仅支持 FLOAT16/BF16。需要确认：
- V3 是否在目标硬件上可用？
- V3 的 C 参数为原地累加输出（in-place），是否更贴近 aclblas 的 matrixC 原地写语义？
- 如果目标场景仅为 FP16，是否应优先使用 V3？

#### 疑问 4：aclnn 中是否存在 GemmV3 的头文件？

在本项目的 aclnn 源码中搜索 `aclnnGemmV3`，需确认是否存在对应的头文件和实现。如果在其他 CANN 版本中提供，需确认目标 CANN 版本是否包含。

#### 疑问 5：aclblas 的 prof_api_reg 注册项如何处理？

当前 `api/acl/common/prof_api_reg.cpp` 注册了 12 个 Aclblas ProfType。下线后：
- 是否需要保留 profiling 兼容性（旧的 profiling 数据引用这些类型）？
- 还是直接移除，profiling 改用 aclnn 的 profiling 类型？

#### 疑问 6：aclblas 的 NZ 格式 block 参数是否与 aclnn 一致？

aclblas 内部 NZ 格式的 block 参数：
- `BLOCK = 16`, `BLOCK_REDUCE = 16`（非 INT8）
- `BLOCK_REDUCE_INT8 = 32`（INT8）

需确认 aclnn 中 `aclnnTransData` 或 NZ 相关接口的 block 参数是否一致，以避免格式转换后的数据不兼容。

#### 疑问 7：aclnn executor 不支持 in-place 输入更新是否有计划修复？

**已验证（simple_benchmark）：** acnnnGemm executor 在创建时缓存输入张量 C 的初始数据。复用 executor 多次调用时，输入 C 始终使用缓存值而非当前 device 内存数据。aclnnAddmv 也存在相同问题。

**影响范围：**
- 任何需 `C += A*B` 累加语义的场景无法通过 executor 复用来实现
- `aclnnGemm` 和 `aclnnAddmv` 均受影响

**待确认：**
1. 这是当前 CANN 版本的设计限制还是 bug？
2. 未来版本是否计划让 executor 每次执行时重新读取输入 tensor 数据？
3. 如不支持修复，是否有替代 API（如 `aclnnGemmV3`）支持 in-place 累加？

---

### 5.5 GEMV 替换方案对比：aclnnGemm(n=1) vs aclnnAddmv

对于 GEMV（矩阵-向量乘法）场景，存在两种可行的 aclnn 替换方案，分析如下。

#### 5.5.1 替换映射

| aclblas 接口 | aclnnGemm(n=1) 方式 | aclnnAddmv 方式 |
|-------------|-------------------|----------------|
| `aclblasGemvEx` | `aclnnGemm(A, B_vec, C, alpha, beta, transA, transB, out_mat, ...)`<br/>需将 vec/x unsqueeze 为 2D（n=1），out squeeze 回 1D | `aclnnAddmv(self, mat, vec, alpha, beta, out, cubeMathType, ...)`<br/>语义直接对应，无需维度变换 |
| `aclblasHgemv` | 同 GemvEx，数据类型固定 FP16 | 同 GemvEx，alpha/beta 为 aclScalar* |
| `aclblasS8gemv` | **不支持**（aclnnGemm 无 INT8） | **支持**（走 Mul+ReduceSum 路径） |

#### 5.5.2 方案对比

| 维度 | aclnnGemm(n=1) | aclnnAddmv |
|------|---------------|------------|
| **语义匹配度** | 需将向量 unsqueeze 为 2D 矩阵（n=1），输出再 squeeze 回 1D | 原生 1D 向量语义，self/mat/vec/out 直接对应 y/A/x/y |
| **alpha/beta 类型** | float（host 值），需从 aclScalar\* 或设备指针转换 | aclScalar\*（host 侧），与 aclblas GemvEx 更接近 |
| **支持数据类型** | DT_FLOAT, DT_FLOAT16, DT_BF16（共 3 种） | DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, DT_UINT8, DT_INT16, DT_INT32, DT_INT64, DT_DOUBLE, DT_BOOL（共 10 种） |
| **计算路径** | 始终走 Cube matmul | promote type ∈ {FLOAT, FP16, BF16} → Cube matmul<br/>promote type ∈ 其他（INT8/BOOL 等）→ Mul + ReduceSum |
| **promote type 推导** | 无（要求 A/B/C/out 类型一致） | 内置多步推导（mat↔vec → alpha↔mat/vec → beta↔self → 合并），支持异构类型输入 |
| **transA/transB** | 支持（GEMV 场景较少使用） | 不支持 |
| **使用复杂度** | 需构造 2D out Tensor，管理 unsqueeze/squeeze | 直接构造 1D Tensor，接口更简洁 |

#### 5.5.3 推荐策略

- **数据类型 ∈ {FLOAT, FP16, BF16}** 且 **transA='N'**：两者皆可
  - 偏好简洁语义：使用 **aclnnAddmv**（自解释，无需维度变换）
  - 偏好显式 Cube 路径控制：使用 **aclnnGemm(n=1)**（固定 Cube matmul，无 promote type 分支开销）
- **数据类型 ∈ {INT8, UINT8, BOOL, INT32, INT64, DOUBLE}**：**只能用 aclnnAddmv**（aclnnGemm 不支持这些类型）
- **transA='T'**（需转置）：**只能用 aclnnGemm(n=1)**（aclnnAddmv 不支持 transA）
- **S8gemv 替换**：必须使用 **aclnnAddmv**（唯一可行的替换路径，Mul+ReduceSum 计算 INT8×INT8→INT32）

---

### 5.6 接口使用示例

本节为每个 aclblas 接口及其推荐的 aclnn 替代接口提供完整的代码示例，展示从旧接口到新接口的迁移方式。

#### 5.6.1 aclblasGemmEx → aclnnGemm

**场景：** FP16 矩阵乘法 `C = alpha * A @ B + beta * C`，M=256, N=128, K=512。

```cpp
// ===== aclblasGemmEx（旧） =====
float hAlpha = 1.0f, hBeta = 0.0f;
void *dAlpha = nullptr, *dBeta = nullptr;
aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(&dBeta, sizeof(float), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

void *dA = nullptr, *dB = nullptr, *dC = nullptr;
aclrtMalloc(&dA, 256 * 512 * sizeof(aclFloat16), ...);
aclrtMalloc(&dB, 512 * 128 * sizeof(aclFloat16), ...);
aclrtMalloc(&dC, 256 * 128 * sizeof(aclFloat16), ...);

aclError status = aclblasGemmEx(
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    256, 128, 512,
    dAlpha, dA, -1, ACL_FLOAT16,
    dB, -1, ACL_FLOAT16,
    dBeta, dC, -1, ACL_FLOAT16,
    ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(dAlpha); aclrtFree(dBeta);
```

```cpp
// ===== aclnnGemm（新） =====
void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dOut = nullptr;
aclrtMalloc(&dA, 256 * 512 * sizeof(aclFloat16), ...);
aclrtMalloc(&dB, 512 * 128 * sizeof(aclFloat16), ...);
aclrtMalloc(&dC, 256 * 128 * sizeof(aclFloat16), ...);
aclrtMalloc(&dOut, 256 * 128 * sizeof(aclFloat16), ...);

auto tensorA = aclCreateTensor(
    {256, 512}, ACL_FLOAT16,
    nullptr,  // strides=nullptr → 连续内存
    0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorA, dA);

auto tensorB = aclCreateTensor(
    {512, 128}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorB, dB);

auto tensorC = aclCreateTensor(
    {256, 128}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorC, dC);

auto tensorOut = aclCreateTensor(
    {256, 128}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorOut, dOut);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnGemmGetWorkspaceSize(
    tensorA, tensorB, tensorC,
    1.0f, 0.0f,     // alpha/beta 为 host float 值，无需设备内存
    0, 0,            // transA=0, transB=0
    tensorOut, 0,    // cubeMathType=0 (KEEP_DTYPE)
    &workspaceSize, &executor);

void *workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
aclnnGemm(workspace, workspaceSize, executor, stream);

aclrtFree(workspace);
aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
aclDestroyTensor(tensorC); aclDestroyTensor(tensorOut);
```

---

#### 5.6.2 aclblasCreateHandleForGemmEx → aclnnGemmGetWorkspaceSize（Handle 复用场景）

**场景：** 固定 shape 的 GEMM 在循环中多次执行不同数据。

```cpp
// ===== aclblasCreateHandleForGemmEx（旧） =====
aclopHandle *handle = nullptr;
aclblasCreateHandleForGemmEx(
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    256, 128, 512,
    ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
    ACL_COMPUTE_HIGH_PRECISION, &handle);

// 多次执行不同数据
for (int i = 0; i < batchCount; ++i) {
    // 更新 dA/dB/dC 指向当前 batch 数据
    aclError status = aclopExecWithHandle(handle, ...);  // 传入数据指针
}
aclopDestroyHandle(handle);
```

```cpp
// ===== aclnnGemmGetWorkspaceSize（新） =====
// 注意：aclnn executor 不支持数据级复用（见 4.1.4 实测验证）
// 相同 shape 需每次重建 executor，但无需重建 Tensor 描述符

auto tensorA = aclCreateTensor(...);  // 一次性创建
auto tensorB = aclCreateTensor(...);
auto tensorC = aclCreateTensor(...);
auto tensorOut = aclCreateTensor(...);

void *workspace = nullptr;
uint64_t workspaceSize = 0;
aclrtMalloc(&workspace, MAX_WORKSPACE, ...);  // 预分配最大 workspace

for (int i = 0; i < batchCount; ++i) {
    // 更新 tensor 存储地址指向当前 batch 数据
    aclSetTensorStorageAddr(tensorA, batchA[i]);
    aclSetTensorStorageAddr(tensorB, batchB[i]);
    aclSetTensorStorageAddr(tensorC, batchC[i]);
    aclSetTensorStorageAddr(tensorOut, batchOut[i]);

    aclOpExecutor *executor = nullptr;
    aclnnGemmGetWorkspaceSize(
        tensorA, tensorB, tensorC,
        1.0f, 0.0f, 0, 0, tensorOut, 0,
        &workspaceSize, &executor);

    aclnnGemm(workspace, workspaceSize, executor, stream);
}

aclrtFree(workspace);
aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
aclDestroyTensor(tensorC); aclDestroyTensor(tensorOut);
```

---

#### 5.6.3 aclblasHgemm → aclnnGemm

**场景：** FP16 GEMM 简写接口，等价于 `aclblasGemmEx` 数据类型固定为 FP16。

```cpp
// ===== aclblasHgemm（旧） =====
aclFloat16 hAlpha = aclFloat16(1.0f), hBeta = aclFloat16(0.0f);
void *dAlpha, *dBeta;
aclrtMalloc(&dAlpha, sizeof(aclFloat16), ...);
aclrtMemcpy(dAlpha, sizeof(aclFloat16), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(&dBeta, sizeof(aclFloat16), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

aclError status = aclblasHgemm(
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    m, n, k,
    (aclFloat16*)dAlpha, dA, -1,
    dB, -1,
    (aclFloat16*)dBeta, dC, -1,
    ACL_COMPUTE_HIGH_PRECISION, stream);
```

```cpp
// ===== aclnnGemm（新） =====
auto tensorA = aclCreateTensor({m, k}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorA, dA);
auto tensorB = aclCreateTensor({k, n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorB, dB);
auto tensorC = aclCreateTensor({m, n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorC, dC);
auto tensorOut = aclCreateTensor({m, n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorOut, dOut);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnGemmGetWorkspaceSize(
    tensorA, tensorB, tensorC,
    1.0f, 0.0f, 0, 0, tensorOut, 0,
    &workspaceSize, &executor);

void *workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ...);
aclnnGemm(workspace, workspaceSize, executor, stream);
```

> **对比 5.6.1：** 与 `aclblasGemmEx` 迁移方式完全相同，差异仅在于 Tensor 类型固定为 `ACL_FLOAT16`。aclnn 不再需要单独的 FP16 专用接口。

---

#### 5.6.4 aclblasCreateHandleForHgemm → aclnnGemmGetWorkspaceSize

与 5.6.2 模式完全相同，仅 Tensor 类型固定为 `ACL_FLOAT16`。

```cpp
auto tensorA = aclCreateTensor({m, k}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
// ... 与 5.6.2 相同，类型固定为 ACL_FLOAT16
```

---

#### 5.6.5 aclblasS8gemm → 无可替代

**场景：** INT8×INT8→INT32 GEMM。

```cpp
// ===== aclblasS8gemm（旧，保留） =====
int32_t hAlpha = 1, hBeta = 0;
void *dAlpha, *dBeta;
aclrtMalloc(&dAlpha, sizeof(int32_t), ...);
aclrtMemcpy(dAlpha, sizeof(int32_t), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(&dBeta, sizeof(int32_t), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

aclError status = aclblasS8gemm(
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    m, n, k,
    (int32_t*)dAlpha, (int8_t*)dA, -1,
    (int8_t*)dB, -1,
    (int32_t*)dBeta, (int32_t*)dC, -1,
    ACL_COMPUTE_HIGH_PRECISION, stream);
```

> **aclnnGemm 不支持 INT8**（见 4.1.3），`aclnnAddmv` 仅支持 GEMV 不支持 GEMM。此接口暂时保留，建议向 aclnn SE 确认 INT8 GEMM 路线图（见疑问 2）。

---

#### 5.6.6 aclblasCreateHandleForS8gemm → 无可替代

与 5.6.5 相同，此接口暂时保留。

---

#### 5.6.7 aclblasGemvEx → aclnnAddmv（方案 A：推荐）

**场景：** FP16 矩阵-向量乘法 `y = alpha * A @ x + beta * y`，M=256, N=512，无需转置。

```cpp
// ===== aclblasGemvEx（旧） =====
float hAlpha = 1.0f, hBeta = 0.0f;
void *dAlpha, *dBeta;
aclrtMalloc(&dAlpha, sizeof(float), ...);
aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(&dBeta, sizeof(float), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

void *dA, *dX, *dY;
aclrtMalloc(&dA, 256 * 512 * sizeof(aclFloat16), ...);
aclrtMalloc(&dX, 512 * sizeof(aclFloat16), ...);
aclrtMalloc(&dY, 256 * sizeof(aclFloat16), ...);

aclError status = aclblasGemvEx(
    ACL_TRANS_N, 256, 512,
    dAlpha, dA, -1, ACL_FLOAT16,
    dX, 1, ACL_FLOAT16,
    dBeta, dY, 1, ACL_FLOAT16,
    ACL_COMPUTE_HIGH_PRECISION, stream);
```

```cpp
// ===== aclnnAddmv（方案 A，推荐） =====
void *dA, *dX, *dY, *dOut;
aclrtMalloc(&dA, 256 * 512 * sizeof(aclFloat16), ...);
aclrtMalloc(&dX, 512 * sizeof(aclFloat16), ...);
aclrtMalloc(&dY, 256 * sizeof(aclFloat16), ...);
aclrtMalloc(&dOut, 256 * sizeof(aclFloat16), ...);

float hAlpha = 1.0f, hBeta = 0.0f;
auto scalarAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
auto scalarBeta = aclCreateScalar(&hBeta, ACL_FLOAT);

auto tensorMat = aclCreateTensor({256, 512}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorMat, dA);
auto tensorVec = aclCreateTensor({512}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorVec, dX);
auto tensorSelf = aclCreateTensor({256}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorSelf, dY);
auto tensorOut = aclCreateTensor({256}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorOut, dOut);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnAddmvGetWorkspaceSize(
    tensorSelf, tensorMat, tensorVec,
    scalarAlpha, scalarBeta,
    tensorOut, 0,  // cubeMathType=0
    &workspaceSize, &executor);

void *workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ...);
aclnnAddmv(workspace, workspaceSize, executor, stream);

aclDestroyScalar(scalarAlpha); aclDestroyScalar(scalarBeta);
aclDestroyTensor(tensorMat); aclDestroyTensor(tensorVec);
aclDestroyTensor(tensorSelf); aclDestroyTensor(tensorOut);
```

> **要点：** aclnnAddmv 原生 1D 向量语义，无需 unsqueeze/squeeze 维度变换。alpha/beta 使用 `aclScalar*` 而非设备指针。

---

#### 5.6.7b aclblasGemvEx → aclnnGemm(n=1)（方案 B：需转置场景）

**场景：** 同上，但需要 `transA=T` 转置支持（aclnnAddmv 不支持转置）。

```cpp
// ===== aclblasGemvEx（旧） =====
float hAlpha = 1.0f, hBeta = 0.0f;
void *dAlpha, *dBeta;
aclrtMalloc(&dAlpha, sizeof(float), ...);
aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(&dBeta, sizeof(float), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

void *dA, *dX, *dY;
aclrtMalloc(&dA, 256 * 512 * sizeof(aclFloat16), ...);  // A shape: m×n
aclrtMalloc(&dX, 256 * sizeof(aclFloat16), ...);        // x shape: n (transA=T 时 n=256)
aclrtMalloc(&dY, 512 * sizeof(aclFloat16), ...);        // y shape: m (m=512)

// transA=T: 实际计算 y = A^T @ x, 即 (256×512)^T @ 256 → 512
aclError status = aclblasGemvEx(
    ACL_TRANS_T, 512, 256,
    dAlpha, dA, -1, ACL_FLOAT16,
    dX, 1, ACL_FLOAT16,
    dBeta, dY, 1, ACL_FLOAT16,
    ACL_COMPUTE_HIGH_PRECISION, stream);
```

```cpp
// ===== aclnnGemm(n=1)（方案 B，需转置场景） =====
void *dA, *dX, *dY, *dOut;
aclrtMalloc(&dA, 256 * 512 * sizeof(aclFloat16), ...);
aclrtMalloc(&dX, 256 * sizeof(aclFloat16), ...);
aclrtMalloc(&dY, 512 * sizeof(aclFloat16), ...);
aclrtMalloc(&dOut, 512 * sizeof(aclFloat16), ...);

// 向量需 unsqueeze 为列向量 {n, 1}，结果再 squeeze 回 1D
auto tensorA = aclCreateTensor({512, 256}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);  // transA=T → shape{512,256} 在 GEMM 中等价于 A^T
aclSetTensorStorageAddr(tensorA, dA);
auto tensorB = aclCreateTensor({256, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);   // vec 列矩阵 {n,1}
aclSetTensorStorageAddr(tensorB, dX);
auto tensorC = aclCreateTensor({512, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);   // bias {m,1}
aclSetTensorStorageAddr(tensorC, dY);
auto tensorOut = aclCreateTensor({512, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0); // out {m,1}
aclSetTensorStorageAddr(tensorOut, dOut);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnGemmGetWorkspaceSize(
    tensorA, tensorB, tensorC,
    1.0f, 0.0f,
    1, 0,     // transA=1(T), transB=0(N)
    tensorOut, 0,
    &workspaceSize, &executor);

void *workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ...);
aclnnGemm(workspace, workspaceSize, executor, stream);
// 结果在 tensorOut 中，shape={m,1}，需 squeeze 为 1D 使用
```

> **注意：** 使用 GEMM 接口做 GEMV 降低代码可读性，且需要手动管理 2D↔1D 维度变换（vec unsqueeze 为列矩阵，out squeeze 回 1D）。优先推荐方案 A（aclnnAddmv），仅在 transA≠N 时使用此方案。

---

#### 5.6.8 aclblasCreateHandleForGemvEx → aclnnAddmvGetWorkspaceSize

与 5.6.7 模式相同，仅创建 executor 部分。

```cpp
auto tensorMat = aclCreateTensor({m, n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorVec = aclCreateTensor({n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorSelf = aclCreateTensor({m}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorOut = aclCreateTensor({m}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnAddmvGetWorkspaceSize(
    tensorSelf, tensorMat, tensorVec,
    scalarAlpha, scalarBeta, tensorOut, 0,
    &workspaceSize, &executor);
```

**方案 B（aclnnGemm(n=1) Handle 场景）：**

```cpp
auto tensorA = aclCreateTensor({m, n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorB = aclCreateTensor({n, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);   // vec 列矩阵
auto tensorC = aclCreateTensor({m, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorOut = aclCreateTensor({m, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnGemmGetWorkspaceSize(
    tensorA, tensorB, tensorC,
    1.0f, 0.0f, 0, 0,  // transA=0, transB=0
    tensorOut, 0,
    &workspaceSize, &executor);
```

---

#### 5.6.9 aclblasHgemv → aclnnAddmv（方案 A：推荐）

**场景：** FP16 GEMV 简写接口，无需转置。

```cpp
// ===== aclblasHgemv（旧） =====
aclFloat16 hAlpha = aclFloat16(1.0f), hBeta = aclFloat16(0.0f);
void *dAlpha, *dBeta;
aclrtMalloc(&dAlpha, sizeof(aclFloat16), ...);
aclrtMemcpy(dAlpha, sizeof(aclFloat16), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(&dBeta, sizeof(aclFloat16), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

void *dA, *dX, *dY;
aclrtMalloc(&dA, m * n * sizeof(aclFloat16), ...);
aclrtMalloc(&dX, n * sizeof(aclFloat16), ...);
aclrtMalloc(&dY, m * sizeof(aclFloat16), ...);

aclError status = aclblasHgemv(
    ACL_TRANS_N, m, n,
    (aclFloat16*)dAlpha, dA, -1,
    dX, 1,
    (aclFloat16*)dBeta, dY, 1,
    ACL_COMPUTE_HIGH_PRECISION, stream);
```

```cpp
// ===== aclnnAddmv（方案 A，推荐） =====
float hAlpha = 1.0f, hBeta = 0.0f;
auto scalarAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
auto scalarBeta = aclCreateScalar(&hBeta, ACL_FLOAT);

auto tensorMat = aclCreateTensor({m, n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorMat, dA);
auto tensorVec = aclCreateTensor({n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorVec, dX);
auto tensorSelf = aclCreateTensor({m}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorSelf, dY);
auto tensorOut = aclCreateTensor({m}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorOut, dOut);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnAddmvGetWorkspaceSize(
    tensorSelf, tensorMat, tensorVec,
    scalarAlpha, scalarBeta, tensorOut, 0,
    &workspaceSize, &executor);

void *workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ...);
aclnnAddmv(workspace, workspaceSize, executor, stream);
```

---

#### 5.6.9b aclblasHgemv → aclnnGemm(n=1)（方案 B：需转置场景）

当需要 `transA=T` 转置支持时，使用 GEMM 退化方式。

```cpp
// ===== aclblasHgemv with transA=T（旧） =====
aclError status = aclblasHgemv(
    ACL_TRANS_T, m, n,
    (aclFloat16*)dAlpha, dA, -1,
    dX, 1,
    (aclFloat16*)dBeta, dY, 1,
    ACL_COMPUTE_HIGH_PRECISION, stream);
```

```cpp
// ===== aclnnGemm(n=1)（方案 B，需转置） =====
auto tensorA = aclCreateTensor({m, n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);  // transA=T
aclSetTensorStorageAddr(tensorA, dA);
auto tensorB = aclCreateTensor({n, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);  // vec 列矩阵
aclSetTensorStorageAddr(tensorB, dX);
auto tensorC = aclCreateTensor({m, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorC, dY);
auto tensorOut = aclCreateTensor({m, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorOut, dOut);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnGemmGetWorkspaceSize(
    tensorA, tensorB, tensorC,
    1.0f, 0.0f,
    1, 0,     // transA=1, transB=0
    tensorOut, 0,
    &workspaceSize, &executor);

void *workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ...);
aclnnGemm(workspace, workspaceSize, executor, stream);
```

---

#### 5.6.10 aclblasCreateHandleForHgemv → aclnnAddmvGetWorkspaceSize

与 5.6.9 模式相同，仅创建 executor 部分。

```cpp
auto tensorMat = aclCreateTensor({m, n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorVec = aclCreateTensor({n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorSelf = aclCreateTensor({m}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorOut = aclCreateTensor({m}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnAddmvGetWorkspaceSize(
    tensorSelf, tensorMat, tensorVec,
    scalarAlpha, scalarBeta, tensorOut, 0,
    &workspaceSize, &executor);
```

**方案 B（aclnnGemm(n=1) Handle 场景）：**

```cpp
auto tensorA = aclCreateTensor({m, n}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorB = aclCreateTensor({n, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorC = aclCreateTensor({m, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorOut = aclCreateTensor({m, 1}, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, 0);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnGemmGetWorkspaceSize(
    tensorA, tensorB, tensorC,
    1.0f, 0.0f, 0, 0,  // transA=0, transB=0
    tensorOut, 0,
    &workspaceSize, &executor);
```

---

#### 5.6.11 aclblasS8gemv → aclnnAddmv

**场景：** INT8×INT8→INT32 GEMV。这是 aclblas S8gemv 到 aclnn 的**唯一可行替换路径**（通过 aclnnAddmv 的 Mul+ReduceSum 路径）。

```cpp
// ===== aclblasS8gemv（旧） =====
int32_t hAlpha = 1, hBeta = 0;
void *dAlpha, *dBeta;
aclrtMalloc(&dAlpha, sizeof(int32_t), ...);
aclrtMemcpy(dAlpha, sizeof(int32_t), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(&dBeta, sizeof(int32_t), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

int8_t *dA = nullptr, *dX = nullptr;
int32_t *dY = nullptr;
aclrtMalloc(&dA, m * n * sizeof(int8_t), ...);
aclrtMalloc(&dX, n * sizeof(int8_t), ...);
aclrtMalloc(&dY, m * sizeof(int32_t), ...);

aclError status = aclblasS8gemv(
    ACL_TRANS_N, m, n,
    (int32_t*)dAlpha, dA, -1,
    dX, 1,
    (int32_t*)dBeta, dY, 1,
    ACL_COMPUTE_HIGH_PRECISION, stream);
```

```cpp
// ===== aclnnAddmv（新，INT8 走 Mul+ReduceSum 路径） =====
int32_t hAlpha = 1, hBeta = 0;
auto scalarAlpha = aclCreateScalar(&hAlpha, ACL_INT32);
auto scalarBeta = aclCreateScalar(&hBeta, ACL_INT32);

// 注意：mat/vec 用 INT8，self/out 用 INT32（异构类型）
auto tensorMat = aclCreateTensor({m, n}, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorMat, dA);
auto tensorVec = aclCreateTensor({n}, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorVec, dX);
auto tensorSelf = aclCreateTensor({m}, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorSelf, dY);
auto tensorOut = aclCreateTensor({m}, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, 0);
aclSetTensorStorageAddr(tensorOut, dOut);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnAddmvGetWorkspaceSize(
    tensorSelf, tensorMat, tensorVec,
    scalarAlpha, scalarBeta, tensorOut, 0,
    &workspaceSize, &executor);

void *workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ...);
aclnnAddmv(workspace, workspaceSize, executor, stream);
```

> **要点：** aclnnAddmv 的 promote type 推导自动处理 INT8×INT8→INT32 异构类型。内部走 Mul+ReduceSum 路径（非 Cube matmul），`cubeMathType` 参数不生效。

---

#### 5.6.12 aclblasCreateHandleForS8gemv → aclnnAddmvGetWorkspaceSize

与 5.6.11 模式相同，仅创建 executor 部分。

```cpp
auto scalarAlpha = aclCreateScalar(&hAlpha, ACL_INT32);
auto scalarBeta = aclCreateScalar(&hBeta, ACL_INT32);
auto tensorMat = aclCreateTensor({m, n}, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorVec = aclCreateTensor({n}, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorSelf = aclCreateTensor({m}, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, 0);
auto tensorOut = aclCreateTensor({m}, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, 0);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnAddmvGetWorkspaceSize(
    tensorSelf, tensorMat, tensorVec,
    scalarAlpha, scalarBeta, tensorOut, 0,
    &workspaceSize, &executor);
```

---

## 6. 补充：与 aclnn SE 讨论的议题

### 6.1 CANN 路线图

1. **INT8 GEMM 支持计划**
   - CANN 是否有计划为 `aclnnGemm` 添加 INT8 支持？
   - 如果有，目标版本和时间窗口？
   - INT8 路径的量化推理场景在本项目中的重要性评估

2. **NZ 格式支持计划**
   - `aclnnGemm` 是否会支持 `FORMAT_FRACTAL_NZ`？
   - 或者是否会有专门的 NZ 版 GEMM 接口（类似 `aclnnMatmulWeightNz` 的扩展）？

3. **aclnnGemmV3 的定位**
   - V3 与 V2 的功能边界是什么？
   - 何时应使用 V3 而非 V2？
   - V3 的 in-place C 语义是否更安全/更高效？

### 6.2 性能对比数据

提供基于 Ascend 910B3、CANN 9.1.0 的实测数据。

#### 1. GEMM 性能对比（aclblasGemmEx vs aclnnGemm）

**测试条件：** FP16, 512x512x512, N,N, alpha=1, beta=1, C=0（单次调用）

| 指标 | aclblasGemmEx | aclnnGemm |
|------|--------------|-----------|
| 执行耗时 | 134.13 ms | 14.81 ms |
| 准备耗时（一次性） | — | 449.32 ms (GetWorkspaceSize+alloc) |
| 纯执行性能比 | 1x（baseline） | **0.11x — aclnn 快 ~9x** |
| 含准备总性能比 | 1x（baseline） | **3.46x — aclnn 慢 ~3.5x** |
| 最大精度误差 | — | **0（结果完全一致）** |

**分析：**
- 纯算子执行：aclnn 显著优于 aclblas（~9x），受益于 Cube 单元直通路径
- aclblas 的 134ms 包含首次调用的 JIT 编译开销，后续调用会降低
- 首次准备开销（449ms）在单次调用下不可忽略，但多次调用场景可被摊薄
- 两种接口计算结果完全一致（误差 0），证明计算语义无差异

#### 2. Executor 复用场景性能

- executor 不支持 in-place 累加复用（详见 4.1.4 实测验证）
- 对于独立多 batch 推理（每次 C 重新初始化），executor 可正常复用
- GetWorkspaceSize 一次性开销（~440ms）仅在首次调用产生

#### 3. GEMV 性能对比（aclblasGemvEx vs aclnnAddmv）

**测试条件：** FP16, m=512, n=512, N, alpha=1, beta=1

| 指标 | aclblasGemvEx | aclnnAddmv |
|------|--------------|------------|
| 执行耗时 | 0.0104 ms | 0.0097 ms |
| 性能比 | 1x（baseline） | **0.93x — 基本持平** |
| 精度 | — | 受 executor 输入缓存影响，需改用 Y=0 单次调用验证 |

### 6.3 兼容性承诺

1. **aclopExecuteV2 生命周期**
   - CANN 是否计划废弃 `aclopExecuteV2`？
   - 如果有，迁移时间窗口？
   - aclblas 内部依赖 aclopExecuteV2，如果 aclopExecuteV2 被废弃，aclblas 也将不可用

2. **aclblas 官方支持状态**
   - aclblas 是否为 CANN 官方正式支持的接口？
   - 还是项目自定义的封装层？
   - CANN 官方是否有下线 aclblas 的计划？

3. **向后兼容性**
   - 迁移到 aclnn 后，旧 profiling 数据的兼容性
   - 旧 UT 测试框架的兼容性

### 6.4 测试验证方案

1. **功能正确性验证**
   - FP16/FLOAT/BF16 路径：对比 aclblas 和 aclnn 的计算结果
   - 精度容忍阈值：FP16 场景建议 1e-3，FLOAT 场景建议 1e-5
   - 需要覆盖的测试矩阵：小规模 (64x64x64)、中等规模 (256x256x256)、大规模 (1024x512x256)

2. **性能基准测试**
   - 执行时间对比（aclblas 调用+Sync vs aclnn 全链路）
   - 分段计时：Prepare、Workspace、Execute 各阶段占比
   - executor 复用 vs 每次重建的性能差异

3. **边界条件测试**
   - m/n/k=1 的极端场景
   - alpha=0 或 beta=0 的特殊场景
   - 空 tensor 处理（如有）

---

## 附录 A：aclblas 接口调用链总结

```
外部调用层                    内部实现层
───────────                   ───────────────

aclblasGemmEx         ──→    MatMulTemplate::ExecuteAsync / CreateHandle
                                └──→ aclopExecuteV2 / aclopCreateHandle("GEMM")

aclblasHgemm          ──→    aclblasGemmEx (dataType=FP16)
aclblasS8gemm         ──→    aclblasGemmEx (A/B=INT8, C=INT32)

aclblasCreateHandleForGemmEx  ──→  MatMulTemplate::CreateHandle
                                       └──→ aclopCreateHandle("GEMM")
aclblasCreateHandleForHgemm   ──→  aclblasCreateHandleForGemmEx (FP16)
aclblasCreateHandleForS8gemm  ──→  aclblasCreateHandleForGemmEx (INT8)

aclblasGemvEx         ──→    aclblasGemmEx(m, 1, n)  [GEMV退化为GEMM]
aclblasHgemv          ──→    aclblasGemvEx (dataType=FP16)
aclblasS8gemv         ──→    aclblasGemvEx (A/X=INT8, Y=INT32)

aclblasCreateHandleForGemvEx  ──→  aclblasCreateHandleForGemmEx(m, 1, n)
aclblasCreateHandleForHgemv   ──→  aclblasCreateHandleForGemvEx (FP16)
aclblasCreateHandleForS8gemv  ──→  aclblasCreateHandleForGemvEx (INT8)
```

## 附录 B：aclnn 候选接口速查

| aclnn 接口 | 公式 | 数据类型 | trans 支持 | 格式 | 适用场景 |
|-----------|------|---------|-----------|------|---------|
| `aclnnGemm` | `alpha*A@B + beta*C` | FLOAT, FP16, BF16 | transA, transB (0/1) | 仅 ND | GEMM 主替换方案 |
| `aclnnMv` | `self@vec` | FP16, FLOAT, BF16 | 无 | 仅 ND | GEMV 无 alpha/beta |
| `aclnnAddmv` | `beta*self + alpha*(mat@vec)` | 广泛类型 | 无 | 仅 ND | GEMV 语义完全匹配 |

## 附录 C：关键源码行号索引

| 内容 | 文件 | 行号 |
|------|------|------|
| aclTransType 枚举定义 | `acl_cblas.h` | 22-27 |
| aclComputeType 枚举定义 | `acl_cblas.h` | 29-32 |
| aclblasGemmEx 入口 | `gemm_ops.cpp` | 157-221 |
| aclblasCreateHandleForGemmEx | `gemm_ops.cpp` | 223-273 |
| aclblasHgemm | `gemm_ops.cpp` | 294-308 |
| aclblasS8gemm | `gemm_ops.cpp` | 310-324 |
| MatMulTemplate NZ 格式转换 | `gemm_ops.cpp` | 38-96 |
| MatMulTemplate::ExecuteAsync | `gemm_ops.cpp` | 100-129 |
| MatMulTemplate::CreateHandle | `gemm_ops.cpp` | 131-142 |
| aclblasGemvEx | `gemv_ops.cpp` | 15-26 |
| aclblasS8gemv | `gemv_ops.cpp` | 74-83 |
| aclnnGemm 数据类型校验 | `aclnn_gemm.cpp` | 39 |
| aclnnGemm NZ 格式校验 | `aclnn_gemm.cpp` | 57-65 |
| aclnnGemm 参数校验 | `aclnn_gemm.cpp` | 144-169 |
| aclnnGemm 核心计算流程 | `aclnn_gemm.cpp` | 225-291 |
| aclnnMv 头文件 | `aclnn_mv.h` | 全文件 |
| aclnnAddmv 头文件 | `aclnn_addmv.h` | 全文件 |
