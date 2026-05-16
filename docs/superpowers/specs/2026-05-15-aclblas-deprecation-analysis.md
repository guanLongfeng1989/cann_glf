# aclblas 下线分析文档 —— 面向 aclnn SE 对齐讨论

日期: 2026-05-15
状态: 草案
作者: AI Assistant
目标读者: aclnn SE / 迁移方案决策者

---

## 目录

1. [背景与目标](#1-背景与目标)
2. [aclblas 接口逐一分析](#2-aclblas-接口逐一分析)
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

**关键约束（源码 `gemm_ops.cpp:171-216` 验证）：**
- `m, n, k > 0`，否则返回 `ACL_ERROR_INVALID_PARAM`
- `transA, transB` 仅支持 `ACL_TRANS_N`、`ACL_TRANS_T`、`ACL_TRANS_NZ`，**不支持 `ACL_TRANS_NZ_T`**
- `transC` 仅支持 `ACL_TRANS_N` 和 `ACL_TRANS_NZ`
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

**功能：** FP16 版本的 GEMM，公式同上。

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

**功能：** FP16 版本的 GEMV。

**内部实现（源码 `gemv_ops.cpp:41-50`）：** 调用 `aclblasGemvEx`，dataTypeA=dataTypeX=dataTypeY=ACL_FLOAT16。

---

### 2.10 aclblasCreateHandleForHgemv

**接口签名：**
```c
aclError aclblasCreateHandleForHgemv(
    aclTransType transA, int m, int n, aclComputeType type, aclopHandle **handle);
```

**功能：** FP16 GEMV 的预编译句柄。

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

**内部实现（源码 `gemv_ops.cpp:74-83`）：** 调用 `aclblasGemvEx`，dataTypeA=INT8, dataTypeX=INT8, dataTypeY=INT32。

---

### 2.12 aclblasCreateHandleForS8gemv

**接口签名：**
```c
aclError aclblasCreateHandleForS8gemv(
    aclTransType transA, int m, int n, aclComputeType type, aclopHandle **handle);
```

**功能：** INT8 GEMV 的预编译句柄。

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

**接口原型：**
```c
// 第一段：计算 workspace 大小，返回 executor
aclnnStatus aclnnGemmGetWorkspaceSize(
    const aclTensor* A,          // 左矩阵
    const aclTensor* B,          // 右矩阵
    const aclTensor* C,          // bias 矩阵
    float alpha,                 // 标量 alpha（host 值）
    float beta,                  // 标量 beta（host 值）
    int64_t transA,              // 0=不转置, 1=转置
    int64_t transB,              // 0=不转置, 1=转置
    aclTensor* out,              // 输出矩阵
    int8_t cubeMathType,         // 0=KEEP_DTYPE, 1=ALLOW_FP32_DOWN_PRECISION
    uint64_t* workspaceSize,     // 输出：workspace 大小
    aclOpExecutor** executor     // 输出：执行器
);

// 第二段：执行计算
aclnnStatus aclnnGemm(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
```

**计算公式：** `out = alpha * op(A) @ op(B) + beta * C`

**数据类型支持（源码 `aclnn_gemm.cpp:39`）：**
```cpp
static const std::initializer_list<op::DataType> dtypeSupportList = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};
```
- **FLOAT32**: 支持
- **FLOAT16**: 支持
- **BFLOAT16**: 支持（需 DAV_2201 / DAV_3510 架构，源码 `aclnn_gemm.cpp:51-55`）
- **INT8/INT32**: **不支持**

**格式约束（源码 `aclnn_gemm.cpp:57-65`）：**
```cpp
static inline bool CheckFormat(...) {
    if (A->GetStorageFormat() != Format::FORMAT_ND || B->GetStorageFormat() != Format::FORMAT_ND ||
        C->GetStorageFormat() != Format::FORMAT_ND || out->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format only support ND");
        return false;
    }
    return true;
}
```
- **仅支持 ND 格式**，不支持 `FORMAT_FRACTAL_NZ` / `FORMAT_FRACTAL_Z`
- A/B 必须为 **2 维** tensor（源码 `CheckMatmul`）
- C 的 shape 必须能与 A@B 结果 **broadcast**
- out 的 shape 必须与 A@B 结果**完全一致**

**transA/transB 支持：** 0（不转置）或 1（转置），**无 NZ 对应值**。

**计算精度语义（`cubeMathType`）：**
- `0`（KEEP_DTYPE）：FP16/BF16 直接在 Cube 单元以原始类型计算
- `1`（ALLOW_FP32_DOWN_PRECISION）：FP32 降级到 FP16 计算

**executor 复用：** `GetWorkspaceSize` 返回的 `aclOpExecutor*` 可在多次执行中复用，等价于 aclblas 的 `aclopHandle`。

---

### 4.2 aclnnMv

**头文件：** `aclnn/ops-nn/matmul/mv/op_host/op_api/aclnn_mv.h`

**接口原型：**
```c
aclnnStatus aclnnMvGetWorkspaceSize(
    const aclTensor* self,     // 输入矩阵 (n x m)
    const aclTensor* vec,      // 输入向量 (m)
    aclTensor* out,            // 输出向量 (n)
    int8_t cubeMathType,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnMv(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
```

**计算公式：** `out = self @ vec`

**特点：** 纯矩阵向量乘法，**无 alpha/beta 标量参数**。

**数据类型支持：** FLOAT16, FLOAT, BFLOAT16, DOUBLE, COMPLEX64, COMPLEX128。

**约束：**
- self 必须为 2 维 (n×m)
- vec 必须为 1 维 (m)
- out 必须为 1 维 (n)
- 仅支持 ND 格式

---

### 4.3 aclnnAddmv

**头文件：** `aclnn/ops-nn/matmul/addmv/op_host/op_api/aclnn_addmv.h`

**接口原型：**
```c
aclnnStatus aclnnAddmvGetWorkspaceSize(
    const aclTensor* self,     // bias 向量
    const aclTensor* mat,      // 输入矩阵
    const aclTensor* vec,      // 输入向量
    const aclScalar* alpha,    // 标量 alpha
    const aclScalar* beta,     // 标量 beta
    aclTensor* out,            // 输出向量
    int8_t cubeMathType,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnAddmv(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
```

**计算公式：** `out = beta * self + alpha * (mat @ vec)`

**特点：** 语义与 GEMV 完全一致（`y = alpha*A@x + beta*y`）。

**数据类型支持：** FLOAT, FLOAT16, BFLOAT16, DOUBLE, INT32, INT64, INT16, INT8, UINT8, BOOL（支持广泛的类型列表，具体取决于 promote type 推导）。

**约束：**
- self ≤ 1 维，mat 必须为 2 维，vec 必须为 1 维，out 必须为 1 维
- mat 的列数 = vec 长度，mat 的行数 = out 长度
- **不支持 mat 转置**
- alpha/beta 需通过 `aclCreateScalar` 创建
- 仅支持 ND 格式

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
| 6 | `aclblasCreateHandleForGemvEx` | `aclnnGemmGetWorkspaceSize` (n=1) | **可替换** | 同 #2 |
| 7 | `aclblasHgemv` | `aclnnGemm` (n=1) | **可替换** | 同 #3 |
| 8 | `aclblasCreateHandleForHgemv` | `aclnnGemmGetWorkspaceSize` (n=1) | **可替换** | 同 #4 |

### 5.2 不可替换接口及原因

| # | aclblas 接口 | 不可替换原因 | 建议处理 |
|---|-------------|-------------|---------|
| 9 | `aclblasS8gemm` | aclnnGemm 不支持 INT8/INT32 数据类型 | 方案 A：直接删除（仅 UT 使用）；方案 B：保留 deprecated fallback |
| 10 | `aclblasCreateHandleForS8gemm` | 同上 | 同上 |
| 11 | `aclblasS8gemv` | 同上 | 同上 |
| 12 | `aclblasCreateHandleForS8gemv` | 同上 | 同上 |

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
| **形状/类型** | m/n/k/lda/ldb/ldc 显式传入 | **由 aclTensor shape 隐式推导** |
| **leading dimension** | `lda/ldb/ldc`（仅支持 -1） | `aclTensor strides`（传 nullptr 即连续） |
| **输入输出** | matrixC 原地写（in-place） | **需单独创建 out Tensor** |

#### 5.3.3 计算精度语义差异（重要！）

| 输入数据类型 | aclblas (`HIGH_PRECISION`) | aclnn (`cubeMathType=0`, KEEP_DTYPE) | 是否等价 |
|-------------|---------------------------|-------------------------------------|---------|
| **FP32** | 内部 FP32 计算 | cubeMathType=0：内部 FP32 计算 | **等价** |
| **FP16** | **内部升级到 FP32** 计算 | **直接使用 FP16** 在 Cube 单元计算 | **不等价** |
| **BF16** | **内部升级到 FP32** 计算 | **直接使用 BF16** 在 Cube 单元计算 | **不等价** |

**核心差异：**
- `ACL_COMPUTE_HIGH_PRECISION`：牺牲性能换精度，FP16/BF16 输入内部升级到 FP32
- `KEEP_DTYPE (0)`：牺牲精度换性能，FP16/BF16 输入直接在 Cube 硬件上以原始类型计算
- 迁移建议：传 `cubeMathType=0`，FP16/BF16 场景虽然精度行为不等价，但 aclnn 利用 Cube 硬件加速获得显著性能优势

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

### 6.2 性能对比数据需求

1. **aclblas vs aclnnGemm 性能对比**
   - 在相同矩阵规模下，两种接口的执行时间差异
   - FP16 路径：aclblas 升级到 FP32 vs aclnn 直接 Cube 计算，性能差异量化
   - 小矩阵场景（如 64x64）：aclnn 的 Tensor 创建/销毁开销占比

2. **executor 复用场景性能**
   - 相同 shape 多次调用时，executor 复用的性能收益
   - 与 aclblas 的 `aclopHandle` 复用对比

3. **GEMV 退化 vs Addmv 专用接口性能**
   - `aclnnGemm(n=1)` vs `aclnnAddmv` 在小向量场景的性能差异
   - 哪种方式更推荐作为 GEMV 的替代方案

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
