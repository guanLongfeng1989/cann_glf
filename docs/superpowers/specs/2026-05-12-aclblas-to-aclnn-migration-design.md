# aclblas 下线 & aclnn 迁移设计文档

日期: 2026-05-12
状态: 草案

## 1. 背景

当前项目（ge_9079）中的 aclblas 模块提供了一套基于 `aclopExecuteV2` 的 BLAS 风格接口，包括 GEMM（矩阵-矩阵乘法）和 GEMV（矩阵-向量乘法）。CANN 官方已提供更现代化的 aclnn 接口（位于 `../ops-nn/matmul/` 和 `../ops-math/math/`），具有两段式执行模型（GetWorkspaceSize + Execute），性能更优且为后续标准方向。

本设计文档逐个分析 aclblas 的 14 个接口，评估每个接口到 aclnn 的替换可行性，给出详细的参数映射和性能影响。

---

## 2. aclblas 模块总览

### 2.1 文件清单

| 文件 | 角色 |
|------|------|
| `inc/external/acl/ops/acl_cblas.h` | 公开头文件，声明全部接口和枚举 |
| `api/acl/acl_cblas/single_op/blas/gemm_ops.cpp` | GEMM 实现（~340行） |
| `api/acl/acl_cblas/single_op/blas/gemv_ops.cpp` | GEMV 实现（~85行） |
| `api/acl/acl_cblas/CMakeLists.txt` | 构建 `libacl_cblas.so` |
| `api/acl/common/prof_api_reg.cpp` | Profiling 注册（含 12 个 Aclblas 类型） |
| `tests/acl_ut/ut/acl/testcase/acl_blas_unittest.cpp` | 单元测试 |

### 2.2 公共类型

```c
typedef enum aclTransType {
    ACL_TRANS_N,       // 不转置
    ACL_TRANS_T,       // 转置
    ACL_TRANS_NZ,      // NZ 分块格式（Fractal Nz）
    ACL_TRANS_NZ_T     // NZ 转置
} aclTransType;

typedef enum aclComputeType {
    ACL_COMPUTE_HIGH_PRECISION,  // 高精度（唯一支持）
    ACL_COMPUTE_LOW_PRECISION
} aclComputeType;
```

### 2.3 实现机制

- 所有 GEMM 接口内部统一走 `MatMulTemplate` 类 → `aclopExecuteV2("GEMM", ...)`
- GEMV 内部退化为 GEMM（n=1），调用 `aclblasGemmEx`
- lda/ldb/ldc 仅支持 -1（始终使用连续内存）
- transC 仅支持 N 和 NZ
- 当前无外部业务代码调用（仅 UT 测试使用）

---

## 3. 逐个接口详细分析

---

### 3.1 aclblasGemmEx

#### 3.1.1 接口签名

```c
aclError aclblasGemmEx(
    aclTransType transA,     // 矩阵A转置类型
    aclTransType transB,     // 矩阵B转置类型
    aclTransType transC,     // 矩阵C转置类型
    int m,                   // A的行数 / C的行数
    int n,                   // B的列数 / C的列数
    int k,                   // A的列数 / B的行数
    const void *alpha,       // 标量alpha（设备指针）
    const void *matrixA,     // 矩阵A（设备指针）
    int lda,                 // A的leading dimension（仅支持-1）
    aclDataType dataTypeA,   // A的数据类型
    const void *matrixB,     // 矩阵B（设备指针）
    int ldb,                 // B的leading dimension（仅支持-1）
    aclDataType dataTypeB,   // B的数据类型
    const void *beta,        // 标量beta（设备指针）
    void *matrixC,           // 矩阵C（设备指针，既是输入也是输出）
    int ldc,                 // C的leading dimension（仅支持-1）
    aclDataType dataTypeC,   // C的数据类型
    aclComputeType type,     // 计算精度类型（仅支持HIGH_PRECISION）
    aclrtStream stream       // 执行流
);
```

#### 3.1.2 功能

计算：`C = alpha * op(A) @ op(B) + beta * C`

其中 `op(X)` 根据 trans 类型决定是否为转置。

#### 3.1.3 支持的数据类型组合

- `dataTypeA` / `dataTypeB` / `dataTypeC` 可独立指定
- 实际支持：FLOAT16（通过 aclblasHgemm 调用）、INT8（通过 aclblasS8gemm 调用，C为INT32）、任意 void*（通过 GemmEx 直接调用）
- INT8 场景：A/B 为 INT8，C 为 INT32，alpha/beta 为 int32_t*

#### 3.1.4 支持的特殊格式

- `ACL_TRANS_NZ`：A/B/C 使用 FRACTAL_NZ 分块格式
  - A NZ: `{Ceil(k, BLOCK_REDUCE), Ceil(m, BLOCK), BLOCK, BLOCK_REDUCE}`
  - B NZ: `{Ceil(n, BLOCK), Ceil(k, BLOCK_REDUCE), BLOCK_REDUCE, BLOCK}`
  - C NZ: `{Ceil(n, BLOCK), Ceil(m, BLOCK), BLOCK, BLOCK}`
  - INT8 时 BLOCK_REDUCE=32，否则 BLOCK_REDUCE=16
- `ACL_TRANS_NZ_T`：不支持，直接报错

#### 3.1.5 aclnn 替代方案

**推荐替代接口：`aclnnGemm`**

头文件位置：`../ops-nn/matmul/gemm/op_host/op_api/aclnn_gemm.h`

```c
aclnnStatus aclnnGemmGetWorkspaceSize(
    const aclTensor* A,          // 左矩阵
    const aclTensor* B,          // 右矩阵
    const aclTensor* C,          // bias矩阵
    float alpha,                 // alpha 标量值（非指针）
    float beta,                  // beta 标量值（非指针）
    int64_t transA,              // 0=不转置, 1=转置
    int64_t transB,              // 0=不转置, 1=转置
    aclTensor* out,              // 输出矩阵
    int8_t cubeMathType,         // 0=KEEP_DTYPE, 1=ALLOW_FP32_DOWN_PRECISION
    uint64_t* workspaceSize,     // 输出：workspace大小
    aclOpExecutor** executor     // 输出：执行器
);

aclnnStatus aclnnGemm(
    void* workspace,             // device侧workspace指针
    uint64_t workspaceSize,      // workspace大小
    aclOpExecutor* executor,     // 执行器
    aclrtStream stream           // 执行流
);
```

#### 3.1.6 参数映射

| aclblasGemmEx 参数 | aclnnGemm 参数 | 说明 |
|---|---|---|
| transA | transA (int64_t) | ACL_TRANS_N→0, ACL_TRANS_T→1, **ACL_TRANS_NZ→无直接映射** |
| transB | transB (int64_t) | 同上 |
| transC | **无对应参数** | aclnn 无 transC，由 out shape 隐式决定 |
| m, n, k | **由 aclTensor shape 决定** | 不再显式传入，从 Tensor 描述符获取 |
| alpha (const void*) | alpha (float) | **语义变化**：从设备指针变为 host 标量值 |
| beta (const void*) | beta (float) | 同上 |
| matrixA + dataTypeA + m×k/lda | aclTensor A | 合并为 Tensor 描述符，含 dtype、shape、format |
| matrixB + dataTypeB + k×n/ldb | aclTensor B | 同上 |
| matrixC + dataTypeC + m×n/ldc | aclTensor C (bias输入) | 同上 |
| matrixC（输出） | aclTensor out | 需单独创建输出 Tensor 描述符 |
| lda=-1, ldb=-1, ldc=-1 | **不涉及** | aclTensor 自带 stride 信息，无需 leading dimension |
| type=HIGH_PRECISION | cubeMathType=0 | KEEP_DTYPE |
| stream | stream | 一致 |

#### 3.1.7 替换限制

| 场景 | 可否替换 | 说明 |
|------|---------|------|
| FLOAT16/FLOAT/BF16 数据类型，ND 格式 | **可替换** | aclnnGemm 支持 FLOAT, FLOAT16, BF16，仅支持 ND format |
| INT8×INT8→INT32 | **不可直接替换** | aclnnGemm 不支持 INT8/INT32 数据类型 |
| ACL_TRANS_NZ（输入为 NZ 格式） | **不可直接替换** | aclnnGemm 仅支持 ND format。如需 NZ weight，改用 `aclnnMatmulWeightNz`（仅 weight 为 NZ，bias/output 仍为 ND） |
| ACL_TRANS_NZ_T | 不可替换 | aclblas 自身也不支持此 trans 类型 |
| transC = ACL_TRANS_NZ | **不可直接替换** | aclnn 无 transC 概念，需由调用方保证 out 为 NZ 格式（aclnnGemm 输出始终 ND） |

#### 3.1.8 调用模式变更

```cpp
// ===== 旧模式 (aclblas) =====
aclblasGemmEx(transA, transB, transC, m, n, k,
              alpha, matrixA, -1, dataTypeA,
              matrixB, -1, dataTypeB,
              beta, matrixC, -1, dataTypeC,
              ACL_COMPUTE_HIGH_PRECISION, stream);

// ===== 新模式 (aclnn) =====
// Step 1: 构建 aclTensor 描述符
aclTensor* tensorA = aclCreateTensor(dimsA, dataTypeA, formatA, stridesA, offsetA, aclFormat, sizesA);
aclTensor* tensorB = aclCreateTensor(dimsB, dataTypeB, formatB, stridesB, offsetB, aclFormat, sizesB);
aclTensor* tensorC = aclCreateTensor(dimsC, dataTypeC, formatC, stridesC, offsetC, aclFormat, sizesC);
aclTensor* tensorOut = aclCreateTensor(dimsOut, outDataType, outFormat, stridesOut, offsetOut, aclFormat, sizesOut);

// Step 2: GetWorkspaceSize（获取 executor + workspace 大小）
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnGemmGetWorkspaceSize(tensorA, tensorB, tensorC,
                           *(float*)alpha, *(float*)beta,
                           transA == ACL_TRANS_T ? 1 : 0,
                           transB == ACL_TRANS_T ? 1 : 0,
                           tensorOut, 0, &workspaceSize, &executor);

// Step 3: 申请 workspace
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// Step 4: 执行
aclnnGemm(workspace, workspaceSize, executor, stream);

// Step 5: 清理
aclrtFree(workspace);
```

#### 3.1.9 性能影响

| 方面 | 评估 |
|------|------|
| 编译开销 | **更优**：aclnn GetWorkspaceSize 阶段预编译 executor，可复用；aclblas 每次 aclopExecuteV2 均需运行时查找 |
| 执行性能 | **相当或更优**：底层使用相同的 matmul 原语 |
| NZ 格式支持缺失 | **潜在降级**：如果上游依赖 NZ 格式的输入/输出，aclnnGemm 无法直接处理，需要额外的 format transformatio 操作 |
| Workspace 开销 | **小量额外开销**：需申请/释放 device workspace 内存 |

---

### 3.2 aclblasCreateHandleForGemmEx

#### 3.2.1 接口签名

```c
aclError aclblasCreateHandleForGemmEx(
    aclTransType transA,
    aclTransType transB,
    aclTransType transC,
    int m,
    int n,
    int k,
    aclDataType dataTypeA,
    aclDataType dataTypeB,
    aclDataType dataTypeC,
    aclComputeType type,
    aclopHandle **handle    // 输出：预编译句柄
);
```

#### 3.2.2 功能

预编译 GEMM 操作的句柄，后续可通过 `aclopExecWithHandle` 执行，避免每次执行时的运行时编译开销。

#### 3.2.3 aclnn 替代方案

**推荐替代接口：`aclnnGemmGetWorkspaceSize`**

aclnn 的两段式设计中，`GetWorkspaceSize` 不仅返回 workspace 大小，还返回 `aclOpExecutor*`，功能完全等价于 aclblas 的 CreateHandle + 预编译。

#### 3.2.4 参数映射

| aclblas 参数 | aclnn 对应 | 说明 |
|---|---|---|
| transA/B/C | transA/B + Tensor shape | transC 不再需要 |
| m, n, k | aclTensor dims | 从 Tensor 获取 |
| dataTypeA/B/C | aclTensor dataType | 从 Tensor 获取 |
| type | cubeMathType | HIGH_PRECISION → 0 |
| aclopHandle** | aclOpExecutor** | 句柄类型不同 |

#### 3.2.5 调用模式变更

```cpp
// ===== 旧模式 =====
aclopHandle* handle = nullptr;
aclblasCreateHandleForGemmEx(transA, transB, transC, m, n, k,
                              dataTypeA, dataTypeB, dataTypeC,
                              type, &handle);
// ... 后续使用 aclopExecWithHandle(handle, alpha, matrixA, ...)

// ===== 新模式 =====
aclOpExecutor* executor = nullptr;
uint64_t workspaceSize = 0;
aclnnGemmGetWorkspaceSize(tensorA, tensorB, tensorC,
                           alphaFloat, betaFloat,
                           transAVal, transBVal,
                           tensorOut, cubeMathType,
                           &workspaceSize, &executor);
// executor 即为可复用的"句柄"，后续可多次调用 aclnnGemm(workspace, workspaceSize, executor, stream)
```

#### 3.2.6 性能影响

| 方面 | 评估 |
|------|------|
| 预编译效果 | **相当**：executor 和 aclopHandle 都实现了预编译优化 |
| 额外信息 | **优势**：aclnn 同时返回 workspaceSize，调用方可一次性完成所有准备 |
| 复用性 | **相当**：executor 可复用于相同 shape/type 的多次调用 |

---

### 3.3 aclblasHgemm

#### 3.3.1 接口签名

```c
aclError aclblasHgemm(
    aclTransType transA,
    aclTransType transB,
    aclTransType transC,
    int m, int n, int k,
    const aclFloat16 *alpha,     // FP16 标量指针
    const aclFloat16 *matrixA,   // FP16 矩阵A
    int lda,
    const aclFloat16 *matrixB,   // FP16 矩阵B
    int ldb,
    const aclFloat16 *beta,      // FP16 标量指针
    aclFloat16 *matrixC,         // FP16 矩阵C（输入输出）
    int ldc,
    aclComputeType type,
    aclrtStream stream
);
```

#### 3.3.2 功能

FP16 版本的 GEMM：`C = alpha * op(A) @ op(B) + beta * C`

内部实现：直接调用 `aclblasGemmEx`，数据类型固定为 `ACL_FLOAT16`。

#### 3.3.3 aclnn 替代方案

**推荐替代接口：`aclnnGemm`**

`aclnnGemm` 原生支持 FLOAT16 数据类型。

#### 3.3.4 参数映射

与 3.1 aclblasGemmEx 完全一致，区别仅在于：
- 数据类型固定为 FLOAT16
- alpha/beta 从 `aclFloat16*` 设备指针转为 float host 值（需从设备读取或调用方直接提供 float 值）

#### 3.3.5 性能影响

与 3.1 相同。FP16 路径完全可替换，性能相当或更优。

---

### 3.4 aclblasCreateHandleForHgemm

#### 3.4.1 接口签名

```c
aclError aclblasCreateHandleForHgemm(
    aclTransType transA,
    aclTransType transB,
    aclTransType transC,
    int m, int n, int k,
    aclComputeType type,
    aclopHandle **handle
);
```

#### 3.4.2 功能

FP16 GEMM 的预编译句柄。内部调用 `aclblasCreateHandleForGemmEx`，dataType 固定为 FLOAT16。

#### 3.4.3 aclnn 替代方案

**推荐替代接口：`aclnnGemmGetWorkspaceSize`**，同 3.2 分析。

---

### 3.5 aclblasS8gemm

#### 3.5.1 接口签名

```c
aclError aclblasS8gemm(
    aclTransType transA,
    aclTransType transB,
    aclTransType transC,
    int m, int n, int k,
    const int32_t *alpha,        // INT32 标量指针
    const int8_t *matrixA,       // INT8 矩阵A
    int lda,
    const int8_t *matrixB,       // INT8 矩阵B
    int ldb,
    const int32_t *beta,         // INT32 标量指针
    int32_t *matrixC,            // INT32 矩阵C（输入输出）
    int ldc,
    aclComputeType type,
    aclrtStream stream
);
```

#### 3.5.2 功能

INT8 量化 GEMM：`C(INT32) = alpha(INT32) * op(A(INT8)) @ op(B(INT8)) + beta(INT32) * C(INT32)`

内部实现：调用 `aclblasGemmEx`，dataTypeA=ACL_INT8, dataTypeB=ACL_INT8, dataTypeC=ACL_INT32。

#### 3.5.3 aclnn 替代方案

**当前 aclnn 无直接对应接口。**

| aclnn 接口 | 是否支持 INT8 | 说明 |
|---|---|---|
| `aclnnGemm` | **不支持** | 仅支持 FLOAT, FLOAT16, BF16 |
| `aclnnMatmul` | **不支持** | 仅支持 FLOAT16, BF16 |
| `aclnnMatmulWeightNz` | **不支持** | 仅支持 FLOAT16, BF16 |

#### 3.5.4 可选替代方案

**方案 A：使用 `aclnnGemm` + 数据类型转换（不推荐）**

将 INT8 数据 Cast 到 FLOAT16 再计算，但失去量化优势，且 C 输出类型不匹配。

**方案 B：保留 aclopExecuteV2 fallback（过渡方案）**

在 aclblasS8gemm 内部保留现有的 aclopExecuteV2 调用，标注为 deprecated，等待 CANN 后续提供 INT8 GEMM 的 aclnn 接口。

**方案 C：直接删除（如果无业务使用）**

当前仅 UT 使用，如果确认无外部调用方，可直接删除。

#### 3.5.5 性能影响

- 方案 A：**显著降级** — INT8→FP16 转换增加开销，且失去量化推理的算力优势
- 方案 B：**无变化** — 保持现有性能
- 方案 C：**N/A** — 接口不复存在

---

### 3.6 aclblasCreateHandleForS8gemm

#### 3.6.1 接口签名

```c
aclError aclblasCreateHandleForS8gemm(
    aclTransType transA,
    aclTransType transB,
    aclTransType transC,
    int m, int n, int k,
    aclComputeType type,
    aclopHandle **handle
);
```

#### 3.6.2 功能

INT8 GEMM 的预编译句柄。内部调用 `aclblasCreateHandleForGemmEx`，dataTypeA=INT8, dataTypeB=INT8, dataTypeC=INT32。

#### 3.6.3 aclnn 替代方案

**同 3.5 分析** — 无直接对应，取决于 S8gemm 的执行路径选择。

---

### 3.7 aclblasGemvEx

#### 3.7.1 接口签名

```c
aclError aclblasGemvEx(
    aclTransType transA,     // 矩阵A转置类型
    int m,                   // 矩阵A的行数
    int n,                   // 矩阵A的列数
    const void *alpha,       // 标量alpha（设备指针）
    const void *a,           // 矩阵A（m×n，设备指针）
    int lda,                 // A的leading dimension（仅支持-1）
    aclDataType dataTypeA,   // A的数据类型
    const void *x,           // 向量x（长度为n，设备指针）
    int incx,                // x的stride（作为ldb传入GemmEx）
    aclDataType dataTypeX,   // x的数据类型
    const void *beta,        // 标量beta（设备指针）
    void *y,                 // 向量y（长度为m，设备指针）
    int incy,                // y的stride（作为ldc传入GemmEx）
    aclDataType dataTypeY,   // y的数据类型
    aclComputeType type,     // 计算精度类型
    aclrtStream stream       // 执行流
);
```

#### 3.7.2 功能

矩阵-向量乘法：`y = alpha * op(A) @ x + beta * y`

内部实现：退化为 `aclblasGemmEx(transA, ACL_TRANS_N, ACL_TRANS_N, m, 1, n, ...)`，将向量 x 视为 n×1 矩阵，y 视为 m×1 矩阵。

#### 3.7.3 aclnn 替代方案

**方案 A（推荐）：使用 `aclnnGemm`（n=1 退化）**

将 GEMV 视为 GEMM 的特例，n=1。这与 aclblas 自身的实现方式完全一致。

```cpp
// aclblasGemvEx 内部就是调用 aclblasGemmEx(m, 1, n, ...)
// 因此迁移到 aclnnGemm，只需构建 m×1 和 n×1 的 Tensor
```

| 优势 | 说明 |
|------|------|
| alpha/beta 原生支持 | aclnnGemm 有 float alpha 和 float beta 参数 |
| 数据类型支持 | FLOAT, FLOAT16, BF16 |
| 实现简单 | 与 aclblas 现有逻辑一致 |

**方案 B：使用 `aclnnAddmv`**

`aclnnAddmv` 计算 `out = beta * self + alpha * (mat @ vec)`，语义与 GEMV 完全一致。

```c
aclnnStatus aclnnAddmvGetWorkspaceSize(
    const aclTensor* self,      // 对应 y（bias向量）
    const aclTensor* mat,       // 对应 A（矩阵）
    const aclTensor* vec,       // 对应 x（输入向量）
    const aclScalar* beta,      // beta 系数
    const aclScalar* alpha,     // alpha 系数
    aclTensor* out,             // 输出向量
    int8_t cubeMathType,
    uint64_t* workspaceSize,
    aclOpExecutor** executor
);
```

| 维度 | aclblasGemvEx | aclnnAddmv |
|------|---------------|------------|
| 计算语义 | `y = alpha*A@x + beta*y` | `out = beta*self + alpha*(mat@vec)` |
| alpha | const void* 设备指针 | aclScalar*（标量描述符） |
| beta | const void* 设备指针 | aclScalar* |
| transA | 支持 N/T/NZ | **不支持**（mat 始终不转置） |
| 数据类型 | 任意 | FLOAT16, BF16, FLOAT32（需确认） |

**方案 B 的限制**：aclnnAddmv 不支持 transA，如果 transA=ACL_TRANS_T 则无法直接使用。

**方案 C：使用 `aclnnMv` + 组合操作**

`aclnnMv` 仅计算 `out = A @ vec`，无 alpha/beta。需额外组合：
- `aclnnMv` → `aclnn_muls(alpha)` → `aclnn_add(beta*y)`

**推荐方案 A**（aclnnGemm n=1 退化），理由：
1. 与 aclblas 现有实现逻辑一致，风险最低
2. alpha/beta 原生支持
3. transA 通过 Tensor 的转置属性处理（或预先 transpose）

#### 3.7.4 参数映射（方案 A：aclnnGemm）

| aclblasGemvEx 参数 | aclnnGemm 参数 | 说明 |
|---|---|---|
| transA | transA (int64_t) | 同 GEMM 映射 |
| m | 由 tensorA shape 决定 | A 为 m×n |
| n (GEMV的列数) | 由 tensorA shape 决定 | A 为 m×n |
| 1 (退化为GEMM的n) | tensorB shape | B 为 n×1 |
| alpha | alpha (float) | 设备指针→host值 |
| a | aclTensor A | m×n 矩阵 |
| x | aclTensor B | n×1 向量（作为矩阵） |
| beta | beta (float) | 设备指针→host值 |
| y | aclTensor C + out | m×1 向量 |
| dataTypeA/X/Y | aclTensor dataType | 从 Tensor 获取 |
| lda/incx/incy | **不涉及** | aclTensor 管理 |

#### 3.7.5 性能影响

| 方面 | 评估 |
|------|------|
| 执行性能 | **相当** — 底层均为 matmul 原语退化 |
| 编译开销 | **更优** — aclnn 两段式预编译 |

---

### 3.8 aclblasCreateHandleForGemvEx

#### 3.8.1 接口签名

```c
aclError aclblasCreateHandleForGemvEx(
    aclTransType transA,
    int m,
    int n,
    aclDataType dataTypeA,
    aclDataType dataTypeX,
    aclDataType dataTypeY,
    aclComputeType type,
    aclopHandle **handle
);
```

#### 3.8.2 功能

GEMV 的预编译句柄。内部调用 `aclblasCreateHandleForGemmEx(transA, ACL_TRANS_N, ACL_TRANS_N, m, 1, n, ...)`。

#### 3.8.3 aclnn 替代方案

**推荐替代接口：`aclnnGemmGetWorkspaceSize`（n=1）** 或 **`aclnnAddmvGetWorkspaceSize`**，同 3.7 分析。

---

### 3.9 aclblasHgemv

#### 3.9.1 接口签名

```c
aclError aclblasHgemv(
    aclTransType transA,
    int m, int n,
    const aclFloat16 *alpha,
    const aclFloat16 *a,
    int lda,
    const aclFloat16 *x,
    int incx,
    const aclFloat16 *beta,
    aclFloat16 *y,
    int incy,
    aclComputeType type,
    aclrtStream stream
);
```

#### 3.9.2 功能

FP16 版本的 GEMV。内部调用 `aclblasGemvEx`，数据类型固定为 ACL_FLOAT16。

#### 3.9.3 aclnn 替代方案

**方案 A（推荐）：`aclnnGemm`（n=1 退化）**

同 3.7 方案 A，数据类型固定为 FLOAT16。

**方案 B：`aclnnAddmv`**

同 3.7 方案 B，需注意 transA 限制。

**方案 C：`aclnnMv`**

仅当 alpha=1, beta=0 时可直接使用。

#### 3.9.4 性能影响

与 3.7 相同。

---

### 3.10 aclblasCreateHandleForHgemv

#### 3.10.1 接口签名

```c
aclError aclblasCreateHandleForHgemv(
    aclTransType transA,
    int m,
    int n,
    aclComputeType type,
    aclopHandle **handle
);
```

#### 3.10.2 功能

FP16 GEMV 的预编译句柄。

#### 3.10.3 aclnn 替代方案

**推荐替代接口：`aclnnGemmGetWorkspaceSize`（n=1）**，同 3.8 分析。

---

### 3.11 aclblasS8gemv

#### 3.11.1 接口签名

```c
aclError aclblasS8gemv(
    aclTransType transA,
    int m, int n,
    const int32_t *alpha,
    const int8_t *a,
    int lda,
    const int8_t *x,
    int incx,
    const int32_t *beta,
    int32_t *y,
    int incy,
    aclComputeType type,
    aclrtStream stream
);
```

#### 3.11.2 功能

INT8 版本的 GEMV：`y(INT32) = alpha(INT32) * op(A(INT8)) @ x(INT8) + beta(INT32) * y(INT32)`

内部调用 `aclblasGemvEx`，dataTypeA=INT8, dataTypeX=INT8, dataTypeY=INT32。

#### 3.11.3 aclnn 替代方案

**同 3.5 分析** — 当前 aclnn 无 INT8 路径。

推荐处理方式：同 S8gemm，保留 fallback 或直接删除（取决于是否有业务使用）。

---

### 3.12 aclblasCreateHandleForS8gemv

#### 3.12.1 接口签名

```c
aclError aclblasCreateHandleForS8gemv(
    aclTransType transA,
    int m,
    int n,
    aclComputeType type,
    aclopHandle **handle
);
```

#### 3.12.2 功能

INT8 GEMV 的预编译句柄。

#### 3.12.3 aclnn 替代方案

同 3.11 分析。

---

## 4. 替换可行性汇总

| # | aclblas 接口 | 推荐 aclnn 替代 | 可行性 | 关键限制 |
|---|---|---|---|---|
| 1 | `aclblasGemmEx` (FP16/FLOAT/BF16) | `aclnnGemm` | **可替换** | 无 transC；NZ 格式不支持 |
| 2 | `aclblasCreateHandleForGemmEx` | `aclnnGemmGetWorkspaceSize` | **可替换** | 同上 |
| 3 | `aclblasHgemm` | `aclnnGemm` | **可替换** | 无 transC；NZ 格式不支持 |
| 4 | `aclblasCreateHandleForHgemm` | `aclnnGemmGetWorkspaceSize` | **可替换** | 同上 |
| 5 | `aclblasS8gemm` | 无 | **不可替换** | aclnn 无 INT8→INT32 GEMM |
| 6 | `aclblasCreateHandleForS8gemm` | 无 | **不可替换** | 同上 |
| 7 | `aclblasGemvEx` (FP16/FLOAT/BF16) | `aclnnGemm`(n=1) 或 `aclnnAddmv` | **可替换** | aclnnAddmv 不支持 transA |
| 8 | `aclblasCreateHandleForGemvEx` | `aclnnGemmGetWorkspaceSize`(n=1) | **可替换** | 同上 |
| 9 | `aclblasHgemv` | `aclnnGemm`(n=1) 或 `aclnnAddmv` | **可替换** | 同上 |
| 10 | `aclblasCreateHandleForHgemv` | `aclnnGemmGetWorkspaceSize`(n=1) | **可替换** | 同上 |
| 11 | `aclblasS8gemv` | 无 | **不可替换** | aclnn 无 INT8 路径 |
| 12 | `aclblasCreateHandleForS8gemv` | 无 | **不可替换** | 同上 |

**可替换：8/12 个接口**
**不可直接替换：4/12 个接口（全部为 INT8 路径）**

---

## 5. 下线计划

### 5.1 需要删除的文件

| 文件 | 操作 |
|------|------|
| `inc/external/acl/ops/acl_cblas.h` | 删除 |
| `api/acl/acl_cblas/single_op/blas/gemm_ops.cpp` | 删除 |
| `api/acl/acl_cblas/single_op/blas/gemv_ops.cpp` | 删除 |
| `api/acl/acl_cblas/CMakeLists.txt` | 删除（连同目录 `api/acl/acl_cblas/`） |
| `tests/acl_ut/ut/acl/testcase/acl_blas_unittest.cpp` | 删除 |

### 5.2 需要修改的文件

| 文件 | 修改内容 |
|------|----------|
| `tests/acl_ut/ut/acl/testcase/acl_builtinOp_unittest.cpp` | 移除 `#include "acl/ops/acl_cblas.h"` |
| `tests/acl_ut/ut/acl/testcase/compatibility/enum_check.cpp` | 移除 `#include "acl/ops/acl_cblas.h"` |
| `api/acl/common/prof_api_reg.cpp` | 移除 12 个 Aclblas ProfType 注册项 |

### 5.3 INT8 路径处理建议

由于 aclnn 当前不支持 INT8 GEMM/GEMV，有两种处理方式：

- **方案 A（推荐）**：直接删除 INT8 接口。当前仅 UT 使用，无业务代码调用，删除风险低。后续如需 INT8 GEMM，使用 CANN 官方提供的 aclnn INT8 接口。
- **方案 B**：保留 INT8 接口作为 deprecated fallback，内部继续走 aclopExecuteV2，标注 `[[deprecated]]`。

---

## 6. 性能影响总结

| 方面 | aclblas | aclnn | 评估 |
|------|---------|-------|------|
| 执行路径 | aclopExecuteV2（运行时编译） | 两段式预编译 | **更优**：消除运行时编译开销 |
| Handle 复用 | aclopHandle | aclOpExecutor | **相当**：均支持预编译复用 |
| NZ 格式 | 原生支持 FRACTAL_NZ | aclnnGemm 仅 ND | **潜在降级**：需额外格式转换 |
| INT8 量化 | INT8×INT8→INT32 | 无支持 | **功能缺失**：需删除或保留 fallback |
| Workspace 管理 | 无（内部处理） | 调用方管理 | **增加复杂度** |
| alpha/beta | 设备指针 | host 标量值/ aclScalar | **简化调用**：无需额外设备内存 |

---

## 7. 风险与建议

1. **INT8 路径**：aclnn 无 INT8 GEMM 支持。如果业务有量化推理需求，需额外确认替代方案。当前仅 UT 使用，删除风险低。
2. **NZ 格式**：如果上游有依赖 NZ 格式输入/输出的场景，需确认 `aclnnMatmulWeightNz` 是否满足（仅支持 weight 为 NZ，输出仍为 ND）。
3. **当前无外部调用方**：aclblas 仅被 UT 使用，无业务代码直接调用，下线风险低。
4. **Workspace 管理**：迁移到 aclnn 后，调用方需管理 device workspace 内存，增加了使用复杂度，但对于本项目的场景（aclblas 本身也仅是 UT 级别的使用），影响可控。
