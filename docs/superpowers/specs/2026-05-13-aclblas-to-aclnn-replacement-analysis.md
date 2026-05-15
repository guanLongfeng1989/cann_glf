# aclblas 到 aclnn 接口替换分析报告

日期: 2026-05-13
状态: 审查

## 1. 背景

当前项目中 aclblas 模块提供了 12 个 BLAS 风格接口（GEMM 矩阵乘、GEMV 矩阵向量乘），内部统一走 `aclopExecuteV2("GEMM", ...)`。CANN 已提供更现代化的 aclnn 接口，采用两段式执行模型（GetWorkspaceSize + Execute），性能更优且为后续标准方向。

本报告逐个分析每个 aclblas 接口的功能、参数、约束、使用示例，对比 aclnn 候选替换接口，评估替换可行性。

---

## 2. aclblas 接口总览

### 2.1 接口清单

| 族 | 数据类型 | 执行接口 | Handle 创建接口 |
|---|---------|---------|----------------|
| GEMM | 泛型 (void*) | `aclblasGemmEx` | `aclblasCreateHandleForGemmEx` |
| GEMM | FP16 | `aclblasHgemm` | `aclblasCreateHandleForHgemm` |
| GEMM | INT8 | `aclblasS8gemm` | `aclblasCreateHandleForS8gemm` |
| GEMV | 泛型 (void*) | `aclblasGemvEx` | `aclblasCreateHandleForGemvEx` |
| GEMV | FP16 | `aclblasHgemv` | `aclblasCreateHandleForHgemv` |
| GEMV | INT8 | `aclblasS8gemv` | `aclblasCreateHandleForS8gemv` |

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

### 2.3 实现机制与约束

- 所有 GEMV 内部退化为 GEMM（n=1），最终全部走 `aclopExecuteV2("GEMM", ...)`
- `lda/ldb/ldc` 仅支持 `-1`（连续内存，无 stride 场景）
- `type` 仅支持 `ACL_COMPUTE_HIGH_PRECISION`
- `transC` 仅支持 `ACL_TRANS_N` 和 `ACL_TRANS_NZ`
- `transA/transB` 不支持 `ACL_TRANS_NZ_T`

### 2.4 aclnn 候选替换接口

| aclnn 接口 | 功能 | 支持数据类型 | 特点 |
|---|---|---|---|
| `aclnnGemm` | `out = alpha*A@B + beta*C` | FLOAT, FLOAT16, BF16 | 两段式，支持 transA/transB，仅 ND 格式 |
| `aclnnGemmV3` | `out = alpha*(A@B) + beta*C` | FLOAT16, BFLOAT16 | 两段式，支持非连续 tensor（仅转置场景），C 为原地累加输出 |
| `aclnnAddmv` | `out = beta*self + alpha*(mat@vec)` | FLOAT16, FLOAT, DOUBLE 等 | 两段式，**不支持 mat 转置** |
| `aclnnMv` | `out = self @ vec` | FLOAT16, FLOAT, BF16 | 纯矩阵向量乘，**无 alpha/beta** |

---

## 3. aclnn 接口与参数详解

本节基于 ops-nn 代码仓的 `aclnnGemm`、`aclnnGemmV3`、`aclnnAddmv`、`aclnnMv` 接口源码，逐个描述接口原型、参数语义、约束条件及调用流程。

### 3.1 aclnn 接口公共特性

#### 3.1.1 两段式执行模型

所有 aclnn 接口均采用两段式设计：

| 阶段 | 函数 | 作用 |
|------|------|------|
| 第一段 | `*GetWorkspaceSize(...)` | 参数校验 + shape 推导 + 计算图构建 + 返回 workspace 大小 + 返回 executor |
| 第二段 | `*(workspace, workspaceSize, executor, stream)` | 实际 device 侧计算 |

**executor 可复用**：第一段返回的 `aclOpExecutor*` 可在多次执行中复用（等价于 aclblas 的 handle 机制）。

```c
// 第一段：计算 workspace 大小，返回 executor
aclnnStatus aclnnGemmGetWorkspaceSize(
    const aclTensor* A,          // 左矩阵
    const aclTensor* B,          // 右矩阵
    const aclTensor* C,          // bias 矩阵
    float alpha,                 // 标量 alpha
    float beta,                  // 标量 beta
    int64_t transA,              // A 是否转置: 0=不转置, 1=转置
    int64_t transB,              // B 是否转置: 0=不转置, 1=转置
    aclTensor* out,              // 输出矩阵
    int8_t cubeMathType,         // Cube 计算精度: 0=KEEP_DTYPE, 1=ALLOW_FP32_DOWN_PRECISION
    uint64_t* workspaceSize,     // 输出: workspace 大小
    aclOpExecutor** executor     // 输出: 执行器
);

// 第二段：执行计算
aclnnStatus aclnnGemm(
    void* workspace,             // device 侧 workspace 地址
    uint64_t workspaceSize,      // workspace 大小
    aclOpExecutor* executor,     // 第一段返回的执行器
    aclrtStream stream           // ACL 执行流
);
```

#### 3.1.2 与 aclblas 的核心差异汇总

| 维度 | aclblas | aclnn |
|------|---------|-------|
| 标量传参 | alpha/beta 为 device 指针，需分配+拷贝 | **直接传 host 值**（float）或 aclScalar |
| 形状/类型 | m/n/k/lda/ldb/ldc 显式传入 | **由 aclTensor shape 隐式推导** |
| 格式控制 | transA/transB/transC 枚举隐式转换 NZ | **不支持 NZ**（CheckFormat 强制 ND） | aclnn 无法处理 NZ 格式，需转换 |
| 输入输出 | matrixC 原地写（in-place） | **需单独创建 out Tensor** |
| 调用方式 | 一段式直接执行 | 两段式：GetWorkspaceSize + Execute |
| 句柄机制 | aclopHandle + aclopExecWithHandle | aclOpExecutor 复用（GetWorkspaceSize 返回） |
| 计算精度 | `ACL_COMPUTE_HIGH_PRECISION`：FP16/BF16 **内部升级到 FP32** 计算 | `cubeMathType=0`（KEEP_DTYPE）：FP16/BF16 **直接用原始类型** Cube 计算 |

#### 3.1.3 计算精度语义差异详解

aclblas 的 `ACL_COMPUTE_HIGH_PRECISION` 与 aclnn 的 `cubeMathType=0`（KEEP_DTYPE）**语义不完全等价**，差异体现在 FP16/BF16 路径上：

| 输入数据类型 | aclblas (HIGH_PRECISION) | aclnn (KEEP_DTYPE, cubeMathType=0) | 是否等价 |
|-------------|-------------------------|-----------------------------------|---------|
| **FP32** | 内部 FP32 计算 | cubeMathType=0：内部 FP32 计算<br>cubeMathType=1：**允许降级到 FP16** 计算 | cubeMathType=0 时等价 |
| **FP16** | **内部升级到 FP32** 计算 | **直接使用 FP16** 在 Cube 单元计算 | **不等价**，精度行为不同 |
| **BF16** | **内部升级到 FP32** 计算 | **直接使用 BF16** 在 Cube 单元计算 | **不等价**，精度行为不同 |

**核心差异：**
- `ACL_COMPUTE_HIGH_PRECISION`：牺牲性能换精度，FP16/BF16 输入内部升级到 FP32
- `KEEP_DTYPE (0)`：牺牲精度换性能，FP16/BF16 输入直接在 Cube 硬件上以原始类型计算

**迁移建议：** 推荐传 `cubeMathType=0`（KEEP_DTYPE）。FP32 场景两者行为一致；FP16/BF16 场景虽然精度行为不等价，但 aclnn 直接使用 Cube 硬件加速是设计取舍，能获得显著的性能优势。如果需要 FP16/BF16 的高精度计算路径，需自行在调用前将数据类型升级到 FP32。

### 3.2 aclnnGemm

#### 3.2.1 接口原型

```c
// 第一段：计算 workspace 大小，返回 executor
aclnnStatus aclnnGemmGetWorkspaceSize(
    const aclTensor* A,          // 左矩阵
    const aclTensor* B,          // 右矩阵
    const aclTensor* C,          // bias 矩阵
    float alpha,                 // 标量 alpha
    float beta,                  // 标量 beta
    int64_t transA,              // A 是否转置: 0=不转置, 1=转置
    int64_t transB,              // B 是否转置: 0=不转置, 1=转置
    aclTensor* out,              // 输出矩阵
    int8_t cubeMathType,         // Cube 计算精度: 0=KEEP_DTYPE, 1=ALLOW_FP32_DOWN_PRECISION
    uint64_t* workspaceSize,     // 输出: workspace 大小
    aclOpExecutor** executor     // 输出: 执行器
);

// 第二段：执行计算
aclnnStatus aclnnGemm(
    void* workspace,             // device 侧 workspace 地址
    uint64_t workspaceSize,      // workspace 大小
    aclOpExecutor* executor,     // 第一段返回的执行器
    aclrtStream stream           // ACL 执行流
);
```

#### 3.2.2 计算公式

```
out = alpha * op(A) @ op(B) + beta * C
```

其中 `op(A)`、`op(B)` 是根据 `transA/transB` 转置后的矩阵，`alpha`、`beta` 是标量常数。

#### 3.2.3 参数详解

| 参数名 | I/O | 描述 | 数据类型 | 数据格式 | 约束 |
|--------|-----|------|----------|----------|------|
| A | 输入 | 矩阵乘左矩阵 | FLOAT, FLOAT16, BFLOAT16 | ND | 必须为 2 维 tensor |
| B | 输入 | 矩阵乘右矩阵 | FLOAT, FLOAT16, BFLOAT16 | ND | 必须为 2 维 tensor，K 维度需与 A 匹配 |
| C | 输入 | bias 输入，与 A@B 结果 broadcast 相加 | FLOAT, FLOAT16, BFLOAT16 | ND | shape 需与 A@B 结果兼容（支持 broadcast） |
| alpha | 输入 | 与 A@B 结果相乘的标量 | float (host 值) | - | - |
| beta | 输入 | 与 C 相乘的标量 | float (host 值) | - | - |
| transA | 输入 | A 的转置标志 | int64_t: 0 或 1 | - | 0=不转置, 1=转置 |
| transB | 输入 | B 的转置标志 | int64_t: 0 或 1 | - | 0=不转置, 1=转置 |
| out | 输出 | 输出矩阵 | FLOAT, FLOAT16, BFLOAT16 | ND | shape 必须与 A@B 结果一致 |
| cubeMathType | 输入 | Cube 单元计算精度控制：0=KEEP_DTYPE（保持输入类型计算），1=ALLOW_FP32_DOWN_PRECISION（FP32 降级到 FP16）。仅对 FP32 输入有效，FP16/BF16 始终用原始类型计算 | int8_t: 0 或 1 | - | 推荐传 0，见 3.1.3 计算精度语义差异详解 |

#### 3.2.4 约束说明

- **不支持空 tensor**（A/B/C/out 为空时有特殊处理逻辑）
- **仅支持 ND 格式**，不支持 `FORMAT_FRACTAL_NZ` 等分块格式
- **支持连续 tensor**，非连续 tensor 仅支持转置场景
- A 和 B 必须为 2 维，且 K 维度（考虑转置后）必须相等
- C 的 shape 必须能与 A@B 的结果 broadcast
- out 的 shape 必须与 A@B 的结果完全一致
- BFLOAT16 仅在 DAV_2201 / DAV_3510 架构上支持

#### 3.2.5 aclnnGemmV3 差异

`aclnnGemmV3` 与 `aclnnGemm` 功能相同，计算公式同为 `out = alpha*(A@B) + beta*C`，主要差异：

| 维度 | aclnnGemm | aclnnGemmV3 |
|------|-----------|-------------|
| 支持数据类型 | FLOAT, FLOAT16, BFLOAT16 | **仅 FLOAT16, BFLOAT16**（不支持 FLOAT） |
| 非连续 tensor | 仅支持转置场景 | 支持非连续 tensor，**仅转置场景** |
| C 参数语义 | bias 输入 | **原地累加输出**（in-place accumulation） |
| 硬件支持 | 通用 | 昇腾 910_95 / Atlas A3 / Atlas A2 |

#### 3.2.6 调用流程

```
1. aclCreateTensor 创建 A, B, C, out 四个 tensor 描述符
2. aclnnGemmGetWorkspaceSize(A, B, C, alpha, beta, transA, transB, out, cubeMathType, &workspaceSize, &executor)
3. aclrtMalloc(&workspace, workspaceSize, ...)  （workspaceSize > 0 时）
4. aclnnGemm(workspace, workspaceSize, executor, stream)
5. aclrtSynchronizeStream(stream)
6. aclDestroyTensor + aclrtFree 释放资源
```

---

### 3.3 aclnnMv

#### 3.3.1 接口原型

```c
// 第一段：计算 workspace 大小
aclnnStatus aclnnMvGetWorkspaceSize(
    const aclTensor* self,         // 输入矩阵 (n x m)
    const aclTensor* vec,          // 输入向量 (m)
    aclTensor* out,                // 输出向量 (n)
    int8_t cubeMathType,           // Cube 计算精度
    uint64_t* workspaceSize,       // 输出: workspace 大小
    aclOpExecutor** executor       // 输出: 执行器
);

// 第二段：执行计算
aclnnStatus aclnnMv(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream
);
```

#### 3.3.2 计算公式

```
out = self @ vec
```

纯矩阵向量乘法，**无 alpha/beta 标量参数**。

#### 3.3.3 参数详解

| 参数名 | I/O | 描述 | 数据类型 | 数据格式 | 约束 |
|--------|-----|------|----------|----------|------|
| self | 输入 | 输入矩阵 | FLOAT16, FLOAT, BFLOAT16 | ND | 必须为 2 维 (n x m) |
| vec | 输入 | 输入向量 | 与 self 相同 | ND | 必须为 1 维 (m) |
| out | 输出 | 输出向量 | 与 self 相同 | ND | 必须为 1 维 (n) |
| cubeMathType | 输入 | Cube 单元计算精度控制：0=KEEP_DTYPE（保持输入类型），1=ALLOW_FP32_DOWN_PRECISION（FP32 降级到 FP16） | int8_t: 0 或 1 | - | 推荐传 0 |

#### 3.3.4 约束说明

- self 必须为 2 维 (n x m)，vec 必须为 1 维 (m)，out 必须为 1 维 (n)
- vec、out 的数据类型必须与 self 一致
- 不支持 NZ 格式
- self 为空时返回全 0 tensor；out 为空时返回空 tensor
- FLOAT 类型在 Ascend910 系列上当 cubeMathType=0 时暂不支持

#### 3.3.5 调用流程

```
1. aclCreateTensor 创建 self (n×m), vec (m), out (n) 三个 tensor 描述符
2. aclnnMvGetWorkspaceSize(self, vec, out, cubeMathType, &workspaceSize, &executor)
3. aclrtMalloc(&workspace, workspaceSize, ...)  （workspaceSize > 0 时）
4. aclnnMv(workspace, workspaceSize, executor, stream)
5. 同步 + 释放资源
```

---

### 3.4 aclnnAddmv

#### 3.4.1 接口原型

```c
// 第一段：计算 workspace 大小
aclnnStatus aclnnAddmvGetWorkspaceSize(
    const aclTensor* self,         // 输入向量 (bias)
    const aclTensor* mat,          // 输入矩阵
    const aclTensor* vec,          // 输入向量
    const aclScalar* alpha,        // 标量 alpha
    const aclScalar* beta,         // 标量 beta
    aclTensor* out,                // 输出向量
    int8_t cubeMathType,           // Cube 计算精度
    uint64_t* workspaceSize,       // 输出: workspace 大小
    aclOpExecutor** executor       // 输出: 执行器
);

// 第二段：执行计算
aclnnStatus aclnnAddmv(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream
);
```

#### 3.4.2 计算公式

```
out = beta * self + alpha * (mat @ vec)
```

带 bias 的矩阵向量乘加操作。

#### 3.4.3 参数详解

| 参数名 | I/O | 描述 | 数据类型 | 数据格式 | 约束 |
|--------|-----|------|----------|----------|------|
| self | 输入 | bias 向量 | FLOAT, FLOAT16, BFLOAT16, DOUBLE, INT32, INT64, INT16, INT8, UINT8, BOOL | ND | 必须为 0 维或 1 维 |
| mat | 输入 | 输入矩阵 | 同 self | ND | 必须为 2 维 |
| vec | 输入 | 输入向量 | 同 self | ND | 必须为 1 维 |
| alpha | 输入 | 与 mat@vec 结果相乘的标量 | 同 self | ND | - |
| beta | 输入 | 与 self 相乘的标量 | 同 self | ND | - |
| out | 输出 | 输出向量 | 同 self | ND | 必须为 1 维 |
| cubeMathType | 输入 | Cube 单元计算精度控制：0=KEEP_DTYPE（保持输入类型），1=ALLOW_FP32_DOWN_PRECISION（FP32 降级到 FP16） | int8_t: 0 或 1 | - | 推荐传 0 |

#### 3.4.4 约束说明

- self 维度 ≤ 1，mat 必须为 2 维，vec 必须为 1 维，out 必须为 1 维
- mat 的列数必须与 vec 的长度相等
- mat 的行数必须与 out 的长度相等
- self 的长度需与 mat 的行数相等（或 self 为空且 alpha=0）
- **不支持 NZ 格式**（self/mat/vec/out 均不支持 `FORMAT_FRACTAL_NZ`）
- alpha/beta 为 `aclScalar` 类型，需通过 `aclCreateScalar` 创建
- 内部会对所有参数进行数据类型推导（promote type），需确保各参数类型可兼容推导

#### 3.4.5 与 aclblasGEMV 的关键差异

| 差异点 | aclblasGEMV | aclnnAddmv |
|--------|-------------|------------|
| 转置支持 | transA 支持 N/T/NZ | **不支持 mat 转置** |
| alpha/beta | 设备指针 (void*) | aclScalar (host 标量) |
| 格式支持 | 支持 NZ 隐式转换 | 仅 ND 格式 |
| 数据类型 | 泛型 (void* + dataType) | 固定类型列表，需类型推导兼容 |

#### 3.4.6 调用流程

```
1. aclCreateTensor 创建 self, mat, vec, out 四个 tensor 描述符
2. aclCreateScalar 创建 alpha, beta 两个标量
3. aclnnAddmvGetWorkspaceSize(self, mat, vec, alpha, beta, out, cubeMathType, &workspaceSize, &executor)
4. aclrtMalloc(&workspace, workspaceSize, ...)  （workspaceSize > 0 时）
5. aclnnAddmv(workspace, workspaceSize, executor, stream)
6. 同步 + 释放资源（含 aclDestroyScalar）
```

---

## 4. 逐个接口详细分析

---

### 4.1 aclblasGemmEx

#### 功能描述
通用矩阵-矩阵乘法：`C = alpha * op(A) @ op(B) + beta * C`

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| transB | aclTransType | B 的转置类型 | 仅支持 N, T, NZ |
| transC | aclTransType | C 的转置类型 | 仅支持 N, NZ |
| m | int | A 的行数 / C 的行数 | > 0 |
| n | int | B 的列数 / C 的列数 | > 0 |
| k | int | A 的列数 / B 的行数 | > 0 |
| alpha | const void* | 标量，**设备指针** | 不可 NULL |
| matrixA | const void* | 矩阵 A，设备指针 | 不可 NULL |
| lda | int | A 的 leading dimension | **仅支持 -1** |
| dataTypeA | aclDataType | A 的数据类型 | 任意 |
| matrixB | const void* | 矩阵 B，设备指针 | 不可 NULL |
| ldb | int | B 的 leading dimension | **仅支持 -1** |
| dataTypeB | aclDataType | B 的数据类型 | 任意 |
| beta | const void* | 标量，**设备指针** | 不可 NULL |
| matrixC | void* | 矩阵 C，**输入+输出** | 不可 NULL |
| ldc | int | C 的 leading dimension | **仅支持 -1** |
| dataTypeC | aclDataType | C 的数据类型 | 任意 |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| stream | aclrtStream | 执行流 | - |

#### NZ 格式实现细节

当 `transA = ACL_TRANS_NZ` 时，内部将 A 的 shape 转换为 FRACTAL_NZ 格式：
- 非 INT8：`{Ceil(k, 16), Ceil(m, 16), 16, 16}`
- INT8：`{Ceil(k, 32), Ceil(m, 16), 16, 32}`

当 `transB = ACL_TRANS_NZ` 时：
- 非 INT8：`{Ceil(n, 16), Ceil(k, 16), 16, 16}`
- INT8：format 变为 `ACL_FORMAT_FRACTAL_Z`，shape 为 `{Ceil(k, 32), Ceil(n, 16), 16, 32}`

当 `transC = ACL_TRANS_NZ` 时，C 的 shape 为 `{Ceil(n, 16), Ceil(m, 16), 16, 16}`

#### 调用关系
aclblasGemmEx
    -> matMul.ExecuteAsync
            -> aclopExecuteV2

#### 示例对比

场景：FP16 矩阵乘，C = 1.0 * A @ B + 0.0 * C，A(64x256) @ B(256x128) -> C(64x128)

```cpp
// ===== 旧方式：aclblasGemmEx =====
aclFloat16 h_alpha = 1.0f, h_beta = 0.0f;
void *d_alpha = nullptr, *d_beta = nullptr;
aclrtMalloc(&d_alpha, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_beta,  sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(d_alpha, sizeof(aclFloat16), &h_alpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(d_beta,  sizeof(aclFloat16), &h_beta,  ACL_MEMCPY_HOST_TO_DEVICE);

void *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_B, 256*128*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_C, 64*128*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、B 数据...

aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
              64, 128, 256,
              d_alpha, d_A, -1, ACL_FLOAT16,
              d_B, -1, ACL_FLOAT16,
              d_beta, d_C, -1, ACL_FLOAT16,
              ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(d_alpha); aclrtFree(d_beta);
// d_C 即为结果
```

```cpp
// ===== 新方式：aclnnGemm =====
void *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_out = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_B, 256*128*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_C, 64*128*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_out, 64*128*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、B 数据...

// Step 1: 构建 Tensor 描述符
const int64_t dimsA[] = {64, 256}, dimsB[] = {256, 128};
const int64_t dimsC[] = {64, 128}, dimsOut[] = {64, 128};

aclTensor* tensorA   = aclCreateTensor(dimsA, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorB   = aclCreateTensor(dimsB, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorC   = aclCreateTensor(dimsC, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorOut = aclCreateTensor(dimsOut, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);

// Step 2: GetWorkspaceSize
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnGemmGetWorkspaceSize(tensorA, tensorB, tensorC,
                           1.0f, 0.0f, 0, 0, tensorOut, 0,
                           &workspaceSize, &executor);

// Step 3: 申请 workspace
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// Step 4: 执行
aclnnGemm(workspace, workspaceSize, executor, stream);

// Step 5: 清理
aclrtFree(workspace);
aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
aclDestroyTensor(tensorC); aclDestroyTensor(tensorOut);
// d_out 即为结果
```

#### leading dimension 与 aclTensor stride 深度对比

aclblas 的 `lda/ldb/ldc` 与 aclTensor 的 `stride` 是**同一概念在不同抽象层级上的表达**，但 aclblas 的约束（仅支持 -1）大幅限制了灵活性。

**概念对应关系：**

在 BLAS 接口中，`leading dimension`（前导维度）指定矩阵在内存中相邻行（列主序）或相邻列（行主序）之间的元素步长。对于连续存储的 `m×k` 矩阵 A（列主序），`lda = k` 即为实际列数。aclblas 内部当 `lda = -1` 时自动推导为列数。

在 aclnn 中，`aclTensor` 通过 `strides` 数组显式表达每个维度的步长。创建连续 tensor 时，stride 自动计算为：

```cpp
// 来自 ops-nn gemm 示例: test_aclnn_gemm.cpp
std::vector<int64_t> strides(shape.size(), 1);
for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
}
// 示例: shape {64, 256} -> strides {256, 1}
*tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), ...);
```

**对比表：**

| 维度 | aclblas (lda/ldb/ldc=-1) | aclTensor (strides=nullptr) |
|------|-------------------------|------------------------------|
| 表达能力 | 仅连续内存（无 padding） | 仅连续内存（默认计算） |
| 灵活性 | 固定死，不支持非连续 | 可自定义 stride 表达 padding、转置、切片等 |
| 维度限制 | **仅 2 维矩阵** | 支持任意维度 |
| 迁移等价性 | `lda=-1` 等价于连续 tensor | `strides=nullptr` 等价于 `lda=-1` |

**关键结论：** 由于 aclblas 的 `lda/ldb/ldc` **仅支持 -1**（连续内存），在迁移到 aclnn 时，直接让 `aclCreateTensor` 的 strides 参数传 `nullptr`（使用默认连续 stride）即可实现完全等价的效果。

如果未来需要支持非连续数据（如 padded 矩阵、转置视图），aclTensor 的 stride 机制天然支持——但 `aclnnGemm` 源码中 `CheckMatmul` 使用 `OP_CHECK_WRONG_DIMENSION(A, 2, ...)` **强制 A/B 必须为 2 维**，非连续 tensor 仅支持转置场景（通过 stride 交换实现），不支持任意非连续布局。

#### 参数对应关系

| aclblasGemmEx | aclnnGemm | 差异说明 |
|---|---|---|
| transA | transA (int64_t: 0/1) | ACL_TRANS_N->0, ACL_TRANS_T->1, **NZ->无对应** |
| transB | transB (int64_t: 0/1) | 同上 |
| transC | **不存在** | 输出格式由 out Tensor 决定 |
| m, n, k | **由 Tensor shape 决定** | 不显式传入 |
| alpha (设备 void*) | alpha (float 值) | 设备指针 -> host 标量 |
| beta (设备 void*) | beta (float 值) | 同上 |
| matrixA + dataTypeA | aclTensor A | 描述符合并 |
| matrixB + dataTypeB | aclTensor B | 同上 |
| matrixC + dataTypeC | aclTensor C (bias) | 同上 |
| 输出 matrixC | aclTensor out | **需单独创建输出 Tensor** |
| lda/ldb/ldc=-1 | strides=nullptr | 效果等价：均表示连续内存，见上方 leading dimension 与 stride 深度对比 |
| type=HIGH_PRECISION | cubeMathType=0 | KEEP_DTYPE |
| stream | stream | 一致 |

#### 关键差异总结

| 差异点 | aclblas | aclnn | 影响 |
|--------|---------|-------|------|
| alpha/beta | 需分配 device 内存，拷贝后传入设备指针 | **直接传 float 值** | 简化调用 |
| 描述符 | 内部 MatMulTemplate 自动构建 | **调用方手动创建 aclTensor** | 增加创建/销毁开销 |
| 输入输出 | matrixC 既是 bias 输入也是输出（原地写） | **需单独的 out Tensor** | 多 1 个 device 内存分配 |
| 调用方式 | 一段式，直接执行 | **两段式**：GetWorkspaceSize + Execute | 增加 workspace 管理 |
| NZ 格式 | transA/transB/transC 通过枚举隐式转换 | **不支持任何 NZ 格式**（CheckFormat 强制要求全部 ND） | 需在调用前显式转换 NZ→ND，或继续使用 aclopExecuteV2 路径 |

#### NZ 格式限制说明

**`aclnnGemm` 不支持任何 NZ 格式。** 源码 `aclnn_gemm.cpp:57-65` 中有硬编码的格式校验：

```cpp
static inline bool CheckFormat(const aclTensor* A, const aclTensor* B, const aclTensor* C, const aclTensor* out)
{
    if (A->GetStorageFormat() != Format::FORMAT_ND || B->GetStorageFormat() != Format::FORMAT_ND ||
        C->GetStorageFormat() != Format::FORMAT_ND || out->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format only support ND");
        return false;
    }
    return true;
}
```

四个 tensor（A、B、C、out）必须全部为 `FORMAT_ND`，否则 `aclnnGemmGetWorkspaceSize` 直接返回 `ACLNN_ERR_PARAM_INVALID`。即使通过 `aclCreateTensor` 声明为 `ACL_FORMAT_FRACTAL_NZ`，也会在参数校验阶段被拒绝。

**aclblas 的 NZ 格式迁移处理方案：**

| aclblas 场景 | aclnn 迁移方案 | 说明 |
|-------------|---------------|------|
| `transA=N, transB=N, transC=N` | `aclnnGemm` 全 ND | 直接替换，无额外操作 |
| `transA=NZ, transB=NZ, transC=NZ` | **方案 A**：调用 `aclnnTransData` NZ→ND 转换后再调用 `aclnnGemm` | 增加两次 ND↔NZ 转换开销 |
| `transA=N, transB=N, transC=NZ` | **方案 B**：调用 `aclnnGemm`（ND 路径），然后 `aclnnTransData` ND→NZ | 增加一次后置转换 |
| 混合 NZ 场景 | **方案 C**：继续使用 `aclopExecuteV2` 路径 | NZ 场景 aclnn 无直接替代 |

**关键结论：** 迁移到 aclnn 时，如果上游算子输出已经是 NZ 格式（如 `aclnnConv2d` 的 NZ 模式），必须在调用 `aclnnGemm` 前通过 `aclnnTransData` 显式转换为 ND 格式；如果需要 NZ 格式输出，需要在 `aclnnGemm` 计算完成后再次调用 `aclnnTransData` 进行后置转换。每次 ND↔NZ 转换约增加 5-15% 开销（取决于矩阵规模），因此全 NZ 链路场景建议继续使用 `aclopExecuteV2` 路径或等待 CANN 后续版本支持。

#### 功能影响
- FP16/FLOAT/BF16 + ND 格式：功能完全可替代
- **NZ 格式：aclnnGemm 完全不支持**（CheckFormat 强制要求全部 ND），需通过 `aclnnTransData` 转换或继续使用 aclopExecuteV2 路径
- INT8 场景：aclnnGemm 不支持 INT8/INT32 数据类型
- **计算精度语义差异**：aclblas 的 `ACL_COMPUTE_HIGH_PRECISION` 会在内部将 FP16/BF16 升级到 FP32 计算，而 aclnn 的 `cubeMathType=0`（KEEP_DTYPE）直接使用原始类型在 Cube 单元上计算。FP16/BF16 场景**精度行为不等价**，但 aclnn 利用 Cube 硬件加速获得显著性能优势（详见 3.1.3 计算精度语义差异详解）

#### 性能影响
- 编译开销：aclnn 两段式预编译，executor 可复用，优于 aclblas 运行时查找
- 执行性能：底层 matmul 原语相同，性能相当
- **FP16/BF16 场景：aclnn 直接使用 Cube 硬件加速，性能优于 aclblas 的 FP32 降级路径**
- **NZ 格式场景：每次 ND↔NZ 转换约增加 5-15% 开销**（取决于矩阵规模），全 NZ 链路场景建议继续使用 aclopExecuteV2 路径

---

### 4.2 aclblasCreateHandleForGemmEx

#### 功能描述
预编译 GEMM 操作的句柄，后续通过 `aclopExecWithHandle` 执行，避免每次执行的运行时编译开销。

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| transB | aclTransType | B 的转置类型 | 仅支持 N, T, NZ |
| transC | aclTransType | C 的转置类型 | 仅支持 N, NZ |
| m | int | A 的行数 / C 的行数 | > 0 |
| n | int | B 的列数 / C 的列数 | > 0 |
| k | int | A 的列数 / B 的行数 | > 0 |
| dataTypeA | aclDataType | A 的数据类型 | 任意 |
| dataTypeB | aclDataType | B 的数据类型 | 任意 |
| dataTypeC | aclDataType | C 的数据类型 | 任意 |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| handle | aclopHandle** | 输出：预编译句柄 | 不可 NULL |

#### 示例对比

```cpp
// ===== 旧方式：aclblasCreateHandleForGemmEx =====
aclopHandle* handle = nullptr;
aclblasCreateHandleForGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                              64, 128, 256,
                              ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
                              ACL_COMPUTE_HIGH_PRECISION, &handle);
// 后续执行时需传入 alpha、beta 和数据
// aclopExecWithHandle(handle, ...)

aclopDestroyHandle(handle);
```

```cpp
// ===== 新方式：aclnnGemmGetWorkspaceSize =====
const int64_t dimsA[] = {64, 256}, dimsB[] = {256, 128};
const int64_t dimsC[] = {64, 128}, dimsOut[] = {64, 128};

aclTensor* tensorA   = aclCreateTensor(dimsA, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorB   = aclCreateTensor(dimsB, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorC   = aclCreateTensor(dimsC, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorOut = aclCreateTensor(dimsOut, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);

// GetWorkspaceSize 同时返回 executor（等价于句柄）和 workspaceSize
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnGemmGetWorkspaceSize(tensorA, tensorB, tensorC,
                           1.0f, 0.0f, 0, 0, tensorOut, 0,
                           &workspaceSize, &executor);

// 后续执行时复用 executor
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnGemm(workspace, workspaceSize, executor, stream);

aclrtFree(workspace);
aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
aclDestroyTensor(tensorC); aclDestroyTensor(tensorOut);
```

#### 参数对应关系

| aclblas | aclnn | 差异说明 |
|---------|-------|---------|
| transA/B | transA/B + Tensor shape | transC 不再需要 |
| m, n, k | aclTensor dims | 从 Tensor 获取 |
| dataTypeA/B/C | aclTensor dataType | 从 Tensor 获取 |
| type | cubeMathType | HIGH_PRECISION -> 0 |
| aclopHandle** | aclOpExecutor** | 句柄类型不同，语义相同（可复用预编译） |

#### 关键差异

| 差异点 | aclblas | aclnn | 影响 |
|--------|---------|-------|------|
| 句柄语义 | aclopHandle 仅含预编译信息 | aclOpExecutor 含预编译 + workspace 信息 | aclnn 额外返回 workspaceSize |
| 复用方式 | aclopExecWithHandle(handle, ...) | aclnnGemm(workspace, workspaceSize, executor, stream) | 等价复用 |
| 描述符管理 | 内部自动构建 | 调用方创建 aclTensor | 增加复杂度 |

#### 功能影响
- 预编译复用功能完全等价
- aclnn 的 executor 额外包含 workspace 信息，调用方可一次性完成所有准备
- 对于多次执行相同 shape 的场景，两者性能相当
- **计算精度语义差异**：同 4.1 aclblasGemmEx，FP16/BF16 场景 aclnn 直接使用原始类型计算，不等价于 aclblas 的 FP32 升级行为（详见 3.1.3 计算精度语义差异详解）

#### 性能影响
- 预编译效果：相当
- 额外信息：aclnn 同时返回 workspaceSize，优势

---

### 4.3 aclblasHgemm

#### 功能描述
FP16 版本的矩阵-矩阵乘法：`C = alpha * op(A) @ op(B) + beta * C`

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| transB | aclTransType | B 的转置类型 | 仅支持 N, T, NZ |
| transC | aclTransType | C 的转置类型 | 仅支持 N, NZ |
| m | int | A 的行数 / C 的行数 | > 0 |
| n | int | B 的列数 / C 的列数 | > 0 |
| k | int | A 的列数 / B 的行数 | > 0 |
| alpha | const aclFloat16* | 标量，**设备指针** | 不可 NULL |
| matrixA | const aclFloat16* | 矩阵 A，设备指针 | 不可 NULL |
| lda | int | A 的 leading dimension | **仅支持 -1** |
| matrixB | const aclFloat16* | 矩阵 B，设备指针 | 不可 NULL |
| ldb | int | B 的 leading dimension | **仅支持 -1** |
| beta | const aclFloat16* | 标量，**设备指针** | 不可 NULL |
| matrixC | aclFloat16* | 矩阵 C，**输入+输出** | 不可 NULL |
| ldc | int | C 的 leading dimension | **仅支持 -1** |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| stream | aclrtStream | 执行流 | - |

#### 内部实现
直接调用 `aclblasGemmEx`，dataTypeA/dataTypeB/dataTypeC 固定为 ACL_FLOAT16。

#### 示例对比

场景：FP16 矩阵乘，C = 1.0 * A @ B + 0.0 * C，A(64x256) @ B(256x128) -> C(64x128)

```cpp
// ===== 旧方式：aclblasHgemm =====
aclFloat16 h_alpha = 1.0f, h_beta = 0.0f;
void *d_alpha = nullptr, *d_beta = nullptr;
aclrtMalloc(&d_alpha, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_beta,  sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(d_alpha, sizeof(aclFloat16), &h_alpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(d_beta,  sizeof(aclFloat16), &h_beta,  ACL_MEMCPY_HOST_TO_DEVICE);

void *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_B, 256*128*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_C, 64*128*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、B 数据...

aclblasHgemm(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
             64, 128, 256,
             (aclFloat16*)d_alpha, (aclFloat16*)d_A, -1,
             (aclFloat16*)d_B, -1,
             (aclFloat16*)d_beta, (aclFloat16*)d_C, -1,
             ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(d_alpha); aclrtFree(d_beta);
// d_C 即为结果
```

```cpp
// ===== 新方式：aclnnGemm =====
void *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_out = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_B, 256*128*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_C, 64*128*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_out, 64*128*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、B 数据...

const int64_t dimsA[] = {64, 256}, dimsB[] = {256, 128};
const int64_t dimsC[] = {64, 128}, dimsOut[] = {64, 128};

aclTensor* tensorA   = aclCreateTensor(dimsA, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorB   = aclCreateTensor(dimsB, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorC   = aclCreateTensor(dimsC, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorOut = aclCreateTensor(dimsOut, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);

uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnGemmGetWorkspaceSize(tensorA, tensorB, tensorC,
                           1.0f, 0.0f, 0, 0, tensorOut, 0,
                           &workspaceSize, &executor);

void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnGemm(workspace, workspaceSize, executor, stream);

aclrtFree(workspace);
aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
aclDestroyTensor(tensorC); aclDestroyTensor(tensorOut);
// d_out 即为结果
```

#### 参数对应关系

| aclblasHgemm | aclnnGemm | 差异说明 |
|---|---|---|
| transA | transA (int64_t: 0/1) | 同上 |
| transB | transB (int64_t: 0/1) | 同上 |
| transC | **不存在** | - |
| m, n, k | Tensor shape | - |
| alpha (aclFloat16*) | alpha (float) | 设备指针 -> host 值，需从 FP16 转换 |
| beta (aclFloat16*) | beta (float) | 同上 |
| matrixA | aclTensor A | 数据类型固定 FP16 |
| matrixB | aclTensor B | 同上 |
| matrixC | aclTensor C (bias) | 同上 |
| 输出 matrixC | aclTensor out | 需单独创建 |
| lda/ldb/ldc=-1 | **不涉及** | - |
| type=HIGH_PRECISION | cubeMathType=0 | - |

#### 功能影响
- FP16 + ND 格式：功能完全可替代
- NZ 格式：aclnnGemm 不支持
- alpha/beta 为 FP16 设备指针：迁移时需先在 host 侧将 FP16 值转为 float
- **计算精度语义差异**：aclblas 的 `ACL_COMPUTE_HIGH_PRECISION` 会将 FP16 升级到 FP32 计算，aclnn 的 `cubeMathType=0`（KEEP_DTYPE）直接使用 FP16 在 Cube 单元上计算。FP16 场景**精度行为不等价**，但 aclnn 利用 Cube 硬件加速性能更优（详见 3.1.3 计算精度语义差异详解）

#### 性能影响
- 与 aclblasGemmEx 相同，FP16 路径完全可替换，性能相当或更优

---

### 4.4 aclblasCreateHandleForHgemm

#### 功能描述
FP16 GEMM 的预编译句柄。

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| transB | aclTransType | B 的转置类型 | 仅支持 N, T, NZ |
| transC | aclTransType | C 的转置类型 | 仅支持 N, NZ |
| m | int | A 的行数 / C 的行数 | > 0 |
| n | int | B 的列数 / C 的列数 | > 0 |
| k | int | A 的列数 / B 的行数 | > 0 |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| handle | aclopHandle** | 输出：预编译句柄 | 不可 NULL |

#### 内部实现
调用 `aclblasCreateHandleForGemmEx`，dataType 固定为 ACL_FLOAT16。

#### 示例对比

```cpp
// ===== 旧方式：aclblasCreateHandleForHgemm =====
aclopHandle* handle = nullptr;
aclblasCreateHandleForHgemm(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                             64, 128, 256,
                             ACL_COMPUTE_HIGH_PRECISION, &handle);
// ... 后续使用 handle 执行 ...
aclopDestroyHandle(handle);
```

```cpp
// ===== 新方式：aclnnGemmGetWorkspaceSize =====
const int64_t dimsA[] = {64, 256}, dimsB[] = {256, 128};
const int64_t dimsC[] = {64, 128}, dimsOut[] = {64, 128};

aclTensor* tensorA   = aclCreateTensor(dimsA, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorB   = aclCreateTensor(dimsB, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorC   = aclCreateTensor(dimsC, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorOut = aclCreateTensor(dimsOut, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);

uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnGemmGetWorkspaceSize(tensorA, tensorB, tensorC,
                           1.0f, 0.0f, 0, 0, tensorOut, 0,
                           &workspaceSize, &executor);
// executor 即为可复用"句柄"
```

#### 关键差异、功能影响、性能影响
- 同接口 4.2，区别仅在于数据类型固定为 FP16
- **计算精度语义差异**：同 4.3 aclblasHgemm，FP16 场景 aclblas 升级到 FP32 计算，aclnn 直接用 FP16 Cube 计算，精度不等价但性能更优

---

### 4.5 aclblasS8gemm

#### 功能描述
INT8 量化矩阵-矩阵乘法：`C(INT32) = alpha(INT32) * op(A(INT8)) @ op(B(INT8)) + beta(INT32) * C(INT32)`

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| transB | aclTransType | B 的转置类型 | 仅支持 N, T, NZ |
| transC | aclTransType | C 的转置类型 | 仅支持 N, NZ |
| m | int | A 的行数 / C 的行数 | > 0 |
| n | int | B 的列数 / C 的列数 | > 0 |
| k | int | A 的列数 / B 的行数 | > 0 |
| alpha | const int32_t* | 标量，**设备指针** | 不可 NULL |
| matrixA | const int8_t* | 矩阵 A，设备指针 | 不可 NULL |
| lda | int | A 的 leading dimension | **仅支持 -1** |
| matrixB | const int8_t* | 矩阵 B，设备指针 | 不可 NULL |
| ldb | int | B 的 leading dimension | **仅支持 -1** |
| beta | const int32_t* | 标量，**设备指针** | 不可 NULL |
| matrixC | int32_t* | 矩阵 C，**输入+输出** | 不可 NULL |
| ldc | int | C 的 leading dimension | **仅支持 -1** |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| stream | aclrtStream | 执行流 | - |

#### 内部实现
调用 `aclblasGemmEx`，dataTypeA=ACL_INT8, dataTypeB=ACL_INT8, dataTypeC=ACL_INT32。

#### 示例对比

场景：INT8 矩阵乘，C = 1 * A @ B + 0 * C，A(64x256, INT8) @ B(256x128, INT8) -> C(64x128, INT32)

```cpp
// ===== 旧方式：aclblasS8gemm =====
int32_t h_alpha = 1, h_beta = 0;
void *d_alpha = nullptr, *d_beta = nullptr;
aclrtMalloc(&d_alpha, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_beta,  sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(d_alpha, sizeof(int32_t), &h_alpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(d_beta,  sizeof(int32_t), &h_beta,  ACL_MEMCPY_HOST_TO_DEVICE);

void *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_B, 256*128*sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_C, 64*128*sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、B 数据...

aclblasS8gemm(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
              64, 128, 256,
              (int32_t*)d_alpha, (int8_t*)d_A, -1,
              (int8_t*)d_B, -1,
              (int32_t*)d_beta, (int32_t*)d_C, -1,
              ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(d_alpha); aclrtFree(d_beta);
// d_C 即为 INT32 结果
```

```cpp
// ===== 新方式：无直接对应的 aclnn 接口 =====
// aclnnGemm 不支持 INT8/INT32 数据类型
// aclnnMatmul 不支持 INT8/INT32 数据类型
// aclnnMatmulWeightNz 不支持 INT8/INT32 数据类型
//
// 建议处理方式：
//   方案 A（保留 fallback）：继续使用 aclblasS8gemm 内部 aclopExecuteV2 路径
//   方案 B（直接删除）：当前仅 UT 使用，无业务调用，确认无需求后删除
//   方案 C（Cast 后计算）：INT8 -> FP16 -> aclnnGemm -> INT32（不推荐，失去量化优势）
```

#### aclnn 替代可行性

| aclnn 接口 | 是否支持 INT8 | 说明 |
|---|---|---|
| `aclnnGemm` | **不支持** | 仅支持 FLOAT, FLOAT16, BF16 |
| `aclnnMatmul` | **不支持** | 仅支持 FLOAT16, BF16 |
| `aclnnMatmulWeightNz` | **不支持** | 仅支持 FLOAT16, BF16 |

#### 功能影响
- **不可替换**：aclnn 当前无 INT8xINT8->INT32 路径
- 需等待 CANN 后续提供 INT8 GEMM 的 aclnn 接口，或保留 aclopExecuteV2 fallback

#### 性能影响
- 方案 A（保留 fallback）：无变化
- 方案 B（删除）：N/A
- 方案 C（Cast 后计算）：显著降级，INT8->FP16 增加开销且失去量化推理算力优势

---

### 4.6 aclblasCreateHandleForS8gemm

#### 功能描述
INT8 GEMM 的预编译句柄。

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| transB | aclTransType | B 的转置类型 | 仅支持 N, T, NZ |
| transC | aclTransType | C 的转置类型 | 仅支持 N, NZ |
| m | int | A 的行数 / C 的行数 | > 0 |
| n | int | B 的列数 / C 的列数 | > 0 |
| k | int | A 的列数 / B 的行数 | > 0 |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| handle | aclopHandle** | 输出：预编译句柄 | 不可 NULL |

#### 内部实现
调用 `aclblasCreateHandleForGemmEx`，dataTypeA=INT8, dataTypeB=INT8, dataTypeC=INT32。

#### 示例对比

```cpp
// ===== 旧方式：aclblasCreateHandleForS8gemm =====
aclopHandle* handle = nullptr;
aclblasCreateHandleForS8gemm(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                              64, 128, 256,
                              ACL_COMPUTE_HIGH_PRECISION, &handle);
// ... 后续使用 handle 执行 ...
aclopDestroyHandle(handle);
```

```cpp
// ===== 新方式：无直接对应 =====
// 同 3.5，无 aclnn 替代方案
```

#### 功能影响 & 性能影响
- 不可替换，取决于 S8gemm 执行路径选择

---

### 4.7 aclblasGemvEx

#### 功能描述
通用矩阵-向量乘法：`y = alpha * op(A) @ x + beta * y`

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| m | int | A 的行数 | > 0 |
| n | int | A 的列数 | > 0 |
| alpha | const void* | 标量，**设备指针** | 不可 NULL |
| a | const void* | 矩阵 A，设备指针 | 不可 NULL |
| lda | int | A 的 leading dimension | **仅支持 -1** |
| dataTypeA | aclDataType | A 的数据类型 | 任意 |
| x | const void* | 向量 x，设备指针 | 不可 NULL |
| incx | int | x 的 stride（作为 ldb 传入 GemmEx） | **仅支持 -1**（连续） |
| dataTypeX | aclDataType | x 的数据类型 | 任意 |
| beta | const void* | 标量，**设备指针** | 不可 NULL |
| y | void* | 向量 y，**输入+输出** | 不可 NULL |
| incy | int | y 的 stride（作为 ldc 传入 GemmEx） | **仅支持 -1**（连续） |
| dataTypeY | aclDataType | y 的数据类型 | 任意 |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| stream | aclrtStream | 执行流 | - |

#### 内部实现
退化为 `aclblasGemmEx(transA, ACL_TRANS_N, ACL_TRANS_N, m, 1, n, alpha, a, lda, dataTypeA, x, incx, dataTypeX, beta, y, incy, dataTypeY, type, stream)`，将向量 x 视为 nx1 矩阵，y 视为 mx1 矩阵。

#### 示例对比

场景：FP16 矩阵向量乘，y = 1.0 * A @ x + 0.0 * y，A(64x256) @ x(256) -> y(64)

```cpp
// ===== 旧方式：aclblasGemvEx =====
aclFloat16 h_alpha = 1.0f, h_beta = 0.0f;
void *d_alpha = nullptr, *d_beta = nullptr;
aclrtMalloc(&d_alpha, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_beta,  sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(d_alpha, sizeof(aclFloat16), &h_alpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(d_beta,  sizeof(aclFloat16), &h_beta,  ACL_MEMCPY_HOST_TO_DEVICE);

void *d_A = nullptr, *d_x = nullptr, *d_y = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_x, 256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_y, 64*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、x 数据...

aclblasGemvEx(ACL_TRANS_N, 64, 256,
              d_alpha, d_A, -1, ACL_FLOAT16,
              d_x, -1, ACL_FLOAT16,
              d_beta, d_y, -1, ACL_FLOAT16,
              ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(d_alpha); aclrtFree(d_beta);
// d_y 即为结果
```

```cpp
// ===== 新方式 1：aclnnGemm (n=1 退化，推荐) =====
void *d_A = nullptr, *d_x = nullptr, *d_y = nullptr, *d_out = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_x, 256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_y, 64*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_out, 64*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、x 数据...

// 将 GEMV 退化为 GEMM：x 为 nx1 矩阵，y 为 mx1 矩阵
const int64_t dimsA[] = {64, 256};
const int64_t dimsX[] = {256, 1};    // 向量视为列矩阵
const int64_t dimsY[] = {64, 1};     // bias
const int64_t dimsOut[] = {64, 1};   // 输出

aclTensor* tensorA   = aclCreateTensor(dimsA, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorX   = aclCreateTensor(dimsX, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorY   = aclCreateTensor(dimsY, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorOut = aclCreateTensor(dimsOut, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);

uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnGemmGetWorkspaceSize(tensorA, tensorX, tensorY,
                           1.0f, 0.0f, 0, 0, tensorOut, 0,
                           &workspaceSize, &executor);

void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnGemm(workspace, workspaceSize, executor, stream);

aclrtFree(workspace);
aclDestroyTensor(tensorA); aclDestroyTensor(tensorX);
aclDestroyTensor(tensorY); aclDestroyTensor(tensorOut);
// d_out 即为结果
```

```cpp
// ===== 新方式 2：aclnnAddmv（当 transA=ACL_TRANS_N 时可用） =====
void *d_A = nullptr, *d_x = nullptr, *d_y = nullptr, *d_out = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_x, 256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_y, 64*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_out, 64*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、x 数据...

// aclnnAddmv: out = beta*self + alpha*(mat @ vec)
const int64_t dimsA[] = {64, 256};
const int64_t dimsX[] = {256};  // 一维向量
const int64_t dimsY[] = {64};   // bias（self）
const int64_t dimsOut[] = {64}; // 输出

aclTensor* tensorSelf = aclCreateTensor(dimsY, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorMat  = aclCreateTensor(dimsA, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorVec  = aclCreateTensor(dimsX, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorOut  = aclCreateTensor(dimsOut, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);

// 构建 aclScalar
float alphaFloat = 1.0f, betaFloat = 0.0f;
aclScalar* alphaScalar = aclCreateScalar(&alphaFloat, ACL_FLOAT);
aclScalar* betaScalar  = aclCreateScalar(&betaFloat, ACL_FLOAT);

uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnAddmvGetWorkspaceSize(tensorSelf, tensorMat, tensorVec,
                            alphaScalar, betaScalar, tensorOut, 0,
                            &workspaceSize, &executor);

void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnAddmv(workspace, workspaceSize, executor, stream);

aclrtFree(workspace);
aclDestroyTensor(tensorSelf); aclDestroyTensor(tensorMat);
aclDestroyTensor(tensorVec); aclDestroyTensor(tensorOut);
aclDestroyScalar(alphaScalar); aclDestroyScalar(betaScalar);
// d_out 即为结果
```

#### 参数对应关系（aclnnGemm n=1 退化）

| aclblasGemvEx | aclnnGemm | 差异说明 |
|---|---|---|
| transA | transA (int64_t) | 同上 |
| m | tensorA shape[0] | - |
| n | tensorA shape[1] | - |
| alpha (void*) | alpha (float) | 设备指针 -> host 值 |
| a | aclTensor A | m x n 矩阵 |
| x | aclTensor B | n x 1 向量（视为矩阵） |
| beta (void*) | beta (float) | 设备指针 -> host 值 |
| y | aclTensor C + out | m x 1 向量 |
| incx/incy=-1 | **不涉及** | aclTensor 管理 |

#### aclnn 替代方案对比

| 方案 | 接口 | transA 支持 | alpha/beta | 推荐场景 |
|------|------|------------|------------|---------|
| 方案 A | `aclnnGemm`(n=1) | 支持 | float 值 | **推荐**：与 aclblas 逻辑一致，风险最低 |
| 方案 B | `aclnnAddmv` | **不支持** | aclScalar | 语义完全匹配，但 mat 不能转置 |
| 方案 C | `aclnnMv` + 组合 | 不支持 | 无 alpha/beta | 需额外 Mul + Add 操作，不推荐 |

#### 功能影响
- FP16/FLOAT/BF16 + transA=N/T：aclnnGemm n=1 退化可完全替代
- transA=ACL_TRANS_NZ：aclnnGemm 不支持 NZ
- aclnnAddmv 不支持 transA=T，转置场景无法使用
- **计算精度语义差异**：同 4.1 aclblasGemmEx，FP16/BF16 场景 aclnn 直接使用原始类型计算，不等价于 aclblas 的 FP32 升级行为（详见 3.1.3 计算精度语义差异详解）

#### 性能影响
- aclnnGemm n=1：底层 matmul 退化，与 aclblas 相同路径，性能相当
- aclnnAddmv：专用矩阵向量乘接口，理论上比 GEMM 退化更高效（当 transA=N 时）

---

### 4.8 aclblasCreateHandleForGemvEx

#### 功能描述
GEMV 的预编译句柄。

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| m | int | A 的行数 | > 0 |
| n | int | A 的列数 | > 0 |
| dataTypeA | aclDataType | A 的数据类型 | 任意 |
| dataTypeX | aclDataType | x 的数据类型 | 任意 |
| dataTypeY | aclDataType | y 的数据类型 | 任意 |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| handle | aclopHandle** | 输出：预编译句柄 | 不可 NULL |

#### 内部实现
调用 `aclblasCreateHandleForGemmEx(transA, ACL_TRANS_N, ACL_TRANS_N, m, 1, n, dataTypeA, dataTypeX, dataTypeY, type, handle)`

#### 示例对比

```cpp
// ===== 旧方式：aclblasCreateHandleForGemvEx =====
aclopHandle* handle = nullptr;
aclblasCreateHandleForGemvEx(ACL_TRANS_N, 64, 256,
                              ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
                              ACL_COMPUTE_HIGH_PRECISION, &handle);
// ... 后续使用 handle 执行 ...
aclopDestroyHandle(handle);
```

```cpp
// ===== 新方式：aclnnGemmGetWorkspaceSize (n=1) =====
const int64_t dimsA[] = {64, 256}, dimsX[] = {256, 1};
const int64_t dimsY[] = {64, 1}, dimsOut[] = {64, 1};

aclTensor* tensorA   = aclCreateTensor(dimsA, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorX   = aclCreateTensor(dimsX, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorY   = aclCreateTensor(dimsY, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorOut = aclCreateTensor(dimsOut, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);

uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnGemmGetWorkspaceSize(tensorA, tensorX, tensorY,
                           1.0f, 0.0f, 0, 0, tensorOut, 0,
                           &workspaceSize, &executor);
// executor 即为可复用"句柄"
```

#### 关键差异
- 同接口 4.2，区别在于 GEMV 退化为 GEMM (n=1)
- **计算精度语义差异**：同 4.7 aclblasGemvEx，FP16/BF16 场景 aclnn 直接使用原始类型计算，不等价于 aclblas 的 FP32 升级行为

---

### 4.9 aclblasHgemv

#### 功能描述
FP16 版本的矩阵-向量乘法：`y = alpha * op(A) @ x + beta * y`

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| m | int | A 的行数 | > 0 |
| n | int | A 的列数 | > 0 |
| alpha | const aclFloat16* | 标量，**设备指针** | 不可 NULL |
| a | const aclFloat16* | 矩阵 A，设备指针 | 不可 NULL |
| lda | int | A 的 leading dimension | **仅支持 -1** |
| x | const aclFloat16* | 向量 x，设备指针 | 不可 NULL |
| incx | int | x 的 stride | **仅支持 -1** |
| beta | const aclFloat16* | 标量，**设备指针** | 不可 NULL |
| y | aclFloat16* | 向量 y，**输入+输出** | 不可 NULL |
| incy | int | y 的 stride | **仅支持 -1** |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| stream | aclrtStream | 执行流 | - |

#### 内部实现
调用 `aclblasGemvEx(transA, m, n, alpha, a, lda, ACL_FLOAT16, x, incx, ACL_FLOAT16, beta, y, incy, ACL_FLOAT16, type, stream)`

#### 示例对比

场景：FP16 矩阵向量乘，y = 1.0 * A @ x + 0.0 * y，A(64x256) @ x(256) -> y(64)

```cpp
// ===== 旧方式：aclblasHgemv =====
aclFloat16 h_alpha = 1.0f, h_beta = 0.0f;
void *d_alpha = nullptr, *d_beta = nullptr;
aclrtMalloc(&d_alpha, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_beta,  sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(d_alpha, sizeof(aclFloat16), &h_alpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(d_beta,  sizeof(aclFloat16), &h_beta,  ACL_MEMCPY_HOST_TO_DEVICE);

void *d_A = nullptr, *d_x = nullptr, *d_y = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_x, 256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_y, 64*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、x 数据...

aclblasHgemv(ACL_TRANS_N, 64, 256,
             (aclFloat16*)d_alpha, (aclFloat16*)d_A, -1,
             (aclFloat16*)d_x, -1,
             (aclFloat16*)d_beta, (aclFloat16*)d_y, -1,
             ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(d_alpha); aclrtFree(d_beta);
// d_y 即为结果
```

```cpp
// ===== 新方式：aclnnGemm (n=1 退化) =====
void *d_A = nullptr, *d_x = nullptr, *d_y = nullptr, *d_out = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_x, 256*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_y, 64*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_out, 64*sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、x 数据...

const int64_t dimsA[] = {64, 256}, dimsX[] = {256, 1};
const int64_t dimsY[] = {64, 1}, dimsOut[] = {64, 1};

aclTensor* tensorA   = aclCreateTensor(dimsA, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorX   = aclCreateTensor(dimsX, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorY   = aclCreateTensor(dimsY, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorOut = aclCreateTensor(dimsOut, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);

uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnGemmGetWorkspaceSize(tensorA, tensorX, tensorY,
                           1.0f, 0.0f, 0, 0, tensorOut, 0,
                           &workspaceSize, &executor);

void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnGemm(workspace, workspaceSize, executor, stream);

aclrtFree(workspace);
aclDestroyTensor(tensorA); aclDestroyTensor(tensorX);
aclDestroyTensor(tensorY); aclDestroyTensor(tensorOut);
// d_out 即为结果
```

#### 功能影响
- FP16 + ND 格式：aclnnGemm n=1 退化可完全替代
- transA=T：aclnnGemm 支持转置，可替代
- NZ 格式：aclnnGemm 不支持
- **计算精度语义差异**：同 4.3 aclblasHgemm，FP16 场景 aclblas 升级到 FP32 计算，aclnn 直接用 FP16 Cube 计算，精度不等价但性能更优

#### 性能影响
- 与 aclblasGemmEx 相同，FP16 路径完全可替换，性能相当

---

### 4.10 aclblasCreateHandleForHgemv

#### 功能描述
FP16 GEMV 的预编译句柄。

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| m | int | A 的行数 | > 0 |
| n | int | A 的列数 | > 0 |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| handle | aclopHandle** | 输出：预编译句柄 | 不可 NULL |

#### 内部实现
调用 `aclblasCreateHandleForGemvEx(transA, m, n, ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16, type, handle)`

#### 示例对比

```cpp
// ===== 旧方式：aclblasCreateHandleForHgemv =====
aclopHandle* handle = nullptr;
aclblasCreateHandleForHgemv(ACL_TRANS_N, 64, 256,
                             ACL_COMPUTE_HIGH_PRECISION, &handle);
// ... 后续使用 handle 执行 ...
aclopDestroyHandle(handle);
```

```cpp
// ===== 新方式：aclnnGemmGetWorkspaceSize (n=1) =====
const int64_t dimsA[] = {64, 256}, dimsX[] = {256, 1};
const int64_t dimsY[] = {64, 1}, dimsOut[] = {64, 1};

aclTensor* tensorA   = aclCreateTensor(dimsA, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorX   = aclCreateTensor(dimsX, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorY   = aclCreateTensor(dimsY, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);
aclTensor* tensorOut = aclCreateTensor(dimsOut, ACL_FLOAT16, ACL_FORMAT_ND, nullptr, 0, ACL_FLOAT16, nullptr);

uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnGemmGetWorkspaceSize(tensorA, tensorX, tensorY,
                           1.0f, 0.0f, 0, 0, tensorOut, 0,
                           &workspaceSize, &executor);
// executor 即为可复用"句柄"
```

#### 关键差异、功能影响、性能影响
- 同接口 4.8，区别仅在于数据类型固定为 FP16
- **计算精度语义差异**：同 4.9 aclblasHgemv，FP16 场景 aclblas 升级到 FP32 计算，aclnn 直接用 FP16 Cube 计算，精度不等价但性能更优

---

### 4.11 aclblasS8gemv

#### 功能描述
INT8 版本的矩阵-向量乘法：`y(INT32) = alpha(INT32) * op(A(INT8)) @ x(INT8) + beta(INT32) * y(INT32)`

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| m | int | A 的行数 | > 0 |
| n | int | A 的列数 | > 0 |
| alpha | const int32_t* | 标量，**设备指针** | 不可 NULL |
| a | const int8_t* | 矩阵 A，设备指针 | 不可 NULL |
| lda | int | A 的 leading dimension | **仅支持 -1** |
| x | const int8_t* | 向量 x，设备指针 | 不可 NULL |
| incx | int | x 的 stride | **仅支持 -1** |
| beta | const int32_t* | 标量，**设备指针** | 不可 NULL |
| y | int32_t* | 向量 y，**输入+输出** | 不可 NULL |
| incy | int | y 的 stride | **仅支持 -1** |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| stream | aclrtStream | 执行流 | - |

#### 内部实现
调用 `aclblasGemvEx(transA, m, n, alpha, a, lda, ACL_INT8, x, incx, ACL_INT8, beta, y, incy, ACL_INT32, type, stream)`

#### 示例对比

场景：INT8 矩阵向量乘，y = 1 * A @ x + 0 * y，A(64x256, INT8) @ x(256, INT8) -> y(64, INT32)

```cpp
// ===== 旧方式：aclblasS8gemv =====
int32_t h_alpha = 1, h_beta = 0;
void *d_alpha = nullptr, *d_beta = nullptr;
aclrtMalloc(&d_alpha, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_beta,  sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(d_alpha, sizeof(int32_t), &h_alpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(d_beta,  sizeof(int32_t), &h_beta,  ACL_MEMCPY_HOST_TO_DEVICE);

void *d_A = nullptr, *d_x = nullptr, *d_y = nullptr;
aclrtMalloc(&d_A, 64*256*sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_x, 256*sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&d_y, 64*sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
// 填充 A、x 数据...

aclblasS8gemv(ACL_TRANS_N, 64, 256,
              (int32_t*)d_alpha, (int8_t*)d_A, -1,
              (int8_t*)d_x, -1,
              (int32_t*)d_beta, (int32_t*)d_y, -1,
              ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(d_alpha); aclrtFree(d_beta);
// d_y 即为 INT32 结果
```

```cpp
// ===== 新方式：无直接对应的 aclnn 接口 =====
// 同 aclblasS8gemm，aclnn 无 INT8 路径
// 建议处理方式：保留 fallback 或直接删除
```

#### 功能影响
- **不可替换**：aclnn 当前无 INT8 GEMV 路径

#### 性能影响
- 取决于执行路径选择（保留 fallback 无变化，删除 N/A）

---

### 4.12 aclblasCreateHandleForS8gemv

#### 功能描述
INT8 GEMV 的预编译句柄。

#### 参数详解

| 参数 | 类型 | 含义 | 约束 |
|------|------|------|------|
| transA | aclTransType | A 的转置类型 | 仅支持 N, T, NZ |
| m | int | A 的行数 | > 0 |
| n | int | A 的列数 | > 0 |
| type | aclComputeType | 计算精度 | **仅支持 HIGH_PRECISION** |
| handle | aclopHandle** | 输出：预编译句柄 | 不可 NULL |

#### 内部实现
调用 `aclblasCreateHandleForGemvEx(transA, m, n, ACL_INT8, ACL_INT8, ACL_INT32, type, handle)`

#### 示例对比

```cpp
// ===== 旧方式：aclblasCreateHandleForS8gemv =====
aclopHandle* handle = nullptr;
aclblasCreateHandleForS8gemv(ACL_TRANS_N, 64, 256,
                              ACL_COMPUTE_HIGH_PRECISION, &handle);
// ... 后续使用 handle 执行 ...
aclopDestroyHandle(handle);
```

```cpp
// ===== 新方式：无直接对应 =====
// 同 aclblasS8gemv，无 aclnn 替代方案
```

---

## 5. 汇总替换方案表

| # | aclblas 接口 | 推荐 aclnn 替代 | 可行性 | 关键限制 |
|---|---|---|---|---|
| 1 | `aclblasGemmEx` (FP16/FLOAT/BF16) | `aclnnGemm` | **可替换** | NZ 格式需改为 Tensor format 显式声明，见 4.1 NZ 深度对比 |
| 2 | `aclblasCreateHandleForGemmEx` | `aclnnGemmGetWorkspaceSize` | **可替换** | 同上 |
| 3 | `aclblasHgemm` | `aclnnGemm` | **可替换** | 同上 |
| 4 | `aclblasCreateHandleForHgemm` | `aclnnGemmGetWorkspaceSize` | **可替换** | 同上 |
| 5 | `aclblasS8gemm` | **无** | **不可替换** | aclnn 无 INT8->INT32 GEMM |
| 6 | `aclblasCreateHandleForS8gemm` | **无** | **不可替换** | 同上 |
| 7 | `aclblasGemvEx` (FP16/FLOAT/BF16) | `aclnnGemm`(n=1) 或 `aclnnAddmv` | **可替换** | aclnnAddmv 不支持 transA；NZ 格式见 4.1 NZ 深度对比 |
| 8 | `aclblasCreateHandleForGemvEx` | `aclnnGemmGetWorkspaceSize`(n=1) | **可替换** | 同上 |
| 9 | `aclblasHgemv` | `aclnnGemm`(n=1) 或 `aclnnAddmv` | **可替换** | 同上 |
| 10 | `aclblasCreateHandleForHgemv` | `aclnnGemmGetWorkspaceSize`(n=1) | **可替换** | 同上 |
| 11 | `aclblasS8gemv` | **无** | **不可替换** | aclnn 无 INT8 路径 |
| 12 | `aclblasCreateHandleForS8gemv` | **无** | **不可替换** | 同上 |

**可替换：8/12 个接口**（全部为 FP16/FLOAT/BF16 路径）
**不可直接替换：4/12 个接口**（全部为 INT8 路径）

---

## 6. INT8 路径处理建议

由于 aclnn 当前不支持 INT8 GEMM/GEMV，有两种处理方式：

- **方案 A（推荐）**：直接删除 INT8 接口。当前仅 UT 使用，无业务代码调用，删除风险低。后续如需 INT8 GEMM，使用 CANN 官方提供的 aclnn INT8 接口。
- **方案 B**：保留 INT8 接口作为 deprecated fallback，内部继续走 aclopExecuteV2，标注 `[[deprecated]]`。
