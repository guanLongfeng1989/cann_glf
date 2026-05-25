# aclblas 替换方案 - ops-blas 分析讨论文档

## 背景

此前已完成 aclblas 组合算子替换方案设计（aclnnMatmul + aclnnMuls + aclnnAdd 四段式）。现发现 `aclnn/ops-blas` 模块提供了专门的 BLAS 接口，本文档分析 ops-blas 接口是否能够直接取代 aclblas。

## 方案对比总览

| 特性 | aclblas（旧） | aclblasLt（ops-blas） | aclnn 组合方案 |
|------|--------------|----------------------|---------------|
| **调用模式** | 单次调用 | 描述符驱动（单次执行） | 四段式调用 |
| **数据类型** | FP16/FP32/BF16/INT8 | FP16/FP32/INT8 | FP16/FP32/INT8 |
| **trans 处理** | ACL_TRANS_* 枚举 | MatmulDesc 属性 | stride/shape 交换 |
| **NZ 格式** | 支持 ACL_TRANS_NZ | 支持 | **不支持** |
| **存储顺序** | 列主序（默认） | 行主序/列主序 | 行主序 |
| **Epilogue** | 无 | RELU/GELU/BIAS/Sigmoid 等 | 无 |
| **alpha/beta** | device pointer（需 D2H） | host scalar | host scalar |
| **Scale 参数** | 无 | A/B/C/D Scale Pointer | 无 |
| **算法选择** | 无 | 启发式算法查询 | 无 |
| **中间缓冲区** | 无 | workspace（可选） | 3 个临时 buffer |
| **executor 缓存问题** | 无 | 无 | executor 缓存输入 C |
| **复杂度** | 低 | 中（描述符配置） | 高（4 步调用） |

**结论**：**aclblasLt 方案优于 aclnn 组合方案**，推荐作为首选替换方案。

---

## 依赖说明

### aclblas 依赖（旧接口）

```cpp
// 头文件
#include "acl/ops/acl_cblas.h"

// 动态库
libacl_cblas.so
```

### ops-blas aclblasLt 依赖

```cpp
// 头文件
#include "ops-blas/include/cann_ops_blasLt.h"       // aclblasLtMatmul
#include "ops-blas/include/cann_ops_blas_common.h"  // aclblasStatus_t, aclblasOperation_t

// 动态库
libops_blas.so
```

### aclnn 组合方案依赖（备选）

```cpp
// 头文件
#include "aclnn/op_api/aclnn_matmul.h"
#include "aclnn/math/aclnn_mul.h"
#include "aclnn/math/aclnn_add.h"
#include "aclnn/aclnn_base.h"

// 动态库
libaclnn_op_infer.so
libaclnn_math.so
libaclnn_base.so
```

---

## 1. aclblasLtMatmul 取代 aclblasGemmEx

### 信息表

| 项目 | aclblas | aclblasLt | aclnn 组合方案 |
|------|---------|-----------|---------------|
| **接口名称** | aclblasGemmEx | aclblasLtMatmul | aclnnMatmul + aclnnMuls + aclnnAdd |
| **数据类型** | FP16 / FP32 / BF16 | FP16 / FP32 / INT8 | FP16 / FP32 / BF16 |
| **公式** | C = alpha × op(A) × op(B) + beta × C | D = alpha × op(A) × op(B) + beta × C | 四步：Matmul → Muls → Muls → Add |
| **trans 处理** | ACL_TRANS_N/T/NZ | MatmulDesc.transA/transB 属性 | stride/shape 交换 |
| **NZ 格式** | 支持 ACL_TRANS_NZ | 支持（MatrixLayout.order） | **不支持**，需 TransData |
| **存储顺序** | 列主序 | 行主序/列主序可选 | 行主序（默认） |
| **alpha/beta** | device pointer | host scalar | host scalar |
| **Epilogue** | 无 | RELU/GELU/BIAS 等 | 无 |
| **算法选择** | 无 | 启发式算法查询 | 无 |
| **中间缓冲区** | 无 | workspace（可选） | 3 个临时 buffer |
| **约束** | - | 描述符配置复杂 | 仅 ND 格式，executor 缓存问题 |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 128, k = 512;
float hAlpha = 1.0f, hBeta = 0.5f;

// alpha/beta 需分配设备内存并拷贝
void *dAlpha = nullptr, *dBeta = nullptr;
aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dBeta, sizeof(float), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

// 矩阵内存分配
void *dA = nullptr, *dB = nullptr, *dC = nullptr;
aclrtMalloc(&dA, m * k * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dB, k * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dC, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

// ========== 单次调用执行 ==========
aclError ret = aclblasGemmEx(
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    m, n, k,
    dAlpha, dA, m, ACL_FLOAT16,
    dB, k, ACL_FLOAT16,
    dBeta, dC, m, ACL_FLOAT16,
    ACL_COMPUTE_HIGH_PRECISION, stream);

// ========== 资源释放 ==========
aclrtFree(dAlpha);
aclrtFree(dBeta);
```

#### aclblasLt 新接口

```cpp
#include "ops-blas/include/cann_ops_blasLt.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 128, k = 512;
float hAlpha = 1.0f, hBeta = 0.5f;
aclDataType dtype = ACL_FLOAT16;

// 矩阵内存分配（列主序）
void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr;
aclrtMalloc(&dA, m * k * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dB, k * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dC, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dD, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

// ========== 创建 Handle ==========
aclblasLtHandle_t handle;
aclblasLtCreate(&handle);

// ========== 创建 MatrixLayout ==========
aclblasLtMatrixLayout_t Adesc, Bdesc, Cdesc, Ddesc;
aclblasLtMatrixLayoutCreate(&Adesc, dtype, m, k, m);  // 列主序：rows=m, cols=k, ld=m
aclblasLtMatrixLayoutCreate(&Bdesc, dtype, k, n, k);  // 列主序：rows=k, cols=n, ld=k
aclblasLtMatrixLayoutCreate(&Cdesc, dtype, m, n, m);  // 列主序：rows=m, cols=n, ld=m
aclblasLtMatrixLayoutCreate(&Ddesc, dtype, m, n, m);

// 设置存储顺序（列主序）
int32_t order = ACLBLASLT_ORDER_COL;
aclblasLtMatrixLayoutSetAttribute(Adesc, ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
aclblasLtMatrixLayoutSetAttribute(Bdesc, ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
aclblasLtMatrixLayoutSetAttribute(Cdesc, ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
aclblasLtMatrixLayoutSetAttribute(Ddesc, ACLBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));

// ========== 创建 MatmulDesc ==========
aclblasLtMatmulDesc_t matmulDesc;
aclblasLtMatmulDescCreate(&matmulDesc, ACLBLAS_COMPUTE_32F, ACL_FLOAT);

// 设置转置属性（不转置）
int32_t transN = ACLBLAS_OP_N;
aclblasLtMatmulDescSetAttribute(matmulDesc, ACLBLASLT_MATMUL_DESC_TRANSA, &transN, sizeof(transN));
aclblasLtMatmulDescSetAttribute(matmulDesc, ACLBLASLT_MATMUL_DESC_TRANSB, &transN, sizeof(transN));

// ========== 创建 Preference ==========
aclblasLtMatmulPreference_t pref;
aclblasLtMatmulPreferenceCreate(&pref);
size_t maxWorkspace = 32 * 1024 * 1024;
aclblasLtMatmulPreferenceSetAttribute(pref, ACLBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                      &maxWorkspace, sizeof(maxWorkspace));

// ========== 查询启发式算法 ==========
aclblasLtMatmulHeuristicResult_t heuristicResult;
int returnAlgoCount = 0;
aclblasLtMatmulAlgoGetHeuristic(handle, matmulDesc, Adesc, Bdesc, Cdesc, Ddesc,
                                pref, 1, &heuristicResult, &returnAlgoCount);

// ========== 分配 Workspace ==========
void *workspace = nullptr;
size_t workspaceSize = heuristicResult.workspaceSize;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

// ========== 执行 Matmul ==========
aclblasLtMatmul(handle, matmulDesc,
                &hAlpha, dA, Adesc,
                dB, Bdesc,
                &hBeta, dC, Cdesc,
                dD, Ddesc,
                &heuristicResult.algo,
                workspace, workspaceSize,
                stream);

// ========== 资源释放 ==========
aclrtFree(workspace);
aclblasLtMatmulPreferenceDestroy(pref);
aclblasLtMatmulDescDestroy(matmulDesc);
aclblasLtMatrixLayoutDestroy(Adesc);
aclblasLtMatrixLayoutDestroy(Bdesc);
aclblasLtMatrixLayoutDestroy(Cdesc);
aclblasLtMatrixLayoutDestroy(Ddesc);
aclblasLtDestroy(handle);
```

### 替换方案详情

#### alpha/beta 映射

| aclblas | aclblasLt |
|---------|-----------|
| `void* dAlpha`（device pointer） | `const void* alpha`（host scalar pointer） |
| `void* dBeta`（device pointer） | `const void* beta`（host scalar pointer） |
| 需 `aclrtMalloc + aclrtMemcpy` | 直接传入 `&hAlpha`, `&hBeta` |

**优势**：aclblasLt 的 alpha/beta 直接为 host scalar，无需 D2H 拷贝。

#### trans 处理

| aclblas | aclblasLt |
|---------|-----------|
| `aclblasOperation transA`（枚举参数） | `MatmulDesc.transA` 属性 |
| ACL_TRANS_N / ACL_TRANS_T / ACL_TRANS_NZ | ACLBLAS_OP_N / ACLBLAS_OP_T / ACLBLAS_OP_C |

**NZ 格式支持**：aclblasLt 通过 MatrixLayout 的 order 属性支持 NZ 格式。

#### 存储顺序

| aclblas | aclblasLt |
|---------|-----------|
| 默认列主序 | `ACLBLASLT_ORDER_COL` / `ACLBLASLT_ORDER_ROW` |

**兼容性**：aclblasLt 支持列主序，与 aclblas 默认行为一致。

#### INT8 支持

| aclblas | aclblasLt |
|---------|-----------|
| aclblasS8gemm | computeType = ACLBLAS_COMPUTE_32I |
| scale 参数通过专用接口 | A_SCALE/B_SCALE/C_SCALE/D_SCALE Pointer |

**代码示例（INT8）**：

```cpp
aclblasLtMatrixLayoutCreate(&Adesc, ACL_INT8, m, k, m);
aclblasLtMatrixLayoutCreate(&Bdesc, ACL_INT8, k, n, k);
aclblasLtMatrixLayoutCreate(&Cdesc, ACL_INT32, m, n, m);  // INT8 → INT32
aclblasLtMatrixLayoutCreate(&Ddesc, ACL_INT32, m, n, m);

aclblasLtMatmulDescCreate(&matmulDesc, ACLBLAS_COMPUTE_32I, ACL_FLOAT);

// 设置 Scale Pointer（量化参数）
void* aScale = nullptr;  // 设备内存，存放 scale 值
aclblasLtMatmulDescSetAttribute(matmulDesc, ACLBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                &aScale, sizeof(aScale));
```

### 待 SE 确认项

| # | 问题 | 重要性 |
|---|------|--------|
| 1 | aclblasLt 是否支持 BF16？当前代码仅见 FP16/FP32/INT8 | 高 |
| 2 | NZ 格式的具体设置方式？MatrixLayout.order 是否等同于 ACL_TRANS_NZ？ | 高 |
| 3 | INT8 Scale Pointer 的数据类型和内存布局？per-tensor 还是 per-channel？ | 高 |
| 4 | aclblasLt 与 aclnnMatmul 性能对比？是否有基准测试数据？ | 中 |

---

## 2. aclblasLtMatmul 取代 aclblasHgemm

### 信息表

| 项目 | aclblas | aclblasLt |
|------|---------|-----------|
| **接口名称** | aclblasHgemm | aclblasLtMatmul |
| **数据类型** | FP16 专用 | FP16（ACL_FLOAT16） |
| **公式** | C = alpha × op(A) × op(B) + beta × C | D = alpha × op(A) × op(B) + beta × C |
| **trans 处理** | ACL_TRANS_N/T | MatmulDesc.transA/transB |
| **alpha/beta** | device pointer（half*） | host scalar（void*，指向 half） |
| **computeType** | ACL_COMPUTE_HIGH_PRECISION | ACLBLAS_COMPUTE_16F / ACLBLAS_COMPUTE_32F |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

aclFloat16 hAlpha = 1.0f;
aclFloat16 hBeta = 0.5f;
void *dAlpha = nullptr, *dBeta = nullptr;
aclrtMalloc(&dAlpha, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAlpha, sizeof(aclFloat16), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);

aclblasHgemm(ACL_TRANS_N, ACL_TRANS_N, m, n, k,
             reinterpret_cast<aclFloat16*>(dAlpha), dA, m, dB, k,
             reinterpret_cast<aclFloat16*>(dBeta), dC, m, stream);
```

#### aclblasLt 新接口

```cpp
#include "ops-blas/include/cann_ops_blasLt.h"

aclFloat16 hAlpha = 1.0f;
aclFloat16 hBeta = 0.5f;

aclblasLtMatrixLayoutCreate(&Adesc, ACL_FLOAT16, m, k, m);
aclblasLtMatrixLayoutCreate(&Bdesc, ACL_FLOAT16, k, n, k);
aclblasLtMatrixLayoutCreate(&Cdesc, ACL_FLOAT16, m, n, m);
aclblasLtMatrixLayoutCreate(&Ddesc, ACL_FLOAT16, m, n, m);

aclblasLtMatmulDescCreate(&matmulDesc, ACLBLAS_COMPUTE_16F, ACL_FLOAT16);

aclblasLtMatmul(handle, matmulDesc,
                &hAlpha, dA, Adesc, dB, Bdesc,
                &hBeta, dC, Cdesc, dD, Ddesc,
                nullptr,  // algo=null 时内部自动选择
                nullptr, 0, stream);
```

### 替换方案详情

**computeType 选择**：
- `ACLBLAS_COMPUTE_16F`：FP16 精度计算
- `ACLBLAS_COMPUTE_32F`：FP32 精度累加（对应 aclblas 的 ACL_COMPUTE_HIGH_PRECISION）

**无待确认项**：aclblasHgemm 的功能完全被 aclblasLt 覆盖。

---

## 3. aclblasLtMatmul 取代 aclblasS8gemm

### 信息表

| 项目 | aclblas | aclblasLt |
|------|---------|-----------|
| **接口名称** | aclblasS8gemm | aclblasLtMatmul |
| **数据类型** | INT8 输入 → INT32 输出 | INT8 输入 → INT32 输出 |
| **公式** | C = alpha × A × B + beta × C | D = alpha × A × B + beta × C |
| **scale 参数** | 无专用 scale 接口 | A_SCALE/B_SCALE/C_SCALE Pointer |
| **computeType** | ACL_COMPUTE_HIGH_PRECISION | ACLBLAS_COMPUTE_32I |
| **trans 处理** | ACL_TRANS_N/T | MatmulDesc.transA/transB |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

int32_t hAlpha = 1, hBeta = 0;
void *dAlpha = nullptr, *dBeta = nullptr;
aclrtMalloc(&dAlpha, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAlpha, sizeof(int32_t), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);

aclblasS8gemm(ACL_TRANS_N, ACL_TRANS_N, m, n, k,
              reinterpret_cast<int32_t*>(dAlpha), dA, m, dB, k,
              reinterpret_cast<int32_t*>(dBeta), dC, m, stream);
```

#### aclblasLt 新接口

```cpp
#include "ops-blas/include/cann_ops_blasLt.h"

aclblasLtMatrixLayoutCreate(&Adesc, ACL_INT8, m, k, m);
aclblasLtMatrixLayoutCreate(&Bdesc, ACL_INT8, k, n, k);
aclblasLtMatrixLayoutCreate(&Cdesc, ACL_INT32, m, n, m);  // INT8 × INT8 → INT32
aclblasLtMatrixLayoutCreate(&Ddesc, ACL_INT32, m, n, m);

aclblasLtMatmulDescCreate(&matmulDesc, ACLBLAS_COMPUTE_32I, ACL_FLOAT);

// Scale 参数（量化 scale）
float hScaleA = 1.0f, hScaleB = 1.0f;
void *dScaleA = nullptr, *dScaleB = nullptr;
aclrtMalloc(&dScaleA, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dScaleA, sizeof(float), &hScaleA, ACL_MEMCPY_HOST_TO_DEVICE);

aclblasLtMatmulDescSetAttribute(matmulDesc, ACLBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                &dScaleA, sizeof(dScaleA));
aclblasLtMatmulDescSetAttribute(matmulDesc, ACLBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                &dScaleB, sizeof(dScaleB));

int32_t hAlpha = 1, hBeta = 0;
aclblasLtMatmul(handle, matmulDesc,
                &hAlpha, dA, Adesc, dB, Bdesc,
                &hBeta, dC, Cdesc, dD, Ddesc,
                nullptr, nullptr, 0, stream);
```

### 待 SE 确认项

| # | 问题 | 重要性 |
|---|------|--------|
| 1 | A_SCALE/B_SCALE Pointer 的数据布局？per-tensor（scalar）还是 per-channel（vector）？ | 高 |
| 2 | INT8 量化时 scaleType 应设置为何值？ACL_FLOAT 还是其他？ | 高 |
| 3 | C/D 矩阵数据类型是否必须为 INT32？是否支持其他输出类型？ | 中 |

---

## 4. aclblasLtMatmul 取代 GEMV 类接口

### 信息表

| 项目 | aclblasGemvEx | aclblasLtMatmul |
|------|---------------|-----------------|
| **接口名称** | aclblasGemvEx | aclblasLtMatmul |
| **操作类型** | 矩阵-向量乘法 | 矩阵-矩阵乘法 |
| **公式** | y = alpha × op(A) × x + beta × y | D = alpha × A × B + beta × C |
| **向量处理** | A 为矩阵，x/y 为向量 | B/C/D 为矩阵（向量需扩展为矩阵） |

### GEMV 到 GEMM 的转换

GEMV 本质上是 GEMM 的特例：向量 x 扩展为 n×1 矩阵，向量 y 扩展为 m×1 矩阵。

```cpp
// aclblasGemvEx: y = alpha × op(A) × x + beta × y
// A: m×k 矩阵, x: k 向量, y: m 向量

// aclblasLt: D = alpha × A × B + beta × C
// A: m×k 矩阵, B: k×1 矩阵（x 扩展）, C: m×1 矩阵（y 扩展）
```

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

aclblasGemvEx(ACL_TRANS_N, m, k,
              dAlpha, dA, m, ACL_FLOAT16,  // A: m×k 矩阵
              dx, 1, ACL_FLOAT16,           // x: k 向量，incx=1
              dBeta, dy, 1, ACL_FLOAT16,    // y: m 向量，incy=1
              ACL_COMPUTE_HIGH_PRECISION, stream);
```

#### aclblasLt 新接口

```cpp
#include "ops-blas/include/cann_ops_blasLt.h"

// 向量扩展为矩阵
// x: k 向量 → B: k×1 矩阵
// y: m 向量 → C: m×1 矩阵

aclblasLtMatrixLayoutCreate(&Adesc, ACL_FLOAT16, m, k, m);
aclblasLtMatrixLayoutCreate(&Bdesc, ACL_FLOAT16, k, 1, k);  // k×1 矩阵
aclblasLtMatrixLayoutCreate(&Cdesc, ACL_FLOAT16, m, 1, m);  // m×1 矩阵
aclblasLtMatrixLayoutCreate(&Ddesc, ACL_FLOAT16, m, 1, m);

aclblasLtMatmulDescCreate(&matmulDesc, ACLBLAS_COMPUTE_32F, ACL_FLOAT);

aclblasLtMatmul(handle, matmulDesc,
                &hAlpha, dA, Adesc, dx, Bdesc,  // dx 直接作为 B 矩阵内存
                &hBeta, dy, Cdesc, dy, Ddesc,   // dy 作为 C 和 D（原地写）
                nullptr, nullptr, 0, stream);
```

### 替换方案详情

**向量到矩阵的转换**：
- `x` (k 向量) → `B` (k×1 矩阵)，ld=k
- `y` (m 向量) → `C` (m×1 矩阵)，ld=m
- 原地写：`C == D`，内存指针相同

**incx/incy 处理**：
- aclblas 支持 incx/incy 步长
- aclblasLt 不直接支持步长，需通过 stride 属性设置（如果支持）

### 待 SE 确认项

| # | 问题 | 重要性 |
|---|------|--------|
| 1 | aclblasLt 是否支持 stride（步长）属性？如何处理 incx/incy？ | 高 |
| 2 | 向量原地写（C == D）是否支持？是否有内存重叠限制？ | 中 |

---

## 5. Handle 系列接口替换

### 信息表

| 项目 | aclblasCreateHandleFor* | aclblasLt |
|------|-------------------------|-----------|
| **接口名称** | aclblasCreateHandleForGemmEx 等 | aclblasLtCreate + MatmulDesc |
| **Handle 作用** | 预创建执行器，复用编译结果 | 描述符驱动，无执行器复用 |
| **性能优化** | 避免重复编译开销 | 算法缓存机制 |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

aclblasHandle handle;
aclblasCreateHandleForGemmEx(&handle, ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                             m, n, k, ACL_FLOAT16, ACL_COMPUTE_HIGH_PRECISION);

// 多次复用 handle
for (int i = 0; i < 100; i++) {
    aclblasGemmEx(..., handle, stream);  // handle 包含编译结果
}
aclblasDestroyHandle(handle);
```

#### aclblasLt 新接口

```cpp
#include "ops-blas/include/cann_ops_blasLt.h"

aclblasLtHandle_t handle;
aclblasLtCreate(&handle);

aclblasLtMatmulDesc_t matmulDesc;
aclblasLtMatrixLayout_t Adesc, Bdesc, Cdesc, Ddesc;
// 创建描述符（一次性）

aclblasLtMatmulAlgoGetHeuristic(handle, matmulDesc, Adesc, Bdesc, Cdesc, Ddesc,
                                pref, 1, &heuristicResult, &returnAlgoCount);

// 多次复用算法
for (int i = 0; i < 100; i++) {
    aclblasLtMatmul(handle, matmulDesc, ...,
                    &heuristicResult.algo,  // 复用算法描述
                    workspace, workspaceSize, stream);
}

aclblasLtDestroy(handle);
```

### 替换方案详情

**Handle 复用机制对比**：

| aclblas | aclblasLt |
|---------|-----------|
| Handle 预编译，复用 kernel 选择 | 算法缓存，复用 algo + workspace |
| CreateHandle 参数固定 m/n/k/dtype | MatmulDesc + MatrixLayout 参数化 |
| 每次调用传入数据指针 | 每次调用传入数据指针 + algo |

**性能对比**：
- aclblas：CreateHandle 耗时约 440ms（GetWorkspaceSize）
- aclblasLt：无预编译开销，启发式查询轻量

### 待 SE 确认项

| # | 问题 | 重要性 |
|---|------|--------|
| 1 | aclblasLt 的算法缓存机制是否支持跨调用复用？ | 中 |
| 2 | aclblasLt 与 aclblas Handle 的性能对比数据？ | 中 |

---

## 6. aclblasCgemm vs aclblasCgemm（ops-blas）

### 信息表

| 项目 | aclblas（旧）Cgemm | ops-blas aclblasCgemm |
|------|--------------------|----------------------|
| **接口名称** | aclblasCgemm | aclblasCgemm |
| **数据类型** | Complex<float> | Complex<float> |
| **公式** | C = alpha × op(A) × op(B) + beta × C | C = alpha × op(A) × op(B) + beta × C |
| **trans 支持** | N/T/C | N/T/C |
| **alpha/beta** | Complex<float> | Complex<float> |
| **实现方式** | aclopExecuteV2 | 8 次实矩阵乘法（实部/虚部分解） |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

std::complex<float> alpha(1.0f, 0.0f);
std::complex<float> beta(0.5f, 0.0f);

aclblasCgemm(ACL_TRANS_N, ACL_TRANS_N, m, n, k,
             alpha, dA, m, dB, k, beta, dC, m, stream);
```

#### ops-blas aclblasCgemm（新接口）

```cpp
#include "ops-blas/include/cann_ops_blas.h"

std::complex<float> alpha(1.0f, 0.0f);
std::complex<float> beta(0.5f, 0.0f);

aclblasHandle handle;
aclblasCreate(&handle);

aclblasCgemm(handle, ACL_TRANS_N, ACL_TRANS_N, m, n, k,
             alpha, dA, m, dB, k, beta, dC, m);

aclblasDestroy(handle);
```

### 替换方案详情

**实现差异**：
- ops-blas 的 `aclblasCgemm` 内部将复数矩阵分解为实部/虚部
- 执行 8 次 `ascblasSmatmul`（实矩阵乘法）
- 需分配额外的实部/虚部缓冲区

**接口签名差异**：
- aclblas：无 handle 参数，直接传入 stream
- ops-blas：需创建 `aclblasHandle`，handle 内含 stream

**无待确认项**：ops-blas aclblasCgemm 接口功能完整覆盖 aclblas。

---

## 方案推荐

### 推荐：aclblasLt 方案

**理由**：
1. **单次调用**：避免 aclnn 组合方案的 4 段式调用复杂性
2. **NZ 格式支持**：aclblasLt 支持，aclnn 组合方案不支持
3. **alpha/beta 直接 host scalar**：无需 D2H 拷贝
4. **Epilogue 后处理**：支持 RELU/GELU/BIAS 等，扩展性强
5. **算法选择机制**：启发式算法查询，性能可调优
6. **Scale 参数支持**：INT8 量化场景的专用参数

### 备选：aclnn 组合方案

**适用场景**：
- aclblasLt 不支持的 BF16 dtype（需确认）
- ops-blas 库不可用时的降级方案

### 不推荐：ops-blas aclblasCgemm

**理由**：
- 仅适用于复数矩阵乘法，不覆盖其他 aclblas 接口
- 内部实现为 8 次实矩阵乘法，性能可能不如专用接口

---

## 总结

| aclblas 接口 | 推荐 ops-blas 替换方案 | 备选方案 |
|-------------|----------------------|---------|
| aclblasGemmEx | aclblasLtMatmul | aclnn 组合方案 |
| aclblasHgemm | aclblasLtMatmul | aclnn 组合方案 |
| aclblasS8gemm | aclblasLtMatmul | aclnn 组合方案 |
| aclblasGemvEx | aclblasLtMatmul（向量扩展） | aclnn 组合方案 |
| aclblasHgemv | aclblasLtMatmul（向量扩展） | aclnn 组合方案 |
| aclblasS8gemv | aclblasLtMatmul（向量扩展） | aclnn 组合方案 |
| CreateHandleFor* | aclblasLtCreate + MatmulDesc | - |
| aclblasCgemm | ops-blas aclblasCgemm | - |

**关键待确认项汇总**：
1. aclblasLt 是否支持 BF16
2. NZ 格式设置方式（MatrixLayout.order vs ACL_TRANS_NZ）
3. INT8 Scale Pointer 数据布局
4. stride/incx/incy 支持
5. 性能对比数据