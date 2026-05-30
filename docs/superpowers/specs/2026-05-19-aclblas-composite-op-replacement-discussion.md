# aclblas 组合算子替换方案

## 依赖说明

### aclblas 依赖

```cpp
// 头文件
#include "acl/ops/acl_cblas.h"

// 动态库
libacl_cblas.so
```

### aclnn 组合方案依赖

```cpp
// 头文件（CANN 9.1.0 实测路径）
#include "aclnnop/aclnn_matmul.h"           // aclnnMatmul
#include "aclnnop/aclnn_quant_matmul_v5.h"  // aclnnQuantMatmulV5
#include "aclnnop/aclnn_mul.h"              // aclnnMuls
#include "aclnnop/aclnn_add.h"              // aclnnAdd
// aclTensor, aclScalar, aclDataType, aclFormat 等通过 acl/acl.h 和 aclnn/acl_meta.h 引入

// 动态库（CMakeLists.txt 实测链接）
ascendcl                  // ACL 运行时（aclrtMalloc/aclrtMemcpy/aclrtFree 等）
acl_cblas                 // aclblas 旧接口（对比测试用）
acl_op_executor           // aclnn 执行框架（aclOpExecutor, aclnnStatus 等）
nnopbase                  // NN 算子基础库
opapi                     // 算子 API 层
opapi_nn                  // NN 算子 API 实现
```

---

## 1. aclblasGemmEx

### 信息表

| 项目 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| **接口名称** | aclblasGemmEx | aclnnMatmul + aclnnMuls + aclnnAdd |
| **数据类型** | FP16 / FP32 / BF16 | FP16 / FP32 / BF16 |
| **公式** | C = alpha × op(A) × op(B) + beta × C | 四步：Matmul → Muls(alpha) → Muls(beta) → Add |
| **trans 处理** | ACL_TRANS_* 枚举 | stride交换 |
| **NZ 格式** | 支持 ACL_TRANS_NZ | 需 TransData NZ→ND 转换 |
| **兼容性** | 单次调用，内部内存管理 | 四段式，需 alpha/beta=平凡值时可跳过 Muls/Add |
| **约束** | 支持多种 dtype | 仅 FORMAT_ND，transpose 需 host 侧 pre-transpose |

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
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,    // transA, transB, transC
    m, n, k,                                   // 矩阵维度
    dAlpha, dA, -1, ACL_FLOAT16,               // alpha, A, lda, dtypeA
    dB, -1, ACL_FLOAT16,                       // B, ldb, dtypeB
    dBeta, dC, -1, ACL_FLOAT16,                // beta, C, ldc, dtypeC
    ACL_COMPUTE_HIGH_PRECISION, stream);

// ========== 资源释放 ==========
aclrtFree(dAlpha);
aclrtFree(dBeta);
```

#### aclnn 组合方案新接口（已验证 — "Plan-first" 模式）

```cpp
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 128, k = 512;
float hAlpha = 1.0f, hBeta = 0.5f;
aclDataType dtype = ACL_FLOAT16;

// 矩阵内存分配（仅需输入C + 输出，无需中间缓冲区）
void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dOut = nullptr;
aclrtMalloc(&dA, m * k * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dB, k * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dC, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dOut, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

// Tensor 描述符（经过 pre-transpose 后，A 始终为 {out_dim, inner_dim}）
int64_t shapeA[] = {m, tc.k};     // pre-transpose 后 A 形状
int64_t shapeB[] = {tc.k, n};
int64_t shapeOut[] = {m, n};

aclTensor *tensorA = aclCreateTensor(shapeA, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
aclTensor *tensorB = aclCreateTensor(shapeB, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeB, 2, dB);
aclTensor *tensorC = aclCreateTensor(shapeOut, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dC);
aclTensor *tensorOut = aclCreateTensor(shapeOut, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dOut);

// alpha/beta 使用 host float aclScalar
aclScalar *sAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
aclScalar *sBeta  = aclCreateScalar(&hBeta, ACL_FLOAT);
float oneVal = 1.0f;
aclScalar *sOne = aclCreateScalar(&oneVal, ACL_FLOAT);

bool hasAlpha = (hAlpha != 1.0f);
bool hasBeta  = (hBeta != 0.0f);

// ========== Phase 1: GetWorkspaceSize for ALL ops BEFORE any execution ==========
aclOpExecutor *execMatmul = nullptr, *execMuls = nullptr;
aclOpExecutor *execMulsBeta = nullptr, *execAdd = nullptr;
uint64_t wsMatmul = 0, wsMuls = 0, wsMulsBeta = 0, wsAdd = 0;

aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &wsMatmul, &execMatmul);

if (hasAlpha) {
    aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorOut, &wsMuls, &execMuls);
}
if (hasBeta) {
    aclnnMulsGetWorkspaceSize(tensorC, sBeta, tensorC, &wsMulsBeta, &execMulsBeta);
    aclnnAddGetWorkspaceSize(tensorOut, tensorC, sOne, tensorOut, &wsAdd, &execAdd);
}

// ========== Phase 2: Execute with shared workspace ==========
void *workspace = nullptr;
uint64_t maxWs = wsMatmul;
if (wsMuls > maxWs) maxWs = wsMuls;
if (wsMulsBeta > maxWs) maxWs = wsMulsBeta;
if (wsAdd > maxWs) maxWs = wsAdd;
if (maxWs > 0) aclrtMalloc(&workspace, maxWs, ACL_MEM_MALLOC_HUGE_FIRST);

aclnnMatmul(workspace, wsMatmul, execMatmul, stream);

if (execMuls)     aclnnMuls(workspace, wsMuls, execMuls, stream);
if (execMulsBeta) aclnnMuls(workspace, wsMulsBeta, execMulsBeta, stream);
if (execAdd)      aclnnAdd(workspace, wsAdd, execAdd, stream);

aclrtSynchronizeStream(stream);

// ========== 资源释放 ==========
if (execMatmul)     aclDestroyAclOpExecutor(execMatmul);
if (execMuls)       aclDestroyAclOpExecutor(execMuls);
if (execMulsBeta)   aclDestroyAclOpExecutor(execMulsBeta);
if (execAdd)        aclDestroyAclOpExecutor(execAdd);

aclDestroyTensor(tensorA);
aclDestroyTensor(tensorB);
aclDestroyTensor(tensorC);
aclDestroyTensor(tensorOut);

aclDestroyScalar(sAlpha);
aclDestroyScalar(sBeta);
aclDestroyScalar(sOne);

if (workspace) aclrtFree(workspace);
aclrtFree(dA); aclrtFree(dB); aclrtFree(dC); aclrtFree(dOut);
```

#### 原地计算支持（tensorOut == tensorC）

默认流水线（Matmul → Muls(α) → Muls(β) → Add）**不支持 beta != 0 时的原地计算**，因为 Matmul 会先覆写 C 缓冲区，导致后续 Muls(β) 无法读取原始 C 值。

**解决方案：调整执行顺序**，先做 `beta * C`（此时 C 仍为原始值），再用临时缓冲区计算 `A * B`，最后累加回 C。

```cpp
// 原地计算（C 同时作为输入和输出），beta != 0 场景
// 流水线: InplaceMuls(β*C) → Matmul(A*B→temp) → InplaceMuls(α*temp) → InplaceAdd(C+temp→C)
// 无需单独的 dOut，仅需 dA + dB + dC + dTemp 四个缓冲区

void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dTemp = nullptr;
aclrtMalloc(&dA, m * k * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dB, k * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dC, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);  // C = 输入 + 输出
aclrtMalloc(&dTemp, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

aclTensor *tensorA    = aclCreateTensor(shapeA, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
aclTensor *tensorB    = aclCreateTensor(shapeB, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeB, 2, dB);
aclTensor *tensorC    = aclCreateTensor(shapeOut, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dC);
aclTensor *tensorTemp = aclCreateTensor(shapeOut, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dTemp);

aclScalar *sAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
aclScalar *sBeta  = aclCreateScalar(&hBeta, ACL_FLOAT);
float oneVal = 1.0f;
aclScalar *sOne = aclCreateScalar(&oneVal, ACL_FLOAT);

bool hasAlpha = (hAlpha != 1.0f);
bool hasBeta  = (hBeta != 0.0f);

// ========== Phase 1: GetWorkspaceSize for ALL ops ==========
aclOpExecutor *execBetaMuls = nullptr, *execMatmul = nullptr;
aclOpExecutor *execAlphaMuls = nullptr, *execAdd = nullptr;
uint64_t wsBetaMuls = 0, wsMatmul = 0, wsAlphaMuls = 0, wsAdd = 0;

if (hasBeta)
    aclnnInplaceMulsGetWorkspaceSize(tensorC, sBeta, &wsBetaMuls, &execBetaMuls);  // β*C FIRST

aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorTemp, 0, &wsMatmul, &execMatmul);  // A*B→temp

if (hasAlpha)
    aclnnInplaceMulsGetWorkspaceSize(tensorTemp, sAlpha, &wsAlphaMuls, &execAlphaMuls);  // α*temp

aclnnInplaceAddGetWorkspaceSize(tensorC, tensorTemp, sOne, &wsAdd, &execAdd);  // C+temp→C

// ========== Phase 2: Execute ==========
void *workspace = nullptr;
uint64_t maxWs = wsBetaMuls;
if (wsMatmul > maxWs) maxWs = wsMatmul;
if (wsAlphaMuls > maxWs) maxWs = wsAlphaMuls;
if (wsAdd > maxWs) maxWs = wsAdd;
if (maxWs > 0) aclrtMalloc(&workspace, maxWs, ACL_MEM_MALLOC_HUGE_FIRST);

// 关键：Muls(beta*C) 必须在 Matmul 之前执行
if (execBetaMuls)   aclnnInplaceMuls(workspace, wsBetaMuls, execBetaMuls, stream);
aclnnMatmul(workspace, wsMatmul, execMatmul, stream);
if (execAlphaMuls)  aclnnInplaceMuls(workspace, wsAlphaMuls, execAlphaMuls, stream);
aclnnInplaceAdd(workspace, wsAdd, execAdd, stream);
aclrtSynchronizeStream(stream);

// 结果在 dC 中
```

> **beta = 0 优化路径**：无需 dTemp，直接 `Matmul(A*B→C)` 写入 C，再 `InplaceMuls(C, α)` 原地乘 alpha，零额外缓冲区。

### 替换方案详情

#### alpha/beta 映射
- **aclblas**: 设备指针，需 `aclrtMalloc` + `aclrtMemcpy` H2D 拷贝
- **aclnn**: host `aclScalar`，直接传值，无需设备内存分配
- **动态值场景**: 若 alpha/beta 为设备侧动态计算值，需 D2H 拷贝读取 host 值（同步操作）

#### trans 处理
- **核心限制**：aclnnMatmul 不支持 transA/transB 参数，必须在 host 侧 pre-transpose
- **pre-transpose 模式**：在 Setup 阶段将矩阵转置后上传到 device
  ```cpp
  // transA=T 时，host 侧转置 A{m,k} -> A{k,m}，上传后 tensor shape={k,m}
  // transB=T 时，host 侧转置 B{k,n} -> B{n,k}，上传后 tensor shape={n,k}
  // 调用 aclnnMatmul 时不再需要 trans 参数
  ```
- **ACL_TRANS_N**: 直接上传，shape={rows, cols}
- **ACL_TRANS_T**: 先转置再上传，shape={cols, rows}
- **ACL_TRANS_NZ**: 需 `aclnnTransData` NZ→ND 转换

#### NZ 格式处理
- aclnnMatmul 仅支持 `FORMAT_ND`
- NZ 场景需 `aclnnTransData` 转换：NZ→ND → 组合方案 → ND→NZ

#### 约束条件
- aclnnMatmul 仅支持 FP16/FP32/BF16，不支持 INT8
- 仅支持 `FORMAT_ND` 格式
- `cubeMathType=0`（KEEP_DTYPE）
- alpha/beta 为平凡值（1.0/0.0）时可跳过对应 op 调用

#### 差异项汇总
| 维度 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| 执行模型 | 单段式（1次调用） | 2~4步（Matmul + 可选Muls/Add） |
| 内存管理 | 内部管理 | 调用方管理（输入C + 输出缓冲区） |
| alpha/beta | 设备指针 | host scalar |
| trans 参数 | ACL_TRANS_* 枚举 | host 侧 pre-transpose |
| workspace | 内部处理 | 调用方管理（共享单 workspace） |


---

## 2. aclblasHgemm

### 信息表

| 项目 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| **接口名称** | aclblasHgemm | aclnnMatmul + aclnnMuls + aclnnAdd |
| **数据类型** | FP16（固定） | FP16（固定） |
| **公式** | C = alpha × op(A) × op(B) + beta × C | 四步：Matmul → Muls(alpha) → Muls(beta) → Add |
| **alpha/beta** | aclFloat16 设备指针，需 H2D 拷贝 | host float aclScalar，直接传值 |
| **trans 处理** | ACL_TRANS_* 枚举 | stride/shape 交换 |
| **NZ 格式** | 支持 ACL_TRANS_NZ | 需 TransData NZ→ND 转换 |
| **兼容性** | aclblasGemmEx 的 FP16 特化 | 同 aclblasGemmEx 方案，dtype 固定 ACL_FLOAT16 |
| **约束** | FP16 专用 | 同 aclblasGemmEx |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 128, k = 512;
aclFloat16 hAlpha = aclFloat16(1.0f);
aclFloat16 hBeta = aclFloat16(0.5f);

// alpha/beta 设备指针
void *dAlpha = nullptr, *dBeta = nullptr;
aclrtMalloc(&dAlpha, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAlpha, sizeof(aclFloat16), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMalloc(&dBeta, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dBeta, sizeof(aclFloat16), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

// ========== 调用执行 ==========
aclError ret = aclblasHgemm(
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    m, n, k,
    (aclFloat16*)dAlpha, dA, -1,
    dB, -1,
    (aclFloat16*)dBeta, dC, -1,
    ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(dAlpha);
aclrtFree(dBeta);
```

#### aclnn 组合方案新接口（已验证 — "Plan-first" 模式）

```cpp
// aclblasHgemm 是 aclblasGemmEx 的 FP16 特化版本
// 组合方案代码同 aclblasGemmEx，仅 dtype 固定为 ACL_FLOAT16
// 使用 "Plan-first" 模式，详见第 1 节 GEMM 代码

aclDataType dtype = ACL_FLOAT16;  // 固定 FP16

// alpha/beta 直接使用 host float（无需 FP16 设备指针）
float hAlpha = 1.0f;
aclScalar *sAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
```

### 替换方案详情

- **alpha/beta 映射**: aclFloat16 设备指针 → host float aclScalar
- **trans/NZ/兼容性/约束**: 同 aclblasGemmEx
- **差异项**: 与 aclblasGemmEx 相同，无需单独特化接口

---

## 3. aclblasS8gemm

### 信息表

| 项目 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| **接口名称** | aclblasS8gemm | aclnnQuantMatmulV5 + aclnnMuls + aclnnAdd |
| **数据类型** | INT8 × INT8 → INT32 | INT8 输入 → INT32 输出 |
| **公式** | C = alpha × A × B + beta × C | 四步：QuantMatmulV5 → Muls(INT32) → Muls(INT32) → Add |
| **alpha/beta** | INT32 设备指针 | host INT32 aclScalar |
| **trans 处理** | ACL_TRANS_* 枚举 | bool transposeX1/transposeX2 参数直接传入 |
| **NZ 格式** | 支持 ACL_TRANS_NZ | 需 TransData，INT8 block=32 |
| **兼容性** | aclopExecuteV2("GEMM") | 新增 scale/offset/groupSize 参数 |
| **约束** | INT8 专用 | **x2Scale 必填（FLOAT32=[1], value=1.0）**，无量化场景其他 scale 传 nullptr |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 128, k = 512;
int32_t hAlpha = 1, hBeta = 0;

// alpha/beta 设备指针
void *dAlpha = nullptr, *dBeta = nullptr;
aclrtMalloc(&dAlpha, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAlpha, sizeof(int32_t), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMalloc(&dBeta, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dBeta, sizeof(int32_t), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

// INT8 输入，INT32 输出
int8_t *dA = nullptr, *dB = nullptr;
int32_t *dC = nullptr;
aclrtMalloc(&dA, m * k * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dB, k * n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dC, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

// ========== 调用执行 ==========
aclError ret = aclblasS8gemm(
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    m, n, k,
    (int32_t*)dAlpha, (int8_t*)dA, -1,
    (int8_t*)dB, -1,
    (int32_t*)dBeta, (int32_t*)dC, -1,
    ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(dAlpha);
aclrtFree(dBeta);
```

#### aclnn 组合方案新接口（已验证 — "Plan-first" 模式）

```cpp
#include "aclnnop/aclnn_quant_matmul_v5.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 128, k = 512;
int32_t hAlpha = 1, hBeta = 0;

int8_t *dA = nullptr, *dB = nullptr;
int32_t *dC = nullptr, *dOut = nullptr;
aclrtMalloc(&dA, m * k * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dB, k * n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dC, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dOut, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

// Tensor 描述符
int64_t shapeA[] = {m, k};
int64_t shapeB[] = {k, n};
int64_t shapeOut[] = {m, n};

aclTensor *tensorA = aclCreateTensor(shapeA, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
aclTensor *tensorB = aclCreateTensor(shapeB, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeB, 2, dB);
aclTensor *tensorC = aclCreateTensor(shapeOut, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dC);
aclTensor *tensorOut = aclCreateTensor(shapeOut, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dOut);

// x2Scale 必填（FLOAT32=[1], value=1.0）
float scaleVal = 1.0f;
void *dX2Scale = nullptr;
aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
int64_t scaleShape[] = {1};
aclTensor *x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scaleShape, 1, dX2Scale);

bool hasAlpha = (hAlpha != 1);
bool hasBeta  = (hBeta != 0);

aclScalar *sAlpha = aclCreateScalar(&hAlpha, ACL_INT32);
aclScalar *sBeta  = aclCreateScalar(&hBeta, ACL_INT32);
int32_t oneVal = 1;
aclScalar *sOne = aclCreateScalar(&oneVal, ACL_INT32);

// ========== Phase 1: GetWorkspaceSize for ALL ops ==========
aclOpExecutor *execQuant = nullptr, *execMuls = nullptr;
aclOpExecutor *execMulsBeta = nullptr, *execAdd = nullptr;
uint64_t wsQuant = 0, wsMuls = 0, wsMulsBeta = 0, wsAdd = 0;

aclnnQuantMatmulV5GetWorkspaceSize(
    tensorA, tensorB,
    nullptr, x2Scale, nullptr,     // x2Scale 必须非空
    nullptr, nullptr, nullptr,     // offset 全 nullptr
    nullptr,                       // bias nullptr
    false, false,                  // transposeX1, transposeX2
    0,                             // groupSize
    tensorOut,
    &wsQuant, &execQuant);

if (hasAlpha)
    aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorOut, &wsMuls, &execMuls);
if (hasBeta) {
    aclnnMulsGetWorkspaceSize(tensorC, sBeta, tensorC, &wsMulsBeta, &execMulsBeta);
    aclnnAddGetWorkspaceSize(tensorOut, tensorC, sOne, tensorOut, &wsAdd, &execAdd);
}

// ========== Phase 2: Execute ==========
void *workspace = nullptr;
uint64_t maxWs = wsQuant;
if (wsMuls > maxWs) maxWs = wsMuls;
if (wsMulsBeta > maxWs) maxWs = wsMulsBeta;
if (wsAdd > maxWs) maxWs = wsAdd;
if (maxWs > 0) aclrtMalloc(&workspace, maxWs, ACL_MEM_MALLOC_HUGE_FIRST);

aclnnQuantMatmulV5(workspace, wsQuant, execQuant, stream);
if (execMuls)     aclnnMuls(workspace, wsMuls, execMuls, stream);
if (execMulsBeta) aclnnMuls(workspace, wsMulsBeta, execMulsBeta, stream);
if (execAdd)      aclnnAdd(workspace, wsAdd, execAdd, stream);

aclrtSynchronizeStream(stream);

// ========== 资源释放 ==========
// !!! CANN 9.1.0 workaround: 跳过 aclDestroyAclOpExecutor 和 aclrtFree
// 设备内存由 aclrtResetDevice 统一回收
aclDestroyTensor(tensorA);
aclDestroyTensor(tensorB);
aclDestroyTensor(tensorC);
aclDestroyTensor(tensorOut);
aclDestroyTensor(x2Scale);
aclDestroyScalar(sAlpha);
aclDestroyScalar(sBeta);
aclDestroyScalar(sOne);
```

### 替换方案详情

#### alpha/beta 映射
- **aclblas**: INT32 设备指针
- **aclnn**: host INT32 `aclScalar`
- aclnnMuls 支持 INT32 类型

#### trans 处理
- **aclnnQuantMatmulV5 直接支持 `transposeX1/transposeX2` bool 参数**
- 无需 stride/shape 交换
- 直接传入 `true/false`

#### NZ 格式处理
- INT8 场景 block 参数 = 32
- 需 `aclnnTransData` 转换

#### 约束条件
- 仅 INT8 输入 × INT8
- 输出 INT32
- **x2Scale 是必填参数**（文档标注"不支持空Tensor"），纯 INT8->INT32 场景传入 FLOAT32=[1], value=1.0 即可（不参与计算）
- `transposeX` 为 bool 参数

#### 差异项汇总
| 维度 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| 核心算子 | aclopExecuteV2("GEMM") | aclnnQuantMatmulV5 |
| trans 参数 | ACL_TRANS_* 枚举 | bool transposeX1/X2 |
| 新增参数 | 无 | scale/offset/groupSize |
| bias 处理 | 通过 C 输入 | tensorBias 或组合 Add |

### 待确认事项

1. ~~scale 参数如何配置（无量化场景）？~~ **已验证**：纯 INT8->INT32 场景 x2Scale 必填（FLOAT32=[1], value=1.0），其他 scale/offset 为 nullptr，groupSize=0
2. ~~transposeX bool 参数语义确认~~ **已验证**：`false` = 不转置，`true` = 转置，与 ACL_TRANS_T 对应 true
3. ~~executor 清理 segfault~~ **已验证 workaround**：INT8 测试跳过 `aclDestroyAclOpExecutor` 和 `aclrtFree`，设备内存由 `aclrtResetDevice` 回收
4. aclnnQuantMatmulV5 INT8 性能是否优于 aclblas？

---

## 4. aclblasGemvEx

### 信息表

| 项目 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| **接口名称** | aclblasGemvEx | aclnnMatmul(n=1) + aclnnMuls + aclnnAdd |
| **数据类型** | FP16 / FP32 / BF16 | FP16 / FP32 / BF16 |
| **公式** | y = alpha × op(A) × x + beta × y | 四步：Matmul → Muls → Muls → Add |
| **alpha/beta** | 设备指针，需 H2D 拷贝 | host aclScalar，直接传值 |
| **trans 处理** | ACL_TRANS_* 枚举 | transA=T 时 shape 变化（A{n,m}，x{m}，y{n}） |
| **NZ 格式** | 支持 ACL_TRANS_NZ | 需 TransData NZ→ND 转换 |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 512;
float hAlpha = 1.0f, hBeta = 0.5f;

// alpha/beta 设备指针
void *dAlpha = nullptr, *dBeta = nullptr;
aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dBeta, sizeof(float), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

// 矩阵 A(m×n)，向量 x(n)，向量 y(m)
void *dA = nullptr, *dX = nullptr, *dY = nullptr;
aclrtMalloc(&dA, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dX, n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dY, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

// ========== 调用执行 ==========
aclError ret = aclblasGemvEx(
    ACL_TRANS_N, m, n,
    dAlpha, dA, -1, ACL_FLOAT16,       // alpha, A, lda, dtypeA
    dX, 1, ACL_FLOAT16,                // x, incx, dtypeX
    dBeta, dY, 1, ACL_FLOAT16,         // beta, y, incy, dtypeY
    ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(dAlpha);
aclrtFree(dBeta);
```

#### aclnn 组合方案新接口（已验证 — "Plan-first" 模式）

```cpp
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 512;
float hAlpha = 1.0f, hBeta = 0.5f;
aclDataType dtype = ACL_FLOAT16;

void *dA = nullptr, *dX = nullptr, *dY = nullptr, *dOut = nullptr;
aclrtMalloc(&dA, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dX, n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dY, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dOut, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

// ========== 关键：向量 unsqueeze 为列矩阵 ==========
// x: {n} → {n, 1}   （列矩阵）
// y: {m} → {m, 1}   （列矩阵）
int64_t shapeA[2] = {m, n};          // pre-transpose 后 A 形状
int64_t shapeX[2] = {n, 1};          // unsqueeze: 向量→列矩阵
int64_t shapeY[2] = {m, 1};          // unsqueeze
int64_t shapeOut[2] = {m, 1};

aclTensor *tensorA   = aclCreateTensor(shapeA, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
aclTensor *tensorX   = aclCreateTensor(shapeX, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeX, 2, dX);
aclTensor *tensorY   = aclCreateTensor(shapeY, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeY, 2, dY);
aclTensor *tensorOut = aclCreateTensor(shapeOut, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dOut);

bool hasAlpha = (hAlpha != 1.0f);
bool hasBeta  = (hBeta != 0.0f);

aclScalar *sAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
aclScalar *sBeta  = aclCreateScalar(&hBeta, ACL_FLOAT);
float oneVal = 1.0f;
aclScalar *sOne = aclCreateScalar(&oneVal, ACL_FLOAT);

// ========== Phase 1: GetWorkspaceSize for ALL ops ==========
aclOpExecutor *execMatmul = nullptr, *execMuls = nullptr;
aclOpExecutor *execMulsBeta = nullptr, *execAdd = nullptr;
uint64_t wsMatmul = 0, wsMuls = 0, wsMulsBeta = 0, wsAdd = 0;

aclnnMatmulGetWorkspaceSize(tensorA, tensorX, tensorOut, 0, &wsMatmul, &execMatmul);
if (hasAlpha)
    aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorOut, &wsMuls, &execMuls);
if (hasBeta) {
    aclnnMulsGetWorkspaceSize(tensorY, sBeta, tensorY, &wsMulsBeta, &execMulsBeta);
    aclnnAddGetWorkspaceSize(tensorOut, tensorY, sOne, tensorOut, &wsAdd, &execAdd);
}

// ========== Phase 2: Execute ==========
void *workspace = nullptr;
uint64_t maxWs = wsMatmul;
if (wsMuls > maxWs) maxWs = wsMuls;
if (wsMulsBeta > maxWs) maxWs = wsMulsBeta;
if (wsAdd > maxWs) maxWs = wsAdd;
if (maxWs > 0) aclrtMalloc(&workspace, maxWs, ACL_MEM_MALLOC_HUGE_FIRST);

aclnnMatmul(workspace, wsMatmul, execMatmul, stream);
if (execMuls)     aclnnMuls(workspace, wsMuls, execMuls, stream);
if (execMulsBeta) aclnnMuls(workspace, wsMulsBeta, execMulsBeta, stream);
if (execAdd)      aclnnAdd(workspace, wsAdd, execAdd, stream);

aclrtSynchronizeStream(stream);

// 输出 shape={m,1}, 结果在 dOut 中
// 可视需要 squeeze 回 {m} 向量

// ========== 资源释放 ==========
if (execMatmul)     aclDestroyAclOpExecutor(execMatmul);
if (execMuls)       aclDestroyAclOpExecutor(execMuls);
if (execMulsBeta)   aclDestroyAclOpExecutor(execMulsBeta);
if (execAdd)        aclDestroyAclOpExecutor(execAdd);

aclDestroyTensor(tensorA);
aclDestroyTensor(tensorX);
aclDestroyTensor(tensorY);
aclDestroyTensor(tensorOut);

aclDestroyScalar(sAlpha);
aclDestroyScalar(sBeta);
aclDestroyScalar(sOne);

if (workspace) aclrtFree(workspace);
aclrtFree(dA); aclrtFree(dX); aclrtFree(dY); aclrtFree(dOut);
```

### 替换方案详情

#### alpha/beta 映射
同 aclblasGemmEx

#### trans 处理
- **ACL_TRANS_T**: shape 变化
  - transA=N: A{m,n}, x{n}, y{m}
  - transA=T: A原{m,n}, 使用 A^T{n,m}, x{m}, y{n}

#### NZ 格式处理
同 aclblasGemmEx

#### 向量处理（GEMV 特有）
- **x 从 {n} unsqueeze 为列矩阵 {n,1}**
- **y 视为 {m,1} 列矩阵**
- **输出可 squeeze 回向量 {m}**

#### 兼容性分析
- 对外签名不变
- **incx/incy 仅支持连续（值为1）**
- 非连续需先 `Contiguous` 转换

#### 约束条件
- incx/incy 不支持非连续
- 仅支持连续 Tensor
- 向量需 unsqueeze 维度变换

#### 差异项汇总
| 维度 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| 执行模型 | 单段式 | 四段式 |
| 维度处理 | 1D 向量 | 2D 列矩阵（unsqueeze） |
| incx/incy | 支持（但仅支持1/-1） | 不支持，仅连续 Tensor |

### 待确认事项

1. incx 非连续（如 -1）如何处理？
2. unsqueeze 维度变换性能开销？
3. transA=T 时 shape 映射正确性？
4. GEMV vs GEMM(n=1) 性能对比？

---

## 5. aclblasHgemv

### 信息表

| 项目 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| **接口名称** | aclblasHgemv | aclnnMatmul(n=1) + aclnnMuls + aclnnAdd |
| **数据类型** | FP16（固定） | FP16（固定） |
| **公式** | y = alpha × op(A) × x + beta × y | 四步：Matmul → Muls → Muls → Add |
| **alpha/beta** | aclFloat16 设备指针 | host float aclScalar |
| **trans 处理** | ACL_TRANS_* 枚举 | stride/shape 交换 |
| **NZ 格式** | 支持 ACL_TRANS_NZ | 需 TransData NZ→ND 转换 |
| **向量处理** | 1D 向量，FP16 专用 | 2D 列矩阵 unsqueeze，dtype 固定 ACL_FLOAT16 |
| **兼容性** | aclblasGemvEx 的 FP16 特化 | 同 aclblasGemvEx 方案 |
| **约束** | FP16 专用向量 | 同 aclblasGemvEx（incx/incy 仅连续） |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

// FP16 固定版本
aclFloat16 hAlpha = aclFloat16(1.0f);
aclFloat16 hBeta = aclFloat16(0.5f);

void *dAlpha, *dBeta;
aclrtMalloc(&dAlpha, sizeof(aclFloat16), ...);
aclrtMemcpy(dAlpha, sizeof(aclFloat16), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMalloc(&dBeta, sizeof(aclFloat16), ...);
aclrtMemcpy(dBeta, sizeof(aclFloat16), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

aclError ret = aclblasHgemv(
    ACL_TRANS_N, m, n,
    (aclFloat16*)dAlpha, dA, -1,
    dX, 1,
    (aclFloat16*)dBeta, dY, 1,
    ACL_COMPUTE_HIGH_PRECISION, stream);
```

#### aclnn 组合方案新接口（已验证 — "Plan-first" 模式）

```cpp
// aclblasHgemv 是 aclblasGemvEx 的 FP16 特化版本
// 组合方案代码同 aclblasGemvEx，仅 dtype 固定为 ACL_FLOAT16
// 详见第 4 节 GEMV 代码

aclDataType dtype = ACL_FLOAT16;  // 固定 FP16
int64_t shapeX[2] = {n, 1};       // unsqueeze 向量→列矩阵

// alpha/beta 直接用 host float（无需 FP16 设备指针）
float hAlpha = 1.0f;
aclScalar *sAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
```

### 替换方案详情

- **alpha/beta 映射**: aclFloat16 设备指针 → host float aclScalar
- **其余**: 同 aclblasGemvEx

### 待确认事项

无特殊事项

---

## 6. aclblasS8gemv

### 信息表

| 项目 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| **接口名称** | aclblasS8gemv | aclnnQuantMatmulV5(n=1) + aclnnMuls + aclnnAdd |
| **数据类型** | INT8 × INT8 → INT32 | INT8 输入 → INT32 输出 |
| **公式** | y = alpha × A × x + beta × y | 四步：QuantMatmulV5 → Muls(INT32) → Muls(INT32) → Add |
| **alpha/beta** | INT32 设备指针 | host INT32 aclScalar |
| **trans 处理** | ACL_TRANS_* 枚举 | bool transposeX1 参数直接传入 |
| **NZ 格式** | 支持 ACL_TRANS_NZ | 需 TransData，INT8 block=32 |
| **向量处理** | 1D 向量 INT8 输入 INT32 输出 | 2D 列矩阵 unsqueeze，INT8→INT32 |
| **兼容性** | INT8 专用 GEMV | 同 aclblasGemvEx + INT8 特化 |
| **约束** | INT8 向量运算 | scale 参数需配置，无量化传 nullptr |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

int32_t hAlpha = 1, hBeta = 0;

void *dAlpha, *dBeta;
aclrtMalloc(&dAlpha, sizeof(int32_t), ...);
aclrtMemcpy(dAlpha, sizeof(int32_t), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMalloc(&dBeta, sizeof(int32_t), ...);
aclrtMemcpy(dBeta, sizeof(int32_t), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

int8_t *dA = nullptr, *dX = nullptr;
int32_t *dY = nullptr;
aclrtMalloc(&dA, m * n * sizeof(int8_t), ...);
aclrtMalloc(&dX, n * sizeof(int8_t), ...);
aclrtMalloc(&dY, m * sizeof(int32_t), ...);

aclError ret = aclblasS8gemv(
    ACL_TRANS_N, m, n,
    (int32_t*)dAlpha, (int8_t*)dA, -1,
    (int8_t*)dX, 1,
    (int32_t*)dBeta, (int32_t*)dY, 1,
    ACL_COMPUTE_HIGH_PRECISION, stream);
```

#### aclnn 组合方案新接口（已验证 — "Plan-first" 模式）

```cpp
#include "aclnnop/aclnn_quant_matmul_v5.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

int32_t hAlpha = 1, hBeta = 0;

int8_t *dA, *dX;
int32_t *dY, *dOut;
aclrtMalloc(&dA, m * n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dX, n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dY, m * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dOut, m * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

// ========== 向量 unsqueeze ==========
int64_t shapeA[2] = {m, n};
int64_t shapeX[2] = {n, 1};  // INT8 unsqueeze
int64_t shapeY[2] = {m, 1};  // INT32 输出

aclTensor *tensorA   = aclCreateTensor(shapeA, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
aclTensor *tensorX   = aclCreateTensor(shapeX, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeX, 2, dX);
aclTensor *tensorY   = aclCreateTensor(shapeY, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeY, 2, dY);
aclTensor *tensorOut = aclCreateTensor(shapeY, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeY, 2, dOut);

// x2Scale 必填（FLOAT32=[1], value=1.0）
float scaleVal = 1.0f;
void *dX2Scale = nullptr;
aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
int64_t scaleShape[] = {1};
aclTensor *x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scaleShape, 1, dX2Scale);

bool hasAlpha = (hAlpha != 1);
bool hasBeta  = (hBeta != 0);

aclScalar *sAlpha = aclCreateScalar(&hAlpha, ACL_INT32);
aclScalar *sBeta  = aclCreateScalar(&hBeta, ACL_INT32);
int32_t oneVal = 1;
aclScalar *sOne = aclCreateScalar(&oneVal, ACL_INT32);

// ========== Phase 1: GetWorkspaceSize for ALL ops ==========
aclOpExecutor *execQuant = nullptr, *execMuls = nullptr;
aclOpExecutor *execMulsBeta = nullptr, *execAdd = nullptr;
uint64_t wsQuant = 0, wsMuls = 0, wsMulsBeta = 0, wsAdd = 0;

aclnnQuantMatmulV5GetWorkspaceSize(
    tensorA, tensorX,
    nullptr, x2Scale, nullptr, nullptr, nullptr, nullptr, nullptr,
    false, false, 0, tensorOut, &wsQuant, &execQuant);

if (hasAlpha)
    aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorOut, &wsMuls, &execMuls);
if (hasBeta) {
    aclnnMulsGetWorkspaceSize(tensorY, sBeta, tensorY, &wsMulsBeta, &execMulsBeta);
    aclnnAddGetWorkspaceSize(tensorOut, tensorY, sOne, tensorOut, &wsAdd, &execAdd);
}

// ========== Phase 2: Execute ==========
// ... 同 S8GEMM，使用 shared workspace ...

// ========== 资源释放 ==========
// !!! CANN 9.1.0 workaround: 跳过 aclDestroyAclOpExecutor 和 aclrtFree
aclDestroyTensor(tensorA);
aclDestroyTensor(tensorX);
aclDestroyTensor(tensorY);
aclDestroyTensor(tensorOut);
aclDestroyTensor(x2Scale);
aclDestroyScalar(sAlpha);
aclDestroyScalar(sBeta);
aclDestroyScalar(sOne);
```

### 替换方案详情

#### alpha/beta 映射
INT32 设备指针 → host INT32 aclScalar

#### trans 处理
`transposeX1` bool 参数直接传入

#### NZ 格式处理
INT8 block=32，需 TransData

#### 向量处理
同 aclblasGemvEx，INT8 输入 INT32 输出

### 待确认事项

1. ~~scale 参数如何配置？~~ **已验证**：同 aclblasS8gemm，x2Scale 必填（FLOAT32=[1], value=1.0）
2. ~~transposeX bool 参数语义~~ **已验证**：`false` = 不转置，`true` = 转置
3. INT8 GEMV 性能对比 aclblas？

---

## 7-12. aclblasCreateHandleFor* 系列

### 信息表

| 项目 | aclblas Handle | aclnn Executor |
|------|----------------|-----------------|
| **接口列表** | aclblasCreateHandleForGemmEx/Hgemm/S8gemm/GemvEx/Hgemv/S8gemv | 对应执行接口的 executor |
| **公式** | 预编译 handle，多组数据复用 | executor 复用受限？？？ |
| **复用能力** | 完全复用（多组数据，aclopExecWithHandle） | 受限，每次重建 GetWorkspaceSize |
| **累加语义** | 支持 C += A*B | 不支持（executor 缓存输入 C 值） |
| **性能开销** | Handle 创建一次，复用无额外开销 | 每次 GetWorkspaceSize 约 440ms |
| **alpha/beta** | Handle 不含参数，执行时传入 | 每次重建时通过 aclScalar 传入 |
| **trans/NZ** | Handle 创建时固定 | 每次重建时重新配置 |
| **兼容性** | 完全复用语义 | 无法完全替代 Handle 语义 |
| **约束** | 完整复用模型 | executor 缓存问题，无法数据级复用 |

### 代码对比

#### aclblas 旧接口

```cpp
#include "acl/ops/acl_cblas.h"

// ========== 创建 Handle ==========
aclopHandle *handle = nullptr;
aclblasCreateHandleForGemmEx(
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    m, n, k,
    ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
    ACL_COMPUTE_HIGH_PRECISION, &handle);

// ========== 多次执行（数据复用）==========
for (int i = 0; i < batchCount; ++i) {
    // 更新 dA/dB/dC 指向当前 batch 数据
    aclError ret = aclopExecWithHandle(handle, numInputs, inputDescs, inputs,
                                       numOutputs, outputDescs, outputs,
                                       attrs, stream);
}

// ========== 销毁 Handle ==========
aclopDestroyHandle(handle);
```

#### aclnn 组合方案新接口（已验证 — "Plan-first" 模式）

```cpp
// ========== Handle 无法完全复用 ==========
// aclnn executor 在 GetWorkspaceSize 时缓存输入 Tensor C
// 复用时，输入 C 值始终为创建时的初始值
// 无法实现累加语义 C += A*B（已通过 Add 组合方案实现替代）

// ========== 方案：每次重建 executor ==========
void *workspace = nullptr;
aclrtMalloc(&workspace, MAX_WORKSPACE_SIZE, ACL_MEM_MALLOC_HUGE_FIRST);

for (int i = 0; i < batchCount; i++) {
    // 每次重建 executor（使用 "Plan-first" 模式）
    aclOpExecutor *executor = nullptr;
    uint64_t workspaceSize = 0;

    aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &workspaceSize, &executor);
    aclnnMatmul(workspace, workspaceSize, executor, stream);

    // 注意：GetWorkspaceSize 开销约 440ms
    // 高频场景性能影响显著
}

aclrtFree(workspace);
```

### 替换方案详情

#### alpha/beta 映射
- Handle 不含 alpha/beta 参数
- 执行时通过 `aclScalar` 传入

#### trans/NZ/向量处理
同对应执行接口

#### 兼容性分析
- Handle 接口签名不变
- executor 复用方式变化
- 无法完全替代 Handle 语义

#### 约束条件
- **executor 缓存输入 Tensor 值**
- 无法实现数据级复用
- 无法实现累加语义 C += A*B
- GetWorkspaceSize 重建开销约 440ms

#### 差异项汇总
| 维度 | aclblas Handle | aclnn Executor |
|------|----------------|-----------------|
| 复用能力 | 完全复用（多组数据） | 受限（每次重建） |
| 累加语义 | 支持 C += A*B | 不支持（C 值被缓存） |
| 开销 | Handle 创建一次 | 每次 GetWorkspaceSize ~440ms |
| 调用方式 | aclopExecWithHandle | 每次重建 executor |

### 待确认事项

1. executor 缓存输入 C 问题何时修复？
2. 累加语义替代方案？
3. GetWorkspaceSize 性能开销优化？
4. workspace 复用策略建议？

---

## 13. 方案对比：aclnn 组合方案 vs ops-blas 库

在 aclblas 替换的讨论中，存在两条并行的技术路线。本节基于 `aclnn/ops-blas/` 仓库的实际代码，对两种方案进行对比分析。

### 13.1 方案概述

| 维度 | aclnn 组合方案 | ops-blas 库方案 |
|------|----------------|-----------------|
| **核心思路** | 用 aclnn 原子算子组合替代 aclblas 单次调用 | 使用独立实现的 BLAS 库，直接运行 AI Core 内核 |
| **依赖库** | ascendcl, acl_op_executor, nnopbase, opapi, opapi_nn | libops_blas.so (独立编译) |
| **头文件** | `aclnnop/aclnn_matmul.h` 等 | `cann_ops_blas.h`, `cann_ops_blasLt.h` |
| **实现方式** | 调用方组合 4 个算子 | 库内部实现 host + kernel 两段式 |
| **内核来源** | CANN 官方预编译算子 | 自研 Ascend C AI Core 内核 |
| **架构适配** | CANN 内部适配 | arch22 (910B) / arch35 (910C) 分别优化 |

### 13.2 ops-blas 库 API 全景

#### 13.2.1 cann_ops_blas.h — BLAS Level 1/2 API

提供 cuBLAS 风格的 handle-based API，覆盖原 aclblas 的大部分 Level 1/2 操作：

```
// Handle 管理
aclblasCreate / aclblasDestroy / aclblasSetStream / aclblasGetStream / aclblasSetWorkspace

// Level 1 向量操作
aclblasSdot / aclblasScopy / aclblasSasum / aclblasSnrm2 / aclblasIamax
aclblasSscal / aclblasCsscal / aclblasCscal / aclblasSswap / aclblasCswap

// Level 2 矩阵-向量操作
aclblasSgemv 等价物：aclblasCgemv (complex), aclblasSymv, aclblasSspmv
aclblasStrmv / aclblasCtrmv / aclblasTrsv / aclblasTpmv / aclblasTbmv
aclblasSgbmv (General Banded Matrix-Vector)

// Rank 更新
aclblasSger / aclblasSsyr / aclblasSsyr2 / aclblasCgerc

// 复数专用
aclblasCdotu / aclblasCdotc / aclblasCaxpy / aclblasCcopy / aclblasCswap
aclblasCsrot / aclblasCgemvBatched

// 转换工具
aclblasStpttr / aclblasStrttp (Packed ↔ Triangular)

// 其他
aclblasColwiseMul / aclblasComplexMatDot

// 日志
aclblasLoggerConfigure / aclblasSetLoggerCallback / aclblasGetLoggerCallback
```

#### 13.2.2 cann_ops_blasLt.h — cuBLASLt 风格 GEMM API

提供描述符式轻量级 GEMM API，模式对标 cuBLASLt：

```
// 库管理
aclblasLtCreate / aclblasLtDestroy / aclblasLtGetVersion / aclblasLtGetProperty

// 矩阵布局描述符
aclblasLtMatrixLayoutCreate / Destroy / SetAttribute / GetAttribute

// 矩阵乘法描述符
aclblasLtMatmulDescCreate / Destroy / SetAttribute / GetAttribute
  - 支持 transA/transB, epilogue, bias, scale, compute input type 等属性

// 偏好设置
aclblasLtMatmulPreferenceCreate / Destroy / SetAttribute / GetAttribute

// 启发式算法选择
aclblasLtMatmulAlgoGetHeuristic (返回最优算法候选)

// 执行
aclblasLtMatmul (alpha*A*B + beta*C + epilogue)

// Epilogue 支持 (20+ 种后处理)
ACLBLASLT_EPILOGUE_DEFAULT, RELU, BIAS, RELU_BIAS, GELU, GELU_BIAS,
SIGMOID, SWISH_EXT, CLAMP_EXT, DRELU, DGELU, BGRADA, BGRADB, ...
```

### 13.3 原 aclblas 接口到 ops-blas 的映射

| 原 aclblas 接口 | ops-blas 对应 | 说明 |
|----------------|---------------|------|
| `aclblasGemmEx` | `aclblasLtMatmul` | 描述符式 GEMM，支持 FP16/FP32/BF16 |
| `aclblasHgemm` | `aclblasLtMatmul` | computeType=ACLBLAS_COMPUTE_16F |
| `aclblasS8gemm` | `aclblasLtMatmul` | computeType=ACLBLAS_COMPUTE_32I，需配 scale |
| `aclblasGemvEx` (FP16/FP32/BF16) | **无直接对应** | 需退化为 LtMatmul(n=1) |
| `aclblasHgemv` (FP16) | **无直接对应** | 同上 |
| `aclblasS8gemv` (INT8) | **无直接对应** | 同上 |
| `aclblasCreateHandleFor*` | `aclblasCreate` / `aclblasLtCreate` | 原生 handle 支持 |
| `aclblasCgemv` (复数) | `aclblasCgemv` | ops-blas 原生复数 GEMV 接口 |

**关键发现**：
- ops-blas **有复数 GEMV** 接口（`aclblasCgemv`/`aclblasCgemvBatched`），但这是针对 `std::complex<float>` 复数运算
- ops-blas **没有 FP16/FP32/INT8 普通 GEMV** 专用接口，GEMV 场景仍需退化到 GEMM(n=1)
- 如果 GE 项目不涉及复数 BLAS 运算，`aclblasCgemv` 不在替换范围内

### 13.4 两种方案的详细对比

#### 13.4.1 GEMM 场景

| 维度 | aclnn 组合方案 | ops-blas LtMatmul |
|------|----------------|-------------------|
| 调用次数 | 4 次（Matmul→Muls→Muls→Add） | 1 次 |
| alpha/beta | host aclScalar | 设备指针或 host scalar（pointer_mode） |
| 中间缓冲区 | 需 3 个 | 不需要（内部处理） |
| workspace | 4 个独立 workspace | 1 个 |
| Epilogue | 不支持（需额外算子） | 原生支持 20+ 种 |
| NZ 格式 | 需 TransData 转换 | 需 TransData 转换 |
| 累加语义 | 不支持（executor 缓存 C） | 支持（D = alpha*A*B + beta*C） |
| 实现复杂度 | 调用方管理 | 库内部管理 |

#### 13.4.2 GEMV 场景

两种方案都**没有原生 GEMV 替代**：
- **aclnn 组合方案**：aclnnMatmul(n=1)，需 unsqueeze 向量
- **ops-blas**：无 FP16/FP32/INT8 GEMV 接口，同样需退化

#### 13.4.3 INT8 场景

| 维度 | aclnn 组合方案 | ops-blas LtMatmul |
|------|----------------|-------------------|
| 核心算子 | aclnnQuantMatmulV5 | aclblasLtMatmul (COMPUTE_32I) |
| scale 参数 | x2Scale 必填（FLOAT32=[1], value=1.0） | MatmulDesc scale pointer |
| 量化配置 | 需手动配 scale/offset/groupSize | 通过描述符属性配置 |
| trans 处理 | bool transposeX1/X2 | ACLBLAS_OP_T/N 枚举 |

### 13.5 ops-blas 实现模式分析

#### Host/Kernel 两段式架构

每个 BLAS 操作遵循统一模式：

```
*_host.cpp (Host 侧):
  1. 参数校验 (handle, enum, 维度约束)
  2. 非连续向量 gather (incx/incy != 1 时拷贝为连续)
  3. 设备内存分配 (aclrtMalloc)
  4. H2D 数据拷贝
  5. Tiling 参数计算 (tile size, core count)
  6. 调用 *_kernel_do() 宏
  7. Stream 同步
  8. D2H 结果回拷
  9. 释放全部设备内存

*_kernel.cpp (Device 侧):
  - Ascend C AI Core 内核实现
  - 使用 iterator 数据搬移 + compute 计算原语
  - arch22/arch35 分别优化
```

#### Handle 内部结构

```c
struct _aclblas_handle {
    aclrtStream stream = nullptr;
    void *workspace = nullptr;
    size_t workspaceSize = 0;
};
```

与 aclblas 旧 handle 语义一致，workspace 可复用。

#### BLASLt 算法缓存

```cpp
std::unordered_map<AlgoKey, CacheEntry, AlgoKeyHasher>  // max 128 entries, LRU 淘汰
```

Key = shape + types + epilogue + trans flags，避免重复启发式搜索。

### 13.6 方案选择建议

| 场景 | 推荐方案 | 理由 |
|------|----------|------|
| FP16/FP32/BF16 GEMM | **ops-blas LtMatmul** | 单次调用，支持 epilogue，无中间缓冲区 |
| INT8 GEMM | **ops-blas LtMatmul** | 原生 INT8 支持，无需 32I compute type |
| FP16/FP32 GEMV | **aclnn 组合方案** | ops-blas 无 GEMV 专用接口，两者都需退化 |
| INT8 GEMV | **aclnn 组合方案** | 同上 |
| Handle 复用场景 | **ops-blas** | 原生 handle + workspace 复用 |
| 需要 Epilogue | **ops-blas LtMatmul** | 原生 20+ 种后处理 |
| 最小外部依赖 | **aclnn 组合方案** | ops-blas 需额外编译集成 |
| 快速迁移 | **aclnn 组合方案** | CANN 官方 API，无需引入新库 |

### 13.7 ops-blas 方案的集成考量

#### 优势
1. **API 兼容性更好**：cuBLASLt 风格，接口签名与旧 aclblas 更接近
2. **无中间缓冲区**：库内部处理内存管理，调用方代码简洁
3. **Epilogue 原生支持**：ReLU/GELU/Bias 等后处理在单次调用中完成
4. **累加语义支持**：D = alpha*A*B + beta*C 原生支持
5. **架构适配**：arch22/arch35 分别优化，性能潜力更大

#### 劣势/风险
1. **新依赖引入**：需编译集成 libops_blas.so，增加构建复杂度
2. **GEMV 覆盖不足**：当前无 FP16/FP32/INT8 GEMV 专用接口
3. **成熟度**：新项目（version 1.0.0），稳定性待验证
4. **维护成本**：自研内核 vs CANN 官方算子

### 13.8 待确认事项（ops-blas 方案）

1. ops-blas 库的编译集成方式与依赖管理？
2. GEMV 场景是否计划新增专用接口？
3. ops-blas LtMatmul 性能 vs aclnnMatmul 实测对比？
4. arch22/arch35 适配覆盖率？是否覆盖所有目标硬件？
5. ops-blas 的版本发布节奏与 CANN 版本的兼容性矩阵？
6. 是否可作为 aclblas 的直接替代库（handle 语义兼容）？

---

## 总结：差异项汇总表

| 维度 | aclblas | aclnn 组合方案 | ops-blas LtMatmul |
|------|---------|---------------|-------------------|
| 执行模型 | 单段式（1次调用） | 2~4步（Matmul + 可选Muls/Add） | 单段式（1次调用） |
| 内存管理 | 内部管理 | 调用方管理（输入C + 输出缓冲区） | 内部管理 |
| alpha/beta | 设备指针（H2D 拷贝） | host scalar（直接传值） | host/device 均可 |
| trans 参数 | ACL_TRANS_* 枚举 | host 侧 pre-transpose 或 bool | ACLBLAS_OP_T/N 枚举 |
| NZ 格式 | 支持 ACL_TRANS_NZ | 需 TransData 转换 | 需 TransData 转换 |
| executor 复用 | Handle 完全复用 | 受限，每次重建 | Handle + algo cache 复用 |
| workspace | 内部处理 | 调用方管理（共享单 workspace） | 内部管理（1个） |
| Epilogue | 不支持 | 不支持（需额外算子） | 原生支持 20+ 种 |
| 累加语义 | 支持 C += A*B | Add 组合可实现 | 支持 |
| 外部依赖 | acl_cblas | ascendcl + acl_op_executor + ... | ops_blas (新库) |

---

## 待确认事项汇总

### 性能相关
1. ~~aclnnMatmul 性能是否等价 aclblas（单算子 vs 组合方案）？~~ **待实测**
2. ~~组合方案（4次调用）性能开销实测数据？~~ **已优化**：alpha/beta=平凡值时可跳过对应 op，最少仅 1 次调用
3. ~~aclnnQuantMatmulV5 INT8 性能对比 aclblas？~~ **待实测**
4. NZ 格式转换性能开销实测数据？
5. ~~GetWorkspaceSize 性能开销优化？~~ **已验证 workaround**："Plan-first" 模式一次性获取所有 workspace size
6. ops-blas LtMatmul 性能 vs aclnnMatmul 实测对比？

### 功能相关
1. ~~executor 缓存输入 C 问题何时修复？~~ **已验证 workaround**：通过 Add 组合实现累加语义
2. ~~累加语义替代方案？~~ **已验证**：aclnnAdd(tensorOut, tensorC, sOne, tensorOut) 可实现
3. ~~incx 非连续（如 -1）如何处理？~~ **已确认**：仅支持连续 Tensor，非连续需先 Contiguous
4. ~~scale 参数如何配置（无量化场景）？~~ **已验证**：x2Scale 必填（FLOAT32=[1], value=1.0），groupSize=0
5. ~~transposeX bool 参数语义确认？~~ **已验证**：`true` = 转置，`false` = 不转置

### INT8 Cleanup Workaround (CANN 9.1.0)
1. ~~INT8 QuantMatmulV5 后 aclDestroyAclOpExecutor segfault~~ **已验证 workaround**：跳过 executor 清理
2. ~~aclrtFree 导致退出时崩溃~~ **已验证 workaround**：跳过 device 内存 free，由 aclrtResetDevice 统一回收

### ops-blas 方案相关
1. ops-blas 库的编译集成方式与依赖管理？
2. GEMV 场景是否计划新增专用接口？
3. arch22/arch35 适配覆盖率？
4. ops-blas 版本发布节奏与 CANN 兼容性？
5. 是否可作为 aclblas 的直接替代（handle 语义兼容）？

### 其他
1. workspace 复用策略建议？
2. unsqueeze 维度变换性能开销？
3. transA=T 时 shape 映射正确性？