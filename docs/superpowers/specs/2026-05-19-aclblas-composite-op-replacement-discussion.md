# aclblas 组合算子替换方案 - 与 aclnn SE 讨论文档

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
// 头文件
#include "aclnn/op_api/aclnn_matmul.h"      // aclnnMatmul
#include "aclnn/op_api/aclnn_quant_matmul_v5.h"  // aclnnQuantMatmulV5
#include "aclnn/math/aclnn_mul.h"           // aclnnMuls
#include "aclnn/math/aclnn_add.h"           // aclnnAdd
#include "aclnn/aclnn_base.h"               // aclTensor, aclScalar
#include "acl/acl_base.h"                   // aclDataType, aclFormat

// 动态库
libaclnn_op_infer.so    // aclnnMatmul, aclnnQuantMatmulV5
libaclnn_math.so        // aclnnMuls, aclnnAdd
libaclnn_base.so        // aclTensor, aclScalar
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
| **兼容性** | 单次调用，内部内存管理 | 四段式，需 3 个中间缓冲区 |
| **约束** | 支持多种 dtype | 仅 FORMAT_ND，executor 无法累加复用？？？ |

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

#### aclnn 组合方案新接口

```cpp
#include "aclnn/op_api/aclnn_matmul.h"
#include "aclnn/math/aclnn_mul.h"
#include "aclnn/math/aclnn_add.h"
#include "aclnn/aclnn_base.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 128, k = 512;
float hAlpha = 1.0f, hBeta = 0.5f;
aclDataType dtype = ACL_FLOAT16;

// 矩阵内存分配
void *dA = nullptr, *dB = nullptr, *dC = nullptr;
aclrtMalloc(&dA, m * k * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dB, k * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dC, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

// 中间结果缓冲区（新增）
void *dMatmulOut = nullptr, *dMulsOut1 = nullptr, *dMulsOut2 = nullptr;
aclrtMalloc(&dMatmulOut, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dMulsOut1, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dMulsOut2, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

// ========== Step 1: aclnnMatmul - A × B ==========
int64_t shapeA[] = {m, k};        // {256, 512}
int64_t shapeB[] = {k, n};        // {512, 128}
int64_t shapeMatmulOut[] = {m, n}; // {256, 128}

aclTensor *tensorA = aclCreateTensor(shapeA, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
aclTensor *tensorB = aclCreateTensor(shapeB, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeB, 2, dB);
aclTensor *tensorMatmulOut = aclCreateTensor(shapeMatmulOut, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeMatmulOut, 2, dMatmulOut);

aclOpExecutor *executor1 = nullptr;
uint64_t workspaceSize1 = 0;
aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorMatmulOut, 0, &workspaceSize1, &executor1);

void *workspace1 = nullptr;
if (workspaceSize1 > 0) {
    aclrtMalloc(&workspace1, workspaceSize1, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnMatmul(workspace1, workspaceSize1, executor1, stream);

// ========== Step 2: aclnnMuls - alpha × matmulOut ==========
aclScalar *scalarAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
aclTensor *tensorMulsOut1 = aclCreateTensor(shapeMatmulOut, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeMatmulOut, 2, dMulsOut1);

aclOpExecutor *executor2 = nullptr;
uint64_t workspaceSize2 = 0;
aclnnMulsGetWorkspaceSize(tensorMatmulOut, scalarAlpha, tensorMulsOut1, &workspaceSize2, &executor2);

void *workspace2 = nullptr;
if (workspaceSize2 > 0) {
    aclrtMalloc(&workspace2, workspaceSize2, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnMuls(workspace2, workspaceSize2, executor2, stream);

// ========== Step 3: aclnnMuls - beta × C ==========
int64_t shapeC[] = {m, n};
aclScalar *scalarBeta = aclCreateScalar(&hBeta, ACL_FLOAT);
aclTensor *tensorC = aclCreateTensor(shapeC, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeC, 2, dC);
aclTensor *tensorMulsOut2 = aclCreateTensor(shapeC, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeC, 2, dMulsOut2);

aclOpExecutor *executor3 = nullptr;
uint64_t workspaceSize3 = 0;
aclnnMulsGetWorkspaceSize(tensorC, scalarBeta, tensorMulsOut2, &workspaceSize3, &executor3);

void *workspace3 = nullptr;
if (workspaceSize3 > 0) {
    aclrtMalloc(&workspace3, workspaceSize3, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnMuls(workspace3, workspaceSize3, executor3, stream);

// ========== Step 4: aclnnAdd - alpha×A×B + beta×C ==========
float hOne = 1.0f;
aclScalar *scalarOne = aclCreateScalar(&hOne, ACL_FLOAT);
// 输出指向 dC，实现原地写 === 确认是否可以这样写？？？
aclTensor *tensorOut = aclCreateTensor(shapeC, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeC, 2, dC);

aclOpExecutor *executor4 = nullptr;
uint64_t workspaceSize4 = 0;
aclnnAddGetWorkspaceSize(tensorMulsOut1, tensorMulsOut2, scalarOne, tensorOut, &workspaceSize4, &executor4);

void *workspace4 = nullptr;
if (workspaceSize4 > 0) {
    aclrtMalloc(&workspace4, workspaceSize4, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnAdd(workspace4, workspaceSize4, executor4, stream);

// ========== 资源释放 ==========
aclrtFree(workspace1);
aclrtFree(workspace2);
aclrtFree(workspace3);
aclrtFree(workspace4);
aclrtFree(dMatmulOut);
aclrtFree(dMulsOut1);
aclrtFree(dMulsOut2);

aclDestroyTensor(tensorA);
aclDestroyTensor(tensorB);
aclDestroyTensor(tensorMatmulOut);
aclDestroyTensor(tensorMulsOut1);
aclDestroyTensor(tensorC);
aclDestroyTensor(tensorMulsOut2);
aclDestroyTensor(tensorOut);

aclDestroyScalar(scalarAlpha);
aclDestroyScalar(scalarBeta);
aclDestroyScalar(scalarOne);
```

### 替换方案详情

#### alpha/beta 映射
- **aclblas**: 设备指针，需 `aclrtMalloc` + `aclrtMemcpy` H2D 拷贝
- **aclnn**: host `aclScalar`，直接传值，无需设备内存分配
- **动态值场景**: 若 alpha/beta 为设备侧动态计算值，需 D2H 拷贝读取 host 值（同步操作）

#### trans 处理
- **ACL_TRANS_N**: `stride=nullptr`（连续 Tensor）
- **ACL_TRANS_T**: 交换 shape 或设置 `stride={1, k}`
- **ACL_TRANS_NZ**: 需 `aclnnTransData` NZ→ND 转换
- **ACL_TRANS_NZ_T**: 不支持

#### NZ 格式处理
- aclnnMatmul 仅支持 `FORMAT_ND`
- NZ 场景需 `aclnnTransData` 转换：NZ→ND → 组合方案 → ND→NZ

#### 约束条件
- aclnnMatmul 仅支持 FP16/FP32/BF16，不支持 INT8
- 仅支持 `FORMAT_ND` 格式
- `cubeMathType=0`（KEEP_DTYPE）
- executor 无法实现累加复用（输入 C 被缓存）

#### 差异项汇总
| 维度 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| 执行模型 | 单段式（1次调用） | 四段式（4个算子） |
| 内存管理 | 内部管理 | 调用方管理（新增3个中间缓冲区） |
| alpha/beta | 设备指针 | host scalar |
| trans 参数 | ACL_TRANS_* 枚举 | stride/shape 交换 |
| workspace | 内部处理 | 调用方管理（4个 workspace） |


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

#### aclnn 组合方案新接口

```cpp
// aclblasHgemm 是 aclblasGemmEx 的 FP16 特化版本
// 组合方案代码完全相同，仅 dtype 固定为 ACL_FLOAT16

aclDataType dtype = ACL_FLOAT16;  // 固定 FP16

// alpha/beta 直接使用 host float（无需 FP16 设备指针）
float hAlpha = 1.0f;
aclScalar *scalarAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);

// 其余代码同 aclblasGemmEx
```

### 替换方案详情

- **alpha/beta 映射**: aclFloat16 设备指针 → host float aclScalar
- **trans/NZ/兼容性/约束**: 同 aclblasGemmEx
- **差异项**: 与 aclblasGemmEx 相同，无需单独特化接口

### 待 SE 确认事项

无特殊事项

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

#### aclnn 组合方案新接口

```cpp
#include "aclnn/op_api/aclnn_quant_matmul_v5.h"
#include "aclnn/math/aclnn_mul.h"
#include "aclnn/math/aclnn_add.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 128, k = 512;
int32_t hAlpha = 1, hBeta = 0;

int8_t *dA = nullptr, *dB = nullptr;
int32_t *dC = nullptr;
aclrtMalloc(&dA, m * k * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dB, k * n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dC, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

// 中间缓冲区（INT32）
void *dMatmulOut = nullptr, *dMulsOut1 = nullptr, *dMulsOut2 = nullptr;
aclrtMalloc(&dMatmulOut, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dMulsOut1, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dMulsOut2, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

// ========== Step 1: aclnnQuantMatmulV5 ==========
int64_t shapeA[] = {m, k};
int64_t shapeB[] = {k, n};
int64_t shapeMatmulOut[] = {m, n};

aclTensor *tensorA = aclCreateTensor(shapeA, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
aclTensor *tensorB = aclCreateTensor(shapeB, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeB, 2, dB);
aclTensor *tensorMatmulOut = aclCreateTensor(shapeMatmulOut, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeMatmulOut, 2, dMatmulOut);

// scale/offset 参数（无量化配置时大部分为 nullptr）
// 注意：x2Scale 是必填参数（文档标注"不支持空Tensor"）
// 对于纯 INT8->INT32 matmul，scale 不参与计算但 API 仍需有效 tensor
float scaleVal = 1.0f;
void *dX2Scale = nullptr;
aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
int64_t scaleShape[] = {1};
aclTensor *x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scaleShape, 1, dX2Scale);

aclTensor *x1Scale = nullptr;
aclTensor *yScale = nullptr;
aclTensor *x1Offset = nullptr;
aclTensor *x2Offset = nullptr;
aclTensor *yOffset = nullptr;
aclTensor *bias = nullptr;
int64_t groupSize = 0;

aclOpExecutor *executor1 = nullptr;
uint64_t workspaceSize1 = 0;
aclnnQuantMatmulV5GetWorkspaceSize(
    tensorA, tensorB,
    x1Scale, x2Scale, yScale,      // x2Scale 必须非空
    x1Offset, x2Offset, yOffset,
    bias,
    false, false,    // transposeX1, transposeX2（直接传 bool）
    groupSize,
    tensorMatmulOut,
    &workspaceSize1, &executor1);

void *workspace1 = nullptr;
if (workspaceSize1 > 0) {
    aclrtMalloc(&workspace1, workspaceSize1, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnQuantMatmulV5(workspace1, workspaceSize1, executor1, stream);

// ========== Step 2-4: aclnnMuls + aclnnAdd（dtype=INT32）==========
aclScalar *scalarAlpha = aclCreateScalar(&hAlpha, ACL_INT32);
aclScalar *scalarBeta = aclCreateScalar(&hBeta, ACL_INT32);
int32_t hOne = 1;
aclScalar *scalarOne = aclCreateScalar(&hOne, ACL_INT32);

aclnnMulsGetWorkspaceSize(tensorMatmulOut, scalarAlpha, tensorMulsOut1, ...);
aclnnMulsGetWorkspaceSize(tensorC, scalarBeta, tensorMulsOut2, ...);
aclnnAddGetWorkspaceSize(tensorMulsOut1, tensorMulsOut2, scalarOne, tensorC, ...);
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

### 待 SE 确认事项

1. ~~scale 参数如何配置（无量化场景）？~~ **已验证**：纯 INT8->INT32 场景 x2Scale 必填（FLOAT32=[1], value=1.0），其他 scale/offset 为 nullptr，groupSize=0
2. aclnnQuantMatmulV5 INT8 性能是否优于 aclblas？
3. QuantMatmulV5 与 Matmul 行为差异？
4. transposeX bool 参数语义确认（ACL_TRANS_T 对应 true 还是 false）？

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

#### aclnn 组合方案新接口

```cpp
#include "aclnn/op_api/aclnn_matmul.h"
#include "aclnn/math/aclnn_mul.h"
#include "aclnn/math/aclnn_add.h"

// ========== 数据准备 ==========
int64_t m = 256, n = 512;
float hAlpha = 1.0f, hBeta = 0.5f;
aclDataType dtype = ACL_FLOAT16;

void *dA = nullptr, *dX = nullptr, *dY = nullptr;
aclrtMalloc(&dA, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dX, n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dY, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

// 中间缓冲区（向量维度）
void *dMatmulOut = nullptr, *dMulsOut1 = nullptr, *dMulsOut2 = nullptr;
aclrtMalloc(&dMatmulOut, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dMulsOut1, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&dMulsOut2, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

// ========== 关键：向量 unsqueeze 为列矩阵 ==========
// x: {n} → {n, 1}   （列矩阵）
// y: {m} → {m, 1}   （列矩阵）
int64_t shapeA[] = {m, n};
int64_t shapeX_mat[] = {n, 1};   // unsqueeze: 向量→列矩阵
int64_t shapeY_mat[] = {m, 1};   // unsqueeze

aclTensor *tensorA = aclCreateTensor(shapeA, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
aclTensor *tensorX_mat = aclCreateTensor(shapeX_mat, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeX_mat, 2, dX);
aclTensor *tensorY_mat = aclCreateTensor(shapeY_mat, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeY_mat, 2, dY);
aclTensor *tensorMatmulOut = aclCreateTensor(shapeY_mat, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeY_mat, 2, dMatmulOut);

// ========== Step 1: aclnnMatmul(n=1) - A × x_mat ==========
aclOpExecutor *executor1 = nullptr;
uint64_t workspaceSize1 = 0;
aclnnMatmulGetWorkspaceSize(tensorA, tensorX_mat, tensorMatmulOut, 0, &workspaceSize1, &executor1);

void *workspace1 = nullptr;
if (workspaceSize1 > 0) {
    aclrtMalloc(&workspace1, workspaceSize1, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnMatmul(workspace1, workspaceSize1, executor1, stream);

// ========== Step 2-4: aclnnMuls + aclnnAdd ==========
aclScalar *scalarAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
aclScalar *scalarBeta = aclCreateScalar(&hBeta, ACL_FLOAT);
float hOne = 1.0f;
aclScalar *scalarOne = aclCreateScalar(&hOne, ACL_FLOAT);

aclTensor *tensorMulsOut1 = aclCreateTensor(shapeY_mat, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeY_mat, 2, dMulsOut1);
aclTensor *tensorMulsOut2 = aclCreateTensor(shapeY_mat, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeY_mat, 2, dMulsOut2);

aclnnMulsGetWorkspaceSize(tensorMatmulOut, scalarAlpha, tensorMulsOut1, ...);
aclnnMulsGetWorkspaceSize(tensorY_mat, scalarBeta, tensorMulsOut2, ...);
aclnnAddGetWorkspaceSize(tensorMulsOut1, tensorMulsOut2, scalarOne, tensorY_mat, ...);

// 输出 shape={m,1}, 结果在 dY 中
// 可视需要 squeeze 回 {m} 向量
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

### 待 SE 确认事项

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

#### aclnn 组合方案新接口

```cpp
// aclblasHgemv 是 aclblasGemvEx 的 FP16 特化版本
// 组合方案代码同 aclblasGemvEx
// 仅 dtype 固定为 ACL_FLOAT16

aclDataType dtype = ACL_FLOAT16;
int64_t shapeX_mat[] = {n, 1};
aclTensor *tensorX_mat = aclCreateTensor(shapeX_mat, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shapeX_mat, 2, dX);

// alpha/beta 直接用 host float
float hAlpha = 1.0f;
aclScalar *scalarAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
```

### 替换方案详情

- **alpha/beta 映射**: aclFloat16 设备指针 → host float aclScalar
- **其余**: 同 aclblasGemvEx

### 待 SE 确认事项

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

#### aclnn 组合方案新接口

```cpp
#include "aclnn/op_api/aclnn_quant_matmul_v5.h"

int32_t hAlpha = 1, hBeta = 0;

int8_t *dA, *dX;
int32_t *dY;
aclrtMalloc(&dA, m * n * sizeof(int8_t), ...);
aclrtMalloc(&dX, n * sizeof(int8_t), ...);
aclrtMalloc(&dY, m * sizeof(int32_t), ...);

// ========== 向量 unsqueeze ==========
int64_t shapeX_mat[] = {n, 1};  // INT8
int64_t shapeY_mat[] = {m, 1};  // INT32 输出

aclTensor *tensorA = aclCreateTensor({m, n}, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, {m, n}, 2, dA);
aclTensor *tensorX_mat = aclCreateTensor(shapeX_mat, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeX_mat, 2, dX);
aclTensor *tensorMatmulOut = aclCreateTensor(shapeY_mat, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeY_mat, 2, dMatmulOut);

// x2Scale 必填（FLOAT32=[1], value=1.0）
float scaleVal = 1.0f;
void *dX2Scale = nullptr;
aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
int64_t scaleShape[] = {1};
aclTensor *x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scaleShape, 1, dX2Scale);

// ========== aclnnQuantMatmulV5(n=1) ==========
aclnnQuantMatmulV5GetWorkspaceSize(
    tensorA, tensorX_mat,
    nullptr, x2Scale, nullptr, nullptr, nullptr, nullptr, nullptr,
    false, false, 0,
    tensorMatmulOut, &workspaceSize1, &executor1);
aclnnQuantMatmulV5(workspace1, workspaceSize1, executor1, stream);

// ========== Muls(INT32) + Add ==========
aclScalar *scalarAlpha = aclCreateScalar(&hAlpha, ACL_INT32);
aclScalar *scalarBeta = aclCreateScalar(&hBeta, ACL_INT32);
aclnnMulsGetWorkspaceSize(...);
aclnnMulsGetWorkspaceSize(...);
aclnnAddGetWorkspaceSize(...);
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

### 待 SE 确认事项

1. ~~scale 参数如何配置？~~ **已验证**：同 aclblasS8gemm，x2Scale 必填（FLOAT32=[1], value=1.0）
2. INT8 GEMV 性能对比 aclblas？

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

#### aclnn 组合方案新接口

```cpp
// ========== Handle 无法完全复用 ==========

// 重要限制：
// aclnn executor 在 GetWorkspaceSize 时缓存输入 Tensor C
// 复用时，输入 C 值始终为创建时的初始值
// 无法实现累加语义 C += A*B

// ========== 方案：每次重建 executor ==========
void *workspace = nullptr;
aclrtMalloc(&workspace, MAX_WORKSPACE_SIZE, ACL_MEM_MALLOC_HUGE_FIRST);

for (int i = 0; i < batchCount; i++) {
    // 每次重建 executor
    aclOpExecutor *executor = nullptr;
    uint64_t workspaceSize = 0;
    
    aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &workspaceSize, &executor);
    aclnnMatmul(workspace, workspaceSize, executor, stream);
    
    // 注意：GetWorkspaceSize 开销约 440ms
    // 高频场景性能影响显著
}

aclrtFree(workspace);

// ========== workspace 预分配策略 ==========
// 可预分配最大 workspace，仅重建 executor
// executor 创建开销仍存在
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

### 待 SE 确认事项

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
| **依赖库** | libaclnn_op_infer.so, libaclnn_math.so, libaclnn_base.so | libops_blas.so (独立编译) |
| **头文件** | `aclnn/op_api/aclnn_matmul.h` 等 | `cann_ops_blas.h`, `cann_ops_blasLt.h` |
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

### 13.8 待 SE 确认事项（ops-blas 方案）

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
| 执行模型 | 单段式（1次调用） | 四段式（4个算子） | 单段式（1次调用） |
| 内存管理 | 内部管理 | 调用方管理（3个中间缓冲） | 内部管理 |
| alpha/beta | 设备指针（H2D 拷贝） | host scalar（直接传值） | host/device 均可 |
| trans 参数 | ACL_TRANS_* 枚举 | stride/shape 交换或 bool | ACLBLAS_OP_T/N 枚举 |
| NZ 格式 | 支持 ACL_TRANS_NZ | 需 TransData 转换 | 需 TransData 转换 |
| executor 复用 | Handle 完全复用 | 受限，每次重建 | Handle + algo cache 复用 |
| workspace | 内部处理 | 调用方管理（4个） | 内部管理（1个） |
| Epilogue | 不支持 | 不支持（需额外算子） | 原生支持 20+ 种 |
| 累加语义 | 支持 C += A*B | 不支持 | 支持 |
| 外部依赖 | acl_cblas | aclnn_op_infer + aclnn_math | ops_blas (新库) |

---

## 待 SE 确认事项汇总

### 性能相关
1. aclnnMatmul 性能是否等价 aclblas（单算子 vs 组合方案）？
2. 组合方案（4次调用）性能开销实测数据？
3. aclnnQuantMatmulV5 INT8 性能对比 aclblas？
4. NZ 格式转换性能开销实测数据？
5. GetWorkspaceSize 性能开销优化？
6. ops-blas LtMatmul 性能 vs aclnnMatmul 实测对比？

### 功能相关
1. executor 缓存输入 C 问题何时修复？
2. 累加语义替代方案？
3. incx 非连续（如 -1）如何处理？
4. ~~scale 参数如何配置（无量化场景）？~~ **已验证**：x2Scale 必填（FLOAT32=[1], value=1.0），groupSize=0
5. transposeX bool 参数语义确认？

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