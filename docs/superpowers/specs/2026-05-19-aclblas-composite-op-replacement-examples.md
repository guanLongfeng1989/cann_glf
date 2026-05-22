# aclblas 组合算子替换示例代码

本文档提供 12 个 aclblas 接口的替换示例代码，包含注意事项和差异点说明。

---

## 通用说明

### 组合方案公式

```
C = alpha * op(A) @ op(B) + beta * C

替换为：
1. temp = aclnnMatmul(A, B) 或 aclnnQuantMatmulV5(x1, x2)
2. temp1 = aclnnMuls(temp, alpha)
3. temp2 = aclnnMuls(C, beta)
4. C = aclnnAdd(temp1, temp2)
```

### 通用差异点

| 维度 | aclblas | aclnn 组合方案 |
|------|---------|---------------|
| alpha/beta | 设备指针，需 aclrtMalloc + H2D 拷贝 | host aclScalar，直接传值 |
| 执行模型 | 一段式（直接执行） | 多段式（4 个算子串联） |
| workspace | 内部管理 | 调用方管理，每个算子独立 |
| executor | aclopHandle 可复用 | aclOpExecutor 复用受限（输入缓存问题） |
| NZ 格式 | 支持 ACL_TRANS_NZ | 需 TransData 转换 |
| trans 参数 | ACL_TRANS_N/T/NZ 枚举 | stride/shape 交换或 transposeX 参数 |

---

## 一、GEMM 类接口（FP16/FP32/BF16）

### 1.1 aclblasGemmEx → aclnnMatmul + aclnnMuls + aclnnAdd

```cpp
// ===== 旧接口：aclblasGemmEx =====
// C = alpha * op(A) @ op(B) + beta * C
// transA=N, transB=N, m=256, n=128, k=512, dtype=FP16

aclError aclblasGemmEx_Example() {
    // 1. alpha/beta 需分配设备内存并拷贝
    float hAlpha = 1.0f, hBeta = 0.5f;
    void *dAlpha = nullptr, *dBeta = nullptr;
    aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dBeta, sizeof(float), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

    // 2. 分配矩阵内存
    void *dA = nullptr, *dB = nullptr, *dC = nullptr;
    aclrtMalloc(&dA, 256 * 512 * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB, 512 * 128 * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC, 256 * 128 * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

    // 3. 单次调用完成计算
    aclError ret = aclblasGemmEx(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,  // transA, transB, transC
        256, 128, 512,                           // m, n, k
        dAlpha, dA, -1, ACL_FLOAT16,             // alpha, A, lda, dtypeA
        dB, -1, ACL_FLOAT16,                     // B, ldb, dtypeB
        dBeta, dC, -1, ACL_FLOAT16,              // beta, C, ldc, dtypeC
        ACL_COMPUTE_HIGH_PRECISION, stream);

    // 4. 释放 alpha/beta 设备内存
    aclrtFree(dAlpha);
    aclrtFree(dBeta);

    return ret;
}

// ===== 新接口：组合方案 =====
aclError aclblasGemmEx_Composite_Example() {
    int64_t m = 256, n = 128, k = 512;
    aclDataType dtype = ACL_FLOAT16;
    float hAlpha = 1.0f, hBeta = 0.5f;

    // 1. 分配矩阵内存
    void *dA = nullptr, *dB = nullptr, *dC = nullptr;
    aclrtMalloc(&dA, m * k * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB, k * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

    // 2. 分配中间结果内存
    void *dMatmulOut = nullptr;   // matmul 输出
    void *dMulsOut1 = nullptr;    // alpha * matmul_out
    void *dMulsOut2 = nullptr;    // beta * C
    aclrtMalloc(&dMatmulOut, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dMulsOut1, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dMulsOut2, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

    // ========== Step 1: aclnnMatmul - A @ B ==========
    int64_t shapeA[] = {m, k};       // {256, 512}
    int64_t shapeB[] = {k, n};       // {512, 128}
    int64_t shapeMatmulOut[] = {m, n}; // {256, 128}

    auto tensorA = aclCreateTensor(shapeA, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
    auto tensorB = aclCreateTensor(shapeB, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeB, 2, dB);
    auto tensorMatmulOut = aclCreateTensor(shapeMatmulOut, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeMatmulOut, 2, dMatmulOut);

    uint64_t wsSize1 = 0;
    aclOpExecutor *executor1 = nullptr;
    aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorMatmulOut, 0, &wsSize1, &executor1);
    
    void *ws1 = nullptr;
    if (wsSize1 > 0) {
        aclrtMalloc(&ws1, wsSize1, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnMatmul(ws1, wsSize1, executor1, stream);

    // ========== Step 2: aclnnMuls - alpha * (A @ B) ==========
    auto scalarAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
    auto tensorMulsOut1 = aclCreateTensor(shapeMatmulOut, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeMatmulOut, 2, dMulsOut1);

    uint64_t wsSize2 = 0;
    aclOpExecutor *executor2 = nullptr;
    aclnnMulsGetWorkspaceSize(tensorMatmulOut, scalarAlpha, tensorMulsOut1, &wsSize2, &executor2);
    
    void *ws2 = nullptr;
    if (wsSize2 > 0) {
        aclrtMalloc(&ws2, wsSize2, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnMuls(ws2, wsSize2, executor2, stream);

    // ========== Step 3: aclnnMuls - beta * C ==========
    int64_t shapeC[] = {m, n};
    auto scalarBeta = aclCreateScalar(&hBeta, ACL_FLOAT);
    auto tensorC = aclCreateTensor(shapeC, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeC, 2, dC);
    auto tensorMulsOut2 = aclCreateTensor(shapeC, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeC, 2, dMulsOut2);

    uint64_t wsSize3 = 0;
    aclOpExecutor *executor3 = nullptr;
    aclnnMulsGetWorkspaceSize(tensorC, scalarBeta, tensorMulsOut2, &wsSize3, &executor3);
    
    void *ws3 = nullptr;
    if (wsSize3 > 0) {
        aclrtMalloc(&ws3, wsSize3, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnMuls(ws3, wsSize3, executor3, stream);

    // ========== Step 4: aclnnAdd - alpha*A@B + beta*C ==========
    float hOne = 1.0f;
    auto scalarOne = aclCreateScalar(&hOne, ACL_FLOAT);
    auto tensorOut = aclCreateTensor(shapeC, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeC, 2, dC);  // 原地写回 dC

    uint64_t wsSize4 = 0;
    aclOpExecutor *executor4 = nullptr;
    aclnnAddGetWorkspaceSize(tensorMulsOut1, tensorMulsOut2, scalarOne, tensorOut, &wsSize4, &executor4);
    
    void *ws4 = nullptr;
    if (wsSize4 > 0) {
        aclrtMalloc(&ws4, wsSize4, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnAdd(ws4, wsSize4, executor4, stream);

    // ========== 释放资源 ==========
    aclrtFree(ws1); aclrtFree(ws2); aclrtFree(ws3); aclrtFree(ws4);
    aclrtFree(dMatmulOut); aclrtFree(dMulsOut1); aclrtFree(dMulsOut2);
    
    aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorMatmulOut); aclDestroyTensor(tensorMulsOut1);
    aclDestroyTensor(tensorC); aclDestroyTensor(tensorMulsOut2);
    aclDestroyTensor(tensorOut);
    
    aclDestroyScalar(scalarAlpha); aclDestroyScalar(scalarBeta); aclDestroyScalar(scalarOne);

    return ACL_SUCCESS;
}
```

#### 注意事项

1. **中间内存分配**：需要额外分配 3 个中间缓冲区（matmul_out, muls_out1, muls_out2）
2. **alpha/beta 简化**：无需设备内存分配，直接使用 host aclScalar
3. **workspace 管理**：每个算子独立 workspace，需分别申请和释放
4. **同步问题**：若需要中间结果地址，需 aclrtSynchronizeStream

#### 差异点

| 项目 | aclblas | 组合方案 |
|------|---------|----------|
| 调用次数 | 1 次 | 4 次（4 个算子） |
| 内存开销 | 仅输入/输出 | 需 3 个中间缓冲区 |
| alpha/beta | 设备指针 | host scalar（避免 H2D 拷贝） |

---

### 1.2 transA=T 场景处理

```cpp
// ===== transA=T: A 存储为 {m,k}, 计算时使用 A^T =====
// aclblas: transA=ACL_TRANS_T

aclError aclblasGemmEx_TransA_Example() {
    // aclblas 调用
    aclError ret = aclblasGemmEx(
        ACL_TRANS_T, ACL_TRANS_N, ACL_TRANS_N,  // transA=T
        m, n, k,
        dAlpha, dA, -1, ACL_FLOAT16,
        dB, -1, ACL_FLOAT16,
        dBeta, dC, -1, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION, stream);
    return ret;
}

// ===== 新接口：stride 交换表达转置语义 =====
aclError aclblasGemmEx_TransA_Composite_Example() {
    // 方式1：通过 stride 表达转置
    // A 存储 shape={m,k}, stride=[1, m] 表示行优先但按列读取 → 等价于转置
    int64_t shapeA[] = {k, m};       // 逻辑 shape 交换为 {k, m}
    int64_t strideA[] = {1, m};      // stride=[1,m]，物理存储仍为 {m,k}
    
    auto tensorA = aclCreateTensor(shapeA, 2, dtype, strideA, 0, ACL_FORMAT_ND, shapeA, 2, dA);
    // 其余步骤同上...

    // 方式2：直接交换 shape（需确保物理存储匹配）
    int64_t shapeA_swap[] = {k, m};  // 直接定义为 {k, m}
    auto tensorA_swap = aclCreateTensor(shapeA_swap, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeA_swap, 2, dA);
    
    // 注意：方式2 要求物理存储已经是转置后的布局，否则需先执行 aclnnTranspose
    return ACL_SUCCESS;
}
```

#### trans 处理对照表

| trans 参数 | aclblas | aclnn 处理方式 |
|------------|---------|----------------|
| ACL_TRANS_N | 不转置 | 连续 Tensor（stride=nullptr） |
| ACL_TRANS_T | 转置 | 交换 shape 或设置 stride |
| ACL_TRANS_NZ | NZ 格式 | TransData NZ→ND + 连续 Tensor |

---

### 1.3 NZ 格式处理

```cpp
// ===== aclblas: transA=ACL_TRANS_NZ =====
aclError aclblasGemmEx_NZ_Example() {
    aclError ret = aclblasGemmEx(
        ACL_TRANS_NZ, ACL_TRANS_N, ACL_TRANS_N,
        m, n, k,
        dAlpha, dA_nz, -1, ACL_FLOAT16,  // dA_nz 为 NZ 格式存储
        dB, -1, ACL_FLOAT16,
        dBeta, dC, -1, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION, stream);
    return ret;
}

// ===== 新接口：TransData NZ→ND 转换 =====
aclError aclblasGemmEx_NZ_Composite_Example() {
    // NZ 格式 shape 计算（FP16: BLOCK=16）
    int64_t c0 = 16;  // FP16 block
    int64_t k1 = CeilDiv(k, c0);
    int64_t m1 = CeilDiv(m, 16);
    int64_t shapeA_nz[] = {k1, m1, 16, c0};  // NZ storage shape
    
    // Step 0: NZ → ND 转换
    int64_t shapeA_nd[] = {m, k};
    auto tensorA_nz = aclCreateTensor(shapeA_nz, 4, dtype, nullptr, 0, ACL_FORMAT_FRACTAL_NZ, shapeA_nz, 4, dA_nz);
    auto tensorA_nd = aclCreateTensor(shapeA_nd, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeA_nd, 2, nullptr);
    
    uint64_t wsSizeTrans = 0;
    aclOpExecutor *executorTrans = nullptr;
    aclnnTransDataGetWorkspaceSize(tensorA_nz, tensorA_nd, &wsSizeTrans, &executorTrans);
    
    void *wsTrans = nullptr;
    if (wsSizeTrans > 0) {
        aclrtMalloc(&wsTrans, wsSizeTrans, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnTransData(wsTrans, wsSizeTrans, executorTrans, stream);
    aclrtSynchronizeStream(stream);  // 等待转换完成
    
    // Step 1-4: 同上组合方案，使用 tensorA_nd...

    // Step 5: 输出 ND → NZ（若需要）
    if (transC == ACL_TRANS_NZ) {
        int64_t shapeC_nz[] = {CeilDiv(n, 16), CeilDiv(m, 16), 16, 16};
        auto tensorC_nd = aclCreateTensor(shapeC, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeC, 2, dC);
        auto tensorC_nz = aclCreateTensor(shapeC_nz, 4, dtype, nullptr, 0, ACL_FORMAT_FRACTAL_NZ, shapeC_nz, 4, nullptr);
        
        aclnnTransDataGetWorkspaceSize(tensorC_nd, tensorC_nz, &wsSizeTrans, &executorTrans);
        aclnnTransData(wsTrans, wsSizeTrans, executorTrans, stream);
    }
    
    aclrtFree(wsTrans);
    aclDestroyTensor(tensorA_nz); aclDestroyTensor(tensorA_nd);
    
    return ACL_SUCCESS;
}

// 辅助函数：计算 ceil div
inline int64_t CeilDiv(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}
```

#### NZ 格式注意事项

1. **性能开销**：TransData 转换约 5-15% 性能损失
2. **同步等待**：NZ→ND 后需同步才能获取 ND 地址
3. **block 参数**：FP16 block=16，FP32 block=8，INT8 block=32

---

### 1.4 aclblasHgemm → aclnnMatmul

```cpp
// ===== 旧接口：aclblasHgemm =====
// 固定 FP16 的 GEMM，等价于 aclblasGemmEx(dtype=FP16)

aclFloat16 hAlpha_fp16 = aclFloat16(1.0f);
aclFloat16 hBeta_fp16 = aclFloat16(0.5f);
void *dAlpha_fp16, *dBeta_fp16;
aclrtMalloc(&dAlpha_fp16, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAlpha_fp16, sizeof(aclFloat16), &hAlpha_fp16, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMalloc(&dBeta_fp16, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dBeta_fp16, sizeof(aclFloat16), &hBeta_fp16, ACL_MEMCPY_HOST_TO_DEVICE);

aclError ret = aclblasHgemm(
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    m, n, k,
    (aclFloat16*)dAlpha_fp16, dA, -1,
    dB, -1,
    (aclFloat16*)dBeta_fp16, dC, -1,
    ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(dAlpha_fp16);
aclrtFree(dBeta_fp16);

// ===== 新接口：同 aclblasGemmEx 组合方案，dtype 固定为 FP16 =====
// 完全相同，仅 aclCreateTensor 的 dtype 参数固定为 ACL_FLOAT16
```

#### 差异点

- aclblasHgemm 是 aclblasGemmEx 的 FP16 特化版本
- 组合方案无需特化接口，统一使用 aclnnMatmul

---

## 二、INT8 GEMM 类接口

### 2.1 aclblasS8gemm → aclnnQuantMatmulV5 + aclnnMuls + aclnnAdd

```cpp
// ===== 旧接口：aclblasS8gemm =====
// C(INT32) = alpha(INT32) * op(A(INT8)) @ op(B(INT8)) + beta(INT32) * C(INT32)

aclError aclblasS8gemm_Example() {
    int32_t hAlpha = 1, hBeta = 0;
    void *dAlpha, *dBeta;
    aclrtMalloc(&dAlpha, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dAlpha, sizeof(int32_t), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMalloc(&dBeta, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dBeta, sizeof(int32_t), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

    void *dA = nullptr, *dB = nullptr, *dC = nullptr;
    aclrtMalloc(&dA, m * k * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB, k * n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

    aclError ret = aclblasS8gemm(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        m, n, k,
        (int32_t*)dAlpha, (int8_t*)dA, -1,
        (int8_t*)dB, -1,
        (int32_t*)dBeta, (int32_t*)dC, -1,
        ACL_COMPUTE_HIGH_PRECISION, stream);

    aclrtFree(dAlpha);
    aclrtFree(dBeta);
    return ret;
}

// ===== 新接口：aclnnQuantMatmulV5 组合方案 =====
aclError aclblasS8gemm_Composite_Example() {
    int32_t hAlpha = 1, hBeta = 0;

    // 分配内存
    void *dA = nullptr, *dB = nullptr, *dC = nullptr;
    aclrtMalloc(&dA, m * k * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB, k * n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

    void *dMatmulOut = nullptr, *dMulsOut1 = nullptr, *dMulsOut2 = nullptr;
    aclrtMalloc(&dMatmulOut, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dMulsOut1, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dMulsOut2, m * n * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

    // ========== Step 1: aclnnQuantMatmulV5 - A(INT8) @ B(INT8) → INT32 ==========
    int64_t shapeA[] = {m, k};
    int64_t shapeB[] = {k, n};
    int64_t shapeMatmulOut[] = {m, n};

    auto tensorA = aclCreateTensor(shapeA, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
    auto tensorB = aclCreateTensor(shapeB, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeB, 2, dB);
    auto tensorMatmulOut = aclCreateTensor(shapeMatmulOut, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeMatmulOut, 2, dMatmulOut);

    // QuantMatmulV5 需要的 scale/offset 参数
    // 注意：x2Scale 是必填参数（文档标注"不支持空Tensor"）
    // 对于纯 INT8->INT32 matmul，scale 不参与计算（公式: out = x1@x2）
    // 但 API 仍需传入有效的 x2Scale tensor（FLOAT32, shape=[1], value=1.0）
    float scaleVal = 1.0f;
    void *dX2Scale = nullptr;
    aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    int64_t scaleShape[] = {1};
    aclTensor *tensorX2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scaleShape, 1, dX2Scale);

    aclTensor *tensorX1Scale = nullptr;
    aclTensor *tensorYScale = nullptr;
    aclTensor *tensorX1Offset = nullptr;
    aclTensor *tensorX2Offset = nullptr;
    aclTensor *tensorYOffset = nullptr;
    aclTensor *tensorBias = nullptr;
    int64_t groupSize = 0;

    uint64_t wsSize1 = 0;
    aclOpExecutor *executor1 = nullptr;
    aclnnQuantMatmulV5GetWorkspaceSize(
        tensorA, tensorB,
        tensorX1Scale, tensorX2Scale, tensorYScale,  // x2Scale 必须非空
        tensorX1Offset, tensorX2Offset, tensorYOffset,
        tensorBias,
        false, false,  // transposeX1=false, transposeX2=false
        groupSize,
        tensorMatmulOut,
        &wsSize1, &executor1);

    void *ws1 = nullptr;
    if (wsSize1 > 0) {
        aclrtMalloc(&ws1, wsSize1, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnQuantMatmulV5(ws1, wsSize1, executor1, stream);

    // ========== Step 2: aclnnMuls - alpha(INT32) * matmul_out ==========
    auto scalarAlpha = aclCreateScalar(&hAlpha, ACL_INT32);
    auto tensorMulsOut1 = aclCreateTensor(shapeMatmulOut, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeMatmulOut, 2, dMulsOut1);

    uint64_t wsSize2 = 0;
    aclOpExecutor *executor2 = nullptr;
    aclnnMulsGetWorkspaceSize(tensorMatmulOut, scalarAlpha, tensorMulsOut1, &wsSize2, &executor2);
    
    void *ws2 = nullptr;
    if (wsSize2 > 0) {
        aclrtMalloc(&ws2, wsSize2, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnMuls(ws2, wsSize2, executor2, stream);

    // ========== Step 3: aclnnMuls - beta(INT32) * C ==========
    int64_t shapeC[] = {m, n};
    auto scalarBeta = aclCreateScalar(&hBeta, ACL_INT32);
    auto tensorC = aclCreateTensor(shapeC, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeC, 2, dC);
    auto tensorMulsOut2 = aclCreateTensor(shapeC, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeC, 2, dMulsOut2);

    uint64_t wsSize3 = 0;
    aclOpExecutor *executor3 = nullptr;
    aclnnMulsGetWorkspaceSize(tensorC, scalarBeta, tensorMulsOut2, &wsSize3, &executor3);
    
    void *ws3 = nullptr;
    if (wsSize3 > 0) {
        aclrtMalloc(&ws3, wsSize3, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnMuls(ws3, wsSize3, executor3, stream);

    // ========== Step 4: aclnnAdd - alpha*A@B + beta*C ==========
    int32_t hOne = 1;
    auto scalarOne = aclCreateScalar(&hOne, ACL_INT32);
    auto tensorOut = aclCreateTensor(shapeC, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeC, 2, dC);

    uint64_t wsSize4 = 0;
    aclOpExecutor *executor4 = nullptr;
    aclnnAddGetWorkspaceSize(tensorMulsOut1, tensorMulsOut2, scalarOne, tensorOut, &wsSize4, &executor4);
    
    void *ws4 = nullptr;
    if (wsSize4 > 0) {
        aclrtMalloc(&ws4, wsSize4, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnAdd(ws4, wsSize4, executor4, stream);

    // ========== 释放资源 ==========
    aclrtFree(ws1); aclrtFree(ws2); aclrtFree(ws3); aclrtFree(ws4);
    aclrtFree(dMatmulOut); aclrtFree(dMulsOut1); aclrtFree(dMulsOut2);
    aclrtFree(dX2Scale);

    aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorMatmulOut); aclDestroyTensor(tensorMulsOut1);
    aclDestroyTensor(tensorC); aclDestroyTensor(tensorMulsOut2);
    aclDestroyTensor(tensorOut);
    aclDestroyTensor(tensorX2Scale);

    aclDestroyScalar(scalarAlpha); aclDestroyScalar(scalarBeta); aclDestroyScalar(scalarOne);

    return ACL_SUCCESS;
}
```

#### INT8 差异点

| 项目 | aclblasS8gemm | aclnnQuantMatmulV5 |
|------|---------------|-------------------|
| 输入类型 | INT8 × INT8 | INT8 × INT8 |
| 输出类型 | INT32 | INT32（可配置） |
| trans 参数 | ACL_TRANS_N/T | transposeX1/X2 bool 参数 |
| scale 参数 | 无 | **x2Scale 必填**（FLOAT32=[1], value=1.0），其余 nullptr |
| bias 参数 | 通过 C 输入 | tensorBias 参数 |

#### trans 处理

```cpp
// aclnnQuantMatmulV5 直接支持 trans 参数
aclnnQuantMatmulV5GetWorkspaceSize(
    tensorA, tensorB, ..., 
    true, false,  // transposeX1=true, transposeX2=false
    groupSize, tensorMatmulOut, &wsSize1, &executor1);
```

---

## 三、GEMV 类接口（FP16/FP32/BF16）

### 3.1 aclblasGemvEx → aclnnMatmul(n=1) + aclnnMuls + aclnnAdd

```cpp
// ===== 旧接口：aclblasGemvEx =====
// y = alpha * op(A) @ x + beta * y
// A: {m, n}, x: {n}, y: {m}

aclError aclblasGemvEx_Example() {
    float hAlpha = 1.0f, hBeta = 0.5f;
    void *dAlpha, *dBeta;
    aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dBeta, sizeof(float), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

    void *dA = nullptr, *dX = nullptr, *dY = nullptr;
    aclrtMalloc(&dA, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dX, n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dY, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

    aclError ret = aclblasGemvEx(
        ACL_TRANS_N, m, n,
        dAlpha, dA, -1, ACL_FLOAT16,
        dX, 1, ACL_FLOAT16,
        dBeta, dY, 1, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION, stream);

    aclrtFree(dAlpha);
    aclrtFree(dBeta);
    return ret;
}

// ===== 新接口：GEMV 退化为 GEMM(n=1) =====
aclError aclblasGemvEx_Composite_Example() {
    float hAlpha = 1.0f, hBeta = 0.5f;

    // 分配内存
    void *dA = nullptr, *dX = nullptr, *dY = nullptr;
    aclrtMalloc(&dA, m * n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dX, n * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dY, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

    // 中间结果
    void *dMatmulOut = nullptr, *dMulsOut1 = nullptr, *dMulsOut2 = nullptr;
    aclrtMalloc(&dMatmulOut, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dMulsOut1, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dMulsOut2, m * sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);

    // ========== Step 1: aclnnMatmul - A @ x_vec =====
    // 关键：向量 x unsqueeze 为列矩阵 {n, 1}
    int64_t shapeA[] = {m, n};
    int64_t shapeX_mat[] = {n, 1};      // unsqueeze: {n} → {n, 1}
    int64_t shapeMatmulOut[] = {m, 1};  // matmul 输出: {m, 1}

    auto tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
    auto tensorX_mat = aclCreateTensor(shapeX_mat, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shapeX_mat, 2, dX);
    auto tensorMatmulOut = aclCreateTensor(shapeMatmulOut, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shapeMatmulOut, 2, dMatmulOut);

    uint64_t wsSize1 = 0;
    aclOpExecutor *executor1 = nullptr;
    aclnnMatmulGetWorkspaceSize(tensorA, tensorX_mat, tensorMatmulOut, 0, &wsSize1, &executor1);
    
    void *ws1 = nullptr;
    if (wsSize1 > 0) {
        aclrtMalloc(&ws1, wsSize1, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnMatmul(ws1, wsSize1, executor1, stream);

    // ========== Step 2: aclnnMuls - alpha * matmul_out ==========
    auto scalarAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
    auto tensorMulsOut1 = aclCreateTensor(shapeMatmulOut, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shapeMatmulOut, 2, dMulsOut1);

    uint64_t wsSize2 = 0;
    aclOpExecutor *executor2 = nullptr;
    aclnnMulsGetWorkspaceSize(tensorMatmulOut, scalarAlpha, tensorMulsOut1, &wsSize2, &executor2);
    
    void *ws2 = nullptr;
    if (wsSize2 > 0) {
        aclrtMalloc(&ws2, wsSize2, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnMuls(ws2, wsSize2, executor2, stream);

    // ========== Step 3: aclnnMuls - beta * y ==========
    int64_t shapeY_mat[] = {m, 1};  // y unsqueeze 为 {m, 1}
    auto scalarBeta = aclCreateScalar(&hBeta, ACL_FLOAT);
    auto tensorY_mat = aclCreateTensor(shapeY_mat, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shapeY_mat, 2, dY);
    auto tensorMulsOut2 = aclCreateTensor(shapeY_mat, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shapeY_mat, 2, dMulsOut2);

    uint64_t wsSize3 = 0;
    aclOpExecutor *executor3 = nullptr;
    aclnnMulsGetWorkspaceSize(tensorY_mat, scalarBeta, tensorMulsOut2, &wsSize3, &executor3);
    
    void *ws3 = nullptr;
    if (wsSize3 > 0) {
        aclrtMalloc(&ws3, wsSize3, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnMuls(ws3, wsSize3, executor3, stream);

    // ========== Step 4: aclnnAdd - alpha*A@x + beta*y ==========
    float hOne = 1.0f;
    auto scalarOne = aclCreateScalar(&hOne, ACL_FLOAT);
    auto tensorOut = aclCreateTensor(shapeY_mat, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shapeY_mat, 2, dY);

    uint64_t wsSize4 = 0;
    aclOpExecutor *executor4 = nullptr;
    aclnnAddGetWorkspaceSize(tensorMulsOut1, tensorMulsOut2, scalarOne, tensorOut, &wsSize4, &executor4);
    
    void *ws4 = nullptr;
    if (wsSize4 > 0) {
        aclrtMalloc(&ws4, wsSize4, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnAdd(ws4, wsSize4, executor4, stream);

    // ========== 释放资源 ==========
    aclrtFree(ws1); aclrtFree(ws2); aclrtFree(ws3); aclrtFree(ws4);
    aclrtFree(dMatmulOut); aclrtFree(dMulsOut1); aclrtFree(dMulsOut2);
    
    aclDestroyTensor(tensorA); aclDestroyTensor(tensorX_mat);
    aclDestroyTensor(tensorMatmulOut); aclDestroyTensor(tensorMulsOut1);
    aclDestroyTensor(tensorY_mat); aclDestroyTensor(tensorMulsOut2);
    aclDestroyTensor(tensorOut);
    
    aclDestroyScalar(scalarAlpha); aclDestroyScalar(scalarBeta); aclDestroyScalar(scalarOne);

    return ACL_SUCCESS;
}
```

#### GEMV 关键差异点

| 项目 | aclblasGemvEx | 组合方案 |
|------|---------------|----------|
| 向量维度 | 1D `{n}` | unsqueeze 为 2D `{n, 1}` |
| 输出维度 | 1D `{m}` | 2D `{m, 1}`，可 squeeze 回 1D |
| incx/incy | 支持（但仅支持 1/-1） | 不支持，仅连续 Tensor |
| transA | ACL_TRANS_N/T | stride/shape 交换 |

#### transA=T 场景

```cpp
// transA=T: A 存储为 {m,n}, 计算使用 A^T @ x
// A^T @ x: (m×n)^T @ (n×1) = (n×m) @ (n×1) = (m×1)？不对
// 实际: A^T @ x, A 原始为 m×n, A^T 为 n×m, x 为 n×1
// 结果维度: y = A^T @ x = (n×m) @ (n×1) 错误！应该是 y = A^T @ x = (n×m) @ n
// 修正: aclblas transA=T 时, A 的参数 m,n 含义:
//   aclblasGemvEx(transA=T, m, n): 
//   - 若 transA=N: y(m) = A(m,n) @ x(n)
//   - 若 transA=T: y(n) = A(m,n)^T @ x(m) = A^T(n,m) @ x(m)

// 新接口处理：
int64_t shapeA[] = {n, m};  // transA=T → 逻辑 shape 为 {n, m}
int64_t strideA[] = {1, m}; // stride 表示转置语义
int64_t shapeX_mat[] = {m, 1};  // x 长度为 m（transA=T 时）
int64_t shapeY_mat[] = {n, 1};  // y 长度为 n
```

---

### 3.2 aclblasHgemv → aclnnMatmul(n=1)

```cpp
// ===== 旧接口：aclblasHgemv =====
// 固定 FP16 的 GEMV，等价于 aclblasGemvEx(dtype=FP16)

aclFloat16 hAlpha_fp16 = aclFloat16(1.0f);
aclFloat16 hBeta_fp16 = aclFloat16(0.5f);
void *dAlpha_fp16, *dBeta_fp16;
aclrtMalloc(&dAlpha_fp16, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAlpha_fp16, sizeof(aclFloat16), &hAlpha_fp16, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMalloc(&dBeta_fp16, sizeof(aclFloat16), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dBeta_fp16, sizeof(aclFloat16), &hBeta_fp16, ACL_MEMCPY_HOST_TO_DEVICE);

aclError ret = aclblasHgemv(
    ACL_TRANS_N, m, n,
    (aclFloat16*)dAlpha_fp16, dA, -1,
    dX, 1,
    (aclFloat16*)dBeta_fp16, dY, 1,
    ACL_COMPUTE_HIGH_PRECISION, stream);

aclrtFree(dAlpha_fp16);
aclrtFree(dBeta_fp16);

// ===== 新接口：同 aclblasGemvEx 组合方案 =====
// dtype 固定为 ACL_FLOAT16
```

---

## 四、INT8 GEMV 类接口

### 4.1 aclblasS8gemv → aclnnQuantMatmulV5(n=1) + aclnnMuls + aclnnAdd

```cpp
// ===== 旧接口：aclblasS8gemv =====
// y(INT32) = alpha(INT32) * op(A(INT8)) @ x(INT8) + beta(INT32) * y(INT32)

aclError aclblasS8gemv_Example() {
    int32_t hAlpha = 1, hBeta = 0;
    void *dAlpha, *dBeta;
    aclrtMalloc(&dAlpha, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dAlpha, sizeof(int32_t), &hAlpha, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMalloc(&dBeta, sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dBeta, sizeof(int32_t), &hBeta, ACL_MEMCPY_HOST_TO_DEVICE);

    int8_t *dA = nullptr, *dX = nullptr;
    int32_t *dY = nullptr;
    aclrtMalloc(&dA, m * n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dX, n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dY, m * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

    aclError ret = aclblasS8gemv(
        ACL_TRANS_N, m, n,
        (int32_t*)dAlpha, dA, -1,
        dX, 1,
        (int32_t*)dBeta, dY, 1,
        ACL_COMPUTE_HIGH_PRECISION, stream);

    aclrtFree(dAlpha);
    aclrtFree(dBeta);
    return ret;
}

// ===== 新接口：aclnnQuantMatmulV5 组合方案 =====
aclError aclblasS8gemv_Composite_Example() {
    int32_t hAlpha = 1, hBeta = 0;

    // 分配内存
    int8_t *dA = nullptr, *dX = nullptr;
    int32_t *dY = nullptr;
    aclrtMalloc(&dA, m * n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dX, n * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dY, m * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

    void *dMatmulOut = nullptr, *dMulsOut1 = nullptr, *dMulsOut2 = nullptr;
    aclrtMalloc(&dMatmulOut, m * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dMulsOut1, m * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dMulsOut2, m * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);

    // ========== Step 1: aclnnQuantMatmulV5 - A(INT8) @ x(INT8) → INT32 ==========
    // x unsqueeze 为列矩阵 {n, 1}
    int64_t shapeA[] = {m, n};
    int64_t shapeX_mat[] = {n, 1};
    int64_t shapeMatmulOut[] = {m, 1};

    auto tensorA = aclCreateTensor(shapeA, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
    auto tensorX_mat = aclCreateTensor(shapeX_mat, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeX_mat, 2, dX);
    auto tensorMatmulOut = aclCreateTensor(shapeMatmulOut, 2, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, shapeMatmulOut, 2, dMatmulOut);

    // scale/offset 参数 — 注意：x2Scale 是必填参数（不支持空Tensor）
    // 纯 INT8->INT32 场景 scale 不参与计算，但需传入有效 tensor
    float scaleVal = 1.0f;
    void *dX2Scale = nullptr;
    aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    int64_t scaleShape[] = {1};
    aclTensor *tensorX2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scaleShape, 1, dX2Scale);

    aclTensor *tensorX1Scale = nullptr;
    aclTensor *tensorYScale = nullptr;
    aclTensor *tensorX1Offset = nullptr;
    aclTensor *tensorX2Offset = nullptr;
    aclTensor *tensorYOffset = nullptr;
    aclTensor *tensorBias = nullptr;
    int64_t groupSize = 0;

    uint64_t wsSize1 = 0;
    aclOpExecutor *executor1 = nullptr;
    aclnnQuantMatmulV5GetWorkspaceSize(
        tensorA, tensorX_mat,
        tensorX1Scale, tensorX2Scale, tensorYScale,  // x2Scale 必须非空
        tensorX1Offset, tensorX2Offset, tensorYOffset,
        tensorBias,
        false, false,
        groupSize,
        tensorMatmulOut,
        &wsSize1, &executor1);
    
    void *ws1 = nullptr;
    if (wsSize1 > 0) {
        aclrtMalloc(&ws1, wsSize1, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnQuantMatmulV5(ws1, wsSize1, executor1, stream);

    // ========== Step 2-4: 同 GEMV 组合方案，dtype=INT32 ==========

    return ACL_SUCCESS;
}
```

---

## 五、Handle 创建类接口

### 5.1 aclblasCreateHandleForGemmEx → executor 复用（受限）

```cpp
// ===== 旧接口：aclblasCreateHandleForGemmEx =====
// 预编译 handle，后续通过 aclopExecWithHandle 执行，多组数据复用

aclopHandle *handle = nullptr;
aclblasCreateHandleForGemmEx(
    ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
    m, n, k,
    ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
    ACL_COMPUTE_HIGH_PRECISION, &handle);

// 多次执行不同数据
for (int i = 0; i < batchCount; ++i) {
    // 更新 dA/dB/dC 指向当前 batch 数据
    aclopExecWithHandle(handle, numInputs, inputDescs, inputs,
                        numOutputs, outputDescs, outputs,
                        attrs, stream);
}
aclopDestroyHandle(handle);

// ===== 新接口：executor 无法完全复用 =====
// 重要限制：aclnn executor 在 GetWorkspaceSize 时缓存输入 Tensor C
// 复用时，输入 C 值始终为创建时的初始值，无法实现累加语义

// 方案A：每次重建 executor（适用于独立 batch 场景）
for (int i = 0; i < batchCount; ++i) {
    // 每次重建 executor
    aclOpExecutor *executor1 = nullptr;
    aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorMatmulOut, 0, &wsSize1, &executor1);
    aclnnMatmul(ws1, wsSize1, executor1, stream);
    // ... 后续步骤
}

// 方案B：Tensor 描述符复用（shape/dtype 固定，仅数据指针变化）
// 注意：aclTensor 在创建时绑定 devAddr，无法动态切换
// 若需切换数据，需重新创建 Tensor 或使用 ViewCopy

// 预分配 workspace（最大值）
uint64_t maxWsSize = 0;
for (int i = 0; i < batchCount; ++i) {
    // 估算最大 workspace
    uint64_t wsSize = EstimateMaxWorkspace(m, n, k, dtype);
    maxWsSize = std::max(maxWsSize, wsSize);
}
void *ws = nullptr;
aclrtMalloc(&ws, maxWsSize, ACL_MEM_MALLOC_HUGE_FIRST);

for (int i = 0; i < batchCount; ++i) {
    // 使用预分配 workspace，但需重建 executor
    aclOpExecutor *executor = nullptr;
    aclnnMatmulGetWorkspaceSize(..., &wsSize, &executor);
    aclnnMatmul(ws, wsSize, executor, stream);
}

aclrtFree(ws);
```

#### Handle 接口差异点

| 项目 | aclblas Handle | aclnn Executor |
|------|----------------|----------------|
| 复用能力 | 多组数据复用 | 复用受限（输入缓存） |
| 累加语义 | 支持 C += A@B | 不支持（C 值被缓存） |
| 数据切换 | aclopExecWithHandle 可切换 | 需重建 Tensor 或 ViewCopy |

---

## 六、总结：接口映射表

| # | aclblas 接口 | 组合方案 | 核心算子 | trans 处理 | NZ 处理 |
|---|-------------|----------|----------|-----------|---------|
| 1 | aclblasGemmEx | Matmul + Muls + Muls + Add | aclnnMatmul | stride/shape | TransData |
| 2 | aclblasHgemm | 同上 | aclnnMatmul | 同上 | TransData |
| 3 | aclblasS8gemm | QuantMatmulV5 + Muls + Muls + Add | aclnnQuantMatmulV5 | transposeX1/X2 | TransData |
| 4 | aclblasGemvEx | Matmul(n=1) + Muls + Muls + Add | aclnnMatmul | 同上 + unsqueeze | TransData |
| 5 | aclblasHgemv | 同上 | aclnnMatmul | 同上 | TransData |
| 6 | aclblasS8gemv | QuantMatmulV5(n=1) + Muls + Muls + Add | aclnnQuantMatmulV5 | 同上 | TransData |
| 7-12 | CreateHandleFor* | executor 复用受限 | 同上 | 同上 | TransData |

---

## 七、性能影响评估

| 场景 | 性能影响 | 说明 |
|------|----------|------|
| ND 格式 | 需实测 | 4 次算子调用 vs 1 次 aclopExecuteV2 |
| NZ 格式 | +5-15% | TransData 格式转换开销 |
| executor 复用 | 无法累加 | 每次需重建，GetWorkspaceSize ~440ms |
| alpha/beta 动态值 | D2H 拷贝 | 若为设备侧动态值，需同步读取 |

---

## 八、常见问题 FAQ

### Q1: 为什么不能直接用 aclnnGemm 替换？

**A**: aclnnGemm 约束太多：
- 仅支持 FP16/FP32/BF16，不支持 INT8
- 仅支持 ND 格式，不支持 NZ
- executor 缓存问题导致无法累加
- 无 transC 参数

组合方案（Matmul + Muls + Add）更灵活，覆盖所有场景。

### Q2: 如何处理 incx/incy 参数？

**A**: aclblas 的 incx/incy 仅支持 1 和 -1（连续和非连续），aclnn 仅支持连续 Tensor。非连续场景需先 Contiguous 转换。

### Q3: executor 缓存问题如何解决？

**A**:
- 独立 batch 场景：每次重建 executor
- 累加场景：无法通过 executor 复用实现，需每次重新创建
- 性能优化：预分配 workspace，仅重建 executor

### Q5: aclnnQuantMatmulV5 纯 INT8 场景 scale 如何配置？

**A**: x2Scale 是必填参数（文档明确标注"不支持空Tensor"）。纯 INT8×INT8→INT32 场景下 scale 不参与计算（公式: out = x1@x2），但仍需传入：
```cpp
float scaleVal = 1.0f;
void *dX2Scale = nullptr;
aclrtMalloc(&dX2Scale, sizeof(float), ...);
aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float), ...);
int64_t scaleShape[] = {1};
aclTensor *x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scaleShape, 1, dX2Scale);
// 调用时: x1Scale=nullptr, x2Scale=tensorX2Scale, yScale=nullptr, groupSize=0
```

### Q4: alpha/beta 为设备侧动态值怎么办？

**A**: 需要 D2H 拷贝读取 host 值：
```cpp
float hAlpha;
aclrtMemcpy(&hAlpha, sizeof(float), dAlpha, ACL_MEMCPY_DEVICE_TO_HOST);
auto scalarAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
```
高频场景可能引入同步开销。

---

## 附录：aclnn 接口签名速查

### aclnnMatmul
```cpp
aclnnStatus aclnnMatmulGetWorkspaceSize(
    const aclTensor* self, const aclTensor* mat2, aclTensor* out,
    int8_t cubeMathType, uint64_t* workspaceSize, aclOpExecutor** executor);
```

### aclnnQuantMatmulV5
```cpp
aclnnStatus aclnnQuantMatmulV5GetWorkspaceSize(
    const aclTensor *x1, const aclTensor *x2,
    const aclTensor *x1Scale, const aclTensor *x2Scale,
    const aclTensor *yScale, const aclTensor *x1Offset,
    const aclTensor *x2Offset, const aclTensor *yOffset,
    const aclTensor *bias, bool transposeX1, bool transposeX2,
    int64_t groupSize, aclTensor *out,
    uint64_t *workspaceSize, aclOpExecutor **executor);
```

### aclnnMuls
```cpp
aclnnStatus aclnnMulsGetWorkspaceSize(
    const aclTensor* self, const aclScalar* other, aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor);
```

### aclnnAdd
```cpp
aclnnStatus aclnnAddGetWorkspaceSize(
    const aclTensor* self, const aclTensor* other, const aclScalar* alpha,
    aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor);
```

### aclnnTransData
```cpp
aclnnStatus aclnnTransDataGetWorkspaceSize(
    const aclTensor* self, aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor);
```