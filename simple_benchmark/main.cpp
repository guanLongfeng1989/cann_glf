#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <new>
#include <chrono>

#include "acl/acl.h"
#include "acl/ops/acl_cblas.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_gemm.h"
#include "aclnnop/aclnn_addmv.h"

// 全局变量
aclrtStream g_stream = nullptr;

// GEMM 测试：返回 aclblas 平均耗时(ms)，并输出结果到 outputC1
// warmupIters/timedIters: 预热和计时迭代次数（精度对比时 warmupIters=0, timedIters=1）
static bool RunGemmAclblas(int m, int n, int k,
                           const uint16_t* hostA, const uint16_t* hostB, const uint16_t* hostC,
                           uint16_t* outputC1, float& avgMs,
                           int warmupIters = 10, int timedIters = 100);
static bool RunGemmAclnn(int m, int n, int k,
                         const uint16_t* hostA, const uint16_t* hostB, const uint16_t* hostC,
                         uint16_t* outputC2, float& avgMs, float& prepareMs,
                         int warmupIters = 10, int timedIters = 100);
// aclblas 两段式：CreateHandle + ExecWithHandle
static bool RunGemmAclblasWithHandle(int m, int n, int k,
                                      const uint16_t* hostA, const uint16_t* hostB, const uint16_t* hostC,
                                      uint16_t* outputC, float& avgMs, float& prepareMs,
                                      int warmupIters = 0, int timedIters = 1);

// GEMV 测试
static bool RunGemvAclblas(int m, int n,
                           const uint16_t* hostA, const uint16_t* hostX, const uint16_t* hostY,
                           uint16_t* outputY1, float& avgMs);
static bool RunGemvAclnn(int m, int n,
                         const uint16_t* hostA, const uint16_t* hostX, const uint16_t* hostY,
                         uint16_t* outputY2, float& avgMs);

// 辅助函数：FP16 随机数生成（转换为 uint16_t 存储）
static uint16_t RandomFp16() {
    float f = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;  // [-1, 1]
    return aclFloatToFloat16(f);
}

// 辅助函数：计算两个 FP16 数组的最大绝对误差
static float CheckPrecision(const uint16_t* a, const uint16_t* b, int count) {
    float maxErr = 0.0f;
    for (int i = 0; i < count; i++) {
        float fa = aclFloat16ToFloat(a[i]);
        float fb = aclFloat16ToFloat(b[i]);
        float err = fabs(fa - fb);
        if (err > maxErr) {
            maxErr = err;
        }
    }
    return maxErr;
}

// 辅助函数：打印 FP16 数组的前 N 个元素（转为 float 显示）
static void PrintFirstN(const uint16_t* data, int count, int n, const std::string& label) {
    std::cout << "  " << label << " [";
    int k = (n < count) ? n : count;
    for (int i = 0; i < k; i++) {
        std::cout << aclFloat16ToFloat(data[i]);
        if (i < k - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
}

static aclTensor* Create2DFp16Tensor(int64_t dim0, int64_t dim1, void* dataPtr) {
    int64_t shape[2] = {dim0, dim1};
    int64_t strides[2] = {dim1, 1};

    return aclCreateTensor(shape, 2, ACL_FLOAT16, strides, 0,
                           ACL_FORMAT_ND, shape, 2, dataPtr);
}

static aclTensor* Create1DFp16Tensor(int64_t dim0, void* dataPtr) {
    int64_t shape[1] = {dim0};
    int64_t strides[1] = {1};

    return aclCreateTensor(shape, 1, ACL_FLOAT16, strides, 0,
                           ACL_FORMAT_ND, shape, 1, dataPtr);
}

static bool RunGemmAclblas(int m, int n, int k,
                           const uint16_t* hostA, const uint16_t* hostB, const uint16_t* hostC,
                           uint16_t* outputC1, float& avgMs,
                           int warmupIters, int timedIters) {
    void* devA = nullptr;
    void* devB = nullptr;
    void* devC = nullptr;
    void* devAlpha = nullptr;
    void* devBeta = nullptr;

    size_t sizeA = m * k * sizeof(uint16_t);
    size_t sizeB = k * n * sizeof(uint16_t);
    size_t sizeC = m * n * sizeof(uint16_t);

    if (aclrtMalloc(&devA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devAlpha, sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devBeta, sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr << "    [ERROR] aclrtMalloc failed" << std::endl;
        if (devA) aclrtFree(devA);
        if (devB) aclrtFree(devB);
        if (devC) aclrtFree(devC);
        if (devAlpha) aclrtFree(devAlpha);
        if (devBeta) aclrtFree(devBeta);
        return false;
    }

    uint16_t alphaFp16 = aclFloatToFloat16(1.0f);
    uint16_t betaFp16 = aclFloatToFloat16(1.0f);

    aclrtMemcpy(devA, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devB, sizeB, hostB, sizeB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devC, sizeC, hostC, sizeC, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devAlpha, sizeof(uint16_t), &alphaFp16, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devBeta, sizeof(uint16_t), &betaFp16, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);

    for (int i = 0; i < warmupIters; i++) {
        aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                      m, n, k,
                      devAlpha, devA, -1, ACL_FLOAT16,
                      devB, -1, ACL_FLOAT16,
                      devBeta, devC, -1, ACL_FLOAT16,
                      ACL_COMPUTE_HIGH_PRECISION, g_stream);
    }
    aclrtSynchronizeStream(g_stream);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < timedIters; i++) {
        aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                      m, n, k,
                      devAlpha, devA, -1, ACL_FLOAT16,
                      devB, -1, ACL_FLOAT16,
                      devBeta, devC, -1, ACL_FLOAT16,
                      ACL_COMPUTE_HIGH_PRECISION, g_stream);
    }
    aclrtSynchronizeStream(g_stream);
    auto t1 = std::chrono::steady_clock::now();
    float elapsedMs = std::chrono::duration<float, std::milli>(t1 - t0).count();
    avgMs = (timedIters > 0) ? (elapsedMs / static_cast<float>(timedIters)) : 0.0f;

    aclrtMemcpy(outputC1, sizeC, devC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtSynchronizeStream(g_stream);

    aclrtFree(devA);
    aclrtFree(devB);
    aclrtFree(devC);
    aclrtFree(devAlpha);
    aclrtFree(devBeta);

    return true;
}

static bool RunGemmAclnn(int m, int n, int k,
                         const uint16_t* hostA, const uint16_t* hostB, const uint16_t* hostC,
                         uint16_t* outputC2, float& avgMs, float& prepareMs,
                         int warmupIters, int timedIters) {
    void* devA = nullptr;
    void* devB = nullptr;
    void* devC = nullptr;
    void* workspace = nullptr;

    size_t sizeA = m * k * sizeof(uint16_t);
    size_t sizeB = k * n * sizeof(uint16_t);
    size_t sizeC = m * n * sizeof(uint16_t);

    if (aclrtMalloc(&devA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr << "    [ERROR] aclrtMalloc failed" << std::endl;
        if (devA) aclrtFree(devA);
        if (devB) aclrtFree(devB);
        if (devC) aclrtFree(devC);
        return false;
    }

    aclrtMemcpy(devA, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devB, sizeB, hostB, sizeB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devC, sizeC, hostC, sizeC, ACL_MEMCPY_HOST_TO_DEVICE);

    aclTensor* tensorA = Create2DFp16Tensor(m, k, devA);
    aclTensor* tensorB = Create2DFp16Tensor(k, n, devB);
    aclTensor* tensorC = Create2DFp16Tensor(m, n, devC);

    float alpha = 1.0f;
    float beta = 1.0f;
    int64_t transA = 0;
    int64_t transB = 0;
    int64_t cubeMathType = -1;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto t0 = std::chrono::steady_clock::now();
    aclnnStatus aclnnRet = aclnnGemmGetWorkspaceSize(tensorA, tensorB, tensorC,
                                                     alpha, beta, transA, transB, tensorC,
                                                     cubeMathType, &workspaceSize, &executor);
    if (aclnnRet != OK) {
        std::cerr << "    [ERROR] aclnnGemmGetWorkspaceSize failed, ret=" << aclnnRet << std::endl;
        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC);
        aclrtFree(devA);
        aclrtFree(devB);
        aclrtFree(devC);
        return false;
    }

    if (workspaceSize > 0) {
        if (aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            std::cerr << "    [ERROR] aclrtMalloc for workspace failed" << std::endl;
            aclDestroyTensor(tensorA);
            aclDestroyTensor(tensorB);
            aclDestroyTensor(tensorC);
            aclrtFree(devA);
            aclrtFree(devB);
            aclrtFree(devC);
            return false;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    prepareMs = std::chrono::duration<float, std::milli>(t1 - t0).count();

    for (int i = 0; i < warmupIters; i++) {
        aclnnGemm(workspace, workspaceSize, executor, g_stream);
    }
    aclrtSynchronizeStream(g_stream);

    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < timedIters; i++) {
        aclnnGemm(workspace, workspaceSize, executor, g_stream);
    }
    aclrtSynchronizeStream(g_stream);
    auto t3 = std::chrono::steady_clock::now();
    float elapsedMs = std::chrono::duration<float, std::milli>(t3 - t2).count();
    avgMs = (timedIters > 0) ? (elapsedMs / static_cast<float>(timedIters)) : 0.0f;

    aclrtMemcpy(outputC2, sizeC, devC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtSynchronizeStream(g_stream);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorC);
    aclrtFree(devA);
    aclrtFree(devB);
    aclrtFree(devC);

    return true;
}

// aclblas 两段式 GEMM: CreateHandle + ExecWithHandle
// 类似 aclnn 的 GetWorkspaceSize + Execute 模型
static bool RunGemmAclblasWithHandle(int m, int n, int k,
                                     const uint16_t* hostA, const uint16_t* hostB, const uint16_t* hostC,
                                     uint16_t* outputC, float& avgMs, float& prepareMs,
                                     int warmupIters, int timedIters) {
    void* devA = nullptr;
    void* devB = nullptr;
    void* devC = nullptr;
    void* devAlpha = nullptr;
    void* devBeta = nullptr;
    aclopHandle* handle = nullptr;

    size_t sizeA = static_cast<size_t>(m) * k * sizeof(uint16_t);
    size_t sizeB = static_cast<size_t>(k) * n * sizeof(uint16_t);
    size_t sizeC = static_cast<size_t>(m) * n * sizeof(uint16_t);

    if (aclrtMalloc(&devA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devAlpha, sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devBeta, sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr << "    [ERROR] aclrtMalloc failed" << std::endl;
        if (devA) aclrtFree(devA);
        if (devB) aclrtFree(devB);
        if (devC) aclrtFree(devC);
        if (devAlpha) aclrtFree(devAlpha);
        if (devBeta) aclrtFree(devBeta);
        return false;
    }

    uint16_t alphaFp16 = aclFloatToFloat16(1.0f);
    uint16_t betaFp16 = aclFloatToFloat16(1.0f);

    aclrtMemcpy(devA, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devB, sizeB, hostB, sizeB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devC, sizeC, hostC, sizeC, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devAlpha, sizeof(uint16_t), &alphaFp16, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devBeta, sizeof(uint16_t), &betaFp16, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);

    // ---- Phase 1: 创建 Handle（预编译） ----
    auto t0 = std::chrono::steady_clock::now();
    aclError ret = aclblasCreateHandleForGemmEx(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        m, n, k,
        ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION, &handle);
    if (ret != ACL_SUCCESS || handle == nullptr) {
        std::cerr << "    [ERROR] aclblasCreateHandleForGemmEx failed, ret=" << ret << std::endl;
        aclrtFree(devA); aclrtFree(devB); aclrtFree(devC); aclrtFree(devAlpha); aclrtFree(devBeta);
        return false;
    }
    auto t1 = std::chrono::steady_clock::now();
    prepareMs = std::chrono::duration<float, std::milli>(t1 - t0).count();

    // 创建 aclDataBuffer（可复用）
    aclDataBuffer* dataA = aclCreateDataBuffer(devA, sizeA);
    aclDataBuffer* dataB = aclCreateDataBuffer(devB, sizeB);
    aclDataBuffer* dataCbuf = aclCreateDataBuffer(devC, sizeC);
    aclDataBuffer* dataAlphaBuf = aclCreateDataBuffer(devAlpha, sizeof(uint16_t));
    aclDataBuffer* dataBetaBuf = aclCreateDataBuffer(devBeta, sizeof(uint16_t));
    if (!dataA || !dataB || !dataCbuf || !dataAlphaBuf || !dataBetaBuf) {
        std::cerr << "    [ERROR] aclCreateDataBuffer failed" << std::endl;
        if (dataA) aclDestroyDataBuffer(dataA);
        if (dataB) aclDestroyDataBuffer(dataB);
        if (dataCbuf) aclDestroyDataBuffer(dataCbuf);
        if (dataAlphaBuf) aclDestroyDataBuffer(dataAlphaBuf);
        if (dataBetaBuf) aclDestroyDataBuffer(dataBetaBuf);
        aclopDestroyHandle(handle);
        aclrtFree(devA); aclrtFree(devB); aclrtFree(devC); aclrtFree(devAlpha); aclrtFree(devBeta);
        return false;
    }

    const int numInputs = 5;
    const int numOutputs = 1;
    const aclDataBuffer* inputs[] = {dataA, dataB, dataCbuf, dataAlphaBuf, dataBetaBuf};
    aclDataBuffer* outputs[] = {dataCbuf};

    // ---- Phase 2a: Warmup ----
    for (int i = 0; i < warmupIters; i++) {
        aclopExecWithHandle(handle, numInputs, inputs, numOutputs, outputs, g_stream);
    }
    aclrtSynchronizeStream(g_stream);

    // ---- Phase 2b: 计时执行 ----
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < timedIters; i++) {
        aclopExecWithHandle(handle, numInputs, inputs, numOutputs, outputs, g_stream);
    }
    aclrtSynchronizeStream(g_stream);
    auto t3 = std::chrono::steady_clock::now();
    float elapsedMs = std::chrono::duration<float, std::milli>(t3 - t2).count();
    avgMs = (timedIters > 0) ? (elapsedMs / static_cast<float>(timedIters)) : 0.0f;

    aclrtMemcpy(outputC, sizeC, devC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtSynchronizeStream(g_stream);

    // 清理
    aclDestroyDataBuffer(dataA);
    aclDestroyDataBuffer(dataB);
    aclDestroyDataBuffer(dataCbuf);
    aclDestroyDataBuffer(dataAlphaBuf);
    aclDestroyDataBuffer(dataBetaBuf);
    aclopDestroyHandle(handle);
    aclrtFree(devA);
    aclrtFree(devB);
    aclrtFree(devC);
    aclrtFree(devAlpha);
    aclrtFree(devBeta);

    return true;
}

static bool RunGemvAclblas(int m, int n,
                           const uint16_t* hostA, const uint16_t* hostX, const uint16_t* hostY,
                           uint16_t* outputY1, float& avgMs) {
    void* devA = nullptr;
    void* devX = nullptr;
    void* devY = nullptr;
    void* devAlpha = nullptr;
    void* devBeta = nullptr;

    size_t sizeA = m * n * sizeof(uint16_t);
    size_t sizeX = n * sizeof(uint16_t);
    size_t sizeY = m * sizeof(uint16_t);

    if (aclrtMalloc(&devA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devX, sizeX, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devY, sizeY, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devAlpha, sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devBeta, sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr << "    [ERROR] aclrtMalloc failed" << std::endl;
        if (devA) aclrtFree(devA);
        if (devX) aclrtFree(devX);
        if (devY) aclrtFree(devY);
        if (devAlpha) aclrtFree(devAlpha);
        if (devBeta) aclrtFree(devBeta);
        return false;
    }

    uint16_t alphaFp16 = aclFloatToFloat16(1.0f);
    uint16_t betaFp16 = aclFloatToFloat16(1.0f);

    aclrtMemcpy(devA, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devX, sizeX, hostX, sizeX, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devY, sizeY, hostY, sizeY, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devAlpha, sizeof(uint16_t), &alphaFp16, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devBeta, sizeof(uint16_t), &betaFp16, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);

    for (int i = 0; i < 10; i++) {
        aclblasGemvEx(ACL_TRANS_N, m, n,
                      devAlpha, devA, -1, ACL_FLOAT16,
                      devX, -1, ACL_FLOAT16,
                      devBeta, devY, -1, ACL_FLOAT16,
                      ACL_COMPUTE_HIGH_PRECISION, g_stream);
    }
    aclrtSynchronizeStream(g_stream);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; i++) {
        aclblasGemvEx(ACL_TRANS_N, m, n,
                      devAlpha, devA, -1, ACL_FLOAT16,
                      devX, -1, ACL_FLOAT16,
                      devBeta, devY, -1, ACL_FLOAT16,
                      ACL_COMPUTE_HIGH_PRECISION, g_stream);
    }
    aclrtSynchronizeStream(g_stream);
    auto t1 = std::chrono::steady_clock::now();
    avgMs = std::chrono::duration<float, std::milli>(t1 - t0).count() / 100.0f;

    aclrtMemcpy(outputY1, sizeY, devY, sizeY, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtSynchronizeStream(g_stream);

    aclrtFree(devA);
    aclrtFree(devX);
    aclrtFree(devY);
    aclrtFree(devAlpha);
    aclrtFree(devBeta);

    return true;
}

static bool RunGemvAclnn(int m, int n,
                         const uint16_t* hostA, const uint16_t* hostX, const uint16_t* hostY,
                         uint16_t* outputY2, float& avgMs) {
    void* devA = nullptr;
    void* devX = nullptr;
    void* devY = nullptr;
    void* workspace = nullptr;

    size_t sizeA = m * n * sizeof(uint16_t);
    size_t sizeX = n * sizeof(uint16_t);
    size_t sizeY = m * sizeof(uint16_t);

    avgMs = 0.0f;

    if (aclrtMalloc(&devA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devX, sizeX, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&devY, sizeY, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr << "    [ERROR] aclrtMalloc failed" << std::endl;
        if (devA) aclrtFree(devA);
        if (devX) aclrtFree(devX);
        if (devY) aclrtFree(devY);
        return false;
    }

    aclrtMemcpy(devA, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devX, sizeX, hostX, sizeX, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devY, sizeY, hostY, sizeY, ACL_MEMCPY_HOST_TO_DEVICE);

    aclTensor* tensorA = Create2DFp16Tensor(m, n, devA);
    aclTensor* tensorX = Create1DFp16Tensor(n, devX);
    aclTensor* tensorY = Create1DFp16Tensor(m, devY);
    aclTensor* tensorOut = Create1DFp16Tensor(m, devY);

    float alphaVal = 1.0f;
    float betaVal = 1.0f;
    aclScalar* alpha = aclCreateScalar(&alphaVal, ACL_FLOAT);
    aclScalar* beta = aclCreateScalar(&betaVal, ACL_FLOAT);
    int8_t cubeMathType = -1;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclnnRet = aclnnAddmvGetWorkspaceSize(tensorY, tensorA, tensorX,
                                                     alpha, beta, tensorOut,
                                                     cubeMathType, &workspaceSize, &executor);
    if (aclnnRet != OK) {
        std::cerr << "    [ERROR] aclnnAddmvGetWorkspaceSize failed, ret=" << aclnnRet << std::endl;
        aclDestroyScalar(alpha);
        aclDestroyScalar(beta);
        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorX);
        aclDestroyTensor(tensorY);
        aclDestroyTensor(tensorOut);
        aclrtFree(devA);
        aclrtFree(devX);
        aclrtFree(devY);
        return false;
    }

    if (workspaceSize > 0) {
        if (aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            std::cerr << "    [ERROR] aclrtMalloc for workspace failed" << std::endl;
            aclDestroyScalar(alpha);
            aclDestroyScalar(beta);
            aclDestroyTensor(tensorA);
            aclDestroyTensor(tensorX);
            aclDestroyTensor(tensorY);
            aclDestroyTensor(tensorOut);
            aclrtFree(devA);
            aclrtFree(devX);
            aclrtFree(devY);
            return false;
        }
    }

    for (int i = 0; i < 10; i++) {
        aclnnAddmv(workspace, workspaceSize, executor, g_stream);
    }
    aclrtSynchronizeStream(g_stream);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; i++) {
        aclnnAddmv(workspace, workspaceSize, executor, g_stream);
    }
    aclrtSynchronizeStream(g_stream);
    auto t1 = std::chrono::steady_clock::now();
    avgMs = std::chrono::duration<float, std::milli>(t1 - t0).count() / 100.0f;

    aclrtMemcpy(outputY2, sizeY, devY, sizeY, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtSynchronizeStream(g_stream);

    if (workspace) aclrtFree(workspace);
    aclDestroyScalar(alpha);
    aclDestroyScalar(beta);
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorX);
    aclDestroyTensor(tensorY);
    aclDestroyTensor(tensorOut);
    aclrtFree(devA);
    aclrtFree(devX);
    aclrtFree(devY);

    return true;
}

// ACL 初始化，返回 aclopSetModelDir 耗时(ms)
static bool InitializeAcl(const char* omModelPath, float& omLoadMs) {
    omLoadMs = 0.0f;
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[ERROR] aclInit failed, ret=" << ret << std::endl;
        return false;
    }

    int deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[ERROR] aclrtSetDevice failed, ret=" << ret << std::endl;
        aclFinalize();
        return false;
    }

    ret = aclrtCreateStream(&g_stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[ERROR] aclrtCreateStream failed, ret=" << ret << std::endl;
        aclrtResetDevice(deviceId);
        aclFinalize();
        return false;
    }

    // 初始化 ACLNN 框架
    aclnnStatus nnRet = aclnnInit(nullptr);
    if (nnRet != OK) {
        std::cerr << "[ERROR] aclnnInit failed, ret=" << nnRet << std::endl;
        aclrtDestroyStream(g_stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return false;
    }
    std::cout << "[INFO] ACLNN initialized" << std::endl;

    // 加载 ACLBLAS OM 模型目录
    if (omModelPath != nullptr && strlen(omModelPath) > 0) {
        auto t0 = std::chrono::steady_clock::now();
        ret = aclopSetModelDir(omModelPath);
        auto t1 = std::chrono::steady_clock::now();
        omLoadMs = std::chrono::duration<float, std::milli>(t1 - t0).count();
        if (ret != ACL_SUCCESS) {
            std::cerr << "[ERROR] aclopSetModelDir failed, path=" << omModelPath
                      << ", ret=" << ret << std::endl;
            std::cerr << "[WARN] ACLBLAS may not work without OM models" << std::endl;
        } else {
            std::cout << "[INFO] ACLBLAS OM models loaded from: " << omModelPath << std::endl;
        }
    }

    std::cout << "[INFO] ACL initialized successfully" << std::endl;
    return true;
}

// ACL 清理
static void CleanupAcl() {
    if (g_stream) {
        aclrtDestroyStream(g_stream);
        g_stream = nullptr;
    }
    aclnnFinalize();
    aclrtResetDevice(0);
    aclFinalize();
}

int main(int argc, char** argv) {
    std::string omPath = "../om_output/op_models";
    if (argc > 1) {
        omPath = argv[1];
    }

    std::cout << "=== ACLBLAS vs ACLNN 性能对比 ===" << std::endl << std::endl;

    float omLoadMs = 0.0f;
    if (!InitializeAcl(omPath.c_str(), omLoadMs)) {
        return 1;
    }

    // 执行 GEMM 测试
    {
        std::cout << "--- 测试 1: GEMM (FP16, 512x512x512, N,N, alpha=1.0, beta=1.0) ---" << std::endl;

        int m = 512, n = 512, k = 512;

        std::vector<uint16_t> hostA(m * k);
        std::vector<uint16_t> hostB(k * n);
        std::vector<uint16_t> hostC(m * n, 0);  // C 初始化为零
        std::vector<uint16_t> hostC1(m * n);
        std::vector<uint16_t> hostC2(m * n);
        std::vector<uint16_t> hostC3(m * n);  // aclblas with handle

        srand(12345);
        for (size_t i = 0; i < hostA.size(); i++) hostA[i] = RandomFp16();
        for (size_t i = 0; i < hostB.size(); i++) hostB[i] = RandomFp16();

        // ---- 冷启动测量 (单次调用, 含首次编译/加载) ----
        float aclblasMs = 0.0f;
        float aclnnMs = 0.0f;
        float aclnnPrepareMs = 0.0f;
        float handleMs = 0.0f;
        float handlePrepareMs = 0.0f;

        // 先测 Handle 两阶段（cold start，包含编译）
        bool ok2 = RunGemmAclblasWithHandle(m, n, k, hostA.data(), hostB.data(), hostC.data(), hostC3.data(), handleMs, handlePrepareMs, 0, 1);
        // 再测一阶段和 aclnn（此时算子已缓存）
        bool ok1 = RunGemmAclblas(m, n, k, hostA.data(), hostB.data(), hostC.data(), hostC1.data(), aclblasMs, 0, 1);
        bool ok3 = RunGemmAclnn(m, n, k, hostA.data(), hostB.data(), hostC.data(), hostC2.data(), aclnnMs, aclnnPrepareMs, 0, 1);

        std::cout << "OM模型加载:               " << omLoadMs << " ms" << std::endl;
        std::cout << "aclblasGemmEx:           " << aclblasMs << " ms (执行)" << std::endl;
        std::cout << "aclblas(Handle+Exec):    " << handleMs << " ms (执行)"
                  << ", 准备 " << handlePrepareMs << " ms (CreateHandle)" << std::endl;
        std::cout << "aclnnGemm:               " << aclnnMs << " ms (执行)"
                  << ", 准备 " << aclnnPrepareMs << " ms (GetWorkspaceSize+alloc)" << std::endl;

        if (ok1 && ok2 && ok3) {
            float ratioHandle = handleMs / aclblasMs;
            float ratioAclnn = aclnnMs / aclblasMs;
            // 含准备：对于 aclblas 路径计入 OM 加载 + 各自准备耗时
            float totalAclnn = (aclnnMs + aclnnPrepareMs) / aclblasMs;
            float totalHandle = (handleMs + handlePrepareMs + omLoadMs) / aclblasMs;
            float totalAclblas = (aclblasMs + omLoadMs) / aclblasMs;
            std::cout << "性能比 (Handle执行/aclblas): " << ratioHandle << std::endl;
            std::cout << "性能比 (aclnn执行/aclblas):   " << ratioAclnn << std::endl;
            std::cout << "性能比 (Handle含准备/aclblas): " << totalHandle << std::endl;
            std::cout << "性能比 (aclnn含准备/aclblas):  " << totalAclnn << std::endl;
            std::cout << "性能比 (aclblas含OM加载/aclblas): " << totalAclblas << std::endl;

            float maxErr = CheckPrecision(hostC1.data(), hostC3.data(), m * n);
            bool precisionOk = (maxErr < 1e-1f);
            std::cout << "精度检查 (aclblas vs Handle): " << (precisionOk ? "通过" : "失败")
                      << " (最大误差: " << maxErr << ")" << std::endl;

            PrintFirstN(hostC1.data(), m * n, 8, "C(out) aclblas       前8元素");
            PrintFirstN(hostC3.data(), m * n, 8, "C(out) aclblas(Handle) 前8元素");
            PrintFirstN(hostC2.data(), m * n, 8, "C(out) aclnn          前8元素");
        }
        std::cout << std::endl;

        // ---- 稳态性能测量 (多次迭代均值) ----
        // CANN 9.1.0 限制：单次函数内多次 aclnnGemm 调用会导致段错误，
        // 因此 aclnn 采用多次单次调用的方式（每次新 executor, 1次调用），
        // 其中 GetWorkspaceSize 复用已编译缓存（~0.03ms）。
        {
            std::cout << "--- 稳态性能 (多次迭代取平均) ---" << std::endl;

            const int steadyIters = 100;

            // Handle 稳态：新 handle, 1次预热(触发编译), 100次计时（已验证稳定）
            float steadyHandleMs = 0.0f;
            float steadyHandlePrepareMs = 0.0f;
            bool sOk2 = RunGemmAclblasWithHandle(m, n, k,
                hostA.data(), hostB.data(), hostC.data(), hostC3.data(),
                steadyHandleMs, steadyHandlePrepareMs, 1, steadyIters);

            // aclnn 稳态：循环调用（每次新 executor, 1次调用）
            float aclnnTotalMs = 0.0f;
            float aclnnTotalPrepMs = 0.0f;
            int aclnnOkCount = 0;
            for (int i = 0; i < steadyIters; i++) {
                float tmpMs = 0.0f, tmpPrep = 0.0f;
                bool ok = RunGemmAclnn(m, n, k,
                    hostA.data(), hostB.data(), hostC.data(), hostC2.data(),
                    tmpMs, tmpPrep, 0, 1);
                if (ok) {
                    aclnnTotalMs += tmpMs;
                    aclnnTotalPrepMs += tmpPrep;
                    aclnnOkCount++;
                }
            }
            bool sOk3 = (aclnnOkCount > 0);
            float steadyAclnnMs = (aclnnOkCount > 0) ? (aclnnTotalMs / aclnnOkCount) : 0.0f;
            float steadyAclnnPrepareMs = (aclnnOkCount > 0) ? (aclnnTotalPrepMs / aclnnOkCount) : 0.0f;

            if (sOk2) {
                std::cout << "aclblas(Handle+Exec): " << steadyHandleMs << " ms (均值, 100次)"
                          << " (CreateHandle " << steadyHandlePrepareMs << " ms)" << std::endl;
            }
            if (sOk3) {
                std::cout << "aclnnGemm:            " << steadyAclnnMs << " ms (均值, " << aclnnOkCount << "次)"
                          << " (准备 " << steadyAclnnPrepareMs << " ms)" << std::endl;
            }

            if (sOk2 && sOk3) {
                std::cout << "性能比 (Handle稳态/aclnn稳态): " << (steadyHandleMs / steadyAclnnMs) << std::endl;
            }
        }
        std::cout << std::endl;
    }

    // 执行 GEMV 测试
    {
        std::cout << "--- 测试 2: GEMV (FP16, m=512,n=512, N, alpha=1.0, beta=1.0) ---" << std::endl;

        int m = 512, n = 512;

        std::vector<uint16_t> hostA(m * n);
        std::vector<uint16_t> hostX(n);
        std::vector<uint16_t> hostY(m);
        std::vector<uint16_t> hostY1(m);
        std::vector<uint16_t> hostY2(m);

        srand(12345);
        for (size_t i = 0; i < hostA.size(); i++) hostA[i] = RandomFp16();
        for (size_t i = 0; i < hostX.size(); i++) hostX[i] = RandomFp16();
        for (size_t i = 0; i < hostY.size(); i++) hostY[i] = RandomFp16();

        float aclblasMs = 0.0f;
        float aclnnMs = 0.0f;

        bool ok1 = RunGemvAclblas(m, n, hostA.data(), hostX.data(), hostY.data(), hostY1.data(), aclblasMs);
        bool ok2 = false;
        try {
            ok2 = RunGemvAclnn(m, n, hostA.data(), hostX.data(), hostY.data(), hostY2.data(), aclnnMs);
        } catch (std::bad_alloc& e) {
            std::cerr << "    [ERROR] aclnnAddmv memory allocation failed: " << e.what() << std::endl;
        } catch (...) {
            std::cerr << "    [ERROR] aclnnAddmv unexpected exception" << std::endl;
        }

        std::cout << "aclblasGemvEx: 平均 " << aclblasMs << " ms" << std::endl;
        std::cout << "aclnnAddmv:    平均 " << aclnnMs << " ms" << std::endl;

        if (ok1 && ok2) {
            float ratio = aclnnMs / aclblasMs;
            std::cout << "性能比 (aclnn/aclblas): " << ratio << std::endl;

            float maxErr = CheckPrecision(hostY1.data(), hostY2.data(), m);
            bool precisionOk = (maxErr < 1e-3f);
            std::cout << "精度检查: " << (precisionOk ? "通过" : "失败")
                      << " (最大误差: " << maxErr << ")" << std::endl;
            PrintFirstN(hostY1.data(), m, 8, "y(out) aclblas 前8元素");
            PrintFirstN(hostY2.data(), m, 8, "y(out) aclnn   前8元素");
        } else if (!ok1) {
            std::cout << "aclblasGemvEx failed, skipping precision check" << std::endl;
        } else if (!ok2) {
            std::cout << "aclnnAddmv failed, skipping precision check" << std::endl;
            PrintFirstN(hostY1.data(), m, 8, "y(out) aclblas 前8元素 (aclnn 不可用)");
        }
        std::cout << std::endl;
    }

    CleanupAcl();
    std::cout << "[INFO] All done" << std::endl;
    return 0;
}
