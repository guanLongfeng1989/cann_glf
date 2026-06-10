/**
 * @file test_s8gemm_composite.cpp
 * @brief Precision test for INT8 GEMM composite replacement
 *
 * Tests: aclblasS8gemm composite replacement with aclnnQuantMatmulV5 + aclnnMuls + aclnnAdd
 * Formula: C = alpha * A * B + beta * C  (INT8 x INT8 -> INT32)
 *
 * Note: x2Scale is REQUIRED (FLOAT32=[1], value=1.0) even in non-quantization scenario.
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_quant_matmul_v5.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

#include "framework/test_context.h"
#include "utils/tensor_utils.h"
#include "utils/data_generator.h"
#include "utils/data_checker.h"
#include "include/cpu_reference.h"

static aclTensor* Create2DTensor(const int64_t* shape, int64_t ndim,
                                  aclDataType dtype, void* devicePtr) {
    int64_t strides[2];
    strides[1] = 1;
    strides[0] = shape[1];
    return aclCreateTensor(shape, ndim, dtype, strides, 0,
                           ACL_FORMAT_ND, shape, ndim, devicePtr);
}

// ---- Composite INT8 GEMM: QuantMatmulV5 -> Muls(alpha) -> Muls(beta) -> Add ----

static bool RunCompositeS8Gemm(aclrtStream stream,
                                void* dA, void* dB, void* dC, void* dOut,
                                int64_t m, int64_t n, int64_t k,
                                bool transA, bool transB,
                                int32_t alpha, int32_t beta) {
    int64_t shapeA[2] = {m, k};
    int64_t shapeB[2] = {k, n};
    int64_t shapeOut[2] = {m, n};

    aclTensor* tensorA = Create2DTensor(shapeA, 2, ACL_INT8, dA);
    aclTensor* tensorB = Create2DTensor(shapeB, 2, ACL_INT8, dB);
    aclTensor* tensorC = Create2DTensor(shapeOut, 2, ACL_INT32, dC);
    aclTensor* tensorOut = Create2DTensor(shapeOut, 2, ACL_INT32, dOut);

    // x2Scale: required, FLOAT32=[1], value=1.0
    float scaleVal = 1.0f;
    void* dX2Scale = nullptr;
    aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    int64_t scaleShape[1] = {1};
    aclTensor* x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0,
                                          ACL_FORMAT_ND, scaleShape, 1, dX2Scale);

    aclOpExecutor* exec = nullptr;
    uint64_t wsSize = 0;
    void* workspace = nullptr;
    bool ok = true;

    // Step 1: aclnnQuantMatmulV5 -> dOut = A @ B (INT32)
    aclnnStatus st = aclnnQuantMatmulV5GetWorkspaceSize(
        tensorA, tensorB,
        nullptr, x2Scale, nullptr,    // x1Scale=null, x2Scale=required, yScale=null
        nullptr, nullptr, nullptr,    // x1Offset, x2Offset, yOffset
        nullptr,                       // bias
        transA, transB,                // transpose
        0,                             // groupSize
        tensorOut, &wsSize, &exec);

    if (st != OK || !exec) { ok = false; goto cleanup; }
    if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    st = aclnnQuantMatmulV5(workspace, wsSize, exec, stream);
    if (workspace) aclrtFree(workspace);
    if (st != OK) { ok = false; goto cleanup; }
    if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }

    // Step 2: aclnnMuls(alpha, INT32) -> dOut *= alpha
    if (alpha != 1) {
        aclScalar* sAlpha = aclCreateScalar(&alpha, ACL_INT32);
        wsSize = 0;
        st = aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorOut, &wsSize, &exec);
        if (st != OK || !exec) { aclDestroyScalar(sAlpha); ok = false; goto cleanup; }
        if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        st = aclnnMuls(workspace, wsSize, exec, stream);
        if (workspace) aclrtFree(workspace);
        aclDestroyScalar(sAlpha);
        if (st != OK) { ok = false; goto cleanup; }
        if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }
    }

    // Step 3: If beta != 0: scale C by beta then add
    if (beta != 0) {
        aclScalar* sBeta = aclCreateScalar(&beta, ACL_INT32);
        wsSize = 0;
        st = aclnnMulsGetWorkspaceSize(tensorC, sBeta, tensorC, &wsSize, &exec);
        if (st != OK || !exec) { aclDestroyScalar(sBeta); ok = false; goto cleanup; }
        if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        st = aclnnMuls(workspace, wsSize, exec, stream);
        if (workspace) aclrtFree(workspace);
        aclDestroyScalar(sBeta);
        if (st != OK) { ok = false; goto cleanup; }
        if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }

        int32_t one = 1;
        aclScalar* sOne = aclCreateScalar(&one, ACL_INT32);
        wsSize = 0;
        st = aclnnAddGetWorkspaceSize(tensorOut, tensorC, sOne, tensorOut, &wsSize, &exec);
        if (st != OK || !exec) { aclDestroyScalar(sOne); ok = false; goto cleanup; }
        if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
        st = aclnnAdd(workspace, wsSize, exec, stream);
        if (workspace) aclrtFree(workspace);
        aclDestroyScalar(sOne);
        if (st != OK) { ok = false; goto cleanup; }
        if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }
    }

cleanup:
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorC);
    aclDestroyTensor(tensorOut);
    if (x2Scale) aclDestroyTensor(x2Scale);
    if (dX2Scale) aclrtFree(dX2Scale);
    if (exec) aclDestroyAclOpExecutor(exec);
    return ok;
}

struct S8GemmCase {
    const char* label;
    int m, n, k;
    bool transA, transB;
    int32_t alpha, beta;
};

static bool RunSingleS8GemmCase(TestContext& ctx, const S8GemmCase& tc) {
    aclrtStream stream = ctx.GetStream();
    int64_t numOut = tc.m * tc.n;
    size_t aSize = tc.m * tc.k * sizeof(int8_t);
    size_t bSize = tc.k * tc.n * sizeof(int8_t);
    size_t outSize = numOut * sizeof(int32_t);

    TensorBuffer bufA = AllocTensor(aSize);
    TensorBuffer bufB = AllocTensor(bSize);
    TensorBuffer bufC = AllocTensor(outSize);
    TensorBuffer bufOut = AllocTensor(outSize);
    TensorBuffer cpuOut = AllocTensor(outSize);

    if (!bufA.hostPtr || !bufB.hostPtr || !bufC.hostPtr || !bufOut.hostPtr || !cpuOut.hostPtr) {
        std::cerr << "  [ERROR] Memory allocation failed" << std::endl;
        return false;
    }

    FillRandomInt8(bufA.hostPtr, tc.m * tc.k);
    FillRandomInt8(bufB.hostPtr, tc.k * tc.n);
    // Small random ints for C (values 0-9)
    auto* cHost = static_cast<int32_t*>(bufC.hostPtr);
    for (int64_t i = 0; i < numOut; i++) cHost[i] = (i % 10);
    std::memset(bufOut.hostPtr, 0, outSize);
    std::memcpy(cpuOut.hostPtr, bufC.hostPtr, outSize);

    HostToDevice(bufA);
    HostToDevice(bufB);
    HostToDevice(bufC);
    HostToDevice(bufOut);

    // CPU golden
    CpuGemmInt8(static_cast<int8_t*>(bufA.hostPtr),
                static_cast<int8_t*>(bufB.hostPtr),
                static_cast<int32_t*>(cpuOut.hostPtr),
                tc.m, tc.n, tc.k, tc.alpha, tc.beta, tc.transA, tc.transB);

    bool aclnnOk = RunCompositeS8Gemm(stream,
        bufA.devicePtr, bufB.devicePtr, bufC.devicePtr, bufOut.devicePtr,
        tc.m, tc.n, tc.k, tc.transA, tc.transB, tc.alpha, tc.beta);

    if (!aclnnOk) {
        std::cerr << "  [ERROR] ACLNN composite INT8 GEMM execution failed" << std::endl;
        FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC);
        FreeTensor(bufOut); FreeTensor(cpuOut);
        return false;
    }

    DeviceToHost(bufOut);

    DataChecker checker;
    bool matchOk = checker.CompareInt32(bufOut.hostPtr, cpuOut.hostPtr, numOut);

    std::cout << "  [TEST] INT8 " << tc.m << "x" << tc.n << "x" << tc.k
              << " transA=" << (tc.transA ? "T" : "N")
              << " transB=" << (tc.transB ? "T" : "N")
              << " alpha=" << tc.alpha << " beta=" << tc.beta
              << " " << (matchOk ? "PASS" : "FAIL") << std::endl;

    FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC);
    FreeTensor(bufOut); FreeTensor(cpuOut);
    return matchOk;
}

int main() {
    TestContext ctx;
    if (!ctx.Initialize()) {
        std::cerr << "[FATAL] TestContext initialization failed" << std::endl;
        return 1;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Test: S8GEMM Composite Precision (INT8xINT8->INT32)" << std::endl;
    std::cout << "Composite: aclnnQuantMatmulV5 + aclnnMuls(INT32) + aclnnAdd" << std::endl;
    std::cout << "Golden: CPU INT32 exact accumulation" << std::endl;
    std::cout << "========================================" << std::endl;

    std::vector<S8GemmCase> cases = {
        {"S8_64_NN",     64,  64,  64,  false, false, 1, 0},
        {"S8_64_NN_ab",  64,  64,  64,  false, false, 2, 1},
        {"S8_128_NN",   128, 128, 128,  false, false, 1, 0},
        {"S8_256_NN_ab",256, 256, 256,  false, false, 1, 1},
    };

    int passed = 0, total = static_cast<int>(cases.size());
    for (const auto& tc : cases) {
        if (RunSingleS8GemmCase(ctx, tc)) passed++;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Summary: " << passed << "/" << total << " cases passed" << std::endl;
    std::cout << "========================================" << std::endl;

    ctx.Cleanup();
    return (passed == total) ? 0 : 1;
}
