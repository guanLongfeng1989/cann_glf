/**
 * @file test_s8gemv_composite.cpp
 * @brief Precision test for INT8 GEMV composite replacement
 *
 * Tests: aclblasS8gemv composite replacement with aclnnQuantMatmulV5(n=1) + aclnnMuls + aclnnAdd
 * Formula: y = alpha * A * x + beta * y  (INT8 input -> INT32 output)
 *
 * Vectors are unsqueezed: x{n} -> {n,1}, y{m} -> {m,1}
 * Note: x2Scale is REQUIRED (FLOAT32=[1], value=1.0)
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

// ---- Composite INT8 GEMV using QuantMatmulV5(n=1) pipeline ----

static bool RunCompositeS8Gemv(aclrtStream stream,
                                void* dA, void* dX, void* dY, void* dOut,
                                int64_t m, int64_t n,
                                bool transA,
                                int32_t alpha, int32_t beta) {
    // transA=N: A{m,n}, x{n} -> x{n,1}, out{m,1}
    // transA=T: A is logically {n,m}, x{m} -> x{m,1}, out{n,1}
    int64_t out_dim = transA ? n : m;
    int64_t inner_dim = transA ? m : n;

    int64_t shapeA[2];
    if (transA) {
        shapeA[0] = n; shapeA[1] = m;
    } else {
        shapeA[0] = m; shapeA[1] = n;
    }
    int64_t shapeX[2] = {inner_dim, 1};
    int64_t shapeOut[2] = {out_dim, 1};

    aclTensor* tensorA = Create2DTensor(shapeA, 2, ACL_INT8, dA);
    aclTensor* tensorX = Create2DTensor(shapeX, 2, ACL_INT8, dX);
    aclTensor* tensorY = Create2DTensor(shapeOut, 2, ACL_INT32, dY);
    aclTensor* tensorOut = Create2DTensor(shapeOut, 2, ACL_INT32, dOut);

    // x2Scale: required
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

    // Step 1: aclnnQuantMatmulV5 -> out = A @ X (INT32)
    aclnnStatus st = aclnnQuantMatmulV5GetWorkspaceSize(
        tensorA, tensorX,
        nullptr, x2Scale, nullptr, nullptr, nullptr, nullptr, nullptr,
        false, false, 0,  // QuantMatmulV5 doesn't support transpose in the same way
        tensorOut, &wsSize, &exec);

    if (st != OK || !exec) { ok = false; goto cleanup; }
    if (wsSize > 0) aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    st = aclnnQuantMatmulV5(workspace, wsSize, exec, stream);
    if (workspace) aclrtFree(workspace);
    if (st != OK) { ok = false; goto cleanup; }
    if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }

    // Step 2: aclnnMuls(alpha, INT32)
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

    // Step 3: If beta != 0: scale Y and add
    if (beta != 0) {
        aclScalar* sBeta = aclCreateScalar(&beta, ACL_INT32);
        wsSize = 0;
        st = aclnnMulsGetWorkspaceSize(tensorY, sBeta, tensorY, &wsSize, &exec);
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
        st = aclnnAddGetWorkspaceSize(tensorOut, tensorY, sOne, tensorOut, &wsSize, &exec);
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
    aclDestroyTensor(tensorX);
    aclDestroyTensor(tensorY);
    aclDestroyTensor(tensorOut);
    if (x2Scale) aclDestroyTensor(x2Scale);
    if (dX2Scale) aclrtFree(dX2Scale);
    if (exec) aclDestroyAclOpExecutor(exec);
    return ok;
}

struct S8GemvCase {
    const char* label;
    int m, n;
    int32_t alpha, beta;
};

static bool RunSingleS8GemvCase(TestContext& ctx, const S8GemvCase& tc) {
    aclrtStream stream = ctx.GetStream();
    int64_t aSize_elem = tc.m * tc.n;
    size_t aSize = aSize_elem * sizeof(int8_t);
    size_t xSize = tc.n * sizeof(int8_t);
    size_t ySize = tc.m * sizeof(int32_t);

    TensorBuffer bufA = AllocTensor(aSize);
    TensorBuffer bufX = AllocTensor(xSize);
    TensorBuffer bufY = AllocTensor(ySize);
    TensorBuffer bufOut = AllocTensor(ySize);
    TensorBuffer cpuOut = AllocTensor(ySize);

    if (!bufA.hostPtr || !bufX.hostPtr || !bufY.hostPtr || !bufOut.hostPtr || !cpuOut.hostPtr) {
        std::cerr << "  [ERROR] Memory allocation failed" << std::endl;
        return false;
    }

    FillRandomInt8(bufA.hostPtr, aSize_elem);
    FillRandomInt8(bufX.hostPtr, tc.n);
    auto* yHost = static_cast<int32_t*>(bufY.hostPtr);
    for (int64_t i = 0; i < tc.m; i++) yHost[i] = (i % 10);
    std::memset(bufOut.hostPtr, 0, ySize);
    std::memcpy(cpuOut.hostPtr, bufY.hostPtr, ySize);

    HostToDevice(bufA);
    HostToDevice(bufX);
    HostToDevice(bufY);
    HostToDevice(bufOut);

    // CPU golden (no transpose for INT8 GEMV since QuantMatmulV5 doesn't support it)
    CpuGemvInt8(static_cast<int8_t*>(bufA.hostPtr),
                static_cast<int8_t*>(bufX.hostPtr),
                static_cast<int32_t*>(cpuOut.hostPtr),
                tc.m, tc.n, tc.alpha, tc.beta, false);

    bool aclnnOk = RunCompositeS8Gemv(stream,
        bufA.devicePtr, bufX.devicePtr, bufY.devicePtr, bufOut.devicePtr,
        tc.m, tc.n, false, tc.alpha, tc.beta);

    if (!aclnnOk) {
        std::cerr << "  [ERROR] ACLNN composite INT8 GEMV execution failed" << std::endl;
        FreeTensor(bufA); FreeTensor(bufX); FreeTensor(bufY);
        FreeTensor(bufOut); FreeTensor(cpuOut);
        return false;
    }

    DeviceToHost(bufOut);

    DataChecker checker;
    bool matchOk = checker.CompareInt32(bufOut.hostPtr, cpuOut.hostPtr, tc.m);

    std::cout << "  [TEST] INT8 M=" << tc.m << " N=" << tc.n
              << " alpha=" << tc.alpha << " beta=" << tc.beta
              << " " << (matchOk ? "PASS" : "FAIL") << std::endl;

    FreeTensor(bufA); FreeTensor(bufX); FreeTensor(bufY);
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
    std::cout << "Test: S8GEMV Composite Precision (INT8->INT32)" << std::endl;
    std::cout << "Composite: aclnnQuantMatmulV5(n=1) + aclnnMuls(INT32) + aclnnAdd" << std::endl;
    std::cout << "Golden: CPU INT32 exact accumulation" << std::endl;
    std::cout << "========================================" << std::endl;

    std::vector<S8GemvCase> cases = {
        {"S8_64",   64,  64,  1, 0},
        {"S8_128", 128, 128, 1, 0},
        {"S8_256_ab", 256, 256, 1, 1},
    };

    int passed = 0, total = static_cast<int>(cases.size());
    for (const auto& tc : cases) {
        if (RunSingleS8GemvCase(ctx, tc)) passed++;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Summary: " << passed << "/" << total << " cases passed" << std::endl;
    std::cout << "========================================" << std::endl;

    ctx.Cleanup();
    return (passed == total) ? 0 : 1;
}
