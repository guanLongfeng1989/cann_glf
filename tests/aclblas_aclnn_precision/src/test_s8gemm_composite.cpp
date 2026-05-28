/**
 * @file test_s8gemm_composite.cpp
 * @brief Precision test for INT8 GEMM composite replacement
 *
 * Tests: aclblasS8gemm composite replacement with aclnnQuantMatmulV5 + aclnnMuls + aclnnAdd
 * Formula: C = alpha * A * B + beta * C  (INT8 x INT8 -> INT32)
 *
 * Note: x2Scale is REQUIRED (FLOAT32=[1], value=1.0) even in non-quantization scenario.
 *
 * CRITICAL WORKAROUND for CANN 9.1.0: GetWorkspaceSize must be called for ALL ops
 * in ALL test cases BEFORE executing ANY op.
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include <cstdlib>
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

struct S8GemmCase {
    const char* label;
    int m, n, k;
    bool transA, transB;
    int32_t alpha, beta;
};

struct CaseWorkspace {
    void* dA = nullptr, *dB = nullptr, *dC = nullptr, *dOut = nullptr;
    void* dX2Scale = nullptr;
    void* hOut = nullptr;
    aclTensor* tensorA = nullptr, *tensorB = nullptr;
    aclTensor* tensorC = nullptr, *tensorOut = nullptr;
    aclTensor* x2Scale = nullptr;
    aclScalar* sAlpha = nullptr, *sBeta = nullptr, *sOne = nullptr;
    aclOpExecutor* execQuant = nullptr, *execMuls = nullptr;
    aclOpExecutor* execMulsBeta = nullptr, *execAdd = nullptr;
    uint64_t wsQuant = 0, wsMuls = 0, wsMulsBeta = 0, wsAdd = 0;
    std::vector<int32_t> cpuResult;
    std::vector<int8_t> cpuA, cpuB;
    bool hasAlpha = false, hasBeta = false;
};

static bool SetupCase(const S8GemmCase& tc, CaseWorkspace& ws) {
    int64_t numOut = tc.m * tc.n;
    size_t outSize = numOut * sizeof(int32_t);
    size_t aSize = tc.m * tc.k * sizeof(int8_t);
    size_t bSize = tc.k * tc.n * sizeof(int8_t);

    // Generate random data on host first (keep for CPU golden)
    ws.cpuA.resize(tc.m * tc.k);
    ws.cpuB.resize(tc.k * tc.n);
    FillRandomInt8(ws.cpuA.data(), tc.m * tc.k);
    FillRandomInt8(ws.cpuB.data(), tc.k * tc.n);

    // CPU golden
    ws.cpuResult.resize(numOut);
    auto* cHost = static_cast<int32_t*>(ws.cpuResult.data());
    for (int64_t i = 0; i < numOut; i++) cHost[i] = (i % 10);
    CpuGemmInt8(ws.cpuA.data(), ws.cpuB.data(), cHost, tc.m, tc.n, tc.k, tc.alpha, tc.beta, tc.transA, tc.transB);

    // Device buffers
    TensorBuffer bufA = AllocTensor(aSize);
    TensorBuffer bufB = AllocTensor(bSize);
    TensorBuffer bufC = AllocTensor(outSize);
    TensorBuffer bufOut = AllocTensor(outSize);
    if (!bufA.hostPtr || !bufB.hostPtr || !bufC.hostPtr || !bufOut.hostPtr) {
        FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC); FreeTensor(bufOut);
        return false;
    }

    std::memcpy(bufA.hostPtr, ws.cpuA.data(), aSize);
    std::memcpy(bufB.hostPtr, ws.cpuB.data(), bSize);
    for (int64_t i = 0; i < numOut; i++) static_cast<int32_t*>(bufC.hostPtr)[i] = (i % 10);
    std::memset(bufOut.hostPtr, 0, outSize);
    HostToDevice(bufA);
    HostToDevice(bufB);
    HostToDevice(bufC);

    ws.dA = bufA.devicePtr; ws.dB = bufB.devicePtr;
    ws.dC = bufC.devicePtr; ws.dOut = bufOut.devicePtr;
    ws.hOut = bufOut.hostPtr;

    int64_t shapeA[2] = {tc.m, tc.k};
    int64_t shapeB[2] = {tc.k, tc.n};
    int64_t shapeOut[2] = {tc.m, tc.n};
    int64_t strA[2] = {tc.k, 1};
    int64_t strB[2] = {tc.n, 1};
    int64_t strOut[2] = {tc.n, 1};

    ws.tensorA = aclCreateTensor(shapeA, 2, ACL_INT8, strA, 0, ACL_FORMAT_ND, shapeA, 2, ws.dA);
    ws.tensorB = aclCreateTensor(shapeB, 2, ACL_INT8, strB, 0, ACL_FORMAT_ND, shapeB, 2, ws.dB);
    ws.tensorC = aclCreateTensor(shapeOut, 2, ACL_INT32, strOut, 0, ACL_FORMAT_ND, shapeOut, 2, ws.dC);
    ws.tensorOut = aclCreateTensor(shapeOut, 2, ACL_INT32, strOut, 0, ACL_FORMAT_ND, shapeOut, 2, ws.dOut);

    // x2Scale: FLOAT32=[1], value=1.0
    float scaleVal = 1.0f;
    aclrtMalloc(&ws.dX2Scale, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMemcpy(ws.dX2Scale, sizeof(float), &scaleVal, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    int64_t scaleShape[1] = {1};
    ws.x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scaleShape, 1, ws.dX2Scale);

    ws.hasAlpha = (tc.alpha != 1);
    ws.hasBeta = (tc.beta != 0);

    int32_t alphaVal = tc.alpha, betaVal = tc.beta, oneVal = 1;
    ws.sAlpha = aclCreateScalar(&alphaVal, ACL_INT32);
    ws.sBeta = aclCreateScalar(&betaVal, ACL_INT32);
    ws.sOne = aclCreateScalar(&oneVal, ACL_INT32);

    // Phase 1: Get ALL workspace sizes BEFORE executing any op
    aclnnStatus st = aclnnQuantMatmulV5GetWorkspaceSize(
        ws.tensorA, ws.tensorB, nullptr, ws.x2Scale, nullptr, nullptr, nullptr, nullptr, nullptr,
        tc.transA, tc.transB, 0, ws.tensorOut, &ws.wsQuant, &ws.execQuant);
    if (st != OK || !ws.execQuant) { FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC); FreeTensor(bufOut); return false; }

    if (ws.hasAlpha) {
        st = aclnnMulsGetWorkspaceSize(ws.tensorOut, ws.sAlpha, ws.tensorOut, &ws.wsMuls, &ws.execMuls);
        if (st != OK || !ws.execMuls) { FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC); FreeTensor(bufOut); return false; }
    }

    if (ws.hasBeta) {
        st = aclnnMulsGetWorkspaceSize(ws.tensorC, ws.sBeta, ws.tensorC, &ws.wsMulsBeta, &ws.execMulsBeta);
        if (st != OK || !ws.execMulsBeta) { FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC); FreeTensor(bufOut); return false; }

        st = aclnnAddGetWorkspaceSize(ws.tensorOut, ws.tensorC, ws.sOne, ws.tensorOut, &ws.wsAdd, &ws.execAdd);
        if (st != OK || !ws.execAdd) { FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC); FreeTensor(bufOut); return false; }
    }

    // Free temporary host buffer copies (keep bufOut.hOut for D2H)
    std::free(bufA.hostPtr); bufA.hostPtr = nullptr;
    std::free(bufB.hostPtr); bufB.hostPtr = nullptr;
    std::free(bufC.hostPtr); bufC.hostPtr = nullptr;

    return true;
}

static bool ExecuteCase(aclrtStream stream, CaseWorkspace& ws, const S8GemmCase& tc) {
    void* workspace = nullptr;
    uint64_t maxWs = ws.wsQuant;
    if (ws.wsMuls > maxWs) maxWs = ws.wsMuls;
    if (ws.wsMulsBeta > maxWs) maxWs = ws.wsMulsBeta;
    if (ws.wsAdd > maxWs) maxWs = ws.wsAdd;

    if (maxWs > 0) aclrtMalloc(&workspace, maxWs, ACL_MEM_MALLOC_HUGE_FIRST);

    aclnnStatus st;
    bool ok = true;

    st = aclnnQuantMatmulV5(workspace, ws.wsQuant, ws.execQuant, stream);
    if (st != OK) { std::cerr << "    [ERROR] QuantMatmulV5 exec: st=" << st << std::endl; ok = false; }

    if (ok && ws.execMuls != nullptr) {
        st = aclnnMuls(workspace, ws.wsMuls, ws.execMuls, stream);
        if (st != OK) { std::cerr << "    [ERROR] Muls(alpha) exec: st=" << st << std::endl; ok = false; }
    }

    if (ok && ws.execMulsBeta != nullptr) {
        st = aclnnMuls(workspace, ws.wsMulsBeta, ws.execMulsBeta, stream);
        if (st != OK) { std::cerr << "    [ERROR] Muls(beta) exec: st=" << st << std::endl; ok = false; }
    }

    if (ok && ws.execAdd != nullptr) {
        st = aclnnAdd(workspace, ws.wsAdd, ws.execAdd, stream);
        if (st != OK) { std::cerr << "    [ERROR] Add exec: st=" << st << std::endl; ok = false; }
    }

    aclrtSynchronizeStream(stream);

    if (ok && ws.hOut) {
        size_t outSize = tc.m * tc.n * sizeof(int32_t);
        aclrtMemcpy(ws.hOut, outSize, ws.dOut, outSize, ACL_MEMCPY_DEVICE_TO_HOST);
    }

    if (workspace) aclrtFree(workspace);
    return ok;
}

static void CleanupCase(CaseWorkspace& ws) {
    // Only destroy tensors and scalars - skip executor destroy for INT8 tests
    // Executor cleanup seems to cause segfault in CANN 9.1.0 after QuantMatmulV5
    if (ws.tensorA) { aclDestroyTensor(ws.tensorA); ws.tensorA = nullptr; }
    if (ws.tensorB) { aclDestroyTensor(ws.tensorB); ws.tensorB = nullptr; }
    if (ws.tensorC) { aclDestroyTensor(ws.tensorC); ws.tensorC = nullptr; }
    if (ws.tensorOut) { aclDestroyTensor(ws.tensorOut); ws.tensorOut = nullptr; }
    if (ws.x2Scale) { aclDestroyTensor(ws.x2Scale); ws.x2Scale = nullptr; }
    if (ws.sAlpha) { aclDestroyScalar(ws.sAlpha); ws.sAlpha = nullptr; }
    if (ws.sBeta) { aclDestroyScalar(ws.sBeta); ws.sBeta = nullptr; }
    if (ws.sOne) { aclDestroyScalar(ws.sOne); ws.sOne = nullptr; }
    if (ws.hOut) { std::free(ws.hOut); ws.hOut = nullptr; }
    // Skip manual device memory free - aclrtResetDevice handles it
    ws.dX2Scale = nullptr; ws.dA = nullptr; ws.dB = nullptr; ws.dC = nullptr; ws.dOut = nullptr;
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

    int total = static_cast<int>(cases.size());

    std::cout << "Phase 1: Planning all cases..." << std::endl;
    std::vector<CaseWorkspace> workspaces(total);
    for (int i = 0; i < total; i++) {
        if (!SetupCase(cases[i], workspaces[i])) {
            std::cerr << "[ERROR] Setup failed for case " << i << std::endl;
            for (int j = 0; j <= i; j++) CleanupCase(workspaces[j]);
            ctx.Cleanup();
            return 1;
        }
        std::cout << "  Case " << i << " (" << cases[i].label << ") planned OK" << std::endl;
    }

    std::cout << "\nPhase 2: Executing all cases..." << std::endl;
    int passed = 0;
    aclrtStream stream = ctx.GetStream();

    for (int i = 0; i < total; i++) {
        const auto& tc = cases[i];
        auto& ws = workspaces[i];

        bool execOk = ExecuteCase(stream, ws, tc);

        DataChecker checker;
        bool matchOk = checker.CompareInt32(ws.hOut, ws.cpuResult.data(), tc.m * tc.n);

        std::cout << "  [TEST] INT8 " << tc.m << "x" << tc.n << "x" << tc.k
                  << " transA=" << (tc.transA ? "T" : "N")
                  << " transB=" << (tc.transB ? "T" : "N")
                  << " alpha=" << tc.alpha << " beta=" << tc.beta
                  << " " << (matchOk && execOk ? "PASS" : "FAIL") << std::endl;

        if (matchOk && execOk) passed++;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Summary: " << passed << "/" << total << " cases passed" << std::endl;
    std::cout << "========================================" << std::endl;

    // Cleanup all cases BEFORE destroying the context
    for (int i = 0; i < total; i++) {
        CleanupCase(workspaces[i]);
    }
    workspaces.clear();
    cases.clear();
    ctx.Cleanup();
    return (passed == total) ? 0 : 1;
}
