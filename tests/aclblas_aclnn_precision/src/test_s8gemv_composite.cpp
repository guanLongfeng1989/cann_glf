/**
 * @file test_s8gemv_composite.cpp
 * @brief Precision test for INT8 GEMV composite replacement
 *
 * Tests: aclblasS8gemv composite replacement with aclnnQuantMatmulV5(n=1) + aclnnMuls + aclnnAdd
 * Formula: y = alpha * A * x + beta * y  (INT8 input -> INT32 output)
 *
 * Vectors are unsqueezed: x{n} -> {n,1}, y{m} -> {m,1}
 * Note: x2Scale is REQUIRED (FLOAT32=[1], value=1.0)
 *
 * CRITICAL WORKAROUND for CANN 9.1.0: GetWorkspaceSize must be called for ALL ops
 * in ALL test cases BEFORE executing ANY op.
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

struct S8GemvCase {
    const char* label;
    int m, n;
    int32_t alpha, beta;
};

struct CaseWorkspace {
    void* dA = nullptr, *dX = nullptr, *dY = nullptr, *dOut = nullptr;
    void* dX2Scale = nullptr;
    void* hOut = nullptr;
    aclTensor* tensorA = nullptr, *tensorX = nullptr;
    aclTensor* tensorY = nullptr, *tensorOut = nullptr;
    aclTensor* x2Scale = nullptr;
    aclScalar* sAlpha = nullptr, *sBeta = nullptr, *sOne = nullptr;
    aclOpExecutor* execQuant = nullptr, *execMuls = nullptr;
    aclOpExecutor* execMulsBeta = nullptr, *execAdd = nullptr;
    uint64_t wsQuant = 0, wsMuls = 0, wsMulsBeta = 0, wsAdd = 0;
    std::vector<int32_t> cpuResult;
    std::vector<int8_t> cpuA, cpuX;
    bool hasAlpha = false, hasBeta = false;
};

static bool SetupCase(const S8GemvCase& tc, CaseWorkspace& ws) {
    int64_t out_dim = tc.m;
    int64_t inner_dim = tc.n;

    size_t aSize = static_cast<size_t>(tc.m) * tc.n * sizeof(int8_t);
    size_t xSize = inner_dim * sizeof(int8_t);
    size_t ySize = out_dim * sizeof(int32_t);

    // Generate random data on host
    ws.cpuA.resize(tc.m * tc.n);
    ws.cpuX.resize(tc.n);
    FillRandomInt8(ws.cpuA.data(), tc.m * tc.n);
    FillRandomInt8(ws.cpuX.data(), tc.n);

    // CPU golden
    ws.cpuResult.resize(out_dim);
    auto* cHost = static_cast<int32_t*>(ws.cpuResult.data());
    for (int64_t i = 0; i < out_dim; i++) cHost[i] = (i % 10);
    CpuGemvInt8(ws.cpuA.data(), ws.cpuX.data(), cHost,
                tc.m, tc.n, tc.alpha, tc.beta, false);

    // Device buffers
    TensorBuffer bufA = AllocTensor(aSize);
    TensorBuffer bufX = AllocTensor(xSize);
    TensorBuffer bufY = AllocTensor(ySize);
    TensorBuffer bufOut = AllocTensor(ySize);
    if (!bufA.hostPtr || !bufX.hostPtr || !bufY.hostPtr || !bufOut.hostPtr) {
        FreeTensor(bufA); FreeTensor(bufX); FreeTensor(bufY); FreeTensor(bufOut);
        return false;
    }

    std::memcpy(bufA.hostPtr, ws.cpuA.data(), aSize);
    std::memcpy(bufX.hostPtr, ws.cpuX.data(), xSize);
    for (int64_t i = 0; i < out_dim; i++) static_cast<int32_t*>(bufY.hostPtr)[i] = (i % 10);
    std::memset(bufOut.hostPtr, 0, ySize);
    HostToDevice(bufA); HostToDevice(bufX); HostToDevice(bufY); HostToDevice(bufOut);

    ws.dA = bufA.devicePtr; ws.dX = bufX.devicePtr;
    ws.dY = bufY.devicePtr; ws.dOut = bufOut.devicePtr;
    ws.hOut = bufOut.hostPtr;

    // Tensor shapes: GEMV via matmul with unsqueezed vectors
    int64_t shapeA[2] = {tc.m, tc.n};
    int64_t shapeX[2] = {inner_dim, 1};
    int64_t shapeOut[2] = {out_dim, 1};
    int64_t strA[2] = {tc.n, 1};
    int64_t strX[2] = {1, 1};
    int64_t strOut[2] = {1, 1};

    ws.tensorA = aclCreateTensor(shapeA, 2, ACL_INT8, strA, 0, ACL_FORMAT_ND, shapeA, 2, ws.dA);
    ws.tensorX = aclCreateTensor(shapeX, 2, ACL_INT8, strX, 0, ACL_FORMAT_ND, shapeX, 2, ws.dX);
    ws.tensorY = aclCreateTensor(shapeOut, 2, ACL_INT32, strOut, 0, ACL_FORMAT_ND, shapeOut, 2, ws.dY);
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
        ws.tensorA, ws.tensorX, nullptr, ws.x2Scale, nullptr, nullptr, nullptr, nullptr, nullptr,
        false, false, 0, ws.tensorOut, &ws.wsQuant, &ws.execQuant);
    if (st != OK || !ws.execQuant) { FreeTensor(bufA); FreeTensor(bufX); FreeTensor(bufY); FreeTensor(bufOut); return false; }

    if (ws.hasAlpha) {
        st = aclnnMulsGetWorkspaceSize(ws.tensorOut, ws.sAlpha, ws.tensorOut, &ws.wsMuls, &ws.execMuls);
        if (st != OK || !ws.execMuls) { FreeTensor(bufA); FreeTensor(bufX); FreeTensor(bufY); FreeTensor(bufOut); return false; }
    }

    if (ws.hasBeta) {
        st = aclnnMulsGetWorkspaceSize(ws.tensorY, ws.sBeta, ws.tensorY, &ws.wsMulsBeta, &ws.execMulsBeta);
        if (st != OK || !ws.execMulsBeta) { FreeTensor(bufA); FreeTensor(bufX); FreeTensor(bufY); FreeTensor(bufOut); return false; }

        st = aclnnAddGetWorkspaceSize(ws.tensorOut, ws.tensorY, ws.sOne, ws.tensorOut, &ws.wsAdd, &ws.execAdd);
        if (st != OK || !ws.execAdd) { FreeTensor(bufA); FreeTensor(bufX); FreeTensor(bufY); FreeTensor(bufOut); return false; }
    }

    // Free temporary host buffer copies (keep bufOut.hOut for D2H)
    std::free(bufA.hostPtr); bufA.hostPtr = nullptr;
    std::free(bufX.hostPtr); bufX.hostPtr = nullptr;
    std::free(bufY.hostPtr); bufY.hostPtr = nullptr;

    return true;
}

static bool ExecuteCase(aclrtStream stream, CaseWorkspace& ws, const S8GemvCase& tc) {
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
        size_t outSize = tc.m * sizeof(int32_t);
        aclrtMemcpy(ws.hOut, outSize, ws.dOut, outSize, ACL_MEMCPY_DEVICE_TO_HOST);
    }

    if (workspace) aclrtFree(workspace);
    return ok;
}

static void CleanupCase(CaseWorkspace& ws) {
    // Only destroy tensors and scalars - skip executor destroy for INT8 tests
    // Executor cleanup causes segfault in CANN 9.1.0 after QuantMatmulV5
    if (ws.tensorA) { aclDestroyTensor(ws.tensorA); ws.tensorA = nullptr; }
    if (ws.tensorX) { aclDestroyTensor(ws.tensorX); ws.tensorX = nullptr; }
    if (ws.tensorY) { aclDestroyTensor(ws.tensorY); ws.tensorY = nullptr; }
    if (ws.tensorOut) { aclDestroyTensor(ws.tensorOut); ws.tensorOut = nullptr; }
    if (ws.x2Scale) { aclDestroyTensor(ws.x2Scale); ws.x2Scale = nullptr; }
    if (ws.sAlpha) { aclDestroyScalar(ws.sAlpha); ws.sAlpha = nullptr; }
    if (ws.sBeta) { aclDestroyScalar(ws.sBeta); ws.sBeta = nullptr; }
    if (ws.sOne) { aclDestroyScalar(ws.sOne); ws.sOne = nullptr; }
    if (ws.hOut) { std::free(ws.hOut); ws.hOut = nullptr; }
    // Skip manual device memory free - aclrtResetDevice handles it
    ws.dX2Scale = nullptr; ws.dA = nullptr; ws.dX = nullptr; ws.dY = nullptr; ws.dOut = nullptr;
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
        {"S8_64",       64,  64,  1, 0},
        {"S8_128",     128, 128, 1, 0},
        {"S8_256_ab",  256, 256, 1, 1},
    };

    int total = static_cast<int>(cases.size());

    // Phase 1: Setup ALL cases
    std::cout << "Phase 1: Setting up all cases (GetWorkspaceSize for all ops)..." << std::endl;
    std::vector<CaseWorkspace> caseWorkspaces(total);
    for (int i = 0; i < total; i++) {
        bool ok = SetupCase(cases[i], caseWorkspaces[i]);
        if (!ok) {
            std::cerr << "[ERROR] Setup failed for case " << i << " (" << cases[i].label << ")" << std::endl;
            for (int j = 0; j <= i; j++) CleanupCase(caseWorkspaces[j]);
            ctx.Cleanup();
            return 1;
        }
        std::cout << "  Case " << i << " (" << cases[i].label << "): planned OK" << std::endl;
    }

    // Phase 2: Execute ALL cases
    std::cout << "\nPhase 2: Executing all cases..." << std::endl;
    int passed = 0;
    aclrtStream stream = ctx.GetStream();

    for (int i = 0; i < total; i++) {
        const auto& tc = cases[i];
        auto& ws = caseWorkspaces[i];

        bool execOk = ExecuteCase(stream, ws, tc);

        DataChecker checker;
        bool matchOk = checker.CompareInt32(ws.hOut, ws.cpuResult.data(), tc.m);

        std::cout << "  [TEST] INT8 M=" << tc.m << " N=" << tc.n
                  << " alpha=" << tc.alpha << " beta=" << tc.beta
                  << " " << (matchOk && execOk ? "PASS" : "FAIL") << std::endl;

        if (matchOk && execOk) passed++;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Summary: " << passed << "/" << total << " cases passed" << std::endl;
    std::cout << "========================================" << std::endl;

    for (int i = 0; i < total; i++) CleanupCase(caseWorkspaces[i]);
    ctx.Cleanup();
    return (passed == total) ? 0 : 1;
}
