/**
 * @file test_gemv_composite.cpp
 * @brief Precision test for GEMV composite replacement (FP16/FP32/BF16)
 *
 * Tests: aclblasGemvEx / aclblasHgemv composite replacement
 * Formula: y = alpha * op(A) * x + beta * y
 * Composite: aclnnMatmul(n=1) + aclnnMuls(alpha) + aclnnMuls(beta) + aclnnAdd
 *
 * CRITICAL WORKAROUND for CANN 9.1.0: GetWorkspaceSize must be called for ALL ops
 * in ALL test cases BEFORE executing ANY op. Calling GetWorkspaceSize after execution
 * causes error 561103 (ACLNN_ERR_INNER_NULLPTR) or segfault.
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

#include "framework/test_context.h"
#include "utils/tensor_utils.h"
#include "utils/data_generator.h"
#include "utils/data_checker.h"
#include "include/cpu_reference.h"

static size_t GetDtypeSize(aclDataType dtype) {
    switch (dtype) {
        case ACL_FLOAT16: return 2;
        case ACL_FLOAT:   return 4;
        case ACL_BF16:    return 2;
        default:          return 4;
    }
}

static void TransposeMatrix(const void* src, void* dst,
                            int64_t rows, int64_t cols, aclDataType dtype) {
    size_t elemSize = GetDtypeSize(dtype);
    for (int64_t i = 0; i < rows; i++) {
        for (int64_t j = 0; j < cols; j++) {
            int64_t srcIdx = i * cols + j;
            int64_t dstIdx = j * rows + i;
            std::memcpy(static_cast<char*>(dst) + dstIdx * elemSize,
                        static_cast<const char*>(src) + srcIdx * elemSize,
                        elemSize);
        }
    }
}

struct GemvCase {
    const char* label;
    int m, n;
    bool transA;
    float alpha, beta;
    aclDataType dtype;
    double tolerance;
};

struct CaseWorkspace {
    void* dA = nullptr, *dX = nullptr, *dY = nullptr, *dOut = nullptr;
    void* hOut = nullptr;
    aclTensor* tensorA = nullptr, *tensorX = nullptr;
    aclTensor* tensorY = nullptr, *tensorOut = nullptr;
    aclScalar* sAlpha = nullptr, *sBeta = nullptr, *sOne = nullptr;
    aclOpExecutor* execMatmul = nullptr, *execMuls = nullptr;
    aclOpExecutor* execMulsBeta = nullptr, *execAdd = nullptr;
    uint64_t wsMatmul = 0, wsMuls = 0, wsMulsBeta = 0, wsAdd = 0;
    std::vector<char> cpuResult;
    bool hasAlpha = false, hasBeta = false;
};

static bool SetupCase(const GemvCase& tc, CaseWorkspace& ws) {
    int64_t out_dim = tc.transA ? tc.n : tc.m;
    int64_t inner_dim = tc.transA ? tc.m : tc.n;

    size_t elemSize = GetDtypeSize(tc.dtype);
    size_t aSize = static_cast<size_t>(tc.m) * tc.n * elemSize;
    size_t xSize = inner_dim * elemSize;
    size_t ySize = out_dim * elemSize;

    // Generate random data
    std::vector<char> cpuA(tc.m * tc.n * elemSize), cpuX(xSize), cpuY(ySize);
    if (tc.dtype == ACL_FLOAT16) {
        FillRandomFloat16(cpuA.data(), tc.m * tc.n);
        FillRandomFloat16(cpuX.data(), inner_dim);
        FillRandomFloat16(cpuY.data(), out_dim);
    } else if (tc.dtype == ACL_FLOAT) {
        FillRandomFloat(cpuA.data(), tc.m * tc.n);
        FillRandomFloat(cpuX.data(), inner_dim);
        FillRandomFloat(cpuY.data(), out_dim);
    } else {
        FillRandomBFloat16(cpuA.data(), tc.m * tc.n);
        FillRandomBFloat16(cpuX.data(), inner_dim);
        FillRandomBFloat16(cpuY.data(), out_dim);
    }

    // CPU golden
    ws.cpuResult.resize(ySize);
    std::memcpy(ws.cpuResult.data(), cpuY.data(), ySize);
    if (tc.dtype == ACL_FLOAT16) {
        CpuGemvFP16(reinterpret_cast<aclFloat16*>(cpuA.data()),
                    reinterpret_cast<aclFloat16*>(cpuX.data()),
                    reinterpret_cast<aclFloat16*>(ws.cpuResult.data()),
                    tc.m, tc.n, tc.alpha, tc.beta, tc.transA);
    } else if (tc.dtype == ACL_FLOAT) {
        CpuGemvFloat(reinterpret_cast<float*>(cpuA.data()),
                     reinterpret_cast<float*>(cpuX.data()),
                     reinterpret_cast<float*>(ws.cpuResult.data()),
                     tc.m, tc.n, tc.alpha, tc.beta, tc.transA);
    } else {
        CpuGemvBF16(reinterpret_cast<uint16_t*>(cpuA.data()),
                    reinterpret_cast<uint16_t*>(cpuX.data()),
                    reinterpret_cast<uint16_t*>(ws.cpuResult.data()),
                    tc.m, tc.n, tc.alpha, tc.beta, tc.transA);
    }

    // Pre-transpose A for NPU if transA is set
    std::vector<char> npuA(aSize);
    if (tc.transA) {
        TransposeMatrix(cpuA.data(), npuA.data(), tc.m, tc.n, tc.dtype);
    } else {
        std::memcpy(npuA.data(), cpuA.data(), aSize);
    }

    // Allocate device memory
    TensorBuffer bufA = AllocTensor(aSize);
    TensorBuffer bufX = AllocTensor(xSize);
    TensorBuffer bufY = AllocTensor(ySize);
    TensorBuffer bufOut = AllocTensor(ySize);
    if (!bufA.hostPtr || !bufX.hostPtr || !bufY.hostPtr || !bufOut.hostPtr) {
        FreeTensor(bufA); FreeTensor(bufX); FreeTensor(bufY); FreeTensor(bufOut);
        return false;
    }
    std::memcpy(bufA.hostPtr, npuA.data(), aSize);
    std::memcpy(bufX.hostPtr, cpuX.data(), xSize);
    std::memcpy(bufY.hostPtr, cpuY.data(), ySize);
    std::memset(bufOut.hostPtr, 0, ySize);
    HostToDevice(bufA); HostToDevice(bufX); HostToDevice(bufY); HostToDevice(bufOut);

    ws.dA = bufA.devicePtr; ws.dX = bufX.devicePtr;
    ws.dY = bufY.devicePtr; ws.dOut = bufOut.devicePtr;
    ws.hOut = bufOut.hostPtr;

    // Tensor shapes: after pre-transpose, A is always {out_dim, inner_dim}
    int64_t shapeA[2] = {out_dim, inner_dim};
    int64_t shapeX[2] = {inner_dim, 1};
    int64_t shapeOut[2] = {out_dim, 1};

    ws.tensorA = aclCreateTensor(shapeA, 2, tc.dtype, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, ws.dA);
    ws.tensorX = aclCreateTensor(shapeX, 2, tc.dtype, nullptr, 0, ACL_FORMAT_ND, shapeX, 2, ws.dX);
    ws.tensorY = aclCreateTensor(shapeOut, 2, tc.dtype, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, ws.dY);
    ws.tensorOut = aclCreateTensor(shapeOut, 2, tc.dtype, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, ws.dOut);

    ws.hasAlpha = (tc.alpha != 1.0f);
    ws.hasBeta = (tc.beta != 0.0f);

    float alphaVal = tc.alpha, betaVal = tc.beta, oneVal = 1.0f;
    ws.sAlpha = aclCreateScalar(&alphaVal, ACL_FLOAT);
    ws.sBeta = aclCreateScalar(&betaVal, ACL_FLOAT);
    ws.sOne = aclCreateScalar(&oneVal, ACL_FLOAT);

    // Phase 1: Get ALL workspace sizes BEFORE executing any op
    aclnnStatus st = aclnnMatmulGetWorkspaceSize(ws.tensorA, ws.tensorX, ws.tensorOut, 0, &ws.wsMatmul, &ws.execMatmul);
    if (st != OK || !ws.execMatmul) { FreeTensor(bufA); FreeTensor(bufX); FreeTensor(bufY); FreeTensor(bufOut); return false; }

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

    // Free host-side buffer structs (keep device buffers)
    std::free(bufA.hostPtr); bufA.hostPtr = nullptr;
    std::free(bufX.hostPtr); bufX.hostPtr = nullptr;
    std::free(bufY.hostPtr); bufY.hostPtr = nullptr;
    // bufOut.hostPtr is kept in ws.hOut for D2H later

    return true;
}

static bool ExecuteCase(aclrtStream stream, CaseWorkspace& ws, const GemvCase& tc) {
    void* workspace = nullptr;
    uint64_t maxWs = ws.wsMatmul;
    if (ws.wsMuls > maxWs) maxWs = ws.wsMuls;
    if (ws.wsMulsBeta > maxWs) maxWs = ws.wsMulsBeta;
    if (ws.wsAdd > maxWs) maxWs = ws.wsAdd;

    if (maxWs > 0) aclrtMalloc(&workspace, maxWs, ACL_MEM_MALLOC_HUGE_FIRST);

    aclnnStatus st;
    bool ok = true;

    st = aclnnMatmul(workspace, ws.wsMatmul, ws.execMatmul, stream);
    if (st != OK) { std::cerr << "    [ERROR] Matmul exec: st=" << st << std::endl; ok = false; }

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
        size_t outSize = static_cast<size_t>(tc.m > tc.n ? tc.m : tc.n) * GetDtypeSize(tc.dtype);
        int64_t out_dim = tc.transA ? tc.n : tc.m;
        outSize = out_dim * GetDtypeSize(tc.dtype);
        aclrtMemcpy(ws.hOut, outSize, ws.dOut, outSize, ACL_MEMCPY_DEVICE_TO_HOST);
    }

    if (workspace) aclrtFree(workspace);
    return ok;
}

static void CleanupCase(CaseWorkspace& ws) {
    if (ws.execMatmul) { aclDestroyAclOpExecutor(ws.execMatmul); ws.execMatmul = nullptr; }
    if (ws.execMuls) { aclDestroyAclOpExecutor(ws.execMuls); ws.execMuls = nullptr; }
    if (ws.execMulsBeta) { aclDestroyAclOpExecutor(ws.execMulsBeta); ws.execMulsBeta = nullptr; }
    if (ws.execAdd) { aclDestroyAclOpExecutor(ws.execAdd); ws.execAdd = nullptr; }
    if (ws.tensorA) { aclDestroyTensor(ws.tensorA); ws.tensorA = nullptr; }
    if (ws.tensorX) { aclDestroyTensor(ws.tensorX); ws.tensorX = nullptr; }
    if (ws.tensorY) { aclDestroyTensor(ws.tensorY); ws.tensorY = nullptr; }
    if (ws.tensorOut) { aclDestroyTensor(ws.tensorOut); ws.tensorOut = nullptr; }
    if (ws.sAlpha) { aclDestroyScalar(ws.sAlpha); ws.sAlpha = nullptr; }
    if (ws.sBeta) { aclDestroyScalar(ws.sBeta); ws.sBeta = nullptr; }
    if (ws.sOne) { aclDestroyScalar(ws.sOne); ws.sOne = nullptr; }
    if (ws.dA) { aclrtFree(ws.dA); ws.dA = nullptr; }
    if (ws.dX) { aclrtFree(ws.dX); ws.dX = nullptr; }
    if (ws.dY) { aclrtFree(ws.dY); ws.dY = nullptr; }
    if (ws.dOut) { aclrtFree(ws.dOut); ws.dOut = nullptr; }
    if (ws.hOut) { std::free(ws.hOut); ws.hOut = nullptr; }
}

int main() {
    TestContext ctx;
    if (!ctx.Initialize()) {
        std::cerr << "[FATAL] TestContext initialization failed" << std::endl;
        return 1;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Test: GEMV Composite Precision (FP16/FP32/BF16)" << std::endl;
    std::cout << "Composite: aclnnMatmul(n=1) + aclnnMuls + aclnnAdd" << std::endl;
    std::cout << "Golden: CPU FP32 accumulation" << std::endl;
    std::cout << "========================================" << std::endl;

    std::vector<GemvCase> cases = {
        // FP16 - composite precision slightly lower than fused
        {"FP16_64_N",  64,  64,  false, 1.0f, 0.0f, ACL_FLOAT16, 1e-2},
        {"FP16_64_T",  64,  64,  true,  1.0f, 0.0f, ACL_FLOAT16, 1e-2},
        {"FP16_256_N", 256, 256, false, 1.5f, 0.5f, ACL_FLOAT16, 5e-2},
        // FP32 - high precision
        {"FP32_64_N",  64,  64,  false, 1.0f, 0.0f, ACL_FLOAT, 5e-4},
        {"FP32_128_N", 128, 128, false, 2.0f, 1.0f, ACL_FLOAT, 1e-3},
        // BF16 - lower precision due to 7-bit mantissa
        {"BF16_64_N",  64,  64,  false, 1.0f, 0.0f, ACL_BF16, 1e-1},
        {"BF16_128_N", 128, 128, false, 1.0f, 0.5f, ACL_BF16, 1e-1},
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
        bool matchOk = false;
        int64_t out_dim = tc.transA ? tc.n : tc.m;
        if (tc.dtype == ACL_FLOAT16) {
            matchOk = checker.CompareFloat16(ws.hOut, ws.cpuResult.data(), out_dim, tc.tolerance);
        } else if (tc.dtype == ACL_FLOAT) {
            matchOk = checker.CompareFloat(ws.hOut, ws.cpuResult.data(), out_dim, tc.tolerance);
        } else {
            matchOk = checker.CompareBFloat16(ws.hOut, ws.cpuResult.data(), out_dim, tc.tolerance);
        }

        const char* dtypeStr = (tc.dtype == ACL_FLOAT16) ? "FP16" :
                               (tc.dtype == ACL_FLOAT) ? "FP32" : "BF16";
        std::cout << "  [TEST] " << dtypeStr << " M=" << tc.m << " N=" << tc.n
                  << " transA=" << (tc.transA ? "T" : "N")
                  << " alpha=" << tc.alpha << " beta=" << tc.beta
                  << " " << (matchOk && execOk ? "PASS" : "FAIL") << std::endl;
        std::cout << "    max_error=" << checker.GetMaxError()
                  << " mean_error=" << checker.GetMeanError()
                  << " tol=" << tc.tolerance << std::endl;

        if (matchOk && execOk) passed++;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Summary: " << passed << "/" << total << " cases passed" << std::endl;
    std::cout << "========================================" << std::endl;

    for (int i = 0; i < total; i++) CleanupCase(caseWorkspaces[i]);
    ctx.Cleanup();
    return (passed == total) ? 0 : 1;
}
