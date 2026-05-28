/**
 * @file test_gemm_composite.cpp
 * @brief Precision test for aclnn composite GEMM replacement (aclnnMatmul + Muls + Add)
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

static aclTensor* Create2DTensor(const int64_t* shape, int64_t ndim,
                                  aclDataType dtype, void* devicePtr) {
    int64_t strides[2];
    strides[1] = 1;
    strides[0] = shape[1];
    return aclCreateTensor(shape, ndim, dtype, strides, 0,
                           ACL_FORMAT_ND, shape, ndim, devicePtr);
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

struct GemmCase {
    const char* label;
    int m, n, k;
    bool transA, transB;
    float alpha, beta;
    aclDataType dtype;
    double tolerance;
};

// Per-case workspace to hold tensors and executors
struct CaseWorkspace {
    // Device buffers
    void* dA = nullptr;
    void* dB = nullptr;
    void* dC = nullptr;
    void* dOut = nullptr;
    // Host buffer for result (for D2H copy after execution)
    void* hOut = nullptr;
    // Tensor descriptors
    aclTensor* tensorA = nullptr;
    aclTensor* tensorB = nullptr;
    aclTensor* tensorC = nullptr;
    aclTensor* tensorOut = nullptr;
    // Scalars
    aclScalar* sAlpha = nullptr;
    aclScalar* sBeta = nullptr;
    aclScalar* sOne = nullptr;
    // Executors
    aclOpExecutor* execMatmul = nullptr;
    aclOpExecutor* execMuls = nullptr;
    aclOpExecutor* execMulsBeta = nullptr;
    aclOpExecutor* execAdd = nullptr;
    // Workspace sizes
    uint64_t wsMatmul = 0;
    uint64_t wsMuls = 0;
    uint64_t wsMulsBeta = 0;
    uint64_t wsAdd = 0;
    // CPU golden result
    std::vector<char> cpuResult;
    // Flags
    bool hasAlpha = false;
    bool hasBeta = false;
    // Buffer sizes for cleanup
    size_t sizeA = 0, sizeB = 0, sizeC = 0, sizeOut = 0;
};

static bool SetupCase(const GemmCase& tc, CaseWorkspace& ws) {
    int64_t numOut = tc.m * tc.n;
    size_t outSize = numOut * GetDtypeSize(tc.dtype);

    int64_t aRows = tc.m, aCols = tc.k;
    if (tc.transA) { aRows = tc.k; aCols = tc.m; }
    int64_t bRows = tc.k, bCols = tc.n;
    if (tc.transB) { bRows = tc.n; bCols = tc.k; }

    size_t aSize = aRows * aCols * GetDtypeSize(tc.dtype);
    size_t bSize = bRows * bCols * GetDtypeSize(tc.dtype);

    ws.sizeA = aSize; ws.sizeB = bSize; ws.sizeC = outSize; ws.sizeOut = outSize;

    // Generate random data
    std::vector<char> cpuA(aSize), cpuB(bSize), cpuC(outSize);

    if (tc.dtype == ACL_FLOAT16) {
        FillRandomFloat16(cpuA.data(), aRows * aCols);
        FillRandomFloat16(cpuB.data(), bRows * bCols);
        FillRandomFloat16(cpuC.data(), numOut);
    } else if (tc.dtype == ACL_FLOAT) {
        FillRandomFloat(cpuA.data(), aRows * aCols);
        FillRandomFloat(cpuB.data(), bRows * bCols);
        FillRandomFloat(cpuC.data(), numOut);
    } else {
        FillRandomBFloat16(cpuA.data(), aRows * aCols);
        FillRandomBFloat16(cpuB.data(), bRows * bCols);
        FillRandomBFloat16(cpuC.data(), numOut);
    }

    // CPU golden
    ws.cpuResult.resize(outSize);
    std::memcpy(ws.cpuResult.data(), cpuC.data(), outSize);
    if (tc.dtype == ACL_FLOAT16) {
        CpuGemmFP16(reinterpret_cast<aclFloat16*>(cpuA.data()),
                    reinterpret_cast<aclFloat16*>(cpuB.data()),
                    reinterpret_cast<aclFloat16*>(ws.cpuResult.data()),
                    tc.m, tc.n, tc.k, tc.alpha, tc.beta, tc.transA, tc.transB);
    } else if (tc.dtype == ACL_FLOAT) {
        CpuGemmFloat(reinterpret_cast<float*>(cpuA.data()),
                     reinterpret_cast<float*>(cpuB.data()),
                     reinterpret_cast<float*>(ws.cpuResult.data()),
                     tc.m, tc.n, tc.k, tc.alpha, tc.beta, tc.transA, tc.transB);
    } else {
        CpuGemmBF16(reinterpret_cast<uint16_t*>(cpuA.data()),
                    reinterpret_cast<uint16_t*>(cpuB.data()),
                    reinterpret_cast<uint16_t*>(ws.cpuResult.data()),
                    tc.m, tc.n, tc.k, tc.alpha, tc.beta, tc.transA, tc.transB);
    }

    // Pre-transpose for NPU
    std::vector<char> npuA(aSize), npuB(bSize);
    if (tc.transA) {
        TransposeMatrix(cpuA.data(), npuA.data(), aRows, aCols, tc.dtype);
    } else {
        std::memcpy(npuA.data(), cpuA.data(), aSize);
    }
    if (tc.transB) {
        TransposeMatrix(cpuB.data(), npuB.data(), bRows, bCols, tc.dtype);
    } else {
        std::memcpy(npuB.data(), cpuB.data(), bSize);
    }

    // Allocate device memory
    TensorBuffer bufA = AllocTensor(aSize);
    TensorBuffer bufB = AllocTensor(bSize);
    TensorBuffer bufC = AllocTensor(outSize);
    TensorBuffer bufOut = AllocTensor(outSize);
    if (!bufA.hostPtr || !bufB.hostPtr || !bufC.hostPtr || !bufOut.hostPtr) {
        FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC); FreeTensor(bufOut);
        return false;
    }
    std::memcpy(bufA.hostPtr, npuA.data(), aSize);
    std::memcpy(bufB.hostPtr, npuB.data(), bSize);
    std::memcpy(bufC.hostPtr, cpuC.data(), outSize);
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

    ws.tensorA = Create2DTensor(shapeA, 2, tc.dtype, ws.dA);
    ws.tensorB = Create2DTensor(shapeB, 2, tc.dtype, ws.dB);
    ws.tensorC = Create2DTensor(shapeOut, 2, tc.dtype, ws.dC);
    ws.tensorOut = Create2DTensor(shapeOut, 2, tc.dtype, ws.dOut);

    ws.hasAlpha = (tc.alpha != 1.0f);
    ws.hasBeta = (tc.beta != 0.0f);

    float alphaVal = tc.alpha, betaVal = tc.beta, oneVal = 1.0f;
    ws.sAlpha = aclCreateScalar(&alphaVal, ACL_FLOAT);
    ws.sBeta = aclCreateScalar(&betaVal, ACL_FLOAT);
    ws.sOne = aclCreateScalar(&oneVal, ACL_FLOAT);

    // Phase 1: Get ALL workspace sizes BEFORE executing any op
    aclnnStatus st = aclnnMatmulGetWorkspaceSize(ws.tensorA, ws.tensorB, ws.tensorOut, 0, &ws.wsMatmul, &ws.execMatmul);
    if (st != OK || !ws.execMatmul) { FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC); FreeTensor(bufOut); return false; }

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

    // Free host-side buffer structs (keep device buffers)
    std::free(bufA.hostPtr); bufA.hostPtr = nullptr;
    std::free(bufB.hostPtr); bufB.hostPtr = nullptr;
    std::free(bufC.hostPtr); bufC.hostPtr = nullptr;
    // bufOut.hostPtr is kept in ws.hOut for D2H later

    return true;
}

static bool ExecuteCase(aclrtStream stream, CaseWorkspace& ws, const GemmCase& tc) {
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

    // D2H copy
    if (ok && ws.hOut) {
        size_t outSize = tc.m * tc.n * GetDtypeSize(tc.dtype);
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
    if (ws.tensorB) { aclDestroyTensor(ws.tensorB); ws.tensorB = nullptr; }
    if (ws.tensorC) { aclDestroyTensor(ws.tensorC); ws.tensorC = nullptr; }
    if (ws.tensorOut) { aclDestroyTensor(ws.tensorOut); ws.tensorOut = nullptr; }
    if (ws.sAlpha) { aclDestroyScalar(ws.sAlpha); ws.sAlpha = nullptr; }
    if (ws.sBeta) { aclDestroyScalar(ws.sBeta); ws.sBeta = nullptr; }
    if (ws.sOne) { aclDestroyScalar(ws.sOne); ws.sOne = nullptr; }
    if (ws.dA) { aclrtFree(ws.dA); ws.dA = nullptr; }
    if (ws.dB) { aclrtFree(ws.dB); ws.dB = nullptr; }
    if (ws.dC) { aclrtFree(ws.dC); ws.dC = nullptr; }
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
    std::cout << "Test: GEMM Composite Precision (FP16/FP32/BF16)" << std::endl;
    std::cout << "Composite: aclnnMatmul + aclnnMuls(alpha) + aclnnMuls(beta) + aclnnAdd" << std::endl;
    std::cout << "Golden: CPU FP32 accumulation" << std::endl;
    std::cout << "========================================" << std::endl;

    std::vector<GemmCase> cases = {
        // FP16 - composite precision is slightly lower than fused GEMM due to intermediate FP16 results
        {"FP16_64_NN",   64,  64,  64,  false, false, 1.0f, 0.0f, ACL_FLOAT16, 1e-2},
        {"FP16_64_TN",   64,  64,  64,  true,  false, 1.0f, 0.0f, ACL_FLOAT16, 1e-2},
        {"FP16_64_NT",   64,  64,  64,  false, true,  1.0f, 0.0f, ACL_FLOAT16, 1e-2},
        {"FP16_256_ab",  256, 256, 256, false, false, 1.5f, 0.5f, ACL_FLOAT16, 5e-2},
        // FP32 - high precision maintained through composite ops
        {"FP32_64_NN",   64,  64,  64,  false, false, 1.0f, 0.0f, ACL_FLOAT, 5e-4},
        {"FP32_128_ab",  128, 128, 128, false, false, 2.0f, 1.0f, ACL_FLOAT, 1e-3},
        // BF16 - lower precision due to 7-bit mantissa, composite adds extra error
        {"BF16_64_NN",   64,  64,  64,  false, false, 1.0f, 0.0f, ACL_BF16, 1e-1},
        {"BF16_128_ab",  128, 128, 128, false, false, 1.0f, 0.5f, ACL_BF16, 1e-1},
    };

    int total = static_cast<int>(cases.size());

    // Phase 1: Setup ALL cases (create tensors, call GetWorkspaceSize for ALL ops)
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

        // Compare results
        DataChecker checker;
        bool matchOk = false;
        int64_t numOut = tc.m * tc.n;
        if (tc.dtype == ACL_FLOAT16) {
            matchOk = checker.CompareFloat16(ws.hOut, ws.cpuResult.data(), numOut, tc.tolerance);
        } else if (tc.dtype == ACL_FLOAT) {
            matchOk = checker.CompareFloat(ws.hOut, ws.cpuResult.data(), numOut, tc.tolerance);
        } else {
            matchOk = checker.CompareBFloat16(ws.hOut, ws.cpuResult.data(), numOut, tc.tolerance);
        }

        const char* dtypeStr = (tc.dtype == ACL_FLOAT16) ? "FP16" :
                               (tc.dtype == ACL_FLOAT) ? "FP32" : "BF16";
        const char* tA = tc.transA ? "T" : "N";
        const char* tB = tc.transB ? "T" : "N";

        std::cout << "  [TEST] " << dtypeStr << " " << tc.m << "x" << tc.n << "x" << tc.k
                  << " transA=" << tA << " transB=" << tB
                  << " alpha=" << tc.alpha << " beta=" << tc.beta
                  << " " << (matchOk && execOk ? "PASS" : "FAIL") << std::endl;
        std::cout << "    CPU  [0:4] = ";
        if (tc.dtype == ACL_FLOAT16) {
            for (int j = 0; j < 4 && j < (int)numOut; j++)
                std::cout << aclFloat16ToFloat(reinterpret_cast<aclFloat16*>(ws.cpuResult.data())[j]) << " ";
        } else if (tc.dtype == ACL_FLOAT) {
            for (int j = 0; j < 4 && j < (int)numOut; j++)
                std::cout << reinterpret_cast<float*>(ws.cpuResult.data())[j] << " ";
        } else {
            auto bf16_to_f = [](uint16_t v) -> float {
                uint32_t b = static_cast<uint32_t>(v) << 16;
                float f; std::memcpy(&f, &b, sizeof(float));
                return f;
            };
            for (int j = 0; j < 4 && j < (int)numOut; j++)
                std::cout << bf16_to_f(reinterpret_cast<uint16_t*>(ws.cpuResult.data())[j]) << " ";
        }
        std::cout << std::endl;

        std::cout << "    NPU  [0:4] = ";
        if (tc.dtype == ACL_FLOAT16) {
            for (int j = 0; j < 4 && j < (int)numOut; j++)
                std::cout << aclFloat16ToFloat(reinterpret_cast<aclFloat16*>(ws.hOut)[j]) << " ";
        } else if (tc.dtype == ACL_FLOAT) {
            for (int j = 0; j < 4 && j < (int)numOut; j++)
                std::cout << reinterpret_cast<float*>(ws.hOut)[j] << " ";
        } else {
            auto bf16_to_f = [](uint16_t v) -> float {
                uint32_t b = static_cast<uint32_t>(v) << 16;
                float f; std::memcpy(&f, &b, sizeof(float));
                return f;
            };
            for (int j = 0; j < 4 && j < (int)numOut; j++)
                std::cout << bf16_to_f(reinterpret_cast<uint16_t*>(ws.hOut)[j]) << " ";
        }
        std::cout << std::endl;

        std::cout << "    max_error=" << checker.GetMaxError()
                  << " mean_error=" << checker.GetMeanError()
                  << " tol=" << tc.tolerance << std::endl;

        if (matchOk && execOk) passed++;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Summary: " << passed << "/" << total << " cases passed" << std::endl;
    std::cout << "========================================" << std::endl;

    // Cleanup
    for (int i = 0; i < total; i++) {
        CleanupCase(caseWorkspaces[i]);
    }
    ctx.Cleanup();
    return (passed == total) ? 0 : 1;
}
