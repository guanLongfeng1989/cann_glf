/**
 * @file test_gemm_composite.cpp
 * @brief Precision test for GEMM replacement via composite operators (FP16/FP32/BF16)
 *
 * Tests: aclblasGemmEx / aclblasHgemm composite replacement
 * Formula: C = alpha * op(A) * op(B) + beta * C
 * Composite: aclnnMatmul + aclnnMuls(alpha) + aclnnMuls(beta) + aclnnAdd
 *
 * Strategy: Phase1 GetWorkspaceSize for ALL ops, Phase2 execute with shared workspace.
 * Uses inplace ops to reduce intermediate buffers.
 *
 * NOTE: aclnnMuls takes host-side aclScalar*, not device-side aclTensor*.
 *
 * NOTE: aclnnMatmul does not support transpose, so data is pre-transposed on host
 * when transA/transB is true.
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

// ---- Helpers ----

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

// Pre-transpose a 2D matrix from {rows, cols} to {cols, rows}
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

// ---- Composite GEMM: Phase1 GetWS, Phase2 Execute ----
// Phase1: aclnnMatmulGetWS + aclnnMulsGetWS(alpha) + aclnnMulsGetWS(beta) + aclnnAddGetWS
// Phase2: Execute all with shared workspace, single sync at end

static bool RunCompositeGemm(aclrtStream stream,
                              void* dA, void* dB, void* dC, void* dOut,
                              int64_t m, int64_t n, int64_t k,
                              float alpha, float beta,
                              aclDataType dtype) {
    int64_t shapeA[2] = {m, k};
    int64_t shapeB[2] = {k, n};
    int64_t shapeOut[2] = {m, n};

    aclTensor* tensorA = Create2DTensor(shapeA, 2, dtype, dA);
    aclTensor* tensorB = Create2DTensor(shapeB, 2, dtype, dB);
    aclTensor* tensorC = Create2DTensor(shapeOut, 2, dtype, dC);
    aclTensor* tensorOut = Create2DTensor(shapeOut, 2, dtype, dOut);

    if (!tensorA || !tensorB || !tensorC || !tensorOut) {
        std::cerr << "  [ERROR] Tensor creation failed" << std::endl;
        return false;
    }

    // Host-side scalars
    aclScalar* sAlpha = aclCreateScalar(&alpha, ACL_FLOAT);
    aclScalar* sBeta  = aclCreateScalar(&beta, ACL_FLOAT);
    float oneVal = 1.0f;
    aclScalar* sOne = aclCreateScalar(&oneVal, ACL_FLOAT);

    if (!sAlpha || !sBeta || !sOne) {
        std::cerr << "  [ERROR] Scalar creation failed" << std::endl;
        aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC); aclDestroyTensor(tensorOut);
        return false;
    }

    bool hasAlpha = (alpha != 1.0f);
    bool hasBeta  = (beta != 0.0f);

    // ========== Phase 1: GetWorkspaceSize for ALL ops BEFORE any execution ==========
    aclOpExecutor *execMatmul = nullptr, *execMuls = nullptr;
    aclOpExecutor *execMulsBeta = nullptr, *execAdd = nullptr;
    uint64_t wsMatmul = 0, wsMuls = 0, wsMulsBeta = 0, wsAdd = 0;
    uint64_t maxWs = 0;
    void* workspace = nullptr;
    aclnnStatus st;
    bool ok = true;

    // Matmul: A @ B -> tensorOut (write directly to output)
    std::cout << "  [Phase1] aclnnMatmulGetWorkspaceSize..." << std::endl;
    st = aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &wsMatmul, &execMatmul);
    std::cout << "    st=" << st << " ws=" << wsMatmul << " exec=" << (void*)execMatmul << std::endl;
    if (st != OK || !execMatmul) {
        std::cerr << "  [ERROR] Matmul GetWS failed: st=" << st << std::endl;
        goto cleanup;
    }

    // Alpha scaling: inplace on tensorOut
    if (hasAlpha) {
        std::cout << "  [Phase1] aclnnMulsGetWorkspaceSize(alpha)..." << std::endl;
        st = aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorOut, &wsMuls, &execMuls);
        std::cout << "    st=" << st << " ws=" << wsMuls << " exec=" << (void*)execMuls << std::endl;
        if (st != OK || !execMuls) {
            std::cerr << "  [ERROR] Muls(alpha) GetWS failed: st=" << st << std::endl;
            goto cleanup;
        }
    }

    // Beta scaling: inplace on tensorC, then add
    if (hasBeta) {
        std::cout << "  [Phase1] aclnnMulsGetWorkspaceSize(beta)..." << std::endl;
        st = aclnnMulsGetWorkspaceSize(tensorC, sBeta, tensorC, &wsMulsBeta, &execMulsBeta);
        std::cout << "    st=" << st << " ws=" << wsMulsBeta << " exec=" << (void*)execMulsBeta << std::endl;
        if (st != OK || !execMulsBeta) {
            std::cerr << "  [ERROR] Muls(beta) GetWS failed: st=" << st << std::endl;
            goto cleanup;
        }

        std::cout << "  [Phase1] aclnnAddGetWorkspaceSize..." << std::endl;
        st = aclnnAddGetWorkspaceSize(tensorOut, tensorC, sOne, tensorOut, &wsAdd, &execAdd);
        std::cout << "    st=" << st << " ws=" << wsAdd << " exec=" << (void*)execAdd << std::endl;
        if (st != OK || !execAdd) {
            std::cerr << "  [ERROR] Add GetWS failed: st=" << st << std::endl;
            goto cleanup;
        }
    }

    // ========== Phase 2: Execute with shared workspace ==========
    maxWs = wsMatmul;
    if (wsMuls > maxWs) maxWs = wsMuls;
    if (wsMulsBeta > maxWs) maxWs = wsMulsBeta;
    if (wsAdd > maxWs) maxWs = wsAdd;

    if (maxWs > 0) {
        aclrtMalloc(&workspace, maxWs, ACL_MEM_MALLOC_HUGE_FIRST);
        std::cout << "  [Phase2] Workspace allocated: " << maxWs << " bytes" << std::endl;
    }

    std::cout << "  [Phase2] Executing operators..." << std::endl;
    aclnnMatmul(workspace, wsMatmul, execMatmul, stream);
    std::cout << "    Matmul dispatched" << std::endl;

    if (execMuls) {
        aclnnMuls(workspace, wsMuls, execMuls, stream);
        std::cout << "    Muls(alpha) dispatched" << std::endl;
    }
    if (execMulsBeta) {
        aclnnMuls(workspace, wsMulsBeta, execMulsBeta, stream);
        std::cout << "    Muls(beta) dispatched" << std::endl;
    }
    if (execAdd) {
        aclnnAdd(workspace, wsAdd, execAdd, stream);
        std::cout << "    Add dispatched" << std::endl;
    }

    aclrtSynchronizeStream(stream);
    std::cout << "  [Phase2] Stream synced" << std::endl;

    if (workspace) aclrtFree(workspace);
    return true;

cleanup:
    if (workspace) aclrtFree(workspace);
    return false;
}

struct GemmCase {
    const char* label;
    int m, n, k;
    bool transA, transB;
    float alpha, beta;
    aclDataType dtype;
    double tolerance;
};

static bool RunSingleGemmCase(TestContext& ctx, const GemmCase& tc) {
    aclrtStream stream = ctx.GetStream();
    int64_t numOut = tc.m * tc.n;
    size_t outSize = numOut * GetDtypeSize(tc.dtype);

    int64_t aRows = tc.m, aCols = tc.k;
    if (tc.transA) { aRows = tc.k; aCols = tc.m; }
    int64_t bRows = tc.k, bCols = tc.n;
    if (tc.transB) { bRows = tc.n; bCols = tc.k; }

    size_t aSize = aRows * aCols * GetDtypeSize(tc.dtype);
    size_t bSize = bRows * bCols * GetDtypeSize(tc.dtype);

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

    std::vector<char> cpuResult(outSize);
    std::memcpy(cpuResult.data(), cpuC.data(), outSize);
    if (tc.dtype == ACL_FLOAT16) {
        CpuGemmFP16(reinterpret_cast<aclFloat16*>(cpuA.data()),
                    reinterpret_cast<aclFloat16*>(cpuB.data()),
                    reinterpret_cast<aclFloat16*>(cpuResult.data()),
                    tc.m, tc.n, tc.k, tc.alpha, tc.beta, tc.transA, tc.transB);
    } else if (tc.dtype == ACL_FLOAT) {
        CpuGemmFloat(reinterpret_cast<float*>(cpuA.data()),
                     reinterpret_cast<float*>(cpuB.data()),
                     reinterpret_cast<float*>(cpuResult.data()),
                     tc.m, tc.n, tc.k, tc.alpha, tc.beta, tc.transA, tc.transB);
    } else {
        CpuGemmBF16(reinterpret_cast<uint16_t*>(cpuA.data()),
                    reinterpret_cast<uint16_t*>(cpuB.data()),
                    reinterpret_cast<uint16_t*>(cpuResult.data()),
                    tc.m, tc.n, tc.k, tc.alpha, tc.beta, tc.transA, tc.transB);
    }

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

    TensorBuffer bufA = AllocTensor(aSize);
    TensorBuffer bufB = AllocTensor(bSize);
    TensorBuffer bufC = AllocTensor(outSize);
    TensorBuffer bufOut = AllocTensor(outSize);

    if (!bufA.hostPtr || !bufB.hostPtr || !bufC.hostPtr || !bufOut.hostPtr) {
        std::cerr << "  [ERROR] Memory allocation failed" << std::endl;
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

    aclrtSynchronizeStream(stream);
    bool aclnnOk = RunCompositeGemm(stream,
        bufA.devicePtr, bufB.devicePtr, bufC.devicePtr, bufOut.devicePtr,
        tc.m, tc.n, tc.k, tc.alpha, tc.beta, tc.dtype);

    if (!aclnnOk) {
        std::cerr << "  [ERROR] ACLNN composite GEMM execution failed" << std::endl;
        FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC); FreeTensor(bufOut);
        return false;
    }

    aclrtSynchronizeStream(stream);
    DeviceToHost(bufOut);

    DataChecker checker;
    bool matchOk = false;
    if (tc.dtype == ACL_FLOAT16) {
        matchOk = checker.CompareFloat16(bufOut.hostPtr, cpuResult.data(), numOut, tc.tolerance);
    } else if (tc.dtype == ACL_FLOAT) {
        matchOk = checker.CompareFloat(bufOut.hostPtr, cpuResult.data(), numOut, tc.tolerance);
    } else {
        matchOk = checker.CompareBFloat16(bufOut.hostPtr, cpuResult.data(), numOut, tc.tolerance);
    }

    const char* dtypeStr = (tc.dtype == ACL_FLOAT16) ? "FP16" :
                           (tc.dtype == ACL_FLOAT) ? "FP32" : "BF16";
    const char* tA = tc.transA ? "T" : "N";
    const char* tB = tc.transB ? "T" : "N";

    std::cout << "  [TEST] " << dtypeStr << " " << tc.m << "x" << tc.n << "x" << tc.k
              << " transA=" << tA << " transB=" << tB
              << " alpha=" << tc.alpha << " beta=" << tc.beta << std::endl;
    std::cout << "    CPU  [0:4] = ";
    if (tc.dtype == ACL_FLOAT16) {
        for (int i = 0; i < 4 && i < (int)numOut; i++)
            std::cout << aclFloat16ToFloat(reinterpret_cast<aclFloat16*>(cpuResult.data())[i]) << " ";
    } else if (tc.dtype == ACL_FLOAT) {
        for (int i = 0; i < 4 && i < (int)numOut; i++)
            std::cout << reinterpret_cast<float*>(cpuResult.data())[i] << " ";
    } else {
        auto bf16_to_f = [](uint16_t v) -> float {
            uint32_t b = static_cast<uint32_t>(v) << 16;
            float f; std::memcpy(&f, &b, sizeof(float));
            return f;
        };
        for (int i = 0; i < 4 && i < (int)numOut; i++)
            std::cout << bf16_to_f(reinterpret_cast<uint16_t*>(cpuResult.data())[i]) << " ";
    }
    std::cout << std::endl;

    std::cout << "    NPU  [0:4] = ";
    if (tc.dtype == ACL_FLOAT16) {
        for (int i = 0; i < 4 && i < (int)numOut; i++)
            std::cout << aclFloat16ToFloat(reinterpret_cast<aclFloat16*>(bufOut.hostPtr)[i]) << " ";
    } else if (tc.dtype == ACL_FLOAT) {
        for (int i = 0; i < 4 && i < (int)numOut; i++)
            std::cout << reinterpret_cast<float*>(bufOut.hostPtr)[i] << " ";
    } else {
        auto bf16_to_f = [](uint16_t v) -> float {
            uint32_t b = static_cast<uint32_t>(v) << 16;
            float f; std::memcpy(&f, &b, sizeof(float));
            return f;
        };
        for (int i = 0; i < 4 && i < (int)numOut; i++)
            std::cout << bf16_to_f(reinterpret_cast<uint16_t*>(bufOut.hostPtr)[i]) << " ";
    }
    std::cout << std::endl;

    std::cout << "    max_error=" << checker.GetMaxError()
              << " mean_error=" << checker.GetMeanError()
              << " tol=" << tc.tolerance
              << " " << (matchOk ? "PASS" : "FAIL") << std::endl;

    FreeTensor(bufA); FreeTensor(bufB); FreeTensor(bufC); FreeTensor(bufOut);
    aclrtSynchronizeStream(stream);

    return matchOk;
}

int main() {
    TestContext ctx;
    if (!ctx.Initialize()) {
        std::cerr << "[FATAL] TestContext initialization failed" << std::endl;
        return 1;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Test: GEMM Composite Precision (FP16/FP32/BF16)" << std::endl;
    std::cout << "Composite: aclnnMatmul + aclnnMul(alpha) + aclnnMul(beta) + aclnnAdd" << std::endl;
    std::cout << "Golden: CPU FP32 accumulation" << std::endl;
    std::cout << "========================================" << std::endl;

    std::vector<GemmCase> cases = {
        {"FP16_64_NN",  64,  64,  64,  false, false, 2.0f, 2.0f, ACL_FLOAT16, 0.02},
        {"FP32_64_NN",  64,  64,  64,  false, false, 2.0f, 2.0f, ACL_FLOAT, 5e-4},
        {"FP32_128_NN", 128, 128, 128, false, false, 2.0f, 1.0f, ACL_FLOAT, 5e-4},
        {"FP32_256_NN", 256, 256, 256, false, false, 1.5f, 0.5f, ACL_FLOAT, 5e-4},
    };

    int passed = 0;
    int total = static_cast<int>(cases.size());

    for (const auto& tc : cases) {
        bool ok = RunSingleGemmCase(ctx, tc);
        if (ok) passed++;
    }

    std::cout << "========================================" << std::endl;
    std::cout << "Summary: " << passed << "/" << total << " cases passed" << std::endl;
    std::cout << "========================================" << std::endl;

    ctx.Cleanup();
    return (passed == total) ? 0 : 1;
}
