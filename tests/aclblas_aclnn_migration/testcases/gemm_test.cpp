#include "testcases/gemm_test.h"
#include <iostream>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "framework/timer.h"
#include "utils/data_checker.h"
#include "utils/data_generator.h"
#include "utils/tensor_utils.h"
#include "testcases/test_config.h"

#include "acl/ops/acl_cblas.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_gemm.h"

static size_t GetDtypeSize(aclDataType dtype) {
    switch (dtype) {
        case ACL_FLOAT16: return 2;
        case ACL_FLOAT:   return 4;
        case ACL_BF16:    return 2;
        case ACL_INT8:    return 1;
        case ACL_INT32:   return 4;
        default:          return 4;
    }
}

static int64_t TransTypeToInt(aclTransType trans) {
    // ACL_TRANS_N = 0 (no transpose), ACL_TRANS_T = 1 (transpose)
    // ACL_TRANS_NZ is for NZ format, treated as non-transpose for gemm
    if (trans == ACL_TRANS_T) return 1;
    return 0;
}

static aclTensor* Create2DTensor(const int64_t* shape, int64_t ndim,
                                  aclDataType dtype, void* devicePtr) {
    // For 2D row-major contiguous tensor, compute explicit strides
    // stride[i] = product of shape[j] for j > i
    int64_t strides[2];
    strides[1] = 1;
    strides[0] = shape[1];

    return aclCreateTensor(shape, ndim, dtype,
                           strides,
                           0,        // offset
                           ACL_FORMAT_ND,
                           shape, ndim,
                           devicePtr);
}

static bool RunAclblasGemm(const TestCase& tc, const TensorBuffer& bufA,
                            const TensorBuffer& bufB, TensorBuffer& bufC,
                            aclrtStream stream, double& elapsedMs) {
    // ACLBLAS alpha/beta must be DEVICE pointers, not host pointers.
    // The type should match the output dtype (FP16 for FP16 GEMM, FP32 for FP32 GEMM).
    void* dAlpha = nullptr;
    void* dBeta = nullptr;

    if (tc.dtypeC == ACL_FLOAT16) {
        // FP16 GEMM: alpha/beta must be FP16 device pointers
        // (aclblasHgemm internally calls aclblasGemmEx with FP16 alpha/beta)
        float hAlpha = static_cast<float>(tc.alpha);
        float hBeta = static_cast<float>(tc.beta);
        unsigned short hAlphaF16 = aclFloatToFloat16(hAlpha);
        unsigned short hBetaF16 = aclFloatToFloat16(hBeta);

        aclError memStatus = aclrtMalloc(&dAlpha, 2, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (memStatus != ACL_SUCCESS) {
            std::cerr << "    [ERROR] aclrtMalloc for dAlpha failed: " << memStatus << std::endl;
            return false;
        }
        memStatus = aclrtMalloc(&dBeta, 2, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (memStatus != ACL_SUCCESS) {
            std::cerr << "    [ERROR] aclrtMalloc for dBeta failed: " << memStatus << std::endl;
            aclrtFree(dAlpha);
            return false;
        }
        aclrtMemcpy(dAlpha, 2, &hAlphaF16, 2, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dBeta,  2, &hBetaF16,  2, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        // FP32 GEMM: alpha/beta as FP32 device pointers
        float hAlpha = static_cast<float>(tc.alpha);
        float hBeta = static_cast<float>(tc.beta);

        aclError memStatus = aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
        if (memStatus != ACL_SUCCESS) {
            std::cerr << "    [ERROR] aclrtMalloc for dAlpha failed: " << memStatus << std::endl;
            return false;
        }
        memStatus = aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
        if (memStatus != ACL_SUCCESS) {
            std::cerr << "    [ERROR] aclrtMalloc for dBeta failed: " << memStatus << std::endl;
            aclrtFree(dAlpha);
            return false;
        }
        aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dBeta,  sizeof(float), &hBeta,  sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    }

    // CANN 9.0.0 ACLBLAS only supports lda/ldb/ldc=-1 (reserved parameters)
    int lda = -1;
    int ldb = -1;
    int ldc = -1;

    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;

    NpuTimer timer;
    timer.Start();

    aclError status = aclblasGemmEx(
        tc.transA, tc.transB, tc.transC,
        tc.m, tc.n, tc.k,
        dAlpha,
        bufA.devicePtr, lda, tc.dtypeA,
        bufB.devicePtr, ldb, tc.dtypeB,
        dBeta,
        bufC.devicePtr, ldc, tc.dtypeC,
        computeType,
        stream);

    timer.Stop(stream);
    elapsedMs = timer.GetElapsedMs();

    // Free device alpha/beta
    aclrtFree(dAlpha);
    aclrtFree(dBeta);

    if (status != ACL_SUCCESS) {
        std::cerr << "    [ERROR] aclblasGemmEx failed with status: "
                  << status << std::endl;
        return false;
    }
    return true;
}

static bool RunAclnnGemm(const TestCase& tc, const TensorBuffer& bufA,
                          const TensorBuffer& bufB, TensorBuffer& bufC,
                          aclrtStream stream, SegmentedTimer& segTimer) {
    // Create ACL tensors for ACLNN
    int64_t shapeA[2] = {tc.m, tc.k};
    int64_t shapeB[2] = {tc.k, tc.n};
    int64_t shapeC[2] = {tc.m, tc.n};

    if (tc.transA == ACL_TRANS_T) {
        shapeA[0] = tc.k; shapeA[1] = tc.m;
    }
    if (tc.transB == ACL_TRANS_T) {
        shapeB[0] = tc.n; shapeB[1] = tc.k;
    }

    aclTensor* tensorA = Create2DTensor(shapeA, 2, tc.dtypeA, bufA.devicePtr);
    aclTensor* tensorB = Create2DTensor(shapeB, 2, tc.dtypeB, bufB.devicePtr);
    aclTensor* tensorC = Create2DTensor(shapeC, 2, tc.dtypeC, bufC.devicePtr);

    if (!tensorA || !tensorB || !tensorC) {
        std::cerr << "    [ERROR] Failed to create aclTensor objects" << std::endl;
        if (tensorA) aclDestroyTensor(tensorA);
        if (tensorB) aclDestroyTensor(tensorB);
        if (tensorC) aclDestroyTensor(tensorC);
        return false;
    }

    float alphaFloat = static_cast<float>(tc.alpha);
    float betaFloat = static_cast<float>(tc.beta);

    int64_t transAInt = TransTypeToInt(tc.transA);
    int64_t transBInt = TransTypeToInt(tc.transB);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // Phase 1: Get workspace size (prepare)
    segTimer.RecordPrepareStart();
    aclnnStatus status = aclnnGemmGetWorkspaceSize(
        tensorA, tensorB, tensorC,
        alphaFloat, betaFloat,
        transAInt, transBInt,
        tensorC,
        -1,  // cubeMathType: -1 for default
        &workspaceSize, &executor);
    segTimer.RecordPrepareEnd();

    if (status != OK) {
        std::cerr << "    [ERROR] aclnnGemmGetWorkspaceSize failed with status: "
                  << status << std::endl;
        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC);
        return false;
    }

    // Phase 2: Allocate workspace
    void* workspace = nullptr;
    segTimer.RecordWorkspaceStart();
    if (workspaceSize > 0) {
        aclError allocStatus = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (allocStatus != ACL_SUCCESS) {
            std::cerr << "    [ERROR] aclrtMalloc for workspace failed" << std::endl;
            aclDestroyTensor(tensorA);
            aclDestroyTensor(tensorB);
            aclDestroyTensor(tensorC);
            return false;
        }
    }
    segTimer.RecordWorkspaceEnd();

    // Phase 3: Execute
    segTimer.RecordExecuteStart();
    status = aclnnGemm(workspace, workspaceSize, executor, stream);
    segTimer.RecordExecuteEnd();

    // Cleanup
    if (workspace) {
        aclrtFree(workspace);
    }
    if (executor) {
        aclDestroyAclOpExecutor(executor);
    }
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorC);

    if (status != OK) {
        std::cerr << "    [ERROR] aclnnGemm failed with status: "
                  << status << std::endl;
        return false;
    }
    return true;
}

std::vector<TestResult> RunGemmTests(TestContext& ctx) {
    auto allCases = GenerateAllTestCases();
    std::vector<TestResult> results;
    aclrtStream stream = ctx.GetStream();

    for (const auto& tc : allCases) {
        // Only run actual execution GEMM tests, not handle creation tests
        if (tc.name.find("CreateHandle") != std::string::npos) continue;
        if (tc.name.find("Gemm") == std::string::npos &&
            tc.name.find("gemm") == std::string::npos) continue;

        std::cout << "  [TEST] " << tc.name << " | " << tc.scenario << std::endl;

        TestResult result;
        result.testName = tc.name;
        result.interfaceName = tc.name;
        result.scenario = tc.scenario;
        result.isReplaceable = tc.isReplaceable;
        result.notes = tc.aclnnAlternative;

        size_t aSize = tc.m * tc.k * GetDtypeSize(tc.dtypeA);
        size_t bSize = tc.k * tc.n * GetDtypeSize(tc.dtypeB);
        size_t cSize = tc.m * tc.n * GetDtypeSize(tc.dtypeC);

        TensorBuffer bufA = AllocTensor(aSize);
        TensorBuffer bufB = AllocTensor(bSize);
        TensorBuffer bufCBlas = AllocTensor(cSize);
        TensorBuffer bufCnn = AllocTensor(cSize);

        if (!bufA.hostPtr || !bufB.hostPtr || !bufCBlas.hostPtr || !bufCnn.hostPtr) {
            result.errorMessage = "Failed to allocate tensor memory";
            std::cerr << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            if (bufA.hostPtr) FreeTensor(bufA);
            if (bufB.hostPtr) FreeTensor(bufB);
            if (bufCBlas.hostPtr) FreeTensor(bufCBlas);
            if (bufCnn.hostPtr) FreeTensor(bufCnn);
            continue;
        }

        // Fill random data based on dtype
        if (tc.dtypeA == ACL_FLOAT16) {
            FillRandomFloat16(bufA.hostPtr, tc.m * tc.k);
        } else if (tc.dtypeA == ACL_BF16) {
            FillRandomBFloat16(bufA.hostPtr, tc.m * tc.k);
        } else if (tc.dtypeA == ACL_FLOAT) {
            FillRandomFloat(bufA.hostPtr, tc.m * tc.k);
        } else if (tc.dtypeA == ACL_INT8) {
            FillRandomInt8(bufA.hostPtr, tc.m * tc.k);
        }

        if (tc.dtypeB == ACL_FLOAT16) {
            FillRandomFloat16(bufB.hostPtr, tc.k * tc.n);
        } else if (tc.dtypeB == ACL_BF16) {
            FillRandomBFloat16(bufB.hostPtr, tc.k * tc.n);
        } else if (tc.dtypeB == ACL_FLOAT) {
            FillRandomFloat(bufB.hostPtr, tc.k * tc.n);
        } else if (tc.dtypeB == ACL_INT8) {
            FillRandomInt8(bufB.hostPtr, tc.k * tc.n);
        }

        FillZeros(bufCBlas.hostPtr, cSize);
        FillZeros(bufCnn.hostPtr, cSize);

        HostToDevice(bufA);
        HostToDevice(bufB);
        HostToDevice(bufCBlas);
        HostToDevice(bufCnn);

        // --- ACLBLAS call ---
        double blasTime = 0.0;
        bool blasOk = RunAclblasGemm(tc, bufA, bufB, bufCBlas, stream, blasTime);
        result.aclblasTimeMs = blasTime;
        result.functionalPass = blasOk;

        if (!blasOk) {
            result.errorMessage = "ACLBLAS GEMM execution failed";
            std::cerr << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            FreeTensor(bufA);
            FreeTensor(bufB);
            FreeTensor(bufCBlas);
            FreeTensor(bufCnn);
            continue;
        }

        DeviceToHost(bufCBlas);

        // --- INT8 cases are not replaceable ---
        if (!tc.isReplaceable) {
            result.resultMatch = false;
            result.notes = "INT8 GEMM is not directly replaceable by ACLNN";
            std::cout << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            FreeTensor(bufA);
            FreeTensor(bufB);
            FreeTensor(bufCBlas);
            FreeTensor(bufCnn);
            continue;
        }

        // --- ACLNN call (only for replaceable interfaces) ---
        // Sync before ACLNN to ensure ACLBLAS results are ready
        aclrtSynchronizeStream(stream);

        SegmentedTimer segTimer;
        segTimer.SetStream(stream);

        bool nnOk = RunAclnnGemm(tc, bufA, bufB, bufCnn, stream, segTimer);

        result.aclnnPrepareMs = segTimer.GetPrepareMs();
        result.aclnnWorkspaceMs = segTimer.GetWorkspaceMs();
        result.aclnnExecuteMs = segTimer.GetExecuteMs();
        result.aclnnTotalMs = segTimer.GetTotalMs();
        result.speedupRatio = result.aclnnTotalMs > 0 ?
            result.aclblasTimeMs / result.aclnnTotalMs : 0.0;

        if (!nnOk) {
            result.errorMessage = "ACLNN GEMM execution failed";
            std::cerr << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            FreeTensor(bufA);
            FreeTensor(bufB);
            FreeTensor(bufCBlas);
            FreeTensor(bufCnn);
            continue;
        }

        DeviceToHost(bufCnn);

        // --- Precision comparison ---
        DataChecker checker;
        int64_t numElements = tc.m * tc.n;
        bool matchOk = false;

        if (tc.dtypeC == ACL_FLOAT16) {
            matchOk = checker.CompareFloat16(
                bufCBlas.hostPtr, bufCnn.hostPtr, numElements, 1e-1);
        } else if (tc.dtypeC == ACL_FLOAT) {
            matchOk = checker.CompareFloat(
                bufCBlas.hostPtr, bufCnn.hostPtr, numElements, 1e-5);
        } else if (tc.dtypeC == ACL_BF16) {
            matchOk = checker.CompareBFloat16(
                bufCBlas.hostPtr, bufCnn.hostPtr, numElements, 1e-2);
        } else if (tc.dtypeC == ACL_INT32) {
            matchOk = checker.CompareInt32(
                bufCBlas.hostPtr, bufCnn.hostPtr, numElements);
        } else {
            matchOk = false;
        }

        result.resultMatch = matchOk;
        result.maxError = checker.GetMaxError();
        result.meanError = checker.GetMeanError();

        // Debug: dump first 8 elements for FP16 64x64 case
        if (tc.dtypeC == ACL_FLOAT16 && tc.m == 64 && tc.n == 64 && tc.k == 64) {
            auto fp16_to_f32 = [](const uint16_t* buf, int idx) -> float {
                return aclFloat16ToFloat(buf[idx]);
            };
            auto f16_buf = static_cast<const uint16_t*>(bufCBlas.hostPtr);
            auto f16_nn  = static_cast<const uint16_t*>(bufCnn.hostPtr);
            std::cerr << "    [DEBUG] FP16 64x64 first 8 values:" << std::endl;
            std::cerr << "    [DEBUG]   BLAS: ";
            for (int i = 0; i < 8; i++) {
                float v = fp16_to_f32(f16_buf, i);
                std::cerr << v << " ";
            }
            std::cerr << std::endl;
            std::cerr << "    [DEBUG]   NN:   ";
            for (int i = 0; i < 8; i++) {
                float v = fp16_to_f32(f16_nn, i);
                std::cerr << v << " ";
            }
            std::cerr << std::endl;
            // Also dump input stats
            auto f16_a = static_cast<const uint16_t*>(bufA.hostPtr);
            auto f16_b = static_cast<const uint16_t*>(bufB.hostPtr);
            float a_min = 9999, a_max = -9999, b_min = 9999, b_max = -9999;
            for (int i = 0; i < tc.m * tc.k; i++) {
                float v = fp16_to_f32(f16_a, i);
                if (v < a_min) a_min = v;
                if (v > a_max) a_max = v;
            }
            for (int i = 0; i < tc.k * tc.n; i++) {
                float v = fp16_to_f32(f16_b, i);
                if (v < b_min) b_min = v;
                if (v > b_max) b_max = v;
            }
            std::cerr << "    [DEBUG]   Input A range: [" << a_min << ", " << a_max << "]" << std::endl;
            std::cerr << "    [DEBUG]   Input B range: [" << b_min << ", " << b_max << "]" << std::endl;
            // CPU reference: compute C = A*B in FP32
            std::vector<float> A_fp32(tc.m * tc.k), B_fp32(tc.k * tc.n), C_cpu(tc.m * tc.n, 0.0f);
            for (int i = 0; i < tc.m * tc.k; i++) A_fp32[i] = fp16_to_f32(f16_a, i);
            for (int i = 0; i < tc.k * tc.n; i++) B_fp32[i] = fp16_to_f32(f16_b, i);
            for (int i = 0; i < tc.m; i++) {
                for (int j = 0; j < tc.n; j++) {
                    float sum = 0.0f;
                    for (int p = 0; p < tc.k; p++) sum += A_fp32[i * tc.k + p] * B_fp32[p * tc.n + j];
                    C_cpu[i * tc.n + j] = static_cast<float>(tc.alpha) * sum + static_cast<float>(tc.beta) * C_cpu[i * tc.n + j];
                }
            }
            std::cerr << "    [DEBUG]   CPU:  ";
            for (int i = 0; i < 8; i++) std::cerr << C_cpu[i] << " ";
            std::cerr << std::endl;
            // Errors vs CPU
            float blas_err_cpu = 0, nn_err_cpu = 0;
            for (int i = 0; i < tc.m * tc.n; i++) {
                float bv = fp16_to_f32(f16_buf, i);
                float nv = fp16_to_f32(f16_nn, i);
                float be = std::fabs(bv - C_cpu[i]);
                float ne = std::fabs(nv - C_cpu[i]);
                if (be > blas_err_cpu) blas_err_cpu = be;
                if (ne > nn_err_cpu) nn_err_cpu = ne;
            }
            std::cerr << "    [DEBUG]   BLAS max_err_vs_CPU: " << blas_err_cpu << std::endl;
            std::cerr << "    [DEBUG]   NN   max_err_vs_CPU: " << nn_err_cpu << std::endl;
        }

        std::cout << "  " << ResultToString(result) << std::endl;
        results.push_back(result);

        FreeTensor(bufA);
        FreeTensor(bufB);
        FreeTensor(bufCBlas);
        FreeTensor(bufCnn);
    }

    return results;
}
