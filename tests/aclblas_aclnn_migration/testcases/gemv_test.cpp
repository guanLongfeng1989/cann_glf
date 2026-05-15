#include "testcases/gemv_test.h"
#include <iostream>
#include <cmath>
#include <cstring>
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

// Create a contiguous 2D ACL tensor
static aclTensor* Create2DTensor(const int64_t* shape, int64_t ndim,
                                  aclDataType dtype, void* devicePtr) {
    return aclCreateTensor(shape, ndim, dtype,
                           nullptr,  // stride (default contiguous)
                           0,        // offset
                           ACL_FORMAT_ND,
                           shape, ndim,
                           devicePtr);
}

static bool RunAclblasGemv(const TestCase& tc, const TensorBuffer& bufA,
                            const TensorBuffer& bufX, TensorBuffer& bufY,
                            aclrtStream stream, double& elapsedMs) {
    float alphaFloat = static_cast<float>(tc.alpha);
    float betaFloat = static_cast<float>(tc.beta);

    NpuTimer timer;
    timer.Start();

    aclError status = ACL_ERROR;

    if (tc.name.find("S8gemv") != std::string::npos ||
        tc.name.find("s8gemv") != std::string::npos) {
        // INT8 GEMV - alpha/beta are int32
        int32_t alphaI32 = static_cast<int32_t>(tc.alpha);
        int32_t betaI32 = static_cast<int32_t>(tc.beta);
        const int8_t* aInt8 = static_cast<const int8_t*>(bufA.devicePtr);
        const int8_t* xInt8 = static_cast<const int8_t*>(bufX.devicePtr);
        int32_t* yInt32 = static_cast<int32_t*>(bufY.devicePtr);

        status = aclblasS8gemv(tc.transA, tc.m, tc.k,
                               &alphaI32, aInt8, -1,
                               xInt8, -1,
                               &betaI32, yInt32, -1,
                               ACL_COMPUTE_HIGH_PRECISION, stream);
    } else if (tc.name.find("Hgemv") != std::string::npos ||
               tc.name.find("hgemv") != std::string::npos) {
        // FP16 Hgemv - alpha/beta must be device pointers
        aclFloat16 hAlphaF16 = aclFloatToFloat16(alphaFloat);
        aclFloat16 hBetaF16 = aclFloatToFloat16(betaFloat);

        void* dAlphaF16 = nullptr;
        void* dBetaF16 = nullptr;
        aclrtMalloc(&dAlphaF16, sizeof(aclFloat16), ACL_MEM_MALLOC_NORMAL_ONLY);
        aclrtMalloc(&dBetaF16, sizeof(aclFloat16), ACL_MEM_MALLOC_NORMAL_ONLY);
        aclrtMemcpy(dAlphaF16, sizeof(aclFloat16), &hAlphaF16, sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dBetaF16,  sizeof(aclFloat16), &hBetaF16,  sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE);

        const aclFloat16* aF16 = static_cast<const aclFloat16*>(bufA.devicePtr);
        const aclFloat16* xF16 = static_cast<const aclFloat16*>(bufX.devicePtr);
        aclFloat16* yF16 = static_cast<aclFloat16*>(bufY.devicePtr);

        status = aclblasHgemv(tc.transA, tc.m, tc.k,
                              (const aclFloat16*)dAlphaF16, aF16, -1,
                              xF16, -1,
                              (const aclFloat16*)dBetaF16, yF16, -1,
                              ACL_COMPUTE_HIGH_PRECISION, stream);

        aclrtFree(dAlphaF16);
        aclrtFree(dBetaF16);
    } else {
        // GemvEx (FP16) - alpha/beta must be device pointers
        aclFloat16 hAlphaF16 = aclFloatToFloat16(alphaFloat);
        aclFloat16 hBetaF16 = aclFloatToFloat16(betaFloat);

        void* dAlpha = nullptr;
        void* dBeta = nullptr;
        aclrtMalloc(&dAlpha, sizeof(aclFloat16), ACL_MEM_MALLOC_NORMAL_ONLY);
        aclrtMalloc(&dBeta, sizeof(aclFloat16), ACL_MEM_MALLOC_NORMAL_ONLY);
        aclrtMemcpy(dAlpha, sizeof(aclFloat16), &hAlphaF16, sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dBeta,  sizeof(aclFloat16), &hBetaF16,  sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE);

        const void* aPtr = bufA.devicePtr;
        const void* xPtr = bufX.devicePtr;
        void* yPtr = bufY.devicePtr;

        aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;

        status = aclblasGemvEx(tc.transA, tc.m, tc.k,
                               dAlpha, aPtr, -1, tc.dtypeA,
                               xPtr, -1, tc.dtypeA,
                               dBeta, yPtr, -1, tc.dtypeA,
                               computeType, stream);

        aclrtFree(dAlpha);
        aclrtFree(dBeta);
    }

    timer.Stop(stream);
    elapsedMs = timer.GetElapsedMs();

    if (status != ACL_SUCCESS) {
        std::cerr << "    [ERROR] ACLBLAS GEMV failed with status: "
                  << status << std::endl;
        return false;
    }
    return true;
}

// Run ACLNN GEMV implemented as GEMM with n=1
// GEMV: y = alpha * op(A) * x + beta * y
// As GEMM: Y(m,1) = alpha * op(A) * X(k,1) + beta * Y(m,1)  (N case)
//          Y(k,1) = alpha * op(A^T) * X(m,1) + beta * Y(k,1)  (T case)
static bool RunAclnnGemv(const TestCase& tc, const TensorBuffer& bufA,
                          const TensorBuffer& bufX, TensorBuffer& bufY,
                          aclrtStream stream, SegmentedTimer& segTimer) {
    int64_t shapeA[2], shapeX[2], shapeY[2];

    if (tc.transA == ACL_TRANS_T) {
        // A^T: original A is (m, k), transposed interpretation is (k, m)
        // GEMV T: y(k) = A^T(k,m) * x(m) + beta * y(k)
        // As GEMM: A(m,k) with transA=1, X(m,1), Y(k,1)
        // Use original A shape and let GEMM handle transpose
        shapeA[0] = tc.m; shapeA[1] = tc.k;
        shapeX[0] = tc.m; shapeX[1] = 1;
        shapeY[0] = tc.k; shapeY[1] = 1;
    } else {
        // A: (m, k), X: (k, 1), Y: (m, 1)
        shapeA[0] = tc.m; shapeA[1] = tc.k;
        shapeX[0] = tc.k; shapeX[1] = 1;
        shapeY[0] = tc.m; shapeY[1] = 1;
    }

    aclTensor* tensorA = Create2DTensor(shapeA, 2, tc.dtypeA, bufA.devicePtr);
    aclTensor* tensorX = Create2DTensor(shapeX, 2, tc.dtypeA, bufX.devicePtr);
    aclTensor* tensorY = Create2DTensor(shapeY, 2, tc.dtypeA, bufY.devicePtr);

    if (!tensorA || !tensorX || !tensorY) {
        std::cerr << "    [ERROR] Failed to create aclTensor objects for GEMV"
                  << std::endl;
        if (tensorA) aclDestroyTensor(tensorA);
        if (tensorX) aclDestroyTensor(tensorX);
        if (tensorY) aclDestroyTensor(tensorY);
        return false;
    }

    float alphaFloat = static_cast<float>(tc.alpha);
    float betaFloat = static_cast<float>(tc.beta);

    // Use actual transpose flag for GEMV-as-GEMM
    int64_t transAInt = (tc.transA == ACL_TRANS_T) ? 1 : 0;
    int64_t transBInt = 0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // Phase 1: Get workspace size (prepare)
    segTimer.RecordPrepareStart();
    aclnnStatus status = aclnnGemmGetWorkspaceSize(
        tensorA, tensorX, tensorY,
        alphaFloat, betaFloat,
        transAInt, transBInt,
        tensorY,
        -1,  // cubeMathType: -1 for default
        &workspaceSize, &executor);
    segTimer.RecordPrepareEnd();

    if (status != OK) {
        std::cerr << "    [ERROR] aclnnGemmGetWorkspaceSize failed: "
                  << status << std::endl;
        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorX);
        aclDestroyTensor(tensorY);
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
            aclDestroyTensor(tensorX);
            aclDestroyTensor(tensorY);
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
    aclDestroyTensor(tensorX);
    aclDestroyTensor(tensorY);

    if (status != OK) {
        std::cerr << "    [ERROR] aclnnGemm (for GEMV) failed: "
                  << status << std::endl;
        return false;
    }
    return true;
}

std::vector<TestResult> RunGemvTests(TestContext& ctx) {
    auto allCases = GenerateAllTestCases();
    std::vector<TestResult> results;
    aclrtStream stream = ctx.GetStream();

    for (const auto& tc : allCases) {
        if (tc.name.find("Gemv") == std::string::npos &&
            tc.name.find("gemv") == std::string::npos) continue;

        TestResult result;
        result.testName = tc.name;
        result.interfaceName = tc.name;
        result.scenario = tc.scenario;
        result.isReplaceable = tc.isReplaceable;
        result.notes = tc.aclnnAlternative;

        // GEMV: A is (m, k) for N, (k, m) for T
        // x is (k,) for N, (m,) for T
        // y is (m,) for N, (k,) for T
        size_t mOut, kInner;
        if (tc.transA == ACL_TRANS_T) {
            mOut = tc.k;
            kInner = tc.m;
        } else {
            mOut = tc.m;
            kInner = tc.k;
        }

        size_t aSize = tc.m * tc.k * GetDtypeSize(tc.dtypeA);
        size_t xSize = kInner * GetDtypeSize(tc.dtypeA);
        size_t ySize = mOut * GetDtypeSize(tc.dtypeA);

        TensorBuffer bufA = AllocTensor(aSize);
        TensorBuffer bufX = AllocTensor(xSize);
        TensorBuffer bufYBlas = AllocTensor(ySize);
        TensorBuffer bufYnn = AllocTensor(ySize);

        if (!bufA.hostPtr || !bufX.hostPtr ||
            !bufYBlas.hostPtr || !bufYnn.hostPtr) {
            result.errorMessage = "Failed to allocate tensor memory";
            std::cerr << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            if (bufA.hostPtr) FreeTensor(bufA);
            if (bufX.hostPtr) FreeTensor(bufX);
            if (bufYBlas.hostPtr) FreeTensor(bufYBlas);
            if (bufYnn.hostPtr) FreeTensor(bufYnn);
            continue;
        }

        // Fill random data
        size_t numAElements = tc.m * tc.k;
        if (tc.dtypeA == ACL_FLOAT16) {
            FillRandomFloat16(bufA.hostPtr, numAElements);
        } else if (tc.dtypeA == ACL_FLOAT) {
            FillRandomFloat(bufA.hostPtr, numAElements);
        } else if (tc.dtypeA == ACL_INT8) {
            FillRandomInt8(bufA.hostPtr, numAElements);
        }

        size_t numXElements = kInner;
        if (tc.dtypeA == ACL_FLOAT16) {
            FillRandomFloat16(bufX.hostPtr, numXElements);
        } else if (tc.dtypeA == ACL_FLOAT) {
            FillRandomFloat(bufX.hostPtr, numXElements);
        } else if (tc.dtypeA == ACL_INT8) {
            FillRandomInt8(bufX.hostPtr, numXElements);
        }

        FillZeros(bufYBlas.hostPtr, ySize);
        FillZeros(bufYnn.hostPtr, ySize);

        HostToDevice(bufA);
        HostToDevice(bufX);
        HostToDevice(bufYBlas);
        HostToDevice(bufYnn);

        // --- ACLBLAS call ---
        double blasTime = 0.0;
        bool blasOk = RunAclblasGemv(tc, bufA, bufX, bufYBlas, stream, blasTime);
        result.aclblasTimeMs = blasTime;
        result.functionalPass = blasOk;

        if (!blasOk) {
            result.errorMessage = "ACLBLAS GEMV execution failed";
            std::cerr << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            FreeTensor(bufA);
            FreeTensor(bufX);
            FreeTensor(bufYBlas);
            FreeTensor(bufYnn);
            continue;
        }

        DeviceToHost(bufYBlas);

        // --- Non-replaceable cases (INT8) ---
        if (!tc.isReplaceable) {
            result.resultMatch = false;
            result.notes = "INT8 GEMV is not directly replaceable by ACLNN";
            std::cout << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            FreeTensor(bufA);
            FreeTensor(bufX);
            FreeTensor(bufYBlas);
            FreeTensor(bufYnn);
            continue;
        }

        // --- ACLNN call (via GEMM with n=1) ---
        aclrtSynchronizeStream(stream);

        SegmentedTimer segTimer;
        segTimer.SetStream(stream);

        bool nnOk = RunAclnnGemv(tc, bufA, bufX, bufYnn, stream, segTimer);

        result.aclnnPrepareMs = segTimer.GetPrepareMs();
        result.aclnnWorkspaceMs = segTimer.GetWorkspaceMs();
        result.aclnnExecuteMs = segTimer.GetExecuteMs();
        result.aclnnTotalMs = segTimer.GetTotalMs();
        result.speedupRatio = result.aclnnTotalMs > 0 ?
            result.aclblasTimeMs / result.aclnnTotalMs : 0.0;

        if (!nnOk) {
            result.errorMessage = "ACLNN GEMV (via GEMM n=1) execution failed";
            std::cerr << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            FreeTensor(bufA);
            FreeTensor(bufX);
            FreeTensor(bufYBlas);
            FreeTensor(bufYnn);
            continue;
        }

        DeviceToHost(bufYnn);

        // --- Precision comparison ---
        DataChecker checker;
        int64_t numElements = static_cast<int64_t>(mOut);
        bool matchOk = false;

        if (tc.dtypeA == ACL_FLOAT16) {
            matchOk = checker.CompareFloat16(
                bufYBlas.hostPtr, bufYnn.hostPtr, numElements, 1e-1);
        } else if (tc.dtypeA == ACL_FLOAT) {
            matchOk = checker.CompareFloat(
                bufYBlas.hostPtr, bufYnn.hostPtr, numElements, 1e-5);
        } else if (tc.dtypeA == ACL_BF16) {
            matchOk = checker.CompareFloat16(
                bufYBlas.hostPtr, bufYnn.hostPtr, numElements, 1e-2);
        } else {
            matchOk = false;
        }

        result.resultMatch = matchOk;
        result.maxError = checker.GetMaxError();
        result.meanError = checker.GetMeanError();

        std::cout << "  " << ResultToString(result) << std::endl;
        results.push_back(result);

        FreeTensor(bufA);
        FreeTensor(bufX);
        FreeTensor(bufYBlas);
        FreeTensor(bufYnn);
    }

    return results;
}
