#include "testcases/handle_test.h"
#include <iostream>
#include <cmath>
#include <cstring>
#include "framework/timer.h"
#include "utils/data_checker.h"
#include "utils/data_generator.h"
#include "utils/tensor_utils.h"
#include "testcases/test_config.h"
#include "acl/ops/acl_cblas.h"
#include "acl/acl_op.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_gemm.h"

// --- GEMM helpers (adapted from gemm_test.cpp) ---

static size_t GetGemmDtypeSize(aclDataType dtype) {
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
    if (trans == ACL_TRANS_T) return 1;
    return 0;
}

static aclTensor* Create2DTensor(const int64_t* shape, int64_t ndim,
                                  aclDataType dtype, void* devicePtr) {
    return aclCreateTensor(shape, ndim, dtype,
                           nullptr, 0, ACL_FORMAT_ND,
                           shape, ndim, devicePtr);
}

static bool RunAclblasGemmForHandle(aclTransType transA, aclTransType transB,
                                     aclTransType transC,
                                     int m, int n, int k,
                                     aclDataType dtypeA, aclDataType dtypeB,
                                     aclDataType dtypeC,
                                     const TensorBuffer& bufA,
                                     const TensorBuffer& bufB,
                                     TensorBuffer& bufC,
                                     aclrtStream stream, double& elapsedMs) {
    // ACLBLAS alpha/beta must be device pointers
    void* dAlpha = nullptr;
    void* dBeta = nullptr;

    if (dtypeC == ACL_FLOAT16) {
        float hAlpha = 1.0f, hBeta = 0.0f;
        unsigned short hAlphaF16 = aclFloatToFloat16(hAlpha);
        unsigned short hBetaF16 = aclFloatToFloat16(hBeta);
        aclrtMalloc(&dAlpha, 2, ACL_MEM_MALLOC_NORMAL_ONLY);
        aclrtMalloc(&dBeta, 2, ACL_MEM_MALLOC_NORMAL_ONLY);
        aclrtMemcpy(dAlpha, 2, &hAlphaF16, 2, ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dBeta,  2, &hBetaF16,  2, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        float hAlpha = 1.0f, hBeta = 0.0f;
        aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
        aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
        aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dBeta,  sizeof(float), &hBeta,  sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    }

    int lda = -1, ldb = -1, ldc = -1;
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;

    NpuTimer timer;
    timer.Start();

    aclError status = aclblasGemmEx(
        transA, transB, transC,
        m, n, k,
        dAlpha,
        bufA.devicePtr, lda, dtypeA,
        bufB.devicePtr, ldb, dtypeB,
        dBeta,
        bufC.devicePtr, ldc, dtypeC,
        computeType, stream);

    timer.Stop(stream);
    elapsedMs = timer.GetElapsedMs();

    aclrtFree(dAlpha);
    aclrtFree(dBeta);

    if (status != ACL_SUCCESS) {
        std::cerr << "    [ERROR] aclblasGemmEx failed: " << status << std::endl;
        return false;
    }
    return true;
}

static bool RunAclnnGemmForHandle(aclTransType transA, aclTransType transB,
                                   int m, int n, int k,
                                   aclDataType dtypeA, aclDataType dtypeB,
                                   aclDataType dtypeC,
                                   const TensorBuffer& bufA,
                                   const TensorBuffer& bufB,
                                   TensorBuffer& bufC,
                                   aclrtStream stream,
                                   SegmentedTimer& segTimer) {
    int64_t shapeA[2] = {m, k};
    int64_t shapeB[2] = {k, n};
    int64_t shapeC[2] = {m, n};

    if (transA == ACL_TRANS_T) {
        shapeA[0] = k; shapeA[1] = m;
    }
    if (transB == ACL_TRANS_T) {
        shapeB[0] = n; shapeB[1] = k;
    }

    aclTensor* tensorA = Create2DTensor(shapeA, 2, dtypeA, bufA.devicePtr);
    aclTensor* tensorB = Create2DTensor(shapeB, 2, dtypeB, bufB.devicePtr);
    aclTensor* tensorC = Create2DTensor(shapeC, 2, dtypeC, bufC.devicePtr);

    if (!tensorA || !tensorB || !tensorC) {
        std::cerr << "    [ERROR] Failed to create aclTensor for GEMM" << std::endl;
        if (tensorA) aclDestroyTensor(tensorA);
        if (tensorB) aclDestroyTensor(tensorB);
        if (tensorC) aclDestroyTensor(tensorC);
        return false;
    }

    float alphaFloat = 1.0f;
    float betaFloat = 0.0f;
    int64_t transAInt = TransTypeToInt(transA);
    int64_t transBInt = TransTypeToInt(transB);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    segTimer.RecordPrepareStart();
    aclnnStatus status = aclnnGemmGetWorkspaceSize(
        tensorA, tensorB, tensorC,
        alphaFloat, betaFloat,
        transAInt, transBInt,
        tensorC, -1, &workspaceSize, &executor);
    segTimer.RecordPrepareEnd();

    if (status != OK) {
        std::cerr << "    [ERROR] aclnnGemmGetWorkspaceSize failed: " << status << std::endl;
        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC);
        return false;
    }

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

    segTimer.RecordExecuteStart();
    status = aclnnGemm(workspace, workspaceSize, executor, stream);
    segTimer.RecordExecuteEnd();

    if (workspace) aclrtFree(workspace);
    if (executor) aclDestroyAclOpExecutor(executor);
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorC);

    if (status != OK) {
        std::cerr << "    [ERROR] aclnnGemm failed: " << status << std::endl;
        return false;
    }
    return true;
}

// --- GEMV helpers (adapted from gemv_test.cpp) ---

static bool RunAclblasGemvForHandle(const std::string& apiName,
                                     aclTransType transA, int m, int k,
                                     aclDataType dtype,
                                     const TensorBuffer& bufA,
                                     const TensorBuffer& bufX,
                                     TensorBuffer& bufY,
                                     aclrtStream stream, double& elapsedMs) {
    float alphaFloat = 1.0f;
    float betaFloat = 0.0f;

    NpuTimer timer;
    timer.Start();

    aclError status = ACL_ERROR;

    if (apiName.find("Hgemv") != std::string::npos) {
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

        status = aclblasHgemv(transA, m, k,
                              (const aclFloat16*)dAlphaF16, aF16, -1,
                              xF16, -1,
                              (const aclFloat16*)dBetaF16, yF16, -1,
                              ACL_COMPUTE_HIGH_PRECISION, stream);

        aclrtFree(dAlphaF16);
        aclrtFree(dBetaF16);
    } else {
        // GemvEx - alpha/beta must be device pointers
        aclFloat16 hAlphaF16 = aclFloatToFloat16(alphaFloat);
        aclFloat16 hBetaF16 = aclFloatToFloat16(betaFloat);

        void* dAlpha = nullptr;
        void* dBeta = nullptr;
        aclrtMalloc(&dAlpha, sizeof(aclFloat16), ACL_MEM_MALLOC_NORMAL_ONLY);
        aclrtMalloc(&dBeta, sizeof(aclFloat16), ACL_MEM_MALLOC_NORMAL_ONLY);
        aclrtMemcpy(dAlpha, sizeof(aclFloat16), &hAlphaF16, sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dBeta,  sizeof(aclFloat16), &hBetaF16,  sizeof(aclFloat16), ACL_MEMCPY_HOST_TO_DEVICE);

        aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;

        status = aclblasGemvEx(transA, m, k,
                               dAlpha, bufA.devicePtr, -1, dtype,
                               bufX.devicePtr, -1, dtype,
                               dBeta, bufY.devicePtr, -1, dtype,
                               computeType, stream);

        aclrtFree(dAlpha);
        aclrtFree(dBeta);
    }

    timer.Stop(stream);
    elapsedMs = timer.GetElapsedMs();

    if (status != ACL_SUCCESS) {
        std::cerr << "    [ERROR] ACLBLAS GEMV failed: " << status << std::endl;
        return false;
    }
    return true;
}

static bool RunAclnnGemvForHandle(aclTransType transA, int m, int k,
                                   aclDataType dtype,
                                   const TensorBuffer& bufA,
                                   const TensorBuffer& bufX,
                                   TensorBuffer& bufY,
                                   aclrtStream stream,
                                   SegmentedTimer& segTimer) {
    int64_t shapeA[2], shapeX[2], shapeY[2];

    if (transA == ACL_TRANS_T) {
        shapeA[0] = m; shapeA[1] = k;
        shapeX[0] = m; shapeX[1] = 1;
        shapeY[0] = k; shapeY[1] = 1;
    } else {
        shapeA[0] = m; shapeA[1] = k;
        shapeX[0] = k; shapeX[1] = 1;
        shapeY[0] = m; shapeY[1] = 1;
    }

    aclTensor* tensorA = Create2DTensor(shapeA, 2, dtype, bufA.devicePtr);
    aclTensor* tensorX = Create2DTensor(shapeX, 2, dtype, bufX.devicePtr);
    aclTensor* tensorY = Create2DTensor(shapeY, 2, dtype, bufY.devicePtr);

    if (!tensorA || !tensorX || !tensorY) {
        std::cerr << "    [ERROR] Failed to create aclTensor for GEMV" << std::endl;
        if (tensorA) aclDestroyTensor(tensorA);
        if (tensorX) aclDestroyTensor(tensorX);
        if (tensorY) aclDestroyTensor(tensorY);
        return false;
    }

    float alphaFloat = 1.0f;
    float betaFloat = 0.0f;
    int64_t transAInt = (transA == ACL_TRANS_T) ? 1 : 0;
    int64_t transBInt = 0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    segTimer.RecordPrepareStart();
    aclnnStatus status = aclnnGemmGetWorkspaceSize(
        tensorA, tensorX, tensorY,
        alphaFloat, betaFloat,
        transAInt, transBInt,
        tensorY, -1, &workspaceSize, &executor);
    segTimer.RecordPrepareEnd();

    if (status != OK) {
        std::cerr << "    [ERROR] aclnnGemmGetWorkspaceSize (GEMV) failed: "
                  << status << std::endl;
        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorX);
        aclDestroyTensor(tensorY);
        return false;
    }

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

    segTimer.RecordExecuteStart();
    status = aclnnGemm(workspace, workspaceSize, executor, stream);
    segTimer.RecordExecuteEnd();

    if (workspace) aclrtFree(workspace);
    if (executor) aclDestroyAclOpExecutor(executor);
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorX);
    aclDestroyTensor(tensorY);

    if (status != OK) {
        std::cerr << "    [ERROR] aclnnGemm (GEMV) failed: " << status << std::endl;
        return false;
    }
    return true;
}

// --- Handle creation helpers ---

static bool RunAclblasCreateHandleForGemmEx(const TestCase& tc,
                                            aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForGemmEx(
        tc.transA, tc.transB, tc.transC,
        tc.m, tc.n, tc.k,
        tc.dtypeA, tc.dtypeB, tc.dtypeC,
        computeType, handle) == ACL_SUCCESS;
}

static bool RunAclblasCreateHandleForHgemm(const TestCase& tc,
                                           aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForHgemm(
        tc.transA, tc.transB, tc.transC,
        tc.m, tc.n, tc.k,
        computeType, handle) == ACL_SUCCESS;
}

static bool RunAclblasCreateHandleForGemvEx(const TestCase& tc,
                                            aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForGemvEx(
        tc.transA, tc.m, tc.n,
        tc.dtypeA, tc.dtypeB, tc.dtypeC,
        computeType, handle) == ACL_SUCCESS;
}

static bool RunAclblasCreateHandleForHgemv(const TestCase& tc,
                                           aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForHgemv(
        tc.transA, tc.m, tc.n,
        computeType, handle) == ACL_SUCCESS;
}

static bool RunAclblasCreateHandleForS8gemm(const TestCase& tc,
                                            aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForS8gemm(
        tc.transA, tc.transB, tc.transC,
        tc.m, tc.n, tc.k,
        computeType, handle) == ACL_SUCCESS;
}

static bool RunAclblasCreateHandleForS8gemv(const TestCase& tc,
                                            aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForS8gemv(
        tc.transA, tc.m, tc.n,
        computeType, handle) == ACL_SUCCESS;
}

std::vector<TestResult> RunHandleTests(TestContext& ctx) {
    auto allCases = GenerateAllTestCases();
    std::vector<TestResult> results;
    aclrtStream stream = ctx.GetStream();

    for (const auto& tc : allCases) {
        if (tc.name.find("CreateHandle") == std::string::npos) continue;

        TestResult result;
        result.testName = tc.name;
        result.interfaceName = tc.name;
        result.scenario = tc.scenario;
        result.isReplaceable = tc.isReplaceable;
        result.notes = tc.aclnnAlternative;

        NpuTimer timer;
        timer.Start();

        aclopHandle* handle = nullptr;
        bool handleOk = false;

        if (tc.name == "aclblasCreateHandleForGemmEx") {
            handleOk = RunAclblasCreateHandleForGemmEx(tc, &handle);
        } else if (tc.name == "aclblasCreateHandleForHgemm") {
            handleOk = RunAclblasCreateHandleForHgemm(tc, &handle);
        } else if (tc.name == "aclblasCreateHandleForGemvEx") {
            handleOk = RunAclblasCreateHandleForGemvEx(tc, &handle);
        } else if (tc.name == "aclblasCreateHandleForHgemv") {
            handleOk = RunAclblasCreateHandleForHgemv(tc, &handle);
        } else if (tc.name == "aclblasCreateHandleForS8gemm") {
            handleOk = RunAclblasCreateHandleForS8gemm(tc, &handle);
        } else if (tc.name == "aclblasCreateHandleForS8gemv") {
            handleOk = RunAclblasCreateHandleForS8gemv(tc, &handle);
        } else {
            result.errorMessage = "Unknown handle creation API: " + tc.name;
            result.functionalPass = false;
            std::cerr << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            continue;
        }

        timer.Stop(stream);
        result.aclblasTimeMs = timer.GetElapsedMs();

        if (!handleOk) {
            result.errorMessage = "Handle creation failed";
            result.functionalPass = false;
            std::cerr << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            continue;
        }

        // --- INT8 handles (S8gemm/S8gemv): not replaceable, skip computation ---
        if (!tc.isReplaceable) {
            result.resultMatch = false;
            result.functionalPass = true;
            result.notes = std::string("Replaced by ") + tc.aclnnAlternative +
                           " (INT8, result comparison skipped)";

            if (handle != nullptr) {
                aclopDestroyHandle(handle);
            }

            std::cout << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            continue;
        }

        // --- Replaceable handles: execute ACLBLAS and ACLNN, compare results ---

        // Determine dtypes for the handle type
        aclDataType dtypeA, dtypeB, dtypeC;
        bool isGemvHandle = false;

        if (tc.name == "aclblasCreateHandleForGemmEx") {
            dtypeA = tc.dtypeA; dtypeB = tc.dtypeB; dtypeC = tc.dtypeC;
        } else if (tc.name == "aclblasCreateHandleForHgemm") {
            dtypeA = ACL_FLOAT16; dtypeB = ACL_FLOAT16; dtypeC = ACL_FLOAT16;
        } else if (tc.name == "aclblasCreateHandleForGemvEx") {
            dtypeA = tc.dtypeA; dtypeB = tc.dtypeA; dtypeC = tc.dtypeA;
            isGemvHandle = true;
        } else if (tc.name == "aclblasCreateHandleForHgemv") {
            dtypeA = ACL_FLOAT16; dtypeB = ACL_FLOAT16; dtypeC = ACL_FLOAT16;
            isGemvHandle = true;
        } else {
            // Should not reach here for replaceable handles
            result.resultMatch = true;
            result.functionalPass = true;
            if (handle != nullptr) {
                aclopDestroyHandle(handle);
            }
            std::cout << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            continue;
        }

        // Use a simplified 64x64 matrix for GEMM, or 64x64 for GEMV
        int mDim = 64, nDim = 64, kDim = 64;

        if (isGemvHandle) {
            // For GEMV: A is (m, k), x is (k,), y is (m,)
            size_t aSize = mDim * kDim * GetGemmDtypeSize(dtypeA);
            size_t xSize = kDim * GetGemmDtypeSize(dtypeA);
            size_t ySize = mDim * GetGemmDtypeSize(dtypeA);

            TensorBuffer bufA = AllocTensor(aSize);
            TensorBuffer bufX = AllocTensor(xSize);
            TensorBuffer bufYBlas = AllocTensor(ySize);
            TensorBuffer bufYnn = AllocTensor(ySize);

            bool allocOk = bufA.hostPtr && bufX.hostPtr &&
                           bufYBlas.hostPtr && bufYnn.hostPtr;

            if (!allocOk) {
                result.errorMessage = "Failed to allocate tensor memory";
                result.functionalPass = false;
                if (handle != nullptr) aclopDestroyHandle(handle);
                if (bufA.hostPtr) FreeTensor(bufA);
                if (bufX.hostPtr) FreeTensor(bufX);
                if (bufYBlas.hostPtr) FreeTensor(bufYBlas);
                if (bufYnn.hostPtr) FreeTensor(bufYnn);
                std::cerr << "  " << ResultToString(result) << std::endl;
                results.push_back(result);
                continue;
            }

            if (dtypeA == ACL_FLOAT16) {
                FillRandomFloat16(bufA.hostPtr, mDim * kDim);
                FillRandomFloat16(bufX.hostPtr, kDim);
            } else if (dtypeA == ACL_FLOAT) {
                FillRandomFloat(bufA.hostPtr, mDim * kDim);
                FillRandomFloat(bufX.hostPtr, kDim);
            }
            FillZeros(bufYBlas.hostPtr, ySize);
            FillZeros(bufYnn.hostPtr, ySize);

            HostToDevice(bufA);
            HostToDevice(bufX);
            HostToDevice(bufYBlas);
            HostToDevice(bufYnn);

            // ACLBLAS GEMV
            double blasTime = 0.0;
            bool blasOk = RunAclblasGemvForHandle(
                tc.name, tc.transA, mDim, kDim, dtypeA,
                bufA, bufX, bufYBlas, stream, blasTime);
            result.aclblasTimeMs = blasTime;
            result.functionalPass = blasOk;

            if (blasOk) {
                DeviceToHost(bufYBlas);

                // ACLNN GEMV (via GEMM with n=1)
                aclrtSynchronizeStream(stream);
                SegmentedTimer segTimer;
                segTimer.SetStream(stream);

                bool nnOk = RunAclnnGemvForHandle(
                    tc.transA, mDim, kDim, dtypeA,
                    bufA, bufX, bufYnn, stream, segTimer);

                result.aclnnPrepareMs = segTimer.GetPrepareMs();
                result.aclnnWorkspaceMs = segTimer.GetWorkspaceMs();
                result.aclnnExecuteMs = segTimer.GetExecuteMs();
                result.aclnnTotalMs = segTimer.GetTotalMs();
                result.speedupRatio = result.aclnnTotalMs > 0 ?
                    result.aclblasTimeMs / result.aclnnTotalMs : 0.0;

                if (nnOk) {
                    DeviceToHost(bufYnn);

                    DataChecker checker;
                    int64_t numElements = mDim;
                    bool matchOk = false;
                    if (dtypeA == ACL_FLOAT16) {
                        matchOk = checker.CompareFloat16(
                            bufYBlas.hostPtr, bufYnn.hostPtr, numElements, 1e-1);
                    } else if (dtypeA == ACL_FLOAT) {
                        matchOk = checker.CompareFloat(
                            bufYBlas.hostPtr, bufYnn.hostPtr, numElements, 1e-5);
                    } else if (dtypeA == ACL_BF16) {
                        matchOk = checker.CompareBFloat16(
                            bufYBlas.hostPtr, bufYnn.hostPtr, numElements, 1e-2);
                    }
                    result.resultMatch = matchOk;
                    result.maxError = checker.GetMaxError();
                    result.meanError = checker.GetMeanError();
                } else {
                    result.errorMessage = "ACLNN GEMV execution failed";
                }
            }

            FreeTensor(bufA);
            FreeTensor(bufX);
            FreeTensor(bufYBlas);
            FreeTensor(bufYnn);
        } else {
            // GEMM handle
            size_t aSize = mDim * kDim * GetGemmDtypeSize(dtypeA);
            size_t bSize = kDim * nDim * GetGemmDtypeSize(dtypeB);
            size_t cSize = mDim * nDim * GetGemmDtypeSize(dtypeC);

            TensorBuffer bufA = AllocTensor(aSize);
            TensorBuffer bufB = AllocTensor(bSize);
            TensorBuffer bufCBlas = AllocTensor(cSize);
            TensorBuffer bufCnn = AllocTensor(cSize);

            bool allocOk = bufA.hostPtr && bufB.hostPtr &&
                           bufCBlas.hostPtr && bufCnn.hostPtr;

            if (!allocOk) {
                result.errorMessage = "Failed to allocate tensor memory";
                result.functionalPass = false;
                if (handle != nullptr) aclopDestroyHandle(handle);
                if (bufA.hostPtr) FreeTensor(bufA);
                if (bufB.hostPtr) FreeTensor(bufB);
                if (bufCBlas.hostPtr) FreeTensor(bufCBlas);
                if (bufCnn.hostPtr) FreeTensor(bufCnn);
                std::cerr << "  " << ResultToString(result) << std::endl;
                results.push_back(result);
                continue;
            }

            if (dtypeA == ACL_FLOAT16) {
                FillRandomFloat16(bufA.hostPtr, mDim * kDim);
            } else if (dtypeA == ACL_FLOAT) {
                FillRandomFloat(bufA.hostPtr, mDim * kDim);
            }

            if (dtypeB == ACL_FLOAT16) {
                FillRandomFloat16(bufB.hostPtr, kDim * nDim);
            } else if (dtypeB == ACL_FLOAT) {
                FillRandomFloat(bufB.hostPtr, kDim * nDim);
            }

            FillZeros(bufCBlas.hostPtr, cSize);
            FillZeros(bufCnn.hostPtr, cSize);

            HostToDevice(bufA);
            HostToDevice(bufB);
            HostToDevice(bufCBlas);
            HostToDevice(bufCnn);

            // ACLBLAS GEMM
            double blasTime = 0.0;
            bool blasOk = RunAclblasGemmForHandle(
                tc.transA, tc.transB, tc.transC,
                mDim, nDim, kDim, dtypeA, dtypeB, dtypeC,
                bufA, bufB, bufCBlas, stream, blasTime);
            result.aclblasTimeMs = blasTime;
            result.functionalPass = blasOk;

            if (blasOk) {
                DeviceToHost(bufCBlas);

                // ACLNN GEMM
                aclrtSynchronizeStream(stream);
                SegmentedTimer segTimer;
                segTimer.SetStream(stream);

                bool nnOk = RunAclnnGemmForHandle(
                    tc.transA, tc.transB,
                    mDim, nDim, kDim, dtypeA, dtypeB, dtypeC,
                    bufA, bufB, bufCnn, stream, segTimer);

                result.aclnnPrepareMs = segTimer.GetPrepareMs();
                result.aclnnWorkspaceMs = segTimer.GetWorkspaceMs();
                result.aclnnExecuteMs = segTimer.GetExecuteMs();
                result.aclnnTotalMs = segTimer.GetTotalMs();
                result.speedupRatio = result.aclnnTotalMs > 0 ?
                    result.aclblasTimeMs / result.aclnnTotalMs : 0.0;

                if (nnOk) {
                    DeviceToHost(bufCnn);

                    DataChecker checker;
                    int64_t numElements = mDim * nDim;
                    bool matchOk = false;
                    if (dtypeC == ACL_FLOAT16) {
                        matchOk = checker.CompareFloat16(
                            bufCBlas.hostPtr, bufCnn.hostPtr, numElements, 1e-1);
                    } else if (dtypeC == ACL_FLOAT) {
                        matchOk = checker.CompareFloat(
                            bufCBlas.hostPtr, bufCnn.hostPtr, numElements, 1e-5);
                    } else if (dtypeC == ACL_BF16) {
                        matchOk = checker.CompareBFloat16(
                            bufCBlas.hostPtr, bufCnn.hostPtr, numElements, 1e-2);
                    } else if (dtypeC == ACL_INT32) {
                        matchOk = checker.CompareInt32(
                            bufCBlas.hostPtr, bufCnn.hostPtr, numElements);
                    }
                    result.resultMatch = matchOk;
                    result.maxError = checker.GetMaxError();
                    result.meanError = checker.GetMeanError();
                } else {
                    result.errorMessage = "ACLNN GEMM execution failed";
                }
            }

            FreeTensor(bufA);
            FreeTensor(bufB);
            FreeTensor(bufCBlas);
            FreeTensor(bufCnn);
        }

        result.notes = std::string("Replaced by ") + tc.aclnnAlternative;

        if (handle != nullptr) {
            aclopDestroyHandle(handle);
        }

        std::cout << "  " << ResultToString(result) << std::endl;
        results.push_back(result);
    }

    return results;
}
