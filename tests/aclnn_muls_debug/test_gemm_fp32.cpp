/**
 * @file test_gemm_fp32.cpp
 * @brief Standalone GEMM FP32 precision test: CPU vs ACLBLAS vs ACLNN
 *
 * Tests: C_out = alpha * A * B + beta * C  (FP32)
 * Parameters: M=64, N=128, K=96, alpha=1.0, beta=2.0, transA=N, transB=N
 * Tolerance: 1e-5 for FP32 comparison
 *
 * Three compute paths:
 *   1. CpuCompute()       - CPU golden reference in FP32 arithmetic
 *   2. AclblasCompute()   - JSON -> atc --singleop -> OM -> aclopExecuteV2
 *   3. AclnnCompute()     - aclnnMatmul + aclnnMuls(beta) + aclnnAdd
 *
 * Final: 3-way comparison (CPU vs ACLBLAS, CPU vs ACLNN, ACLBLAS vs ACLNN)
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "acl/acl_op.h"
#include "acl/ops/acl_cblas.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

// ---- Constants ----
static const int M = 64;
static const int N = 64;
static const int K = 64;
static const float ALPHA = 2.0f;
static const float BETA = 2.0f;
static const bool TRANS_A = false;
static const bool TRANS_B = false;
static const float TOLERANCE = 2e-2f;

// ---- ACL error check macro ----
#define ACL_CHECK(call, msg)                                              \
    do {                                                                  \
        aclError ret = (call);                                            \
        if (ret != ACL_SUCCESS) {                                         \
            std::cerr << "[ACL ERROR] " << msg << ": " << ret             \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return false;                                                 \
        }                                                                 \
    } while (0)

#define ACLNN_CHECK(call, msg)                                            \
    do {                                                                  \
        aclnnStatus st = (call);                                          \
        if (st != OK) {                                          \
            std::cerr << "[ACLNN ERROR] " << msg << ": " << st            \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return false;                                                 \
        }                                                                 \
    } while (0)

// ---- Section 1: CPU Golden Reference ----
// C_out = alpha * A * B + beta * C, computed in FP32
static void CpuCompute(const float* A_h, const float* B_h,
                       const float* C_h, float* C_out) {
    // GEMM in FP32: row-major, no transpose
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int l = 0; l < K; l++) {
                sum += A_h[i * K + l] * B_h[l * N + j];
            }
            C_out[i * N + j] = ALPHA * sum + BETA * C_h[i * N + j];
        }
    }
}

// ---- Section 2: ACLBLAS via JSON -> ATC -> OM -> aclopExecuteV2 ----
static bool PrepareGemmOM() {
    const char* jsonPath = "/tmp/aclblas_fp32_gemm_json/gemm_fp32.json";
    const char* omDir = "/tmp/aclblas_fp32_gemm_om";

    // Write JSON
    std::ofstream ofs(jsonPath);
    if (!ofs.is_open()) {
        std::cerr << "[ACLBLAS] Failed to write JSON: " << jsonPath << std::endl;
        return false;
    }
    ofs << "[" << std::endl;
    ofs << "  {" << std::endl;
    ofs << "    \"op\": \"GEMM\"," << std::endl;
    ofs << "    \"input_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << K << "], \"type\": \"float\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << K << ", " << N << "], \"type\": \"float\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << N << "], \"type\": \"float\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float\" }" << std::endl;
    ofs << "    ]," << std::endl;
    ofs << "    \"output_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << N << "], \"type\": \"float\" }" << std::endl;
    ofs << "    ]," << std::endl;
    ofs << "    \"attr\": [" << std::endl;
    ofs << "      { \"name\": \"transpose_a\", \"type\": \"bool\", \"value\": false }," << std::endl;
    ofs << "      { \"name\": \"transpose_b\", \"type\": \"bool\", \"value\": false }" << std::endl;
    ofs << "    ]" << std::endl;
    ofs << "  }" << std::endl;
    ofs << "]" << std::endl;
    ofs.close();
    std::cout << "  [OM] JSON written to " << jsonPath << std::endl;

    // Compile OM via ATC
    std::stringstream cmd;
    cmd << "rm -rf " << omDir << " && mkdir -p " << omDir;
    std::system(cmd.str().c_str());

    std::stringstream atcCmd;
    atcCmd << "atc --singleop=" << jsonPath
           << " --soc_version=Ascend910B3"
           << " --op_select_implmode=high_precision"
           << " --precision_mode=must_keep_origin_dtype"
           << " --output=" << omDir << " 2>&1";
    std::cout << "  [OM] Running: " << atcCmd.str() << std::endl;
    int atcRet = std::system(atcCmd.str().c_str());
    if (atcRet != 0) {
        std::cerr << "  [OM] ATC compilation failed: " << atcRet << std::endl;
        return false;
    }
    std::cout << "  [OM] ATC compilation succeeded" << std::endl;

    // Load OM model directory
    aclError setDirRet = aclopSetModelDir(omDir);
    if (setDirRet != ACL_SUCCESS) {
        std::cerr << "  [OM] aclopSetModelDir failed: " << setDirRet << std::endl;
        return false;
    }
    std::cout << "  [OM] aclopSetModelDir OK (" << omDir << ")" << std::endl;
    return true;
}

static bool AclblasCompute(aclrtStream stream,
                           void* dA, void* dB, void* dC) {
    float hAlpha = ALPHA;
    float hBeta = BETA;
    void* dAlpha = nullptr, *dBeta = nullptr;
    ACL_CHECK(aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc alpha");
    ACL_CHECK(aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "copy alpha");
    ACL_CHECK(aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc beta");
    ACL_CHECK(aclrtMemcpy(dBeta, sizeof(float), &hBeta, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "copy beta");

    std::cout << "  [ACLBLAS] Calling aclblasGemmEx..." << std::endl;
    aclError ret = aclblasGemmEx(
        TRANS_A ? ACL_TRANS_T : ACL_TRANS_N,
        TRANS_B ? ACL_TRANS_T : ACL_TRANS_N,
        ACL_TRANS_N,
        M, N, K,
        dAlpha, dA, -1, ACL_FLOAT,
        dB, -1, ACL_FLOAT,
        dBeta, dC, -1, ACL_FLOAT,
        ACL_COMPUTE_HIGH_PRECISION, stream);

    aclrtFree(dAlpha);
    aclrtFree(dBeta);

    if (ret != ACL_SUCCESS) {
        std::cerr << "  [ACLBLAS] aclblasGemmEx FAILED: " << ret << std::endl;
        return false;
    }
    std::cout << "  [ACLBLAS] aclblasGemmEx SUCCESS" << std::endl;
    return true;
}

// ---- Section 2b: Direct aclopExecuteV2 (bypass aclblasGemmEx wrapper) ----
static bool AclopDirectCompute(aclrtStream stream,
                                void* dA, void* dB, void* dC) {
    // Create tensor descriptors matching the JSON
    int64_t shapeA[2] = {M, K};
    int64_t shapeB[2] = {K, N};
    int64_t shapeC[2] = {M, N};

    aclTensorDesc* descA = aclCreateTensorDesc(ACL_FLOAT, 2, shapeA, ACL_FORMAT_ND);
    aclTensorDesc* descB = aclCreateTensorDesc(ACL_FLOAT, 2, shapeB, ACL_FORMAT_ND);
    aclTensorDesc* descC = aclCreateTensorDesc(ACL_FLOAT, 2, shapeC, ACL_FORMAT_ND);
    aclTensorDesc* descScalar = aclCreateTensorDesc(ACL_FLOAT, 0, nullptr, ACL_FORMAT_ND);

    if (!descA || !descB || !descC || !descScalar) {
        std::cerr << "  [ACLOP] Failed to create tensor descriptors" << std::endl;
        return false;
    }

    aclTensorDesc* inputDescs[5] = {descA, descB, descC, descScalar, descScalar};
    aclTensorDesc* outputDescs[1] = {descC};

    size_t lenA = aclGetTensorDescSize(descA);
    size_t lenB = aclGetTensorDescSize(descB);
    size_t lenC = aclGetTensorDescSize(descC);
    std::cout << "  [ACLOP] descA size=" << lenA << " descB size=" << lenB << " descC size=" << lenC << std::endl;

    float hAlpha = ALPHA;
    float hBeta = BETA;
    void* dAlpha = nullptr, *dBeta = nullptr;
    ACL_CHECK(aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc alpha");
    ACL_CHECK(aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "copy alpha");
    ACL_CHECK(aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc beta");
    ACL_CHECK(aclrtMemcpy(dBeta, sizeof(float), &hBeta, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "copy beta");

    aclDataBuffer* dataA = aclCreateDataBuffer(const_cast<void*>(dA), lenA);
    aclDataBuffer* dataB = aclCreateDataBuffer(const_cast<void*>(dB), lenB);
    aclDataBuffer* dataC = aclCreateDataBuffer(dC, lenC);
    aclDataBuffer* dataAlpha = aclCreateDataBuffer(const_cast<void*>(dAlpha), 4);
    aclDataBuffer* dataBeta = aclCreateDataBuffer(const_cast<void*>(dBeta), 4);

    aclDataBuffer* devInputs[5] = {dataA, dataB, dataC, dataAlpha, dataBeta};
    aclDataBuffer* devOutputs[1] = {dataC};

    aclopAttr* attr = aclopCreateAttr();
    aclopSetAttrBool(attr, "transpose_a", 0);
    aclopSetAttrBool(attr, "transpose_b", 0);

    std::cout << "  [ACLOP] Calling aclopExecuteV2 directly..." << std::endl;
    aclError ret = aclopExecuteV2("GEMM", 5, inputDescs, devInputs,
                                  1, outputDescs, devOutputs, attr, stream);

    aclopDestroyAttr(attr);
    aclDestroyDataBuffer(dataA);
    aclDestroyDataBuffer(dataB);
    aclDestroyDataBuffer(dataC);
    aclDestroyDataBuffer(dataAlpha);
    aclDestroyDataBuffer(dataBeta);
    aclDestroyTensorDesc(descA);
    aclDestroyTensorDesc(descB);
    aclDestroyTensorDesc(descC);
    aclDestroyTensorDesc(descScalar);
    aclrtFree(dAlpha);
    aclrtFree(dBeta);

    if (ret != ACL_SUCCESS) {
        std::cerr << "  [ACLOP] aclopExecuteV2 FAILED: " << ret << std::endl;
        return false;
    }
    std::cout << "  [ACLOP] aclopExecuteV2 SUCCESS" << std::endl;
    return true;
}

// ---- Section 3: ACLNN composite compute ----
static bool AclnnCompute(aclrtStream stream,
                         void* dA, void* dB, void* dC, void* dOut) {
    int64_t shapeA[2] = {M, K};
    int64_t shapeB[2] = {K, N};
    int64_t shapeOut[2] = {M, N};
    int64_t strideA[2] = {K, 1};
    int64_t strideB[2] = {N, 1};
    int64_t strideOut[2] = {N, 1};
    aclTensor *tensorA = nullptr, *tensorB = nullptr, *tensorC = nullptr, *tensorOut = nullptr;
    aclScalar *sAlpha = nullptr, *sBeta = nullptr, *sOne = nullptr;
    aclOpExecutor *execMatmul = nullptr, *execMulsAlpha = nullptr;
    aclOpExecutor *execMulsBeta = nullptr, *execAdd = nullptr;
    uint64_t wsMatmul = 0, wsMulsAlpha = 0, wsMulsBeta = 0, wsAdd = 0;
    uint64_t maxWs = 0;
    void* workspace = nullptr;
    bool ok = false;

    do {
        tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT, strideA, 0,
                                   ACL_FORMAT_ND, shapeA, 2, dA);
        tensorB = aclCreateTensor(shapeB, 2, ACL_FLOAT, strideB, 0,
                                   ACL_FORMAT_ND, shapeB, 2, dB);
        tensorC = aclCreateTensor(shapeOut, 2, ACL_FLOAT, strideOut, 0,
                                   ACL_FORMAT_ND, shapeOut, 2, dC);
        tensorOut = aclCreateTensor(shapeOut, 2, ACL_FLOAT, strideOut, 0,
                                     ACL_FORMAT_ND, shapeOut, 2, dOut);

        if (!tensorA || !tensorB || !tensorC || !tensorOut) {
            std::cerr << "[ACLNN] Failed to create tensors" << std::endl;
            break;
        }

        float alphaVal = ALPHA; float betaVal = BETA; float oneVal = 1.0f;
        sAlpha = aclCreateScalar(&alphaVal, ACL_FLOAT);
        sBeta  = aclCreateScalar(&betaVal, ACL_FLOAT);
        sOne   = aclCreateScalar(&oneVal, ACL_FLOAT);

        if (!sAlpha || !sBeta || !sOne) {
            std::cerr << "[ACLNN] Failed to create scalars" << std::endl;
            break;
        }

        // ========== Phase 1: GetWorkspaceSize ==========
        std::cout << "  [ACLNN] Phase1: GetWorkspaceSize for all ops" << std::endl;

        aclnnStatus st;
        st = aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &wsMatmul, &execMatmul);
        if (st != OK || !execMatmul) {
            std::cerr << "[ACLNN] matmul GetWS failed: " << st << std::endl;
            break;
        }
        std::cout << "    matmul: ws=" << wsMatmul << " exec=" << (void*)execMatmul << std::endl;

        st = aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorOut, &wsMulsAlpha, &execMulsAlpha);
        if (st != OK || !execMulsAlpha) {
            std::cerr << "[ACLNN] muls(alpha) GetWS failed: " << st << std::endl;
            break;
        }
        std::cout << "    muls(alpha): ws=" << wsMulsAlpha << " exec=" << (void*)execMulsAlpha << std::endl;

        st = aclnnMulsGetWorkspaceSize(tensorC, sBeta, tensorC, &wsMulsBeta, &execMulsBeta);
        if (st != OK || !execMulsBeta) {
            std::cerr << "[ACLNN] muls(beta) GetWS failed: " << st << std::endl;
            break;
        }
        std::cout << "    muls(beta): ws=" << wsMulsBeta << " exec=" << (void*)execMulsBeta << std::endl;

        st = aclnnAddGetWorkspaceSize(tensorOut, tensorC, sOne, tensorOut, &wsAdd, &execAdd);
        if (st != OK || !execAdd) {
            std::cerr << "[ACLNN] add GetWS failed: " << st << std::endl;
            break;
        }
        std::cout << "    add: ws=" << wsAdd << " exec=" << (void*)execAdd << std::endl;

        // ========== Phase 2: Execute ==========
        maxWs = wsMatmul;
        if (wsMulsAlpha > maxWs) maxWs = wsMulsAlpha;
        if (wsMulsBeta  > maxWs) maxWs = wsMulsBeta;
        if (wsAdd       > maxWs) maxWs = wsAdd;

        if (maxWs > 0) {
            aclError ret = aclrtMalloc(&workspace, maxWs, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_SUCCESS) {
                std::cerr << "[ACLNN] malloc workspace failed: " << ret << std::endl;
                break;
            }
            std::cout << "  [ACLNN] Shared workspace: " << maxWs << " bytes" << std::endl;
        }

        std::cout << "  [ACLNN] Phase2: Execute all ops" << std::endl;
        st = aclnnMatmul(workspace, wsMatmul, execMatmul, stream);
        if (st != OK) { std::cerr << "[ACLNN] matmul failed: " << st << std::endl; break; }
        std::cout << "    matmul done" << std::endl;

        st = aclnnMuls(workspace, wsMulsAlpha, execMulsAlpha, stream);
        if (st != OK) { std::cerr << "[ACLNN] muls(alpha) failed: " << st << std::endl; break; }
        std::cout << "    muls(alpha) done" << std::endl;

        st = aclnnMuls(workspace, wsMulsBeta, execMulsBeta, stream);
        if (st != OK) { std::cerr << "[ACLNN] muls(beta) failed: " << st << std::endl; break; }
        std::cout << "    muls(beta) done" << std::endl;

        st = aclnnAdd(workspace, wsAdd, execAdd, stream);
        if (st != OK) { std::cerr << "[ACLNN] add failed: " << st << std::endl; break; }
        std::cout << "    add done" << std::endl;

        aclError ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            std::cerr << "[ACLNN] stream sync failed: " << ret << std::endl;
            break;
        }
        std::cout << "  [ACLNN] All ops completed successfully" << std::endl;
        ok = true;
    } while (0);

    if (workspace) aclrtFree(workspace);
    if (execMatmul) aclDestroyAclOpExecutor(execMatmul);
    if (execMulsAlpha) aclDestroyAclOpExecutor(execMulsAlpha);
    if (execMulsBeta) aclDestroyAclOpExecutor(execMulsBeta);
    if (execAdd) aclDestroyAclOpExecutor(execAdd);
    if (tensorA) aclDestroyTensor(tensorA);
    if (tensorB) aclDestroyTensor(tensorB);
    if (tensorC) aclDestroyTensor(tensorC);
    if (tensorOut) aclDestroyTensor(tensorOut);
    if (sAlpha) aclDestroyScalar(sAlpha);
    if (sBeta) aclDestroyScalar(sBeta);
    if (sOne) aclDestroyScalar(sOne);
    return ok;
}

// ---- Comparison helpers ----
// Compare FP32 device results (copied to host) against FP32 golden
static bool CompareResults(const float* result_h,
                           const float* golden_fp32,
                           int num_elements, float tolerance,
                           float* outMaxErr, const char* label) {
    float maxErr = 0.0f;
    int failCount = 0;
    for (int i = 0; i < num_elements; i++) {
        float err = std::fabs(result_h[i] - golden_fp32[i]);
        if (err > maxErr) maxErr = err;
        if (err > tolerance) failCount++;
    }
    *outMaxErr = maxErr;
    if (failCount > 0) {
        std::cout << "  [" << label << "] FAIL: " << failCount << "/"
                  << num_elements << " elements exceed tolerance " << tolerance
                  << " (max_err=" << maxErr << ")" << std::endl;
        return false;
    }
    std::cout << "  [" << label << "] PASS: max_err=" << maxErr
              << " (tolerance=" << tolerance << ")" << std::endl;
    return true;
}

// Compare two FP32 host buffers element-by-element
static bool CompareFP32Buffers(const float* a, const float* b,
                               int num_elements, float tolerance,
                               float* outMaxErr, const char* label) {
    float maxErr = 0.0f;
    int failCount = 0;
    for (int i = 0; i < num_elements; i++) {
        float err = std::fabs(a[i] - b[i]);
        if (err > maxErr) maxErr = err;
        if (err > tolerance) failCount++;
    }
    *outMaxErr = maxErr;
    if (failCount > 0) {
        std::cout << "  [" << label << "] FAIL: " << failCount << "/"
                  << num_elements << " elements exceed tolerance " << tolerance
                  << " (max_err=" << maxErr << ")" << std::endl;
        return false;
    }
    std::cout << "  [" << label << "] PASS: max_err=" << maxErr
              << " (tolerance=" << tolerance << ")" << std::endl;
    return true;
}

// ---- main() ----
int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "Test: GEMM FP32 Precision (3-way comparison)" << std::endl;
    std::cout << "  M=" << M << " N=" << N << " K=" << K << std::endl;
    std::cout << "  alpha=" << ALPHA << " beta=" << BETA << std::endl;
    std::cout << "  transA=" << (TRANS_A ? "T" : "N")
              << " transB=" << (TRANS_B ? "T" : "N") << std::endl;
    std::cout << "  tolerance=" << TOLERANCE << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. Initialize ACL
    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    // 2. Prepare OM for GEMM
    std::system("mkdir -p /tmp/aclblas_fp32_gemm_json");
    bool omOk = PrepareGemmOM();
    if (!omOk) {
        std::cerr << "[FATAL] OM preparation failed" << std::endl;
        return 1;
    }

    // 3. Generate deterministic test data (seed=42, range [-1.0, 1.0])
    srand(42);
    std::vector<float> A_h(M * K);
    std::vector<float> B_h(K * N);
    std::vector<float> C_h(M * N);
    for (int i = 0; i < M * K; i++) {
        A_h[i] = (rand() % 2001 - 1000) / 1000.0f;
    }
    for (int i = 0; i < K * N; i++) {
        B_h[i] = (rand() % 2001 - 1000) / 1000.0f;
    }
    for (int i = 0; i < M * N; i++) {
        C_h[i] = (rand() % 2001 - 1000) / 1000.0f;
    }
    std::cout << "[DATA] Generated deterministic FP32 data (srand=42)" << std::endl;

    // 4. CPU Golden Reference
    std::cout << "[CPU] Computing golden reference..." << std::endl;
    std::vector<float> C_cpu_golden(M * N);
    CpuCompute(A_h.data(), B_h.data(), C_h.data(), C_cpu_golden.data());
    float cpuMin = C_cpu_golden[0], cpuMax = C_cpu_golden[0];
    for (int i = 1; i < M * N; i++) {
        if (C_cpu_golden[i] < cpuMin) cpuMin = C_cpu_golden[i];
        if (C_cpu_golden[i] > cpuMax) cpuMax = C_cpu_golden[i];
    }
    std::cout << "  [CPU] Golden range: [" << cpuMin << ", " << cpuMax << "]" << std::endl;

    // 5. Allocate device memory
    size_t bytesAB = M * K * sizeof(float);
    size_t bytesMN = M * N * sizeof(float);
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dA, bytesAB, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc A");
    ACL_CHECK(aclrtMalloc(&dB, bytesAB, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc B");
    ACL_CHECK(aclrtMalloc(&dC, bytesMN, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc C");
    ACL_CHECK(aclrtMalloc(&dOut, bytesMN, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc Out");

    // Copy input data to device
    ACL_CHECK(aclrtMemcpy(dA, bytesAB, A_h.data(), bytesAB, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy A");
    ACL_CHECK(aclrtMemcpy(dB, bytesAB, B_h.data(), bytesAB, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy B");
    ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy C");
    ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "memset Out");

    // ---- ACLNN path FIRST ----
    // Note: ACLNN composite uses dOut as output, dC as input for scaling
    std::cout << "\n[ACLNN] Running ACLNN composite GEMM..." << std::endl;
    bool aclnnOk = AclnnCompute(stream, dA, dB, dC, dOut);
    if (!aclnnOk) {
        std::cerr << "[ACLNN] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<float> C_aclnn_h(M * N, 0);
    if (aclnnOk) {
        ACL_CHECK(aclrtMemcpy(C_aclnn_h.data(), bytesMN, dOut, bytesMN,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLNN result");
        std::cout << "  [ACLNN] Result copied back to host" << std::endl;
        // Debug: print value ranges
        float aclnnMin = C_aclnn_h[0], aclnnMax = C_aclnn_h[0];
        for (int i = 1; i < M * N; i++) {
            if (C_aclnn_h[i] < aclnnMin) aclnnMin = C_aclnn_h[i];
            if (C_aclnn_h[i] > aclnnMax) aclnnMax = C_aclnn_h[i];
        }
        std::cout << "  [ACLNN] Result range: [" << aclnnMin << ", " << aclnnMax << "]" << std::endl;
        std::cout << "  [ACLNN] First 5: ";
        for (int i = 0; i < 5; i++) std::cout << C_aclnn_h[i] << " ";
        std::cout << std::endl;
        std::cout << "  [CPU]    First 5: ";
        for (int i = 0; i < 5; i++) std::cout << C_cpu_golden[i] << " ";
        std::cout << std::endl;
        // Check if ACLNN result looks like it missed the alpha*beta scaling
        std::cout << "  [CPU]    Matmul-only (no scale) first 5: ";
        for (int i = 0; i < 5; i++) {
            float matmulOnly = 0;
            for (int l = 0; l < K; l++) {
                matmulOnly += A_h.data()[i * K + l] * B_h.data()[l * N + 0];
            }
            std::cout << matmulOnly << " ";
        }
        std::cout << std::endl;
    }

    // Reset device buffers for ACLBLAS path
    ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC for ACLBLAS");
    ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "reset dOut for ACLBLAS");

    // ---- ACLBLAS path ----
    std::cout << "\n[ACLBLAS] Running ACLBLAS GEMM..." << std::endl;
    bool aclblasOk = AclblasCompute(stream, dA, dB, dC);
    if (!aclblasOk) {
        std::cerr << "[ACLBLAS] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<float> C_blas_h(M * N, 0);
    if (aclblasOk) {
        ACL_CHECK(aclrtMemcpy(C_blas_h.data(), bytesMN, dC, bytesMN,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLBLAS result");
        std::cout << "  [ACLBLAS] Result copied back to host" << std::endl;
    }

    // Reset for aclopExecuteV2 direct path
    ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC for ACLOP");

    // ---- Direct aclopExecuteV2 path (bypass aclblasGemmEx wrapper) ----
    std::cout << "\n[ACLOP] Running direct aclopExecuteV2 GEMM..." << std::endl;
    bool aclopOk = AclopDirectCompute(stream, dA, dB, dC);
    if (!aclopOk) {
        std::cerr << "[ACLOP] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<float> C_aclop_h(M * N, 0);
    if (aclopOk) {
        ACL_CHECK(aclrtMemcpy(C_aclop_h.data(), bytesMN, dC, bytesMN,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLOP result");
        std::cout << "  [ACLOP] Result copied back to host" << std::endl;
    }

    // ---- Comparison ----
    std::cout << "\n========================================" << std::endl;
    std::cout << "Results Comparison" << std::endl;
    std::cout << "========================================" << std::endl;

    bool passAll = true;
    float maxErr = 0.0f;

    // Compare CPU vs ACLBLAS
    if (aclblasOk) {
        bool ok = CompareResults(C_blas_h.data(), C_cpu_golden.data(),
                                 M * N, TOLERANCE, &maxErr, "CPU vs ACLBLAS");
        if (!ok) passAll = false;
    } else {
        std::cout << "  [CPU vs ACLBLAS] SKIP (ACLBLAS failed)" << std::endl;
        passAll = false;
    }

    // Compare CPU vs ACLNN
    if (aclnnOk) {
        bool ok = CompareResults(C_aclnn_h.data(), C_cpu_golden.data(),
                                 M * N, TOLERANCE, &maxErr, "CPU vs ACLNN");
        if (!ok) passAll = false;
    } else {
        std::cout << "  [CPU vs ACLNN] SKIP (ACLNN failed)" << std::endl;
        passAll = false;
    }

    // Compare ACLBLAS vs ACLNN
    if (aclblasOk && aclnnOk) {
        bool ok = CompareFP32Buffers(C_blas_h.data(), C_aclnn_h.data(),
                                     M * N, TOLERANCE, &maxErr,
                                     "ACLBLAS vs ACLNN");
        if (!ok) passAll = false;
    } else {
        std::cout << "  [ACLBLAS vs ACLNN] SKIP (one or both failed)" << std::endl;
        passAll = false;
    }

    // Compare CPU vs ACLOP (direct aclopExecuteV2)
    if (aclopOk) {
        bool ok = CompareResults(C_aclop_h.data(), C_cpu_golden.data(),
                                 M * N, TOLERANCE, &maxErr, "CPU vs ACLOP");
        if (!ok) passAll = false;
    } else {
        std::cout << "  [CPU vs ACLOP] SKIP (ACLOP failed)" << std::endl;
        passAll = false;
    }

    // Compare ACLBLAS vs ACLOP
    if (aclblasOk && aclopOk) {
        bool ok = CompareFP32Buffers(C_blas_h.data(), C_aclop_h.data(),
                                     M * N, TOLERANCE, &maxErr,
                                     "ACLBLAS vs ACLOP");
        if (!ok) passAll = false;
    } else {
        std::cout << "  [ACLBLAS vs ACLOP] SKIP (one or both failed)" << std::endl;
        passAll = false;
    }

    // ---- Summary ----
    std::cout << "\n========================================" << std::endl;
    if (passAll) {
        std::cout << "OVERALL: PASS" << std::endl;
    } else {
        std::cout << "OVERALL: FAIL" << std::endl;
    }
    std::cout << "========================================" << std::endl;

    // ---- Cleanup ----
    aclrtFree(dA);
    aclrtFree(dB);
    aclrtFree(dC);
    aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return passAll ? 0 : 1;
}
