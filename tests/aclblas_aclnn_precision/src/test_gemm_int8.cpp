/**
 * @file test_gemm_int8.cpp
 * @brief Standalone GEMM INT8 precision test: CPU vs ACLBLAS vs ACLNN
 *
 * Tests: C_out = alpha * A * B + beta * C  (INT8 x INT8 -> INT32)
 * Parameters: M=64, N=128, K=96, alpha=1 (INT32), beta=2 (INT32),
 *             transA=N, transB=N, dtype=INT8->INT32
 * Tolerance: 0 — exact integer match required
 *
 * Three compute paths:
 *   1. CpuCompute()       - CPU golden reference in INT32 arithmetic
 *   2. AclblasCompute()   - JSON -> atc --singleop -> OM -> aclopExecuteV2 (S8GEMM)
 *   3. AclnnCompute()     - aclnnQuantMatmulV5 + aclnnMuls(beta) + aclnnAdd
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
#include "aclnnop/aclnn_quant_matmul_v5.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

// ---- Constants ----
static const int M = 64;
static const int N = 128;
static const int K = 96;
static const int32_t ALPHA = 1;
static const int32_t BETA = 2;
static const bool TRANS_A = false;
static const bool TRANS_B = false;
static const int TOLERANCE = 0;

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
// C_out = alpha * A * B + beta * C, computed in INT32 arithmetic
static void CpuCompute(const int8_t* A_h, const int8_t* B_h,
                       const int32_t* C_h, int32_t* C_out) {
    // GEMM in INT32: row-major, no transpose
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int32_t sum = 0;
            for (int l = 0; l < K; l++) {
                sum += static_cast<int32_t>(A_h[i * K + l]) *
                       static_cast<int32_t>(B_h[l * N + j]);
            }
            C_out[i * N + j] = ALPHA * sum + BETA * C_h[i * N + j];
        }
    }
}

// ---- Section 2: ACLBLAS via JSON -> ATC -> OM -> aclopExecuteV2 ----
static bool AclblasCompute(aclrtStream stream,
                           void* dA, void* dB, void* dC,
                           void* dAlpha, void* dBeta) {
    const char* jsonPath = "/tmp/aclblas_int8_gemm_json/gemm_int8.json";
    const char* omDir = "/tmp/aclblas_int8_gemm_om";
    const char* omModelDir = "/tmp/aclblas_int8_gemm_om/op_models";

    // Step 2a: Write JSON
    std::ofstream ofs(jsonPath);
    if (!ofs.is_open()) {
        std::cerr << "[ACLBLAS] Failed to write JSON: " << jsonPath << std::endl;
        return false;
    }
    ofs << "[" << std::endl;
    ofs << "  {" << std::endl;
    ofs << "    \"op\": \"S8GEMM\"," << std::endl;
    ofs << "    \"input_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << K << "], \"type\": \"int8\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << K << ", " << N << "], \"type\": \"int8\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << N << "], \"type\": \"int32\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"int32\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"int32\" }" << std::endl;
    ofs << "    ]," << std::endl;
    ofs << "    \"output_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << N << "], \"type\": \"int32\" }" << std::endl;
    ofs << "    ]," << std::endl;
    ofs << "    \"attr\": [" << std::endl;
    ofs << "      { \"name\": \"transpose_a\", \"type\": \"bool\", \"value\": false }," << std::endl;
    ofs << "      { \"name\": \"transpose_b\", \"type\": \"bool\", \"value\": false }" << std::endl;
    ofs << "    ]" << std::endl;
    ofs << "  }" << std::endl;
    ofs << "]" << std::endl;
    ofs.close();
    std::cout << "  [ACLBLAS] JSON written to " << jsonPath << std::endl;

    // Step 2b: Compile OM via ATC
    {
        std::stringstream cmd;
        cmd << "rm -rf " << omDir << " && mkdir -p " << omDir;
        std::system(cmd.str().c_str());
    }
    std::stringstream atcCmd;
    atcCmd << "atc --singleop=" << jsonPath
           << " --soc_version=Ascend910B3"
           << " --output=" << omDir << " 2>&1";
    std::cout << "  [ACLBLAS] Running: " << atcCmd.str() << std::endl;
    int atcRet = std::system(atcCmd.str().c_str());
    if (atcRet != 0) {
        std::cerr << "  [ACLBLAS] ATC compilation failed with exit code: "
                  << atcRet << std::endl;
        return false;
    }
    std::cout << "  [ACLBLAS] ATC compilation succeeded" << std::endl;

    // Step 2c: Load OM model directory
    ACL_CHECK(aclopSetModelDir(omModelDir), "aclopSetModelDir");
    std::cout << "  [ACLBLAS] aclopSetModelDir OK (" << omModelDir << ")" << std::endl;

    // Step 2d: Prepare tensor descriptions
    int64_t shapeA[2] = {M, K};
    int64_t shapeB[2] = {K, N};
    int64_t shapeC[2] = {M, N};

    size_t bytesA = M * K * sizeof(int8_t);
    size_t bytesB = K * N * sizeof(int8_t);
    size_t bytesC = M * N * sizeof(int32_t);

    aclTensorDesc* descA = aclCreateTensorDesc(ACL_INT8, 2, shapeA, ACL_FORMAT_ND);
    aclTensorDesc* descB = aclCreateTensorDesc(ACL_INT8, 2, shapeB, ACL_FORMAT_ND);
    aclTensorDesc* descC = aclCreateTensorDesc(ACL_INT32, 2, shapeC, ACL_FORMAT_ND);
    aclTensorDesc* descAlpha = aclCreateTensorDesc(ACL_INT32, 0, nullptr, ACL_FORMAT_ND);
    aclTensorDesc* descBeta  = aclCreateTensorDesc(ACL_INT32, 0, nullptr, ACL_FORMAT_ND);

    if (!descA || !descB || !descC || !descAlpha || !descBeta) {
        std::cerr << "[ACLBLAS] Failed to create tensor descriptions" << std::endl;
        if (descA) aclDestroyTensorDesc(descA);
        if (descB) aclDestroyTensorDesc(descB);
        if (descC) aclDestroyTensorDesc(descC);
        if (descAlpha) aclDestroyTensorDesc(descAlpha);
        if (descBeta) aclDestroyTensorDesc(descBeta);
        return false;
    }

    // Step 2e: Prepare data buffers
    aclDataBuffer* bufA = aclCreateDataBuffer(dA, bytesA);
    aclDataBuffer* bufB = aclCreateDataBuffer(dB, bytesB);
    aclDataBuffer* bufC = aclCreateDataBuffer(dC, bytesC);
    aclDataBuffer* bufAlpha = aclCreateDataBuffer(dAlpha, sizeof(int32_t));
    aclDataBuffer* bufBeta  = aclCreateDataBuffer(dBeta,  sizeof(int32_t));

    if (!bufA || !bufB || !bufC || !bufAlpha || !bufBeta) {
        std::cerr << "[ACLBLAS] Failed to create data buffers" << std::endl;
        aclDestroyDataBuffer(bufA); aclDestroyDataBuffer(bufB);
        aclDestroyDataBuffer(bufC); aclDestroyDataBuffer(bufAlpha);
        aclDestroyDataBuffer(bufBeta);
        aclDestroyTensorDesc(descA); aclDestroyTensorDesc(descB);
        aclDestroyTensorDesc(descC); aclDestroyTensorDesc(descAlpha);
        aclDestroyTensorDesc(descBeta);
        return false;
    }

    // Inputs: A, B, C, alpha, beta (order must match JSON)
    aclTensorDesc* inputDescs[5] = {descA, descB, descC, descAlpha, descBeta};
    aclDataBuffer* inputs[5]     = {bufA, bufB, bufC, bufAlpha, bufBeta};
    aclTensorDesc* outputDescs[1] = {descC};
    aclDataBuffer* outputs[1]     = {bufC};

    // Step 2f: Set attributes and execute
    aclopAttr* attr = aclopCreateAttr();
    aclopSetAttrBool(attr, "transpose_a", TRANS_A ? 1 : 0);
    aclopSetAttrBool(attr, "transpose_b", TRANS_B ? 1 : 0);

    std::cout << "  [ACLBLAS] Calling aclopExecuteV2..." << std::endl;
    aclError ret = aclopExecuteV2("S8GEMM", 5, inputDescs, inputs,
                                  1, outputDescs, outputs, attr, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "  [ACLBLAS] aclopExecuteV2 FAILED: " << ret << std::endl;
        aclopDestroyAttr(attr);
        aclDestroyDataBuffer(bufA); aclDestroyDataBuffer(bufB);
        aclDestroyDataBuffer(bufC); aclDestroyDataBuffer(bufAlpha);
        aclDestroyDataBuffer(bufBeta);
        aclDestroyTensorDesc(descA); aclDestroyTensorDesc(descB);
        aclDestroyTensorDesc(descC); aclDestroyTensorDesc(descAlpha);
        aclDestroyTensorDesc(descBeta);
        return false;
    }
    std::cout << "  [ACLBLAS] aclopExecuteV2 SUCCESS" << std::endl;

    // Cleanup
    aclopDestroyAttr(attr);
    aclDestroyDataBuffer(bufA); aclDestroyDataBuffer(bufB);
    aclDestroyDataBuffer(bufC); aclDestroyDataBuffer(bufAlpha);
    aclDestroyDataBuffer(bufBeta);
    aclDestroyTensorDesc(descA); aclDestroyTensorDesc(descB);
    aclDestroyTensorDesc(descC); aclDestroyTensorDesc(descAlpha);
    aclDestroyTensorDesc(descBeta);

    return true;
}

// ---- Section 3: ACLNN composite compute ----
// aclnnQuantMatmulV5(A, B) -> dOut = A @ B  {M,K} @ {K,N} -> {M,N} (INT32 output)
// x2Scale: FLOAT32=[1], value=1.0 (required even in non-quantization scenario)
// Skip aclnnMuls(alpha) since alpha=1
// aclnnMuls(C, beta) -> scaled_C  (using ACL_INT32 scalar)
// aclnnAdd(dOut, scaled_C, 1) -> final_out (using ACL_INT32 scalar for alpha=1)
static bool AclnnCompute(aclrtStream stream,
                         void* dA, void* dB, void* dC, void* dOut) {

    // Create tensor shapes
    int64_t shapeA[2] = {M, K};
    int64_t shapeB[2] = {K, N};
    int64_t shapeOut[2] = {M, N};

    // Create tensors: A and B are INT8, C and Out are INT32
    aclTensor* tensorA = aclCreateTensor(shapeA, 2, ACL_INT8, nullptr, 0,
                                          ACL_FORMAT_ND, shapeA, 2, dA);
    aclTensor* tensorB = aclCreateTensor(shapeB, 2, ACL_INT8, nullptr, 0,
                                          ACL_FORMAT_ND, shapeB, 2, dB);
    aclTensor* tensorC = aclCreateTensor(shapeOut, 2, ACL_INT32, nullptr, 0,
                                          ACL_FORMAT_ND, shapeOut, 2, dC);
    aclTensor* tensorOut = aclCreateTensor(shapeOut, 2, ACL_INT32, nullptr, 0,
                                            ACL_FORMAT_ND, shapeOut, 2, dOut);

    if (!tensorA || !tensorB || !tensorC || !tensorOut) {
        std::cerr << "[ACLNN] Failed to create tensors" << std::endl;
        if (tensorA) aclDestroyTensor(tensorA);
        if (tensorB) aclDestroyTensor(tensorB);
        if (tensorC) aclDestroyTensor(tensorC);
        if (tensorOut) aclDestroyTensor(tensorOut);
        return false;
    }

    // x2Scale: FLOAT=[1], value=1.0 (required for aclnnQuantMatmulV5)
    float scaleVal = 1.0f;
    void* dX2Scale = nullptr;
    ACL_CHECK(aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY),
              "malloc x2Scale device");
    ACL_CHECK(aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float),
                          ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x2Scale");
    int64_t scaleShape[1] = {1};
    aclTensor* x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0,
                                          ACL_FORMAT_ND, scaleShape, 1, dX2Scale);

    if (!x2Scale) {
        std::cerr << "[ACLNN] Failed to create x2Scale tensor" << std::endl;
        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC);
        aclDestroyTensor(tensorOut);
        aclrtFree(dX2Scale);
        return false;
    }

    aclOpExecutor* exec = nullptr;
    uint64_t wsSize = 0;
    void* workspace = nullptr;
    int32_t betaVal = BETA;
    aclScalar* sBeta = aclCreateScalar(&betaVal, ACL_INT32);
    int32_t addAlpha = 1;
    aclScalar* sAddAlpha = aclCreateScalar(&addAlpha, ACL_INT32);

    if (!sBeta || !sAddAlpha) {
        std::cerr << "[ACLNN] Failed to create scalars" << std::endl;
        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC);
        aclDestroyTensor(tensorOut);
        aclDestroyTensor(x2Scale);
        aclrtFree(dX2Scale);
        if (sBeta) aclDestroyScalar(sBeta);
        if (sAddAlpha) aclDestroyScalar(sAddAlpha);
        return false;
    }

    // Step 3a: aclnnQuantMatmulV5 -> dOut = A @ B  {M,K} @ {K,N} -> {M,N} (INT32)
    std::cout << "  [ACLNN] Step 1: aclnnQuantMatmulV5" << std::endl;
    ACLNN_CHECK(aclnnQuantMatmulV5GetWorkspaceSize(
                    tensorA, tensorB,
                    nullptr, x2Scale, nullptr,
                    nullptr, nullptr, nullptr,
                    nullptr,
                    TRANS_A, TRANS_B,
                    0,
                    tensorOut, &wsSize, &exec),
                "aclnnQuantMatmulV5GetWorkspaceSize");
    if (!exec) {
        aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC); aclDestroyTensor(tensorOut);
        aclDestroyTensor(x2Scale); aclrtFree(dX2Scale);
        aclDestroyScalar(sBeta); aclDestroyScalar(sAddAlpha);
        return false;
    }
    if (wsSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc for quantmatmul workspace");
    }
    ACLNN_CHECK(aclnnQuantMatmulV5(workspace, wsSize, exec, stream), "aclnnQuantMatmulV5");
    if (workspace) { aclrtFree(workspace); workspace = nullptr; }
    if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }

    // Step 3b: Skip aclnnMuls(alpha) since alpha=1 (optimization)

    // Step 3c: aclnnMuls(beta) -> scale C in-place: dC = dC * beta
    std::cout << "  [ACLNN] Step 2: aclnnMuls(beta)" << std::endl;
    ACLNN_CHECK(aclnnMulsGetWorkspaceSize(tensorC, sBeta, tensorC,
                                          &wsSize, &exec),
                "aclnnMulsGetWorkspaceSize");
    if (!exec) {
        aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC); aclDestroyTensor(tensorOut);
        aclDestroyTensor(x2Scale); aclrtFree(dX2Scale);
        aclDestroyScalar(sBeta); aclDestroyScalar(sAddAlpha);
        return false;
    }
    if (wsSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc for muls workspace");
    }
    ACLNN_CHECK(aclnnMuls(workspace, wsSize, exec, stream), "aclnnMuls");
    if (workspace) { aclrtFree(workspace); workspace = nullptr; }
    if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }

    // Step 3d: aclnnAdd -> dOut = dOut + dC (matmul_result + scaled_C -> final_out)
    std::cout << "  [ACLNN] Step 3: aclnnAdd" << std::endl;
    ACLNN_CHECK(aclnnAddGetWorkspaceSize(tensorOut, tensorC, sAddAlpha, tensorOut,
                                         &wsSize, &exec),
                "aclnnAddGetWorkspaceSize");
    if (!exec) {
        aclDestroyTensor(tensorA); aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC); aclDestroyTensor(tensorOut);
        aclDestroyTensor(x2Scale); aclrtFree(dX2Scale);
        aclDestroyScalar(sBeta); aclDestroyScalar(sAddAlpha);
        return false;
    }
    if (wsSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc for add workspace");
    }
    ACLNN_CHECK(aclnnAdd(workspace, wsSize, exec, stream), "aclnnAdd");
    if (workspace) { aclrtFree(workspace); workspace = nullptr; }
    if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }

    // Final cleanup
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorC);
    aclDestroyTensor(tensorOut);
    aclDestroyTensor(x2Scale);
    aclrtFree(dX2Scale);
    aclDestroyScalar(sBeta);
    aclDestroyScalar(sAddAlpha);

    return true;
}

// ---- Comparison helpers ----
// Compare two INT32 host buffers against INT32 golden (exact match)
static bool CompareResults(const int32_t* result_h,
                           const int32_t* golden,
                           int num_elements, int tolerance,
                           int* outMaxErr, const char* label) {
    int maxErr = 0;
    int failCount = 0;
    for (int i = 0; i < num_elements; i++) {
        int err = std::abs(static_cast<int>(result_h[i] - golden[i]));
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

// Compare two INT32 host buffers element-by-element (exact match)
static bool CompareInt32Buffers(const int32_t* a, const int32_t* b,
                                int num_elements, int tolerance,
                                int* outMaxErr, const char* label) {
    int maxErr = 0;
    int failCount = 0;
    for (int i = 0; i < num_elements; i++) {
        int err = std::abs(static_cast<int>(a[i] - b[i]));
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
    std::cout << "Test: GEMM INT8 Precision (3-way comparison)" << std::endl;
    std::cout << "  M=" << M << " N=" << N << " K=" << K << std::endl;
    std::cout << "  alpha=" << ALPHA << " beta=" << BETA << std::endl;
    std::cout << "  transA=" << (TRANS_A ? "T" : "N")
              << " transB=" << (TRANS_B ? "T" : "N") << std::endl;
    std::cout << "  tolerance=" << TOLERANCE << " (exact match)" << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. Initialize ACL
    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    // 2. Create JSON directory
    std::system("mkdir -p /tmp/aclblas_int8_gemm_json");

    // 3. Generate deterministic test data (seed=42)
    //    A, B: int8_t in [-8, 7] range: (rand() % 16) - 8
    //    C: int32_t in [-10, 10] range: (rand() % 21) - 10
    srand(42);
    std::vector<int8_t> A_h(M * K);
    std::vector<int8_t> B_h(K * N);
    std::vector<int32_t> C_h(M * N);
    for (int i = 0; i < M * K; i++) {
        A_h[i] = static_cast<int8_t>((rand() % 16) - 8);
    }
    for (int i = 0; i < K * N; i++) {
        B_h[i] = static_cast<int8_t>((rand() % 16) - 8);
    }
    for (int i = 0; i < M * N; i++) {
        C_h[i] = static_cast<int32_t>((rand() % 21) - 10);
    }
    std::cout << "[DATA] Generated deterministic INT8 data (srand=42)" << std::endl;

    // 4. CPU Golden Reference
    std::cout << "[CPU] Computing golden reference..." << std::endl;
    std::vector<int32_t> C_cpu_golden(M * N);
    CpuCompute(A_h.data(), B_h.data(), C_h.data(), C_cpu_golden.data());
    int32_t cpuMin = C_cpu_golden[0], cpuMax = C_cpu_golden[0];
    for (int i = 1; i < M * N; i++) {
        if (C_cpu_golden[i] < cpuMin) cpuMin = C_cpu_golden[i];
        if (C_cpu_golden[i] > cpuMax) cpuMax = C_cpu_golden[i];
    }
    std::cout << "  [CPU] Golden range: [" << cpuMin << ", " << cpuMax << "]" << std::endl;

    // 5. Allocate device memory
    size_t bytesA = M * K * sizeof(int8_t);
    size_t bytesB = K * N * sizeof(int8_t);
    size_t bytesMN = M * N * sizeof(int32_t);
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dA, bytesA, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc A");
    ACL_CHECK(aclrtMalloc(&dB, bytesB, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc B");
    ACL_CHECK(aclrtMalloc(&dC, bytesMN, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc C");
    ACL_CHECK(aclrtMalloc(&dOut, bytesMN, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc Out");

    // Copy input data to device
    ACL_CHECK(aclrtMemcpy(dA, bytesA, A_h.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy A");
    ACL_CHECK(aclrtMemcpy(dB, bytesB, B_h.data(), bytesB, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy B");
    ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy C");
    ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "memset Out");

    // Create INT32 device scalars for alpha and beta (for ACLBLAS)
    void* dAlpha = nullptr;
    void* dBeta = nullptr;
    int32_t hAlpha = ALPHA;
    int32_t hBeta  = BETA;
    ACL_CHECK(aclrtMalloc(&dAlpha, sizeof(int32_t), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc alpha");
    ACL_CHECK(aclrtMalloc(&dBeta,   sizeof(int32_t), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc beta");
    ACL_CHECK(aclrtMemcpy(dAlpha, sizeof(int32_t), &hAlpha, sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE), "memcpy alpha");
    ACL_CHECK(aclrtMemcpy(dBeta,  sizeof(int32_t), &hBeta,  sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE), "memcpy beta");

    // ---- ACLBLAS path ----
    // Note: ACLBLAS S8GEMM via aclopExecuteV2 writes output in-place to dC
    // (the third input tensor is both the C operand and the output)
    std::cout << "\n[ACLBLAS] Running ACLBLAS S8GEMM..." << std::endl;
    bool aclblasOk = AclblasCompute(stream, dA, dB, dC, dAlpha, dBeta);
    if (!aclblasOk) {
        std::cerr << "[ACLBLAS] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<int32_t> C_blas_h(M * N, 0);
    if (aclblasOk) {
        ACL_CHECK(aclrtMemcpy(C_blas_h.data(), bytesMN, dC, bytesMN,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLBLAS result");
        std::cout << "  [ACLBLAS] Result copied back to host" << std::endl;
    }

    // Reset dOut for ACLNN path (note: ACLNN modifies dC in-place via Muls)
    // We need to reset dC to original data and dOut to zero
    ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
    ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "reset dOut for ACLNN");

    // ---- ACLNN path ----
    std::cout << "\n[ACLNN] Running ACLNN composite GEMM..." << std::endl;
    bool aclnnOk = AclnnCompute(stream, dA, dB, dC, dOut);
    if (!aclnnOk) {
        std::cerr << "[ACLNN] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<int32_t> C_aclnn_h(M * N, 0);
    if (aclnnOk) {
        ACL_CHECK(aclrtMemcpy(C_aclnn_h.data(), bytesMN, dOut, bytesMN,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLNN result");
        std::cout << "  [ACLNN] Result copied back to host" << std::endl;
    }

    // ---- Comparison ----
    std::cout << "\n========================================" << std::endl;
    std::cout << "Results Comparison" << std::endl;
    std::cout << "========================================" << std::endl;

    bool passAll = true;
    int maxErr = 0;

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
        bool ok = CompareInt32Buffers(C_blas_h.data(), C_aclnn_h.data(),
                                      M * N, TOLERANCE, &maxErr,
                                      "ACLBLAS vs ACLNN");
        if (!ok) passAll = false;
    } else {
        std::cout << "  [ACLBLAS vs ACLNN] SKIP (one or both failed)" << std::endl;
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
    aclrtFree(dAlpha);
    aclrtFree(dBeta);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return passAll ? 0 : 1;
}
