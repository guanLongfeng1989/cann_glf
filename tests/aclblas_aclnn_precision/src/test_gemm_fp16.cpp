/**
 * @file test_gemm_fp16.cpp
 * @brief Standalone GEMM FP16 precision test: CPU vs ACLBLAS vs ACLNN
 *
 * Tests: C_out = alpha * A * B + beta * C  (FP16)
 * Parameters: M=64, N=128, K=96, alpha=1.0, beta=2.0, transA=N, transB=N
 * Tolerance: 1e-2 for FP16 comparison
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
static const int N = 128;
static const int K = 96;
static const float ALPHA = 1.0f;
static const float BETA = 2.0f;
static const bool TRANS_A = false;
static const bool TRANS_B = false;
static const float TOLERANCE = 1e-2f;

// ---- FP16 helpers ----
static unsigned short f32_to_f16(float v) { return aclFloatToFloat16(v); }
static float f16_to_f32(unsigned short v) { return aclFloat16ToFloat(v); }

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
        if (st != ACL_SUCCESS) {                                          \
            std::cerr << "[ACLNN ERROR] " << msg << ": " << st            \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return false;                                                 \
        }                                                                 \
    } while (0)

// ---- Section 1: CPU Golden Reference ----
// C_out = alpha * A * B + beta * C, computed in FP32
static void CpuCompute(const unsigned short* A_h, const unsigned short* B_h,
                       const unsigned short* C_h, float* C_out_fp32) {
    // Convert inputs to FP32
    std::vector<float> A_f(M * K);
    std::vector<float> B_f(K * N);
    std::vector<float> C_f(M * N);
    for (int i = 0; i < M * K; i++) A_f[i] = f16_to_f32(A_h[i]);
    for (int i = 0; i < K * N; i++) B_f[i] = f16_to_f32(B_h[i]);
    for (int i = 0; i < M * N; i++) C_f[i] = f16_to_f32(C_h[i]);

    // GEMM in FP32: row-major, no transpose
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int l = 0; l < K; l++) {
                sum += A_f[i * K + l] * B_f[l * N + j];
            }
            C_out_fp32[i * N + j] = ALPHA * sum + BETA * C_f[i * N + j];
        }
    }
}

// ---- Section 2: ACLBLAS via JSON -> ATC -> OM -> aclopExecuteV2 ----
static bool AclblasCompute(aclrtStream stream,
                           void* dA, void* dB, void* dC,
                           void* dAlphaF16, void* dBetaF16) {
    const char* jsonPath = "/tmp/aclblas_fp16_gemm_json/gemm_fp16.json";
    const char* omDir = "/tmp/aclblas_fp16_gemm_om";
    const char* omModelDir = "/tmp/aclblas_fp16_gemm_om/op_models";

    // Step 2a: Write JSON
    std::ofstream ofs(jsonPath);
    if (!ofs.is_open()) {
        std::cerr << "[ACLBLAS] Failed to write JSON: " << jsonPath << std::endl;
        return false;
    }
    ofs << "[" << std::endl;
    ofs << "  {" << std::endl;
    ofs << "    \"op\": \"GEMM\"," << std::endl;
    ofs << "    \"input_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << K << "], \"type\": \"float16\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << K << ", " << N << "], \"type\": \"float16\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << N << "], \"type\": \"float16\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float16\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float16\" }" << std::endl;
    ofs << "    ]," << std::endl;
    ofs << "    \"output_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << N << "], \"type\": \"float16\" }" << std::endl;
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

    size_t bytesAB = M * K * sizeof(unsigned short);
    size_t bytesC  = M * N * sizeof(unsigned short);

    aclTensorDesc* descA = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeA, ACL_FORMAT_ND);
    aclTensorDesc* descB = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeB, ACL_FORMAT_ND);
    aclTensorDesc* descC = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeC, ACL_FORMAT_ND);
    aclTensorDesc* descAlpha = aclCreateTensorDesc(ACL_FLOAT16, 0, nullptr, ACL_FORMAT_ND);
    aclTensorDesc* descBeta  = aclCreateTensorDesc(ACL_FLOAT16, 0, nullptr, ACL_FORMAT_ND);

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
    aclDataBuffer* bufA = aclCreateDataBuffer(dA, bytesAB);
    aclDataBuffer* bufB = aclCreateDataBuffer(dB, bytesAB);
    aclDataBuffer* bufC = aclCreateDataBuffer(dC, bytesC);
    aclDataBuffer* bufAlpha = aclCreateDataBuffer(dAlphaF16, sizeof(unsigned short));
    aclDataBuffer* bufBeta  = aclCreateDataBuffer(dBetaF16, sizeof(unsigned short));

    if (!bufA || !bufB || !bufC || !bufAlpha || !bufBeta) {
        std::cerr << "[ACLBLAS] Failed to create data buffers" << std::endl;
        aclopDestroyAttr(nullptr);  // safe no-op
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
    aclError ret = aclopExecuteV2("GEMM", 5, inputDescs, inputs,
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
// aclnnMatmul(A, B) -> matmul_out
// aclnnMuls(matmul_out, alpha) -> skipped since alpha=1.0
// aclnnMuls(C, beta) -> scaled_C
// aclnnAdd(matmul_out, scaled_C, 1) -> final_out
static bool AclnnCompute(aclrtStream stream,
                         void* dA, void* dB, void* dC, void* dOut) {
    bool ok = true;

    // Create tensor shapes
    int64_t shapeA[2] = {M, K};
    int64_t shapeB[2] = {K, N};
    int64_t shapeOut[2] = {M, N};

    // Create tensors with ACL_FORMAT_ND, strides=nullptr
    aclTensor* tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT16, nullptr, 0,
                                          ACL_FORMAT_ND, shapeA, 2, dA);
    aclTensor* tensorB = aclCreateTensor(shapeB, 2, ACL_FLOAT16, nullptr, 0,
                                          ACL_FORMAT_ND, shapeB, 2, dB);
    aclTensor* tensorC = aclCreateTensor(shapeOut, 2, ACL_FLOAT16, nullptr, 0,
                                          ACL_FORMAT_ND, shapeOut, 2, dC);
    aclTensor* tensorOut = aclCreateTensor(shapeOut, 2, ACL_FLOAT16, nullptr, 0,
                                            ACL_FORMAT_ND, shapeOut, 2, dOut);

    if (!tensorA || !tensorB || !tensorC || !tensorOut) {
        std::cerr << "[ACLNN] Failed to create tensors" << std::endl;
        ok = false;
        goto cleanup;
    }

    aclOpExecutor* exec = nullptr;
    uint64_t wsSize = 0;
    void* workspace = nullptr;

    // Step 3a: aclnnMatmul -> dOut = A @ B  {M,K} @ {K,N} -> {M,N}
    std::cout << "  [ACLNN] Step 1: aclnnMatmul" << std::endl;
    ACLNN_CHECK(aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut,
                                            &wsSize, &exec),
                "aclnnMatmulGetWorkspaceSize");
    if (!exec) { ok = false; goto cleanup; }
    if (wsSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc for matmul workspace");
    }
    ACLNN_CHECK(aclnnMatmul(workspace, wsSize, exec, stream), "aclnnMatmul");
    if (workspace) { aclrtFree(workspace); workspace = nullptr; }
    if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }

    // Step 3b: Skip aclnnMuls(alpha) since alpha=1.0 (optimization)

    // Step 3c: aclnnMuls(beta) -> scale C in-place: dC = dC * beta
    std::cout << "  [ACLNN] Step 2: aclnnMuls(beta)" << std::endl;
    aclScalar* sBeta = aclCreateScalar(&BETA, ACL_FLOAT);
    if (!sBeta) {
        std::cerr << "[ACLNN] Failed to create beta scalar" << std::endl;
        ok = false;
        goto cleanup;
    }
    ACLNN_CHECK(aclnnMulsGetWorkspaceSize(tensorC, sBeta, tensorC,
                                          &wsSize, &exec),
                "aclnnMulsGetWorkspaceSize");
    if (!exec) { ok = false; goto cleanup; }
    if (wsSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc for muls workspace");
    }
    ACLNN_CHECK(aclnnMuls(workspace, wsSize, exec, stream), "aclnnMuls");
    if (workspace) { aclrtFree(workspace); workspace = nullptr; }
    aclDestroyScalar(sBeta);
    if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }

    // Step 3d: aclnnAdd -> dOut = dOut + dC (matmul_result + scaled_C -> final_out)
    // alpha=1.0 for the add
    std::cout << "  [ACLNN] Step 3: aclnnAdd" << std::endl;
    float addAlpha = 1.0f;
    aclScalar* sAddAlpha = aclCreateScalar(&addAlpha, ACL_FLOAT);
    if (!sAddAlpha) {
        std::cerr << "[ACLNN] Failed to create add alpha scalar" << std::endl;
        ok = false;
        goto cleanup;
    }
    ACLNN_CHECK(aclnnAddGetWorkspaceSize(tensorOut, tensorC, sAddAlpha, tensorOut,
                                         &wsSize, &exec),
                "aclnnAddGetWorkspaceSize");
    if (!exec) { ok = false; goto cleanup; }
    if (wsSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc for add workspace");
    }
    ACLNN_CHECK(aclnnAdd(workspace, wsSize, exec, stream), "aclnnAdd");
    if (workspace) { aclrtFree(workspace); workspace = nullptr; }
    aclDestroyScalar(sAddAlpha);
    if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }

cleanup:
    if (tensorA) aclDestroyTensor(tensorA);
    if (tensorB) aclDestroyTensor(tensorB);
    if (tensorC) aclDestroyTensor(tensorC);
    if (tensorOut) aclDestroyTensor(tensorOut);
    if (exec) aclDestroyAclOpExecutor(exec);

    return ok;
}

// ---- Comparison helpers ----
// Compare FP16 device results (copied to host) against FP32 golden
static bool CompareResults(const unsigned short* result_h,
                           const float* golden_fp32,
                           int num_elements, float tolerance,
                           float* outMaxErr, const char* label) {
    float maxErr = 0.0f;
    int failCount = 0;
    for (int i = 0; i < num_elements; i++) {
        float val = f16_to_f32(result_h[i]);
        float err = std::fabs(val - golden_fp32[i]);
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

// Compare two FP16 host buffers element-by-element
static bool CompareFP16Buffers(const unsigned short* a, const unsigned short* b,
                               int num_elements, float tolerance,
                               float* outMaxErr, const char* label) {
    float maxErr = 0.0f;
    int failCount = 0;
    for (int i = 0; i < num_elements; i++) {
        float va = f16_to_f32(a[i]);
        float vb = f16_to_f32(b[i]);
        float err = std::fabs(va - vb);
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
    std::cout << "Test: GEMM FP16 Precision (3-way comparison)" << std::endl;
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

    // 2. Create JSON directory
    std::system("mkdir -p /tmp/aclblas_fp16_gemm_json");

    // 3. Generate deterministic test data (seed=42, range [-1.0, 1.0])
    srand(42);
    std::vector<unsigned short> A_h(M * K);
    std::vector<unsigned short> B_h(K * N);
    std::vector<unsigned short> C_h(M * N);
    for (int i = 0; i < M * K; i++) {
        float v = (rand() % 2001 - 1000) / 1000.0f;
        A_h[i] = f32_to_f16(v);
    }
    for (int i = 0; i < K * N; i++) {
        float v = (rand() % 2001 - 1000) / 1000.0f;
        B_h[i] = f32_to_f16(v);
    }
    for (int i = 0; i < M * N; i++) {
        float v = (rand() % 2001 - 1000) / 1000.0f;
        C_h[i] = f32_to_f16(v);
    }
    std::cout << "[DATA] Generated deterministic FP16 data (srand=42)" << std::endl;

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
    size_t bytesAB = M * K * sizeof(unsigned short);
    size_t bytesMN = M * N * sizeof(unsigned short);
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

    // Create FP16 device scalars for alpha and beta (for ACLBLAS)
    void* dAlphaF16 = nullptr;
    void* dBetaF16 = nullptr;
    unsigned short hAlphaF16 = f32_to_f16(ALPHA);
    unsigned short hBetaF16  = f32_to_f16(BETA);
    ACL_CHECK(aclrtMalloc(&dAlphaF16, 2, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc alpha_f16");
    ACL_CHECK(aclrtMalloc(&dBetaF16,  2, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc beta_f16");
    ACL_CHECK(aclrtMemcpy(dAlphaF16, 2, &hAlphaF16, 2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy alpha_f16");
    ACL_CHECK(aclrtMemcpy(dBetaF16,  2, &hBetaF16,  2, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy beta_f16");

    // ---- ACLBLAS path ----
    // Note: ACLBLAS GEMM via aclopExecuteV2 writes output in-place to dC
    // (the third input tensor is both the C operand and the output)
    std::cout << "\n[ACLBLAS] Running ACLBLAS GEMM..." << std::endl;
    bool aclblasOk = AclblasCompute(stream, dA, dB, dC, dAlphaF16, dBetaF16);
    if (!aclblasOk) {
        std::cerr << "[ACLBLAS] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<unsigned short> C_blas_h(M * N, 0);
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
    std::vector<unsigned short> C_aclnn_h(M * N, 0);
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
        bool ok = CompareFP16Buffers(C_blas_h.data(), C_aclnn_h.data(),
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
    aclrtFree(dAlphaF16);
    aclrtFree(dBetaF16);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return passAll ? 0 : 1;
}
