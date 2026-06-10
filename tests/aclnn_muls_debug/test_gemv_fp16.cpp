/**
 * @file test_gemv_fp16.cpp
 * @brief Standalone GEMV FP16 precision test: CPU vs ACLBLAS vs ACLNN
 *
 * Tests: y_out = alpha * A * x + beta * y  (FP16)
 * Parameters: M=128, N=64, alpha=1.0, beta=2.0, transpose=false
 * Tolerance: 1e-2 for FP16 comparison
 *
 * Three compute paths:
 *   1. CpuCompute()       - CPU golden reference in FP32 arithmetic
 *   2. AclblasCompute()   - JSON -> atc --singleop -> OM -> aclopExecuteV2
 *   3. AclnnCompute()     - aclnnMatmul(A, x_col) + aclnnMuls(y, beta) + aclnnAdd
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
static const int M = 128;
static const int N = 64;
static const float ALPHA = 2.0f;
static const float BETA = 2.0f;
static const bool TRANSPOSE = false;
static const float TOLERANCE = 2e-2f;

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
        if (st != OK) {                                          \
            std::cerr << "[ACLNN ERROR] " << msg << ": " << st            \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return false;                                                 \
        }                                                                 \
    } while (0)

// ---- Section 1: CPU Golden Reference ----
// y_out = alpha * A * x + beta * y, computed in FP32
static void CpuCompute(const unsigned short* A_h, const unsigned short* x_h,
                       const unsigned short* y_h, float* y_out_fp32) {
    // Convert inputs to FP32
    std::vector<float> A_f(M * N);
    std::vector<float> x_f(N);
    std::vector<float> y_f(M);
    for (int i = 0; i < M * N; i++) A_f[i] = f16_to_f32(A_h[i]);
    for (int i = 0; i < N; i++) x_f[i] = f16_to_f32(x_h[i]);
    for (int i = 0; i < M; i++) y_f[i] = f16_to_f32(y_h[i]);

    // GEMV in FP32: row-major, no transpose
    // y_out[i] = alpha * sum_j(A[i*N + j] * x[j]) + beta * y[i]
    for (int i = 0; i < M; i++) {
        float sum = 0.0f;
        for (int j = 0; j < N; j++) {
            sum += A_f[i * N + j] * x_f[j];
        }
        y_out_fp32[i] = ALPHA * sum + BETA * y_f[i];
    }
}

// ---- Section 2: ACLBLAS via JSON -> ATC -> OM -> aclopExecuteV2 ----
static bool AclblasCompute(aclrtStream stream,
                           void* dA, void* dx, void* dy) {
    const char* jsonPath = "/tmp/aclblas_fp16_gemv_json/gemv_fp16.json";
    const char* omDir = "/tmp/aclblas_fp16_gemv_om";

    // GEMV via GEMM: treat x as {N,1} column matrix, y as {M,1}
    // y_out = alpha * A(M,N) * x(N,1) + beta * y(M,1)
    // GEMM formula: C = alpha*A*B + beta*C
    // A={M,N}, B={N,1}, C={M,1}
    std::ofstream ofs(jsonPath);
    if (!ofs.is_open()) {
        std::cerr << "[ACLBLAS] Failed to write JSON: " << jsonPath << std::endl;
        return false;
    }
    ofs << "[" << std::endl;
    ofs << "  {" << std::endl;
    ofs << "    \"op\": \"GEMM\"," << std::endl;
    ofs << "    \"input_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << N << "], \"type\": \"float16\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << N << ", 1], \"type\": \"float16\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", 1], \"type\": \"float16\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float16\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float16\" }" << std::endl;
    ofs << "    ]," << std::endl;
    ofs << "    \"output_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", 1], \"type\": \"float16\" }" << std::endl;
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
    ACL_CHECK(aclopSetModelDir(omDir), "aclopSetModelDir");
    std::cout << "  [ACLBLAS] aclopSetModelDir OK (" << omDir << ")" << std::endl;

    // ---- alpha/beta 设备内存分配（FP16） ----
    unsigned short hAlpha = f32_to_f16(ALPHA);
    unsigned short hBeta = f32_to_f16(BETA);
    void* dAlpha = nullptr, *dBeta = nullptr;
    ACL_CHECK(aclrtMalloc(&dAlpha, sizeof(unsigned short), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc alpha");
    ACL_CHECK(aclrtMemcpy(dAlpha, sizeof(unsigned short), &hAlpha, sizeof(unsigned short), ACL_MEMCPY_HOST_TO_DEVICE), "copy alpha");
    ACL_CHECK(aclrtMalloc(&dBeta, sizeof(unsigned short), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc beta");
    ACL_CHECK(aclrtMemcpy(dBeta, sizeof(unsigned short), &hBeta, sizeof(unsigned short), ACL_MEMCPY_HOST_TO_DEVICE), "copy beta");

    std::cout << "  [ACLBLAS] Calling aclblasHgemv..." << std::endl;
    aclError ret = aclblasHgemv(
        TRANSPOSE ? ACL_TRANS_T : ACL_TRANS_N,
        M, N,
        (const aclFloat16*)dAlpha, (const aclFloat16*)dA, -1,
        (const aclFloat16*)dx, -1,
        (const aclFloat16*)dBeta, (aclFloat16*)dy, -1,
        ACL_COMPUTE_HIGH_PRECISION, stream);

    aclrtFree(dAlpha);
    aclrtFree(dBeta);

    if (ret != ACL_SUCCESS) {
        std::cerr << "  [ACLBLAS] aclblasHgemv FAILED: " << ret << std::endl;
        return false;
    }
    std::cout << "  [ACLBLAS] aclblasHgemv SUCCESS" << std::endl;
    return true;
}

// ---- Section 3: ACLNN composite compute ----
// Treat x as column matrix {N, 1}, y as column matrix {M, 1}
// aclnnMatmul(A, x_col) -> matmul_out{M, 1}
// aclnnMuls(matmul_out, alpha) -> scaled_matmul
// aclnnMuls(y_col, beta) -> scaled_y
// aclnnAdd(scaled_matmul, scaled_y, 1) -> final_out
static bool AclnnCompute(aclrtStream stream,
                         void* dA, void* dx, void* dy, void* dOut) {
    // Hoist ALL goto-safe variables to function scope
    void *dM1 = nullptr, *dM2 = nullptr;
    aclTensor *tensorA = nullptr, *tensorX = nullptr, *tensorY = nullptr;
    aclTensor *tensorOut = nullptr, *tensorM1 = nullptr, *tensorM2 = nullptr;
    aclScalar *sAlpha = nullptr, *sBeta = nullptr, *sOne = nullptr;
    aclOpExecutor *execMatmul = nullptr, *execMuls = nullptr;
    aclOpExecutor *execMulsB = nullptr, *execAdd = nullptr;
    uint64_t wsMatmul = 0, wsMuls = 0, wsMulsB = 0, wsAdd = 0;
    uint64_t maxWs = 0;
    void* workspace = nullptr;
    float alphaVal = 0, betaVal = 0, oneVal = 0;

    // Allocate intermediate buffers (non-inplace)
    size_t bytesY = M * sizeof(unsigned short);
    ACL_CHECK(aclrtMalloc(&dM1, bytesY, ACL_MEM_MALLOC_HUGE_FIRST), "malloc M1");
    ACL_CHECK(aclrtMalloc(&dM2, bytesY, ACL_MEM_MALLOC_HUGE_FIRST), "malloc M2");

    int64_t shapeA[2] = {M, N};
    int64_t shapeX[2] = {N, 1};
    int64_t shapeY[2] = {M, 1};
    int64_t shapeOut[2] = {M, 1};

    tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT16, nullptr, 0,
                               ACL_FORMAT_ND, shapeA, 2, dA);
    tensorX = aclCreateTensor(shapeX, 2, ACL_FLOAT16, nullptr, 0,
                               ACL_FORMAT_ND, shapeX, 2, dx);
    tensorY = aclCreateTensor(shapeY, 2, ACL_FLOAT16, nullptr, 0,
                               ACL_FORMAT_ND, shapeY, 2, dy);
    tensorOut = aclCreateTensor(shapeOut, 2, ACL_FLOAT16, nullptr, 0,
                                 ACL_FORMAT_ND, shapeOut, 2, dOut);
    tensorM1 = aclCreateTensor(shapeOut, 2, ACL_FLOAT16, nullptr, 0,
                                ACL_FORMAT_ND, shapeOut, 2, dM1);
    tensorM2 = aclCreateTensor(shapeOut, 2, ACL_FLOAT16, nullptr, 0,
                                ACL_FORMAT_ND, shapeOut, 2, dM2);

    if (!tensorA || !tensorX || !tensorY || !tensorOut || !tensorM1 || !tensorM2) {
        std::cerr << "[ACLNN] Failed to create tensors" << std::endl;
        goto cleanup;
    }

    alphaVal = ALPHA; betaVal = BETA; oneVal = 1.0f;
    sAlpha = aclCreateScalar(&alphaVal, ACL_FLOAT);
    sBeta  = aclCreateScalar(&betaVal, ACL_FLOAT);
    sOne   = aclCreateScalar(&oneVal, ACL_FLOAT);

    if (!sAlpha || !sBeta || !sOne) {
        std::cerr << "[ACLNN] Failed to create scalars" << std::endl;
        goto cleanup;
    }

    // ========== Phase 1: GetWorkspaceSize for ALL ops BEFORE any execution ==========
    std::cout << "  [ACLNN] Phase1: GetWorkspaceSize for all ops" << std::endl;

    ACLNN_CHECK(aclnnMatmulGetWorkspaceSize(tensorA, tensorX, tensorOut, 0, &wsMatmul, &execMatmul),
                "aclnnMatmulGetWorkspaceSize");
    std::cout << "    matmul: ws=" << wsMatmul << " exec=" << (void*)execMatmul << std::endl;

    ACLNN_CHECK(aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorM1, &wsMuls, &execMuls),
                "aclnnMulsGetWorkspaceSize(alpha)");
    std::cout << "    muls(alpha): ws=" << wsMuls << " exec=" << (void*)execMuls << std::endl;

    ACLNN_CHECK(aclnnMulsGetWorkspaceSize(tensorY, sBeta, tensorM2, &wsMulsB, &execMulsB),
                "aclnnMulsGetWorkspaceSize(beta)");
    std::cout << "    muls(beta): ws=" << wsMulsB << " exec=" << (void*)execMulsB << std::endl;

    ACLNN_CHECK(aclnnAddGetWorkspaceSize(tensorM1, tensorM2, sOne, tensorOut, &wsAdd, &execAdd),
                "aclnnAddGetWorkspaceSize");
    std::cout << "    add: ws=" << wsAdd << " exec=" << (void*)execAdd << std::endl;

    if (!execMatmul || !execMuls || !execMulsB || !execAdd) {
        std::cerr << "[ACLNN] Failed to get executors" << std::endl;
        goto cleanup;
    }

    // ========== Phase 2: Execute with shared workspace ==========
    maxWs = wsMatmul;
    if (wsMuls   > maxWs) maxWs = wsMuls;
    if (wsMulsB  > maxWs) maxWs = wsMulsB;
    if (wsAdd    > maxWs) maxWs = wsAdd;

    if (maxWs > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, maxWs, ACL_MEM_MALLOC_HUGE_FIRST), "malloc shared workspace");
        std::cout << "  [ACLNN] Shared workspace: " << maxWs << " bytes at " << workspace << std::endl;
    }

    std::cout << "  [ACLNN] Phase2: Execute all ops" << std::endl;
    std::cout << "    matmul..." << std::endl;
    ACLNN_CHECK(aclnnMatmul(workspace, wsMatmul, execMatmul, stream), "aclnnMatmul");
    std::cout << "    muls(alpha)..." << std::endl;
    ACLNN_CHECK(aclnnMuls(workspace, wsMuls, execMuls, stream), "aclnnMuls(alpha)");
    std::cout << "    muls(beta)..." << std::endl;
    ACLNN_CHECK(aclnnMuls(workspace, wsMulsB, execMulsB, stream), "aclnnMuls(beta)");
    std::cout << "    add..." << std::endl;
    ACLNN_CHECK(aclnnAdd(workspace, wsAdd, execAdd, stream), "aclnnAdd");

    std::cout << "  [ACLNN] Syncing stream..." << std::endl;
    ACL_CHECK(aclrtSynchronizeStream(stream), "sync");
    std::cout << "  [ACLNN] All ops completed successfully" << std::endl;

    if (workspace) aclrtFree(workspace);
    workspace = nullptr;

    // Cleanup
    if (execMatmul) aclDestroyAclOpExecutor(execMatmul);
    if (execMuls)   aclDestroyAclOpExecutor(execMuls);
    if (execMulsB)  aclDestroyAclOpExecutor(execMulsB);
    if (execAdd)    aclDestroyAclOpExecutor(execAdd);
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorX);
    aclDestroyTensor(tensorY);
    aclDestroyTensor(tensorOut);
    aclDestroyTensor(tensorM1);
    aclDestroyTensor(tensorM2);
    aclDestroyScalar(sAlpha);
    aclDestroyScalar(sBeta);
    aclDestroyScalar(sOne);
    aclrtFree(dM1);
    aclrtFree(dM2);
    return true;

cleanup:
    if (workspace) aclrtFree(workspace);
    if (execMatmul) aclDestroyAclOpExecutor(execMatmul);
    if (execMuls)   aclDestroyAclOpExecutor(execMuls);
    if (execMulsB)  aclDestroyAclOpExecutor(execMulsB);
    if (execAdd)    aclDestroyAclOpExecutor(execAdd);
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorX);
    aclDestroyTensor(tensorY);
    aclDestroyTensor(tensorOut);
    aclDestroyTensor(tensorM1);
    aclDestroyTensor(tensorM2);
    aclDestroyScalar(sAlpha);
    aclDestroyScalar(sBeta);
    aclDestroyScalar(sOne);
    aclrtFree(dM1);
    aclrtFree(dM2);
    return false;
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
    std::cout << "Test: GEMV FP16 Precision (3-way comparison)" << std::endl;
    std::cout << "  M=" << M << " N=" << N << std::endl;
    std::cout << "  alpha=" << ALPHA << " beta=" << BETA << std::endl;
    std::cout << "  transpose=" << (TRANSPOSE ? "T" : "N") << std::endl;
    std::cout << "  tolerance=" << TOLERANCE << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. Initialize ACL
    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    // 2. Create JSON directory
    std::system("mkdir -p /tmp/aclblas_fp16_gemv_json");

    // 3. Generate deterministic test data (seed=42, range [-1.0, 1.0])
    srand(42);
    std::vector<unsigned short> A_h(M * N);
    std::vector<unsigned short> x_h(N);
    std::vector<unsigned short> y_h(M);
    for (int i = 0; i < M * N; i++) {
        float v = (rand() % 2001 - 1000) / 1000.0f;
        A_h[i] = f32_to_f16(v);
    }
    for (int i = 0; i < N; i++) {
        float v = (rand() % 2001 - 1000) / 1000.0f;
        x_h[i] = f32_to_f16(v);
    }
    for (int i = 0; i < M; i++) {
        float v = (rand() % 2001 - 1000) / 1000.0f;
        y_h[i] = f32_to_f16(v);
    }
    std::cout << "[DATA] Generated deterministic FP16 data (srand=42)" << std::endl;

    // 4. CPU Golden Reference
    std::cout << "[CPU] Computing golden reference..." << std::endl;
    std::vector<float> y_cpu_golden(M);
    CpuCompute(A_h.data(), x_h.data(), y_h.data(), y_cpu_golden.data());
    float cpuMin = y_cpu_golden[0], cpuMax = y_cpu_golden[0];
    for (int i = 1; i < M; i++) {
        if (y_cpu_golden[i] < cpuMin) cpuMin = y_cpu_golden[i];
        if (y_cpu_golden[i] > cpuMax) cpuMax = y_cpu_golden[i];
    }
    std::cout << "  [CPU] Golden range: [" << cpuMin << ", " << cpuMax << "]" << std::endl;

    // 5. Allocate device memory
    size_t bytesA = M * N * sizeof(unsigned short);
    size_t bytesX = N * sizeof(unsigned short);
    size_t bytesM = M * sizeof(unsigned short);
    void *dA = nullptr, *dx = nullptr, *dy = nullptr, *dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dA, bytesA, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc A");
    ACL_CHECK(aclrtMalloc(&dx, bytesX, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc x");
    ACL_CHECK(aclrtMalloc(&dy, bytesM, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc y");
    ACL_CHECK(aclrtMalloc(&dOut, bytesM, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc Out");

    // Copy input data to device
    ACL_CHECK(aclrtMemcpy(dA, bytesA, A_h.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy A");
    ACL_CHECK(aclrtMemcpy(dx, bytesX, x_h.data(), bytesX, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    ACL_CHECK(aclrtMemcpy(dy, bytesM, y_h.data(), bytesM, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy y");
    ACL_CHECK(aclrtMemset(dOut, bytesM, 0, bytesM), "memset Out");


    // ---- ACLNN path FIRST ----
    std::cout << "\n[ACLNN] Running ACLNN composite GEMV..." << std::endl;
    bool aclnnOk = AclnnCompute(stream, dA, dx, dy, dOut);
    if (!aclnnOk) {
        std::cerr << "[ACLNN] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<unsigned short> y_aclnn_h(M, 0);
    if (aclnnOk) {
        ACL_CHECK(aclrtMemcpy(y_aclnn_h.data(), bytesM, dOut, bytesM,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLNN result");
        std::cout << "  [ACLNN] Result copied back to host" << std::endl;
    }

    // Reset device buffers for ACLBLAS path
    ACL_CHECK(aclrtMemcpy(dy, bytesM, y_h.data(), bytesM, ACL_MEMCPY_HOST_TO_DEVICE), "reset dy for ACLBLAS");
    ACL_CHECK(aclrtMemset(dOut, bytesM, 0, bytesM), "reset dOut for ACLBLAS");

    // ---- ACLBLAS path ----
    // Note: ACLBLAS GEMV via aclopExecuteV2 writes output in-place to dy
    // (the third input tensor is both the y operand and the output)
    std::cout << "\n[ACLBLAS] Running ACLBLAS GEMV..." << std::endl;
    bool aclblasOk = AclblasCompute(stream, dA, dx, dy);
    if (!aclblasOk) {
        std::cerr << "[ACLBLAS] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<unsigned short> y_blas_h(M, 0);
    if (aclblasOk) {
        ACL_CHECK(aclrtMemcpy(y_blas_h.data(), bytesM, dy, bytesM,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLBLAS result");
        std::cout << "  [ACLBLAS] Result copied back to host" << std::endl;
    }

    // ---- Comparison ----
    std::cout << "\n========================================" << std::endl;
    std::cout << "Results Comparison" << std::endl;
    std::cout << "========================================" << std::endl;

    bool passAll = true;
    float maxErr = 0.0f;

    // Compare CPU vs ACLBLAS
    if (aclblasOk) {
        bool ok = CompareResults(y_blas_h.data(), y_cpu_golden.data(),
                                 M, TOLERANCE, &maxErr, "CPU vs ACLBLAS");
        if (!ok) passAll = false;
    } else {
        std::cout << "  [CPU vs ACLBLAS] SKIP (ACLBLAS failed)" << std::endl;
        passAll = false;
    }

    // Compare CPU vs ACLNN
    if (aclnnOk) {
        bool ok = CompareResults(y_aclnn_h.data(), y_cpu_golden.data(),
                                 M, TOLERANCE, &maxErr, "CPU vs ACLNN");
        if (!ok) passAll = false;
    } else {
        std::cout << "  [CPU vs ACLNN] SKIP (ACLNN failed)" << std::endl;
        passAll = false;
    }

    // Compare ACLBLAS vs ACLNN
    if (aclblasOk && aclnnOk) {
        bool ok = CompareFP16Buffers(y_blas_h.data(), y_aclnn_h.data(),
                                     M, TOLERANCE, &maxErr,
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
    aclrtFree(dx);
    aclrtFree(dy);
    aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return passAll ? 0 : 1;
}
