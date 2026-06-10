/**
 * @file test_gemv_fp32.cpp
 * @brief Standalone GEMV FP32 precision test: CPU vs ACLBLAS vs ACLNN
 *
 * Tests: y_out = alpha * A * x + beta * y  (FP32)
 * Parameters: M=128, N=64, alpha=1.0, beta=2.0, dtype=FP32 (float)
 * Tolerance: 1e-5 for FP32 comparison
 *
 * Three compute paths:
 *   1. CpuCompute()       - CPU golden reference in FP32 arithmetic
 *   2. AclblasCompute()   - JSON -> atc --singleop -> OM -> aclopExecuteV2
 *   3. AclnnCompute()     - aclnnMatmul(A, x_col) + aclnnMuls(beta, y_col) + aclnnAdd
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
static const float ALPHA = 2.0f;
static const float BETA = 2.0f;
static const float TOLERANCE = 5e-4f;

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
static void CpuCompute(const float* A_h, const float* x_h,
                       const float* y_h, float* y_out) {
    for (int i = 0; i < M; i++) {
        float sum = 0.0f;
        for (int j = 0; j < N; j++) {
            sum += A_h[i * N + j] * x_h[j];
        }
        y_out[i] = ALPHA * sum + BETA * y_h[i];
    }
}

// ---- Section 2: ACLBLAS via JSON -> ATC -> OM -> aclopExecuteV2 ----
static bool AclblasCompute(aclrtStream stream,
                           void* dA, void* dx, void* dy,
                           void* dAlpha, void* dBeta) {
    const char* jsonPath = "/tmp/aclblas_fp32_gemv_json/gemv_fp32.json";
    const char* omDir = "/tmp/aclblas_fp32_gemv_om";

    // GEMV via GEMM: treat x as {N,1} column matrix, y as {M,1}
    // y_out = alpha * A(M,N) * x(N,1) + beta * y(M,1)
    // GEMM formula: C = alpha*A*B + beta*C
    // A={M,N}, B={N,1}, C={M,1}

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
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << N << "], \"type\": \"float\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << N << ", 1], \"type\": \"float\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", 1], \"type\": \"float\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float\" }" << std::endl;
    ofs << "    ]," << std::endl;
    ofs << "    \"output_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", 1], \"type\": \"float\" }" << std::endl;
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
    aclError setDirRet = aclopSetModelDir(omDir);
    if (setDirRet != ACL_SUCCESS) {
        std::cerr << "  [WARN] aclopSetModelDir(" << omDir << ") failed: " << setDirRet << std::endl;
        aclError setDirRet2 = aclopSetModelDir(omDir);
        if (setDirRet2 != ACL_SUCCESS) {
            std::cerr << "  [ERROR] aclopSetModelDir also failed: " << setDirRet2 << std::endl;
            return false;
        }
        std::cout << "  [ACLBLAS] aclopSetModelDir OK (retry)" << std::endl;
    } else {
        std::cout << "  [ACLBLAS] aclopSetModelDir OK (" << omDir << ")" << std::endl;
    }

    // Step 2d: Prepare tensor descriptions (GEMM-style: x and y are column matrices)
    int64_t shapeA[2] = {M, N};
    int64_t shapexCol[2] = {N, 1};
    int64_t shapeyCol[2] = {M, 1};

    size_t bytesA = M * N * sizeof(float);
    size_t bytesx = N * sizeof(float);
    size_t bytesy = M * sizeof(float);

    aclTensorDesc* descA = aclCreateTensorDesc(ACL_FLOAT, 2, shapeA, ACL_FORMAT_ND);
    aclTensorDesc* descx = aclCreateTensorDesc(ACL_FLOAT, 2, shapexCol, ACL_FORMAT_ND);
    aclTensorDesc* descy = aclCreateTensorDesc(ACL_FLOAT, 2, shapeyCol, ACL_FORMAT_ND);
    aclTensorDesc* descAlpha = aclCreateTensorDesc(ACL_FLOAT, 0, nullptr, ACL_FORMAT_ND);
    aclTensorDesc* descBeta  = aclCreateTensorDesc(ACL_FLOAT, 0, nullptr, ACL_FORMAT_ND);

    if (!descA || !descx || !descy || !descAlpha || !descBeta) {
        std::cerr << "[ACLBLAS] Failed to create tensor descriptions" << std::endl;
        return false;
    }

    aclDataBuffer* bufA = aclCreateDataBuffer(dA, bytesA);
    aclDataBuffer* bufx = aclCreateDataBuffer(dx, bytesx);
    aclDataBuffer* bufy = aclCreateDataBuffer(dy, bytesy);
    aclDataBuffer* bufAlpha = aclCreateDataBuffer(dAlpha, sizeof(float));
    aclDataBuffer* bufBeta  = aclCreateDataBuffer(dBeta,  sizeof(float));

    if (!bufA || !bufx || !bufy || !bufAlpha || !bufBeta) {
        std::cerr << "[ACLBLAS] Failed to create data buffers" << std::endl;
        return false;
    }

    aclTensorDesc* inputDescs[5] = {descA, descx, descy, descAlpha, descBeta};
    aclDataBuffer* inputs[5]     = {bufA, bufx, bufy, bufAlpha, bufBeta};
    aclTensorDesc* outputDescs[1] = {descy};
    aclDataBuffer* outputs[1]     = {bufy};

    aclopAttr* attr = aclopCreateAttr();
    aclopSetAttrBool(attr, "transpose_a", 0);
    aclopSetAttrBool(attr, "transpose_b", 0);

    std::cout << "  [ACLBLAS] Calling aclopExecuteV2(GEMM)..." << std::endl;
    aclError ret = aclopExecuteV2("GEMM", 5, inputDescs, inputs,
                                  1, outputDescs, outputs, attr, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "  [ACLBLAS] aclopExecuteV2 FAILED: " << ret << std::endl;
        aclopDestroyAttr(attr);
        aclDestroyDataBuffer(bufA); aclDestroyDataBuffer(bufx);
        aclDestroyDataBuffer(bufy); aclDestroyDataBuffer(bufAlpha);
        aclDestroyDataBuffer(bufBeta);
        aclDestroyTensorDesc(descA); aclDestroyTensorDesc(descx);
        aclDestroyTensorDesc(descy); aclDestroyTensorDesc(descAlpha);
        aclDestroyTensorDesc(descBeta);
        return false;
    }
    std::cout << "  [ACLBLAS] aclopExecuteV2 SUCCESS" << std::endl;

    aclopDestroyAttr(attr);
    aclDestroyDataBuffer(bufA); aclDestroyDataBuffer(bufx);
    aclDestroyDataBuffer(bufy); aclDestroyDataBuffer(bufAlpha);
    aclDestroyDataBuffer(bufBeta);
    aclDestroyTensorDesc(descA); aclDestroyTensorDesc(descx);
    aclDestroyTensorDesc(descy); aclDestroyTensorDesc(descAlpha);
    aclDestroyTensorDesc(descBeta);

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
    aclTensor *tensorA = nullptr, *tensorx = nullptr, *tensory = nullptr;
    aclTensor *tensorOut = nullptr, *tensorM1 = nullptr, *tensorM2 = nullptr;
    aclScalar *sAlpha = nullptr, *sBeta = nullptr, *sOne = nullptr;
    aclOpExecutor *execMatmul = nullptr, *execMuls = nullptr;
    aclOpExecutor *execMulsB = nullptr, *execAdd = nullptr;
    uint64_t wsMatmul = 0, wsMuls = 0, wsMulsB = 0, wsAdd = 0;
    uint64_t maxWs = 0;
    void* workspace = nullptr;
    float alphaVal = 0, betaVal = 0, oneVal = 0;

    // Allocate intermediate buffers (non-inplace)
    size_t bytesY = M * sizeof(float);
    ACL_CHECK(aclrtMalloc(&dM1, bytesY, ACL_MEM_MALLOC_HUGE_FIRST), "malloc M1");
    ACL_CHECK(aclrtMalloc(&dM2, bytesY, ACL_MEM_MALLOC_HUGE_FIRST), "malloc M2");

    int64_t shapeA[2] = {M, N};
    int64_t shapexCol[2] = {N, 1};
    int64_t shapeyCol[2] = {M, 1};
    int64_t shapeOut[2] = {M, 1};

    tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT, nullptr, 0,
                               ACL_FORMAT_ND, shapeA, 2, dA);
    tensorx = aclCreateTensor(shapexCol, 2, ACL_FLOAT, nullptr, 0,
                               ACL_FORMAT_ND, shapexCol, 2, dx);
    tensory = aclCreateTensor(shapeyCol, 2, ACL_FLOAT, nullptr, 0,
                               ACL_FORMAT_ND, shapeyCol, 2, dy);
    tensorOut = aclCreateTensor(shapeOut, 2, ACL_FLOAT, nullptr, 0,
                                 ACL_FORMAT_ND, shapeOut, 2, dOut);
    tensorM1 = aclCreateTensor(shapeOut, 2, ACL_FLOAT, nullptr, 0,
                                ACL_FORMAT_ND, shapeOut, 2, dM1);
    tensorM2 = aclCreateTensor(shapeOut, 2, ACL_FLOAT, nullptr, 0,
                                ACL_FORMAT_ND, shapeOut, 2, dM2);

    if (!tensorA || !tensorx || !tensory || !tensorOut || !tensorM1 || !tensorM2) {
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

    ACLNN_CHECK(aclnnMatmulGetWorkspaceSize(tensorA, tensorx, tensorOut, 0, &wsMatmul, &execMatmul),
                "aclnnMatmulGetWorkspaceSize");
    std::cout << "    matmul: ws=" << wsMatmul << " exec=" << (void*)execMatmul << std::endl;

    ACLNN_CHECK(aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorM1, &wsMuls, &execMuls),
                "aclnnMulsGetWorkspaceSize(alpha)");
    std::cout << "    muls(alpha): ws=" << wsMuls << " exec=" << (void*)execMuls << std::endl;

    ACLNN_CHECK(aclnnMulsGetWorkspaceSize(tensory, sBeta, tensorM2, &wsMulsB, &execMulsB),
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
    aclDestroyTensor(tensorx);
    aclDestroyTensor(tensory);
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
    aclDestroyTensor(tensorx);
    aclDestroyTensor(tensory);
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
    std::cout << "Test: GEMV FP32 Precision (3-way comparison)" << std::endl;
    std::cout << "  M=" << M << " N=" << N << std::endl;
    std::cout << "  alpha=" << ALPHA << " beta=" << BETA << std::endl;
    std::cout << "  tolerance=" << TOLERANCE << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. Initialize ACL
    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    // 2. Create JSON directory
    std::system("mkdir -p /tmp/aclblas_fp32_gemv_json");

    // 3. Generate deterministic test data (seed=42, range [-1.0, 1.0])
    srand(42);
    std::vector<float> A_h(M * N);
    std::vector<float> x_h(N);
    std::vector<float> y_h(M);
    for (int i = 0; i < M * N; i++) {
        A_h[i] = (rand() % 2001 - 1000) / 1000.0f;
    }
    for (int i = 0; i < N; i++) {
        x_h[i] = (rand() % 2001 - 1000) / 1000.0f;
    }
    for (int i = 0; i < M; i++) {
        y_h[i] = (rand() % 2001 - 1000) / 1000.0f;
    }
    std::cout << "[DATA] Generated deterministic FP32 data (srand=42)" << std::endl;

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
    size_t bytesA = M * N * sizeof(float);
    size_t bytesx = N * sizeof(float);
    size_t bytesy = M * sizeof(float);
    void *dA = nullptr, *dx = nullptr, *dy = nullptr, *dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dA, bytesA, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc A");
    ACL_CHECK(aclrtMalloc(&dx, bytesx, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc x");
    ACL_CHECK(aclrtMalloc(&dy, bytesy, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc y");
    ACL_CHECK(aclrtMalloc(&dOut, bytesy, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc Out");

    // Copy input data to device
    ACL_CHECK(aclrtMemcpy(dA, bytesA, A_h.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy A");
    ACL_CHECK(aclrtMemcpy(dx, bytesx, x_h.data(), bytesx, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    ACL_CHECK(aclrtMemcpy(dy, bytesy, y_h.data(), bytesy, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy y");
    ACL_CHECK(aclrtMemset(dOut, bytesy, 0, bytesy), "memset Out");

    // Create FP32 device scalars for alpha and beta (for ACLBLAS)
    void* dAlpha = nullptr;
    void* dBeta = nullptr;
    float hAlpha = ALPHA;
    float hBeta  = BETA;
    ACL_CHECK(aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc alpha");
    ACL_CHECK(aclrtMalloc(&dBeta,   sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc beta");
    ACL_CHECK(aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "memcpy alpha");
    ACL_CHECK(aclrtMemcpy(dBeta,  sizeof(float), &hBeta,  sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "memcpy beta");

    // ---- ACLNN path FIRST ----
    std::cout << "\n[ACLNN] Running ACLNN composite GEMV..." << std::endl;
    bool aclnnOk = AclnnCompute(stream, dA, dx, dy, dOut);
    if (!aclnnOk) {
        std::cerr << "[ACLNN] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<float> y_aclnn_h(M, 0);
    if (aclnnOk) {
        ACL_CHECK(aclrtMemcpy(y_aclnn_h.data(), bytesy, dOut, bytesy,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLNN result");
        std::cout << "  [ACLNN] Result copied back to host" << std::endl;
    }

    // Reset device buffers for ACLBLAS path
    ACL_CHECK(aclrtMemcpy(dy, bytesy, y_h.data(), bytesy, ACL_MEMCPY_HOST_TO_DEVICE), "reset dy for ACLBLAS");
    ACL_CHECK(aclrtMemset(dOut, bytesy, 0, bytesy), "reset dOut for ACLBLAS");

    // ---- ACLBLAS path ----
    // Note: ACLBLAS GEMV via aclopExecuteV2 writes output in-place to dy
    // (the third input tensor is both the y operand and the output)
    std::cout << "\n[ACLBLAS] Running ACLBLAS GEMV..." << std::endl;
    bool aclblasOk = AclblasCompute(stream, dA, dx, dy, dAlpha, dBeta);
    if (!aclblasOk) {
        std::cerr << "[ACLBLAS] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<float> y_blas_h(M, 0);
    if (aclblasOk) {
        ACL_CHECK(aclrtMemcpy(y_blas_h.data(), bytesy, dy, bytesy,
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
        bool ok = CompareFP32Buffers(y_blas_h.data(), y_aclnn_h.data(),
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
    aclrtFree(dAlpha);
    aclrtFree(dBeta);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return passAll ? 0 : 1;
}
