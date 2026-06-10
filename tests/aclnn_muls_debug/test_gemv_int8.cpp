/**
 * @file test_gemv_int8.cpp
 * @brief Standalone GEMV INT8 precision test: CPU vs ACLBLAS vs ACLNN
 *
 * Tests: y_out = alpha * A * x + beta * y  (INT8 input -> INT32 output)
 * Parameters: M=64, N=64, alpha=2 (INT32), beta=2 (INT32)
 * Tolerance: 0 (exact integer match)
 *
 * ACLBLAS path: GEMV is represented as S8GEMM with column matrices
 *   A{M,N} * x{N,1} -> y{M,1}  (vectors treated as single-column matrices)
 *
 * Three compute paths:
 *   1. CpuCompute()       - CPU golden reference in int32_t arithmetic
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
static const int N = 64;
static const int32_t ALPHA = 2;
static const int32_t BETA = 2;
static const bool TRANS_A = false;
static const int32_t TOLERANCE = 0;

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
// y_out[i] = alpha * sum((int32)A[i*n+j] * (int32)x[j]) + beta * y[i]
static void CpuCompute(const int8_t* A_h, const int8_t* x_h,
                       const int32_t* y_h, int32_t* y_out) {
    for (int i = 0; i < M; i++) {
        int32_t sum = 0;
        for (int j = 0; j < N; j++) {
            sum += static_cast<int32_t>(A_h[i * N + j]) *
                   static_cast<int32_t>(x_h[j]);
        }
        y_out[i] = ALPHA * sum + BETA * y_h[i];
    }
}

// ---- Section 2: ACLBLAS via JSON -> ATC -> OM -> aclopExecuteV2 ----
static bool AclblasCompute(aclrtStream stream,
                           void* dA, void* dx, void* dy,
                           void* dAlpha, void* dBeta) {
    const char* jsonPath = "/tmp/aclblas_int8_gemv_json/gemv_int8.json";
    const char* omDir = "/tmp/aclblas_int8_gemv_om";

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
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << N << "], \"type\": \"int8\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << N << ", 1], \"type\": \"int8\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", 1], \"type\": \"int32\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"int32\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"int32\" }" << std::endl;
    ofs << "    ]," << std::endl;
    ofs << "    \"output_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", 1], \"type\": \"int32\" }" << std::endl;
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

    // Step 2d: Prepare tensor descriptions (2D column matrices)
    int64_t shapeA[2] = {M, N};
    int64_t shapeX[2] = {N, 1};
    int64_t shapeY[2] = {M, 1};

    size_t bytesA = M * N * sizeof(int8_t);
    size_t bytesX = N * sizeof(int8_t);
    size_t bytesY = M * sizeof(int32_t);

    aclTensorDesc* descA = aclCreateTensorDesc(ACL_INT8, 2, shapeA, ACL_FORMAT_ND);
    aclTensorDesc* descX = aclCreateTensorDesc(ACL_INT8, 2, shapeX, ACL_FORMAT_ND);
    aclTensorDesc* descY = aclCreateTensorDesc(ACL_INT32, 2, shapeY, ACL_FORMAT_ND);
    aclTensorDesc* descAlpha = aclCreateTensorDesc(ACL_INT32, 0, nullptr, ACL_FORMAT_ND);
    aclTensorDesc* descBeta  = aclCreateTensorDesc(ACL_INT32, 0, nullptr, ACL_FORMAT_ND);

    if (!descA || !descX || !descY || !descAlpha || !descBeta) {
        std::cerr << "[ACLBLAS] Failed to create tensor descriptions" << std::endl;
        if (descA) aclDestroyTensorDesc(descA);
        if (descX) aclDestroyTensorDesc(descX);
        if (descY) aclDestroyTensorDesc(descY);
        if (descAlpha) aclDestroyTensorDesc(descAlpha);
        if (descBeta) aclDestroyTensorDesc(descBeta);
        return false;
    }

    // Step 2e: Prepare data buffers
    aclDataBuffer* bufA = aclCreateDataBuffer(dA, bytesA);
    aclDataBuffer* bufX = aclCreateDataBuffer(dx, bytesX);
    aclDataBuffer* bufY = aclCreateDataBuffer(dy, bytesY);
    aclDataBuffer* bufAlpha = aclCreateDataBuffer(dAlpha, sizeof(int32_t));
    aclDataBuffer* bufBeta  = aclCreateDataBuffer(dBeta, sizeof(int32_t));

    if (!bufA || !bufX || !bufY || !bufAlpha || !bufBeta) {
        std::cerr << "[ACLBLAS] Failed to create data buffers" << std::endl;
        aclDestroyDataBuffer(bufA); aclDestroyDataBuffer(bufX);
        aclDestroyDataBuffer(bufY); aclDestroyDataBuffer(bufAlpha);
        aclDestroyDataBuffer(bufBeta);
        aclDestroyTensorDesc(descA); aclDestroyTensorDesc(descX);
        aclDestroyTensorDesc(descY); aclDestroyTensorDesc(descAlpha);
        aclDestroyTensorDesc(descBeta);
        return false;
    }

    // Inputs: A, x, y, alpha, beta (order must match JSON)
    aclTensorDesc* inputDescs[5] = {descA, descX, descY, descAlpha, descBeta};
    aclDataBuffer* inputs[5]     = {bufA, bufX, bufY, bufAlpha, bufBeta};
    aclTensorDesc* outputDescs[1] = {descY};
    aclDataBuffer* outputs[1]     = {bufY};

    // Step 2f: Set attributes and execute
    aclopAttr* attr = aclopCreateAttr();
    aclopSetAttrBool(attr, "transpose_a", TRANS_A ? 1 : 0);
    aclopSetAttrBool(attr, "transpose_b", 0);

    std::cout << "  [ACLBLAS] Calling aclopExecuteV2..." << std::endl;
    aclError ret = aclopExecuteV2("GEMM", 5, inputDescs, inputs,
                                  1, outputDescs, outputs, attr, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "  [ACLBLAS] aclopExecuteV2 FAILED: " << ret << std::endl;
        aclopDestroyAttr(attr);
        aclDestroyDataBuffer(bufA); aclDestroyDataBuffer(bufX);
        aclDestroyDataBuffer(bufY); aclDestroyDataBuffer(bufAlpha);
        aclDestroyDataBuffer(bufBeta);
        aclDestroyTensorDesc(descA); aclDestroyTensorDesc(descX);
        aclDestroyTensorDesc(descY); aclDestroyTensorDesc(descAlpha);
        aclDestroyTensorDesc(descBeta);
        return false;
    }
    std::cout << "  [ACLBLAS] aclopExecuteV2 SUCCESS" << std::endl;

    // Cleanup
    aclopDestroyAttr(attr);
    aclDestroyDataBuffer(bufA); aclDestroyDataBuffer(bufX);
    aclDestroyDataBuffer(bufY); aclDestroyDataBuffer(bufAlpha);
    aclDestroyDataBuffer(bufBeta);
    aclDestroyTensorDesc(descA); aclDestroyTensorDesc(descX);
    aclDestroyTensorDesc(descY); aclDestroyTensorDesc(descAlpha);
    aclDestroyTensorDesc(descBeta);

    return true;
}

// ---- Section 3: ACLNN composite compute ----
// aclnnQuantMatmulV5(A, x) -> matmul_out  (INT32)
// aclnnMuls(alpha): matmul_out *= alpha (ACL_INT32 scalar)
// aclnnMuls(beta): y_tensor *= beta (ACL_INT32 scalar)
// aclnnAdd: scaled_matmul + scaled_y -> final_out (ACL_INT32 scalar alpha=1)
static bool AclnnCompute(aclrtStream stream,
                         void* dA, void* dx, void* dy, void* dOut) {
    // Hoist ALL goto-safe variables to function scope
    void *dM1 = nullptr, *dM2 = nullptr;
    aclTensor *tensorA = nullptr, *tensorX = nullptr, *tensorY = nullptr;
    aclTensor *tensorOut = nullptr, *tensorM1 = nullptr, *tensorM2 = nullptr;
    aclTensor *x2Scale = nullptr;
    aclScalar *sAlpha = nullptr, *sBeta = nullptr, *sOne = nullptr;
    aclOpExecutor *execMatmul = nullptr, *execMuls = nullptr;
    aclOpExecutor *execMulsB = nullptr, *execAdd = nullptr;
    uint64_t wsMatmul = 0, wsMuls = 0, wsMulsB = 0, wsAdd = 0;
    uint64_t maxWs = 0;
    void* workspace = nullptr;
    void* dX2Scale = nullptr;
    int32_t alphaVal = 0, betaVal = 0, oneVal = 0;

    // Allocate intermediate buffers (non-inplace)
    size_t bytesY = M * sizeof(int32_t);
    ACL_CHECK(aclrtMalloc(&dM1, bytesY, ACL_MEM_MALLOC_HUGE_FIRST), "malloc M1");
    ACL_CHECK(aclrtMalloc(&dM2, bytesY, ACL_MEM_MALLOC_HUGE_FIRST), "malloc M2");

    // x2Scale: shape={1}, dtype=ACL_FLOAT, value=1.0 (required for QuantMatmulV5)
    float scaleVal = 1.0f;
    ACL_CHECK(aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY),
              "malloc x2Scale");
    ACL_CHECK(aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float),
                          ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x2Scale");
    int64_t scaleShape[1] = {1};

    int64_t shapeA[2] = {M, N};
    int64_t shapeX[2] = {N, 1};
    int64_t shapeY[2] = {M, 1};
    int64_t shapeOut[2] = {M, 1};

    tensorA = aclCreateTensor(shapeA, 2, ACL_INT8, nullptr, 0,
                               ACL_FORMAT_ND, shapeA, 2, dA);
    tensorX = aclCreateTensor(shapeX, 2, ACL_INT8, nullptr, 0,
                               ACL_FORMAT_ND, shapeX, 2, dx);
    tensorY = aclCreateTensor(shapeY, 2, ACL_INT32, nullptr, 0,
                               ACL_FORMAT_ND, shapeY, 2, dy);
    tensorOut = aclCreateTensor(shapeOut, 2, ACL_INT32, nullptr, 0,
                                 ACL_FORMAT_ND, shapeOut, 2, dOut);
    tensorM1 = aclCreateTensor(shapeOut, 2, ACL_INT32, nullptr, 0,
                                ACL_FORMAT_ND, shapeOut, 2, dM1);
    tensorM2 = aclCreateTensor(shapeOut, 2, ACL_INT32, nullptr, 0,
                                ACL_FORMAT_ND, shapeOut, 2, dM2);
    x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0,
                               ACL_FORMAT_ND, scaleShape, 1, dX2Scale);

    if (!tensorA || !tensorX || !tensorY || !tensorOut || !tensorM1 || !tensorM2 || !x2Scale) {
        std::cerr << "[ACLNN] Failed to create tensors" << std::endl;
        goto cleanup;
    }

    alphaVal = ALPHA; betaVal = BETA; oneVal = 1;
    sAlpha = aclCreateScalar(&alphaVal, ACL_INT32);
    sBeta  = aclCreateScalar(&betaVal, ACL_INT32);
    sOne   = aclCreateScalar(&oneVal, ACL_INT32);

    if (!sAlpha || !sBeta || !sOne) {
        std::cerr << "[ACLNN] Failed to create scalars" << std::endl;
        goto cleanup;
    }

    // ========== Phase 1: GetWorkspaceSize for ALL ops BEFORE any execution ==========
    std::cout << "  [ACLNN] Phase1: GetWorkspaceSize for all ops" << std::endl;

    ACLNN_CHECK(aclnnQuantMatmulV5GetWorkspaceSize(
                    tensorA, tensorX,
                    nullptr, x2Scale, nullptr, nullptr, nullptr, nullptr, nullptr,
                    false, false, 0,
                    tensorOut, &wsMatmul, &execMatmul),
                "aclnnQuantMatmulV5GetWorkspaceSize");
    std::cout << "    quantmatmul: ws=" << wsMatmul << " exec=" << (void*)execMatmul << std::endl;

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
    std::cout << "    quantmatmul..." << std::endl;
    ACLNN_CHECK(aclnnQuantMatmulV5(workspace, wsMatmul, execMatmul, stream), "aclnnQuantMatmulV5");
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
    aclDestroyTensor(x2Scale);
    aclDestroyScalar(sAlpha);
    aclDestroyScalar(sBeta);
    aclDestroyScalar(sOne);
    aclrtFree(dM1);
    aclrtFree(dM2);
    aclrtFree(dX2Scale);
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
    aclDestroyTensor(x2Scale);
    aclDestroyScalar(sAlpha);
    aclDestroyScalar(sBeta);
    aclDestroyScalar(sOne);
    aclrtFree(dM1);
    aclrtFree(dM2);
    aclrtFree(dX2Scale);
    return false;
}

// ---- Comparison helpers ----
// Compare INT32 device results against INT32 golden (exact match)
static bool CompareInt32Results(const int32_t* result_h,
                                const int32_t* golden,
                                int num_elements, int32_t tolerance,
                                int32_t* outMaxErr, const char* label) {
    int32_t maxErr = 0;
    int failCount = 0;
    for (int i = 0; i < num_elements; i++) {
        int32_t err = std::abs(result_h[i] - golden[i]);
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

// Compare two INT32 host buffers element-by-element
static bool CompareInt32Buffers(const int32_t* a, const int32_t* b,
                                int num_elements, int32_t tolerance,
                                int32_t* outMaxErr, const char* label) {
    int32_t maxErr = 0;
    int failCount = 0;
    for (int i = 0; i < num_elements; i++) {
        int32_t err = std::abs(a[i] - b[i]);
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
    std::cout << "Test: GEMV INT8 Precision (3-way comparison)" << std::endl;
    std::cout << "  M=" << M << " N=" << N << std::endl;
    std::cout << "  alpha=" << ALPHA << " (INT32) beta=" << BETA << " (INT32)" << std::endl;
    std::cout << "  dtype: INT8 -> INT32" << std::endl;
    std::cout << "  transA=" << (TRANS_A ? "T" : "N") << std::endl;
    std::cout << "  tolerance=" << TOLERANCE << " (exact match)" << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. Initialize ACL
    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    // 2. Create JSON directory
    std::system("mkdir -p /tmp/aclblas_int8_gemv_json");

    // 3. Generate deterministic test data (srand=42)
    srand(42);

    // A: M*N=8192 int8_t values in [-8, 7]
    std::vector<int8_t> A_h(M * N);
    for (int i = 0; i < M * N; i++) {
        A_h[i] = static_cast<int8_t>((rand() % 16) - 8);
    }

    // x: N=64 int8_t values in [-8, 7]
    std::vector<int8_t> x_h(N);
    for (int i = 0; i < N; i++) {
        x_h[i] = static_cast<int8_t>((rand() % 16) - 8);
    }

    // y: M=128 int32_t values in [-10, 10]
    std::vector<int32_t> y_h(M);
    for (int i = 0; i < M; i++) {
        y_h[i] = static_cast<int32_t>((rand() % 21) - 10);
    }

    std::cout << "[DATA] Generated deterministic INT8/INT32 data (srand=42)" << std::endl;
    std::cout << "  A range: [" << -8 << ", " << 7 << "], size=" << M * N << std::endl;
    std::cout << "  x range: [" << -8 << ", " << 7 << "], size=" << N << std::endl;
    std::cout << "  y range: [" << -10 << ", " << 10 << "], size=" << M << std::endl;

    // 4. CPU Golden Reference
    std::cout << "[CPU] Computing golden reference..." << std::endl;
    std::vector<int32_t> y_cpu_golden(M);
    CpuCompute(A_h.data(), x_h.data(), y_h.data(), y_cpu_golden.data());
    int32_t cpuMin = y_cpu_golden[0], cpuMax = y_cpu_golden[0];
    for (int i = 1; i < M; i++) {
        if (y_cpu_golden[i] < cpuMin) cpuMin = y_cpu_golden[i];
        if (y_cpu_golden[i] > cpuMax) cpuMax = y_cpu_golden[i];
    }
    std::cout << "  [CPU] Golden range: [" << cpuMin << ", " << cpuMax << "]" << std::endl;

    // 5. Allocate device memory
    size_t bytesA = M * N * sizeof(int8_t);
    size_t bytesX = N * sizeof(int8_t);
    size_t bytesY = M * sizeof(int32_t);

    void *dA = nullptr, *dx = nullptr, *dy = nullptr, *dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dA, bytesA, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc A");
    ACL_CHECK(aclrtMalloc(&dx, bytesX, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc x");
    ACL_CHECK(aclrtMalloc(&dy, bytesY, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc y");
    ACL_CHECK(aclrtMalloc(&dOut, bytesY, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc Out");

    // Copy input data to device
    ACL_CHECK(aclrtMemcpy(dA, bytesA, A_h.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy A");
    ACL_CHECK(aclrtMemcpy(dx, bytesX, x_h.data(), bytesX, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy x");
    ACL_CHECK(aclrtMemcpy(dy, bytesY, y_h.data(), bytesY, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy y");
    ACL_CHECK(aclrtMemset(dOut, bytesY, 0, bytesY), "memset Out");

    // Create INT32 device scalars for alpha and beta (for ACLBLAS)
    void* dAlpha = nullptr;
    void* dBeta = nullptr;
    ACL_CHECK(aclrtMalloc(&dAlpha, sizeof(int32_t), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc alpha");
    ACL_CHECK(aclrtMalloc(&dBeta, sizeof(int32_t), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc beta");
    ACL_CHECK(aclrtMemcpy(dAlpha, sizeof(int32_t), &ALPHA, sizeof(int32_t),
                          ACL_MEMCPY_HOST_TO_DEVICE), "memcpy alpha");
    ACL_CHECK(aclrtMemcpy(dBeta, sizeof(int32_t), &BETA, sizeof(int32_t),
                          ACL_MEMCPY_HOST_TO_DEVICE), "memcpy beta");

    // ---- ACLBLAS path FIRST ----
    // Note: ACLBLAS GEMV via aclopExecuteV2 writes output in-place to dy
    // (the third input tensor is both the y operand and the output)
    std::cout << "\n[ACLBLAS] Running ACLBLAS GEMV (aclblasS8gemv)..." << std::endl;
    bool aclblasOk = AclblasCompute(stream, dA, dx, dy, dAlpha, dBeta);
    if (!aclblasOk) {
        std::cerr << "[ACLBLAS] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<int32_t> y_blas_h(M, 0);
    if (aclblasOk) {
        ACL_CHECK(aclrtMemcpy(y_blas_h.data(), bytesY, dy, bytesY,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLBLAS result");
        std::cout << "  [ACLBLAS] Result copied back to host" << std::endl;
    }

    // Reset device buffers for ACLNN path
    ACL_CHECK(aclrtMemcpy(dy, bytesY, y_h.data(), bytesY, ACL_MEMCPY_HOST_TO_DEVICE), "reset dy for ACLNN");
    ACL_CHECK(aclrtMemset(dOut, bytesY, 0, bytesY), "reset dOut for ACLNN");

    // ---- ACLNN path ----
    std::cout << "\n[ACLNN] Running ACLNN composite GEMV..." << std::endl;
    bool aclnnOk = AclnnCompute(stream, dA, dx, dy, dOut);
    if (!aclnnOk) {
        std::cerr << "[ACLNN] Execution FAILED" << std::endl;
    } else {
        aclrtSynchronizeStream(stream);
    }
    std::vector<int32_t> y_aclnn_h(M, 0);
    if (aclnnOk) {
        ACL_CHECK(aclrtMemcpy(y_aclnn_h.data(), bytesY, dOut, bytesY,
                              ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLNN result");
        std::cout << "  [ACLNN] Result copied back to host" << std::endl;
    }

    // ---- Comparison ----
    std::cout << "\n========================================" << std::endl;
    std::cout << "Results Comparison" << std::endl;
    std::cout << "========================================" << std::endl;

    bool passAll = true;
    int32_t maxErr = 0;

    // Compare CPU vs ACLBLAS
    if (aclblasOk) {
        bool ok = CompareInt32Results(y_blas_h.data(), y_cpu_golden.data(),
                                      M, TOLERANCE, &maxErr, "CPU vs ACLBLAS");
        if (!ok) passAll = false;
    } else {
        std::cout << "  [CPU vs ACLBLAS] SKIP (ACLBLAS failed)" << std::endl;
        passAll = false;
    }

    // Compare CPU vs ACLNN
    if (aclnnOk) {
        bool ok = CompareInt32Results(y_aclnn_h.data(), y_cpu_golden.data(),
                                      M, TOLERANCE, &maxErr, "CPU vs ACLNN");
        if (!ok) passAll = false;
    } else {
        std::cout << "  [CPU vs ACLNN] SKIP (ACLNN failed)" << std::endl;
        passAll = false;
    }

    // Compare ACLBLAS vs ACLNN
    if (aclblasOk && aclnnOk) {
        bool ok = CompareInt32Buffers(y_blas_h.data(), y_aclnn_h.data(),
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
