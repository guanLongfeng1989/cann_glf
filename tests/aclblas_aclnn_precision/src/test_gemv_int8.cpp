/**
 * @file test_gemv_int8.cpp
 * @brief Standalone GEMV INT8 precision test: CPU vs ACLBLAS vs ACLNN
 *
 * Tests: y_out = alpha * A * x + beta * y  (INT8 input -> INT32 output)
 * Parameters: M=128, N=64, alpha=1 (INT32), beta=2 (INT32)
 * Tolerance: 0 (exact integer match)
 *
 * Three compute paths:
 *   1. CpuCompute()       - CPU golden reference in int32_t arithmetic
 *   2. AclblasCompute()   - JSON -> atc --singleop -> OM -> aclopExecuteV2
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
#include "aclnnop/aclnn_quant_matmul.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

// ---- Constants ----
static const int M = 128;
static const int N = 64;
static const int32_t ALPHA = 1;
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
        if (st != ACL_SUCCESS) {                                          \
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
    const char* omModelDir = "/tmp/aclblas_int8_gemv_om/op_models";

    // Step 2a: Write JSON
    std::ofstream ofs(jsonPath);
    if (!ofs.is_open()) {
        std::cerr << "[ACLBLAS] Failed to write JSON: " << jsonPath << std::endl;
        return false;
    }
    ofs << "[" << std::endl;
    ofs << "  {" << std::endl;
    ofs << "    \"op\": \"GEMV\"," << std::endl;
    ofs << "    \"input_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << ", " << N << "], \"type\": \"int8\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << N << "], \"type\": \"int8\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << "], \"type\": \"int32\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"int32\" }," << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"int32\" }" << std::endl;
    ofs << "    ]," << std::endl;
    ofs << "    \"output_desc\": [" << std::endl;
    ofs << "      { \"format\": \"ND\", \"shape\": [" << M << "], \"type\": \"int32\" }" << std::endl;
    ofs << "    ]," << std::endl;
    ofs << "    \"attr\": [" << std::endl;
    ofs << "      { \"name\": \"transpose\", \"type\": \"bool\", \"value\": false }" << std::endl;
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
    int64_t shapeA[2] = {M, N};
    int64_t shapeX[1] = {N};
    int64_t shapeY[1] = {M};

    size_t bytesA = M * N * sizeof(int8_t);
    size_t bytesX = N * sizeof(int8_t);
    size_t bytesY = M * sizeof(int32_t);

    aclTensorDesc* descA = aclCreateTensorDesc(ACL_INT8, 2, shapeA, ACL_FORMAT_ND);
    aclTensorDesc* descX = aclCreateTensorDesc(ACL_INT8, 1, shapeX, ACL_FORMAT_ND);
    aclTensorDesc* descY = aclCreateTensorDesc(ACL_INT32, 1, shapeY, ACL_FORMAT_ND);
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
    aclopSetAttrBool(attr, "transpose", TRANS_A ? 1 : 0);

    std::cout << "  [ACLBLAS] Calling aclopExecuteV2..." << std::endl;
    aclError ret = aclopExecuteV2("GEMV", 5, inputDescs, inputs,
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
// Skip Muls(alpha) since alpha=1
// aclnnMuls(beta): y_tensor *= beta (ACL_INT32 scalar)
// aclnnAdd: matmul_out + scaled_y -> final_out (ACL_INT32 scalar alpha=1)
static bool AclnnCompute(aclrtStream stream,
                         void* dA, void* dx, void* dy, void* dOut) {
    bool ok = true;

    // Create tensor shapes
    // A: 2D matrix {M, N}, dtype=ACL_INT8
    // x: column matrix {N, 1}, dtype=ACL_INT8
    // y: column matrix {M, 1}, dtype=ACL_INT32
    // out: column matrix {M, 1}, dtype=ACL_INT32
    int64_t shapeA[2] = {M, N};
    int64_t shapeX[2] = {N, 1};
    int64_t shapeY[2] = {M, 1};
    int64_t shapeOut[2] = {M, 1};

    // Create tensors with ACL_FORMAT_ND
    aclTensor* tensorA = aclCreateTensor(shapeA, 2, ACL_INT8, nullptr, 0,
                                          ACL_FORMAT_ND, shapeA, 2, dA);
    aclTensor* tensorX = aclCreateTensor(shapeX, 2, ACL_INT8, nullptr, 0,
                                          ACL_FORMAT_ND, shapeX, 2, dx);
    aclTensor* tensorY = aclCreateTensor(shapeY, 2, ACL_INT32, nullptr, 0,
                                          ACL_FORMAT_ND, shapeY, 2, dy);
    aclTensor* tensorOut = aclCreateTensor(shapeOut, 2, ACL_INT32, nullptr, 0,
                                            ACL_FORMAT_ND, shapeOut, 2, dOut);

    // x2Scale: shape={1}, dtype=ACL_FLOAT, value=1.0 (required for QuantMatmulV5)
    float scaleVal = 1.0f;
    void* dX2Scale = nullptr;
    ACL_CHECK(aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY),
              "malloc x2Scale");
    ACL_CHECK(aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float),
                          ACL_MEMCPY_HOST_TO_DEVICE),
              "memcpy x2Scale");
    int64_t scaleShape[1] = {1};
    aclTensor* x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0,
                                          ACL_FORMAT_ND, scaleShape, 1, dX2Scale);

    if (!tensorA || !tensorX || !tensorY || !tensorOut || !x2Scale) {
        std::cerr << "[ACLNN] Failed to create tensors" << std::endl;
        ok = false;
        goto cleanup;
    }

    aclOpExecutor* exec = nullptr;
    uint64_t wsSize = 0;
    void* workspace = nullptr;

    // Step 3a: aclnnQuantMatmulV5 -> dOut = A @ x  {M,N} @ {N,1} -> {M,1} (INT32)
    std::cout << "  [ACLNN] Step 1: aclnnQuantMatmulV5" << std::endl;
    ACLNN_CHECK(aclnnQuantMatmulV5GetWorkspaceSize(
                    tensorA, tensorX,
                    nullptr, x2Scale, nullptr, nullptr, nullptr, nullptr, nullptr,
                    false, false, 0,  // transA=false, transB=false, groupSize=0
                    tensorOut, &wsSize, &exec),
                "aclnnQuantMatmulV5GetWorkspaceSize");
    if (!exec) { ok = false; goto cleanup; }
    if (wsSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST),
                  "aclrtMalloc for quantmatmul workspace");
    }
    ACLNN_CHECK(aclnnQuantMatmulV5(workspace, wsSize, exec, stream),
                "aclnnQuantMatmulV5");
    if (workspace) { aclrtFree(workspace); workspace = nullptr; }
    if (exec) { aclDestroyAclOpExecutor(exec); exec = nullptr; }

    // Step 3b: Skip aclnnMuls(alpha) since alpha=1 (optimization)

    // Step 3c: aclnnMuls(beta) -> scale y in-place: dy = dy * beta
    std::cout << "  [ACLNN] Step 2: aclnnMuls(beta)" << std::endl;
    aclScalar* sBeta = aclCreateScalar(&BETA, ACL_INT32);
    if (!sBeta) {
        std::cerr << "[ACLNN] Failed to create beta scalar" << std::endl;
        ok = false;
        goto cleanup;
    }
    ACLNN_CHECK(aclnnMulsGetWorkspaceSize(tensorY, sBeta, tensorY,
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

    // Step 3d: aclnnAdd -> dOut = dOut + dY (matmul_result + scaled_y -> final_out)
    // alpha=1 (INT32) for the add
    std::cout << "  [ACLNN] Step 3: aclnnAdd" << std::endl;
    int32_t addAlpha = 1;
    aclScalar* sAddAlpha = aclCreateScalar(&addAlpha, ACL_INT32);
    if (!sAddAlpha) {
        std::cerr << "[ACLNN] Failed to create add alpha scalar" << std::endl;
        ok = false;
        goto cleanup;
    }
    ACLNN_CHECK(aclnnAddGetWorkspaceSize(tensorOut, tensorY, sAddAlpha, tensorOut,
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
    if (tensorX) aclDestroyTensor(tensorX);
    if (tensorY) aclDestroyTensor(tensorY);
    if (tensorOut) aclDestroyTensor(tensorOut);
    if (x2Scale) aclDestroyTensor(x2Scale);
    if (dX2Scale) aclrtFree(dX2Scale);
    if (exec) aclDestroyAclOpExecutor(exec);

    return ok;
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

    // ---- ACLBLAS path ----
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

    // Reset dy to original data and dOut to zero for ACLNN path
    // (Note: ACLNN modifies dy in-place via Muls)
    ACL_CHECK(aclrtMemcpy(dy, bytesY, y_h.data(), bytesY, ACL_MEMCPY_HOST_TO_DEVICE), "reset dy");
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
