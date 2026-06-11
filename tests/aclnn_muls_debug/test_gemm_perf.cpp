/**
 * @file test_gemm_perf.cpp
 * @brief GEMM FP32 performance test: CPU vs ACLBLAS vs ACLNN
 *
 * Measures end-to-end latency and per-phase latency for three compute paths:
 *   1. CPU       - CPU FP32 GEMM (golden reference)
 *   2. ACLBLAS   - aclblasGemmEx (single op: C = alpha*A*B + beta*C)
 *   3. ACLNN     - aclnnMatmul + aclnnMuls + aclnnAdd (composite ops)
 *
 * Resource allocation strategy:
 *   - Device data buffers (A, B, C, Out): allocated ONCE, reused
 *   - ACLBLAS alpha/beta device scalars: allocated ONCE, reused
 *   - ACLNN workspace: allocated ONCE, reused
 *   - ACLNN tensors/scalars/executors: created per iteration (API requirement)
 *
 * Parameters: M=N=K=64, alpha=2.0, beta=2.0, FP32
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <chrono>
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
static const int M = 512;
static const int N = 512;
static const int K = 512;
static const float ALPHA = 2.0f;
static const float BETA = 2.0f;
static const int WARMUP_ITERS = 5;
static const int TEST_ITERS = 20;

// ---- Timing helpers ----
using Clock = std::chrono::high_resolution_clock;
using TimePoint = std::chrono::time_point<Clock>;

static double ElapsedMs(TimePoint start, TimePoint end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// ---- ACL error check macro ----
#define ACL_CHECK(call, msg)                                              \
    do {                                                                  \
        aclError ret = (call);                                            \
        if (ret != ACL_SUCCESS) {                                         \
            std::cerr << "[ACL ERROR] " << msg << ": " << ret             \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return 1;                                                     \
        }                                                                 \
    } while (0)

// ---- Section 1: CPU Golden Reference ----
static void CpuCompute(const float* A_h, const float* B_h,
                       const float* C_h, float* C_out) {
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

// ---- Section 2: Prepare OM ----
static bool PrepareGemmOM() {
    const char* jsonPath = "/tmp/aclblas_perf_gemm_json/gemm_perf.json";
    const char* omDir = "/tmp/aclblas_perf_gemm_om";

    std::system("mkdir -p /tmp/aclblas_perf_gemm_json");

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

    std::stringstream cmd;
    cmd << "rm -rf " << omDir << " && mkdir -p " << omDir;
    std::system(cmd.str().c_str());

    std::stringstream atcCmd;
    atcCmd << "atc --singleop=" << jsonPath
           << " --soc_version=Ascend910B3"
           << " --op_select_implmode=high_precision"
           << " --precision_mode=must_keep_origin_dtype"
           << " --output=" << omDir << " 2>&1";
    int atcRet = std::system(atcCmd.str().c_str());
    if (atcRet != 0) {
        std::cerr << "  [OM] ATC compilation failed: " << atcRet << std::endl;
        return false;
    }

    aclError setDirRet = aclopSetModelDir(omDir);
    if (setDirRet != ACL_SUCCESS) {
        std::cerr << "  [OM] aclopSetModelDir failed: " << setDirRet << std::endl;
        return false;
    }
    return true;
}

// ---- ACLNN helper: one full iteration (create tensors -> GetWS -> Execute -> cleanup) ----
static bool AclnnOneIter(aclrtStream stream, void* dA, void* dB, void* dC, void* dOut,
                         void* workspace) {
    int64_t shapeA[2] = {M, K};
    int64_t shapeB[2] = {K, N};
    int64_t shapeOut[2] = {M, N};
    int64_t strideA[2] = {K, 1};
    int64_t strideB[2] = {N, 1};
    int64_t strideOut[2] = {N, 1};

    aclTensor* tA = aclCreateTensor(shapeA, 2, ACL_FLOAT, strideA, 0, ACL_FORMAT_ND, shapeA, 2, dA);
    aclTensor* tB = aclCreateTensor(shapeB, 2, ACL_FLOAT, strideB, 0, ACL_FORMAT_ND, shapeB, 2, dB);
    aclTensor* tC = aclCreateTensor(shapeOut, 2, ACL_FLOAT, strideOut, 0, ACL_FORMAT_ND, shapeOut, 2, dC);
    aclTensor* tO = aclCreateTensor(shapeOut, 2, ACL_FLOAT, strideOut, 0, ACL_FORMAT_ND, shapeOut, 2, dOut);
    float aV = ALPHA, bV = BETA, oV = 1.0f;
    aclScalar* sA = aclCreateScalar(&aV, ACL_FLOAT);
    aclScalar* sB = aclCreateScalar(&bV, ACL_FLOAT);
    aclScalar* sO = aclCreateScalar(&oV, ACL_FLOAT);

    aclOpExecutor *e1 = nullptr, *e2 = nullptr, *e3 = nullptr, *e4 = nullptr;
    uint64_t w1 = 0, w2 = 0, w3 = 0, w4 = 0;

    aclnnStatus st;
    st = aclnnMatmulGetWorkspaceSize(tA, tB, tO, 0, &w1, &e1);
    if (st != OK) { std::cerr << "[ACLNN] matmul GetWS failed: " << st << std::endl; return false; }
    st = aclnnMulsGetWorkspaceSize(tO, sA, tO, &w2, &e2);
    if (st != OK) { std::cerr << "[ACLNN] muls(alpha) GetWS failed: " << st << std::endl; return false; }
    st = aclnnMulsGetWorkspaceSize(tC, sB, tC, &w3, &e3);
    if (st != OK) { std::cerr << "[ACLNN] muls(beta) GetWS failed: " << st << std::endl; return false; }
    st = aclnnAddGetWorkspaceSize(tO, tC, sO, tO, &w4, &e4);
    if (st != OK) { std::cerr << "[ACLNN] add GetWS failed: " << st << std::endl; return false; }

    st = aclnnMatmul(workspace, w1, e1, stream);
    if (st != OK) { std::cerr << "[ACLNN] matmul failed: " << st << std::endl; return false; }
    st = aclnnMuls(workspace, w2, e2, stream);
    if (st != OK) { std::cerr << "[ACLNN] muls(alpha) failed: " << st << std::endl; return false; }
    st = aclnnMuls(workspace, w3, e3, stream);
    if (st != OK) { std::cerr << "[ACLNN] muls(beta) failed: " << st << std::endl; return false; }
    st = aclnnAdd(workspace, w4, e4, stream);
    if (st != OK) { std::cerr << "[ACLNN] add failed: " << st << std::endl; return false; }

    aclDestroyAclOpExecutor(e1); aclDestroyAclOpExecutor(e2);
    aclDestroyAclOpExecutor(e3); aclDestroyAclOpExecutor(e4);
    aclDestroyTensor(tA); aclDestroyTensor(tB);
    aclDestroyTensor(tC); aclDestroyTensor(tO);
    aclDestroyScalar(sA); aclDestroyScalar(sB); aclDestroyScalar(sO);

    return true;
}

// ---- main() ----
int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "GEMM FP32 Performance Test" << std::endl;
    std::cout << "  M=" << M << " N=" << N << " K=" << K << std::endl;
    std::cout << "  alpha=" << ALPHA << " beta=" << BETA << std::endl;
    std::cout << "  Warmup: " << WARMUP_ITERS << " iters" << std::endl;
    std::cout << "  Test:   " << TEST_ITERS << " iters" << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. Initialize ACL
    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    // 2. Prepare OM for GEMM
    if (!PrepareGemmOM()) {
        std::cerr << "[FATAL] OM preparation failed" << std::endl;
        return 1;
    }
    std::cout << "[OM] Preparation done" << std::endl;

    // 3. Generate test data
    srand(42);
    std::vector<float> A_h(M * K);
    std::vector<float> B_h(K * N);
    std::vector<float> C_h(M * N);
    for (int i = 0; i < M * K; i++) A_h[i] = (rand() % 2001 - 1000) / 1000.0f;
    for (int i = 0; i < K * N; i++) B_h[i] = (rand() % 2001 - 1000) / 1000.0f;
    for (int i = 0; i < M * N; i++) C_h[i] = (rand() % 2001 - 1000) / 1000.0f;

    // 4. CPU golden reference
    std::vector<float> C_cpu(M * N);
    CpuCompute(A_h.data(), B_h.data(), C_h.data(), C_cpu.data());

    // 5. Allocate device memory (ONCE, reused across all iterations)
    size_t bytesAB = M * K * sizeof(float);
    size_t bytesMN = M * N * sizeof(float);
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dA, bytesAB, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc A");
    ACL_CHECK(aclrtMalloc(&dB, bytesAB, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc B");
    ACL_CHECK(aclrtMalloc(&dC, bytesMN, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc C");
    ACL_CHECK(aclrtMalloc(&dOut, bytesMN, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc Out");

    ACL_CHECK(aclrtMemcpy(dA, bytesAB, A_h.data(), bytesAB, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy A");
    ACL_CHECK(aclrtMemcpy(dB, bytesAB, B_h.data(), bytesAB, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy B");
    ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy C");

    // ========================================
    // CPU Performance Test
    // ========================================
    std::cout << "\n[CPU] Running CPU GEMM..." << std::endl;
    for (int i = 0; i < WARMUP_ITERS; i++)
        CpuCompute(A_h.data(), B_h.data(), C_h.data(), C_cpu.data());

    double cpu_total_ms = 0.0;
    for (int i = 0; i < TEST_ITERS; i++) {
        TimePoint t0 = Clock::now();
        CpuCompute(A_h.data(), B_h.data(), C_h.data(), C_cpu.data());
        cpu_total_ms += ElapsedMs(t0, Clock::now());
    }
    double cpu_avg_ms = cpu_total_ms / TEST_ITERS;

    // ========================================
    // ACLBLAS Performance Test
    // ========================================
    std::cout << "\n[ACLBLAS] Running ACLBLAS GEMM..." << std::endl;

    // Pre-allocate alpha/beta on device (ONCE, reused)
    float hAlpha = ALPHA, hBeta = BETA;
    void *dAlpha = nullptr, *dBeta = nullptr;
    ACL_CHECK(aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc alpha");
    ACL_CHECK(aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "copy alpha");
    ACL_CHECK(aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc beta");
    ACL_CHECK(aclrtMemcpy(dBeta, sizeof(float), &hBeta, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "copy beta");

    double blas_total_ms = 0.0, blas_kernel_ms = 0.0, blas_sync_ms = 0.0;

    // Warmup
    for (int i = 0; i < WARMUP_ITERS; i++) {
        ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
        aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                      M, N, K, dAlpha, dA, -1, ACL_FLOAT, dB, -1, ACL_FLOAT,
                      dBeta, dC, -1, ACL_FLOAT, ACL_COMPUTE_HIGH_PRECISION, stream);
        aclrtSynchronizeStream(stream);
    }

    // Test
    for (int i = 0; i < TEST_ITERS; i++) {
        ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");

        TimePoint t_start = Clock::now();
        aclError ret = aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                                     M, N, K, dAlpha, dA, -1, ACL_FLOAT, dB, -1, ACL_FLOAT,
                                     dBeta, dC, -1, ACL_FLOAT, ACL_COMPUTE_HIGH_PRECISION, stream);
        TimePoint t_kernel_end = Clock::now();
        ACL_CHECK(aclrtSynchronizeStream(stream), "sync stream");
        TimePoint t_end = Clock::now();

        if (ret != ACL_SUCCESS) {
            std::cerr << "[ACLBLAS] Iteration " << i << " failed: " << ret << std::endl;
            return 1;
        }
        blas_total_ms += ElapsedMs(t_start, t_end);
        blas_kernel_ms += ElapsedMs(t_start, t_kernel_end);
        blas_sync_ms += ElapsedMs(t_kernel_end, t_end);
    }

    // Verify ACLBLAS precision
    std::vector<float> C_blas_h(M * N);
    ACL_CHECK(aclrtMemcpy(C_blas_h.data(), bytesMN, dC, bytesMN, ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLBLAS result");
    float blas_max_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float err = std::fabs(C_blas_h[i] - C_cpu[i]);
        if (err > blas_max_err) blas_max_err = err;
    }
    bool blas_prec_ok = (blas_max_err <= 2e-2f);
    std::cout << "  [ACLBLAS] Precision: max_err=" << blas_max_err
              << " " << (blas_prec_ok ? "PASS" : "FAIL") << std::endl;

    double blas_avg_total_ms = blas_total_ms / TEST_ITERS;
    double blas_avg_kernel_ms = blas_kernel_ms / TEST_ITERS;
    double blas_avg_sync_ms = blas_sync_ms / TEST_ITERS;

    // ========================================
    // ACLNN Performance Test
    // ========================================
    std::cout << "\n[ACLNN] Running ACLNN composite GEMM..." << std::endl;

    // Probe workspace size (allocate once, reuse)
    uint64_t maxWs = 0;
    {
        int64_t sA_[2] = {M, K}, sB_[2] = {K, N}, sO_[2] = {M, N};
        int64_t stA_[2] = {K, 1}, stB_[2] = {N, 1}, stO_[2] = {N, 1};
        aclTensor* tA = aclCreateTensor(sA_, 2, ACL_FLOAT, stA_, 0, ACL_FORMAT_ND, sA_, 2, dA);
        aclTensor* tB = aclCreateTensor(sB_, 2, ACL_FLOAT, stB_, 0, ACL_FORMAT_ND, sB_, 2, dB);
        aclTensor* tC = aclCreateTensor(sO_, 2, ACL_FLOAT, stO_, 0, ACL_FORMAT_ND, sO_, 2, dC);
        aclTensor* tO = aclCreateTensor(sO_, 2, ACL_FLOAT, stO_, 0, ACL_FORMAT_ND, sO_, 2, dOut);
        float aV = ALPHA, bV = BETA, oV = 1.0f;
        aclScalar* sA = aclCreateScalar(&aV, ACL_FLOAT);
        aclScalar* sB = aclCreateScalar(&bV, ACL_FLOAT);
        aclScalar* sO = aclCreateScalar(&oV, ACL_FLOAT);

        aclOpExecutor *e1 = nullptr, *e2 = nullptr, *e3 = nullptr, *e4 = nullptr;
        uint64_t w1 = 0, w2 = 0, w3 = 0, w4 = 0;
        aclnnMatmulGetWorkspaceSize(tA, tB, tO, 0, &w1, &e1);
        aclnnMulsGetWorkspaceSize(tO, sA, tO, &w2, &e2);
        aclnnMulsGetWorkspaceSize(tC, sB, tC, &w3, &e3);
        aclnnAddGetWorkspaceSize(tO, tC, sO, tO, &w4, &e4);

        if (e1) aclDestroyAclOpExecutor(e1);
        if (e2) aclDestroyAclOpExecutor(e2);
        if (e3) aclDestroyAclOpExecutor(e3);
        if (e4) aclDestroyAclOpExecutor(e4);
        aclDestroyTensor(tA); aclDestroyTensor(tB);
        aclDestroyTensor(tC); aclDestroyTensor(tO);
        aclDestroyScalar(sA); aclDestroyScalar(sB); aclDestroyScalar(sO);

        maxWs = w1;
        if (w2 > maxWs) maxWs = w2;
        if (w3 > maxWs) maxWs = w3;
        if (w4 > maxWs) maxWs = w4;
    }

    void* nn_workspace = nullptr;
    uint64_t allocWs = (maxWs > 0) ? maxWs : 1;
    ACL_CHECK(aclrtMalloc(&nn_workspace, allocWs, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    std::cout << "  [ACLNN] Workspace: " << maxWs << " bytes (allocated once, reused)" << std::endl;

    double nn_total_ms = 0.0, nn_getws_ms = 0.0, nn_exec_ms = 0.0, nn_sync_ms = 0.0;
    double nn_matmul_ms = 0.0, nn_muls_alpha_ms = 0.0, nn_muls_beta_ms = 0.0, nn_add_ms = 0.0;

    // Warmup
    for (int i = 0; i < WARMUP_ITERS; i++) {
        ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
        ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "reset dOut");
        if (!AclnnOneIter(stream, dA, dB, dC, dOut, nn_workspace)) return 1;
        aclrtSynchronizeStream(stream);
    }

    // Test (with per-phase timing)
    for (int i = 0; i < TEST_ITERS; i++) {
        ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
        ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "reset dOut");

        TimePoint t_start = Clock::now();

        // Create tensors/scalars (required by ACLNN API each iteration)
        int64_t shapeA_[2] = {M, K}, shapeB_[2] = {K, N}, shapeOut_[2] = {M, N};
        int64_t strideA_[2] = {K, 1}, strideB_[2] = {N, 1}, strideOut_[2] = {N, 1};

        aclTensor* tA = aclCreateTensor(shapeA_, 2, ACL_FLOAT, strideA_, 0, ACL_FORMAT_ND, shapeA_, 2, dA);
        aclTensor* tB = aclCreateTensor(shapeB_, 2, ACL_FLOAT, strideB_, 0, ACL_FORMAT_ND, shapeB_, 2, dB);
        aclTensor* tC = aclCreateTensor(shapeOut_, 2, ACL_FLOAT, strideOut_, 0, ACL_FORMAT_ND, shapeOut_, 2, dC);
        aclTensor* tO = aclCreateTensor(shapeOut_, 2, ACL_FLOAT, strideOut_, 0, ACL_FORMAT_ND, shapeOut_, 2, dOut);
        float aV = ALPHA, bV = BETA, oV = 1.0f;
        aclScalar* sA = aclCreateScalar(&aV, ACL_FLOAT);
        aclScalar* sB = aclCreateScalar(&bV, ACL_FLOAT);
        aclScalar* sO = aclCreateScalar(&oV, ACL_FLOAT);

        // GetWorkspaceSize
        TimePoint t_getws_start = Clock::now();
        aclOpExecutor *e1 = nullptr, *e2 = nullptr, *e3 = nullptr, *e4 = nullptr;
        uint64_t w1 = 0, w2 = 0, w3 = 0, w4 = 0;

        aclnnStatus st;
        st = aclnnMatmulGetWorkspaceSize(tA, tB, tO, 0, &w1, &e1);
        if (st != OK) { std::cerr << "[ACLNN] matmul GetWS failed" << std::endl; return 1; }
        st = aclnnMulsGetWorkspaceSize(tO, sA, tO, &w2, &e2);
        if (st != OK) { std::cerr << "[ACLNN] muls(alpha) GetWS failed" << std::endl; return 1; }
        st = aclnnMulsGetWorkspaceSize(tC, sB, tC, &w3, &e3);
        if (st != OK) { std::cerr << "[ACLNN] muls(beta) GetWS failed" << std::endl; return 1; }
        st = aclnnAddGetWorkspaceSize(tO, tC, sO, tO, &w4, &e4);
        if (st != OK) { std::cerr << "[ACLNN] add GetWS failed" << std::endl; return 1; }
        TimePoint t_getws_end = Clock::now();

        // Execute kernels
        TimePoint t1 = Clock::now();
        st = aclnnMatmul(nn_workspace, w1, e1, stream);
        TimePoint t2 = Clock::now();
        if (st != OK) { std::cerr << "[ACLNN] matmul failed" << std::endl; return 1; }

        st = aclnnMuls(nn_workspace, w2, e2, stream);
        TimePoint t3 = Clock::now();
        if (st != OK) { std::cerr << "[ACLNN] muls(alpha) failed" << std::endl; return 1; }

        st = aclnnMuls(nn_workspace, w3, e3, stream);
        TimePoint t4 = Clock::now();
        if (st != OK) { std::cerr << "[ACLNN] muls(beta) failed" << std::endl; return 1; }

        st = aclnnAdd(nn_workspace, w4, e4, stream);
        TimePoint t5 = Clock::now();
        if (st != OK) { std::cerr << "[ACLNN] add failed" << std::endl; return 1; }

        // Cleanup per-iteration resources
        aclDestroyAclOpExecutor(e1); aclDestroyAclOpExecutor(e2);
        aclDestroyAclOpExecutor(e3); aclDestroyAclOpExecutor(e4);
        aclDestroyTensor(tA); aclDestroyTensor(tB);
        aclDestroyTensor(tC); aclDestroyTensor(tO);
        aclDestroyScalar(sA); aclDestroyScalar(sB); aclDestroyScalar(sO);

        TimePoint t_sync_start = Clock::now();
        ACL_CHECK(aclrtSynchronizeStream(stream), "sync stream");
        TimePoint t_end = Clock::now();

        nn_total_ms += ElapsedMs(t_start, t_end);
        nn_getws_ms += ElapsedMs(t_getws_start, t_getws_end);
        nn_matmul_ms += ElapsedMs(t1, t2);
        nn_muls_alpha_ms += ElapsedMs(t2, t3);
        nn_muls_beta_ms += ElapsedMs(t3, t4);
        nn_add_ms += ElapsedMs(t4, t5);
        nn_exec_ms += ElapsedMs(t1, t5);
        nn_sync_ms += ElapsedMs(t_sync_start, t_end);
    }

    // Verify ACLNN precision
    std::vector<float> C_nn_h(M * N);
    ACL_CHECK(aclrtMemcpy(C_nn_h.data(), bytesMN, dOut, bytesMN, ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLNN result");
    float nn_max_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float err = std::fabs(C_nn_h[i] - C_cpu[i]);
        if (err > nn_max_err) nn_max_err = err;
    }
    bool nn_prec_ok = (nn_max_err <= 2e-2f);
    std::cout << "  [ACLNN] Precision: max_err=" << nn_max_err
              << " " << (nn_prec_ok ? "PASS" : "FAIL") << std::endl;

    // ACLBLAS vs ACLNN consistency
    float blas_nn_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float err = std::fabs(C_blas_h[i] - C_nn_h[i]);
        if (err > blas_nn_err) blas_nn_err = err;
    }
    std::cout << "  [ACLBLAS vs ACLNN] max_err=" << blas_nn_err << std::endl;

    double nn_avg_total_ms = nn_total_ms / TEST_ITERS;
    double nn_avg_getws_ms = nn_getws_ms / TEST_ITERS;
    double nn_avg_exec_ms = nn_exec_ms / TEST_ITERS;
    double nn_avg_matmul_ms = nn_matmul_ms / TEST_ITERS;
    double nn_avg_muls_alpha_ms = nn_muls_alpha_ms / TEST_ITERS;
    double nn_avg_muls_beta_ms = nn_muls_beta_ms / TEST_ITERS;
    double nn_avg_add_ms = nn_add_ms / TEST_ITERS;
    double nn_avg_sync_ms = nn_sync_ms / TEST_ITERS;

    // ========================================
    // Results Summary
    // ========================================
    std::cout << "\n========================================" << std::endl;
    std::cout << "Precision Verification" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "  CPU vs ACLBLAS: max_err=" << blas_max_err
              << " " << (blas_prec_ok ? "PASS" : "FAIL") << std::endl;
    std::cout << "  CPU vs ACLNN:   max_err=" << nn_max_err
              << " " << (nn_prec_ok ? "PASS" : "FAIL") << std::endl;
    std::cout << "  ACLBLAS vs ACLNN: max_err=" << blas_nn_err << std::endl;

    if (!blas_prec_ok || !nn_prec_ok) {
        std::cout << "\n  *** Precision check FAILED, performance results are unreliable ***" << std::endl;
    }

    std::cout << "\n========================================" << std::endl;
    std::cout << "Performance Results (avg over " << TEST_ITERS << " iterations)" << std::endl;
    std::cout << "========================================" << std::endl;

    std::cout << "\n[1] CPU (FP32 GEMM)" << std::endl;
    std::cout << "    End-to-end: " << cpu_avg_ms << " ms" << std::endl;

    std::cout << "\n[2] ACLBLAS (aclblasGemmEx)" << std::endl;
    std::cout << "    End-to-end: " << blas_avg_total_ms << " ms" << std::endl;
    std::cout << "    Breakdown:" << std::endl;
    std::cout << "      Kernel:  " << blas_avg_kernel_ms << " ms" << std::endl;
    std::cout << "      Sync:    " << blas_avg_sync_ms << " ms" << std::endl;

    std::cout << "\n[3] ACLNN (Matmul + Muls + Add)" << std::endl;
    std::cout << "    End-to-end: " << nn_avg_total_ms << " ms" << std::endl;
    std::cout << "    Breakdown:" << std::endl;
    std::cout << "      GetWorkspaceSize: " << nn_avg_getws_ms << " ms" << std::endl;
    std::cout << "      Kernel total:     " << nn_avg_exec_ms << " ms" << std::endl;
    std::cout << "        Matmul:         " << nn_avg_matmul_ms << " ms" << std::endl;
    std::cout << "        Muls(alpha):    " << nn_avg_muls_alpha_ms << " ms" << std::endl;
    std::cout << "        Muls(beta):     " << nn_avg_muls_beta_ms << " ms" << std::endl;
    std::cout << "        Add:            " << nn_avg_add_ms << " ms" << std::endl;
    std::cout << "      Sync:             " << nn_avg_sync_ms << " ms" << std::endl;

    std::cout << "\n========================================" << std::endl;
    std::cout << "Comparison Summary" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "  CPU     : " << cpu_avg_ms << " ms" << std::endl;
    std::cout << "  ACLBLAS : " << blas_avg_total_ms << " ms  (vs CPU: " << blas_avg_total_ms / cpu_avg_ms << "x)" << std::endl;
    std::cout << "  ACLNN   : " << nn_avg_total_ms << " ms  (vs CPU: " << nn_avg_total_ms / cpu_avg_ms << "x)" << std::endl;
    std::cout << "  ACLNN/ACLBLAS: " << nn_avg_total_ms / blas_avg_total_ms << "x" << std::endl;
    std::cout << "========================================" << std::endl;

    // Cleanup
    aclrtFree(nn_workspace);
    aclrtFree(dAlpha);
    aclrtFree(dBeta);
    aclrtFree(dA);
    aclrtFree(dB);
    aclrtFree(dC);
    aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
