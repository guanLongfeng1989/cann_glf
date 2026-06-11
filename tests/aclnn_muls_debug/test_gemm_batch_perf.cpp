/**
 * @file test_gemm_batch_perf.cpp
 * @brief Batch GEMM FP32 performance test: ACLBLAS vs ACLNN
 *
 * Measures total time for N consecutive GEMM calls (batch inference scenario).
 * Tests batch=1,10,50,100 to observe how ACLNN/ACLBLAS ratio changes
 * as the number of repeated calls increases.
 *
 * Formula: C = alpha*A*B + beta*C (FP32, M=N=K=512)
 * ACLBLAS: single op per call
 * ACLNN:   Matmul + Muls(alpha) + Muls(beta) + Add per call (4 GetWS + 4 Execute)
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
static const int WARMUP_ITERS = 3;
static const int TEST_ITERS = 5;
static const int BATCH_SIZES[] = {1, 10, 50, 100};
static const int NUM_BATCH_SIZES = 4;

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

// ---- CPU Golden Reference ----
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

// ---- Prepare OM ----
static bool PrepareGemmOM() {
    const char* jsonPath = "/tmp/aclblas_batch_perf_gemm_json/gemm_batch.json";
    const char* omDir = "/tmp/aclblas_batch_perf_gemm_om";

    std::system("mkdir -p /tmp/aclblas_batch_perf_gemm_json");

    std::ofstream ofs(jsonPath);
    if (!ofs.is_open()) {
        std::cerr << "[ACLBLAS] Failed to write JSON" << std::endl;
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

// ---- ACLNN single GEMM call ----
static bool AclnnOneCall(aclrtStream stream, void* dA, void* dB, void* dC, void* dOut,
                          void* workspace) {
    int64_t shapeA[2] = {M, K}, shapeB[2] = {K, N}, shapeOut[2] = {M, N};
    int64_t strideA[2] = {K, 1}, strideB[2] = {N, 1}, strideOut[2] = {N, 1};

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
    if (st != OK) { std::cerr << "[ACLNN] matmul GetWS failed" << std::endl; return false; }
    st = aclnnMulsGetWorkspaceSize(tO, sA, tO, &w2, &e2);
    if (st != OK) { std::cerr << "[ACLNN] muls(alpha) GetWS failed" << std::endl; return false; }
    st = aclnnMulsGetWorkspaceSize(tC, sB, tC, &w3, &e3);
    if (st != OK) { std::cerr << "[ACLNN] muls(beta) GetWS failed" << std::endl; return false; }
    st = aclnnAddGetWorkspaceSize(tO, tC, sO, tO, &w4, &e4);
    if (st != OK) { std::cerr << "[ACLNN] add GetWS failed" << std::endl; return false; }

    st = aclnnMatmul(workspace, w1, e1, stream);
    if (st != OK) { std::cerr << "[ACLNN] matmul failed" << std::endl; return false; }
    st = aclnnMuls(workspace, w2, e2, stream);
    if (st != OK) { std::cerr << "[ACLNN] muls(alpha) failed" << std::endl; return false; }
    st = aclnnMuls(workspace, w3, e3, stream);
    if (st != OK) { std::cerr << "[ACLNN] muls(beta) failed" << std::endl; return false; }
    st = aclnnAdd(workspace, w4, e4, stream);
    if (st != OK) { std::cerr << "[ACLNN] add failed" << std::endl; return false; }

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
    std::cout << "Batch GEMM FP32 Performance Test" << std::endl;
    std::cout << "  M=" << M << " N=" << N << " K=" << K << std::endl;
    std::cout << "  alpha=" << ALPHA << " beta=" << BETA << std::endl;
    std::cout << "  Warmup: " << WARMUP_ITERS << " iters" << std::endl;
    std::cout << "  Test:   " << TEST_ITERS << " iters" << std::endl;
    std::cout << "  Batch sizes: ";
    for (int i = 0; i < NUM_BATCH_SIZES; i++) std::cout << BATCH_SIZES[i] << " ";
    std::cout << std::endl;
    std::cout << "========================================" << std::endl;

    // 1. Initialize ACL
    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    // 2. Prepare OM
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

    // 4. CPU golden
    std::vector<float> C_cpu(M * N);
    CpuCompute(A_h.data(), B_h.data(), C_h.data(), C_cpu.data());

    // 5. Allocate device memory (ONCE, reused)
    size_t bytesAB = M * K * sizeof(float);
    size_t bytesMN = M * N * sizeof(float);
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dA, bytesAB, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc A");
    ACL_CHECK(aclrtMalloc(&dB, bytesAB, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc B");
    ACL_CHECK(aclrtMalloc(&dC, bytesMN, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc C");
    ACL_CHECK(aclrtMalloc(&dOut, bytesMN, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc Out");

    ACL_CHECK(aclrtMemcpy(dA, bytesAB, A_h.data(), bytesAB, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy A");
    ACL_CHECK(aclrtMemcpy(dB, bytesAB, B_h.data(), bytesAB, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy B");

    // Pre-allocate alpha/beta on device (for ACLBLAS)
    float hAlpha = ALPHA, hBeta = BETA;
    void *dAlpha = nullptr, *dBeta = nullptr;
    ACL_CHECK(aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc alpha");
    ACL_CHECK(aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "copy alpha");
    ACL_CHECK(aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc beta");
    ACL_CHECK(aclrtMemcpy(dBeta, sizeof(float), &hBeta, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "copy beta");

    // Pre-allocate ACLNN workspace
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

    // ========================================
    // Run batch tests for each batch size
    // ========================================
    std::cout << "\n========================================" << std::endl;
    std::cout << "Batch Performance (M=N=K=" << M << ", FP32)" << std::endl;
    std::cout << "========================================" << std::endl;

    for (int bi = 0; bi < NUM_BATCH_SIZES; bi++) {
        int batchSize = BATCH_SIZES[bi];

        // --- ACLBLAS batch ---
        // Warmup
        for (int t = 0; t < WARMUP_ITERS; t++) {
            ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
            for (int b = 0; b < batchSize; b++) {
                aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                              M, N, K, dAlpha, dA, -1, ACL_FLOAT, dB, -1, ACL_FLOAT,
                              dBeta, dC, -1, ACL_FLOAT, ACL_COMPUTE_HIGH_PRECISION, stream);
            }
            aclrtSynchronizeStream(stream);
        }

        // Test
        double blas_total_ms = 0.0;
        for (int t = 0; t < TEST_ITERS; t++) {
            ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");

            TimePoint t0 = Clock::now();
            for (int b = 0; b < batchSize; b++) {
                aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                              M, N, K, dAlpha, dA, -1, ACL_FLOAT, dB, -1, ACL_FLOAT,
                              dBeta, dC, -1, ACL_FLOAT, ACL_COMPUTE_HIGH_PRECISION, stream);
            }
            aclrtSynchronizeStream(stream);
            TimePoint t1 = Clock::now();
            blas_total_ms += ElapsedMs(t0, t1);
        }

        // --- ACLNN batch ---
        // Warmup
        for (int t = 0; t < WARMUP_ITERS; t++) {
            ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
            ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "reset dOut");
            for (int b = 0; b < batchSize; b++) {
                if (!AclnnOneCall(stream, dA, dB, dC, dOut, nn_workspace)) return 1;
            }
            aclrtSynchronizeStream(stream);
        }

        // Test
        double nn_total_ms = 0.0;
        for (int t = 0; t < TEST_ITERS; t++) {
            ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
            ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "reset dOut");

            TimePoint t0 = Clock::now();
            for (int b = 0; b < batchSize; b++) {
                if (!AclnnOneCall(stream, dA, dB, dC, dOut, nn_workspace)) return 1;
            }
            aclrtSynchronizeStream(stream);
            TimePoint t1 = Clock::now();
            nn_total_ms += ElapsedMs(t0, t1);
        }

        double blas_avg = blas_total_ms / TEST_ITERS;
        double nn_avg = nn_total_ms / TEST_ITERS;
        double ratio = nn_avg / blas_avg;

        printf("  Batch=%-4d  ACLBLAS=%8.3f ms (%6.3f ms/call)  "
               "ACLNN=%8.3f ms (%6.3f ms/call)  ratio=%.2fx\n",
               batchSize, blas_avg, blas_avg / batchSize,
               nn_avg, nn_avg / batchSize, ratio);
    }

    // ========================================
    // Precision check (last batch=100 result)
    // ========================================
    // Run one final batch=1 for precision verification
    ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
    aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                  M, N, K, dAlpha, dA, -1, ACL_FLOAT, dB, -1, ACL_FLOAT,
                  dBeta, dC, -1, ACL_FLOAT, ACL_COMPUTE_HIGH_PRECISION, stream);
    aclrtSynchronizeStream(stream);

    std::vector<float> C_blas_h(M * N);
    ACL_CHECK(aclrtMemcpy(C_blas_h.data(), bytesMN, dC, bytesMN, ACL_MEMCPY_DEVICE_TO_HOST), "copy blas");

    ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
    ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "reset dOut");
    AclnnOneCall(stream, dA, dB, dC, dOut, nn_workspace);
    aclrtSynchronizeStream(stream);

    std::vector<float> C_nn_h(M * N);
    ACL_CHECK(aclrtMemcpy(C_nn_h.data(), bytesMN, dOut, bytesMN, ACL_MEMCPY_DEVICE_TO_HOST), "copy nn");

    float blas_err = 0, nn_err = 0, blas_nn_err = 0;
    for (int i = 0; i < M * N; i++) {
        float e1 = std::fabs(C_blas_h[i] - C_cpu[i]); if (e1 > blas_err) blas_err = e1;
        float e2 = std::fabs(C_nn_h[i] - C_cpu[i]);   if (e2 > nn_err) nn_err = e2;
        float e3 = std::fabs(C_blas_h[i] - C_nn_h[i]); if (e3 > blas_nn_err) blas_nn_err = e3;
    }

    std::cout << "\n========================================" << std::endl;
    std::cout << "Precision Verification" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "  CPU vs ACLBLAS: max_err=" << blas_err << (blas_err <= 2e-2f ? " PASS" : " FAIL") << std::endl;
    std::cout << "  CPU vs ACLNN:   max_err=" << nn_err << (nn_err <= 2e-2f ? " PASS" : " FAIL") << std::endl;
    std::cout << "  ACLBLAS vs ACLNN: max_err=" << blas_nn_err << std::endl;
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
