/**
 * @file test_gemm_perf.cpp
 * @brief GEMM FP32 performance test: CPU vs ACLBLAS vs ACLNN
 *
 * Measures end-to-end latency and per-phase latency for three compute paths:
 *   1. CPU       - CPU FP32 GEMM (golden reference)
 *   2. ACLBLAS   - aclblasGemmEx (single op: C = alpha*A*B + beta*C)
 *   3. ACLNN     - aclnnMatmul + aclnnMuls + aclnnAdd (composite ops)
 *
 * Timing breakdown:
 *   - End-to-end: total time from start to result copy back
 *   - Per-phase:  individual kernel execution times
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
static const int M = 64;
static const int N = 64;
static const int K = 64;
static const float ALPHA = 2.0f;
static const float BETA = 2.0f;
static const bool TRANS_A = false;
static const bool TRANS_B = false;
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
            return false;                                                 \
        }                                                                 \
    } while (0)

#define ACLNN_CHECK(call, msg)                                            \
    do {                                                                  \
        aclnnStatus st = (call);                                          \
        if (st != OK) {                                                   \
            std::cerr << "[ACLNN ERROR] " << msg << ": " << st            \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return false;                                                 \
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

// ---- Section 2: ACLBLAS via JSON -> ATC -> OM -> aclopExecuteV2 ----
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

// ACLBLAS compute with timing
struct AclblasTimings {
    double total_ms;      // End-to-end
    double h2d_ms;        // Host to device copy (alpha/beta)
    double kernel_ms;     // aclblasGemmEx execution
    double sync_ms;       // Stream synchronize
};

static bool AclblasCompute(aclrtStream stream, void* dA, void* dB, void* dC,
                           AclblasTimings* timing) {
    TimePoint t_start, t_h2d_start, t_h2d_end, t_kernel_start, t_kernel_end, t_sync_end;

    t_start = Clock::now();

    float hAlpha = ALPHA;
    float hBeta = BETA;
    void* dAlpha = nullptr, *dBeta = nullptr;

    t_h2d_start = Clock::now();
    ACL_CHECK(aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc alpha");
    ACL_CHECK(aclrtMemcpy(dAlpha, sizeof(float), &hAlpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "copy alpha");
    ACL_CHECK(aclrtMalloc(&dBeta, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc beta");
    ACL_CHECK(aclrtMemcpy(dBeta, sizeof(float), &hBeta, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE), "copy beta");
    t_h2d_end = Clock::now();

    t_kernel_start = Clock::now();
    aclError ret = aclblasGemmEx(
        TRANS_A ? ACL_TRANS_T : ACL_TRANS_N,
        TRANS_B ? ACL_TRANS_T : ACL_TRANS_N,
        ACL_TRANS_N,
        M, N, K,
        dAlpha, dA, -1, ACL_FLOAT,
        dB, -1, ACL_FLOAT,
        dBeta, dC, -1, ACL_FLOAT,
        ACL_COMPUTE_HIGH_PRECISION, stream);
    t_kernel_end = Clock::now();

    aclrtFree(dAlpha);
    aclrtFree(dBeta);

    if (ret != ACL_SUCCESS) {
        std::cerr << "  [ACLBLAS] aclblasGemmEx FAILED: " << ret << std::endl;
        return false;
    }

    ACL_CHECK(aclrtSynchronizeStream(stream), "sync stream");
    t_sync_end = Clock::now();

    timing->h2d_ms = ElapsedMs(t_h2d_start, t_h2d_end);
    timing->kernel_ms = ElapsedMs(t_kernel_start, t_kernel_end);
    timing->sync_ms = ElapsedMs(t_kernel_end, t_sync_end);
    timing->total_ms = ElapsedMs(t_start, t_sync_end);

    return true;
}

// ---- Section 3: ACLNN composite compute with timing ----
struct AclnnTimings {
    double total_ms;
    double getws_ms;      // GetWorkspaceSize for all ops
    double malloc_ws_ms;  // Malloc workspace
    double matmul_ms;
    double muls_alpha_ms;
    double muls_beta_ms;
    double add_ms;
    double sync_ms;
};

static bool AclnnCompute(aclrtStream stream, void* dA, void* dB, void* dC, void* dOut,
                         AclnnTimings* timing) {
    TimePoint t_start, t_getws_start, t_getws_end, t_malloc_start, t_malloc_end;
    TimePoint t_matmul_start, t_matmul_end;
    TimePoint t_muls_alpha_start, t_muls_alpha_end;
    TimePoint t_muls_beta_start, t_muls_beta_end;
    TimePoint t_add_start, t_add_end, t_sync_end;

    t_start = Clock::now();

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

        // Phase 1: GetWorkspaceSize
        t_getws_start = Clock::now();
        aclnnStatus st;
        st = aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &wsMatmul, &execMatmul);
        if (st != OK || !execMatmul) { std::cerr << "[ACLNN] matmul GetWS failed: " << st << std::endl; break; }

        st = aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorOut, &wsMulsAlpha, &execMulsAlpha);
        if (st != OK || !execMulsAlpha) { std::cerr << "[ACLNN] muls(alpha) GetWS failed: " << st << std::endl; break; }

        st = aclnnMulsGetWorkspaceSize(tensorC, sBeta, tensorC, &wsMulsBeta, &execMulsBeta);
        if (st != OK || !execMulsBeta) { std::cerr << "[ACLNN] muls(beta) GetWS failed: " << st << std::endl; break; }

        st = aclnnAddGetWorkspaceSize(tensorOut, tensorC, sOne, tensorOut, &wsAdd, &execAdd);
        if (st != OK || !execAdd) { std::cerr << "[ACLNN] add GetWS failed: " << st << std::endl; break; }
        t_getws_end = Clock::now();

        // Phase 2: Malloc workspace
        t_malloc_start = Clock::now();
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
        }
        t_malloc_end = Clock::now();

        // Phase 3: Execute kernels
        t_matmul_start = Clock::now();
        st = aclnnMatmul(workspace, wsMatmul, execMatmul, stream);
        t_matmul_end = Clock::now();
        if (st != OK) { std::cerr << "[ACLNN] matmul failed: " << st << std::endl; break; }

        t_muls_alpha_start = Clock::now();
        st = aclnnMuls(workspace, wsMulsAlpha, execMulsAlpha, stream);
        t_muls_alpha_end = Clock::now();
        if (st != OK) { std::cerr << "[ACLNN] muls(alpha) failed: " << st << std::endl; break; }

        t_muls_beta_start = Clock::now();
        st = aclnnMuls(workspace, wsMulsBeta, execMulsBeta, stream);
        t_muls_beta_end = Clock::now();
        if (st != OK) { std::cerr << "[ACLNN] muls(beta) failed: " << st << std::endl; break; }

        t_add_start = Clock::now();
        st = aclnnAdd(workspace, wsAdd, execAdd, stream);
        t_add_end = Clock::now();
        if (st != OK) { std::cerr << "[ACLNN] add failed: " << st << std::endl; break; }

        ACL_CHECK(aclrtSynchronizeStream(stream), "sync stream");
        t_sync_end = Clock::now();

        // Fill timings
        timing->getws_ms = ElapsedMs(t_getws_start, t_getws_end);
        timing->malloc_ws_ms = ElapsedMs(t_malloc_start, t_malloc_end);
        timing->matmul_ms = ElapsedMs(t_matmul_start, t_matmul_end);
        timing->muls_alpha_ms = ElapsedMs(t_muls_alpha_start, t_muls_alpha_end);
        timing->muls_beta_ms = ElapsedMs(t_muls_beta_start, t_muls_beta_end);
        timing->add_ms = ElapsedMs(t_add_start, t_add_end);
        timing->sync_ms = ElapsedMs(t_add_end, t_sync_end);
        timing->total_ms = ElapsedMs(t_start, t_sync_end);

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
    bool omOk = PrepareGemmOM();
    if (!omOk) {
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

    // 4. Allocate device memory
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
    std::vector<float> C_cpu(M * N);

    // Warmup
    for (int i = 0; i < WARMUP_ITERS; i++) {
        CpuCompute(A_h.data(), B_h.data(), C_h.data(), C_cpu.data());
    }

    // Test
    double cpu_total_ms = 0.0;
    TimePoint cpu_start, cpu_end;
    for (int i = 0; i < TEST_ITERS; i++) {
        cpu_start = Clock::now();
        CpuCompute(A_h.data(), B_h.data(), C_h.data(), C_cpu.data());
        cpu_end = Clock::now();
        cpu_total_ms += ElapsedMs(cpu_start, cpu_end);
    }
    double cpu_avg_ms = cpu_total_ms / TEST_ITERS;

    // ========================================
    // ACLBLAS Performance Test
    // ========================================
    std::cout << "\n[ACLBLAS] Running ACLBLAS GEMM..." << std::endl;
    AclblasTimings blas_timing;
    double blas_total_ms = 0.0, blas_h2d_ms = 0.0, blas_kernel_ms = 0.0, blas_sync_ms = 0.0;

    // Warmup
    for (int i = 0; i < WARMUP_ITERS; i++) {
        ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
        AclblasCompute(stream, dA, dB, dC, &blas_timing);
    }

    // Test
    for (int i = 0; i < TEST_ITERS; i++) {
        ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
        bool ok = AclblasCompute(stream, dA, dB, dC, &blas_timing);
        if (!ok) {
            std::cerr << "[ACLBLAS] Iteration " << i << " failed" << std::endl;
            return 1;
        }
        blas_total_ms += blas_timing.total_ms;
        blas_h2d_ms += blas_timing.h2d_ms;
        blas_kernel_ms += blas_timing.kernel_ms;
        blas_sync_ms += blas_timing.sync_ms;
    }

    // Verify ACLBLAS precision (last iteration result)
    std::vector<float> C_blas_h(M * N);
    ACL_CHECK(aclrtMemcpy(C_blas_h.data(), bytesMN, dC, bytesMN, ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLBLAS result");
    float blas_max_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float err = std::fabs(C_blas_h[i] - C_cpu[i]);
        if (err > blas_max_err) blas_max_err = err;
    }
    bool blas_prec_ok = (blas_max_err <= 2e-2f);
    std::cout << "  [ACLBLAS] Precision check: max_err=" << blas_max_err
              << " " << (blas_prec_ok ? "PASS" : "FAIL") << std::endl;

    double blas_avg_total_ms = blas_total_ms / TEST_ITERS;
    double blas_avg_h2d_ms = blas_h2d_ms / TEST_ITERS;
    double blas_avg_kernel_ms = blas_kernel_ms / TEST_ITERS;
    double blas_avg_sync_ms = blas_sync_ms / TEST_ITERS;

    // ========================================
    // ACLNN Performance Test
    // ========================================
    std::cout << "\n[ACLNN] Running ACLNN composite GEMM..." << std::endl;
    AclnnTimings nn_timing;
    double nn_total_ms = 0.0, nn_getws_ms = 0.0, nn_malloc_ws_ms = 0.0;
    double nn_matmul_ms = 0.0, nn_muls_alpha_ms = 0.0, nn_muls_beta_ms = 0.0, nn_add_ms = 0.0, nn_sync_ms = 0.0;

    // Warmup
    for (int i = 0; i < WARMUP_ITERS; i++) {
        ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
        ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "reset dOut");
        AclnnCompute(stream, dA, dB, dC, dOut, &nn_timing);
    }

    // Test
    for (int i = 0; i < TEST_ITERS; i++) {
        ACL_CHECK(aclrtMemcpy(dC, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "reset dC");
        ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "reset dOut");
        bool ok = AclnnCompute(stream, dA, dB, dC, dOut, &nn_timing);
        if (!ok) {
            std::cerr << "[ACLNN] Iteration " << i << " failed" << std::endl;
            return 1;
        }
        nn_total_ms += nn_timing.total_ms;
        nn_getws_ms += nn_timing.getws_ms;
        nn_malloc_ws_ms += nn_timing.malloc_ws_ms;
        nn_matmul_ms += nn_timing.matmul_ms;
        nn_muls_alpha_ms += nn_timing.muls_alpha_ms;
        nn_muls_beta_ms += nn_timing.muls_beta_ms;
        nn_add_ms += nn_timing.add_ms;
        nn_sync_ms += nn_timing.sync_ms;
    }

    // Verify ACLNN precision (last iteration result)
    std::vector<float> C_nn_h(M * N);
    ACL_CHECK(aclrtMemcpy(C_nn_h.data(), bytesMN, dOut, bytesMN, ACL_MEMCPY_DEVICE_TO_HOST), "copy ACLNN result");
    float nn_max_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float err = std::fabs(C_nn_h[i] - C_cpu[i]);
        if (err > nn_max_err) nn_max_err = err;
    }
    bool nn_prec_ok = (nn_max_err <= 2e-2f);
    std::cout << "  [ACLNN] Precision check: max_err=" << nn_max_err
              << " " << (nn_prec_ok ? "PASS" : "FAIL") << std::endl;

    // Verify ACLBLAS vs ACLNN consistency
    float blas_nn_max_err = 0.0f;
    for (int i = 0; i < M * N; i++) {
        float err = std::fabs(C_blas_h[i] - C_nn_h[i]);
        if (err > blas_nn_max_err) blas_nn_max_err = err;
    }
    std::cout << "  [ACLBLAS vs ACLNN] max_err=" << blas_nn_max_err << std::endl;

    double nn_avg_total_ms = nn_total_ms / TEST_ITERS;
    double nn_avg_getws_ms = nn_getws_ms / TEST_ITERS;
    double nn_avg_malloc_ws_ms = nn_malloc_ws_ms / TEST_ITERS;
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
    std::cout << "  ACLBLAS vs ACLNN: max_err=" << blas_nn_max_err << std::endl;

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
    std::cout << "      H2D (alpha/beta): " << blas_avg_h2d_ms << " ms" << std::endl;
    std::cout << "      Kernel:           " << blas_avg_kernel_ms << " ms" << std::endl;
    std::cout << "      Sync:             " << blas_avg_sync_ms << " ms" << std::endl;

    std::cout << "\n[3] ACLNN (Matmul + Muls + Add)" << std::endl;
    std::cout << "    End-to-end: " << nn_avg_total_ms << " ms" << std::endl;
    std::cout << "    Breakdown:" << std::endl;
    std::cout << "      GetWorkspaceSize: " << nn_avg_getws_ms << " ms" << std::endl;
    std::cout << "      Malloc workspace: " << nn_avg_malloc_ws_ms << " ms" << std::endl;
    std::cout << "      Matmul kernel:    " << nn_avg_matmul_ms << " ms" << std::endl;
    std::cout << "      Muls(alpha):      " << nn_avg_muls_alpha_ms << " ms" << std::endl;
    std::cout << "      Muls(beta):       " << nn_avg_muls_beta_ms << " ms" << std::endl;
    std::cout << "      Add:              " << nn_avg_add_ms << " ms" << std::endl;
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
    aclrtFree(dA);
    aclrtFree(dB);
    aclrtFree(dC);
    aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
