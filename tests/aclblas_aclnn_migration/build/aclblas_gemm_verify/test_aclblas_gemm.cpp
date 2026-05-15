/**
 * Standalone ACLBLAS GEMM 64x64 FP16 precision verification
 * Full ACLBLAS workflow: JSON -> ATC -> OM -> aclopSetModelDir -> aclopExecuteV2
 */
#include <iostream>
#include <cmath>
#include <cstdint>
#include <vector>
#include <cstring>
#include "acl/acl.h"
#include "acl/acl_op.h"
#include "acl/ops/acl_cblas.h"

// FP16 helpers using CANN APIs
static unsigned short f32_to_f16(float f) { return aclFloatToFloat16(f); }
static float f16_to_f32(unsigned short h) { return aclFloat16ToFloat(h); }

// CPU reference GEMM
static void cpuGemm(int m, int n, int k, float alpha, const float* A, const float* B, float beta, float* C) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int p = 0; p < k; p++) sum += A[i * k + p] * B[p * n + j];
            C[i * n + j] = alpha * sum + beta * C[i * n + j];
        }
}

int main() {
    const int M = 16, N = 16, K = 16;
    const int MK = M * K, NK = N * K, MN = M * N;

    // 1. Generate deterministic FP16 test data (values in [-1, 1])
    std::vector<unsigned short> A_h(MK), B_h(NK);
    std::vector<float> A_f32(MK), B_f32(NK);
    srand(12345);
    for (int i = 0; i < MK; i++) {
        float v = (rand() % 2001 - 1000) / 1000.0f;
        A_f32[i] = v;
        A_h[i] = f32_to_f16(v);
    }
    for (int i = 0; i < NK; i++) {
        float v = (rand() % 2001 - 1000) / 1000.0f;
        B_f32[i] = v;
        B_h[i] = f32_to_f16(v);
    }

    // CPU reference
    std::vector<float> C_cpu(MN, 0.0f);
    cpuGemm(M, N, K, 1.0f, A_f32.data(), B_f32.data(), 0.0f, C_cpu.data());

    // Print CPU reference values
    std::cout << "CPU reference C (first 16 elements):" << std::endl;
    for (int i = 0; i < MN; i++) {
        std::cout << C_cpu[i] << " ";
        if ((i + 1) % N == 0) std::cout << std::endl;
    }
    float cpu_min = C_cpu[0], cpu_max = C_cpu[0];
    for (int i = 1; i < MN; i++) {
        if (C_cpu[i] < cpu_min) cpu_min = C_cpu[i];
        if (C_cpu[i] > cpu_max) cpu_max = C_cpu[i];
    }
    std::cout << "CPU C range: [" << cpu_min << ", " << cpu_max << "]" << std::endl;

    std::cout << "=== ACLBLAS GEMM Verification ===" << std::endl;

    // Enable verbose logging
    setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", 1);
    setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", 1);

    // 2. Initialize device
    aclInit(nullptr);
    aclrtSetDevice(0);

    // 3. Load OM model directory
    const char* omDir = "../op_models";
    aclError ret = aclopSetModelDir(omDir);
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclopSetModelDir FAILED: " << ret << std::endl;
        aclrtResetDevice(0);
        return 1;
    }
    std::cout << "aclopSetModelDir: OK" << std::endl;

    // 4. Allocate device memory
    size_t bytes_ab = MK * 2, bytes_c = MN * 2;
    void *dA = nullptr, *dB = nullptr, *dC = nullptr;
    aclrtMalloc(&dA, bytes_ab, ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMalloc(&dB, bytes_ab, ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMalloc(&dC, bytes_c, ACL_MEM_MALLOC_NORMAL_ONLY);

    aclrtMemcpy(dA, bytes_ab, A_h.data(), bytes_ab, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dB, bytes_ab, B_h.data(), bytes_ab, ACL_MEMCPY_HOST_TO_DEVICE);

    // Allocate device memory for alpha/beta (ACLBLAS expects DEVICE pointers)
    float h_alpha = 1.0f, h_beta = 0.0f;
    void *dAlpha = nullptr, *dBeta = nullptr;
    aclrtMalloc(&dAlpha, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMalloc(&dBeta,  sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMemcpy(dAlpha, sizeof(float), &h_alpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dBeta,  sizeof(float), &h_beta,  sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);

    // FP16 alpha/beta for aclblasHgemm (also device pointers)
    unsigned short h_alpha_f16 = f32_to_f16(1.0f);
    unsigned short h_beta_f16 = f32_to_f16(0.0f);
    void *dAlphaF16 = nullptr, *dBetaF16 = nullptr;
    aclrtMalloc(&dAlphaF16, 2, ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMalloc(&dBetaF16,  2, ACL_MEM_MALLOC_NORMAL_ONLY);
    aclrtMemcpy(dAlphaF16, 2, &h_alpha_f16, 2, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dBetaF16,  2, &h_beta_f16,  2, ACL_MEMCPY_HOST_TO_DEVICE);

    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    // ============================================================
    // Method 1: aclblasGemmEx
    // ============================================================
    std::cout << "\n--- Method 1: aclblasGemmEx ---" << std::endl;
    std::vector<unsigned short> C_blas(MN, 0);
    aclrtMemcpy(dC, bytes_c, C_blas.data(), bytes_c, ACL_MEMCPY_HOST_TO_DEVICE);

    // ACLBLAS FP16 path expects FP16 device pointers for alpha/beta
    // (aclblasHgemm internally calls aclblasGemmEx with FP16 alpha/beta)
    aclError status = aclblasGemmEx(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        M, N, K,
        dAlphaF16, dA, -1, ACL_FLOAT16,
                   dB, -1, ACL_FLOAT16,
        dBetaF16,  dC, -1, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION, stream);
    aclrtSynchronizeStream(stream);

    std::cout << "aclblasGemmEx returned: " << status << std::endl;
    aclrtMemcpy(C_blas.data(), bytes_c, dC, bytes_c, ACL_MEMCPY_DEVICE_TO_HOST);

    int blas_nz = 0;
    for (int i = 0; i < MN; i++) if (C_blas[i] != 0) blas_nz++;
    std::cout << "Non-zero: " << blas_nz << "/" << MN << std::endl;

    float blas_max_err = 0, blas_mean_err = 0;
    for (int i = 0; i < MN; i++) {
        float v = f16_to_f32(C_blas[i]);
        float e = std::fabs(v - C_cpu[i]);
        if (e > blas_max_err) blas_max_err = e;
        blas_mean_err += e;
    }
    blas_mean_err /= MN;
    std::cout << "Max error vs CPU: " << blas_max_err << std::endl;

    // ============================================================
    // Method 1.5: aclblasHgemm
    // ============================================================
    std::cout << "\n--- Method 1.5: aclblasHgemm ---" << std::endl;
    std::vector<unsigned short> C_hgemm(MN, 0);
    aclrtMemcpy(dC, bytes_c, C_hgemm.data(), bytes_c, ACL_MEMCPY_HOST_TO_DEVICE);

    aclError status_hgemm = aclblasHgemm(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        M, N, K,
        (const aclFloat16*)dAlphaF16, (const aclFloat16*)dA, -1,
        (const aclFloat16*)dB, -1,
        (aclFloat16*)dBetaF16, (aclFloat16*)dC, -1,
        ACL_COMPUTE_HIGH_PRECISION, stream);
    aclrtSynchronizeStream(stream);

    std::cout << "aclblasHgemm returned: " << status_hgemm << std::endl;
    aclrtMemcpy(C_hgemm.data(), bytes_c, dC, bytes_c, ACL_MEMCPY_DEVICE_TO_HOST);

    int hgemm_nz = 0;
    for (int i = 0; i < MN; i++) if (C_hgemm[i] != 0) hgemm_nz++;
    std::cout << "Non-zero: " << hgemm_nz << "/" << MN << std::endl;

    float hgemm_max_err = 0, hgemm_mean_err = 0;
    for (int i = 0; i < MN; i++) {
        float v = f16_to_f32(C_hgemm[i]);
        float e = std::fabs(v - C_cpu[i]);
        if (e > hgemm_max_err) hgemm_max_err = e;
        hgemm_mean_err += e;
    }
    hgemm_mean_err /= MN;
    std::cout << "Max error vs CPU: " << hgemm_max_err << std::endl;

    // ============================================================
    // Method 2: aclopExecuteV2 with aclopAttr
    // ============================================================
    std::cout << "\n--- Method 2: aclopExecuteV2 ---" << std::endl;
    std::vector<unsigned short> C_op(MN, 0);
    aclrtMemcpy(dC, bytes_c, C_op.data(), bytes_c, ACL_MEMCPY_HOST_TO_DEVICE);

    // Create tensor descriptions
    int64_t shapeA[2] = {M, K}, shapeB[2] = {K, N}, shapeC[2] = {M, N};
    aclTensorDesc* descA = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeA, ACL_FORMAT_ND);
    aclTensorDesc* descB = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeB, ACL_FORMAT_ND);
    aclTensorDesc* descC = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeC, ACL_FORMAT_ND);
    // Scalar alpha/beta (FP16, device address)
    aclTensorDesc* descAlpha = aclCreateTensorDesc(ACL_FLOAT16, 0, nullptr, ACL_FORMAT_ND);
    aclTensorDesc* descBeta = aclCreateTensorDesc(ACL_FLOAT16, 0, nullptr, ACL_FORMAT_ND);

    // Data buffers
    aclDataBuffer* bufA = aclCreateDataBuffer(dA, bytes_ab);
    aclDataBuffer* bufB = aclCreateDataBuffer(dB, bytes_ab);
    aclDataBuffer* bufC = aclCreateDataBuffer(dC, bytes_c);
    aclDataBuffer* bufAlpha = aclCreateDataBuffer(dAlphaF16, 2);
    aclDataBuffer* bufBeta = aclCreateDataBuffer(dBetaF16, 2);

    // Input/Output arrays for aclopExecuteV2
    // GEMM inputs: A, B, C, alpha, beta (order must match JSON)
    aclTensorDesc* inputDescs[5] = {descA, descB, descC, descAlpha, descBeta};
    aclDataBuffer* inputs[5] = {bufA, bufB, bufC, bufAlpha, bufBeta};
    aclTensorDesc* outputDescs[1] = {descC};
    aclDataBuffer* outputs[1] = {bufC};

    // Create attribute
    aclopAttr* attr = aclopCreateAttr();
    aclopSetAttrBool(attr, "transpose_a", 0);
    aclopSetAttrBool(attr, "transpose_b", 0);

    std::cout << "Calling aclopExecuteV2..." << std::endl;
    ret = aclopExecuteV2("GEMM", 5, inputDescs, inputs, 1, outputDescs, outputs, attr, stream);
    std::cout << "aclopExecuteV2 returned: " << ret << std::endl;
    aclrtSynchronizeStream(stream);

    aclrtMemcpy(C_op.data(), bytes_c, dC, bytes_c, ACL_MEMCPY_DEVICE_TO_HOST);

    int op_nz = 0;
    for (int i = 0; i < MN; i++) if (C_op[i] != 0) op_nz++;
    std::cout << "Non-zero: " << op_nz << "/" << MN << std::endl;

    float op_max_err = 0, op_mean_err = 0;
    for (int i = 0; i < MN; i++) {
        float v = f16_to_f32(C_op[i]);
        float e = std::fabs(v - C_cpu[i]);
        if (e > op_max_err) op_max_err = e;
        op_mean_err += e;
    }
    op_mean_err /= MN;
    std::cout << "Max error vs CPU: " << op_max_err << std::endl;

    // ============================================================
    // Summary
    // ============================================================
    std::cout << "\n=== Summary ===" << std::endl;
    std::cout << "aclblasGemmEx: nz=" << blas_nz << "/" << MN
              << " max_err=" << blas_max_err << std::endl;
    std::cout << "aclblasHgemm:  nz=" << hgemm_nz << "/" << MN
              << " max_err=" << hgemm_max_err << std::endl;
    std::cout << "aclopExecuteV2:  nz=" << op_nz << "/" << MN
              << " max_err=" << op_max_err << std::endl;

    bool all_fail = (blas_nz == 0 && hgemm_nz == 0 && op_nz == 0);
    if (all_fail) {
        std::cout << "FAIL: All ACLBLAS paths return all zeros on 910B3" << std::endl;
    } else if (blas_nz > 0 && blas_max_err < 1.0f) {
        std::cout << "PASS: ACLBLAS GEMM correct" << std::endl;
    } else {
        std::cout << "FAIL: ACLBLAS GEMM has large errors" << std::endl;
    }

    // Cleanup
    aclopDestroyAttr(attr);
    aclDestroyDataBuffer(bufA); aclDestroyDataBuffer(bufB);
    aclDestroyDataBuffer(bufC); aclDestroyDataBuffer(bufAlpha);
    aclDestroyDataBuffer(bufBeta);
    aclDestroyTensorDesc(descA); aclDestroyTensorDesc(descB);
    aclDestroyTensorDesc(descC); aclDestroyTensorDesc(descAlpha);
    aclDestroyTensorDesc(descBeta);
    aclrtDestroyStream(stream);
    aclrtFree(dA); aclrtFree(dB); aclrtFree(dC);
    aclrtFree(dAlpha); aclrtFree(dBeta);
    aclrtFree(dAlphaF16); aclrtFree(dBetaF16);
    aclrtResetDevice(0);
    return 0;
}
