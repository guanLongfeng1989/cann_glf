#include <iostream>
#include <cstring>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "acl/ops/acl_cblas.h"

int main() {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) { std::cerr << "aclInit failed: " << ret << std::endl; return 1; }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtSetDevice failed: " << ret << std::endl; return 1; }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtCreateStream failed: " << ret << std::endl; return 1; }

    // Test 1: Simple FP16 GEMM Ex
    int m = 64, n = 64, k = 64;
    size_t aSize = m * k * 2;  // FP16 = 2 bytes
    size_t bSize = k * n * 2;
    size_t cSize = m * n * 2;

    void *dA, *dB, *dC;
    ret = aclrtMalloc(&dA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc A failed: " << ret << std::endl; return 1; }
    ret = aclrtMalloc(&dB, bSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc B failed: " << ret << std::endl; return 1; }
    ret = aclrtMalloc(&dC, cSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc C failed: " << ret << std::endl; return 1; }

    // Fill with zeros on device
    ret = aclrtMemset(dA, aSize, 0, aSize);
    ret = aclrtMemset(dB, bSize, 0, bSize);
    ret = aclrtMemset(dC, cSize, 0, cSize);

    // Test alpha/beta as float
    float alpha = 1.0f, beta = 0.0f;

    std::cout << "Test 1: aclblasGemmEx FP16 N/N/N" << std::endl;
    ret = aclblasGemmEx(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        m, n, k,
        &alpha, dA, -1, ACL_FLOAT16,
        dB, -1, ACL_FLOAT16,
        &beta, dC, -1, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION,
        stream);
    std::cout << "  aclblasGemmEx ret = " << ret << std::endl;

    // Test 2: aclblasGemmEx with transC = ACL_TRANS_NZ
    std::cout << "Test 2: aclblasGemmEx FP16 N/N/NZ" << std::endl;
    ret = aclblasGemmEx(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_NZ,
        m, n, k,
        &alpha, dA, -1, ACL_FLOAT16,
        dB, -1, ACL_FLOAT16,
        &beta, dC, -1, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION,
        stream);
    std::cout << "  aclblasGemmEx ret = " << ret << std::endl;

    // Test 3: aclblasHgemv
    std::cout << "Test 3: aclblasHgemv FP16 N" << std::endl;
    int mv_m = 64, mv_n = 64;
    aclFloat16 mv_alpha, mv_beta;
    mv_alpha = aclFloatToFloat16(1.0f);
    mv_beta = aclFloatToFloat16(0.0f);

    size_t aSizeMV = mv_m * mv_n * 2;
    size_t xSize = mv_n * 2;
    size_t ySize = mv_m * 2;

    void *dAMV, *dX, *dY;
    aclrtMalloc(&dAMV, aSizeMV, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dY, ySize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(dAMV, aSizeMV, 0, aSizeMV);
    aclrtMemset(dX, xSize, 0, xSize);
    aclrtMemset(dY, ySize, 0, ySize);

    ret = aclblasHgemv(ACL_TRANS_N, mv_m, mv_n,
                       &mv_alpha, (const aclFloat16*)dAMV, -1,
                       (const aclFloat16*)dX, -1,
                       &mv_beta, (aclFloat16*)dY, -1,
                       ACL_COMPUTE_HIGH_PRECISION, stream);
    std::cout << "  aclblasHgemv ret = " << ret << std::endl;

    // Test 4: aclblasCreateHandleForGemmEx
    std::cout << "Test 4: aclblasCreateHandleForGemmEx" << std::endl;
    aclopHandle *handle = nullptr;
    ret = aclblasCreateHandleForGemmEx(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        m, n, k,
        ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION, &handle);
    std::cout << "  aclblasCreateHandleForGemmEx ret = " << ret << ", handle=" << handle << std::endl;

    // Cleanup
    aclrtFree(dA); aclrtFree(dB); aclrtFree(dC);
    aclrtFree(dAMV); aclrtFree(dX); aclrtFree(dY);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    std::cout << "All tests done." << std::endl;
    return 0;
}
