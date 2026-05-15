#include <iostream>
#include <cstring>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "acl/ops/acl_cblas.h"
#include "aclnn/acl_meta.h"
#include "aclnn/aclnn_base.h"

int main() {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) { std::cerr << "aclInit failed: " << ret << std::endl; return 1; }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtSetDevice failed: " << ret << std::endl; return 1; }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtCreateStream failed: " << ret << std::endl; return 1; }

    // Initialize ACLNN framework
    aclnnStatus nnRet = aclnnInit(nullptr);
    std::cout << "aclnnInit ret = " << nnRet << std::endl;

    int m = 64, n = 64, k = 64;
    size_t aSize = m * k * 2;
    size_t bSize = k * n * 2;
    size_t cSize = m * n * 2;

    void *dA, *dB, *dC;
    aclrtMalloc(&dA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB, bSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC, cSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(dA, aSize, 0, aSize);
    aclrtMemset(dB, bSize, 0, bSize);
    aclrtMemset(dC, cSize, 0, cSize);

    float alpha = 1.0f, beta = 0.0f;

    std::cout << "Test 1: aclblasGemmEx FP16 N/N/N" << std::endl;
    ret = aclblasGemmEx(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        m, n, k,
        &alpha, dA, k, ACL_FLOAT16,
        dB, n, ACL_FLOAT16,
        &beta, dC, n, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION,
        stream);
    std::cout << "  ret = " << ret << std::endl;

    // Try with different ld values
    std::cout << "Test 2: aclblasGemmEx FP16 N/N/N (lda=m*k)" << std::endl;
    ret = aclblasGemmEx(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        m, n, k,
        &alpha, dA, m*k, ACL_FLOAT16,
        dB, k*n, ACL_FLOAT16,
        &beta, dC, m*n, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION,
        stream);
    std::cout << "  ret = " << ret << std::endl;

    // Test with float instead of float16
    size_t aSizeF = m * k * 4;
    size_t bSizeF = k * n * 4;
    size_t cSizeF = m * n * 4;
    void *dAf, *dBf, *dCf;
    aclrtMalloc(&dAf, aSizeF, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dBf, bSizeF, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dCf, cSizeF, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(dAf, aSizeF, 0, aSizeF);
    aclrtMemset(dBf, bSizeF, 0, bSizeF);
    aclrtMemset(dCf, cSizeF, 0, cSizeF);

    std::cout << "Test 3: aclblasGemmEx FLOAT N/N/N" << std::endl;
    ret = aclblasGemmEx(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        m, n, k,
        &alpha, dAf, k, ACL_FLOAT,
        dBf, n, ACL_FLOAT,
        &beta, dCf, n, ACL_FLOAT,
        ACL_COMPUTE_HIGH_PRECISION,
        stream);
    std::cout << "  ret = " << ret << std::endl;

    aclrtFree(dA); aclrtFree(dB); aclrtFree(dC);
    aclrtFree(dAf); aclrtFree(dBf); aclrtFree(dCf);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclnnFinalize();
    aclFinalize();
    return 0;
}
