#include <iostream>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "acl/ops/acl_cblas.h"
#include "aclnn/aclnn_base.h"

int main() {
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    aclnnInit(nullptr);

    int m = 64, n = 64, k = 64;
    size_t aSize = m * k * 2, bSize = k * n * 2, cSize = m * n * 2;

    void *dA, *dB, *dC;
    aclrtMalloc(&dA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB, bSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC, cSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(dA, aSize, 0, aSize);
    aclrtMemset(dB, bSize, 0, bSize);
    aclrtMemset(dC, cSize, 0, cSize);

    float alpha = 1.0f, beta = 0.0f;

    // Test with lda=ldb=ldc=-1 (the only supported value)
    std::cout << "Test: aclblasGemmEx FP16 N/N/N (lda=ldb=ldc=-1)" << std::endl;
    aclError ret = aclblasGemmEx(
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        m, n, k,
        &alpha, dA, -1, ACL_FLOAT16,
        dB, -1, ACL_FLOAT16,
        &beta, dC, -1, ACL_FLOAT16,
        ACL_COMPUTE_HIGH_PRECISION,
        stream);
    std::cout << "  ret = " << ret << std::endl;

    aclrtSynchronizeStream(stream);

    aclrtFree(dA); aclrtFree(dB); aclrtFree(dC);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclnnFinalize();
    aclFinalize();
    return 0;
}
