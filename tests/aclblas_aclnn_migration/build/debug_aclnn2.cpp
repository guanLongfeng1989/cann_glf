#include <iostream>
#include <cstring>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_gemm.h"

int main() {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) { std::cerr << "aclInit failed: " << ret << std::endl; return 1; }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtSetDevice failed: " << ret << std::endl; return 1; }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtCreateStream failed: " << ret << std::endl; return 1; }

    int m = 64, n = 64, k = 64;

    void *dA, *dB, *dC;
    size_t size = m * k * 2;
    ret = aclrtMalloc(&dA, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc A failed: " << ret << std::endl; return 1; }
    ret = aclrtMalloc(&dB, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc B failed: " << ret << std::endl; return 1; }
    ret = aclrtMalloc(&dC, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc C failed: " << ret << std::endl; return 1; }
    ret = aclrtMemset(dA, size, 0, size);
    ret = aclrtMemset(dB, size, 0, size);
    ret = aclrtMemset(dC, size, 0, size);

    std::cout << "Test ACLNN GEMM with proper workspace:" << std::endl;

    int64_t shapeA[2] = {m, k};
    int64_t shapeB[2] = {k, n};
    int64_t shapeC[2] = {m, n};

    aclTensor* tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT16,
                                          nullptr, 0, ACL_FORMAT_ND,
                                          shapeA, 2, dA);
    aclTensor* tensorB = aclCreateTensor(shapeB, 2, ACL_FLOAT16,
                                          nullptr, 0, ACL_FORMAT_ND,
                                          shapeB, 2, dB);
    aclTensor* tensorC = aclCreateTensor(shapeC, 2, ACL_FLOAT16,
                                          nullptr, 0, ACL_FORMAT_ND,
                                          shapeC, 2, dC);

    float alpha = 1.0f, beta = 0.0f;
    int64_t transA = 0, transB = 0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnGemmGetWorkspaceSize(
        tensorA, tensorB, tensorC,
        alpha, beta,
        transA, transB,
        tensorC,
        -1,
        &workspaceSize, &executor);
    std::cout << "  aclnnGemmGetWorkspaceSize: status=" << status << ", workspaceSize=" << workspaceSize << ", executor=" << executor << std::endl;

    if (status == 0 && executor != nullptr) {
        void* workspace = nullptr;
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            std::cout << "  aclrtMalloc workspace: ret=" << ret << ", ptr=" << workspace << std::endl;
        }

        status = aclnnGemm(workspace, workspaceSize, executor, stream);
        std::cout << "  aclnnGemm: status=" << status << std::endl;

        ret = aclrtSynchronizeStream(stream);
        std::cout << "  aclrtSynchronizeStream: ret=" << ret << std::endl;

        if (workspace) aclrtFree(workspace);
        aclDestroyAclOpExecutor(executor);
    }

    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorC);

    aclrtFree(dA); aclrtFree(dB); aclrtFree(dC);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
