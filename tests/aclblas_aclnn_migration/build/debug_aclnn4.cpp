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

    void *dA, *dB, *dC, *dOut;
    size_t sizeAB = m * k * 2;
    size_t sizeC = m * n * 2;
    ret = aclrtMalloc(&dA, sizeAB, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMalloc(&dB, sizeAB, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMalloc(&dC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMalloc(&dOut, sizeC, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(dA, sizeAB, 0, sizeAB);
    aclrtMemset(dB, sizeAB, 0, sizeAB);
    aclrtMemset(dC, sizeC, 0, sizeC);
    aclrtMemset(dOut, sizeC, 0, sizeC);

    std::cout << "Test ACLNN GEMM with explicit strides:" << std::endl;

    int64_t shapeA[2] = {m, k};
    int64_t shapeB[2] = {k, n};
    int64_t shapeC[2] = {m, n};
    // Row-major strides
    int64_t strideA[2] = {k, 1};  // [m, k] -> stride [k, 1]
    int64_t strideB[2] = {n, 1};  // [k, n] -> stride [n, 1]
    int64_t strideC[2] = {n, 1};  // [m, n] -> stride [n, 1]

    aclTensor* tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT16, strideA, 0, ACL_FORMAT_ND, shapeA, 2, dA);
    aclTensor* tensorB = aclCreateTensor(shapeB, 2, ACL_FLOAT16, strideB, 0, ACL_FORMAT_ND, shapeB, 2, dB);
    aclTensor* tensorC = aclCreateTensor(shapeC, 2, ACL_FLOAT16, strideC, 0, ACL_FORMAT_ND, shapeC, 2, dC);
    aclTensor* tensorOut = aclCreateTensor(shapeC, 2, ACL_FLOAT16, strideC, 0, ACL_FORMAT_ND, shapeC, 2, dOut);

    std::cout << "  tensorA=" << tensorA << " tensorB=" << tensorB << " tensorC=" << tensorC << " tensorOut=" << tensorOut << std::endl;

    float alpha = 1.0f, beta = 0.0f;
    int64_t transA = 0, transB = 0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnGemmGetWorkspaceSize(
        tensorA, tensorB, tensorC,
        alpha, beta,
        transA, transB,
        tensorOut,
        -1,
        &workspaceSize, &executor);
    std::cout << "  status=" << status << ", workspaceSize=" << workspaceSize << ", executor=" << executor << std::endl;

    // Also test with cubeMathType=0 instead of -1
    if (status != 0) {
        std::cout << "\nTrying cubeMathType=0:" << std::endl;
        status = aclnnGemmGetWorkspaceSize(
            tensorA, tensorB, tensorC,
            alpha, beta,
            transA, transB,
            tensorOut,
            0,
            &workspaceSize, &executor);
        std::cout << "  status=" << status << ", workspaceSize=" << workspaceSize << ", executor=" << executor << std::endl;
    }

    if (status == 0 && executor != nullptr) {
        void* workspace = nullptr;
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            std::cout << "  workspace alloc: ret=" << ret << ", ptr=" << workspace << std::endl;
        }
        status = aclnnGemm(workspace, workspaceSize, executor, stream);
        std::cout << "  aclnnGemm: status=" << status << std::endl;
        ret = aclrtSynchronizeStream(stream);
        std::cout << "  sync: ret=" << ret << std::endl;
        if (workspace) aclrtFree(workspace);
        aclDestroyAclOpExecutor(executor);
    }

    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorC);
    aclDestroyTensor(tensorOut);
    aclrtFree(dA); aclrtFree(dB); aclrtFree(dC); aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
