#include <iostream>
#include <cstring>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_matmul.h"

int main() {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) { std::cerr << "aclInit failed: " << ret << std::endl; return 1; }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtSetDevice failed: " << ret << std::endl; return 1; }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtCreateStream failed: " << ret << std::endl; return 1; }

    int m = 64, n = 64, k = 64;

    void *dA, *dB, *dOut;
    size_t sizeAB = m * k * 2;
    size_t sizeOut = m * n * 2;
    ret = aclrtMalloc(&dA, sizeAB, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMalloc(&dB, sizeAB, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMalloc(&dOut, sizeOut, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(dA, sizeAB, 0, sizeAB);
    aclrtMemset(dB, sizeAB, 0, sizeAB);
    aclrtMemset(dOut, sizeOut, 0, sizeOut);

    std::cout << "Test ACLNN MatMul:" << std::endl;

    int64_t shapeA[2] = {m, k};
    int64_t shapeB[2] = {k, n};
    int64_t shapeOut[2] = {m, n};
    int64_t strideA[2] = {k, 1};
    int64_t strideB[2] = {n, 1};
    int64_t strideOut[2] = {n, 1};

    aclTensor* tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT16, strideA, 0, ACL_FORMAT_ND, shapeA, 2, dA);
    aclTensor* tensorB = aclCreateTensor(shapeB, 2, ACL_FLOAT16, strideB, 0, ACL_FORMAT_ND, shapeB, 2, dB);
    aclTensor* tensorOut = aclCreateTensor(shapeOut, 2, ACL_FLOAT16, strideOut, 0, ACL_FORMAT_ND, shapeOut, 2, dOut);

    std::cout << "  tensors: A=" << tensorA << " B=" << tensorB << " out=" << tensorOut << std::endl;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnMatmulGetWorkspaceSize(
        tensorA, tensorB, tensorOut,
        -1,  // cubeMathType
        &workspaceSize, &executor);
    std::cout << "  MatmulGetWorkspaceSize: status=" << status << ", ws=" << workspaceSize << ", exec=" << executor << std::endl;

    if (status == 0 && executor != nullptr) {
        void* workspace = nullptr;
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            std::cout << "  workspace: ret=" << ret << ", ptr=" << workspace << std::endl;
        }
        status = aclnnMatmul(workspace, workspaceSize, executor, stream);
        std::cout << "  aclnnMatmul: status=" << status << std::endl;
        ret = aclrtSynchronizeStream(stream);
        std::cout << "  sync: ret=" << ret << std::endl;
        if (workspace) aclrtFree(workspace);
        aclDestroyAclOpExecutor(executor);
    }

    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorOut);
    aclrtFree(dA); aclrtFree(dB); aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
