#include <iostream>
#include <cstring>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_add.h"

int main() {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) { std::cerr << "aclInit failed: " << ret << std::endl; return 1; }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtSetDevice failed: " << ret << std::endl; return 1; }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtCreateStream failed: " << ret << std::endl; return 1; }

    int n = 64;
    void *dA, *dB, *dOut;
    size_t size = n * 4;  // float
    ret = aclrtMalloc(&dA, size, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMalloc(&dB, size, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMalloc(&dOut, size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(dA, size, 0, size);
    aclrtMemset(dB, size, 0, size);
    aclrtMemset(dOut, size, 0, size);

    std::cout << "Test ACLNN Add with aclScalar:" << std::endl;

    int64_t shape[1] = {n};
    int64_t stride[1] = {1};

    aclTensor* tensorA = aclCreateTensor(shape, 1, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 1, dA);
    aclTensor* tensorB = aclCreateTensor(shape, 1, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 1, dB);
    aclTensor* tensorOut = aclCreateTensor(shape, 1, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, shape, 1, dOut);

    std::cout << "  tensors: A=" << tensorA << " B=" << tensorB << " out=" << tensorOut << std::endl;

    // Create scalar alpha = 1.0
    float alphaVal = 1.0f;
    aclScalar* alpha = aclCreateScalar(&alphaVal, ACL_FLOAT);
    std::cout << "  alpha scalar=" << alpha << std::endl;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclnnStatus status = aclnnAddGetWorkspaceSize(tensorA, tensorB, alpha, tensorOut,
        &workspaceSize, &executor);
    std::cout << "  AddGetWorkspaceSize: status=" << status << ", ws=" << workspaceSize << ", exec=" << executor << std::endl;

    if (status == 0 && executor != nullptr) {
        void* workspace = nullptr;
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            std::cout << "  workspace: ret=" << ret << ", size=" << workspaceSize << std::endl;
        }
        status = aclnnAdd(workspace, workspaceSize, executor, stream);
        std::cout << "  aclnnAdd: status=" << status << std::endl;
        ret = aclrtSynchronizeStream(stream);
        std::cout << "  sync: ret=" << ret << std::endl;
        if (workspace) aclrtFree(workspace);
        aclDestroyAclOpExecutor(executor);
    }

    aclDestroyScalar(alpha);
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorOut);
    aclrtFree(dA); aclrtFree(dB); aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
