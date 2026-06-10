#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"
#include "framework/test_context.h"

static aclTensor* Create2DTensor(const int64_t* shape, int64_t ndim,
                                  aclDataType dtype, void* devicePtr) {
    int64_t strides[2];
    strides[1] = 1;
    strides[0] = shape[1];
    return aclCreateTensor(shape, ndim, dtype, strides, 0,
                           ACL_FORMAT_ND, shape, ndim, devicePtr);
}

int main() {
    TestContext ctx;
    if (!ctx.Initialize()) { return 1; }
    aclrtStream stream = ctx.GetStream();

    // Test 1: Simple 2x3 * 3x2 matmul with known values
    // A = [[1,2,3],[4,5,6]] shape {2,3}
    // B = [[7,8],[9,10],[11,12]] shape {3,2}
    // C = A @ B = [[58,64],[139,154]] shape {2,2}
    std::cout << "=== Test 1: NN case ===" << std::endl;
    {
        float A[] = {1,2,3,4,5,6};  // 2x3
        float B[] = {7,8,9,10,11,12};  // 3x2
        float out[4] = {0};
        float cpu[4] = {58,64,139,154};

        void* dA = nullptr, *dB = nullptr, *dOut = nullptr;
        aclrtMalloc(&dA, sizeof(A), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dB, sizeof(B), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dOut, sizeof(out), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpy(dA, sizeof(A), A, sizeof(A), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dB, sizeof(B), B, sizeof(B), ACL_MEMCPY_HOST_TO_DEVICE);

        int64_t sA[] = {2,3}, sB[] = {3,2}, sOut[] = {2,2};
        aclTensor* tA = Create2DTensor(sA, 2, ACL_FLOAT, dA);
        aclTensor* tB = Create2DTensor(sB, 2, ACL_FLOAT, dB);
        aclTensor* tOut = Create2DTensor(sOut, 2, ACL_FLOAT, dOut);

        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        aclnnStatus st = aclnnMatmulGetWorkspaceSize(tA, tB, tOut, 0, &ws, &exec);
        std::cout << "GetWorkspaceSize: status=" << st << " exec=" << (exec ? "OK" : "NULL") << " ws=" << ws << std::endl;

        void* workspace = nullptr;
        if (ws > 0) aclrtMalloc(&workspace, ws, ACL_MEM_MALLOC_HUGE_FIRST);
        st = aclnnMatmul(workspace, ws, exec, stream);
        std::cout << "Matmul: status=" << st << std::endl;
        if (workspace) aclrtFree(workspace);
        aclDestroyAclOpExecutor(exec);
        aclrtSynchronizeStream(stream);

        aclrtMemcpy(out, sizeof(out), dOut, sizeof(out), ACL_MEMCPY_DEVICE_TO_HOST);
        std::cout << "Result: ";
        for (int i = 0; i < 4; i++) std::cout << out[i] << " ";
        std::cout << std::endl;
        std::cout << "Expected: ";
        for (int i = 0; i < 4; i++) std::cout << cpu[i] << " ";
        std::cout << std::endl;

        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tOut);
        aclrtFree(dA); aclrtFree(dB); aclrtFree(dOut);
    }

    // Test 2: Transpose A (3x2) * B (3x2) -> result {2,2}
    // A^T = [[1,4],[2,5],[3,6]] shape {3,2}
    // B = [[7,8],[9,10],[11,12]] shape {3,2}
    // A^T @ B = [[7*1+9*4+11*6,...]] -> compute manually:
    // [1,4] dot [7,9] = 7+36=43, [1,4] dot [8,10] = 8+40=48
    // [2,5] dot [7,9] = 14+45=59, [2,5] dot [8,10] = 16+50=66
    // [3,6] dot [7,9] = 21+54=75, [3,6] dot [8,10] = 24+60=84
    // So A^T @ B = [[43,48],[59,66],[75,84]] shape {3,2}
    std::cout << "=== Test 2: transA=T, pre-transposed data ===" << std::endl;
    {
        // Pre-transpose A: from {2,3} to {3,2}
        // A original = [[1,2,3],[4,5,6]]
        // A transposed = [[1,4],[2,5],[3,6]]
        float A_T[] = {1,4,2,5,3,6};  // 3x2 (pre-transposed)
        float B[] = {7,8,9,10,11,12};  // 3x2
        float out[4] = {0};  // Wait, result is 3x2 = 6 elements!
        float cpu[6] = {43,48,59,66,75,84};

        void* dA = nullptr, *dB = nullptr, *dOut = nullptr;
        aclrtMalloc(&dA, sizeof(A_T), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dB, sizeof(B), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&dOut, sizeof(cpu), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpy(dA, sizeof(A_T), A_T, sizeof(A_T), ACL_MEMCPY_HOST_TO_DEVICE);
        aclrtMemcpy(dB, sizeof(B), B, sizeof(B), ACL_MEMCPY_HOST_TO_DEVICE);

        int64_t sA[] = {3,2}, sB[] = {3,2}, sOut[] = {3,2};
        aclTensor* tA = Create2DTensor(sA, 2, ACL_FLOAT, dA);
        aclTensor* tB = Create2DTensor(sB, 2, ACL_FLOAT, dB);
        aclTensor* tOut = Create2DTensor(sOut, 2, ACL_FLOAT, dOut);

        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        aclnnStatus st = aclnnMatmulGetWorkspaceSize(tA, tB, tOut, 0, &ws, &exec);
        std::cout << "GetWorkspaceSize: status=" << st << " exec=" << (exec ? "OK" : "NULL") << " ws=" << ws << std::endl;

        void* workspace = nullptr;
        if (ws > 0) aclrtMalloc(&workspace, ws, ACL_MEM_MALLOC_HUGE_FIRST);
        st = aclnnMatmul(workspace, ws, exec, stream);
        std::cout << "Matmul: status=" << st << std::endl;
        if (workspace) aclrtFree(workspace);
        aclDestroyAclOpExecutor(exec);
        aclrtSynchronizeStream(stream);

        float result[6];
        aclrtMemcpy(result, sizeof(result), dOut, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST);
        std::cout << "Result: ";
        for (int i = 0; i < 6; i++) std::cout << result[i] << " ";
        std::cout << std::endl;
        std::cout << "Expected: ";
        for (int i = 0; i < 6; i++) std::cout << cpu[i] << " ";
        std::cout << std::endl;

        aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tOut);
        aclrtFree(dA); aclrtFree(dB); aclrtFree(dOut);
    }

    ctx.Cleanup();
    return 0;
}
