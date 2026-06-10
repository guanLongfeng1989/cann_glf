/**
 * @file debug_aclnn_matmul.cpp
 * @brief Minimal standalone test to verify ACLNN matmul correctness
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_matmul.h"

#define ACL_CHECK(call, msg)                                              \
    do {                                                                  \
        aclError ret = (call);                                            \
        if (ret != ACL_SUCCESS) {                                         \
            std::cerr << "[ACL ERROR] " << msg << ": " << ret             \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return 1;                                                     \
        }                                                                 \
    } while (0)

#define ACLNN_CHECK(call, msg)                                            \
    do {                                                                  \
        aclnnStatus st = (call);                                          \
        if (st != OK) {                                                   \
            std::cerr << "[ACLNN ERROR] " << msg << ": " << st            \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return 1;                                                     \
        }                                                                 \
    } while (0)

static const int M = 4;
static const int N = 4;
static const int K = 4;

int main() {
    ACL_CHECK(aclInit(nullptr), "aclInit");
    ACL_CHECK(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream), "aclrtCreateStream");

    // Simple known input data
    // A = [[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,16]]
    // B = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]] (identity)
    // A @ B should = A
    std::vector<float> A_h(M * K);
    std::vector<float> B_h(K * N);
    for (int i = 0; i < M * K; i++) A_h[i] = (float)(i + 1);
    for (int i = 0; i < K * N; i++) B_h[i] = (i % N == i / N) ? 1.0f : 0.0f; // identity

    std::cout << "A (4x4):" << std::endl;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) std::cout << A_h[i * K + j] << " ";
        std::cout << std::endl;
    }

    std::cout << "B (4x4, identity):" << std::endl;
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) std::cout << B_h[i * N + j] << " ";
        std::cout << std::endl;
    }

    // CPU golden: A @ I = A
    std::cout << "CPU golden (A @ I = A):" << std::endl;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) std::cout << A_h[i * K + j] << " ";
        std::cout << std::endl;
    }

    // Device memory
    size_t bytesAK = M * K * sizeof(float);
    size_t bytesKN = K * N * sizeof(float);
    size_t bytesMN = M * N * sizeof(float);
    void *dA = nullptr, *dB = nullptr, *dOut = nullptr;
    ACL_CHECK(aclrtMalloc(&dA, bytesAK, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc A");
    ACL_CHECK(aclrtMalloc(&dB, bytesKN, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc B");
    ACL_CHECK(aclrtMalloc(&dOut, bytesMN, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc Out");

    ACL_CHECK(aclrtMemcpy(dA, bytesAK, A_h.data(), bytesAK, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy A");
    ACL_CHECK(aclrtMemcpy(dB, bytesKN, B_h.data(), bytesKN, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy B");
    ACL_CHECK(aclrtMemset(dOut, bytesMN, 0, bytesMN), "memset Out");

    // Create tensors
    int64_t shapeA[2] = {M, K};
    int64_t shapeB[2] = {K, N};
    int64_t shapeOut[2] = {M, N};

    aclTensor* tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT, nullptr, 0,
                                          ACL_FORMAT_ND, shapeA, 2, dA);
    aclTensor* tensorB = aclCreateTensor(shapeB, 2, ACL_FLOAT, nullptr, 0,
                                          ACL_FORMAT_ND, shapeB, 2, dB);
    aclTensor* tensorOut = aclCreateTensor(shapeOut, 2, ACL_FLOAT, nullptr, 0,
                                            ACL_FORMAT_ND, shapeOut, 2, dOut);

    if (!tensorA || !tensorB || !tensorOut) {
        std::cerr << "Failed to create tensors" << std::endl;
        return 1;
    }

    // Matmul
    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    void* workspace = nullptr;

    ACLNN_CHECK(aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &wsSize, &exec),
                "aclnnMatmulGetWorkspaceSize");
    std::cout << "matmul wsSize=" << wsSize << " exec=" << (void*)exec << std::endl;

    if (wsSize > 0) {
        ACL_CHECK(aclrtMalloc(&workspace, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace");
    }

    ACLNN_CHECK(aclnnMatmul(workspace, wsSize, exec, stream), "aclnnMatmul");
    ACL_CHECK(aclrtSynchronizeStream(stream), "sync");

    // Copy back
    std::vector<float> C_out(M * N, 0);
    ACL_CHECK(aclrtMemcpy(C_out.data(), bytesMN, dOut, bytesMN, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy result");

    std::cout << "ACLNN matmul result:" << std::endl;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) std::cout << C_out[i * N + j] << " ";
        std::cout << std::endl;
    }

    // Verify
    bool pass = true;
    float maxErr = 0;
    for (int i = 0; i < M * N; i++) {
        float err = std::fabs(C_out[i] - A_h[i]);
        if (err > maxErr) maxErr = err;
        if (err > 1e-5) pass = false;
    }
    std::cout << "Matmul " << (pass ? "PASS" : "FAIL") << " (max_err=" << maxErr << ")" << std::endl;

    // ---- Now test full GEMM: alpha*A*B + beta*C with alpha=2, beta=2 ----
    std::cout << "\n=== Full GEMM test: alpha=2, beta=2 ===" << std::endl;

    // C = [[1,1,1,1],[2,2,2,2],[3,3,3,3],[4,4,4,4]]
    std::vector<float> C_h(M * N);
    for (int i = 0; i < M * N; i++) C_h[i] = (float)(i / N + 1);

    std::cout << "C (4x4):" << std::endl;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) std::cout << C_h[i * N + j] << " ";
        std::cout << std::endl;
    }

    // CPU golden: 2*A*B + 2*C = 2*A + 2*C (since B=I)
    std::vector<float> golden(M * N);
    for (int i = 0; i < M * N; i++) {
        golden[i] = 2.0f * A_h[i] + 2.0f * C_h[i];
    }
    std::cout << "CPU golden (2*A + 2*C):" << std::endl;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) std::cout << golden[i * N + j] << " ";
        std::cout << std::endl;
    }

    // Reset device
    ACL_CHECK(aclrtMemcpy(dA, bytesAK, A_h.data(), bytesAK, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy A");
    ACL_CHECK(aclrtMemcpy(dB, bytesKN, B_h.data(), bytesKN, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy B");
    ACL_CHECK(aclrtMemcpy(dOut, bytesMN, C_h.data(), bytesMN, ACL_MEMCPY_HOST_TO_DEVICE), "memcpy C to dOut");

    // dM1, dM2 intermediate buffers
    void *dM1 = nullptr, *dM2 = nullptr;
    ACL_CHECK(aclrtMalloc(&dM1, bytesMN, ACL_MEM_MALLOC_HUGE_FIRST), "malloc M1");
    ACL_CHECK(aclrtMalloc(&dM2, bytesMN, ACL_MEM_MALLOC_HUGE_FIRST), "malloc M2");

    aclTensor* tA = aclCreateTensor(shapeA, 2, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);
    aclTensor* tB = aclCreateTensor(shapeB, 2, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shapeB, 2, dB);
    aclTensor* tC = aclCreateTensor(shapeOut, 2, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dOut);
    aclTensor* tOut = aclCreateTensor(shapeOut, 2, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dOut);
    aclTensor* tM1 = aclCreateTensor(shapeOut, 2, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dM1);
    aclTensor* tM2 = aclCreateTensor(shapeOut, 2, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dM2);

    float alphaVal = 2.0f, betaVal = 2.0f, oneVal = 1.0f;
    aclScalar* sAlpha = aclCreateScalar(&alphaVal, ACL_FLOAT);
    aclScalar* sBeta  = aclCreateScalar(&betaVal, ACL_FLOAT);
    aclScalar* sOne   = aclCreateScalar(&oneVal, ACL_FLOAT);

    aclOpExecutor *eMatmul = nullptr, *eMulsA = nullptr, *eMulsB = nullptr, *eAdd = nullptr;
    uint64_t wsMatmul = 0, wsMulsA = 0, wsMulsB = 0, wsAdd = 0;

    // Phase 1: GetWorkspaceSize for ALL ops
    std::cout << "Phase 1: GetWorkspaceSize..." << std::endl;
    ACLNN_CHECK(aclnnMatmulGetWorkspaceSize(tA, tB, tOut, 0, &wsMatmul, &eMatmul), "matmul ws");
    std::cout << "  matmul: ws=" << wsMatmul << std::endl;
    ACLNN_CHECK(aclnnMulsGetWorkspaceSize(tOut, sAlpha, tM1, &wsMulsA, &eMulsA), "muls(alpha) ws");
    std::cout << "  muls(alpha): ws=" << wsMulsA << std::endl;
    ACLNN_CHECK(aclnnMulsGetWorkspaceSize(tC, sBeta, tM2, &wsMulsB, &eMulsB), "muls(beta) ws");
    std::cout << "  muls(beta): ws=" << wsMulsB << std::endl;
    ACLNN_CHECK(aclnnAddGetWorkspaceSize(tM1, tM2, sOne, tOut, &wsAdd, &eAdd), "add ws");
    std::cout << "  add: ws=" << wsAdd << std::endl;

    // Phase 2: Execute
    uint64_t maxWs = wsMatmul;
    if (wsMulsA > maxWs) maxWs = wsMulsA;
    if (wsMulsB > maxWs) maxWs = wsMulsB;
    if (wsAdd > maxWs) maxWs = wsAdd;

    void* ws = nullptr;
    if (maxWs > 0) {
        ACL_CHECK(aclrtMalloc(&ws, maxWs, ACL_MEM_MALLOC_HUGE_FIRST), "malloc shared ws");
    }

    std::cout << "Phase 2: Execute..." << std::endl;
    ACLNN_CHECK(aclnnMatmul(ws, wsMatmul, eMatmul, stream), "matmul");
    ACLNN_CHECK(aclnnMuls(ws, wsMulsA, eMulsA, stream), "muls(alpha)");
    ACLNN_CHECK(aclnnMuls(ws, wsMulsB, eMulsB, stream), "muls(beta)");
    ACLNN_CHECK(aclnnAdd(ws, wsAdd, eAdd, stream), "add");
    ACL_CHECK(aclrtSynchronizeStream(stream), "sync");

    std::vector<float> gemmOut(M * N, 0);
    ACL_CHECK(aclrtMemcpy(gemmOut.data(), bytesMN, dOut, bytesMN, ACL_MEMCPY_DEVICE_TO_HOST), "memcpy gemm result");

    std::cout << "ACLNN GEMM result (2*A*B + 2*C):" << std::endl;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) std::cout << gemmOut[i * N + j] << " ";
        std::cout << std::endl;
    }

    bool gemmPass = true;
    float gemmMaxErr = 0;
    for (int i = 0; i < M * N; i++) {
        float err = std::fabs(gemmOut[i] - golden[i]);
        if (err > gemmMaxErr) gemmMaxErr = err;
        if (err > 1e-5) gemmPass = false;
    }
    std::cout << "GEMM " << (gemmPass ? "PASS" : "FAIL") << " (max_err=" << gemmMaxErr << ")" << std::endl;

    // Cleanup
    aclDestroyTensor(tA); aclDestroyTensor(tB); aclDestroyTensor(tC);
    aclDestroyTensor(tOut); aclDestroyTensor(tM1); aclDestroyTensor(tM2);
    aclDestroyScalar(sAlpha); aclDestroyScalar(sBeta); aclDestroyScalar(sOne);
    aclDestroyAclOpExecutor(eMatmul); aclDestroyAclOpExecutor(eMulsA);
    aclDestroyAclOpExecutor(eMulsB); aclDestroyAclOpExecutor(eAdd);
    aclrtFree(ws); aclrtFree(dM1); aclrtFree(dM2);
    aclDestroyTensor(tensorA); aclDestroyTensor(tensorB); aclDestroyTensor(tensorOut);
    aclDestroyAclOpExecutor(exec);
    aclrtFree(workspace); aclrtFree(dA); aclrtFree(dB); aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return (pass && gemmPass) ? 0 : 1;
}
