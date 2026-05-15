#include <iostream>
#include <cstring>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "acl/acl_op.h"

int main() {
    // Step 0: Init
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) { std::cerr << "aclInit failed: " << ret << std::endl; return 1; }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtSetDevice failed: " << ret << std::endl; return 1; }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtCreateStream failed: " << ret << std::endl; return 1; }

    // Step 1: Load pre-compiled OM model
    std::cout << "Step 1: aclopSetModelDir..." << std::endl;
    ret = aclopSetModelDir("/tmp/gemm_v2_output");
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclopSetModelDir failed: " << ret << std::endl;
        return 1;
    }
    std::cout << "  aclopSetModelDir success" << std::endl;

    // Step 2: Prepare tensors for GemmV2
    // GemmV2 inputs: a(64,64,f16), b(64,64,f16), alpha(scalar,f16), beta(scalar,f16), c(64,64,f32)
    // GemmV2 output: c(64,64,f32)
    int m = 64, n = 64, k = 64;

    void *dA, *dB, *dAlpha, *dBeta, *dC;
    size_t sizeAB = m * k * 2;   // float16
    size_t sizeScalar = 2;        // float16 scalar
    size_t sizeC = m * n * 4;     // float32

    ret = aclrtMalloc(&dA, sizeAB, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc A failed: " << ret << std::endl; return 1; }
    ret = aclrtMalloc(&dB, sizeAB, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc B failed: " << ret << std::endl; return 1; }
    ret = aclrtMalloc(&dAlpha, sizeScalar, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc alpha failed: " << ret << std::endl; return 1; }
    ret = aclrtMalloc(&dBeta, sizeScalar, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc beta failed: " << ret << std::endl; return 1; }
    ret = aclrtMalloc(&dC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc C failed: " << ret << std::endl; return 1; }

    // Init data
    aclrtMemset(dA, sizeAB, 0, sizeAB);
    aclrtMemset(dB, sizeAB, 0, sizeAB);
    aclrtMemset(dC, sizeC, 0, sizeC);
    aclFloat16 alpha = aclFloatToFloat16(1.0f);
    aclFloat16 beta = aclFloatToFloat16(0.0f);
    aclrtMemcpy(dAlpha, sizeScalar, &alpha, sizeScalar, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dBeta, sizeScalar, &beta, sizeScalar, ACL_MEMCPY_HOST_TO_DEVICE);

    // Step 3: Create tensor descriptions
    int64_t shapeA[] = {m, k};
    int64_t shapeB[] = {k, n};
    int64_t shapeAlpha[] = {};
    int64_t shapeBeta[] = {};
    int64_t shapeC[] = {m, n};

    aclTensorDesc *descA = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeA, ACL_FORMAT_ND);
    aclTensorDesc *descB = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeB, ACL_FORMAT_ND);
    aclTensorDesc *descAlpha = aclCreateTensorDesc(ACL_FLOAT16, 0, shapeAlpha, ACL_FORMAT_ND);
    aclTensorDesc *descBeta = aclCreateTensorDesc(ACL_FLOAT16, 0, shapeBeta, ACL_FORMAT_ND);
    aclTensorDesc *descC_in = aclCreateTensorDesc(ACL_FLOAT, 2, shapeC, ACL_FORMAT_ND);
    aclTensorDesc *descC_out = aclCreateTensorDesc(ACL_FLOAT, 2, shapeC, ACL_FORMAT_ND);

    // Step 4: Create data buffers
    aclDataBuffer *bufA = aclCreateDataBuffer(dA, sizeAB);
    aclDataBuffer *bufB = aclCreateDataBuffer(dB, sizeAB);
    aclDataBuffer *bufAlpha = aclCreateDataBuffer(dAlpha, sizeScalar);
    aclDataBuffer *bufBeta = aclCreateDataBuffer(dBeta, sizeScalar);
    aclDataBuffer *bufC = aclCreateDataBuffer(dC, sizeC);

    // Step 5: Execute GemmV2 via aclopExecuteV2
    std::cout << "Step 2: aclopExecuteV2 GemmV2..." << std::endl;
    aclTensorDesc *inputDesc[] = {descA, descB, descAlpha, descBeta, descC_in};
    aclTensorDesc *outputDesc[] = {descC_out};
    aclDataBuffer *inputs[] = {bufA, bufB, bufAlpha, bufBeta, bufC};
    aclDataBuffer *outputs[] = {bufC};

    aclopAttr *attr = aclopCreateAttr();
    aclopSetAttrBool(attr, "transpose_a", 0);
    aclopSetAttrBool(attr, "transpose_b", 0);

    ret = aclopExecuteV2("GemmV2", 5, inputDesc, inputs, 1, outputDesc, outputs, attr, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "  aclopExecuteV2 GemmV2 failed: " << ret << std::endl;
    } else {
        std::cout << "  aclopExecuteV2 GemmV2 success!" << std::endl;
    }

    aclrtSynchronizeStream(stream);

    // Cleanup
    aclopDestroyAttr(attr);
    aclDestroyDataBuffer(bufA);
    aclDestroyDataBuffer(bufB);
    aclDestroyDataBuffer(bufAlpha);
    aclDestroyDataBuffer(bufBeta);
    aclDestroyDataBuffer(bufC);
    aclDestroyTensorDesc(descA);
    aclDestroyTensorDesc(descB);
    aclDestroyTensorDesc(descAlpha);
    aclDestroyTensorDesc(descBeta);
    aclDestroyTensorDesc(descC_in);
    aclDestroyTensorDesc(descC_out);
    aclrtFree(dA); aclrtFree(dB); aclrtFree(dAlpha); aclrtFree(dBeta); aclrtFree(dC);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    std::cout << "Done. ret = " << ret << std::endl;
    return ret == ACL_SUCCESS ? 0 : 1;
}
