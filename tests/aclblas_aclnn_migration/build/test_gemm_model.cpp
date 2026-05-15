#include <iostream>
#include <cstring>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "acl/acl_op.h"

int main() {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) { std::cerr << "aclInit failed: " << ret << std::endl; return 1; }
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtSetDevice failed: " << ret << std::endl; return 1; }
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) { std::cerr << "aclrtCreateStream failed: " << ret << std::endl; return 1; }

    // Load pre-compiled GEMM OM model
    std::cout << "aclopSetModelDir /tmp/gemm_output..." << std::endl;
    ret = aclopSetModelDir("/tmp/gemm_output");
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclopSetModelDir failed: " << ret << std::endl;
        return 1;
    }
    std::cout << "  aclopSetModelDir success" << std::endl;

    // GEMM inputs (as defined in gemm_ops.cpp):
    // input0: matrixA [m,k] float16
    // input1: matrixB [k,n] float16
    // input2: matrixC [m,n] float16 (alias for bias)
    // input3: alpha [] float16
    // input4: beta [] float16
    // output0: matrixC [m,n] float16
    int m = 64, n = 64, k = 64;
    size_t sizeMat = m * n * 2;  // float16
    size_t sizeScalar = 2;        // float16 scalar

    void *dA, *dB, *dC, *dAlpha, *dBeta;
    aclrtMalloc(&dA, sizeMat, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB, sizeMat, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC, sizeMat, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dAlpha, sizeScalar, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dBeta, sizeScalar, ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemset(dA, sizeMat, 0, sizeMat);
    aclrtMemset(dB, sizeMat, 0, sizeMat);
    aclrtMemset(dC, sizeMat, 0, sizeMat);
    aclFloat16 alpha = aclFloatToFloat16(1.0f);
    aclFloat16 beta = aclFloatToFloat16(0.0f);
    aclrtMemcpy(dAlpha, sizeScalar, &alpha, sizeScalar, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dBeta, sizeScalar, &beta, sizeScalar, ACL_MEMCPY_HOST_TO_DEVICE);

    int64_t shapeMat[] = {m, n};
    int64_t shapeScalar[] = {};

    aclTensorDesc *descA = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeMat, ACL_FORMAT_ND);
    aclTensorDesc *descB = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeMat, ACL_FORMAT_ND);
    aclTensorDesc *descC_in = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeMat, ACL_FORMAT_ND);
    aclTensorDesc *descAlpha_t = aclCreateTensorDesc(ACL_FLOAT16, 0, shapeScalar, ACL_FORMAT_ND);
    aclTensorDesc *descBeta_t = aclCreateTensorDesc(ACL_FLOAT16, 0, shapeScalar, ACL_FORMAT_ND);
    aclTensorDesc *descC_out = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeMat, ACL_FORMAT_ND);

    aclDataBuffer *bufA = aclCreateDataBuffer(dA, sizeMat);
    aclDataBuffer *bufB = aclCreateDataBuffer(dB, sizeMat);
    aclDataBuffer *bufC = aclCreateDataBuffer(dC, sizeMat);
    aclDataBuffer *bufAlpha = aclCreateDataBuffer(dAlpha, sizeScalar);
    aclDataBuffer *bufBeta = aclCreateDataBuffer(dBeta, sizeScalar);

    aclTensorDesc *inputDesc[] = {descA, descB, descC_in, descAlpha_t, descBeta_t};
    aclTensorDesc *outputDesc[] = {descC_out};
    aclDataBuffer *inputs[] = {bufA, bufB, bufC, bufAlpha, bufBeta};
    aclDataBuffer *outputs[] = {bufC};

    aclopAttr *attr = aclopCreateAttr();
    aclopSetAttrBool(attr, "transpose_a", 0);
    aclopSetAttrBool(attr, "transpose_b", 0);

    std::cout << "aclopExecuteV2 GEMM..." << std::endl;
    ret = aclopExecuteV2("GEMM", 5, inputDesc, inputs, 1, outputDesc, outputs, attr, stream);
    aclrtSynchronizeStream(stream);

    if (ret != ACL_SUCCESS) {
        std::cerr << "  FAILED: " << ret << std::endl;
    } else {
        std::cout << "  SUCCESS! ret = " << ret << std::endl;
    }

    aclopDestroyAttr(attr);
    aclDestroyDataBuffer(bufA); aclDestroyDataBuffer(bufB); aclDestroyDataBuffer(bufC);
    aclDestroyDataBuffer(bufAlpha); aclDestroyDataBuffer(bufBeta);
    aclDestroyTensorDesc(descA); aclDestroyTensorDesc(descB);
    aclDestroyTensorDesc(descC_in); aclDestroyTensorDesc(descAlpha_t); aclDestroyTensorDesc(descBeta_t);
    aclDestroyTensorDesc(descC_out);
    aclrtFree(dA); aclrtFree(dB); aclrtFree(dC); aclrtFree(dAlpha); aclrtFree(dBeta);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return ret == ACL_SUCCESS ? 0 : 1;
}
