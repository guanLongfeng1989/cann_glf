#include "utils/tensor_utils.h"
#include <cstdlib>
#include <cstring>
#include <iostream>

TensorBuffer AllocTensor(size_t size) {
    TensorBuffer buf;
    buf.size = size;
    buf.hostPtr = std::malloc(size);
    if (!buf.hostPtr) {
        std::cerr << "[TensorUtils] malloc failed, size=" << size << std::endl;
        return buf;
    }
    std::memset(buf.hostPtr, 0, size);

    aclError ret = aclrtMalloc(&buf.devicePtr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[TensorUtils] aclrtMalloc failed, size=" << size << std::endl;
        std::free(buf.hostPtr);
        buf.hostPtr = nullptr;
        return buf;
    }
    return buf;
}

void DeviceToHost(TensorBuffer& buf) {
    if (!buf.devicePtr || !buf.hostPtr) return;
    aclError ret = aclrtMemcpy(buf.hostPtr, buf.size, buf.devicePtr,
                               buf.size, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[TensorUtils] D2H memcpy failed" << std::endl;
    }
}

void HostToDevice(const TensorBuffer& buf) {
    if (!buf.devicePtr || !buf.hostPtr) return;
    aclError ret = aclrtMemcpy(buf.devicePtr, buf.size, buf.hostPtr,
                               buf.size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[TensorUtils] H2D memcpy failed" << std::endl;
    }
}

void FreeTensor(TensorBuffer& buf) {
    if (buf.devicePtr) {
        aclrtFree(buf.devicePtr);
        buf.devicePtr = nullptr;
    }
    if (buf.hostPtr) {
        std::free(buf.hostPtr);
        buf.hostPtr = nullptr;
    }
    buf.size = 0;
}
