#pragma once
#include <cstddef>
#include "acl/acl.h"
#include "acl/acl_rt.h"

struct TensorBuffer {
    void* hostPtr = nullptr;
    void* devicePtr = nullptr;
    size_t size = 0;
};

TensorBuffer AllocTensor(size_t size);
void DeviceToHost(TensorBuffer& buf);
void HostToDevice(const TensorBuffer& buf);
void FreeTensor(TensorBuffer& buf);
