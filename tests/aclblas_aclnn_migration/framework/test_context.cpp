#include "framework/test_context.h"
#include <iostream>

bool TestContext::Initialize(int32_t deviceId) {
    deviceId_ = deviceId;

    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[TestContext] aclInit failed, ret=" << ret << std::endl;
        return false;
    }

    ret = aclrtSetDevice(deviceId_);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[TestContext] aclrtSetDevice failed, ret=" << ret << std::endl;
        aclFinalize();
        return false;
    }

    ret = aclrtCreateStream(&stream_);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[TestContext] aclrtCreateStream failed, ret=" << ret << std::endl;
        aclrtResetDevice(deviceId_);
        aclFinalize();
        return false;
    }

    // Initialize ACLNN framework (required for aclnn operator execution)
    aclnnStatus nnRet = aclnnInit(nullptr);
    if (nnRet != OK) {
        std::cerr << "[TestContext] aclnnInit failed, ret=" << nnRet << std::endl;
        aclrtDestroyStream(stream_);
        aclrtResetDevice(deviceId_);
        aclFinalize();
        return false;
    }
    std::cout << "[TestContext] ACLNN initialized" << std::endl;

    initialized_ = true;
    std::cout << "[TestContext] Initialized on device " << deviceId_ << std::endl;
    return true;
}

aclrtStream TestContext::GetStream() const { return stream_; }
int32_t TestContext::GetDeviceId() const { return deviceId_; }
bool TestContext::IsInitialized() const { return initialized_; }

void* TestContext::AllocateDevice(size_t size) {
    void* ptr = nullptr;
    aclError ret = aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        std::cerr << "[TestContext] aclrtMalloc failed, size=" << size << std::endl;
        return nullptr;
    }
    return ptr;
}

void TestContext::FreeDevice(void* ptr) {
    if (ptr) {
        aclrtFree(ptr);
    }
}

void TestContext::SyncAndWait() {
    aclrtSynchronizeStream(stream_);
}

void TestContext::Cleanup() {
    if (stream_) {
        aclrtDestroyStream(stream_);
        stream_ = nullptr;
    }
    if (initialized_) {
        aclnnFinalize();
        aclrtResetDevice(deviceId_);
        aclFinalize();
        initialized_ = false;
    }
}
