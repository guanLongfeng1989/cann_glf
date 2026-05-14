#pragma once
#include <cstdint>
#include <string>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "acl/acl_op.h"
#include "aclnn/aclnn_base.h"

class TestContext {
public:
    bool Initialize(int32_t deviceId = 0, const char* omModelPath = nullptr);
    aclrtStream GetStream() const;
    int32_t GetDeviceId() const;
    bool IsInitialized() const;

    void* AllocateDevice(size_t size);
    void FreeDevice(void* ptr);
    void SyncAndWait();
    void Cleanup();

private:
    aclrtStream stream_ = nullptr;
    int32_t deviceId_ = 0;
    bool initialized_ = false;
    std::string omModelPath_;
};
