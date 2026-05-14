#include "utils/data_generator.h"
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include <acl/acl_base_rt.h>

void FillRandomFloat(void* hostPtr, size_t count, float minVal, float maxVal) {
    auto* p = static_cast<float*>(hostPtr);
    float range = maxVal - minVal;
    for (size_t i = 0; i < count; ++i) {
        p[i] = minVal + static_cast<float>(std::rand()) / RAND_MAX * range;
    }
}

void FillRandomFloat16(void* hostPtr, size_t count, float minVal, float maxVal) {
    auto* p = static_cast<aclFloat16*>(hostPtr);
    float range = maxVal - minVal;
    for (size_t i = 0; i < count; ++i) {
        float v = minVal + static_cast<float>(std::rand()) / RAND_MAX * range;
        p[i] = aclFloatToFloat16(v);
    }
}

void FillRandomInt8(void* hostPtr, size_t count, int8_t minVal, int8_t maxVal) {
    auto* p = static_cast<int8_t*>(hostPtr);
    int range = maxVal - minVal;
    for (size_t i = 0; i < count; ++i) {
        p[i] = minVal + static_cast<int8_t>(std::rand() % range);
    }
}

void FillRandomBFloat16(void* hostPtr, size_t count, float minVal, float maxVal) {
    auto* p = static_cast<uint16_t*>(hostPtr);
    float range = maxVal - minVal;
    for (size_t i = 0; i < count; ++i) {
        float v = minVal + static_cast<float>(std::rand()) / RAND_MAX * range;
        // BF16 is the upper 16 bits of float32
        uint32_t f32bits;
        std::memcpy(&f32bits, &v, sizeof(uint32_t));
        p[i] = static_cast<uint16_t>(f32bits >> 16);
    }
}

void FillZeros(void* hostPtr, size_t size) {
    std::memset(hostPtr, 0, size);
}
