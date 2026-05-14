#include "utils/data_checker.h"
#include <acl/acl_base_rt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>

bool DataChecker::CompareFloat16(void* result1, void* result2,
                                  size_t count, double tolerance) {
    maxError_ = 0.0;
    double sumError = 0.0;

    auto* r1 = static_cast<aclFloat16*>(result1);
    auto* r2 = static_cast<aclFloat16*>(result2);

    for (size_t i = 0; i < count; ++i) {
        float v1 = aclFloat16ToFloat(r1[i]);
        float v2 = aclFloat16ToFloat(r2[i]);
        double err = std::fabs(v1 - v2);
        maxError_ = std::max(maxError_, err);
        sumError += err;
    }

    meanError_ = sumError / count;
    if (maxError_ > tolerance) {
        std::cerr << "[DataChecker] FP16 check failed: maxError=" << maxError_
                  << " > tolerance=" << tolerance << std::endl;
        return false;
    }
    return true;
}

bool DataChecker::CompareFloat(void* result1, void* result2,
                                size_t count, double tolerance) {
    maxError_ = 0.0;
    double sumError = 0.0;

    auto* r1 = static_cast<float*>(result1);
    auto* r2 = static_cast<float*>(result2);

    for (size_t i = 0; i < count; ++i) {
        double err = std::fabs(static_cast<double>(r1[i]) - static_cast<double>(r2[i]));
        maxError_ = std::max(maxError_, err);
        sumError += err;
    }

    meanError_ = sumError / count;
    if (maxError_ > tolerance) {
        std::cerr << "[DataChecker] Float check failed: maxError=" << maxError_
                  << " > tolerance=" << tolerance << std::endl;
        return false;
    }
    return true;
}

bool DataChecker::CompareInt32(void* result1, void* result2, size_t count) {
    return std::memcmp(result1, result2, count * sizeof(int32_t)) == 0;
}

bool DataChecker::CompareBFloat16(void* result1, void* result2,
                                   size_t count, double tolerance) {
    maxError_ = 0.0;
    double sumError = 0.0;

    // BF16 is 2 bytes: upper 16 bits of float32
    auto* r1 = static_cast<const uint16_t*>(result1);
    auto* r2 = static_cast<const uint16_t*>(result2);

    for (size_t i = 0; i < count; ++i) {
        float v1, v2;
        uint32_t bits1 = static_cast<uint32_t>(r1[i]) << 16;
        uint32_t bits2 = static_cast<uint32_t>(r2[i]) << 16;
        std::memcpy(&v1, &bits1, sizeof(float));
        std::memcpy(&v2, &bits2, sizeof(float));
        double err = std::fabs(static_cast<double>(v1) - static_cast<double>(v2));
        maxError_ = std::max(maxError_, err);
        sumError += err;
    }

    meanError_ = sumError / count;
    if (maxError_ > tolerance) {
        std::cerr << "[DataChecker] BF16 check failed: maxError=" << maxError_
                  << " > tolerance=" << tolerance << std::endl;
        return false;
    }
    return true;
}

double DataChecker::GetMaxError() const { return maxError_; }
double DataChecker::GetMeanError() const { return meanError_; }
