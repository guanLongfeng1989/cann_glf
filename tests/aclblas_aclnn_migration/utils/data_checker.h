#pragma once
#include <cstddef>

class DataChecker {
public:
    // FP16 comparison (tolerance 1e-3)
    bool CompareFloat16(void* result1, void* result2,
                        size_t count, double tolerance = 1e-3);

    // FLOAT comparison (tolerance 1e-5)
    bool CompareFloat(void* result1, void* result2,
                      size_t count, double tolerance = 1e-5);

    // INT32 comparison (strict equality)
    bool CompareInt32(void* result1, void* result2, size_t count);

    // BF16 comparison (tolerance 1e-2)
    bool CompareBFloat16(void* result1, void* result2,
                         size_t count, double tolerance = 1e-2);

    double GetMaxError() const;
    double GetMeanError() const;

private:
    double maxError_ = 0.0;
    double meanError_ = 0.0;
};
