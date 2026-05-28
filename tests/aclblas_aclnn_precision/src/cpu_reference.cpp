#include "include/cpu_reference.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// Row-major access macros
// For non-transposed A (m x k): A(i,l) = A[i * k + l]
// For transposed A (k x m originally, used as m x k): A(i,l) = A[l * m + i]
// For non-transposed B (k x n): B(l,j) = B[l * n + j]
// For transposed B (n x k originally, used as k x n): B(l,j) = B[j * k + l]

void CpuGemmFP16(const aclFloat16* A, const aclFloat16* B, aclFloat16* C,
                 int m, int n, int k, float alpha, float beta,
                 bool transA, bool transB) {
    std::vector<float> A_fp32(transA ? k * m : m * k);
    std::vector<float> B_fp32(transB ? n * k : k * n);
    std::vector<float> C_fp32(m * n);

    // Convert A to FP32
    for (int i = 0; i < (transA ? k * m : m * k); i++) {
        A_fp32[i] = aclFloat16ToFloat(A[i]);
    }
    // Convert B to FP32
    for (int i = 0; i < (transB ? n * k : k * n); i++) {
        B_fp32[i] = aclFloat16ToFloat(B[i]);
    }
    // Convert C to FP32
    for (int i = 0; i < m * n; i++) {
        C_fp32[i] = aclFloat16ToFloat(C[i]);
    }

    // Compute C = alpha * op(A) * op(B) + beta * C
    auto getA = [&](int i, int l) -> float {
        return transA ? A_fp32[l * m + i] : A_fp32[i * k + l];
    };
    auto getB = [&](int l, int j) -> float {
        return transB ? B_fp32[j * k + l] : B_fp32[l * n + j];
    };

    std::vector<float> C_out(m * n);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int l = 0; l < k; l++) {
                sum += getA(i, l) * getB(l, j);
            }
            C_out[i * n + j] = alpha * sum + beta * C_fp32[i * n + j];
        }
    }

    // Convert back to FP16
    for (int i = 0; i < m * n; i++) {
        C[i] = aclFloatToFloat16(C_out[i]);
    }
}

void CpuGemmFloat(const float* A, const float* B, float* C,
                  int m, int n, int k, float alpha, float beta,
                  bool transA, bool transB) {
    auto getA = [&](int i, int l) -> float {
        return transA ? A[l * m + i] : A[i * k + l];
    };
    auto getB = [&](int l, int j) -> float {
        return transB ? B[j * k + l] : B[l * n + j];
    };

    std::vector<float> C_out(m * n);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int l = 0; l < k; l++) {
                sum += getA(i, l) * getB(l, j);
            }
            C_out[i * n + j] = alpha * sum + beta * C[i * n + j];
        }
    }
    std::memcpy(C, C_out.data(), m * n * sizeof(float));
}

static inline float BF16ToFloat(uint16_t v) {
    uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline uint16_t FloatToBF16(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(uint32_t));
    return static_cast<uint16_t>(bits >> 16);
}

void CpuGemmBF16(const uint16_t* A, const uint16_t* B, uint16_t* C,
                 int m, int n, int k, float alpha, float beta,
                 bool transA, bool transB) {
    std::vector<float> A_fp32(transA ? k * m : m * k);
    std::vector<float> B_fp32(transB ? n * k : k * n);
    std::vector<float> C_fp32(m * n);

    for (int i = 0; i < (transA ? k * m : m * k); i++) {
        A_fp32[i] = BF16ToFloat(A[i]);
    }
    for (int i = 0; i < (transB ? n * k : k * n); i++) {
        B_fp32[i] = BF16ToFloat(B[i]);
    }
    for (int i = 0; i < m * n; i++) {
        C_fp32[i] = BF16ToFloat(C[i]);
    }

    auto getA = [&](int i, int l) -> float {
        return transA ? A_fp32[l * m + i] : A_fp32[i * k + l];
    };
    auto getB = [&](int l, int j) -> float {
        return transB ? B_fp32[j * k + l] : B_fp32[l * n + j];
    };

    std::vector<float> C_out(m * n);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int l = 0; l < k; l++) {
                sum += getA(i, l) * getB(l, j);
            }
            C_out[i * n + j] = alpha * sum + beta * C_fp32[i * n + j];
        }
    }

    for (int i = 0; i < m * n; i++) {
        C[i] = FloatToBF16(C_out[i]);
    }
}

void CpuGemmInt8(const int8_t* A, const int8_t* B, int32_t* C,
                 int m, int n, int k, int32_t alpha, int32_t beta,
                 bool transA, bool transB) {
    auto getA = [&](int i, int l) -> int8_t {
        return transA ? A[l * m + i] : A[i * k + l];
    };
    auto getB = [&](int l, int j) -> int8_t {
        return transB ? B[j * k + l] : B[l * n + j];
    };

    std::vector<int32_t> C_out(m * n);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            int32_t sum = 0;
            for (int l = 0; l < k; l++) {
                sum += static_cast<int32_t>(getA(i, l)) * static_cast<int32_t>(getB(l, j));
            }
            C_out[i * n + j] = alpha * sum + beta * C[i * n + j];
        }
    }
    std::memcpy(C, C_out.data(), m * n * sizeof(int32_t));
}

// --- GEMV ---

void CpuGemvFP16(const aclFloat16* A, const aclFloat16* x, aclFloat16* y,
                 int m, int n, float alpha, float beta, bool transA) {
    std::vector<float> A_fp32(transA ? n * m : m * n);
    std::vector<float> x_fp32(transA ? m : n);
    std::vector<float> y_fp32(transA ? n : m);

    for (int i = 0; i < (transA ? n * m : m * n); i++) {
        A_fp32[i] = aclFloat16ToFloat(A[i]);
    }
    for (int i = 0; i < (transA ? m : n); i++) {
        x_fp32[i] = aclFloat16ToFloat(x[i]);
    }
    for (int i = 0; i < (transA ? n : m); i++) {
        y_fp32[i] = aclFloat16ToFloat(y[i]);
    }

    int out_dim = transA ? n : m;

    auto getA = [&](int i, int l) -> float {
        return transA ? A_fp32[l * m + i] : A_fp32[i * n + l];
    };

    std::vector<float> y_out(out_dim);
    for (int i = 0; i < out_dim; i++) {
        float sum = 0.0f;
        for (int l = 0; l < (transA ? m : n); l++) {
            sum += getA(i, l) * x_fp32[l];
        }
        y_out[i] = alpha * sum + beta * y_fp32[i];
    }

    for (int i = 0; i < out_dim; i++) {
        y[i] = aclFloatToFloat16(y_out[i]);
    }
}

void CpuGemvFloat(const float* A, const float* x, float* y,
                  int m, int n, float alpha, float beta, bool transA) {
    int out_dim = transA ? n : m;
    int inner_dim = transA ? m : n;

    auto getA = [&](int i, int l) -> float {
        return transA ? A[l * m + i] : A[i * n + l];
    };

    std::vector<float> y_out(out_dim);
    for (int i = 0; i < out_dim; i++) {
        float sum = 0.0f;
        for (int l = 0; l < inner_dim; l++) {
            sum += getA(i, l) * x[l];
        }
        y_out[i] = alpha * sum + beta * y[i];
    }
    std::memcpy(y, y_out.data(), out_dim * sizeof(float));
}

void CpuGemvBF16(const uint16_t* A, const uint16_t* x, uint16_t* y,
                 int m, int n, float alpha, float beta, bool transA) {
    std::vector<float> A_fp32(transA ? n * m : m * n);
    std::vector<float> x_fp32(transA ? m : n);
    std::vector<float> y_fp32(transA ? n : m);

    for (int i = 0; i < (transA ? n * m : m * n); i++) A_fp32[i] = BF16ToFloat(A[i]);
    for (int i = 0; i < (transA ? m : n); i++) x_fp32[i] = BF16ToFloat(x[i]);
    for (int i = 0; i < (transA ? n : m); i++) y_fp32[i] = BF16ToFloat(y[i]);

    int out_dim = transA ? n : m;

    auto getA = [&](int i, int l) -> float {
        return transA ? A_fp32[l * m + i] : A_fp32[i * n + l];
    };

    std::vector<float> y_out(out_dim);
    for (int i = 0; i < out_dim; i++) {
        float sum = 0.0f;
        for (int l = 0; l < (transA ? m : n); l++) {
            sum += getA(i, l) * x_fp32[l];
        }
        y_out[i] = alpha * sum + beta * y_fp32[i];
    }

    for (int i = 0; i < out_dim; i++) {
        y[i] = FloatToBF16(y_out[i]);
    }
}

void CpuGemvInt8(const int8_t* A, const int8_t* x, int32_t* y,
                 int m, int n, int32_t alpha, int32_t beta, bool transA) {
    int out_dim = transA ? n : m;
    int inner_dim = transA ? m : n;

    auto getA = [&](int i, int l) -> int8_t {
        return transA ? A[l * m + i] : A[i * n + l];
    };

    std::vector<int32_t> y_out(out_dim);
    for (int i = 0; i < out_dim; i++) {
        int32_t sum = 0;
        for (int l = 0; l < inner_dim; l++) {
            sum += static_cast<int32_t>(getA(i, l)) * static_cast<int32_t>(x[l]);
        }
        y_out[i] = alpha * sum + beta * y[i];
    }
    std::memcpy(y, y_out.data(), out_dim * sizeof(int32_t));
}
