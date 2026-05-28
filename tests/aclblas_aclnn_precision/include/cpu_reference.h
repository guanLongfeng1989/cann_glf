#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "acl/acl.h"

// CPU golden reference computation for GEMM/GEMV (C = alpha * op(A) * op(B) + beta * C)
// Row-major layout assumed.

// FP16 GEMM: convert to FP32 for computation, convert back to FP16
void CpuGemmFP16(const aclFloat16* A, const aclFloat16* B, aclFloat16* C,
                 int m, int n, int k, float alpha, float beta,
                 bool transA, bool transB);

// FP32 GEMM: pure FP32 accumulation
void CpuGemmFloat(const float* A, const float* B, float* C,
                  int m, int n, int k, float alpha, float beta,
                  bool transA, bool transB);

// BF16 GEMM: convert to FP32 for computation, truncate back to BF16
void CpuGemmBF16(const uint16_t* A, const uint16_t* B, uint16_t* C,
                 int m, int n, int k, float alpha, float beta,
                 bool transA, bool transB);

// INT8 GEMM: INT8 x INT8 -> INT32, exact arithmetic
void CpuGemmInt8(const int8_t* A, const int8_t* B, int32_t* C,
                 int m, int n, int k, int32_t alpha, int32_t beta,
                 bool transA, bool transB);

// FP16 GEMV: y = alpha * op(A) * x + beta * y
void CpuGemvFP16(const aclFloat16* A, const aclFloat16* x, aclFloat16* y,
                 int m, int n, float alpha, float beta, bool transA);

// FP32 GEMV
void CpuGemvFloat(const float* A, const float* x, float* y,
                  int m, int n, float alpha, float beta, bool transA);

// BF16 GEMV
void CpuGemvBF16(const uint16_t* A, const uint16_t* x, uint16_t* y,
                 int m, int n, float alpha, float beta, bool transA);

// INT8 GEMV: INT8 input -> INT32 output
void CpuGemvInt8(const int8_t* A, const int8_t* x, int32_t* y,
                 int m, int n, int32_t alpha, int32_t beta, bool transA);
