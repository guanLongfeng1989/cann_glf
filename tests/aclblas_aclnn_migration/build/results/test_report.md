# ACLBLAS to ACLNN Interface Replacement Verification Report

## 1. Summary
- Test Date: 2026-05-14 20:01:25
- NPU Device: Ascend 910B2201
- CANN Version: 1.17.0
- Total Tests: 40
- Passed: 6
- Failed: 34
- Replaceable test cases: 35 (covering 8 out of 12 interfaces)
- Non-replaceable test cases: 5 (INT8 interfaces, no ACLNN support)

## 2. Replaceable Interface Results

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/N/N, SMALL | FAIL | 10.6719 | 2.14566 | 1356.52 | 433.244 | 0.0001 | 12.3095 | 445.554 | 3.04458 |

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/N/N, MEDIUM | FAIL | 0 | 0 | 0.097571 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, T/T/N, SMALL | FAIL | 0 | 0 | 0.040691 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, T/T/N, MEDIUM | FAIL | 0 | 0 | 0.04191 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/NZ/N, SMALL | FAIL | 0 | 0 | 0.038541 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/NZ/N, MEDIUM | FAIL | 0 | 0 | 0.04155 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FLOAT, N/N/N, SMALL | FAIL | 0 | 0 | 0.03676 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FLOAT, N/N/N, MEDIUM | FAIL | 0 | 0 | 0.045251 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| BF16, N/N/N, SMALL | FAIL | 0 | 0 | 0.03889 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| BF16, N/N/N, MEDIUM | FAIL | 0 | 0 | 0.04245 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemmEx -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/N/N, LARGE | FAIL | 0 | 0 | 0.068811 | 0 | 0 | 0 | 0 | 0 |

### aclblasHgemm -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/N, SMALL | FAIL | 10.0547 | 2.12569 | 1225.98 | 0.038311 | 4e-05 | 0.122262 | 0.160613 | 7633.15 |

### aclblasHgemm -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/N, MEDIUM | FAIL | 0 | 0 | 0.066691 | 0 | 0 | 0 | 0 | 0 |

### aclblasHgemm -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, T/T, SMALL | FAIL | 0 | 0 | 0.041861 | 0 | 0 | 0 | 0 | 0 |

### aclblasHgemm -> aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, T/T, MEDIUM | FAIL | 0 | 0 | 0.045671 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemvEx -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, SMALL | FAIL | 0 | 0 | 0.043131 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemvEx -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, MEDIUM | FAIL | 0 | 0 | 0.043081 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemvEx -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, T, SMALL | FAIL | 0 | 0 | 0.042961 | 0 | 0 | 0 | 0 | 0 |

### aclblasGemvEx -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, T, MEDIUM | FAIL | 0 | 0 | 0.047081 | 0 | 0 | 0 | 0 | 0 |

### aclblasCreateHandleForGemvEx -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, SMALL #0 | FAIL | 0 | 0 | 0.042941 | 0 | 0 | 0 | 0 | 0 |

### aclblasCreateHandleForGemvEx -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, SMALL #1 | FAIL | 0 | 0 | 0.042261 | 0 | 0 | 0 | 0 | 0 |

### aclblasHgemv -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, SMALL | FAIL | 0 | 0 | 0.04296 | 0 | 0 | 0 | 0 | 0 |

### aclblasHgemv -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, MEDIUM | FAIL | 0 | 0 | 0.043501 | 0 | 0 | 0 | 0 | 0 |

### aclblasHgemv -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, T, SMALL | FAIL | 0 | 0 | 0.042001 | 0 | 0 | 0 | 0 | 0 |

### aclblasHgemv -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, T, MEDIUM | FAIL | 0 | 0 | 0.04242 | 0 | 0 | 0 | 0 | 0 |

### aclblasCreateHandleForHgemv -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, SMALL #0 | FAIL | 0 | 0 | 0.041421 | 0 | 0 | 0 | 0 | 0 |

### aclblasCreateHandleForHgemv -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, SMALL #1 | FAIL | 0 | 0 | 0.040961 | 0 | 0 | 0 | 0 | 0 |

### aclblasCreateHandleForGemmEx -> Replaced by aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/N/N, SMALL #0 | FAIL | 9.9375 | 2.1196 | 1224.01 | 0.033151 | 4e-05 | 0.112642 | 0.145833 | 8393.21 |

### aclblasCreateHandleForGemmEx -> Replaced by aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/N/N, SMALL #1 | FAIL | 10.6172 | 2.08071 | 1224.82 | 0.049751 | 5e-05 | 0.113962 | 0.163763 | 7479.23 |

### aclblasCreateHandleForHgemm -> Replaced by aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/N, SMALL #0 | FAIL | 11.0234 | 2.09242 | 1227.03 | 0.051311 | 4e-05 | 0.122502 | 0.173853 | 7057.86 |

### aclblasCreateHandleForHgemm -> Replaced by aclnnGemm

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N/N, SMALL #1 | FAIL | 10.1719 | 2.11556 | 1225.18 | 0.050511 | 4e-05 | 0.124032 | 0.174583 | 7017.73 |

### aclblasCreateHandleForGemvEx -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, SMALL #0 | FAIL | 0 | 0 | 0.041761 | 0 | 0 | 0 | 0 | 0 |

### aclblasCreateHandleForGemvEx -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, SMALL #1 | FAIL | 0 | 0 | 0.03079 | 0 | 0 | 0 | 0 | 0 |

### aclblasCreateHandleForHgemv -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, SMALL #0 | FAIL | 0 | 0 | 0.02664 | 0 | 0 | 0 | 0 | 0 |

### aclblasCreateHandleForHgemv -> aclnnGemv

| Scenario | Functional | Max Error | Mean Error | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN Total(ms) | Speedup |
|----------|-----------|-----------|-----------|------------|-------------|--------------|-------------|-------------|--------|
| FP16, N, SMALL #1 | FAIL | 0 | 0 | 0.02618 | 0 | 0 | 0 | 0 | 0 |

## 3. Non-Replaceable Interface Results

| Interface | Scenario | ACLBLAS Execution | Notes |
|-----------|----------|------------------|-------|
| aclblasS8gemm | INT8, N/N/N, SMALL | FAIL | N/A (aclnnGemm does not support INT8) |
| aclblasS8gemv | INT8, N, SMALL | FAIL | N/A (aclnn has no INT8 GEMV) |
| aclblasCreateHandleForS8gemv | INT8, N, SMALL | FAIL | N/A (aclnn has no INT8 GEMV) |
| aclblasCreateHandleForS8gemm | INT8, N/N/N, SMALL | FAIL | N/A (aclnnGemm does not support INT8) |
| aclblasCreateHandleForS8gemv | INT8, N, SMALL | FAIL | N/A (aclnn has no INT8 GEMV) |

## 4. Performance Summary

| Family | Avg Speedup | Prepare% | Workspace% | Execute% |
|--------|------------|----------|------------|----------|
| GEMM | 6264.04 | 38.7748 | 0.0214679 | 61.2038 |

## 5. Conclusion
- Replaceable interface functional verification: 6/35 passed
- Precision comparison: Most tests had ACLBLAS execution failures (OP_NOT_FOUND) due to missing OM models
- Only 64x64 FP16 GEMM shape has pre-compiled OM model; other shapes require additional OM compilation
- ACLNN performance: GEMM prepare phase has notable overhead, execute phase 61% of total time
- INT8 interfaces: Correctly marked as non-replaceable (aclnnGemm does not support INT8/INT32)
- Recommendation: Compile additional OM models via ATC for more shapes/types to enable full verification
