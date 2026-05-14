# ACLBLAS to ACLNN Migration Test

Verify the functional correctness and performance comparison of replacing 12 aclblas interfaces with aclnn.

## Build

```bash
cd tests/aclblas_aclnn_migration
mkdir -p build && cd build
cmake .. && make
```

## Run

```bash
./aclblas_aclnn_test
```

## Output

- Console: Real-time progress and summary
- `results/test_report.md` — Markdown format report
- `results/test_report.json` — JSON format report

## Test Matrix

35 test points covering:
- 8 replaceable interfaces (FP16/FLOAT/BF16 GEMM/GEMV)
- 4 non-replaceable interfaces (INT8 S8gemm/S8gemv series)

## Acceptance Criteria

| Metric | Standard |
|--------|----------|
| Functional verification | FP16 error < 1e-3, FLOAT error < 1e-5 |
| Performance comparison | ACLNN execution time within 20% of ACLBLAS |
| INT8 handling | Correctly marked as non-replaceable |
