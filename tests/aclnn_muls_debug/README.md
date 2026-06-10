# ACLBLAS vs ACLNN 精度对比测试

对比 ACLBLAS 接口（`aclblasGemmEx`/`aclblasGemvEx`）与 ACLNN 组合接口（`aclnnMatmul` + `aclnnMuls` + `aclnnAdd`）在昇腾 NPU 上的计算精度。

## 环境要求

- 昇腾 AI 处理器（Ascend910B3）
- CANN 9.1.0
- GCC 支持 C++11

## 编译与运行

```bash
cd tests/aclnn_muls_debug/build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j8

# 运行全部测试
./test_gemm_fp32
./test_gemv_fp32
./test_gemm_fp16
./test_gemv_fp16
./test_gemm_int8
./test_gemv_int8
```

## 用例说明

每个测试包含三条计算路径，最终做多路交叉对比：

| 路径 | 说明 |
|------|------|
| **CPU Golden** | CPU FP32 算术计算的参考结果 |
| **ACLBLAS** | `aclblasGemmEx`/`aclblasGemvEx` → 单次 GEMM op 完成 `C = alpha*A*B + beta*C` |
| **ACLNN** | `aclnnMatmul` + `aclnnMuls(alpha)` + `aclnnMuls(beta)` + `aclnnAdd` 组合计算 |

GEMM FP32 测试额外包含 **ACLOP** 路径（直接调用 `aclopExecuteV2`），用于验证 `aclblasGemmEx` 封装层是否引入精度差异。

### 测试参数

| 用例 | 公式 | 数据类型 | Shape | alpha | beta | tolerance |
|------|------|----------|-------|-------|------|-----------|
| test_gemm_fp32 | C = alpha*A*B + beta*C | FP32 | M=N=K=64 | 2.0 | 2.0 | 0.02 |
| test_gemv_fp32 | y = alpha*A*x + beta*y | FP32 | M=N=64 | 2.0 | 2.0 | 0.02 |
| test_gemm_fp16 | C = alpha*A*B + beta*C | FP16 | M=N=K=64 | 2.0 | 2.0 | 0.02 |
| test_gemv_fp16 | y = alpha*A*x + beta*y | FP16 | M=128,N=64 | 2.0 | 2.0 | 0.02 |
| test_gemm_int8 | C = alpha*A*B + beta*C | INT8→INT32 | M=N=K=64 | 2.0 | 2.0 | 0 (精确匹配) |
| test_gemv_int8 | y = alpha*A*x + beta*y | INT8→INT32 | M=N=64 | 2.0 | 2.0 | 0 (精确匹配) |

所有测试数据由 `srand(42)` 生成，范围 [-1.0, 1.0]，结果可复现。

## 执行结果

### FP32 测试（修复后）

```
========== GEMM FP32 ==========
  [CPU vs ACLBLAS] PASS: max_err=7.62939e-06 (tolerance=0.02)
  [CPU vs ACLNN]  PASS: max_err=7.62939e-06 (tolerance=0.02)
  [ACLBLAS vs ACLNN] PASS: max_err=0
  [CPU vs ACLOP]  PASS: max_err=7.62939e-06 (tolerance=0.02)
  [ACLBLAS vs ACLOP] PASS: max_err=0
OVERALL: PASS

========== GEMV FP32 ==========
  [CPU vs ACLBLAS] PASS: max_err=2.86102e-06 (tolerance=0.02)
  [CPU vs ACLNN]  PASS: max_err=2.86102e-06 (tolerance=0.02)
  [ACLBLAS vs ACLNN] PASS: max_err=0
OVERALL: PASS
```

### FP16 测试

```
========== GEMM FP16 ==========
  [CPU vs ACLBLAS] PASS: max_err=0.0100098 (tolerance=0.02)
  [CPU vs ACLNN]  PASS: max_err=0.0100098 (tolerance=0.02)
  [ACLBLAS vs ACLNN] PASS: max_err=0
OVERALL: PASS

========== GEMV FP16 ==========
  [CPU vs ACLBLAS] PASS: max_err=0.00541115 (tolerance=0.02)
  [CPU vs ACLNN]  PASS: max_err=0.00541115 (tolerance=0.02)
  [ACLBLAS vs ACLNN] PASS: max_err=0
OVERALL: PASS
```

### INT8 测试

```
========== GEMM INT8 ==========
  [CPU vs ACLBLAS] PASS: max_err=0 (tolerance=0)
  [CPU vs ACLNN]  PASS: max_err=0 (tolerance=0)
  [ACLBLAS vs ACLNN] PASS: max_err=0
OVERALL: PASS

========== GEMV INT8 ==========
  [CPU vs ACLBLAS] PASS: max_err=0 (tolerance=0)
  [CPU vs ACLNN]  PASS: max_err=0 (tolerance=0)
  [ACLBLAS vs ACLNN] PASS: max_err=0
OVERALL: PASS
```

## 精度对比汇总

| 用例 | CPU vs ACLBLAS max_err | CPU vs ACLNN max_err | ACLBLAS vs ACLNN max_err |
|------|------------------------|----------------------|--------------------------|
| GEMM FP32 | 7.63e-06 | 7.63e-06 | 0 |
| GEMV FP32 | 2.86e-06 | 2.86e-06 | 0 |
| GEMM FP16 | 0.010 | 0.010 | 0 |
| GEMV FP16 | 0.005 | 0.005 | 0 |
| GEMM INT8 | 0 | 0 | 0 |
| GEMV INT8 | 0 | 0 | 0 |

**ACLBLAS 与 ACLNN 在所有数据类型上的计算结果完全一致（max_err=0）。**

## 关键发现：FP32 精度问题的根因与修复

### 问题现象

最初测试时，FP32 GEMM/GEMV 的 ACLBLAS max_err 为 ~0.01，而 ACLNN 为 ~7.6e-06，相差约 1000 倍。

### 根因定位

ATC 编译 singleop OM 时，`--op_select_implmode` 默认值为 `high_performance`。在该模式下，FP32 输入会被 cast 为 FP16 进行 Cube 矩阵乘法运算，再 cast 回 FP32 输出，引入了 FP16 中间精度损失。

定位过程：
1. ACLBLAS 与直接 `aclopExecuteV2` 结果**完全一致**（max_err=0）→ 封装层无差异
2. 问题锁定在 OM kernel 本身
3. 追溯到 `gemm_compute.py` 底层只支持 FP16/INT8 乘法 → FP32 必然存在 cast
4. 在 `all_ops_impl_mode.ini` 发现 `GEMM=high_performance,high_precision,...`
5. `atc --help` 确认 `--op_select_implmode` 默认值是 `high_performance`

### 修复方法

ATC 编译 OM 时增加两个参数：

```bash
atc --singleop=xxx.json \
    --soc_version=Ascend910B3 \
    --op_select_implmode=high_precision \
    --precision_mode=must_keep_origin_dtype \
    --output=xxx
```

| 参数 | 作用 |
|------|------|
| `--op_select_implmode=high_precision` | 选择高精度算子实现模式 |
| `--precision_mode=must_keep_origin_dtype` | 保持原始数据类型，避免 FP32→FP16 cast |

修复前后对比：

| 用例 | 修复前 ACLBLAS max_err | 修复后 ACLBLAS max_err |
|------|------------------------|------------------------|
| GEMM FP32 | 0.01007 | 7.63e-06 |
| GEMV FP32 | ~0.01 | 2.86e-06 |