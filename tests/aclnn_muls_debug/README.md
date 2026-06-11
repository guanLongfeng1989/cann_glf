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

# 运行精度测试
./test_gemm_fp32
./test_gemv_fp32
./test_gemm_fp16
./test_gemv_fp16
./test_gemm_int8
./test_gemv_int8

# 运行性能测试
./test_gemm_perf
./test_gemm_batch_perf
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

### 性能测试

| 用例 | 说明 | 数据类型 | Shape | 迭代次数 |
|------|------|----------|-------|----------|
| test_gemm_perf | CPU/ACLBLAS/ACLNN 单次耗时对比 | FP32 | M=N=K=512 | Warmup 5 + Test 20 |
| test_gemm_batch_perf | CPU/ACLBLAS/ACLNN 批量耗时对比 | FP32 | M=N=K=512 | Warmup 3 + Test 5 |

性能测试在每次迭代结束后进行精度校验，确保耗时数据基于正确结果。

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

## 性能测试结果

### GEMM FP32 性能对比（M=N=K=512, avg 20 iterations）

**精度校验（性能测试基础上）：**

| 对比项 | max_err | 结果 |
|--------|---------|------|
| CPU vs ACLBLAS | 7.63e-05 | PASS |
| CPU vs ACLNN | 7.63e-05 | PASS |
| ACLBLAS vs ACLNN | 0 | 完全一致 |

**端到端耗时：**

| 方案 | 端到端耗时 | 说明 |
|------|-----------|------|
| CPU | 779.6 ms | 参考基线 |
| ACLBLAS | 0.44 ms | 单次 GEMM op 完成 alpha*A*B + beta*C |
| ACLNN | 1.02 ms | 4 次 GetWS + 4 次 Execute 串联 |

**ACLBLAS 阶段分解：**

| 阶段 | 耗时 | 占比 |
|------|------|------|
| Kernel (aclblasGemmEx) | 0.397 ms | 90.3% |
| Sync | 0.043 ms | 9.7% |

**ACLNN 阶段分解：**

| 阶段 | 耗时 | 占比 |
|------|------|------|
| GetWorkspaceSize (4次) | 0.459 ms | 44.9% |
| Kernel total (4次) | 0.501 ms | 49.0% |
| &emsp;Matmul | 0.143 ms | 14.0% |
| &emsp;Muls(alpha) | 0.122 ms | 11.9% |
| &emsp;Muls(beta) | 0.120 ms | 11.7% |
| &emsp;Add | 0.116 ms | 11.4% |
| Sync | 0.044 ms | 4.3% |

**性能分析：**

- ACLNN 端到端耗时约为 ACLBLAS 的 **2.3x**
- ACLNN 的 `GetWorkspaceSize` 占总耗时 44.9%，与 kernel 执行耗时相当
- ACLNN 采用两段式调用（GetWorkspaceSize → Execute），每次调用需在 CPU 侧完成算子选择、tiling 计算、executor 构建，这是 API 设计带来的固有开销
- ACLBLAS 单次 GEMM op 即完成 `alpha*A*B + beta*C`，无需多次 API 调用
- **ACLNN 的性能优势体现在图模式（整网编译）场景**：用 GE/ATC 将多个 ACLNN op 编排为整图 OM，所有 op 的 tiling 和调度在编译时完成，运行时仅一次图提交，不存在逐个 GetWS 的开销

### 批量 GEMM 调用性能对比（M=N=K=512, FP32）

模拟 batch 推理场景：同一个 GEMM 连续执行 N 次，测量总耗时和平均单次耗时。

| Batch Size | ACLBLAS 总耗时 | ACLBLAS 单次 | ACLNN 总耗时 | ACLNN 单次 | ACLNN/ACLBLAS |
|------------|---------------|-------------|-------------|-----------|---------------|
| 1 | 0.075 ms | 0.075 ms | 0.093 ms | 0.093 ms | 1.23x |
| 10 | 0.324 ms | 0.032 ms | 0.393 ms | 0.039 ms | 1.21x |
| 50 | 1.391 ms | 0.028 ms | 1.735 ms | 0.035 ms | 1.25x |
| 100 | 2.671 ms | 0.027 ms | 3.390 ms | 0.034 ms | 1.27x |

**批量场景分析：**

- 批量场景下 ACLNN/ACLBLAS 比值稳定在 **1.2~1.3x**，远优于单次调用的 2.3x
- 随 batch 增大，单次 call 耗时降低（流式提交的摊薄效应），从 0.075ms 降至 0.027ms
- ACLNN 的固定开销（GetWS + tensor 创建）是确定性的，不随 batch 线性增长，因此批量越大开销摊薄越明显
- 结论：**在批量推理场景下，ACLNN 相比 ACLBLAS 的性能差距可控（~1.3x），不存在数量级差异**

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