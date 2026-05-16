# Simple Benchmark: ACLBLAS vs ACLNN

独立的性能对比测试工具。

## 测试场景

1. **GEMM**: aclblasGemmEx vs aclnnGemm
   - FP16, 512x512x512, N,N, alpha=1.0, beta=1.0

2. **GEMV**: aclblasGemvEx vs aclnnAddmv
   - FP16, m=512,n=512, N, alpha=1.0, beta=1.0

## 使用步骤

### 1. 编译 OM 模型（用于 aclblas）

```bash
# 请先修改 compile_om.sh 中的 SOC_VERSION 为实际芯片型号
./compile_om.sh
```

### 2. 编译测试程序

```bash
mkdir -p build && cd build
# 请先修改 CMakeLists.txt 中的 CANN_PATH
cmake ..
make
```

### 3. 运行测试

```bash
# 使用默认 OM 路径 (om_output/op_models)
./simple_benchmark

# 或指定 OM 路径
./simple_benchmark /path/to/your/om_models
```

## 预期输出

```
=== ACLBLAS vs ACLNN 性能对比 ===

--- 测试 1: GEMM (FP16, 512x512x512, N,N, alpha=1.0, beta=1.0) ---
aclblasGemmEx: 平均 X.XXX ms
aclnnGemm:     平均 Y.XXX ms
性能比 (aclnn/aclblas): Z.ZZZ
精度检查: 通过 (最大误差: 0.000123)

--- 测试 2: GEMV (FP16, m=512,n=512, N, alpha=1.0, beta=1.0) ---
aclblasGemvEx: 平均 X.XXX ms
aclnnAddmv:    平均 Y.XXX ms
性能比 (aclnn/aclblas): Z.ZZZ
精度检查: 通过 (最大误差: 0.000123)
```
