# 样例使用指导

## 1、功能描述
本样例是 `matmul_transpose_const_pass` 对比样例的 Python ES 构图版本。它构造 `MatMulV2` 右 Const 转置优化前后的两张图，并提供端到端 benchmark。

优化前：

```text
input [100,1033] ----\
                      MatMulV2(transpose_x2=false) ---- output [100,6]
Const [1033,6] ------/
```

优化后：

```text
input [100,1033] ----\
                      MatMulV2(transpose_x2=true) ---- output [100,6]
Const [6,1033] ------/
```

## 2、使用方法

### 2.1、准备环境

```bash
source /usr/local/Ascend/cann/set_env.sh
```

### 2.2、生成优化前后图

```bash
bash run_sample.sh
```

生成文件包括：

- `ge_onnx_*_matmul_transpose_const_before_pass_py.pbtxt`
- `ge_onnx_*_matmul_transpose_const_after_pass_py.pbtxt`
- `ge_proto_*_matmul_transpose_const_before_pass_py.txt`
- `ge_proto_*_matmul_transpose_const_after_pass_py.txt`
- `matmul_transpose_const_graph_compare_py.txt`

### 2.3、执行性能对比

```bash
ASCEND_DEVICE_ID=0 bash run_sample.sh -t sample_and_run_python --repeat 1000 --warmup 5
```

如需调整 benchmark 图内 `MatMulV2` 数量：

```bash
ASCEND_DEVICE_ID=0 MATMUL_BENCH_COUNT=10 bash run_sample.sh -t sample_and_run_python --repeat 1000 --warmup 5
```

如需调整单次 benchmark 的 shape：

```bash
ASCEND_DEVICE_ID=0 MATMUL_M=256 MATMUL_K=2048 MATMUL_N=15 \
  bash run_sample.sh -t sample_and_run_python --repeat 1000 --warmup 5
```

计时阶段会交替执行 before/after，降低固定执行顺序带来的偏差。

### 2.4、从 shape 角度扫性能

```bash
ASCEND_DEVICE_ID=0 bash run_sample.sh -t shape_sweep_python --repeat 500 --warmup 5
```

默认 sweep 覆盖以下 shape：

```text
100,1033,2
100,1033,4
100,1033,6
100,1033,7
100,1033,15
100,1033,31
100,2048,6
100,4096,6
256,1033,6
512,1033,6
256,2048,15
512,2048,15
```

也可以手动指定 sweep 列表：

```bash
ASCEND_DEVICE_ID=0 MATMUL_SWEEP_SHAPES="100,1033,6;256,2048,15;512,4096,31" \
  bash run_sample.sh -t shape_sweep_python --repeat 500 --warmup 5
```

内置了两组更细的 preset：

```bash
# 固定 M=100,K=1033，扫描 N=2..31，确认 N 对收益的影响
ASCEND_DEVICE_ID=0 MATMUL_SWEEP_PRESET=n_sweep \
  MATMUL_SWEEP_CSV=matmul_transpose_const_n_sweep_py.csv \
  bash run_sample.sh -t shape_sweep_python --repeat 500 --warmup 5

# 扫 M in [100,256,512]、K in [1024,1033,1536,2048,4096]、N in [6,15,31]
ASCEND_DEVICE_ID=0 MATMUL_SWEEP_PRESET=k_sweep \
  MATMUL_SWEEP_CSV=matmul_transpose_const_k_sweep_py.csv \
  bash run_sample.sh -t shape_sweep_python --repeat 500 --warmup 5
```

sweep 结果会按 `improvement` 从高到低打印，并写入：

```text
matmul_transpose_const_shape_sweep_py.csv
```

## 3、说明
`dump` 生成的是单个 `MatMulV2` 的优化前后图，便于看清权重 shape 和 `transpose_x2` 属性变化；`sample_and_run_python` 默认使用 100 个 `MatMulV2` 的 benchmark 图，便于观察性能差异。

`matmul_transpose_const_pass` 关注 mini-N 场景。float32 下建议优先测试：

- `K >= 1000`
- `1 < N < 32`
- `N * 4` 不是 32 字节对齐，例如 `N=2/4/6/7/15/31`
