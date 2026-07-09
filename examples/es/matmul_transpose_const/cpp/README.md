# 样例使用指导

## 1、功能描述
本样例根据 `matmul_transpose_const_pass` 的改图形态构造两张 ES 图，用于对比 pass 优化前后的结构和端到端执行耗时。样例使用 `MatMulV2`，与 pass 源码匹配的算子类型保持一致。

pass 适用的核心场景是：`MatMul` 右矩阵为 Const，`transpose_x2=false`，且右矩阵 shape 为 `[K, N]`，其中 `K` 较大、`N` 较小且尾轴搬运不对齐。样例使用：

```text
input:       [100, 1033]
right const: [1033, 6]
```

`N=6`、`K=1033` 满足小 N、K 大、float32 尾轴 `6 * 4 = 24` 非 32B 对齐的条件。

## 2、图结构对比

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

优化后图中 Const 的数据已按 host 侧提前转置，`MatMul` 的 `transpose_x2` 属性改为 `true`，语义仍等价于优化前图。

## 3、目录结构

```text
cpp/
├── src/
│   ├── CMakeLists.txt
│   ├── es_showcase.h
│   └── make_matmul_transpose_const_graph.cpp
├── CMakeLists.txt
├── main.cpp
├── README.md
└── run_sample.sh
```

## 4、使用方法

### 4.1、准备环境

```bash
source /usr/local/Ascend/cann/set_env.sh
```

### 4.2、生成优化前后图

```bash
bash run_sample.sh
```

执行成功后会生成 `ge_onnx_*.pbtxt` 和 `ge_proto_*.txt`。`pbtxt` 可用 Netron 查看拓扑，`txt` 和 `matmul_transpose_const_graph_compare.txt` 可查看属性与 shape 对比：

- `matmul_transpose_const_before_pass`：pass 改图前
- `matmul_transpose_const_after_pass`：pass 改图后

### 4.3、执行性能对比

```bash
bash run_sample.sh -t sample_and_run
```

默认执行 5 次 warmup 和 1000 次计时。benchmark 图内部包含 100 个同形态 `MatMulV2`，再用 `AddN / 100` 聚合为一个输出，用于降低单次 `Session::RunGraph` 调度开销对结果的影响。可以调整次数：

```bash
bash run_sample.sh -t sample_and_run --repeat 2000 --warmup 10
```

如需调整图内 MatMulV2 数量：

```bash
MATMUL_BENCH_COUNT=10 bash run_sample.sh -t sample_and_run --repeat 1000 --warmup 5
```

计时阶段会交替执行 before/after，降低固定执行顺序带来的偏差。

如需指定设备：

```bash
ASCEND_DEVICE_ID=1 bash run_sample.sh -t sample_and_run
```

输出会包含：

- 优化前平均耗时
- 优化后平均耗时
- 加速比和提升百分比
- 优化前后输出的最大绝对误差和最大相对误差

这里统计的是 `Session::RunGraph` 端到端耗时，包含 host 侧调度和输出回传。若要观察 MatMul kernel 本身收益，请配合 `msprof` 或 GE 图编译 dump 做 profiling。

## 5、说明

`dump` 生成的是单个 `MatMulV2` 的优化前后图，便于看清权重 shape 和 `transpose_x2` 属性变化；`sample_and_run` 使用 100 个 `MatMulV2` 的 benchmark 图，便于观察性能差异。
