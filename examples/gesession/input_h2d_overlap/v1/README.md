# GE Session V1 Input H2D Overlap Sample

本目录是 V1 `ge::Session` 的 input H2D overlap 独立样例，覆盖三个执行接口，并提供一个更容易观察流水的 `RunGraphAsync` profiling 样例：

| API | 源文件 | 可执行文件 |
|------|--------|------------|
| `RunGraph` | `src/rungraph_sample.cpp` | `out/input_h2d_overlap_rungraph` |
| `RunGraphAsync` | `src/rungraph_async_sample.cpp` | `out/input_h2d_overlap_rungraph_async` |
| `RunGraphAsync` pipeline | `src/rungraph_async_pipeline_sample.cpp` | `out/input_h2d_overlap_rungraph_async_pipeline` |
| `RunGraphWithStreamAsync` | `src/rungraph_with_stream_async_sample.cpp` | `out/input_h2d_overlap_rungraph_with_stream_async` |

样例使用 `GEInitialize`、`ge::Session`、`ge::Tensor` 和 ES C++ API 构图。输入 tensor 通过 `TensorDesc::SetPlacement(kPlacementHost)` 声明为 host 输入，输出 tensor 使用 device placement。
V1 `Session::RunGraphWithStreamAsync` 使用 `ge::Tensor` 输入；该入口只有设置 `ge.exec.hostInputIndexes` 后，runtime 才会读取 `TensorDesc` placement 并识别 host 输入。本目录的 with-stream 样例会显式设置 `ge.exec.hostInputIndexes=0;1;2;3`。

## 样例图

样例图有 4 个 host 输入，拓扑按阶段消费输入：

```text
host_input_0
  -> warmup compute blocks
  -> Add(host_input_1) -> compute blocks
  -> Add(host_input_2) -> compute blocks
  -> Add(host_input_3) -> compute blocks
  -> output(device)
```

每个 compute block 由 `Add + Mul + Relu + Sub + Add` 组成。Add、Mul、Sub 使用 ES 操作符重载，Relu 使用生成接口。
普通样例使用 `warmup_depth=6`、`stage_depth=4`；pipeline 样例使用 `warmup_depth=64`、`stage_depth=64`，用于增加相邻输入消费点之间的计算量，让后续 planned H2D 更容易被前一段计算掩盖。

## 编译和执行

先设置 CANN 环境变量，例如：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

在本目录执行：

```bash
bash scripts/build.sh
```

运行 V1 用例：

```bash
bash scripts/run_rungraph.sh
bash scripts/run_rungraph_async.sh
bash scripts/run_rungraph_async_pipeline.sh
bash scripts/run_rungraph_with_stream_async.sh
```

也可以直接调用可执行文件：

```bash
./out/input_h2d_overlap_rungraph --dim 2048 --overlap auto
./out/input_h2d_overlap_rungraph_async --dim 2048 --overlap auto
./out/input_h2d_overlap_rungraph_async_pipeline --dim 2048 --overlap auto
./out/input_h2d_overlap_rungraph_with_stream_async --dim 2048 --overlap auto
```

默认执行 1 次。需要在同一进程内区分首次执行的 load/profiling lazy 行为和稳定执行时，可增加执行次数：

```bash
H2D_OVERLAP_ITERATIONS=3 H2D_OVERLAP_PROFILING=1 bash scripts/run_rungraph_async_pipeline.sh
./out/input_h2d_overlap_rungraph_with_stream_async --dim 2048 --overlap auto --iterations 3 --profiling 1
```

需要按固定轮数统计稳定阶段平均耗时时，可设置 warmup 轮数。下面示例执行 200 轮，只统计后 100 轮：

```bash
H2D_OVERLAP_ITERATIONS=200 H2D_OVERLAP_WARMUP_ITERATIONS=100 bash scripts/run_rungraph_async_pipeline.sh
./out/input_h2d_overlap_rungraph_async_pipeline --dim 2048 --overlap auto --iterations 200 --warmup-iterations 100
```

样例输出 `timing summary`，包含 `avg_us/min_us/max_us`。`RunGraph` 统计同步接口返回时间；`RunGraphWithStreamAsync` 统计接口调用加传入 stream 同步完成时间；`RunGraphAsync` 和 pipeline 样例统计从接口调用到 callback 进入的时间。多轮统计时每轮打印会自动关闭，输出校验只在最后一轮 callback 或循环结束后执行。

对比基线时关闭选项：

```bash
H2D_OVERLAP_OPTION=0 bash scripts/run_rungraph_with_stream_async.sh
```

需要采集 profiling 时显式开启：

```bash
H2D_OVERLAP_PROFILING=1 bash scripts/run_rungraph_async.sh
H2D_OVERLAP_PROFILING=1 bash scripts/run_rungraph_async_pipeline.sh
```

分析 profiling 时应对齐同一 iteration 内的 worker H2D copy、`aclrtRecordEvent`、`aclmdlRIExecuteAsync`、`aclrtSynchronizeStreamWithTimeout`、`Model@OutputCopy` 和 device task 时间戳。若 100ms 级 host/API 毛刺只出现在第 1 次执行，更可能是首次 load、profiling 或 runtime lazy 行为；若后续 iteration 仍稳定落在 worker copy 阶段，再继续按 copy API 或 RTS 行为排查。

## 关键点

样例默认设置：

```text
ge.exec.deviceId=0
ge.graphRunMode=0
ge.compile.h2dOverlappedWithCompute=1
ge.exec.profilingMode=0
```

`RunGraphWithStreamAsync` 样例额外设置：

```text
ge.exec.hostInputIndexes=0;1;2;3
```

`ge.compile.h2dOverlappedWithCompute` 是本特性的编译期开关。编译期从静态图里的 `Data` 节点、feature map/sub-mem 布局和 first consumer wait point 中筛选可 planned 的输入，生成 `_ge_input_h2d_overlap_plan`。
Profiling 默认关闭；脚本传入 `H2D_OVERLAP_PROFILING=1` 或可执行文件传入 `--profiling 1` 时，样例才设置 `ge.exec.profilingMode=1` 和 `ge.exec.profilingOptions`。

`RunGraph` 和 `RunGraphAsync` 样例不设置 `ge.exec.hostInputIndexes`。该 option 属于 V1 `RunGraphWithStreamAsync(ge::Tensor)` 入口识别 host input 的 legacy gate，不是 H2D overlap plan 的编译期准入条件。V2 `gert::Tensor` 接口通过 tensor placement 表达本次执行的输入位置，不需要该 option。

所有样例默认校验输出数值。输入使用固定 host 数据，样例按 ES 图的标量计算公式在 host 侧生成期望输出；`RunGraph` 和 `RunGraphWithStreamAsync` 样例会把 device output 拷回 host 校验，`RunGraphAsync` 样例会在 callback 中校验返回输出。校验失败时样例返回非 0。

## 生命周期约束

- `RunGraph`：接口返回后本次执行已完成，host buffer 可释放。
- `RunGraphAsync`：callback 返回前 host buffer 必须有效。
- `RunGraphWithStreamAsync`：用户同步传入 stream 完成前 host buffer 必须有效。

当前 planned H2D 使用 `ACL_MEMCPY_HOST_TO_DEVICE` direct async H2D。异步接口下，API 返回不表示内部 copy stream 已经读取完 host buffer；用户仍只需要按 GE API 暴露的完成边界管理 host 输入，不需要同步内部 copy stream。
