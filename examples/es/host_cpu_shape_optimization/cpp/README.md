# Host CPU Shape 调度优化 ES C++ 样例

## 功能描述

本样例通过 ES 构图模拟前端已打标的 Host shape 输入，验证 Host CPU 调度优化链路：

```text
host_shape(Data, _host_tensor=true)
  -> Gather -> Unsqueeze -> ConcatV2 -> Reshape(shape tensor)
  -> 作为 data 的 Reshape shape 输入
```

该构图用于覆盖：

- `Data + _host_tensor=true` 作为 `HostcpuEngineUpdatePass` anchor；
- shape 小算子链被迁移到 `DNN_VM_HOST_CPU`；
- pass 后处理把命中的 Data 标记为 `_host_tensor_as_model_input=true`；
- V1/RT2 执行期对该 Data 保持 host placement，避免无效 H2D/D2H。

## 目录结构

```text
cpp/
├── src/
│   ├── es_showcase.h
│   ├── CMakeLists.txt
│   └── make_host_cpu_shape_graph.cpp
├── CMakeLists.txt
├── main.cpp
├── run_sample.sh
└── utils.h
```

## 使用方法

```bash
source /usr/local/Ascend/cann/set_env.sh
cd ge_7059/examples/es/host_cpu_shape_optimization/cpp

# 只构建并 dump 图
bash run_sample.sh -t sample

# 构建、dump 并运行
bash run_sample.sh -t sample_and_run
```

建议打开图 dump 后检查编译后图：

```bash
export DUMP_GE_GRAPH=2
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=0
bash run_sample.sh -t sample_and_run
```

检查点：

- `host_shape` Data 节点保留 `_host_tensor=true`；
- pass 后 `host_shape` Data 节点新增 `_host_tensor_as_model_input=true`；
- `Gather` / `Unsqueeze` / `ConcatV2` / 中间 shape `Reshape` 中满足条件的节点被标记到 `DNN_VM_HOST_CPU`；
- 日志中出现 `Mark data node host_shape as host model input`。
