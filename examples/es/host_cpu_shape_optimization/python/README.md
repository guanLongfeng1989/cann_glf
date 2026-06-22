# Host CPU Shape 调度优化 ES Python 样例

## 功能描述

本样例通过 ES Python 构图模拟前端已打标的 Host shape 输入，验证 Host CPU 调度优化链路：

```text
host_shape(Data, _host_tensor=true)
  -> Gather -> Unsqueeze -> ConcatV2 -> Reshape(shape tensor)
  -> 作为 data 的 Reshape shape 输入
```

其中 `host_shape` 通过 `attr_scope({"_host_tensor": True})` 设置 Data 节点私有属性，用于模拟 TF 在线路径或 TorchAir CPU placement 输入打标后的效果。

## 使用方法

```bash
source /usr/local/Ascend/cann/set_env.sh
cd ge_7059/examples/es/host_cpu_shape_optimization/python

bash run_sample.sh -t sample_and_run_python
```

建议打开图 dump 后检查编译后图：

```bash
export DUMP_GE_GRAPH=2
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=0
bash run_sample.sh -t sample_and_run_python
```

检查点：

- `host_shape` Data 节点保留 `_host_tensor=true`；
- pass 后 `host_shape` Data 节点新增 `_host_tensor_as_model_input=true`；
- shape 链中满足小 shape 条件的算子被分配到 `DNN_VM_HOST_CPU`；
- 日志中出现 `Mark data node host_shape as host model input`。
