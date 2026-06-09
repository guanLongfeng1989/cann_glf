# ArgsUpdater 地址刷新自定义算子样例

## 样例概述

- 构图入口：`GE`
- 算子编成语言：`Triton`（预编译为 npubin）
- 编译方式：`.cpp` 编译 host 侧 custom op，npubin 由 runtime 动态加载
- 模型下沉能力：`支持`（AIR → ATC → OM → ACL 离线执行）
- 核心链路：`Triton kernel 预编译为 npubin -> GE 交付件 -> 进程内构图 -> Session::RunGraph 在线执行 / ATC 离线编译 -> ACL 模型执行`
- 与其他 sample 的区别：本样例聚焦 `ArgsUpdater` 接口与 `MallocReadOnlyDevArgs` 配合实现地址刷新，避免每次执行重新分配 device 侧 kernel args，从而提升重复执行性能。

本样例展示 `ArgsUpdater` 地址刷新机制的完整链路：以 Triton Add 算子为例，输入 shape 为 `[4096, 4096]` float32（16M 元素，64MB），定义两个功能相同的算子——`AddRefreshOp`（实现 `ArgsUpdater` 接口）和 `AddNoRefreshOp`（不实现），通过 `Session::RunGraph` 在线执行对比两者的性能差异，同时支持 AIR → ATC → OM → ACL 离线执行链路。

`ArgsUpdater` 的核心思想：首次执行时通过 `MallocReadOnlyDevArgs` 在 device 侧分配一块只读的 kernel args 内存，后续重复执行时由 `UpdateHostArgs` 回调仅刷新 args 中的地址字段（输入/输出 tensor 指针），而无需重新分配 device 内存。这消除了每轮执行时 device 内存分配和 H2D 拷贝的开销，在高频执行场景下可带来显著的性能提升。

## 适用场景

- 想了解 `ArgsUpdater` + `MallocReadOnlyDevArgs` 地址刷新机制的实现方式和性能收益。
- 想看 Triton kernel 预编译为 npubin 后，通过 `aclrtLaunchKernelWithHostArgs` 在 GE 自定义算子中调用的完整流程。
- 想对比有/无地址刷新两种实现在高频执行下的性能差异。
- 想了解自定义算子同时支持在线（`Session::RunGraph`）和离线（AIR → ATC → OM → ACL）两条执行链路。
- 不适合用于了解 Ascend C kernel 编译或三类自定义算子（shape buffer）的用法。

## 前置依赖

### CANN

- 已正确安装并配置 CANN 环境，例如执行过 `source ${ASCEND_HOME_PATH}/set_env.sh`。
- 当前环境具备 `ACL`、`GE`、`Graph` 相关头文件与库。
- 参考 [安装指导](../../../docs/build.md#2-安装软件包) 完成 toolkit 和 ops 包安装。

### 框架与插件

- 本样例不依赖 PyTorch、TensorFlow 或 TorchAir。
- `add_custom_kernel/add_custom_kernel.py` 中的 Triton kernel 需提前编译为 `add_kernel.npubin`（本样例假设 npubin 已预编译并放置于运行目录下）。

### 环境变量

- `ASCEND_HOME_PATH`
- `ASCEND_CUSTOM_OPP_PATH` 会在 `run.sh` 中自动追加为当前 sample 的 `output/`

### 额外依赖

- `cmake`
- `g++`
- `atc`（离线编译链路需要）

## 快速运行

在 `examples/custom_op/args_refresh_add_custom` 目录下执行：

### 推荐方式

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
bash run.sh
```

`run.sh` 会自动完成 configure、build、install，并把 `output/` 追加到 `ASCEND_CUSTOM_OPP_PATH`。脚本依次执行以下 5 个步骤：

1. 编译自定义算子交付件和执行程序
2. 运行 `session_run`（在线性能对比）
3. 运行 `graph_build` 导出 AIR 模型
4. 使用 ATC 将 AIR 转换为 OM
5. 运行 `model_exec` 执行离线 OM 模型

若运行成功，终端会打印类似：

```text
[Perf] input shape: [4096, 4096], float32, 64MB
[Perf] rounds: 100
[Perf] With    ArgsUpdater: xxx ms (avg xxx ms/round)
[Perf] Without ArgsUpdater: xxx ms (avg xxx ms/round)
[Perf] Speedup: xxx x
```

### 分步方式

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
cmake --install build
export ASCEND_CUSTOM_OPP_PATH="$(pwd)/output:$ASCEND_CUSTOM_OPP_PATH"

# 在线执行：性能对比
cd build
./args_refresh_session_run

# 离线链路：导出 AIR
cd ../output
../build/args_refresh_graph_build

# 离线链路：ATC 转换
atc --model=./single_add.air --framework=1 --output=./single_add --soc_version=Ascend910B1

# 离线链路：ACL 执行
cd ../build
./args_refresh_model_exec ../output/single_add.om
cd ..
```

其中 `export ASCEND_CUSTOM_OPP_PATH="$(pwd)/output:$ASCEND_CUSTOM_OPP_PATH"` 用于将自定义算子包根目录加入环境变量，随后 GE 会按 `output/op_graph/lib/<os>/<arch>/libcust_opapi.so` 规则加载交付件。

## 目录结构与关键文件

```text
args_refresh_add_custom
├── CMakeLists.txt
├── README.md
├── run.sh
├── add_custom_kernel
│   └── add_custom_kernel.py          // Triton Add kernel 源码（预编译为 npubin）
├── ge
│   ├── add_custom.h                  // AddRefreshOp / AddNoRefreshOp proto 定义
│   └── custom_op.cpp                 // 两个算子的 Execute、ArgsUpdater、InferShape 等实现
├── session_run
│   └── main.cc                       // 进程内构图，Session::RunGraph 在线性能对比
├── graph_build
│   └── main.cc                       // GE IR 构图并导出 AIR 文件
└── model_exec
    └── main.cc                       // ACL 加载 OM 并执行
```

重点文件：

- `ge/custom_op.cpp`
  自定义算子的核心主流程。`AddRefreshOp` 同时实现 `EagerExecuteOp`、`ArgsUpdater`、`ShapeInferOp` 和 `PortableOp`；`AddNoRefreshOp` 仅实现 `EagerExecuteOp`、`ShapeInferOp` 和 `PortableOp`。两者 `Execute` 逻辑相同：加载 npubin、分配输出 tensor、通过 `MallocReadOnlyDevArgs` 分配 device 侧 args、调用 `aclrtLaunchKernelWithHostArgs` 发起 kernel。区别在于 `AddRefreshOp` 额外实现了 `UpdateHostArgs` 回调，在后续执行时仅刷新 args 中的地址字段，避免重新分配 device 内存。
- `ge/add_custom.h`
  构图侧算子 proto 定义，注册 `AddRefreshOp` 和 `AddNoRefreshOp`。
- `add_custom_kernel/add_custom_kernel.py`
  Triton Add kernel 源码，按 `BLOCK_SIZE=1024` 做 element-wise 加法，预编译为 `add_kernel.npubin`。
- `session_run/main.cc`
  构建两张图（分别使用 `AddRefreshOp` 和 `AddNoRefreshOp`），通过 `Session::RunGraph` 执行并进行 100 轮性能对比。
- `graph_build/main.cc`
  使用 GE IR 构建包含 `AddRefreshOp` 的单算子图并导出为 `single_add.air`。
- `model_exec/main.cc`
  使用 ACL API 加载 OM 模型并执行推理，验证离线链路正确性。
- `run.sh`
  串起编译、在线执行、离线导出、ATC 转换和 ACL 执行的完整流程。

## 核心链路

### 在线执行（Session::RunGraph）

1. `session_run/main.cc` 构建两张图：`refresh_graph`（使用 `AddRefreshOp`）和 `no_refresh_graph`（使用 `AddNoRefreshOp`），输入 shape 均为 `[4096, 4096]` float32。
2. `ge/custom_op.cpp` 中 `Execute` 回调在首次执行时加载 npubin，通过 `ctx->MallocOutputTensor(...)` 分配输出 tensor，再通过 `ctx->MallocReadOnlyDevArgs(...)` 将 `TritonAddArgs` 结构体拷贝到 device 侧只读内存。
3. `AddRefreshOp` 额外实现 `UpdateHostArgs` 回调：在后续执行时，GE 框架调用此回调，算子从 `ctx->GetKernelArgs(kPlacementHost, 0)` 获取 host 侧 args 指针，直接刷新其中的输入/输出 tensor 地址，无需重新调用 `MallocReadOnlyDevArgs`。
4. `AddNoRefreshOp` 未实现 `ArgsUpdater`，每次执行都需重新分配 device 侧 args 并做 H2D 拷贝。
5. 两者均通过 `aclrtLaunchKernelWithHostArgs` 发起 Triton kernel 执行。
6. 执行完成后，`session_run/main.cc` 统计并打印两者的总耗时和加速比。

### 离线执行（AIR → ATC → OM → ACL）

1. `graph_build/main.cc` 使用 GE IR 构建包含 `AddRefreshOp` 的图，调用 `graph.SaveToFile(...)` 导出 `single_add.air`。
2. `run.sh` 调用 `atc` 将 AIR 转换为 `single_add.om`。
3. `model_exec/main.cc` 使用 ACL API（`aclmdlLoadFromFile` + `aclmdlExecute`）加载并执行 OM 模型，验证输出正确性。

### ArgsUpdater + MallocReadOnlyDevArgs 机制

```
首次执行:
  Execute()
    ├─ MallocReadOnlyDevArgs(&args, sizeof(args))  → 分配 device 侧只读 args 内存
    ├─ 填充 TritonAddArgs { x_ptr, y_ptr, z_ptr, n_elements, grid_x, ... }
    └─ aclrtLaunchKernelWithHostArgs(dev_args)      → kernel 执行

后续执行 (AddRefreshOp):
  UpdateHostArgs(ctx)
    ├─ GetKernelArgs(kPlacementHost, 0)             → 获取 host 侧 args 指针
    └─ 仅刷新 args->x_ptr / y_ptr / z_ptr           → 更新 tensor 地址

  Execute()
    └─ aclrtLaunchKernelWithHostArgs(dev_args)      → 复用已有 device args，无需重新分配
```

`MallocReadOnlyDevArgs` 在首次执行时将 args 结构体拷贝到 device 侧并缓存；后续执行时 `UpdateHostArgs` 仅更新 host 侧 args 中的地址字段，GE 框架负责将变更同步到 device 侧，避免了每轮执行的 device 内存分配和完整 H2D 拷贝开销。

## 构建产物

- `output/op_graph/lib/linux/x86_64/libcust_opapi.so`
  Linux x86_64 环境下 GE 使用的自定义算子交付件；aarch64 环境对应 `output/op_graph/lib/linux/aarch64/libcust_opapi.so`。
- `output/op_graph/include/add_custom.h`
  构图侧可直接使用的算子 proto 头文件。
- `build/args_refresh_session_run`
  在线执行的性能对比程序（`Session::RunGraph`）。
- `build/args_refresh_graph_build`
  AIR 模型导出程序。
- `build/args_refresh_model_exec`
  OM 离线执行程序（ACL API）。
- `output/single_add.air`
  GE IR 导出的中间表示文件。
- `output/single_add.om`
  ATC 编译后的离线模型文件。

## 结果校验

成功时可观察到：

- `output/op_graph/lib/<os>/<arch>/libcust_opapi.so` 已生成。
- `output/op_graph/include/add_custom.h` 已生成。
- `session_run` 终端输出包含 `[Perf] Speedup: xxx x`，且 `With ArgsUpdater` 耗时低于 `Without ArgsUpdater`。
- `graph_build` 终端输出包含 `Generate Graph1 Success`。
- `output/single_add.air` 和 `output/single_add.om` 已生成。
- `model_exec` 终端输出包含 `Model executed successfully` 和输出值（输入全为 1.0，输出应为 2.0）。

若失败，优先检查：

- `ASCEND_HOME_PATH` 是否已设置并已正确 `source` CANN 环境。
- `ASCEND_CUSTOM_OPP_PATH` 是否已包含当前 sample 的 `output/`。
- `output/op_graph/lib/<os>/<arch>/libcust_opapi.so` 和 `output/op_graph/include/add_custom.h` 是否已生成。
- `add_kernel.npubin` 是否已预编译并放置于运行目录（`build/` 或 `output/`）下。
- 当前环境是否具备可用 NPU。

## 注意事项 / 限制

- `add_kernel.npubin` 需提前通过 Triton 编译生成，本样例不包含自动编译 Triton kernel 的步骤。
- ATC 转换时 `--soc_version` 当前固定为 `Ascend910B1`，如目标芯片不同需调整 `run.sh`。
- 性能对比结果受 NPU 型号、系统负载等因素影响，加速比仅供参考。
- `session_run` 中 `ge.graphRunMode` 设置为 `1`（即 `PRIORITY_GRAPH` 模式），确保走在线执行链路。
- `AddRefreshOp` 和 `AddNoRefreshOp` 的 kernel 逻辑完全相同，性能差异仅来自 args 分配策略。

## 附录

### 算子规格

| 项目 | 内容 |
| --- | --- |
| 算子类型 | `AddRefreshOp` / `AddNoRefreshOp` |
| 输入 | `x`, `y` |
| 输出 | `z` |
| 输入 shape | `[4096, 4096]` |
| 输出 shape | `[4096, 4096]` |
| 输入数据类型 | `float32` |
| 输出数据类型 | `float32` |
| 格式 | `ND` |
| kernel 名称 | `add_kernel`（Triton，预编译为 npubin） |
| BLOCK_SIZE | `1024` |

### ArgsUpdater 接口说明

| 接口 | 所属类 | 用途 |
| --- | --- | --- |
| `EagerExecuteOp::Execute` | `AddRefreshOp` / `AddNoRefreshOp` | 首次执行：加载 npubin、分配输出、分配 device args、发起 kernel |
| `ArgsUpdater::UpdateHostArgs` | `AddRefreshOp` | 后续执行：获取 host 侧 args，刷新 tensor 地址字段 |
| `ShapeInferOp::InferShape` | `AddRefreshOp` / `AddNoRefreshOp` | 编译期输出 shape 推导（与输入相同） |
| `ShapeInferOp::InferDataType` | `AddRefreshOp` / `AddNoRefreshOp` | 编译期输出 dtype 推导（与输入相同） |
| `PortableOp::Serialize` | `AddRefreshOp` / `AddNoRefreshOp` | 将 npubin 序列化到 AIR 中，支持离线编译 |
| `PortableOp::Deserialize` | `AddRefreshOp` / `AddNoRefreshOp` | 从 AIR/OM 中反序列化 npubin |
