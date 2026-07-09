# ArgsUpdater Add Custom Python 实现样例

本目录是 `examples/custom_op/args_refresh_add_custom/python` 的最小 Python 自定义算子执行样例，用于验证 GE 可以加载 Python `EagerExecuteOp` 自定义算子，并由 Python 回调复用同级 C++ 样例的 Ascend C kernel 发起 `acl.rt.launch_kernel`。

## 范围

- 自定义算子原型仍使用 C++ `REG_OP` 注册：`AddPythonCustomOp`，并在 C++ 侧注册最小 shape/data type 推导
- 算子实现使用 Python `EagerExecuteOp.execute(ctx)`
- 构图和执行入口暂时使用 C++ `Session::RunGraph`
- Ascend C kernel 复用 `../cpp/add_custom_kernel/add_custom.asc`，由 `run.sh` 调用 `bisheng -c` 编译为 `build/add_custom.o`
- `execute` 中分配输出，通过 ACL Python runtime 加载 `add_custom.o` 获取 `func_handle`，使用 `acl.rt.malloc`/`acl.rt.memcpy` 准备 device args，并调用 `acl.rt.launch_kernel`
- 暂不使用 Python 脚本调 C++ 动态库构图；后续补齐 Python 自定义算子原型定义/构图能力后，再切回 Python 脚本入口
- 不做 ArgsUpdater 地址刷新优化、性能对比或精度校验

复用的 `add_custom.asc` 每个 block 固定处理 1024 个 `float`，kernel 入参中没有 `n_elements`，因此本样例输入 shape 固定为 `[1024]`。

## 目录

```text
args_refresh_add_custom
├── cpp
│   └── add_custom_kernel
│       └── add_custom.asc             # 本样例复用的 Ascend C kernel
└── python
    ├── CMakeLists.txt
    ├── run.sh
    ├── ge
    │   ├── add_custom.h                # REG_OP 原型定义和 infer 注册，供 C++ 构图入口直接包含
    │   ├── add_custom.py               # Python EagerExecuteOp 实现和 launch_kernel 调用
    └── session_run
        └── main.cc                     # C++ 构图和执行入口
```

## 运行

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
cd examples/custom_op/args_refresh_add_custom/python
bash run.sh
```

可通过 `ADD_CUSTOM_NPU_ARCH` 覆盖 `bisheng --npu-arch` 中的架构号，默认值为 `2201`：

```bash
ADD_CUSTOM_NPU_ARCH=2201 bash run.sh
```

成功时可以看到类似输出：

```text
[INFO] Step 2/3: compile Ascend C kernel, npu_arch=dav-2201
[PythonCustomOp] loaded kernel binary=.../build/add_custom.o, kernel=add_custom
[PythonCustomOp] AddPythonCustomOp.execute called
[PythonCustomOp] x shape=[1024], dtype=0, addr=0x...
[PythonCustomOp] y shape=[1024], dtype=0, addr=0x...
[PythonCustomOp] z shape=[1024], dtype=0, addr=0x...
[PythonCustomOp] stream=0x...
[PythonCustomOp] kernel args addr=0x..., size=24, num_blocks=1
[PythonCustomOp] acl.rt.launch_kernel ret=0
[Sample] graph added, graph_id=0
[Sample] run_graph finished, outputs=1
[PythonCustomOp] unload kernel binary
```

## 说明

这里的 `AddPythonCustomOp` 使用 Python 完成 host 侧调度：读取输入/输出地址、通过 `acl.rt.malloc` 分配 device args，再用 `acl.rt.memcpy` 将 host args 拷贝到 device 侧，并通过 ACL Python runtime 下发 `add_custom` kernel。`run.sh` 负责调用 `bisheng -c` 将 `add_custom.asc` 编译为 `build/add_custom.o`；`ge/add_custom.py` 在执行期读取该 `.o` 文件，通过 `acl.rt.create_binary`、`acl.rt.binary_load`、`acl.rt.binary_get_function` 获取 `func_handle`。当前阶段 C++ 代码还承担 `REG_OP` 原型声明、shape/data type 推导注册、构图和执行入口；真正的算子执行入口在 `ge/add_custom.py` 的 `execute(ctx)` 中。

后续 Python 侧支持自定义算子原型定义和构图后，可以把 `session_run/main.cc` 替换为 Python 脚本入口，届时不再需要 C++ 构图样例。
