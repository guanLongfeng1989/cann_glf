# ArgsUpdater Add Custom Python 实现样例

本目录是 `examples/custom_op/args_refresh_add_custom/python` 的最小 Python 自定义算子执行样例，用于验证 GE 可以加载 Python `EagerExecuteOp` 自定义算子，并由 Python 回调复用同级 C++ 样例的 Ascend C kernel 发起 `acl.rt.launch_kernel`。

## 范围

- 自定义算子原型仍使用 C++ `REG_OP` 注册：`AddPythonCustomOp`，并在 C++ 侧注册最小 shape/data type 推导
- 算子实现使用 Python `EagerExecuteOp.execute(ctx)`
- 构图和执行入口暂时使用 C++ `Session::RunGraph`
- Ascend C kernel 复用 `../cpp/add_custom_kernel/add_custom.asc`
- `execute` 中分配输出、通过 C++ helper 复用同级 C++ 样例的 RTC loader 编译/加载 kernel、使用 `acl.rt.malloc`/`acl.rt.memcpy` 准备 device args，并调用 `acl.rt.launch_kernel`
- 暂不使用 Python 脚本调 C++ 动态库构图；后续补齐 Python 自定义算子原型定义/构图能力后，再切回 Python 脚本入口
- 不做 ArgsUpdater 地址刷新优化、性能对比或精度校验

复用的 `add_custom.asc` 每个 block 固定处理 1024 个 `float`，kernel 入参中没有 `n_elements`，因此本样例输入 shape 固定为 `[1024]`。

## 目录

```text
args_refresh_add_custom
├── cpp
│   ├── add_custom_kernel
│   │   └── add_custom.asc             # 本样例复用的 Ascend C kernel
│   └── ge
│       └── utils
│           ├── rtc_kernel_loader.h     # C++ 样例的 RTC loader 接口
│           └── rtc_kernel_loader.cpp   # C++ 样例的 RTC 编译/加载实现
└── python
    ├── CMakeLists.txt
    ├── run.sh
    ├── ge
    │   ├── add_custom.h                # REG_OP 原型定义和 infer 注册，供 C++ 构图入口直接包含
    │   ├── add_custom.py               # Python EagerExecuteOp 实现和 launch_kernel 调用
    │   └── kernel_loader.cpp           # ctypes C ABI wrapper，向 Python 返回 func_handle
    └── session_run
        └── main.cc                     # C++ 构图和执行入口
```

## 运行

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
cd examples/custom_op/args_refresh_add_custom/python
bash run.sh
```

成功时可以看到类似输出：

```text
[PythonCustomOp] loaded kernel source=.../cpp/add_custom_kernel/add_custom.asc, kernel=add_custom
[PythonCustomOp] loaded kernel loader=.../build/libadd_python_custom_kernel_loader.so, source=.../cpp/add_custom_kernel/add_custom.asc, kernel=add_custom
[PythonCustomOp] AddPythonCustomOp.execute called
[PythonCustomOp] x shape=[1024], dtype=0, addr=0x...
[PythonCustomOp] y shape=[1024], dtype=0, addr=0x...
[PythonCustomOp] z shape=[1024], dtype=0, addr=0x...
[PythonCustomOp] stream=0x...
[PythonCustomOp] kernel args addr=0x..., size=24, num_blocks=1
[PythonCustomOp] acl.rt.launch_kernel ret=0
[Sample] graph added, graph_id=0
[Sample] run_graph finished, outputs=1
```

## 说明

这里的 `AddPythonCustomOp` 使用 Python 完成 host 侧调度：读取输入/输出地址、通过 `acl.rt.malloc` 分配 device args，再用 `acl.rt.memcpy` 将 host args 拷贝到 device 侧，并通过 ACL Python runtime 下发 `add_custom` kernel。`ge/kernel_loader.cpp` 只保留 `ctypes` 需要的 C ABI wrapper，内部复用 `../cpp/ge/utils/rtc_kernel_loader.cpp` 读取 `add_custom.asc`、调用 `aclrtc` 编译、通过 `aclrtBinaryLoadFromData` 加载并向 Python 返回 `func_handle`。当前阶段 C++ 代码还承担 `REG_OP` 原型声明、shape/data type 推导注册、构图和执行入口；真正的算子执行入口在 `ge/add_custom.py` 的 `execute(ctx)` 中。

后续 Python 侧支持自定义算子原型定义和构图后，可以把 `session_run/main.cc` 替换为 Python 脚本入口，届时不再需要 C++ 构图样例。
