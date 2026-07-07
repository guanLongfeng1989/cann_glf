# 同一进程加载多个包含同名自定义算子模型的模型级 Registry 隔离样例

## 样例概述

本样例基于 `compilable_add_custom` 扩展，展示在**同一进程**中**并发加载**两个包含**同名但实现不同**的自定义算子（`AddCustom`）的模型，并通过 GE 框架的**模型级 CustomOpRegistry 隔离**机制保证两个模型各自使用独立的算子实现。两个模型同时驻留在内存中，验证并发加载场景下的隔离效果。

- 构图入口：`GE构图 + ATC离线编译`
- 算子编程语言：`Ascend C`
- 编译方式：`RTC算子运行时编译`
- 模型下沉能力：`支持下沉om离线模型`
- 核心差异：两个模型中的 `AddCustom` 算子使用不同的 Ascend C kernel 实现
  - **Model A (Variant A)**：`z = x + y`
  - **Model B (Variant B)**：`z = (x + y) + x`（即 `2x + y`）

## 模型级 Registry 隔离机制

GE 框架在加载包含自定义算子的 OM 模型时，会自动为每个模型创建独立的 `CustomOpRegistry` 实例：

1. 每个 OM 文件中嵌入了各自的自定义算子 SO 二进制
2. 框架通过内容哈希（content-addressed）机制加载 SO，不同内容的 SO 获得独立的 `dlopen` 句柄
3. 每个模型的 `CustomOpRegistry` 持有自己的 SO 句柄、creator 映射和算子实例
4. 两个模型中同名的 `AddCustom` 算子解析到各自的实现，互不干扰

此机制完全由框架内部自动完成，用户无需调用额外 API。

## 适用场景

- 需要在同一进程中并发加载多个包含同名自定义算子但实现不同的模型
- 想验证多模型并发驻留内存时模型级 Registry 隔离机制是否正常工作
- 基于 `compilable_add_custom` 了解多模型自定义算子场景

## 前置依赖

### CANN

- 已正确安装并配置 CANN 环境，例如执行过 `source ${ASCEND_HOME_PATH}/set_env.sh`
- `atc` 命令可用
- 当前环境具备 `ACL`、`GE`、`Graph` 相关头文件与库
- 参考 [安装指导](../../../docs/build.md#2-安装软件包) 完成 toolkit 和 ops 包安装

### 环境变量

- `ASCEND_HOME_PATH`
- `ASCEND_CUSTOM_OPP_PATH` 会在 `run.sh` 中按 variant 自动设置

### 额外依赖

- `cmake`
- `g++`

## 快速运行

在 `examples/custom_op/multi_model_custom_op` 目录下执行：

### 推荐方式

```bash
bash run.sh
```

### 分步方式

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"

cd output
../build/multi_model_graph_build
cd ..

# ATC 编译 Model A（使用 Variant A 自定义算子）
export ASCEND_CUSTOM_OPP_PATH="$(pwd)/output/variant_a:${ASCEND_CUSTOM_OPP_PATH:-}"
atc --model="$(pwd)/output/model_a.air" --framework=1 \
    --output="$(pwd)/output/model_a" --soc_version=Ascend910B1

# ATC 编译 Model B（使用 Variant B 自定义算子）
export ASCEND_CUSTOM_OPP_PATH="$(pwd)/output/variant_b:${ASCEND_CUSTOM_OPP_PATH:-}"
atc --model="$(pwd)/output/model_b.air" --framework=1 \
    --output="$(pwd)/output/model_b" --soc_version=Ascend910B1

# 执行两个模型
cd build
./multi_model_exec ../output/model_a.om ../output/model_b.om
cd ..
```

## 目录结构与关键文件

```text
multi_model_custom_op
├── CMakeLists.txt
├── README.md
├── run.sh
├── ge
│   ├── add_custom.h                       // AddCustom 共享 proto 定义
│   ├── add_custom_kernel_add.cpp          // Variant A kernel: z = x + y
│   ├── add_custom_kernel_double_add.cpp   // Variant B kernel: z = (x+y) + x
│   ├── custom_op.cpp                      // CompilableOp/PortableOp/ShapeInferOp 实现
│   └── utils
│       ├── compile_utils.cpp              // 编译辅助（kernel 文件名通过编译宏参数化）
│       └── kernel_binary_map_utils.cpp    // 多 bin 序列化/反序列化
├── graph_build
│   └── main.cc                            // 生成 model_a.air 和 model_b.air
└── model_exec
    └── main.cc                            // 加载两个 OM 并执行，验证隔离效果
```

重点文件：

- `ge/add_custom_kernel_add.cpp`
  Variant A 的 Ascend C kernel 源码，实现标准向量加法 `z = x + y`。
- `ge/add_custom_kernel_double_add.cpp`
  Variant B 的 Ascend C kernel 源码，实现 `z = (x + y) + x`。
- `ge/custom_op.cpp`
  两个变体共享的自定义算子主流程，与 `compilable_add_custom` 一致。
- `ge/utils/compile_utils.cpp`
  通过 `KERNEL_SOURCE_FILENAME` 编译宏参数化 kernel 源码文件名，使两个变体各自读取不同的 kernel 源码。
- `graph_build/main.cc`
  构造两个相同结构的 Add 图并分别导出为 `model_a.air` 和 `model_b.air`。
- `model_exec/main.cc`
  在同一进程中并发加载两个 OM（两个模型同时驻留内存），依次执行后依次卸载，对比输出验证 Registry 隔离效果。

## 核心链路

1. CMake 构建两个 `libcust_opapi.so`（Variant A 和 Variant B），各自链接不同的 kernel 源码文件名
2. `graph_build/main.cc` 构造两个图并导出 `model_a.air` 和 `model_b.air`
3. `atc` 分别将两个 AIR 离线编译为 OM，每次使用不同的 `ASCEND_CUSTOM_OPP_PATH` 指向对应变体的交付件
4. `model_exec/main.cc` 在同一进程中**并发加载**两个 OM 模型（先加载 A 和 B，再依次执行，最后依次卸载）：
   - 加载 ModelA → 加载 ModelB → 执行 ModelA → 执行 ModelB → 卸载 ModelA → 卸载 ModelB
   - Model A 输入全 1.0f → 期望输出 3.0f（add1: 1+1=2, add2: 2+1=3）
   - Model B 输入全 1.0f → 期望输出 7.0f（add1: 2*1+1=3, add2: 2*3+1=7）
5. 验证两个模型输出不同，证明并发加载场景下 Registry 隔离仍然生效

## 构建产物

- `output/variant_a/op_graph/lib/<os>/<arch>/libcust_opapi.so`
  Variant A 自定义算子交付件（kernel: `z = x + y`）
- `output/variant_b/op_graph/lib/<os>/<arch>/libcust_opapi.so`
  Variant B 自定义算子交付件（kernel: `z = (x+y) + x`）
- `output/model_a.air` / `output/model_b.air`
  构图程序导出的 AIR 文件
- `output/model_a.om` / `output/model_b.om`
  ATC 离线编译生成的 OM 离线模型文件
- `build/multi_model_graph_build`
  构图程序
- `build/multi_model_exec`
  多模型执行程序

## 结果校验

成功时可观察到：

- `output/model_a.air` 和 `output/model_b.air` 已生成
- `output/model_a.om` 和 `output/model_b.om` 已生成
- 终端输出包含：
  - `[ModelA] First element of output: 3.000000`
  - `[ModelB] First element of output: 7.000000`
  - `SUCCESS: Two models with same op name 'AddCustom' produced different outputs, model-level registry isolation is working!`

## 注意事项 / 限制

- `run.sh` 当前固定 `soc_version=Ascend910B1`，如需适配其他产品请按实际环境调整
- 两个变体的 `libcust_opapi.so` 输出名相同，但分别放在 `variant_a/` 和 `variant_b/` 目录下
- ATC 编译时需要分别设置 `ASCEND_CUSTOM_OPP_PATH` 指向对应变体的 OPP 目录
- 模型级 Registry 隔离是框架自动行为，不需要用户代码做任何特殊处理
