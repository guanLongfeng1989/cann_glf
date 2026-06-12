# ACL GEMM 三路样例设计文档

## 简介

### 目的

本文档描述 `examples/acl` 下新增 ACL GEMM 三路样例的需求与设计。目标读者包括 GE 示例维护者、ACL 接口使用者和后续迁移 `aclblas` / `aclop` 到 `aclnn` 的开发者。

### 范围

本文档覆盖以下内容：

- 新增 `aclblasGemmEx`、`aclopExecuteV2("GEMM")`、`aclnn` 组合接口 3 个 FP16 GEMM 样例。
- 3 个样例使用相同输入、相同 GEMM 参数，并提供跨样例结果一致性校验。
- 更新 `examples/acl/README.md`，补充新增样例入口。

本文档不覆盖以下内容：

- 不修改 GE 编译器、运行时、模型序列化或公共 API。
- 不覆盖 INT8、BF16、FP32、GEMV、NZ 格式或转置 GEMM。
- 不做性能对比，不新增 GE 主流程 UT / ST。

## 总体概述

### 软件概述

#### 项目介绍

`aclblas` 和 `aclop` 已废弃，推荐使用 `aclnn` 接口替代。GE 仓当前 `examples/acl` 已提供模型加载与执行类样例，但缺少面向 GEMM 接口迁移的最小可运行示例。本需求新增 3 个独立样例，用相同 FP16 GEMM 输入分别展示旧接口、底层 `aclop` 路径和推荐 `aclnn` 组合路径。

#### 产品环境介绍

本需求属于 GE 仓 `examples/acl` 用户态样例，不参与 GE 编译与执行主流程。样例依赖 CANN Toolkit / OPS 包提供 ACL、ACLOP、ACLBLAS 和 ACLNN 相关头文件与动态库。运行环境需要昇腾 AI 处理器和已正确配置的 `ASCEND_HOME_PATH`。

### 软件功能

新增 3 个样例目录：

- `examples/acl/4_sample_aclblas_gemm`：演示 `aclblasGemmEx` 调用。
- `examples/acl/5_sample_aclop_gemm`：演示 `aclopExecuteV2("GEMM")` 调用。
- `examples/acl/6_sample_aclnn_gemm`：演示 `aclnnMatmul + aclnnMuls + aclnnAdd` 组合调用。

新增跨样例验证脚本，统一构建、运行 3 个样例，并比较输出结果是否完全一致。

目录和文件命名如下：

```text
examples/acl/
├── README.md
├── scripts/
│   └── verify_gemm_samples.sh
├── 4_sample_aclblas_gemm/
│   ├── README.md
│   ├── CMakeLists.txt
│   ├── model/
│   │   ├── gemm_fp16.json
│   │   └── *.om
│   ├── output/
│   │   └── result.bin
│   ├── scripts/
│   │   ├── build.sh
│   │   └── run.sh
│   └── src/
│       ├── CMakeLists.txt
│       └── sample_aclblas_gemm.cpp
├── 5_sample_aclop_gemm/
│   ├── README.md
│   ├── CMakeLists.txt
│   ├── model/
│   │   ├── gemm_fp16.json
│   │   └── *.om
│   ├── output/
│   │   └── result.bin
│   ├── scripts/
│   │   ├── build.sh
│   │   └── run.sh
│   └── src/
│       ├── CMakeLists.txt
│       └── sample_aclop_gemm.cpp
└── 6_sample_aclnn_gemm/
    ├── README.md
    ├── CMakeLists.txt
    ├── output/
    │   └── result.bin
    ├── scripts/
    │   ├── build.sh
    │   └── run.sh
    └── src/
        ├── CMakeLists.txt
        └── sample_aclnn_gemm.cpp
```

`model/`、`output/` 和 `build/` 目录为样例运行或构建时产物目录，不提交生成的 `.om`、`result.bin` 或构建中间产物。若需要保留空目录，可使用 `.gitkeep`。

### 设计约束

- 数据类型固定为 FP16。
- GEMM 参数固定为 `M=N=K=64`、`alpha=2.0`、`beta=2.0`、`transA=N`、`transB=N`。
- 3 个样例必须使用固定 seed 生成相同 `A`、`B`、`C` 输入。
- 结果校验要求严格一致，`max_error == 0`。
- 每个样例保持 `examples/acl` 既有样例格式，包含 `README.md`、`CMakeLists.txt`、`src/` 和 `scripts/`。
- 源文件命名必须与样例目录一致：`sample_aclblas_gemm.cpp`、`sample_aclop_gemm.cpp`、`sample_aclnn_gemm.cpp`。
- 可执行文件统一命名为 `main`，输出到各自样例目录的 `out/main`，保持现有 ACL 样例风格。
- 样例内部不引入跨样例源码依赖，跨样例比较由统一验证脚本完成。

### 假设和依赖关系

- 已安装 CANN Toolkit / OPS，且 `source /usr/local/Ascend/cann/set_env.sh` 后可找到 ACL / ACLNN 头文件和动态库。
- `atc` 可用于 `aclop` 样例生成 singleop OM。
- 运行环境具备可用昇腾设备。
- `aclblas` 和 `aclop` 样例执行前均需要准备 GEMM singleop OM，并通过 `aclopSetModelDir` 指向 OM 目录。
- `aclblas` 和 `aclop` 样例编译 singleop OM 时使用 `--op_select_implmode=high_precision` 和 `--precision_mode=must_keep_origin_dtype`，避免精度路径差异。
- `aclblas` 和 `aclop` 样例的 singleop OM 产物固定放在各自样例目录的 `model/` 子目录下，避免使用 `/tmp` 导致多用户冲突或残留污染。

## 特性 1 需求分析与设计

### 整体介绍

本特性在 `examples/acl` 新增 3 个 GEMM 样例，分别展示废弃接口、底层 `aclop` 接口和推荐 `aclnn` 替代接口。3 个样例独立构建、独立运行、独立输出结果文件。统一验证脚本负责串联 3 个样例，并比较三路输出是否完全一致。

### 功能需求

#### ACLBLAS GEMM 样例

1. 介绍

`4_sample_aclblas_gemm` 用于展示旧 `aclblasGemmEx` 接口的 FP16 GEMM 调用方式。该样例作为迁移前接口参考。

2. 输入

- 输入来源：样例内固定 seed 生成。
- 输入数量：矩阵 `A`、`B`、`C` 各 1 个。
- 输入形状：`A[64,64]`、`B[64,64]`、`C[64,64]`。
- 输入类型：FP16。
- 标量参数：`alpha=2.0`、`beta=2.0`。
- 转置参数：`transA=N`、`transB=N`。

3. 处理

- 初始化 ACL、设置 device、创建 stream。
- 生成 GEMM singleop JSON。
- 在 `examples/acl/4_sample_aclblas_gemm/model/` 下生成 GEMM singleop JSON 和 OM。
- 调用 `atc --singleop` 生成 singleop OM，参数包含 `--op_select_implmode=high_precision` 和 `--precision_mode=must_keep_origin_dtype`。
- 调用 `aclopSetModelDir("../model")` 设置 OM 目录。
- 固定 seed 生成相同 host FP32 输入，并转换为 FP16。
- 将 `A`、`B`、`C`、`alpha`、`beta` 拷贝到 device。
- 调用 `aclblasGemmEx` 执行 `C_out = alpha * A * B + beta * C`。
- 同步 stream，将结果回拷到 host。
- 将 FP16 结果写入 `output/result.bin`。

4. 输出

- 输出文件：`examples/acl/4_sample_aclblas_gemm/output/result.bin`。
- 输出内容：`64 * 64` 个 FP16 结果。
- 失败输出：打印失败阶段、接口名和错误码，进程返回非 0。
- 固定文件命名：源文件为 `src/sample_aclblas_gemm.cpp`，singleop JSON 为 `model/gemm_fp16.json`，运行结果为 `output/result.bin`。

#### ACLOP GEMM 样例

1. 介绍

`5_sample_aclop_gemm` 用于展示 `aclopExecuteV2("GEMM")` 直接调用路径。该样例作为 `aclblasGemmEx` 底层执行路径参考。

2. 输入

输入参数与 ACLBLAS GEMM 样例保持一致。

3. 处理

- 初始化 ACL、设置 device、创建 stream。
- 生成 GEMM singleop JSON。
- 在 `examples/acl/5_sample_aclop_gemm/model/` 下生成 GEMM singleop JSON 和 OM。
- 调用 `atc --singleop` 生成 singleop OM，参数包含 `--op_select_implmode=high_precision` 和 `--precision_mode=must_keep_origin_dtype`。
- 调用 `aclopSetModelDir("../model")` 设置 OM 目录。
- 创建 `aclTensorDesc`、`aclDataBuffer` 和 `aclopAttr`。
- 调用 `aclopExecuteV2("GEMM")` 执行 GEMM。
- 同步 stream，将结果回拷到 host。
- 将 FP16 结果写入 `output/result.bin`。

4. 输出

- 输出文件：`examples/acl/5_sample_aclop_gemm/output/result.bin`。
- 输出内容：`64 * 64` 个 FP16 结果。
- 失败输出：打印失败阶段、接口名和错误码，进程返回非 0。
- 固定文件命名：源文件为 `src/sample_aclop_gemm.cpp`，singleop JSON 为 `model/gemm_fp16.json`，运行结果为 `output/result.bin`。

#### ACLNN GEMM 样例

1. 介绍

`6_sample_aclnn_gemm` 用于展示推荐替代路径。该样例使用 ACLNN 组合接口实现与 `aclblasGemmEx` 相同的 GEMM 语义。

2. 输入

输入参数与 ACLBLAS GEMM 样例保持一致。

3. 处理

- 初始化 ACL、设置 device、创建 stream。
- 固定 seed 生成相同 host FP32 输入，并转换为 FP16。
- 将 `A`、`B`、`C` 拷贝到 device，额外分配 `Out` 输出缓冲区。
- 创建 `aclTensor` 和 `aclScalar`。
- 按 Plan-first 模式依次获取 `aclnnMatmul`、`aclnnMuls(alpha)`、`aclnnMuls(beta)`、`aclnnAdd` 的 workspace size 和 executor。
- 分配单个共享 workspace，大小取各 op workspace 最大值。
- 顺序执行 `Matmul -> Muls(alpha) -> Muls(beta) -> Add`。
- 同步 stream，将结果回拷到 host。
- 将 FP16 结果写入 `output/result.bin`。

4. 输出

- 输出文件：`examples/acl/6_sample_aclnn_gemm/output/result.bin`。
- 输出内容：`64 * 64` 个 FP16 结果。
- 失败输出：打印失败阶段、接口名和错误码，进程返回非 0。
- 固定文件命名：源文件为 `src/sample_aclnn_gemm.cpp`，运行结果为 `output/result.bin`。

#### 跨样例一致性验证

1. 介绍

统一验证脚本用于证明 3 个样例在相同输入下输出完全一致。

2. 输入

- 三个样例各自生成的 `output/result.bin`。
- 验证脚本可选择自动构建并运行 3 个样例。

3. 处理

- 顺序执行 3 个样例的 `scripts/build.sh` 和 `scripts/run.sh`。
- 检查 3 个输出文件是否存在，大小是否均为 `64 * 64 * sizeof(fp16)`。
- 逐元素读取 FP16 结果的 `uint16` 二进制值并做 bit 级比较。
- 比较 `ACLBLAS vs ACLNN`、`ACLOP vs ACLNN`、`ACLBLAS vs ACLOP`。

4. 输出

- 校验通过：打印三路 `max_error=0` 和 `SAMPLE PASSED`，返回 0。
- 校验失败：打印首个不一致元素下标和两侧 `uint16` 值，返回非 0。

### 非功能需求

#### 可维护性

- 每个样例保持独立，不共享私有源码，降低示例理解成本。
- 目录结构和脚本风格对齐 `examples/acl` 既有样例。
- ACLNN 样例代码以 `tests/aclnn_muls_debug` 的 Plan-first 实现为参考，但删除调试测试中的非示例输出。

#### 可测试性

- 每个样例可独立构建和运行。
- 跨样例验证脚本提供一键验收入口。
- 输出文件固定，便于自动化脚本检查。

#### 可移植性

- 编译路径优先使用 `ASCEND_HOME_PATH`。
- 未设置环境变量时沿用既有样例默认路径 `/usr/local/Ascend/cann`。
- 不区分芯片型号；`aclop` 样例的 `soc_version` 通过脚本参数或环境变量配置，默认值在 README 中说明。

#### 可靠性

- 所有 ACL / ACLOP / ACLNN 调用均检查返回值。
- 资源创建失败时释放已创建资源。
- 输出文件写入失败时返回非 0。

#### 平台化要求

本需求仅调用 CANN 用户态接口，不修改 GE 平台化逻辑，不在 GE 主流程中区分芯片。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 不适用 | 本需求不修改 GE 静态 Shape 编译、内存复用、模型加载或执行流程，仅新增 examples。 |
| 动态 Shape | 不适用 | 本需求固定 GEMM shape，不涉及 GE 动态 Shape lowering、调度或动态内存分配。 |
| 动态 Shape 静态子图（图拆分） | 不适用 | 本需求不涉及 `DavinciModelCreate`、`DavinciModelCreateV2` 或 v2 到 v1 边界数据传递。 |
| 离线场景（atc 编译） | 不适用 | 除 `aclblas` 和 `aclop` 样例运行时生成 singleop OM 外，不影响 atc 编译流程、OM 结构或序列化。 |
| 在线场景（框架适配） | 不适用 | 本需求不影响 TorchAir、TF Adapter 或 session 级编译执行流程。 |

### 性能

#### 模型编译时长

不涉及 GE 模型编译流程。`aclblas` 和 `aclop` 样例运行时调用 `atc --singleop` 会产生样例自身准备耗时，该耗时不计入 GE 编译性能影响。

#### OM 大小和加载占用内存

不修改 OM 产物结构，不影响模型加载占用内存。`aclblas` 和 `aclop` 样例生成的 singleop OM 位于各自样例的 `model/` 目录，仅用于样例运行。

#### 执行性能

不涉及 GE 执行态调度。样例中的 GEMM 执行耗时不作为性能验收指标。

### 接口设计

#### 新增/修改接口描述

不新增或修改 GE 对外接口、模块接口或组件接口。

#### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审，评审需关注接口兼容和接口约束 | 否 |
| 接口说明 | 是否需要补充资料说明 | 否 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值等的说明 | 否 |
| 接口兼容 | 接口行为兼容性，修改前后行为是否发生变化，是否要通知相关组件 | 否 |
| 接口兼容 | 接口有无兼容性，新接口在老版本上是否能正常工作 | 否 |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | 否 |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 否 |
| 接口约束 | 是否需要设计单独的测试用例 | 否 |

### 软件设计

#### 关键数据结构

- Host 输入：`std::vector<float>` 用于固定 seed 生成输入，再转换为 FP16。
- Device 输入：`dA`、`dB`、`dC`。
- Device 输出：ACLBLAS / ACLOP 复用 `dC`，ACLNN 使用独立 `dOut`。
- ACLNN 描述：`aclTensor`、`aclScalar`、`aclOpExecutor`。
- ACLOP 描述：`aclTensorDesc`、`aclDataBuffer`、`aclopAttr`。

#### 关键技术/算法

- GEMM 公式：`C_out = alpha * A * B + beta * C`。
- 数据生成：固定 seed 生成 `[-1.0, 1.0]` 范围 FP32 输入，再转换为 FP16，保证 3 个样例输入一致。
- ACLNN 组合：`Matmul -> Muls(alpha) -> Muls(beta) -> Add`。
- 结果比较：逐元素比较 3 个 FP16 输出，要求 `max_error == 0`。

#### 流程设计

单样例流程：

1. 初始化 ACL。
2. 准备输入数据。
3. 分配 device 内存并拷贝输入。
4. 调用对应接口执行 GEMM。
5. 同步 stream 并回拷结果。
6. 写入 `output/result.bin`。
7. 释放资源并退出。

跨样例验证流程：

1. 进入每个样例目录执行 `scripts/build.sh`。
2. 进入每个样例目录执行 `scripts/run.sh`。
3. 校验 3 个输出文件存在且大小一致。
4. 逐元素比较 3 个输出文件。
5. 输出比较结果和最终 `SAMPLE PASSED` / `SAMPLE FAILED`。

#### 对子模块的修改

- 新增 `examples/acl/4_sample_aclblas_gemm`。
- 新增 `examples/acl/5_sample_aclop_gemm`。
- 新增 `examples/acl/6_sample_aclnn_gemm`。
- `4_sample_aclblas_gemm` 和 `5_sample_aclop_gemm` 包含 `model/` 目录，用于存放运行时生成的 GEMM singleop JSON 和 OM。
- 新增跨样例验证脚本。
- 更新 `examples/acl/README.md`。

新增文件清单：

| 文件 | 作用 |
|------|------|
| `examples/acl/scripts/verify_gemm_samples.sh` | 一键构建、运行并比较 3 个 GEMM 样例输出。 |
| `examples/acl/4_sample_aclblas_gemm/README.md` | ACLBLAS GEMM 样例说明。 |
| `examples/acl/4_sample_aclblas_gemm/CMakeLists.txt` | ACLBLAS GEMM 样例顶层 CMake 入口。 |
| `examples/acl/4_sample_aclblas_gemm/scripts/build.sh` | ACLBLAS GEMM 样例构建脚本。 |
| `examples/acl/4_sample_aclblas_gemm/scripts/run.sh` | ACLBLAS GEMM 样例运行脚本。 |
| `examples/acl/4_sample_aclblas_gemm/src/CMakeLists.txt` | ACLBLAS GEMM 源码构建配置。 |
| `examples/acl/4_sample_aclblas_gemm/src/sample_aclblas_gemm.cpp` | ACLBLAS GEMM 样例实现。 |
| `examples/acl/5_sample_aclop_gemm/README.md` | ACLOP GEMM 样例说明。 |
| `examples/acl/5_sample_aclop_gemm/CMakeLists.txt` | ACLOP GEMM 样例顶层 CMake 入口。 |
| `examples/acl/5_sample_aclop_gemm/scripts/build.sh` | ACLOP GEMM 样例构建脚本。 |
| `examples/acl/5_sample_aclop_gemm/scripts/run.sh` | ACLOP GEMM 样例运行脚本。 |
| `examples/acl/5_sample_aclop_gemm/src/CMakeLists.txt` | ACLOP GEMM 源码构建配置。 |
| `examples/acl/5_sample_aclop_gemm/src/sample_aclop_gemm.cpp` | ACLOP GEMM 样例实现。 |
| `examples/acl/6_sample_aclnn_gemm/README.md` | ACLNN GEMM 样例说明。 |
| `examples/acl/6_sample_aclnn_gemm/CMakeLists.txt` | ACLNN GEMM 样例顶层 CMake 入口。 |
| `examples/acl/6_sample_aclnn_gemm/scripts/build.sh` | ACLNN GEMM 样例构建脚本。 |
| `examples/acl/6_sample_aclnn_gemm/scripts/run.sh` | ACLNN GEMM 样例运行脚本。 |
| `examples/acl/6_sample_aclnn_gemm/src/CMakeLists.txt` | ACLNN GEMM 源码构建配置。 |
| `examples/acl/6_sample_aclnn_gemm/src/sample_aclnn_gemm.cpp` | ACLNN GEMM 样例实现。 |

运行时产物清单：

| 路径 | 生成方 | 是否提交 | 说明 |
|------|--------|----------|------|
| `examples/acl/4_sample_aclblas_gemm/model/gemm_fp16.json` | `sample_aclblas_gemm.cpp` 或 `run.sh` | 否 | `aclblas` 路径 singleop JSON。 |
| `examples/acl/4_sample_aclblas_gemm/model/*.om` | `atc --singleop` | 否 | `aclblas` 路径 GEMM singleop OM。 |
| `examples/acl/4_sample_aclblas_gemm/output/result.bin` | `sample_aclblas_gemm.cpp` | 否 | `aclblas` FP16 GEMM 输出。 |
| `examples/acl/5_sample_aclop_gemm/model/gemm_fp16.json` | `sample_aclop_gemm.cpp` 或 `run.sh` | 否 | `aclop` 路径 singleop JSON。 |
| `examples/acl/5_sample_aclop_gemm/model/*.om` | `atc --singleop` | 否 | `aclop` 路径 GEMM singleop OM。 |
| `examples/acl/5_sample_aclop_gemm/output/result.bin` | `sample_aclop_gemm.cpp` | 否 | `aclop` FP16 GEMM 输出。 |
| `examples/acl/6_sample_aclnn_gemm/output/result.bin` | `sample_aclnn_gemm.cpp` | 否 | `aclnn` FP16 GEMM 输出。 |

不修改 GE compiler、runtime、graph_metadef、parser 等主流程模块，因此不需要更新模块级架构文档。

#### 错误处理

##### 系统错误

- ACL 初始化失败、设置 device 失败、创建 stream 失败：打印错误码并退出。
- device 内存分配失败：释放已分配资源并退出。
- 文件创建或写入失败：打印文件路径并退出。
- `atc` 执行失败：打印命令和返回码并退出。

##### 接口错误

- ACL / ACLOP / ACLNN 返回失败：打印接口名、阶段和错误码。
- 结果文件缺失、大小不匹配或内容不一致：验证脚本打印诊断信息并返回非 0。

### 安全检查

#### 编码军规

本需求不处理外部输入网络数据，不新增线程、进程常驻资源或权限相关逻辑。样例脚本仅在样例目录下生成构建产物、singleop OM 和结果文件。

#### 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| 是否涉及资源生命周期管理（如线程池、内存池等） | 样例涉及 ACL device 内存、stream、descriptor、executor 等短生命周期资源，需在样例退出前释放。 | 是 |
| 是否创建新线程 | 不创建新线程。 | 否 |

### 兼容性检查

本需求不修改 GE 运行时、OM 格式或公共 API，不影响老 OM 在新版本下执行。新增样例依赖 CANN 环境中相关接口可用；若目标环境已移除 `aclblas` 或 `aclop` 废弃接口，对应旧接口样例可能无法运行，README 需明确其迁移参考属性。

### DT 设计

#### 测试边界

- 测试入口：3 个样例的 `scripts/build.sh` / `scripts/run.sh`，以及统一验证脚本。
- 测试出口：3 个样例均生成 `output/result.bin`，统一验证脚本输出 `SAMPLE PASSED`。
- 打桩模块：无。

#### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | 3 个样例可独立构建运行 | 分别执行 `bash build.sh && bash run.sh` | 手工样例验收 |
| 精度 | 3 路输出完全一致 | 执行统一验证脚本，检查 `max_error == 0` | 手工样例验收 |
| 兼容性 | `ASCEND_HOME_PATH` 和默认路径 | 在 README 中说明环境准备，脚本按既有样例方式查找 CANN | 手工样例验收 |
| 特性交叉 | 不影响 GE 主流程 | 按特性交叉分析表检查 | 文档检查 |

#### 测试框架设计

当前需求为 example 样例，不纳入 GE UT / ST 框架。统一验证脚本满足本样例的功能与精度验收要求。

### 验收标准

- `examples/acl/4_sample_aclblas_gemm`、`examples/acl/5_sample_aclop_gemm`、`examples/acl/6_sample_aclnn_gemm` 均可独立构建并运行。
- 3 个样例均生成 `output/result.bin`。
- 统一验证脚本完成构建、运行和比较，最终输出 `SAMPLE PASSED`。
- `ACLBLAS vs ACLNN`、`ACLOP vs ACLNN`、`ACLBLAS vs ACLOP` 的 `max_error` 均为 0。
- `examples/acl/README.md` 包含 3 个新增样例入口。
- 每个样例 README 说明背景、目录结构、环境准备、构建运行、预期输出和接口废弃 / 替代关系。

## 设计文档检查结果

- [x] 跨特性交叉影响：已按 `docs/guidelines/cross_feature_check.md` 逐场景分析。本方案仅新增 `examples/acl` 样例，不修改静态 Shape、动态 Shape、动态图拆分、离线编译产物或在线框架适配流程。
- [x] 关键特性设计原则：已加载 `docs/architecture/architecture.md`，确认 GE 主职责为图编译与执行。本方案不修改 compiler、runtime、graph_metadef 等主流程模块，不突破既有架构约束。
- [x] 模板覆盖：已按 `docs/guidelines/design_document_template.md` 覆盖简介、总体概述、需求分析、非功能需求、性能、接口设计、软件设计、安全、兼容性、DT 设计和验收标准。
