# ACLNN GEMM 样例使用指导

## 功能描述

该样例演示 GEMM 计算的推荐替代路径，计算公式为 `C = alpha * A * B + beta * C`。

样例使用 `aclnnMatmul`、两次 `aclnnMuls` 和 `aclnnAdd` 组合完成计算，不依赖 `model/` 目录、OM 文件或 `atc` singleop 编译流程。

## 目录结构

```text
├── output
│   ├── result.bin                      // 运行结果文件
├── scripts
│   ├── build.sh                        // sample 编译脚本
│   ├── run.sh                          // sample 运行脚本
├── src
│   ├── CMakeLists.txt                  // 编译配置脚本
│   ├── sample_aclnn_gemm.cpp           // ACLNN GEMM 样例实现文件
├── CMakeLists.txt                      // 编译脚本，调用 src 目录下的 CMakeLists 文件
```

## 环境准备

- 通过安装指导 [环境准备](../../../docs/build.md#2-安装软件包) 正确安装 `toolkit` 和 `ops` 包。
- 设置环境变量（假设包安装在 `/usr/local/Ascend/`）：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

- `SOC_VERSION` 为可选环境变量。ACLNN 样例本身不调用 `atc`，通常无需设置；如需配合三路一致性验证，可执行：

```bash
export SOC_VERSION=Ascend910B3
```

## 构建运行

1. 进入样例脚本目录：

```bash
cd examples/acl/6_sample_aclnn_gemm/scripts
```

2. 编译程序：

```bash
bash build.sh
```

3. 运行程序：

```bash
bash run.sh
```

## 预期输出

执行成功后，样例会生成 `../output/result.bin`，屏幕输出包含如下关键日志：

```text
[INFO] ACLNN GEMM sample starts
[INFO] SAMPLE PASSED
```

## 三路一致性验证

在 `examples/acl` 目录下执行三路一致性验证脚本：

```bash
cd examples/acl
SOC_VERSION=Ascend910B3 bash scripts/verify_gemm_samples.sh
```

验证通过时，脚本会对比 ACLBLAS、ACLOP 和 ACLNN 三个 GEMM 样例的 `result.bin`。脚本按 FP16 二进制结果逐元素比较，当前固定输入下三路输出完全一致，并输出 `max_error=0`。
