# ACL GEMM 样例使用指导

## 功能描述

该样例对比演示三种 ACL 接口执行 GEMM 计算：
- **aclblasGemmEx**（已废弃）：通过已废弃的 ACLBLAS 接口执行 GEMM
- **aclopExecuteV2("GEMM")**（已废弃）：通过已废弃的 ACLOP 接口直接调用 GEMM 算子
- **aclnnMatmul + aclnnMuls + aclnnAdd**（推荐）：通过 ACLNN 组合完成 GEMM 计算

样例使用相同输入数据，依次执行三种接口，自动比较精度并打印 `max_error`。

## 接口废弃说明

| 接口类型       | 状态     | 说明                                         |
|---------------|---------|----------------------------------------------|
| ACLBLAS       | 已废弃   | `aclblasGemmEx` 等接口已废弃，不建议新开发使用 |
| ACLOP         | 已废弃   | `aclopExecuteV2` 等接口已废弃，不建议新开发使用 |
| ACLNN         | 推荐     | 新开发场景应优先使用 ACLNN 接口               |

## 目录结构

```text
├── scripts
│   ├── build.sh                        // sample 编译脚本
│   ├── run.sh                          // sample 运行脚本
├── src
│   ├── CMakeLists.txt                  // 编译配置脚本
│   ├── sample_acl_gemm.cpp             // ACL GEMM 样例实现文件
├── CMakeLists.txt                      // 编译脚本，调用 src 目录下的 CMakeLists 文件
```

## 环境准备

- 通过安装指导 [环境准备](../../../docs/build.md#2-安装软件包) 正确安装 `toolkit` 和 `ops` 包。
- 设置环境变量（假设包安装在 `/usr/local/Ascend/`）：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

- `SOC_VERSION` 为可选环境变量，未设置时默认使用 `Ascend910B3`。如需指定芯片版本，可执行：

```bash
export SOC_VERSION=Ascend910B3
```

## 构建运行

1. 进入样例脚本目录：

```bash
cd examples/acl/4_sample_acl_gemm/scripts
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

执行成功后，屏幕输出包含如下关键日志：

```text
[INFO] ACL GEMM sample starts
[INFO] Running ACLBLAS GEMM...
[INFO] Running ACLOP GEMM...
[INFO] Running ACLNN GEMM...
[INFO] Comparing results...
max_error: 0
[INFO] VERIFICATION PASSED
[INFO] SAMPLE PASSED
```