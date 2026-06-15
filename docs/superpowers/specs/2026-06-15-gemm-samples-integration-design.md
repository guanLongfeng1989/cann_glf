# 简介

## 目的

本文档描述 ACL GEMM 示例整合的设计需求。目标是将三个独立的 GEMM 示例（ACLBLAS、ACLOP、ACLNN）整合为一个统一的示例，便于在同一运行上下文中对比演示三种接口。

读者：GE 示例开发人员、SE 检视人员。

## 范围

本文档包括：
- 目录结构整合设计
- 代码结构设计（函数封装、主流程）
- README 文档设计
- 构建配置设计

本文档不包括：
- 三种接口的内部实现细节（保持原有逻辑）
- 新增功能特性（仅整合，不扩展）

# 总体概述

## 软件概述

### 项目介绍

本项目是对 `examples/acl/` 下三个 GEMM 示例的整合重构。原示例分别演示 ACLBLAS（已废弃）、ACLOP（已废弃）和 ACLNN（推荐）三种接口。SE 检视意见建议整合为一个示例，在同一运行上下文中演示并自动比较精度。

### 产品环境介绍

本示例是 GE ACL 示例套件的组成部分，位于 `examples/acl/4_sample_acl_gemm/`，与其他示例（Resnet50、Qwen LLM）共享 `common/` 公共代码和构建脚本。

## 软件功能

整合后的示例提供以下功能：
1. 使用相同输入数据（seed=42）依次执行三种 GEMM 接口
2. 自动比较三种接口的计算结果，输出 `max_error` 和是否通过
3. 在 README 中明确标注接口废弃状态和推荐路径

## 设计约束

1. ACLBLAS 和 ACLOP 接口已废弃，仅作演示用途，不建议新开发使用
2. ACLBLAS 和 ACLOP 需要 atc 编译 OM 文件，ACLNN 不需要
3. 三种接口使用相同的输入数据，便于精度比较
4. 不生成 result.bin 文件，仅输出屏幕打印结果

## 假设和依赖关系

1. 依赖 CANN toolkit 和 ops 包已正确安装
2. 依赖环境变量 `ASCEND_HOME_PATH` 已设置（或使用默认路径 `/usr/local/Ascend/cann`）
3. SOC_VERSION 为可选环境变量（未设置时默认 `Ascend910B3`）

# 特性需求分析&设计

## 整体介绍

将三个独立示例整合为 `4_sample_acl_gemm/`，通过函数封装三种接口实现，在主函数中统一初始化、执行并比较精度。

## 功能需求

### 功能需求1：目录整合

1. 介绍

删除 `5_sample_aclop_gemm/` 和 `6_sample_aclnn_gemm/` 目录，将原有 `4_sample_aclblas_gemm/` 重命名为 `4_sample_acl_gemm/`。

2. 输入

三个独立示例目录：
- `examples/acl/4_sample_aclblas_gemm/`
- `examples/acl/5_sample_aclop_gemm/`
- `examples/acl/6_sample_aclnn_gemm/`

3. 处理

- 删除 `5_sample_aclop_gemm/` 和 `6_sample_aclnn_gemm/` 目录
- 重命名 `4_sample_aclblas_gemm/` 为 `4_sample_acl_gemm/`
- 更新 `examples/acl/README.md`，移除原三个 GEMM 示例链接，添加整合后示例链接

4. 输出

整合后的目录结构：
```text
4_sample_acl_gemm/
├── scripts/
│   ├── build.sh
│   ├── run.sh
├── src/
│   ├── CMakeLists.txt
│   ├── sample_acl_gemm.cpp
├── CMakeLists.txt
├── README.md
```

### 功能需求2：代码整合

1. 介绍

将三种接口的实现封装为独立函数，在主函数中统一初始化、执行并比较精度。

2. 输入

三个独立的实现文件：
- `sample_aclblas_gemm.cpp`（276 行）
- `sample_aclop_gemm.cpp`（352 行）
- `sample_aclnn_gemm.cpp`（291 行）

3. 处理

- 提取公共辅助函数：`CheckAcl`、`CheckAclnn`、`EnsureDir`、`WriteGemmJson`、`CompileSingleOpOm`、`FloatToFp16`、`GenerateInputs`、`FreeDeviceMem`
- 封装三种接口实现函数：`RunAclblasGemm`、`RunAclopGemm`、`RunAclnnGemm`
- 新增精度比较函数：`CompareResults`
- 设计主函数流程：
  - 编译 OM（为 ACLBLAS/ACLOP 准备）
  - ACL 初始化、设置设备、创建 stream
  - 生成相同输入数据
  - 依次执行三种接口，收集结果
  - 比较精度，打印 max_error 和是否通过
  - 清理资源

4. 输出

整合后的 `sample_acl_gemm.cpp`（约 500-600 行）。

### 功能需求3：README 文档

1. 介绍

编写整合后的 README 文档，明确标注接口废弃状态和推荐路径。

2. 输入

原三个示例的 README 文档。

3. 处理

- 功能描述部分：对比演示三种接口，标注废弃状态
- 接口废弃说明：表格明确标注 ACLBLAS/ACLOP 已废弃，ACLNN 推荐
- 环境准备：保留原有说明
- 构建运行：保留原有说明
- 预期输出：更新为整合后的输出格式

4. 输出

整合后的 `README.md`（约 60-70 行）。

## 非功能需求

### 可维护性

- 公共辅助函数集中放置，便于维护
- 三种接口实现函数职责明确，便于单独修改

### 可测试性

- 精度比较逻辑内嵌主程序，无需外部验证脚本
- 预期输出明确，便于验证

### 可移植性

- 保留原有 SOC_VERSION 环境变量支持
- 保留原有架构检测逻辑（build.sh）

## 性能

### 模型编译时长

不涉及编译性能优化，示例代码仅执行单算子计算。

### OM大小和加载占用内存

不涉及 OM 大小优化，示例仅生成临时 OM 文件。

### 执行性能

三种接口依次执行，性能对比不在本示例范围内。

## 接口设计

### 新增/修改接口描述

不涉及新增/修改公共接口，仅整合示例代码。

### 接口检查项

不涉及公共接口变更。

## 软件设计

### 关键数据结构

无新增数据结构，使用原有 `std::vector<uint16_t>` 存储输入/输出数据。

### 关键技术/算法

精度比较算法：
- 逐元素比较三种接口的输出（FP16 二进制）
- 计算最大误差：将 FP16 转换为 FP32，逐元素比较差值
- 预期 max_error=0（相同输入、相同计算公式）

### 流程设计

```dot
digraph main_flow {
    "编译 OM" [shape=box];
    "ACL 初始化" [shape=box];
    "生成输入数据" [shape=box];
    "执行 ACLBLAS" [shape=box];
    "执行 ACLOP" [shape=box];
    "执行 ACLNN" [shape=box];
    "比较精度" [shape=box];
    "打印结果" [shape=box];
    "清理资源" [shape=box];

    "编译 OM" -> "ACL 初始化";
    "ACL 初始化" -> "生成输入数据";
    "生成输入数据" -> "执行 ACLBLAS";
    "执行 ACLBLAS" -> "执行 ACLOP";
    "执行 ACLOP" -> "执行 ACLNN";
    "执行 ACLNN" -> "比较精度";
    "比较精度" -> "打印结果";
    "打印结果" -> "清理资源";
}
```

### 对子模块的修改

不涉及子模块修改，仅整合示例代码。

### 错误处理

#### 系统错误

- ACL API 调用失败：通过 `CheckAcl` 和 `CheckAclnn` 函数检查返回值，打印错误信息并终止
- atc 编译失败：打印错误信息并终止
- 内存分配失败：通过 `aclrtMalloc` 返回值检查，打印错误信息并终止

#### 接口错误

不涉及公共接口错误码变更。

## 安全检查

### 编码军规

遵循 GE 编码规范：
- 使用 Google 开源代码规范
- if/for/while 语句使用大括号
- 优先使用 `GetPeerInDataAnchorsPtr` 等不返回智能指针的接口

### 编码检查项

不涉及资源生命周期管理（示例代码生命周期为进程级）。
不涉及创建新线程。

## 兼容性检查

不涉及 OM 兼容性，示例代码仅演示单算子调用。

## DT设计

### 测试边界

测试入口：`bash run.sh`
测试出口：屏幕输出验证（max_error=0，VERIFICATION PASSED）

### 测试设计

| 测试类别 | 关键测试项               | 测试方法       | 用例类型 |
|---------|-------------------------|---------------|---------|
| 功能     | 三种接口依次执行         | 运行示例       | ST      |
| 功能     | 精度比较正确             | 验证 max_error | ST      |
| 功能     | README 废弃说明正确      | 文档检查       | ST      |
| 构建     | build.sh 正常编译        | 运行 build.sh  | ST      |
| 构建     | SOC_VERSION 环境变量支持 | 设置环境变量   | ST      |

### 测试框架设计

当前测试框架满足要求，无需新增测试类。

## 验收标准

1. `bash build.sh` 正常编译，生成 `main` 可执行文件
2. `bash run.sh` 正常执行，屏幕输出包含：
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
3. README 文档包含接口废弃说明表格
4. `5_sample_aclop_gemm/` 和 `6_sample_aclnn_gemm/` 目录已删除
5. `examples/acl/README.md` 已更新，链接指向整合后示例