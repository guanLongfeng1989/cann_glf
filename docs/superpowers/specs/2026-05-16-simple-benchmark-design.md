# ACLBLAS vs ACLNN 极简性能对比测试设计文档

**日期：** 2026-05-16
**状态：** 草案
**作者：** AI Assistant

---

## 简介

### 目的
本文档描述 `simple_benchmark` 独立测试工具的软件需求和设计。该工具用于对比 aclblas 接口与 aclnn 接口在两个典型场景下的性能差异和精度一致性。

读者：aaclnn SE、迁移方案决策者、性能分析工程师。

### 范围
**包括：**
- GEMM 场景：aclblasGemmEx vs aclnnGemm
- GEMV 场景：aclblasGemvEx vs aclnnAddmv
- 性能计时（ACL Event 计时）
- 精度一致性检查

**不包括：**
- 复杂的测试矩阵（多种尺寸、数据类型、转置组合）
- 完整的功能测试（边界条件、错误处理等）
- 与 GE 框架的集成

---

## 总体概述

### 项目介绍
本项目是一个独立的性能基准测试工具，用于在将 aclblas 迁移到 aclnn 过程中，获取关键场景的性能对比数据。它是对现有完整测试框架 `tests/aclblas_aclnn_migration/` 的补充，提供更轻量、更快速的性能验证能力。

### 产品环境介绍
本产品是独立的可执行程序，依赖：
- ACL 头文件和运行时库
- aclnn 头文件和库
- 昇腾 AI 硬件设备

```
[可执行程序 simple_benchmark]
    ↓ 调用
[ACL Runtime (aclrt)]   [ACLBLAS 接口]   [ACLNN 接口]
    ↓ 执行
[昇腾 NPU 硬件]
```

### 软件功能
1. **ACL 环境初始化/清理** - 初始化 aclrt，创建设备和 stream
2. **GEMM 性能对比测试** - 对比 aclblasGemmEx 和 aclnnGemm
3. **GEMV 性能对比测试** - 对比 aclblasGemvEx 和 aclnnAddmv
4. **精度一致性检查** - 验证两个接口的输出结果是否一致
5. **结果输出** - 以纯文本格式输出性能对比数据

### 设计约束
- **最小化原则** - 代码量尽可能少，结构简单
- **独立自包含** - 不依赖 GE 项目的其他代码
- **单文件实现** - 所有测试代码在一个 main.cpp 中
- **固定测试用例** - 硬编码测试参数，不提供配置选项

### 假设和依赖关系
- 假设 CANN 环境已正确配置
- 假设昇腾 NPU 设备可用（device id 0）
- 依赖 ACL 头文件：`acl/ops/acl_cblas.h`、`aclnn/acl_meta.h`、`aclnnop/aclnn_gemm.h`、`aclnnop/aclnn_addmv.h`

---

## 特性1：GEMM 性能对比测试需求分析&设计

### 整体介绍
对比 `aclblasGemmEx` 和 `aclnnGemm` 在 FP16 数据类型、512x512x512 矩阵尺寸、无转置、alpha=1.0/beta=1.0 条件下的性能。

### 功能需求

#### GEMM 测试执行
1. **介绍**
   - 执行 aclblasGemmEx 100 次，取平均耗时
   - 执行 aclnnGemm 100 次，取平均耗时
   - 对比两者输出结果，验证精度一致

2. **输入**
   - 矩阵 A：FP16，512x512，不转置 (N)
   - 矩阵 B：FP16，512x512，不转置 (N)
   - 矩阵 C：FP16，512x512，不转置 (N)
   - alpha：1.0 (FP16)
   - beta：1.0 (FP16)
   - 计算公式：C = alpha * A @ B + beta * C

3. **处理**
   - 在 Host 端生成随机输入数据
   - 将数据拷贝到 Device
   - 执行 ACLBLAS 路径 100 次，用 ACL Event 计时
   - 保存 ACLBLAS 输出结果
   - 重置输入数据
   - 执行 ACLNN 路径 100 次，用 ACL Event 计时
   - 保存 ACLNN 输出结果
   - 将结果拷贝回 Host
   - 对比两个结果的最大绝对误差

4. **输出**
   - aclblasGemmEx 平均耗时（毫秒）
   - aclnnGemm 平均耗时（毫秒）
   - 性能比（aclnn / aclblas）
   - 精度检查结果（通过/失败，最大误差值）

---

## 特性2：GEMV 性能对比测试需求分析&设计

### 整体介绍
对比 `aclblasGemvEx` 和 `aclnnAddmv` 在 FP16 数据类型、m=512/n=512 矩阵尺寸、A 不转置、alpha=1.0/beta=1.0 条件下的性能。

### 功能需求

#### GEMV 测试执行
1. **介绍**
   - 执行 aclblasGemvEx 100 次，取平均耗时
   - 执行 aclnnAddmv 100 次，取平均耗时
   - 对比两者输出结果，验证精度一致

2. **输入**
   - 矩阵 A：FP16，512x512，不转置 (N)
   - 向量 x：FP16，512 元素
   - 向量 y：FP16，512 元素
   - alpha：1.0 (FP16)
   - beta：1.0 (FP16)
   - 计算公式：y = alpha * A @ x + beta * y

3. **处理**
   - 在 Host 端生成随机输入数据
   - 将数据拷贝到 Device
   - 执行 ACLBLAS 路径 100 次，用 ACL Event 计时
   - 保存 ACLBLAS 输出结果
   - 重置输入数据
   - 执行 ACLNN 路径 100 次，用 ACL Event 计时
   - 保存 ACLNN 输出结果
   - 将结果拷贝回 Host
   - 对比两个结果的最大绝对误差

4. **输出**
   - aclblasGemvEx 平均耗时（毫秒）
   - aclnnAddmv 平均耗时（毫秒）
   - 性能比（aclnn / aclblas）
   - 精度检查结果（通过/失败，最大误差值）

---

## 非功能需求

### 可维护性
- 代码结构清晰，注释充分
- 遵循 Google C++ 编码规范
- 单个 main.cpp 文件，便于理解和修改

### 可测试性
- 测试用例固定，结果可复现
- 精度检查阈值明确（FP16 最大误差 < 1e-3）

### 可移植性
- 仅依赖标准 C++ 和 ACL 接口
- 可在支持 CANN 的任意平台编译运行

### 可靠性
- 检查所有 ACL 调用的返回值
- 资源正确释放（设备内存、stream、event 等）

### 平台化要求
不涉及芯片特定代码，完全通过 ACL 标准接口实现。

### 特性交叉分析
详见 [cross_feature_check.md](cross_feature_check.md)。本测试工具与 GE 核心功能完全独立，不涉及任何交叉特性。

---

## 性能

### 模型编译时长
不涉及，这是独立测试工具。

### OM大小和加载占用内存
不涉及，这是独立测试工具。

### 执行性能
测试工具本身的性能不是重点，重点是准确测量被测接口的性能。使用 ACL Event 计时确保测量精度。

---

## 接口设计

### 新增/修改接口描述
不涉及新增/修改接口，这是独立测试工具。

### 接口检查项
不适用。

---

## 软件设计

### 目录结构
```
simple_benchmark/
├── CMakeLists.txt          # CMake 构建配置
└── main.cpp                # 主程序文件（包含所有测试代码）
```

### 关键数据结构
无需复杂数据结构，主要使用：
- `aclrtStream` - ACL 流
- `aclrtEvent` - ACL 事件（用于计时）
- 原始指针 - 设备内存指针

### 关键技术/算法

#### ACL Event 计时
```cpp
aclrtEvent start, end;
aclrtEventCreate(&start);
aclrtEventCreate(&end);
aclrtEventRecord(start, stream);
// ... 执行算子 ...
aclrtEventRecord(end, stream);
aclrtEventSynchronize(end);
float elapsedMs;
aclrtEventElapsedTime(&elapsedMs, start, end);
```

#### FP16 精度检查
将 FP16 转换为 float 后计算绝对误差：
```cpp
float maxErr = 0.0f;
for (int i = 0; i < count; i++) {
    float f1 = aclFloat16ToFloat(result1[i]);
    float f2 = aclFloat16ToFloat(result2[i]);
    float err = fabs(f1 - f2);
    if (err > maxErr) maxErr = err;
}
bool ok = (maxErr < 1e-3f);
```

#### aclnn 两段式调用
1. `aclnnXxxGetWorkspaceSize` - 获取 workspace 大小并创建 executor
2. `aclnnXxx` - 实际执行

### 流程设计

#### 主流程
```
1. 初始化 ACL 环境
   └─ aclInit, aclrtSetDevice, aclrtCreateStream

2. 执行 GEMM 测试
   └─ 详见 GEMM 测试流程

3. 执行 GEMV 测试
   └─ 详见 GEMV 测试流程

4. 清理 ACL 环境
   └─ aclrtDestroyStream, aclrtResetDevice, aclFinalize

5. 输出结果
```

#### GEMM 测试流程
```
1. 分配设备内存
   ├─ A: 512x512 FP16
   ├─ B: 512x512 FP16
   ├─ C1: 512x512 FP16 (for aclblas)
   └─ C2: 512x512 FP16 (for aclnn)

2. 生成 Host 端随机数据并拷贝到 Device

3. ACLBLAS 性能测试 (100次迭代)
   ├─ Warmup: 10次（不计入统计）
   ├─ 创建 start/end event
   ├─ Record start event
   ├─ Loop 100次: aclblasGemmEx(...)
   ├─ Record end event
   ├─ Synchronize
   ├─ 计算平均耗时
   └─ 保存结果到 C1

4. ACLNN 性能测试 (100次迭代)
   ├─ 重置 C2 初始值
   ├─ Warmup: 10次（不计入统计）
   ├─ aclnnGemmGetWorkspaceSize(...)
   ├─ 分配 workspace
   ├─ 创建 start/end event
   ├─ Record start event
   ├─ Loop 100次: aclnnGemm(...)
   ├─ Record end event
   ├─ Synchronize
   ├─ 计算平均耗时
   ├─ 释放 workspace
   └─ 保存结果到 C2

5. 精度检查
   ├─ C1, C2 拷贝回 Host
   └─ 计算最大绝对误差

6. 释放设备内存
```

#### GEMV 测试流程
```
1. 分配设备内存
   ├─ A: 512x512 FP16
   ├─ x: 512 FP16
   ├─ y1: 512 FP16 (for aclblas)
   └─ y2: 512 FP16 (for aclnn)

2. 生成 Host 端随机数据并拷贝到 Device

3. ACLBLAS 性能测试 (100次迭代)
   └─ (类似 GEMM，调用 aclblasGemvEx)

4. ACLNN 性能测试 (100次迭代)
   └─ (类似 GEMM，调用 aclnnAddmv)

5. 精度检查
   └─ (类似 GEMM)

6. 释放设备内存
```

### 对子模块的修改
不涉及，这是独立测试工具。

### 错误处理

#### 系统错误
- 所有 ACL 调用检查返回值，失败则输出错误信息并退出
- 设备内存分配失败时清理已分配资源并退出

#### 接口错误
不涉及对外接口。

---

## 安全检查

### 编码军规
参考 编码军规.md

### 编码检查项

| **检查项** | **检查项说明** | **是否涉及** | **备注** |
|------------|----------------|--------------|----------|
| **是否涉及资源生命周期管理（如线程池、内存池等）** | 资源生命周期过长可能导致资源不足... | 是 | 管理设备内存、aclrtEvent、aclrtStream 等资源，生命周期为程序运行期，程序退出前释放 |
| **是否创建新线程** | 1）新创建的线程需要拷贝... | 否 | 单线程程序 |

---

## 兼容性检查
不涉及 OM 兼容性问题，这是独立测试工具。

---

## DT设计

### 测试边界
**测试入口：** 直接运行编译后的可执行程序
**测试出口：** 控制台输出，验证精度检查通过且性能数据合理
**打桩模块：** 无

### 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
|--------------|----------------|--------------|--------------|
| **功能** | 精度一致性检查 | 运行程序，检查输出的"精度检查"项是否为"通过" | ST |
| **性能** | 性能数据输出 | 运行程序，检查是否有合理的耗时输出 | ST |

### 测试框架设计
无需额外测试框架，本工具自身就是测试程序。

---

## 验收标准

1. **可编译：** 使用 CMake 能成功编译出可执行程序
2. **可运行：** 程序能正常执行，无崩溃
3. **精度通过：** GEMM 和 GEMV 测试的精度检查均为"通过"（最大误差 < 1e-3）
4. **输出完整：** 输出包含所有测试场景的性能数据
