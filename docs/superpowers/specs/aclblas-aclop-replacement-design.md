# aclblas 组合算子替换 & aclop 废弃迁移 设计文档

> **状态**: 草案
> **日期**: 2026-06-09
> **作者**: GE 团队
> **版本**: V1.0

---

# 简介

## 目的

本文档描述 GE (Graph Engine) 中 **aclblas 组合算子替换** 和 **aclop API 废弃迁移** 的软件需求与设计。目标读者包括 GE 开发团队、测试团队、以及依赖 aclblas/aclop 接口的上游组件团队。

本文档将作为需求评审、代码开发、DT 测试用例设计和最终验收的依据。

## 范围

### 包含内容

1. **aclblas 接口替换**：将 `libacl_cblas.so` 中的 BLAS Level 1/2/3 接口（GEMM/GEMV 系列）替换为以下两条技术路线之一或组合：
   - **aclnn 组合方案**：使用 aclnn 原子算子（aclnnMatmul / aclnnQuantMatmulV5 / aclnnMuls / aclnnAdd 等）组合替代
   - **ops-blas 库方案**：使用独立编译的 `libops_blas.so` 库（cuBLASLt 风格 API）替代
2. **aclop API 废弃**：分析 aclop 系列 API（aclopExecuteV2、aclopCreateHandle、aclopCompile 等）的消费者迁移路径，确保无 aclop 依赖

### 不包含内容

1. 非 BLAS 类的 aclblas 接口（如复数运算 aclblasCdotu 等）不在本次替换范围内
2. CANN 官方 aclop API 自身的代码删除（仅分析消费者迁移，aclop 实现层废弃另行规划）
3. 非昇腾平台的适配

---

# 总体概述

## 软件概述

### 项目介绍

本项目是 CANN GE 组件的技术债清理和能力升级项目，涉及两个相互关联的技术路线：

1. **aclblas 替换**：GE 图编译和运行时内部使用 aclblas 执行矩阵乘法类算子（GEMM/GEMV），aclblas 基于 aclopExecuteV2 实现，属于老旧的一次性执行模型。CANN 官方推荐使用 aclnn 两段式接口（GetWorkspaceSize + Execute），具有预编译优化、更低的运行时开销。
2. **aclop 废弃**：aclop 是 CANN 早期的单算子执行 API 基础设施层，已有更优的 aclnn 替代方案。aclop 的消费者（如 aclblas）需迁移到 aclnn 或 ops-blas。

本项目是一次替代性升级，目标是消除对 aclop 执行模型的依赖，提升 BLAS 类算子的执行性能和维护性。

### 产品环境介绍

GE 是 CANN 的图引擎，负责模型编译和运行时执行。本项目涉及的整体环境如下：

```
┌──────────────────────────────────────────────────────────┐
│                     前端框架 (PyTorch/TF)                  │
├──────────────────────────────────────────────────────────┤
│                     ACL / ACLNN 接口层                     │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────┐ │
│  │  aclblas    │  │   aclnn      │  │   ops-blas       │ │
│  │ (旧,待替换)  │  │ (新,组合方案) │  │ (新,独立库)       │ │
│  └──────┬──────┘  └──────┬───────┘  └────────┬─────────┘ │
│         │                │                    │           │
│  ┌──────▼────────────────▼────────────────────▼───────┐  │
│  │              aclop API 层 (待废弃)                   │  │
│  │         (aclopExecuteV2, aclopCreateHandle...)      │  │
│  └──────────────────────┬─────────────────────────────┘  │
│                         │                                │
│  ┌──────────────────────▼─────────────────────────────┐  │
│  │           GE 图编译器 & 运行时执行器                   │  │
│  │    Compiler → GraphBuilder → Runtime (v1/v2)       │  │
│  └────────────────────────────────────────────────────┘  │
│                         │                                │
├─────────────────────────▼────────────────────────────────┤
│                   Ascend NPU 硬件                         │
└──────────────────────────────────────────────────────────┘
```

**主要外部接口**：
- `acl/ops/acl_cblas.h` — 旧 aclblas 接口头文件（将被替换）
- `aclnnop/aclnn_matmul.h` 等 — aclnn 原子算子接口
- `cann_ops_blas.h` / `cann_ops_blasLt.h` — ops-blas 库接口

**依赖库**：
- 旧：`libacl_cblas.so`
- 新（aclnn 方案）：`ascendcl` + `acl_op_executor` + `nnopbase` + `opapi` + `opapi_nn`
- 新（ops-blas 方案）：`libops_blas.so`（独立编译）

## 软件功能

本项目需要实现的核心功能概述如下：

| 功能组 | 描述 |
|--------|------|
| **GEMM 替换** | aclblasGemmEx / aclblasHgemm → aclnnMatmul+Muls+Add 组合 或 ops-blas LtMatmul |
| **INT8 GEMM 替换** | aclblasS8gemm → aclnnQuantMatmulV5+Muls+Add 组合 或 ops-blas LtMatmul(COMPUTE_32I) |
| **GEMV 替换** | aclblasGemvEx / aclblasHgemv → aclnnMatmul(n=1)+Muls+Add 组合（ops-blas 无专用 GEMV 接口） |
| **INT8 GEMV 替换** | aclblasS8gemv → aclnnQuantMatmulV5(n=1)+Muls+Add 组合 |
| **Handle 复用替代** | aclblasCreateHandleFor* → aclnn executor 复用（受限）或 ops-blas handle 原生支持 |
| **alpha/beta 映射** | 设备指针 aclScalar → host aclScalar 直接传值 |
| **trans/NZ 处理** | ACL_TRANS_* 枚举 → host 侧 pre-transpose / TransData 转换 |
| **原地计算支持** | beta≠0 场景的执行顺序调整和临时缓冲区管理 |

## 设计约束

1. **CANN 版本约束**：基于 CANN 9.1.0 实测验证，aclnn API 签名以该版本为准
2. **硬件平台约束**：
   - aclnnMatmul 仅支持 `FORMAT_ND`，NZ 格式需 TransData 转换
   - aclnnMatmul 仅支持 FP16/FP32/BF16，不支持 INT8
   - aclnnQuantMatmulV5 用于 INT8 场景
   - ops-blas 适配 arch22 (910B) / arch35 (910C)
3. **aclnn executor 复用约束**：executor 在 GetWorkspaceSize 时缓存输入 Tensor C 值，无法实现数据级复用和累加语义 C += A*B（需通过 Add 组合替代）
4. **CANN 9.1.0 workaround**：INT8 QuantMatmulV5 后 `aclDestroyAclOpExecutor` 存在 segfault，需跳过 executor 清理和设备内存 free，由 `aclrtResetDevice` 统一回收
5. **向量连续性约束**：GEMV 场景仅支持连续 Tensor（incx/incy=1），非连续需先 Contiguous 转换
6. **GE 设计原则约束**：遵循 RT2 和静态 Shape 运行时约束，执行热路径禁止动态内存分配、禁止增加非必要日志

## 假设和依赖关系

1. **依赖 aclnn API 稳定性**：假设 aclnnMatmul、aclnnQuantMatmulV5、aclnnMuls、aclnnAdd 等 API 签名在后续 CANN 版本中保持兼容
2. **依赖 ops-blas 库成熟度**：ops-blas 当前 version 1.0.0，假设其稳定性和性能达到生产要求
3. **依赖 CANN 9.1.0+**：假设目标部署环境为 CANN 9.1.0 或以上版本
4. **性能假设**：假设 aclnnMatmul 单算子性能不低于 aclblas 内部 aclopExecuteV2 性能（待实测验证）
5. **依赖 GE 图编译流程**：BLAS 算子替换不影响 GraphBuilder 的流分配、内存分配和任务生成流程

---

# 特性1：aclblas GEMM 接口替换

## 整体介绍

本特性将 aclblasGemmEx / aclblasHgemm 接口替换为 aclnn 组合方案或 ops-blas LtMatmul 方案。GEMM 是 BLAS 中最核心的矩阵乘法操作，公式为 C = alpha × op(A) × op(B) + beta × C。

两种方案的技术选型建议：
- **FP16/FP32/BF16 GEMM**：优先选用 ops-blas LtMatmul（单次调用、原生 Epilogue、无中间缓冲区）
- **最小外部依赖场景**：选用 aclnn 组合方案（CANN 官方 API，无需引入新库）

## 功能需求

### GEMM 矩阵乘法

#### 1. 介绍

实现 GEMM 接口的替换，支持 FP16/FP32/BF16 数据类型的矩阵乘法运算。

#### 2. 输入

| 输入项 | 来源 | 类型 | 说明 |
|--------|------|------|------|
| transA/transB/transC | 调用方 | ACL_TRANS_* 枚举 | 矩阵转置标志 |
| m, n, k | 调用方 | int64_t | 矩阵维度 |
| alpha | 调用方 | 设备指针 / host scalar | 缩放系数 |
| A, B, C 矩阵数据 | 调用方 | 设备内存指针 | 矩阵数据缓冲区 |
| lda, ldb, ldc | 调用方 | int64_t | 矩阵前导维度 |
| computeType | 调用方 | ACL_COMPUTE_* 枚举 | 计算精度类型 |
| stream | 调用方 | aclrtStream | 执行流 |

#### 3. 处理

**aclnn 组合方案处理流程**：

```
Phase 1: GetWorkspaceSize (一次性获取所有算子的 workspace)
  ├── aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &wsMatmul, &execMatmul)
  ├── [if alpha != 1.0] aclnnMulsGetWorkspaceSize(tensorOut, sAlpha, tensorOut, &wsMuls, &execMuls)
  ├── [if beta != 0.0]  aclnnMulsGetWorkspaceSize(tensorC, sBeta, tensorC, &wsMulsBeta, &execMulsBeta)
  └── [if beta != 0.0]  aclnnAddGetWorkspaceSize(tensorOut, tensorC, sOne, tensorOut, &wsAdd, &execAdd)

Phase 2: 分配共享 workspace (取 max(wsMatmul, wsMuls, wsMulsBeta, wsAdd))

Phase 3: 顺序执行
  ├── aclnnMatmul(workspace, wsMatmul, execMatmul, stream)
  ├── [if execMuls]     aclnnMuls(workspace, wsMuls, execMuls, stream)
  ├── [if execMulsBeta] aclnnMuls(workspace, wsMulsBeta, execMulsBeta, stream)
  └── [if execAdd]      aclnnAdd(workspace, wsAdd, execAdd, stream)

Phase 4: 同步与清理
  ├── aclrtSynchronizeStream(stream)
  └── 销毁 executor / tensor / scalar / workspace
```

**关键处理逻辑**：
- **alpha/beta 平凡值优化**：alpha=1.0 时跳过 Muls(alpha)，beta=0.0 时跳过 Muls(beta)+Add
- **trans 处理**：在 host 侧 pre-transpose 矩阵，aclnnMatmul 不支持 trans 参数
- **NZ 格式**：需 aclnnTransData 转换 NZ→ND → 计算 → ND→NZ
- **原地计算（tensorOut == tensorC, beta != 0）**：调整执行顺序为先 beta*C，再用临时缓冲区计算 A*B，最后累加回 C

**ops-blas LtMatmul 处理流程**：

```
1. 创建/获取 handle (aclblasLtCreate)
2. 创建矩阵布局描述符 (aclblasLtMatrixLayoutCreate)
3. 创建矩阵乘法描述符 (aclblasLtMatmulDescCreate)，设置 transA/transB/epilogue/computeType
4. 创建偏好设置 (aclblasLtMatmulPreferenceCreate)
5. 启发式获取最优算法 (aclblasLtMatmulAlgoGetHeuristic)
6. 单次调用执行 (aclblasLtMatmul)
7. 清理描述符
```

**异常处理**：
- 维度不匹配（m*k * k*n != m*n）→ 返回参数错误
- 内存分配失败 → 返回内存错误
- 不支持的数据类型 → 返回类型不支持错误

#### 4. 输出

| 输出项 | 去向 | 说明 |
|--------|------|------|
| C 矩阵结果 | 调用方设备内存 | 原地更新或写入输出缓冲区 |
| 错误码 | 调用方 | aclError 状态 |

### GEMM Handle 复用

#### 1. 介绍

替换 aclblasCreateHandleForGemmEx / aclblasCreateHandleForHgemm 接口，实现预编译 handle 的创建和复用。

#### 2. 输入

| 输入项 | 说明 |
|--------|------|
| transA/transB/transC, m, n, k, dtype | 与 GEMM 相同 |
| computeType | 计算精度类型 |

#### 3. 处理

**aclnn 方案**：
- 每次调用 `aclnnMatmulGetWorkspaceSize` 获取 executor（受限于 executor 缓存问题，无法完全复用）
- 预分配共享 workspace 供多次执行复用
- GetWorkspaceSize 重建开销约 440ms（高频场景影响显著）

**ops-blas 方案**：
- 原生 `aclblasLtCreate` handle + 算法缓存（LRU, max 128 entries）
- Key = shape + types + epilogue + trans flags，避免重复启发式搜索
- handle 语义与旧 aclblas 完全兼容

#### 4. 输出

| 输出项 | 说明 |
|--------|------|
| handle / executor | 可复用的执行句柄 |
| 错误码 | aclError 状态 |

## 非功能需求

### 可维护性

1. 替换后的代码需保持清晰的模块边界，aclnn 组合方案封装为独立的 GEMM wrapper 函数
2. alpha/beta 平凡值优化逻辑需有清晰的注释说明
3. CANN 9.1.0 workaround 需标注版本号和 issue 跟踪链接

### 可测试性

1. 提供独立的 GEMM wrapper 测试入口，可直接传入矩阵数据验证结果
2. 支持 CPU 参考实现对比测试（使用标准 BLAS 库如 OpenBLAS）
3. 支持精度测试（FP16/FP32/BF16 分别验证）

### 可移植性

1. aclnn 组合方案直接依赖 CANN 官方 API，无需平台特定代码
2. ops-blas 方案需适配 arch22/arch35 两种硬件架构
3. 代码中不得出现芯片型号硬编码

### 可靠性

1. 所有设备内存分配需检查返回值，分配失败时正确清理已分配资源
2. stream 同步需处理超时和异常场景
3. executor 生命周期管理需避免内存泄漏（CANN 9.1.0 workaround 除外）

### 平台化要求

GE 是 onetrack 部件，任何地方都不允许区分芯片。涉及底层接口调用时，需确认 RTS 接口在各个平台下的支持能力。当前 aclnn 和 ops-blas 均通过 CANN 统一 API 访问，不直接依赖芯片特定接口。

### 特性交叉分析

详见下文特性交叉分析章节。

## 性能

### 模型编译时长

GEMM 替换不涉及图编译流程的修改，对 OptimizeStage1/Stage2/Build 阶段无性能影响。

### OM 大小和加载占用内存

- aclnn 组合方案：OM 产物中不新增字段，不影响 OM 大小
- ops-blas 方案：需引入 libops_blas.so，可能增加运行时依赖加载内存

### 执行性能

| 场景 | 性能关注点 |
|------|-----------|
| aclnn 组合方案（4次调用） | alpha/beta=平凡值时可跳过对应 op，最少仅 1 次 aclnnMatmul 调用 |
| GetWorkspaceSize 开销 | "Plan-first" 模式一次性获取所有 workspace size，避免重复调用 |
| ops-blas LtMatmul | 单次调用，内部算法缓存避免重复启发式搜索 |
| NZ 格式转换 | TransData 转换开销需实测验证 |
| 原地计算（beta≠0） | 需额外临时缓冲区和执行顺序调整 |

## 接口设计

### 新增/修改接口描述

本特性不新增对外接口，仅替换 GE 内部对 aclblas 接口的调用实现。

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
| ------------ | ------------------------------------------------------------ | :----------- |
| **接口说明** | 接口是否需要评审，评审需关注接口兼容和接口约束 | 否（内部实现替换） |
| **接口说明** | 是否需要补充资料说明 | 否 |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等的说明 | 不适用 |
| **接口兼容** | 接口行为兼容性，修改前后行为是否发生变化 | **是**：alpha/beta 从设备指针变为 host scalar |
| **接口兼容** | 接口有无兼容性，新接口在老版本上是否能正常工作 | **是**：依赖 CANN 9.1.0+ |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | **是**：GEMV 仅支持连续 Tensor |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | 是 |
| **接口约束** | 是否需要设计单独的测试用例 | 是 |

## 软件设计

### 关键数据结构

**aclnn 组合方案 Tensor/Scalar 创建**：

```cpp
// Tensor 描述符
int64_t shapeA[] = {out_dim, inner_dim};  // pre-transpose 后
aclTensor *tensorA = aclCreateTensor(shapeA, 2, dtype, nullptr, 0, ACL_FORMAT_ND, shapeA, 2, dA);

// Scalar（替代设备指针）
float hAlpha = 1.0f;
aclScalar *sAlpha = aclCreateScalar(&hAlpha, ACL_FLOAT);
```

**ops-blas 方案描述符**：

```cpp
// 矩阵布局描述符
aclblasLtMatrixLayout_t matA;
aclblasLtMatrixLayoutCreate(&matA, dtype, rows, cols, lda);

// 矩阵乘法描述符
aclblasLtMatmulDesc_t matmulDesc;
aclblasLtMatmulDescCreate(&matmulDesc, computeType, ACLBLAS_COMPUTE_16F);
aclblasLtMatmulDescSetAttribute(matmulDesc, ACLBLASLT_MATMUL_TRANSA, &transA, sizeof(transA));
```

### 关键技术/算法

#### Plan-first 模式

核心优化：在 Phase 1 一次性获取所有算子的 workspace size 和 executor，然后在 Phase 2 分配一个共享的最大 workspace。避免了交替执行 GetWorkspaceSize → Execute 导致的 workspace 碎片化和重复分配。

#### 原地计算执行顺序调整

beta != 0 且 tensorOut == tensorC 时，默认流水线会因 Matmul 覆写 C 缓冲区而失败。解决方案：

```
默认流水线（失败）: Matmul→Muls(α)→Muls(β)→Add    ← Matmul 已覆写 C，Muls(β) 读到的是错误值

调整后的流水线（正确）:
  1. InplaceMuls(β*C)    ← 先用原始 C 值做 beta*C
  2. Matmul(A*B→temp)    ← 用临时缓冲区计算 A*B
  3. InplaceMuls(α*temp)  ← alpha 乘临时结果
  4. InplaceAdd(C+temp→C) ← 累加回 C
```

#### beta=0 优化路径

无需 dTemp 临时缓冲区，直接 `Matmul(A*B→C)` 写入 C，再 `InplaceMuls(C, α)` 原地乘 alpha，零额外缓冲区。

### 流程设计

```
┌─────────────────────────────────────────────────────────────┐
│                    GEMM 调用入口                              │
├─────────────────────────────────────────────────────────────┤
│  1. 参数校验（维度匹配、dtype 支持、stream 有效性）             │
│  2. 方案选择（aclnn 组合 vs ops-blas LtMatmul）               │
│  3a. [aclnn] host 侧 pre-transpose 矩阵（如需要）              │
│  3b. [aclnn] NZ→ND TransData 转换（如需要）                    │
│  4a. [aclnn] Phase 1: 一次性 GetWorkspaceSize (Plan-first)   │
│  4b. [aclnn] Phase 2: 分配共享 max workspace                  │
│  4c. [aclnn] Phase 3: 顺序执行 Matmul→Muls→Muls→Add           │
│  5a. [aclnn] Phase 4: 同步 + 资源清理                         │
│  4d. [ops-blas] 创建描述符 → 获取算法 → 单次执行 → 清理        │
│  6. ND→NZ TransData 转换（如需要）                             │
│  7. 返回结果                                                   │
└─────────────────────────────────────────────────────────────┘
```

### 对子模块的修改

本特性涉及 GE 内部对 aclblas 的调用点替换，主要影响：
- `api/acl/acl_cblas/single_op/blas/gemm_ops.cpp` — `MatMulTemplate::ExecuteAsync()` 调用替换
- `api/acl/acl_cblas/single_op/blas/gemv_ops.cpp` — GEMV 退化为 GEMM 调用替换

不修改 GraphBuilder、StreamAllocator、MemoryAssigner 等图编译子模块。

### 错误处理

#### 系统错误

| 错误场景 | 处理方式 |
|----------|----------|
| 设备内存分配失败 | 清理已分配资源，返回 ACL_ERROR_RUNTIME |
| Tensor/Scalar 创建失败 | 清理已创建对象，返回对应错误码 |
| workspace 分配失败 | 清理之前分配的 workspace，返回内存错误 |
| executor 创建失败 | 清理所有 GetWorkspaceSize 产物，返回错误 |
| CANN 9.1.0 INT8 segfault | 跳过 aclDestroyAclOpExecutor 和 aclrtFree |

#### 接口错误

| 错误码 | 说明 |
|--------|------|
| ACL_ERROR_INVALID_PARAM | 参数不合法（维度不匹配、不支持的 dtype） |
| ACL_ERROR_RUNTIME | 运行时错误（内存分配失败、stream 异常） |
| ACL_ERROR_NOT_SUPPORTED | 不支持的操作（非连续 Tensor、NZ 格式未转换） |

## 安全检查

### 编码军规

参考编码军规.md。

### 编码检查项

| **检查项** | **检查项说明** | **是否涉及** |
| -------------------------------------------------- | ------------------------------------------------------------ | ------------ |
| **是否涉及资源生命周期管理** | workspace 内存分配为 stream 级生命周期，执行完成后立即释放；executor/ tensor / scalar 在使用完成后销毁 | **是** |
| **是否创建新线程** | 不创建新线程，所有操作在调用线程上执行 | 否 |

## 兼容性检查

1. **旧 OM 兼容**：GEMM 替换为运行时执行层修改，不影响已编译的 OM 文件格式
2. **新 OM 老版本兼容**：不新增 OM 字段，新编译的 OM 可在老版本执行
3. **调用方兼容**：对外 API 签名不变，内部实现替换；alpha/beta 从设备指针变为 host scalar 为内部实现细节，不影响外部调用方

---

# 特性2：aclblas INT8 GEMM/GEMV 替换

## 整体介绍

本特性将 aclblasS8gemm / aclblasS8gemv 接口替换为 aclnnQuantMatmulV5 组合方案或 ops-blas LtMatmul(COMPUTE_32I) 方案。INT8 场景的核心差异是引入了量化 scale/offset 参数。

## 功能需求

### INT8 GEMM 替换

#### 1. 介绍

实现 INT8 × INT8 → INT32 的矩阵乘法替换，支持量化参数配置。

#### 2. 输入

| 输入项 | 类型 | 说明 |
|--------|------|------|
| A, B 矩阵 | INT8 设备指针 | 8-bit 整型输入 |
| C 矩阵 | INT32 设备指针 | 32-bit 整型输出 |
| alpha, beta | INT32 | 缩放系数（host INT32 aclScalar） |
| x2Scale | FLOAT32 设备指针 | **必填**（FLOAT32=[1], value=1.0），不参与计算 |
| transposeX1/X2 | bool | 转置标志 |
| groupSize | int64_t | 量化组大小（无量化场景 = 0） |

#### 3. 处理

与 FP GEMM 相同的四步组合方案，核心算子替换为 `aclnnQuantMatmulV5`：

```
Phase 1: GetWorkspaceSize
  └── aclnnQuantMatmulV5GetWorkspaceSize(
        tensorA, tensorB,
        nullptr, x2Scale, nullptr,     // x2Scale 必填
        nullptr, nullptr, nullptr,     // offset 全 nullptr
        nullptr,                       // bias nullptr
        transposeX1, transposeX2,
        groupSize,
        tensorOut, &wsQuant, &execQuant)
  ├── [if alpha != 1] aclnnMulsGetWorkspaceSize(INT32)
  └── [if beta != 0]  aclnnMulsGetWorkspaceSize(INT32) + aclnnAddGetWorkspaceSize(INT32)

Phase 2-4: 同 FP GEMM
```

**关键差异**：
- x2Scale 为必填参数（文档标注"不支持空Tensor"），纯 INT8→INT32 场景传入 FLOAT32=[1], value=1.0
- transposeX1/X2 为 bool 参数（非枚举）
- aclnnMuls 支持 INT32 类型
- CANN 9.1.0 workaround：跳过 executor 清理和设备内存 free

#### 4. 输出

| 输出项 | 说明 |
|--------|------|
| C 矩阵（INT32） | 计算结果 |
| 错误码 | aclError 状态 |

### INT8 GEMV 替换

与 INT8 GEMM 相同，向量 unsqueeze 为列矩阵 {n,1}/{m,1}，核心算子为 aclnnQuantMatmulV5(n=1)。

## 非功能需求

### 可测试性

1. 需提供 INT8 精度对比测试（对比 CPU INT8 GEMM 参考实现）
2. 验证 x2Scale 不同取值的正确性
3. 验证 CANN 9.1.0 workaround 的正确性（跳过清理后无内存泄漏）

### 可靠性

1. x2Scale 为必填参数，未传入时需明确报错
2. INT8 输入需验证内存对齐要求

### 特性交叉分析

与特性1相同，详见下文。

## 性能

### 执行性能

- aclnnQuantMatmulV5 vs aclblasS8gemm 性能对比待实测
- INT8 场景无 executor 清理开销（workaround 跳过），但存在潜在内存泄漏风险

## 软件设计

### 关键技术/算法

**x2Scale 默认值处理**：

```cpp
// 无量化场景的 x2Scale 默认配置
float scaleVal = 1.0f;
void *dX2Scale = nullptr;
aclrtMalloc(&dX2Scale, sizeof(float), ACL_MEM_MALLOC_NORMAL_ONLY);
aclrtMemcpy(dX2Scale, sizeof(float), &scaleVal, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
int64_t scaleShape[] = {1};
aclTensor *x2Scale = aclCreateTensor(scaleShape, 1, ACL_FLOAT, nullptr, 0, ACL_FORMAT_ND, scaleShape, 1, dX2Scale);
```

## 错误处理

| 错误场景 | 处理方式 |
|----------|----------|
| x2Scale 为空 | 返回 ACL_ERROR_INVALID_PARAM |
| INT8 内存未对齐 | 返回 ACL_ERROR_INVALID_PARAM |
| aclDestroyAclOpExecutor segfault | 跳过清理（CANN 9.1.0 workaround） |

---

# 特性3：aclop API 废弃迁移

## 整体介绍

本特性分析 aclop 系列 API 的废弃路径，确保所有 aclop 消费者迁移到 aclnn 或 ops-blas，消除对 aclop 执行模型的依赖。

## 功能需求

### aclop 消费者迁移

#### 1. 介绍

将所有调用 aclop API 的代码迁移到 aclnn 或 ops-blas 方案。

#### 2. aclop API 全景

| 分类 | API | 迁移方案 |
|------|-----|----------|
| **执行** | aclopExecute / aclopExecuteV2 | aclnn 两段式 / ops-blas LtMatmul |
| **句柄** | aclopCreateHandle / aclopDestroyHandle / aclopExecWithHandle | aclnn executor 复用 / ops-blas handle |
| **编译** | aclopCompile / aclopCompileAndExecute(V2) | aclnn GetWorkspaceSize+Execute |
| **编译选项** | aclSetCompileopt / aclGetCompileoptSize / aclGetCompileopt / aclopSetCompileFlag | aclnn 自动管理 |
| **推理** | aclopInferShape / aclopUpdateParams | aclnn GetWorkspaceSize 阶段内置 |
| **Kernel注册** | aclopCreateKernel / aclopRegisterCompileFunc / aclopUnregisterCompileFunc / aclopSetKernelArgs / aclopSetKernelWorkspaceSizes | 算子开发工具链自动生成 |
| **辅助** | aclopSetAttr* 系列 | aclTensor/aclScalar 构造时处理 |
| **辅助** | aclopSetModelDir / aclopLoad | aclnn 自动管理 |
| **辅助** | aclopCast / aclopSetMaxOpNum / aclGenGraphAndDumpForOp | 另行规划 |

#### 3. 处理

**场景一：内置算子（aclnn 已有的算子）**

| aclop 模式 | aclnn 替代 | 说明 |
|-----------|-----------|------|
| aclopExecuteV2("MatMul", ...) | aclnnMatmulGetWorkspaceSize + aclnnMatmul | 内置 MatMul 算子 |
| aclopExecuteV2("GEMM", ...) | aclnnGemmGetWorkspaceSize + aclnnGemm | 内置 GEMM 算子 |
| aclopExecWithHandle | 复用 aclOpExecutor* | executor 即等价于 handle |
| aclopCompileAndExecute | aclnn 两段式 | 编译+执行 |
| aclopInferShape | aclnn GetWorkspaceSize 阶段内置 | shape 推理在 workspace 阶段完成 |
| aclopSetAttr* | aclTensor/aclScalar 构造时处理 | 通过 Tensor 描述符表达属性 |

**场景二：自定义算子**

自定义算子统一迁移到 aclnn 两段式调用：

```
当前 aclop 自定义算子
    ↓
1. 使用 Ascend C 算子开发框架重新实现（如尚未实现）
    ↓
2. 编译生成 OM 模型，自动生成 aclnn*GetWorkspaceSize + aclnn* 接口
    ↓
3. 业务代码替换：aclopExecuteV2 → aclnn 两段式
    ↓
4. 删除 aclopRegisterCompileFunc / aclopCreateKernel 注册代码
    ↓
5. 删除 aclopSetModelDir / aclopLoad 加载代码
    ↓
完成迁移，无 aclop 依赖
```

#### 4. 输出

所有 aclop 调用点完成替换，代码中无 aclopExecuteV2、aclopCreateHandle 等 API 调用。

## 非功能需求

### 可维护性

1. 迁移后的代码需删除所有 aclop 相关 include 和链接依赖
2. 迁移过程中需保持功能正确，建议逐 API 迁移 + 验证

### 可测试性

1. 每个 aclop 调用点迁移后需有对应的回归测试
2. 自定义算子迁移需验证 aclnn 两段式调用的正确性

## 软件设计

### 典型替换示例

**aclopExecuteV2 → aclnn**：

```cpp
// ===== 旧模式：aclopExecuteV2 =====
aclopAttr attr;
aclopSetAttrBool(&attr, "transpose_a", transA);
aclopSetAttrBool(&attr, "transpose_b", transB);
aclopExecuteV2("MatMul", 2, inputDesc, inputs, 1, outputDesc, outputs, &attr, stream);

// ===== 新模式：aclnn =====
aclTensor* tensorA = aclCreateTensor(dimsA, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, dimsA, 2, matrixA);
aclTensor* tensorB = aclCreateTensor(dimsB, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, dimsB, 2, matrixB);
aclTensor* tensorC = aclCreateTensor(dimsC, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, dimsC, 2, matrixC);

uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorC, transA, transB,
                            &workspaceSize, &executor);

void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnMatmul(workspace, workspaceSize, executor, stream);
```

---

# 特性4：方案选型 — aclnn 组合方案 vs ops-blas 库

## 整体介绍

本特性分析两条技术路线的选型决策依据，指导具体场景的方案选择。

## 软件设计

### 方案对比

| 维度 | aclnn 组合方案 | ops-blas LtMatmul |
|------|----------------|-------------------|
| 调用次数 | 4 次（Matmul→Muls→Muls→Add） | 1 次 |
| alpha/beta | host aclScalar | host/device 均可（pointer_mode） |
| 中间缓冲区 | 需 3 个 | 不需要（内部处理） |
| workspace | 4 个独立 → 共享最大 | 1 个 |
| Epilogue | 不支持（需额外算子） | 原生支持 20+ 种 |
| NZ 格式 | 需 TransData 转换 | 需 TransData 转换 |
| 累加语义 | Add 组合可实现 | 原生支持 |
| 实现复杂度 | 调用方管理 | 库内部管理 |
| Handle 复用 | 受限（每次重建 ~440ms） | 原生 handle + algo cache |
| 外部依赖 | ascendcl + acl_op_executor + ... | ops_blas（新库） |

### 方案选择建议

| 场景 | 推荐方案 | 理由 |
|------|----------|------|
| FP16/FP32/BF16 GEMM | **ops-blas LtMatmul** | 单次调用、Epilogue、无中间缓冲区 |
| INT8 GEMM | **ops-blas LtMatmul** | 原生 INT8 支持 |
| FP16/FP32 GEMV | **aclnn 组合方案** | ops-blas 无 GEMV 专用接口 |
| INT8 GEMV | **aclnn 组合方案** | ops-blas 无 GEMV 专用接口 |
| Handle 复用场景 | **ops-blas** | 原生 handle + workspace 复用 |
| 需要 Epilogue | **ops-blas LtMatmul** | 原生 20+ 种后处理 |
| 最小外部依赖 | **aclnn 组合方案** | 无需引入新库 |
| 快速迁移 | **aclnn 组合方案** | CANN 官方 API |

---

# 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| **静态 Shape** | **适用** | GEMM/GEMV 替换直接影响 DavinciModel::NnExecute 执行路径。执行热路径中禁止动态内存分配——aclnn 组合方案的 workspace 预分配和复用策略需确保在 NnExecute 热路径中无动态 malloc。ops-blas 的 handle + algo cache 复用需评估缓存命中率对执行性能的影响 |
| **动态 Shape** | **适用** | 动态 Shape 场景下，shape 在运行时确定，aclnn GetWorkspaceSize 需在运行时动态调用。executor 无法复用的问题在动态 Shape 场景下更为突出（每次 shape 变化都需重建）。Plan-first 模式需在 Lowering 阶段一次性获取所有算子的 workspace size |
| **动态 Shape 静态子图（图拆分）** | **适用** | 静态子图走 DavinciModelKernel → v1 路径。BLAS 算子替换不影响 DavinciModel 接口，不涉及 v2→v1 数据跨越。静态子图内的 GEMM 执行走 DavinciModel::NnExecute，需确保替换后的执行路径满足静态 Shape 性能约束 |
| **离线场景（atc 编译）** | **部分适用** | aclnn 组合方案不改变 OM 产物结构，不影响序列化/反序列化。ops-blas 方案需确认 libops_blas.so 的打包方式（SO in OM 或外部依赖），影响 OM 文件大小和加载方式 |
| **在线场景（框架适配）** | **适用** | Session 级别的编译和执行流程中，GEMM 替换影响每个算子的下发耗时。动态 Shape 场景下 GE 直接参与每个算子的调度下发，aclnn 组合方案需确保 GetWorkspaceSize + Execute 的总开销不超过原 aclblas 单次调用 |

**设计原则一致性检查**：
- 已加载 `rt2_runtime.md`：替换方案遵循 RT2 加载/执行 stream 一致性原则，不修改计算图结构
- 已加载 `known_shape_runtime.md`：执行热路径无动态内存分配（workspace 预分配），无新增非本质日志

---

# DT设计

## 测试边界

**测试入口**：基于 aclblas API 入口进行测试（aclblasGemmEx / aclblasHgemm / aclblasS8gemm / aclblasGemvEx / aclblasHgemv / aclblasS8gemv）

**测试出口**：
- 输出矩阵 C 的数值正确性（与 CPU 参考实现对比）
- 精度验证（FP16/FP32/BF16/INT8 分别验证）
- 内存泄漏检测（设备内存分配/释放平衡）
- executor 生命周期正确性（创建/销毁无 segfault）

**打桩模块**：
- CPU 参考实现：OpenBLAS / 标准 BLAS 库
- aclnn API：使用 CANN 9.1.0 实测环境，不 Mock
- ops-blas：使用 libops_blas.so 实测环境，不 Mock

## 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
| ------------ | -------------- | ------------ | ------------ |
| **功能** | aclblasGemmEx 替换正确性（FP16/FP32/BF16） | 对比 CPU 参考输出 | UT |
| **功能** | aclblasHgemm 替换正确性（FP16 特化） | 对比 CPU 参考输出 | UT |
| **功能** | aclblasS8gemm 替换正确性（INT8×INT8→INT32） | 对比 CPU 参考输出 | UT |
| **功能** | aclblasGemvEx 替换正确性（向量 unsqueeze） | 对比 CPU 参考输出 | UT |
| **功能** | aclblasHgemv / aclblasS8gemv 替换正确性 | 对比 CPU 参考输出 | UT |
| **功能** | alpha/beta 平凡值优化路径（alpha=1.0, beta=0.0） | 验证跳过 Muls/Add 的正确性 | UT |
| **功能** | 原地计算支持（tensorOut == tensorC, beta≠0） | 验证执行顺序调整后的正确性 | UT |
| **功能** | transA/transB=T 转置场景 | 验证 pre-transpose 正确性 | UT |
| **功能** | NZ 格式 TransData 转换 | 验证 NZ→ND→计算→ND→NZ 全链路 | UT |
| **功能** | x2Scale 必填参数验证（INT8 场景） | 验证不传 x2Scale 时明确报错 | UT |
| **功能** | 非连续 Tensor 错误处理 | 验证 incx/incy≠1 时返回错误 | UT |
| **功能** | Handle 复用场景（batch 多次执行） | 验证 executor/handle 复用正确性 | UT/ST |
| **功能** | 累加语义 C += A*B 替代验证 | 验证 Add 组合方案的正确性 | UT |
| **功能** | 自定义算子 aclop→aclnn 迁移验证 | 验证两段式调用的正确性 | ST |
| **性能** | aclnn 组合方案 vs aclblas 性能对比 | 端到端耗时对比 | ST |
| **性能** | ops-blas LtMatmul vs aclblas 性能对比 | 端到端耗时对比 | ST |
| **性能** | GetWorkspaceSize 开销测量 | 验证 Plan-first 模式减少调用次数 | UT |
| **性能** | NZ TransData 转换开销 | 测量转换耗时占比 | UT |
| **精度** | FP16 精度验证 | 最大绝对误差 / 相对误差 | UT |
| **精度** | BF16 精度验证 | 最大绝对误差 / 相对误差 | UT |
| **精度** | INT8 精度验证 | 逐元素对比 | UT |
| **兼容性** | CANN 版本兼容性 | 在 CANN 9.1.0+ 多个版本验证 | ST |
| **兼容性** | 旧 OM 新执行器兼容 | 旧 OM 在新执行器上执行 | ST |
| **特性交叉** | 静态 Shape GEMM 执行 | DavinciModel::NnExecute 路径 | ST |
| **特性交叉** | 动态 Shape GEMV 执行 | 运行时 GetWorkspaceSize + Execute | ST |
| **特性交叉** | 动态 Shape 静态子图 | DavinciModelKernel 路径 | ST |
| **特性交叉** | 离线编译产物验证 | atc 编译后 OM 结构和大小 | ST |

## 测试框架设计

当前测试框架基本满足需求，需补充：

1. **GEMM/GEMV 精度对比框架**：封装 CPU 参考实现和设备端实现的自动对比逻辑
2. **性能基准测试框架**：统一的计时和统计框架，支持多次迭代取平均值
3. **内存泄漏检测**：使用 aclrt 内存统计接口验证分配/释放平衡

---

# 验收标准

1. **功能验收**：
   - [ ] 所有 GEMM/GEMV 测试用例通过，与 CPU 参考实现输出一致
   - [ ] alpha/beta 平凡值优化路径正确（跳过 Muls/Add 不影响结果）
   - [ ] 原地计算（beta≠0）场景正确
   - [ ] transA/transB=T 转置场景正确
   - [ ] NZ 格式转换全链路正确
   - [ ] INT8 x2Scale 必填参数验证正确
   - [ ] Handle/executor 复用场景正确
   - [ ] 自定义算子 aclop→aclnn 迁移验证通过

2. **性能验收**：
   - [ ] aclnn 组合方案性能不低于 aclblas 的 90%（alpha/beta=平凡值时仅 1 次调用）
   - [ ] ops-blas LtMatmul 性能不低于 aclblas（单次调用对比）
   - [ ] GetWorkspaceSize 开销在可接受范围内（Plan-first 模式减少重复调用）
   - [ ] 执行热路径无动态内存分配

3. **质量验收**：
   - [ ] 无内存泄漏（设备内存分配/释放平衡）
   - [ ] 无 segfault（CANN 9.1.0 workaround 生效）
   - [ ] 所有异常场景正确返回错误码
   - [ ] 代码检视通过，无编码军规违规

4. **兼容性验收**：
   - [ ] 旧 OM 在新执行器上正确执行
   - [ ] 在 CANN 9.1.0+ 多个版本验证通过
   - [ ] 不引入新的对外接口变更

5. **代码验收**：
   - [ ] 所有 aclop 消费者调用点完成替换
   - [ ] 代码审查通过，无安全隐患
   - [ ] UT/ST 覆盖率达标
