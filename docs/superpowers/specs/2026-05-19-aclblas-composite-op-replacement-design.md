# 简介

## 目的

本文档描述 aclblas 模块下线方案的设计，通过组合 aclnn 算子实现对现有 aclblas 接口的替换。目标读者为 GE 开发团队、aclnn SE 和测试人员。

## 范围

本文档覆盖以下内容：
- aclblas 12 个接口的替换方案设计
- 组合算子的选择和执行流程
- trans/NZ 格式处理策略
- INT8 量化场景特殊处理

不覆盖内容：
- aclblas 接口的外部依赖方迁移（如有外部业务代码调用）
- profiling 数据迁移（旧 profiling 类型保留兼容性）

# 总体概述

## 软件概述

### 项目介绍

aclblas 模块基于 `aclopExecuteV2` 实现 BLAS 风格接口，包括 GEMM（矩阵-矩阵乘法）和 GEMV（矩阵-向量乘法）两类操作，共 12 个接口。CANN 官方推荐使用 aclnn 两段式接口，aclblas 已进入 deprecated 状态。

本需求通过组合 aclnn 算子替换 aclblas 接口实现，使 aclblas 内部实现迁移至 aclnn 体系。

### 产品环境介绍

aclblas 作为 ACL API 的独立模块，提供单算子级别的 BLAS 操作。替换方案在 aclblas 内部实现层完成，对外接口签名不变，调用方无需修改。

## 软件功能

核心功能：将 aclblas 接口内部实现从 `aclopExecuteV2("GEMM")` 替换为 aclnn 组合算子方案。

组合公式：
```
C = alpha * op(A) @ op(B) + beta * C
    ↓
1. temp = aclnnMatmul(A, B) 或 aclnnQuantMatmulV5(x1, x2)
2. temp1 = aclnnMuls(temp, alpha)
3. temp2 = aclnnMuls(C, beta)
4. C = aclnnAdd(temp1, temp2)
```

## 设计约束

| 约束项 | 说明 |
|--------|------|
| NZ 格式不支持 | aclnnMatmul 仅支持 ND 格式，NZ 场景需 TransData 转换 |
| executor 缓存限制 | aclnn executor 复用时输入 C 被缓存，无法实现累加语义 |
| alpha/beta 类型转换 | aclblas 设备指针 → aclnn host aclScalar。若 alpha/beta 为运行时动态计算值，需 D2H 拷贝（同步操作） |
| INT8 专用接口 | INT8 场景使用 aclnnQuantMatmulV5，不支持 aclnnMatmul |
| alpha/beta 动态值 | 若 alpha/beta 是设备侧动态计算值，每次调用需 D2H 拷贝，高频场景可能影响性能 |

## 假设和依赖关系

- **依赖 aclnn 算子**：aclnnMatmul、aclnnMuls、aclnnAdd、aclnnQuantMatmulV5、aclnnTransData
- **假设**：aclnn 算子性能不低于 aclopExecuteV2（需实测验证）
- **假设**：无外部业务代码依赖 aclblas（仅 UT/测试使用）

# 特性需求分析&设计

## 整体介绍

本需求在 aclblas 内部实现层做替换，对外接口签名保持不变。调用方仍使用原有 aclblas 接口，内部执行 aclnn 组合方案。

## 功能需求

### FR1: GEMM 类接口替换

**适用接口**：aclblasGemmEx, aclblasHgemm, aclblasCreateHandleForGemmEx, aclblasCreateHandleForHgemm

#### 介绍

FP16/FP32/BF16 GEMM 使用 aclnnMatmul + aclnnMuls + aclnnAdd 组合实现。

#### 输入

- transA/transB/transC: 转置类型枚举（ACL_TRANS_N/T/NZ）
- m, n, k: 矩阵维度
- alpha/beta: 设备指针（需读取为 host 值）
- matrixA/B/C: 设备内存指针 + dataType

#### 处理

1. 根据 transA/transB 构造 aclTensor（转置通过 stride 或 shape 交换表达）
2. 调用 aclnnMatmulGetWorkspaceSize + aclnnMatmul 执行矩阵乘法
3. 调用 aclnnMulsGetWorkspaceSize + aclnnMuls 执行标量乘法（alpha * matmul_out, beta * C）
4. 调用 aclnnAddGetWorkspaceSize + aclnnAdd 执行加法

#### 输出

结果写入 matrixC 设备内存（原地写或通过 out Tensor 拷回）。

---

### FR2: INT8 GEMM 接口替换

**适用接口**：aclblasS8gemm, aclblasCreateHandleForS8gemm

#### 介绍

INT8 GEMM 使用 aclnnQuantMatmulV5 + aclnnMuls + aclnnAdd 组合实现。

#### 输入

- transA/transB: 转置类型（直接传给 transposeX1/X2 参数）
- m, n, k: 矩阵维度
- alpha/beta: INT32 设备指针
- matrixA/B: INT8 设备指针
- matrixC: INT32 设备指针

#### 处理

1. 构造 aclTensor（INT8 输入, INT32 输出）
2. 调用 aclnnQuantMatmulV5GetWorkspaceSize（传入 transposeX1/X2）
3. 调用 aclnnMuls（INT32 scalar）和 aclnnAdd

#### 输出

结果写入 matrixC（INT32）。

---

### FR3: GEMV 类接口替换

**适用接口**：aclblasGemvEx, aclblasHgemv, aclblasCreateHandleForGemvEx, aclblasCreateHandleForHgemv

#### 介绍

GEMV 退化为 GEMM（n=1）执行。向量 x unsqueeze 为列矩阵 {n, 1}，输出 y squeeze 回向量。

#### 输入

- transA: 矩阵转置类型
- m, n: 矩阵维度
- alpha/beta: 设备指针
- a: 矩阵设备指针
- x: 向量设备指针
- y: 向量设备指针

#### 处理

1. 向量 x unsqueeze 为 {n, 1} 列矩阵
2. 执行 FR1 组合方案（GEMM）
3. 输出 squeeze 回 {m} 向量

#### 输出

结果写入 y 设备内存。

---

### FR4: INT8 GEMV 接口替换

**适用接口**：aclblasS8gemv, aclblasCreateHandleForS8gemv

#### 介绍

INT8 GEMV 退化为 INT8 GEMM 执行。

#### 处理

同 FR3，使用 aclnnQuantMatmulV5 替代 aclnnMatmul。

---

### FR5: trans 处理策略

#### 介绍

aclnnMatmul 无显式 trans 参数，通过 stride 或 shape 交换表达转置语义。

#### 处理方式

| trans 类型 | aclnn 处理方式 |
|------------|----------------|
| ACL_TRANS_N | 连续 Tensor（stride=nullptr） |
| ACL_TRANS_T | 交换 shape 或设置 stride={1, k} |
| ACL_TRANS_NZ | 需 TransData NZ→ND 转换 |
| ACL_TRANS_NZ_T | 不支持 |

aclnnQuantMatmulV5 直接支持 transposeX1/X2 参数。

---

### FR6: NZ 格式处理策略

#### 介绍

aclnnMatmul 仅支持 ND 格式，NZ 场景需格式转换。

#### 处理流程

1. 输入 NZ → ND：aclnnTransData（NZ→ND）
2. 执行组合方案
3. 输出 ND → NZ：aclnnTransData（ND→NZ）

#### 特殊接口

aclnnMatmulWeightNz 支持 mat2 为 NZ 格式（仅限 mat2，self/out 必须为 ND）。

---

## 非功能需求

### 可维护性

- 替换方案在 aclblas 内部实现，对外接口不变
- 新增辅助函数：CreateAclTensorFromBlasParams、TransDataIfNeeded

### 可测试性

- 利用现有 UT 测试框架验证替换方案正确性
- 新增精度对比测试（aclblas vs aclnn 组合）

### 可靠性

- Workspace 管理需正确释放
- aclTensor/aclScalar 生命周期管理

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 组合方案在静态 shape 场景下正常工作，executor 可复用 |
| 动态 Shape | 适用 | aclnn 支持动态 shape，组合方案每次重建 executor |
| 动态 Shape 静态子图 | 不适用 | aclblas 为单算子接口，不涉及图拆分场景 |
| 离线场景 | 不适用 | aclblas 不参与 atc 编译流程 |
| 在线场景 | 适用 | 替换方案影响在线单算子调用路径 |

## 性能

### 模型编译时长

不涉及，aclblas 为运行时接口。

### OM大小和加载占用内存

不涉及。

### 执行性能

| 场景 | 预期影响 | 说明 |
|------|----------|------|
| ND 格式 | 无显著下降 | aclnnMatmul 使用 Cube 单元，性能等价 |
| NZ 格式 | 5-15% 开销 | TransData 格式转换开销 |
| executor 复用 | 受限 | 无法复用累加语义（C 缓存问题） |
| 组合方案开销 | 需实测 | 3 次算子调用 vs 1 次 aclopExecuteV2 |

## 接口设计

### 新增/修改接口描述

本次修改在 aclblas 内部实现层，对外接口签名不变。

内部新增辅助接口（不对外暴露）：
- `AclTensorWrapper::CreateFromBlasParams()` - 从 aclblas 参数构造 aclTensor
- `CompositeBlasExecutor::ExecuteGemm()` - 组合方案执行入口

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口行为兼容性 | 是：内部行为变化，对外签名不变 |
| 接口兼容 | 新接口在老版本是否正常工作 | 不涉及：仅内部实现修改 |
| 接口约束 | NZ 格式场景需 TransData | 是 |

## 软件设计

### 关键数据结构

```cpp
// 组合执行上下文
struct CompositeBlasContext {
    aclTensor* tensorA;
    aclTensor* tensorB;
    aclTensor* tensorC;
    aclTensor* tensorOut;
    aclScalar* scalarAlpha;
    aclScalar* scalarBeta;
    void* workspace[4];      // 每个算子的 workspace
    uint64_t workspaceSize[4];
    aclOpExecutor* executor[4];
};
```

### 关键技术/算法

1. **转置语义表达**：通过 stride 数组表达非连续布局，实现 trans=T 语义
2. **NZ 格式转换**：调用 aclnnTransData 实现 NZ→ND 和 ND→NZ
3. **workspace 管理**：组合方案需管理多个算子的 workspace，统一申请/释放

### 流程设计

```
aclblasGemmEx 入口
    ↓
判断 NZ 格式？
    ↓ 是                ↓ 否
TransData NZ→ND      直接构造 aclTensor
    ↓                    ↓
构造 aclTensor（考虑 trans）
    ↓
aclnnMatmulGetWorkspaceSize → aclnnMatmul
    ↓
aclnnMulsGetWorkspaceSize(alpha) → aclnnMuls
    ↓
aclnnMulsGetWorkspaceSize(beta) → aclnnMuls
    ↓
aclnnAddGetWorkspaceSize → aclnnAdd
    ↓
判断 NZ 输出？
    ↓ 是                ↓ 否
TransData ND→NZ      直接写回 matrixC
    ↓                    ↓
释放资源，返回
```

### 对子模块的修改

| 模块 | 修改内容 |
|------|----------|
| api/acl/acl_cblas/single_op/blas/gemm_ops.cpp | 替换 MatMulTemplate::ExecuteAsync |
| api/acl/acl_cblas/single_op/blas/gemv_ops.cpp | 替换 aclblasGemvEx 内部调用 |
| api/acl/common/prof_api_reg.cpp | 保留 profiling 类型（兼容性） |

### 错误处理

#### 系统错误

- Workspace 分配失败：返回 ACL_ERROR_MEMORY_ALLOC
- aclTensor 创建失败：返回 ACL_ERROR_INVALID_PARAM

#### 接口错误

- NZ 格式不支持：返回 ACL_ERROR_NOT_SUPPORTED
- trans 参数无效：返回 ACL_ERROR_INVALID_PARAM

## 安全检查

### 编码检查项

| 检查项 | 是否涉及 |
|--------|----------|
| 资源生命周期管理 | 是：workspace/aclTensor 需正确释放 |
| 创建新线程 | 否 |

## 兼容性检查

- **接口行为兼容**：对外签名不变，内部实现替换
- **Profiling 兼容**：保留旧 profiling 类型注册
- **OM 兼容**：不涉及 OM 文件格式

## DT 设计

### 测试边界

- 测试入口：aclblasGemmEx/aclblasHgemm/aclblasS8gemm 等接口
- 测试出口：输出数据正确性验证（与 aclblas 原实现对比）
- 打桩模块：aclnn 算子调用（可 mock）

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | ND 格式 GEMM/GEMV | 对比 aclblas vs aclnn 输出 | UT |
| 功能 | trans=T 场景 | stride 语义验证 | UT |
| 功能 | NZ 格式 | TransData 前后对比 | UT |
| 功能 | INT8 GEMM/GEMV | aclnnQuantMatmulV5 输出验证 | UT |
| 性能 | 执行性能对比 | aclblas vs aclnn 耗时 | ST |
| 精度 | FP16/BF16 精度容忍 | 1e-2 级别对比 | UT |
| 精度 | INT32 精度 | 逐元素对比 | UT |
| 兼容性 | executor 复用 | 多次调用验证 | UT |
| 特性交叉 | 动态 shape | shape 变化场景 | ST |

### 测试框架设计

利用现有 UT 框架，新增 CompositeBlasTest 测试类。

## 验收标准

1. 所有 UT 测试通过
2. 精度对比：FP16/BF16 容忍度 ≤ 1e-2，INT32 逐元素相等
3. 性能对比：ND 格式性能不低于 aclblas 原实现 90%
4. NZ 格式功能正确（允许 5-15% 性能开销）
5. executor 复用场景验证：确认无法实现累加语义，每次调用结果独立
6. alpha/beta 动态值场景：D2H 拷贝正确性验证

---

## 附录：接口映射表

| # | aclblas 接口 | 组合方案 | 核心算子 |
|---|-------------|----------|----------|
| 1 | aclblasGemmEx | Matmul + Muls + Muls + Add | aclnnMatmul |
| 2 | aclblasHgemm | 同上 | aclnnMatmul |
| 3 | aclblasS8gemm | QuantMatmulV5 + Muls + Muls + Add | aclnnQuantMatmulV5 |
| 4 | aclblasGemvEx | Matmul(n=1) + Muls + Muls + Add | aclnnMatmul |
| 5 | aclblasHgemv | 同上 | aclnnMatmul |
| 6 | aclblasS8gemv | QuantMatmulV5(n=1) + Muls + Muls + Add | aclnnQuantMatmulV5 |
| 7-12 | CreateHandleFor* | executor 复用（受限） | 同上 |

---

## 设计文档检查结果

- [x] 跨特性交叉影响：已按 cross_feature_check.md 逐场景分析，方案涉及静态/动态 shape 场景，不涉及图拆分和离线编译
- [x] 关键特性设计原则：组合方案在 aclblas 内部实现层，不影响 runtime 架构约束