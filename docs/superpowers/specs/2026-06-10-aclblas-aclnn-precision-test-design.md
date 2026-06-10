# aclblas → aclnn 精度验证测试设计

## 目的

设计并实现一组独立的单文件测试用例，验证 aclnn 组合算子替换 aclblas 后，精度与 aclblas 算子一致。

读者：测试工程师、开发人员、资料编写人员。

## 范围

### 包括

- GEMM FP16 / FP32 / INT8 三种精度，alpha=1, beta=2
- GEMV FP16 / FP32 / INT8 三种精度，alpha=1, beta=2
- 每个用例一个独立文件，零外部依赖，完全自包含

### 不包括

- 性能基准测试
- BF16 精度验证
- 非 ACL_TRANS_N 的 transpose 场景
- Handle 复用场景
- NZ 格式转换场景

## 总体概述

### 项目介绍

本项目是 aclblas 迁移至 aclnn 组合算子的精度验证专项。目标是在替换前后，保证算子计算结果（数值精度）完全一致。

### 产品环境介绍

测试程序独立运行，不嵌入 GE 编译/执行流程。依赖 CANN 运行时库，直接在 NPU 设备上执行算子调用。

```
+------------------+      +-------------------+      +------------------+
|  CpuCompute()    |      | AclblasCompute()  |      |  AclnnCompute()  |
|  CPU golden ref  |      | JSON → atc → om   |      | Matmul+Muls+Add  |
+--------+---------+      +---------+---------+      +--------+---------+
         |                          |                         |
         v                          v                         v
    cpu_result              aclblas_result              aclnn_result
         |                          |                         |
         +---------- Compare -------+                         |
         |                          +--------- Compare --------+
         +----------------------------------------------------+
```

### 软件功能

每个测试用例文件执行三步验证：

1. CPU 参考计算（golden reference）
2. aclblas 原始实现计算
3. aclnn 组合算子计算
4. 三方两两对比，输出 PASS/FAIL

### 设计约束

- 单文件实现，不抽取公共函数，每个用例一个文件
- 采用平铺方式编写代码，方便测试人员和资料阅读
- 不参考 tests 目录下现有示例
- aclblas 需要创建 JSON 模型文件，用 atc 转换为 om 文件，调用 aclmdlSetFileName 设置模型路径
- aclnn 使用组合算子，不实现 inplace 方式

### 假设和依赖关系

- 开发环境已安装 CANN Toolkit，atc 工具可用
- NPU 设备驱动正常运行
- 依赖库：libacl_cblas.so, libaclnn_op_infer.so, libaclnn_math.so, libaclnn_base.so, libascendcl.so

# GEMM FP16/FP32/INT8 测试需求

## 整体介绍

GEMM（General Matrix Multiply）是最常用的矩阵乘法操作，公式为 `C = alpha × A × B + beta × C`。

- FP16 使用 `aclblasHgemm` / `aclnnMatmul + aclnnMuls + aclnnAdd`
- FP32 使用 `aclblasGemmEx` / `aclnnMatmul + aclnnMuls + aclnnAdd`
- INT8 使用 `aclblasS8gemm` / `aclnnQuantMatmulV5 + aclnnMuls + aclnnAdd`

## 功能需求

### GEMM 精度验证

1. 介绍

验证三种精度下，aclblas、aclnn、CPU 三者的计算结果一致。

2. 输入

| 参数 | 值 |
|------|-----|
| m | 64 |
| n | 128 |
| k | 96 |
| alpha | 1 |
| beta | 2 |
| transA | ACL_TRANS_N |
| transB | ACL_TRANS_N |
| 数据填充 | 确定性种子填充，FP16/FP32 使用 [-1.0, 1.0] 范围随机值，INT8 使用 [-8, 7] 范围整数 |

3. 处理

```
CpuCompute(A, B, C, out):
  CPU 纯标量计算: out = alpha * A * B + beta * C

AclblasCompute(stream, dA, dB, dC, dOut):
  1. 创建 JSON 描述模型（输入/输出 Tensor shape, dtype）
  2. 调用 atc 转换为 .om 文件
  3. aclmdlSetFileName 加载模型
  4. 设置输入输出 buffer
  5. 执行推理，结果写入 dOut

AclnnCompute(stream, dA, dB, dC, dOut):
  FP16/FP32:
    Step1: aclnnMatmul(dA, dB, dMatmulOut)     → dMatmulOut = A @ B
    Step2: aclnnMuls(dMatmulOut, alpha, dM1)   → dM1 = alpha * dMatmulOut
    Step3: aclnnMuls(dC, beta, dM2)            → dM2 = beta * dC
    Step4: aclnnAdd(dM1, dM2, dOut)            → dOut = dM1 + dM2
  INT8:
    Step1: aclnnQuantMatmulV5(dA, dB, dMatmulOut, x2Scale=1.0)
    Step2-4: 同上，但数据类型为 INT32，scalar 类型为 ACL_INT32
```

4. 输出

- 三个输出缓冲区：cpu_result, aclblas_result, aclnn_result
- 对比结果 PASS/FAIL

### GEMV 精度验证

1. 介绍

验证三种精度下矩阵-向量乘法的精度一致性，公式为 `y = alpha × A × x + beta × y`。

2. 输入

| 参数 | 值 |
|------|-----|
| m | 128 |
| n | 64 |
| alpha | 1 |
| beta | 2 |
| transA | 不支持（aclnnMatmul 不支持 transpose） |
| 数据填充 | 同 GEMM |

3. 处理

```
CpuCompute(A, x, y, out):
  CPU 纯向量计算: out = alpha * A * x + beta * y

AclblasCompute(stream, dA, dx, dy, dOut):
  同 GEMM 流程，使用对应精度接口 (Hgemv/GemvEx/S8gemv)

AclnnCompute(stream, dA, dx, dy, dOut):
  将向量 x 和 y 视为列矩阵 {n,1} 和 {m,1}
  复用 GEMM 组合方案，n=1 特化
  FP16/FP32: aclnnMatmul → aclnnMuls → aclnnMuls → aclnnAdd
  INT8:      aclnnQuantMatmulV5 → aclnnMuls → aclnnMuls → aclnnAdd
```

4. 输出

- 三个输出缓冲区：cpu_result, aclblas_result, aclnn_result
- 对比结果 PASS/FAIL

## 非功能需求

### 可测试性

每个文件编译为独立可执行文件，直接 `./test_gemm_fp16` 即可运行并看到 PASS/FAIL 输出。

### 可移植性

测试仅依赖 CANN 运行时库，不依赖特定 OS 特性。

## 性能

### 执行性能

本测试为精度验证用途，不追求极致性能。atc 编译过程可能耗时较长（秒级），但算子执行本身在毫秒级。

## 接口设计

不涉及新增接口。

## 软件设计

### 关键数据结构

每个测试用例使用以下固定 shape：

| 用例 | 数据类型 | m | n | k | 容差 |
|------|----------|---|---|---|------|
| GEMM FP16 | FP16 | 64 | 128 | 96 | 1e-2 |
| GEMM FP32 | FP32 | 64 | 128 | 96 | 1e-5 |
| GEMM INT8 | INT8→INT32 | 64 | 128 | 96 | 0（精确匹配） |
| GEMV FP16 | FP16 | 128 | 64 | — | 1e-2 |
| GEMV FP32 | FP32 | 128 | 64 | — | 1e-5 |
| GEMV INT8 | INT8→INT32 | 128 | 64 | — | 0（精确匹配） |

### 关键技术/算法

**aclblas JSON 模型格式**：

每个 GEMM 用例的 JSON 示例：

```json
[{
  "op": "GEMM",
  "input_desc": [
    {"format": "ND", "shape": [64, 96], "type": "float16"},
    {"format": "ND", "shape": [96, 128], "type": "float16"},
    {"format": "ND", "shape": [64, 128], "type": "float16"},
    {"format": "ND", "shape": [], "type": "float16"},
    {"format": "ND", "shape": [], "type": "float16"}
  ],
  "output_desc": [
    {"format": "ND", "shape": [64, 128], "type": "float16"}
  ],
  "attr": [
    {"name": "transpose_a", "type": "bool", "value": false},
    {"name": "transpose_b", "type": "bool", "value": false}
  ]
}]
```

**aclnn 组合算子调用流程**：

1. aclCreateTensor 创建每个 Tensor 描述符
2. aclnn*GetWorkspaceSize 获取 workspace 大小并创建 executor
3. aclrtMalloc workspace 内存
4. aclnn* 执行算子
5. aclrtFree workspace，aclDestroyTensor 清理

**INT8 特殊处理**：

- aclnnQuantMatmulV5 需要 x2Scale 参数（FLOAT32=[1], value=1.0）
- 其他 scale/offset 传 nullptr，groupSize=0
- 输出类型为 INT32

### 流程设计

```
main()
├── aclInit()
├── aclrtSetDevice(0)
├── aclrtCreateContext()
├── aclrtCreateStream()
├── 准备输入数据 A, B, C（确定性填充）
├── CpuCompute(A, B, C, cpu_out)
├── AclblasCompute(stream, dA, dB, dC, d_aclblas_out)
│   ├── 创建 JSON 文件
│   ├── 调用 atc --singleop 转换为 .om
│   ├── aclopSetModelDir 加载模型目录
│   ├── aclopExecuteV2 执行算子
│   ├── 执行推理
│   └── D2H 回拷
├── AclnnCompute(stream, dA, dB, dC, d_aclnn_out)
│   ├── 创建 Tensor 描述符
│   ├── Step1: Matmul/QuantMatmulV5
│   ├── Step2: Muls(alpha)
│   ├── Step3: Muls(beta)
│   └── Step4: Add
├── Compare(cpu_out, aclblas_out, tolerance) → bool
├── Compare(cpu_out, aclnn_out, tolerance)   → bool
├── Compare(aclblas_out, aclnn_out, tolerance) → bool
├── 输出三方对比结果
└── 清理 (aclrtFree, aclDestroyTensor, aclrtDestroyStream, aclFinalize)
```

### 错误处理

#### 系统错误

- ACL 初始化失败 → 输出 `[FATAL] aclInit failed`，返回 1
- 内存分配失败 → 输出 `[ERROR] aclrtMalloc failed`，返回 1
- atc 转换失败 → 输出 `[ERROR] atc conversion failed`，跳过该用例
- 算子执行失败 → 输出 `[ERROR] aclnn* execute failed`，返回 1

#### 接口错误

- Tensor 创建返回空指针 → 输出 `[ERROR] aclCreateTensor failed`
- Workspace 获取失败 → 输出 `[ERROR] GetWorkspaceSize failed`

### 安全检查

不涉及编码军规场景。

## 兼容性检查

本测试为独立可执行程序，不涉及兼容性场景。

## DT设计

### 测试边界

- 测试入口：每个测试用例的 main() 函数
- 测试出口：三方结果逐元素对比，误差在容差范围内判定 PASS
- 不依赖其他模块

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | GEMM FP16 alpha=1, beta=2 精度 | 三方对比 | ST |
| 功能 | GEMM FP32 alpha=1, beta=2 精度 | 三方对比 | ST |
| 功能 | GEMM INT8 alpha=1, beta=2 精度 | 三方对比 | ST |
| 功能 | GEMV FP16 alpha=1, beta=2 精度 | 三方对比 | ST |
| 功能 | GEMV FP32 alpha=1, beta=2 精度 | 三方对比 | ST |
| 功能 | GEMV INT8 alpha=1, beta=2 精度 | 三方对比 | ST |
| 精度 | FP16 容差 1e-2 | 逐元素对比 | ST |
| 精度 | FP32 容差 1e-5 | 逐元素对比 | ST |
| 精度 | INT8 精确匹配 | 逐元素对比 | ST |

### 测试框架设计

当前测试为独立可执行程序，不需要额外测试框架。每个文件编译后直接执行，从返回值和 stdout 判断结果。

## 验收标准

1. 6 个测试用例全部编译通过
2. 6 个测试用例全部执行 PASS
3. aclnn 结果与 aclblas 结果精度一致
4. 两者均与 CPU golden reference 一致

## 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 测试使用固定 shape，在静态 shape 场景下验证精度一致性 |
| 动态 Shape | 不适用 | 本测试使用固定 shape，不涉及动态 shape 路径 |
| 动态 Shape 静态子图 | 不适用 | 测试为独立可执行程序，不嵌入 GE 图编译/执行流程 |
| 离线场景（atc 编译） | 适用 | aclblas 测试用例需要 atc 将 JSON 转换为 OM，影响离线编译产物 |
| 在线场景 | 不适用 | 测试为独立可执行程序，不与框架适配层交互 |

## 用例文件清单

| 文件名 | 说明 |
|--------|------|
| `test_gemm_fp16.cpp` | GEMM FP16 精度验证 |
| `test_gemm_fp32.cpp` | GEMM FP32 精度验证 |
| `test_gemm_int8.cpp` | GEMM INT8 精度验证 |
| `test_gemv_fp16.cpp` | GEMV FP16 精度验证 |
| `test_gemv_fp32.cpp` | GEMV FP32 精度验证 |
| `test_gemv_int8.cpp` | GEMV INT8 精度验证 |

## 构建方式

在 `tests/aclblas_aclnn_precision/CMakeLists.txt` 中为每个用例添加独立的 `add_executable` 目标。
