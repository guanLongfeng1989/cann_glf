# aclop 下线 & aclnn 迁移方案

日期: 2026-06-03
状态: 草案

## 1. 背景

aclop 系列 API 是 CANN 早期提供的单算子执行接口，基于 `aclopExecuteV2` 的一次性执行模型。CANN 官方已推荐使用 aclnn 两段式接口（GetWorkspaceSize + Execute），具有预编译优化、更低的运行时开销。本方案分析 aclop 全量 API 的下线路径。

与 aclblas 下线不同（aclblas 是业务模块，内部使用 aclop），aclop 本身是 **基础设施层 API**，有两个层面的下线需要考虑：

1. **aclop API 的消费者**（如 aclblas 模块）→ 迁移到 aclnn
2. **aclop API 自身的实现**（op.cpp, op_compiler.cpp）→ 下线或保留兼容层

---

## 2. aclop API 全景梳理

### 2.1 API 分类

| 分类 | API | 功能 | 当前实现 |
|------|-----|------|----------|
| **执行** | `aclopExecute` | 单算子执行（已 deprecated） | `op.cpp:201-238` → `OpExecutor::ExecuteAsync` |
| **执行** | `aclopExecuteV2` | 单算子执行，刷新 outputDesc | `op.cpp:240-279` → `OpExecutor::ExecuteAsync` |
| **句柄** | `aclopCreateHandle` | 预创建算子句柄 | `op.cpp:105-150` → `OpExecutor::CreateOpHandle` |
| **句柄** | `aclopDestroyHandle` | 销毁句柄 | `op.cpp:152-156` |
| **句柄** | `aclopExecWithHandle` | 使用句柄执行 | `op.cpp:158-199` → `OpExecutor::ExecuteAsync(opHandle, ...)` |
| **编译** | `aclopCompile` | 编译算子 | `op_compiler.cpp:143-193` → `OpCompileProcessor::OpCompile` |
| **编译+执行** | `aclopCompileAndExecute` | 编译后执行 | `op_compiler.cpp:195-227` |
| **编译+执行** | `aclopCompileAndExecuteV2` | 编译后执行，刷新 outputDesc | `op_compiler.cpp:229-259` |
| **编译选项** | `aclSetCompileopt` | 设置编译选项 | `op_compiler.cpp:261-293` |
| **编译选项** | `aclGetCompileoptSize` | 获取编译选项大小 | `op_compiler.cpp:295-309` |
| **编译选项** | `aclGetCompileopt` | 获取编译选项值 | `op_compiler.cpp:311-326` |
| **编译选项** | `aclopSetCompileFlag` | 设置编译 flag | `op_compiler.cpp:328-333` |
| **推理** | `aclopInferShape` | 算子 shape 推理 | `op.cpp:683-783` |
| **推理** | `aclopUpdateParams` | 更新算子参数 | `op.cpp:314-338` |
| **Kernel注册** | `aclopCreateKernel` | 注册预编译 kernel 二进制 | `op.cpp:281-312` |
| **Kernel注册** | `aclopRegisterCompileFunc` | 注册自定义编译函数 | `op.cpp:668-681` |
| **Kernel注册** | `aclopUnregisterCompileFunc` | 注销编译函数 | `op.cpp:659-666` |
| **Kernel注册** | `aclopSetKernelArgs` | 设置 kernel 参数 | `op.cpp:355-372` |
| **Kernel注册** | `aclopSetKernelWorkspaceSizes` | 设置 workspace 大小 | `op.cpp:643-657` |
| **辅助** | `aclopSetAttr*` 系列 | 设置算子属性 | 独立实现 |
| **辅助** | `aclopSetModelDir` | 设置模型目录 | `op.cpp:53-80` |
| **辅助** | `aclopLoad` | 从内存加载模型 | `op.cpp:82-103` |
| **辅助** | `aclopCast` | 数据类型转换 | 独立实现 |
| **辅助** | `aclopSetMaxOpNum` | 设置最大算子队列数 | `op.cpp:340-353` |
| **辅助** | `aclGenGraphAndDumpForOp` | 生成算子图并 dump | `op_compiler.cpp:335-379` |

### 2.2 实现架构

```
aclop API 层 (acl_op.h, acl_op_compiler.h)
    ↓  (op.cpp, op_compiler.cpp)
内部封装层
    ├── acl::AclOp struct (types/acl_op_inner.h)
    ├── acl::OpExecutor::ExecuteAsync()
    ├── acl::OpCompileProcessor::OpCompile()
    └── acl::AclOpResourceManager (模型管理)
        ↓
底层引擎
    ├── GE OperatorFactory (算子工厂)
    ├── OpsProtoManager (算子原型管理)
    └── OpKernelSelector/OpKernelRegistry (kernel 选择/注册)
```

---

## 3. 下线方案：两个场景

### 场景一：aclnn 已有的算子 → 直接使用 aclnn 接口

#### 3.1.1 适用对象

所有调用 aclop API 来执行**内置算子**（如 GEMM、MatMul、Conv、Add 等）的代码。这些算子在 aclnn 中都有对应的高阶接口。

#### 3.1.2 替换原则

| aclop 模式 | aclnn 替代 | 说明 |
|-----------|-----------|------|
| `aclopExecuteV2("MatMul", ...)` | `aclnnMatmulGetWorkspaceSize` + `aclnnMatmul` | 内置 MatMul 算子 |
| `aclopExecuteV2("GEMM", ...)` | `aclnnGemmGetWorkspaceSize` + `aclnnGemm` | 内置 GEMM 算子 |
| `aclopExecuteV2("Add", ...)` | `aclnnAddGetWorkspaceSize` + `aclnnAdd` | 内置 Add 算子 |
| `aclopExecWithHandle(handle, ...)` | 复用 `aclOpExecutor*` | aclnn 的 executor 即等价于 aclopHandle |
| `aclopCompileAndExecute(...)` | `aclnn*GetWorkspaceSize` + `aclnn*` | 编译+执行两段式 |
| `aclopInferShape(...)` | aclnn GetWorkspaceSize 阶段内置 | aclnn 两段式天然包含 shape 推理 |
| `aclopCreateHandle(...)` | `aclnn*GetWorkspaceSize` 返回 executor | executor 即 handle |
| `aclopSetAttr*` 系列 | aclTensor/aclScalar 构造时处理 | aclnn 通过 Tensor 描述符表达属性 |

#### 3.1.3 典型替换示例

**示例 1：aclopExecuteV2 → aclnn**

```cpp
// ===== 旧模式：aclopExecuteV2 =====
aclTensorDesc descA = {ACL_FLOAT16, {m, k}, ACL_FORMAT_ND};
aclTensorDesc descB = {ACL_FLOAT16, {k, n}, ACL_FORMAT_ND};
aclTensorDesc descC = {ACL_FLOAT16, {m, n}, ACL_FORMAT_ND};
aclDataBuffer bufA{matrixA, lenA};
aclDataBuffer bufB{matrixB, lenB};
aclDataBuffer bufC{matrixC, lenC};
aclTensorDesc *inputDesc[] = {&descA, &descB};
aclTensorDesc *outputDesc[] = {&descC};
aclDataBuffer *inputs[] = {&bufA, &bufB};
aclDataBuffer *outputs[] = {&bufC};
aclopAttr attr;
aclopSetAttrBool(&attr, "transpose_a", transA);
aclopSetAttrBool(&attr, "transpose_b", transB);
aclopExecuteV2("MatMul", 2, inputDesc, inputs, 1, outputDesc, outputs, &attr, stream);

// ===== 新模式：aclnn =====
int64_t dimsA[] = {m, k};
aclTensor* tensorA = aclCreateTensor(dimsA, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, dimsA, 2, matrixA);
int64_t dimsB[] = {k, n};
aclTensor* tensorB = aclCreateTensor(dimsB, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, dimsB, 2, matrixB);
int64_t dimsC[] = {m, n};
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

**示例 2：aclopCreateHandle + aclopExecWithHandle → aclnn executor 复用**

```cpp
// ===== 旧模式 =====
aclopHandle* handle = nullptr;
aclopCreateHandle("MatMul", 2, inputDesc, 1, outputDesc, &attr, &handle);
// ... 多次执行 ...
aclopExecWithHandle(handle, inputs, outputs, stream);
aclopDestroyHandle(handle);

// ===== 新模式 =====
aclOpExecutor* executor = nullptr;
uint64_t workspaceSize = 0;
aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorC, transA, transB,
                            &workspaceSize, &executor);
// executor 即为可复用句柄，同一 shape/type 可多次调用
void* workspace = nullptr;
if (workspaceSize > 0) aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
aclnnMatmul(workspace, workspaceSize, executor, stream);
// ... 重复执行 ...
```

#### 3.1.4 aclop 特有功能的 aclnn 对应

| aclop 功能 | aclnn 对应 | 备注 |
|-----------|-----------|------|
| `aclopSetModelDir` + OM 模型加载 | `aclnnInit(nullptr)` | aclnn 使用统一的初始化，无需手动指定模型路径 |
| `aclopLoad(model, size)` | `aclnnInit(nullptr)` | 同上 |
| `aclopCreateKernel` 注册预编译二进制 | 无直接对应 | aclnn 的 kernel 管理由框架内部处理 |
| `aclopRegisterCompileFunc` 自定义编译函数 | 无直接对应 | 自定义算子走场景二方案 |
| `aclopInferShape` | GetWorkspaceSize 阶段内置 | aclnn 两段式设计天然包含 shape 推理 |
| `aclGenGraphAndDumpForOp` | aclnn 无直接对应 | 可考虑保留或标记 deprecated |
| `aclopCast` | `aclnnCast` | 直接对应 |
| `aclopSetCompileopt` 系列 | `aclnn` 编译选项 | aclnn 使用相同的底层编译框架，部分选项仍有效 |

#### 3.1.5 需要保留的 aclop API

以下 API 是 aclnn 的**补充**而非替代，建议保留或标记 deprecated 而非立即删除：

| API | 建议 | 理由 |
|-----|------|------|
| `aclSetCompileopt` 系列 | **保留** | aclnn 共享底层编译框架，JIT_COMPILE、DETERMINISTIC 等选项仍有效 |
| `aclopSetCompileFlag` | **保留** | fuzz 编译模式仍可能需要 |
| `aclGenGraphAndDumpForOp` | **deprecated** | 调试工具，可逐步下线 |
| `aclopSetMaxOpQueueNum` | **保留** | 资源管理配置，aclnn 可能复用 |

---

### 场景二：自定义算子 → 如何注册和使用

#### 3.2.1 适用对象

用户自己实现的自定义算子（非 CANN 内置），需要通过 aclop 机制注册并在运行时执行。当前 aclop 提供的自定义算子注册机制包括：

1. **`aclopRegisterCompileFunc`** — 注册自定义编译函数，提供 tensorDesc → kernelDesc 的转换逻辑
2. **`aclopCreateKernel`** — 直接注册预编译好的 kernel 二进制文件
3. **`aclopSetModelDir` / `aclopLoad`** — 加载预编译的 OM 模型

#### 3.2.2 当前自定义算子实现路径

当前项目中有两套自定义算子框架：

**路径 A：aclop 级别的自定义算子（编译函数注册）**

```cpp
// 用户自定义编译函数
aclError MyOpCompileFunc(int numInputs,
                         const aclTensorDesc *const inputDesc[],
                         int numOutputs,
                         const aclTensorDesc *const outputDesc[],
                         const aclopAttr *opAttr,
                         aclopKernelDesc *kernelDesc) {
    // 1. 根据 inputDesc/outputDesc 计算 kernel 参数
    // 2. 调用 aclopSetKernelArgs / aclopSetKernelWorkspaceSizes 设置
    return ACL_SUCCESS;
}

// 注册
aclopRegisterCompileFunc("MyCustomOp", MyOpCompileFunc);

// 使用
aclopExecuteV2("MyCustomOp", numInputs, inputDesc, inputs,
               numOutputs, outputDesc, outputs, &attr, stream);
```

**路径 B：GE 级别的自定义算子（BaseCustomOp 框架）**

```cpp
// 自定义算子类
class MyCustomOp : public ge::CompilableOp,
                   public ge::EagerExecuteOp,
                   public ge::ShapeInferOp {
 public:
  graphStatus Compile(gert::OpCompileContext *ctx) override;
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override;
  graphStatus InferShape(gert::InferShapeContext *ctx) override;
  graphStatus InferDataType(gert::InferDataTypeContext *ctx) override;
};

// 自动注册
REG_AUTO_MAPPING_OP(MyCustomOp);
```

#### 3.2.3 aclnn 时代的自定义算子方案

aclnn 官方**不提供**自定义算子注册 API（如 `aclnnRegisterCustomOp`）。因此自定义算子的 aclop 下线需要分情况处理：

**方案 A：通过 aclnn 内置算子组合实现（推荐）**

如果自定义算子的计算可以用 aclnn 内置算子组合表达，则直接在业务层用 aclnn 组合替代：

```cpp
// 自定义算子: MyFusedOp = Matmul(A, B) * alpha + C * beta
// 用 aclnn 组合实现:
void MyFusedOp(aclTensor* A, aclTensor* B, aclTensor* C,
               float alpha, float beta, aclTensor* out, aclrtStream stream) {
    // Step 1: temp = Matmul(A, B)
    aclnnMatmul(...)
    // Step 2: temp1 = Muls(temp, alpha)
    aclnnMuls(...)
    // Step 3: temp2 = Muls(C, beta)
    aclnnMuls(...)
    // Step 4: out = Add(temp1, temp2)
    aclnnAdd(...)
}
```

**方案 B：保留 aclop 自定义算子注册机制作为兼容层**

对于无法用 aclnn 组合表达的自定义算子（如 AscendC 自定义 kernel、Triton kernel），保留 aclop 的核心注册 API 作为兼容层：

需要保留的 API：
- `aclopRegisterCompileFunc` — 自定义编译函数注册
- `aclopCreateKernel` — 预编译 kernel 注册
- `aclopExecuteV2` — 执行入口
- `aclopInferShape` — shape 推理
- `aclopSetModelDir` / `aclopLoad` — OM 模型加载

**方案 C：使用 GE BaseCustomOp 框架（长期方向）**

对于 GE 项目内部的自定义算子，统一迁移到 `BaseCustomOp` 框架：

```cpp
// 自定义算子继承 BaseCustomOp 接口
class MyOp : public ge::CompilableOp, public ge::EagerExecuteOp {
    graphStatus Compile(gert::OpCompileContext *ctx) override {
        // 编译逻辑：生成 kernel 参数
    }
    graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
        // 执行逻辑
    }
};
REG_AUTO_MAPPING_OP(MyOp);
```

该框架独立于 aclop API，通过 GE 图编译框架管理自定义算子，是更长期的方向。

#### 3.2.4 方案对比

| 维度 | 方案A: aclnn组合 | 方案B: aclop兼容层 | 方案C: BaseCustomOp |
|------|-----------------|-------------------|---------------------|
| **适用场景** | 可用内置算子组合表达的自定义逻辑 | AscendC/Triton 自定义 kernel | GE 项目内部的自定义算子 |
| **aclop 依赖** | 无 | 需要保留核心 aclop API | 无 |
| **开发成本** | 低（组装 aclnn 调用） | 低（现有代码保留） | 中（需实现 CompilableOp/EagerExecuteOp） |
| **性能** | 取决于组合次数 | 与现有 aclop 相当 | GE 图编译优化 |
| **长期维护** | **推荐** | 过渡方案 | **推荐**（GE 项目） |

#### 3.2.5 自定义算子迁移决策树

```
自定义算子
    ↓
能否用 aclnn 内置算子组合表达？
    ↓ 是                              ↓ 否
方案 A：aclnn 组合                    是 GE 项目内部算子？
                                           ↓ 是              ↓ 否
                                      方案 C：BaseCustomOp   方案 B：aclop 兼容层
                                      REG_AUTO_MAPPING_OP    保留 aclopRegisterCompileFunc
                                                             + aclopExecuteV2
```

---

## 4. 下线计划

### 4.1 阶段一：消费者迁移（已完成/进行中）

| 模块 | 动作 | 状态 |
|------|------|------|
| aclblas GEMM | 内部实现迁移到 aclnnGemm | 进行中 |
| aclblas GEMV | 内部实现迁移到 aclnnGemm(n=1) | 进行中 |
| aclblas INT8 | 删除或保留 deprecated | 待定 |

### 4.2 阶段二：aclop API 标记 deprecated

| API 组 | 动作 |
|--------|------|
| `aclopExecute` | 已标记 deprecated |
| `aclopExecuteV2` | 标记 deprecated，注释引导使用 aclnn |
| `aclopCreateHandle` / `aclopExecWithHandle` | 标记 deprecated |
| `aclopCompileAndExecute*` | 标记 deprecated |
| `aclopInferShape` | 标记 deprecated |
| `aclopCast` | 保留（与 `aclnnCast` 等价） |
| `aclopCreateKernel` | 保留（自定义算子场景） |
| `aclopRegisterCompileFunc` | 保留（自定义算子场景） |
| `aclopSetModelDir` / `aclopLoad` | 保留（自定义算子场景） |
| `aclSetCompileopt` 系列 | 保留（共享编译选项） |
| `aclopSetCompileFlag` | 保留 |

### 4.3 阶段三：aclop API 下线（长期）

| API | 下线条件 |
|-----|---------|
| `aclopExecute` | 已 deprecated，可随时下线 |
| `aclopExecuteV2` | 所有消费者迁移到 aclnn 后 |
| `aclopCreateHandle` / `aclopExecWithHandle` | 所有消费者迁移到 aclnn 后 |
| `aclopCompileAndExecute*` | 所有消费者迁移到 aclnn 后 |
| `aclopInferShape` | 无外部消费者后 |
| `aclopCreateKernel` / `aclopRegisterCompileFunc` | 自定义算子全部迁移到 BaseCustomOp 后 |
| `aclopSetModelDir` / `aclopLoad` | 自定义算子全部迁移后 |

### 4.4 需要删除的文件

| 文件 | 操作 | 依赖 |
|------|------|------|
| `api/acl/acl_cblas/` | 删除 | aclblas 迁移完成 |
| `api/acl/acl_op_executor/` | 保留（aclop 核心实现） | 阶段三 |
| `api/acl/acl_op_compiler/` | 保留（aclop 核心实现） | 阶段三 |
| `inc/external/acl/acl_op.h` | 保留，标记 deprecated | 阶段三 |
| `inc/external/acl/acl_op_compiler.h` | 保留，标记 deprecated | 阶段三 |
| `tests/acl_ut/ut/acl/testcase/acl_builtinOp_unittest.cpp` | 修改 | 移除 aclop 测试或迁移 |

---

## 5. 示例

### 5.1 aclop 官方示例参考

https://gitcode.com/cann/asc-devkit/tree/9.0.0/examples/01_simd_cpp_api/02_features/01_invocation/aclop_invocation

### 5.2 项目内 aclop 使用参考

- `api/acl/acl_cblas/single_op/blas/gemm_ops.cpp` — `MatMulTemplate::ExecuteAsync()` 调用 `aclopExecuteV2("GEMM", ...)`
- `api/acl/acl_cblas/single_op/blas/gemv_ops.cpp` — GEMV 退化为 GEMM 调用 aclopExecuteV2
- `api/acl/acl_op_executor/single_op/op.cpp` — aclop API 实现核心
- `api/acl/acl_op_compiler/single_op/op_compiler.cpp` — aclop 编译 API 实现核心

---

## 6. 官方文档参考

- aclopExecuteV2: https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910beta1/API/ascendgraphapi/aclcppdevg_03_0250.html
- aclopExecWithHandle
- aclGetCompileoptSize
- aclopCompile
- aclopCompileAndExecute
- aclopCompileAndExecuteV2
