# aclop 废弃 & aclnn 迁移方案

日期: 2026-06-03
状态: 草案

## 1. 背景

aclop 系列 API 是 CANN 早期提供的单算子执行接口，基于 `aclopExecuteV2` 的一次性执行模型。CANN 官方已推荐使用 aclnn 两段式接口（GetWorkspaceSize + Execute），具有预编译优化、更低的运行时开销。本方案分析 aclop 全量 API 的废弃路径。

与 aclblas 废弃不同（aclblas 是业务模块，内部使用 aclop），aclop 本身是 **基础设施层 API**，有两个层面的废弃需要考虑：

1. **aclop API 的消费者**（如 aclblas 模块）→ 迁移到 aclnn
2. **aclop API 自身的实现**（op.cpp, op_compiler.cpp）→ 废弃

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

## 3. 废弃方案：两个场景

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

---

### 场景二：自定义算子 → 完全迁移到 aclnn 调用方式

#### 3.2.0 aclnn算子组合
如果可以使用aclnn算子组合实现，建议直接使用aclnn算子组合。

#### 3.2.1 其他

用户自己实现的自定义算子（非 CANN 内置），当前通过 aclop 机制注册和执行。涉及以下 API：

1. **`aclopRegisterCompileFunc`** — 注册自定义编译函数
2. **`aclopCreateKernel`** — 注册预编译 kernel 二进制
3. **`aclopExecuteV2`** — 执行入口
4. **`aclopInferShape`** — shape 推理
5. **`aclopSetModelDir` / `aclopLoad`** — 加载 OM 模型

这些 API **全部不保留**，自定义算子完全使用 aclnn 两段式调用方式。

#### 3.2.2 aclnn 调用方式

自定义算子迁移到 aclnn 后，统一使用 **GetWorkspaceSize + Execute** 两段式调用：

```cpp
// Step 1: 创建 aclTensor（输入/输出）
int64_t dimsA[] = {M, K};
aclTensor* tensorA = aclCreateTensor(...);
int64_t dimsB[] = {K, N};
aclTensor* tensorB = aclCreateTensor(...);
int64_t dimsC[] = {M, N};
aclTensor* tensorC = aclCreateTensor(...);

// Step 2: 获取 workspace 大小 + 获取 executor
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
aclnnMyCustomOpGetWorkspaceSize(tensorA, tensorB, tensorC,
                                &workspaceSize, &executor);

// Step 3: 分配 workspace 并执行
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
aclnnMyCustomOp(workspace, workspaceSize, executor, stream);

// Step 4: 清理
aclrtFree(workspace);
aclDestroyTensor(tensorA);
aclDestroyTensor(tensorB);
aclDestroyTensor(tensorC);
```

**关键点**：
- 自定义算子需要生成对应的 `aclnnMyCustomOpGetWorkspaceSize` + `aclnnMyCustomOp` 函数对
- 这通过 CANN 算子开发工具链（如 Ascend C 算子开发框架）完成，算子编译后自动生成 aclnn 接口
- executor 可在相同 shape/dtype 的调用间复用

#### 3.2.3 与 aclop 模式的对比

| aclop 模式 | aclnn 对应 | 说明 |
|-----------|-----------|------|
| `aclopRegisterCompileFunc` | 算子开发工具链自动生成 | 不再手动注册编译函数 |
| `aclopCreateKernel` | 算子编译后自动生成 aclnn 接口 | 不再手动注册 kernel 二进制 |
| `aclopExecuteV2("CustomOp", ...)` | `aclnnCustomOpGetWorkspaceSize` + `aclnnCustomOp` | 两段式调用 |
| `aclopInferShape` | GetWorkspaceSize 阶段内置 | 形状推理在 workspace 阶段完成 |
| `aclopSetModelDir` / `aclopLoad` | aclnn 自动管理 | 不再手动指定模型路径 |
| `aclopCreateHandle` + `aclopExecWithHandle` | `aclOpExecutor*` 复用 | executor 即等价于 handle |

#### 3.2.4 官方示例参考

aclnn 调用方式的完整示例请参考 CANN 官方示例仓库：

https://gitcode.com/cann/asc-devkit/blob/9.0.0/examples/01_simd_cpp_api/02_features/01_invocation/aclnn_invocation/README.md

该示例展示了 aclnn 两段式调用的完整流程，包括 tensor 创建、workspace 管理、executor 复用等。

#### 3.2.5 aclop 自定义算子迁移步骤

```
当前 aclop 自定义算子
    ↓
1. 使用 Ascend C 算子开发框架重新实现算子（如尚未实现）
    ↓
2. 编译生成 OM 模型，自动生成 aclnn*GetWorkspaceSize + aclnn* 接口
    ↓
3. 业务代码替换：aclopExecuteV2 → aclnn 两段式调用
    ↓
4. 删除 aclopRegisterCompileFunc / aclopCreateKernel 注册代码
    ↓
5. 删除 aclopSetModelDir / aclopLoad 加载代码
    ↓
完成迁移，无 aclop 依赖
```

---

## 4. 废弃计划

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

### 4.3 阶段三：aclop API 废弃（长期）

| API | 废弃条件 |
|-----|---------|
| `aclopExecute` | 已 deprecated，可随时废弃 |
| `aclopExecuteV2` | 所有消费者迁移到 aclnn 后 |
| `aclopCreateHandle` / `aclopExecWithHandle` | 所有消费者迁移到 aclnn 后 |
| `aclopCompileAndExecute*` | 所有消费者迁移到 aclnn 后 |
| `aclopInferShape` | 无外部消费者后 |
| `aclopCreateKernel` / `aclopRegisterCompileFunc` | 自定义算子全部迁移到 aclnn 后 |
| `aclopSetModelDir` / `aclopLoad` | 自定义算子全部迁移到 aclnn 后 |

---

## 5. 示例

### 5.1 aclnn 调用方式官方示例参考

https://gitcode.com/cann/asc-devkit/blob/9.0.0/examples/01_simd_cpp_api/02_features/01_invocation/aclnn_invocation/README.md

该示例展示了 aclnn 两段式调用（GetWorkspaceSize + Execute）的完整流程。

### 5.2 aclop 官方示例参考（已 deprecated）

https://gitcode.com/cann/asc-devkit/tree/9.0.0/examples/01_simd_cpp_api/02_features/01_invocation/aclop_invocation

### 5.3 项目内 aclop 使用参考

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
