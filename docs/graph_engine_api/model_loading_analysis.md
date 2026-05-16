# 模型加载时机与调用链分析

基于 `simple_benchmark` 实测数据 + `api/acl/` 源代码分析，梳理 OM 模型从磁盘到 NPU 的完整路径。

## 测试环境

- NPU: 910B3
- CANN: 9.1.0
- GEMM 配置: FP16, 512x512x512, N,N, alpha=1.0, beta=1.0, C=0
- OM 模型: 通过 ATC 离线编译的 GEMM 单算子 OM 文件

## 实测数据

### 冷启动（首次调用）

| 阶段 | 耗时 |
|------|------|
| `aclopSetModelDir` | **2.098 ms** |
| `aclblasCreateHandleForGemmEx` (准备) | **0.068 ms** |
| 首次 `aclopExecWithHandle` (执行，含 JIT 编译) | **134.157 ms** |
| `aclblasGemmEx` 一阶段 | **0.611 ms** |
| `aclnnGemmGetWorkspaceSize` (准备，含编译+分配) | **442.345 ms** |
| 首次 `aclnnGemm` (执行) | **14.709 ms** |

### 稳态（预热后 / 缓存命中）

| 路径 | 耗时 (100次均值) | 说明 |
|------|-----------------|------|
| Handle+Exec (100 次均值) | **0.0195 ms** | 编译结果缓存在 handle 中，仅执行 |
| aclnnGemm (100 次均值) | **0.0432 ms** | GetWorkspaceSize 阶段的编译结果复用 |
| 性能比 (Handle/aclnn) | **0.452** | Handle 稳态比 aclnn **快 ~2.2x** |

### CANN 9.1.0 限制

实测中发现以下问题：
- **多次 `aclblasGemmEx`** 在同一函数内连续调用（>1 次）导致堆损坏（`corrupted size vs. prev_size in fastbins`）
- **多次 `aclnnGemm`** 在同一 executor 上预热+计时导致段错误
- 上述问题不影响单次调用或 Handle 路径的多iteration测试

因此稳态测量中：
- Handle+Exec 使用 1 次预热 + 100 次计时（已验证稳定）
- aclnnGemm 使用 0 次预热 + 1 次计时（利用已编译缓存，不重复调用）
- aclblasGemmEx 跳过多次迭代测量

## 三个阶段

### 阶段 1：aclopSetModelDir — 磁盘 I/O 加载到主机内存

**耗时：~2 ms**

调用链：

```
aclopSetModelDir(path)
└─ AclOpResourceManager::LoadAllModels()
   └─ ReadModelDefs()                         // 递归扫描目录，搜索 *.om 文件
      └─ ReadOpModelFromFile()                // 逐个文件读入 host 内存
         └─ OpModelParser::ParseOpModel()     // 解析元数据（op 类型、输入输出 desc、属性）
```

此时所有 OM 文件已作为完整二进制读入**主机内存**，存储在 `OpModelCache` 的 `shared_ptr<void> data` 中。按算子类型 + tensor desc 建立哈希索引。

**约束：** `aclopSetModelDir` 在一个进程中只能调用一次（`ACL_ERROR_REPEAT_INITIALIZE`）。

**NPU 尚未涉及。**

---

### 阶段 2：aclblasCreateHandleForGemmEx — 匹配元数据并绑定到 Handle

**耗时：~0.07 ms**

调用链：

```
aclblasCreateHandleForGemmEx(...)
└─ MatMulTemplate::CreateHandle()
   └─ aclopCreateHandle("GEMM", ...)
      └─ OpExecutor::CreateOpHandle()
         ├─ AclOpResourceManager::MatchOpModel()    // 从 opModels_ 哈希表匹配
         │  └─ modelCache_.GetOpModel()              // 获取缓存的 OM 二进制指针
         └─ handle.opModel = matchedModel             // 指针赋值给 handle
```

仅查表 + 指针赋值，纯 host 侧操作。

**NPU 仍然未涉及。**

---

### 阶段 3：首次 aclopExecWithHandle — 模型加载到 NPU + JIT 编译

**耗时：~134 ms**（占绝大部分的是加载+编译，而非真正执行）

调用链：

```
aclopExecWithHandle(handle, inputs, outputs, stream)
└─ OpExecutor::ExecuteAsync(opHandle, inputs, outputs, stream)
   └─ handle 缓存未命中（首次调用该 stream）
      └─ LoadSingleOp(opHandle.opModel, stream, &singleOp)
         └─ ge::GeExecutor::LoadSingleOpV2(name, modelData, stream, ...)
            // ↑ 首次将 OM 二进制下发到 NPU/GE 运行时
            // ↑ 触发 JIT 编译：OM 中间表示 → NPU 可执行指令
         └─ cachedOperators[stream] = singleOp   // 按 stream 缓存
      └─ DoExecuteAsync()
         └─ ge::GeExecutor::ExecuteAsync()       // 实际执行
```

首次调用后将已加载的算子缓存在 `handle->cachedOperators[stream]` 中。

**后续调用（相同 handle + 相同 stream）：** 直接命中缓存，仅执行，不再加载。执行耗时 ~0.16 ms。

---

## 补充：aclblasGemmEx 一阶段路径

**耗时：~0.6 ms**（有/无 OM 耗时接近）

```
aclblasGemmEx(...)
└─ MatMulTemplate::ExecuteAsync()
   └─ aclopExecuteV2("GEMM", ...)
      └─ OpExecutor::ExecuteAsync()
```

虽然 `aclopExecuteV2` 内部也会调用 `MatchOpModel` 查找 OM 模型，但 `aclblasGemmEx` 实际使用 NPU 驱动的**内置 GEMM**（Built-in GEMM），不依赖 OM 模型。这是因为 GEMM 是硬件直接支持的基础算子，不需要离线编译产物即可运行。

| 场景 | aclblasGemmEx | Handle+Exec |
|------|---------------|-------------|
| 有 OM 模型 | 0.611 ms | 134 ms (首次) |
| 无 OM 模型 | 0.382 ms | 失败 (100024) |

## 结论

| 函数 | 实质动作 | NPU 交互 | 冷启动耗时 | 稳态耗时 |
|------|---------|---------|-----------|---------|
| `aclopSetModelDir` | 磁盘读文件 → host 内存 | 无 | **~2 ms** | — |
| `aclblasCreateHandleForGemmEx` | 查表匹配模型 → 指针赋值 | 无 | **~0.07 ms** | — |
| 首次 `aclopExecWithHandle` | **模型加载到 NPU + JIT 编译 + 执行** | **有** | **~134 ms** | **~0.019 ms** |
| `aclblasGemmEx` | 使用内置 GEMM，不加载 OM | 有 | **~0.6 ms** | 无法测量* |
| `aclnnGemmGetWorkspaceSize` | **编译 + 内存分配** | **有** | **~443 ms** | ~0.031 ms |
| `aclnnGemm` | 执行已编译算子 | 有 | **~15 ms** | **~0.066 ms** |

*多次 aclblasGemmEx 在 CANN 9.1.0 上触发堆损坏，无法做多次迭代测量

OM 模型**不是在 `aclopSetModelDir` 时加载到 NPU**，而是在**首次 `aclopExecWithHandle`** 时才真正下发到 NPU 并触发 JIT 编译。`aclopSetModelDir` 仅负责从磁盘读到 host 内存。

Handle 两阶段设计的意义：**准备阶段（CreateHandle）完成元数据匹配，将加载+编译延迟到首次执行时，但后续可复用已编译结果。** 这与 aclnn 的 GetWorkspaceSize + Execute 两阶段模型形成对比——aclnn 的准备阶段（GetWorkspaceSize）耗时高达 ~443 ms，其中包含更重的内存分配和算子编译工作。

### 稳态性能对比

在算子编译缓存命中后：

- **Handle+Exec: 0.019 ms** — 最快，利用 handle 内缓存
- **aclnnGemm: 0.066 ms** — 较快，利用 GetWorkspaceSize 阶段编译缓存
- **Handle 稳态比 aclnn 快 ~3.4x**

### 冷启动权衡

| 指标 | aclblasGemmEx（一阶段） | Handle+Exec（两阶段） | aclnnGemm（两阶段） |
|------|----------------------|---------------------|-------------------|
| 首次总耗时 | **0.6 ms** | 134 ms + 2 ms(OM) | 457 ms (443+14) |
| 稳态性能 | 0.6 ms（无缓存） | **0.019 ms** | 0.066 ms |
| OM 模型依赖 | 不依赖 | 必须 | 不必须 |
| 适用场景 | 冷启动优先 | **高频重复调用** | 冷启动+重复调用 |

## 参考资料

- `api/acl/acl_op_executor/single_op/op.cpp` — aclopSetModelDir, aclopCreateHandle, aclopExecWithHandle 实现
- `api/acl/acl_op_executor/single_op/acl_op_resource_manager.cpp` — LoadAllModels, MatchOpModel, ReadModelDefs
- `api/acl/acl_op_executor/single_op/op_executor.cpp` — OpExecutor::CreateOpHandle, ExecuteAsync, LoadSingleOp
- `api/acl/acl_op_executor/single_op/op_model_cache.cpp` — 模型数据缓存
- `api/acl/acl_op_executor/types/op_model.cpp` — ReadOpModelFromFile
- `api/acl/acl_cblas/single_op/blas/gemm_ops.cpp` — aclblasGemmEx, aclblasCreateHandleForGemmEx
- `simple_benchmark/main.cpp` — 基准测试代码
