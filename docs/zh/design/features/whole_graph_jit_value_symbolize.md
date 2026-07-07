# 简介

## 目的

本文档描述 Whole-Graph JIT 值依赖符号化推导方案，面向 GE 编译器开发人员和 JIT 执行器开发者。

本方案解决：开启自动融合但未开启 SliceSchedule 时，值依赖算子（如 Reshape）在编译期因无法获取输入 Data 的真实 Tensor 值而符号化推导失败，导致融合不可用的问题。

## 范围

- 包含：开启自动融合（`--enable_autofuse=true`）但未开启 SliceSchedule（`--experimental_enable_jit_executor_v2=false`）时的值依赖符号化推导方案
- 包含：`SYMBOLIZE_VALUE_TYPE_ONLY` 类型的新增实现
- 包含：执行期整图 EP 创建、BuildCompileInputs 值依赖 Data 数据拷贝、Guard 匹配方案
- 不包含：SliceSchedule 切图流程的修改、离线 ATC 编译流程的修改、`SYMBOLIZE_VALUE_TYPE_SUM` 的修改

# 总体概述

## 软件概述

### 项目介绍

GE (Graph Engine) 是 CANN 的图编译与执行引擎。当前自动融合（Autofuse）和 SliceSchedule 通过 `AUTOFUSE_FLAGS` 环境变量共同控制。SliceSchedule 路径下已有完整的符号化推导 → 切图 → 守卫匹配 → 子图编译执行的流程，但"仅开启自动融合、不开切图"的场景缺少对值依赖算子的支持。

### 产品环境介绍

Whole-Graph JIT 复用 SliceSchedule 的 JIT 基础设施，涉及的组件及调用关系：

```
ge_api.cc                          对外 API 接口（Session 类）
  │
  ├─ InnerSession                  dispatch 到 UserGraphsManager
  │
  ├─ UserGraphsManager             图管理器，ShouldUseJitExecutor 统一决策
  │     ├─ UserGraphControl        单图 JIT 控制，管理 JitExecutor 池
  │     │     ├─ JitExecutor       执行引擎，Execute/ProcessAndExecuteGraphAsync
  │     │     │     ├─ ExecutionOrder    执行片段管理，AddNewSlice
  │     │     │     │     └─ ExecutionPoint    图片段 + GuardCheckCache
  │     │     │     ├─ CompileContext    编译上下文，GertTensor2Tensor 传递 value
  │     │     │     └─ CompiledModelCache 编译产物持久化
  │     │     ├─ GuardCheckCache         守卫匹配缓存（≤10 GEP）
  │     │     └─ GuardedExecutionPoint   编译图 + GuardCheckFunc
  │     └─ GraphManager                 传统编译路径（fallback）
  │
  ├─ SymbolicShapeSymbolizer       符号化推导
  │     ├─ SymbolizeRootGraph       为 Data 节点创建 Shape/Value 符号
  │     └─ InputValueElementSource  逐元素值符号来源
  │
  ├─ DoBuildModel                  编译流程
  │     ├─ Symbolize + Infer        符号化推导
  │     ├─ AutoFusePass             自动融合 Pass
  │     └─ GuardCodegen             守卫代码生成 + 编译
  │
  └─ CompileContext::Compile        编译上下文
```

Whole-Graph JIT 与 SliceSchedule 共用上述全部组件，唯一区别是**不做切图**，整图作为一个 `ExecutionPoint` 执行。

## 软件功能

1. **编译期弱处理**：`CompileGraph` → `CompileCompleteGraph`（传统编译），`BuildGraph` → no-op
2. **执行期整图 EP**：执行期 `AddNewSlice` 创建不切图的整图 ExecutionPoint
3. **值依赖 Data 符号化**：实现 `SYMBOLIZE_VALUE_TYPE_ONLY`，为值依赖 Data 创建逐元素符号值
4. **值依赖 Guard 匹配**：`GuardCheckFunc` 包含值逐元素比较，命中后复用已编译模型

## 设计约束

- 不修改 SliceSchedule 现有的切图逻辑
- 不修改离线 ATC 编译路径
- 不修改 `SYMBOLIZE_VALUE_TYPE_SUM`（Repeat 算子专用）
- 不新增对外 API 接口

## 假设和依赖关系

- 依赖现有的 JIT 基础设施（`UserGraphControl`、`JitExecutor`、`ExecutionPoint`、`GuardCheckCache`、`CompileContext`）
- 依赖现有的符号化基础设施（`SymbolicShapeSymbolizer`、`SymbolicShapeInference`、`GuardCodegen`）
- 依赖 `AttrUtils::GetInt/SetInt` 属性读写机制

# Whole-Graph JIT 值依赖符号化 — 需求分析 & 设计

## 整体介绍

### 问题根因

以 `Data → Reshape` 图为例：

1. Reshape 的第二个输入（shape tensor）是值依赖输入（`_is_value_depend`）
2. `InferShape4Reshape` 通过 `GetInputSymbolTensor(1)` → `GetSymbolicValue()` 获取目标 shape
3. 编译期 `SymbolizeRootGraph` 仅对 Repeat 的 Data 调用 `SymbolizeInputValueForRepeat`（`TYPE_SUM`），其他 Data 不设置 `symbolic_value`
4. 编译期无真实用户输入值，`GeTensor` 的 data 为空
5. → `GetInputSymbolTensorHolder` 返回 nullptr → Reshape 符号化推导失败 → 融合中断

### 方案概要

将"仅开启自动融合、未开启 SliceSchedule"的场景统一到 JIT 执行框架下，**不做切图**。编译期 defer 符号化推导（`CompileGraph` 走传统编译），执行期用真实 Tensor 完成推导和编译（`BuildCompileInputs` 拷贝数据 → `Symbolize` → `AutoFusePass` → 编译）。

## 功能需求

GE 对外提供两条互斥的执行路径：

- **路径 A**：`AddGraph → CompileGraph → LoadGraph → ExecuteGraphWithStreamAsync`
- **路径 B**：`AddGraph → BuildGraph → RunGraph / RunGraphAsync`

---

### 路径 A：AddGraph → CompileGraph → LoadGraph → ExecuteGraphWithStreamAsync

#### A.0 AddGraph：JIT 决策与分流（两条路径共用）

`AddGraph` 判断图是否支持 JIT，支持则创建 `UserGraphControl`，不支持则走传统 `graph_manager_`。

**`user_graphs_manager.cc:AddGraph` — 修改前（line 26-30）：**
```cpp
Status UserGraphsManager::AddGraph(uint32_t user_graph_id, const Graph &graph,
                                   const std::map<std::string, std::string> &options) {
  if (!EnableSliceSchedule()) {
    return graph_manager_.AddGraph(user_graph_id, graph, options, domi::GetContext());
  }
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  // ... SliceSchedule 支持判断 + 创建 UserGraphControl ...
```

**修改后：**
```cpp
Status UserGraphsManager::AddGraph(uint32_t user_graph_id, const Graph &graph,
                                   const std::map<std::string, std::string> &options) {
  // Whole-Graph JIT: 自动融合未开启时走传统路径
  if (!EnableAutofuse()) {
    return graph_manager_.AddGraph(user_graph_id, graph, options, domi::GetContext());
  }
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);

  // SliceSchedule: 开启 jit_executor_v2 时走原有逻辑
  if (EnableSliceSchedule()) {
    if (!IsGraphSupportSliceSchedule(compute_graph, options)) {
      slice_schedule_unsupported_set_.insert(user_graph_id);
      return graph_manager_.AddGraph(user_graph_id, graph, options, domi::GetContext());
    }
  }
  // Whole-Graph JIT: auto-fuse ON, SliceSchedule OFF, 无额外限制

  // 创建 UserGraphControl（SliceSchedule 和 Whole-Graph 共用）
  SetLocalOmgContext(domi::GetContext());
  GetThreadLocalContext().SetGraphOption(options);
  std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
  auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
  if (iter == ids_to_user_graph_ctrl_.end()) {
    auto user_graph_ctrl = MakeUnique<UserGraphControl>(user_graph_id, compute_graph,
        compile_context_, graph_manager_, options);
    ids_to_user_graph_ctrl_[user_graph_id] = std::move(user_graph_ctrl);
  }
  return SUCCESS;
}
```

后续分发方法中 `ShouldUseSliceSchedule` → `ShouldUseJitExecutor`（见 [公共组件：决策函数](#公共组件决策函数-shouldusejitexecutor)）。

#### A.1 编译期：CompileGraph 弱处理

**`user_graphs_manager.cc:97-105` — 修改前：**
```cpp
Status UserGraphsManager::CompileGraph(uint32_t user_graph_id, uint64_t session_id,
                                        const vector<ge::Tensor> &inputs) {
  if (!ShouldUseSliceSchedule(user_graph_id)) {
    return graph_manager_.CompileGraph(user_graph_id, session_id, inputs);
  }
  UserGraphControl *user_graph_control = GetUserGraphControl(user_graph_id);
  GE_ASSERT_NOTNULL(user_graph_control);
  GE_ASSERT_SUCCESS(user_graph_control->CompileGraph(session_id));
  return SUCCESS;
}
```

**修改后：**
```cpp
Status UserGraphsManager::CompileGraph(uint32_t user_graph_id, uint64_t session_id,
                                        const vector<ge::Tensor> &inputs) {
  if (!ShouldUseJitExecutor(user_graph_id)) {
    return graph_manager_.CompileGraph(user_graph_id, session_id, inputs);
  }
  UserGraphControl *user_graph_control = GetUserGraphControl(user_graph_id);
  GE_ASSERT_NOTNULL(user_graph_control);
  GE_ASSERT_SUCCESS(user_graph_control->CompileGraph(session_id));
  return SUCCESS;
}
```

**`user_graph_ctrl.cc:171-192` — CompileGraph，修改后：**
```cpp
Status UserGraphControl::CompileGraph(uint64_t session_id) {
  bool is_unknown_input_shape{false};
  const auto &inputs = order_.GetInputTensors(is_unknown_input_shape);
  // Whole-Graph JIT: 与 is_unknown_input_shape 并列，直接 CompileCompleteGraph
  if (is_unknown_input_shape || IsWholeGraphJitMode()) {
    GE_ASSERT_SUCCESS(CompileCompleteGraph(session_id));
    return SUCCESS;
  }
  // SliceSchedule 原有逻辑
  auto compile_task = MakeUnique<UserGraphExecution>(user_graph_id_, inputs, nullptr, session_id);
  auto jit_executor = jit_executor_pool_.GetIdleExecutor();
  auto ret = jit_executor->CompileGraph(*compile_task, session_id);
  jit_executor_pool_.BackToIdle(jit_executor);
  if (ret == ge::GE_GRAPH_NOT_BUILT) {
    GE_ASSERT_SUCCESS(CompileCompleteGraph(session_id));
  }
  return SUCCESS;
}
```

> Whole-Graph JIT 下 `CompileGraph` 走 `CompileCompleteGraph` 传统编译（用 hintShape），不创建 GEP。编译产物通过 `user_graph_id_to_ins_id` 记录，供 `GetCompiledGraphSummary` 使用。EP 留到执行期首次 `FirstPoint` → `AddNewSlice` 创建。

#### A.2 CompiledGraphSummary 兼容性分析

TorchAir 调用 `GetCompiledGraphSummary` 获取编译后图的结构信息，用于分配内存、设置流/事件、校验输出 shape。

| 接口 | 适用场景 | 说明 |
|------|---------|------|
| `IsStatic()` | 静态 + 动态 | 编译期确定，不依赖输入 |
| `GetConstMemorySize()` | 静态 + 动态 | 权重等常量内存，与输入无关 |
| `GetFixedFeatureMemorySize()` | 静态 + 动态 | 固定特征内存，与输入无关 |
| `GetFeatureMemoryBaseRefreshable()` | 静态 + 动态 | 编译期确定，与输入无关 |
| `GetStreamNum()` / `GetEventNum()` | 静态 + 动态 | 图结构决定，与输入无关 |
| `GetExternalWeightPaths()` | 静态 + 动态 | 文件路径，与输入无关 |
| `GetFeatureMemorySize()` | 仅静态准确 | 中间 tensor shape 决定，动态输入下为估算值 |
| `GetOutputShapes()` | 仅静态准确 | 输出 tensor shape 决定，动态输入下为估算值 |
| `GetRefreshableFeatureMemorySize()` | 仅静态准确 | 动态输入下为估算值 |
| `GetIOIndexesWithSameAddr()` | 仅静态准确 | 动态输入下为估算值 |

> 前 6 个接口与输入无关，静态/动态均适用。后 4 个接口在静态输入时精确，动态输入时与 SliceSchedule 行为一致（hintShape 估算），TorchAir 已有处理。**Whole-Graph JIT 无新增兼容性问题。**

#### A.3 加载期：LoadGraph 弱处理

**`user_graphs_manager.cc:117-126` — 修改前：**
```cpp
Status UserGraphsManager::LoadGraph(const uint32_t user_graph_id,
                                    const std::map<AscendString, AscendString> &options,
                                    void *stream) {
  if (!ShouldUseSliceSchedule(user_graph_id)) {
    return graph_manager_.LoadGraph(user_graph_id, options, stream);
  }
  UserGraphControl *user_graph_control = GetUserGraphControl(user_graph_id);
  GE_ASSERT_NOTNULL(user_graph_control);
  GE_ASSERT_SUCCESS(user_graph_control->LoadGraph(options, stream));
```

**修改后：**
```cpp
Status UserGraphsManager::LoadGraph(const uint32_t user_graph_id,
                                    const std::map<AscendString, AscendString> &options,
                                    void *stream) {
  if (!ShouldUseJitExecutor(user_graph_id)) {
    return graph_manager_.LoadGraph(user_graph_id, options, stream);
  }
  // Whole-Graph JIT 下走 JitExecutor::LoadGraph
  UserGraphControl *user_graph_control = GetUserGraphControl(user_graph_id);
  GE_ASSERT_NOTNULL(user_graph_control);
  GE_ASSERT_SUCCESS(user_graph_control->LoadGraph(options, stream));
```

#### A.4 执行期：ExecuteGraphWithStreamAsync

**`user_graphs_manager.cc:128-144` — 修改前：**
```cpp
Status UserGraphsManager::ExecuteGraphWithStreamAsync(uint32_t user_graph_id, void *stream,
                                                       const std::vector<gert::Tensor> &inputs,
                                                       std::vector<gert::Tensor> &outputs, uint64_t session_id) {
  if (!ShouldUseSliceSchedule(user_graph_id)) {
    return graph_manager_.ExecuteGraphWithStreamAsync(user_graph_id, stream, inputs, outputs);
  }
  UserGraphControl *user_graph_control = GetUserGraphControl(user_graph_id);
  GE_ASSERT_NOTNULL(user_graph_control);
  auto exe_task = MakeUnique<UserGraphExecution>(user_graph_id, inputs, nullptr, session_id);
  GE_ASSERT_NOTNULL(exe_task);
  exe_task->stream = stream;
  exe_task->session_id = session_id;
  exe_task->rt_outputs = &outputs;
  exe_task->load_options = user_graph_control->GetLoadOptions();
  GE_ASSERT_SUCCESS(user_graph_control->ExecuteGraphWithStreamAsync(std::move(exe_task)));
  return SUCCESS;
}
```

**修改后（仅改一行 + 新增 whole_graph_jit 标记）：**
```cpp
Status UserGraphsManager::ExecuteGraphWithStreamAsync(uint32_t user_graph_id, void *stream,
                                                       const std::vector<gert::Tensor> &inputs,
                                                       std::vector<gert::Tensor> &outputs, uint64_t session_id) {
  if (!ShouldUseJitExecutor(user_graph_id)) {
    return graph_manager_.ExecuteGraphWithStreamAsync(user_graph_id, stream, inputs, outputs);
  }
  UserGraphControl *user_graph_control = GetUserGraphControl(user_graph_id);
  GE_ASSERT_NOTNULL(user_graph_control);
  auto exe_task = MakeUnique<UserGraphExecution>(user_graph_id, inputs, nullptr, session_id);
  GE_ASSERT_NOTNULL(exe_task);
  exe_task->stream = stream;
  exe_task->session_id = session_id;
  exe_task->rt_outputs = &outputs;
  exe_task->load_options = user_graph_control->GetLoadOptions();
  // Whole-Graph JIT: 标记为整图模式, JitExecutor 据此跳过切图
  exe_task->whole_graph_jit = !EnableSliceSchedule();
  GE_ASSERT_SUCCESS(user_graph_control->ExecuteGraphWithStreamAsync(std::move(exe_task)));
  return SUCCESS;
}
```

执行期进入 `JitExecutor::Execute()` 的完整流程：

```
UserGraphsManager::ExecuteGraphWithStreamAsync()
  └─ UserGraphControl::ExecuteGraphWithStreamAsync(exe_task)
        └─ JitExecutor::Execute(exe_task)
              │
              ├─ 1. order_.GetFirstPoint()
              │     ├─ 首次执行（nullptr）:
              │     │     ├─ TransRtTensorToGeTensor(inputs) → ge_tensors
              │     │     └─ order_.FirstPoint(ge_tensors, ep) → AddNewSlice()
              │     │           └─ [Whole-Graph] sliced_graph = graph, remaining_graph = nullptr
              │     │              不执行符号化推导
              │     └─ 非首次: ep = first_ep
              │
              └─ while (ep != nullptr):                        ← Whole-Graph 只执行一次
                    │
                    ├─ ProcessAndExecuteGraphAsync(ep):
                    │     ├─ 2. BuildCompileInputs(inputs, graph, compile_inputs)
                    │     │     ├─ GetAllCondInputData → Host 拷贝（已有）
                    │     │     └─ GetAllValueDependInputData → Host 拷贝（新增）
                    │     │
                    │     ├─ 3. ep->FindOrCreateGuarded(compile_inputs)
                    │     │     ├─ Match() → GuardCheckFunc（shape + value）
                    │     │     ├─ 命中 → 复用 GEP
                    │     │     └─ 未命中 → 新建 GEP, CopySlicedGraph
                    │     │
                    │     ├─ 4. CompileAndLoad(inputs, gep, ...)
                    │     │     ├─ compile_context_.Compile() → DoBuildModel()
                    │     │     │     └─ GeTensor 含真实 data！
                    │     │     │           ├─ Symbolize → SymbolizeInputValueOnly 成功
                    │     │     │           ├─ Infer → Reshape 推导成功
                    │     │     │           ├─ AutoFusePass → 融合成功
                    │     │     │           └─ GuardCodegen → guard_check.so
                    │     │     ├─ gep->SetCompiled() → LoadGuardCheckFunc()
                    │     │     └─ compile_context_.Load()
                    │     │
                    │     └─ 5. graph_manager_.ExecuteGraphWithStreamAsync()
                    │
                    └─ order_.NextPoint(*ep, ge_tensors, ep)   ← IsLast()=true → ep=nullptr
```

---

### 路径 B：AddGraph → BuildGraph → RunGraph / RunGraphAsync

> AddGraph 与路径 A 共用（见 [A.0 AddGraph](#a0-addgraphjit-决策与分流两条路径共用)），此处从 BuildGraph 开始。

#### B.1 编译期：BuildGraph 弱处理（no-op）

**`user_graphs_manager.cc:57-66` — 修改前：**
```cpp
Status UserGraphsManager::BuildGraph(uint32_t user_graph_id,
                                     const vector<GeTensor> &inputs,
                                     uint64_t session_id) const {
  if (!ShouldUseSliceSchedule(user_graph_id)) {
    GeRootModelPtr ge_root_model;
    return graph_manager_.BuildGraph(user_graph_id, inputs, ge_root_model, session_id, true);
  }
  (void)user_graph_id;
  (void)inputs;
  return SUCCESS;
}
```

**修改后（仅改一行）：**
```cpp
Status UserGraphsManager::BuildGraph(uint32_t user_graph_id,
                                     const vector<GeTensor> &inputs,
                                     uint64_t session_id) const {
  if (!ShouldUseJitExecutor(user_graph_id)) {
    GeRootModelPtr ge_root_model;
    return graph_manager_.BuildGraph(user_graph_id, inputs, ge_root_model, session_id, true);
  }
  (void)user_graph_id;
  (void)inputs;
  return SUCCESS;
}
```

#### B.2 执行期：RunGraph

`RunGraph` 是同步接口。Whole-Graph JIT 下新增 `UserGraphsManager::RunGraph`，通过 `ExecuteGraphWithStreamAsync`（同步）执行。

**`inner_session.cc:393-406` — 修改前：**
```cpp
Status InnerSession::RunGraph(uint32_t graph_id, const std::vector<Tensor> &inputs,
                              std::vector<Tensor> &outputs) {
  if (std::unique_lock<std::mutex> lock{mutex_, std::try_to_lock}) {
    UpdateGlobalSessionContext();
    return graph_manager_.RunGraph(graph_id, inputs, outputs, GetSessionId());
  } ...
}
```

**修改后：**
```cpp
Status InnerSession::RunGraph(uint32_t graph_id, const std::vector<Tensor> &inputs,
                              std::vector<Tensor> &outputs) {
  if (std::unique_lock<std::mutex> lock{mutex_, std::try_to_lock}) {
    UpdateGlobalSessionContext();
    return user_graphs_manager_->RunGraph(graph_id, inputs, outputs, GetSessionId());
  } ...
}
```

**`user_graphs_manager.cc` — 新增：**
```cpp
Status UserGraphsManager::RunGraph(uint32_t user_graph_id,
                                   const std::vector<Tensor> &inputs,
                                   std::vector<Tensor> &outputs,
                                   uint64_t session_id) {
  if (!ShouldUseJitExecutor(user_graph_id)) {
    return graph_manager_.RunGraph(user_graph_id, inputs, outputs, session_id);
  }
  std::vector<gert::Tensor> gert_inputs, gert_outputs;
  GE_ASSERT_SUCCESS(TensorTransUtils::Tensors2GertTensors(inputs, gert_inputs));
  auto exe_task = MakeUnique<UserGraphExecution>(user_graph_id, std::move(gert_inputs), nullptr, session_id);
  exe_task->rt_outputs = &gert_outputs;
  exe_task->whole_graph_jit = true;
  // ExecuteGraphWithStreamAsync 内部 Execute() 是同步的，返回时 outputs 已就绪
  GE_ASSERT_SUCCESS(GetUserGraphControl(user_graph_id)->ExecuteGraphWithStreamAsync(std::move(exe_task)));
  GE_ASSERT_SUCCESS(TensorTransUtils::GertTensors2Tensors(gert_outputs, outputs));
  return SUCCESS;
}
```

**`user_graphs_manager.h` — 新增声明：**
```cpp
  Status RunGraph(uint32_t user_graph_id, const std::vector<Tensor> &inputs,
                  std::vector<Tensor> &outputs, uint64_t session_id);
```

#### B.3 执行期：RunGraphAsync

已有 JIT 分支，仅改一行。

**`user_graphs_manager.cc:68` — 修改前：**
```cpp
  if (!ShouldUseSliceSchedule(user_graph_id)) {
    return graph_manager_.RunGraphAsync(...);
  }
```
**修改后：**
```cpp
  if (!ShouldUseJitExecutor(user_graph_id)) {
    return graph_manager_.RunGraphAsync(...);
  }
```

---

### 公共组件：决策函数 ShouldUseJitExecutor

**`user_graphs_manager.cc` — 新增（`ShouldUseSliceSchedule` 保留不动）：**
```cpp
// Whole-Graph JIT / SliceSchedule 统一决策入口
bool UserGraphsManager::ShouldUseJitExecutor(uint32_t user_graph_id) const {
  if (!EnableAutofuse()) {
    return false;
  }
  // SliceSchedule: auto-fuse + jit_executor_v2 均开启, 查 black_list
  if (EnableSliceSchedule()) {
    std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
    return slice_schedule_unsupported_set_.find(user_graph_id) == slice_schedule_unsupported_set_.end();
  }
  // Whole-Graph JIT: auto-fuse ON, SliceSchedule OFF → 直接返回 true
  return true;
}
```

**`user_graphs_manager.h` — 新增声明：**
```cpp
  bool ShouldUseJitExecutor(uint32_t user_graph_id) const;
```

---

### 公共组件：执行期整图 EP（不切图）

**`execution_order.cc:106-129` — AddNewSlice，修改后：**
```cpp
Status ExecutionOrder::AddNewSlice(const ComputeGraphPtr &graph,
                                   const std::vector<GeTensor> &inputs,
                                   ExecutionPoint *&new_ep) {
  PartionResult partition_result;
  if (IsWholeGraphJitMode()) {
    // Whole-Graph JIT: 不切图, 不执行符号化推导（留到 CompileAndLoad 中）
    partition_result.sliced_graph = graph;
    partition_result.remaining_graph = nullptr;
  } else {
    // SliceSchedule 原有切图逻辑不变
    std::vector<NodePtr> infered_nodes;
    GE_ASSERT_SUCCESS(JitInferUtils::InferSymbolForGraph(graph, inputs, infered_nodes));
    if (!infered_nodes.empty()) {
      GE_ASSERT_SUCCESS(BinaryPartitioner::Partition(graph, infered_nodes, partition_result));
    } else {
      partition_result.sliced_graph = graph;
    }
  }
  // ... 创建 EP（原有逻辑）...
}
```

**`execution_order.h` — 新增：**
```cpp
  bool IsWholeGraphJitMode() const { return whole_graph_jit_mode_; }
  bool whole_graph_jit_mode_ = false;
```

---

### 公共组件：BuildCompileInputs 值依赖 Data 数据拷贝

#### 背景

`BuildCompileInputs`（`jit_executor.cc:116`）负责将执行期输入转换为编译输入。当前仅对 cond_input 的 Data 节点做 Host 拷贝。Whole-Graph JIT 下 `SymbolizeInputValueOnly` 需要真实 data，若值依赖 Data 在 Device 上需额外拷贝到 Host。

#### 实现

**`jit_executor.cc` — 新增 GetAllValueDependInputData：**
```cpp
// 遍历图中所有值依赖算子的输入, 找到源 Data 节点索引
// 后续 BuildCompileInputs 中将这些 Data 拷贝到 Host
Status GetAllValueDependInputData(const ComputeGraphPtr &graph, std::set<size_t> &data_idx) {
  for (const auto &node : graph->GetAllNodes()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) continue;
    auto func = GetSymbolicFunc(node);
    if (func == nullptr) continue;
    auto ir_inputs = op_desc->GetIrInputs();
    for (size_t i = 0; i < node->GetAllInDataAnchorsSize(); ++i) {
      auto ir_name = op_desc->GetInputNameByIndex(static_cast<uint32_t>(i));
      auto ir_type = ir_inputs.find(ir_name.c_str());
      if (ir_type == ir_inputs.end()) continue;
      if (!func.IsInputDataDependency(ir_type->second)) continue;   // 非值依赖输入跳过

      auto peer_anchor = node->GetInDataAnchor(static_cast<int>(i))->GetPeerOutAnchor();
      if (peer_anchor == nullptr) continue;
      auto src_node = peer_anchor->GetOwnerNode();
      // 值依赖且源节点为 Data（用户输入）→ 记录索引
      if (!OpTypeUtils::IsDataNode(src_node->GetType())) continue;

      int32_t index = -1;
      GE_ASSERT_TRUE(AttrUtils::GetInt(src_node->GetOpDesc(), ATTR_NAME_INDEX, index));
      GE_ASSERT_TRUE(index >= 0);
      data_idx.insert(static_cast<size_t>(index));
    }
  }
  return SUCCESS;
}
```

**`jit_executor.cc` — BuildCompileInputs，修改前：**
```cpp
Status BuildCompileInputs(const std::vector<gert::Tensor> &ori_inputs, const ComputeGraphPtr &graph,
                          std::vector<gert::Tensor> &compile_inputs) {
  std::set<size_t> need_host_data_idx;
  GE_ASSERT_SUCCESS(GetAllCondInputData(graph, need_host_data_idx));

  compile_inputs = TensorTransUtils::ShareFromGertTenosrs(ori_inputs);
  for (size_t data_idx : need_host_data_idx) {
    GE_ASSERT_TRUE(data_idx < compile_inputs.size());
    gert::Tensor host_tensor;
    GE_ASSERT_SUCCESS(TensorTransUtils::TransGertTensorToHost(compile_inputs[data_idx], host_tensor));
    compile_inputs[data_idx] = std::move(host_tensor);
  }
  return SUCCESS;
}
```

**修改后：**
```cpp
Status BuildCompileInputs(const std::vector<gert::Tensor> &ori_inputs, const ComputeGraphPtr &graph,
                          std::vector<gert::Tensor> &compile_inputs) {
  std::set<size_t> need_host_data_idx;
  GE_ASSERT_SUCCESS(GetAllCondInputData(graph, need_host_data_idx));          // 已有: cond_input
  GE_ASSERT_SUCCESS(GetAllValueDependInputData(graph, need_host_data_idx));   // 新增: 值依赖 Data

  compile_inputs = TensorTransUtils::ShareFromGertTenosrs(ori_inputs);
  for (size_t data_idx : need_host_data_idx) {
    GE_ASSERT_TRUE(data_idx < compile_inputs.size());
    gert::Tensor host_tensor;
    GE_ASSERT_SUCCESS(TensorTransUtils::TransGertTensorToHost(compile_inputs[data_idx], host_tensor));
    compile_inputs[data_idx] = std::move(host_tensor);
  }
  return SUCCESS;
}
```

> 拷贝后的 Host 数据在下游 `CompileContext::Compile` → `GertTensor2Tensor` → `CompileGraph` → `Symbolize` 中自然流入符号化推导。

---

### 公共组件：值依赖 Data 符号化（SYMBOLIZE_VALUE_TYPE_ONLY）

#### 问题

编译期 `SymbolizeRootGraph` 仅对 Repeat 调用 `SymbolizeInputValueForRepeat`（`TYPE_SUM`），其他值依赖 Data 不设置 `symbolic_value`。导致 `InferShape4Reshape` 等算子调用 `GetSymbolicValue()` 时返回 nullptr → 推导失败。

#### 执行顺序

`MarkSymbolizeValueDependInputs` 与已有的 `MarkSymbolizeRepeatInputValue` 一起放在 `Symbolize()` 入口：

```
SymbolicShapeSymbolizer::Symbolize(graph, inputs)       [编译期+执行期均调用]
  ├── MarkSymbolizeRepeatInputValue(graph)              [已有，标记 TYPE_SUM]
  ├── MarkSymbolizeValueDependInputs(graph)             [新增，标记 TYPE_ONLY]
  ├── 创建 ShapeEnvAttr
  ├── SymbolizeRootGraph(graph, inputs)
  │     └─ 遍历每个 Data 节点:
  │           ├─ SymbolizeShape()                       [已有]
  │           ├─ if TYPE_SUM → SymbolizeInputValueForRepeat()  [已有]
  │           └─ if TYPE_ONLY → SymbolizeInputValueOnly()      [新增]
  └── SymbolizeMultiBatchSubGraph()                     [已有]
```

#### 阶段 ①：Symbolize 入口 — 标记值依赖 Data

**`symbolic_shape_symbolizer.cc` — Symbolize() 修改后：**
```cpp
Status SymbolicShapeSymbolizer::Symbolize(const ComputeGraphPtr &graph,
                                           const std::vector<GeTensor> &graph_inputs) {
  MarkSymbolizeRepeatInputValue(graph);   // 已有: Repeat 的 TYPE_SUM
  MarkSymbolizeValueDependInputs(graph);  // 新增: 值依赖 Data 的 TYPE_ONLY
  // ... 创建 ShapeEnvAttr ...
  SymbolizeRootGraph(graph, graph_inputs);
  SymbolizeMultiBatchSubGraph(graph);
  return SUCCESS;
}
```

**`MarkSymbolizeValueDependInputs` 实现：**
```cpp
// 符号化前标记值依赖 Data 节点为 TYPE_ONLY
// 与 MarkSymbolizeRepeatInputValue 并列, 在 SymbolizeRootGraph 前执行
Status MarkSymbolizeValueDependInputs(const ComputeGraphPtr &graph) {
  for (const auto &node : graph->GetAllNodes()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) continue;
    auto func = GetSymbolicFunc(node);
    if (func == nullptr) continue;
    auto ir_inputs = op_desc->GetIrInputs();
    for (size_t i = 0; i < node->GetAllInDataAnchorsSize(); ++i) {
      auto ir_name = op_desc->GetInputNameByIndex(static_cast<uint32_t>(i));
      auto ir_type = ir_inputs.find(ir_name.c_str());
      if (ir_type == ir_inputs.end()) continue;
      if (!func.IsInputDataDependency(ir_type->second)) continue;

      auto peer_anchor = node->GetInDataAnchor(static_cast<int>(i))->GetPeerOutAnchor();
      if (peer_anchor == nullptr) continue;
      auto src_node = peer_anchor->GetOwnerNode();
      if (!OpTypeUtils::IsDataNode(src_node->GetType())) continue;

      auto src_op_desc = src_node->GetOpDesc();
      int64_t existing_type = SYMBOLIZE_VALUE_TYPE_NONE;
      AttrUtils::GetInt(src_op_desc, kSymbolizeValueType, existing_type);
      // 标记为 TYPE_ONLY, 后续 SymbolizeRootGraph 调用 SymbolizeInputValueOnly
      if (existing_type == SYMBOLIZE_VALUE_TYPE_NONE) {
        GE_ASSERT_TRUE(AttrUtils::SetInt(src_op_desc, kSymbolizeValueType,
                                         static_cast<int64_t>(SYMBOLIZE_VALUE_TYPE_ONLY)));
      }
    }
  }
  return GRAPH_SUCCESS;
}
```

#### 阶段 ②：SymbolizeRootGraph — 新增 TYPE_ONLY 分支

**`symbolic_shape_symbolizer.cc:342-348` — 修改前：**
```cpp
    int64_t symbolize_value_type = SYMBOLIZE_VALUE_TYPE_NONE;
    const auto &tensor = graph_inputs.at(data_index);
    if (AttrUtils::GetInt(op_desc, kSymbolizeValueType, symbolize_value_type) &&
        symbolize_value_type == static_cast<int64_t>(SYMBOLIZE_VALUE_TYPE_SUM) &&
        SupportSymbolizeValueSum(tensor)) {
      GE_ASSERT_SUCCESS(SymbolizeInputValueForRepeat(tensor, symbolic_desc_attr, shape_env_attr, data_index));
    }
```

**修改后：**
```cpp
    int64_t symbolize_value_type = SYMBOLIZE_VALUE_TYPE_NONE;
    const auto &tensor = graph_inputs.at(data_index);
    if (AttrUtils::GetInt(op_desc, kSymbolizeValueType, symbolize_value_type)) {
      if (symbolize_value_type == static_cast<int64_t>(SYMBOLIZE_VALUE_TYPE_SUM) &&
          SupportSymbolizeValueSum(tensor)) {
        GE_ASSERT_SUCCESS(SymbolizeInputValueForRepeat(tensor, symbolic_desc_attr, shape_env_attr, data_index));
      } else if (symbolize_value_type == static_cast<int64_t>(SYMBOLIZE_VALUE_TYPE_ONLY)) {
        if (!SupportSymbolizeValueOnly(tensor)) {
          continue;    // data 为空时跳过（编译期安全守卫）
        }
        GE_ASSERT_SUCCESS(SymbolizeInputValueOnly(tensor, symbolic_desc_attr, shape_env_attr, data_index));
      }
    }
```

#### SupportSymbolizeValueOnly — 编译期数据不完备时的安全守卫

```cpp
// 编译期 data 为空时跳过, 避免 GetData() 返回 nullptr 导致断言失败
bool SupportSymbolizeValueOnly(const GeTensor &tensor) {
  return tensor.GetData().IsTensorDataValid() &&
         tensor.GetData().GetSize() > 0 &&
         tensor.GetDesc().GetShape().GetShapeSize() <= kMaxSymbolicValueSize;
}
```

#### 阶段 ③：SymbolizeInputValueOnly — 逐元素符号值创建

```cpp
// 为值依赖 Data 创建逐元素符号值 (与 CreateSymbolValueSum 对称, 后者用于 Repeat)
template <typename T>
std::unique_ptr<std::vector<Expression>> CreateSymbolValueOnly(
    ShapeEnvAttr *shape_env_attr, const GeTensor &tensor, int32_t data_index) {
  auto result = MakeUnique<std::vector<Expression>>();
  GE_ASSERT_NOTNULL(result);
  const T *data = reinterpret_cast<const T *>(tensor.GetData().GetData());  // 执行期真实 data
  GE_ASSERT_NOTNULL(data);
  const size_t elem_num = tensor.GetData().size() / sizeof(T);
  result->reserve(elem_num);
  for (size_t i = 0; i < elem_num; ++i) {
    // 每个元素创建独立的 InputValueElementSource, 供 GuardCodegen 逐元素比较
    auto value_source = MakeShared<InputValueElementSource>(data_index, i, tensor.GetDesc().GetDataType());
    GE_ASSERT_NOTNULL(value_source);
    auto symbol = shape_env_attr->CreateSymbol(static_cast<int64_t>(data[i]), value_source);
    result->emplace_back(symbol);
  }
  return result;
}

Status SymbolizeInputValueOnly(const GeTensor &tensor, SymbolicDescAttr *attr,
                               ShapeEnvAttr *shape_env_attr, int32_t data_index) {
  GE_ASSERT_NOTNULL(attr);
  switch (tensor.GetTensorDesc().GetDataType()) {
    case DT_INT32:
      attr->symbolic_tensor.SetSymbolicValue(CreateSymbolValueOnly<int32_t>(shape_env_attr, tensor, data_index)); break;
    case DT_INT64:
      attr->symbolic_tensor.SetSymbolicValue(CreateSymbolValueOnly<int64_t>(shape_env_attr, tensor, data_index)); break;
    default:
      return FAILED;
  }
  return SUCCESS;
}
```

#### InputValueElementSource — 供 GuardCodegen 生成运行时值匹配代码

```cpp
// 逐元素符号值来源, 告诉 GuardCodegen 如何从运行时 Tensor 取对应元素的值
class InputValueElementSource : public SymbolSource {
 public:
  InputValueElementSource(int32_t data_idx, size_t elem_idx, DataType dtype)
      : input_data_idx_(data_idx), elem_idx_(elem_idx), dtype_(dtype) {}

  std::string GetSourceStr() const override {
    return R"([&]() -> int64_t {
        const auto *tensor = context->GetGraphInputTensor()" +
           std::to_string(input_data_idx_) + R"();
        if (tensor == nullptr) { return -1; }
        const auto *data = tensor->GetData<)" +
           kGeDType2CppDtype.at(dtype_) + R"(>();
        return static_cast<int64_t>(data[)" +
           std::to_string(elem_idx_) + R"(]);
    }())";
  }
 private:
  int32_t input_data_idx_;
  size_t elem_idx_;
  DataType dtype_;
};
```

#### 效果（以 Reshape 为例）

```
Data(shape_tensor, index=1, data=[2, 3, 4, 5])
  → SymbolizeInputValueOnly()
    → symbolic_value = [s0, s1, s2, s3]
      s0: InputValueElementSource(data=1, elem=0) → runtime_val=2
      s1: InputValueElementSource(data=1, elem=1) → runtime_val=3
      ...

Reshape.InferShape4Reshape()
  → GetInputSymbolTensor(1) → GetSymbolicValue() → [s0,s1,s2,s3]  ← 非空！推导成功

GuardCodegen
  → s0 == tensor[1].GetData<int32_t>()[0]   → 2 == 2 ✓
  → s1 == tensor[1].GetData<int32_t>()[1]   → 3 == 3 ✓
```

#### 与 SYMBOLIZE_VALUE_TYPE_SUM 的区别

| | `TYPE_SUM` (Repeat) | `TYPE_ONLY` (本方案) |
|---|---|---|
| 符号数量 | 1 个（sum） | N 个（逐元素） |
| Guard 比较 | 1 次 sum 比较 | N 次逐元素比较 |
| 复用条件 | sum 值相同即可 | 每个元素值都相同 |

---

### 公共组件：Guard 值匹配

`GuardCodegen::GuardFuncCodegenAndCompile` 生成 `guard_check.so` 时遍历 `shape_env_attr->GetAllSym2Src()`。`InputValueElementSource::GetSourceStr()` 返回的 lambda 自动内联到 `GuardCheckFunc` 中，实现运行时从 Tensor 取对应元素值并与编译期记录值比较。

运行时 `GuardCheckFuncCaller::Match(inputs)` 调用 Guard 函数：
- Shape 逐维比较
- Value 逐元素比较（值依赖 Data 的元素级匹配）

命中条件：所有 shape 和所有值依赖元素全部匹配。

---

## 性能

### 模型编译时长

- **首次执行**：执行期做完整符号化 + 图优化 + 编译 + Guard 生成
- **后续执行（Guard 命中）**：跳过编译，只执行 Guard match + Execute
- **后续执行（Guard 未命中）**：重新编译，缓存到 GuardCheckCache（≤10 个）

### 执行性能

- Guard match 开销：Shape match + Value match（≤200 元素），编译为本地循环，运行时开销极小

---

## 接口设计

### 新增/修改接口描述

不新增对外 API。内部接口变更：

| 接口 | 类型 | 说明 |
|------|------|------|
| `UserGraphsManager::ShouldUseJitExecutor()` | 新增 | 统一 JIT 决策函数 |
| `UserGraphsManager::RunGraph()` | 新增 | 路径 B 同步 RunGraph 入口 |
| `ExecutionOrder::IsWholeGraphJitMode()` | 新增 | Whole-Graph 模式判断 |
| `GetAllValueDependInputData()` | 新增 | 值依赖 Data 索引收集 |
| `MarkSymbolizeValueDependInputs()` | 新增 | 标记值依赖 Data 节点 |
| `SymbolizeInputValueOnly()` | 新增 | 逐元素符号值创建 |
| `InputValueElementSource` | 新增类 | 逐元素值符号来源 |
| `SupportSymbolizeValueOnly()` | 新增 | 编译期安全守卫 |
| `UserGraphExecution::whole_graph_jit` | 新增字段 | Whole-Graph 模式标记 |
| `UserGraphsManager::AddGraph()` | 修改 | 增加 Whole-Graph JIT 分支 |
| `UserGraphsManager::CompileGraph()` | 修改 | `ShouldUseSliceSchedule` → `ShouldUseJitExecutor` |
| `UserGraphsManager::BuildGraph()` | 修改 | 同上 |
| `UserGraphsManager::RunGraphAsync()` | 修改 | 同上 |
| `UserGraphsManager::LoadGraph()` | 修改 | 同上 |
| `UserGraphsManager::ExecuteGraphWithStreamAsync()` | 修改 | 同上，新增 `whole_graph_jit` 标记 |
| `UserGraphControl::CompileGraph()` | 修改 | Whole-Graph 走 CompileCompleteGraph |
| `InnerSession::RunGraph()` | 修改 | 改为经过 `user_graphs_manager_->RunGraph()` |
| `Symbolize()` | 修改 | 新增 `MarkSymbolizeValueDependInputs` 调用 |
| `SymbolizeRootGraph()` | 修改 | 新增 `TYPE_ONLY` 分支 |
| `AddNewSlice()` | 修改 | Whole-Graph 下跳过符号化+切图 |
| `BuildCompileInputs()` | 修改 | 新增 `GetAllValueDependInputData` 调用 |

---

## 软件设计

### 关键数据结构

#### InputValueElementSource

```cpp
class InputValueElementSource : public SymbolSource {
 public:
  InputValueElementSource(int32_t data_idx, size_t elem_idx, DataType dtype);
  std::string GetSourceStr() const override;  // 生成 Guard 源码
 private:
  int32_t input_data_idx_;
  size_t elem_idx_;
  DataType dtype_;
};
```

#### UserGraphExecution 新增字段

```cpp
struct UserGraphExecution {
  // ... 现有字段 ...
  bool whole_graph_jit = false;  // Whole-Graph JIT 模式标记
};
```

---

### 对子模块的修改

| 文件 | 修改内容 |
|------|---------|
| `user_graphs_manager.cc` | 新增 `ShouldUseJitExecutor`、`RunGraph`；所有分发方法替换为 `ShouldUseJitExecutor`；`AddGraph` 增加 Whole-Graph 分支 |
| `user_graphs_manager.h` | 新增 `ShouldUseJitExecutor`、`RunGraph` 声明 |
| `inner_session.cc:393` | `RunGraph` 改为经过 `user_graphs_manager_->RunGraph()` |
| `user_graph_ctrl.cc:171` | `CompileGraph` 增加 `IsWholeGraphJitMode()` → `CompileCompleteGraph` |
| `execution_order.cc:106` | `AddNewSlice` Whole-Graph 下跳过符号化+切图 |
| `execution_order.h` | 新增 `whole_graph_jit_mode_`、`IsWholeGraphJitMode()` |
| `jit_executor.cc:116` | `BuildCompileInputs` 新增 `GetAllValueDependInputData` 调用 |
| `jit_executor.cc` | 新增 `GetAllValueDependInputData` |
| `symbolic_shape_symbolizer.cc` | 新增 `MarkSymbolizeValueDependInputs`、`SymbolizeInputValueOnly`、`InputValueElementSource`、`SupportSymbolizeValueOnly`；修改 `Symbolize()`、`SymbolizeRootGraph()` |
| `symbolic_shape_symbolizer.h` | 新增 `InputValueElementSource` 类声明和函数声明 |

---

## 验收标准

1. 配置 `AUTOFUSE_FLAGS='--enable_autofuse=true'`（未开启 SliceSchedule），含 Reshape 等值依赖算子的图能成功完成融合
2. 同一输入 shape+value 多次执行 → Guard 命中，复用编译产物
3. 不同输入 value 多次执行 → Guard 分别命中对应缓存，不重复编译
4. 不开启 AUTOFUSE_FLAGS 时，行为与变更前 100% 一致
5. 所有新增代码通过 UT 覆盖
