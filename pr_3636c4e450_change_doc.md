# PR 变更文档：opt compile time for om2

**Commit**: `3636c4e450e979093c55bac196875b21022ad9cf`
**Author**: lidaoming1
**Date**: 2026-06-23
**涉及文件**: 69 个
**变更规模**: +4432 / -2833 行

---

## 一、变更目标

优化 OM2（Operator Model v2）代码生成框架的**编译期耗时**。核心思路是：将原先在编译期由 C++ 编译器内联生成的巨量 Task 分发代码，重构为"表驱动 + 独立分发函数 + 预编译稳定模板"的架构，从而显著降低生成代码的编译复杂度。

---

## 二、核心架构变更

### 2.1 分发模式重构：内联代码 → 函数指针表

**重构前（Inline Dispatch）**：
```
Load() {
  // 每个 task 的分发逻辑全部内联展开在 Load 函数体内
  { /* Task1: RenderDistribution() 生成的代码 */ }
  { /* Task2: RenderDistribution() 生成的代码 */ }
  ...
  { /* TaskN: RenderDistribution() 生成的代码 */ }
}
```
- 每个 `TaskCodeBuilder` 子类实现 `RenderDistribution()`，将分发代码**直接注入**到 `Load()` 函数体。
- 所有 task 的代码在同一个巨型函数中，编译器需处理极大的函数体，导致编译缓慢。

**重构后（Function Pointer Table Dispatch）**：
```c
// 1. 每个 task 类型有独立的 Dispatch 函数（编译时独立编译）
aclError DispatchKernel(const OpDef *op, const DispatchOpContext &ctx) { ... }
aclError DispatchLabelSet(const OpDef *op, const DispatchOpContext &ctx) { ... }
aclError DispatchMemcpyAsync(const OpDef *op, const DispatchOpContext &ctx) { ... }
...

// 2. DispatchOp 通过 switch-case 路由到对应函数
aclError DispatchOp(const OpDef *op, const DispatchOpContext &ctx) {
  switch (op->dispatch_type) {
    case DISPATCH_AICORE:  return DispatchKernel(op, ctx);
    case DISPATCH_LABEL_SET: return DispatchLabelSet(op, ctx);
    ...
  }
}

// 3. Load() 使用 for 循环遍历 OpDef 表，逐个分发
for (uint32_t i = 0; i < sizeof(kOpDefs)/sizeof(kOpDefs[0]); ++i) {
  DispatchOp(&kOpDefs[i], ctx);
}
```

**效果**：
- 每个 task 的分发逻辑封装在独立函数中，编译器可独立优化，不会因函数体过大导致编译瓶颈。
- `Load()` 函数体从 O(N) 行（N=task 数量）缩减为固定大小的 for 循环。
- 同时保留展开版（`#else` 分支）供调试使用。

### 2.2 OpDef 表结构重构：内联 union → 独立 DispatchInfo 结构体

**重构前**：`OpDef` 中仅包含 `aicore` 和 `aicpu` 两个 union 成员，其他 task 类型的字段未定义。

**重构后**：将 21 种 task 类型的分发信息提取为独立结构体（预编译到 stable_part 中），`OpDef.dispatch_info` 包含完整 union：

```c
// 稳定代码模板中预定义（stable_part_provider.cc）
struct AicoreDispatchInfo { ... };
struct AicpuDispatchInfo { ... };
struct CmoDispatchInfo { ... };
struct MemcpyAsyncDispatchInfo { ... };
struct MemcpyAddrDispatchInfo { ... };
struct CmoAddrDispatchInfo { ... };
struct DsaDispatchInfo { ... };
struct KernelExDispatchInfo { ... };
// + 简单 task 的内联 struct（event, fusion, label_set 等）

struct OpDef {
  OpDispatchType dispatch_type;
  const char *op_name;
  union {
    AicoreDispatchInfo aicore;
    AicpuDispatchInfo aicpu;
    CmoDispatchInfo cmo;
    // ... 完整 union
  } dispatch_info;
};
```

**效果**：
- 结构体定义在预编译的稳定代码模板中，不需要每个模型编译时重新生成。
- `DispatchOp` 函数体从 builder 动态生成变为简单的 switch-case 路由。

### 2.3 DispatchOpContext 扩展

`DispatchOpContext` 从仅包含基础执行资源，扩展为包含所有 task 类型所需的运行时资源：

| 新增字段 | 用途 |
|---------|------|
| `model_handle` | 模型句柄（aclmdlRI） |
| `event_list` | 事件列表引用 |
| `label_list` | 标签列表引用 |
| `notify_list` | 通知列表引用 |
| `stream_list` | 流列表引用 |
| `label_goto_args` | 标签跳转参数映射 |
| `label_goto_ex_label_list` | 标签跳转扩展标签列表 |
| `label_switch_label_list` | 标签切换标签列表 |
| `session_id` | Session ID 指针 |
| `dev_ext_info_mem_ptrs` | AICPU 扩展信息设备内存指针 |
| `kernel_id` | AICPU Kernel ID 计数器 |

---

## 三、文件变更详解

### 3.1 新增文件

| 文件 | 说明 |
|------|------|
| `task_code_builder/task_code_builder_data_types.h` | 从 `task_code_builder.h` 提取出的共享数据类型 |

### 3.2 数据类型提取（task_code_builder_data_types.h）

从 `task_code_builder.h` 中提取以下类型到新头文件，**减少头文件依赖深度**：

- `OpArgType` 枚举（14 个参数类型常量）
- `OpArgDesc`（原 `OpArgBuildData`）—— 算子参数构建描述符，新增 `has_tensor_info` 字段控制是否生成 data 字段
- `IoAddrRefreshRecord` —— IO 地址刷新记录
- `CustomValueEntry` —— 编译期常量写回条目
- `TaskSemanticContributeContext` —— Task 语义贡献上下文

### 3.3 工具函数提取（task_code_builder_util.cc/.h）

将 `TaskCodeBuilder` 基类中的私有/受保护工具方法下沉到独立的 `TaskCodeBuilderUtil` 工具类，**解除基类与 AST 构建逻辑的耦合**：

| 新增方法 | 说明 |
|---------|------|
| `RenderDispatchFunc()` | 将 case body 包装为独立的 `Dispatch*` 函数 |
| `RenderOpArgDesc()` | 将 `OpArgDesc` 列表转换为 `OpArgInfo[]` 的 AST（原 `BuildOpArgList()`） |
| `BuildAddrField()` | 生成 addr 子结构（mem_src, offset） |
| `BuildTensorDataField()` | 生成 tensor data 字段（size, data_type, format, shape） |
| `BuildWorkspaceDataField()` | 生成 workspace data 字段 |
| `BuildCustomValueDataField()` | 生成 custom_value data 字段 |
| `BuildTilingDataField()` | 生成 tiling data 字段（raw_data + len） |
| `ConvertAddrDesc()` | 将 `AddrSemantic` 转换为 `OpArgDesc`（统一地址描述转换入口） |
| `OpArgTypeName()` | 将 `OpArgType` 枚举值转换为字符串字面量（用于生成的 C++ 代码） |

### 3.4 TaskCodeBuilder 基类接口变更（task_code_builder.h）

**删除的方法**：
| 方法 | 说明 |
|------|------|
| `RenderDistribution()` | 纯虚函数，生成内联分发代码（被独立函数模式替代） |
| `SupportsTableDriven()` | 判断是否支持表驱动（现全部支持，无需判断） |
| `RenderDispatchOpCaseBody()` | 生成 switch-case 分支体（被 `RenderDistHelper` + 独立函数替代） |
| `GetTaskType()` | 获取 task 类型（dispatch_type 现由各 builder 内部常量定义） |
| `GetOpDefBuildData()` | 获取 OpDef 构建数据（被 `AssembleBuildData()` + `RenderOpDefTableFields()` 替代） |
| `BuildOpArgList()` | 转换为 OpArgInfo 数组（迁移到 `TaskCodeBuilderUtil::RenderOpArgDesc()`） |
| `ConvertToArgs()` | 静态转换工具（已内联或不再需要） |
| `RenderOpDefTableFields(fields, dispatch_type)` | 旧版双参数签名 |

**新增/修改的方法**：
| 方法 | 说明 |
|------|------|
| `GetFuncName()` | 纯虚函数，返回 dispatch 函数名（如 `"DispatchKernel"`） |
| `RenderOpDefTableFields(fields)` | 单参数版本，生成 OpDef 表项 |
| `RenderDistHelper(items)` | 生成分发辅助函数（独立 dispatch 函数定义） |

**删除的成员变量**：
- `task_type_`（`ModelTaskType`）—— dispatch_type 现由各 builder 的 `kDispatchType` 常量定义

**删除的私有辅助方法**（迁移到 `TaskCodeBuilderUtil`）：
- `BuildAddrField()`, `BuildTensorDataField()`, `BuildWorkspaceDataField()`, `BuildCustomValueDataField()`, `BuildTilingDataField()`

### 3.5 各 TaskCodeBuilder 子类统一重构模式

所有 20+ 个 task builder 遵循相同的重构模式：

#### 步骤 1：定义构建数据结构体
```cpp
struct LabelSetBuildData {
  uint32_t label_index{0U};
  uint32_t stream_id{0U};
};
```

#### 步骤 2：定义常量
```cpp
static constexpr const char *kDispatchFuncName = "DispatchLabelSet";
static constexpr uint32_t kDispatchType = 7U;
```

#### 步骤 3：实现 AssembleBuildData()
在 `Contribute()` 中调用，将原始语义数据填充到 `build_data_`：
```cpp
Status AssembleBuildData() {
  build_data_.label_index = label_index_;
  build_data_.stream_id = header_.stream_id;
  return SUCCESS;
}
```

#### 步骤 4：实现 RenderDistHelper()
在辅助函数列表中注册独立的 dispatch 函数：
```cpp
Status RenderDistHelper(std::vector<DeclNode *> &items) override {
  // 1. 注册底层 helper（如 KernelLabelSetDistribute）
  items.push_back(ast_.DefineFunction("KernelLabelSetDistribute", ...));
  // 2. 注册 dispatch 函数，通过 ctx 和 op 访问参数
  std::vector<BodyItem> body;
  body.push_back(ChkStatus(ast_.Call("KernelLabelSetDistribute", {...})));
  return TaskCodeBuilderUtil::RenderDispatchFunc(ast_, kDispatchFuncName, body, items);
}
```

#### 步骤 5：实现 RenderOpDefTableFields()
生成 OpDef 表项，使用新的 `*DispatchInfo` 结构体：
```cpp
Status RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields) override {
  fields.push_back({"dispatch_type", ast_.StaticCast("OpDispatchType", kDispatchType)});
  fields.push_back({"op_name", Arg::StringLiteral(header_.op_name)});
  fields.push_back({"dispatch_info", ast_.DesignatedInit(
      {{"label_set", ast_.InitList({build_data_.label_index, build_data_.stream_id})}})});
  return SUCCESS;
}
```

### 3.6 各 Builder 适配状态

| Builder | Dispatch 函数名 | Dispatch Type | 复杂度 |
|---------|---------------|---------------|--------|
| KernelTaskCodeBuilder | DispatchKernel | 0 (AICORE) + 1 (AICPU) | 高（AICORE/AICPU 双路径） |
| KernelExTaskCodeBuilder | DispatchKernelEx | 20 | 高（AICPU 扩展） |
| DsaTaskCodeBuilder | DispatchDsa | 19 | 高（DSA 参数复杂） |
| BarrierTaskCodeBuilder | DispatchBarrier | 14 | 中 |
| CmoTaskCodeBuilder | DispatchCmo | 15 | 中 |
| CmoAddrTaskCodeBuilder | DispatchCmoAddr | 18 | 高（custom_value 写回） |
| MemcpyAsyncTaskCodeBuilder | DispatchMemcpyAsync | 16 | 中（IO refresh 路径） |
| MemcpyAddrAsyncTaskCodeBuilder | DispatchMemcpyAddrAsync | 17 | 高（custom_value 写回） |
| EventRecordTaskCodeBuilder | DispatchEventRecord | 2 | 低 |
| EventWaitTaskCodeBuilder | DispatchEventWait | 3 | 低 |
| FusionStartTaskCodeBuilder | DispatchFusionStart | 4 | 低 |
| FusionEndTaskCodeBuilder | DispatchFusionEnd | 5 | 低 |
| EndGraphTaskCodeBuilder | DispatchEndGraph | 6 | 低 |
| LabelSetTaskCodeBuilder | DispatchLabelSet | 7 | 低 |
| NotifyRecordTaskCodeBuilder | DispatchNotifyRecord | 8 | 低 |
| NotifyWaitTaskCodeBuilder | DispatchNotifyWait | 9 | 低 |
| StreamActiveTaskCodeBuilder | DispatchStreamActive | 10 | 低 |
| StreamSwitchTaskCodeBuilder | DispatchStreamSwitch | 11 | 中 |
| LabelGotoExTaskCodeBuilder | DispatchLabelGotoEx | 12 | 中 |
| LabelSwitchByIndexTaskCodeBuilder | DispatchLabelSwitchByIndex | 13 | 中 |
| FusionTaskCodeBuilder | （继承 FusionStart/End） | — | 低 |
| SuperKernelTaskCodeBuilder | （继承 Kernel） | — | 低 |
| FftsPlusTaskCodeBuilder | （继承） | — | 低 |
| HcclTaskCodeBuilder | （继承） | — | 低 |
| NpuGetFloatStatusTaskCodeBuilder | DispatchNop | 21 | 低（NOP） |

### 3.7 KernelTaskCodeBuilder 专项重构

作为最复杂的 builder（900 行变更），额外进行了：

- **数据下沉**：`AicoreTaskData` 和新增 `AicpuTaskData` 从基类移到 `kernel_task_code_builder.h`，以 `KernelBuildData`（含 `std::variant<AicoreTaskData, AicpuTaskData>`）替代原 `OpDefBuildData`。
- **删除 `RenderedAddrInfo`**：旧的地址生成信息结构体被删除，地址解析逻辑完全由 `OpArgDesc` + `TaskCodeBuilderUtil` 承担。
- **删除 11 个 `Build*Arg()` 方法**：`BuildInputInstanceArg()`, `BuildOutputInstanceArg()`, `BuildWorkspaceArg()` 等全部迁移到 `TaskCodeBuilderUtil::ConvertAddrDesc()`。
- **新增 `HandleShapeInfoBufferArg()`**：专门处理 shape_info 类型参数的逻辑。
- **AICPU 分发拆分**：新增 `RenderAicpuDispatchSetup()`, `RenderAicpuLaunchAndAssemble()`, `RenderAicpuLaunchAndReport()` 三个子方法。
- **方法命名统一**：`Build*` → `Render*`（代码生成类方法统一前缀）。

### 3.8 AST 层变更

#### 新增 `RawStmt` 节点
用于在生成代码中直接注入原始文本（绕过 AST 结构化），服务于 `#if/#else/#endif` 等预处理器指令：
```cpp
// ast_nodes.h
class RawStmt final : public Stmt {
  static RawStmt *Create(AstContext &ctx, const std::string &text);
  StringRef GetText() const;
};

// ast_build_context.h
RawStmt *RawLine(const std::string &text) const;
```

#### `InitListWithDesignators()` → `DesignatedInit()`
统一重命名，使 API 命名更简洁：
- `ast_.InitListWithDesignators(fields, true)` → `ast_.DesignatedInit(fields, true)`
- 影响所有 builder 文件（全量替换）

#### `CppEmitter` 新增 `Emit(const RawStmt &)` 实现
直接拼接原始文本并追加换行：
```cpp
Status CppEmitter::Emit(const RawStmt &node, std::string &output) {
  AppendStringRef(node.GetText(), output);
  output.append("\n");
  return SUCCESS;
}
```

### 3.9 Stable Part（预编译稳定模板）变更

`stable_part_provider.cc` 中预定义的 C++ 代码模板大幅扩展：

#### OpDispatchType 枚举（1 → 22 个值）
| 值 | 名称 | 说明 |
|----|------|------|
| 0 | DISPATCH_AICORE | AI Core 算子 |
| 1 | DISPATCH_AICPU | AI CPU 算子 |
| 2 | DISPATCH_EVENT_RECORD | 事件记录 |
| 3 | DISPATCH_EVENT_WAIT | 事件等待 |
| 4 | DISPATCH_FUSION_START | 融合开始 |
| 5 | DISPATCH_FUSION_END | 融合结束 |
| 6 | DISPATCH_END_GRAPH | 图结束 |
| 7 | DISPATCH_LABEL_SET | 标签设置 |
| 8 | DISPATCH_NOTIFY_RECORD | 通知记录 |
| 9 | DISPATCH_NOTIFY_WAIT | 通知等待 |
| 10 | DISPATCH_STREAM_ACTIVE | 流激活 |
| 11 | DISPATCH_STREAM_SWITCH | 流切换 |
| 12 | DISPATCH_LABEL_GOTO_EX | 标签跳转扩展 |
| 13 | DISPATCH_LABEL_SWITCH_BY_INDEX | 标签按索引切换 |
| 14 | DISPATCH_BARRIER | 屏障同步 |
| 15 | DISPATCH_CMO | CMO 操作 |
| 16 | DISPATCH_MEMCPY_ASYNC | 异步内存拷贝 |
| 17 | DISPATCH_MEMCPY_ADDR_ASYNC | 地址异步内存拷贝 |
| 18 | DISPATCH_CMO_ADDR | CMO 地址操作 |
| 19 | DISPATCH_DSA | DSA 操作 |
| 20 | DISPATCH_KERNEL_EX | AICPU 扩展内核 |
| 21 | DISPATCH_NOP | 空操作 |

#### 新增独立 DispatchInfo 结构体（8 个）
`AicoreDispatchInfo`, `AicpuDispatchInfo`, `DsaDispatchInfo`, `KernelExDispatchInfo`, `CmoDispatchInfo`, `MemcpyAsyncDispatchInfo`, `MemcpyAddrDispatchInfo`, `CmoAddrDispatchInfo`

#### DispatchOpContext 扩展
新增 11 个字段（见 2.3 节）。

#### ResolveAddr() Bug 修复
常量内存地址解析新增 `return GET_ADDR(base_ptr, 0)` 分支（`mem_src ≥ 1` 时常量偏移为 0）。

#### OpArgInfo.tensor 字段重命名
`num_shape_dims` → `shape_dims`（与生成代码保持一致）。

### 3.10 代码生成器变更

#### LoadAndRunFileCodeGenerator
- **分发注册表**：新增 `GetDispatchFuncNameMap()`，将函数名映射到 dispatch type 列表。
- **BuildAnonymousNamespaceItems()**：收集每个 builder 的 `GetFuncName()`，构建 `type_to_func_name` 映射，传给 `BuildDispatchOp()`。
- **BuildLoadBody()**：
  - 公共 `DispatchOpContext` 初始化列表（统一上下文构建）。
  - 方案 A（for 循环，优先）：生成 `for` 循环遍历 `kOpDefs` 调用 `DispatchOp`。
  - 方案 B（展开，`#else`）：为每个 task 生成独立调用，供调试使用。
- **BuildOpDefTable()**：移除 `SupportsTableDriven()` 过滤，所有 task 均生成表项；`RenderOpDefTableFields` 改为单参数调用。
- **BuildDispatchOp()**：从 builder 驱动的 switch-case 生成，改为简单的 `type_to_func_name` 映射驱动的 switch-case。

#### InterfaceFileCodeGenerator
- 格式化调整（`CreateLabelListForLabelSwitch` 和 `CreateLabelListForLabelGotoEx` 声明格式优化）。

### 3.11 单元测试变更

| 文件 | 变更 | 说明 |
|------|------|------|
| `control_task_code_builder_unittest.cc` | +270 行 | 新增对 `AssembleBuildData()`、`RenderOpDefTableFields()`、`RenderDistHelper()` 的测试；适配新接口 |
| `om2_codegen_model_builder_unittest.cc` | -200 行 | 删除旧接口（`RenderDistribution`/`GetOpDefBuildData`）的测试 |
| `program_generator_unittest.cc` | +1673/-... 行 | 大规模更新，验证新的函数指针表分发机制、OpDef 表结构、DispatchOpContext 初始化 |
| `stream_switch_task_code_builder_unittest.cc` | +4 行 | 小幅适配更新 |

---

## 四、编译优化效果分析

| 优化维度 | 优化前 | 优化后 |
|---------|--------|--------|
| **Load() 函数体大小** | O(N) 行，N=task 数量（数百行） | 固定大小 for 循环（~10 行） |
| **OpDef 结构体定义** | 每次编译重新生成 | 预编译到 stable_part（零生成开销） |
| **头文件依赖深度** | `task_code_builder.h` 包含 `variant`、`sstream`、`iomanip`、`proto/task.pb.h` 等 | `task_code_builder_data_types.h` 仅含基础类型，不含 AST/protobuf |
| **DispatchOp 函数** | builder 驱动的复杂 switch-case（case body 动态生成） | 静态映射驱动的简单 switch-case（每个 case 一行 return） |
| **AST 构建方法** | 基类持有（与 builder 生命周期绑定） | 工具类静态方法（无状态，可复用） |
| **dispatch 函数** | 不存在（内联在 Load 中） | 独立函数（编译器可独立优化） |
| **DispatchOpContext** | 部分字段（仅 stream、constants、args_table 等） | 完整字段（所有 task 类型共享同一个 context 结构） |

---

## 五、兼容性说明

- **生成代码的运行时行为不变**：重构仅改变生成代码的结构，不改变执行语义。
- **`#if 1` / `#else` 双路径**：保留展开版（方案 B）供维测使用，通过修改 `#if 1` 为 `#if 0` 切换。
- **OpArgInfo.tensor.shape_dims 字段重命名**：生成代码中的字段名从 `num_shape_dims` 改为 `shape_dims`，与 stable_part 模板中的结构体定义保持一致。
- **ResolveAddr() 修复**：新增 `mem_src ≥ 1` 时常量偏移为 0 的快速返回路径，修复原有逻辑中可能使用未初始化 offset 的问题。
