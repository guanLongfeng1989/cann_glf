# 自定义算子入图支持 omc 格式 — 设计文档

## 1. 简介

### 1.1 目的
面向 GE Mobile 子团队、自定义算子接口维护方、端侧 omc 运行时团队，描述"语言无关自定义算子（PortableOp 体系）扩展到 omc 部署形态"的设计方案。

### 1.2 范围
- **包含**：custom_op.h 接口扩展、MobileModelHelper 编译期改造、omc 内承载机制、ATC 拦截规则。
- **不包含**：端侧 omc 运行时（不在 ge_open 仓库）的实现细节；动态 shape 与 om 路径行为变更。

## 2. 总体概述

### 2.1 项目介绍
本特性是已有"语言无关自定义算子（om 形态）"能力的扩展。om 形态把自定义算子 .so 打包进 om，运行时 dlopen 执行；omc 形态目标是**编译期把可执行逻辑全部固化为 taskdef，运行时不依赖任何用户 .so**。

### 2.2 产品环境
- 目标硬件：端侧 Ascend Lite 推理
- 部署形态：离线 omc（`.omc` 文件）
- 编译入口：ATC（`om_format=mobile`）；运行时由端侧执行器加载

### 2.3 软件功能

按业务能力划分为 3 个并列功能（详细设计见 §3.2）：

| 编号 | 功能名 | 业务含义 |
|------|--------|----------|
| **F1** | 自定义算子开发界面扩展（为支持 omc） | 让算子作者用既有 `custom_op.h` 风格、扩展若干 external 接口（基类 + Builder + Context），即可声明算子可被 omc 化 |
| **F2** | omc 打包流程适配 | 让 `MobileModelHelper` 在编译期识别自定义算子，把 kernel bin 注入既有 `KernelBinManager`（`SECTION_TYPE_BIN`）、把 task 注入既有 `mobile::proto::ModelTaskDef`；含 kernel bin 来源统一出口、加载/执行期约束 |
| **F3** | 防呆设计（仅编译期） | ATC 阶段对不符合 omc 要求的自定义算子（缺接口、Serialize 失败、bindings 非法等）报错拦截；不防运行期 |

### 2.4 设计约束
| 约束 | 内容 |
|------|------|
| C1 | omc 运行时禁止 dlopen 任何用户 .so |
| C2 | 新增接口仅放在 `inc/graph_metadef/external/` 下，参数/返回值仅用 external 已对外类型 |
| C3 | omc 只支持静态 shape（沿用 `MobileModelHelper::SaveToOmRootModel` 现状） |
| C4 | 兼容性仅向后兼容（新运行时可加载旧 omc） |
| C5 | om 路径上的 PortableOp 流程不变 |

### 2.5 假设和依赖

| 编号 | 内容 | 状态 | 影响 |
|------|------|------|------|
| A1 | 端侧 omc 加载器支持新 `SectionType` 枚举值 | **不满足** | 不得新增 `SectionType`；自定义算子元数据只能复用既有 section（落到 `ModelTaskDef.attr`） |
| A2 | `CompatibleInfoV2` 允许扩展字段 | **不满足** | 不得修改 `CompatibleInfoV2`；kernel bin fingerprint 等元数据走 `ModelTaskDef.attr` |
| A3 | AICore 编译服务在 ATC 进程内可调用 | **满足** | F5 路径 B 初版即交付，不再"预留" |

**关键推论**：A1/A2 不满足强制本特性"仅用既有 section type 和既有 proto 字段"承载，新 omc 对旧运行时**天然兼容**——加载器看到的就是一堆标准 `mobile::proto::Task`，分不出哪些来自用户算子，但都能调度。R1/P1/P5 因此消除。

### 2.6 现状机制参考
本特性强依赖 mobile/omc 编译期产物结构。承载方数据结构（proto schema、KernelBin 池、args 布局规则、ConvertKernelDef 字段映射）单独整理在 [`existing_mobile_taskdef.md`](existing_mobile_taskdef.md)；下文 §3.2/§3.6 直接引用其中字段，不再赘述。

## 3. 特性需求分析&设计

### 3.1 整体介绍

```
ATC (om_format=mobile)
  └── MobileModelHelper::SaveToOmModel
        ├── [既有] ConvertTaskDef          ← AICore TBE kernel → mobile::proto::Task
        ├── [新增] OmcCustomOpHelper::PreCheck             ← F3 能力校验
        ├── [新增] OmcCustomOpHelper::AppendCustomOpTasks  ← F2 主路径
        │     for each custom node:
        │       if op is CompilableOp:  op.Compile(ctx)        ← F2/用户内自负责
        │                                op.Serialize(buffer)   ← F2 kernel bin 统一出口
        │                                op.BuildOmcTask(ctx, builder)  ← F1 用户填 task 元信息
        │       KernelBinManager.AddKernelBin({buffer, builder.kernel_name, magic})
        │       ModelTaskDef.add_task(builder.impl.task)
        └── [既有] SaveCompiledModelToFile
```

### 3.2 功能需求

#### 3.2.1 F1 自定义算子开发界面扩展

**介绍**：在 `BaseCustomOp` 体系下新增 3 个 external 接口/类，声明算子可被固化为 omc taskdef；同时约束算子作者的继承契约。

**继承契约**（已确认）：
- omc 路径要求至少 `OmcCompilableOp + PortableOp` 多继承
- 需 ATC 期触发编译则额外继承 `CompilableOp`，在 `Compile()` 内自行拉起工具链
- 同一算子源码可同时支持 om 与 omc（额外继承 `EagerExecuteOp` 即可）
- 静态注册沿用 `REG_AUTO_MAPPING_OP`，无新宏

**新增 external 接口（3 个）**：
- `class ge::OmcCompilableOp`（基类，新增虚函数 `BuildOmcTask`）
- `class ge::OpTaskDefBuilder`（pImpl，用户 → GE 数据通道，承载 task 元信息；不含 kernel bin）
- `class ge::OmcOpTaskBuildContext`（pImpl，GE → 用户 只读上下文）

**接口签名细化**：讨论中（任务 #9）。涉及 ★ 决策点：
- F1.q1 stream/event setter 暴露与否
- F1.q2 内存大小 getter 暴露与否
- F1.q3 args 构造方式（裸 setter vs 追加式 vs 槽位式）
- F1.q4 args 自动 padding 策略
- F1.q5 KernelContext.args_offset 填充（已挖清楚——沿用全 0 数组）

**输入**：用户实现 `BuildOmcTask(ctx, builder)`。
**输出**：用户填充完毕的 `OpTaskDefBuilder`。
**异常**：用户未实现 → ATC 阶段由 F3 拦截。

#### 3.2.2 F2 omc 打包流程适配

**介绍**：在 `MobileModelHelper::ConstructCompiledTarget` 中插入自定义算子处理点；把用户产 task 与 kernel bin 注入既有 omc 承载（无新 section、无新 proto 字段）。

**注入点**：`base/common/helper/mobile_model_helper.cc::ConstructCompiledTarget`（既有 `ConvertTaskDef + AddKernelBinToManager` 之后）。

**每个自定义节点的调用顺序**（已确认）：
```
op = CustomOpFactory::CreateOrGetCustomOp(op_type)
[F3 PreCheck]
if op is CompilableOp:  op->Compile(compile_ctx)    ← 用户内自负责拉编译
                        op->Serialize(buffer)       ← kernel bin 统一出口（raw bin）
                        op->BuildOmcTask(ctx, builder)
KernelBinManager.AddKernelBin({
    kernel_info.magic = MOBILE_RT_DEV_BINARY_MAGIC_ELF,    ← GE 内部填，用户不感知
    stub_func         = buffer.data(),
    stub_name         = builder.kernel_name,
})
ModelTaskDef.add_task(builder.impl.task)
```

**详细设计要点**：
- kernel bin 来源统一出口走 `PortableOp::Serialize`；GE 不区分用户预编译 / Compile() 现编
- `mobile::KernelBin` wrapper 的 `magic` / `kernel_size` 由 GE 填，用户产 raw bin
- 自定义算子 KernelBin 在 omc 中与 AICore TBE 同形态，端侧加载器一视同仁
- `KernelContext.args_offset` 沿用 omc 既有约定填全 0 数组（详见 [`existing_mobile_taskdef.md`](existing_mobile_taskdef.md) §5）

**对端侧的隐含约束**（文档明示，非本特性变更）：用户 `Serialize` 输出的 raw bin 必须是端侧加载器能 launch 的内核格式（与 AICore TBE 同源 ASCEND C 编译产物）。

**待确认 ★**（任务 #6）：
- F2.q1 传给 `Compile()` 的 `OpCompileContext` 是否原样传
- F2.q2 om/omc Serialize 互斥触发的文档明示
- F2.q3 Compile/Serialize 失败时不 fallback、直接报错

#### 3.2.3 F3 防呆设计（仅编译期）

**介绍**：ATC 阶段对自定义算子做能力/数据校验；运行期由端侧团队负责，本特性不涉及。

**拦截项**（讨论中，任务 #8）：

| 报错码（暂定） | 触发条件 | 时机 |
|----------------|----------|------|
| `E_MOBILE_CUSTOM_OP_NO_OMC_INTERFACE` | 算子未实现 `OmcCompilableOp` | PreCheck |
| `E_MOBILE_CUSTOM_OP_NO_PORTABLE` | 算子未实现 `PortableOp` | PreCheck |
| `E_MOBILE_CUSTOM_OP_COMPILE_FAILED` | `CompilableOp::Compile` 返回非 SUCCESS | Compile 后 |
| `E_MOBILE_CUSTOM_OP_SERIALIZE_FAILED` | `Serialize` 返回非 SUCCESS 或 buffer 为空 | Serialize 后 |
| `E_MOBILE_CUSTOM_OP_BUILD_FAILED` | `BuildOmcTask` 返回非 SUCCESS | BuildOmcTask 后 |
| `E_MOBILE_CUSTOM_OP_KERNEL_NAME_EMPTY` | 未调 `SetKernelName` | Builder 校验 |
| `E_MOBILE_CUSTOM_OP_KERNEL_NAME_DUPLICATE` | 多算子用同一 kernel_name | Builder 校验 |
| `E_MOBILE_CUSTOM_OP_BINDING_CONFLICT` | arg_idx 重复绑定 / 索引越界 | Builder 校验 |
| `E_MOBILE_CUSTOM_OP_BINDING_MISSING` | 输入/输出未被任何 arg 绑定 | Builder 校验 |

**待确认 ★**（任务 #8）：
- F3.q1 Serialize 返回 buffer 为空是否一定算错
- F3.q2 KERNEL_NAME_DUPLICATE 唯一性范围（单图 vs 整 omc 文件）

**边界**：本特性不防运行期错误。

### 3.3 非功能需求

| 维度 | 设计要点 |
|------|----------|
| **可维护性** | 新增逻辑集中在 `base/common/helper/mobile/omc_custom_op_helper.cc`，与既有 `mobile_model_helper.cc` 解耦 |
| **可测试性** | UT 覆盖 PreCheck / Build / Append 三段；ST 覆盖 om 与 omc 双产物 |
| **可移植性** | 仅依赖既有 `mobile/` 模块、`graph_metadef/external/`，无新平台依赖 |
| **可靠性** | Builder 校验前置；落盘前结构性完整性校验 |
| **平台化** | 仅在 Ascend Lite 端侧场景生效；不区分芯片型号代码 |

**特性交叉分析**：见 §4。

### 3.4 性能

| 指标 | 影响评估 |
|------|----------|
| **编译时长** | 仅在 omc 输出 + 存在自定义算子时新增开销；与算子数量线性相关。用户在 `CompilableOp::Compile()` 内若拉起 AICore 编译会显著拉长 |
| **OM 大小** | 自定义算子 kernel bin 直接进 `SECTION_TYPE_BIN`；**不**新增 section、**不**额外打 .so |
| **执行性能** | 端侧执行器看到的是标准 `mobile::proto::Task`，无新增运行时开销 |

### 3.5 接口设计

#### 3.5.1 新增接口

| 接口 | 头文件位置 | 类型 |
|------|------------|------|
| `class ge::OmcCompilableOp` | `inc/graph_metadef/external/graph/custom_op.h` | 基类（虚函数） |
| `class ge::OpTaskDefBuilder` | `inc/graph_metadef/external/graph/op_task_def_builder.h`（新增） | pImpl |
| `class ge::OmcOpTaskBuildContext` | `inc/graph_metadef/external/graph/omc_op_task_build_context.h`（新增） | pImpl |

**接口原型（示意）**：
```cpp
class OmcCompilableOp : virtual public BaseCustomOp {
 public:
  ~OmcCompilableOp() override = default;
  virtual graphStatus BuildOmcTask(OmcOpTaskBuildContext *ctx, OpTaskDefBuilder &builder) = 0;
};
```

#### 3.5.2 接口检查项

| 检查项 | 是否涉及 | 说明 |
|--------|----------|------|
| 接口评审 | 是 | 组件间接口，需评审 |
| 资料说明 | 是 | 配套 api-doc-generator 产文档 |
| 接口兼容性 | 是 | 新增 ABI，不破既有 ABI |
| 接口约束 | 是 | external 类型双重约束（位置+参数） |
| 错误码 | 是 | F3 中已枚举 |
| 测试用例 | 是 | 见 §3.10 |

### 3.6 软件设计

#### 3.6.1 关键数据结构

| 数据结构 | 位置 | 角色 |
|----------|------|------|
| `OmcCompilableOp` | `inc/graph_metadef/external/graph/custom_op.h` | 用户可继承的能力基类 |
| `OpTaskDefBuilder` | `inc/graph_metadef/external/graph/op_task_def_builder.h`（新增） | 用户 → GE 数据通道（pImpl 内含 `mobile::proto::Task`） |
| `OmcOpTaskBuildContext` | `inc/graph_metadef/external/graph/omc_op_task_build_context.h`（新增） | GE → 用户 只读上下文 |
| `OmcCustomOpHelper` | `base/common/helper/mobile/omc_custom_op_helper.h`（新增） | 编译期调度器 |

> A1/A2 不满足：**不**新增 SectionType / **不**扩展 CompatibleInfoV2；自定义算子产物完全走既有 mobile section（`SECTION_TYPE_BIN` + `SECTION_TYPE_MODELDEF`）。

#### 3.6.2 关键算法
- 自定义节点遍历：复用 `CollectUsedCustomOpTypes`（om 路径同款）
- kernel bin 出口：复用 `PortableOp::Serialize`（用户预编译 / `CompilableOp::Compile()` 现编不分流，统一出口）
- args 校验：arg_idx 唯一性、bind 范围、workspace 字节数对齐（细则见 F1 q3/q4 收敛后）

#### 3.6.3 流程设计

**编译期**：
```
SaveToOmModel
  └── ConstructCompiledModel
        └── ConstructCompiledTarget
              ├── ConvertTaskDef                          [既有]
              ├── AddKernelBinToManager                   [既有]
              ├── OmcCustomOpHelper::PreCheck             [新]  ← F3
              ├── OmcCustomOpHelper::AppendCustomOpTasks  [新]  ← F2 主路径
              │     for node in custom_nodes:
              │       if op is CompilableOp:  op->Compile(ctx)
              │                                op->Serialize(buffer)
              │                                op->BuildOmcTask(&ctx, builder)  ← F1
              │       validate(builder)                                          ← F3
              │       kernelbin_manager.AddKernelBin({buffer, builder.kernel_name, magic})
              │       model_task_def.add_task(builder.impl.task)
              └── AddCompatibleInfoToCompiledTarget       [既有，不扩展]
```

**加载/执行期**：完全复用既有 omc 端侧链路，不引入新分支。

#### 3.6.4 子模块修改

| 模块 | 修改 |
|------|------|
| `inc/graph_metadef/external/graph/` | 新增 3 个头文件 |
| `graph_metadef/graph/normal_graph/` | 新增 2 个实现文件（builder/context Impl） |
| `base/common/helper/mobile/` | 新增 `omc_custom_op_helper.{h,cc}`；**不**扩展 `compiled_target.h` / `compatible_info_v2.*` |
| `base/common/helper/mobile_model_helper.cc` | 在 `ConstructCompiledTarget` 插入新调用点 |

`graph_metadef/` 仅**新增**类型，不改既有类型，符合 `graph_metadef.md` 约束。

#### 3.6.5 错误处理

**系统错误**：内存分配失败按 GE_ASSERT 规约处理，立即返回非 SUCCESS。

**接口错误**：见 §3.2.3 报错码表。

### 3.7 安全检查

- **编码军规**：遵循 Google C++ 规范 + GE 编码军规。
- **资源生命周期**：Builder Impl 由 unique_ptr 持有，Helper 调用栈内生命周期；无线程池/常驻资源。
- **新线程**：不创建新线程。

### 3.8 兼容性检查

| 维度 | 策略 |
|------|------|
| **旧 omc 在新运行时** | 完全兼容（旧 omc 不含自定义算子相关 task/KernelBin） |
| **新 omc 在旧运行时** | 天然兼容（A1/A2 不满足强制只用既有 section type 与既有 proto 字段；旧加载器看到的就是普通 mobile::proto::Task） |
| **om 路径** | 完全无变更 |
| **graph_metadef 改动** | 仅新增 external 类型，不改既有类型 |

### 3.9 DT 设计

#### 3.9.1 测试边界
- 入口：`MobileModelHelper::SaveToOmRootModel`、`OmcCustomOpHelper::*`、`OpTaskDefBuilder` setter
- 出口：生成的 `.omc` 文件中 `mobile::proto::ModelTaskDef` 与 `KernelBinManager` 内容、ATC 报错码
- 打桩：用户自定义算子（mock OmcCompilableOp / PortableOp / CompilableOp 实现）

#### 3.9.2 测试设计

| 类别 | 关键测试项 | 方法 | 类型 |
|------|------------|------|------|
| 功能 | OmcCompilableOp 算子可成功落到 omc | mock 算子 + 比对 mobile::proto::ModelTaskDef | UT |
| 功能 | F3 全部报错路径 | 构造各异常输入 | UT |
| 功能 | om 路径回归 | 跑既有 test_custom_op.cc | ST |
| 性能 | 编译时长劣化 ≤ 5% | 大模型基线比对 | ST |
| 兼容性 | 旧 omc 在新代码下可加载 | 加载固化样本 | ST |
| 特性交叉 | 含自定义算子的 omc 与 so_in_om 的 om 二者并行 | 双产物对比 | ST |

#### 3.9.3 测试框架
既有 `mobile_model_helper_unittest.cc` + `test_custom_op.cc` 框架满足；新增 `omc_custom_op_helper_unittest.cc`。

### 3.10 验收标准

- [ ] `OmcCompilableOp` 算子在 omc 落盘且端侧可正常执行（端侧团队验证）
- [ ] omc 中不出现任何 `.so`（二进制检查）
- [ ] 既有 om 路径 PortableOp 全部 ST 用例零回归
- [ ] F3 全部报错路径在 ATC 阶段被正确触发
- [ ] 新 external 接口通过 `api-doc-generator` 生成对外文档

## 4. 特性交叉分析

| 场景 | 适用性 | 说明 |
|------|--------|------|
| 静态 Shape | 适用 | omc 仅支持静态 shape；本特性所有路径在此场景验证 |
| 动态 Shape | 不适用 | `SaveToOmRootModel` 显式拒绝 unknown shape |
| 动态 Shape 静态子图 | 不适用 | omc 不走 v1/v2 hybrid，无 v2→v1 边界 |
| 离线 atc | 适用 | 核心场景；OM 产物结构仅在既有 section 内追加内容，不新增枚举值 |
| 在线框架适配 | 不适用 | 仅 ATC 离线编译路径 |

## 5. 关键约束对齐

| 约束文档 | 对齐说明 |
|----------|----------|
| `docs/architecture/features/so_in_om.md` | 本特性是 so_in_om 的对照物：so_in_om 把 so 打进 om 让运行时 dlopen；本特性把自定义算子 taskdef 化进 omc，运行时不 dlopen。两者并行存在，互不冲突 |
| `docs/architecture/constraints/graph_metadef.md` | 仅在 `inc/graph_metadef/external/` 新增类型，不修改既有类型 |

## 6. 前置阻塞项

> P1/P2/P3/P5 因 A1/A2 不满足 + A3 满足而消除（不再依赖端侧团队/算子编译团队）；仅保留 P4。

| ID | 内容 | 责任方 |
|----|------|--------|
| P4 | `PortableOp` ↔ `OmcCompilableOp` 继承契约与迁移指引文档化 | 自定义算子接口维护方 |

## 7. 风险

| ID | 风险 | 缓解 |
|----|------|------|
| R2 | 用户 Builder 内容非法 | 落盘前完整性校验 + 清晰报错（F3） |
| R3 | 用户产 kernel bin 与端侧硬件错配 | A2 不满足 → 不能扩 `CompatibleInfoV2`；fingerprint 校验靠端侧约定，本特性范围内仅文档明示 |
| R5 | op_type 与 GE 内置冲突 | 复用 CustomOpFactory 去重 |
| R6 | om 路径回归 | UT 显式断言调用计数；ST 全量回归 |
