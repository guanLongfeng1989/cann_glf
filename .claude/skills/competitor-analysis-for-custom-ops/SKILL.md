---
name: competitor-analysis-for-custom-ops
description: >
  Use when designing custom operator mechanisms for deep learning frameworks, creating design documents for custom ops,
  analyzing competitor implementations, or comparing custom operator APIs across frameworks.
  Provides comparative analysis across TensorRT, PyTorch, JAX, Inductor, TensorFlow custom operator mechanisms
  with architecture patterns, API comparisons, and design tradeoffs. Trigger words: 竞品分析、自定义算子、框架对比、借鉴点、对比分析.
---

# 竞品分析：深度学习框架自定义算子机制对比

为 GE 设计文档提供标准化竞品分析框架，对比主流深度学习框架的自定义算子机制，提炼设计借鉴点。

## Overview

本 Skill 对比分析 TensorRT、PyTorch、JAX、Inductor、TensorFlow 五个主流框架的自定义算子机制，从以下维度进行系统分析：

- **API 设计模式**：Schema-driven vs 手动注册
- **执行模式**：Host 调度 vs Device Sink vs JIT 编译
- **Shape 推导机制**：编译期推导 vs 运行时推导 vs Meta 实现
- **版本兼容性**：序列化机制、插件生命周期管理
- **设计权衡**：灵活性 vs 性能 vs 易用性

---

## Quick Reference：竞品对比表

| 维度 | TensorRT | PyTorch | JAX | Inductor | TensorFlow |
|------|----------|---------|-----|----------|------------|
| **核心 API** | IPluginV3 | TORCH_LIBRARY | custom_ops | custom_op | REGISTER_OP |
| **注册机制** | Plugin Registry | Dispatcher | JIT 裨接 | Inductor 后端 | Kernel Registry |
| **Schema 定义** | C++ 接口描述 | Python def 字符串 | Python 函数签名 | Python 函数签名 | C++ OP_DEF |
| **Shape 推导** | getOutputDimensions | Meta key | 抽象评估 | Symbolic tracing | ShapeFn |
| **执行模式** | Device Sink | Host Dispatch | XLA JIT | AOT 编译 | TFRT/CPU |
| **序列化** | serialize/deserialize | 无（运行时注册） | 无 | 无 | Bundle 打包 |
| **版本兼容** | Plugin Version | 无约束 | 无约束 | 无约束 | OpVersion |
| **主要语言** | C++ | Python/C++ | Python | Python | C++ |
| **适用场景** | 推理优化 | 训练+推理 | 科学计算 | PyTorch 2.x | 生产部署 |

**详细分析请参阅：**
- [TensorRT Plugin API](references/tensorrt.md)
- [PyTorch TORCH_LIBRARY](references/pytorch.md)
- [JAX Custom Operations](references/jax.md)
- [TensorFlow Custom Op](references/tensorflow.md)
- [Inductor (PyTorch 2.x)](references/inductor.md)

---

## Design Patterns 对比

### 1. Schema-Driven vs 手动注册

| 方案 | 框架 | 优劣势 |
|------|------|------|
| **Schema-Driven** | PyTorch、JAX、Inductor | ✅ 自动解析、类型推导、易维护 <br> ⚠️ 需要解析器支持 |
| **手动注册** | TensorRT、TensorFlow | ✅ 灵活控制、无解析依赖 <br> ⚠️ 手动维护、易出错 |

**GE 借鉴建议：**
- 采用 **Schema-Driven**（已采用 ATen schema 解析）
- 保留灵活性：通过 `INPUT_ATTR` 等手动属性配置作为补充

---

### 2. Dispatcher vs 直接调用

| 方案 | 框架 | 优劣势 |
|------|------|------|
| **Dispatcher** | PyTorch | ✅ 多后端路由、版本管理、易扩展 <br> ⚠️ 运行时开销（~100ns） |
| **直接调用** | TensorRT、TensorFlow | ✅ 零开销、高性能 <br> ⚠️ 后端切换需重新编译 |

**GE 借鉴建议：**
- 静态 shape 场景：采用 Sink 模式（零开销）
- 动态 shape 场景：采用 Dispatcher 回调（灵活性）
- 当前方案已采用 Dispatcher 回调 ATen IR，符合动态 shape 场景需求

---

### 3. Meta 实现要求

| 方案 | 框架 | 优劣势 |
|------|------|------|
| **强制 Meta** | PyTorch（Meta Key）、JAX（Shape Rule） | ✅ 编译期推导、静态验证 <br> ⚠️ 用户负担 |
| **可选 Meta** | TensorRT（getOutputDimensions）、TensorFlow（SetShapeFn） | ✅ 灵活性 <br> ⚠️ 可能遗漏推导 |

**GE 借鉴建议：**
- **强制要求 Meta 实现**（已采用）
- 提供 Meta 实现模板和验证工具，降低用户负担
- 在编译期验证 Meta 实现正确性

---

### 4. 序列化与版本兼容

| 方案 | 框架 | 优劣势 |
|------|------|------|
| **完整序列化** | TensorRT | ✅ ABI 兼容、版本管理、产物复用 <br> ⚠️ 实现复杂 |
| **无序列化** | PyTorch、JAX、Inductor | ✅ 简单 <br> ⚠️ 运行时注册、无产物复用 |
| **Bundle 打包** | TensorFlow | ✅ 算子打包 <br> ⚠️ Bundle 管理 |

**GE 借鉴建议：**
- GE 已有 OM 文件序列化机制
- 应考虑算子版本兼容性（类似 TensorRT Plugin Version）
- 支持算子 Bundle 打包（类似 TensorFlow）

---

## Tradeoffs & Recommendations

### 设计权衡分析

| 权衡维度 | 优先选择 | 适用场景 |
|----------|----------|----------|
| **性能 vs 易用性** | 易用性优先 | 训练、科研场景 |
| **性能 vs 易用性** | 性能优先 | 生产推理场景 |
| **灵活性 vs 约束** | 约束优先 | 静态 shape 场景 |
| **灵活性 vs 约束** | 灵活性优先 | 动态 shape 场景 |
| **编译期 vs 运行时** | 编译期 | 离线编译（atc） |
| **编译期 vs 运行时** | 运行时 | 在线场景（torchair） |

---

### GE 方案设计建议

基于竞品分析，对 GE 自定义算子方案提出以下建议：

#### 1. 保持现有设计的优点

- ✅ **Meta Key 强制要求**：与 PyTorch 一致，保证 shape 推导正确性
- ✅ **Dispatcher 回调**：与 PyTorch 一致，灵活支持多后端
- ✅ **Schema-Driven CodeGen**：与 PyTorch/JAX 一致，自动化生成

#### 2. 建议改进的方向

| 改进方向 | 现状 | 建议改进 | 参考竞品 |
|----------|------|----------|----------|
| **序列化支持** | OM 文件序列化算子 | 增加算子版本兼容机制 | TensorRT Plugin Version |
| **算子打包** | 无 | 支持算子 Bundle 打包（so_in_om） | TensorFlow Bundle |
| **性能优化路径** | Dispatcher 回调 | 静态 shape 场景保留 Sink 模式 | TensorRT Task Sink |
| **Meta 验证工具** | 手动验证 | 提供 Meta 实现验证工具 | PyTorch torch.compile 验证 |
| **离线编译支持** | 在线场景优先 | 增加 atc 离线编译支持 | TensorFlow SavedModel |

#### 3. 暂不建议改变的设计

- ⛔ **放弃 Dispatcher 回调**：Dispatcher 回调是动态 shape 场景的唯一可行方案
- ⛔ **放宽 Meta 要求**：Meta 要求保证静态 shape 场景的正确性
- ⛔ **纯 Sink 模式**：Sink 模式无法处理动态 shape

---

## GE 实现查阅指南

### 查阅 GE 当前实现

在进行竞品分析时，需要对比 GE 的当前实现以确定借鉴点和差异点。查阅方式如下：

#### 1. GE 架构文档路径

| 文档类型 | 路径 | 用途 |
|----------|------|------|
| **架构总览** | `docs/architecture/architecture.md` | GE 整体架构、编译优化、插件扩展 |
| **AscendIR** | `docs/architecture/modules/graph_metadef/ascend-ir.md` | 图结构、算子注册、Anchor、DAG |
| **Compiler** | `docs/architecture/modules/compiler/compiler.md` | 编译器、优化pass、融合、引擎分区 |
| **Runtime** | `docs/architecture/modules/runtime/runtime.md` | 执行器、模型加载、Hybrid、v2架构 |
| **设计约束** | `docs/architecture/constraints/*.md` | 内存约束、RT2约束、图拆分约束 |
| **特性文档** | `docs/architecture/features/*.md` | 各特性的详细设计 |

#### 2. GE 代码实现关键目录

| 功能模块 | 目录 | 关键文件 |
|----------|------|----------|
| **算子注册** | `graph_metadef/` | `op/*.h`、`op/*.cc` |
| **编译器** | `compiler/` | `graph/build/`、`graph/passes/` |
| **Runtime v1** | `runtime/v1/` | `graph/load/model_manager/davinci_model.cc` |
| **Runtime v2** | `runtime/v2/` | `core/model_v2_executor.cc`、`lowering/` |
| **自定义算子** | `base/host_cpu_engine/` | `custom_op.h`、`custom_op.cc` |

#### 3. 查阅示例

```bash
# 查看算子注册机制
grep -r "REG_OP" graph_metadef/op/ | head -20

# 查看 Execute 实现
grep -r "Execute" runtime/v2/ --include="*.cc" | head -20

# 查看架构文档
cat docs/architecture/modules/runtime/runtime.md
```

### 不确定时与用户交互

**交互原则：**

1. **优先查阅文档和代码**：不确定时，先查阅 GE 仓库中的文档和代码实现
2. **明确问题后再交互**：准备好具体问题（如"GE 的算子版本兼容机制是如何实现的？"）
3. **避免模糊提问**：不要问"GE 有什么功能？"，而是问"GE 的 OM 文件序列化是否支持算子版本兼容？"

**交互示例：**

```
# ❌ 不好的交互方式
"GE 的自定义算子怎么实现？"

# ✅ 好的交互方式
"查阅了 docs/architecture/features/so_in_om.md，发现 GE 支持 so_in_om 打包算子。
但在 docs/architecture/constraints/memory-constraints.md 中未找到算子版本兼容机制。
请问：GE 是否有类似 TensorRT Plugin Version 的算子版本兼容机制？如果有，在哪里实现？"
```

**关键提醒：**

- 竞品分析是为了**借鉴竞品优秀设计**，但必须**尊重 GE 的现有约束**
- 查阅 GE 实现后，如果发现与竞品设计有冲突，**优先遵循 GE 约束**
- 竞品方案作为参考，GE 的设计决策以 GE 的架构文档和代码为准

---

## 在设计文档中的应用

### 竞品分析章节模板

在设计文档中，使用以下模板输出竞品分析：

```markdown
## 竞品分析

### 对比维度

[在此插入 Quick Reference 对比表]

### 借鉴点分析

[在此插入具体借鉴点，标注参考竞品]

| 设计决策 | 参考竞品 | 借鉴原因 |
|----------|----------|----------|
| [GE 方案设计点] | [竞品名称] | [借鉴具体设计] |

### 差异点分析

[在此插入 GE 与竞品的关键差异]

| 维度 | GE 方案 | 竞品方案 | 差异原因 |
|------|----------|----------|----------|
```

### 设计文档检查项（新增）

在 `docs/guidelines/design_document_template.md` 中，建议新增以下检查项：

```markdown
## 竞品分析检查项

- [ ] **竞品对比分析**：是否完成主流框架自定义算子机制对比分析？
      - 对比维度覆盖：API设计、注册机制、Shape推导、执行模式、序列化
      - 分析框架数量：至少包含 TensorRT、PyTorch、JAX、TensorFlow

- [ ] **借鉴点分析**：是否明确标注设计借鉴点和参考竞品？
      - 每个借鉴点需明确参考的竞品框架
      - 借鉴原因需说明设计决策的合理性

- [ ] **差异点分析**：是否分析 GE 方案与竞品的差异？
      - 差异原因需说明 GE 的特殊约束或设计权衡
      - 暂不建议改变的设计需明确说明原因
```

---

## References

**详细分析文档：**
- [TensorRT Plugin API 详细分析](references/tensorrt.md)
- [PyTorch TORCH_LIBRARY 详细分析](references/pytorch.md)
- [JAX Custom Operations 详细分析](references/jax.md)
- [TensorFlow Custom Op 详细分析](references/tensorflow.md)
- [Inductor (PyTorch 2.x) 详细分析](references/inductor.md)

**官方文档：**
- [TensorRT Custom Layers](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#extending-custom-layers)
- [PyTorch Custom Operators](https://pytorch.org/docs/stable/library.html)
- [JAX Custom Operations](https://jax.readthedocs.io/en/latest/jax.experimental.custom_ops.html)
- [TensorFlow Custom Op](https://www.tensorflow.org/guide/create_op)
- [Inductor Documentation](https://pytorch.org/docs/2.0/inductor.html)