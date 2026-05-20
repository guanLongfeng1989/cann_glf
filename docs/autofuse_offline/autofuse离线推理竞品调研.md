# autofuse 离线推理 — 竞品调研

> 本文档作为 `autofuse离线推理设计方案_v2.md` 的对标分析章节产出，按 `ge-requirement-design` skill「需求分析 + 竞品调研 + 实现设计」三段式的中段。
> 服务对象：v2 设计方案的设计约束论证（C1b / C10）与功能选型论证（F1.4 中间 EP miss 行为策略 β）。

---

## 简介

### 范围

调研业界 AOT（ahead-of-time）推理引擎在"动态 shape + AOT 编译 + 数据依赖算子 / 中间 specialization miss"组合问题上的具体机制。

### 调研对象

| 竞品 | 选择理由 |
|---|---|
| PyTorch AOT Inductor (AOTI) / `torch.export` | 与 autofuse 直接对标（autofuse 对标 PyTorch Inductor，AOTI 是 Inductor 的 AOT 模式）|
| NVIDIA TensorRT（含 RTX）| GE 离线场景需求文档明确对标对象；端侧推理引擎事实标准 |
| TVM Unity / Relax | 学术界 + 工业界混合阵营，符号化 shape 表达最完整 |
| IREE / XLA | Google 系 AOT 编译器，bounded dynamic shape 设计代表 |

### 服务对象

| v2 设计决策 | 调研支撑的论证点 |
|---|---|
| C1b（P1 EP 级回退） | 业界没有"AOT + 运行时不编 + 中间 miss 静默切兜底"的实现；策略 β 是与业界 fallback + specialized 双层思想同构的 GE 独有方案 |
| C10（运行期禁切片，与 C7 一致）| 业界（AOTI/TRT/Relax/XLA）都不在 AOT 路径上做运行期切片；GE 与硬约束相容的唯一选项是 ATC 期预切 |
| F1.4 策略 β 选型 | 业界主流是"抛错"或"重编译"，无"静默切兜底"；GE 走 β 是结合 C1 兜底硬约束的正向创新 |

---

## 5 维度评估框架

为保证 4 竞品横向可比，统一从以下 5 维度评估：

| 维度 | 关注问题 |
|---|---|
| 编译期 specialization 机制 | 一次编译产出几份代码？按 shape 区间 / 离散点 / 单一 specialization？|
| 多产物承载方式 | 一个文件还是多文件？怎么组织 dispatch 元信息？|
| 运行期 dispatch | 如何选 specialization？guard / profile / fallback chain？|
| 数据依赖算子处理 | data-dependent shape ops 是 specialize、保留 dynamic 还是 fall back？|
| Miss 时行为 | 输入落在所有 specialization 之外时：fail / fallback / dynamic dispatch / runtime compile？|

---

## 竞品 1：PyTorch AOT Inductor (AOTI) / `torch.export`

### 关键机制

- **`ShapeEnv` + `SymInt`**：`torch.export` 通过 `ShapeEnv` 跟踪符号化整数 `SymInt`；`Dim.STATIC` / `Dim.DYNAMIC` / `Dim.AUTO` 标注分类。
- **Guard 落地**：trace 期 `if`/`assert`/`torch._check` 等控制流会落 guard（典型形式 `s3 == 4` / `s3 > 0`）；guard 集合是编译产物适用范围的形式化描述。
- **`Dim.DYNAMIC` 被 specialize 到常量** 时报 `ConstraintViolationError`，强制保留动态语义。
- **`torch._inductor.aot_compile`** 产出**单个 `.so`**；多 specialization 需要多 `.so` + 外层 Python dispatcher（即一个 `.so` 默认承载一份产物 + 一组 guard）。
- **运行期 dispatch**：`torch._export.aot_load(so_path)` 加载产物，guard 在调用时检查，**失败抛 Python 异常**；无自动切换其它 `.so` 的机制。
- **数据依赖算子**：data-dependent control flow 必须改写为 `torch.cond` / `torch.map`；data-dependent shape 用 `torch._check` / `mark_unbacked` / `guard_or_false` / `statically_known_true` 处理。**trace 期解不出来直接 fail**，不会到 runtime。
- **Miss 行为**：guard 失败 → 抛错。在线 `torch.compile` 会 recompile，但 **AOTI 离线模式不 recompile**。

### 5 维度填表

| 维度 | AOTI / `torch.export` |
|---|---|
| 编译期 specialization | 单 spec + guards；`Dim.AUTO` 让框架决定 |
| 多产物承载 | 多 `.so` + 外部 dispatcher，单 `.so` 不承载多 spec |
| 运行期 dispatch | guard check，失败抛异常 |
| 数据依赖算子 | trace 期解决（`torch.cond` / `_check` / `mark_unbacked`）；解不掉 fail |
| Miss 行为 | **抛错**（AOTI 不 recompile）|

### 关键引用

- [torch.export 官方文档](https://docs.pytorch.org/docs/stable/export.html)
- [torch.export Programming Model](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export/programming_model.html)
- [Torch.compile AOTInductor: AOT Compilation Workflows 2025](https://johal.in/torch-compile-aotinductor-python-ahead-of-time-compilation-workflows-2025/)

---

## 竞品 2：NVIDIA TensorRT（含 TensorRT-RTX）

### 关键机制

- **`IOptimizationProfile`**：给每个动态维度指定 `(min, opt, max)`；builder 按 `opt` 选 kernel，但保证 `[min, max]` 全区间合法。一个 profile = 一组 kernel。
- **单 engine 内多 profile**：`config.add_optimization_profile()` 可以加多个 profile；它们共存于同一 engine 文件。每个 profile 占额外的 weight space（可通过 `setOptimizationProfileFraction` 配比例）。
- **运行期 dispatch**：**用户显式调用 `IExecutionContext::setOptimizationProfileAsync(idx)`** 切到目标 profile；TensorRT **不会** 根据输入自动选 profile。
- **数据依赖算子**：通过 `IShapeLayer` + shape input tensor 表达；NonZero / Where 这类算子通过 shape-input 把动态形状显式传递；shape input 必须落在 profile 的 min/max 内。
- **Miss 行为**：输入越出 `[min, max]` 触发 **runtime error**，无自动 fallback。ORT-TRT EP（ONNX Runtime + TensorRT execution provider）这种**外层框架**层面会 rebuild engine（属于 JIT）。
- **TensorRT-RTX 的双层 kernel**（新引入）：context 创建时编 fallback kernel（任意 shape 都能跑、性能差），specialized kernel inference 时 JIT。这是业界唯一与"分层结构"概念有对应的实现 — 但 specialized 仍需运行时编译，**不适用我们离线约束**；**分层思想可借鉴**。

### 5 维度填表

| 维度 | TensorRT |
|---|---|
| 编译期 specialization | 多 profile `(min, opt, max)`，每 profile 一组 kernel |
| 多产物承载 | **单 engine 内多 profile** |
| 运行期 dispatch | 用户显式 `setOptimizationProfileAsync(idx)` |
| 数据依赖算子 | `IShapeLayer` + shape input；越界即错 |
| Miss 行为 | **抛错**（RTX 版有 JIT fallback kernel；不适用离线）|

### 关键引用

- [TensorRT IOptimizationProfile Reference](https://www.ccoderun.ca/programming/doxygen/tensorrt/classnvinfer1_1_1IOptimizationProfile.html)
- [TensorRT-RTX: Working with Dynamic Shapes](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/work-with-dynamic-shapes.html)

---

## 竞品 3：TVM Unity / Relax

### 关键机制

- **符号 shape 一等公民**：`R.Tensor((n, m), "float32")` 直接在 IR 上表达符号维度；`StructInfo` + `match_cast` 传递符号信息。
- **`match_cast`**：在产物里落成 **runtime check**，违反时抛 runtime error；类似 `torch._check` 但保留到运行时执行。
- **`binding_map`**：把符号变量绑定为具体整数，做 specialization。一个 VM module 内可容纳多个 PrimFunc。
- **运行期 dispatch**：Relax VM 解释执行；`match_cast` 失败 runtime error。
- **RFC #4118 graph dispatching**：按 shape 桶（bucket）选子图的方案存在 RFC 但**未确认主线 AOT 稳定状态**。
- **数据依赖算子**：`R.match_cast` 引入新符号变量做 refine；shape 计算在 VM 里执行；IR 可直接表达 dynamic。
- **Miss 行为**：默认抛 runtime error；多 candidate 分发未稳定。

### 5 维度填表

| 维度 | TVM Relax |
|---|---|
| 编译期 specialization | 符号 shape + `match_cast`；可绑定生成多 PrimFunc |
| 多产物承载 | 单 VM module 内多 PrimFunc |
| 运行期 dispatch | VM + `match_cast` runtime check |
| 数据依赖算子 | `match_cast` 引入新符号，IR 直表 |
| Miss 行为 | **抛错**；graph-dispatch RFC 未稳定 |

### 关键引用

- [Relax: Composable Abstractions for End-to-End Dynamic ML (arXiv 2311.02103)](https://arxiv.org/pdf/2311.02103)
- [TVM Relax dynamic shape discussion](https://discuss.tvm.apache.org/t/how-to-use-dynamic-shape-in-relax/15369)
- [TVM RFC #4118 — Dynamic Shape Graph Dispatching](https://github.com/apache/tvm/issues/4118)

---

## 竞品 4：IREE / XLA

### 关键机制

- **IREE 编译期**：`iree-shape-materialize-calculations` 等 pass 固化 shape 计算；不能 materialize 的算子 **fallback 到 runtime shape resolution**（IREE VM 里算 shape）。AOT 默认**单 vmfb + 动态 shape 支持**，不做多 specialization。
- **XLA 编译期**：**bounded dynamic shape** — `SetDimensionSize` / `GetDimensionSize`，pad 到静态上界。不能 pad 的（如 Unique 类、把动态维度当 value 查询）仍需 recompile。
- **运行期 dispatch**：IREE VM 按动态 shape 直接执行；XLA padded tensor 透明运行，越界则**框架层 host 侧 recompile**。
- **数据依赖算子**：IREE 保留 dynamic 走 runtime；XLA bounded 解决"作为 tensor 用"，"作为 value 查询"仍 recompile。
- **Miss 行为**：IREE 无 miss 概念（动态直跑）；XLA 越界 → host recompile（属于 JIT）。
- **关键约束**：两者都需要运行时具备编译能力，**与 GE 离线场景禁运行时编译的硬约束不兼容**。

### 5 维度填表

| 维度 | IREE / XLA |
|---|---|
| 编译期 specialization | IREE 单份动态；XLA pad 到 bounded 上界 |
| 多产物承载 | IREE 单 vmfb；XLA 客户端 trace 缓存 |
| 运行期 dispatch | IREE 直接动态；XLA padded 透明 |
| 数据依赖算子 | IREE runtime resolve；XLA pad 或 recompile |
| Miss 行为 | IREE 无 miss；XLA host **重编译** |

### 关键引用

- [IREE runtime dynamic shape testing #1601](https://github.com/openxla/iree/issues/1601)
- [PyTorch/XLA Bounded Dynamic Shape PRD #3884](https://github.com/pytorch/xla/issues/3884)
- [Dynamism in StableHLO | OpenXLA](https://openxla.org/stablehlo/dynamism)

---

## 横向对比矩阵

| 维度 | AOTI / `torch.export` | TensorRT | TVM Relax | IREE / XLA |
|---|---|---|---|---|
| 编译期 specialization | 单 spec + guards | 多 profile `(min, opt, max)` | 符号 shape + `match_cast` | IREE 动态；XLA pad-to-max |
| 多产物承载 | 多 `.so` + 外部 dispatcher | **单 engine 内多 profile** | 单 VM module 多 PrimFunc | IREE 单 vmfb；XLA 客户端缓存 |
| 运行期 dispatch | guard check，失败抛错 | 用户显式 `setOptimizationProfileAsync` | VM + `match_cast` runtime check | IREE 直接动态；XLA 透明 |
| 数据依赖算子 | trace 期 fail-fast | `IShapeLayer`+shape input，越界即错 | `match_cast` 引入新符号 | IREE runtime resolve；XLA pad/recompile |
| **Miss 行为** | **抛错**（AOTI 不 recompile）| **抛错**（RTX JIT fallback 不适用）| **抛错**（dispatch RFC 未稳定）| IREE 无 miss；XLA host **重编译** |

---

## 借鉴建议

### 4 条可借鉴机制（按重要性排序）

#### 1. 多产物承载结构 — 抄 TensorRT，不抄 AOTI

**借鉴方向**：单 om 文件内承载"原始兜底 + 多个 autofuse 优化版"，元信息描述每个版本的 guard 表达式；ACL 加载时建 DispatcherTable。

**对齐到 GE 设计**：v2 现有方案 F2 / F3 用 `GeRootModel.subgraph_instance_name_to_model_` + `SoBinType::kAutofuse` SoBin 通道，结构对应于 TensorRT 单 engine 多 profile 概念。

**不抄的部分**：AOTI"多 `.so` + Python 外部 dispatcher"模式 ACL 没条件复刻 — Python dispatcher 是 PyTorch 的 host 侧能力，ACL 没有同等灵活性。

#### 2. Guard 表达 — 抄 `torch.export` 的 `SymInt` + 显式 guard list，不抄 Relax 的 `match_cast`

**借鉴方向**：trace 期把符号 shape 推导出的不变式落成"shape → bool"轻量表达式集合（区间 / 等式 / 线性关系），绑在产物上。

**对齐到 GE 设计**：本特性已有的 `GuardCheckFunc` ABI（`bool (gert::Tensor**, size_t, char_t*, size_t)`）天然对齐这个思路 — guard 就是一个对输入 tensor shape 的纯函数判断，**100% 复用现有 ABI**。

**不抄的部分**：Relax 的 `match_cast` 是"失败抛错"语义，与本特性"失败选下一 candidate 或切兜底"的诉求冲突。

#### 3. 数据依赖算子处理 — 抄 IREE 的"shape 算不出就 runtime resolve"思路

**借鉴方向**：让二三类算子的实际输出 shape 在 device/host 侧推完后再触发下一段 guard check；不强求 trace 期 fully 推导。

**对齐到 GE 设计**：P1 场景下 EP 序列的每个 EP 边界处，下一个 EP 的输入 shape 由前一个 EP 的实际执行结果给出；guard check 在 EP 入口处做（runtime resolve 完 shape 之后）。这是 P1 概念模型贴近"断图调度"的实质。

**不抄的部分**：`torch.export` 的 trace 期 fail-fast — 用户图能跑就应该让它跑（哪怕走兜底版），不在 ATC 期就把含二三类算子的图判死刑。

#### 4. 分层结构 — 抄 TensorRT-RTX 的 fallback + specialized 双层思想，不抄 JIT specialization

**借鉴方向**：每段子图保留 (shape-agnostic 兜底版, shape-specialized autofuse 优化版) 双层结构；运行期 guard hit 走 specialized、miss 走 fallback。

**对齐到 GE 设计**：F0.5（P0 整图 miss 切兜底）与 F1.4 策略 β（P1 EP 级 miss 切兜底）都是这一思想的具体落地，区别只是粒度（整图 vs EP）。

**不抄的部分**：RTX 的 specialized kernel 是 JIT 编出来的，违反 C7。我们的 specialized 部分（autofuse so）必须 AOT 编完入 om。

### 2 条独有设计点（无业界对照）

#### 独有点 1 — 中间 EP guard miss 不报错、不重编译、本段切兜底、前后段保留中间结果继续

**业界对照**：AOTI / Relax / TRT 都抛错；XLA 重编译。**没有任何竞品**实现"静默切兜底 + 不打断前后调度"。

**GE 设计**：F1.4 策略 β 是与业界设计哲学正交的方向。其核心创新点：
- "兜底版能跑所有合法 shape"是 GE 已有能力（原始 GeModel 本身即是兜底）— 这是 GE 走得通而业界走不通的前提
- "前后段保留中间结果"依赖 GE RT2.0 已有的 stream + event 同步机制 — 业界推理引擎大多不暴露这一层
- "静默切兜底"对业务侧的可观测性通过 F0.7 / F1.4 关联的 D5 msprof 数据采集补偿

#### 独有点 2 — 离线编译时 ExecutionOrder 切片元信息固化进 om

**业界对照**：业界 AOT 引擎要么不需要切片（图能直接编完）、要么把切片做在运行时（IREE / XLA）。**没有等价机制**。

**GE 设计**：方案 A（ATC 期预切 EP 序列）—— 把在线 jit `jit_executor.cc` + `ExecutionOrder::AddNewSlice` 的运行时切片逻辑，按 hint_shape 提供的形状点在 ATC 期跑一遍，结果固化为 om 内的固定 EP 序列。

**与硬约束相容性**：方案 A 是唯一满足 C7（运行时禁编译）+ C10（运行期禁切片）的设计选项，业界调研结论支撑该判断（B 方案违反硬约束、C 方案不现实）。

---

## 影响 v2 设计的关键论证点

| v2 决策 | 调研论证 |
|---|---|
| **C1b**（P1 EP 级回退）| 业界没有"AOT + 运行时不编 + 中间 miss 静默切兜底"实现，但与 TensorRT-RTX 的"fallback + specialized 双层 kernel"思路同构（区别：他们 specialized 是 JIT 的，我们是 AOT 的）。GE 走 β 是结合 C1 兜底硬约束的正向创新。|
| **C10**（运行期禁切片）| 业界 AOT 引擎（AOTI / TRT / Relax）都不在 AOT 路径上做运行期切片；只有 XLA 的越界 host recompile 是远似机制，但它依赖框架层重编能力。GE 在 C7 下的唯一相容选项是 ATC 期预切。|
| **F1.4 策略 β 选型** | AOTI / Relax / TRT 都只有抛错；XLA 只有重编译。策略 γ（抛错）与 C1 硬冲突 → 排除。策略 α（节点级回退）业界无对应实践参考、实现复杂度高 → 列 P2。策略 β（partition 级回退）= TensorRT-RTX 思想 + GE 的 AOT 限制 + C1 兜底诉求，是业界未实现但与 GE 约束最契合的方案 → P1 MVP 选 β。|

---

## 调研后留待 GE 团队拍板的方向

- **F1.4 策略 α 的可行性**：业界无参考。若 P2 排期评估，需要 GE 团队回答"autofuse 节点在 partition 内是否能产出与原始算子链等价的输入/输出 tensor 接口"。
- **ATC 期 EP 预切的能力对齐**：方案 A 要求 ATC 期能复用 `JitInferUtils::InferSymbolForGraph` + `BinaryPartitioner::Partition`；当前这两个组件挂在 `api/session/jit_execution/` 下，需要确认能否在 ATC 上下文（无 session）跑通（v2 的 B7 阻塞项）。

---

## 引用资料汇总

- [torch.export 官方文档](https://docs.pytorch.org/docs/stable/export.html)
- [torch.export Programming Model](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export/programming_model.html)
- [Torch.compile AOTInductor: AOT Compilation Workflows 2025](https://johal.in/torch-compile-aotinductor-python-ahead-of-time-compilation-workflows-2025/)
- [TensorRT IOptimizationProfile Reference](https://www.ccoderun.ca/programming/doxygen/tensorrt/classnvinfer1_1_1IOptimizationProfile.html)
- [TensorRT-RTX: Working with Dynamic Shapes](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/work-with-dynamic-shapes.html)
- [Relax: Composable Abstractions for End-to-End Dynamic ML (arXiv 2311.02103)](https://arxiv.org/pdf/2311.02103)
- [TVM Relax dynamic shape discussion](https://discuss.tvm.apache.org/t/how-to-use-dynamic-shape-in-relax/15369)
- [TVM RFC #4118 — Dynamic Shape Graph Dispatching](https://github.com/apache/tvm/issues/4118)
- [IREE runtime dynamic shape testing #1601](https://github.com/openxla/iree/issues/1601)
- [PyTorch/XLA Bounded Dynamic Shape PRD #3884](https://github.com/pytorch/xla/issues/3884)
- [Dynamism in StableHLO | OpenXLA](https://openxla.org/stablehlo/dynamism)
