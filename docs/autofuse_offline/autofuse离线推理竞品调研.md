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

### 深度分析 A — Guard miss 在 AOTI 的实际行为

5 维度填表里"Miss 行为 = 抛错"是过度简化。AOTI 实际有 3 个层次,直接影响"能否被借鉴"的判断:

1. **默认不强制 check,可能静默出错**
   - AOTI 运行期**默认不校验**输入是否满足编译期 guard。必须显式 `AOTI_RUNTIME_CHECK_INPUTS=1` 才开启;开启后违反 guard 抛 `RuntimeError`,**无 fallback**。
   - 即便不开 check,部分 guard(如 `tt.divisibility=16`、divisibility 等 kernel 级假设)通过 `expect_true(...)` 烘焙进产物,违反时表现为 IMA 或结果错误,而非可恢复异常。
   - [Issue #141115](https://github.com/pytorch/pytorch/issues/141115):AOTI 对 input shape 的运行时校验**不一致**,部分情况比 eager / `torch.export` 弱。
   - [Issue #150364](https://github.com/pytorch/pytorch/issues/150364):标记为 dynamic 的维度在 lowering 阶段可能被**静默特化**,运行期既不报错也不重编译,可能直接产生**错误结果**。

2. **编译期策略:over-specialization 替代 runtime fallback**
   - AOTI 不能运行时换 kernel,因此在编译时倾向"宁可多编、不要漏特化"。
   - 对动态 shape:要么烘 guard 在运行时报错,要么提前在 hint 范围内尽量特化(参考 [PR #176653](https://github.com/pytorch/pytorch/pull/176653) 中的取舍讨论)。

3. **对 GE 设计的反推**
   - AOTI 的"miss 即失败、且默认不 check"是**反面教材**:坐实了 v2 设计中 C1(必须保留兜底原始 om)的不可替代性。autofuse 离线场景如果照搬 AOTI 路线,等价于把"用户能跑的图"在线下打回失败,与 GE 可用性定位冲突。
   - "静默特化"缺陷反向论证:ATC 期对 hint_shape 做的编译期 specialize 必须在 om 中**显式落 guard**,运行时强制 check,否则会重蹈 AOTI 覆辙。这是 v2 现有 `GuardCheckFunc` ABI 设计的正确性背书。

### 深度分析 B — 值依赖算子(unbacked SymInt)的全流程

5 维度填表里"trace 期解决,解不掉 fail"也是简化。AOTI 实际机制如下,直接关系到 P1 二三类算子场景的方案对照:

1. **符号分两类**
   - **Backed SymInt(`s0,s1,...`)**:来自输入 tensor shape,有 hint 值。
   - **Unbacked SymInt(`u0,u1,...`)**:来自 `.item()` / `.nonzero()` / `.unique()` / `torch.masked_select` 等**输出形状依赖输入数据**的算子,无 hint,默认 range `[0, +∞)`。
   - 参考 [Backed vs Unbacked Symints](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_backed_unbacked.html)。

2. **编译期 trace 流程**
   - 必须显式 `torch._dynamo.config.capture_scalar_outputs=True`,否则 `.item()` 直接 graph break([Issue #118304](https://github.com/pytorch/pytorch/issues/118304))。
   - 遇值依赖算子 → 分配 `u_k`,后续算子继续用 `u_k` 推导。
   - 关键卡点 — `GuardOnDataDependentSymNode`:某算子 codegen 路径需要"知道 `u_k` 真值"才能决定分支时(典型如 `if x.shape[0] == 0`),export 直接报错。详见 [GuardOnDataDependentSymNode 排错](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_troubleshooting_guardon_errors.html)。
   - 解决责任在用户(源码改造,不是运行时机制):
     - `torch._check(u0 >= 1)`:用户在源码插断言。
     - [`guard_size_oblivious(...)`](https://docs.pytorch.org/docs/stable/generated/torch.fx.experimental.symbolic_shapes.guard_size_oblivious.html):假设 size-like 符号 ≥ 2,绕开 0/1 退化检查。
     - 新 API `guard_or_false / guard_or_true / statically_known_true`:不能证明时给安全默认。
     - `mark_unbacked` + 偏好 lengths 而非 offsets(`u1-u0` 形式不可标 size-like)。
     - `draft_export()` 定位卡点。
   - 上面都改不动 → **export 直接失败**。AOTI **没有"对值依赖算子做断图、运行时选模型"的机制**。

3. **运行期(AOTI 产物)**
   - Kernel codegen 在涉及 unbacked 维度处**不烘 guard、不烘具体形状**,直接用符号变量生成代码,真实值在运行时按算子实际输出走。
   - 需要具体数值的场合(autotuning 选 tile 等)用 [`unbacked_symint_fallback`](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/config.py)(默认 `8192`)作为占位值——这是**性能取舍**,不是正确性兜底;大小判错只是 kernel 不优,语义正确。
   - CUDA Graph 不兼容 unbacked,通过 `cudagraph_unsafe_unbacked_ops` 把这些 op 输出排除出 cudagraph 分区。
   - **运行时不存在"guard miss"**:维度本来就是变量,真实值多少就跑多少。

4. **已知缺陷(说明这条路本身脆)**
   - [#140842](https://github.com/pytorch/pytorch/issues/140842):`torch.cond` 分支里出现 `.item()` 导致 AOTI 编译失败。
   - [#146457](https://github.com/pytorch/pytorch/issues/146457):自定义算子返回 unbacked symint,Inductor 代码生成失败。
   - [#147672](https://github.com/pytorch/pytorch/issues/147672):`Eq(256*u0, 256)` 这类带因子的相等性也无法判定。
   - [#151491](https://github.com/pytorch/pytorch/issues/151491):backed+unbacked 混合表达式静态可解但仍误报。

### 深度分析 C — 对 GE / autofuse 离线设计的精细对照

| 维度 | AOTI 选择 | 对 ge_open / autofuse 的含义 |
|---|---|---|
| 编译期遇值依赖算子 | 引入 `u_k`,继续符号推导,不打断图 | 对应 v2 的"二三类算子"。AOTI 选**不打断**,代价是算子库必须全程接受未知维度;Ascend 算子库该能力不普遍,直接照搬不现实 |
| 不可证明的 guard | export 失败,要求源码改造(`_check`/`size_oblivious`) | ATC 没法要求用户改 PyTorch 源码或修改 GE 算子源码,**这条路在 atc 场景不可直接照搬** |
| 运行时 guard miss | **不存在**(没烘 guard,全跑符号) | 反衬 v2 设计中 F1.4 策略 β 的独特性:GE 选择"切断图 + EP 级 miss 兜底",是与 AOTI"全图 unbacked"完全不同的工程路径 |
| 兜底原始 om | **无对应概念**(失败=失败) | 重申 C1 不可替代;autofuse 兜底 om 是比 AOTI 多出来的可用性保证 |
| 编译期 specialize 风险 | unbacked 不参与 specialize;backed 维度 specialize 可能静默 | ATC 期若对 hint_shape 做编译期 specialize,必须在 om 中**显式落 guard**,运行时强制 check,以规避 [#150364](https://github.com/pytorch/pytorch/issues/150364) 类静默错误 |

**结论可直接写进设计稿**:AOTI 对值依赖算子的路线是"全程符号化 + 编译期严格拒绝不可解",要求算子库和 trace 用户高度配合,不适合直接搬到 atc。autofuse 离线在二三类算子场景,更现实的方向是 v2 已选的方案 A(ATC 期预切 EP 序列)+ 策略 β(EP 级回退),并明确"断图后中间小图 guard miss 时,语义是切兜底而非引擎内部静默"——把这层不可避免的不一致挑明,比强行追平 AOTI 的"全图无 miss"更稳。

### 关键引用

- [torch.export 官方文档](https://docs.pytorch.org/docs/stable/export.html)
- [torch.export Programming Model](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export/programming_model.html)
- [Torch.compile AOTInductor: AOT Compilation Workflows 2025](https://johal.in/torch-compile-aotinductor-python-ahead-of-time-compilation-workflows-2025/)
- [AOTInductor Debugging Guide(PyTorch stable)](https://docs.pytorch.org/docs/stable/torch.compiler_aot_inductor_debugging_guide.html)
- [Backed vs Unbacked Symints](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_backed_unbacked.html)
- [Troubleshooting GuardOnDataDependentSymNode Errors](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_troubleshooting_guardon_errors.html)
- [guard_size_oblivious API reference](https://docs.pytorch.org/docs/stable/generated/torch.fx.experimental.symbolic_shapes.guard_size_oblivious.html)
- [torch/_inductor/config.py(unbacked_symint_fallback / cudagraph_unsafe_unbacked_ops)](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/config.py)
- [Issue #141115 — AOT compiled models do not consistently check input shapes](https://github.com/pytorch/pytorch/issues/141115)
- [Issue #150364 — AOTI doesn't error if dynamic shape gets specialized during lowering](https://github.com/pytorch/pytorch/issues/150364)
- [Issue #118304 — aot_compile default config and unbacked SymInts](https://github.com/pytorch/pytorch/issues/118304)
- [Issue #140842 — torch.cond with unbacked symint failed in AOTI](https://github.com/pytorch/pytorch/issues/140842)
- [Issue #146457 — Inductor cannot handle custom ops returning unbacked symint](https://github.com/pytorch/pytorch/issues/146457)
- [Issue #147672 — GuardOnDataDependent Eq(256*u0, 256)](https://github.com/pytorch/pytorch/issues/147672)
- [Issue #151491 — backed+unbacked mixed expression false positive](https://github.com/pytorch/pytorch/issues/151491)
- [PR #176653 — guard-based divisibility hints for dynamic shapes](https://github.com/pytorch/pytorch/pull/176653)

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
- [AOTInductor Debugging Guide(PyTorch stable)](https://docs.pytorch.org/docs/stable/torch.compiler_aot_inductor_debugging_guide.html)
- [Backed vs Unbacked Symints](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_backed_unbacked.html)
- [Troubleshooting GuardOnDataDependentSymNode Errors](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_troubleshooting_guardon_errors.html)
- [guard_size_oblivious API reference](https://docs.pytorch.org/docs/stable/generated/torch.fx.experimental.symbolic_shapes.guard_size_oblivious.html)
- [torch/_inductor/config.py(unbacked_symint_fallback / cudagraph_unsafe_unbacked_ops)](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/config.py)
- [PyTorch Issue #141115 — AOTI input shape checks inconsistent](https://github.com/pytorch/pytorch/issues/141115)
- [PyTorch Issue #150364 — AOTI silent dynamic shape specialization](https://github.com/pytorch/pytorch/issues/150364)
- [PyTorch Issue #118304 — aot_compile default config and unbacked SymInts](https://github.com/pytorch/pytorch/issues/118304)
- [PyTorch Issue #140842 — torch.cond with unbacked symint failed in AOTI](https://github.com/pytorch/pytorch/issues/140842)
- [PyTorch Issue #146457 — Inductor cannot handle custom ops returning unbacked symint](https://github.com/pytorch/pytorch/issues/146457)
- [PyTorch Issue #147672 — GuardOnDataDependent Eq(256*u0, 256)](https://github.com/pytorch/pytorch/issues/147672)
- [PyTorch Issue #151491 — backed+unbacked mixed expression false positive](https://github.com/pytorch/pytorch/issues/151491)
- [PyTorch PR #176653 — guard-based divisibility hints for dynamic shapes](https://github.com/pytorch/pytorch/pull/176653)
- [TensorRT IOptimizationProfile Reference](https://www.ccoderun.ca/programming/doxygen/tensorrt/classnvinfer1_1_1IOptimizationProfile.html)
- [TensorRT-RTX: Working with Dynamic Shapes](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/work-with-dynamic-shapes.html)
- [Relax: Composable Abstractions for End-to-End Dynamic ML (arXiv 2311.02103)](https://arxiv.org/pdf/2311.02103)
- [TVM Relax dynamic shape discussion](https://discuss.tvm.apache.org/t/how-to-use-dynamic-shape-in-relax/15369)
- [TVM RFC #4118 — Dynamic Shape Graph Dispatching](https://github.com/apache/tvm/issues/4118)
- [IREE runtime dynamic shape testing #1601](https://github.com/openxla/iree/issues/1601)
- [PyTorch/XLA Bounded Dynamic Shape PRD #3884](https://github.com/pytorch/xla/issues/3884)
- [Dynamism in StableHLO | OpenXLA](https://openxla.org/stablehlo/dynamism)
