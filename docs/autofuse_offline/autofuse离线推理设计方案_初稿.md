# autofuse 支持离线推理 — 设计方案初稿

> 状态：初稿，待持续迭代
> 关联需求：`docs/af_offline/autofuse支持离线推理需求`
> 关联记忆：`project_af_offline_design_constraints.md`

---

## 一、背景

autofuse 当前只支持 session（在线）场景：模型编译期通过 session 接口传入 tensor 的 shape 进行符号泛化，运行时遇到二三类算子等打断符号推导的场景，使用基于 guard 机制的断图调度。

本任务把 autofuse 扩展到 atc + acl（离线）场景。需求文档明确对标对象：
- **autofuse 本身** ↔ PyTorch Inductor
- **GE 离线场景** ↔ AOT Inductor (AOTI) + TensorRT

需求文档列出两项核心目标：
1. autofuse 编译期产出的 so 打包进 om；当 atc 目标架构为 arm 时，这些 so 需要支持交叉编译后再打包进 om。
2. 二三类算子触发的断图调度机制从在线复用到离线场景；最终产物仍是 **1 个 om**。

---

## 二、约束（讨论确认）

| 编号 | 约束 | 解释 |
|---|---|---|
| **C1** | guard miss 必须 fallback 到原始 om，**不允许报错** | 业务侧无法接受推理报错；hint_shape 只能覆盖典型形状，不可能穷举所有动态分支。 |
| **C2** | autofuse codegen 的 arm 交叉编译能力 TBD | 需要与 graph-autofusion 仓 owner 对齐；按遗留问题登记，不在本次实现范围。 |
| **C3** | om 体积需要可配置上限 | 部署环境（端侧/车载）对模型文件大小敏感，必须给用户旋钮控制。 |

C1 直接否决了"hint_shape 不足时报错"这类保守方案。
C2 决定 GE 侧不引入 AOTI 的"产源码、目标侧编译"备选思路，保持简单。
C3 决定 SaveToOm 链路里必须有按 priority 裁剪机制。

---

## 三、现状梳理

代码扫描发现，关键基建其实已部分落地：

- **so 进 om 通道已就绪**
  - `SoBinType::kAutofuse` @ `inc/graph_metadef/graph/op_so_bin.h:30`
  - `GeRootModel::CheckAndSetAutofuseSo` @ `base/common/model/ge_root_model.cc:451`（扫描节点 `bin_file_path` 属性收集 so 路径）
  - 收/发配对 @ `base/common/helper/model_helper.cc:589,592,1517`
  - ST 已验证 save 链路：`tests/ge/st/testcase/test_autofuse_offline.cc:111`（`CheckSaveAutofuseSo`）

- **ATC 入口已支持 hint_shape**
  - 命令行解析 @ `api/atc/main_impl.cc:177,1892`
  - 构造 ge_tensor 输入 @ `compiler/graph/manager/graph_manager.cc:1587`（已用 hint_shape 做符号泛化所需的输入构造）

- **AscBackend 节点 lowering 已存在**
  - `LoweringAutofuseNode` @ `runtime/v2/engine/aicore/converter/autofuse_node_converter.cc:168,217`
  - 执行期取 so handle @ `runtime/v2/engine/aicore/kernel/autofuse_op_kernel.cc:57`

- **在线断图调度核心类**
  - `GuardCheckFuncCaller::Match` @ `api/session/jit_execution/exe_points/guarded_execution_point.h:27,30`
  - `GuardedExecutionPoint::priority_` @ `guarded_execution_point.h:71`
  - 整套机制依赖 `aclrtStream`、`session_id`、`gert::Tensor` —— 离线场景没有这些上下文，需要剥离。

- **离线 ST 雏形**：`tests/ge/st/testcase/test_autofuse_offline.cc:CheckLoadAutofuseSo` 当前被注释（注释里说"两仓合并时再打开"）。

---

## 四、初步思路（第一轮）

### 思路 1：复用现有 so 入 om 通道，autofuse 走 ATC 时做完整符号泛化

ATC 流程：`GraphManager::Build` → 调用 autofuse → 产 so 落盘 → 节点回填 `bin_file_path` → `CheckAndSetAutofuseSo` 自动收集 → 走现有 `kAutofuse` 通道。

工作量集中：
- autofuse 在 ATC 上下文（无 session、无 device stream）下能跑通；输入用 hint_shape 构造的 `GeTensor` 而非 `gert::Tensor`。
- 产物 so 的 vendor/so_name 命名约束。
- so 与节点的绑定时机：ST 是手工 `SetStr("bin_file_path", ...)`，正式链路里要在 autofuse pass 结束后自动回填。

### 思路 2：交叉编译（arm 子项）

ATC 已有 `--host_env_os` / `--host_env_cpu`（`api/atc/main_impl.cc:383`），写入 `ATTR_MODEL_HOST_ENV_OS/CPU`。autofuse 的 codegen 后端需要据此选择 toolchain。**因 C2 约束，此项按遗留登记，本次不实现。**

### 思路 3：断图调度的离线化（任务 2 真正未解的部分）

在线场景的 guard so 是**运行时按真实 shape 选子图**，cache miss 可能触发**重新编译**。
离线场景的关键约束：**ATC 阶段必须把所有可能用到的子图全部编完，运行时不能再编译。**

讨论过三个候选方向：

- **方向 A：预枚举 + 多 guard so 串行** — ATC 用 hint_shape 跑一次，每个 GuardedExecutionPoint 对应子图编一份；所有 guard so + 子图 so 入 om。运行时 dispatcher 顺序调用 guard，命中即跳。优点：复用现有 `GuardCheckFuncCaller`。缺点：只能覆盖 hint_shape 覆盖到的形状空间。
- **方向 B：把断图决策树本身编进一个 dispatcher so** — ATC 把整棵 guard 决策树 codegen 成 dispatcher.so（输入 shape → 选子图 id），与所有子图 so 一并入 om。优点：运行时开销小、结构扁平。缺点：autofuse 需新增"决策树合并 codegen"能力。
- **方向 C：保留断图但限制为 atc 期可完成** — hint_shape 不足时直接拒绝编译。**因 C1 约束，此方向作废。**

讨论结论：**v1 走方向 A**，方向 B 作为 v2 优化。

### 思路 4：om 内 so 数量上限与加载顺序

- 用 vendor 维度分组，避免命名冲突。
- guard so/dispatcher so 必须先于子图 so 注册，建议在 SoBin 上加 `load_priority` 字段或按 type/name 约定排序。

---

## 五、竞品分析

需求文档明确对标 AOT Inductor 与 TensorRT，借鉴这两个系统的成熟设计。

### 5.1 TensorRT 关键点

- **动态 shape 用 Optimization Profile 表达**：每个动态维度用 `-1` 占位，build 时给至少一个 **(min, opt, max) 三元组**。builder 按 opt 选 kernel，要求 kernel 在 [min, max] 内全部合法。
- **多 profile 注册**：一个 engine 可挂多个 profile（编号 0/1/2…）。运行时由**应用代码**根据当前 shape 选 profile —— TRT 自己不做自动 dispatcher。
- **范围外行为**：直接 runtime error，无 fallback。
- **打包**：单一 `.plan/.engine` 二进制内嵌所有 profile，没有多 so 分散管理问题。

### 5.2 AOT Inductor 关键点

- **编译产物**：`torch._inductor.aoti_compile_and_package()` 产出 `.pt2` 包（zip 容器，含 `.so` + 生成的 C++ 源码 + 元数据）。部署侧用 `AOTIModelPackageLoader`（C++）加载，无 Python 依赖。
- **同容器多产物**：Torch-TensorRT 集成路径下，`.pt2` 同时塞 TRT engine + AOTI 子图 so——同一份产物里既有"加速版"也有"通用版"。
- **动态 shape**：`torch.export.export()` 阶段用 `dynamic_shapes=` 声明（`Dim(min, max)`），同一份 so 接受区间内所有 shape。
- **运行时 guard 校验**：`AOTI_RUNTIME_CHECK_INPUTS=1` 校验输入是否满足编译期 guards，不满足直接 RuntimeError。**AOTI 没有"整图 fallback 到 eager"** —— 这是 JIT (torch.compile) 路径才有的能力。
- **子图回退（Torch-TRT 集成）**：TRT 能编的子图编成 engine，TRT 不支持的算子由 AOTI 编成 native CUDA kernel，两者一起进 `.pt2`。**回退粒度是"算子/子图"，不是"整图"。**
- **交叉编译**：当前不支持显式指定目标架构，从本机推断（pytorch/pytorch#115965 是 feature request）。社区 workaround 是 `TORCH_COMPILE_DEBUG=1` 倒出生成的 C++ 源码，自己用目标侧 toolchain 或 Zig 编译。
- **打包**：当前 Linux-only。

### 5.3 对照表与取舍

| 维度 | TensorRT | AOT Inductor | 我们的取舍 |
|---|---|---|---|
| 动态 shape 表达 | (min, opt, max) optimization profile | torch.export 时 `Dim(min, max)` | ✅ **借鉴 (min, opt, max)**：扩展 `--input_hint_shape` 语法 |
| 多分支组织 | engine 内多 profile | `.pt2` zip 容器多 so | ✅ **借鉴容器思路**：om 已是容器，新增 priority + GEP id 元数据 |
| 运行时 dispatcher | 应用代码自选 profile | 编译期 guard 固化进 so | ✅ **GE 运行时小型解释器**（v1），复用 `GuardCheckFuncCaller` |
| 范围外行为 | RuntimeError | RuntimeError（无整图 fallback） | ⛔ **必须自研整图 fallback**（C1）—— 业界领先点 |
| 算子级 fallback | — | Torch-TRT：TRT + AOTI 子图共存 | ✅ **v2 借鉴**：v1 先做整图兜底 |
| 交叉编译 | N/A | 不支持显式 target | ⛔ **不采纳"产源码"备选**（C2 遗留） |
| 体积裁剪 | 用户自控 profile 数量 | 无 | ⛔ 自研按 priority 裁剪（C3） |

### 5.4 关键洞察：区间表达为什么能减少 guard 分支

举例：输入 `[B, 1024]`，业务 B 在 1~16 之间。

**单点列表**（`B:1,4,8,16`）：autofuse 拿 B=1 跑一遍 codegen 出特化 kernel + guard `B == 1`；B=4 再编出另一份 kernel + guard `B == 4`……最终 **4 套 (guard so + 子图 so)**。其他 shape（B=3、B=7）全部 miss → 走兜底。

**区间** `(min=1, opt=4, max=16)`：autofuse 把 B 标记为 dynamic symbol，codegen 一份**符号化 kernel**（tile size、循环边界用 B 表达式），emit guard `1 <= B <= 16`。整个区间共享 **1 套 (guard so + 子图 so)**。B=3、B=7 都命中。

**区别本质**：
- 单点：分支数 = 枚举点数（O(N)）。
- 区间：分支数 = 区间数 × 内部不可推导断点数（O(常数)）。

**区间内何时还会拆分**——需求文档里说的两种情况：
- **符号穿不过的算子**（二三类）：符号在断点被打断，autofuse 切子图。
- **shape 相关控制流**：例如 `if B > 8: tileX else: tileY`，符号比较被求值，区间拆成 [1,8] 与 [9,16]（Inductor 称之为 "guard added"）。

**对 C3 的直接收益**：N 个枚举点合并为 1 个区间，om 内 so 数从 N 降到 1（或断点数+1），om 体积同步下降。

### 5.5 引用

- [PyTorch AOTInductor tutorial](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor.html)
- [AOTInductor Debugging Guide](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_aot_inductor_debugging_guide.html)
- [Dynamic Shapes Core Concepts](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/dynamic_shapes_core_concepts.html)
- [Torch-TensorRT AOTInductor Deployment](https://docs.pytorch.org/TensorRT/user_guide/runtime_performance/aot_inductor.html)
- [NVIDIA TensorRT — Working with Dynamic Shapes](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-dynamic-shapes.html)
- [TensorRT IOptimizationProfile API](https://www.ccoderun.ca/programming/doxygen/tensorrt/classnvinfer1_1_1IOptimizationProfile.html)
- [pytorch/pytorch#115965 — AOTI source emission for cross-compile](https://github.com/pytorch/pytorch/issues/115965)

---

## 六、最终方案

### 6.1 om 物理结构

```
om = [必须保留]
       └─ 兜底原始模型（按现有 GE 流程编，覆盖所有 shape，整图能跑）
   + [按 priority 可裁剪 — 受 --max_om_size 控制]
       ├─ autofuse guard so 链（区间式匹配，对应 GuardedExecutionPoint）
       ├─ autofuse 子图 so（每个 GEP 一份编译产物）
       └─ dispatcher 元数据（guard 顺序、全 miss 跳兜底的路由表）
```

兜底模型与 autofuse 优化版共存于同一 `GeRootModel`；具体承载方式待勘察（复用 `subgraph_instance_name_to_model_` 还是新增字段）。

### 6.2 ATC 编译阶段

1. **走原 GE 流程编兜底 om**（关闭 autofuse）。C1 兜底底座，永远存在。
2. **扩展 `--input_hint_shape` 语法支持区间**：
   - 兼容旧语法：`B:1,4,8,16` 仍解释为点枚举。
   - 新增区间：`B:1~16@4` 表示 `min=1, max=16, opt=4`；`@opt` 缺省取 `(min+max)/2`。
   - 解析层在 `api/atc/main_impl.cc` 与 `compiler/graph/manager/graph_manager.cc:1587` 处理。
3. **跑 autofuse 编译**，产 guard so + 子图 so，挂到节点 `bin_file_path`。autofuse 在区间内做符号泛化（1 区间 → 1 套），区间内若有二三类算子断图或 shape 控制流，按 autofuse 内部规则二次拆分。
4. **`CheckAndSetAutofuseSo`** 自动收集为 `kAutofuse` SoBin（**已存在**）。
5. **新增 `--max_om_size` 选项**（单位 MB），SaveToOm 时校验：
   - 兜底 om 占用大小不可裁剪。
   - autofuse so 按 `GuardedExecutionPoint::priority_` 从低到高丢弃，直到满足上限。
   - 仍超限 → SaveToOm 报错，日志提示缩小 hint_shape 范围或加大上限。
6. **arm 交叉编译**：ATC 透传 `--host_env_cpu`，autofuse 后端是否产 arm so 由 autofuse 仓决定（C2 遗留）。GE 侧本次不处理；arm 目标短期内退化为"只产兜底 om"。

### 6.3 ACL 加载/执行阶段

1. **加载所有 `kAutofuse` SoBin**：现有 `model_helper.cc:1517` 已经识别 `SoBinType::kAutofuse`，扩展为同时注册 guard so 与子图 so 到一个**新增的 OfflineDispatcher**。
2. **OfflineDispatcher（v1 新增）**：
   - 内置小型解释器，按 dispatcher 元数据顺序遍历 guard so，调用 `GuardCheckFuncCaller::Match()`（**已有**）。
   - 命中 → 跳到对应 autofuse 子图 so 执行（复用 `autofuse_op_kernel.cc:57` 取 so handle 路径）。
   - **全 miss → 切到兜底子模型整图执行**（C1 实现位置，新增路由）。
3. **算子级 fallback（v2 后续）**：在 `autofuse_op_kernel.cc` 内为单个 AscBackend 节点也加 miss 分支，命中走 autofuse、miss 走原始算子序列。需要 ATC 阶段在节点上同时保留 autofuse so 引用与原始算子可执行形态——改造面较大，**v1 不做**。

### 6.4 SoBin 元数据扩展

`OpSoBin`（`op_so_bin.h:34`）当前有 so_name/vendor/data/so_bin_type。需扩展（不破协议，倾向用 `OpSoStoreUtils` 现有 section 或 vendor 字段编码）：
- **所属 GEP id**：dispatcher 配对 guard so 与子图 so。
- **priority**：来自 `GuardedExecutionPoint::priority_`，裁剪用。
- **shape 区间元信息（可选）**：用于诊断与日志，guard so 自己负责精确判断。

---

## 七、关键文件索引

**待新增**：
- `OfflineDispatcher`（运行时新组件）— 暂定 `runtime/offline_dispatcher/`，承载 guard 链遍历与全 miss → 兜底路由。
- `--max_om_size` 选项 — `api/atc/main_impl.cc` 注册；SaveToOmRootModel 链路上做校验。

**待修改**：
- `api/atc/main_impl.cc:177,1892` — `--input_hint_shape` 语法扩展支持 `min~max@opt`。
- `compiler/graph/manager/graph_manager.cc:1587` `ConstructInputTensors` — 用区间构造符号化输入。
- `base/common/helper/model_helper.cc:589,1517` — SaveToOm 体积校验/按 priority 裁剪；LoadOpSoBin 注册到 OfflineDispatcher。
- `runtime/v2/engine/aicore/kernel/autofuse_op_kernel.cc:57` — 从 OfflineDispatcher 获取 so handle；v2 阶段加节点级 miss 分支。
- `base/common/model/ge_root_model.cc:451` `CheckAndSetAutofuseSo` — 收集时附带 priority 与 GEP id 元数据。

**直接复用（不改）**：
- `inc/graph_metadef/graph/op_so_bin.h:30` `SoBinType::kAutofuse`
- `api/session/jit_execution/exe_points/guarded_execution_point.h:27,40,71` `GuardCheckFuncCaller::Match` / `priority_`
- `runtime/v2/engine/aicore/converter/autofuse_node_converter.cc:168` `LoweringAutofuseNode`

---

## 八、实现路线

**Phase 1（v1，整图兜底打通）**：
- 实现 6.1~6.3.2（兜底 om + 区间 hint_shape + 体积上限 + OfflineDispatcher 整图路由）。
- ST：扩展 `tests/ge/st/testcase/test_autofuse_offline.cc` 的 `CheckLoadAutofuseSo`（当前被注释），覆盖 save → load → 命中 → 全 miss 切兜底。

**Phase 2（v2，算子级 fallback）**：
- `autofuse_op_kernel.cc` 增加单节点 miss 分支，引入"节点级 fallback"概念。
- 改造 ATC 侧，在 AscBackend 节点上保留原始算子可执行形态。

**遗留**：
- C2：arm 交叉编译——与 graph-autofusion 仓 owner 对齐 autofuse 后端是否支持 `host_env_cpu=arm`。结论出来前，ATC 在 arm 目标下退化为"只产兜底 om"，恰好与 C1 兜底机制一致。

---

## 九、验证方式

**单元测试**：
- `--input_hint_shape` 区间语法解析器单测（点、区间、混合）。
- `OfflineDispatcher` guard 链遍历单测（命中、未命中、全 miss）。
- `SaveToOm` 体积裁剪单测：构造超限场景，验证按 priority 丢弃且兜底保留。

**ST**（`tests/ge/st/testcase/test_autofuse_offline.cc`）：
打开当前被注释的 `CheckLoadAutofuseSo`，扩展用例：
1. 用区间 hint_shape 编一个含 AscBackend 节点的图 → 产 om。
2. acl 加载 om → 输入 shape 在区间内 → 命中 autofuse 路径。
3. 输入 shape 在区间外 → 切兜底，断言不报错且结果正确。
4. `--max_om_size` 超限 → 验证按 priority 裁剪且兜底完整。

**端到端**：
用一个真实小模型，跑 atc → acl 推理，对比"区间 hint_shape" vs "单点列表"的 om 大小和首推延迟。

---

## 十、遗留问题清单

1. **[C2 遗留]** autofuse codegen 是否支持 `host_env_cpu=arm` 交叉编译——需要与 graph-autofusion 仓 owner 对齐。
2. **dispatcher 承载形态**：v1 GE 运行时硬编码小型解释器 vs v2 把决策树 codegen 成 dispatcher so——v2 优化项。
3. **双模型并存承载方式**：复用 `GeRootModel::subgraph_instance_name_to_model_` 还是新增字段——落地阶段勘察 model_helper save/load 路径后决定。
4. **hint_shape 语法兼容性**：扩展后的 `B:1~16@4` 语法是否与现有用户脚本完全向后兼容，是否需要补 fail-fast 的语法校验。
5. **`--max_om_size` 默认值**：默认不限 vs 默认 256MB 之类——需产品确认。超限时报警级别（WARNING vs ERROR）同样需确认。
6. **SoBin 元数据扩展承载位置**：用 vendor 字段编码 vs 新增 section——勘察 `OpSoStoreUtils` 现有扩展点后定。

---

## 十一、下一步

- 与 autofuse 仓 owner 同步本方案，重点对齐：(a) ATC 上下文下 autofuse 是否能跑通（无 session/stream）；(b) C2 arm 交叉编译；(c) 区间 hint_shape 对接到 autofuse 符号化输入。
- 内部评审本文档，迭代到 v2。
- 评审通过后拆 Phase 1 子任务并开始实现。
