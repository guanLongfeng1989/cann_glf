# autofuse 支持离线推理 — 设计方案 v2

> 产出方式：`ge-requirement-design` skill（v2，需求分析 / 现状机制走读 / 竞品调研 / 流程设计 / 单点功能 五段式）
> 关联资料：`docs/autofuse_offline/autofuse支持离线推理需求`
> 替代：`docs/autofuse_offline/autofuse离线推理设计方案_初稿.md`、`docs/autofuse_offline/autofuse离线推理设计方案_skill产出.md`

---

## 一、需求分析（黑盒视角）

> 本节描述用户视角的能力变化。**禁用** Pass / IR / SoBin / stream / engine / dispatcher / so / ModelV2Executor 等内部术语。

### 1.1 背景

autofuse 当前只在 **在线场景**（应用调用 GE Session 接口）下可用：用户传入真实输入数据，GE 在第一次执行时用这次的形状做符号泛化、生成融合优化的执行代码并缓存；后续推理输入只要落在已缓存的形状空间内就能命中加速路径，否则会**在线重新编译**。

业务团队希望把同样的优化收益带到 **离线场景**：用户通过 ATC 把模型编译成 om 文件，部署到端侧 / 车载 / 数据中心，由 ACL 推理引擎加载执行。离线场景的根本约束是 **运行时不允许重新编译**——所有可能用到的执行路径都必须在 ATC 编译期完成。

### 1.2 业务目标

让 ATC 编译出的 om 文件，在 ACL 加载执行时也能享受 autofuse 的融合优化收益；并且 **保证无论运行时输入是什么合法形状，推理都不会失败**。

### 1.3 业务范围（黑盒）

**in_scope（用户能感知到的能力变化）**：

1. **ATC 编译期**：用户用 `--input_hint_shape` 指定典型输入形状后，atc 产出的单个 om 文件**自动包含** autofuse 优化路径与原始执行路径两份执行能力。**用户不需要新增任何额外选项**。
2. **ACL 推理期**：当运行时输入形状落在 `--input_hint_shape` 覆盖的空间时，自动走 autofuse 加速路径；落在覆盖空间外时，自动走原始路径完成推理，**不报错、不需要用户介入**。
3. **产物形态**：用户拿到的依然是 **1 个 om 文件**，不引入额外文件 / 目录 / 配置。

**out_of_scope（明确不在 MVP 范围）**：

1. ❌ **arm 目标交叉编译**：当 atc `--host_env_cpu=arm` 时，autofuse 路径**自动跳过**，om 内只包含原始路径（即 om 仍可正常工作，但没有 autofuse 加速）。这是 graph-autofusion 仓后端能力缺失导致的退化，**不是本特性的失败**。
2. ❌ **用户对 om 大小的细粒度控制**：MVP 不引入 `--max_om_size` 之类的旋钮。om 大小由 `--input_hint_shape` 覆盖范围决定；用户嫌大就缩小 hint_shape 范围。
3. ❌ **算子级别的部分降级**（单个融合节点降级到原始算子序列）：MVP 只做整图级别的"命中 autofuse / 走原始路径"二选一。
4. ❌ **Session（在线）场景的 hint_shape 支持**：Session 接口当前不接受 hint_shape，本特性也不改变这一点。

**scope_rationale**：

- 把 arm 交叉编译排除：依赖外仓能力，MVP 阶段先解耦避免阻塞；退化方案与"全 miss 切兜底"机制天然兼容。
- 把 `--max_om_size` 排除：经现状走读确认，priority 是运行时统计量，编译期不存在；任何 ATC 期的"按 priority 裁剪"都是伪机制，需要先想清楚 priority 在编译期如何获得，再考虑要不要做。MVP 先用 hint_shape 范围作为唯一的体积旋钮（简单且自洽）。
- 把算子级 fallback 排除：整图级 fallback 已能满足 C1 "不报错" 约束；算子级是优化项，复杂度大幅上升（每个节点需同时保留两份执行形态），留 Phase 2。
- 把 Session hint_shape 排除：在线场景的设计哲学是 JIT，与离线 AOT 不同；扩展 Session 接口是独立的产品决策，不应捆绑到本特性。

### 1.4 干系人

- **用户**：调用 ATC 编译的算法工程师 / 部署工程师；调用 ACL 推理的应用开发者
- **GE 侧**：编译器、Runtime（RT2.0）、ATC/ACL 接口、测试开发
- **外部仓**：graph-autofusion（提供 autofuse codegen 后端能力）

### 1.5 feature_type

`extension` —— 在已有"在线场景下的 autofuse 自动融合优化"能力之上，扩展到"离线场景"使用。

### 1.6 范围校验说明

本节 in_scope / out_of_scope 已**完成黑盒校验**：用 Pass / IR / dispatcher / SoBin / stream / Engine / ModelV2Executor 这些词做关键字检索，均无命中。

---

## 二、现状机制走读：autofuse 在线场景

> 本节是事实描述。每条都用 file:line 标定出处。本节产出**只用于喂给"流程设计"**，不做任何设计决策。

### 2.1 用户接口

- 入口：`UserGraphsManager::AddGraph()` / `RunGraphAsync()` @ `api/session/jit_execution/user_graphs_manager.h:24,28,30`
- 输入：`UserGraphExecution` 结构体 @ `api/session/jit_execution/jit_executor.h:28-52`，含 `std::vector<gert::Tensor> inputs`、`aclrtStream stream`、`session_id`、callback
- **关键事实：Session 不接受 hint_shape**——`user_graphs_manager.h` / `compile_context.h` / `jit_executor.h` 均无 hint_shape 字段。Session 看到的是**真实输入 tensor**，由真实 tensor 的 shape 触发符号泛化。

### 2.2 编译期机制

| 步骤 | 位置 | 做什么 |
|---|---|---|
| C-S1 接收用户调用 | `jit_executor.cc:355` `ProcessAndExecuteGraphAsync()` | 用户首次 Run，进入编译路径 |
| C-S2 构造编译输入 | `jit_executor.cc:113-127` `BuildCompileInputs()` | 真实 `gert::Tensor` → `Tensor`，含二三类算子需要的 host 数据 |
| C-S3 查/建 GEP | `jit_executor.cc:366` → `guard_cache.cc:47` `FindOrCreateGuarded()` | 在 cache（10 槽 LRU）里查；miss 则 new GEP |
| C-S4 编译子图 | `jit_executor.cc:441-449` `compile_context_.Compile()` | autofuse codegen 产生子图 so，**落盘**到节点 `bin_file_path` 属性 |
| C-S5 生成 guard 代码 | `compiler/graph/optimize/symbolic/codegen/guard_codegen.h:35` `GuardFuncCodegenAndCompile()` | 符号推导阶段把不可推导点生成 guard 表达式 → codegen 成 guard so → 存入 `ComputeGraph` 属性 `_guard_check_so_data` |
| C-S6 加载 guard so | `guarded_execution_point.cc:60-81` `LoadGuardCheckFunc()` | memfd_create → dlopen → dlsym `GuardCheckFunc` |
| C-S7 加载子图 so | `jit_executor.cc:454,461` `compile_context_.Load()` | 子图 so 注册到 GraphManager |

**编译期产物**：
- 子图 so（autofuse 融合的计算实现）—— 落盘文件，节点属性 `bin_file_path` 记录路径
- guard so（运行时检查输入是否落在编译时形状空间内）—— 当前在线场景**直接是内存中的 dlopen handle**，存在 ComputeGraph 的 `_guard_check_so_data` 属性中

### 2.3 加载期机制

在线场景下"加载期"与"编译期"是连续的（JIT），无独立加载步骤。Session 不涉及 `ModelV2Executor`，直接对接 `GraphManager`（`jit_executor.h:99`）。

**离线场景需要新设计的就是这一段**——把编译产物从内存搬到 om 文件，再在 ACL 侧反过来加载到 Runtime。

### 2.4 执行期机制

| 步骤 | 位置 | 做什么 |
|---|---|---|
| E-S1 用户 Run | `RunGraphAsync()` | 用户传真实输入 |
| E-S2 查 GEP cache | `guard_cache.cc:25-41` `FindGuardedExecutionPoint()` | 对每个缓存的 GEP 调 `Match`；hit 则 priority++ 并返回 |
| E-S3 调 guard | `guarded_execution_point.cc:37-58` `GuardCheckFuncCaller::Match()` | 调 dlsym 得到的 `GuardCheckFunc(tensors, num, reason, reason_size)` |
| E-S4a hit | `jit_executor.cc:384` `ExecuteGraphWithStreamAsync()` | 走对应已编译子图 |
| E-S4b miss | `jit_executor.cc:441-449` `CompileAndLoad()` | **运行时重新编译**——本能力不能搬到离线 |

**关键事实**：
- Cache miss 在在线场景 = 运行时新编一份。这是 C1 兜底要替代的能力。
- Priority 是**运行时 hit 自增**（`guard_cache.cc:35`），编译期不存在 priority。

### 2.5 关键数据结构与 ABI

#### GuardCheckFunc ABI（guard so 的对外签名）

```cpp
// guard_codegen.h:20-25
using GuardCheckFunc = bool (*)(
    gert::Tensor **tensors,      // 输入 tensor 指针数组
    size_t num_tensors,
    char_t *reason,              // 失败原因（输出）
    size_t reason_size);
```

**关键事实**：该 ABI **不依赖** `aclrtStream` / `session_id` / 内存分配器。Guard match 是纯计算，仅读 tensor shape / dtype / data ptr。

→ **意味着 guard so 在离线场景可 100% 复用**。这驳斥了初稿"严重依赖 stream/session_id，需要剥离"的判断。

#### OpSoBin / SoBinType::kAutofuse

```cpp
// inc/graph_metadef/graph/op_so_bin.h:27-32
enum class SoBinType : uint16_t {
  kSpaceRegistry = 0,
  kOpMasterDevice = 1,
  kAutofuse = 2,            // ← autofuse so
  kCustomOp = 3
};
```

#### GeRootModel 多模型承载

`GeRootModel::subgraph_instance_name_to_model_` 是 `map<string, GeModelPtr>`。**可以引入约定 key（如 `"__fallback__"`）承载兜底原始模型**，无需修改 graph_metadef。

### 2.6 当前能力边界

**已支持**：
- 在线 JIT autofuse、GEP cache、二三类算子断图、guard so 内存加载
- SoBinType::kAutofuse 已就位、`CheckAndSetAutofuseSo` 已实现（`ge_root_model.cc:451-467`）
- ATC `--input_hint_shape` 命令行解析已存在（`api/atc/main_impl.cc:1892`）
- 离线 ST save 链路已验证：`tests/ge/st/testcase/test_autofuse_offline.cc::CheckSaveAutofuseSo`

**不支持（本特性要补的）**：
- 整图 fallback（命中失败时切原始路径）—— **代码中 0% 存在**
- guard so 进 om 物理打包（当前 guard so 只在内存中）
- ACL 加载期识别 guard so 集合并组织成执行期查询表
- ATC 上下文下 autofuse 能否跑通——graph-autofusion 仓适配

**已知遗留**：
- `tests/ge/st/testcase/test_autofuse_offline.cc:36-81` `CheckLoadAutofuseSo` 被 `#if 0` 注释，注释明确写 "两仓合并时再打开"——**ST 入口已经准备好**
- `jit_executor.cc:451` `// todo 编译失败的时候，需要处理死锁问题`（与本特性无关）

### 2.7 为离线扩展设计提供的输入

可复用：
- `GuardCheckFunc` ABI（100%，无上下文依赖）
- `GuardCheckFuncCaller::Match()` 实现（直接复用）
- `LoweringAutofuseNode` 取 so handle 的路径（`autofuse_node_converter.cc:168-217`）
- `SoBinType::kAutofuse` 通道与 `CheckAndSetAutofuseSo` 收集逻辑
- `tests/ge/st/testcase/test_autofuse_offline.cc` ST 入口

需新增（业务语言）：
- ATC 编译期：固定产出一份兜底原始路径
- ATC 编译期：把 guard so 也写进 om（当前只写子图 so）
- ACL 加载期：把 om 内 guard so 集合反序列化并组织成查询表
- ACL 执行期：查询表逐个 match → 命中走子图 / 全 miss 走兜底

需要外仓对齐（不在本特性范围）：
- autofuse codegen 在 ATC 上下文（无 session、无 device stream）下能否跑通
- autofuse codegen 对 hint_shape 区间表达的支持（如做区间）
- autofuse codegen 的 arm 交叉编译能力

---

## 三、竞品调研

> 保留初稿中关于 TRT / AOTI 的对照与"区间表达杠杆"洞察。这一节是设计的概念支撑。

### 3.1 TensorRT 关键点

- 动态 shape 用 **Optimization Profile** 表达：每个动态维度给一个 `(min, opt, max)` 三元组，builder 按 opt 选 kernel，要求 kernel 在 `[min, max]` 内全部合法
- 一个 engine 内可挂多个 profile（编号 0/1/2…）；运行时由**应用代码**选 profile
- 范围外行为：直接 runtime error，**无整图 fallback**
- 打包：单 `.plan` 二进制内嵌所有 profile

### 3.2 AOT Inductor 关键点

- 编译产物 `.pt2`（zip 容器，含 `.so` + 生成的 C++ 源码 + 元数据）
- 动态 shape：`torch.export.export()` 阶段用 `dynamic_shapes=Dim(min, max)` 声明
- 运行时 guard 校验：`AOTI_RUNTIME_CHECK_INPUTS=1`，不满足直接 `RuntimeError`——**AOTI 没有"整图 fallback 到 eager"**
- 子图回退（Torch-TRT 集成）：TRT 能编的算子编 engine，不能编的由 AOTI 编 native CUDA kernel，两者一起进 `.pt2`；回退粒度是"算子/子图"
- 范围外行为：RuntimeError

### 3.3 关键洞察：区间表达为什么能减少 guard 分支

> **本段是设计的核心杠杆，必须完整保留。**

举例：输入 `[B, 1024]`，业务 B 在 `1~16` 之间。

**单点列表**（`B:1,4,8,16`）：autofuse 拿 B=1 跑一遍 codegen 出特化 kernel + guard `B == 1`；B=4 再编出另一份 kernel + guard `B == 4`……最终 **4 套 (guard so + 子图 so)**。其他 shape（B=3、B=7）全部 miss → 走兜底。

**区间** `(min=1, opt=4, max=16)`：autofuse 把 B 标记为 dynamic symbol，codegen 一份**符号化 kernel**（tile size、循环边界用 B 表达式），emit guard `1 <= B <= 16`。整个区间共享 **1 套 (guard so + 子图 so)**。B=3、B=7 都命中。

**区别本质**：
- 单点：分支数 = 枚举点数（O(N)）
- 区间：分支数 = 区间数 × 内部不可推导断点数（通常 O(常数)）

**区间内何时还会拆分**：
- 符号穿不过的算子（二三类）：符号在断点被打断，autofuse 切子图
- shape 相关控制流：`if B > 8: tileX else: tileY`，符号比较被求值，区间拆成 `[1,8]` 与 `[9,16]`

**对 MVP 范围决策的影响**：
- 区间表达虽然有"分支数下降"的杠杆，但 **MVP 不引入区间语法**——理由：
  1. autofuse 后端是否支持区间符号化是阻塞项 B2（未确认）
  2. 即使用点枚举，C1 兜底机制也能保证不报错——只是命中率较低
  3. 区间语法可以作为 v1.1 透明升级（ATC 解析层独立，对 ACL 侧无感）

### 3.4 借鉴与避免

| 维度 | 借鉴 | 避免 |
|---|---|---|
| 动态 shape 表达 | TRT (min, opt, max) 概念，**v1.1 引入** | TRT/AOTI 范围外 RuntimeError 行为 |
| 多分支组织 | AOTI 容器思路（om 本身就是容器） | TRT 应用代码自选 profile（GE 走自动 dispatcher） |
| 范围外行为 | —— | 任何"范围外报错"方案（违反 C1） |
| 算子级 fallback | Torch-TRT 子图回退（v2 借鉴） | v1 不引入算子级（复杂度过高） |

---

## 四、流程设计（端到端）

> **先流程，后功能**。下面三段流程包括本特性新增节点（is_new=true）与复用现有节点（is_new=false）。

### 4.1 编译流程（ATC）

```
[C1] 解析 ATC 命令行 (is_new=false, 复用 api/atc/main_impl.cc)
   │ 输入：用户命令行
   │ 输出：解析后的 hint_shape / target arch / 其它 ATC 选项
   ▼
[C2] 编译兜底原始路径 (is_new=true) ★ 本特性新增
   │ 触发：所有 ATC 调用
   │ 输入：原始模型 + ATC 选项（autofuse 关闭）
   │ 处理：走现有 GE 编译流程产出"兜底原始模型"
   │ 输出：兜底 GeModel（覆盖所有合法输入）
   │ rationale：C1 要求运行时 miss 时必须有可执行体兜底；不能让 autofuse 编译失败连累整个 om
   ▼
[C3] 编译 autofuse 路径 (is_new=true) ★ 本特性新增（依赖 graph-autofusion 仓适配）
   │ 触发：用户传入 --input_hint_shape 且 target arch 支持
   │ 输入：原始模型 + hint_shape 构造的 GeTensor + ATC 选项（autofuse 打开）
   │ 处理：在 ATC 上下文（无 session/stream）调 autofuse codegen，对应 hint_shape 中每个点产出 (guard so + 子图 so) 对
   │ 输出：autofuse 优化版 GeModel + 一组 guard so + 一组子图 so，挂在节点 bin_file_path
   │ 失败处理：若 graph-autofusion 仓不支持 ATC 上下文 / 不支持 arm cross-compile，本节点跳过，om 只包含兜底
   │ 复用：C-S2 BuildCompileInputs / C-S5 GuardFuncCodegenAndCompile / C-S6 LoadGuardCheckFunc 概念（但需 ATC 上下文适配）
   ▼
[C4] 收集 SoBin (is_new=false, 复用) 但需扩展
   │ 输入：autofuse 优化版 GeModel
   │ 处理：CheckAndSetAutofuseSo @ ge_root_model.cc:451 收集子图 so；扩展：guard so 也走同通道收集
   │ 输出：OpSoBin 列表（kAutofuse 类型）
   │ 复用 + 扩展：现有逻辑只收集子图 so（来自节点 bin_file_path），需新增收集 guard so 来源
   ▼
[C5] 写 om 文件 (is_new=false, 复用 base/common/helper/model_helper.cc) 但需新增双模型承载
   │ 输入：兜底 GeModel + autofuse GeModel + SoBin 列表
   │ 处理：用 GeRootModel.subgraph_instance_name_to_model_["__fallback__"] 承载兜底；现有 root_graph 承载 autofuse 版本；SoBin 走 kAutofuse 通道
   │ 输出：1 个 om 文件
   │ rationale：复用现有 map 容器避免改 graph_metadef；用约定 key 区分用途

flow_closure_check：[C5] 输出的 om 文件就是 [L1] 的输入。
```

### 4.2 加载流程（ACL）

```
[L1] aclmdlLoadFromFile (is_new=false, 复用)
   │ 输入：om 文件
   │ 输出：触发 ModelHelper 反序列化
   ▼
[L2] 反序列化 GeRootModel (is_new=false, 复用 base/common/helper/model_helper.cc)
   │ 输入：om 字节流
   │ 处理：从 subgraph_instance_name_to_model_ 取出 "__fallback__"（兜底）与默认（autofuse 版本）；加载 kAutofuse SoBin
   │ 输出：两份 GeModel + 一组 SoBin
   │ 复用 + 扩展：现有 LoadOpSoBin 已识别 kAutofuse；新增"识别 guard so 子类"逻辑
   ▼
[L3] 构造两份 ModelV2Executor (is_new=true) ★ 本特性新增
   │ 输入：两份 GeModel
   │ 处理：分别为兜底版本与 autofuse 版本构造 ModelV2Executor
   │ 输出：fallback_executor + autofuse_executor
   │ rationale：兜底与 autofuse 是两条独立执行路径；最小改动方式
   ▼
[L4] 加载 guard so → dispatcher 查询表 (is_new=true) ★ 本特性新增
   │ 输入：guard so 集合
   │ 处理：复用 GuardCheckFuncCaller 加载机制（memfd_create + dlopen + dlsym）；按"挂在哪个 autofuse 节点"组织成 (autofuse_node_id → guard_func_list)
   │ 输出：DispatcherTable
   │ 复用：GuardCheckFuncCaller::LoadGuardCheckFunc @ guarded_execution_point.cc:60
   ▼
[L5] 注册子图 so 到 AscBackend kernel (is_new=false, 复用)
   │ 处理：autofuse_op_kernel.cc:57 现有 so handle 取用逻辑
   │ 输出：子图 so handle 集合

flow_closure_check：[L3]/[L4]/[L5] 的产物组合就是 [E1] 的初始状态。
```

### 4.3 执行流程（ACL Infer）

```
[E1] aclmdlExecute (is_new=false, 复用)
   │ 输入：用户输入 tensor
   ▼
[E2] 走 autofuse_executor (is_new=false, 复用 RT2.0)
   │ 输入：用户 tensor
   │ 处理：autofuse 路径正常 lowering 与 dispatch；遇到 autofuse 节点时进入 [E3]
   ▼
[E3] 节点级 guard match (is_new=true) ★ 本特性新增
   │ 触发：执行到一个 autofuse 节点
   │ 输入：节点的输入 tensor、DispatcherTable 中该节点对应的 guard_func_list
   │ 处理：按 guard_func_list 顺序逐个调 GuardCheckFunc(tensors, num, reason, ...)；命中即停止；全 miss 标记本次推理需切兜底
   │ 输出：(hit_subgraph_so_id) 或 (miss_signal)
   │ 复用：guarded_execution_point.cc:37-58 Match 实现
   ▼
[E4a] hit → 走对应子图 so (is_new=false, 复用)
   │ 处理：autofuse_op_kernel.cc:57 取 so handle 路径
   │ 输出：节点执行结果
   ▼
[E4b] miss_signal → 立即切兜底 (is_new=true) ★ 本特性新增 ★ C1 实现位置
   │ 触发：[E3] 输出 miss_signal
   │ 处理：放弃当前 autofuse_executor 的中间状态；切到 fallback_executor 整图重新执行
   │ 输出：兜底路径的推理结果
   │ rationale：C1 硬约束；用整图切换避免节点级保留两份状态的复杂性

flow_closure_check：用户输入 → [E1] → [E2] → [E3] → (E4a 或 E4b) → 用户拿到输出。无悬空节点。
```

**关于"miss 立即切兜底"的关键设计决定（与初稿不同）**：

初稿设计的是"OfflineDispatcher 在所有 guard 链遍历后再决定 hit/miss"——即一次性遍历整张图的所有 autofuse 节点的所有 guard。本设计改为**节点级 miss 即触发整图切换**，理由：
- 任何一个 autofuse 节点 miss = 它没有可执行版本（离线没有 JIT），必然要兜底
- 一旦决定要兜底，autofuse_executor 已经跑过的中间状态都要丢弃；越早切代价越小
- 简化逻辑：dispatcher 不需要跨节点协调

---

## 五、单点功能（从流程抽取）

> 每个功能项都标注 `derived_from_flow_nodes`（流程节点 id）与 `business_scope_ref`（in_scope 编号）。

### F1：ATC 编译期产出双路径 om

- **derived_from_flow_nodes**：C2、C3、C5
- **business_scope_ref**：in_scope #1 "ATC 单 om 自动包含两份执行能力"
- **purpose**：保证任意一次 ATC 调用都至少产出兜底路径；hint_shape 给出时额外产出 autofuse 路径
- **承载**：
  - `api/atc/main_impl.cc`（编译流程编排，调用顺序：先 C2 再 C3）
  - `compiler/graph/manager/graph_manager.cc:1587` `ConstructInputTensors`（C3 用 hint_shape 构造符号化输入）
  - `compiler/graph/optimize/autofuse/...`（ATC 上下文适配——**依赖外仓**）
- **被否决方向**：
  - "只产 autofuse 路径，hint_shape 不足时报错"——违反 C1
  - "兜底与 autofuse 走 dynamic_dims 共享一份模型"——动态分档与 autofuse 是正交机制，强行合并会破坏现有 dynamic_gear 行为

### F2：om 内承载兜底 + autofuse 双模型

- **derived_from_flow_nodes**：C5、L2
- **business_scope_ref**：in_scope #3 "1 个 om 文件"
- **purpose**：用一个 om 承载两份执行能力，对用户透明
- **承载**：
  - `base/common/model/ge_root_model.cc`：`subgraph_instance_name_to_model_["__fallback__"]` 承载兜底
  - `base/common/helper/model_helper.cc:589,1517`：save/load 路径处理两份子模型
  - **不修改 graph_metadef**（C5 硬约束）
- **被否决方向**：
  - "在 om 容器格式上新增一级 multi-model header"——会改 graph_metadef，违反约束
  - "两个 om 文件 + 一个清单文件"——违反"1 个 om"业务约束

### F3：guard so 进 om 并通过 SoBin 通道收发

- **derived_from_flow_nodes**：C4、C5、L2
- **business_scope_ref**：in_scope #1
- **purpose**：当前 guard so 只存活于内存，要让它跨进程跨设备
- **承载**：
  - 现有 `SoBinType::kAutofuse` 通道（@ `op_so_bin.h:30`）—— **不新增枚举值**
  - 区分子图 so vs guard so：用 so_name 命名约定（如 `<node>_guard.so` vs `<node>_subgraph.so`），不引入新元数据字段
  - `ge_root_model.cc:451-467` `CheckAndSetAutofuseSo` 收集逻辑扩展：同时扫描 `_guard_check_so_data` 属性来源
- **被否决方向**：
  - "在 OpSoBin 加 role 字段（guard / subgraph）"——会改 graph_metadef
  - "用 vendor 字段编码角色"——可行但更隐晦，命名约定更直接
  - "新增 SoBinType::kAutofuseGuard 枚举"——也会改 graph_metadef

### F4：ACL 加载期组织 DispatcherTable

- **derived_from_flow_nodes**：L4
- **business_scope_ref**：in_scope #2
- **purpose**：把 guard so 集合按 autofuse 节点组织起来，供执行期 O(1) 查找
- **承载**：
  - 新增 `runtime/v2/engine/aicore/autofuse_dispatcher/` 子模块
  - 复用 `GuardCheckFuncCaller::LoadGuardCheckFunc`（@ `guarded_execution_point.cc:60`）
- **被否决方向**：
  - "把 DispatcherTable 编进一个新生成的 dispatcher.so"（初稿方向 B）—— v1 不做，因为：
    1. 需要 autofuse 仓新增"决策树合并 codegen"能力，依赖更深
    2. 节点级查询表足够简单，没必要预编决策树
  - "在线 GuardCheckCache 直接搬过来"—— LRU + 动态淘汰逻辑离线场景用不上

### F5：执行期节点级 guard match + 整图 miss 切兜底（C1 实现位置）

- **derived_from_flow_nodes**：E3、E4b
- **business_scope_ref**：in_scope #2
- **purpose**：核心运行时行为
- **承载**：
  - `runtime/v2/engine/aicore/kernel/autofuse_op_kernel.cc:57` 扩展：调用 DispatcherTable.Match
  - 新增 `runtime/v2/executor/fallback_switch/`（或就近）：当任一 autofuse 节点全 miss 时，向上抛"切兜底"信号，由 RT2.0 ExecuteGraph 主循环切到 fallback_executor 重跑整图
  - 复用：`GuardCheckFuncCaller::Match`（@ `guarded_execution_point.cc:37`）—— **100% 复用，无需修改**
- **被否决方向**：
  - "节点级 miss → 仅本节点降级到原始算子序列"（OOS，v2 留题）—— 节点需同时保留两份执行形态，改造面太大
  - "全图所有 autofuse 节点都先 match 一遍再决定 hit/miss"（初稿方向）—— 单节点 miss 即必须兜底，没必要继续遍历
  - "miss 时阻塞当前推理报错"—— 违反 C1

### F6：arm cross-compile 退化为只产兜底

- **derived_from_flow_nodes**：C3（条件跳过）
- **business_scope_ref**：out_of_scope #1（明确的退化行为）
- **purpose**：让 arm 目标不阻塞整个特性
- **承载**：
  - `api/atc/main_impl.cc`：识别 `--host_env_cpu=arm`，置位 "skip_autofuse" 标记
  - C3 节点检查标记，跳过 autofuse 编译
- **被否决方向**：
  - "把 arm cross-compile 作为本特性的范围"——依赖外仓未就绪，会阻塞 MVP
  - "arm 目标 ATC 直接报错"—— 用户体验差，且兜底机制天然兼容跳过

---

## 六、关键决策记录

| 决策 | 选择 | 被否决方向 | 选择理由 |
|---|---|---|---|
| D1：hint_shape 语法 | **MVP 沿用现有点枚举** | 区间 `min~max@opt` | 区间依赖外仓符号化能力（B2）；点枚举 + C1 兜底已能 work；区间留 v1.1 |
| D2：dispatcher 形态 | **节点级查询表**（运行时小型 host 解释器） | 决策树编译成 dispatcher.so（初稿方向 B） | 实现复杂度低、依赖少；性能差距可忽略（节点 guard 数量通常 < 10） |
| D3：兜底承载 | **GeRootModel subgraph map + 约定 key** | 新增 GeRootModel 字段 / 在 om 容器加 multi-model header | 0 改 graph_metadef；复用现有 save/load 路径 |
| D4：guard so 与子图 so 区分 | **so_name 命名约定** | OpSoBin 加 role 字段 / 新增 SoBinType 枚举 / vendor 字段编码 | 0 改 graph_metadef；命名约定足以区分 |
| D5：miss 切换粒度 | **节点级 miss → 整图切兜底** | 节点级 miss → 仅本节点降级 / 全图先 match 再决定 | 节点级降级要求节点同时保留两份执行形态，改造面太大；早切代价小 |
| D6：MVP 是否做 `--max_om_size` | **不做** | 按 priority 裁剪 / 按区间大小裁剪 | priority 编译期不存在；hint_shape 范围已经是用户控制旋钮 |
| D7：MVP 是否做算子级 fallback | **不做** | 整图 fallback 与算子级 fallback 同时支持 | 算子级要求每个 autofuse 节点保留原始算子序列形态，complexity 远大于整图级 |

---

## 七、前置阻塞项（blocking_prerequisites）

> 这些问题不回答，详细设计无法收敛。必须在编码前对齐。

| 编号 | 阻塞问题 | 为什么阻塞 | 负责对齐 | 下一步动作 |
|---|---|---|---|---|
| **B1** | autofuse codegen 在 ATC 上下文（无 session、无 device stream、无 aclrtMalloc）能否跑通 | 整个 C3 节点能否落地；若不能，本特性 MVP 退化为"只产兜底 om"，等于本质上没做 autofuse 离线 | graph-autofusion 仓 owner | 启动 spike：找一个最简模型，在 ATC 路径下尝试调用 autofuse codegen，看最早卡在哪里 |
| **B2** | autofuse codegen 用 hint_shape 构造的符号化 GeTensor 作为输入时的行为 | C3 节点的输入构造方案直接由此决定；若 autofuse 内部强依赖真实 tensor 数据，符号化 tensor 必然失败 | graph-autofusion 仓 owner | 与 B1 同一次 spike 中验证 |
| **B3** | guard so 是否真的可以脱离 ComputeGraph 上下文独立加载（即落盘成文件后再 dlopen） | 当前在线场景 guard so 是 codegen 后直接 dlopen 在内存 buffer 上，没经过磁盘往返；离线场景必须能从 om 字节流 → memfd_create → dlopen | GE 侧自验 | 写一个最小 ST：autofuse 编译完成后落盘 guard so，再从文件加载 dlopen 验证 GuardCheckFunc 行为一致 |
| **B4** | `GeRootModel.subgraph_instance_name_to_model_` 的 save/load 路径是否真的支持任意 key（不依赖 instance_name 的特殊语义） | F2 承载方案的可行性 | GE 侧自验 | 读 `base/common/helper/model_helper.cc` 的 save/load 逻辑，确认 instance_name 没有被其它逻辑硬编码消费 |

**B1/B2 在 spike 完成前，本设计文档的 MVP 范围只能保证 "C2 兜底路径"** ——即用户至少能拿到一个跑得通的 om，但没有 autofuse 加速。

---

## 八、跨特性影响

按 `docs/guidelines/cross_feature_check.md` 五场景：

| 场景 | 适用 | 影响 | 处理 |
|---|---|---|---|
| 静态 shape | 适用 | 用户不传 hint_shape → C3 跳过 → om 只有兜底，与原行为一致 | ST：纯静态模型 ATC + ACL 加载回归 |
| 动态 shape | **核心场景** | F1-F5 全部命中 | UT + ST 全覆盖 |
| 动态 shape 静态子图（图拆分） | 适用 | autofuse 路径与现有图拆分共存；兜底路径走原图拆分逻辑 | ST：含图拆分点的模型 |
| 离线场景（atc 编译） | **核心场景** | F1-F6 全部 | UT + ST 全覆盖 |
| 在线场景（session） | **不适用** | F1-F6 不触达 Session 路径；在线 GuardCheckCache 行为不变 | ST：Session autofuse 行为回归 |

**额外回归点**：

| 特性 | 回归点 | 处理 |
|---|---|---|
| external_weight / FileConstant | autofuse 子图 so 与外置权重加载顺序 | ST |
| model_cache | hint_shape 进入 cache key | UT |
| dump | 命中 autofuse vs 命中兜底的 dump 标识 | ST + dump 数据校验 |
| profiling | host 侧 guard match 开销可见 | msprof 打点 |
| dynamic_gear | `--input_hint_shape` 与 `--dynamic_dims` 互斥 | ATC fail-fast |
| memory_conflict | 双 ModelV2Executor 加载内存峰值 ≈ 2× 单模型 | 性能 ST 数据采集 |

---

## 九、测试设计

**ST 入口**：`tests/ge/st/testcase/test_autofuse_offline.cc`（已存在；`CheckLoadAutofuseSo` 当前被注释，本特性打开）

**用例清单**：

| 编号 | 类别 | 用例 | 期望 |
|---|---|---|---|
| ST-1 | 功能 | 含一个 autofuse 节点的小模型 + hint_shape 命中 | 走 autofuse 路径，结果正确 |
| ST-2 | 功能 | 同 ST-1，输入 shape 不在 hint_shape 内 | 切兜底，**不报错**，结果与原模型一致 |
| ST-3 | 兼容 | 不传 hint_shape | om 只含兜底，加载执行正常 |
| ST-4 | 兼容 | 旧 om（无 kAutofuse SoBin） | ACL 正常加载执行 |
| ST-5 | 退化 | `--host_env_cpu=arm` | om 只含兜底，autofuse 路径自动跳过 |
| ST-6 | 跨特性 | external_weight + autofuse 组合 | 正常 |
| ST-7 | 跨特性 | autofuse + 图拆分 | 正常 |
| ST-8 | 回归 | Session 场景 autofuse | 行为不变 |
| UT-1 | DispatcherTable 加载 / 查询 | | |
| UT-2 | GeRootModel save/load `__fallback__` key | | |
| UT-3 | F3 命名约定区分 guard so vs 子图 so | | |

---

## 十、风险管控

| 编号 | 风险 | 概率 | 影响 | 缓解 | 兜底 |
|---|---|---|---|---|---|
| R1 | B1（autofuse ATC 上下文不支持） | High | High | 提前 spike；MVP 退化为只产兜底 om | 用户拿到的 om 与原行为一致 |
| R2 | 整图切兜底时机选择错误（中间状态污染） | Medium | High | E4b 必须丢弃 autofuse_executor 中间状态后再切；ST 覆盖 | dump 双路径数值对比 |
| R3 | 双 ModelV2Executor 加载内存翻倍 | High | Medium | 文档说明；端侧场景给出 hint_shape 范围建议 | 用户缩小 hint_shape |
| R4 | guard so 落盘 dlopen 行为不一致（B3 风险） | Medium | High | 优先 spike B3 | 改回内存 dlopen + om 容器内联存储字节流 |
| R5 | graph_metadef/ 未授权改动 | Low | High | 命名约定 + 复用现有字段；ge-code-reviewer 强制核对 | 走 graph_metadef.md 评审 |
| R6 | 编码红线违反 | Low | High | ge-code-reviewer | PR 整改 |

---

## 十一、验收标准

- ST-1 ~ ST-8 全部通过
- C1 验证：所有 ST 用例运行期间 0 次 return error 到用户层
- 旧 om 100% 加载兼容
- 旧 ATC 脚本（不传 hint_shape）100% 兼容
- graph_metadef/ 无未授权改动
- 编码红线无违反

---

## 十二、实施路线

| Phase | 范围 | 退出 |
|---|---|---|
| **B1-B4 spike** | 阻塞项确认 | 与外仓对齐结论 |
| **MVP（受 B1 结论影响）** | F1(C2 部分) + F2 + ST-3/4/5 | 用户至少能拿到兜底 om |
| **Phase 1（B1 通过后）** | F1(C3) + F3 + F4 + F5 + ST 全集 | 完整功能上线 |
| **v1.1** | 区间 hint_shape（D1 升级） | autofuse 后端支持区间符号化后 |
| **Phase 2** | 算子级 fallback（D7 升级） | 独立排期 |

---

## 设计文档检查结果

- [x] 需求分析层级校验：requirement_analysis.business_scope 未混入 Pass / IR / SoBin / stream / engine / dispatcher 等内部术语
- [x] 扩展特性现状机制：已在 §2 完整走读 autofuse 在线场景三阶段机制
- [x] 流程优先校验：§4 三段流程已闭环，§5 所有 functional_points 反向追溯到流程节点与 in_scope
- [x] 关键决策记录：§6 七条关键决策，每条均含被否决方向与理由
- [x] 前置阻塞项：§7 显式列出 B1-B4，未与 open_questions 混淆
- [x] 跨特性交叉影响：§8 按 cross_feature_check.md 五场景逐项分析
- [x] graph_metadef/ 改动：无（D3 / D4 通过命名约定与复用现有字段实现）
- [x] 下游串接：本特性 ATC 不新增对外选项，无需 api-doc-generator
