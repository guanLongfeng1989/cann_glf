# autofuse so 打包路径 bugfix RFC

> 本文档专门梳理 autofuse so 在两条独立路径上的现存缺陷及修复方案。
> 服务对象：`autofuse离线推理设计方案_v2.md`（v2 设计文档把这两个缺陷作为前置依赖项，详细方案对比放本文档）。
>
> **本 RFC 是独立 bugfix 工作**，可以在 v2 主特性立项前先行修复。两个缺陷彼此独立，可拆为两个 PR。

---

## 范围

已识别两个独立缺陷：
- **缺陷 1**：关闭动态 shape 多流时，加载期 unfold 漏继承根图 `bin_file_buffer` ExtAttr → `CreateSoPathHolder` 报错
- **缺陷 2**：IR 构图 + `aclgrphSaveModel` 路径下，`SaveAutofuseSoBin` 因 `bin_file_buffer` ExtAttr 存在而早退 → autofuse so 段不进 om

两者都使 autofuse 离线推理在主流场景下不可用，是 v2 特性的 **前置依赖（C8 / C9 / B5 / B6）**。

---

## 缺陷 1：unfold 期 `bin_file_buffer` 漏继承

### 问题描述

**现状机制（autofuse so 进 om → 落盘 → 加载）**：

| 阶段 | 关键位置 | 做什么 |
|---|---|---|
| ATC 编译期 | `base/common/model/ge_root_model.cc:451-467` `CheckAndSetAutofuseSo` | 遍历根图节点，读节点 `bin_file_path` 属性收集 autofuse so 字节，打 `SoBinType::kAutofuse` 标，进 om SoBin 段 |
| ACL 加载期 | `base/common/helper/model_helper.cc:1517-1526` | 反序列化 SoBin，把 `<vendor/soname → OpSoBinPtr>` map 通过 `SetExtAttr("bin_file_buffer")` 挂到**根图 ExtAttr** |
| RT2.0 OnInitRoot | `runtime/v2/engine/aicore/converter/autofuse_node_converter.cc:86,125` `CreateSoPathHolder` | 读节点 `bin_file_path` 属性 → 查根图 `bin_file_buffer` ExtAttr → `SaveBinToFile` 落盘到 so 路径 |

**unfold 时机与触发开关**（`compiler/graph/manager/graph_manager.cc:1245-1288` `GraphManager::UnfoldDynamicShapeGraph`）：

```cpp
// 临时方案：动态shape多实例并行, 则需要在编译阶段做图展开。
// 原因是：多实例并行时，第一个实例在加载时会改原图，进而导致第二个实例拿到的原图有问题。
// 正式方案需要实现原图进入rt2加载时只读、图展开默认前移
if (!(StreamUtils::EnableDynamicShapeMultiStream() || (max_parallel_num > 1))) {
  return SUCCESS;  // 默认情况下编译期跳过 unfold，留到 RT2.0 加载期
}
```

| 开关状态 | unfold 时机 | `bin_file_buffer` 路径 | 结果 |
|---|---|---|---|
| **默认**（多流关 + `max_parallel_num ≤ 1`）| 编译期跳过 → RT2.0 加载期 unfold | 加载期先 `SetExtAttr` 到原 root_graph → unfold 产新 `merged_graph` → `CreateSoPathHolder` 在 merged_graph 查不到 ExtAttr | **报错** |
| 多流开 / 多实例并行 | 编译期 unfold | 编译期 unfold 产 merged_graph → om 直接写 merged_graph → 加载期 `SetExtAttr` 挂到 merged_graph 上 | 正常 |

**漏继承根因**：`base/graph/unfold/graph_unfolder.cc:187-191` `UnfoldSubgraphs` 调 `ge::GraphUtils::InheritOriginalAttr(origin_sub_graph, merged_graph)`；该函数 `graph_metadef/graph/utils/graph_utils.cc:4073-4081` 只拷贝 `GetAllAttrs()` 返回的常规 proto attr，**不拷 `ext_attrs_`**（`inc/graph_metadef/graph/detail/attributes_holder.h:258`）。`bin_file_buffer` 走 `SetExtAttr/GetExtAttr`，恰好落在漏拷范围。

**报错点**：`runtime/v2/engine/aicore/converter/autofuse_node_converter.cc:105`

```cpp
GELOGE(ge::FAILED, "Not exist autofuse so in bin_file_buffer, key:%s.", so_path.c_str());
```

**影响面**：所有「关闭动态 shape 多流 + 含 autofuse 节点」的离线推理场景全部失败。这是 autofuse 离线特性能 work 的基础前提。

### 修复方案

#### 方案 A — unfold 时显式拷贝 `bin_file_buffer` ExtAttr（**推荐**）

在 `GraphUnfolder::UnfoldSubgraphs` 完成 merged_graph 构造、`InheritOriginalAttr` 调用之后，显式从原 root_graph 取 `bin_file_buffer` ExtAttr 写到 merged_graph 上。

**改动点**：
- `base/graph/unfold/graph_unfolder.cc`：unfold 主流程内紧邻 `InheritOriginalAttr` 处增加 `bin_file_buffer` 显式拷贝
- 配套 UT：构造含 autofuse so 的根图 → 触发 unfold → 断言 merged_graph 的 `bin_file_buffer` ExtAttr 非空且内容一致

**优点**：
- 改动局部、风险可控；只动 `base/graph/unfold/`，**不动 `inc/graph_metadef/`**（严格遵守 v2 C5 约束）
- 对其它 ExtAttr 语义无侵入：不存在「过度继承导致未预期 ExtAttr 被拷贝」的风险
- 与 v2 主线工作量解耦，1-2 个 UT 即可验证

**缺点**：
- 治标不治本：将来若有其它 ExtAttr（如新的元数据通道）需要跨 unfold 继承，仍要逐个补显式拷贝
- 与代码注释明确指向的「正式方案」长期方向不一致

**实施工作量**：小（单点修改 + 1-2 UT + 1 ST 回归）

#### 方案 B — unfold 默认前移到编译期（**长期方向**）

直接去掉 `UnfoldDynamicShapeGraph` 中的临时开关，让所有动态 shape 图在编译期完成 unfold；om 落地形态统一为 merged_graph；RT2.0 加载期不再 unfold。与代码注释「正式方案需要实现原图进入 rt2 加载时只读、图展开默认前移」对齐。

**改动点**：
- `compiler/graph/manager/graph_manager.cc:1251` 去掉临时分支
- 加载期 unfold 调用链整体下线（RT2.0 / hybrid 路径）
- om 兼容性策略评估：旧 om（含未 unfold 子图层级）的加载语义
- dump / profiling / 子图调度等依赖原图层级的特性逐项回归

**优点**：
- 根因消除：merged_graph 在 ATC 期成型，加载期 `bin_file_buffer` 直接挂在 merged_graph，**不存在跨 unfold 拷贝问题**
- 一次性消除所有「加载期 unfold 漏拷 ExtAttr」类隐患（不限 `bin_file_buffer`）
- 同时对齐「原图 rt2 只读」的长期目标

**缺点**：
- 改动面大：所有原本依赖「加载期 unfold」的路径都要回归
- om 内容形态变化，旧消费者若假设「om 内根图含子图层级」可能受影响
- 与 v2 主线（autofuse 离线 dispatcher / 切兜底）平行但独立；范围超出 v2 MVP

**实施工作量**：中-大（unfold 调用链下线 + 老路径回归 + 兼容性评估）

### 决策

- **本 RFC 采用方案 A**：风险可控、与 v2 主线解耦、与 C5 约束相容
- **方案 B 列为长期方向、本 RFC 不承担**：建议由「原图 rt2 只读」专项独立排期；本文档仅记录方向不实施

### DT

| 类别 | 用例 |
|---|---|
| UT | 构造含 autofuse so 的根图触发 unfold，断言 merged_graph 的 `bin_file_buffer` ExtAttr 完整 |
| ST | 关闭动态 shape 多流场景下 autofuse so 端到端落盘，`CreateSoPathHolder` 不报 `Not exist autofuse so in bin_file_buffer` |

### 验收

- 默认开关（多流关 + `max_parallel_num ≤ 1`）下 autofuse so 落盘正常
- 多流开 / 多实例并行场景行为不变（已 work 路径不回归）

---

## 缺陷 2：IR 构图 `SaveModel` 路径下 autofuse so 丢失

### 问题描述

**触发场景**：用户使用 IR 构图能力，先 `aclgrphBuildModel(graph, options, model)` 得到内存 `ModelBufferData`，再 `aclgrphSaveModel(output_file, model)` 把 om 写到磁盘。等价的 repack 路径还包括 `aclgrphBundleSaveModel`。

**调用链**（`compiler/api/aclgrph/ge_ir_build.cc:1523-1548` `aclgrphSaveModelImpl`）：

```
aclgrphSaveModelImpl
  ├─ model_helper.SetRepackSoFlag(true)
  ├─ model_helper.LoadRootModel(model_data)
  │   └─ GenerateGeRootModel @ base/common/helper/model_helper.cc:1327
  │       └─ LoadOpSoBin  @ base/common/helper/model_helper.cc:1500
  │           ├─ ge_root_model->LoadSoBinData(...)            // 字节进 GeRootModel::op_so_store_
  │           └─ root_graph->SetExtAttr("bin_file_buffer", map)   ★ 此处打 ExtAttr
  └─ model_helper.PackSoToModelData(...)
      └─ SaveToOmRootModel → SaveSoStoreModelPartitionInfo  @ base/common/helper/model_helper.cc:610
          ├─ SaveAutofuseSoBin  @ base/common/helper/model_helper.cc:580
          │   ├─ 看到 root_graph->GetExtAttr("bin_file_buffer") != nullptr
          │   │   → "No need to save autofuse so to om" → return SUCCESS  ★★ BUG
          └─ ModelHelper::op_so_store_.Build()  // 此 store ≠ GeRootModel::op_so_store_,空的
              → 写出的 om SoBin 段不含 autofuse 子段
```

**根因**：`ModelHelper::op_so_store_`（`inc/framework/common/helper/model_helper.h:187`）和 `GeRootModel::op_so_store_`（`base/common/model/ge_root_model.cc:197-210`）是**两个独立对象**。`LoadOpSoBin` 阶段把字节加进 GeRootModel 的 store 并复制成 map 写到根图 ExtAttr；`SaveAutofuseSoBin` 看到 ExtAttr 就早退、不调 `LoadAndStoreOppSo` 把数据填进 ModelHelper 的 store；最终 `op_so_store_.Build()` @ `base/common/helper/model_helper.cc:621` 用的是 ModelHelper 自己的空 store。

**原意推测**：早退分支注释 `"No need to save autofuse so to om, since bin_file_buffer already exists"`（`model_helper.cc:586`）暗示作者**误以为**「ExtAttr 存在 ⇒ so 已在 om 里 / 已在 op_so_store_ 里」；但 ExtAttr 与 ModelHelper::op_so_store_ 状态**无任何因果关系**。在线 Session 路径不走 SaveAutofuseSoBin，「避免重复打包」一说在线场景上其实不成立；命中早退的恰是 IR 构图 + SaveModel 的 repack 路径，导致 autofuse so 丢失。

### 关键证据

- `compiler/api/aclgrph/ge_ir_build.cc:1542-1545` `aclgrphSaveModelImpl`：`SetRepackSoFlag(true)` → `LoadRootModel(model_data)` → `PackSoToModelData(...)`
- `compiler/api/aclgrph/ge_ir_build.cc:1596-1607` `aclgrphBundleSaveModelImpl`：相同 repack 模式
- `base/common/helper/model_helper.cc:1500-1538` `LoadOpSoBin`：load 后调 `SetExtAttr("bin_file_buffer", ...)`
- `base/common/helper/model_helper.cc:580-595` `SaveAutofuseSoBin`：早退分支
- `base/common/helper/model_helper.cc:610-621` `SaveSoStoreModelPartitionInfo` + `op_so_store_.Build()`：用 ModelHelper 自己的 store
- `inc/framework/common/helper/model_helper.h:187`、`base/common/model/ge_root_model.cc:197-210`：两个 `op_so_store_` 独立对象

### 影响范围

| 触发路径 | `bin_file_buffer` ExtAttr 是否被设 | `SaveAutofuseSoBin` 行为 | autofuse so 是否丢 |
|---|---|---|---|
| ATC 一站式（不走 LoadRootModel）| 否 | 走 `LoadAndStoreOppSo` 正常打包 | 不丢 |
| IR 构图 + `aclgrphSaveModel` | **是**（LoadRootModel + SetRepackSoFlag）| 早退 | **丢** |
| `aclgrphBundleSaveModel` repack | 是 | 早退 | **丢** |

### 修复方案

> **关于"为什么 MVP 不直接做方案 E（结构重构）"**：方案 E 涉及 `ModelHelper::op_so_store_` 与 `GeRootModel::op_so_store_` 合并，影响所有 SoBinType（含 autofuse、空间注册、OpMasterDevice、CustomOp）的 Save/Load/Repack 三条路径，回归面广，建议由独立专项承接。本 RFC 走方案 C 作为局部修复。

#### 方案 C — SaveAutofuseSoBin 改为从 ExtAttr 读取并填充（**推荐**）

去掉「`bin_file_buffer != nullptr` ⇒ return」的早退分支；改为：

- 若 ExtAttr `bin_file_buffer` 存在：遍历 map 取 `OpSoBinPtr`，依次写入 `ModelHelper::op_so_store_`（复用现有 `op_so_store_.AddSoBin` 或等价接口，对齐 `LoadAndStoreOppSo` 的 store-add 语义）
- 若 ExtAttr 不存在：维持原有 `LoadAndStoreOppSo` 路径

**优点**：
- 严格解决「repack 路径 autofuse so 丢失」根因；不依赖路径标志（如 `is_repack_so_`）
- 不破坏 ATC 一站式路径（ExtAttr 不存在 → 走原 LoadAndStoreOppSo）
- 改动局部：只动 `SaveAutofuseSoBin` 一个函数；新增 UT 覆盖 ExtAttr → op_so_store_ 填充正确性

**缺点**：
- `ModelHelper::op_so_store_` 与 `GeRootModel::op_so_store_` 仍是两个对象，问题表面化解决但结构性二元体保留
- 若将来出现新的 SoBinType 类似走 ExtAttr 缓存的，需要在对应 Save 函数都补一遍

**实施工作量**：小（单函数修改 + 1-2 UT + 1 ST 覆盖 IR 构图 + SaveModel 端到端）

#### 方案 D — 按 repack 标志区分，从 GeRootModel store 迁移到 ModelHelper store

在 `SaveAutofuseSoBin` 内（或 `SaveSoStoreModelPartitionInfo` 入口）判定 `is_repack_so_`：若为 true，从 `ge_root_model->GetAllSoBin()` 拉所有 `SoBinType::kAutofuse` 项写进 `ModelHelper::op_so_store_`；其它路径走原逻辑。

**优点**：
- 与 repack 语义对齐，意图清晰
- 不依赖 ExtAttr，对将来 ExtAttr 缓存策略变化不敏感

**缺点**：
- 引入新的路径分支判断，增加心智负担；如果将来还有其它非 repack 的「先 Load 再 Save」组合，需要继续打补丁
- 同样未消解两个 op_so_store_ 的结构性问题
- `is_repack_so_` 与 ExtAttr 的设值不是严格 1:1 对应，分支条件容易跑偏

**实施工作量**：小（与方案 C 相当）

#### 方案 E — 统一 `op_so_store_`（结构重构，长期方向）

把 `ModelHelper::op_so_store_` 与 `GeRootModel::op_so_store_` 合并为单一对象，由 GeRootModel 持有、ModelHelper 引用使用。Save 路径直接基于 GeRootModel 的 store 序列化，从源头杜绝「两个 store 状态不一致」类问题。

**优点**：
- 根因消除：所有 SoBin 类型（含 autofuse、空间注册、OpMasterDevice、CustomOp）的 repack 一致性都得到保证
- 与「`bin_file_buffer` ExtAttr 是 GeRootModel store 的视图」的语义自洽
- 长远降低维护成本

**缺点**：
- 改动面大：`ModelHelper::op_so_store_` 当前的 Save 路径、Load 路径、Repack 路径都要联动调整
- 影响多个 SoBinType 的所有调用方，回归面广
- 与 v2 主线（autofuse 离线 dispatcher / 切兜底）平行；建议由独立专项承接

**实施工作量**：大（结构重构 + 全 SoBinType 路径回归）

### 决策

- **本 RFC 采用方案 C**：单函数局部改、覆盖 IR 构图与 BundleSaveModel 两条 repack 路径，无新增分支判定
- **方案 D 不采用**：相对方案 C 没有结构优势，反而引入 `is_repack_so_` 隐式耦合
- **方案 E 列为长期方向、本 RFC 不承担**：建议由「op_so_store 结构统一」专项承接

### DT

| 类别 | 用例 |
|---|---|
| UT | 构造 LoadOpSoBin 之后状态调用 `SaveAutofuseSoBin`，断言 `op_so_store_` 含 autofuse SoBin 项 |
| ST | IR 构图端到端：`aclgrphBuildModel` → `aclgrphSaveModel`，反序列化校验 om SoBin 段含 autofuse 子段，可加载执行 |
| ST | `aclgrphBundleSaveModel` repack 路径同语义 |

### 验收

- IR 构图 + `aclgrphSaveModel`（及 `aclgrphBundleSaveModel`）路径下，重打包的 om 与一站式 ATC 路径产物在 SoBin 段（含 autofuse 子段）结构等价，可加载执行

---

## 与 v2 设计文档的对接

| v2 文档位置 | 引用关系 |
|---|---|
| `设计约束` C8 | 缺陷 1 / 方案 A 落地保证（详细见本 RFC「缺陷 1」段） |
| `设计约束` C9 | 缺陷 2 / 方案 C 落地保证（详细见本 RFC「缺陷 2」段） |
| `假设和依赖关系` B5 | 缺陷 1 方案 A 实施 owner / 时间表对齐 |
| `假设和依赖关系` B6 | 缺陷 2 方案 C 实施 owner / 时间表对齐 |
| `特性 1 - 软件设计 - F0.3` | guard so 与子图 so 在加载期均依赖 `bin_file_buffer` ExtAttr；本 RFC 缺陷 1 修复覆盖加载侧；本 RFC 缺陷 2 修复覆盖 repack 落盘侧 |
| `DT 设计` 前置修复用例 | 缺陷 1 / 2 UT + ST 各 2-3 例 |
| `验收标准` 前置修复落地 | 见本 RFC 各缺陷的「验收」段 |

---

## 实施次序建议

1. 缺陷 1 与缺陷 2 **彼此独立**，可拆为两个 PR 并行；
2. 两个修复都不依赖 v2 主特性立项，可以**先于 v2 主特性合入**；
3. 合入后即可解锁 v2 主特性 P0 阶段的 F0.2 / F0.3 / F0.4 实施工作。
