# autofuse 支持离线推理 — 设计方案

> 产出方式：`ge-requirement-design` skill 三段式（需求分析 → 竞品调研 → 实现设计）
> 关联资料：`docs/af_offline/autofuse支持离线推理需求`、`docs/af_offline/autofuse离线推理设计方案_初稿.md`
> 关联记忆：`project_af_offline_design_constraints`、`project_ge_runtime_unified_rt2`

---

# 简介

## 目的

本文档面向 GE 编译器、Runtime、autofuse、ATC/ACL 接口、测试开发同学，描述 **autofuse 从在线（session）场景扩展到离线（atc + acl）场景** 的需求与设计，作为评审、编码、UT/ST 开发和验收的依据。

## 范围

**包括**：
- ATC 期 autofuse 编译产物（guard so + 子图 so）入 om 的物理结构
- ACL 加载/执行期的 OfflineDispatcher（新增 RT2.0 组件）
- 新增 ATC 选项：`--max_om_size`；扩展 `--input_hint_shape` 区间语法
- 全 miss 兜底（C1）、om 大小裁剪（C3）的实现机制
- 跨特性影响分析、五类风险、UT/ST 设计

**不包括**：
- autofuse 自身 codegen 后端实现（属于 `graph-autofusion/` 仓）
- arm 目标交叉编译能力（C2 遗留，Phase 1 不实现）
- Phase 2 节点级 fallback 与 dispatcher.so 决策树固化（独立排期）

---

# 总体概述

## 软件概述

### 项目介绍

autofuse 当前仅支持 session（在线）场景：模型编译期通过 session 接口传入 tensor shape 做符号泛化，运行时遇二三类算子打断符号推导时使用基于 guard 机制的断图调度。

本项目把 autofuse 扩展到 **atc + acl（离线）场景**，最终产物保持 **1 个 om**。需求来源：`docs/af_offline/autofuse支持离线推理需求`；对标对象由需求文档明确：autofuse 本身对标 PyTorch Inductor，GE 离线场景对标 AOT Inductor (AOTI) + TensorRT。

### 产品环境介绍

本特性是 GE 编译器与 Runtime 的组合特性，外部依赖：

- **graph-autofusion 仓**（`/home/hugo/code/graph-autofusion/`）：提供 autofuse codegen 后端，本仓通过 `compiler/graph/optimize/autofuse/` 调用
- **ATC 工具链**：本仓 `api/atc/` 入口，扩展命令行选项
- **ACL Runtime**：本仓 `runtime/v2/`，新增 `offline_dispatcher` 子模块
- **om 容器**：本仓 `base/common/model/`、`base/common/helper/`，扩展 SoBin 元数据承载

**目标硬件**：Atlas A3 训练系列产品 / Atlas A3 推理系列产品 / Atlas A2 训练系列产品 / Atlas A2 推理系列产品

## 软件功能

| 功能 | 简述 |
|------|------|
| F1 — 区间 hint_shape 语法 | 扩展 `--input_hint_shape` 支持 `B:1~16@4` 三元区间（借鉴 TRT min/opt/max），向后兼容旧点枚举语法 |
| F2 — ATC 期产物物理结构 | om 内并存 [兜底子模型] + [autofuse guard so 链 + 子图 so + dispatcher 元数据] |
| F3 — om 大小可配上限 | 新增 `--max_om_size` 选项；超限按 `GuardedExecutionPoint::priority_` 裁剪 autofuse SoBin，兜底子模型不可裁剪 |
| F4 — OfflineDispatcher 路由 | ACL 加载期注册 guard 链；执行期按 priority 顺序遍历 guard，命中跳子图、全 miss 切兜底子模型整图执行 |
| F5 — 兜底强制（C1） | 区间外 shape 必须能跑通；OfflineDispatcher 全 miss 路径禁止 return error |

## 设计约束

| 编号 | 约束 | 来源 |
|------|------|------|
| **C1** | guard miss 必须 fallback 到兜底子模型整图执行，**不允许报错** | `project_af_offline_design_constraints` |
| **C2** | autofuse codegen 的 arm 交叉编译能力 **TBD**（遗留问题，Phase 1 不实现） | `project_af_offline_design_constraints` |
| **C3** | om 体积可配置上限（`--max_om_size`） | `project_af_offline_design_constraints` |
| **C4** | **GE 执行链路统一走 RT2.0**；autofuse 子图与兜底子模型均在 RT2.0 / ModelV2Executor / Hybrid 路径上执行，不接触 `runtime/v1/` | `project_ge_runtime_unified_rt2` |
| **C5** | `inc/graph_metadef/` 不做未授权改动；SoBin 元数据扩展走 `OpSoStoreUtils` 的 vendor 字段编码 | AGENTS.md |
| **C6** | 旧 om（无 `kAutofuse` SoBin）100% 向后兼容；旧 ATC 脚本（点枚举 hint_shape）100% 兼容 | AGENTS.md 兼容性检查 |
| **C7** | 离线场景禁止运行时编译；所有可能用到的子图必须 ATC 期编完入 om | 离线场景固有约束 |

## 假设和依赖关系

| 依赖 | 状态 |
|------|------|
| autofuse 在 ATC 上下文（无 session、无 device stream）能跑通 | **待确认** — 需与 graph-autofusion 仓 owner 对齐 |
| `GuardedExecutionPoint` / `GuardCheckFuncCaller::Match` 已在线场景验证；离线场景可剥离 `aclrtStream` / `session_id` / `gert::Tensor` 上下文 | 已存在，需剥离 |
| `om` 容器（`GeRootModel` + `ModelHelper` Save/Load）支持多 SoBin + 双模型 | **待落地阶段勘察**（复用 `subgraph_instance_name_to_model_` vs 新增字段） |
| 兜底子模型编译路径成熟稳定 | 已存在 |
| `kAutofuse` SoBin 通道（save/load 链路） | 已就绪（见关键文件索引） |

---

# 特性 1：autofuse 离线推理 — 需求分析与设计

## 整体介绍

本特性核心思路：

```
ATC 期：
  ├─ 编兜底子模型（关闭 autofuse，覆盖所有 shape 整图能跑）  ←── C1 兜底底座
  └─ 跑 autofuse 编译（区间 hint_shape 驱动符号化）
       ├─ 区间内每个 GuardedExecutionPoint 编一份 (guard so + 子图 so)
       └─ 全部 so 通过 bin_file_path 属性挂到节点，CheckAndSetAutofuseSo 自动收集为 kAutofuse SoBin
  ├─ SaveToOm：校验 --max_om_size，超限按 priority 裁剪 autofuse SoBin
  └─ 产物：1 个 om

ACL 期（全程 RT2.0）：
  ├─ Load：识别 kAutofuse SoBin，注册到 OfflineDispatcher；初始化兜底 + autofuse 双 ModelV2Executor
  └─ Execute：OfflineDispatcher 按 priority 顺序遍历 guard 链
       ├─ 命中 → 跳到对应子图 so 执行（复用 autofuse_op_kernel 取 so handle 路径）
       └─ 全 miss → 切兜底子模型整图执行  ←── C1 实现位置
```

## 功能需求

### F1 — 区间 hint_shape 语法

1. **介绍**：扩展 `--input_hint_shape` 命令行参数，支持 `min~max@opt` 三元区间表达。1 个区间产 1 套 (guard so + 子图 so)，覆盖区间内所有合法 shape；N 个枚举点可合并为 O(1) 区间，显著减少 om 内 so 数量。

2. **输入**：
   - 来源：ATC 命令行参数 `--input_hint_shape`
   - 语法：`<input_name>:<dim_spec>[,<dim_spec>]*`
     - 旧点枚举（兼容）：`B:1,4,8,16`
     - 新区间三元：`B:1~16@4`（min=1, max=16, opt=4）
     - opt 缺省：`B:1~16` 等价于 `B:1~16@8`（opt = (1+16)/2 取整）
     - 混合：`B:1,4~16@8`（允许同维点和区间混用，需 fail-fast 校验语义冲突）
   - 度量单位：维度大小（整数）
   - 有效范围：`min ≥ 1`，`min ≤ opt ≤ max`，非法则 ATC 直接报错退出

3. **处理**：
   - A. 输入有效性：fail-fast 校验 `min > 0` / `min ≤ max` / `min ≤ opt ≤ max`
   - B. 操作次序：在 `api/atc/main_impl.cc:177,1892` 选项解析阶段调用新增 `HintShapeParser`；解析结果传到 `compiler/graph/manager/graph_manager.cc:1587` `ConstructInputTensors`
   - C. 异常：语法非法立即报错，提示行号与字符位置；与 `dynamic_dims` 同时指定时 fail-fast
   - D. 转换方法：解析后产出 `std::vector<HintShapeSpec>`，每个 `HintShapeSpec` 含 `{name, dim_specs: [{min, opt, max} 或 {point}]}`；`ConstructInputTensors` 据此为 autofuse 构造符号化 `GeTensor`
   - E. 输出有效性：解析器单测覆盖

4. **输出**：
   - 输出去向：传入 `compiler/graph/optimize/autofuse/` 驱动符号泛化；不直接产生用户可见输出
   - 错误消息：`[ATC ERROR] --input_hint_shape: invalid syntax at '<token>': expected min~max@opt or min,opt,max`

### F2 — ATC 期产物物理结构

1. **介绍**：om 物理结构内并存两类模型对象：
   ```
   om = [必须保留]
          └─ 兜底子模型（按现有 GE 流程编，autofuse 关闭，覆盖所有合法 shape）
      + [按 priority 可裁剪 — 受 --max_om_size 控制]
          ├─ autofuse guard so 链（每个 GuardedExecutionPoint 一份）
          ├─ autofuse 子图 so（每个 GEP 对应一份）
          └─ dispatcher 元数据（guard 顺序、priority、GEP id、全 miss → 兜底的路由表）
   ```

2. **输入**：兜底子模型 IR + autofuse 优化版 IR + autofuse 落盘的 so 文件
3. **处理**：
   - `GeRootModel` 承载双模型（落地阶段勘察 `subgraph_instance_name_to_model_` 复用 vs 新增字段）
   - `CheckAndSetAutofuseSo`（`base/common/model/ge_root_model.cc:451`）扩展：收集节点 `bin_file_path` 属性时附带 priority 与 GEP id 元数据
   - SoBin 元数据扩展走 `OpSoStoreUtils` 的 vendor 字段编码，**不修改** `inc/graph_metadef/graph/op_so_bin.h`（C5）
4. **输出**：标准 om 文件，新增 SoBin 元数据字段；旧 om reader 不感知（向后兼容）

### F3 — om 大小可配上限

1. **介绍**：新增 `--max_om_size` ATC 选项，单位 MB；SaveToOm 链路上校验总体积，超限按 `GuardedExecutionPoint::priority_` 从低到高裁剪 autofuse SoBin。
2. **输入**：`--max_om_size <int>`，默认值待产品确认（候选：不限 / 256 / 512）
3. **处理**：
   - A. 估算 om 总大小（兜底 om + 所有 autofuse SoBin）
   - B. 若超限，按 `priority` 升序丢弃 `(guard so + 子图 so)` 对，同步移除对应 dispatcher 元数据
   - C. 重复直到满足上限或无可裁剪
   - D. 兜底子模型占用大小 **不可裁剪**
   - E. 仍超限 → SaveToOm 报错并提示用户调整 hint_shape 区间或加大 `--max_om_size`
4. **输出**：裁剪后的 om；日志记录被丢弃的 GEP id 与原因

### F4 — OfflineDispatcher 路由

1. **介绍**：ACL 加载/执行期的 RT2.0 内新增组件，负责 guard 链遍历与命中/兜底切换。
2. **输入**：
   - Load 期：`kAutofuse` SoBin 集合（含 guard so、子图 so、priority、GEP id 元数据）+ 兜底子模型 ModelV2Executor
   - Execute 期：用户输入 Tensor（`std::vector<GeTensor>`）
3. **处理**：
   - A. Load：按 GEP id 配对 guard so 与子图 so，按 priority 升序注册到 dispatcher
   - B. Execute：按注册顺序遍历 guard 链，调用 `GuardCheckFuncCaller::Match`（复用 `api/session/jit_execution/exe_points/guarded_execution_point.h:27`）
   - C. 命中：跳到对应子图 so 执行（复用 `runtime/v2/engine/aicore/kernel/autofuse_op_kernel.cc:57` 取 so handle 路径）
   - D. 全 miss：切到兜底子模型 ModelV2Executor 整图执行（C1）
   - E. **禁止任何 return error 路径**（C1）；guard so 加载失败 → 跳过该 guard 继续下一条
4. **输出**：推理结果 `std::vector<GeTensor>`；profiling 打点标识 `path_tag`（autofuse 命中 / 兜底）

### F5 — 兜底强制（C1）

1. **介绍**：硬约束，非独立功能，融入 F2 / F4 实现。
2. 兜底子模型：F2 保证 om 内必有；F3 保证不被裁剪；F4 保证全 miss 时被调用。
3. **关键验证**：ST 中必须有"输入 shape 在区间外切兜底"用例，断言不报错且数值结果正确。

## 非功能需求

### 可维护性

- OfflineDispatcher 是独立组件（`runtime/v2/offline_dispatcher/`），与 `autofuse_op_kernel` 解耦
- HintShape 解析器拆为独立 `.cc`（建议），不堆在 `main_impl.cc`
- SoBin 元数据扩展走 `OpSoStoreUtils` vendor 字段，不破协议

### 可测试性

- HintShape 解析器、OfflineDispatcher、SaveToOm 体积裁剪均有清晰边界，便于 UT 覆盖
- ST 入口已存在（`tests/ge/st/testcase/test_autofuse_offline.cc`），打开当前被注释的 `CheckLoadAutofuseSo` 即可承载新用例

### 可移植性

- **Atlas A3 / A2 训练 + 推理系列产品**：本特性所有逻辑（区间符号化、guard 链、dispatcher、裁剪）与硬件型号无关
- **arm 目标**：C2 遗留；Phase 1 退化为"只产兜底 om"，恰好与 C1 兜底机制天然兼容

### 可靠性

- C1 全 miss 兜底是核心可靠性保证：业务侧任何合法 shape 输入都不会推理报错
- guard so 加载失败容错：跳过单个 guard，不影响其他 guard 与兜底
- 双模型并存：autofuse 模型加载失败 → 降级为兜底单模型 + WARNING 日志

### 平台化要求

GE 是 onetrack 部件，本特性不区分芯片型号。所有逻辑作用于 om 容器、Runtime RT2.0 通用路径，不依赖底层 RTS 接口的型号差异。

### 特性交叉分析

按 `docs/guidelines/cross_feature_check.md` 五场景逐项分析：

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| **静态 Shape** | 不适用 | 本特性面向动态 shape（区间 hint_shape）。纯静态 shape 模型不命中区间符号化路径，仍走原 GE 编译流程产 om；加载后兜底子模型即唯一模型，dispatcher 不启用。需 ST 验证旧 om（纯静态、无 autofuse SoBin）加载兼容 |
| **动态 Shape** | 适用 | 本特性核心场景。区间 hint_shape → autofuse 符号化 → guard 链 → dispatcher 路由 → 全 miss 切兜底。ST 用例 1/2/3 覆盖区间内命中、区间外切兜底、边界 |
| **动态 Shape 静态子图（图拆分）** | 适用（**重点关注**） | 动态 shape 模型内的静态子图 — 当前 GE 执行统一走 RT2.0（参考 [[GE 执行统一走 RT2.0]] memory），不再走 `runtime/v1/`。需详细设计阶段确认：autofuse 离线场景下若 om 包含动态+静态子图混合，dispatcher 切换时 RT2.0 hybrid 路径的行为；特别要勘察 `LoweringGlobalData` 是否需新增数据传递。ST 用例补充混合 shape 子图场景 |
| **离线场景 (atc 编译)** | 适用 | 本特性核心场景。om 物理结构、`--max_om_size` 序列化校验、SoBin 元数据扩展、ATC 选项扩展均在此场景。UT + ST 全覆盖；ATC 命令行文档同步更新 |
| **在线场景 (框架适配)** | 不适用 | 本特性仅扩展 autofuse 到离线场景；在线 session 路径不变；OfflineDispatcher 仅在 om 加载路径启用。需 ST 用例：session 场景回归确认在线 autofuse 行为无变化 |

**额外特性回归点**（不在五场景内但与本特性强相关）：

| 特性 | 回归点 | 处理 |
|------|--------|------|
| external_weight / FileConstant | autofuse 子图 so 与外置权重共存时的加载顺序与 dispatcher 注册时机 | ST：autofuse + 外置权重组合 |
| model_cache | 区间 hint_shape 必须进入缓存键，避免 `B:1~16@4` vs `B:1~16@8` 误命中 | 缓存键生成增加区间 hint_shape 哈希；UT |
| dump / 溢出 | dispatcher 切换路径（命中 autofuse vs 兜底）的可观测性，dump 数据需标识来源 | dispatcher 打点 + dump 元数据增加 `path_tag` 字段 |
| profiling | guard 链遍历开销可见；命中 vs 兜底执行时长分别上报 | msprof 增加 `OfflineDispatcher.Dispatch` / `FallbackTriggered` 打点 |
| dynamic_gear (动态分档) | 与传统动态分档（`dynamic_dims`）语义边界澄清 | ATC 文档明确区分；同时指定时 fail-fast |

## 性能

### 模型编译时长

本特性涉及 `optimizeStage1 / optimizeStage2 / build` 三个编译阶段：

- **optimizeStage1**：`ConstructInputTensors` 区间符号化构造，相比单点重复构造**开销下降**（构造一次而非 N 次）
- **optimizeStage2**：autofuse 在区间内做 1 次符号化编译，相比单点列表 N 次编译**总耗时下降**
- **build**：`SaveToOm` 新增 `--max_om_size` 校验与按 priority 裁剪逻辑；估算与裁剪算法均为 O(SoBin 数量)，相比基线**新增开销可忽略**

**预期**：区间方案下 ATC 总耗时**不应显著增长**，理论上应小于单点列表 N 次重复编译。

### OM 大小和加载占用内存

- **om 大小**：用户通过 `--max_om_size` 控制；区间方案下 om 内 so 数量从单点列表 O(N) 降到 O(区间数)，**显著下降**
- **加载占用内存**：双模型并存意味着兜底 ModelV2Executor + autofuse ModelV2Executor 同时驻留；相比基线 ≈ 2× 单模型加载内存
- **风险**：双模型对内存敏感场景（端侧、车载）可能不友好；`--max_om_size` 默认值需偏保守，建议默认开启大小限制（具体值产品确认）

### 执行性能

- **命中 autofuse 路径**：单次推理新增 host 侧 guard 链遍历开销 ≈ O(guard 数量)；典型场景 guard 数量 ≤ 区间数 × 二三类断点数（通常 < 10），**ns 级开销**
- **全 miss 切兜底**：兜底子模型整图执行延迟与原 om 一致
- **流分配**：OfflineDispatcher 在 host 侧；子图 so 复用现有 stream，不影响并发

## 接口设计

### 新增/修改接口描述

#### ATC 命令行选项

| 选项 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--input_hint_shape` | string | 沿用现有 | 扩展支持 `B:1~16@4` 三元区间语法（min~max@opt），向后兼容旧点枚举 `B:1,4,8,16` |
| `--max_om_size` | int (MB) | 待产品确认 | om 大小可配上限；超限按 GuardedExecutionPoint::priority_ 裁剪 autofuse SoBin；兜底不可裁剪；仍超限报错 |

#### OfflineDispatcher 内部接口（不对外）

```cpp
namespace ge {
namespace offline_dispatcher {

class OfflineDispatcher {
 public:
  Status Register(const OpSoBin& guard_so,
                  const OpSoBin& subgraph_so,
                  int32_t priority,
                  uint64_t gep_id);

  Status RegisterFallback(std::shared_ptr<ModelV2Executor> fallback_executor);

  Status Dispatch(const std::vector<GeTensor>& inputs,
                  std::vector<GeTensor>& outputs);
};

}  // namespace offline_dispatcher
}  // namespace ge
```

#### HintShape 解析器接口（不对外）

```cpp
struct HintShapeDimSpec {
  bool is_range;        // true: {min, opt, max}；false: {point}
  int64_t min, opt, max;
  int64_t point;
};

struct HintShapeSpec {
  std::string input_name;
  std::vector<HintShapeDimSpec> dim_specs;
};

Status ParseInputHintShape(const std::string& raw,
                           std::vector<HintShapeSpec>& out);
```

#### 不对外暴露的内部约定

- SoBin 元数据扩展：`priority`（int32）+ `gep_id`（uint64）通过 `OpSoStoreUtils` 的 vendor 字段编码；旧 reader 不感知

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| **接口说明** | 接口是否需要评审，评审需关注接口兼容和接口约束（模块间可选，组件间必选） | **涉及**：`--input_hint_shape` 与 `--max_om_size` 是 ATC 对外接口，组件间，需评审 |
| **接口说明** | 是否需要补充资料说明 | **涉及**：ATC 命令行文档（api-doc-generator 串接产出）+ 特性文档 `docs/architecture/features/autofuse_offline.md` |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等的说明 | **涉及**：ATC 文档需明确语法、默认值、错误码、与 `dynamic_dims` 互斥 |
| **接口兼容** | 接口行为兼容性，修改前后行为是否发生变化，是否要通知相关组件 | **涉及**：`--input_hint_shape` 旧语法 100% 兼容；新语法首次引入需通知用户脚本作者 |
| **接口兼容** | 接口有无兼容性，新接口在老版本上是否能正常工作 | **涉及**：`--max_om_size` 在旧 ATC 不识别 → fail-fast；旧 om 加载到新 Runtime 不受影响（C6） |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束 | **涉及**：`--input_hint_shape` 与 `--dynamic_dims` 互斥（同时指定 fail-fast） |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | **涉及**：fail-fast 校验 + 清晰错误消息 |
| **接口约束** | 是否需要设计单独的测试用例 | **涉及**：UT 覆盖 8 类 hint_shape 解析场景；ST 覆盖 6 类推理场景 |

## 软件设计

### 关键数据结构

#### om 内的双模型 + SoBin 链

```
GeRootModel
  ├─ fallback_model: ComputeGraph + ModelV2Executor 序列化字节流  // C1 兜底，必须保留
  ├─ autofuse_model: ComputeGraph + ModelV2Executor 序列化字节流  // 优化版，可裁剪
  └─ autofuse_so_bins: vector<OpSoBin>
       OpSoBin {
         so_name, vendor, data,
         so_bin_type = SoBinType::kAutofuse,  // 已存在
         // vendor 字段编码（扩展，C5 不破协议）:
         //   priority: int32
         //   gep_id: uint64
         //   role: guard_so | subgraph_so
       }
```

#### HintShape 解析结果

见上节 `HintShapeSpec` / `HintShapeDimSpec`。

#### OfflineDispatcher 内部状态

```cpp
class OfflineDispatcher {
  struct GuardEntry {
    void* guard_so_handle;
    void* subgraph_so_handle;
    int32_t priority;
    uint64_t gep_id;
  };
  std::vector<GuardEntry> guard_chain_;       // 按 priority 升序
  std::shared_ptr<ModelV2Executor> fallback_; // C1 兜底
};
```

### 关键技术 / 算法

#### A1 — 区间 hint_shape 解析

- **策略**：正则分层 — 按 `,` 切多输入，按 `:` 分维度名+值，按 `~` 区分点 vs 区间，按 `@` 取 opt
- **复杂度**：O(L)，L 为原始字符串长度
- **边界**：opt 省略取 `(min+max)/2`；`min == max` 退化为点；`min > max` / `opt 越界` fail-fast

#### A2 — 离线 guard dispatch

- **策略**：host 侧解释器，按 `priority` 升序排列 guard，依次调用 `GuardCheckFuncCaller::Match`
- **复杂度**：O(guard 数量) per inference；典型 guard 数量 ≤ 区间数 × 二三类断点数（通常 < 10）
- **边界**：guard 链空 → 直接走兜底；guard so 加载失败 → 跳过该 guard，不影响其他

#### A3 — om 大小裁剪

- **策略**：估算 om 总大小 → 若超 `--max_om_size`，按 `priority` 升序丢弃 `(guard so + 子图 so)` 对 → 同步移除 dispatcher 元数据 → 重复直到满足或无可裁剪
- **边界**：兜底 om 不可裁剪；全裁完仍超限报错；裁剪后日志告知用户被丢弃的 GEP id

#### A4 — 双模型加载

- **策略**：`GeRootModel` 承载双模型 → ACL 加载入口依次构造兜底与 autofuse 两个 `ModelV2Executor` → OfflineDispatcher 持有兜底 executor 作为 fallback
- **复杂度**：加载耗时 ≈ 2× 单模型加载
- **边界**：旧 om（无 autofuse SoBin） → 只构造单模型，dispatcher 不启用；autofuse 模型加载失败 → 降级为兜底单模型 + WARNING 日志

### 流程设计

#### 流程 1：ATC 编译

```
用户 ATC 命令
   │
   ▼
[选项解析]  api/atc/main_impl.cc:177,1892
   │  ├─ ParseInputHintShape (新增) → vector<HintShapeSpec>
   │  └─ Parse --max_om_size (新增)
   ▼
[兜底子模型编译]
   │  关闭 autofuse，走原 GE Pass 链 → 产 fallback 子模型 IR
   ▼
[autofuse 编译]
   │  ├─ ConstructInputTensors (改造)  compiler/graph/manager/graph_manager.cc:1587
   │  │     使用 HintShapeSpec 构造区间符号化 GeTensor
   │  ├─ autofuse_optimize  compiler/graph/optimize/autofuse/
   │  │     区间内 1 套 (guard so + 子图 so)；二三类算子断点二次拆分
   │  └─ so 落盘并回填节点 bin_file_path 属性
   ▼
[CheckAndSetAutofuseSo 扩展]  base/common/model/ge_root_model.cc:451
   │  收集 SoBin 时附带 priority + gep_id（vendor 字段编码）
   ▼
[SaveToOm + 体积校验]  base/common/helper/model_helper.cc:589,1517
   │  ├─ 估算 om 总大小
   │  ├─ 若 > --max_om_size → TrimByMaxOmSize 按 priority 升序裁剪
   │  └─ 全裁完仍超限 → 报错引导用户
   ▼
产出 om 文件
```

#### 流程 2：ACL 加载

```
acl 加载 om
   │
   ▼
[ModelHelper LoadOm + LoadOpSoBin]
   │  识别 SoBinType::kAutofuse；解码 vendor 字段取 priority + gep_id
   ▼
[构造双 ModelV2Executor]
   │  ├─ fallback ModelV2Executor (从 fallback_model 反序列化)
   │  └─ autofuse ModelV2Executor (从 autofuse_model 反序列化)
   ▼
[OfflineDispatcher 初始化]  runtime/v2/offline_dispatcher/ (新增)
   │  ├─ 按 GEP id 配对 guard so 与子图 so
   │  ├─ 按 priority 升序注册到 guard_chain_
   │  └─ RegisterFallback(fallback ModelV2Executor)
   ▼
加载就绪
```

#### 流程 3：ACL 推理执行

```
用户输入 Tensor
   │
   ▼
[OfflineDispatcher.Dispatch]  runtime/v2/offline_dispatcher/
   │
   ├──→ for entry in guard_chain_ (priority 升序):
   │       │
   │       ├─ GuardCheckFuncCaller::Match(entry.guard_so_handle, inputs)
   │       │     ├─ 命中 ──→ 跳子图 so 执行
   │       │     │           ├─ autofuse_op_kernel.cc:57 取 so handle (复用)
   │       │     │           └─ 子图执行 (RT2.0 hybrid)
   │       │     │           → 返回结果
   │       │     └─ miss ──→ 继续下一条
   │       └─ guard so 加载失败 → 跳过当前
   │
   └──→ [全 miss 分支 — C1]
         │
         └─ fallback_ ModelV2Executor 整图执行 (RT2.0 hybrid)
            → 返回结果
```

### 对子模块的修改

| 子模块 | 修改类型 | 说明 |
|--------|----------|------|
| `api/atc/main_impl.cc` | 修改 | 注册 `--max_om_size`；驱动 `ParseInputHintShape` |
| `api/atc/hint_shape_parser.cc` | **新增** | 区间 hint_shape 解析器 |
| `compiler/graph/manager/graph_manager.cc` | 修改 | `ConstructInputTensors` 接收 `HintShapeSpec`，构造区间符号化 GeTensor |
| `compiler/graph/optimize/autofuse/autofuse_optimize.cc` | 修改 | 适配 ATC 上下文（无 session / 无 device stream）— **需 graph-autofusion 仓 owner 对齐** |
| `base/common/model/ge_root_model.cc` | 修改 | 承载双模型；`CheckAndSetAutofuseSo` 收集 priority + gep_id |
| `base/common/helper/model_helper.cc` | 修改 | SaveToOm 体积校验 + TrimByMaxOmSize；LoadOpSoBin 解码 vendor 元数据 |
| `runtime/v2/offline_dispatcher/dispatcher.{h,cc}` | **新增** | OfflineDispatcher 实现 |
| `runtime/v2/engine/aicore/kernel/autofuse_op_kernel.cc` | 修改 | 离线场景从 dispatcher 取 so handle；在线场景行为不变 |

**直接复用（不改）**：
- `inc/graph_metadef/graph/op_so_bin.h:30` `SoBinType::kAutofuse`（C5）
- `api/session/jit_execution/exe_points/guarded_execution_point.h:27,40,71` `GuardCheckFuncCaller::Match` / `priority_`
- `runtime/v2/engine/aicore/converter/autofuse_node_converter.cc:168` `LoweringAutofuseNode`

### 错误处理

#### 系统错误

| 场景 | 处理 |
|------|------|
| autofuse 编译失败 | ATC 报错退出；不允许产出无 autofuse 的"残缺 om"（兜底机制不能替代 autofuse 编译错误） |
| 兜底子模型编译失败 | ATC 报错退出；兜底是 C1 必需，无法降级 |
| SaveToOm 内存不足 | 沿用现有 ModelHelper 错误处理 |
| acl 加载时 SoBin 反序列化失败 | 跳过该 SoBin + WARNING 日志；若所有 autofuse SoBin 都失败 → 降级为兜底单模型 + WARNING |
| autofuse ModelV2Executor 构造失败 | 降级为兜底单模型 + WARNING；dispatcher 不启用 |
| 兜底 ModelV2Executor 构造失败 | ACL 加载失败，向用户报错（兜底是 C1 底座，无降级） |
| Dispatch 期 guard so handle 失效 | 跳过该 guard，继续下一条；全部失效退化为全 miss → 切兜底 |

#### 接口错误

| 错误 | 错误码 | 触发条件 |
|------|--------|----------|
| `ACL_ERROR_INVALID_PARAM` | 现有 | `--input_hint_shape` 语法非法 |
| `ACL_ERROR_INVALID_PARAM` | 现有 | `--input_hint_shape` 与 `--dynamic_dims` 同时指定 |
| `ACL_ERROR_INVALID_PARAM` | 现有 | `--max_om_size` 非正整数 |
| `GE_ERROR_OM_SIZE_EXCEED` | **新增** | SaveToOm 全裁完仍超 `--max_om_size`，日志附带建议（调大上限或缩小 hint_shape） |
| `GE_ERROR_AUTOFUSE_INVALID_CONTEXT` | **新增** | autofuse 在 ATC 上下文（无 session）跑不通；提示对齐 graph-autofusion 仓 |

## 安全检查

### 编码军规

遵循项目根目录 `docs/guidelines/编码红线.md`。PR 检视由 `ge-code-reviewer` 强制核对。

### 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| **是否涉及资源生命周期管理** | OfflineDispatcher 持有的 so handle、ModelV2Executor 引用、guard_chain_ 容器都需明确生命周期 | **涉及**：dispatcher 生命周期对齐 Model 级（Model 卸载时 dispatcher 析构，自动释放 so handle 与 fallback executor 引用）；需上代码设计会议评审 |
| **是否创建新线程** | OfflineDispatcher.Dispatch 在调用线程同步执行 guard 链；不新建线程 | **不涉及** |

## 兼容性检查

| 兼容场景 | 处理 |
|----------|------|
| **旧 om 在新版本 GE 上执行** | 100% 兼容 — 旧 om 无 `kAutofuse` SoBin，LoadOpSoBin 路径不识别即跳过；只构造单模型；dispatcher 不启用 |
| **新 om 在老版本 GE 上执行** | 不强制（沿用 GE 兼容性策略）；老版本无 OfflineDispatcher、不识别 kAutofuse 新元数据 → 加载报错或降级（建议加载失败 fail-fast，避免静默错误） |
| **旧 ATC 脚本（点枚举 hint_shape）** | 100% 兼容 — 新解析器保留旧点枚举识别路径 |
| **`--input_hint_shape` 与 `--dynamic_dims` 同时指定** | fail-fast（互斥），明确报错 |

## DT 设计

### 测试边界

- **测试入口**：
  - UT：直接调用 `ParseInputHintShape` / `OfflineDispatcher` / `TrimByMaxOmSize` 接口
  - ST：ATC + acl 端到端，入口为 `tests/ge/st/testcase/test_autofuse_offline.cc`
- **测试出口**：
  - UT：函数返回 + 输出数据结构断言
  - ST：推理输出数值正确性 + om 大小 + 切换路径打点
- **打桩模块**：
  - autofuse codegen 后端打桩（依赖 graph-autofusion 仓真实实现 / mock 二选一，需协商）
  - device 端 stream / kernel 执行使用现有 ST 框架的 mock

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| **功能** | F1 — hint_shape 解析（8 类：点/区间/三元/opt 缺省/混合/min==max/min>max/opt 越界） | 调用 ParseInputHintShape 断言输出 | UT |
| **功能** | F2 — om 物理结构 save/load（兜底 + autofuse SoBin 同 om） | tests/ge/st 端到端验证 | ST |
| **功能** | F3 — `--max_om_size` 裁剪（构造超限场景，验证按 priority 丢弃且兜底保留） | UT + ST | UT + ST |
| **功能** | F4 — OfflineDispatcher 路由（单 guard 命中 / 多 guard 顺序 / 全 miss 切兜底 / guard 加载失败容错） | UT + ST | UT + ST |
| **功能** | F5 — 区间外 shape 切兜底，不报错且结果正确 | acl 推理 + 输出对比 | ST |
| **性能** | 区间 hint_shape vs 单点列表的 om 大小 + 首推延迟对比 | 真实小模型端到端 benchmark | ST / BBIT |
| **性能** | OfflineDispatcher.Dispatch 单次开销 | profiling 打点测量 | ST |
| **精度** | 命中 autofuse 路径与兜底路径输出数值一致性 | acl 推理双路径对比，误差 ≤ 1e-5 | ST |
| **兼容性** | 旧 om（无 autofuse SoBin）加载执行 | 用旧 om 跑新 Runtime | ST |
| **兼容性** | 旧 ATC 脚本（点枚举 hint_shape）解析 | UT + ATC 端到端 | UT + ST |
| **特性交叉** | external_weight + autofuse 组合 | ST 端到端 | ST |
| **特性交叉** | model_cache 区间 hint_shape 键稳定性 | UT + ST | UT + ST |
| **特性交叉** | dump 数据 `path_tag` 标识 | ST + dump 数据校验 | ST |
| **特性交叉** | profiling 命中 vs 兜底分别上报 | ST + msprof 数据校验 | ST |
| **特性交叉** | dynamic_gear 与区间 hint_shape 互斥 fail-fast | ATC 命令行用例 | ST |
| **特性交叉** | session 场景 autofuse 回归（在线 autofuse 行为不变） | 在线 session 端到端 | ST |
| **特性交叉** | 动态+静态子图混合模型在 RT2.0 dispatcher 切换下的行为 | ST 端到端 | ST |

### 测试框架设计

当前测试框架（`tests/ge/st/testcase/test_autofuse_offline.cc` 已有 `CheckSaveAutofuseSo`）满足需求，**仅需打开当前被注释的 `CheckLoadAutofuseSo`** 并按上表扩展用例。无需新增类设计。

## 验收标准

| 标准 | 阈值 |
|------|------|
| 功能正确性 | 区间内命中 autofuse、区间外切兜底（C1），输出数值与原 om 误差 ≤ 1e-5 |
| C1 兜底强制 | 所有 ST 用例中 OfflineDispatcher 0 次 return error |
| om 大小 | 用户可通过 `--max_om_size` 控制；超限按 priority 裁剪 |
| 性能 — om 大小 | 区间 hint_shape 相比单点列表 om 大小**显著下降**（≥ 50%，取决于枚举点数） |
| 性能 — 首推延迟 | 区间方案首推延迟不应回归 |
| 性能 — Dispatch 开销 | host 侧 guard 链遍历单次开销 < 10 μs（典型 guard 数量） |
| 向后兼容 | 旧 om（无 autofuse SoBin）100% 加载执行；旧 ATC 脚本 100% 兼容 |
| UT 覆盖率 | 本次新增 / 修改代码 ≥ 80% |
| ST 通过率 | 100%（新增 17 类用例 + 跨特性回归） |
| 跨特性回归 | external_weight / model_cache / dump / profiling / dynamic_gear 无新增失败 |
| 编码红线 | 无违反（`ge-code-reviewer` 强制） |
| graph_metadef/ 改动 | 无未授权改动（SoBin 元数据走 vendor 字段编码） |
| 文档齐备 | ATC 命令行文档 + `docs/architecture/features/autofuse_offline.md` + `compiler.md` / `runtime.md` 更新到位 |

---

# 风险管控

| 编号 | 风险 | 类别 | 概率 | 影响 | 缓解 | 兜底 |
|------|------|------|------|------|------|------|
| R1 | om 产物超 `--max_om_size` | om_constraint | High | High | priority 裁剪 + 文档提示 + 超限报错引导 | 降级为"只产兜底 om" |
| R2 | guard miss 路径未覆盖 / 兜底切换异常 | runtime_compat | Medium | High | ST 必走区间内/外/边界三类用例 + dispatcher 显式日志 | 推理出错时自动切兜底 + ERROR 日志 |
| R3 | 跨特性影响遗漏（5 个相关特性） | cross_feature | High | Medium | 按 cross_feature_check.md 五场景 + 5 个回归特性逐项分析 | 上线前补充跨特性 ST |
| R4 | `graph_metadef/` 未授权改动 | metadef_constraint | Low | High | SoBin 元数据走 OpSoStoreUtils vendor 字段编码（C5） | 走 graph_metadef.md 约束评审 |
| R5 | 编码红线违反（OfflineDispatcher 新组件） | code_red_line | Low | High | ge-code-reviewer 强制核对；dispatcher 生命周期对齐 Model 级 | PR 整改 |
| R6 | C2 arm 交叉编译能力遗留（arm 目标 Phase 1 退化为只产兜底 om） | scope_limit | High | Medium | release notes / 文档明确限制 + 跟踪 graph-autofusion 仓 owner 对齐进展 | arm 用户回退到非 autofuse 路径 |
| R7 | `--input_hint_shape` 新语法不向后兼容现有用户脚本 | interface_compat | Low | Medium | 解析器保留旧点枚举识别 + 新 `~` 与旧 `,` 明确区分 + fail-fast 校验 | 回归脚本验证旧语法 100% 兼容 |
| R8 | 动态+静态子图混合模型在 RT2.0 dispatcher 切换下行为待确认 | cross_feature | Medium | Medium | 详细设计阶段勘察 + ST 用例补充 | 落地阶段对齐 LoweringGlobalData 是否需新增数据传递 |

---

# 实现路线

| Phase | 范围 | 退出标准 |
|-------|------|----------|
| **特性预研** | 三段式 JSON + 本设计文档 | 评审通过 |
| **详细设计** | 接口冻结、`--max_om_size` 默认值确认、双模型承载字段确认、SoBin vendor 字段编码方案确认、graph-autofusion 仓 ATC 上下文对齐 | 评审通过 |
| **编码 (Phase 1)** | 见"对子模块的修改"全表 | ge-code-reviewer 通过 + 无编码红线违反 |
| **UT** | hint_shape 解析器 / OfflineDispatcher / SaveToOm 裁剪 / CheckAndSetAutofuseSo | ge-dt-runner --ut 全通过；覆盖率 ≥ 80% |
| **ST** | tests/ge/st/testcase/test_autofuse_offline.cc 扩展（含 `CheckLoadAutofuseSo` 打开） | ge-dt-runner --st 全通过 |
| **跨特性回归** | external_weight / model_cache / dump / profiling / dynamic_gear / session 回归 / 静态+动态混合 | 无回归 |
| **验收** | 性能数据、文档齐备 | 验收标准全达成 |
| **Phase 2（后续，独立排期）** | 节点级 fallback + dispatcher.so 决策树固化 + C2 arm 交叉编译 | 独立评审 |

---

# 遗留问题清单

| 编号 | 问题 | 跟踪 |
|------|------|------|
| O1 | autofuse 在 ATC 上下文（无 session、无 device stream）能否跑通 | 详细设计前对齐 graph-autofusion 仓 owner |
| O2 | **[C2 遗留]** autofuse codegen 是否支持 `host_env_cpu=arm` 交叉编译 | 与 graph-autofusion 仓 owner 对齐；Phase 2 |
| O3 | 双模型在 GeRootModel 的承载方式（复用 `subgraph_instance_name_to_model_` vs 新增字段） | 详细设计阶段勘察 model_helper save/load 路径后决定 |
| O4 | `--max_om_size` 默认值（不限 / 256 / 512） + 超限报警级别（WARNING vs ERROR） | 产品确认 |
| O5 | SoBin 元数据扩展承载位置（vendor 字段编码 vs `OpSoStoreUtils` 新增 section） | 落地阶段勘察后定 |
| O6 | `(min, opt, max)` 中 `opt` 维度在 autofuse 内部如何影响 tile 选择 | 与 graph-autofusion 仓 owner 对齐 |
| O7 | 动态+静态子图混合模型在 RT2.0 dispatcher 切换下的行为；`LoweringGlobalData` 是否需新增数据传递 | 详细设计阶段勘察 |
| O8 | `--input_hint_shape` 新语法是否需要 fail-fast 的额外语法校验工具 | 详细设计阶段确认 |

---

# 关键文件索引

**新增**：
- `runtime/v2/offline_dispatcher/dispatcher.{h,cc}` — OfflineDispatcher 实现
- `api/atc/hint_shape_parser.{h,cc}` — 区间 hint_shape 解析器
- `docs/architecture/features/autofuse_offline.md` — 特性文档

**修改**：
- `api/atc/main_impl.cc:177,1892` — `--input_hint_shape` 语法扩展 + `--max_om_size` 注册
- `compiler/graph/manager/graph_manager.cc:1587` `ConstructInputTensors` — 用 HintShapeSpec 构造符号化输入
- `compiler/graph/optimize/autofuse/autofuse_optimize.cc` — ATC 上下文适配（依赖 graph-autofusion 仓对齐）
- `base/common/model/ge_root_model.cc:451` `CheckAndSetAutofuseSo` — 收集 priority + GEP id
- `base/common/helper/model_helper.cc:589,1517` — SaveToOm 体积校验 + 按 priority 裁剪；LoadOpSoBin 解码 vendor 元数据
- `runtime/v2/engine/aicore/kernel/autofuse_op_kernel.cc:57` — 离线场景从 dispatcher 取 so handle
- `docs/architecture/modules/compiler/compiler.md` — autofuse 章节增加离线场景
- `docs/architecture/modules/runtime/runtime.md` — RT2.0 章节增加 OfflineDispatcher 组件说明

**直接复用（不改）**：
- `inc/graph_metadef/graph/op_so_bin.h:30` `SoBinType::kAutofuse`（C5）
- `api/session/jit_execution/exe_points/guarded_execution_point.h:27,40,71` `GuardCheckFuncCaller::Match` / `priority_`
- `runtime/v2/engine/aicore/converter/autofuse_node_converter.cc:168` `LoweringAutofuseNode`

---

# 下游 next_actions

1. 调用 `api-doc-generator` 生成 ATC 命令行文档（`--input_hint_shape` 区间语法 + `--max_om_size`）
2. 在 `docs/architecture/features/` 下新增 `autofuse_offline.md` 特性文档
3. 与 graph-autofusion 仓 owner 对齐：(a) ATC 上下文跑通；(b) C2 arm 交叉编译；(c) opt 维度 tile 选择
4. 产品确认 `--max_om_size` 默认值与超限报警级别
5. 详细设计阶段勘察并确认 O3 / O5 / O7 三个遗留承载方式问题
