# 性能融合Pass能力构建 — 完整分析与方案

## 一、背景

性能融合pass原理在算子仓维护，GE需要承接过来，并将该部分pass最终提交到GE仓。期望的pass具有泛化性、普适性。

当前基于pattern的融合pass使用ES构图方式，ES构图接口基于算子IR原型自动生成代码，并编译出SO。融合pass的SO编译时会依赖ES API的SO。

---

## 问题总结

性能融合Pass在上线时面临三个核心问题：

### 问题1：Pass默认开启导致性能回退

GE融合pass的 `IsPassEnable` 默认行为是 **true**（无配置时默认执行）。对于性能融合pass，这意味着：

- Pass有性能回退风险时，**默认就会执行**，直接导致用户场景性能变差
- 用户必须**先受损、再排查、再手动配置关闭** — 体验倒置
- FusionSwitchFile/OptimizationOption需要用户主动配置，无法解决"默认就出问题"的场景
- GE机制没有"per-pass默认为false"的注册方式（`REG_PASS_OPTION` 的OoLevel控制优化级别范围，不是默认禁用）

**正确做法**：pass应**默认不执行**，只在明确有收益时才启用。MeetRequirements默认返回false是实现这一目标的唯一途径。

### 问题2：ES API SO依赖的架构矛盾

融合pass使用ES API构图 → ES API代码由算子IR原型生成 → 属于OPP包/算子包 → 但GE仓独立编译不应依赖算子包。这是一个架构边界问题，目前没有完美方案，需要进一步决策。

### 问题3：Pass部署方式不确定

GE新增性能pass时，需要决定pass以什么形式交付和运行，目前有两种候选方案但未确定：

- **独立SO方式**：pass编译为独立SO，安装到 `opp/vendors/<vendor>/custom_fusion_passes/`，由GE通过dlopen加载。优点是可独立升级、与GE主库解耦；缺点是ES API SO依赖需单独解决，有额外安装部署步骤
- **编入GE主库方式**：pass源码放入 `compiler/graph/fusion/pass/`，编入 `ge_compiler.so`。优点是无额外SO依赖；缺点是pass与GE耦合无法独立升级，且ES API代码编入GE主库违反"ES API属于OPP包"的设计归属

部署方式决策与ES API依赖方案紧密关联：独立SO方式下ES API依赖是pass自身问题；编入GE主库方式下ES API依赖变成GE主库的架构问题，矛盾更突出。需要综合决策。

---

## 二、问题1：Pass开关/白名单控制机制分析

### 2.1 现状

当前pass在 `MeetRequirements` 中使用环境变量 `BATCH_MATMUL_FUSION_ENABLE` 做开关，**不符合GE标准机制**。

### 2.2 GE已有的控制机制

GE有两套并行的融合pass体系：

| 体系 | 注册方式 | 开关控制 | 适用对象 |
|------|---------|---------|---------|
| FE体系(nn_engine) | `fe::REGISTER_PASS` | FusionConfigParser(6层优先级链) + SoC白名单 + License | 内置融合pass |
| GE体系(PatternFusionPass) | `REG_FUSION_PASS` | FusionSwitchFile + OptimizationOption + PassOptionUtils | 新体系自定义pass |

**`REG_FUSION_PASS`新体系的开关控制链**（`FusionPassExecutor::IsPassEnable`）：

```
1. PassOptionUtils::CheckIsPassEnabledByOption → per-pass-name "on/off" (最高优先级)
2. Fusion switch file per-pass-name lookup → on/off
3. "ALL" wildcard in switch file → on/off
4. Default → true (默认开启)
```

配置方式：
- **FusionSwitchFile JSON**：`{ "Switch": { "GraphFusion": { "BatchmatmulFlattenPass": "off", "ALL": "on" } } }`
- **OptimizationOption**：`ge.optimizationSwitch="BatchmatmulFlattenPass:off"`
- 通过 `--fusion_switch_file` (atc CLI) 或 `ge.fusionSwitchFile` (API) 指定

### 2.3 控制粒度分析

当前GE机制只支持**pass级别的粗开关**（整个pass enable/disable），不支持shape级别的细粒度控制。

但性能数据表明：
- 计算量 ≥ 37.75 GFLOPs：稳定+6%~+21%收益 → 应启用
- 计算量 < 37.75 GFLOPs：不稳定、负收益 → 应禁用

### 2.4 "默认开启"的问题分析

当前GE `IsPassEnable` 的默认行为是 **true**（`fusion_pass_executor.cc:42`）：

```
IsPassEnable(pass_name_2_switches, pass_name):
  1. PassOptionUtils → 有配置则按配置
  2. FusionSwitchFile → 有匹配则按配置
  3. "ALL" wildcard → 有匹配则按配置
  4. 默认 → true ← 问题所在
```

**用户体验倒置问题**：

| 默认开启 | 默认关闭 |
|---------|---------|
| pass有性能回退风险 → 默认执行 | pass有性能回退风险 → 默认不执行 |
| 用户场景性能变差 | 用户场景不受影响 |
| 用户需要**主动发现**并**手动配置关闭** | 用户无需主动关闭 |
| 需要知道pass名、JSON格式、atc参数 | pass自己判断是否有收益 |
| 上线后出现性能回退 → 用户先受损再排查 | 上线前pass已保守筛选 |

对于性能融合pass，"默认开启"意味着：
- 一个可能带来性能回退的变更，在用户未做任何配置的情况下就会执行
- 用户必须先经历性能变差，再通过排查找到原因，最后手动配置关闭
- 这与"降低用户负担"的设计目标相悖

**GE机制没有"per-pass默认为false"的注册方式**：
- `REG_PASS_OPTION` 宏存在，但 OoLevel 控制的是优化级别范围（kO1/kO2/kO3），不是"默认禁用"
- `RegisterPassOption` 在 `pass_registry.cc:22-28` 硬编码 `{OoLevel::kO3}`
- 无法通过注册宏或配置让某个pass在无任何外部配置时默认不执行

因此，**MeetRequirements 默认返回 false** 是当前唯一能实现"默认不执行"的途径。

### 2.5 推荐方案：两层控制

```
┌──────────────────────────────────────────────────┐
│ 第一层：FusionSwitchFile (粗开关)                 │
│ 用户通过JSON配置pass全局enable/disable            │
│ → 完全关闭pass，不进入匹配流程                     │
│ → 适用于整体不想要的场景(如特定SoC不支持)          │
├──────────────────────────────────────────────────┤
│ 第二层：MeetRequirements (细过滤)                 │
│ pass内部根据shape条件自动决策                      │
│ compute_volume = batch * m * k * n * 2            │
│ if compute_volume < 37.75 GFLOPs → return false   │
│ if transpose_a || transpose_b → return false      │
│ → 拒绝不收益的shape，只融合有收益的shape           │
└──────────────────────────────────────────────────┤
```

### 2.6 具体实现要点

1. **移除环境变量开关**，改用标准FusionSwitchFile作为第一层控制

2. **MeetRequirements中加入计算量阈值判断**：

```cpp
bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
    // ...获取shape信息...
    int64_t batch_size = shape0.GetDim(0);
    int64_t m_size = shape0.GetDim(1);
    int64_t k_size = shape0.GetDim(2);
    int64_t n_size = shape1.GetDim(1);
    
    bool is_batch_dynamic = IsDynamicDim(batch_size);
    bool is_m_dynamic = IsDynamicDim(m_size);
    bool is_k_dynamic = IsDynamicDim(k_size);
    bool is_n_dynamic = IsDynamicDim(n_size);
    
    // 静态shape时：精确判断计算量阈值
    if (!is_batch_dynamic && !is_m_dynamic && !is_k_dynamic && !is_n_dynamic) {
        double compute_volume = static_cast<double>(batch_size) * m_size 
                               * k_size * n_size * 2.0 / 1e9;
        if (compute_volume < 37.75) {
            std::cout << "compute_volume=" << compute_volume 
                      << " GFLOPs < 37.75 threshold, skip fusion" << std::endl;
            return false;
        }
    }
    
    // 动态shape保守策略：允许融合，运行时由InferShapeAndCheckSupport兜底
    // 其他硬约束条件
    if (shape0.GetDimNum() != 3 || shape1.GetDimNum() != 2) return false;
    if (transpose_a || transpose_b) return false;
    
    return true;
}
```

3. **动态shape的处理策略**：当维度为动态(-1)时无法精确计算compute_volume，采用保守策略（默认允许融合），由 `InferShapeAndCheckSupport` 运行时兜底。

4. **FusionSwitchFile示例**：

```json
{
  "Switch": {
    "GraphFusion": {
      "BatchmatmulFlattenPass": "on",
      "ALL": "on"
    }
  }
}
```

用户可通过 `--fusion_switch_file=xxx.json` 禁用pass：
```json
{
  "Switch": {
    "GraphFusion": {
      "BatchmatmulFlattenPass": "off"
    }
  }
}
```

### 2.7 现有机制的能力与局限

| 能力 | 支持情况 |
|------|---------|
| 全局开关(ALL通配) | ✅ 支持 |
| per-pass-name开关 | ✅ 支持 |
| per-shape条件过滤 | ✅ 通过MeetRequirements实现 |
| SoC白名单 | ❌ GE体系不支持（仅FE体系有support_fusion_pass.json） |
| ForbiddenClosedPass保护 | ❌ GE体系不支持 |
| per-pass配置文件(自定义阈值) | ❌ 不支持（需新增基础设施） |

### 2.8 关键源码位置

| 文件 | 作用 |
|------|------|
| `compiler/graph/fusion/pass/fusion_pass_executor.cc` | IsPassEnable判断、InitPassesIfNeed |
| `graph_metadef/graph/option/optimization_option.cc` | SetPassSwitch解析 |
| `graph_metadef/register/pass_option_utils.cc` | CheckIsPassEnabledByOption |
| `compiler/graph/fusion/fusion_utils.cc` | ParseFusionSwitch JSON解析 |
| `compiler/engines/nn_engine/fusion/fusion_config_manager/fusion_config_parser.cc` | FE体系6层优先级链 |
| `inc/external/ge/fusion/pass/pattern_fusion_pass.h` | REG_FUSION_PASS宏定义 |
| `inc/graph_metadef/external/register/register_custom_pass.h` | CustomPassStage枚举 |

---

## 三、问题2：ES API SO依赖问题分析

### 3.1 核心矛盾

```
GE仓独立编译 → 不应依赖算子包的东西
ES API代码   → 由gen_esb从算子IR原型生成 → 需要算子proto SO（在算子包中）
融合pass     → 需要使用ES API构图 → 必须有ES API代码
```

**架构边界**：
- CANN run包 = toolkit包(GE) + 算子run包(op_proto SO, ES API SO)
- GE(toolkit) ← **不应依赖** → 算子run包
- 算子run包 ← **可以依赖** → GE(toolkit)

**ES API的设计归属**（从架构文档确认）：
- `eager_style_graph_builder_base.so` → **GE包**（基础设施）
- `gen_esb`工具 → **GE包**（代码生成工具）
- **Generated ES API (libes_*.so)** → **OPP包/算子包**（不属于GE包）

### 3.2 当前pass的依赖链

```
构建依赖:
  pass编译 → #include "es_all_ops.h" → gen_es_api生成
  gen_es_api → gen_esb → 加载算子proto SO(opgraph_all) → 依赖算子包
  pass链接 → libes_all.so → 依赖算子包

运行依赖:
  pass SO → libes_all.so (RPATH) → 依赖算子包
  pass SO → eager_style_graph_builder_base.so → GE包 ✓
  pass SO → graph.so, register.so, ge_compiler.so → GE包 ✓
```

### 3.3 gen_esb的工作原理

gen_esb不直接读取算子IR源代码(REG_OP宏定义的.h/.cc文件)，而是通过以下方式获取算子信息：

```
1. 设置ASCEND_OPP_PATH → 指向CANN run包的opp目录
2. OpsProtoManager加载opp/built-in/op_proto/下的proto SO (如libopgraph.so)
3. proto SO被dlopen时，REG_OP宏自动执行 → 算子注册到OperatorFactory
4. OperatorFactory::GetOpsTypeList() → 获取所有已注册算子类型
5. 为每个算子创建OpDesc → 生成ES API代码
```

gen_esb需要的是proto SO（CANN run包中已有），而不是IR源代码。

### 3.4 本pass使用的8个ES API算子

| 算子 | 用途 | 源码位置 |
|------|------|---------|
| BatchMatMul | pattern匹配 | `batch_matmul_flatten_pass.cpp:48` |
| BatchMatMulV2 | pattern匹配 | `batch_matmul_flatten_pass.cpp:40` |
| MatMulV2 | 替换图计算 | `batch_matmul_flatten_pass.cpp:296` |
| Reshape | 替换图reshape | `batch_matmul_flatten_pass.cpp:295,297` |
| Shape | 动态shape获取 | `batch_matmul_flatten_pass.cpp:272,289` |
| Slice | 动态维度切片 | `batch_matmul_flatten_pass.cpp:217` |
| Mul | batch*m计算 | `batch_matmul_flatten_pass.cpp:277` |
| Concat | shape拼接 | `batch_matmul_flatten_pass.cpp:278,291` |

当前链接libes_all.so包含约500+算子ES API，但仅使用8个。

### 3.5 ES API代码生成流水线

```
算子IR原型(REG_OP宏) → 编译为proto SO
    ↓ (gen_esb加载proto SO)
gen_esb → 为每个算子生成 es_<OpType>_c.h + es_<OpType>.cpp + es_<OpType>.h
    ↓ (add_es_library cmake函数)
generate_wrapper.cmake → 生成 es_<module>_all_in_one.cpp
    ↓ (编译)
libes_<module>.so + libes_<module>.a
```

关键工具和文件位置：

| 文件 | 路径 | 作用 |
|------|------|------|
| `generate_es_package.cmake` | `cmake/generate_es_package.cmake` | ES API一键生成cmake函数 |
| `FindGenerateEsPackage.cmake` | `cmake/FindGenerateEsPackage.cmake` | CMake find_package模块 |
| `gen_esb` | CANN run包 `bin/gen_esb` | 代码生成工具(GE包提供) |
| `CompliantNodeBuilder` | `inc/external/ge/eager_style_graph_builder/cpp/compliant_node_builder.h` | ES API内部使用的节点构建器(GE包提供) |
| `EsGraphBuilder` | `inc/external/ge/eager_style_graph_builder/cpp/es_graph_builder.h` | ES构图基础设施(GE包提供) |
| `eager_style_graph_builder_base.so` | GE run包 `lib64/` | ES基础设施库(GE包提供) |

---

## 四、ES API依赖备选方案

### 方案A：构建时依赖算子包，运行时自包含（最小ES + 静态链接 + 隐藏符号）

**构建时**：
- GE仓CI安装CANN toolkit + 算子run包
- 运行gen_esb生成es_all（获取头文件和实现代码）
- 仅选取pass需要的8个算子的.cpp编入pass SO（其他丢弃）
- 编译为OBJECT library，使用 `-fvisibility=hidden`

**运行时**：
- pass SO仅依赖 `eager_style_graph_builder_base.so`（GE包）
- 无libes_all.so / libes_nn.so依赖

**符号冲突防护**：
- `-fvisibility=hidden`：ES API符号不从pass SO导出
- `CustomPassHelper::Load()`使用 `RTLD_LOCAL`：pass SO符号不泄漏到全局
- 验证：`nm -D batch_matmul_flatten_pass.so` 只应看到REG_FUSION_PASS和pass类符号

**CMakeLists.txt改造要点**：

```cmake
# gen_es_api: 仍然用opgraph_all生成es_all（获取头文件和实现代码）
add_es_library(
    ES_LINKABLE_AND_ALL_TARGET es_all
    OPP_PROTO_TARGET opgraph_all
    OUTPUT_PATH ${ES_OUTPUT_PATH}
)

# 编译阶段：仅选取8个算子的.cpp编入pass SO
set(ES_NEEDED_OPS_CPP
    ${CMAKE_CURRENT_BINARY_DIR}/es_output/src/es_BatchMatMul.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/es_output/src/es_BatchMatMulV2.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/es_output/src/es_MatMulV2.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/es_output/src/es_Reshape.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/es_output/src/es_Shape.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/es_output/src/es_Slice.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/es_output/src/es_Mul.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/es_output/src/es_Concat.cpp
)

add_library(es_pass_obj OBJECT ${ES_NEEDED_OPS_CPP})
target_compile_options(es_pass_obj PRIVATE -fvisibility=hidden ...)
target_include_directories(es_pass_obj PRIVATE 
    ${CMAKE_CURRENT_BINARY_DIR}/es_output/include/es_all
    ${ASCEND_PATH}/include)

add_library(${PROJECT_NAME} SHARED ${SRC_LIST})
target_link_libraries(${PROJECT_NAME} PRIVATE
    es_pass_obj
    eager_style_graph_builder_base
    graph register ge_compiler
)
# 不链接 es_all SO！
```

| 优点 | 缺点 |
|------|------|
| 运行时无额外SO依赖 | **构建时依赖算子proto SO**（违反架构约束） |
| pass SO自包含 | 算子包版本变化时需重新选取.cpp文件 |
| 符号冲突已解决 | GE仓CI必须安装算子run包 |
| ES API使用方式不变 | 架构合规性存疑 |

---

### 方案B：预生成ES API代码放入GE仓源码

**构建时**：
- 在开发环境（有CANN run包）中运行gen_esb，生成8个算子的ES API代码
- 将生成的源码文件**直接放入GE仓源码树**
- GE仓CI构建时直接编译这些文件，不需要gen_esb和算子proto SO

**运行时**：
- 编译为OBJECT library，使用 `-fvisibility=hidden`，静态链接到pass SO
- pass SO仅依赖 `eager_style_graph_builder_base.so`

**需要的文件**（8个算子，约24个文件）：

```
es_BatchMatMul.h          (C++ inline wrapper, ~30行)
es_BatchMatMul_c.h        (C function declaration, ~20行)
es_BatchMatMul.cpp        (C implementation, ~50行)
es_BatchMatMulV2.h / _c.h / .cpp
es_MatMulV2.h / _c.h / .cpp
es_Reshape.h / _c.h / .cpp
es_Shape.h / _c.h / .cpp
es_Slice.h / _c.h / .cpp
es_Mul.h / _c.h / .cpp
es_Concat.h / _c.h / .cpp
es_bmm_flatten_ops.h      (聚合头文件，include以上8个.h)
es_bmm_flatten_ops_c.h    (C聚合头文件)
```

**版本管理机制**：
- 当算子仓发布新版本时，开发者在有CANN环境的工作站上运行gen_esb
- 更新GE仓中的预生成ES API代码
- 提交到GE仓，CI自动构建（无需算子包）

| 优点 | 缺点 |
|------|------|
| **构建时零依赖算子包** | 算子仓更新IR定义时需手动重新生成并更新GE仓代码 |
| 运行时无额外SO依赖 | 预生成代码属于"衍生产物"，有版本同步风险 |
| pass SO自包含 | 8算子约400-800行代码，维护成本可控 |
| 符号冲突已解决(-fvisibility=hidden) | GE仓包含算子仓的IR信息编码（软依赖） |

---

### 方案C：运行时依赖算子包的ES API SO

**构建时**：
- 仅需要ES API头文件（es_all_ops.h等）
- 头文件来源：预生成放入GE仓（同方案B思路），或CANN toolkit包自带

**运行时**：
- pass SO **动态依赖算子包提供的 libes_nn.so 或 libes_all.so**
- 算子包安装后，ES API SO在 `${ASCEND_PATH}/opp/` 相关路径

| 优点 | 缺点 |
|------|------|
| 构建时依赖最小（仅需头文件） | **运行时依赖算子包** → pass SO非自包含 |
| 符号冲突无需处理 | 用户必须安装算子包才能使用pass |
| ES API版本与算子包自然对齐 | 算子包升级可能改变ES API签名 → ABI兼容风险 |
| 符合ES API归属OPP包的设计意图 | pass SO不能独立运行 |

---

### 方案D：GE run包打包ES API SO

**构建时**：同方案A或B

**运行时**：
- GE run包包含libes_all.so（或libes_bmm_flatten.so）
- pass SO链接GE run包中的ES API SO

| 优点 | 缺点 |
|------|------|
| 最简单 | **ES API SO与算子包重复交付** |
| pass SO可运行 | GE包体积增大 |
| - | ES API版本与算子包可能不一致 |
| - | **违反ES API属于OPP包的设计意图** |

---

### 方案E：GE仓提供标准ES API原语库（中期方案）

GE run包内置常用ES API（Reshape、Shape、Slice、Mul、Concat等"图操作原语"），算子特定API（BatchMatMul等）仍按需生成。

**构建时**：
- 常用算子ES API：GE仓自带（作为GE基础设施的一部分）
- 算子特定ES API：预生成放入GE仓（方案B思路）或构建时生成（方案A思路）

**运行时**：
- 常用算子ES API：`libes_ge_primitives.so`（GE包提供）
- 算子特定ES API：静态链接到pass SO（`-fvisibility=hidden`）

| 优点 | 缺点 |
|------|------|
| 常用算子零维护成本 | **需要GE维护"标准原语"集合** |
| 架构边界清晰（原语=GE，算子=OPP） | 需要新增GE基础设施代码 |
| 算子特定API仍需方案A或B | 实现周期长 |

---

### 方案对比总结

| 方案 | 构建依赖算子包 | 运行依赖算子包 | pass自包含 | 版本同步风险 | 架构合规 |
|------|:---:|:---:|:---:|:---:|:---:|
| A:构建依赖+运行自包含 | ✅ | ❌ | ✅ | 中 | ❌ |
| B:预生成代码放入GE仓 | ❌ | ❌ | ✅ | 中 | ✅(软依赖) |
| C:运行时依赖算子包SO | ❌ | ✅ | ❌ | 低 | ✅ |
| D:GE打包ES API SO | ❌/✅ | ❌ | ✅ | 高 | ❌ |
| E:GE提供标准原语+算子按需 | ❌/✅ | ❌ | ✅ | 低 | ✅ |

**关键矛盾点**：GE仓独立编译不应依赖算子包，但ES API需要算子原型来生成。这是架构边界问题，暂无完美方案，需要进一步讨论决策。

---

## 五、当前Pass的其他改进建议

### 5.1 移除环境变量开关

```cpp
// 移除 MeetRequirements 中的：
const char* env_enable = std::getenv("BATCH_MATMUL_FUSION_ENABLE");
// FusionSwitchFile已经提供了pass级别的开关控制
// MeetRequirements提供了shape级别的条件过滤
// 不需要额外的环境变量机制
```

### 5.2 MeetRequirements中加入计算量阈值

```cpp
// 静态shape时：精确判断
double compute_volume = batch * m * k * n * 2.0 / 1e9;
if (compute_volume < 37.75) return false;

// 动态shape时：保守策略，允许融合
// (运行时InferShapeAndCheckSupport兜底)
```

### 5.3 Pass注册宏

当前使用 `REG_FUSION_PASS(BatchmatmulFlattenPass).Stage(CustomPassStage::kAfterInferShape)`，符合标准，无需修改。

---

## 六、Custom Pass加载执行机制总结

### 6.1 加载流程

```
PassPluginLoader::LoadPassPlugins()
    ├── CustomPassHelper::Instance().Load()
    │   └── PluginManager::FindSoFilesInCustomPassDirs() 扫描opp/vendors/*/custom_fusion_passes/
    │   └── 逐个dlopen(so_file, RTLD_NOW | RTLD_LOCAL)
    │       └── REG_FUSION_PASS静态构造器自动执行 → 注册到PassRegistry
    └── Python pass bridge (可选)
```

### 6.2 执行流程

```
FusionPassExecutor::RunPassesWithLegacyCustom(graph, stage)
    ├── 1. CustomPassHelper::Run() (legacy REGISTER_CUSTOM_PASS passes, 无开关检查)
    └── 2. FusionPassExecutor::RunPasses() (REG_FUSION_PASS passes, 有开关检查)
        ├── InitPassesIfNeed(stage) → IsPassEnable()过滤
        └── 按PassRegistry的std::map顺序(字母序)执行
```

### 6.3 执行阶段

| CustomPassStage | 值 | 执行时机 |
|----------------|---|---------|
| kBeforeInferShape | 0 | InferShape前 |
| kAfterInferShape | 1 | InferShape后（本pass使用此阶段） |
| kAfterAssignLogicStream | 2 | 流分配后 |
| kAfterBuiltinFusionPass | 3 | 内置融合pass后 |
| kAfterOriginGraphOptimize | 4 | 原图优化后 |

### 6.4 关键发现

- `REGISTER_CUSTOM_PASS`（legacy）注册的pass**完全无开关检查**
- `REG_FUSION_PASS`（新）注册的pass有FusionSwitchFile + OptimizationOption开关
- 本pass使用 `REG_FUSION_PASS`，所以开关控制可用

---

## 七、Pass部署方式备选方案

GE新增性能pass时，需要决定pass代码放在哪里、以什么形式交付和运行。当前GE的融合pass加载机制是：

```
CustomPassHelper::Load()
    → PluginManager::FindSoFilesInCustomPassDirs()
    → 扫描 opp/vendors/*/custom_fusion_passes/ 目录下的所有SO文件
    → 逐个 dlopen(so_file, RTLD_NOW | RTLD_LOCAL)
```

即：pass必须是**独立SO文件**，安装到 `opp/vendors/<vendor_name>/custom_fusion_passes/` 才能被GE发现和加载。

### 方案一：独立SO（当前方式）

pass编译为独立SO，安装到 `opp/vendors/xxx/custom_fusion_passes/`。

| 方面 | 说明 |
|------|------|
| 源码位置 | GE仓 `examples/fusion_pass/` 或 `compiler/graph/fusion/pass/custom/` |
| 编译方式 | 独立CMake项目，编译为 `batch_matmul_flatten_pass.so` |
| 安装位置 | `opp/vendors/<vendor>/custom_fusion_passes/` |
| 加载方式 | `CustomPassHelper::Load()` dlopen加载 |
| 升级方式 | 替换SO文件即可，与GE主库解耦 |
| ES API依赖 | 需单独解决（见第四章各方案） |

**优点**：
- 灵活，可独立升级、独立交付
- 与GE主库解耦，pass的ES API依赖不影响GE主库
- 符合当前 `REG_FUSION_PASS` 的设计意图（自定义pass以插件形式加载）

**缺点**：
- 每个pass一个SO，多个pass时管理复杂
- ES API SO依赖问题必须解决（独立SO需要单独链接ES API）
- 额外的安装部署步骤（需安装到opp目录）

### 方案二：编入GE主库

pass源码放入GE仓 `compiler/graph/fusion/pass/` 目录，编入 `ge_compiler.so`。

| 方面 | 说明 |
|------|------|
| 源码位置 | `compiler/graph/fusion/pass/batch_matmul_flatten_pass.cc` |
| 编译方式 | 与GE主库一起编译，编入 `ge_compiler.so` |
| 安装位置 | 随GE toolkit包一起交付 |
| 加载方式 | 不需要dlopen，pass直接在GE主库中注册 |
| 升级方式 | 需随GE版本一起升级 |
| ES API依赖 | pass编入GE主库 → ES API也需编入GE主库 → 架构矛盾更突出 |

**优点**：
- 无额外SO依赖、无ES API SO依赖问题（ES API代码也编入GE主库）
- 无独立安装部署步骤
- pass与GE版本天然对齐

**缺点**：
- pass与GE主库耦合，无法独立升级
- ES API代码编入GE主库违反"ES API属于OPP包"的设计归属
- 多个性能pass时GE主库体积膨胀
- pass的ES API编译依赖会影响GE主库的构建流程

### 方案对比

| 方案 | ES API依赖影响 | 独立升级 | 架构合规 | 部署复杂度 |
|------|:---:|:---:|:---:|:---:|
| 独立SO | 需单独解决（第五章各方案） | ✅ 可独立升级 | 视ES方案而定 | 中（需安装到opp目录） |
| 编入GE主库 | ES API也需编入 → 违反归属 | ❌ 需随GE升级 | ❌（ES API归OPP） | 低（随GE包交付） |

**关键考量**：
- 独立SO方式下，ES API依赖是pass自身的问题，不影响GE主库架构边界
- 编入GE主库方式下，ES API依赖变成了GE主库的问题，架构矛盾更严重
- 当前不确定最终采用哪种部署方式，需要结合ES API依赖方案一起决策

---

## 八、遗留问题

1. **ES API依赖方案决策**：GE仓独立编译不应依赖算子包 vs ES API需要算子原型 → 需要架构层面决策
2. **Pass部署方式决策**：独立SO vs 编入GE主库，需结合ES API依赖方案一起决策
3. **动态shape的计算量阈值**：无法在编译期精确判断，需要确认保守策略是否可接受
4. **SoC白名单机制**：GE体系(REG_FUSION_PASS)缺少SoC级别的pass白名单控制，是否需要补充
5. **符号冲突实际验证**：需要在有CANN环境时验证 `-fvisibility=hidden` 方案是否确实无冲突

---

## 九、参考文档

| 文档 | 路径 | 内容 |
|------|------|------|
| ES架构设计 | `docs/es/design/architecture_design.md` | ES整体架构、API/ABI兼容性 |
| gen_esb工具文档 | `docs/es/tools/gen_esb.md` | gen_esb使用方法和参数 |
| add_es_library文档 | `docs/es/tools/generate_es_package_cmake_readme.md` | cmake函数使用指南 |
| ES README | `docs/es/README.md` | ES模块概述和Roadmap |
| 融合Pass开发指南 | `examples/fusion_pass/融合Pass开发指南.md` | PatternFusionPass开发流程 |
| BatchMatMul展平Pass设计方案 | 当前目录 `docs/BatchMatMul展平融合Pass设计方案.md` | 本pass的原理和设计 |
| 性能验证总结 | 当前目录 `docs/性能验证总结.md` | 12组合完整测试结果 |
| Compiler架构文档 | `docs/architecture/modules/compiler/compiler.md` | GE编译器架构 |