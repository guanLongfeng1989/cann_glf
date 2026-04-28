# 性能融合Pass存放位置方案分析

## 一、问题背景

性能融合pass需要使用ES API进行构图，ES API代码由gen_esb从算子IR原型生成，编译为libes_xx.so，归属于OPP包/算子包。

GE仓独立编译不应依赖算子包，但融合pass必须依赖ES API。这决定了pass存放位置的选择必须同时解决编译依赖和部署使能两个问题。

---

## 二、候选方案

### 方案1：编入GE主库

pass源码编入ge_compiler.so，随GE run包发布。

#### 2.1 问题1：Pass默认开启导致性能回退

**现状**：REG_FUSION_PASS注册的pass固定为O3级别（`pass_registry.cc:23` `GenOptLevelBits({OoLevel::kO3})`），OoLevel默认为O3（`optimization_option.cc:112`），IsPassEnable默认返回true（`fusion_pass_executor.cc:42`）。

IsPassEnable 4层优先级链：

| 优先级 | 机制 | 能否做到默认关 |
|--------|------|---------------|
| 1 (最高) | PassOptionUtils (ge.optimizationSwitch) | 可显式关，但不是"注册时默认关" |
| 2 | FusionSwitchFile per-pass | 可显式关，需要用户配置文件 |
| 3 | FusionSwitchFile "ALL" | 可全局关，影响所有pass |
| 4 (最低) | 硬编码true | 不能 |

**结论**：当前机制没有"注册时声明默认关"的能力。性能pass如果无法完全泛化，默认开启可能导致用户场景性能受损，用户需要先受损、再排查、再手动配置关闭。

**解决思路**：扩展注册机制，支持注册时声明默认开关状态：

```cpp
// 扩展FusionPassRegistrationData链式调用
REG_FUSION_PASS(BatchMatmulFlattenPass).DefaultEnabled(false).Stage(kAfterInferShape)
```

对应IsPassEnable优先级链新增一层：

```
1. PassOptionUtils显式配置 → 最高优先级
2. FusionSwitchFile per-pass配置
3. FusionSwitchFile "ALL"通配符
4. ★ 注册时声明的默认值(DefaultEnabled) ← 新增
5. 硬编码true ← 仅当未声明DefaultEnabled时
```

这样性能pass可注册为"默认关"，经过充分验证后改为"默认开"。

**备选思路**：在MeetRequirements中通过环境变量控制，默认返回false。但MeetRequirements控制的是**匹配后的执行与否**，而非pass是否被加载/注册。即使MeetRequirements返回false，pass仍会被FusionPassExecutor实例化并执行pattern匹配过程，有额外开销。扩展注册机制更优。

#### 2.2 问题2：编译依赖libes_xx.so

ES API SO当前在算子仓独立编译，依赖算子IR原型。如果pass编入GE主库，需要解决GE对算子仓的反向依赖。

**解决思路：对proto SO做打桩，用gen_esb生成真实ES API代码**

gen_esb运行时需要加载proto SO来提取算子信息并生成ES API代码。GE仓可以将拷贝过来的算子IR原型源文件编译成打桩的proto SO，供gen_esb加载使用。gen_esb从打桩proto SO生成的ES API代码是真实的（从真实IR原型定义生成），不是打桩代码。

打桩范围仅为proto SO（gen_esb运行时加载的算子原型库），其他依赖均为GE仓自有真实so，无需打桩。生成的ES API代码也是真实代码。

```
打桩范围（仅proto SO）：
  拷贝pass使用的算子IR原型源文件到ge仓 → 编译为打桩proto SO → gen_esb加载 → 生成真实ES API代码

真实产物（从打桩proto SO生成，但代码本身是真实的）：
  ES API代码 (es_<OpType>.cpp/h) ← gen_esb从真实IR原型生成
  libes_xx.so ← 编译真实ES API代码得到（仅用于保证编译通过，不打入run包）

真实依赖（GE仓自有，无需打桩）：
  eager_style_graph_builder_base.so  ← GE仓自有
  libgraph.so                        ← GE仓自有
  libregister.so                     ← GE仓自有
  libge_compiler.so                  ← GE仓自有
```

打桩proto SO仅包含pass使用的算子IR原型（而非全部500+算子），缩小打桩范围。但ge仓需维护一份"pass使用的算子IR原型清单"，随pass迭代更新。

**风险分析**：

| 风险 | 说明 | 严重程度 |
|------|------|---------|
| 算子IR原型前向不兼容 | ge仓构建时拷贝的IR原型版本可能高于运行环境opp包中的版本。如果pass代码使用了新原型中新增的参数/输入，但运行环境加载的是旧版libes_xx.so（由旧版IR原型生成），则运行时找不到对应的ES API符号，导致dlopen失败或调用异常。向后兼容（旧ES API代码+新proto SO）由算子原型演进规范自然保证，不是额外风险 | **中** |
| ge仓构建时间增加 | 每次构建需先编译打桩proto SO + gen_esb生成ES API + 编译libes_xx.so | **低** |
| ge_compiler.so体积膨胀 | 随更多pass编入，体积持续增大 | **低** |

#### 2.3 方案1总结

| 维度 | 评估 |
|------|------|
| 反向依赖 | 存在（ge仓→算子仓IR原型拷贝+打桩proto SO） |
| ABI兼容风险 | 中（GE仓用新原型构建时使用了新参数，运行环境旧版libes_xx.so可能找不到对应符号） |
| 默认使能 | 需扩展注册机制支持默认关 |
| 独立升级 | 走正常发布流程（与标准做法一致） |
| 用户部署 | 随GE run包自动安装 |
| 构建编排 | ge仓内新增打桩proto SO编译 + gen_esb + ES API编译步骤 |

---

### 方案2：独立SO插件方式

pass编译为独立SO，作为插件由GE在初始化时dlopen加载。

#### 2.4 GE已有的dlopen加载机制

GE已有完整的pass插件加载基础设施：

```
GE初始化 (GEInitialize/BuildModel)
  └─→ fusion::LoadPassPlugins()
      └─→ CustomPassHelper::Load()
          └─→ 扫描 ${opp_path}/vendors/*/custom_fusion_passes/*.so
          └─→ dlopen(so_file, RTLD_NOW | RTLD_LOCAL)
          └─→ .so中REG_FUSION_PASS静态构造器自动注册到PassRegistry
```

关键特性：
- dlopen使用 `RTLD_LOCAL`，pass SO符号不泄漏到全局命名空间
- 扫描路径：`${ASCEND_OPP_PATH}/vendors/<vendor>/custom_fusion_passes/*.so`
- 加载时机：GE初始化时自动调用（`ge_api_v2.cc:260`、`ge_generator.cc:479`、`ge_ir_build.cc:334`）

#### 2.5 方案2核心问题

**问题A：ge仓无法单独构建**

pass代码在ge仓，但编译依赖真实的libes_xx.so（来自toolkit/算子包），ge仓独立CI无法编译pass。

**问题B：用户无法默认使能**

pass SO需额外安装到opp目录，安装完run包后默认不使能。

#### 2.6 方案2改进：两种现实可行路径

当前不存在"CANN打包阶段构建"这一时机，方案2需要基于已安装的opp和toolkit包构建pass SO。有两种现实可行的路径：

**路径2A：用户本地构建**

pass源码仍在ge仓，用户安装opp+toolkit包后，基于已安装的依赖本地编译pass SO，手动安装到opp扫描路径。

```
前提：用户已安装toolkit和opp包（有真实libes_xx.so和proto SO）

构建流程：
  pass源码（ge仓） + toolkit/opp已安装库 → 编译 → pass SO

安装：
  手动拷贝pass SO到 ${ASCEND_OPP_PATH}/vendors/<vendor>/custom_fusion_passes/
  → GE初始化时自动dlopen加载
```

**路径2B：pass代码独立仓**

pass代码从ge仓拆出，放入独立仓库，基于已安装的toolkit和opp包构建，构建产物作为独立包分发。

```
独立仓构建流程：
  pass源码（独立仓） + toolkit/opp已安装库 → 编译 → pass SO包

分发：
  pass SO作为独立包发布，用户安装后拷贝到opp扫描路径
  → GE初始化时自动dlopen加载
```

#### 2.7 方案2两种路径对比

| 维度 | 路径2A（用户本地构建） | 路径2B（独立仓） |
|------|---------------------|----------------|
| 源码归属 | ge仓 | 独立仓 |
| 构建前提 | 用户需先安装opp+toolkit | 独立仓CI需opp+toolkit环境 |
| 构建编排 | 用户自行构建，无自动化 | 独立仓CI自动化构建 |
| 用户体验 | 需自行编译+安装，门槛高 | 安装独立包即可，体验较好 |
| 版本管理 | 随ge仓版本演进 | 独立版本号，需与opp/toolkit版本对齐 |
| 仓库维护 | 不增加新仓 | 新增独立仓，增加维护成本 |

#### 2.8 方案2共性优势与劣势

**共性优势**：

| 优势 | 说明 |
|------|------|
| 无反向依赖 | ge仓不依赖算子仓任何构建产物，保持单向依赖 |
| 无ABI兼容风险 | 使用真实libes_xx.so编译，构建时与运行时版本一致 |
| 天然隔离 | RTLD_LOCAL确保pass SO符号不污染全局命名空间 |
| 按需加载 | 不需要的pass不会被dlopen，减少内存占用和注册表膨胀 |
| 可独立替换pass SO | bug修复可单独替换pass SO |

**共性劣势**：

| 劣势 | 说明 |
|------|------|
| 无法默认使能 | pass SO不随GE run包或opp包自动安装，用户需额外操作才能使能 |
| 构建依赖opp+toolkit | pass编译必须依赖已安装的opp和toolkit包，无法在ge仓独立CI中构建 |
| 版本对齐 | 构建时的opp/toolkit版本需与运行时一致，否则可能前向不兼容 |

---

## 三、方案对比总结

| 维度 | 方案1（打桩proto SO编入GE主库） | 方案2A（用户本地构建插件） | 方案2B（独立仓构建插件） |
|------|---------------------|---------------------|---------------------|
| 反向依赖 | **有**（ge仓拷贝算子IR原型+打桩proto SO） | **无** | **无** |
| ABI兼容风险 | **中**（GE仓新原型+新参数 vs 运行时旧版libes_xx.so，前向不兼容） | **无**（构建时=运行时版本） | **无**（构建时=运行时版本） |
| ge仓独立构建 | 受影响（需先构建打桩库） | **不受影响**（pass不在ge仓构建） | **不受影响** |
| 用户默认使能 | 需扩展注册机制（默认关） | **不能**（需用户手动构建+安装） | **不能**（需用户安装独立包） |
| 开关控制 | 需扩展注册机制支持默认关 | 同左 + 需先安装pass SO才生效 | 同左 + 需先安装pass SO才生效 |
| 构建编排复杂度 | ge仓内新增打桩proto SO编译 + gen_esb + ES API编译步骤 | 用户自行构建，ge仓无变化 | 独立仓CI编排 |
| 打包流程变化 | ge run包增大 | 无变化 | 新增独立包 |
| 符号隔离 | 无（编入主库共享符号空间） | **有**（RTLD_LOCAL） | **有**（RTLD_LOCAL） |
| 用户体验 | 安装GE run包即可，需关闭默认开启的pass | 需编译+安装，门槛最高 | 安装独立包即可，门槛中等 |

---

## 四、建议

方案选择的核心权衡：**用户体验 vs 架构纯净**。

- **方案1**：架构有反向依赖和前向不兼容风险，但用户安装GE run包即可使用，默认关需扩展注册机制
- **方案2A**：架构纯净无依赖风险，但用户需自行构建安装，门槛最高，且无法默认使能
- **方案2B**：架构纯净无依赖风险，用户安装独立包即可，但仍无法默认使能，且需维护独立仓和版本对齐

方案1的前向不兼容风险可通过约束缓解：GE仓构建时不使用新原型中的新增参数，仅使用已有参数（即ES API代码只调用旧版已存在的接口）。这样即使运行环境opp包版本低于GE仓构建时版本，也不会出现符号找不到的问题。代价是pass无法使用算子新增的参数/输入，需等opp包升级后才能启用。

如果前向不兼容风险可接受或有约束机制缓解，方案1在用户体验上优于方案2。否则需选择方案2B（独立仓），承担额外维护成本换取架构纯净。

开关控制方面，无论选哪个方案，都建议扩展注册机制支持DefaultEnabled，使性能pass可注册为"默认关"，经充分验证后改为"默认开"。

---

## 五、关键源码位置

| 文件 | 作用 |
|------|------|
| `compiler/graph/fusion/pass/fusion_pass_executor.cc:28-43` | IsPassEnable判断逻辑 |
| `compiler/graph/fusion/pass/pass_registry.cc:22-28` | RegisterPassOption（O3级别注册） |
| `compiler/graph/fusion/pass/pass_plugin_loader.cc` | PassPluginLoader（dlopen加载入口） |
| `graph_metadef/register/register_custom_pass.cpp:260-290` | CustomPassHelper::Load（dlopen实现） |
| `graph_metadef/register/pass_option_utils.cc` | CheckIsPassEnabledByOption |
| `compiler/graph/fusion/fusion_utils.cc` | ParseFusionSwitch JSON解析 |
| `inc/external/ge/fusion/pass/pattern_fusion_pass.h:74-80` | REG_FUSION_PASS宏定义 |
| `inc/external/ge/fusion/pass/fusion_pass_reg.h` | FusionPassRegistrationData类 |
| `inc/graph_metadef/graph/option/optimization_option_info.h` | OoLevel定义 |
| `graph_metadef/graph/option/optimization_option.cc:112` | OoLevel默认O3 |
| `graph_metadef/base/common/plugin/plugin_manager.cc:1205-1237` | FindSoFilesInCustomPassDirs |
| `cmake/generate_es_package.cmake` | add_es_library cmake函数 |