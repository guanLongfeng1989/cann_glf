# 性能融合Pass能力构建 — 问题与备选方案（精简版）

## 背景

性能融合pass原理在算子仓维护，GE需要承接过来提交到GE仓。当前基于pattern的融合pass使用ES构图方式，ES API代码由算子IR原型生成、属于OPP包。pass编译和运行时依赖ES API SO，与GE仓独立编译不应依赖算子包的架构约束产生矛盾。

---

## 核心问题

### 问题1：Pass默认开启导致性能回退

GE `IsPassEnable` 默认行为为 **true**（`fusion_pass_executor.cc:42`），无配置时pass默认执行。对于性能融合pass：

- 有性能回退风险时**默认就会执行** → 用户场景性能变差
- 用户必须**先受损再手动配置关闭** — 体验倒置
- GE机制没有"per-pass默认为false"的注册方式（`REG_PASS_OPTION`的OoLevel控制优化级别范围，不是默认禁用）

**解决方案**：MeetRequirements**默认返回false**，只在明确有收益时返回true。配合两层控制：
- 第一层：FusionSwitchFile（粗开关，`ge.fusionSwitchFile`配置，全局enable/disable）
- 第二层：MeetRequirements（细过滤，pass内部按compute_volume阈值等条件自动决策）

### 问题2：ES API SO依赖的架构矛盾

```
GE仓独立编译 → 不应依赖算子包
ES API代码   → 由gen_esb从算子proto SO生成 → 属于OPP包/算子包
融合pass     → 需要ES API构图 → 必须有ES API代码
```

当前pass编译链接 `libes_all.so`（约500+算子ES API，仅用8个），gen_esb运行时通过dlopen加载 `opp/built-in/op_proto/` 下所有proto SO获取算子IR信息。构建和运行均依赖算子包产物，违反架构边界。

**备选方案**：

| 方案 | 思路 | 构建依赖算子包 | 运行依赖算子包 | pass自包含 | 架构合规 |
|------|------|:---:|:---:|:---:|:---:|
| **A: 最小ES+静态链接+隐藏符号** | 构建时运行gen_esb生成es_all，仅选取8个算子.cpp编入pass SO（OBJECT库 + `-fvisibility=hidden`），运行时无libes_all.so依赖 | ✅ | ❌ | ✅ | ❌ |
| **B: 预生成代码放入GE仓** | 在有CANN环境的开发机上运行gen_esb，将8个算子的ES API源码放入GE仓源码树，CI直接编译无需算子包 | ❌ | ❌ | ✅ | ✅(软依赖) |
| **C: 运行时依赖算子包ES API SO** | pass SO动态链接算子包提供的 `libes_nn.so`/`libes_all.so` | ❌ | ✅ | ❌ | ✅ |
| **D: GE包打包ES API SO** | GE run包包含 `libes_all.so`，pass SO链接GE包中的ES API SO | ❌/✅ | ❌ | ✅ | ❌(违反归属) |
| **E: GE提供标准原语库+算子按需** | GE包内置常用ES API原语（Reshape/Shape/Slice等），算子特定API按方案A或B处理 | ❌/✅ | ❌ | ✅ | ✅ |

**核心矛盾**：GE仓独立编译不应依赖算子包，但ES API需要算子proto SO来生成。暂无完美方案，需进一步决策。

### 问题3：Pass部署方式不确定

| 方案 | 说明 | ES API影响 | 独立升级 | 架构合规 |
|------|------|:---:|:---:|:---:|
| **独立SO** | pass编译为独立SO，安装到 `opp/vendors/<vendor>/custom_fusion_passes/`，由GE dlopen加载 | ES API依赖是pass自身问题 | ✅ | 视ES方案而定 |
| **编入GE主库** | pass源码放入 `compiler/graph/fusion/pass/`，编入 `ge_compiler.so` | ES API也需编入 → 违反OPP包归属 | ❌ | ❌ |

部署方式与ES API依赖方案紧密关联，需综合决策。

---

## 遗留问题

1. **ES API依赖方案决策** — 需架构层面决策
2. **Pass部署方式决策** — 独立SO vs 编入GE主库，需结合ES API方案综合决策
3. **动态shape计算量阈值** — 无法编译期精确判断，保守策略是否可接受
4. **SoC白名单机制** — GE体系缺少SoC级pass白名单控制
5. **符号冲突验证** — 需在CANN环境验证 `-fvisibility=hidden` + `RTLD_LOCAL` 方案