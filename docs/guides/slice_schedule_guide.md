# GE SliceSchedule (断图调度) 技术指南

**文档版本**: 1.0  
**创建日期**: 2025-01-14  
**适用对象**: GE 新手开发者、架构理解者、功能开发者  
**阅读前提**: 了解 GE 基础概念（Graph、Node、OpDesc、Tensor）

---

## 目录

1. [概述与背景](#1-概述与背景)
2. [核心概念](#2-核心概念)
3. [启用条件与判断逻辑](#3-启用条件与判断逻辑)
4. [完整编译流程](#4-完整编译流程)
5. [加载流程详解](#5-加载流程详解)
6. [执行流程详解](#6-执行流程详解)
7. [图拆分机制详解](#7-图拆分机制详解)
8. [Guard机制详解](#8-guard机制详解)
9. [数据衔接机制](#9-数据衔接机制)
10. [重复符号推导问题分析](#10-重复符号推导问题分析)
11. [关键代码位置索引](#11-关键代码位置索引)
12. [开发者指南](#12-开发者指南)
13. [常见问题FAQ](#13-常见问题faq)

---

## 1. 概述与背景

### 1.0 神经网络推理基础（小白必读）

**什么是神经网络推理？**

想象你在餐厅点菜：
1. **模型（菜单）**: 记录了所有菜品的制作流程（网络结构）
2. **输入（食材）**: 你提供的原材料（图片、文本等）
3. **推理（烹饪）**: 按照菜单流程处理食材
4. **输出（菜品）**: 最终结果（分类、识别结果等）

**什么是图编译？**

就像把复杂的菜谱拆解成标准化步骤：
- **原始菜谱**: 罗列了所有步骤（算子），但可能冗余、顺序混乱
- **编译优化**: 简化步骤、合并相似操作、规划最优顺序
- **编译结果**: 可直接执行的标准化流程

**什么是动态 Shape？**

- **静态 Shape**: 固定大小（如 32x32 像素的图片）
- **动态 Shape**: 大小不确定（如不同分辨率的图片，用 -1 表示）
- **为什么需要动态 Shape？**: 真实场景中输入尺寸经常变化（如不同分辨率图片、不同长度文本）

**传统编译 vs JIT 编译**

| 方式 | 传统编译（离线） | JIT 编译（在线） |
|------|----------------|-----------------|
| **类比** | 提前准备好所有菜品的完整做法 | 拿到订单后再决定具体做法 |
| **时机** | AddGraph 时一次性编译整图 | 运行时按需编译小块图 |
| **优势** | 执行快（已编译好） | 灵活（适应动态输入） |
| **劣势** | 编译慢、内存占用大 | 首次执行有编译延迟 |
| **场景** | 离线推理、固定输入 | 在线推理、动态输入 |

### 1.1 什么是 SliceSchedule？

**SliceSchedule** (又称 JIT Executor V2、断图调度) 是 GE 的运行时增量编译执行模式。它将传统的"编译期整图编译"转变为"运行时逐层动态编译执行"。

**核心思想**: "剥洋葱式"执行 —— 每次执行根据输入 shape 动态切分图，逐个执行切片子图。

**生活化类比**:
```
传统模式: 提前写好完整的"32盘宫保鸡丁"制作流程，每次都用同样的方法
SliceSchedule: 
  1. 第一次：输入"32盘"→ 推理需要160块鸡肉 → 切分出"食材准备"流程
  2. 执行"食材准备" → 输出"160块鸡肉"
  3. 第二次：用"160块鸡肉"作为输入 → 推理需要5块/盘 → 切分出"装盘"流程
  4. 执行"装盘" → 完成

优势：
  - 第一次只需要处理食材准备（不用等整个流程都准备好）
  - 第二次可以根据实际食材数量动态调整装盘方案
  - 下次如果输入"64盘"，部分流程可以复用（如装盘逻辑）
```

### 1.2 为什么需要 SliceSchedule？

**传统模式的痛点**:

```
传统模式（编译期整图编译）:
┌─────────────────────────────────────┐
│ AddGraph → 整图编译 → Load → Execute │
│                                      │
│ 问题:                                 │
│ - 动态 shape 需要编译多个版本         │
│ - 内存占用高（多个编译结果缓存）       │
│ - 编译时间长（整图一次性编译）         │
│ - 无法灵活处理动态输入                 │
└─────────────────────────────────────┘
```

**SliceSchedule 的优势**:

```
SliceSchedule 模式（运行时增量编译）:
┌─────────────────────────────────────────────────┐
│ AddGraph → 运行时动态切图 → 逐 slice 编译执行    │
│                                                  │
│ 优势:                                             │
│ - 按需编译（只编译当前 shape 对应的 slice）      │
│ - Guard 缓存复用（相同约束无需重新编译）          │
│ - 编译速度快（增量编译，每次只编译一小块）        │
│ - 灵活处理动态输入（根据实际输入 shape 切图）     │
│ - 适合在线推理、TorchAir 等场景                 │
└─────────────────────────────────────────────────┘
```

### 1.3 与传统模式的对比

| 维度 | 传统模式 | SliceSchedule 模式 |
|------|---------|-------------------|
| **编译时机** | AddGraph 时整图编译 | 运行时 JIT 增量编译 |
| **拆分依据** | Shape 含 -1/-2 | 符号推理完成状态 |
| **拆分器** | DynamicShapePartitioner | BinaryPartitioner |
| **子图管理** | PartitionedCall | ExecutionPoint + GuardedExecutionPoint |
| **执行方式** | 整图/子图一次性执行 | 逐 slice 循环执行 |
| **缓存机制** | 模型缓存(OM) | JIT 缓存 + Guard 缓存 |
| **适用场景** | 离线编译、静态/动静混合图 | 在线推理、动态输入、TorchAir |

### 1.4 核心概念背景：符号化推导、Guard、断图调度的关系

> **重要提示**: 本节是理解 SliceSchedule 的关键基础，建议仔细阅读。

#### 1.4.1 什么是"图"和"算子"？（最小白视角）

**生活化类比：工厂生产线**

```
图（Graph）: 完整的生产流水线，包含所有工位和工序
算子（Op）:   流水线上的单个工位（如切割、焊接、质检）
节点（Node）: 工位的实体位置
边（Edge）:   工位间的物料传递通道
Tensor:      传递的物料（原材料、半成品、成品）
Shape:       物料的规格尺寸（长度、宽度、数量）
```

**神经网络中的对应关系**:

| 概念 | 工厂类比 | 神经网络实际含义 |
|------|---------|-----------------|
| **图** | 生产流水线 | 网络结构（ResNet、BERT 等） |
| **算子** | 工位（切割、焊接） | 操作（Conv、MatMul、Relu） |
| **节点** | 工位的物理位置 | 算子在图中的具体实例 |
| **Tensor** | 物料 | 数据（图像特征、文本编码） |
| **Shape** | 物料规格 | 数据维度（如 `[batch, height, width, channel]`） |

#### 1.4.2 传统 Shape 推导的局限性

**问题场景**: Reshape 算子不知道输出 Shape

```
假设有一个 Reshape 算子：
输入: [batch_size, 128]  （batch_size = -1，表示未知）
目标 Shape: [batch_size, 32, 4]

传统推导：
  输入元素数: batch_size * 128 = ? （不知道 batch_size，无法计算）
  输出元素数: batch_size * 32 * 4 = ?
  无法推导输出 Shape → 编译失败！
  
解决方案1（传统）：提前提供 hint_shape（如 batch_size=32）
  → 编译成功，但只能处理 batch_size=32 的输入
  
解决方案2（符号化）：将 batch_size 用符号表示
  → 编译时推导符号关系，运行时代入具体值
```

#### 1.4.3 符号化推导：让编译器理解"未知"的秘密武器

**核心思想**: 把未知数变成符号变量，像代数一样推导

**生活化类比：菜谱的变量化**

```
传统菜谱（具体数值）：
  "宫保鸡丁"：32盘，每盘5块鸡肉，总共160块鸡肉

符号化菜谱（变量表示）：
  "宫保鸡丁"：
    盘数: P（变量，运行时确定）
    每盘块数: B = 总块数 / P（公式推导）
    总块数: T = 鸡肉块 + 花生块（依赖输入）
    
编译时推导：
  1. 建立公式: B = T / P
  2. 记录依赖关系: B 依赖 T 和 P
  3. 记录约束: T 必须能被 P 整除（Guard 约束）
  
运行时应用：
  第1次: 输入 P=32 → 计算 T → 推导 B → 执行
  第2次: 输入 P=64 → 检查约束 → 复用编译结果（如果 T 符合约束）
```

**符号化推导的三步骤**:

```mermaid
flowchart LR
    Step1["步骤1: 符号化<br/>将 -1 变成符号变量"]
    Step2["步骤2: 符号推导<br/>像代数一样建立公式"]
    Step3["步骤3: Guard 生成<br/>记录约束关系"]

    Step1 --> Step2
    Step2 --> Step3
```

**详细步骤解释**:

1. **符号化（Symbolize）**: 将动态维度转为符号
   ```
   输入 Shape: [-1, 128]  （-1 表示未知）
   符号化结果: [s0, 128]  （s0 是符号变量）
   记录来源: s0 来自输入数据的第0维
   ```

2. **符号推导（Symbolic Inference）**: 建立符号关系
   ```
   MatMul 算子：
   输入1 Shape: [s0, s1]
   输入2 Shape: [s1, s2]
   输出 Shape: [s0, s2]  （推导结果）
   
   Reshape 算子：
   输入 Shape: [s0, 128]
   目标 Shape: [s0, 32, 4]
   推导结果: 输出 Shape = [s0, 32, 4]
   Guard 约束: s0 * 128 == s0 * 32 * 4（元素数相等）
   ```

3. **Guard 生成**: 记录运行时需检查的约束
   ```
   Guard 函数内容：
   bool GuardCheckFunc(Tensor **inputs) {
     int64_t s0 = inputs[0].shape[0];  // 获取实际值
     return (s0 * 128 == s0 * 32 * 4);  // 检查约束
   }
   ```

#### 1.4.4 Guard：编译结果的"身份证"和"安检门"

**Guard 的两个作用**:

1. **身份证（标识编译结果）**: 记录编译时使用的约束条件
2. **安检门（运行时检查）**: 判断新输入能否复用已编译结果

**生活化类比：会员卡系统**

```
场景：健身房会员系统

传统模式（无 Guard）：
  每次来都要重新审核会员资格 → 效率低

Guard 机制：
  1. 第一次审核通过 → 发放会员卡（Guard）
     会员卡内容：年龄18-60，身体健康
  2. 第二次来 → 检查会员卡（Guard Match）
     年龄20，符合条件 → 直接进入（复用）
  3. 第三次来 → 检查会员卡
     年龄65，不符合条件 → 重新审核（新编译）
```

**Guard 在 SliceSchedule 中的作用**:

```mermaid
flowchart TD
    Compile1["第一次编译<br/>输入: batch_size=32"]
    Guard1["生成 Guard<br/>约束: batch_size==32"]
    CompileResult["编译结果缓存"]
    
    Input2["第二次输入<br/>batch_size=64"]
    GuardCheck["Guard 检查<br/>64 != 32"]
    NewCompile["新编译<br/>batch_size=64"]
    Guard2["生成新 Guard<br/>约束: batch_size==64"]
    
    Input3["第三次输入<br/>batch_size=32"]
    GuardCheck2["Guard 检查<br/>32 == 32"]
    Reuse["复用第一次编译结果"]

    Compile1 --> Guard1
    Guard1 --> CompileResult
    Input2 --> GuardCheck
    GuardCheck -->|"不匹配"| NewCompile
    NewCompile --> Guard2
    Input3 --> GuardCheck2
    GuardCheck2 -->|"匹配"| Reuse
    CompileResult --> Reuse
```

**关键理解**: Guard 让 SliceSchedule 实现了"智能缓存"

```
没有 Guard（简单缓存）：
  输入不同 → 必须重新编译 → 效率低
  
有 Guard（智能缓存）：
  输入不同 → 先检查 Guard → 符合约束就复用 → 效率高
  
示例：
  第1次: [32, 32] → 编译 + Guard(batch0==batch1)
  第2次: [64, 64] → Guard 检查: 64==64 → 复用（节省编译）
  第3次: [32, 128] → Guard 检查: 32!=128 → 新编译
```

#### 1.4.5 断图调度：符号化推导 + Guard + JIT 的完美组合

**三个核心技术的协作关系**:

```mermaid
flowchart TB
    Symbolic["符号化推导<br/>基础能力"]
    Guard["Guard 机制<br/>智能缓存"]
    JIT["JIT 编译<br/>运行时编译"]
    SliceSchedule["断图调度<br/>整合调度"]

    Symbolic -->|"提供推导能力"| Guard
    Symbolic -->|"提供判断依据"| SliceSchedule
    Guard -->|"提供缓存能力"| JIT
    Guard -->|"提供复用能力"| SliceSchedule
    JIT -->|"提供灵活编译"| SliceSchedule
```

**详细协作流程**:

1. **符号化推导 → 断图调度**: 提供切图判断依据
   ```
   符号推导完成 → inferred_nodes 列表
   inferred_nodes → 可以放入 sliced_graph（立即编译）
   uninferred_nodes → 放入 remaining_graph（等待后续）
   
   切图边界由符号推导结果决定！
   ```

2. **Guard → 断图调度**: 提供编译结果复用能力
   ```
   每个 ExecutionPoint 有 GuardCheckCache（最多10个 Guard）
   运行时检查 Guard → 判断是否需要新编译
   Guard 匹配 → 复用已编译结果（节省时间）
   Guard 不匹配 → 重新编译并生成新 Guard
   ```

3. **JIT 编译 → 斐图调度**: 提供运行时编译能力
   ```
   传统编译: AddGraph 时整图编译 → 编译时间长
   JIT 编译: 运行时按需编译 → 只编译需要的部分
   
   断图调度利用 JIT：
     - 只编译 sliced_graph（不编译 remaining_graph）
     - 增量编译（编译一小块，执行一小块）
   ```

**整体协作示意**:

```
用户请求执行（输入 Shape: [32, 128]）
  ↓
【断图调度】收到请求，开始调度
  ↓
【符号化推导】判断哪些节点可以推导完成
  ├─ MatMul(32, 128) → 输出 Shape 推导完成 → inferred
  ├─ Reshape(未知) → 输出 Shape 未推导 → uninferred
  ↓
【断图调度】切分图
  ├─ sliced_graph: MatMul（可以编译）
  ├─ remaining_graph: Reshape（等待数据）
  ↓
【Guard 检查】检查是否有可复用的编译结果
  ├─ Guard: batch_size==32, feature==128
  ├─ 输入匹配 → 复用编译结果
  ├─ 输入不匹配 → JIT 编译
  ↓
【JIT 编译】编译 sliced_graph
  ├─ 编译 MatMul 算子
  ├─ 生成 Guard 函数
  ↓
【执行】执行 MatMul → 输出中间结果
  ↓
【断图调度】继续调度下一张 slice
  ├─ 用中间结果作为输入
  ├─ 符号推导 remaining_graph
  ├─ 切分新的 sliced_graph
  ├─ Guard 检查 + JIT 编译
  ├─ 执行
  ↓
【完成】返回最终结果
```

#### 1.4.6 为什么必须先理解这些概念？

**概念依赖关系图**:

```
理解断图调度（SliceSchedule） ← 必须理解
  ├─ 什么是"切图"？ → 需要理解符号化推导（判断切图边界）
  ├─ 如何"动态编译"？ → 需要理解 JIT 编译（运行时编译）
  ├─ 如何"避免重复编译"？ → 需要理解 Guard（智能缓存）
  └─ 什么是"动态 Shape"？ → 需要理解符号变量（表示未知）
```

**学习路径建议**:

```
第1步：理解动态 Shape 问题（1.4.2）
  → 为什么传统推导会失败？

第2步：理解符号化推导原理（1.4.3）
  → 如何用符号表示未知？
  → 如何像代数一样推导？

第3步：理解 Guard 机制（1.4.4）
  → Guard 如何记录约束？
  → Guard 如何判断复用？

第4步：理解三者协作（1.4.5）
  → 符号推导提供判断依据
  → Guard 提供缓存能力
  → JIT 提供编译能力
  → 断图调度整合调度

第5步：阅读后续章节（4-8章）
  → 详细流程、代码实现
```

#### 1.4.7 快速记忆口诀

**符号化推导口诀**:
```
未知变符号，推导像代数，
公式先建立，运行再代入。
```

**Guard 口诀**:
```
编译留约束，Guard做安检，
匹配就能用，不匹配重编。
```

**断图调度口诀**:
```
符号定边界，Guard做缓存，
JIT逐块编，剥洋葱执行。
```

**三者关系口诀**:
```
符号推导是眼睛（看清边界），
Guard机制是记忆（记住结果），
JIT编译是手脚（逐块执行），
断图调度是大脑（协调工作）。
```

---

## 2. 核心概念

### 2.1 关键类关系图

```mermaid
graph TB
    UserGraphsManager[UserGraphsManager<br/>入口判断器]
    UserGraphControl[UserGraphControl<br/>图控制器]
    ExecutionOrder[ExecutionOrder<br/>切图顺序管理]
    ExecutionPoint[ExecutionPoint<br/>切片子图]
    GuardedExecutionPoint[GuardedExecutionPoint<br/>编译结果+Guard]
    JitExecutor[JitExecutor<br/>JIT执行器]
    GuardCheckCache[GuardCheckCache<br/>Guard缓存]

    UserGraphsManager --> UserGraphControl
    UserGraphControl --> ExecutionOrder
    UserGraphControl --> JitExecutor
    ExecutionOrder --> ExecutionPoint
    ExecutionPoint --> GuardCheckCache
    GuardCheckCache --> GuardedExecutionPoint
```

### 2.2 核心类职责

#### UserGraphsManager

**职责**: 判断是否启用 SliceSchedule，路由到传统路径或 JIT 路径。

**关键成员**:
- `slice_schedule_unsupported_set_`: 黑名单，不支持 SliceSchedule 的 graph_id
- `ids_to_user_graph_ctrl_`: graph_id → UserGraphControl 映射

**关键方法**:
- `ShouldUseSliceSchedule(user_graph_id)`: 判断是否启用 SliceSchedule
- `AddGraph()`: 根据判断路由到不同路径
- `CompileGraph()`: 调用 JIT 路径编译
- `ExecuteGraphWithStreamAsync()`: 调用 JIT 路径执行

#### UserGraphControl

**职责**: 管理单个 user graph 的编译、加载、执行流程。

**关键成员**:
- `order_`: ExecutionOrder，管理切图顺序
- `jit_executor_pool_`: JitExecutor 线程池
- `cmc_`: CompiledModelCache，编译缓存

**关键方法**:
- `CompileGraph()`: JIT 编译
- `LoadGraph()`: JIT 加载
- `ExecuteGraphWithStreamAsync()`: JIT 执行

#### ExecutionOrder

**职责**: 管理 ExecutionPoint 集合，执行符号推导和断图逻辑。

**关键成员**:
- `slice_graphs_`: ExecutionPoint 数组（vector）
- `user_graph_`: 原始 user graph

**关键方法**:
- `FirstPoint(inputs, ep)`: 获取第一个 ExecutionPoint
- `NextPoint(ep, inputs, next_ep)`: 获取下一个 ExecutionPoint

#### ExecutionPoint

**职责**: 描述一张切出来的小图及其 Guard 缓存。

**关键成员**:
- `sliced_graph_id_`: 切片子图 ID（vector index）
- `sliced_graph_`: 当前可编译执行的子图
- `remaining_graph_`: 未符号推导的剩余图
- `models_`: GuardCheckCache，最多 10 个 GuardedExecutionPoint

**关键方法**:
- `IsLast()`: 是否为最后一张 slice（remaining_graph == nullptr）
- `FindGuarded(inputs)`: 查找匹配的 GuardedExecutionPoint
- `FindOrCreateGuarded(inputs)`: 查找或创建 GuardedExecutionPoint

#### GuardedExecutionPoint

**职责**: 管理一次编译结果 + Guard 函数。

**关键成员**:
- `compiled_graph_`: 编译后的图
- `compiled_graph_id_`: 编译后的 graph_id
- `matcher_`: GuardCheckFuncCaller，Guard 函数调用器
- `compiled_`: 是否已编译

**关键方法**:
- `Match(inputs)`: 调用 Guard 函数判断是否匹配
- `SetCompiled()`: 设置编译完成状态

### 2.3 数据结构关系

```mermaid
graph TB
    UserGraph["UserGraph<br/>用户原图"]
    ExecutionPoint0["ExecutionPoint[0]<br/>第一张 slice"]
    ExecutionPoint1["ExecutionPoint[1]<br/>第二张 slice"]
    ExecutionPointN["ExecutionPoint[N]<br/>最后一张 slice"]

    UserGraph -->|"切分"| ExecutionPoint0
    ExecutionPoint0 -->|"remaining_graph"| ExecutionPoint1
    ExecutionPoint1 -->|"remaining_graph"| ExecutionPointN

    EP0_sliced["sliced_graph<br/>可编译执行"]
    EP0_remaining["remaining_graph<br/>等待推理"]
    EP0_models["GuardCheckCache<br/>最多10个GEP"]
    GEP0_0["GEP[0]<br/>Guard约束A"]
    GEP0_1["GEP[1]<br/>Guard约束B"]

    ExecutionPoint0 --> EP0_sliced
    ExecutionPoint0 --> EP0_remaining
    ExecutionPoint0 --> EP0_models
    EP0_models --> GEP0_0
    EP0_models --> GEP0_1
```

---

## 3. 启用条件与判断逻辑

### 3.1 启用方式

**环境变量设置**:

```bash
export AUTOFUSE_FLAGS="--enable_autofuse=true;--experimental_enable_jit_executor_v2=true"
```

**启用判断函数** (`option_utils.cc:1818-1822`):

```cpp
bool EnableSliceSchedule() {
  static const bool kSliceSheduleEnable = 
    ((ge::GetAutofuseFlagValue("--enable_autofuse") == "true") &&
     (ge::GetAutofuseFlagValue("--experimental_enable_jit_executor_v2") == "true"));
  return kSliceSheduleEnable;
}
```

### 3.2 不支持的场景

**判断函数** (`option_utils.cc:1892-1909`):

```cpp
bool IsGraphSupportSliceSchedule(const ComputeGraphPtr &graph, 
                                  const std::map<std::string, std::string> &options) {
  // 1. 动态分档场景
  if (options.find("ge.dynamicDims") != options.end()) {
    LogSliceScheduleFallback(graph->GetName(), "is multi_batch");
    return false;  // MultiBatchClonePass 不支持
  }
  
  // 2. AOE场景
  if (options.find("ge.buildMode") != options.end()) {
    LogSliceScheduleFallback(graph->GetName(), "is in aoe mode");
    return false;  // AOE 模式不支持
  }
  
  // 3. V1控制流算子
  const std::set<std::string> unsupported_ops = {
    "Switch", "Merge", "Enter", "Exit", "LoopCond", "NextIteration",
    "GetNext", "IteratorGetNext", "DynamicGetNext"
  };
  for (auto &node : graph->GetAllNodes()) {
    if (unsupported_ops.count(node->GetType()) > 0) {
      LogSliceScheduleFallback(graph->GetName(), "contains unsupported op [" + op_type + "]");
      return false;
    }
  }
  
  // 4. 资源类算子（DT_RESOURCE 输入/输出）
  for (auto &node : graph->GetAllNodes()) {
    if (HasResourceDataType(node->GetOpDesc())) {
      LogSliceScheduleFallback(graph->GetName(), "contains resource op [" + op_type + "]");
      return false;
    }
  }
  
  return true;
}
```

**不支持场景总结**:

| 场景类型 | 原因 | 触发条件 |
|---------|------|---------|
| **动态分档** | MultiBatchClonePass 不兼容 | `options["ge.dynamicDims"]` 存在 |
| **AOE模式** | AOE 自动调优不支持 | `options["ge.buildMode"]` 存在 |
| **V1控制流算子** | 符号化不支持 V1 控制流 | 图包含 Switch/Merge/Enter/Exit 等 |
| **资源类算子** | DT_RESOURCE 不支持符号化 | 图包含资源算子 |

### 3.3 ShouldUseSliceSchedule 判断流程

```mermaid
flowchart TD
    Start([ShouldUseSliceSchedule])
    EnableCheck{EnableSliceSchedule<br/>环境变量检查}
    NotEnable[返回 false<br/>走传统路径]
    BlacklistCheck{user_graph_id in<br/>slice_schedule_unsupported_set}
    InBlacklist[返回 false<br/>走传统路径]
    ReturnTrue[返回 true<br/>走 JIT 路径]

    Start --> EnableCheck
    EnableCheck -->|"false"| NotEnable
    EnableCheck -->|"true"| BlacklistCheck
    BlacklistCheck -->|"是"| InBlacklist
    BlacklistCheck -->|"否"| ReturnTrue
```

**代码位置**: `user_graphs_manager.cc:18-24`

```cpp
bool UserGraphsManager::ShouldUseSliceSchedule(uint32_t user_graph_id) const {
  if (!EnableSliceSchedule()) {
    return false;
  }
  std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
  return slice_schedule_unsupported_set_.find(user_graph_id) == slice_schedule_unsupported_set_.end();
}
```

---

## 4. 完整编译流程

### 4.1 AddGraph 阶段流程图

```mermaid
flowchart TD
    Start([UserGraphsManager::AddGraph])
    EnableCheck{EnableSliceSchedule<br/>环境变量检查}
    TraditionalAdd[传统路径<br/>graph_manager_.AddGraph]
    SupportCheck{IsGraphSupportSliceSchedule<br/>图支持检查}
    AddToBlacklist[加入黑名单<br/>slice_schedule_unsupported_set_.insert]
    TraditionalAdd2[传统路径<br/>graph_manager_.AddGraph]
    CreateUserCtrl[创建 UserGraphControl]
    CreateExecutionOrder[创建 ExecutionOrder<br/>管理切图顺序]
    RestoreCache[尝试恢复缓存<br/>cmc_.RestoreCache]
    Success([返回 SUCCESS])

    Start --> EnableCheck
    EnableCheck -->|"false"| TraditionalAdd
    TraditionalAdd --> Success
    EnableCheck -->|"true"| SupportCheck
    SupportCheck -->|"false"| AddToBlacklist
    AddToBlacklist --> TraditionalAdd2
    TraditionalAdd2 --> Success
    SupportCheck -->|"true"| CreateUserCtrl
    CreateUserCtrl --> CreateExecutionOrder
    CreateExecutionOrder --> RestoreCache
    RestoreCache --> Success
```

**关键代码** (`user_graphs_manager.cc:26-54`):

```cpp
Status UserGraphsManager::AddGraph(uint32_t user_graph_id, const Graph &graph,
  const std::map<std::string, std::string> &options) {
  // 1. 判断是否启用 SliceSchedule
  if (!EnableSliceSchedule()) {
    return graph_manager_.AddGraph(user_graph_id, graph, options, domi::GetContext());
  }
  
  // 2. 判断图是否支持 SliceSchedule
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  const bool slice_supported = IsGraphSupportSliceSchedule(compute_graph, options);
  if (!slice_supported) {
    // 加入黑名单，走传统路径
    slice_schedule_unsupported_set_.insert(user_graph_id);
    return graph_manager_.AddGraph(user_graph_id, graph, options, domi::GetContext());
  }
  
  // 3. 创建 UserGraphControl
  auto user_graph_ctrl = MakeUnique<UserGraphControl>(user_graph_id, compute_graph, ...);
  ids_to_user_graph_ctrl_[user_graph_id] = std::move(user_graph_ctrl);
  
  return SUCCESS;
}
```

### 4.2 CompileGraph 阶段流程图

```mermaid
flowchart TD
    Start([UserGraphsManager::CompileGraph])
    ShouldUse{ShouldUseSliceSchedule<br/>判断}
    TraditionalCompile[传统路径<br/>graph_manager_.CompileGraph]
    GetUserCtrl[获取 UserGraphControl]
    GetInputs[获取输入 Tensors]
    DynamicCheck{is_unknown_input_shape<br/>动态输入检查}
    CompileComplete[整图编译<br/>CompileCompleteGraph]
    CreateTask[创建编译任务<br/>UserGraphExecution]
    GetExecutor[获取空闲 JitExecutor]
    JitCompile[JitExecutor::CompileGraph]
    NotBuiltCheck{返回 GE_GRAPH_NOT_BUILT}
    CompileComplete2[整图编译<br/>CompileCompleteGraph]
    Success([返回 SUCCESS])

    Start --> ShouldUse
    ShouldUse -->|"false"| TraditionalCompile
    TraditionalCompile --> Success
    ShouldUse -->|"true"| GetUserCtrl
    GetUserCtrl --> GetInputs
    GetInputs --> DynamicCheck
    DynamicCheck -->|"true"| CompileComplete
    CompileComplete --> Success
    DynamicCheck -->|"false"| CreateTask
    CreateTask --> GetExecutor
    GetExecutor --> JitCompile
    JitCompile --> NotBuiltCheck
    NotBuiltCheck -->|"是"| CompileComplete2
    CompileComplete2 --> Success
    NotBuiltCheck -->|"否"| Success
```

**关键代码** (`user_graph_ctrl.cc:170-191`):

```cpp
Status UserGraphControl::CompileGraph(uint64_t session_id) {
  // 1. 获取输入 tensors
  const auto &inputs = order_.GetInputTensors(is_unknown_input_shape);
  
  // 2. 动态输入检查
  if (is_unknown_input_shape) {
    return CompileCompleteGraph(session_id);  // 整图编译
  }
  
  // 3. 创建编译任务
  auto compile_task = MakeUnique<UserGraphExecution>(user_graph_id_, inputs, ...);
  
  // 4. 获取空闲 JitExecutor
  auto jit_executor = jit_executor_pool_.GetIdleExecutor();
  
  // 5. 执行编译
  auto ret = jit_executor->CompileGraph(*compile_task, session_id);
  if (ret == ge::GE_GRAPH_NOT_BUILT) {
    // 图会被拆分，需要整图编译
    CompileCompleteGraph(session_id);
  }
  return SUCCESS;
}
```

### 4.3 JitExecutor::CompileGraph 详细流程

```mermaid
flowchart TD
    Start([JitExecutor::CompileGraph])
    SetDevice[设置设备<br/>aclrtSetDevice]
    TransInputs[转换输入<br/>GertTensors2GeTensors]
    FirstPoint[ExecutionOrder::FirstPoint<br/>获取第一个 ExecutionPoint]
    
    FP_Check{slice_graphs_0<br/>已存在?}
    FP_Return[直接返回已有 EP]
    FP_AddNew[AddNewSlice<br/>创建新 ExecutionPoint]
    
    ANS_Infer[JitInferUtils::InferSymbolForGraph<br/>符号推导]
    ANS_Partition[BinaryPartitioner::Partition<br/>二分拆分]
    ANS_Create[创建 ExecutionPoint<br/>slice_graphs_.emplace_back]
    
    FindOrCreate[ExecutionPoint::FindOrCreateGuarded<br/>查找或创建 GuardedExecutionPoint]
    
    FC_Match{遍历 cache_models_<br/>调用 Match}
    FC_Matched[返回已有 GEP]
    FC_Create[创建新 GEP<br/>Guard函数生成]
    
    Compile[Compile<br/>编译 GEP]
    IsLastCheck{ExecutionPoint::IsLast<br/>是否最后一张?}
    NotBuilt[返回 GE_GRAPH_NOT_BUILT]
    Success([返回 SUCCESS])

    Start --> SetDevice
    SetDevice --> TransInputs
    TransInputs --> FirstPoint
    FirstPoint --> FP_Check
    FP_Check -->|"是"| FP_Return
    FP_Check -->|"否"| FP_AddNew
    FP_AddNew --> ANS_Infer
    ANS_Infer --> ANS_Partition
    ANS_Partition --> ANS_Create
    ANS_Create --> FindOrCreate
    FP_Return --> FindOrCreate
    FindOrCreate --> FC_Match
    FC_Match -->|"匹配"| FC_Matched
    FC_Match -->|"不匹配"| FC_Create
    FC_Matched --> Compile
    FC_Create --> Compile
    Compile --> IsLastCheck
    IsLastCheck -->|"false"| NotBuilt
    IsLastCheck -->|"true"| Success
```

**关键代码** (`jit_executor.cc:182-204`):

```cpp
Status JitExecutor::CompileGraph(UserGraphExecution &task, uint64_t session_id) {
  ExecutionPoint *ep;
  GE_ASSERT_RT_OK(aclrtSetDevice(device_id_));
  
  // 1. 转换输入
  std::vector<GeTensor> ge_tensors;
  GE_ASSERT_SUCCESS(TensorTransUtils::GertTensors2GeTensors(*task.external_rt_inputs, ge_tensors));
  
  // 2. 获取第一个 ExecutionPoint
  GE_ASSERT_SUCCESS(order_.FirstPoint(ge_tensors, ep));
  
  // 3. 查找或创建 GuardedExecutionPoint
  auto gep = ep->FindOrCreateGuarded(*task.external_rt_inputs);
  
  // 4. 编译
  GE_ASSERT_SUCCESS(Compile(tensors, gep, session_id));
  
  // 5. 检查是否最后一张
  if (!ep->IsLast()) {
    return ge::GE_GRAPH_NOT_BUILT;  // 需要整图编译
  }
  return SUCCESS;
}
```

---

## 5. 加载流程详解

### 5.1 LoadGraph 流程图

```mermaid
flowchart TD
    Start([UserGraphsManager::LoadGraph])
    ShouldUse{ShouldUseSliceSchedule<br/>判断}
    TraditionalLoad[传统路径<br/>graph_manager_.LoadGraph]
    GetUserCtrl[获取 UserGraphControl]
    GetInputs[获取输入 Tensors]
    DynamicCheck{is_unknown_input_shape<br/>动态输入检查}
    SetOptions[设置加载选项<br/>SetLoadOptions]
    CreateTask[创建加载任务<br/>UserGraphExecution]
    GetExecutor[获取空闲 JitExecutor]
    JitLoad[JitExecutor::LoadGraph]
    
    JL_FirstPoint[获取第一个 ExecutionPoint]
    JL_FindGuarded[查找已编译的 GEP]
    JL_GuardCheck{gep != nullptr<br/>&& gep->Compiled}
    JL_Failed[返回 FAILED<br/>未编译]
    JL_GetGraphId[获取内部 graph_id]
    JL_Load[compile_context_.Load<br/>加载]
    
    Success([返回 SUCCESS])

    Start --> ShouldUse
    ShouldUse -->|"false"| TraditionalLoad
    TraditionalLoad --> Success
    ShouldUse -->|"true"| GetUserCtrl
    GetUserCtrl --> GetInputs
    GetInputs --> DynamicCheck
    DynamicCheck -->|"true"| SetOptions
    SetOptions --> Success
    DynamicCheck -->|"false"| CreateTask
    CreateTask --> GetExecutor
    GetExecutor --> JitLoad
    JitLoad --> JL_FirstPoint
    JL_FirstPoint --> JL_FindGuarded
    JL_FindGuarded --> JL_GuardCheck
    JL_GuardCheck -->|"false"| JL_Failed
    JL_GuardCheck -->|"true"| JL_GetGraphId
    JL_GetGraphId --> JL_Load
    JL_Load --> Success
```

**关键代码** (`jit_executor.cc:206-227`):

```cpp
Status JitExecutor::LoadGraph(UserGraphExecution &task) {
  ExecutionPoint *ep;
  
  // 1. 获取第一个 ExecutionPoint
  GE_ASSERT_SUCCESS(order_.FirstPoint(ge_tensors, ep));
  
  // 2. 查找已编译的 GuardedExecutionPoint
  auto gep = ep->FindGuarded(*task.external_rt_inputs);
  if (gep == nullptr || !gep->Compiled()) {
    return FAILED;  // 未编译，无法加载
  }
  
  // 3. 获取内部 graph_id
  auto iter = geps_to_inner_ge_graph_id_.find(gep);
  
  // 4. 加载
  compile_context_.Load(iter->second, task.load_options, stream);
}
```

---

## 6. 执行流程详解

### 6.1 Execute 主流程

```mermaid
flowchart TD
    Start([JitExecutor::Execute])
    TryQuick[TryExecuteWithoutProcess<br/>快速路径检查]
    QuickCheck{first_ep 存在<br/>&& IsLast<br/>&& Guard 匹配}
    QuickExecute[直接执行<br/>跳过 JIT 处理]
    SetDevice[设置设备<br/>aclrtSetDevice]
    GetAllocator{has_allocator<br/>用户外置 allocator?}
    FirstPoint[获取第一个 ExecutionPoint]
    PrepareOutputs[准备输出 tensors]
    NeedMalloc{!has_allocator<br/>&& !ep->IsLast}
    ExecuteFirst[ExecuteFirstPoint<br/>执行第一张 slice]
    
    EF_Process[ProcessAndExecuteGraphAsync]
    EF_Trans[转换 outputs → GeTensor]
    EF_Next[ExecutionOrder::NextPoint]
    
    CheckNext{ep != nullptr<br/>还有下一张?}
    
    Loop_Prepare[PrepareOutputs]
    Loop_MallocCheck{need_malloc_output<br/>需要申请内存?}
    Loop_Process[ProcessAndExecuteGraphAsync]
    Loop_Trans[转换 outputs → GeTensor]
    Loop_Next[ExecutionOrder::NextPoint]
    Loop_Swap[std::swap<br/>inputs = outputs]
    
    Success([返回 SUCCESS])

    Start --> TryQuick
    TryQuick --> QuickCheck
    QuickCheck -->|"是"| QuickExecute
    QuickExecute --> Success
    QuickCheck -->|"否"| SetDevice
    SetDevice --> GetAllocator
    GetAllocator --> FirstPoint
    FirstPoint --> PrepareOutputs
    PrepareOutputs --> NeedMalloc
    NeedMalloc -->|"true"| ExecuteFirst
    ExecuteFirst --> EF_Process
    EF_Process --> EF_Trans
    EF_Trans --> EF_Next
    EF_Next --> CheckNext
    NeedMalloc -->|"false"| ExecuteFirst
    CheckNext -->|"否"| Success
    CheckNext -->|"是"| Loop_Prepare
    Loop_Prepare --> Loop_MallocCheck
    Loop_MallocCheck -->|"true"| Loop_Process
    Loop_Process --> Loop_Trans
    Loop_Trans --> Loop_Next
    Loop_Next --> Loop_Swap
    Loop_Swap --> CheckNext
    Loop_MallocCheck -->|"false"| Loop_Process
```

**关键代码** (`jit_executor.cc:280-328`):

```cpp
Status JitExecutor::Execute(UserGraphExecution &&task) {
  // 1. 快速路径检查
  const auto ret = TryExecuteWithoutProcess(task);
  if (ret != ge::UNSUPPORTED) {
    return ret;
  }
  
  // 2. 获取第一个 ExecutionPoint
  ExecutionPoint *ep;
  GE_ASSERT_SUCCESS(order_.FirstPoint(ge_tensors, ep));
  
  // 3. 准备输出 tensor
  std::vector<gert::Tensor> outputs;
  PrepareOutputs(*ep, outputs, ge_tensors);
  
  // 4. 判断是否需要手动申请输出内存
  const bool has_allocator = (ExternalAllocatorManager::GetExternalAllocator(stream) != nullptr);
  const bool need_malloc_outputs = (!has_allocator && !ep->IsLast());
  
  // 5. 执行第一张 slice
  GE_ASSERT_SUCCESS(ExecuteFirstPoint(task, stream, outputs, ge_tensors, ep, need_malloc_outputs));
  
  // 6. 循环执行后续 slice
  auto inputs = outputs;
  while (ep != nullptr) {
    PrepareOutputs(*ep, outputs, ge_tensors);
    
    // 非最后一张 slice 需要手动申请输出内存
    const bool need_malloc_output_local = (!has_allocator && !ep->IsLast());
    GE_ASSERT_SUCCESS(ProcessAndExecuteGraphAsync(task, stream, *inputs, *outputs, ep, need_malloc_output_local));
    
    // 输出转换为 GeTensor（用于下一个 slice 的符号推导）
    for (size_t i = 0U; i < ge_tensors.size(); ++i) {
      GE_ASSERT_SUCCESS(TensorTransUtils::TransRtTensorToGeTensor((*outputs)[i], ge_tensors[i]));
    }
    
    // 获取下一个 ExecutionPoint
    GE_ASSERT_SUCCESS(order_.NextPoint(*ep, ge_tensors, ep));
    
    if (ep != nullptr) {
      // 上一张 slice 的输出作为下一张 slice 的输入
      std::swap(inputs, outputs);
    }
  }
  
  return SUCCESS;
}
```

### 6.2 ProcessAndExecuteGraphAsync 核心逻辑

```mermaid
flowchart TD
    Start([ProcessAndExecuteGraphAsync])
    BuildInputs[BuildCompileInputs<br/>构建编译输入]
    FindOrCreate[ExecutionPoint::FindOrCreateGuarded]
    
    FC_Match{遍历 cache_models_<br/>调用 Match}
    FC_Matched[返回已有 GEP<br/>优先级+1]
    FC_Create[创建新 GEP]
    FC_GuardGen[GuardCodegen::GuardFuncCodegenAndCompile]
    
    CompileAndLoad[CompileAndLoad<br/>编译并加载]
    
    CL_CompiledCheck{gep->Compiled<br/>已编译?}
    CL_Compile[新编译<br/>compile_context_.Compile]
    CL_Load[加载<br/>compile_context_.Load]
    CL_InstanceCheck{geps_to_inner_ge_graph_id_<br/>包含 gep?}
    CL_Fork[Fork + Load<br/>compile_context_.Fork]
    CL_GetInstance[获取 instance_id<br/>直接使用]
    
    NeedMalloc{need_malloc_output<br/>需要申请内存?}
    MallocOutputs[MallocOutputsForStatic<br/>申请静态图输出内存]
    Execute[ExecuteGraphWithStreamAsync<br/>执行]
    Success([返回 SUCCESS])

    Start --> BuildInputs
    BuildInputs --> FindOrCreate
    FindOrCreate --> FC_Match
    FC_Match -->|"匹配"| FC_Matched
    FC_Matched --> CompileAndLoad
    FC_Match -->|"不匹配"| FC_Create
    FC_Create --> FC_GuardGen
    FC_GuardGen --> CompileAndLoad
    CompileAndLoad --> CL_CompiledCheck
    CL_CompiledCheck -->|"false"| CL_Compile
    CL_Compile --> CL_Load
    CL_CompiledCheck -->|"true"| CL_InstanceCheck
    CL_InstanceCheck -->|"否"| CL_Fork
    CL_Fork --> CL_Load
    CL_InstanceCheck -->|"是"| CL_GetInstance
    CL_GetInstance --> NeedMalloc
    CL_Load --> NeedMalloc
    NeedMalloc -->|"true"| MallocOutputs
    MallocOutputs --> Execute
    NeedMalloc -->|"false"| Execute
    Execute --> Success
```

**关键代码** (`jit_executor.cc:355-386`):

```cpp
Status JitExecutor::ProcessAndExecuteGraphAsync(UserGraphExecution &task, const rtStream_t stream,
                                                const std::vector<gert::Tensor> &inputs,
                                                std::vector<gert::Tensor> &outputs, ExecutionPoint *ep,
                                                bool need_malloc_output) {
  GuardedExecutionPoint *gep = nullptr;
  
  // 1. 构建编译输入
  std::vector<gert::Tensor> compile_inputs;
  GE_ASSERT_SUCCESS(BuildCompileInputs(inputs, ep->GetSlicedGraph(), compile_inputs));
  
  uint32_t guarded_ep_instance_id;
  {
    std::lock_guard<std::mutex> locker(mutex_);
    
    // 2. 查找或创建 GuardedExecutionPoint
    gep = ep->FindOrCreateGuarded(compile_inputs);
    
    // 3. 编译并加载
    GE_ASSERT_SUCCESS(CompileAndLoad(compile_inputs, gep, guarded_ep_instance_id, stream, ...));
  }
  
  // 4. 为静态图申请输出内存（非最后一张 slice）
  if (need_malloc_output) {
    GE_ASSERT_SUCCESS(MallocOutputsForStatic(guarded_ep_instance_id, gep, outputs));
  }
  
  // 5. 执行
  GE_ASSERT_SUCCESS(graph_manager_.ExecuteGraphWithStreamAsync(guarded_ep_instance_id, stream, inputs, outputs));
  
  return SUCCESS;
}
```

### 6.3 CompileAndLoad 状态矩阵

**状态转换矩阵**:

```
┌────────────────┬───────────────────┬────────────────────────┐
│ GEP 状态       │ instance 存在     │ instance 不存在        │
├────────────────┼───────────────────┼────────────────────────┤
│ 未编译         │ ERROR             │ compile + load         │
│ 已编译         │ load              │ fork + load            │
│ 已加载         │ do nothing        │ ERROR                  │
└────────────────┴───────────────────┴────────────────────────┘
```

**代码实现** (`jit_executor.cc:424-469`):

```cpp
Status JitExecutor::CompileAndLoad(const std::vector<gert::Tensor> &inputs, GuardedExecutionPoint *gep,
    uint32_t &instance_id, const rtStream_t stream, ...) {
  if (!gep->Compiled()) {
    // 新编译
    instance_id = compile_context_.GenNewGraphId();
    compile_context_.Compile(instance_id, gep->GetGraph(), inputs, ...);
    gep->SetCompiled(instance_id, gep->GetGraph());
    compile_context_.Load(instance_id, load_options, stream);
  } else {
    auto iter = geps_to_inner_ge_graph_id_.find(gep);
    if (iter == geps_to_inner_ge_graph_id_.end()) {
      // Fork 场景：已编译但 instance 不存在
      instance_id = compile_context_.GenNewGraphId();
      compile_context_.Fork(gep->GetCompiledGraphId(), instance_id);
      compile_context_.Load(instance_id, load_options, stream);
      gep->SetForked(instance_id);
    } else {
      // 已存在，直接使用
      instance_id = iter->second;
    }
  }
}
```

---

## 7. 图拆分机制详解

### 7.1 ExecutionOrder::AddNewSlice 流程

```mermaid
flowchart TD
    Start([ExecutionOrder::AddNewSlice])
    InferSymbol[JitInferUtils::InferSymbolForGraph<br/>符号推导]
    
    IS_Prepare[PrepareBeforeInferSymbol<br/>传统 Shape 推导]
    IS_Symbolize[SymbolicShapeSymbolizer::Symbolize<br/>符号化]
    IS_Infer[SymbolicShapeInference::Infer<br/>符号推导]
    IS_GetNodes[获取 inferred_nodes 列表]
    
    InferResult{inferred_nodes<br/>是否为空?}
    ReturnWholeGraph[返回整图<br/>sliced_graph = graph]
    Partition[BinaryPartitioner::Partition<br/>二分拆分]
    
    BP_GetRemaining[GetRemainingNodes<br/>获取 uninferred_nodes]
    BP_EmptyCheck{uninferred_nodes<br/>是否为空?}
    BP_ReturnWhole[返回整图]
    BP_CycleCheck[CheckNodesContainsCycle<br/>验证无环]
    BP_BuildSliced[BuildGraph<br/>构建 sliced_graph]
    BP_BuildRemaining[BuildGraph<br/>构建 remaining_graph]
    BP_GetIOMapping[GetIOMapping<br/>建立 IO 映射]
    
    CreateEP[创建 ExecutionPoint<br/>slice_graphs_.emplace_back]
    ReturnEP[返回 ExecutionPoint]
    Success([返回 SUCCESS])

    Start --> InferSymbol
    InferSymbol --> IS_Prepare
    IS_Prepare --> IS_Symbolize
    IS_Symbolize --> IS_Infer
    IS_Infer --> IS_GetNodes
    IS_GetNodes --> InferResult
    InferResult -->|"空"| ReturnWholeGraph
    ReturnWholeGraph --> CreateEP
    InferResult -->|"非空"| Partition
    Partition --> BP_GetRemaining
    BP_GetRemaining --> BP_EmptyCheck
    BP_EmptyCheck -->|"空"| BP_ReturnWhole
    BP_ReturnWhole --> CreateEP
    BP_EmptyCheck -->|"非空"| BP_CycleCheck
    BP_CycleCheck --> BP_BuildSliced
    BP_BuildSliced --> BP_BuildRemaining
    BP_BuildRemaining --> BP_GetIOMapping
    BP_GetIOMapping --> CreateEP
    CreateEP --> ReturnEP
    ReturnEP --> Success
```

**关键代码** (`execution_order.cc:71-92`):

```cpp
Status ExecutionOrder::AddNewSlice(const ComputeGraphPtr &graph, const std::vector<GeTensor> &inputs,
                                    ExecutionPoint *&new_ep) {
  // 1. 符号推导
  std::vector<NodePtr> infered_nodes;
  GE_ASSERT_SUCCESS(JitInferUtils::InferSymbolForGraph(graph, inputs, infered_nodes));
  
  // 2. 二分拆分
  PartionResult partition_result;
  if (!infered_nodes.empty()) {
    GE_ASSERT_SUCCESS(BinaryPartitioner::Partition(graph, infered_nodes, partition_result));
  } else {
    partition_result.sliced_graph = graph;  // 全部未推理完成
  }
  
  // 3. 创建 ExecutionPoint
  slice_graphs_.emplace_back(MakeUnique<ExecutionPoint>(slice_graphs_.size(), 
                                                         partition_result.sliced_graph,
                                                         partition_result.remaining_graph));
  new_ep = slice_graphs_.back().get();
  
  return SUCCESS;
}
```

### 7.2 BinaryPartitioner 拆分逻辑

**拆分规则**:

```
输入: graph + inferred_nodes (符号推导完成的节点列表)
输出: PartionResult {sliced_graph, remaining_graph, io_mapping}

拆分原则:
1. sliced_graph 包含 inferred_nodes
2. remaining_graph 包含 uninferred_nodes
3. inferred_nodes 不依赖 uninferred_nodes 的输入（无环）
4. 建立 sliced_graph 输出 → remaining_graph 输入的映射
```

**关键代码** (`binary_partitioner.cc:19-60`):

```cpp
Status BinaryPartitioner::Partition(const ComputeGraphPtr &graph, 
                                     const std::vector<NodePtr> &infered_nodes,
                                     PartionResult &p_ret) {
  // 1. 获取未推理节点
  auto uninfer_nodes = GetRemainingNodes(graph, infered_nodes);
  if (uninfer_nodes.empty()) {
    p_ret.sliced_graph = graph;  // 全部推理完成
    return SUCCESS;
  }
  
  // 2. 验证无环
  if (CheckNodesContainsCycle(infered_nodes, uninfer_nodes)) {
    return GRAPH_PARAM_INVALID;  // 非法切图
  }
  
  // 3. 构建 sliced_graph
  auto compute_graph = graph_builder_.BuildGraph(infered_nodes, "sliced_graph");
  p_ret.sliced_graph = compute_graph;
  
  // 4. 构建 remaining_graph
  compute_graph = graph_builder_.BuildGraph(uninfer_nodes, "remaining_graph");
  p_ret.remaining_graph = compute_graph;
  
  // 5. 建立 IO 映射
  BinaryGraphIOLinkage io_link;
  io_link.sliced_graph = p_ret.sliced_graph;
  io_link.remaining_graph = p_ret.remaining_graph;
  graph_builder_.GetIOMapping(io_link);
  
  return SUCCESS;
}
```

### 7.3 符号推导失败的原因

**三类场景**:

| 类型 | 原因 | 示例 | 处理方式 |
|-----|------|------|---------|
| **if/case节点** | 符号化不支持子图推导 | 条件输入非 Data 节点 | 切到 remaining_graph，下一张 slice 可剪枝 |
| **数据依赖算子** | Shape依赖输入数据值 | Shape、NonMaxSuppression | 切到 remaining_graph，需数据值才能推导 |
| **符号推导函数未注册** | 算子未实现符号推导 | 新算子未添加 InferSymbolShape | 切到 remaining_graph，无法推导 |

**判断代码** (`jit_infer_utils.cc:34-63`):

```cpp
bool IsUnInferedNode(const NodePtr &node) {
  // 1. if/case节点
  auto cond_input = SymbolicInferUtil::GetCondInput(node);
  if (cond_input != nullptr && !OpTypeUtils::IsDataNode(cond_input->GetType())) {
    return true;  // uninferred
  }
  
  // 2. 输出无符号 + 输入无符号
  size_t empty_input_count = 0;
  size_t empty_output_count = 0;
  // 检查输入/输出的 SymbolicDescAttr 是否为空
  // ...
  
  if (empty_output_count == op_desc->GetAllOutputsDescPtr().size()) {
    if (empty_input_count != 0) {
      return true;  // uninferred
    }
  }
  
  return false;  // inferred
}
```

---

## 8. Guard机制详解

### 8.1 Guard 的作用

**核心目的**: 避免重复编译。通过"记忆+检查"判断运行时输入是否可复用已编译图。

**生活化类比**:

```
餐厅菜品记忆系统:
第1次: 宫保鸡丁(32块鸡肉 + 128块花生) → 总数160块
       装盘要求: 分成32盘，每盘?块
       计算: ? = 160/32 = 5块
       Guard记录: 总块数 = 盘数 * 每盘块数

第2次: 宫保鸡丁(64块鸡肉 + 128块花生) → 总数192块
       装盘要求: 分成32盘，每盘?块
       Guard检查: 192 == 32 * 6 → 满足约束 → 复用装盘方案

第3次: 宫保鸡丁(32块鸡肉 + 128块花生) → 总数160块
       装盘要求: 分成64盘，每盘?块
       Guard检查: 160 != 64 * 2.5 → 不满足 → 新编译
```

### 8.2 Guard 三阶段流程

```mermaid
flowchart TD
    G1_Start([GuardCodegen::GuardFuncCodegenAndCompile])
    G1_Extract[提取符号约束表达式<br/>shape_env_attr->GetAllSym2Src]
    G1_Generate[生成 C++ 源码<br/>GetCheckResults + GuardCheckFunc]
    G1_Compile[编译为 .so<br/>g++ -shared -fPIC]
    G1_Store[存储到图属性<br/>_guard_check_so_data]
    G1_End([完成])
    
    G2_Start([GuardCheckFuncCaller::LoadGuardCheckFunc])
    G2_GetBuffer[从图属性获取 .so 数据]
    G2_CreateMemFile[创建内存文件<br/>syscall __NR_memfd_create]
    G2_DynamicLoad[动态加载 .so<br/>mmDlopen]
    G2_GetFunc[获取函数指针<br/>mmDlsym GuardCheckFunc]
    G2_End([完成])
    
    G3_Start([GuardCheckCache::FindGuardedExecutionPoint])
    G3_Iterate[遍历 cache_models_]
    G3_Match{调用 Match<br/>Guard函数检查}
    G3_Matched[匹配成功<br/>优先级+1<br/>返回已有 GEP]
    G3_NotMatched[匹配失败<br/>需要新编译]
    G3_End([完成])

    G1_Start --> G1_Extract
    G1_Extract --> G1_Generate
    G1_Generate --> G1_Compile
    G1_Compile --> G1_Store
    G1_Store --> G1_End

    G2_Start --> G2_GetBuffer
    G2_GetBuffer --> G2_CreateMemFile
    G2_CreateMemFile --> G2_DynamicLoad
    G2_DynamicLoad --> G2_GetFunc
    G2_GetFunc --> G2_End

    G3_Start --> G3_Iterate
    G3_Iterate --> G3_Match
    G3_Match -->|"匹配"| G3_Matched
    G3_Match -->|"不匹配"| G3_NotMatched
    G3_Matched --> G3_End
    G3_NotMatched --> G3_End
```

### 8.3 Guard 函数生成代码

**代码位置**: `guard_codegen.cc`

```cpp
Status GuardCodegen::GuardFuncCodegenAndCompile(const ComputeGraphPtr &graph) const {
  auto shape_env_attr = graph->GetAttrsGroup<ShapeEnvAttr>();
  
  CodePrinter printer;
  
  // 1. 生成 GetCheckResults 函数
  printer.DefineFuncBegin("std::vector<uint8_t>", "GetCheckResults", "...");
  for (const auto &sym_to_source : shape_env_attr->GetAllSym2Src()) {
    printer.AddLine("const auto s0 = InputShape_0_0(context);");  // 从输入取值
  }
  printer.AddLine("check_result = ExpectEq(s0 * s1, s2 * s3);");  // 检查约束
  printer.DefineFuncEnd();
  
  // 2. 生成 GuardCheckFunc 主函数
  printer.DefineFuncBegin("bool", "GuardCheckFunc",
                          "gert::Tensor **tensors, size_t num_tensors, char *reason, size_t reason_size");
  printer.AddLine("auto check_results = GetCheckResults(context);");
  printer.AddLine("for (size_t i = 0; i < check_results.size(); i++) {");
  printer.AddLine("  if (check_results[i] == 0) return false;");  // 检查失败
  printer.AddLine("}");
  printer.AddLine("return true;");
  printer.DefineFuncEnd();
  
  // 3. 编译为 .so
  CompileGuardCheckFunc(printer, graph);
}
```

### 8.4 Guard 如何消减符号

**生活化解释**:

```
输入定义: [-1, -1] (两个动态维度)
实际值: [32, 32]

符号化: s0 + s1 (两个不同符号)
  - 为什么不分一个符号?
    - 不知道运行时 dim0 和 dim1 是否相同
    - 如果强制 s0 == s1，会限制可接受的输入

Guard消减:
  - 编译第1次后，生成 Guard: dim0 == dim1
  - 后续所有 dim0 == dim1 的输入都匹配
  - dim0 != dim1 的输入需要新编译(生成新 Guard)

实际效果:
第1次: [32, 32] → 编译 + Guard(s0 == s1)
第2次: [64, 64] → Guard检查: 64 == 64 → 复用
第3次: [32, 128] → Guard检查: 32 != 128 → 新编译

减少编译次数: 相同约束的输入无需重复编译
```

---

## 9. 数据衔接机制

### 9.1 ExecutionPoint 链式传递

```mermaid
graph LR
    Inputs0[用户输入<br/>inputs_0]
    EP0["ExecutionPoint[0]<br/>第一张 slice"]
    Outputs0[输出<br/>outputs_0]
    Inputs1[作为输入<br/>inputs_1]
    EP1["ExecutionPoint[1]<br/>第二张 slice"]
    Outputs1[输出<br/>outputs_1]
    Inputs2[作为输入<br/>inputs_2]
    EPN["ExecutionPoint[N]<br/>最后一张 slice"]
    OutputsN[最终输出<br/>返回给用户]

    Inputs0 --> EP0
    EP0 --> Outputs0
    Outputs0 -->|"std::swap"| Inputs1
    Inputs1 --> EP1
    EP1 --> Outputs1
    Outputs1 -->|"std::swap"| Inputs2
    Inputs2 --> EPN
    EPN --> OutputsN
```

### 9.2 数据传递关键代码

**代码位置**: `jit_executor.cc:314-326`

```cpp
while (ep != nullptr) {
  PrepareOutputs(*ep, *outputs, ge_tensors);
  
  // 执行当前 slice
  ProcessAndExecuteGraphAsync(task, stream, *inputs, *outputs, ep);
  
  // 输出转换为 GeTensor（用于下一个 slice 的符号推导）
  for (size_t i = 0U; i < ge_tensors.size(); ++i) {
    TransRtTensorToGeTensor((*outputs)[i], ge_tensors[i]);
  }
  
  // 获取下一个 ExecutionPoint
  order_.NextPoint(*ep, ge_tensors, ep);
  
  if (ep != nullptr) {
    // 上一张 slice 的输出作为下一张 slice 的输入
    std::swap(inputs, outputs);  // ← 关键：零拷贝交换
  }
}
```

### 9.3 内存管理要点

**关键判断**: 非最后一张 slice 需要手动申请输出内存

**代码位置**: `jit_executor.cc:303-304`

```cpp
const bool need_malloc_outputs = (!has_allocator && !ep->IsLast());
if (need_malloc_outputs) {
  GE_ASSERT_SUCCESS(MallocOutputsForStatic(instance_id, gep, outputs));
}
```

**原因分析**:

| 场景 | 内存管理方式 | 原因 |
|-----|-------------|------|
| **动态图** | GE 内部申请 | 运行时根据 shape 动态申请 |
| **静态图** | 需预先申请 | 固定大小内存，需提前规划 |
| **最后一张 slice** | 用户 allocator 管理 | 输出直接返回给用户 |
| **中间 slice** | JIT 内部管理 | 输出需传递给下一张 slice |

**内存流转图**:

```mermaid
graph TB
    UserAllocator["用户 Allocator<br/>管理用户输入"]
    JITAllocator1["JIT Allocator<br/>管理中间输出"]
    EP0["ExecutionPoint[0]<br/>执行"]
    
    JITAllocator2["JIT Allocator<br/>管理中间输出"]
    EP1["ExecutionPoint[1]<br/>执行"]
    
    UserAllocator2["用户 Allocator<br/>管理最终输出"]
    EPN["ExecutionPoint[N]<br/>执行"]

    UserAllocator -->|"输入"| EP0
    EP0 -->|"输出"| JITAllocator1
    
    JITAllocator1 -->|"作为输入"| EP1
    EP1 -->|"输出"| JITAllocator2
    
    JITAllocator2 -->|"作为输入"| EPN
    EPN -->|"最终输出"| UserAllocator2
```

---

## 10. 重复符号推导问题分析

### 10.1 问题识别

**理论上存在重复符号推导**:

```
第一次符号推导:
ExecutionOrder::AddNewSlice
  → JitInferUtils::InferSymbolForGraph
  → SymbolicShapeSymbolizer::Symbolize  (第一次：对 user_graph)
  → BinaryPartitioner::Partition
  → ExecutionPoint[0].sliced_graph (已符号化)

第二次符号推导风险:
ExecutionPoint[0].sliced_graph
  → CompileContext::Compile
  → graph_manager_.CompileGraph
  → PreRun → AfterPrecisionRefine
  → AutofuseOptimize::Run
  → SymbolicShapeSymbolizer::Symbolize  (第二次：对 sliced_graph)
```

### 10.2 实际避免机制

**机制1: SymbolicInfoPreProcessor::Run 跳过逻辑**

```cpp
// symbolic_info_pre_processor.cc:38-52
Status SymbolicInfoPreProcessor::Run(...) {
  if (!EnableSliceSchedule()) {
    GELOGI("Slice schedule is not enabled, skip symbolic optimization.");
    GE_ASSERT_SUCCESS(gert::GraphUnfolder::UnfoldAllPartitioncallInPlace(graph));
    return SUCCESS;  // ← 跳过所有符号优化 passes
  }
  
  if (!IsGraphSupportSliceSchedule(graph, options)) {
    GELOGI("Graph does not support slice schedule, skip symbolic optimization.");
    return SUCCESS;  // ← 跳过所有符号优化 passes
  }
  
  // 只有启用且支持时，才执行 passes
  ...
}
```

**机制2: SymbolicShapeSymbolizer::Symbolize 重置逻辑**

```cpp
// symbolic_shape_symbolizer.cc:395-400
Status SymbolicShapeSymbolizer::Symbolize(...) {
  // 删除已有的 ShapeEnvAttr，重置符号化状态
  if (graph->DeleteAttrsGroup<ShapeEnvAttr>()) {
    GELOGI("graph has ShapeEnv, do reset for symbolic shape symbolizer!");
  }
  
  // 创建新的 ShapeEnvAttr
  auto shape_env_attr = graph->CreateAttrsGroup<ShapeEnvAttr>();
  
  // 重新符号化
  GE_ASSERT_SUCCESS(SymbolizeRootGraph(graph, graph_inputs));
  ...
}
```

### 10.3 设计合理性分析

**虽然重复了，但有以下合理性**:

| 次数 | 位置 | 目的 | 输入 | 影响 |
|-----|------|------|------|------|
| **第1次** | ExecutionOrder::AddNewSlice | 判断切图边界 | user_graph inputs | 生成 inferred_nodes，决定切图边界 |
| **第2次** | CompileContext::Compile | 完整编译流程 | sliced_graph inputs | 重新符号化，完成自动融合、Guard生成 |

**关键差异**:
- 第1次输入是 user_graph 的实际 inputs（用于判断边界）
- 第2次输入可能是上一个 slice 的 outputs（可能不同）
- 第2次需要完整的符号化流程（包括 Guard生成、SymbolicInfoPreProcessor 等）

### 10.4 流程对比图

```mermaid
graph TB
    First_UserGraph["user_graph<br/>原始图"]
    First_UserInputs["user_graph inputs<br/>用户输入"]
    First_Symbolize["SymbolicShapeSymbolizer::Symbolize"]
    First_Infer["SymbolicShapeInference::Infer"]
    First_GetNodes["获取 inferred_nodes"]
    First_Partition["BinaryPartitioner::Partition"]
    First_SlicedGraph["sliced_graph<br/>切分后的子图"]
    
    Second_SlicedGraph["sliced_graph<br/>切分后的子图"]
    Second_SlicedInputs["sliced_graph inputs<br/>可能来自上一个 slice"]
    Second_Autofuse["AutofuseOptimize::Run"]
    Second_Symbolize["SymbolicShapeSymbolizer::Symbolize"]
    Second_GuardGen["GuardCodegen::GuardFuncCodegenAndCompile"]
    Second_Compile["完整编译流程"]

    First_UserInputs --> First_Symbolize
    First_UserGraph --> First_Symbolize
    First_Symbolize --> First_Infer
    First_Infer --> First_GetNodes
    First_GetNodes --> First_Partition
    First_Partition --> First_SlicedGraph
    
    First_SlicedGraph --> Second_SlicedGraph

    Second_SlicedInputs --> Second_Autofuse
    Second_SlicedGraph --> Second_Autofuse
    Second_Autofuse --> Second_Symbolize
    Second_Symbolize --> Second_GuardGen
    Second_GuardGen --> Second_Compile
```

---

## 11. 关键代码位置索引

### 11.1 核心类代码位置

| 类 | 头文件 | 实现文件 | 关键职责 |
|---|--------|---------|---------|
| **UserGraphsManager** | `api/session/jit_execution/user_graphs_manager.h` | `user_graphs_manager.cc` | SliceSchedule 入口判断 |
| **UserGraphControl** | `api/session/jit_execution/user_graph_ctrl.h` | `user_graph_ctrl.cc` | UserGraph 控制、编译执行编排 |
| **JitExecutor** | `api/session/jit_execution/jit_executor.h` | `jit_executor.cc` | JIT 执行器、增量执行循环 |
| **ExecutionOrder** | `api/session/jit_execution/exe_points/execution_order.h` | `execution_order.cc` | ExecutionPoint 管理、切图逻辑 |
| **ExecutionPoint** | `api/session/jit_execution/exe_points/execution_point.h` | - | 切片子图抽象 |
| **GuardedExecutionPoint** | `api/session/jit_execution/exe_points/guarded_execution_point.h` | `guarded_execution_point.cc` | Guard机制、编译状态管理 |
| **GuardCheckCache** | `api/session/jit_execution/exe_points/guard_cache.h` | `guard_cache.cc` | Guard缓存管理 |
| **CompileContext** | `api/session/jit_execution/compile_context.h` | `compile_context.cc` | 编译上下文 |
| **CompiledModelCache** | `api/session/jit_execution/cache/compiled_model_cache.h` | `compiled_model_cache.cc` | JIT缓存管理 |

### 11.2 关键流程代码位置

| 流程 | 文件路径 | 关键行号 |
|------|---------|---------|
| **ShouldUseSliceSchedule 判断** | `user_graphs_manager.cc` | 18-24 |
| **IsGraphSupportSliceSchedule 检查** | `option_utils.cc` | 1892-1909 |
| **AddGraph 流程** | `user_graphs_manager.cc` | 26-54 |
| **CompileGraph 流程** | `user_graph_ctrl.cc` | 170-191 |
| **LoadGraph 流程** | `user_graph_ctrl.cc` | 231-251 |
| **Execute 流程** | `jit_executor.cc` | 280-328 |
| **ProcessAndExecuteGraphAsync** | `jit_executor.cc` | 355-386 |
| **CompileAndLoad** | `jit_executor.cc` | 424-469 |
| **AddNewSlice (切图)** | `execution_order.cc` | 71-92 |
| **BinaryPartitioner::Partition** | `binary_partitioner.cc` | 19-60 |

### 11.3 符号推导相关代码位置

| 模块 | 文件路径 | 关键职责 |
|------|---------|---------|
| **SymbolicShapeSymbolizer** | `compiler/graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_symbolizer.cc` | Data节点符号化 |
| **SymbolicShapeInference** | `symbolic_shape_inference.cc` | 符号推导主流程 |
| **SymbolicInfoPreProcessor** | `symbolic_info_pre_processor.cc` | 符号信息预处理 |
| **SymbolicInfoPostProcessor** | `symbolic_info_post_processor.cc` | 符号信息后处理 |
| **GuardCodegen** | `compiler/graph/optimize/symbolic/codegen/guard_codegen.cc` | Guard函数生成与编译 |

---

## 12. 开发者指南

### 12.1 如何判断是否应该使用 SliceSchedule？

**判断标准**:

1. **场景匹配**: 在线推理、动态输入、TorchAir
2. **环境启用**: `AUTOFUSE_FLAGS="--enable_autofuse=true;--experimental_enable_jit_executor_v2=true"`
3. **图支持**: 不包含动态分档、AOE、V1控制流、资源算子
4. **输入类型**: 静态输入（非动态 tensor）

**决策流程图**:

```mermaid
flowchart TD
    Start([判断是否使用 SliceSchedule])
    SceneCheck{场景是否匹配?<br/>在线推理/动态输入/TorchAir}
    NotRecommended[不建议使用<br/>传统模式更合适]
    EnvCheck{环境是否启用?<br/>AUTOFUSE_FLAGS}
    NotEnabled[未启用<br/>使用传统模式]
    GraphCheck{图是否支持?<br/>IsGraphSupportSliceSchedule}
    NotSupported[不支持<br/>使用传统模式]
    InputCheck{输入是否静态?<br/>is_unknown_input_shape}
    DynamicInput[动态输入<br/>走传统路径编译]
    UseSliceSchedule[使用 SliceSchedule<br/>JIT路径]

    Start --> SceneCheck
    SceneCheck -->|"否"| NotRecommended
    SceneCheck -->|"是"| EnvCheck
    EnvCheck -->|"否"| NotEnabled
    EnvCheck -->|"是"| GraphCheck
    GraphCheck -->|"否"| NotSupported
    GraphCheck -->|"是"| InputCheck
    InputCheck -->|"true"| DynamicInput
    InputCheck -->|"false"| UseSliceSchedule
```

### 12.2 如何添加对 SliceSchedule 的支持？

**步骤**:

1. **检查算子符号推导函数**: 确保算子实现了 `InferSymbolShape`
2. **添加 Guard 约束**: 在符号推导函数中添加必要的约束
3. **避免不支持场景**: 确保不包含 V1控制流、资源算子
4. **测试验证**: 使用单元测试验证符号推导和 Guard 检查

**示例：为 Reshape 算子添加符号推导和 Guard 约束**:

```cpp
// reshape.cc
graphStatus InferShape4Reshape(InferSymbolShapeContext *context) {
  auto in_shape = context->GetInputSymbolShape(0);
  auto out_shape = context->GetOutputSymbolShape(0);
  
  // ...推导输出符号...
  
  Expression in_size = in_shape->GetSymbolShapeSize();   // s0 * s1 * s2
  Expression out_size = out_shape->GetSymbolShapeSize(); // s3 * s4
  
  // ← 关键：添加 Guard 约束
  ASSERT_SYMBOL_EQ(in_size, out_size);  // 输入元素数 == 输出元素数
  
  return GRAPH_SUCCESS;
}
```

### 12.3 如何调试 SliceSchedule 问题？

**调试步骤**:

1. **检查环境变量**: 确保 `AUTOFUSE_FLAGS` 正确设置
2. **查看日志**: 关注 `ShouldUseSliceSchedule`、`IsGraphSupportSliceSchedule` 的日志
3. **dump 图结构**: 使用 `GE_DUMP(graph, "name")` dump 各阶段图结构
4. **检查 Guard 函数**: 查看 Guard 函数生成的源码和编译结果
5. **追踪 ExecutionPoint**: 查看 `ExecutionOrder::AddNewSlice` 的切分结果

**关键日志点**:

| 日志内容 | 文件位置 | 含义 |
|---------|---------|------|
| `"SliceSchedule is enable"` | `symbolic_info_pre_processor.cc` | SliceSchedule 已启用 |
| `"Graph does not support slice schedule"` | `user_graphs_manager.cc` | 图不支持，走传统路径 |
| `"Add new slice graph"` | `execution_order.cc` | 创建新 ExecutionPoint |
| `"Get EP"` | `jit_executor.cc` | 获取 ExecutionPoint |
| `"Get GEP"` | `jit_executor.cc` | 获取 GuardedExecutionPoint |

### 12.4 如何优化 SliceSchedule 性能？

**优化方向**:

1. **减少 Guard 缓存大小**: 每个 ExecutionPoint 最多 10 个 GEP，可根据场景调整
2. **优化 Guard 函数**: 简化约束表达式，减少检查开销
3. **预编译常用 shape**: 对高频 shape 提前编译，减少 JIT 编译次数
4. **缓存复用**: 利用 `CompiledModelCache` 恢复已编译结果

**性能优化点**:

| 优化点 | 代码位置 | 方法 |
|--------|---------|------|
| **Guard 缓存大小** | `execution_point.h:21` | 调整 `MAX_GUARD_CACHE_COUNT` |
| **Guard 函数简化** | `guard_codegen.cc` | 减少约束数量，简化表达式 |
| **预编译** | `user_graph_ctrl.cc:64` | 使用 `cmc_.RestoreCache` |
| **缓存管理** | `compiled_model_cache.cc` | 优化缓存恢复和保存逻辑 |

---

## 13. 常见问题FAQ

### Q1: SliceSchedule 和 DynamicShapePartitioner 有什么区别？

**A**: 两者都是图拆分机制，但核心差异如下：

| 维度 | DynamicShapePartitioner | SliceSchedule |
|------|------------------------|---------------|
| **拆分时机** | 编译期 | 运行时JIT |
| **拆分依据** | Shape含-1/-2 | 符号推理完成状态 |
| **子图管理** | PartitionedCall节点 | ExecutionPoint |
| **编译方式** | 整图一次性编译 | 增量逐层编译 |
| **适用场景** | 离线编译、动静混合 | 在线推理、动态输入 |

### Q2: 为什么有些图不支持 SliceSchedule？

**A**: 主要原因：

1. **动态分档**: MultiBatchClonePass 与 SliceSchedule 机制冲突
2. **AOE模式**: 自动调优不支持 JIT 编译
3. **V1控制流算子**: 符号化不支持 V1 控制流（Switch/Merge等）
4. **资源算子**: DT_RESOURCE 不支持符号化推导

### Q3: Guard 函数是如何生成的？

**A**: Guard 函数生成流程：

1. **提取符号约束**: 从 `ShapeEnvAttr` 提取所有符号约束表达式
2. **生成C++源码**: 使用 `CodePrinter` 生成 `GetCheckResults` 和 `GuardCheckFunc` 函数
3. **编译为.so**: 使用 `g++ -shared -fPIC` 编译为动态库
4. **存储到图属性**: 将 `.so` 数据存储到图属性 `_guard_check_so_data`
5. **运行时加载**: 使用 `mmDlopen` 动态加载，`mmDlsym` 获取函数指针

### Q4: ExecutionPoint 之间如何传递数据？

**A**: 通过 `std::swap(inputs, outputs)` 实现零拷贝交换：

```cpp
while (ep != nullptr) {
  ProcessAndExecuteGraphAsync(...);  // 执行当前 slice
  
  // 输出转换为 GeTensor（用于符号推导）
  TransRtTensorToGeTensor(outputs, ge_tensors);
  
  // 获取下一个 ExecutionPoint
  order_.NextPoint(*ep, ge_tensors, ep);
  
  if (ep != nullptr) {
    std::swap(inputs, outputs);  // ← 上一张输出作为下一张输入
  }
}
```

### Q5: 为什么需要重复符号推导？

**A**: 两次符号推导有不同的目的：

- **第一次**（ExecutionOrder::AddNewSlice）：判断切图边界，决定哪些节点可以放入 sliced_graph
- **第二次**（CompileContext::Compile）：完成完整编译流程，包括自动融合、Guard生成等

虽然重复，但第二次会重置符号信息并重新推导，确保与当前输入一致。

### Q6: 如何查看 Guard 函数的内容？

**A**: 方法：

1. **查看日志**: GuardCodegen 会打印生成的源码
2. **dump图属性**: 使用 `AttrUtils::GetStr(graph, "_guard_check_so_data")` 获取 `.so` 数据
3. **反编译**: 使用反编译工具查看 `.so` 内容

### Q7: SliceSchedule 的性能瓶颈在哪里？

**A**: 主要瓶颈：

1. **JIT编译开销**: 第一次编译需要完整的编译流程
2. **Guard检查开销**: 每次执行前需要调用 Guard 函数检查
3. **Tensor转换开销**: `GertTensors2GeTensors`、`TransRtTensorToGeTensor` 等转换
4. **SetDevice重复调用**: 循环中每个 slice 都调用 `aclrtSetDevice`

优化方案：
- 预编译常用 shape
- 简化 Guard 函数
- 减少 Tensor 转换
- 移除循环中的 SetDevice

### Q8: 如何为新算子添加 SliceSchedule 支持？

**A**: 步骤：

1. **实现符号推导函数**: 实现 `InferSymbolShape` 函数
2. **注册符号推导**: 使用 `IMPL_OP_INFER_SYMBOL_SHAPE_INNER(OpType)` 注册
3. **添加 Guard 纵束**: 在符号推导函数中添加必要的约束（如 `ASSERT_SYMBOL_EQ`）
4. **编写单元测试**: 测试符号推导和 Guard 检查

示例：

```cpp
// 在算子实现文件中
graphStatus InferShape4MyOp(InferSymbolShapeContext *context) {
  auto in_shape = context->GetInputSymbolShape(0);
  auto out_shape = context->GetOutputSymbolShape(0);
  
  // 推导输出符号
  out_shape->MutableDims().push_back(in_shape->GetDim(0));
  
  // 添加 Guard 约束
  ASSERT_SYMBOL_EQ(in_shape->GetDim(0), out_shape->GetDim(0));
  
  return GRAPH_SUCCESS;
}

// 注册符号推导
IMPL_OP_INFER_SYMBOL_SHAPE_INNER(MyOp)
  .InferSymbolShape(InferShape4MyOp);
```

---

## 附录：术语表

| 术语 | 英文 | 含义 |
|------|------|------|
| **SliceSchedule** | Slice Schedule | 断图调度，运行时增量编译执行模式 |
| **JIT Executor V2** | JIT Executor V2 | JIT 执行器 V2 版本，即 SliceSchedule |
| **ExecutionPoint** | Execution Point | 执行点，一张切出来的小图 |
| **GuardedExecutionPoint** | Guarded Execution Point | 带Guard的执行点，一次编译结果+Guard函数 |
| **Guard** | Guard | 守卫函数，用于判断输入是否可复用已编译图 |
| **符号推导** | Symbolic Inference | 将动态Shape转换为符号表达式并推导 |
| **二分拆分** | Binary Partition | 将图拆分为 sliced_graph 和 remaining_graph |
| **切片子图** | Sliced Graph | 切分出来的可编译执行子图 |
| **剩余图** | Remaining Graph | 未符号推导的剩余部分 |
| **黑名单** | Blacklist | 不支持 SliceSchedule 的 graph_id 集合 |

---

**文档结束**

**推荐阅读顺序**:
1. 新手：从第1章开始，按顺序阅读
2. 架构理解者：重点阅读第2章、第7章、第8章
3. 功能开发者：重点阅读第12章、第13章
4. 调试排查者：重点阅读第11章、第13章FAQ

**相关文档**:
- [`jit_executor_v2_deep_analysis.md`](../features/jit_executor_v2_deep_analysis.md) - JIT Executor V2 深度分析
- [`infer_shape.md`](../features/infer_shape.md) - Shape 推导机制
- [`architecture.md`](../architecture.md) - GE 整体架构
- [`compiler.md`](../modules/compiler/compiler.md) - 编译器模块详解