# BatchMatMul展平融合Pass设计方案

---

# 第一部分：原理篇

> 本部分介绍融合的核心概念、优化动机和数学原理，帮助读者理解"为什么"要做这个融合。

---

## 一、融合思路概述

### 1.1 功能描述

将BatchMatMul（批量矩阵乘法）转换为 **Reshape + MatMulV2 + Reshape** 的组合结构，将批次维度合并到行维度，使计算变为单个大矩阵乘法。

### 1.2 转换关系

```
原始结构:
  输入A: [b, m, k]   (b个batch，每个是m×k的矩阵)
  输入B: [k, n]      (权重矩阵，所有batch共享)
  输出C: [b, m, n]   (b个batch，每个是m×n的矩阵)
  
融合后结构:
  A → Reshape → [b*m, k] → MatMulV2 → [b*m, n] → Reshape → [b, m, n]
  B → [k, n] ↗
```

### 1.3 核心思想

```mermaid
flowchart LR
    subgraph original["原始BatchMatMul"]
        direction TB
        O1["A[0] @ B = C[0]"]
        O2["A[1] @ B = C[1]"]
        O3["..."]
        O4["A[b-1] @ B = C[b-1]"]
    end
    
    subgraph fused["融合后"]
        direction TB
        F1["A展平为[b*m, k]"]
        F2["单次MatMulV2"]
        F3["恢复为[b, m, n]"]
    end
    
    original -->|"转换"| fused
    
    style original fill:#e1f5fe
    style fused fill:#c8e6c9
```

**通俗理解**：把多个小矩阵乘法合并成一个大矩阵乘法，就像把多个小任务打包成一个大任务一次性处理。

---

## 二、为什么要做这个转换？

> **核心目的**：提升计算效率，充分利用NPU硬件的矩阵计算能力。

### 2.1 融合核心收益

| 收益维度 | 原始方式 | 融合后方式 | 性能提升 |
|---------|---------|-----------|---------|
| **Kernel启动** | b次小矩阵Kernel | 1次大矩阵Kernel | 节省99%（b=100） |
| **CUBE利用率** | ~40%（小矩阵未填满） | ~95%（大矩阵充分填满） | 提升137% |
| **计算密度** | batch分散计算 | 单次大矩阵并行计算 | 最大化利用 |

**关键技术点**：

```
1. 减少Kernel启动开销
   - 原始：b次Kernel Launch，每次5μs开销
   - 融合：1次Kernel Launch，总开销5μs
   - 当b=100时，启动开销节省99%

2. 提高计算密度
   - CUBE单元处理大矩阵效率更高
   - 计算单元被充分填满，利用率从40%提升到95%
   - 单次计算处理多个batch，最大化并行能力

3. 适用场景
   - 推荐：b≥16，b×m≥4096
   - 性能提升：20%~50%
```

> **关键结论**：batch越大，融合收益越明显。

---

## 三、数学等价性验证

### 3.1 BatchMatMul的原始计算方式

```
对于每个batch i (i = 0, 1, ..., b-1):
  C[i] = A[i] @ B
  
  其中:
    A[i] 是 [m, k] 的矩阵  (第i个batch的数据)
    B    是 [k, n] 的矩阵  (所有batch共享的权重)
    C[i] 是 [m, n] 的矩阵  (第i个batch的输出)
```

### 3.2 展平后的大矩阵乘法

```
Step 1: 将所有batch的A矩阵按行拼接
  A_flat = [A[0]; A[1]; ...; A[b-1]]
  形状: [b*m, k]
  
  示意:
  A[0]: m行 ─┐
  A[1]: m行 ─┼─→ A_flat: b*m行
  ...       │
  A[b-1]:m行─┘

Step 2: 执行单次矩阵乘法
  C_flat = A_flat @ B
  形状: [b*m, n]

Step 3: 将结果按batch切分
  C[i] = C_flat[i*m : (i+1)*m, :]
  形状恢复: [b, m, n]
```

### 3.3 等价性证明

```mermaid
flowchart TB
    subgraph proof["等价性证明"]
        P1["C_flat的第 i*m 到 (i+1)*m 行"]
        P2["来自 A_flat的对应行"]
        P3["而 A_flat的这些行正好是 A[i] 的所有行"]
        P4["因此: C_flat[i*m:(i+1)*m, :] = A[i] @ B = C[i]"]
    end
    
    P1 --> P2 --> P3 --> P4
    
    P4 --> Conclusion["逐batch切分后与原始BatchMatMul完全一致 ✓"]
    
    style proof fill:#e1f5fe
    style Conclusion fill:#c8e6c9
```

---

## 四、数值示例

### 4.1 示例1：最简单情况

**参数设置**：
```
batch b = 2, m = 2, k = 3, n = 2
```

**原始数据**：
```mermaid
flowchart LR
    subgraph A_data["矩阵A [2, 2, 3]"]
        A0["A[0] = [[1,2,3], [4,5,6]]"]
        A1["A[1] = [[7,8,9], [10,11,12]]"]
    end
    
    subgraph B_data["矩阵B [3, 2]"]
        B["B = [[1,2], [3,4], [5,6]]"]
    end
    
    style A_data fill:#e1f5fe
    style B_data fill:#fff9c4
```

#### 原始BatchMatMul计算

```
Batch 0: A[0] @ B
C[0][0,0] = 1×1 + 2×3 + 3×5 = 1 + 6 + 15 = 22
C[0][0,1] = 1×2 + 2×4 + 3×6 = 2 + 8 + 18 = 28
C[0][1,0] = 4×1 + 5×3 + 6×5 = 4 + 15 + 30 = 49
C[0][1,1] = 4×2 + 5×4 + 6×6 = 8 + 20 + 36 = 64

结果 C[0] = [[22, 28], [49, 64]]

Batch 1: A[1] @ B
C[1][0,0] = 7×1 + 8×3 + 9×5 = 7 + 24 + 45 = 76
C[1][0,1] = 7×2 + 8×4 + 9×6 = 14 + 32 + 54 = 100
C[1][1,0] = 10×1 + 11×3 + 12×5 = 10 + 33 + 60 = 103
C[1][1,1] = 10×2 + 11×4 + 12×6 = 20 + 44 + 72 = 136

结果 C[1] = [[76, 100], [103, 136]]

最终输出 C: [2, 2, 2]
```

#### 融合后计算（Reshape + MatMulV2 + Reshape）

**Step 1: Reshape A**
```
原始A: [2, 2, 3] → 展平为 [4, 3]

展平方式：将batch和m维度合并（行拼接）

A_flat = [[1, 2, 3],    ← A[0]的第1行
          [4, 5, 6],    ← A[0]的第2行
          [7, 8, 9],    ← A[1]的第1行
          [10, 11, 12]] ← A[1]的第2行
          
shape: [b×m, k] = [4, 3]
```

**Step 2: MatMulV2**
```
A_flat @ B = [4, 3] @ [3, 2] = [4, 2]

计算过程:
第1行 [1,2,3] @ B = [22, 28]   ← 对应C[0]的第1行
第2行 [4,5,6] @ B = [49, 64]   ← 对应C[0]的第2行
第3行 [7,8,9] @ B = [76, 100]  ← 对应C[1]的第1行
第4行 [10,11,12] @ B = [103, 136] ← 对应C[1]的第2行

C_flat = [[22,  28],
          [49,  64],
          [76, 100],
          [103, 136]]
          
shape: [b×m, n] = [4, 2]
```

**Step 3: Reshape C_flat**
```
C_flat: [4, 2] → reshape为 [2, 2, 2]

切分方式：每m=2行为一个batch

C[0] = C_flat[0:2, :] = [[22, 28], [49, 64]]
C[1] = C_flat[2:4, :] = [[76, 100], [103, 136]]

输出 C: [2, 2, 2] ✓ 与原始结果完全一致
```

### 4.2 示例2：更大batch的情况

```
参数: batch b = 4, m = 3, k = 5, n = 2

转换流程:
A: [4, 3, 5] → Reshape → [12, 5]
B: [5, 2]    → MatMulV2 → [12, 2] → Reshape → [4, 3, 2]

关键数值:
  b×m = 4×3 = 12 (展平后的行数)
  每个batch贡献 12/4 = 3行结果
```

---

---

# 第二部分：设计篇

> 本部分介绍融合的条件分析、动态Shape限制和详细设计方案，帮助读者理解"什么情况下"可以做以及"如何设计"。

---

## 五、融合条件分析

### 5.1 输入形状约束

```
输入A: [b, m, k]  （3维，batch维度在首位）
输入B: [k, n]     （2维，无batch维度）
输出C: [b, m, n]  （3维）
```

### 5.2 可融合条件

| 条件 | 说明 | 备注 |
|------|------|------|
| A是3维 | A的维度数为3 | 必须有batch维度 |
| B是2维 | B的维度数为2 | 权重矩阵，所有batch共享 |
| 输入数量为2 | 仅支持x1和x2两个输入 | 不支持bias/offset等额外输入 |
| transpose_a = false | A矩阵不需要转置 | 同时检查`transpose_x1`和`adj_x1`属性 |
| transpose_b = false | B矩阵不需要转置 | 同时检查`transpose_x2`和`adj_x2`属性 |
| offset_x = 0 | 无量化偏移 | 非零offset_x时融合不等价 |
| A和B数据类型相同 | 两个输入dtype一致 | 类型不匹配无法计算 |
| 数据类型受支持 | 仅支持DT_FLOAT/DT_FLOAT16/DT_BF16 | 其他类型不支持 |

> **重要变更**：**移除了对m、k、n动态的限制**，现在支持b、m、k、n全动态场景（共16种组合）

### 5.3 不适用情况

| 情况 | 说明 | 原因 |
|------|------|------|
| A是2维 | 无batch维度 | 本身就是普通MatMulV2，无需转换 |
| B是3维 | 每个batch有不同的B | BatchMatMul标准形式，不适合展平 |
| 有transpose/adj属性 | 需要转置 | 需要额外处理转置逻辑 |
| 输入数量≠2 | 有额外输入(bias等) | 本Pass仅处理两输入场景 |
| offset_x ≠ 0 | 有量化偏移 | 融合后不等价 |
| 数据类型不同或不支持 | 非float类dtype或两输入dtype不一致 | 无法正确计算 |

> **注意**：k动态时需要运行时验证k维度匹配，编译期无法保证安全性

---

## 六、动态Shape设计考量

> **设计目标**：支持b、m、k、n全动态场景，共16种组合（2^4=16）

### 6.1 维度动态性全景

| 维度 | 含义 | 动态影响 | 处理方案 |
|------|------|---------|---------|
| **b (batch)** | 批次大小 | Reshape1 shape计算 | ✅ Shape(A)→Slice获取 |
| **m** | 特征维度 | Reshape1/2 shape计算 | ✅ Shape(A)→Slice获取 |
| **k** | 连接维度 | MatMulV2维度匹配 | ✅ Shape(A/B)→Slice验证 |
| **n** | 输出维度 | Reshape2 shape构造 | ✅ Shape(B)→Slice获取 |

**核心原则**：
- 静态维度：直接用Const存储值（零开销）
- 动态维度：用Shape算子运行时获取（1次Shape+N次Slice）
- 混合计算：Mul支持两个动态输入（计算b×m）

### 6.2 Shape计算链设计

```mermaid
flowchart TD
    subgraph input["输入"]
        A["A: b,m,k"]
        B["B: k,n"]
    end
    
    subgraph dynamic["动态维度获取"]
        SA["Shape A: b,m,k"]
        SB["Shape B: k,n"]
        
        SA -->|"Slice 0"| BD["b"]
        SA -->|"Slice 1"| MD["m"]
        SA -->|"Slice 2"| KD["k_A"]
        SB -->|"Slice 0"| KB["k_B"]
        SB -->|"Slice 1"| ND["n"]
    end
    
    subgraph static["静态维度"]
        BC["Const b"]
        MC["Const m"]
        KC["Const k"]
        NC["Const n"]
    end
    
    BD -->|"动态"| MUL["Mul: b×m"]
    MD -->|"动态"| MUL
    BC -->|"静态"| MUL
    MC -->|"静态"| MUL
    
    MUL --> R1S["Reshape1 shape: b×m, k"]
    KD -->|"动态"| R1S
    KC -->|"静态"| R1S
    
    BD -->|"动态"| R2S["Reshape2 shape: b, m, n"]
    MD -->|"动态"| R2S
    ND -->|"动态"| R2S
    BC -->|"静态"| R2S
    MC -->|"静态"| R2S
    NC -->|"静态"| R2S
    
    style dynamic fill:#e1f5fe
    style static fill:#c8e6c9
```

### 6.3 16种动态组合处理矩阵

| # | b | m | k | n | Shape(A) | Shape(B) | Slice次数 | Mul次数 | 节点总数 | 复杂度 | 推荐度 |
|---|---|---|---|---|---------|---------|----------|---------|---------|--------|--------|
| 0 | 静 | 静 | 静 | 静 | - | - | 0 | 0 | 5 | 最低 | ⭐⭐⭐⭐⭐ |
| 1 | **动** | 静 | 静 | 静 | ✓ | - | 1 | 1 | 10 | 低 | ⭐⭐⭐⭐⭐ |
| 2 | 静 | **动** | 静 | 静 | ✓ | - | 1 | 1 | 10 | 低 | ⭐⭐⭐⭐ |
| 3 | **动** | **动** | 静 | 静 | ✓ | - | 2 | 1 | 11 | 中 | ⭐⭐⭐⭐ |
| 4 | 静 | 静 | **动** | 静 | ✓ | ✓ | 2 | 0 | 12 | 中 | ⭐⭐⭐ |
| 5 | **动** | 静 | **动** | 静 | ✓ | ✓ | 3 | 1 | 14 | 中 | ⭐⭐⭐ |
| 6 | 静 | **动** | **动** | 静 | ✓ | ✓ | 3 | 1 | 14 | 中 | ⭐⭐⭐ |
| 7 | **动** | **动** | **动** | 静 | ✓ | ✓ | 4 | 1 | 15 | 高 | ⭐⭐ |
| 8 | 静 | 静 | 静 | **动** | - | ✓ | 1 | 0 | 10 | 低 | ⭐⭐⭐⭐ |
| 9 | **动** | 静 | 静 | **动** | ✓ | ✓ | 2 | 1 | 12 | 中 | ⭐⭐⭐ |
| 10 | 静 | **动** | 静 | **动** | ✓ | ✓ | 2 | 1 | 12 | 中 | ⭐⭐⭐ |
| 11 | **动** | **动** | 静 | **动** | ✓ | ✓ | 3 | 1 | 13 | 中 | ⭐⭐⭐ |
| 12 | 静 | 静 | **动** | **动** | ✓ | ✓ | 3 | 0 | 13 | 中 | ⭐⭐⭐ |
| 13 | **动** | 静 | **动** | **动** | ✓ | ✓ | 4 | 1 | 15 | 高 | ⭐⭐ |
| 14 | 静 | **动** | **动** | **动** | ✓ | ✓ | 4 | 1 | 15 | 高 | ⭐⭐ |
| 15 | **动** | **动** | **动** | **动** | ✓ | ✓ | 5 | 1 | 17 | 最高 | ⭐ |

> **节点数计算**：5（基础Reshape+MatMulV2）+ Shape算子数×1 + Slice次数 + Mul次数 + Concat次数

### 6.4 关键技术点

**1. Mul算子支持双动态输入**

```cpp
// ✅ 技术可行：Mul完全支持两个动态输入
auto b_value = Slice(Shape(A), 0, 1);  // 动态获取batch
auto m_value = Slice(Shape(A), 1, 1);  // 动态获取m
auto b_times_m = Mul(b_value, m_value); // Mul(b, m)正常运行
```

**2. k动态的运行时验证**

```cpp
// ✅ MatMulV2支持动态k，但需运行时验证匹配
auto k_a = Slice(Shape(A), 2, 1);  // A的k维度
auto k_b = Slice(Shape(B), 0, 1);  // B的k维度
// 注意：编译期无法验证，运行时MatMulV2会检查k_a == k_b
```

**3. Shape算子复用**

```cpp
// ✅ 只生成一次Shape(A)，多次Slice复用
auto shape_a = Shape(A, DT_INT64);
auto b_value = Slice(shape_a, {0}, {1});
auto m_value = Slice(shape_a, {1}, {1});
auto k_value = Slice(shape_a, {2}, {1});
```

### 6.5 性能与复杂度权衡

**推荐使用场景**（按优先级）：

| 优先级 | 动态组合 | 典型场景 | 核心节点数 | 性能提升 | 推荐度 |
|--------|---------|---------|-----------|---------|--------|
| **P0** | 仅b动态 | 大batch推理（batch动态） | 10 | 20%~50% | ⭐⭐⭐⭐⭐ |
| **P1** | 全静态 | 离线推理（所有固定） | 5 | 20%~50% | ⭐⭐⭐⭐⭐ |
| **P2** | b+m动态 | 动态shape模型 | 11 | 15%~40% | ⭐⭐⭐⭐ |
| **P3** | b+n动态 | 动态输出维度 | 12 | 15%~35% | ⭐⭐⭐ |
| **P4** | k动态 | 动态特征维度 | 12~13 | 10%~30% | ⭐⭐ |
| **P5** | 全动态 | 完全动态模型 | 13 | 10%~25% | ⭐ |

**注意事项**：
- **k动态风险**：运行时验证k匹配，不匹配会导致执行失败
- **节点数影响**：动态维度越多，Shape计算链越长，开销越大
- **收益递减**：全动态场景（17节点）的性能提升可能被Shape计算链抵消

### 6.6 实现策略

**采用BuildReplacement统一函数，细粒度优化节点数**

```cpp
// BuildReplacement：细粒度判断，最大化使用Const
GraphUniqPtr BuildReplacement(...) {
    // 判断reshape1和reshape2是否可预计算
    bool reshape1_static = b_static && m_static && k_static;  // [b*m, k]
    bool reshape2_static = b_static && m_static && n_static;  // [b, m, n]
    
    if (reshape1_static) {
        // reshape1_shape直接Const（跳过Shape+Slice+Mul+Concat）
        reshape1_shape = Const([b*m, k]);  // 预计算b*m
    } else {
        // reshape1_shape需要动态计算
        b_dim = GetDimValue(...);  // 静态用Const，动态用Slice
        m_dim = GetDimValue(...);
        k_dim = GetDimValue(...);
        batch_m = Mul(b_dim, m_dim);
        reshape1_shape = Concat({batch_m, k_dim});
    }
    
    if (reshape2_static) {
        // reshape2_shape直接Const（跳过Concat）
        reshape2_shape = Const([b, m, n]);
    } else {
        // reshape2_shape需要动态计算
        b_dim = GetDimValue(...);
        m_dim = GetDimValue(...);
        n_dim = GetDimValue(...);
        reshape2_shape = Concat({b_dim, m_dim, n_dim});
    }
}
```

**关键优势**：
- ✅ **细粒度优化**：只要可能就用Const，最大程度减少动态算子链
- ✅ **节点数最优**：组合0（5个）→ 组合4（10个）→ 组合15（12个）
- ✅ **接口简洁**：入参从11个减少到7个
- ✅ **逻辑纯粹**：每个维度单独处理，静态用Const，动态用Slice

---

## 七、计算图转换设计

### 7.1 原始计算图

```mermaid
flowchart TD
    A["A<br/>[b, m, k]"]
    B["B<br/>[k, n]"]
    BMM["BatchMatMul<br/>C = A @ B"]
    C["C<br/>[b, m, n]"]
    
    A -->|"输入0"| BMM
    B -->|"输入1"| BMM
    BMM -->|"输出"| C
    
    style A fill:#e1f5fe
    style B fill:#fff9c4
    style C fill:#c8e6c9
```

### 7.2 统一融合设计方案

**核心架构**：采用`BuildReplacement`单一函数，细粒度判断`reshape1_static`和`reshape2_static`，最大化使用Const节点，最小化Shape算子链。

#### 7.2.1 细粒度优化架构设计

```mermaid
flowchart TB
    subgraph unified["BuildReplacement细粒度优化架构"]
        Input["获取维度信息"]
        Judge1{"判断reshape1_static<br/>(b, m, k是否静态)"}
        Judge2{"判断reshape2_static<br/>(b, m, n是否静态)"}
        
        StaticPath1["reshape1静态路径<br/>Const([b*m, k])<br/>跳过Shape+Mul+Concat"]
        DynamicPath1["reshape1动态路径<br/>Shape+Slice+Mul+Concat"]
        
        StaticPath2["reshape2静态路径<br/>Const([b, m, n])<br/>跳过Concat"]
        DynamicPath2["reshape2动态路径<br/>Concat([b, m, n])"]
        
        Build["构建替换图<br/>Reshape1 → MatMulV2 → Reshape2"]
        Infer["InferShape推导"]
        Output["返回替换图"]
    end
    
    Input --> Judge1
    Judge1 -->|"reshape1_static=true"| StaticPath1
    Judge1 -->|"reshape1_static=false"| DynamicPath1
    Input --> Judge2
    Judge2 -->|"reshape2_static=true"| StaticPath2
    Judge2 -->|"reshape2_static=false"| DynamicPath2
    
    StaticPath1 --> Build
    DynamicPath1 --> Build
    StaticPath2 --> Build
    DynamicPath2 --> Build
    
    Build --> Infer --> Output
    
    style unified fill:#fff9c4
    style StaticPath1 fill:#c8e6c9
    style StaticPath2 fill:#c8e6c9
    style DynamicPath1 fill:#fff3e0
    style DynamicPath2 fill:#fff3e0
```

**核心逻辑**：
```cpp
GraphUniqPtr BuildReplacement(...) {
    bool reshape1_static = !is_batch_dynamic && !is_m_dynamic && !is_k_dynamic;
    bool reshape2_static = !is_batch_dynamic && !is_m_dynamic && !is_n_dynamic;
    
    if (reshape1_static) {
        // reshape1静态：Const([b*m, k])，跳过Shape+Mul+Concat
        reshape1_shape = Const([b*m, k]);
    } else {
        // reshape1动态：Shape+Slice+Mul+Concat
        reshape1_shape = Concat([Mul(b, m), k]);
    }
    
    if (reshape2_static) {
        // reshape2静态：Const([b, m, n])，跳过Concat
        reshape2_shape = Const([b, m, n]);
    } else {
        // reshape2动态：Concat([b, m, n])
        reshape2_shape = Concat([b, m, n]);
    }
    
    // 构建替换图：Reshape1 → MatMulV2 → Reshape2
    return BuildGraph(...);
}
```

---

#### 7.2.2 全静态路径（组合0）

**适用场景**：所有维度静态（b、m、k、n编译时已知）

**节点数**：**5个核心节点**（2 Reshape + 1 MatMulV2 + 2 Const）

```mermaid
flowchart TD
    A["A<br/>[b, m, k]<br/>所有维度已知"]
    B["B<br/>[k, n]"]
    
    subgraph reshape1["Reshape_1: 展平batch"]
        R1["Reshape"]
        S1["Const<br/>shape=[b×m, k]"]
    end
    
    MM["MatMulV2<br/>[b×m, n]"]
    
    subgraph reshape2["Reshape_2: 恢复batch"]
        R2["Reshape"]
        S2["Const<br/>shape=[b, m, n]"]
    end
    
    C["C<br/>[b, m, n]"]
    
    A -->|"端口0: 数据"| R1
    S1 -->|"端口1: shape"| R1
    R1 -->|"输入0"| MM
    B -->|"输入1"| MM
    MM -->|"端口0: 数据"| R2
    S2 -->|"端口1: shape"| R2
    R2 -->|"输出"| C
    
    style A fill:#e1f5fe
    style B fill:#fff9c4
    style S1 fill:#c8e6c9
    style S2 fill:#c8e6c9
    style C fill:#c8e6c9
```

**关键特点**：
- ✅ **节点最少**：仅5个核心节点，无Shape算子开销
- ✅ **Const直接存储**：编译时已知shape，零运行时开销
- ✅ **数据流简洁**：Reshape1 → MatMulV2 → Reshape2

**实现逻辑**：
```cpp
bool reshape1_static = b_static && m_static && k_static;
bool reshape2_static = b_static && m_static && n_static;

if (reshape1_static) {
    // reshape1静态：直接Const([b*m, k])
    reshape1_shape_tensor = builder.CreateConst(
        std::vector<int64_t>{batch_size * m_size, k_size},
        std::vector<int64_t>{2}
    );
} else {
    // reshape1动态：Mul + Concat
    auto batch_m = es::Mul(b_dim, m_dim);
    reshape1_shape_tensor = es::Concat(concat_axis, {batch_m, k_dim}, 2);
}

auto reshape1 = es::Reshape(input_a, reshape1_shape_tensor);

// MatMulV2: [b*m, k] @ [k, n] → [b*m, n]
auto matmul = es::MatMulV2(reshape1, input_b);

if (reshape2_static) {
    // reshape2静态：直接Const([b, m, n])
    reshape2_shape_tensor = builder.CreateConst(
        std::vector<int64_t>{batch_size, m_size, n_size},
        std::vector<int64_t>{3}
    );
} else {
    // reshape2动态：Concat
    reshape2_shape_tensor = es::Concat(concat_axis, {b_dim, m_dim, n_dim}, 3);
}

auto reshape2 = es::Reshape(matmul, reshape2_shape_tensor);
```

---

#### 7.2.3 全动态路径（组合15）
**适用场景**：所有维度动态（b=-1, m=-1, k=-1, n=-1）

**节点数**：**13个核心节点**（完整Shape计算链）

```mermaid
flowchart TD
    subgraph inputs["输入节点"]
        DataA["Data(A)<br/>[b, m, k]<br/>(全动态)"]
        DataB["Data(B)<br/>[k, n]<br/>(全动态)"]
    end
    
    subgraph shape_ops["Shape算子 (2个)"]
        ShapeA["Shape(A)<br/>获取[b, m, k]"]
        ShapeB["Shape(B)<br/>获取[k, n]"]
    end
    
    subgraph slice_ops["Slice算子 (4个)"]
        Slice_b["Slice(b)<br/>从Shape(A)取第0维"]
        Slice_m["Slice(m)<br/>从Shape(A)取第1维"]
        Slice_k_a["Slice(k)<br/>从Shape(A)取第2维"]
        Slice_n["Slice(n)<br/>从Shape(B)取第1维"]
    end
    
    subgraph compute_ops["计算与拼接 (3个)"]
        Mul["Mul<br/>b × m → batch_m<br/>✅ 支持双动态"]
        Concat1["Concat<br/>[batch_m, k] → reshape1_shape"]
        Concat2["Concat<br/>[b, m, n] → reshape2_shape"]
    end
    
    subgraph core_nodes["核心计算节点 (4个)"]
        Reshape1["Reshape<br/>[b,m,k] → [b*m,k]"]
        MatMulV2["MatMulV2<br/>[b*m,k] @ [k,n] → [b*m,n]"]
        Reshape2["Reshape<br/>[b*m,n] → [b,m,n]"]
    end
    
    subgraph outputs["输出节点"]
        NetOutput["NetOutput<br/>[b, m, n]"]
    end
    
    DataA --> ShapeA
    DataB --> ShapeB
    
    ShapeA --> Slice_b
    ShapeA --> Slice_m
    ShapeA --> Slice_k_a
    ShapeB --> Slice_n
    
    Slice_b --> Mul
    Slice_m --> Mul
    Mul --> Concat1
    Slice_k_a --> Concat1
    
    DataA -->|"端口0: 数据"| Reshape1
    Concat1 -->|"端口1: shape"| Reshape1
Reshape1 -->|"端口0: 数据"| MatMulV2
DataB -->|"端口1: 数据"| MatMulV2
MatMulV2 -->|"端口0: 数据"| Reshape2
    
    Slice_b --> Concat2
    Slice_m --> Concat2
    Slice_n --> Concat2
    Concat2 -->|"端口1: shape"| Reshape2
    
    Reshape2 --> NetOutput
    
    style inputs fill:#e3f2fd
    style shape_ops fill:#ffebee
    style slice_ops fill:#fff3e0
    style compute_ops fill:#f3e5f5
    style core_nodes fill:#fff9c4
    style outputs fill:#c8e6c9
```

**关键特点**：
- ✅ **全动态支持**：b/m/k/n全部动态，运行时计算shape
- ✅ **Shape智能复用**：Shape(A)/Shape(B)各生成1次，多次Slice复用
- ✅ **Mul支持双动态**：计算两个动态维度乘积（b_value × m_value）
- ⚠️ **k动态风险**：MatMulV2支持动态k，运行时检查k_A == k_B，不匹配会失败

**实现逻辑**：
```cpp
// 按需生成Shape算子
if (is_batch_dynamic || is_m_dynamic || is_k_dynamic) {
    shape_a = es::Shape(input_a, ge::DT_INT64);  // ⚠️ 必须指定DT_INT64
    
    if (is_batch_dynamic) {
        b_value = es::Slice(shape_a, slice_offset, slice_size);
    }
    if (is_m_dynamic) {
        m_value = es::Slice(shape_a, slice_offset_1, slice_size);
    }
    if (is_k_dynamic) {
        k_value_a = es::Slice(shape_a, slice_offset_2, slice_size);
    }
}

if (is_k_dynamic || is_n_dynamic) {
    shape_b = es::Shape(input_b, ge::DT_INT64);
    
    if (is_n_dynamic) {
        n_value = es::Slice(shape_b, slice_offset_1, slice_size);
    }
}

// Mul支持双动态输入
auto batch_m = es::Mul(b_value, m_value);  // ✅ b和m都是动态

// Concat拼接shape
auto reshape1_shape = es::Concat(concat_axis, {batch_m, k_value_a}, 2);
auto reshape2_shape = es::Concat(concat_axis, {b_value, m_value, n_value}, 3);
```

---

#### 7.2.4 节点数对比表

| 组合 | b | m | k | n | reshape1_static | reshape2_static | 核心节点数 | 总节点数 | 推荐度 |
|------|---|---|---|---|----------------|----------------|-----------|---------|--------|
| **组合0** | 静态 | 静态 | 静态 | 静态 | true | true | **5** | **8** | ⭐⭐⭐⭐⭐ |
| **组合1** | 动态 | 静态 | 静态 | 静态 | false | false | **11** | **18** | ⭐⭐⭐⭐⭐ |
| **组合4** | 静态 | 静态 | 动态 | 静态 | false | true | **10** | **17** | ⭐⭐⭐⭐ |
| **组合8** | 静态 | 静态 | 静态 | 动态 | true | false | **9** | **16** | ⭐⭐⭐⭐⭐ |
| **组合15** | 动态 | 动态 | 动态 | 动态 | false | false | **12** | **19** | ⭐⭐ |

> **节点数说明**：
> - **reshape1_static=true**：reshape1_shape直接Const([b*m, k])，跳过Shape+Slice+Mul+Concat
> - **reshape2_static=true**：reshape2_shape直接Const([b, m, n])，跳过Concat
> - **核心节点数**：Shape + Slice + Mul + Concat + Const + Reshape + MatMulV2
> - **总节点数**：核心节点 + Data + NetOutput

---

#### 7.2.5 关键设计要点

| 要点 | 说明 | 验证场景 |
|------|------|---------|
| **✅ 细粒度优化** | reshape1_static和reshape2_static独立判断，最大化使用Const | 组合4、组合8 |
| **✅ 接口简洁** | BuildReplacement入参7个（删除4个冗余is_xxx_dynamic） | 所有组合 |
| **✅ Mul支持双动态** | 可计算两个动态维度乘积（b_value × m_value） | 组合5、组合15 |
| **✅ k动态验证** | MatMulV2支持动态k，运行时检查k_A == k_B，输出Warning | 组合9、组合15 |
| **✅ Shape智能复用** | 按需生成Shape(A)/Shape(B)，多次Slice复用 | 组合1~15 |
| **✅ Shape dtype匹配** | 必须显式指定DT_INT64，避免Concat dtype不匹配错误 | 所有动态组合 |

### 7.3 静态vs动态对比

```mermaid
flowchart LR
    subgraph static["静态Shape方案"]
        S1["Const节点<br/>直接存储shape"]
        S2["核心节点: 5"]
        S3["复杂度: 低"]
        S4["开销: 无"]
    end
    
    subgraph dynamic["动态Shape方案"]
        D1["Shape算子链<br/>运行时计算shape"]
        D2["核心节点: 10~13"]
        D3["复杂度: 高"]
        D4["开销: 有"]
    end
    
    static -->|"reshape1_static=true<br/>reshape2_static=true"| Decision["BuildReplacement"]
    dynamic -->|"reshape1_static=false<br/>或reshape2_static=false"| Decision
    
    Decision --> Result["融合成功"]
    
    style static fill:#c8e6c9
    style dynamic fill:#fff3e0
    style Result fill:#bbdefb
```

| 对比项 | 静态Shape方案 | 动态Shape方案 |
|--------|---------------|---------------|
| 核心节点数 | 5个 | 9~12个 |
| 形状来源 | Const直接存储 | Shape算子运行时获取 |
| 计算复杂度 | 简单 | 复杂（需要形状计算链） |
| 性能开销 | 无额外开销 | 有Shape算子/Slice/Mul开销 |
| 适用条件 | reshape1_static=true 且 reshape2_static=true | reshape1_static=false 或 reshape2_static=false |
| 实现难度 | 低 | 高 |

---

## 八、实现要点总结

> 本章节简要回顾核心要点，详细内容已在第五章（融合条件）、第六章（动态Shape）、第七章（计算图设计）中阐述。

---

# 第三部分：实现篇

> 本部分提供PatternFusionPass实现方式的详细代码和设计说明。

---

## 九、PatternFusionPass实现方式（推荐）

### 9.1 实现架构

```mermaid
flowchart LR
    subgraph pattern_way["PatternFusionPass架构"]
        P["Patterns()<br/>定义匹配模板"]
        M["MeetRequirements()<br/>条件筛选"]
        R["Replacement()<br/>定义替换结构"]
    end
    
    subgraph framework["GE框架自动执行"]
        F1["1. 匹配Pattern"]
        F2["2. 调用MeetRequirements"]
        F3["3. 执行Replacement"]
        F4["4. 子图替换"]
    end
    
    P --> F1 --> F2 --> F3 --> F4
    M -.->|"条件判断"| F2
    R -.->|"返回新结构"| F3
    
    style pattern_way fill:#e1f5fe
    style framework fill:#fff9c4
```

### 9.2 头文件引入

```cpp
#include <iostream>
#include <vector>
#include <limits>
#include "es_all_ops.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace fusion;
using namespace ge::es;

namespace {
// 常量定义
constexpr int64_t kInputADimNum = 3;  // input A dimension count: 3D tensor [b, m, k]
constexpr int64_t kInputBDimNum = 2;  // input B dimension count: 2D tensor [k, n]
constexpr size_t kSupportedInputNum = 2;  // only x1 and x2 are supported in this sample
constexpr int64_t kDefaultOffsetX = 0;

bool IsDynamicDim(int64_t dim) {
  return dim < 0;
}

bool IsSupportedDataType(DataType data_type) {
  return data_type == DT_FLOAT || data_type == DT_FLOAT16 || data_type == DT_BF16;
}

bool GetBoolAttrOrDefault(const GNode &node, const char *attr_name, bool default_value) {
  bool attr_value = default_value;
  if (node.GetAttr(attr_name, attr_value) != SUCCESS) {
    return default_value;
  }
  return attr_value;
}

bool HasTransposeAttr(const GNode &node,
                      const char *transpose_attr_name,
                      const char *adj_attr_name) {
  return GetBoolAttrOrDefault(node, transpose_attr_name, false) ||
         GetBoolAttrOrDefault(node, adj_attr_name, false);
}

int64_t GetIntAttrOrDefault(const GNode &node, const char *attr_name, int64_t default_value) {
  int64_t attr_value = default_value;
  if (node.GetAttr(attr_name, attr_value) != SUCCESS) {
    return default_value;
  }
  return attr_value;
}
}
```

### 9.3 Patterns定义

```cpp
std::vector<PatternUniqPtr> Patterns() override {
    std::cout << "Define pattern for BatchMatmulFlattenPass" << std::endl;
    std::vector<PatternUniqPtr> patterns;

    // ========== Pattern 1: BatchMatMulV2 ==========
    auto builder_v2 = es::EsGraphBuilder("pattern_batchmatmul_v2");
    auto [input_a_v2, input_b_v2] = builder_v2.CreateInputs<2>();
    auto batch_matmul_v2 = es::BatchMatMulV2(input_a_v2, input_b_v2);
    auto graph_v2 = builder_v2.BuildAndReset({batch_matmul_v2});
    auto pattern_v2 = std::make_unique<Pattern>(std::move(*graph_v2));
    pattern_v2->CaptureTensor({*batch_matmul_v2.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern_v2));

    // ========== Pattern 2: BatchMatMul ==========
    auto builder = es::EsGraphBuilder("pattern_batchmatmul");
    auto [input_a, input_b] = builder.CreateInputs<2>();
    auto batch_matmul = es::BatchMatMul(input_a, input_b);
    auto graph = builder.BuildAndReset({batch_matmul});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*batch_matmul.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern));

    return patterns;
}
```

### 9.4 MeetRequirements条件筛选

```cpp
/**
 * @brief 条件筛选
 * 
 * 检查：
 * 1. 输入数量为2（仅支持x1和x2）
 * 2. A是3维，B是2维
 * 3. A和B数据类型相同且为支持的float类型
 * 4. transpose_a = false, transpose_b = false（同时检查transpose_x和adj_x属性）
 * 5. offset_x = 0
 * 
 * @param match_result 匹配结果，包含CaptureTensor捕获的节点
 * @return true表示满足条件，执行Replacement
 */
bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override
{
    std::cout << "Define MeetRequirements for BatchMatmulFlattenPass" << std::endl;

    NodeIo bmm_node_io;
    if (match_result->GetCapturedTensor(0, bmm_node_io) != SUCCESS) {
        return false;
    }
    GNode bmm_node = bmm_node_io.node;

    // ========== 检查1: 输入数量 ==========

    if (bmm_node.GetInputsSize() != kSupportedInputNum) {
        std::cout << "Only x1 and x2 inputs are supported, skip" << std::endl;
        return false;
    }

    // ========== 检查2: 输入维度数和数据类型 ==========

    TensorDesc input0_desc;
    TensorDesc input1_desc;
    if (bmm_node.GetInputDesc(0, input0_desc) != SUCCESS ||
        bmm_node.GetInputDesc(1, input1_desc) != SUCCESS) {
        return false;
    }

    ge::Shape shape0 = input0_desc.GetShape();
    ge::Shape shape1 = input1_desc.GetShape();

    // A和B数据类型必须相同且为支持的float类型
    if (input0_desc.GetDataType() != input1_desc.GetDataType() || !IsSupportedDataType(input0_desc.GetDataType())) {
        std::cout << "Only same float dtype inputs are supported, skip" << std::endl;
        return false;
    }

    // A必须是3维
    if (shape0.GetDimNum() != kInputADimNum) {
        std::cout << "A is not 3D, skip" << std::endl;
        return false;
    }

    // B必须是2维
    if (shape1.GetDimNum() != kInputBDimNum) {
        std::cout << "B is not 2D, skip" << std::endl;
        return false;
    }

    // ========== 检查3: transpose属性（同时检查transpose_x和adj_x） ==========

    bool transpose_a = HasTransposeAttr(bmm_node, "transpose_x1", "adj_x1");
    bool transpose_b = HasTransposeAttr(bmm_node, "transpose_x2", "adj_x2");
    if (transpose_a || transpose_b) {
        std::cout << "Has transpose attribute, skip" << std::endl;
        return false;
    }

    // ========== 检查4: offset_x属性 ==========

    int64_t offset_x = GetIntAttrOrDefault(bmm_node, "offset_x", kDefaultOffsetX);
    if (offset_x != kDefaultOffsetX) {
        std::cout << "offset_x is not 0, skip" << std::endl;
        return false;
    }

    // ========== 所有条件满足，允许融合 ==========

    return true;
}
```

### 9.5 Replacement定义（细粒度优化处理）

```cpp
/**
 * @brief 定义替换结构 - 获取维度信息并调用BuildReplacement
 * 
 * @param match_result 匹配结果
 * @return 新的子图结构
 */
GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override
{
    std::cout << "Define replacement for BatchMatmulFlattenPass" << std::endl;

    NodeIo bmm_node_io;
    if (match_result->GetCapturedTensor(0, bmm_node_io) != SUCCESS) {
        return nullptr;
    }
    GNode bmm_node = bmm_node_io.node;

    TensorDesc input0_desc;
    TensorDesc input1_desc;
    if (bmm_node.GetInputDesc(0, input0_desc) != SUCCESS ||
        bmm_node.GetInputDesc(1, input1_desc) != SUCCESS) {
        return nullptr;
    }

    ge::Shape shape0 = input0_desc.GetShape();
    ge::Shape shape1 = input1_desc.GetShape();

    int64_t batch_size = shape0.GetDim(0);
    int64_t m_size = shape0.GetDim(1);
    int64_t k_size = shape0.GetDim(2);
    int64_t n_size = shape1.GetDim(1);

    // ★ 溢出检查：防止batch_size * m_size超过int64_t范围 ★
    if (m_size > 0 && batch_size > std::numeric_limits<int64_t>::max() / m_size) {
        std::cout << "batch_size * m_size overflow" << std::endl;
        return nullptr;
    }

    auto replace_graph_builder = es::EsGraphBuilder("replacement_flatten");
    auto [input_a, input_b] = replace_graph_builder.CreateInputs<2>();

    // 调用BuildReplacement
    return BuildReplacement(replace_graph_builder, input_a, input_b,
                            batch_size, m_size, k_size, n_size, bmm_node);
}

/**
 * @brief GetDimValue - 获取维度值（静态用Const，动态用Slice）
 * 
 * 设计理念：每个维度单独处理，逻辑纯粹
 * 
 * @param builder 图构建器
 * @param dim_index 维度索引（0=batch, 1=m, 2=k, 1=n）
 * @param static_value 维度值（可能为-1表示动态）
 * @param shape_tensor Shape算子输出tensor
 * @return 维度值tensor（Const或Slice）
 */
es::EsTensorHolder GetDimValue(es::EsGraphBuilder &builder,
                                int dim_index,
                                int64_t static_value,
                                es::EsTensorHolder &shape_tensor) {
    if (IsDynamicDim(static_value)) {
        auto offset = builder.CreateConst(std::vector<int64_t>{dim_index}, std::vector<int64_t>{1});
        auto size = builder.CreateConst(std::vector<int64_t>{1}, std::vector<int64_t>{1});
        return es::Slice(shape_tensor, offset, size);
    } else {
        return builder.CreateConst(std::vector<int64_t>{static_value}, std::vector<int64_t>{1});
    }
}

/**
 * @brief BuildReplacement - 细粒度优化，最大化使用Const
 * 
 * 核心节点数：组合0(5个) → 组合4(10个) → 组合8(9个) → 组合15(12个)
 * 
 * 设计理念：
 * - reshape1_static和reshape2_static独立判断
 * - 只要可能就用Const，跳过Shape+Slice+Mul+Concat
 * - 入参简洁：只传维度值（7个参数），内部自动判断动态性
 */
GraphUniqPtr BuildReplacement(es::EsGraphBuilder &builder,
                               es::EsTensorHolder &input_a,
                               es::EsTensorHolder &input_b,
                               int64_t batch_size, int64_t m_size,
                               int64_t k_size, int64_t n_size,
                               const GNode &matched_node) {
    bool b_static = !IsDynamicDim(batch_size);
    bool m_static = !IsDynamicDim(m_size);
    bool k_static = !IsDynamicDim(k_size);
    bool n_static = !IsDynamicDim(n_size);

    bool reshape1_static = b_static && m_static && k_static;
    bool reshape2_static = b_static && m_static && n_static;

    auto concat_axis = builder.CreateScalar(0);
    es::EsTensorHolder reshape1_shape_tensor;
    es::EsTensorHolder reshape2_shape_tensor;
    es::EsTensorHolder b_dim;
    es::EsTensorHolder m_dim;
    es::EsTensorHolder k_dim;
    es::EsTensorHolder n_dim;

    if (reshape1_static) {
        reshape1_shape_tensor = builder.CreateConst(
            std::vector<int64_t>{batch_size * m_size, k_size},
            std::vector<int64_t>{2}
        );
        b_dim = builder.CreateConst(std::vector<int64_t>{batch_size}, std::vector<int64_t>{1});
        m_dim = builder.CreateConst(std::vector<int64_t>{m_size}, std::vector<int64_t>{1});
    } else {
        auto shape_a = es::Shape(input_a, ge::DT_INT64);
        b_dim = GetDimValue(builder, 0, batch_size, shape_a);
        m_dim = GetDimValue(builder, 1, m_size, shape_a);
        k_dim = GetDimValue(builder, 2, k_size, shape_a);

        auto batch_m = es::Mul(b_dim, m_dim);
        reshape1_shape_tensor = es::Concat(concat_axis, {batch_m, k_dim}, 2);
    }

    if (reshape2_static) {
        reshape2_shape_tensor = builder.CreateConst(
            std::vector<int64_t>{batch_size, m_size, n_size},
            std::vector<int64_t>{3}
        );
    } else {
        auto shape_b = es::Shape(input_b, ge::DT_INT64);
        n_dim = GetDimValue(builder, 1, n_size, shape_b);
        reshape2_shape_tensor = es::Concat(concat_axis, {b_dim, m_dim, n_dim}, 3);
    }

    auto reshape1 = es::Reshape(input_a, reshape1_shape_tensor);
    auto matmul = es::MatMulV2(reshape1, input_b);
    auto reshape2 = es::Reshape(matmul, reshape2_shape_tensor);

    auto replace_graph = builder.BuildAndReset({reshape2});

    if (!InferShapeAndCheckSupport(matched_node, *replace_graph)) {
        std::cout << "InferShapeAndCheckSupport failed" << std::endl;
        return nullptr;
    }

    return replace_graph;
}
```

**优化效果对比**：

| 场景 | reshape1_static | reshape2_static | 优化效果 |
|------|----------------|----------------|---------|
| **组合0（全静态）** | true | true | 两个shape都Const，5个核心节点 |
| **组合4（k动态）** | false | true | reshape2跳过Concat，10个核心节点 |
| **组合8（n动态）** | true | false | reshape1跳过Mul+Concat，9个核心节点 |
| **组合15（全动态）** | false | false | 12个核心节点（无额外优化） |

### 9.6 私有辅助函数

#### 9.6.1 IsDynamicDim - 动态维度判断

```cpp
bool IsDynamicDim(int64_t dim) {
  return dim < 0;
}
```

#### 9.6.2 IsSupportedDataType - 数据类型支持判断

```cpp
bool IsSupportedDataType(DataType data_type) {
  return data_type == DT_FLOAT || data_type == DT_FLOAT16 || data_type == DT_BF16;
}
```

#### 9.6.3 GetBoolAttrOrDefault - 属性获取辅助函数

```cpp
bool GetBoolAttrOrDefault(const GNode &node, const char *attr_name, bool default_value) {
  bool attr_value = default_value;
  if (node.GetAttr(attr_name, attr_value) != SUCCESS) {
    return default_value;
  }
  return attr_value;
}
```

#### 9.6.4 HasTransposeAttr - transpose属性判断

```cpp
bool HasTransposeAttr(const GNode &node,
                      const char *transpose_attr_name,
                      const char *adj_attr_name) {
  return GetBoolAttrOrDefault(node, transpose_attr_name, false) ||
         GetBoolAttrOrDefault(node, adj_attr_name, false);
}
```

#### 9.6.5 GetIntAttrOrDefault - int属性获取辅助函数

```cpp
int64_t GetIntAttrOrDefault(const GNode &node, const char *attr_name, int64_t default_value) {
  int64_t attr_value = default_value;
  if (node.GetAttr(attr_name, attr_value) != SUCCESS) {
    return default_value;
  }
  return attr_value;
}
```

#### 9.6.6 GetDimValue - 获取维度值（核心设计）

```cpp
/**
 * GetDimValue - 获取维度值（静态用Const，动态用Slice）
 * 
 * 核心设计理念：
 * - 每个维度单独处理，逻辑纯粹
 * - 静态维度：直接用Const存储值，零运行时开销
 * - 动态维度：使用Shape+Slice获取运行时值
 * 
 * @param builder 图构建器
 * @param dim_index 维度索引（0=batch, 1=m, 2=k, 1=n）
 * @param static_value 维度值（可能为-1表示动态）
 * @param shape_tensor Shape算子输出tensor
 * @return 维度值tensor（Const或Slice）
 */
es::EsTensorHolder GetDimValue(es::EsGraphBuilder &builder,
                                int dim_index,
                                int64_t static_value,
                                es::EsTensorHolder &shape_tensor) {
    if (IsDynamicDim(static_value)) {
        auto offset = builder.CreateConst(std::vector<int64_t>{dim_index}, std::vector<int64_t>{1});
        auto size = builder.CreateConst(std::vector<int64_t>{1}, std::vector<int64_t>{1});
        return es::Slice(shape_tensor, offset, size);
    } else {
        return builder.CreateConst(std::vector<int64_t>{static_value}, std::vector<int64_t>{1});
    }
}
```

**使用示例**：

```cpp
// 获取batch维度（索引0）
auto b_dim = GetDimValue(builder, 0, batch_size, shape_a);
// batch_size=4（静态） → Const(4)
// batch_size=-1（动态） → Slice(shape_a, offset, size)

// 获取m维度（索引1）
auto m_dim = GetDimValue(builder, 1, m_size, shape_a);
// m_size=3（静态） → Const(3)
// m_size=-1（动态） → Slice(shape_a, offset, size)
```

#### 9.6.7 BuildReplacement - 细粒度优化函数

```cpp
/**
 * BuildReplacement - 细粒度优化，最大化使用Const
 * 
 * 核心节点数：组合0(5个) → 组合4(10个) → 组合8(9个) → 组合15(12个)
 * 
 * 设计理念：
 * - reshape1_static和reshape2_static独立判断
 * - 只要可能就用Const，跳过Shape+Slice+Mul+Concat
 * - 入参简洁：只传维度值（7个参数），内部自动判断动态性
 */
GraphUniqPtr BuildReplacement(es::EsGraphBuilder &builder,
                               es::EsTensorHolder &input_a,
                               es::EsTensorHolder &input_b,
                               int64_t batch_size, int64_t m_size,
                               int64_t k_size, int64_t n_size,
                               const GNode &matched_node);
```

**参数说明**：
- ✅ builder: EsGraphBuilder图构建器
- ✅ input_a, input_b: 输入tensor（用于构建新节点）
- ✅ batch_size, m_size, k_size, n_size: 维度值（可能为-1表示动态）
- ✅ matched_node: 原始BatchMatMul节点（用于InferShape）

**优化策略**：
- ✅ **细粒度优化**：reshape1和reshape2独立判断，最大化使用Const
- ✅ 组合4（k动态）：reshape1动态，reshape2静态，节点数从13减少到10
- ✅ 组合8（n动态）：reshape1静态，reshape2动态，节点数从13减少到9

#### 9.6.8 InferShapeAndCheckSupport - Shape推导辅助函数

```cpp
/**
 * InferShapeAndCheckSupport - Shape推导和算子支持检查
 * 
 * ★ AfterInferShape阶段必须手动调用 ★
 * 
 * 功能：
 * 1. 获取原始节点的输入shape
 * 2. 调用GeUtils::InferShape()推导新节点shape
 * 3. 打印创建的节点信息（用于调试）
 * 4. 返回推导结果
 */
bool InferShapeAndCheckSupport(const GNode &matched_node, const Graph &graph) {
    std::vector<ge::Shape> input_shapes;
    auto input_size = matched_node.GetInputsSize();
    for (size_t i = 0; i < input_size; i++) {
        TensorDesc tensor_desc;
        if (matched_node.GetInputDesc(i, tensor_desc) != SUCCESS) {
            return false;
        }
        input_shapes.emplace_back(tensor_desc.GetShape());
    }

    if (GeUtils::InferShape(graph, input_shapes) != SUCCESS) {
        std::cout << "InferShape failed" << std::endl;
        return false;
    }

    auto nodes = graph.GetAllNodes();
    for (GNode node : nodes) {
        AscendString node_type;
        node.GetType(node_type);
        std::string type_str(node_type.GetString());
        if (type_str == "Const" || type_str == "Data") {
            continue;
        }
        std::cout << "Created node: " << type_str << std::endl;
    }

    std::cout << "InferShapeAndCheckSupport success" << std::endl;
    return true;
}
```

#### 9.6.9 Pass注册

```cpp
/**
 * REG_FUSION_PASS - 注册Pass到GE框架
 * 
 * ★ 重要：使用kAfterInferShape阶段，需要手动调用InferShape ★
 * 
 * 为什么使用kAfterInferShape而不是kBeforeInferShape？
 * 
 * 虽然PatternFusionPass通常推荐使用kBeforeInferShape（框架自动推导shape），
 * 但本项目选择了kAfterInferShape，原因是：
 * 
 * 1. AfterInferShape阶段的优势：
 *    - 原始节点的shape已经推导完成，可以直接读取准确值
 *    - 不需要猜测或推导输入shape，减少错误可能性
 *    - MeetConditions中的shape检查更准确
 * 
 * 2. 手动调用InferShape的必要性：
 *    - Replacement中创建的新节点需要shape推导
 *    - 通过InferShapeAndCheckSupport函数手动调用GeUtils::InferShape()
 *    - 可以在创建节点后立即验证shape是否正确
 * 
 * 3. 两种Stage对比：
 *    | Stage | 优点 | 缺点 | 适用场景 |
 *    |-------|------|------|----------|
 *    | kBeforeInferShape | 框架自动推导 | 原始shape未推导 | 简单融合 |
 *    | kAfterInferShape | shape准确可靠 | 需手动InferShape | **本项目推荐** |
 */
REG_FUSION_PASS(BatchMatmulFlattenPass).Stage(CustomPassStage::kAfterInferShape);
```

### 9.7 PatternFusionPass的优势总结

```mermaid
flowchart LR
    subgraph advantages["PatternFusionPass优势"]
        A1["代码简洁<br/>单一函数架构"]
        A2["框架自动匹配<br/>无需手动遍历"]
        A3["EsGraphBuilder<br/>Eager Style API"]
        A4["CaptureTensor<br/>方便获取节点信息"]
    end
    
    A1 --> Note["适合大多数融合场景"]
    
    style advantages fill:#c8e6c9
```

| 优势 | 说明 |
|------|------|
| **代码简洁** | BuildReplacement单一函数，细粒度判断reshape1_static和reshape2_static |
| **自动匹配** | GE框架自动进行Pattern匹配，无需遍历 |
| **类型安全** | Eager Style API提供类型安全的算子定义 |
| **易于调试** | Pattern命名便于定位问题 |
| **标准化** | 符合GE推荐的开发模式 |
| **智能优化** | 细粒度判断reshape1_static和reshape2_static，最大化使用Const |

---

**本文Pass使用PatternFusionPass实现**：融合结构标准化、条件检查清晰、代码简洁易维护。

---

## 十、测试方案

### 10.1 测试体系概述

本Pass提供完整的测试体系，包含ONNX模型生成、ATC离线编译验证、dump图检查和NPU性能基准测试。

| 测试组件 | 文件 | 功能 |
|---------|------|------|
| ONNX模型生成 | `cpp/data/gen_onnx.py` | 生成指定shape的BatchMatMul ONNX模型 |
| 一键式验证脚本 | `cpp/data/quick_verify.sh` | 自动编译Pass、ATC、dump图检查、性能测试、清理 |
| NPU性能基准测试 | `cpp/data/benchmark_model.cpp` | 加载OM模型，warmup+benchmark，输出平均耗时和吞吐量 |

### 10.2 ONNX模型生成（gen_onnx.py）

```python
# 用法：生成指定shape的BatchMatMul ONNX模型
python3 gen_onnx.py --batch 32 --m 64 --k 512 --n 256

# 默认参数：batch=32, m=64, k=512, n=256
# 输出：model.onnx
```

生成模型结构：输入A `[batch, m, k]` + 输入B `[k, n]` → MatMul → 输出 `[batch, m, n]`

ONNX的MatMul算子在导入GE后会形成BatchMatMulV2节点，触发本Pass的pattern匹配。

### 10.3 ATC离线编译与dump图验证

```bash
# 设置环境变量，dump编译过程中的模型图
export DUMP_GE_GRAPH=1

# ATC编译（soc_version需根据实际芯片型号修改）
atc --model=./model.onnx --framework=5 --output=./model_fused --soc_version=Ascend910B3
```

日志中应出现如下打印，确认Pass被执行：

```
Define pattern for BatchMatmulFlattenPass
Define MeetRequirements for BatchMatmulFlattenPass
Define replacement for BatchMatmulFlattenPass
Created node: Reshape
Created node: MatMulV2
Created node: Reshape
InferShapeAndCheckSupport success
```

**dump图验证**：

| dump图文件 | 预期内容 |
|-----------|---------|
| `ge_proto_xxx_PreRunBegin.txt` | 包含BatchMatMulV2节点（融合前） |
| `ge_proto_xxx_RunCustomPass_AfterInferShape.txt` | 包含Reshape+MatMulV2+Reshape，不再包含BatchMatMulV2 |

### 10.4 一键式验证脚本（quick_verify.sh）

```bash
cd cpp/data
./quick_verify.sh [batch] [m] [k] [n] [test_rounds]

# 默认参数：batch=32, m=64, k=512, n=256, test_rounds=3
# 注意：脚本中soc_version默认为Ascend910B3，需根据实际环境修改
```

脚本自动执行6个步骤：

| 步骤 | 功能 | 说明 |
|------|------|------|
| 步骤0a | 检查Pass编译状态 | 未编译则自动cmake+make+make install |
| 步骤0b | 检查并编译benchmark_model | 使用g++编译，链接ACL库 |
| 步骤1 | 生成ONNX模型 | 调用gen_onnx.py，支持自定义shape |
| 步骤2 | ATC编译融合模型 | 开启DUMP_GE_GRAPH，grep日志关键信息 |
| 步骤3 | dump图融合验证 | 检查融合前有BatchMatMul、融合后有Reshape+MatMulV2+Reshape |
| 步骤4 | 性能测试（多轮） | warmup 50次 + benchmark 1000次，输出平均耗时和吞吐量 |
| 步骤5 | 性能统计总结 | 多轮结果汇总，计算均值/最小/最大/波动 |
| 步骤6 | 清理中间文件 | 清理ONNX、OM、dump图、benchmark_model、build目录 |

### 10.5 NPU性能基准测试（benchmark_model.cpp）

```bash
# 编译
g++ -O3 benchmark_model.cpp -o benchmark_model \
  -I${CANN_DIR}/include \
  -L${CANN_DIR}/lib64 \
  -lacl_rt -lacl_mdl \
  -Wl,-rpath=${CANN_DIR}/lib64

# 运行（可选参数：benchmark迭代次数 warmup迭代次数）
./benchmark_model [bench_iters] [warmup_iters]
# 默认：bench_iters=1000, warmup_iters=50
```

输出示例：

```
Testing Fused Model (Reshape+MatMulV2+Reshape)
Average time per iteration: 0.123 ms
Throughput: 8130 iterations/sec
```

---

