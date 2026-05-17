# aclblas 下线分析文档 —— SE Review 意见

日期: 2026-05-17
状态: SE Review 完成
评审人: aclnn SE
基于文档: `docs/superpowers/specs/2026-05-15-aclblas-deprecation-analysis.md`

---

## 总评

文档整体质量高，接口分析详尽，调用链清晰。已对照源码验证以下关键内容，确认准确：

| 验证项 | 文件 | 行号 | 结论 |
|--------|------|------|------|
| `aclTransType` / `aclComputeType` 枚举 | `acl_cblas.h` | 22-32 | 与文档一致 |
| `aclnnGemm` 仅支持 FP32/FP16/BF16 | `aclnn_gemm.cpp` | 39-40 | 与文档一致 |
| `aclnnGemm` 强制 FORMAT_ND | `aclnn_gemm.cpp` | 57-65 | 与文档一致 |
| `aclnnAddmv` 双路径 | `aclnn_addmv.cpp` | 359-367 | 与文档一致 |
| `aclblasGemmEx` lda/ldb/ldc 仅支持 -1 | `gemm_ops.cpp` | 201-208 | 与文档一致 |
| NZ 格式 block 参数 | `gemm_ops.cpp` | 24-26, 58-91 | 与文档一致 |

以下为需要修正或补充的问题。

---

## 1. `aclnnGemmV3` 不存在为公开 API（修正 §5.4 疑问 3/4）

### 问题

文档在 §5.4 疑问 3 和疑问 4 中讨论 `aclnnGemmV3` 是否适用，暗示它可能是一个公开 API。但实际源码中 **不存在 `aclnnGemmV3` 这个公开 Host API**。

### 源码验证

GemmV3 存在于 `aclnn/ops-nn/matmul/gemm_v3/` 目录，是一个内部算子节点：
- 有独立的 kernel（`gemm_v3.cpp`）、tiling（`gemmv3_tiling.cpp`）、infershape（`gemm_v3_infershape.cpp`）
- 有 `README.md` 描述其公式为 `out = alpha * (A @ B) + beta * C`
- 数据类型仅支持 **FLOAT16 / BFLOAT16**（A/B/alpha/beta），C 为 FLOAT32
- 支持 Ascend 910B、Ascend 950 等架构，**不支持** Atlas 200I/500 A2 及部分推理产品

但它 **没有** 对应的 `aclnnGemmV3GetWorkspaceSize` / `aclnnGemmV3` 公开 Host API 头文件。

### 实际使用方式

GemmV3 被 `aclnnAddmm`（`aclnn/ops-nn/matmul/mat_mul_v3/op_host/op_api/aclnn_addmm.cpp:505-508`）内部条件性调用：

```cpp
if (CheckGemmV3WithAlphaBeta(bias, matA, matB, cubeMathType) && isSupportNpuArch) {
    auto outGemmV3 = ExecGemmV3WithAlphaBetaOp(bias, matA, matB, alpha, beta, executor);
    ...
}
```

即：GemmV3 是 aclnnAddmm 内部的优化路径，不是用户可直接调用的独立接口。

### 修正建议

§5.4 疑问 3/4 应删除"aclnnGemmV3 是否适用于本项目"的表述，改为：

> **修正后的问题**：GemmV3 作为内部算子，其 in-place 累加语义（C 为 FLOAT32 输出）更贴近 aclblas 的 matrixC 原地写行为。需确认：
> 1. GemmV3 是否会被提升为公开 API？
> 2. 在 FP16/BF16 场景下，GemmV3 相比 aclnnGemm 是否有性能优势？
> 3. 如果目标硬件是 Ascend 910B/950，是否可以间接通过 aclnnAddmm 等接口利用 GemmV3 路径？

---

## 2. alpha/beta 从设备指针到 host 标量的 D2H 拷贝开销未量化

### 问题

文档 §5.1a.3 等迁移伪代码中直接使用 `hAlpha/hBeta`（host 侧值），但没有显式标注这个转换可能引入的额外开销。

### 具体分析

| 场景 | aclblas | aclnn | 新增开销 |
|------|---------|-------|---------|
| alpha/beta 为编译期常量 | 需 `aclrtMalloc` + `aclrtMemcpy` 到设备 | 直接用 float 值 | **消除**了 H2D 拷贝 |
| alpha/beta 为运行时动态计算值 | 已在设备侧 | 需 `aclrtMemcpy` **D2H** 读取值，再传入 | **新增一次 D2H 拷贝** |

对于高频调用场景（如训练循环内每次 iteration 都调 GEMV），如果 alpha/beta 是动态计算的设备侧值，每次调用需要增加一次 D2H 同步拷贝，这是**同步阻塞操作**，可能成为性能瓶颈。

### 建议

在 §5.3.2 参数传递差异表中增加一行：

| 维度 | aclblas | aclnn | 迁移影响 |
|------|---------|-------|---------|
| **alpha/beta 动态值** | 设备指针，直接传入 | 需先 D2H 拷贝到 host，再构造 host 标量 | 高频动态值场景引入同步开销 |

---

## 3. `aclnnAddmv` 的 INT8 路径性能风险需标注

### 问题

文档将 `aclblasS8gemv` 标记为"可替换"（通过 aclnnAddmv），但没有明确说明两条路径的性能差距可能很大。

### 具体分析

| | aclblasS8gemv | aclnnAddmv(INT8 路径) |
|--|--------------|---------------------|
| 计算方式 | `aclopExecuteV2("GEMM")`，可能利用 Cube 单元 INT8 加速 | 逐元素 Mul + ReduceSum，**不走 Cube 硬件** |
| 硬件利用 | Cube 矩阵乘法单元 | Scalar / Vector 单元 |
| 性能量级 | 硬件加速 | 纯软件计算，大矩阵场景可能差数倍 |

### 建议

在 §5.1 可替换接口映射表中，`aclblasS8gemv` 的可行性列增加标注：

> **可替换**（但 aclnnAddmv INT8 路径走 Mul+ReduceSum，非 Cube 加速，需性能验证）

并在 §5.3.6 数据类型支持差异中增加：

> **性能风险提示**：`aclblasS8gemv` 走底层 `aclopExecuteV2("GEMM")` 可能利用 Cube INT8 加速，而 `aclnnAddmv` 的 INT8 路径通过逐元素 Mul + ReduceSum 实现。两者性能差距可能显著，迁移后需实测对比。

---

## 4. executor 生命周期和复用策略需确认

### 问题

文档 §5.1a.4 表述 "executor 不可重复使用"、"executor 是单次执行对象"，但该描述可能不准确。

### 分析

`aclOpExecutor*` 由 `GetWorkspaceSize` 构建，内部封装了 tensor 描述符、tilling 参数等。这些参数在构造后是不可变的。需要确认：

1. 相同 shape/type 参数下，executor 是否可以多次调用 Execute 复用？
2. 如果可复用，复用次数有没有限制？
3. executor 内部是否有 workspace 地址绑定，导致每次需要重新 GetWorkspaceSize？

### 建议

待与 aclnn SE 确认后修正文档表述。如果确实可复用，§5.1a.4 的 "executor 不可重复使用" 需要改为 "executor 在相同参数配置下可复用"。

---

## 5. 缺少 bridge 层方案分析

### 问题

文档假设直接删除 aclblas 接口，所有调用方改为 aclnn。但如果存在外部业务代码依赖 `libacl_cblas.so`（§5.4 疑问 1），一个更平滑的方案是在 aclblas 内部做 bridge：

```
外部调用 aclblasGemmEx() -> 内部调用 aclnnGemm() 而非 aclopExecuteV2("GEMM")
```

### 建议

在 §5 替换方案分析中增加一个 "bridge 方案" 章节，分析：
- 将 aclblas 内部实现从 `aclopExecuteV2` 改为 `aclnnGemm` 的可行性
- alpha/beta 从设备指针到 host float 的转换在 bridge 层如何处理
- NZ 格式场景 bridge 层是否需要自动做 NZ->ND 转换
- bridge 方案的性能开销（tensor 创建/销毁、workspace 管理）

---

## 6. FP16 精度容忍度建议偏紧

### 问题

文档 §6.4 建议 FP16 场景容忍度 `1e-3`。但 §5.3.3 已明确两者计算精度语义不同：

- aclblas `HIGH_PRECISION`：FP16 -> FP32 内部计算（精度高）
- aclnn `KEEP_DTYPE`：FP16 直接在 Cube 单元计算（精度低）

这**不是简单的浮点舍入误差**，而是算法级别的精度差异。FP16 Cube 计算的误差在累加次数多时（k 值大）会显著放大。

### 建议

§6.4 测试验证方案中：

| 场景 | 原文建议 | 建议修改为 |
|------|---------|-----------|
| FP16 | `1e-3` | `1e-2` 或 `5e-3`，并注明 k 值相关的误差放大效应 |
| BF16 | —（未提及） | `1e-1`（BF16 仅 7 位尾数，Cube 计算误差更大） |
| FP32 | `1e-5` | 保持不变（两者在 FP32 场景均走 Cube FP32 路径，等价） |

---

## 7. 格式和编号小问题

| 编号 | 位置 | 问题 | 建议 |
|------|------|------|------|
| 7.1 | §5.1 表格 | 编号从 5 跳到 5a、6、6a 不够清晰 | 统一编号 1-12，或使用 "主方案/备选方案" 标注 |
| 7.2 | §5.1a.2 标题 | 标注"方案 A"但与 §5.1 行号映射关系不明显 | 在章节开头加一行 "对应 §5.1 行号 5/6/7/8" |
| 7.3 | §5.4 疑问 6 | NZ block 参数对比 aclnn 的结论缺失 | 补充 "因 aclnn 不支持 NZ 格式，无法直接对比；需通过 aclnnTransData 转换后间接使用" |

---

## 附录：GemV3 内部算子速查

| 项目 | 内容 |
|------|------|
| 源码位置 | `aclnn/ops-nn/matmul/gemm_v3/` |
| 公式 | `out = alpha * (A @ B) + beta * C` |
| A/B 数据类型 | FLOAT16, BFLOAT16 |
| C 数据类型 | FLOAT32（原地累加） |
| alpha/beta 数据类型 | FLOAT16, BFLOAT16 |
| 格式 | ND（支持连续 tensor，非连续仅支持转置场景） |
| 支持硬件 | Ascend 910B, Ascend 950 |
| 不支持硬件 | Atlas 200I/500 A2, Atlas 推理系列, Atlas 训练系列 |
| 公开 API | **不存在** `aclnnGemmV3` |
| 内部使用方 | `aclnnAddmm`（`mat_mul_v3/op_host/op_api/aclnn_addmm.cpp`） |
| 示例代码 | `gemm_v3/examples/arch35/test_aclnn_gemmv3.cpp`（include `aclnnop/level2/aclnn_gemm.h`） |
