# 性能融合 Pass 开发总结

## 一、开发性能融合 Pass 的通用步骤

1. **明确优化目标与收益假设**
   - 明确要优化的是调度开销、访存开销、算子实现选择、layout 转换，还是 shape 特定路径。
   - 先说明为什么替换后可能更快，避免只凭图结构直觉做性能优化。

2. **完成语义等价性分析**
   - 证明替换前后数学语义一致。
   - 明确 shape、dtype、format、属性、广播、transpose、量化、动态 shape 等边界。
   - 形成白名单条件：不满足条件时跳过，不做推测性泛化。

3. **实现 pass 基本逻辑**
   - 定义 pattern：描述要匹配的图结构。
   - 编写过滤条件：判断命中结构是否真的可替换。
   - 构建 replacement：生成等价替换图。
   - 做 shape 推导和合法性检查，失败时保持原图不变。

4. **完成精度验证**
   - 构建 baseline/fused 两份模型。
   - 使用相同输入对比融合前后输出。
   - 覆盖不同 dtype、shape、边界值和随机输入。
   - 精度不满足阈值时，应收窄白名单或取消该场景。

5. **完成性能验证**
   - 基于同一模型对比 baseline/fused 性能。
   - 采集执行耗时、编译耗时、OM 大小、加载耗时、任务数、内存变化等数据。
   - 覆盖多 shape、多 dtype、多芯片、多版本，形成收益/回退矩阵。

6. **建设工程与 CI 闭环**
   - 建立 pass 编译、模型生成、图结构检查、精度对比、性能对比的自动化流程。
   - CI 需要隔离 pass 安装目录，避免污染全局 run 包环境。
   - 性能 CI 需要记录芯片、驱动、CANN 版本、soc_version 等环境信息。

7. **确定发布策略**
   - 无法证明广泛收益前，只适合作为样例、实验能力或显式开关能力。
   - 若要默认发布，需要有白名单、cost model、精度门禁、性能门禁和可观测的跳过/命中原因。

## 二、当前主要问题或矛盾点

1. **性能 pass 难以完全泛化**
   - 语义等价可以泛化，但性能收益通常不能泛化。
   - 同一图变换在不同 shape、dtype、layout、芯片、算子实现和 CANN 版本下可能收益不同，甚至回退。
   - 因此性能 pass 不应默认假设“一条规则适用于所有场景”。
   - 业界对此基本形成共识：
     - 语义变换可以泛化，例如常量折叠、死代码消除、shape 等价替换。这类变换的正确性主要依赖数学等价和图依赖关系，不依赖具体硬件实现。
     - 性能变换不可无条件泛化，例如选择更优 kernel、调整 tiling、改变数据布局。这类变换的收益依赖硬件实现细节、算子实现策略、shape 分布和实际调度成本。
     - 因此性能 pass 的合理边界通常是“语义正确性先泛化，性能收益再通过白名单、cost model 或实测数据收敛”。

2. **GE 是否需要理解算子实现存在边界**
   - GE 不应直接绑定或理解每个 kernel 的内部实现，否则会破坏图编译器与算子仓的职责边界。
   - 但性能 pass 又必须知道一定的抽象性能信息，例如算子支持范围、实现类型、task 数、访存量、动态 shape 成本、硬件约束等。
   - 更合理的方式是通过稳定接口获取算子能力和性能特征，而不是在 pass 中硬编码 kernel 细节。

3. **核心矛盾链条：收益判断 -> 默认部署 -> 构建方式 -> ES API 依赖**
   - 第一层矛盾是 **pass 是否稳定有收益**。如果只在少量 shape 有收益，甚至部分 shape 回退，就不能默认开启；最多作为样例、实验能力或显式开关能力提供。
   - 第二层矛盾是 **能否默认随 run 包发布**。默认发布不仅要求精度正确，还要求广泛场景不误命中、不明显拖慢编译或执行，并且需要白名单、cost model 或实测数据支撑收益判断。
   - 第三层矛盾是 **默认发布后的构建/交付方式**。如果 pass 不默认发布，可以继续作为外置插件由用户显式编译和加载；如果要默认发布，就需要决定是作为 GE 内置能力构建，还是作为 run 包内置插件随包交付。
   - 第四层矛盾是 **ES API so 反向依赖**。当前 C++ pass 依赖 eager style API 生成的 `es_all`，`libbatch_matmul_flatten_pass.so` 需要链接 `es_all`，运行时还需要找到 `libes_all.so`。如果 pass 默认构建进 GE 包或默认随 run 包交付，就会把样例/插件侧的 ES API 生成产物反向带入 GE/run 包交付链路，带来版本兼容、ABI、符号隔离、包体积和升级耦合问题。
   - 因此整体判断顺序应是：先证明收益稳定，再决定是否默认发布；如果需要默认发布，再确定构建形态；如果选择 GE 包内置或 run 包默认交付，必须先解决 ES API so 的反向依赖问题，例如稳定 stub、静态链接、低依赖构图 API，或明确保持外置插件定位。

## 三、当前基于batch_matmul_flatten_pass已完成工作

pass目录：

```text
examples/fusion_pass/pattern_base_pass/7_batch_matmul_flatten_pass/
```

已完成内容如下：

1. **新增 C++ 融合 pass 样例**
   - 实现文件：`cpp/src/batch_matmul_flatten_pass.cpp`
   - 基于 `PatternFusionPass` 实现 pattern、条件过滤和 replacement。
   - 支持匹配 `BatchMatMulV2` 和 `BatchMatMul`。
   - 已加入基本白名单过滤：输入数量、shape 维度、dtype、transpose/adj、`offset_x` 等。
   - replacement 中已考虑静态 shape 和局部动态 shape 的 reshape 目标构造。
   - replacement 后调用 `GeUtils::InferShape` 做推导检查。

2. **新增样例编译工程**
   - `cpp/CMakeLists.txt`：编译 `libbatch_matmul_flatten_pass.so` 并安装到自定义融合 pass 目录。
   - `cpp/gen_es_api/CMakeLists.txt`：基于 run 包生成 eager style API。
   - 当前 pass 链接 `es_all`，并通过 `INSTALL_RPATH` 指向构建目录下的 `es_output/lib64`，快速验证脚本也会设置 `LD_LIBRARY_PATH` 查找 `libes_all.so`。这说明样例工程已能跑通，但 ES API so 依赖的产品化形态仍未解决。

3. **新增使用说明**
   - `cpp/README.md`：说明样例功能、目录结构、环境要求、编译方式、运行方式和 dump 图检查方法。
   - `examples/fusion_pass/pattern_base_pass/README.md` 中已增加该样例入口。

4. **新增模型生成脚本**
   - `cpp/data/gen_onnx.py`：生成用于 atc 验证的 ONNX 模型。
   - 支持通过 `--batch/--m/--k/--n` 指定 shape。

5. **新增快速验证脚本**
   - `cpp/data/quick_verify.sh`：串联 pass 编译、benchmark 编译、ONNX 生成、atc 编译、dump 图检查、性能测试和清理。
   - 可检查融合前是否存在目标节点、融合后是否出现 replacement 结构。

6. **新增性能测试程序**
   - `cpp/data/benchmark_model.cpp`：使用 ACL 加载 OM，执行 warmup 和多轮 benchmark，输出平均耗时和吞吐。

7. **当前仍未完成的闭环**
   - baseline/fused 精度对比（已基于快速验证脚本验证融合前后的精度，精度正常，未完整覆盖形成方法论）。
   - baseline/fused 性能对比（已验证部分shape会有性能回退，未找到明确规律）。
   - 尚未形成多 shape、多 dtype、多芯片、多版本收益矩阵。
   - 尚未解决 ES API so 依赖的架构方案，包括依赖是否随 pass 发布、是否进入 run 包、如何保证 ABI/版本兼容、如何避免依赖构建目录 RPATH。
   - 尚未建立可默认发布所需的 cost model、白名单数据和 CI 门禁。
