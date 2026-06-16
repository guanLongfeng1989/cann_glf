# GE 图引擎课程大纲 — 用户视角下的 GE 能力与实践

## 课程定位

面向 GE 使用者（模型部署工程师、推理应用开发者、算子/Pass 扩展开发者），围绕 GE 对外暴露的能力与接口进行系统讲解，帮助用户掌握"如何用好 GE"而非"GE 内部如何实现"。每课聚焦一个完整能力闭环，让用户学完后能独立完成某项工作。

---

## 第一篇：基础闭环（4课） — "怎么跑起来"

### 第1课：GE 是什么 — 全栈定位与核心概念

| 内容 | 要点 |
|------|------|
| 昇腾全栈中的 GE | CANN 异构计算架构中，GE 是连接 AI 框架与昇腾芯片的图编译器+执行器 |
| GE 的两大职责 | **编译**：将模型转换为昇腾可执行的 OM；**执行**：在设备上加载和运行 OM |
| 两条使用路径 | **离线路径**：ATC 编译模型文件 → OM → ACL 推理部署；**在线路径**：GeSession 实时构图编译执行 |
| 框架驱动路径 | PyTorch → TorchAir → GE / TensorFlow → TF Adapter → GE（GE 作为 backend 透明运行，本课程不深入） |
| 用户视角的核心数据流 | 模型/构图 → GE 编译 → OM/编译产物 → GE 执行 → 硅片计算 |

**参考资料**：昇腾官网"什么是GE图引擎"、`docs/architecture/architecture.md`

### 离线与在线的典型应用场景

| 路径 | 典型场景 | 为什么适合 |
|------|----------|------------|
| 离线：ATC + ACL | 云端/边缘推理服务部署 | 模型结构固定，可提前编译 OM，部署时只需加载执行，稳定性和启动路径清晰 |
| 离线：ATC + ACL | 视觉模型批量推理，如 ResNet、YOLO、OCR | 输入规格相对固定，适合静态 Shape 或动态分档编译，运行时开销低 |
| 离线：ATC + ACL | 大模型推理服务中的固定图部署 | 编译产物可独立分发，支持权重、算子二进制、执行流等资源统一打包 |
| 离线：ATC + ACL | 设备侧独立部署 | 不依赖前端训练框架运行时，只依赖 CANN/ACL 即可执行 |
| 在线：GeSession | 框架适配路径，如 PyTorch/TorchAir、TensorFlow Adapter | 框架运行时驱动 GE 编译执行，用户不需要手动导出模型和调用 ATC |
| 在线：GeSession | 训练或需要梯度迭代的场景 | Session 可管理图生命周期并支持迭代执行，更适合训练闭环 |
| 在线：GeSession | 动态构图、动态图转静态图后的即时编译执行 | 图由程序实时构建，适合框架内部 backend 或实验性图执行 |
| 在线：GeSession | 需要在一个进程中管理多张图的应用 | 单 Session 可添加、编译、运行、移除多张图，控制粒度更细 |

### 第2课：AscendIR — 用户构图的基础概念

| 内容 | 要点 |
|------|------|
| 图的三大元素 | Graph（图容器）、Node（算子节点）、Tensor（张量数据） |
| Tensor 描述 | shape、dtype、format 是构图时最常关注的属性 |
| 静态 Shape vs 动态 Shape | 静态Shape图编译产物可直接下沉执行；动态Shape图需要运行时 shape 推导与地址刷新 |
| 算子生态 | GE 不定义算子实现，算子来自独立算子仓；自定义算子通过 AscendC 开发并注册入图 |

**参考资料**：昇腾官网"Tensor/Node/Graph"页

### 第3课：离线推理闭环 — ATC 编译与 ACL 推理

| 内容 | 要点 |
|------|------|
| ATC 基础用法 | `atc --model=xxx.onnx --soc_version=Ascend910B1` 编译 OM 的完整流程 |
| 输入输出配置 | `--input_shape`、`--output_type` 指定模型输入输出规格 |
| OM 产物理解 | OM 是 GE 编译的最终产物，包含算子二进制、权重、执行流信息 |
| ACL 模型加载 | `aclmdlLoadFromFile` / `aclmdlLoadFromMem` / `aclmdlLoadFromFileWithMem` |
| ACL 模型执行 | `aclmdlExecute` 同步执行 / `aclmdlExecuteAsync` 配合 stream 异步执行 |
| 输入输出管理 | `aclmdlDesc` 获取模型规格；`aclmdlDataset` 构造输入输出数据集 |

**实验**：使用 ATC 将 ResNet50 ONNX 模型编译为 OM，再用 ACL 加载推理

**参考资料**：昇腾官网 ATC 使用指南、ACL 推理开发文档

### 第4课：在线执行闭环 — GeSession 构图与执行

| 内容 | 要点 |
|------|------|
| GeSession 生命周期 | `Init` → `AddGraph` → `BuildGraph` → `RunGraph` → `Finalize` |
| 构图 API | 使用 GE API 构建 AscendIR 计算图：添加 Node、设置 Tensor 描述、连接数据边/控制边 |
| 图编译与执行 | `BuildGraph` 触发编译，`RunGraph` 触发执行，支持同步与异步模式 |
| 多图管理 | 单 Session 可管理多张图，支持图的动态添加与移除 |
| 训练支持 | GeSession 支持梯度迭代，可用于在线训练场景 |

**参考资料**：`examples/gesession/`、昇腾官网"GeSession 接口"文档

### 路径对比：什么时候用哪条？

| 维度 | ATC + ACL（离线） | GeSession（在线） |
|------|-------------------|-------------------|
| 场景 | 模型部署推理 | 训练、在线推理、动态构图 |
| 编译时机 | 预编译，产物可持久化 | 实时编译，Session 内完成 |
| 执行控制 | ACL API，简单稳定 | Session API，灵活可控 |
| 多图支持 | 每个OM独立 | 单Session管理多图 |
| 训练能力 | 不支持 | 支持梯度迭代 |

---

## 第二篇：图编译（5课） — "怎么编译我的图"

### 第5课：图的构建与输入 — AscendIR 构图与 Parser 解析

| 内容 | 要点 |
|------|------|
| GeSession 构图 API | 通过 API 构建 AscendIR：创建 Graph、添加 Node、设置 OpDesc/TensorDesc、连接 Anchor |
| Parser 解析流程 | ONNX/.pb/Caffe/MindSpore 模型文件 → Parser → AscendIR → 进入 GE 编译 |
| 图结构要素对编译的影响 | Node 类型决定引擎选择；Tensor shape/format 决定内存与格式推导路径；控制边约束执行顺序 |
| 子图概念 | ComputeGraph 可包含子图（如 If/While 等控制流算子产生的子图） |

**参考资料**：`docs/architecture/modules/graph_metadef/ascend-ir.md`

### 第6课：编译过程配置 — 融合/精度/buffer/stream 等选项

| 内容 | 要点 |
|------|------|
| 融合开关文件 | `--fusion_switch_file` 逐项控制每类融合的启用/关闭 |
| 常见融合 pattern | Conv+BN、MatMul+Add、Softmax+Dropout 等典型融合组合 |
| 混合精度配置 | `--precision_mode` 控制算子执行精度（FP16/FP32/混合精度） |
| 内存优化配置 | `--buffer_optimize` 控制内存复用策略（l1_optimize 等） |
| 流分配配置 | `--stream_max_parallel_num` 控制最大并行流数 |
| SuperKernel 开关 | `--enable_super_kernel` 将同流顺序 kernel 合并为大 kernel |
| 算子编译缓存 | 编译缓存机制避免重复编译相同算子，加速增量编译 |
| 编译日志与 dump | `--debug_level` 控制日志级别；`--dump_level` 导出编译中间图 |
| GeSession BuildGraph 配置 | GeSession 编译时的选项映射与配置方式 |

### 第7课：编译产物配置 — OM 结构/外置权重/SO in OM/模型缓存

| 内容 | 要点 |
|------|------|
| OM 产物结构 | OM 文件内部组织：算子二进制、权重数据、执行流、Task 序列 |
| 外置权重（External Weight） | `--external_weight` 将权重从 OM 分离到独立文件，减小 OM 体积、支持权重独立更新 |
| SO in OM | GE 自动将算子依赖的 SO 打包入 OM，实现自包含部署，无需额外算子库 |
| 模型缓存（Model Cache） | 相同模型重复编译时复用缓存，避免重复编译开销 |

**参考资料**：`docs/architecture/features/external_weight.md`、`docs/architecture/features/so_in_om.md`、`docs/architecture/features/model_cache.md`

### 第8课：动态 Shape 编译 — 分档机制全流程

| 内容 | 要点 |
|------|------|
| 为什么需要动态 Shape | NLP 变长序列、视觉动态分辨率等场景，输入 shape 在推理时变化 |
| 动态分档机制 | 预编译多个 shape 档位，运行时按实际 shape 匹配档位执行 |
| ATC 动态配置 | `--dynamic_batch_size`、`--dynamic_dims`、`--dynamic_image_size` 使用方法 |
| 档位选择策略 | 运行时如何自动匹配最佳档位、档位命中的判断逻辑 |
| 档位未命中回退 | 无匹配档位时的执行路径与性能影响 |
| 动态 Shape 对性能的影响 | 档位数量与编译耗时的关系、动态Shape vs 静态Shape 编译路径差异 |

**参考资料**：`docs/architecture/features/dynamic_gear.md`

**实验**：编译一个支持动态 batch 的 OM 模型并验证档位选择

### 第9课：扩展编译能力 — 自定义算子入图 + 自定义融合 Pass

**Part A：自定义算子入图**

| 内容 | 要点 |
|------|------|
| 为什么需要自定义算子 | 业务特有算子不在 GE 内置算子库中，需要自行开发并接入 GE 图编译流程 |
| AscendC 开发流程 | 算子原型定义 → InferShape 实现 → Kernel 实现 → 注册打包 |
| 算子注册入图 | 通过 OpsKernelInfoStore 注册算子信息，GE 编译时自动识别与调用 |
| 算子编译对接 | 自定义算子可通过 OpCompiler 接口对接 GE 的算子编译流程 |
| 入图 vs aclnn | 同一算子定义同时支持"入图"（GE 编译执行）和"aclnn"（单算子 API 调用）两种场景 |

**实验**：开发一个 AscendC 自定义算子并注册入 GE 图编译

**参考资料**：昇腾官网"算子入图（GE）开发"、`examples/custom_op/`

**Part B：自定义融合 Pass 开发**

| 内容 | 要点 |
|------|------|
| 为什么需要自定义 Pass | 业务特有的算子组合需要专属融合策略，GE 内置 Pass 无法覆盖 |
| Pass 插入点 | `BeforeInferShape` / `AfterStage1` / `BeforeBuild` 三个注册时机 |
| Pattern 匹配开发 | 定义融合 pattern、匹配图中节点组合、替换为融合算子 |
| 融合算子配合 | 融合后需有对应的融合算子实现（AscendC 或内置算子） |
| Pass 注册与加载 | 编译为 SO 后通过配置加载到 ATC 或 GeSession 编译流程 |

**实验**：开发一个自定义融合 Pass 并在 ATC 编译中生效

**参考资料**：`examples/fusion_pass/融合Pass开发指南.md`

---

## 第三篇：模型执行与优化（2课） — "怎么高效执行"

### 第10课：静态 Shape 执行 — TaskSink 下沉与整图优化

**用户感知的执行全流程：**

ACL 加载 → TaskSink 预下发 → 一次 rtModelExecute 触发全图执行 → 零拷贝回传输出

**TaskSink 为什么快：**

- 编译期已完成：内存编排、Tiling 计算、流分配
- 运行时只需一个 launch，设备自主调度全图算子
- Host 与 Device 交互极少，Host 开销接近零

**静态 Shape 下 GE 的执行优化技术：**

| 优化技术 | 机制 | 用户可配 |
|----------|------|----------|
| 整图内存规划 | 编译期地址固化，运行时零开销内存管理 | `--buffer_optimize` |
| 多流并发执行 | 编译期流分配 → 运行时硬件自动并行调度 | `--stream_max_parallel_num` |
| 权重合并加载 | 分散权重合并为连续内存，加载更高效 | 编译期自动 |
| SuperKernel | 同流顺序 kernel 合并为大 kernel，减少调度切换 | `--enable_super_kernel` |
| 零拷贝 I/O | 用户输入输出直接映射设备内存，避免 Host-Device 搬运 | `aclmdlLoadFromFileWithMem` |

**零拷贝 I/O 详细：**

| 内容 | 要点 |
|------|------|
| 零拷贝原理 | 用户输入输出内存直接映射到设备侧，避免数据搬运 |
| 使用方式 | `aclmdlLoadFromFileWithMem` 用户指定设备内存，推理时零拷贝直传 |
| 内存对齐要求 | 零拷贝内存需满足设备侧对齐约束（如 32 字节对齐） |
| 适用场景 | 大模型推理、高吞吐场景 |

**参考资料**：`docs/architecture/features/known_shape_executor.md`、`docs/architecture/features/zero_copy.md`

**能力闭环："我理解静态执行为什么快，并能验证优化效果"**

### 第11课：动态 Shape 执行 — Host 调度与运行时优化

**用户感知的执行全流程：**

ACL 加载 → 运行时设置实际 shape → 档位匹配 → 地址刷新 → Host 逐算子调度 → 输出回传

**动态 Shape 执行的核心机制：**

- ComputeGraph → ExecuteGraph（Lowering）：编译期将计算图转换为可执行的执行图
- 每个算子拆分为多个 Host Kernel：InferShape → Tiling → AllocMemHbm → Launch
- Host 与 Device 异步并行：Host 下发下一算子时 Device 执行上一算子

**Host Bound vs Device Bound：**

| 类型 | 特征 | 优化方向 |
|------|------|----------|
| Host Bound | Host 下发慢于 Device 执行，Device 等待 | 优化 Host 调度 |
| Device Bound | Device 执行慢于 Host 下发 | 优化 Device 计算 |
| 大模型特征 | 多为 Host Bound | Host 调度优化是关键 |

**GE 动态 Shape 执行优化技术：**

| 优化技术 | 机制 | 用户可配 | 效果 |
|----------|------|----------|------|
| Host 缓存（默认启用） | Tiling 结果缓存，相同参数复用跳过 Tiling 函数 | 默认启用，通过 Profiling 观察命中情况 | 大模型 Tiling 开销降低 50%+ |
| Host CPU 多核并发（三级流水） | 一级：InferShape+Tiling → 二级：内存分配/释放 → 三级：Launch 下发 | `export MAX_RUNTIME_CORE_NUMBER=3` | 三级流水并发，上一级时间被下一级掩盖 |
| 小 Shape 算子 Host 执行（默认启用） | 小 Shape 算子留在 Host 执行，避免下发开销；解决值依赖算子断流水 | 默认启用 | LLaMA2 约 650+ 算子刷新，吞吐提升 5% |
| 算子融合 | 减少 Host Kernel 总数 → 减少下发次数 | `--fusion_switch_file` | 动态场景动机：减少 Host 下发次数；静态场景动机：减少 kernel 调度 |

**与静态 Shape 的性能差异：**

- Host 调度开销：逐算子下发 vs 一次 launch
- 地址刷新开销：运行时按实际 shape 更新
- 档位匹配开销：运行时选择档位
- Host Bound 场景下差距更显著

**参考资料**：昇腾官网"深度解读昇腾CANN动态Shape图调度加速技术"、`docs/architecture/features/unknown_shape_executor.md`

**能力闭环："我理解动态执行路径、识别 Host Bound、配置优化并验证效果"**

---

## 课程配套资源

| 资源类型 | 内容 |
|----------|------|
| 官网资料 | 昇腾社区"图开发"编程指南：GE 概念、ATC 使用、ACL 推理、算子入图、融合 Pass |
| 官网技术文章 | 动态Shape图调度加速、模型下沉技术、多流并行技术、内存复用技术、计算图优化技术 |
| 示例代码 | `examples/` 下 ACL 推理、自定义算子、融合 Pass、GeSession、离线编译 |
| 架构文档 | `docs/architecture/` 供深入理解原理时参考（非必修） |

---

## 学习路径建议

```
必修路径（全部11课）：
  基础闭环（1-4课）→ 图编译（5-9课）→ 模型执行与优化（10-11课）

快速推理路径（侧重部署推理）：
  1-4课 + 6-7课 + 10课

扩展开发路径（侧重算子/Pass）：
  1-4课 + 5课 + 9课

深度路径：
  全部11课 + 按需阅读 docs/architecture/ 下的架构文档理解内部原理
```
