# 简介

## 目的

本文档描述 GE（Graph Engine）Host CPU 调度优化特性的软件需求和设计。面向 GE 编译器开发者、TF adapter 开发者、TorchAir 开发者以及评审人员。

## 范围

本文档包括：
- Host CPU 调度优化在 TF adapter 在线场景和 TorchAir（PyTorch 适配层）场景下的前端标记方案
- **与 GE 已有 HostcpuEngineUpdatePass 机制的衔接设计**
- HostcpuEngineUpdatePass 后处理：对符合条件的 Data 节点标记 `_host_tensor_as_model_input`
- V1 Hybrid Executor 和 RT2 Lowering 对 `_host_tensor_as_model_input` 的适配   -------- 【主要修改点】

本文档不包括：
- 静态 shape 场景的 host CPU 调度优化
- RT1.0 静态执行器的支持
- 离线 ATC 编译场景的 TF Data 节点标记

# 总体概述

## 软件概述

### 项目介绍

GE（Graph Engine）是华为 CANN 的图引擎，面向昇腾 AI 处理器的高性能图编译器和执行器。本需求是对 GE 已有 Host CPU 调度优化能力的扩展——通过在前端适配层补齐 `_host_tensor` 属性标记，使能 host CPU 调度优化在推荐网络等动态 shape 场景下生效。

### 产品环境介绍

GE 处于 CANN 软件栈的中间层，上游是前端适配层（TF adapter、TorchAir），下游是 Ascend AI 处理器。GE 自身包含编译器和执行器两部分，执行器有 RT1.0（静态执行器）和 RT2.0（动态执行器）两个版本。

```
┌──────────────────────────────────────────────┐
│  用户应用 (PyTorch / TensorFlow)              │
├──────────────────────────────────────────────┤
│  前端适配层                                    │
│  ├─ TF Adapter (tensorflow_data_parser)       │
│  └─ TorchAir (torchair.ge._ge_graph)          │
├──────────────────────────────────────────────┤
│  GE (Graph Engine)                            │
│  ├─ 编译器                                    │
│  │   ├─ Parser → Preprocess → GraphOptimize   │
│  │   ├─ EnginePlacer → HostcpuEngineUpdatePass│
│  │   ├─ EnginePartitioner → Build             │
│  │   └─ 编译产物 (OM)                         │
│  ├─ 执行器 RT1.0（静态执行器）                 │
│  │   └─ DavinciModel → Task 调度               │
│  └─ 执行器 RT2.0（动态执行器）                 │
│      └─ Lowering → ExeGraph 执行              │
├──────────────────────────────────────────────┤
│  Ascend AI 处理器                              │
└──────────────────────────────────────────────┘
```

## 软件功能

在推荐网络的动态 shape 调度场景下，shape 计算类小算子（Gather、Unsqueeze、Concat 等）被调度到 device 上执行。这些算子计算量很小，在 device 上执行很快，反而从 host 下发的 launch 成为瓶颈。   【host bound】

GE 已有 `HostcpuEngineUpdatePass` 机制可将此类算子迁移到 host CPU 执行，但由于前端适配层未在 Data 节点上设置 `_host_tensor` 属性，导致该优化的 BFS 传播无法启动。

**本需求的功能：**

1. TF adapter 在线场景下为 Data 节点标记 `_host_tensor=true`
2. TorchAir 路径下为 scalar tensor 和 CPU tensor 的 Data 节点标记 `_host_tensor=true`
3. 确保标记后 HostcpuEngineUpdatePass 的 BFS 传播能正确启动并覆盖 shape 计算链
4. HostcpuEngineUpdatePass BFS 完成后，对 `host_exe_ops_` 中的 Data 节点标记 `_host_tensor_as_model_input=true`
5. V1 Hybrid Executor 在执行期对标记的 Data 节点跳过 H2D 拷贝，保持 host placement
6. RT2 Lowering 对标记的 Data 节点设置 `kOnHost` placement，使 host consumer 零拷贝、device consumer 运行时 H2D

## 设计约束

- **仅支持动态 shape 场景**（HostcpuEngineUpdatePass 的 `IsDynamicGraph()` 检查限制）
- 仅支持 RT2.0 执行器（`ENABLE_RUNTIME_V2` 环境变量检查限制）
- 复用已有的图级别 option 开关控制，允许用户通过 `optimizationSwitch` 关闭 host CPU 调度优化（参考 XLA 的 `xla_disable_automatic_host_compute_offload` 设计）

## 假设和依赖关系

| 依赖项 | 说明 |
|--------|------|
| TorchAir 团队 | TorchAir 是外部组件（`https://gitcode.com/Ascend/torchair`），需配合实现 FP2 |
| HostcpuEngineUpdatePass | 已有 BFS 传播逻辑不变，本需求新增后处理步骤标记 `_host_tensor_as_model_input` |
| HostCPU 引擎算子注册 | 算子必须在 `DNN_VM_HOST_CPU_OP_STORE` 中有注册（由 opp 算子包提供） |
| V1 Hybrid Executor | 需适配 `_host_tensor_as_model_input` 属性，跳过标记 Data 的 H2D 拷贝 |
| RT2 Lowering | 需适配 `_host_tensor_as_model_input` 属性，设置 Data 节点 `kOnHost` placement |

# Host CPU 调度优化需求分析&设计

## 整体介绍

本需求是**扩展型特性**（extension），扩展 GE 已有的 HostcpuEngineUpdatePass host CPU 调度优化机制。改动涵盖前端适配层标记、编译器 Pass 后处理、V1 Executor 输入处理和 RT2 Lowering placement 适配四个层面。

### 问题根因

在推荐网络中，典型的图结构为：

```
Data (前端直接传入的 shape 数据)
  → Gather → Unsqueeze → Concat → ... → Reshape(shape_input)
```

`HostcpuEngineUpdatePass` 的 BFS 传播需要从 anchor 节点开始。预期中 Reshape 的 shape 来源应追溯到 `Shape` 算子（属于 `kHostExecOp`，是 anchor），但实际场景中追溯到的源头是一个 `Data` 节点。该 Data 节点没有 `_host_tensor=true` 属性，`IsAnchorOp` 返回 false，BFS 无法启动。

### 解决思路

分两层解决：

1. **编译期**：前端适配层为符合条件的 Data 节点设置 `_host_tensor=true` 属性，使 BFS 能从这些 Data 节点启动，将 shape 计算链上的小算子迁移到 host CPU 执行。BFS 完成后，对 `host_exe_ops_` 中的 Data 节点追加标记 `_host_tensor_as_model_input=true`，语义为"此 Data 应保持 host placement 作为模型输入，执行器不应将其拷贝到 device"。

2. **执行期**：V1 Hybrid Executor 在 Init 阶段收集标记的 Data index 集合，Execute 时对这些 index 跳过 H2D 拷贝；RT2 Lowering 对标记的 Data 节点直接设置 `kOnHost` placement，使 host consumer 零拷贝（`ShareFrom`），device consumer 通过 copy 表 `(kOnHost, kOnDeviceHbm) → HostToDeviceHbm` 运行时 H2D。

**标记策略**：Data 在 `host_exe_ops_` 中即标记（作为 anchor 必然在）。无论下游 consumer 在 host 还是 device，标记后总拷贝数始终 ≤ 不标记：

| 场景 | 不标记 | 标记 |
|------|--------|------|
| 全 host consumer | H2D + D2H = 2 次 | 0 次 |
| 混合 consumer（host + device） | H2D + D2H = 2 次 | 仅 H2D = 1 次 |
| 全 device consumer（不在 host_exe_ops_） | H2D = 1 次 | 不标记，H2D = 1 次 |

## 功能需求

### TF adapter 在线场景 Data 节点标记

1. 介绍

   TF adapter 在线场景下，所有 Placeholder（映射为 Data 节点）统一设置 `_host_tensor=true` 属性。TF 的 tensor 默认都在 host 侧，因此可以统一打标。

2. 输入

   - TF 模型中的 Placeholder 节点（映射为 GE 的 Data 节点）
   - `ParserContext.run_mode` 标识当前编译模式

3. 处理

   在 `TensorFlowDataParser::ParseParams()` 方法中，`ParseShape()` 调用之后：
   - 检查 `GetParserContext().run_mode == RunMode::ONLY_PRE_CHECK`（在线场景）
   - 若为在线场景，调用 `AttrUtils::SetBool(op_def, ATTR_NAME_HOST_TENSOR, true)`

4. 输出

   Data 节点的 OpDesc 上携带 `_host_tensor=true` 属性，传递给下游 HostcpuEngineUpdatePass 消费

### TorchAir scalar/CPU tensor Data 节点标记

1. 介绍

   TorchAir 在 FX Graph → GE Graph 转换阶段，为 scalar tensor（dim=0）和 CPU tensor（device=cpu）的 Data 节点设置 `_host_tensor=true` 属性。

2. 输入

   - PyTorch FX Graph 中的 placeholder 节点
   - `meta_outputs` 携带的 tensor 元信息（dtype、shape、device）

3. 处理

   TorchAir 使用自有 Protobuf 图构建系统（非 GE ES 接口），核心文件为 `_ge_graph.py` 和 `fx2ge_converter.py`。

   在 `_ge_graph.py` 的 `Data()` 函数中，当 `placement == "CPU"` 时自动设置 `_host_tensor`：

   ```python
   def Data(*, index, dtype, shape=None, format="ND", placement, node_name=None):
       op = get_default_ge_graph().op.add()
       op.type = "Data"
       op.name = next_unique_name(node_name, "Data")
       op.attr["index"].i = index

       # CPU placement 的 Data 节点标记 _host_tensor
       if placement == "CPU":
           op.attr["_host_tensor"].b = True

       # ... 后续不变
   ```

   `parse_input()` 中已有 placement 判定逻辑：
   - SymInt 输入（scalar）：始终 `placement='CPU'` → 自动覆盖
   - Tensor 输入：`meta_outputs.device.type == 'cpu'` → `placement='CPU'` → 自动覆盖

4. 输出

   CPU placement 的 Data 节点的 Protobuf OpDef 上携带 `attr["_host_tensor"].b = True`

### 跨子图 host data 传播

1. 介绍

   确保 `_host_tensor` 标记后，HostcpuEngineUpdatePass 的跨子图传播机制能正确覆盖 PartitionedCall 和控制流子图场景。

2. 处理

   无需改动 GE 代码。已有机制覆盖：
   - `FindHostDataOfPartitionCall()`：跨 PartitionedCall 传播 host data
   - `FindHostDataOfSubgraph()`：跨控制流子图（If/Case/While）传播 host data
   - `FindHostInputOfControlV2Node()`：递归处理控制流子图

   前端正确设置 `_host_tensor` 后，这些机制自动生效。

### 图级别 option 开关控制

1. 介绍

   复用 GE 已有的图级别 option 机制控制 HostcpuEngineUpdatePass 是否执行。该机制已在 `HostcpuEngineUpdatePass` 中实现，无需新增代码。

2. 输入

   - 图级别 option：`optimizationSwitch`，值为 `"HostShapeOptimizationPass:on"` 或 `"HostShapeOptimizationPass:off"`
   - 优化级别（OoLevel）：O0/O1 默认关闭，O2/O3 默认开启

3. 处理

   `HostcpuEngineUpdatePass::Run()` 入口处的开关检查逻辑（已有实现）：

   ```cpp
   Status HostcpuEngineUpdatePass::Run(ComputeGraphPtr graph) {
     // 1. 优先检查用户显式配置的 optimizationSwitch
     bool cut_off_water_flow_enable = false;
     Status status = PassOptionUtils::CheckIsPassEnabled(kCutOffWaterFlowPassName, cut_off_water_flow_enable);
     if (status == SUCCESS && cut_off_water_flow_enable) {
       GELOGI("Hostcpu engine update open when cut off water flow flag is true.");
     } else if (status == SUCCESS && !cut_off_water_flow_enable) {
       GELOGI("Hostcpu engine update close when cut off water flow flag is false.");
       return SUCCESS;  // 用户显式关闭，跳过 pass
     } else {
       // 2. 未显式配置时，按 OoLevel 默认值
       std::string opt_value;
       status = GetThreadLocalContext().GetOo().GetValue(kHostcpuEngineUpdatePass, opt_value);
       if (opt_value == "false") {
         GELOGI("Hostcpu engine update close in current level.");
         return SUCCESS;  // O0/O1 默认关闭，跳过 pass
       }
       // 3. 检查 RT2.0 开关
       // ... 原有逻辑
     }
     // ... 原有逻辑不变
   }
   ```

   其中 `kCutOffWaterFlowPassName = "HostShapeOptimizationPass"`，`kHostcpuEngineUpdatePass = "hostcpu_engine_update_pass"`。

   用户可通过以下方式控制：

   ```cpp
   // 方式 1：通过 optimizationSwitch 显式开启（覆盖 OoLevel 默认值）
   std::map<std::string, std::string> options = {
       {"optimizationSwitch", "HostShapeOptimizationPass:on"}
   };
   ge::GetThreadLocalContext().SetGraphOption(options);

   // 方式 2：通过 optimizationSwitch 显式关闭
   std::map<std::string, std::string> options = {
       {"optimizationSwitch", "HostShapeOptimizationPass:off"}
   };
   ge::GetThreadLocalContext().SetGraphOption(options);

   // 方式 3：通过 OoLevel 控制（O2/O3 默认开启，O0/O1 默认关闭）
   // 在 session 或 graph 配置中设置优化级别
   ```

4. 输出

   - 开关开启（O2/O3 默认，或显式 `on`）：HostcpuEngineUpdatePass 正常执行，shape 计算小算子迁移到 host CPU
   - 开关关闭（O0/O1 默认，或显式 `off`）：HostcpuEngineUpdatePass 跳过，所有算子保持原有引擎分配不变

5. 使用场景

   | 场景 | 配置方式 | 行为 |
   |------|---------|------|
   | 正常使用（O2/O3） | 默认或 `optimizationSwitch=HostShapeOptimizationPass:on` | host CPU 调度优化开启 |
   | CPU 资源敏感 | `optimizationSwitch=HostShapeOptimizationPass:off` | host CPU 调度优化关闭，shape 计算保留在 device |
   | 性能对比调试 | 交替设置 `on`/`off` | 对比 host 调度开启/关闭的性能差异 |
   | 低优化级别（O0/O1） | 默认 | host CPU 调度优化关闭（符合低优化级别语义） |

### Data 节点 host model input 标记（Pass 后处理）

1. 介绍

   HostcpuEngineUpdatePass 的 BFS 传播完成后，对 `host_exe_ops_` 中的 Data 节点追加标记 `_host_tensor_as_model_input=true`。该属性语义为：此 Data 应保持 host placement 作为模型输入，执行器不应将其拷贝到 device。

2. 输入

   - **`host_exe_ops_`：BFS 完成后已标记为 host 执行的节点集合（含 Data 节点和被迁移的算子）**
   - 当前 `ComputeGraph` 的所有直接节点

3. 处理

   在 `HostcpuEngineUpdatePass::UpdateHostcpuEngine()` 的 BFS 完成后（`FindAndMarkHostCpuNode` 返回后），新增后处理步骤：

   ```cpp
   for (const auto &node : graph->GetDirectNode()) {
       auto op_desc = node->GetOpDesc();
       if (strcmp(op_desc->GetTypePtr(), DATA) != 0) {
           continue;
       }
       if (host_exe_ops_.count(node) == 0U) {
           continue;
       }
       (void)AttrUtils::SetBool(op_desc, "_host_tensor_as_model_input", true);
       GELOGI("[HostcpuEngineUpdatePass]: Mark Data [%s] as host model input",
              op_desc->GetName().c_str());
   }
   ```

   **标记条件**：Data 节点在 `host_exe_ops_` 中即标记。Data 作为 anchor（`_host_tensor=true`）必然在 `host_exe_ops_` 中。无需检查下游 consumer 的 placement 分布——标记后无论 consumer 在 host 还是 device，总拷贝数都 ≤ 不标记。

4. 输出

   符合条件的 Data 节点 OpDesc 上携带 `_host_tensor_as_model_input=true` 属性，序列化到 OM 中，供执行期 V1 Executor 和 RT2 Lowering 消费。

### V1 Hybrid Executor 输入处理适配

1. 介绍

   V1 Hybrid Executor（`HybridModelRtV2Executor`）在模型加载时收集标记 `_host_tensor_as_model_input=true` 的 Data 节点 index 集合，在执行时对标记的 index 跳过 H2D 拷贝，保持 host placement。

2. 输入

   - `GeRootModel` 的 flatten graph（`Init` 阶段可用）
   - Data 节点的 `index` 属性和 `_host_tensor_as_model_input` 属性
   - 每次 Execute 调用的输入数据

3. 处理

   a. **Init 阶段收集标记**（`hybrid_model_rt_v2_executor.cc`，`Init()` 方法中 `executor_` 创建后）：

   ```cpp
   auto flatten_graph = ge_root_model->GetFlattenGraph();
   for (const auto &node : flatten_graph->GetDirectNode()) {
       if (strcmp(node->GetTypePtr(), DATA) != 0) continue;
       bool is_host_model_input = false;
       (void)AttrUtils::GetBool(node->GetOpDesc(), "_host_tensor_as_model_input",
                                is_host_model_input);
       if (is_host_model_input) {
           uint32_t index = 0U;
           if (AttrUtils::GetInt(node->GetOpDesc(), "index", index)) {
               host_model_input_indices_.insert(index);
           }
       }
   }
   ```

   b. **`Execute(InputData, ExecuteArgs)` 路径**（line 1269-1303）：

   在原有的 `host_exec_flag_` 分支和 `kPlacementDevice` 分支之间，新增 `host_model_input_indices_` 分支：

   ```cpp
   if (run_ctx_.host_exec_flag_) {
       input->SetData(TensorData(..., kOnHost));
   } else if (host_model_input_indices_.count(i) > 0U) {
       input->SetData(TensorData(input_data.blobs[i].data, nullptr,
                                 input_data.blobs[i].length, gert::kOnHost));
   } else if (input_data.blobs[i].placement == kPlacementDevice) {
       input->SetData(TensorData(..., kOnDeviceHbm));
   } else {
       HostTensorToDeviceGertTensor(allocator, ...);
   }
   ```

   c. **`ExecuteWithStreamAsync` 路径**（line 1156-1167）：

   ```cpp
   if (run_ctx_.host_exec_flag_) {
       rt_input->MutableTensorData().SetPlacement(gert::kOnHost);
   } else if (host_model_input_indices_.count(i) > 0U) {
       rt_input->MutableTensorData().SetPlacement(gert::kOnHost);
   } else if (gert::TensorPlacementUtils::IsOnDevice(rt_input->GetPlacement())) {
       // 已在 device，跳过
   } else {
       GE_ASSERT(rt_input->GetOriginShape().GetDimNum() <= 1U, ...);
   }
   ```

   d. **`CheckInputIsOnDevice()` 修改**（line 709-717）：

   ```cpp
   if (!run_ctx_.host_exec_flag_ && IsInputPlacementOnDeviceHbm()) {
       for (size_t i = 0U; i < num_inputs_; i++) {
           if (host_model_input_indices_.count(i) > 0U) {
               continue;
           }
           GE_ASSERT_TRUE(rt_inputs_[i]->GetPlacement() == gert::kOnDeviceHbm);
       }
   }
   ```

4. 输出

   - 标记的 Data 节点在执行期保持 `kOnHost` placement，不被拷贝到 device
   - 未标记的 Data 节点行为不变

### RT2 Lowering Data 节点 placement 适配

1. 介绍

   RT2 Lowering 阶段，`LoweringDataNode` 在确定 Data 节点输出 placement 时，检查 `_host_tensor_as_model_input` 属性。若为 true，直接设置 `kOnHost` placement，而非默认的 `kTensorPlacementEnd`（未知）。

2. 输入

   - Data 节点的 OpDesc（含 `_host_tensor_as_model_input` 属性）
   - `IsInputPlacementOnDeviceHbm()` 返回值

3. 处理

   修改 `inputs_converter.cc` 的 `LoweringDataNode()` 中 placement 判定逻辑（line 247-251）：

   ```cpp
   bool host_model_input = false;
   (void)ge::AttrUtils::GetBool(op_desc, "_host_tensor_as_model_input", host_model_input);

   if (host_model_input) {
       address->SetPlacement(kOnHost);
   } else if (IsInputPlacementOnDeviceHbm()) {
       address->SetPlacement(kOnDeviceHbm);
   } else {
       address->SetPlacement(kTensorPlacementEnd);
   }
   ```

   **Copy 表覆盖分析**：

   Data 输出 placement = `kOnHost` 时，copy 表按 consumer 的 `require_placement` 分发：

   | Data placement | Consumer require_placement | 查表结果 | 运行时行为 |
   |---|---|---|---|
   | `kOnHost` | `kOnHost`（Host CPU 算子） | 无对应条目，不触发转换 | `ShareFrom` 零拷贝 |
   | `kOnHost` | `kOnDeviceHbm`（Device 算子） | `HostToDeviceHbm` | 运行时 H2D 拷贝 |

   **运行时 kernel 行为验证**：

   - `MakeSureTensorAtHost`（`memory_copy.cc:272-275`）：若源 tensor 已在 host（`IsOnHostNotFollowing`），直接 `ShareFrom`，零拷贝，无 D2H
   - `MakeSureTensorAtDevice`（`memory_copy.cc:310-318`）：若源 tensor 在 host（`IsOnHost`），执行 H2D 拷贝；若已在 device，`ShareFrom` 零拷贝

4. 输出

   - 标记的 Data 节点在 lowering 阶段输出 placement 为 `kOnHost`
   - Host CPU consumer 零拷贝，Device consumer 运行时 H2D
   - 不存在 H2D→D2H 无效往返

## 非功能需求

### 可维护性

- TF adapter 改动集中在 `tensorflow_data_parser.cc` 一个文件，逻辑简单
- TorchAir 改动集中在 `_ge_graph.py` 的 `Data()` 函数，逻辑简单
- HostcpuEngineUpdatePass 后处理为独立的遍历+标记逻辑，不修改原有 BFS 算法
- V1 Executor 改动集中在 3 个 Execute 方法的分支新增，不影响原有逻辑
- RT2 Lowering 改动集中在 `LoweringDataNode` 的 placement 判定，新增一个优先级最高的 if 分支

### 可测试性

- TF adapter 可通过 UT 构造 TF 模型验证 `_host_tensor` 属性设置
- TorchAir 可通过 UT 构造 CPU/NPU placement 的 Data 节点验证属性设置
- HostcpuEngineUpdatePass 可通过 UT 验证 BFS 后处理正确标记 `_host_tensor_as_model_input`
- V1 Executor 可通过 UT 验证 `host_model_input_indices_` 收集和 Execute 路径跳过 H2D
- RT2 Lowering 可通过 UT 验证 `_host_tensor_as_model_input` 的 Data 输出 placement 为 `kOnHost`
- 端到端 ST 可通过推荐网络模型验证 HostcpuEngineUpdatePass 的迁移效果和拷贝消除

### 可移植性

- 不涉及硬件相关代码
- 不涉及平台相关代码

### 可靠性

- `AttrUtils::SetBool` / `AttrUtils::GetBool` 为安全操作，失败不影响后续流程
- HostcpuEngineUpdatePass 的 `CheckAndMarkHostExec` 有输出 <= 8 elements 的兜底约束，大 tensor 的下游不会被错误迁移
- `_host_tensor_as_model_input` 标记仅在 BFS 完成后设置，依赖已有的 host 执行判定逻辑，不引入新的错误标记风险
- V1 Executor 的 `host_model_input_indices_` 仅在 Init 阶段收集，Execute 时为只读集合，无并发风险
- RT2 Lowering 的 `_host_tensor_as_model_input` 检查为最高优先级分支，不影响原有 placement 判定逻辑

### 平台化要求

GE 是 onetrack 部件，本需求不区分芯片型号。所有 Ascend 硬件型号（Ascend 950PR/Ascend 950DT、Atlas A3 训练系列产品、Atlas A2 训练系列产品）均适用。

### 特性交叉分析

详见 [cross_feature_check.md](../guidelines/cross_feature_check.md)

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 不适用 | HostcpuEngineUpdatePass 的 `IsDynamicGraph()` 检查限制了仅动态 shape 生效。静态 shape 下 shape 计算通常被常量折叠，不存在此问题 |
| 动态 Shape | **适用** | 核心场景。前端打标后，BFS 传播在动态 shape 图中正确启动，shape 计算小算子迁移到 host CPU |
| 动态 Shape 静态子图（图拆分） | **适用** | Host CPU 节点被 DynamicShapePartitioner 强制标记为 unknown_shape，确保归入动态子图。本需求不影响此行为 |
| 离线场景（atc 编译） | 不适用 | TF 路径仅在在线场景下打标。PyTorch 路径的 TorchAir 打标不受 run_mode 限制，离线 ATC 编译时 TorchAir 导出的 .air 文件已携带属性 |
| 在线场景（框架适配） | **适用** | 核心场景。TF adapter 在线模式和 TorchAir 在线模式均正确打标 |

## 性能

### 模型编译时长

- 前端标记：新增一个 `SetBool` 调用（O(1)），对编译时长无可测量影响
- Pass 后处理：BFS 完成后遍历 `host_exe_ops_`（通常 < 20 个节点），O(N) 标记，耗时可忽略

### OM大小和加载占用内存

- `_host_tensor` 属性已存在于 OpDesc 属性系统中，序列化到 OM 时增加 1 个 bool 字段
- `_host_tensor_as_model_input` 新增 1 个 bool 字段
- 总增量可忽略，不导致加载内存上涨
- V1 Executor Init 阶段新增 `host_model_input_indices_` 集合（通常 < 10 个 index），内存可忽略

### 执行性能

**正向收益**：
- shape 计算小算子从 device 迁移到 host CPU 执行，消除 device launch 开销
- 标记的 Data 节点跳过 V1 Executor 的 H2D 拷贝，消除不必要的 host→device 传输
- 混合 consumer 场景下，总拷贝数从 2 次（H2D+D2H）降为 1 次（仅 H2D）或 0 次（全 host consumer）
- 在推荐网络动态 shape 场景下预期有显著性能提升
- 不影响固定 shape 场景的并发和流分配

## 接口设计

### 新增/修改接口描述

本需求不新增/修改对外接口。`_host_tensor` 和 `_host_tensor_as_model_input` 均为 GE 内部属性，不暴露给用户。

### 接口检查项

| **检查项**   | **子检查项**                                                 | **是否涉及** |
| ------------ | ------------------------------------------------------------ | :----------- |
| **接口说明** | 接口是否需要评审                                             | 否           |
| **接口说明** | 是否需要补充资料说明                                         | 否           |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等的说明             | 否           |
| **接口兼容** | 接口行为兼容性，修改前后行为是否发生变化                     | 否           |
| **接口兼容** | 接口有无兼容性                                               | 否           |
| **接口兼容** | 接口是否涉及使用场景、调用时序等约束                         | 否           |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错                       | 否           |
| **接口约束** | 是否需要设计单独的测试用例                                   | 否           |

## 软件设计

### 关键数据结构

复用已有的：
- `ATTR_NAME_HOST_TENSOR`（`"_host_tensor"`）：bool 属性，定义于 `graph_metadef/graph/attr/ge_attr_define.cc`
- `RunMode` 枚举：`ONLY_PRE_CHECK = 3` 表示在线场景，定义于 `inc/framework/omg/omg_inner_types.h`

新增：
- `_host_tensor_as_model_input`（`"_host_tensor_as_model_input"`）：bool 属性，Data 节点的 OpDesc 上。语义为"此 Data 应保持 host placement 作为模型输入，执行器不应将其拷贝到 device"。由 HostcpuEngineUpdatePass 后处理设置，由 V1 Executor Init 和 RT2 LoweringDataNode 消费
- `host_model_input_indices_`：`std::unordered_set<uint32_t>`，`HybridModelRtV2Executor` 成员变量。Init 阶段从 flatten graph 收集标记的 Data index，Execute 时用于跳过 H2D

### 关键技术/算法

**HostcpuEngineUpdatePass BFS 传播算法**（已有，不修改）：

1. **锚点识别**：找到所有 anchor 节点（Data + `_host_tensor=true`、HostCPU 引擎算子、GeLocal Shape 类算子）
2. **BFS 传播**：从锚点出发，沿输出方向遍历后继节点
3. **标记条件**：输出 <= 8 elements + 所有输入来自 host 且 <= 8 elements + HostCPU 引擎支持
4. **引擎重分配**：满足条件的算子引擎改为 `DNN_VM_HOST_CPU`
5. **跨子图传播**：通过 `FindHostDataOfPartitionCall` / `FindHostDataOfSubgraph` 处理跨子图场景

### 流程设计

```
阶段 1: 编译前 — 前端适配层标记 _host_tensor
┌─────────────────────────────────────────────────────────────┐
│ [TF 在线路径]                  [PyTorch 路径]                │
│ TensorFlowDataParser           TorchAir _ge_graph.py        │
│ ::ParseParams()                ::Data()                     │
│   │                              │                          │
│   ├─ run_mode ==                 ├─ placement == "CPU"?     │
│   │  ONLY_PRE_CHECK?             │   YES → op.attr[         │
│   │   YES → SetBool(             │     "_host_tensor"       │
│   │     op_def,                  │   ].b = True             │
│   │     "_host_tensor",          │                          │
│   │     true)                    │   覆盖场景：              │
│   │                              │   - SymInt (scalar)       │
│   ▼                              │   - CPU tensor            │
│ Data 节点携带 _host_tensor=true  ▼                          │
└──────────────────┬──────────────────────────────────────────┘
                   │
                   ▼
阶段 2: 编译中 — HostcpuEngineUpdatePass BFS + 后处理标记
┌─────────────────────────────────────────────────────────────┐
│ EnginePlacer1 → HostcpuEngineUpdatePass                     │
│   ├─ 开关检查（已有逻辑）:                                   │
│   │   ├─ optimizationSwitch=HostShapeOptimizationPass:off?  │
│   │   │   YES → 跳过 pass，直接返回 SUCCESS                  │
│   │   │   NO  → 继续 ↓                                      │
│   │   ├─ OoLevel=O0/O1 且未显式开启?                        │
│   │   │   YES → 跳过 pass，直接返回 SUCCESS                  │
│   │   │   NO  → 继续 ↓                                      │
│   │   └─ ENABLE_RUNTIME_V2=0?                               │
│   │       YES → 跳过 pass，直接返回 SUCCESS                  │
│   │       NO  → 继续执行 ↓                                  │
│   ├─ IsAnchorOp(): Data + _host_tensor → anchor            │
│   ├─ BFS: FindAndMarkHostCpuNode()                         │
│   │   └─ CheckAndMarkHostExec():                           │
│   │       输出<=8 + 输入来自host且<=8 + HostCPU支持          │
│   │       → 引擎改为 DNN_VM_HOST_CPU                        │
│   ├─ FindHostDataOfPartitionCall(): 跨子图传播 host data    │
│   │                                                         │
│   ├─ 【新增】后处理: 遍历 host_exe_ops_ 中的 Data 节点      │
│   │   └─ SetBool(op_desc, "_host_tensor_as_model_input",    │
│   │              true)                                      │
│   │                                                         │
│ DynamicShapePartition                                       │
│   └─ Host CPU 节点 → unknown_shape → 动态子图               │
│                                                             │
│ ReAssignEngine → HostcpuEngineUpdatePass (第二次)            │
│   ├─ 跨 PartitionedCall 传播 host data                      │
│   └─ 【新增】后处理: 同上标记 _host_tensor_as_model_input    │
│                                                             │
│ Build → 序列化 OM（Data 节点携带两个属性）                   │
│   ├─ _host_tensor=true（编译期 anchor 标记）                 │
│   └─ _host_tensor_as_model_input=true（执行期 placement 标记）│
└──────────────────┬──────────────────────────────────────────┘
                   │
                   ▼
阶段 3: 加载期 — V1 Hybrid Executor Init
┌─────────────────────────────────────────────────────────────┐
│ HybridModelRtV2Executor::Init()                             │
│   ├─ executor_ = RtV2ExecutorFactory::Create(ge_root_model) │
│   │   └─ 内部触发 flatten_graph 创建 + RT2 Lowering         │
│   │                                                         │
│   ├─ flatten_graph = ge_root_model->GetFlattenGraph()       │
│   ├─ 遍历 flatten_graph 的 Data 节点:                       │
│   │   └─ GetBool(op_desc, "_host_tensor_as_model_input")    │
│   │       true → host_model_input_indices_.insert(index)    │
│   │                                                         │
│   ├─ inputs_holder_.resize(num_inputs_)                     │
│   │   └─ 每个 holder 初始 placement = kTensorPlacementEnd   │
│   │                                                         │
│   └─ CheckInputIsOnDevice():                                │
│       └─ ge.inputPlacement=DeviceHbm 时:                    │
│           标记的 index 跳过 assert（允许在 host）             │
└──────────────────┬──────────────────────────────────────────┘
                   │
                   ▼
阶段 4: 执行期 — V1 Executor Execute（3 条路径）
┌─────────────────────────────────────────────────────────────┐
│ 路径 A: Execute(InputData, ExecuteArgs)                     │
│   for i in [0, num_inputs_):                                │
│     ├─ host_exec_flag_?                                     │
│     │   YES → kOnHost                                       │
│     ├─ host_model_input_indices_.count(i)? ← 【新增】       │
│     │   YES → kOnHost，跳过 H2D                             │
│     ├─ placement == kPlacementDevice?                       │
│     │   YES → kOnDeviceHbm，跳过 H2D                        │
│     └─ else → HostTensorToDeviceGertTensor → H2D 拷贝       │
│                                                             │
│ 路径 B: ExecuteWithStreamAsync                              │
│   for i in [0, num_inputs_):                                │
│     ├─ host_exec_flag_?                                     │
│     │   YES → kOnHost                                       │
│     ├─ host_model_input_indices_.count(i)? ← 【新增】       │
│     │   YES → kOnHost                                       │
│     ├─ IsOnDevice?                                          │
│     │   YES → 跳过                                          │
│     └─ else → assert dimNum <= 1（scalar/list-scalar）      │
│                                                             │
│ 路径 C: Execute(vector<Tensor>, vector<Tensor>)             │
│   for i in [0, num_inputs_):                                │
│     ├─ host_exec_flag_?                                     │
│     │   YES → kOnHost                                       │
│     ├─ host_model_input_indices_.count(i)? ← 【新增】       │
│     │   YES → kOnHost                                       │
│     ├─ IsOnDevice?                                          │
│     │   YES → 跳过                                          │
│     └─ else → assert dimNum <= 1                            │
│                                                             │
│ → executor_->Execute(model_args, rt_inputs_, rt_outputs_)   │
└──────────────────┬──────────────────────────────────────────┘
                   │
                   ▼
阶段 5: RT2 Lowering + 运行时 Copy 表
┌─────────────────────────────────────────────────────────────┐
│ LoweringDataNode (inputs_converter.cc):                     │
│   ├─ _host_tensor_as_model_input=true? ← 【新增】           │
│   │   YES → address->SetPlacement(kOnHost)                  │
│   ├─ IsInputPlacementOnDeviceHbm()?                         │
│   │   YES → address->SetPlacement(kOnDeviceHbm)             │
│   └─ else → address->SetPlacement(kTensorPlacementEnd)      │
│                                                             │
│ PlacedLoweringResult copy 表分发:                            │
│   Data(kOnHost) → HostCPU consumer(kOnHost):                │
│     无对应条目 → 不触发转换 → ShareFrom 零拷贝               │
│   Data(kOnHost) → Device consumer(kOnDeviceHbm):            │
│     HostToDeviceHbm → 运行时 MakeSureTensorAtDevice:         │
│       IsOnHost? YES → CopyTensorDataToD → H2D               │
│                                                             │
│ Host CPU 算子执行:                                           │
│   (engine="DNN_VM_HOST_CPU_OP_STORE", placement=kOnHost)    │
│   → LoweringHostAiCpuNode                                   │
│     → AicpuHostCompute(): host CPU 计算                     │
│     → AllocHostCpuOutputsMemory(): host 内存分配             │
│                                                             │
│ 执行: ExeGraph 按拓扑序执行                                  │
└─────────────────────────────────────────────────────────────┘
```

### 端到端场景走读

**场景 A：Data → shape 链（全 host consumer）**

```
Data (_host_tensor=true, _host_tensor_as_model_input=true, index=0)
  → Gather (HostCPU) → Concat (HostCPU) → Reshape (HostCPU)

阶段 1: TF adapter 标记 _host_tensor=true
阶段 2: BFS 传播 → Gather/Concat/Reshape 引擎改为 DNN_VM_HOST_CPU
        后处理 → Data 标记 _host_tensor_as_model_input=true
阶段 3: Init → host_model_input_indices_ = {0}
阶段 4: Execute → index 0 命中 → 跳过 H2D → placement=kOnHost
阶段 5: Lowering → kOnHost
        Host consumer → ShareFrom → 零拷贝
总拷贝: 0 ✓
```

**场景 B：Data → shape 链 + Conv（混合 consumer）**

```
Data (_host_tensor=true, _host_tensor_as_model_input=true, index=0)
  ├──→ Gather (HostCPU) → ... → Reshape
  └──→ Conv (Device)

阶段 1-3: 同场景 A
阶段 4: Execute → index 0 命中 → 跳过 H2D → placement=kOnHost
阶段 5: Lowering → kOnHost
        Host consumer (Gather) → ShareFrom → 零拷贝
        Device consumer (Conv) → HostToDeviceHbm → 运行时 H2D
总拷贝: 1 (仅 H2D) ✓
对比不标记: H2D + D2H = 2 次
```

**场景 C：Data → Conv（全 device consumer，Conv 未被迁移）**

```
Data (_host_tensor=true, _host_tensor_as_model_input=true, index=1)
  → Conv (Device) → MatMul (Device)

阶段 2: BFS 从 Data anchor 启动 → Conv 输出 > 8 elements
        → CheckOutputForHostExec 返回 false → Conv 引擎不变
        Data 作为 anchor 在 host_exe_ops_ 中 → 标记 _host_tensor_as_model_input=true
阶段 4: Execute → index 1 命中 → 跳过 H2D → placement=kOnHost
阶段 5: Lowering → kOnHost
        Device consumer (Conv) → HostToDeviceHbm → 运行时 H2D
总拷贝: 1 (仅 H2D) ✓
```

> **注**：场景 C 中 Data 被标记 `_host_tensor_as_model_input`（因为它是 anchor），但其下游 Conv 未被迁移到 host CPU（输出 > 8 elements）。Data 保持 host placement 后，Conv 通过 copy 表运行时 H2D 获取数据。相比改动前（V1 executor 先 H2D 到 device，lowering 时 placement=kTensorPlacementEnd → MakeSureAtDeviceHbm → 运行时检查已在 device → ShareFrom），行为等价：都是 1 次 H2D，只是 H2D 发生的位置从 V1 executor 前移到了 RT2 lowering 的 copy 表。

**场景 D：Data 无 `_host_tensor` 标记（普通大 tensor 输入）**

```
Data (无 _host_tensor, 无 _host_tensor_as_model_input, index=2)
  → Conv (Device) → MatMul (Device)

阶段 2: Data 不是 anchor → 不在 host_exe_ops_ → 不标记
阶段 4: Execute → index 2 未命中 → 正常 H2D → placement=kOnDeviceHbm
阶段 5: Lowering → kTensorPlacementEnd → MakeSureAtDeviceHbm
        运行时: IsOnDevice? YES → ShareFrom → 零拷贝
总拷贝: 1 (V1 executor H2D) ✓（与改动前一致）
```

**场景 E：ge.inputPlacement=DeviceHbm + 标记 Data**

```
Data (_host_tensor_as_model_input=true, index=0)
ge.inputPlacement = "DeviceHbm"

阶段 3: Init → host_model_input_indices_ = {0}
        CheckInputIsOnDevice → index 0 跳过 assert
阶段 4: Execute → index 0 命中 → 跳过 H2D → kOnHost
阶段 5: Lowering → _host_tensor_as_model_input 优先 → kOnHost
        行为同场景 A/B ✓
```

### 对子模块的修改

| 子模块 | 修改说明 |
|--------|----------|
| `parser/parser/tensorflow/` | `tensorflow_data_parser.cc` 新增 `_host_tensor` 属性设置（仅在线场景） |
| TorchAir（外部组件） | `_ge_graph.py` 的 `Data()` 函数新增 `_host_tensor` 属性设置（CPU placement） |
| `compiler/graph/partition/optimizer/` | `hostcpu_engine_update_pass.cc` BFS 后处理新增 `_host_tensor_as_model_input` 标记 |
| `runtime/v1/hybrid/executor/` | `hybrid_model_rt_v2_executor.cc` Init 收集 + Execute 3 条路径适配 + CheckInputIsOnDevice 适配 |
| `runtime/v1/hybrid/executor/` | `hybrid_model_rt_v2_executor.h` 新增 `host_model_input_indices_` 成员变量 |
| `runtime/v2/engine/gelocal/` | `inputs_converter.cc` LoweringDataNode placement 判定新增 `_host_tensor_as_model_input` 检查 |

### 错误处理

#### 系统错误

- `AttrUtils::SetBool` 返回 void，不会抛出异常或返回错误码
- Protobuf `op.attr["_host_tensor"].b = True` 为标准操作，不会失败

#### 接口错误

不涉及对外接口变更，无新增错误码。

## 安全检查

### 编码军规

参考 编码军规.md。本需求不涉及敏感操作。

### 编码检查项

| **检查项**                                         | **检查项说明**                                               | **是否涉及** |
| -------------------------------------------------- | ------------------------------------------------------------ | ------------ |
| **是否涉及资源生命周期管理（如线程池、内存池等）** | 资源生命周期管理检查                                         | 否           |
| **是否创建新线程**                                 | 新线程创建检查                                               | 否           |

## 兼容性检查

| 维度 | 分析 |
|------|------|
| 老 OM 在新版本 | 老 OM 的 Data 节点没有 `_host_tensor` 和 `_host_tensor_as_model_input` 属性。`IsAnchorOp` 返回 false，BFS 不启动；executor 和 lowering 不命中任何标记，走原有路径。**向后兼容** |
| 新 OM 在老版本 | 新 OM 的 Data 节点携带 `_host_tensor=true` 和 `_host_tensor_as_model_input=true`。老版本的 `HostcpuEngineUpdatePass` 读取 `_host_tensor`（逻辑不变）；老版本 executor 和 lowering 不识别 `_host_tensor_as_model_input`，忽略该属性，Data 按原有逻辑处理（H2D 到 device）。**向前兼容** |
| 接口兼容 | 无新增/修改对外接口。`_host_tensor` 和 `_host_tensor_as_model_input` 均为内部属性，不暴露给用户 |

## 验收标准

1. **TF 在线场景下**，所有 Placeholder 对应的 Data 节点携带 `_host_tensor=true` 【】
2. **TorchAir 路径下**，scalar tensor 和 CPU tensor 的 Data 节点携带 `_host_tensor=true` 【】
3. **推荐网络动态 shape 场景下**，HostcpuEngineUpdatePass 正确将 shape 计算链上的小算子迁移到 host CPU 【】
4. HostcpuEngineUpdatePass BFS 完成后，`host_exe_ops_` 中的 Data 节点携带 `_host_tensor_as_model_input=true`
5. 标记 `_host_tensor_as_model_input` 的 Data 节点在执行期不被 V1 Executor 拷贝到 device
6. 混合 consumer 场景下：host consumer 零拷贝（`ShareFrom`），device consumer 运行时 H2D（`HostToDeviceHbm`），不存在 H2D→D2H 无效往返【】
7. 老 OM 在新版本执行器上执行行为不变
8. 端到端执行性能在**推荐网络场景**下有可测量提升
9. 设置 `optimizationSwitch=HostShapeOptimizationPass:off` 后，HostcpuEngineUpdatePass 不执行，所有算子保持原有引擎分配，无 Data 被标记 `_host_tensor_as_model_input`
10. O2/O3 优化级别或显式设置 `HostShapeOptimizationPass:on` 时，host CPU 调度优化正常生效



## 附录：文件变更清单

| 文件 | 组件 | 变更类型 | 说明 |
|------|------|----------|------|
| `parser/parser/tensorflow/tensorflow_data_parser.cc` | GE | 修改 | `ParseParams()` 末尾新增 `_host_tensor` 属性设置 |
| `parser/parser/tensorflow/tensorflow_data_parser.h` | GE | 可能修改 | 如需新增 include |
| `python/torchair/ge/_ge_graph.py` | TorchAir | 修改 | `Data()` 函数新增 `_host_tensor` 属性设置 |
| `compiler/graph/partition/optimizer/hostcpu_engine_update_pass.cc` | GE | 修改 | BFS 后处理新增 `_host_tensor_as_model_input` 标记逻辑 |
| `runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc` | GE | 修改 | Init 收集 `host_model_input_indices_` + Execute 3 条路径适配 + CheckInputIsOnDevice 适配 |
| `runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.h` | GE | 修改 | 新增 `host_model_input_indices_` 成员变量 |
| `runtime/v2/engine/gelocal/inputs_converter.cc` | GE | 修改 | `LoweringDataNode` placement 判定新增 `_host_tensor_as_model_input` 检查 |
| `tests/ge/ut/ge/graph/partition/optimizer/hostcpu_engine_update_pass_unittest.cc` | GE | 修改 | 新增 `_host_tensor_as_model_input` 标记 UT |
| `tests/ge/ut/ge/hybrid/executor/hybrid_model_rt2_executor_unittest.cc` | GE | 修改 | 新增 host model input 跳过 H2D UT |
| `tests/` (TorchAir) | TorchAir | 新增 | CPU/NPU placement 和 SymInt 打标 UT |

## 附录：竞品分析

### TensorRT（NVIDIA）

**方案**：TensorRT 在 IR 层面明确区分 "data tensor"（在 GPU 上）和 "shape tensor"（在 host CPU 上）。`IShapeLayer` 的输出自动被标记为 shape tensor，在 host 侧执行，无需前端额外标记。

**优势**：IR 类型系统自动区分，无需前端干预，shape tensor 的传播由编译器自动完成。

**劣势**：IR 设计复杂度高，需要完整的 shape tensor 类型推导系统，不够灵活（新增算子需要声明哪些输出是 shape tensor）。

**动态 shape 处理**：通过 optimization profile 定义多档 shape，运行时选择匹配的 profile，shape 计算由 TensorRT runtime 在 host 侧完成。

**对 GE 的启示**：验证了 shape 计算 host 调度的价值。GE 通过属性标记实现同等效果，更轻量，但需要前端正确设置属性。

**GE 等价实现**：`_host_tensor` 属性 + `HostcpuEngineUpdatePass` BFS 传播 ≈ TensorRT 的 shape tensor 自动 host 调度。GE 缺少 IR 层面的 tensor 类型区分，依赖前端标记。

### XLA（Google / OpenXLA）

**方案**：XLA 在 HLO（High Level Optimizer）IR 层面将 shape 相关的计算（如 `reshape` 的 shape 参数、`dynamic-slice` 的 offset）提升为 "shape computation"，在 host 侧执行。

**优势**：编译期自动识别 shape 计算，无需前端干预。`HloConstantFolder` pass 在编译期折叠所有常量输入的计算，包括 shape 计算链。

**劣势**：需要完整的 shape 推导能力，对 IR 的设计要求高。

**动态 shape 处理**：`dynamic-update-slice` 和 `dynamic-slice` 等算子的 index 参数在运行时由 host 计算，然后传递给 device kernel。

**对 GE 的启示**：GE 可以考虑在 Pass 层面增加自动 shape computation 识别（类似 XLA 的 shape computation 提升），但当前前端标记方案更务实、改动更小。

**GE 等价实现**：`HostcpuEngineUpdatePass` 的 anchor + BFS 传播功能上等价于 XLA 的 shape computation host scheduling，但实现层次不同——XLA 在 IR 层面区分，GE 在 Pass 层面通过属性传播。

### TorchInductor（PyTorch）

**方案**：Inductor 在 FX Graph 中追踪 `symint`（symbolic integer）类型的 shape 值。Shape 计算（如 `tensor.size()`, `tensor.shape`）生成 Python/C++ 代码在 host CPU 上执行，不生成 GPU kernel。

**优势**：最灵活的方案，shape 计算完全在 host 执行，无 launch 开销。通过 runtime guard 检查 shape 假设，miss 时 fallback 到 eager 模式。

**劣势**：无法离线编译，不支持持久化产物（每次运行都需要重新编译）。代码生成方式与 GE 的离线 OM 编译模式不兼容。

**对 GE 的启示**：Inductor 的 symint 追踪思路可参考——在 IR 层面标记哪些值是 shape 相关的。但 GE 作为离线/在线编译器，无法采用代码生成方式，属性标记方案更适合 GE 的编译产物持久化需求。

**GE 等价实现**：`_host_tensor` 标记 + HostCPU 引擎执行 ≈ Inductor 的 symint shape tracking。GE 的优势是编译产物可持久化（OM），劣势是需要前端显式标记。

### TVM（Apache）

**方案**：TVM 通过 `annotate_target` 和 `PartitionGraph` 将不同子图分配到不同设备（CPU/GPU/NPU）。Shape 计算通常被分配到 CPU target。引入 `VirtualDevice` 概念，在 IR 层面标记每个 tensor 的目标设备。

**优势**：系统化的设备标注框架，支持任意设备组合。`FoldConstant` pass 在 Relay IR 层面折叠所有常量输入的计算。

**劣势**：框架复杂度高，annotation 传播规则复杂，需要维护 VirtualDevice 的一致性。

**对 GE 的启示**：TVM 的 device annotation 与 GE 的引擎分区机制类似。TVM 通过 `VirtualDevice` 在 IR 层面标记设备，比 GE 的属性标记更系统化，但复杂度也更高。GE 的 `_host_tensor` 是更轻量的补充方案。

**GE 等价实现**：`EnginePlacer` + `EnginePartitioner` ≈ TVM 的 `annotate_target` + `PartitionGraph`。`_host_tensor` 是 GE 在引擎分区基础上新增的轻量级设备标记。

### 竞品对比总结

| 竞品 | 方案 | 优势 | 劣势 | 对 GE 的启示 | GE 等价实现 |
|------|------|------|------|-------------|------------|
| **TensorRT** | IR 层面区分 shape tensor / data tensor | 自动区分，无需前端干预 | IR 设计复杂度高 | 验证了 shape 计算 host 调度的价值 | `_host_tensor` + BFS 传播 |
| **XLA** | HLO IR shape computation 提升 + 常量折叠 | 编译期自动识别 | 需要完整 shape 推导 | 可考虑 Pass 层面自动识别，但前端标记更务实 | anchor + BFS 传播 |
| **TorchInductor** | FX Graph symint 追踪 + 代码生成 | 最灵活，无 launch 开销 | 无法离线编译 | symint 思路可参考，但属性标记更适合 GE | `_host_tensor` + HostCPU 引擎 |
| **TVM** | Relay IR VirtualDevice + device annotation | 系统化设备标注框架 | 框架复杂度高 | 引擎分区已实现类似功能，`_host_tensor` 更轻量 | EnginePlacer + `_host_tensor` |

所有竞品都在 IR 或编译层面区分了 shape 计算和数据计算，并将 shape 计算调度到 host。GE 的 `_host_tensor` + BFS 方案是最轻量的实现方式，核心差距在于前端标记缺失。本需求补齐这一缺口后，GE 的 host CPU 调度优化能力将与竞品对齐。

### 竞品开关控制调研

各竞品对 host CPU 调度优化是否提供用户可控的开关：

#### TensorRT

**无开关，默认开启且不可关闭。**

TensorRT 的 shape tensor host 调度通过 ping-pong 策略硬编码在 runtime 中：
1. 在 CPU 上计算 tensor shape，直到遇到需要 GPU 结果的 shape
2. 将工作流式下发到 GPU，直到没有更多工作或遇到未知 shape

该策略是 TensorRT 内部实现细节，无任何 `BuilderFlag`、API 或环境变量可关闭。检查全部 28 个 `BuilderFlag` 枚举值，均与 shape tensor 调度无关。`TensorLocation::kHOST` 自 TRT 10.0 起已废弃，用户无法干预 shape tensor 的设备放置。

#### XLA

**有开关，默认开启，可通过环境变量关闭。**

XLA 提供以下与 host compute offload 相关的控制：

| 控制方式 | 默认值 | 说明 |
|---------|--------|------|
| `XLA_FLAGS="--xla_disable_automatic_host_compute_offload=true"` | `false`（即默认开启 offload） | 全局关闭自动 host compute offload，设置后若 `HostOffloader` pass 尝试 offload 会返回错误 |
| `XLA_FLAGS="--xla_disable_hlo_passes=host-offloader"` | 不禁用 | 通过通用 pass 禁用机制关闭 `HostOffloader` pass |

XLA 的 host offload 是 annotation-driven（由前端插入 `MoveToHost` custom call），`HostOffloader` pass 处理这些 annotation。关闭开关后，pass 不执行，annotation 不被处理，shape 计算留在 device 侧。

#### TorchInductor

**无开关，默认开启且不可关闭。**

Shape 计算嵌入在 Inductor 生成的 Python/C++ wrapper 代码中，wrapper 本身在 host CPU 上运行。这是 Inductor 代码生成架构的固有行为，`torch._inductor.config` 中无任何选项可关闭。Dynamo 层面有 `automatic_dynamic_shapes` 等配置影响哪些 shape 是符号化的，但不影响 shape 计算的执行位置。

#### TVM

**无开关，默认开启且不可关闭。**

`VMShapeLower` pass 在所有标准 build pipeline（`default_build_pipeline` 等）中无条件执行，将 symbolic shape 表达式降低为 host CPU VM 字节码。`PassContext` 的 `disabled_pass` 机制理论上可跳过该 pass，但会导致构建失败（shape 计算未被解析）。无环境变量或 PassConfig 可控制 shape 计算的 host/device 放置。

#### 开关控制竞品对比总结

| 竞品 | 默认行为 | 是否提供开关 | 开关机制 | 开关粒度 |
|------|---------|-------------|---------|---------|
| **TensorRT** | 默认开启 | **否** | 无 | — |
| **XLA** | 默认开启 | **是** | `XLA_FLAGS` 环境变量 | 全局（整个编译） |
| **TorchInductor** | 默认开启 | **否** | 无 | — |
| **TVM** | 默认开启 | **否** | 无 | — |

4 个竞品中仅 XLA 提供了全局关闭开关。主流做法是默认开启、不提供开关。但考虑到以下场景用户可能需要关闭 host CPU 调度：
- **CPU 资源敏感场景**：host CPU 被其他任务（如数据预处理、推理服务）占用，不希望 shape 计算抢占 CPU 资源
- **调试验证场景**：需要对比 host 调度开启/关闭的性能差异
- **兼容性兜底**：极少数情况下 host CPU 执行可能产生精度差异，需要快速回退

GE 参考 XLA 的做法，提供图级别 option 开关控制。GE 已有 `optimizationSwitch` 机制支持对单个 pass 进行 on/off 控制，`HostcpuEngineUpdatePass` 已注册为 `HostShapeOptimizationPass`，用户可通过图级别 option 显式开启或关闭，无需新增代码。

## 附录：现状机制走读

### 编译阶段

```
GraphManager::OptimizeSubgraph() [graph_manager.cc:3970]
  ├─ StagePartitioner::Partition()              [行 3980]
  ├─ EnginePlacer::RunAllSubgraphs()            [行 3993, EnginePlacer1]
  ├─ EnginePlacer::RunHostcpuEngineUpdatePass() [行 4003] ← 第一次调用
  │     └─ HostcpuEngineUpdatePass::Run()
  │         ├─ IsAnchorOp(): 识别 anchor 节点
  │         │   ├─ Data + _host_tensor=true → anchor ← 【当前缺口：前端未设置】
  │         │   ├─ OpKernelLib == DNN_VM_HOST_CPU_OP_STORE → anchor
  │         │   └─ GeLocal + Shape/ShapeN/Rank/Size/GatherShapes → anchor
  │         ├─ FindAndMarkHostCpuNode(): BFS 传播
  │         │   └─ CheckAndMarkHostExec(): 输出<=8 + 输入来自host且<=8 + HostCPU支持
  │         │       └─ 修改引擎为 DNN_VM_HOST_CPU
  │         └─ FindHostDataOfPartitionCall(): 跨子图传播
  ├─ DoDynamicShapePartition()                  [行 4008]
  │   └─ Host CPU 引擎节点被强制标记为 unknown_shape
  └─ ReAssignEngine()                           [engine_place.cc:239]
      ├─ DynamicDataFlowEngineReassignPass
      └─ HostcpuEngineUpdatePass                ← 第二次调用
```

### 加载阶段（V1 Hybrid Executor Init）

```
HybridModelRtV2Executor::Init() [hybrid_model_rt_v2_executor.cc:773]
  ├─ executor_ = RtV2ExecutorFactory::Create(ge_root_model)
  │   └─ 内部: ModelConverter::ConvertGeModelToExecuteGraph
  │       └─ flatten_graph = FlattenComputeGraph(root_graph)
  │           → ge_root_model->SetFlattenGraph(flatten_graph)
  ├─ model_input_desc = executor_->GetAllInputsDesc(num_inputs_)
  │   └─ 按 Data 节点 "index" 属性排序返回
  ├─ inputs_holder_.resize(num_inputs_)
  │   └─ 每个 holder 初始 placement = kTensorPlacementEnd
  ├─ rt_inputs_.emplace_back(&holder)
  │
  └─ 【当前缺口】: 不感知 _host_tensor_as_model_input 属性
      → 所有输入统一按 host_exec_flag_ 和 input_placement 处理
      → 标记的 Data 也被 H2D 拷贝到 device（本需求解决）
```

### 执行阶段（V1 Hybrid Executor Execute）

```
HybridModelRtV2Executor::Execute(InputData, ExecuteArgs) [line 1244]
  for i in [0, num_inputs_):
    ├─ host_exec_flag_?
    │   YES → kOnHost
    ├─ input_data.blobs[i].placement == kPlacementDevice?
    │   YES → kOnDeviceHbm，跳过 H2D
    └─ else → HostTensorToDeviceGertTensor → H2D 拷贝
        → rt_input placement = kOnDeviceHbm

  【当前缺口】: 没有 _host_tensor_as_model_input 分支
      → 即使 Data 被 Pass 标记为 host 执行，也被 H2D 到 device
      → RT2 lowering 时 HostCPU consumer 需要 D2H 拷回（本需求解决）

CheckInputIsOnDevice() [line 709]
  if (!host_exec_flag_ && IsInputPlacementOnDeviceHbm()):
    for i: assert rt_inputs_[i]->GetPlacement() == kOnDeviceHbm
  【当前缺口】: 标记的 Data 在 host 会触发 assert 失败（本需求解决）
```

### 执行阶段（RT2.0 Lowering）

```
LoweringDataNode (inputs_converter.cc:203)
  ├─ feed_tensor = feed_tensors[index]
  ├─ IsInputPlacementOnDeviceHbm()?
  │   YES → address->SetPlacement(kOnDeviceHbm)
  │   NO  → address->SetPlacement(kTensorPlacementEnd)
  │
  └─ 【当前缺口】: 不检查 _host_tensor_as_model_input
      → 标记的 Data 输出 placement 为 kTensorPlacementEnd（未知）
      → HostCPU consumer 查表 (End→Host) → MakeSureAtHostDDR
      → 运行时: 数据已在 device → D2H 拷贝（本需求解决）

PlacedLoweringResult copy 表 (placed_lowering_result.cc:235-245):
  (kTensorPlacementEnd, kOnDeviceHbm) → MakeSureAtDeviceHbm
  (kTensorPlacementEnd, kOnHost)      → MakeSureAtHostDDR
  (kOnHost, kOnDeviceHbm)             → HostToDeviceHbm
  (kOnDeviceHbm, kOnHost)             → DeviceHbmToHost

Host CPU 算子 Lowering:
  NodeConverterRegistry (engine="DNN_VM_HOST_CPU_OP_STORE", placement=kOnHost)
    → LoweringAiCpuNode → LoweringHostAiCpuNode
      → AicpuHostCompute(): host CPU 计算
      → AllocHostCpuOutputsMemory(): 根据 SmallShapeHostcpu 属性选择分配策略

执行:
  ExeGraph 按拓扑序执行，host CPU 节点直接调用 kernel 函数指针
  输出在 host 内存中，无需 device↔host 拷贝
```

### 关键数据结构

| 数据结构 | 定义位置 | 说明 |
|----------|----------|------|
| `host_exe_ops_` | `HostcpuEngineUpdatePass` | `std::set<NodePtr>`，已标记为 host 执行的节点集合 |
| `is_node_execute_on_host_` | `HostcpuEngineUpdatePass` | `std::unordered_map<NodePtr, bool>`，带缓存的 host 判定 |
| `ATTR_NAME_HOST_TENSOR` | `ge_attr_define.cc` | `"_host_tensor"`，bool 属性，Data 节点的 host 标记 |
| `_host_tensor_as_model_input` | `hostcpu_engine_update_pass.cc`（新增） | bool 属性，Data 节点的 host model input 标记 |
| `host_model_input_indices_` | `hybrid_model_rt_v2_executor.h`（新增） | `std::unordered_set<uint32_t>`，标记的 Data index 集合 |
| `SmallShapeHostcpu` | `hostcpu_engine_update_pass.cc` | bool 属性，影响执行期内存分配策略 |

### 当前边界

| 边界 | 描述 |
|------|------|
| 前端标记缺失 | TF adapter 和 TorchAir 均未在 Data 节点上设置 `_host_tensor`（本需求解决） |
| 执行器不感知 host Data | V1 Executor 对所有 host 输入统一 H2D，RT2 Lowering 不检查 `_host_tensor_as_model_input`（本需求解决） |
| 仅动态 shape | `IsDynamicGraph()` 检查限制了静态 shape 场景 |
| 仅 RT2.0 执行器 | `ENABLE_RUNTIME_V2` 环境变量检查限制了 RT1.0 执行器 |
| 输出大小约束 | `kMaxSmallShapeElements=8`，仅迁移输出 <= 8 elements 的算子 |
| HostCPU 引擎支持 | 算子必须在 `DNN_VM_HOST_CPU_OP_STORE` 中有注册（由 opp 算子包提供） |
| 开关控制 | 复用已有的图级别 option 开关（`optimizationSwitch=HostShapeOptimizationPass:on/off`），O2/O3 默认开启，O0/O1 默认关闭 |

## 附录：需求设计检查结果

### 需求设计检查结果
- [x] 需求分析层级校验：requirement_analysis.business_scope 未混入 Pass / IR / SoBin / stream / engine / dispatcher 等内部术语
- [x] 扩展特性现状机制：已产出 existing_mechanism（feature_type=extension），走读了编译/加载/执行三阶段
- [x] 流程优先校验：implementation.flow_design 五段端到端流程已闭环（编译前标记→编译中 BFS+后处理→加载期收集→执行期跳过 H2D→RT2 Lowering placement），所有 functional_points 反向可追溯到流程节点与 business_scope.in_scope
- [x] 架构文档加载：已加载 engine.md、graph_spliter.md
- [x] 跨特性交叉影响：已按 cross_feature_check.md 逐场景分析，影响清单见特性交叉分析章节
- [x] 设计文档模板对齐：已按 design_document_template.md 章节填充
- [x] 前置阻塞项：blocking_prerequisites 为空数组，依赖项列出 TorchAir 协作
- [x] OM 约束：无 OM 大小影响，向后兼容，无 fallback 需求
- [x] 下游串接：无 ACL/ATC 对外接口暴露，不需要调用 api-doc-generator
