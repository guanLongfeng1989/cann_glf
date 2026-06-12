# JIT Multi-EP Inershape 数据流与执行分析

## 概述

JIT (Just-In-Time) 执行器将用户图按静态/动态边界切成多个 ExecutionPoint (EP)，按序编译并执行。本文以 `ResizeNearestNeighborV2` 算子为例，分析其 `size_tensor`（数据依赖输入）从 EP0 产出到 EP1 Inershape 消费的完整链路。

### 架构总览

```
┌──────────────────────────────────────────────────┐
│                  JIT Executor                     │
│  RunWithCallback() — 主控制循环                    │
│    while (ep) { ProcessAndExecuteGraphAsync }     │
└────────────┬────────────────────┬────────────────┘
             │                    │
      ┌──────▼──────┐      ┌─────▼──────┐
      │     EP0     │      │    EP1     │
      │  compile    │      │  compile   │
      │  load       │      │  load      │
      │  execute    │──→──│  execute   │
      └─────────────┘      └────────────┘
                              │
                    ┌─────────▼─────────┐
                    │  ResizeNearest    │
                    │  NeighborV2       │
                    │  size_tensor 依赖  │
                    │  data0 (EP0输出)   │
                    └───────────────────┘

编译期: V2 Lowering → PlacedLoweringResult → 构建执行子图
执行期: V2 Kernel Graph → SyncStream → CopyD2H → CompatibleInferShape → 真实计算
```

---

## 1. 入口：RunWithCallback (`jit_executor.cc:230`)

### 位置
`/home/c00618905/Project/autofuse/ge_develop/api/session/jit_execution/jit_executor.cc`

### 调用链

```
RunWithCallback(UserGraphExecution &&task)
  │
  ├─ aclrtSetDevice()                         [Host]
  ├─ GetFirstPoint() / FirstPoint()            [Host]
  ├─ CopyHostInputsToDevice()                  [Host → Device]
  │
  └─ while (ep != nullptr)                     [Host 主线程]
       │
       ├─ PrepareOutputs()                     [Host]
       ├─ ProcessAndExecuteGraphAsync(ep)       [Host → Device]
       │    ├─ 1. BuildCompileInputs()          [Host]
       │    ├─ 2. CompileAndLoad()              [Host]
       │    │    ├─ compile_context_.Compile()  [Host] ← 编译期 Inershape
       │    │    └─ compile_context_.Load()     [Device] ← 模型加载
       │    └─ 3. ExecuteGraphWithStreamAsync() [Host → Device] ← 执行期 Inershape
       │
       ├─ TransRtTensorToGeTensor(outputs)      [Host]
       ├─ nextPoint()                           [Host]
       └─ swap(inputs, outputs)                 [Host] ← EP0输出→EP1输入
```

### 关键点
- **编译期 Inershape** 在 `Compile()` 中触发，数据被 `ClearData()` 清空，输出 shape = -1
- **执行期 Inershape** 在 `ExecuteGraphWithStreamAsync()` 中触发，有真实数据
- EP0→EP1 切换通过 `swap(inputs, outputs)` 实现，EP1 的输入的 `gert::Tensor` 指向 EP0 输出的同一块 device 内存

---

## 2. 编译链路 (Compile Path)

### 2.1 编译触发

```
ProcessAndExecuteGraphAsync(ep=EP1)
  │
  └─ BuildCompileInputs(inputs, graph, compile_inputs)  [Host]
       │  compile_inputs = ShareFrom(inputs)              ← 引用原 device tensors
       │
  └─ CompileAndLoad(compile_inputs, gep, ...)             [Host]
       │
       └─ compile_context_.Compile(id, graph, inputs, ...) [Host]
            │
            ├─ gert::Tensor → ge::Tensor
            │   - device tensor: TransRtTensorToGeTensor → ClearData()
            │   - host tensor:   GertTensor2Tensor (保留数据)
            │
            └─ graph_manager_.CompileGraph(id, session_id, inputs)
                 │
                 └─ PreRun → BuildModel → DoBuildModel
                      └─ OptimizeGraph → PreRunOptimizeOriginalGraph
                           │
                           ├─ NormalizeGraph(inputs)       [Host]
                           │    └─ CheckAndUpdateInput → UpdateInput
                           │         └─ UpdateDataInputOutputDesc
                           │              (更新 DATA 节点 desc，不存数据)
                           │
                           └─ InferShapeInNeed()           [Host] ← 编译期 Inershape
                                └─ ConstructInferShapeContextInputs
                                     └─ GetTensorAddress → IsInputDataDependency
                                          └─ op.GetInputConstData() → 失败！
                                              (数据已 ClearData)
```

### 2.2 V2 Lowering（执行图构建）

编译完成后，图形被 lower 到 V2 执行图。对数据依赖输入的 lower 过程：

```
HybridModelBuilder::Build
  │
  └─ ParseDependencies / ParseDependentForFusedSubgraph  [Host]
       │  检测 InputsDataDependency 注册 → to_const_output_id_list
       │
  └─ GraphConverter::ConvertLowerInput                    [Host]
       │
       └─ ddi.IsDataDependent(input_index, is_data_dependent)  [Host]
            │  读取 OpImpl 注册的依赖标记 → true
            │
            └─ PlacedLoweringResult::GetOutputResult(..., is_data_dependent=true)  [Host]
                 │
                 └─ CreateDataDependentResult()            [Host]
                      │  构建子图链：
                      │
                      │  ┌──────────────┐    ┌──────────┐    ┌────────────┐    ┌──────────────────────┐
                      │  │  SyncStream  │→──→│ CopyD2H  │→──→│ BuildTensor│→──→│ CompatibleInferShape │
                      │  └──────────────┘    └──────────┘    └────────────┘    └──────────────────────┘
                      │        ↑                  ↑                ↑                     ↑
                      │  等源 stream 完成     D2H 同步拷贝    创建 host Tensor     调用 ops infershape
                      │     stream.cc        memory_copy.cc   bg_tensor.cc    infer_shape_compatible.cc
                      │     (Host 内核)       (Host 内核)      (Host 内核)         (Host 内核)
```

关键代码 `placed_lowering_result.cc:90-122`：
```cpp
ge::graphStatus DeviceHbmToHost(...) {
  const int64_t src_logic_stream_id = op_desc->GetStreamId();  // ← 获取源算子的逻辑流ID
  auto src_stream = global_data.GetStreamById(src_logic_stream_id);
  
  // 1. 创建 SyncStream 内核：同步源流
  auto sync_stream_holder = CreateVoidGuarder("SyncStream", {src_stream});
  
  // 2. 创建 CopyD2H 内核：设备→主机拷贝
  auto dst_address = CreateSingleDataOutput("CopyD2H", {src.address, tensor_size, allocator});
  
  // 3. 依赖关系：源输出 → SyncStream → CopyD2H
  AddDependency(src.order_holders, sync_stream_holder);
  AddDependency(sync_stream_holder, dst_address);
}
```

---

## 3. 执行链路 (Execution Path)

### 3.1 执行入口

```
ExecuteGraphWithStreamAsync(guarded_ep_instance_id, stream, inputs, outputs)  [Host]
  │
  └─ ModelManager::Execute → HybridModelRtV2Executor::Execute  [Host]
       │
       └─ ExecuteGraphInternal                          [Host 线程池]
            │
            ├─ 1. InitInferShapes()                     [Host]
            │    └─ PropagateOutputs → SetInput
            │         (将输入 tensor 值传播到子图节点)
            │
            └─ 2. ScheduleTasks → LaunchTasks           [Host 线程池]
                 │
                 └─ ExecuteAsync (per node)
```

### 3.2 V2 内核图执行

V2 lowered graph 中，每个算子被分解为多个子内核，按依赖关系调度执行：

```
                ┌──────────────┐
                │  SyncStream  │  ← stream.cc:19
                │  rtStreamSync│     Host 内核
                └──────┬───────┘
                       │
                ┌──────▼───────┐
                │   CopyD2H    │  ← memory_copy.cc:70
                │ rtMemcpyEx   │     Host 内核
                │  (D2H 同步)  │
                └──────┬───────┘
                       │
                ┌──────▼───────┐
                │ BuildTensor  │  ← bg_tensor.cc:32
                │ 构造 Tensor  │     Host 内核
                └──────┬───────┘
                       │
                ┌──────▼───────────┐
                │CompatibleInferShape│ ← infer_shape_compatible.cc:243
                │  V1 infershape    │   Host 内核
                └──────┬────────────┘
                       │
                ┌──────▼───────┐
                │   Tiling     │  ← Host 内核
                │  切分参数    │
                └──────┬───────┘
                       │
                ┌──────▼───────┐
                │  Device Task │  ← Device 内核
                │  (NPU 计算)  │    提交到 stream
                └──────────────┘
```

### 3.3 各内核详解

#### SyncStream (`stream.cc:19-22`)
```
输入: rtStream_t (来自 lowering 的 src_logic_stream_id)
执行: DoRtStreamSyncWithTimeout(stream)
      → rtStreamSynchronize(stream)  // 阻塞等待 stream 上所有任务完成
位置: Host CPU
```

#### CopyD2H (`memory_copy.cc:70-93`)
```
输入: src device addr, size, host allocator
执行: 1. L2Allocator::Malloc(host)
      2. rtMemcpyEx(host, size, device, size, RT_MEMCPY_DEVICE_TO_HOST)
      3. ShareFrom 构建 GertTensorData
位置: Host CPU (同步拷贝)
```

#### BuildTensor (`bg_tensor.cc:32-43`)
```
输入: storage_shape, host addr, tensor attr
执行: 构造 gert::Tensor 对象，placement=kOnHost
输出: dev_mem_value (被推送到下游内核的 KernelContext)
位置: Host CPU
```

#### CompatibleInferShape (`infer_shape_compatible.cc:243-294`)
```
输入:
  [0] Operator*      — 算子的 V1 表示
  [1] InferShapeFunc* — V1 infershape 函数指针
  [2+] input_shapes   — 每个输入的 StorageShape
  [2+dep] input_tensors — 数据依赖输入的 Tensor (host)

执行:
  1. UpdateInputShapeToOpDesc: 更新 op_desc 的 input shape
  2. SetCallbackGetConstInputFuncToOperator: 
     - 对每个数据依赖输入，注册 callback
     - callback 内: GetInputTensor(idx) → ConvertRTTensorToGeTensor
  3. (*op_infer_fun)(*op): 调用 V1 infershape 函数
     - infer_func 内部构造 InferShapeContext
     - GetTensorAddress → IsInputDataDependency → callback → ConvertRTTensorToGeTensor
     - 调用 GetSizeFor2D → GetSizeValueFor2D → size_tensor->GetData<int32_t>()
  4. UpdateOutputShapeToOpDesc: 更新输出 shape
位置: Host CPU
```

#### ConvertRTTensorToGeTensor (`compatible_utils.h:34-58`)
```
输入: gert::Tensor* (placement=kOnHost, GetAddr()=host address)
执行: 构造 GeTensor, 复制 host 数据
      auto host_addr = src_tensor->GetAddr();  // ← 必须是 host 地址!
      dst_tensor = MakeShared<GeTensor>(desc, host_addr, size);
位置: Host CPU

⚠️ 注意: 此函数直接读 GetAddr() 当作 host 地址, 不做 D2H!
  如果上游 CopyD2H 未正确执行, 这里读到的是 device 地址 = 脏数据
```

---

## 4. Inershape 推导位置

### 4.1 编译期 Inershape（第一次）

```
位置: compiler/graph/passes/ 或 compiler/graph/refiner/shape_refiner.cc
调用: InferShapeInNeed → ShapeRefiner::InferShapeAndType
      → ConstructInferShapeContextInputs → GetTensorAddress
         → IsInputDataDependency(ir_index) → op.GetInputConstData() → 失败!
数据: size_tensor->GetAddr() == nullptr (ClearData)
结果: IsConstTensor 返回 false, output_h/w = UNKNOWN_DIM(-1)
```

### 4.2 执行期 Inershape（第二次，V2 内核）

```
位置: infer_shape_compatible.cc:243 CompatibleInferShape
调用: callback → ConvertRTTensorToGeTensor → V1 infer_func
      → InferShape4Resize2DWithConstSize (ops-cv-form)
数据: size_tensor->GetAddr() == host_addr (CopyD2H 拷贝后的值)
结果: 读 sizeof(int32_t)*2 = [h, w]
```

---

## 5. 数据依赖的处理全链路

### 5.1 注册检测（编译期）

```
IMPL_OP_INFERSHAPE(ResizeNearestNeighborV2)
  .InferShape(InferShape4Resize2DWithConstSize)
  .InputsDataDependency({IN_SIZE})    // ← 标记 input[1] = 数据依赖
```

### 5.2 Lowering 检测（编译期）

```
graph_converter.cc:68-69:
  ddi.IsDataDependent(input_index, is_data_dependent)     → true

placed_lowering_result.cc:318-345:
  GetOutputResult(..., is_data_dependent=true)
    → CreateDataDependentResult
      → DeviceHbmToHost
        → SyncStream + CopyD2H + BuildTensor 子图链

hybrid_model_builder.cc:468:
  src_node_item->to_const_output_id_list.emplace(output_idx)  // 标记输出需要缓存
```

### 5.3 运行时执行（V2 内核）

```
SyncStream (stream.cc)
  ├─ 获取源 stream (来自 lowering)
  └─ rtStreamSynchronize(stream)  ← ⚠️ 问题：用的 stream != JIT 的 stream_

CopyD2H (memory_copy.cc)
  ├─ 分配 host 内存
  ├─ rtMemcpyEx(host, device, size, DEVICE_TO_HOST)  ← 同步 D2H
  └─ ShareFrom 构建 GertTensorData (host 地址)

BuildTensor (bg_tensor.cc)
  ├─ 构造 gert::Tensor(placement=kOnHost, addr=host_addr)
  └─ 推送到下游 KernelContext

CompatibleInferShape (infer_shape_compatible.cc)
  ├─ GetInputTensor(idx) → gert::Tensor* (host placement)
  ├─ ConvertRTTensorToGeTensor → GeTensor
  └─ V1 infershape → GetData<int32_t>() → [h, w]
```

### 5.4 JIT 跨 EP 场景的问题

```
EP0 执行:
  │  所有 device 任务提交到 JIT:stream_
  │  ProcessAndExecuteGraphAsync 返回 (异步!)
  │
EP1 lowering:
  │  Data_0 的数据依赖源: op_desc->GetStreamId() = 0 (默认流)
  │  SyncStream 等的 stream = global_data.GetStreamById(0)
  │  ≠ JIT 的 stream_!

EP1 执行:
  │  SyncStream(stream_0) → stream 0 上无任务 → 立即返回
  │  CopyD2H → rtMemcpyEx(device, host, D2H) → 读 EP0 设备内存
  │  ⚠️ EP0 的 device 计算还在 stream_ 上未完成!
  │  → 读到脏数据 [64,64]
```

### 5.5 时序图

```
时间 ──────────────────────────────────────────────────→

stream_ (JIT):
  [EP0: device kernel 计算 [128,128]......................完成]

stream_0 (默认):
  [空]

EP0 host 回调:
  [PrepareConstInputs: D2H]                    ← 读到 64,64

EP1 host 线程池 (V2 内核):
  [SyncStream(stream_0)] 立即返回
  [CopyD2H: D2H]                              ← 读到 64,64
  [CompatibleInferShape]                      ← size=[64,64]

JIT 主线程:
  TransRtTensorToGeTensor → [128,128]         ← 此时 device 计算已完成
  nextPoint → EP1
```

---

## 6. Host vs Device 执行分布

### Host 上执行的部分

| 组件 | 文件 | 功能 |
|------|------|------|
| JIT 主循环 | `jit_executor.cc` | EP 调度、输入输出管理 |
| CompileAndLoad | `jit_executor.cc` | 图编译、模型加载 |
| NormalizeGraph | `graph_prepare.cc` | 图标准化、输入描述设置 |
| InferShapeInNeed | `shape_refiner.cc` | 编译期 Inershape |
| HybridModelBuilder | `hybrid_model_builder.cc` | V2 执行图构建 |
| PlacedLoweringResult | `placed_lowering_result.cc` | 数据依赖 lowering |
| SyncStream | `stream.cc` | 流同步 |
| CopyD2H | `memory_copy.cc` | 设备→主机拷贝 |
| BuildTensor | `bg_tensor.cc` | 构建 host Tensor |
| CompatibleInferShape | `infer_shape_compatible.cc` | V1 兼容 Inershape |
| ConvertRTTensorToGeTensor | `compatible_utils.h` | RT Tensor → Ge Tensor |
| GetSizeFor2D | ops-cv-form | 读 size_tensor 数据 |
| Tiling | 各 tiling 模块 | 切分参数计算 |

### Device 上执行的部分

| 操作 | 位置 | 说明 |
|------|------|------|
| 算子核心计算 | 各 NPU kernel | 真正的 ResizeNearestNeighborV2 计算 |
| H2D 拷贝 | `CopyHostInputsToDevice` | 输入数据 host→device |
| D2H 拷贝结果 | `PrepareConstInputs` / `CopyD2H` | 回调中读回 host（本质是 host 操作）|

### Stream 使用

| Stream | 创建者 | 用途 |
|--------|--------|------|
| `JIT:stream_` | `JitExecutor::Create` line 148 | EP0/EP1 所有 device 操作 |
| `stream_0` (默认) | lowering 分配 | SyncStream 等的流（与 JIT 不同）|
| `task.stream` | 外部传入 | 可选的用户指定 stream |

---

## 7. 关键文件索引

| 文件 | 作用 |
|------|------|
| `api/session/jit_execution/jit_executor.cc` | JIT 主入口，EP 循环调度 |
| `api/session/jit_execution/compile_context.cc` | 编译期 gert::Tensor → ge::Tensor 转换 |
| `compiler/graph/manager/graph_manager.cc` | 图编译与执行调度 |
| `runtime/v2/lowering/placement/placed_lowering_result.cc` | 数据依赖 lowering（生成 D2H 子图链）|
| `runtime/v2/lowering/graph_converter.cc` | V2 图转换，检测 IsDataDependent |
| `runtime/v2/kernel/common_kernel_impl/stream.cc` | SyncStream 内核 |
| `runtime/v2/kernel/common_kernel_impl/memory_copy.cc` | CopyD2H 内核 |
| `runtime/v2/kernel/common_kernel_impl/infer_shape_compatible.cc` | V1 兼容 Inershape 内核 |
| `runtime/v2/kernel/common_kernel_impl/compatible_utils.h` | ConvertRTTensorToGeTensor |
| `runtime/v2/graph_builder/bg_tensor.cc` | BuildTensor 内核 |
| `runtime/v1/hybrid/model/hybrid_model_builder.cc` | V1 hybrid 模型构建 |
| `graph_metadef/register/shape_inference.cc` | Inershape 上下文构造、GetTensorAddress |
| `ops-cv-form/.../resize_nearest_neighbor_v2_infershape.cpp` | ResizeNearestNeighborV2 Inershape |

---

## 8. 问题总结

### 根因

V2 lowering 中 `DeviceHbmToHost` 用 `op_desc->GetStreamId()` 获取 SyncStream 要等的流。在 JIT multi-EP 场景下，这个 ID 是编译期分配的 logic stream id（0 = 默认流），**不等于** JIT 外部创建的 `stream_`。导致 SyncStream 没等到 EP0 的 device 计算完成，CopyD2H 读到了 device 上的旧数据。

### 修复方向

1. **Workaround**: `aclrtSynchronizeStream(stream_)` — 在 JIT 主循环中手动同步，牺牲异步流水线性能
2. **正确修复**: 让 JIT 的 `stream_` 能被 V2 lowering 感知，使 `Data_0` 节点的 `GetStreamId()` 返回正确的 logic stream id
