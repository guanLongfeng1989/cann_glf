# OM2 DumpOpImpl 设计文档

## 1. 背景

### 1.1 问题

OM2 dump 框架当前通过 `ReportDfxTaskPreprocess` / `ReportDfxTaskPostprocess` C API 收集 task 信息用于 data dump、exception dump、profiling。但对于 HCCL task，由于 HCCL 算子的执行由 `HcomOpsKernelInfoStore::LoadTask` 接管（不走常规 kernel launch 路径），无法在 kernel 内部完成 tensor 数据的 dump。

V1（OM1）通过 `HcclTaskInfo::InsertDumpOp` 在 HCCL task 的 `LoadTask` 前后分别下发 `DumpDataInfo` AICPU kernel（称为 DumpOp），实现对 HCCL 算子输入/输出 tensor 的 dump。

OM2 需要在现有 dump 框架中补齐这一能力。

### 1.2 目标

在 OM2 dump 框架中新增一个**通用的** `DumpOpImpl` 类（`ge::dump::DumpOpImpl`），基于 `Om2TaskInfo` 的扁平 C 结构体信息构建 `OpMappingInfo` proto 并下发 `DumpDataInfo` AICPU kernel。当前首先用于 HCCL task，在 `PreprocessOm2TaskInfo`（task 执行前）和 `AddOm2TaskInfo`（task 执行后）中触发。

### 1.3 非目标

- 不修改 V1 `ge::DumpOp`（`base/common/dump/dump_op.h`）
- 不改变现有 data dump / exception dump / profiling 流程
- 不处理 FftsPlus dump 场景（后续按需扩展）

---

## 2. 架构

### 2.1 文件布局

```
runtime/om2/dump/
├── model_dump_c_api.cc          # C API — [修改] 透传调用，不变
├── model_dump_manager.h/.cc     # Manager — [修改] 持有 DumpOpImpl，HCCL 识别与触发
├── dump_op.h                    # [新增] OM2 通用 DumpOpImpl 声明
├── dump_op.cc                   # [新增] OM2 通用 DumpOpImpl 实现
├── dump_config.h/.cc            # 现有 DumpConfig，不变
├── data_dump_impl.h/.cc         # 现有 data dump，不变
├── exception_dump_impl.h/.cc    # 现有 exception dump，不变
└── ...
```

### 2.2 调用流程

```
ReportOm2TaskPreprocess (codegen 生成)
  └─ ReportDfxTaskPreprocess (C API)
       └─ ModelDumpManager::PreprocessOm2TaskInfo
            ├─ [现有] exception_impl_->ReportL0ExceptionDumpInfo()
            └─ [新增] if (task_type == HCCL && dump 开关开启)
                 └─ dump_op_->LaunchInputDump(task_info, model_info_)
                      └─ 构建 OpMappingInfo proto → 序列化 → rtCpuKernelLaunchWithFlag

      ... 原始 HCCL task 执行 (HcomOpsKernelInfoStore::LoadTask) ...

ReportLaunchedOm2Task (codegen 生成)
  └─ ReportDfxTaskPostprocess (C API)
       └─ ModelDumpManager::AddOm2TaskInfo
            ├─ [现有] data_dump_impl_->SaveTask() / exception_impl_->SaveOpInfo() / profiling
            └─ [新增] if (task_type == HCCL && dump 开关开启)
                 └─ dump_op_->LaunchOutputDump(task_info, model_info_)
                      └─ 构建 OpMappingInfo proto → 序列化 → rtCpuKernelLaunchWithFlag
```

### 2.3 类关系

```
ModelDumpManager
  ├─ DataDumpImpl       (现有)
  ├─ ExceptionDumpImpl  (现有)
  ├─ OverflowDumpImpl   (现有)
  ├─ ProfilingImpl      (现有)
  └─ DumpOpImpl             [新增] (std::unique_ptr)
```

`DumpOpImpl` 是通用类，不感知 task_type。HCCL 识别逻辑在 `ModelDumpManager` 中。

---

## 3. DumpOpImpl 类设计

### 3.1 接口

```cpp
namespace ge {
namespace dump {

class DumpOpImpl {
 public:
  DumpOpImpl() = default;
  ~DumpOpImpl();

  // 禁用拷贝
  DumpOpImpl(const DumpOpImpl &) = delete;
  DumpOpImpl &operator=(const DumpOpImpl &) = delete;

  // ====================================================================
  //  Dump 下发接口
  // ====================================================================

  // 下发 input dump（在 task launch 前调用）
  // model_info 由 ModelDumpManager 传入，一个模型一个，不变
  // 仅当 dump_mode 为 "input" 或 "all" 时执行实际 dump
  Status LaunchInputDump(const Om2TaskInfo &task_info,
                         const ModelDumpInfo &model_info,
                         bool need_device_args);

  // 下发 output dump（在 task launch 后调用）
  // 仅当 dump_mode 为 "output" 或 "all" 时执行实际 dump
  Status LaunchOutputDump(const Om2TaskInfo &task_info,
                          const ModelDumpInfo &model_info,
                          bool need_device_args);

 private:
  // 构建 OpMappingInfo proto
  Status BuildOpMappingInfo(const Om2TaskInfo &task_info,
                            const ModelDumpInfo &model_info,
                            const std::string &dump_mode);

  // 从 Om2TaskInfo 构建 Task proto 的 input 列表
  Status BuildInputs(const Om2TaskInfo &task_info,
                     toolkit::aicpu::dump::Task &task);

  // 从 Om2TaskInfo 构建 Task proto 的 output 列表
  Status BuildOutputs(const Om2TaskInfo &task_info,
                      toolkit::aicpu::dump::Task &task);

  // 从 Om2TaskInfo 构建 Task proto 的 workspace 列表
  void BuildWorkspaces(const Om2TaskInfo &task_info,
                       toolkit::aicpu::dump::Task &task);

  // 确定地址类型
  toolkit::aicpu::dump::AddressType GetAddrType(
      const Om2TaskInfo &task_info) const;

  // 分配 device 内存并拷贝序列化后的 proto
  Status ProtoMallocAndMemcpy(const std::string &proto_msg);

  // 下发 DumpDataInfo AICPU kernel
  Status ExecuteDump(const ModelDumpInfo &model_info, bool need_device_args);

  // 释放 device 内存
  void FreeDeviceMem();

  // ================================================================
  //  运行时状态（仅 device 内存，无配置状态）
  // ================================================================
  void *proto_dev_mem_ = nullptr;       // proto 序列化数据的 device 内存
  void *proto_size_dev_mem_ = nullptr;  // proto 大小的 device 内存
  toolkit::aicpu::dump::OpMappingInfo op_mapping_info_;
};

}  // namespace dump
}  // namespace ge
```

### 3.2 数据映射：Om2TaskInfo → OpMappingInfo Proto

#### 3.2.1 OpMappingInfo 顶层字段

| Proto 字段 | 来源 | 说明 |
|---|---|---|
| `dump_path` | `DumpConfig::Instance().GetDumpPath()` + `device_id` + `"/"` | 与 V1 一致 |
| `dump_step` | `DumpConfig::Instance().GetDumpStep()` | |
| `dump_data` | `DumpConfig::Instance().GetDumpData()` → `STATS_DUMP_DATA` 或 `TENSOR_DUMP_DATA` | |
| `flag` | `1` (kAiCpuLoadFlag) | |
| `model_name` | 优先 `ModelDumpInfo.om_name`（如果在用户 `dump_list` 中），否则用 `ModelDumpInfo.model_name`，再 fallback 到 `root_graph_name` | 对齐 V1 `SetDumpModelName` 优先级逻辑 |
| `model_id` | `ModelDumpInfo.model_id` | |
| `step_id_addr` | `ModelDumpInfo.step_id_addr` | 非 0 时设置 |
| `loop_cond_addr` | `ModelDumpInfo.loop_cond_addr` | 非 0 时设置 |
| `iterations_per_loop_addr` | `ModelDumpInfo.iterations_per_loop_addr` | 非 0 时设置 |

#### 3.2.2 Task (单个 task 条目)

| Proto 字段 | 来源 |
|---|---|
| `task_id` | `Om2TaskInfo.task_id` |
| `stream_id` | `Om2TaskInfo.stream_id` |
| `op.op_name` | `Om2TaskInfo.op_name` |
| `op.op_type` | `Om2TaskInfo.op_type` |
| `input[]` | `Om2TaskInfo.inputs` 数组（详见 3.2.3） |
| `output[]` | `Om2TaskInfo.outputs` 数组（详见 3.2.3） |
| `space[]` | `Om2TaskInfo.workspace_addrs` / `workspace_sizes`（详见 3.2.4） |

#### 3.2.3 Input / Output

| Proto 字段 | 来源 |
|---|---|
| `data_type` | `Om2TaskIoEntry.tensor->data_type` |
| `format` | `Om2TaskIoEntry.tensor->format` |
| `shape.dim[]` | `Om2TaskIoEntry.tensor->shape_dims[0..shape_dims_num-1]` |
| `size` | `Om2TaskIoEntry.tensor->size` |
| `address` | `Om2TaskInfo.args_base + Om2TaskIoEntry.offset` |
| `offset` | `UINT64_MAX`（对齐 V1，非 raw address 场景不使用 offset） |
| `addr_type` | raw address 模式用 `RAW_ADDR`，否则 `TRADITIONAL_ADDR` |

#### 3.2.4 Workspace

| Proto 字段 | 来源 |
|---|---|
| `type` | `LOG` |
| `data_addr` | `Om2TaskInfo.workspace_addrs[i]` |
| `size` | `Om2TaskInfo.workspace_sizes[i]` |

### 3.3 Dump 模式控制

`LaunchInputDump` 和 `LaunchOutputDump` 内部根据 `DumpConfig::GetDumpMode()` 决定是否实际执行：

| DumpConfig mode | LaunchInputDump | LaunchOutputDump |
|---|---|---|
| `"input"` | ✅ 执行 | ❌ 跳过 |
| `"output"` | ❌ 跳过 | ✅ 执行 |
| `"all"` | ✅ 执行 | ✅ 执行 |

### 3.4 Device 内存管理

- `LaunchInputDump` / `LaunchOutputDump` 每次调用时分配新的 device 内存用于当前 proto
- 析构函数释放所有 device 内存（`aclrtFree`）
- 对齐 V1 的 `DumpOp::~DumpOp()` 模式

---

## 4. ModelDumpManager 修改

### 4.1 新增成员

```cpp
class ModelDumpManager {
  // ...
 private:
  std::unique_ptr<DumpOpImpl> dump_op_;  // [新增]
};
```

### 4.2 构造函数修改

```cpp
ModelDumpManager::ModelDumpManager(uint32_t model_id)
    : model_id_(model_id) {
  // ... 现有初始化 ...
  dump_op_ = std::make_unique<DumpOpImpl>();  // [新增]
}
```

### 4.3 SetModelDumpInfo

`ModelDumpInfo` 结构体新增 `om_name` 字段（OM 文件 basename，用于 dump 模型名匹配）：

```cpp
struct ModelDumpInfo {
  uint32_t model_id;
  const char* model_name;
  const char* om_name;          // [新增] OM 文件 basename（无目录、无扩展名）
  const char* root_graph_name;
  uint32_t device_id;
  void* rt_model_handle;
  uint64_t step_id_addr;
  uint64_t loop_cond_addr;
  uint64_t iterations_per_loop_addr;
};
```

`ModelDumpManager::SetModelDumpInfo` 方法签名不变，`DumpOpImpl` 通过方法参数获取 `model_info_`。

### 4.4 PreprocessOm2TaskInfo 修改

```cpp
Status ModelDumpManager::PreprocessOm2TaskInfo(const Om2TaskInfo &task_info) {
  const char *op_name = (task_info.op_name != nullptr) ? task_info.op_name : "";
  GELOGD("PreprocessOm2TaskInfo: op_name=%s, task_type=%u", op_name, task_info.task_type);

  // [现有] L0 异常 dump
  if (task_info.l0_exception_dump_info != nullptr) {
    GE_CHK_STATUS_RET(exception_impl_->ReportL0ExceptionDumpInfo(task_info));
  }

  // [新增] HCCL task input dump
  if (task_info.task_type == static_cast<uint32_t>(ModelTaskType::MODEL_TASK_HCCL)) {
    if (DumpConfig::Instance().IsDataDumpEnabled() &&
        DumpConfig::Instance().IsOpNeedDump(op_name)) {
      // HCCL stream 创建时一定带 RT_STREAM_FORCE_COPY，因此 need_device_args 恒为 false
      GE_CHK_STATUS_RET(dump_op_->LaunchInputDump(task_info, model_info_, false));
    }
  }

  return SUCCESS;
}
```

### 4.5 AddOm2TaskInfo 修改

```cpp
Status ModelDumpManager::AddOm2TaskInfo(const Om2TaskInfo &task_info) {
  const char *op_name = (task_info.op_name != nullptr) ? task_info.op_name : "";
  // ... 现有 data dump / exception dump / profiling 逻辑 ...

  // [新增] HCCL task output dump（放在现有逻辑之后，确保 task 已执行完毕）
  if (task_info.task_type == static_cast<uint32_t>(ModelTaskType::MODEL_TASK_HCCL)) {
    if (DumpConfig::Instance().IsDataDumpEnabled() &&
        DumpConfig::Instance().IsOpNeedDump(op_name)) {
      // HCCL stream 创建时一定带 RT_STREAM_FORCE_COPY，因此 need_device_args 恒为 false
      GE_CHK_STATUS_RET(dump_op_->LaunchOutputDump(task_info, model_info_, false));
    }
  }

  return SUCCESS;
}
```

---

## 5. 关键决策

### 5.1 DumpOpImpl 是通用的，HCCL 识别在 Manager 层

- `DumpOpImpl` 只接受 `Om2TaskInfo`、`ModelDumpInfo` 和 `DumpConfig`，不关心 task_type
- `ModelDumpManager` 中通过 `task_info.task_type == MODEL_TASK_HCCL` 判断是否触发
- 未来如需对其他 task_type 也插入 DumpOpImpl，只需在 Manager 层增加判断条件，DumpOpImpl 自身无需改动

### 5.2 地址计算

- `address` = `Om2TaskInfo.args_base + Om2TaskIoEntry.offset`
- `addr_type`：当 `task_info.is_raw_address` 非零时使用 `RAW_ADDR`，否则使用 `TRADITIONAL_ADDR`
- 对齐 V1 `DumpOp::GetAddrType()` 逻辑（OM2 场景下暂不需要 `NOTILING_ADDR`）

> **⚠️ 实现时需验证**：V1 中 `io_addrs_` 是从 host 端 task_def 解析的已决议地址。OM2 场景下，若 `args_base` 为 device 地址，`args_base + offset` 给出的是 args buffer 中存储指针的槽位地址，而非 tensor 数据本身的地址。DumpDataInfo kernel 在 device 端执行，可以解引用 device 指针。实现时需确认：
> - 若 `offset` 槽位中存储的值即为 tensor 数据地址（raw address），kernel 可自行解引用
> - 若 `device_address`（Om2Tensor 预留字段）在调用方已填充为实际地址，优先使用 `device_address`
> - 必要时在构建 proto 前通过 `aclrtMemcpy(DEVICE_TO_HOST)` 从 args buffer 读取实际地址

### 5.3 不引入 V1 依赖

- 不依赖 `OpDesc`、`DumpProperties`、`DavinciModel` 等 V1 概念
- 所有数据从 `Om2TaskInfo`（扁平 C 结构体）、`DumpConfig`（singleton）、`ModelDumpInfo`（Manager 持有）获取
- 仅复用 `toolkit::aicpu::dump::OpMappingInfo` proto 定义和 `DumpDataInfo` kernel

### 5.4 每次调用独立构建 proto

- `LaunchInputDump` 和 `LaunchOutputDump` 每次独立构建完整的 `OpMappingInfo` proto
- 不复用前一次的 proto 状态（避免 input/output dump 互相干扰）
- `op_mapping_info_.clear_task()` 在每次构建前调用

### 5.5 `om_name` 数据来源

`om_name` 对应 V1 的 `DavinciModel::om_name_`（OM 文件 basename，无目录、无扩展名）。与 `model_name`（编译期写入 `model_meta.json` 的图名）不同，`om_name` 在编译期未知（用户可任意命名 .om 文件），只能在运行期从加载的文件路径推导：

```
Om2ModelExecutor::Load()
  → LoadOm2DataFromFile(file_path)
      model_data.om_path = file_path
      run_model_info_.om_name = GetBaseNameFromFileName(file_path)   // [新增]
        → InitModelDumpInfo()
            model_dump_info.om_name = run_model_info_.om_name.c_str()  // [新增]
              → dump_manager_->SetModelDumpInfo(model_dump_info)
```

`GetBaseNameFromFileName` 逻辑：去掉目录前缀和文件扩展名，例如 `/path/to/resnet50.om` → `"resnet50"`。

> **注意**：`om_name` 仅在 dump 模型名匹配中使用，不影响 `model_meta.json` 或其他已有结构。

### 5.6 `need_device_args` 参数

`need_device_args` 控制 AICPU kernel 启动参数的内存位置：

- **`true`**：将内核参数预拷贝到 device 内存，设置 `isNoNeedH2DCopy=1`。用于非 `RT_STREAM_FORCE_COPY` 流。
- **`false`**：内核参数留在 host 端，设置 `isNoNeedH2DCopy=0`，由 runtime 在启动时拷贝。用于 `RT_STREAM_FORCE_COPY` 流。

对齐 V1 `DumpOp::LaunchDumpOp(false, need_device_args)` 中 `need_device_args` 的语义：

```cpp
// V1: need_device_args = (stream_flag_ & RT_STREAM_FORCE_COPY) == 0U
// HCCL stream 创建时一定带 RT_STREAM_FORCE_COPY → need_device_args 恒为 false
return dump_op->LaunchDumpOp(false, (stream_flag_ & RT_STREAM_FORCE_COPY) == 0U);
```

**对 HCCL task**：`need_device_args` 恒为 `false`（因为 HCCL stream 创建时必须带 `RT_STREAM_FORCE_COPY` 标志）。调用方在 `PreprocessOm2TaskInfo` / `AddOm2TaskInfo` 中直接传 `false`。

**对未来扩展**：`LaunchInputDump` / `LaunchOutputDump` 已预留 `need_device_args` 参数。如果后续有其他 task_type 也需要 DumpOpImpl，且其 stream 不带 `RT_STREAM_FORCE_COPY`，调用方传 `true` 即可，DumpOpImpl 自身无需改动。

---

## 6. 错误处理

| 场景 | 处理 |
|---|---|
| `task_info.op_name` 不在 dump_list 中 | 静默跳过（`LaunchInputDump`/`LaunchOutputDump` 内部检查） |
| `DumpConfig` dump_mode 不匹配 | 静默跳过（如 mode="output" 时 `LaunchInputDump` 直接返回 SUCCESS） |
| proto 序列化失败 | 返回错误码 |
| `aclrtMalloc` / `aclrtMemcpy` 失败 | 返回 RT_ERROR_TO_GE_STATUS |
| `rtCpuKernelLaunchWithFlag` 失败 | 返回错误码 |
| `instance_handle` 或 `task_info` 为空 | 在 C API 层拦截，返回 `PARAM_INVALID`（现有逻辑） |

---

## 7. 文件清单

| 文件 | 操作 | 说明 |
|---|---|---|
| `runtime/om2/dump/dump_op.h` | 新增 | DumpOpImpl 类声明 |
| `runtime/om2/dump/dump_op.cc` | 新增 | DumpOpImpl 类实现 |
| `runtime/om2/dump/model_dump_manager.h` | 修改 | 新增 `dump_op_` 成员 |
| `runtime/om2/dump/model_dump_manager.cc` | 修改 | 构造函数、PreprocessOm2TaskInfo、AddOm2TaskInfo |
| `runtime/om2/om2_model_executor.cc` | 修改 | `LoadOm2DataFromFile` 中提取 `om_name`，`InitModelDumpInfo` 中传入 `ModelDumpInfo` |
| `runtime/om2/CMakeLists.txt` | 修改 | 新增 dump_op.cc 编译目标 |

---

## 8. 测试要点

1. **单元测试**：Mock `Om2TaskInfo`，验证 `DumpOpImpl::LaunchInputDump` / `LaunchOutputDump` 在不同 `DumpConfig::dump_mode` 下的行为
2. **集成测试**：构造 `MODEL_TASK_HCCL` 类型的 task_info，验证 `ModelDumpManager::PreprocessOm2TaskInfo` 和 `AddOm2TaskInfo` 正确触发 DumpOpImpl
3. **边界测试**：
   - `op_name` 不在 dump_list 中时不触发 DumpOpImpl
   - `IsDataDumpEnabled() == false` 时不触发
   - task_info 的 inputs/outputs 为空
   - dump_mode 为 "input" 时 `LaunchOutputDump` 是空操作
   - dump_mode 为 "output" 时 `LaunchInputDump` 是空操作
4. **资源测试**：多次调用后 device 内存正确释放，无泄漏
