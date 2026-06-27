# 在线场景 HCCL Task OpsKernelInfoStore 完整生命周期

# 简介

## 目的

本文档描述在线场景（框架适配层通过 `GeSession::AddGraph` 在线编译图并执行）下，HCCL Task 使用到的 `OpsKernelInfoStore` 对象的完整生命周期，包括创建、获取、使用（PrepareTaskAsync / LoadTask / UnloadTask）、销毁各阶段的输入数据和行为。

## 范围

- 在线场景（online）：`GeSession::AddGraph` 在线编译 → `GeSession::RunGraph` 执行
- 仅 V1 静态执行器路径（`DavinciModel` + `HcclTaskInfo`）
- 涉及组件：`OpsKernelExecutorManager`、`PluginManager`、`HcomOpsKernelInfoStore`、`HcclTaskInfo`、`TaskGenerator`

---

# 总体流程

框架适配层（TorchAir/TF Adapter）通过 `GeSession::AddGraph` 在线编译图并执行，有图编译阶段。`TaskGenerator::SetKernelInfo` 在编译阶段将 `OpsKernelInfoStorePtr` 注入 OpDesc ext attr。

```
进程启动                  图编译 + 模型加载                      模型执行              模型卸载              进程退出
  │                          │                                     │                    │                    │
  ├─ aclInit                 ├─ GeSession::AddGraph                ├─ GeSession::       ├─ GeSession::       ├─ aclFinalize
  │   └─ aclrtSetDevice      │  └─ GraphManager::AddGraph          │    RunGraph        │    RemoveGraph     │
  │                          │     └─ (图编译)                     │   └─ GraphManager::│      └─ ModelManager│
  ├─ GEInitialize /          │        └─ TaskGenerator::           │      RunGraph      │         ::UnloadModel│
  │  GEInitializeV2          │           SetKernelInfo ★           │      └─ DavinciModel│   └─ DavinciModel  │
  │   └─ GeExecutor::        │           └─ GELib::GetInstance()   │         ::NnExecute │      ::Unload       │
  │      Initialize          │              .OpsKernelManagerObj() │            └─ (stream│      └─ HcclTaskInfo│
  │       └─ OpsKernelExecutor│              .GetOpsKernelInfoStore│            上task自动│         ::Release   │
  │          Manager::        │                 (op_kernel_lib_name)│            执行)    │            └─ store->│
  │          Initialize       │              └─ op_desc->SetExtAttr│                    │               UnloadTask│
  │           └─ options 中   │                 ("OpsKernelInfoStorePtr",                │                    │
  │              hcclFlag="1" │                  kernel_info_store.get())                │                    │
  │              → 预加载     │                                     │                    │                    │
  │              libhcom_     │        └─ (模型加载)                 │                    │                    │
  │              graph_       │           └─ DavinciModel::Load      │                    │                    │
  │              adaptor.so   │              ├─ HcclTaskInfo::Init   │                    │                    │
  │              └─ HcomOpsKernel│              │  ├─ GetPrivateDefByTaskDef            │                    │
  │                 InfoStore::│              │  │  └─ TryGetExtAttr → 非 nullptr       │                    │
  │                 Initialize │              │  │     (编译阶段已注入)                  │                    │
  │                           │              │  └─ store->PrepareTaskAsync(ge_task)     │                    │
  │                           │              │                                    │                    │
  │                           │              └─ DavinciModel::DistributeTask            │                    │
  │                           │                 └─ HcclTaskInfo::Distribute              │                    │
  │                           │                    └─ store->LoadTask(ge_task) ★         │                    │
  │                           │                        │                               │                    │
  ├─ OpsKernelExecutorManager::Finalize ◄───────────────────────────────────────────────┘────────────────────┘
  │   └─ executors_.clear() → HcomOpsKernelInfoStore 析构
  │   └─ InvokeAll("Finalize") → HcomOpsKernelInfoStore::Finalize
  │   └─ mmDlclose (libhcom_graph_adaptor.so)
```

## 在线场景关键特征

| 特征 | 说明 |
|------|------|
| `OpsKernelInfoStorePtr` ext attr | **非 nullptr**（`TaskGenerator::SetKernelInfo` 编译阶段注入） |
| HCCL 插件加载时机 | 进程启动时 `OpsKernelExecutorManager::Initialize` 预加载（`options["ge.exec.hcclFlag"]=="1"` 时加载 `libhcom_graph_adaptor.so`） |
| `OpsKernelExecutorManager::Initialize` | 进程启动时调用，`GetExecutorPluginLibPaths` 返回 `libhcom_graph_adaptor.so` 路径，**预加载** |
| `options_` 来源 | 框架适配层通过 `GEInitializeV2(options)` 传入，含 `hcclFlag="1"` |
| `kernel_lib_name` 来源 | 图编译阶段 `OpDesc->GetOpKernelLibName()`，HCCL 引擎设置 |
| 图编译阶段额外步骤 | `TaskGenerator::SetKernelInfo` 遍历所有 node，对 HCCL/DVPP 算子调用 `SetExtAttr("OpsKernelInfoStorePtr", store.get())` |

---

# 阶段1：进程启动 — OpsKernelInfoStore 创建

## 1.1 触发入口

由对外接口 `GEInitializeV2` / `GEInitialize` 触发，完整调用链：

```
用户/框架适配层调用:
  GEInitialize(map<string,string>)               // ge_api.cc:197 — 旧版接口
    └─ GEInitializeV2(map<AscendString,AscendString>)  // ge_api.cc:216 → ge_api_v2.cc:340 — 新版接口
         └─ GEInitializeImpl(options)             // ge_api_v2.cc:222
              ├─ GELib::Initialize(options)
              └─ GeExecutor::Initialize(options)  // ge_api_v2.cc:321
                    └─ OpsKernelExecutorManager::GetInstance().Initialize(options)  // ge_executor.cc:289
```

| 对外接口 | 位置 | 说明 |
|---------|------|------|
| `GEInitialize(map<string,string>)` | `ge_api.cc:197` | 旧版，接受 `std::map` |
| `GEInitialize(map<AscendString,AscendString>)` | `ge_api.cc:216` | 新版，转发到 `GEInitializeV2` |
| `GEInitializeV2(map<AscendString,AscendString>)` | `ge_api_v2.cc:340` | 新版，转发到 `GEInitializeImpl` |

三个入口最终都汇聚到 `GEInitializeImpl`（ge_api_v2.cc:222），其中第321行调用 `GeExecutor::Initialize(options)`，再由 `GeExecutor::Initialize` 内部调用 `OpsKernelExecutorManager::GetInstance().Initialize(options)`。

`GeExecutor::Initialize` 有两个重载：

```cpp
// ge_executor.cc:269 — 带 options 参数（由 GEInitializeImpl 调用）
Status GeExecutor::Initialize(const std::map<std::string, std::string> &options) {
  // ...
  GE_CHK_STATUS_RET_NOLOG(OpsKernelExecutorManager::GetInstance().Initialize(options));
  // ...
}

// ge_executor.cc:359 — 无参数版本（内部构造默认 options 后转发）
Status GeExecutor::Initialize() {
  const std::map<std::string, std::string> options({
      {OPTION_EXEC_JOB_ID, "1"},            // "ge.exec.jobId" = "1"
      {OPTION_EXEC_PROFILING_MODE, ""},      // "ge.exec.profilingMode" = ""
      {OPTION_EXEC_PROFILING_OPTIONS, ""}    // "ge.exec.profilingOptions" = ""
  });
  return GeExecutor::Initialize(options);
}
```

## 1.2 options 输入数据

框架适配层通过 `GEInitializeV2(options)` 传入的 options 会透传到 `OpsKernelExecutorManager::Initialize`。在线场景下 options 必须包含 `hcclFlag="1"` 以触发 HCCL 插件预加载：

| 参数 key | 参数 value | 说明 |
|----------|-----------|------|
| `OPTION_EXEC_HCCL_FLAG` (`"ge.exec.hcclFlag"`) | `"1"` | **在线场景必须设置**，触发预加载 `libhcom_graph_adaptor.so` |
| `OPTION_EXEC_JOB_ID` (`"ge.exec.jobId"`) | `"1"` | jobId 占位值 |
| `OPTION_EXEC_PROFILING_MODE` | `""` | profiling 关闭 |
| `OPTION_EXEC_PROFILING_OPTIONS` | `""` | profiling 选项为空 |

## 1.3 OpsKernelExecutorManager::Initialize

```cpp
// ops_kernel_executor_manager.cc:37-47
Status OpsKernelExecutorManager::Initialize(const std::map<std::string, std::string> &options) {
  options_ = options;                                          // 保存 options
  const std::string &lib_paths = GetExecutorPluginLibPaths(options);  // 根据 options 决定是否预加载
  if (lib_paths.empty()) {
    GELOGI("No library to load");
    return SUCCESS;                                            // 不预加载
  }
  GE_CHK_STATUS_RET(InitializePlugin(executor_plugin_, lib_paths), "Failed to initialize executor plugins");
  return SUCCESS;
}
```

### GetExecutorPluginLibPaths 逻辑

```cpp
// ops_kernel_executor_manager.cc:28-35
std::string OpsKernelExecutorManager::GetExecutorPluginLibPaths(const std::map<std::string, std::string> &options) {
  const auto &iter = options.find(OPTION_EXEC_HCCL_FLAG);   // "ge.exec.hcclFlag"
  if ((iter != options.cend()) && (iter->second == "1")) {
    return RealPath(GetModelPath().append("libhcom_graph_adaptor.so").c_str());
  }
  return "";
}
```

| 输入 | 条件 | 结果 |
|------|------|------|
| `options["ge.exec.hcclFlag"] == "1"` | **在线场景** | 预加载 `libhcom_graph_adaptor.so` |
| 其他 | 非在线场景 | 返回空，不预加载 |

### InitializePlugin 加载流程

```cpp
// ops_kernel_executor_manager.cc:84-104
Status OpsKernelExecutorManager::InitializePlugin(PluginManager &plugin_manager, const std::string &plugin_paths) {
  // 1. 检查必需符号
  const std::vector<std::string> func_check_list = {"Initialize", "GetOpsKernelInfoStores", "Finalize"};

  // 2. dlopen 加载 so
  GE_CHK_STATUS_RET(plugin_manager.LoadSo(plugin_paths, func_check_list));

  // 3. 调用 HcomOpsKernelInfoStore::Initialize(options_)
  plugin_manager.InvokeAll<map<string,string>&, Status>("Initialize", options_);

  // 4. 调用 GetOpsKernelInfoStores 获取 store 实例
  map<string, shared_ptr<OpsKernelExecutor>> new_executors;
  plugin_manager.InvokeAll("GetOpsKernelInfoStores", new_executors);

  // 5. 注册到 executors_ map
  executors_.insert(new_executors.cbegin(), new_executors.cend());
}
```

### PluginManager::LoadSo 内部逻辑

```
LoadSo(path, func_check_list):
  flags = RTLD_NOW | RTLD_GLOBAL
  LoadSoWithFlags(path, flags, func_check_list):
    SplitPath(path) → path_vec
    for single_path in path_vec:
      ① RealPath 校验
      ② ValidateSo: stat 文件大小 + ELF magic 校验
      ③ mmDlopen(single_path, flags)
      ④ 检查必需符号: for func in func_check_list: mmDlsym(handle, func)
      ⑤ handles_[file_name] = handle
```

### so 信息

| 属性 | 值 |
|------|-----|
| 文件名 | `libhcom_graph_adaptor.so` |
| 必需导出符号 | `Initialize`、`GetOpsKernelInfoStores`、`Finalize` |
| 依赖 | `libgert.so`、`libhcomm.so`、`libgraph.so`、`libruntime.so`、`libplatform.so` 等 |

### 加载结果

```
executors_["ops_kernel_info_hccl"] = shared_ptr<HcomOpsKernelInfoStore>
```

`HcomOpsKernelInfoStore` 对象被创建并初始化（`Initialize(options_)` 已调用），存入 `OpsKernelExecutorManager::executors_` map 中。

## 1.4 在线场景结论

在线场景下，进程启动时 `OpsKernelExecutorManager::Initialize` **预加载** `libhcom_graph_adaptor.so`，`HcomOpsKernelInfoStore` 对象在此时即被创建并初始化。

---

# 阶段2：图编译 — OpsKernelInfoStorePtr 注入

## 2.1 触发入口

`GeSession::AddGraph` → `GraphManager::AddGraph` → 图编译 → `TaskGenerator::SetKernelInfo`

## 2.2 TaskGenerator::SetKernelInfo

```cpp
// task_generator.cc:469-485
Status TaskGenerator::SetKernelInfo() {
  const auto &ge_lib = GELib::GetInstance();
  GE_ASSERT_NOTNULL(ge_lib);
  GE_ASSERT_TRUE(ge_lib->InitFlag());
  for (const auto node : nodes_) {
    GE_ASSERT_NOTNULL(node);
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    const std::string &op_kernel_lib_name = op_desc->GetOpKernelLibName();
    // Set opsKernelInfoStorePtr for hccl which will be use in DistributeTask and InitTaskInfo
    if (kHcclDvppKernelInfoNames.count(op_kernel_lib_name) > 0) {
      auto kernel_info_store = ge_lib->OpsKernelManagerObj().GetOpsKernelInfoStore(op_kernel_lib_name);
      GE_ASSERT_NOTNULL(kernel_info_store);
      (void)op_desc->SetExtAttr("OpsKernelInfoStorePtr", kernel_info_store.get());
    }
  }
  return SUCCESS;
}
```

### HCCL/DVPP kernel lib name 集合

```cpp
// task_generator.cc:50-51
const std::set<std::string> kHcclDvppKernelInfoNames = {
    "ops_kernel_info_hccl",
    "ops_kernel_info_hccl_gradtune",
    "hvd_ops_kernel_info",
    "dvpp_ops_kernel_info_store"
};
```

### 注入逻辑

1. 遍历图中所有 node
2. 获取 `op_desc->GetOpKernelLibName()`（HCCL 引擎在算子编译阶段设置，如 `"ops_kernel_info_hccl"`）
3. 若 kernel lib name 在 `kHcclDvppKernelInfoNames` 集合中：
   - 从 `GELib::GetInstance().OpsKernelManagerObj().GetOpsKernelInfoStore(op_kernel_lib_name)` 获取 `shared_ptr<OpsKernelInfoStore>`
   - 调用 `op_desc->SetExtAttr("OpsKernelInfoStorePtr", kernel_info_store.get())` 注入裸指针

### 输入数据

| 输入 | 来源 | 在线场景的值 |
|------|------|-------------|
| `op_desc->GetOpKernelLibName()` | 图编译阶段 HCCL 引擎设置 | `"ops_kernel_info_hccl"` 或 `"ops_kernel_info_hccl_gradtune"` 或 `"hvd_ops_kernel_info"` |
| `GELib::GetInstance().OpsKernelManagerObj()` | 进程启动时初始化 | `OpsKernelManager` 单例，已加载 HCCL 插件 |

### 与阶段1的关系

阶段1预加载的 `libhcom_graph_adaptor.so` 注册的 `HcomOpsKernelInfoStore` 实例存放在 `OpsKernelManager::ops_kernel_store_` map 中。阶段2通过 `GetOpsKernelInfoStore(op_kernel_lib_name)` 从该 map 中查找并获取 `shared_ptr`，取 `.get()` 得到裸指针注入 OpDesc ext attr。

---

# 阶段3：模型加载 — OpsKernelInfoStore 获取

## 3.1 触发入口

`DavinciModel::Load` → `TaskInfoFactory::Create(MODEL_TASK_HCCL)` → `HcclTaskInfo::Init`

## 3.2 GetPrivateDefByTaskDef — 获取 ops_kernel_store_

```cpp
// hccl_task_info.cc:663-680
void HcclTaskInfo::GetPrivateDefByTaskDef(const OpDescPtr &op_desc, const domi::TaskDef &task) {
  // 第一步：从 OpDesc ext attr 获取（在线场景非 nullptr，编译阶段已注入）
  ops_kernel_store_ = op_desc->TryGetExtAttr<OpsKernelExecutor *>("OpsKernelInfoStorePtr", nullptr);

  // 第二步：兜底，从 OpsKernelExecutorManager 单例获取（在线场景通常不走此分支）
  if ((ops_kernel_store_ == nullptr) &&
      (OpsKernelExecutorManager::GetInstance().GetExecutor(op_desc->GetOpKernelLibName(), ops_kernel_store_) != SUCCESS)) {
    return;  // 获取失败
  }

  // 第三步：解析 private_def
  const std::string &private_def_temp = task.private_def();
  // ... aclrtMallocHost + aclrtMemcpy ...
}
```

### 在线场景 ext attr 状态

| 场景 | ext attr 状态 | 原因 |
|------|-------------|------|
| **在线编译** | **非 nullptr** | `TaskGenerator::SetKernelInfo` 在阶段2编译阶段已注入 |

在线场景下，第一步 `TryGetExtAttr` 即返回有效指针，**不走兜底路径**。

### 输入数据

| 输入 | 来源 | 在线场景的值 |
|------|------|-------------|
| `op_desc->GetOpKernelLibName()` | 图编译阶段 HCCL 引擎设置 | `"ops_kernel_info_hccl"` 或 `"ops_kernel_info_hccl_gradtune"` 或 `"hvd_ops_kernel_info"` |
| `task.private_def()` | 图编译阶段 `TaskGenerator` 生成的 `TaskDef` | HCCL 插件编译期生成的私有数据（二进制 blob） |

## 3.3 兜底路径：OpsKernelExecutorManager::GetExecutor

在线场景通常不走此路径，但作为兜底机制保留：

```cpp
// ops_kernel_executor_manager.cc:49-67
Status OpsKernelExecutorManager::GetExecutor(const std::string &name, OpsKernelExecutor *&executor) {
  const std::lock_guard<std::mutex> lk(mu_);

  // HCCL 插件首次使用时按需加载（在线场景已在阶段1预加载，不会进入此分支）
  if ((kHcclKernelInfoStoreNames.count(name) > 0U) && (hccl_executor_plugin_ == nullptr)) {
    auto hccl_executor_plugin = MakeUnique<PluginManager>();
    GE_CHK_STATUS_RET(InitializePlugin(*hccl_executor_plugin, GetHcclExecutorPluginLibPath()));
    hccl_executor_plugin_ = std::move(hccl_executor_plugin);
  }

  // 从 map 中查找
  const auto it = executors_.find(name);
  if (it == executors_.cend()) {
    return FAILED;
  }
  executor = it->second.get();  // 返回裸指针
  return SUCCESS;
}
```

### HCCL kernel lib name 集合

```cpp
// ops_kernel_executor_manager.cc:23-25
const std::set<std::string> kHcclKernelInfoStoreNames = {
    "ops_kernel_info_hccl",
    "ops_kernel_info_hccl_gradtune",
    "hvd_ops_kernel_info"
};
```

### 兜底 so 路径

```cpp
// ops_kernel_executor_manager.cc:79-82
std::string OpsKernelExecutorManager::GetHcclExecutorPluginLibPath() {
  const std::string path_base = GetModelPath();   // 从 ASCEND_HOME_PATH/lib64 获取
  return path_base + "libhcom_executor.so";       // 兜底加载的 so（与预加载的 libhcom_graph_adaptor.so 不同）
}
```

---

# 阶段4：PrepareTaskAsync — 预准备

## 4.1 触发入口

`HcclTaskInfo::Init`（hccl_task_info.cc:48-168）

## 4.2 输入数据 — GETaskInfo

```cpp
// hccl_task_info.cc:157-163
GETaskInfo ge_task;
TransToGETaskInfo(ge_task);                                           // 填充 ge_task
const auto result = ops_kernel_store_->PrepareTaskAsync(ge_task);     // 预准备
```

### TransToGETaskInfo 构造的 GETaskInfo

```cpp
// hccl_task_info.cc:648-661
void HcclTaskInfo::TransToGETaskInfo(GETaskInfo &ge_task) const {
  ge_task.id = id_;                                              // 全局递增 task id
  ge_task.type = MODEL_TASK_HCCL;                                // 固定值
  ge_task.stream = stream_;                                      // 主 stream
  ge_task.kernelHcclInfo = kernel_hccl_infos_;                   // HCCL 参数列表
  ge_task.privateDef = private_def_;                             // HCCL 插件私有数据
  ge_task.privateDefLen = private_def_len_;                      // 私有数据长度
  ge_task.opsKernelStorePtr = ops_kernel_store_;                 // store 指针
  ge_task.needRefresh = IsFeatureBaseRefreshable(davinci_model_); // 是否需要地址刷新
  for (auto &info : ge_task.kernelHcclInfo) {
    info.hcclStreamList = hccl_stream_list_;                     // follow stream 列表
  }
}
```

### GETaskInfo 字段来源

| 字段 | 类型 | 来源 | 说明 |
|------|------|------|------|
| `id` | `uint32_t` | `hccl_task_id.fetch_add(1)` | 全局递增，进程级唯一 |
| `type` | `uint16_t` | `MODEL_TASK_HCCL` | 固定值 |
| `stream` | `void*` | `DavinciModel::stream_list_[stream_id]` | 主 stream |
| `privateDef` | `void*` | `TaskDef.private_def()` → `aclrtMallocHost` + `aclrtMemcpy` | HCCL 编译期生成的私有数据 |
| `privateDefLen` | `uint32_t` | `TaskDef.private_def().size()` | 私有数据长度 |
| `opsKernelStorePtr` | `void*` | `TryGetExtAttr("OpsKernelInfoStorePtr")`（编译阶段注入） | store 裸指针 |
| `needRefresh` | `bool` | `IsFeatureBaseRefreshable()` | 动态地址刷新标志 |
| `rt_attached_streams` | `vector<void*>` | `OpDesc::GetAttachedStreamIds()` → `DavinciModel::stream_list_` | 附加 stream |

### GETaskKernelHcclInfo 字段来源

| 字段 | 类型 | 来源 | 说明 |
|------|------|------|------|
| `hccl_type` | `string` | `TaskDef.kernel_hccl().hccl_type()` | 如 `"HcomAllReduce"` |
| `inputDataAddr` | `void*` | `SetAddrs`: args 区槽位或绝对地址 | input 数据地址 |
| `outputDataAddr` | `void*` | `SetAddrs`: UpdateOutputAddr/IsReduceOp 分支 | output 数据地址 |
| `count` | `int64_t` | `HcomOmeUtil::GetHcclCount(op_desc)` | 通信元素个数 |
| `dataType` | `int32_t` | `HcomOmeUtil::GetHcclDataType(op_desc)` | HCCL_DATA_TYPE_* |
| `opType` | `int32_t` | `HcomOmeUtil::GetHcclOperationType(op_desc)` | HCCL_REDUCE_*（仅 reduce 类） |
| `rootId` | `int64_t` | `HcomOmeUtil::GetAllRootId(op_desc)` | root rank（仅 broadcast/gather） |
| `workSpaceMemSize` | `uint64_t` | `OpDesc::GetWorkspaceBytes()[0]` | workspace 大小 |
| `workSpaceAddr` | `void*` | `SetWorkspace`: args 区或绝对地址 | workspace 地址 |
| `hcclStreamList` | `vector<aclrtStream>` | `SetFollowStream` + `CreateStream` | follow stream 列表 |
| `inputDataAddrs` | `vector<void*>` | `input_data_addrs_` | 完整 input 地址列表 |
| `outputDataAddrs` | `vector<void*>` | `output_data_addrs_` | 完整 output 地址列表 |
| `inputZeroCopyFlags` | `vector<int32_t>` | `TaskDef.kernel_hccl().input_zero_copy_flag()` | 输入零拷贝标志 |
| `outputZeroCopyFlags` | `vector<int32_t>` | `TaskDef.kernel_hccl().output_zero_copy_flag()` | 输出零拷贝标志 |
| `global_workspace_addr` | `vector<void*>` | `DavinciModel::GetOverflowAddr()` | 溢出检测地址 |

## 4.3 PrepareTaskAsync 行为

`OpsKernelInfoStore::PrepareTaskAsync` 默认空实现（ops_kernel_info_store.h:81-84），HCCL 插件如需预准备则 override。返回 `HCCL_SUCCESS` 表示成功。

---

# 阶段5：LoadTask — 任务下发

## 5.1 触发入口

`DavinciModel::DistributeTask` → `HcclTaskInfo::Distribute`（hccl_task_info.cc:333-368）

```cpp
// hccl_task_info.cc:333-368
Status HcclTaskInfo::Distribute() {
  GETaskInfo ge_task;
  TransToGETaskInfo(ge_task);                                       // 与 PrepareTaskAsync 相同的 ge_task
  AssembleAttachedRtStream(ge_task);                                // 组装附加 stream
  InsertDumpOp(kDumpInput);                                         // 输入 dump
  const auto result = ops_kernel_store_->LoadTask(ge_task);         // ★ 实际下发
  CacheLastTaskExtendInfoIfCollective(...);
  InsertDumpOp(kDumpOutput);                                        // 输出 dump
  is_support_redistribute_ = true;
}
```

## 5.2 输入数据

与阶段4 `PrepareTaskAsync` 完全相同的 `GETaskInfo`，额外增加：
- `rt_attached_streams`：`AssembleAttachedRtStream` 填充

## 5.3 LoadTask 行为

`HcomOpsKernelInfoStore::LoadTask` 内部执行（hcom_ops_kernel_info_store.h）：

1. 解析 `privateDef` 获取 HCCL 通信描述符（group、tag、shapeType 等）
2. 根据 `hccl_type` 查 `kernelFuncTable_` 分发到对应 kernel 函数：
   - `HcomAllReduceOpKernel` / `HcomBroadcastOpKernel` / `HcomAllGatherOpKernel` 等
3. kernel 函数内部：
   - 获取 communicator（`HcomGetCommId`）
   - 检查/分配 CCL buffer 设备内存
   - 激活子 stream（`ActivateSubStreams`）
   - 调用 HCCL C API 下发通信原语（如 `HcomAllReduce`）
   - 清理缝隙内存（`CleanInterMemory`）
4. 返回 `HcclResult`，`HCCL_SUCCESS` 表示成功

---

# 阶段6：UnloadTask — 任务卸载

## 6.1 触发入口

`DavinciModel::Unload` → `HcclTaskInfo::Release`（hccl_task_info.cc:745-762）

```cpp
// hccl_task_info.cc:745-762
Status HcclTaskInfo::Release() {
  GETaskInfo ge_task;
  TransToGETaskInfo(ge_task);                                       // 与 LoadTask 相同的 ge_task
  const auto result = ops_kernel_store_->UnloadTask(ge_task);       // 卸载
}
```

## 6.2 输入数据

与 `LoadTask` 完全相同的 `GETaskInfo`。

## 6.3 UnloadTask 行为

释放 `LoadTask` 阶段分配的 HCCL 运行时资源（stream 注册、CCL buffer 引用计数等）。返回 `HCCL_SUCCESS` 表示成功。

---

# 阶段7：进程退出 — OpsKernelInfoStore 销毁

## 7.1 触发入口

`aclFinalize` → `GeExecutor::Finalize` → `OpsKernelExecutorManager::Finalize`（ops_kernel_executor_manager.cc:69-77）

```cpp
// ops_kernel_executor_manager.cc:69-77
void OpsKernelExecutorManager::Finalize() {
  executors_.clear();                                           // 清除 shared_ptr，析构 HcomOpsKernelInfoStore
  executor_plugin_.InvokeAll<Status>("Finalize");              // 调用 HcomOpsKernelInfoStore::Finalize
  if (hccl_executor_plugin_ != nullptr) {
    hccl_executor_plugin_->InvokeAll<Status>("Finalize");
    hccl_executor_plugin_.reset();                              // mmDlclose libhcom_executor.so
  }
}
```

## 7.2 销毁顺序

```
1. executors_.clear()
   → shared_ptr<HcomOpsKernelInfoStore> 引用计数归 0
   → HcomOpsKernelInfoStore 析构
     → 释放 crackMemPtr_、indirectInCCLbufferPtr_ 等设备内存 (hrtFree)
     → 释放 workSpaceMemInfo_ 中的 workspace 设备内存

2. InvokeAll("Finalize")
   → HcomOpsKernelInfoStore::Finalize() (HCCL 插件清理)

3. executor_plugin_.reset()
   → PluginManager 析构
   → mmDlclose(libhcom_graph_adaptor.so)
```

---

# HcomOpsKernelInfoStore 内部状态

## 运行时状态成员

| 成员 | 类型 | 生命周期 | 说明 |
|------|------|---------|------|
| `workSpaceMemInfo_` | `map<string, tuple<void*, u64>>` | store 生命周期 | group → workspace 设备内存指针+大小 |
| `taskIDtoTag_` | `map<u32, vector<string>>` | store 生命周期 | task ID → HCCL tag 映射 |
| `crackMemPtr_`/`crackMemPtrV2_` | `unique_ptr<void, Deleter>` | store 生命周期 | 缝隙清理设备内存（hrtFree 释放） |
| `indirectInCCLbufferPtr_`/`indirectOutCCLbufferPtr_` | `unique_ptr<void, Deleter>` | store 生命周期 | 间接 CCL buffer 设备内存 |
| `activatedStreams_` | `unordered_set<rtStream_t>` | 每次 LoadTask | 已激活的子 stream 句柄 |
| `orderedStreamCount_` | `array<map<string, u64>>` | store 生命周期 | stream 引用计数 |
| `graphIdByGroup_`/`graphIdByCommId_` | `unordered_map` | store 生命周期 | group/comm → graphId 映射 |
| `kernelFuncTable_` | `map<string, function>` | store 生命周期 | hccl_type → kernel 函数绑定 |
| `workSpaceMemMutex_`/`taskIDtoTagMutex_`/`orderedStreamMutex_` | `mutex` | store 生命周期 | 线程同步 |

## 为什么不能序列化

1. **设备内存指针**：`workSpaceMemInfo_`、`crackMemPtr_`、`indirectInCCLbufferPtr_` 中的 `void*` 是运行时分配的设备地址
2. **stream 句柄**：`activatedStreams_` 中的 `rtStream_t` 是运行时创建的 stream 句柄
3. **函数指针**：`kernelFuncTable_` 中的 `std::function` 绑定了对象成员函数，是代码地址
4. **同步原语**：`mutex` 不可序列化
5. **引用计数**：`orderedStreamCount_` 是运行时动态状态

---

# 在线场景完整时序图

```
┌─ 进程启动 ─────────────────────────────────────────────────────────┐
│ aclInit                                                             │
│   └─ aclrtSetDevice                                                 │
│                                                                     │
│ GEInitializeV2(options)  // options 含 hcclFlag="1"                 │
│   └─ GEInitializeImpl(options)                                      │
│      └─ GeExecutor::Initialize(options)                             │
│         └─ OpsKernelExecutorManager::Initialize(options)            │
│            ├─ options_ = options                                     │
│            ├─ GetExecutorPluginLibPaths(options)                    │
│            │   → options["ge.exec.hcclFlag"]=="1"                   │
│            │   → 返回 "libhcom_graph_adaptor.so" 路径               │
│            └─ InitializePlugin(executor_plugin_, lib_paths)         │
│               ├─ LoadSo → dlopen("libhcom_graph_adaptor.so")        │
│               │   + 检查 Initialize/GetOpsKernelInfoStores/Finalize │
│               ├─ InvokeAll("Initialize", options_)                  │
│               │   → HcomOpsKernelInfoStore::Initialize(options)     │
│               └─ InvokeAll("GetOpsKernelInfoStores", new_executors) │
│                   → executors_["ops_kernel_info_hccl"] = shared_ptr │
└─────────────────────────────────────────────────────────────────────┘

┌─ 图编译 (GeSession::AddGraph → GraphManager::AddGraph) ────────────┐
│ TaskGenerator::SetKernelInfo                                        │
│   for each node:                                                    │
│     op_kernel_lib_name = op_desc->GetOpKernelLibName()              │
│     if op_kernel_lib_name ∈ kHcclDvppKernelInfoNames:               │
│       kernel_info_store = GELib::GetInstance()                      │
│           .OpsKernelManagerObj()                                     │
│           .GetOpsKernelInfoStore(op_kernel_lib_name)                 │
│       op_desc->SetExtAttr("OpsKernelInfoStorePtr",                  │
│                           kernel_info_store.get())  ★ 注入           │
└─────────────────────────────────────────────────────────────────────┘

┌─ 模型加载 (DavinciModel::Load) ────────────────────────────────────┐
│ TaskInfoFactory::Create(MODEL_TASK_HCCL) → HcclTaskInfo            │
│                                                                     │
│ HcclTaskInfo::Init(task_def, davinci_model)                        │
│   ├─ GetPrivateDefByTaskDef(op_desc, task_def)                     │
│   │   ├─ TryGetExtAttr("OpsKernelInfoStorePtr") → 非 nullptr       │
│   │   │   (编译阶段已注入，不走兜底)                                  │
│   │   └─ private_def = task_def.private_def() → aclrtMallocHost     │
│   │                                                                  │
│   ├─ SetFollowStream(op_desc) → 创建 follow streams                 │
│   ├─ SetAddrs(op_desc) → 设置 input/output/workspace 地址            │
│   ├─ SetWorkspace(op_desc) → 设置 workspace                          │
│   ├─ TransToGETaskInfo(ge_task) → 构造 GETaskInfo                    │
│   └─ store->PrepareTaskAsync(ge_task) → 预准备                       │
│                                                                     │
│ DavinciModel::DistributeTask                                        │
│   └─ HcclTaskInfo::Distribute()                                     │
│       ├─ TransToGETaskInfo(ge_task) → 构造 GETaskInfo               │
│       ├─ AssembleAttachedRtStream(ge_task)                           │
│       ├─ InsertDumpOp(kDumpInput)                                   │
│       ├─ store->LoadTask(ge_task) → ★ 下发 HCCL 通信任务             │
│       │   ├─ 解析 privateDef                                         │
│       │   ├─ kernelFuncTable_[hccl_type] → HcomAllReduceOpKernel    │
│       │   │   ├─ 获取 communicator                                   │
│       │   │   ├─ 检查/分配 CCL buffer                                │
│       │   │   ├─ 激活子 stream                                       │
│       │   │   ├─ HcomAllReduce() → 下发到硬件                        │
│       │   │   └─ 清理缝隙内存                                        │
│       │   └─ 返回 HCCL_SUCCESS                                       │
│       └─ InsertDumpOp(kDumpOutput)                                  │
└─────────────────────────────────────────────────────────────────────┘

┌─ 模型执行 (GeSession::RunGraph) ───────────────────────────────────┐
│ GraphManager::RunGraph                                              │
│   └─ DavinciModel::NnExecute                                        │
│       └─ (stream 上 task 自动执行，HCCL task 已在 LoadTask 下发)      │
└─────────────────────────────────────────────────────────────────────┘

┌─ 模型卸载 (GeSession::RemoveGraph) ────────────────────────────────┐
│ ModelManager::UnloadModel                                           │
│   └─ DavinciModel::Unload                                           │
│      └─ HcclTaskInfo::Release()                                     │
│         ├─ TransToGETaskInfo(ge_task) → 构造 GETaskInfo             │
│         └─ store->UnloadTask(ge_task) → 卸载 HCCL 运行时资源         │
└─────────────────────────────────────────────────────────────────────┘

┌─ 进程退出 (aclFinalize) ───────────────────────────────────────────┐
│ OpsKernelExecutorManager::Finalize()                               │
│   ├─ executors_.clear()                                             │
│   │   → HcomOpsKernelInfoStore 析构                                 │
│   │     → hrtFree(crackMemPtr_)                                     │
│   │     → hrtFree(indirectInCCLbufferPtr_)                          │
│   ├─ InvokeAll("Finalize")                                          │
│   │   → HcomOpsKernelInfoStore::Finalize()                          │
│   └─ executor_plugin_.reset()                                       │
│       → mmDlclose(libhcom_graph_adaptor.so)                         │
└─────────────────────────────────────────────────────────────────────┘
```

---

# 关键数据流总结

## TaskDef（图编译阶段生成）提供的数据

| TaskDef 字段 | proto 类型 | 用途 |
|-------------|-----------|------|
| `type` | `int32` | `MODEL_TASK_HCCL`，用于工厂创建 `HcclTaskInfo` |
| `stream_id` | `uint32` | 逻辑 stream ID，映射到 `DavinciModel::stream_list_` |
| `kernel_hccl().op_index` | `uint32` | OpDesc 索引，从 `DavinciModel::op_list_` 获取 OpDesc |
| `kernel_hccl().hccl_type` | `string` | HCCL 操作类型，如 `"HcomAllReduce"` |
| `kernel_hccl().input_zero_copy_flag` | `repeated int32` | 输入零拷贝标志数组 |
| `kernel_hccl().output_zero_copy_flag` | `repeated int32` | 输出零拷贝标志数组 |
| `private_def` | `bytes` | HCCL 插件编译期生成的私有数据 blob |

## OpDesc（图编译阶段构建）提供的数据

| OpDesc 字段/属性 | 类型 | 用途 |
|-----------------|------|------|
| `GetOpKernelLibName()` | `string` | 如 `"ops_kernel_info_hccl"`，用于 `SetKernelInfo` 查找 store 并注入 ext attr |
| `GetStreamId()` | `int64` | 主 stream ID |
| `GetType()` | `string` | 算子类型，如 `"HcomAllReduce"` |
| `GetInputsSize()`/`GetOutputsSize()` | `size_t` | IO 数量 |
| `GetWorkspaceBytes()` | `vector<int64_t>` | workspace 大小 |
| `GetAttachedStreamIds()` | `vector<int64_t>` | 附加 stream ID 列表 |
| `"used_stream_num"` attr | `int64` | follow stream 数量 |
| input/output `GetDataType()` | `DataType` | 数据类型，映射为 `HcclDataType` |
| `"hcclReductype"` attr | `int64` | reduce 操作类型（SUM/MIN/MAX/PROD） |
| `"root_rank"` attr | `int64` | root rank（broadcast/gather） |
| ext attr `"OpsKernelInfoStorePtr"` | `OpsKernelInfoStore*` | `TaskGenerator::SetKernelInfo` 编译阶段注入的 store 裸指针 |

## DavinciModel 提供的数据

| DavinciModel 接口 | 类型 | 用途 |
|-------------------|------|------|
| `GetStreamList()` | `vector<aclrtStream>` | 逻辑 stream → 运行时 stream 映射 |
| `GetOpByIndex(op_index)` | `OpDescPtr` | 从 op_index 获取 OpDesc |
| `GetRuntimeParam()` | `RuntimeParam` | 内存布局参数 |
| `GetReusableStreamAllocator()` | `StreamAllocator*` | follow stream 创建 |
| `GetRtModelHandle()` | `aclmdlRI` | RtModel 句柄，follow stream 绑定 |
| `GetOverflowAddr()` | `void*` | 溢出检测地址 |
| `IsFeatureBaseRefreshable()` | `bool` | 是否支持地址刷新 |

## ops_kernel_store_ 指针

| 属性 | 值 |
|------|-----|
| 类型 | `OpsKernelInfoStore*`（即 `OpsKernelExecutor*`，using 别名） |
| 实际对象 | `HcomOpsKernelInfoStore` 实例 |
| 生命周期 | 进程级（`OpsKernelExecutorManager::executors_` 持有 `shared_ptr`） |
| 创建时机 | 进程启动时 `OpsKernelExecutorManager::Initialize` 预加载 `libhcom_graph_adaptor.so` 时创建 |
| 注入时机 | 图编译阶段 `TaskGenerator::SetKernelInfo` 注入 OpDesc ext attr |
| 获取时机 | 模型加载阶段 `HcclTaskInfo::GetPrivateDefByTaskDef` 从 ext attr 获取 |
| 销毁时机 | `OpsKernelExecutorManager::Finalize` 时 `executors_.clear()` |
| 线程安全 | `GetExecutor` 内部有 `mutex` 保护；`LoadTask`/`PrepareTaskAsync` 内部有 `workSpaceMemMutex_` 等保护 |
