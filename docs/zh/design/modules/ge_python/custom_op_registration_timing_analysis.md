# 自定义算子定义与实现注册加载时机分析

## 目的

本文梳理 GE 自定义算子的定义、实现和框架解析映射分别通过哪些机制注册，以及这些注册在初始化流程中的加载时机。本文重点用于明确 Python BaseCustomOp 加载点选择，避免将 `CustomOpFactory`、`OpImplSpaceRegistryV2` 和 op proto 注册链路混用。

## 结论

自定义算子相关注册可以分为四类：

| 对象 | 典型注册方式 | 注册目标 | 加载时机 |
|------|--------------|----------|----------|
| 算子定义 | `REG_OP` | op proto / `OperatorFactoryImpl` 相关定义注册表 | `OpsProtoManager::Initialize()` 加载 ops proto so 时 |
| BaseCustomOp 实现 | C++ `REG_AUTO_MAPPING_OP`，Python `register_custom_op` | `CustomOpFactory` | `PreProcessForCustomOp()` 期间，最晚必须早于 `GELib::Initialize()` |
| GERT/IMPL_OP 实现 | `IMPL_OP` / `OpImplRegisterV2` | `OpImplSpaceRegistryV2` | `gert::OppPackageUtils::LoadAllOppPackage()` 期间 |
| 框架解析映射 | `REGISTER_CUSTOM_OP` | parser 侧 `OpRegistry` | parser 插件 so 被加载时 |

Python BaseCustomOp 属于第二类。它不参与 `LoadAllOppPackage()` 中 `OpImplSpaceRegistryV2` 的自定义/内置优先级合并，因此加载点应对齐 C++ BaseCustomOp：放在 `PreProcessForCustomOp()` 期间，且依赖 Python runtime 已提前 ready。

## 初始化主链路

当前 GE 初始化链路中的关键顺序如下：

```text
GePythonRuntimeManager::EnsureReady()
OpLibRegistry::PreProcessForCustomOp()
  -> 加载 C++ BaseCustomOp so
  -> 加载 Python BaseCustomOp
gert::OppPackageUtils::LoadAllOppPackage()
OpsProtoManager::Initialize()
GELib::Initialize()
  -> OpsKernelManager::Initialize()
  -> CustomOpsKernelInfoStore::Initialize()
  -> CustomOpFactory::GetAllRegisteredOps()
```

其中 `CustomOpsKernelInfoStore::Initialize()` 会从 `CustomOpFactory` 读取当前已注册的 op type 并生成 `op_info_map_`。因此 BaseCustomOp 的最晚加载点是 `GELib::Initialize()` 之前；如果晚于该点注册，除非显式刷新 `CustomOpsKernelInfoStore`，否则引擎支持性检查可能看不到新增 op。

## 算子定义注册

### REG_OP

`REG_OP` 用于声明 GE 算子定义，包括 op type、输入、输出、属性等 schema 信息。它解决的是“图里这个 op 长什么样”的问题，不等价于执行实现。

典型形式：

```cpp
REG_OP(MyOp)
    .INPUT(x, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .ATTR(axis, Int, 0)
    .OP_END_FACTORY_REG(MyOp)
```

加载时机：

1. 初始化流程先通过 `PluginManager::GetOpsProtoPath()` 计算 ops proto so 路径。
2. `OpsProtoManager::Initialize()` 根据 `ge.opsProtoLibPath` 加载 ops proto so。
3. so 被 `dlopen` 后，`REG_OP` 相关静态注册生效。

加载顺序：

- `OpsProtoManager` 本身按 `ge.opsProtoLibPath` 中的路径顺序扫描并加载 so。
- `ge.opsProtoLibPath` 由 `PluginManager::GetOpsProtoPath()` 生成，优先级是自定义 op_proto 路径在前，内置 built-in 路径在后。
- 新目录结构下，`ASCEND_CUSTOM_OPP_PATH` 中存在 `op_proto/` 子目录的自定义包会先加入路径，组内顺序遵循 `ASCEND_CUSTOM_OPP_PATH`。
- 之后追加 OPP vendors 配置中的自定义包，最后追加 built-in op_proto。
- 只有 so-only 交付件而没有 `op_proto/` 目录的自定义包，不会在 `OpsProtoManager::Initialize()` 中贡献算子定义；它只会通过 `PreProcessForCustomOp()` 加载 BaseCustomOp 实现。

约束：

- BaseCustomOp 实现注册不自动补齐 `REG_OP` 定义。
- Python BaseCustomOp 当前只覆盖实现注册，不覆盖 op proto 定义注册。
- GE 原生构图场景仍需要已有 `REG_OP` 或等价定义。

## BaseCustomOp 实现注册

### C++ REG_AUTO_MAPPING_OP

C++ BaseCustomOp 使用 `REG_AUTO_MAPPING_OP` 注册 creator。该宏会生成静态 `CustomOpCreatorRegister` 对象，so 被加载时触发静态构造，最终调用：

```cpp
CustomOpFactory::RegisterCustomOpCreator(op_type, creator)
```

加载时机：

1. `OpLibRegistry::PreProcessForCustomOp()` 从 `ASCEND_CUSTOM_OPP_PATH` 扫描自定义算子交付件。
2. 扫描对象包括 `<path>/libcust_opapi.so` 和 `<path>/op_graph/lib/<host_os>/<host_cpu>/*.so`。
3. `CallInitFunc()` 逐个 `mmDlopen()` 这些 so。
4. so 内静态对象构造，注册 creator 到 `CustomOpFactory`。

如果 BaseCustomOp 实现直接链接进进程或某个已加载库，则静态初始化可能更早发生；但自定义 OPP 交付件的常规加载点是 `PreProcessForCustomOp()`。

### Python register_custom_op

Python BaseCustomOp 的目标也应是 `CustomOpFactory`。加载动作通常是导入 Python 自定义算子模块，让模块内的装饰器或注册 API 生成 descriptor，然后由 C++ bridge 注册 creator：

```text
import Python custom op module
  -> Python registry records descriptor
  -> C++ bridge reads descriptors
  -> CustomOpFactory::RegisterCustomOpCreator()
```

推荐加载时机：

- 放在 `PreProcessForCustomOp()` 期间，和 C++ BaseCustomOp 的 custom op so 加载对齐。
- `LoadPythonCustomOps()` 不应自行启动或关闭 Python 解释器，只检查 runtime 是否已 ready；未 ready 应返回失败。
- `GePythonRuntimeManager::EnsureReady()` 应在 `PreProcessForCustomOp()` 之前调用。

重复注册规则：

- `CustomOpFactory` 对同名 `op_type` 是首次注册优先。
- 后续同名注册返回失败，不覆盖已有 creator。
- 如果 C++ 和 Python 同时注册同名 `op_type`，加载顺序决定谁生效。当前若 Python 放在 C++ so `dlopen` 之后，则同名时保留 C++ 实现。

## GERT/IMPL_OP 实现注册

`IMPL_OP` / `OpImplRegisterV2` 是传统 OPP/GERT 实现注册方式。它注册的是函数表，不是 `BaseCustomOp` 对象。

典型能力包括：

- `infer_shape`
- `infer_shape_range`
- `infer_datatype`
- `infer_format_func`
- `tiling`
- `tiling_parse`
- `compile_info_creator`
- `compile_info_deleter`
- `op_execute_func`
- `op_execute_prepare_func`
- `op_execute_launch_func`
- `gen_simplifiedkey`
- `calc_op_param`
- `gen_task`
- `check_support`
- `op_select_format`
- `exception_func`
- `private_attrs`

加载时机：

1. `gert::OppPackageUtils::LoadAllOppPackage()` 进入 OPP 包加载。
2. `OppSoManager::LoadOppPackage()` 收集自定义 OPP 和内置 OPP 的 op_proto、op_master、op_tiling、op_host 等 so。
3. `LoadSoAndInitDefault()` 获取或创建 `DefaultOpImplSpaceRegistryV2`。
4. `OpImplSpaceRegistryV2::AddSoToRegistry()` `dlopen` so 并读取 `OpImplFunctionsV2`。
5. 按 op type 合并到 `merged_types_to_impl_`。

优先级规则：

- `LoadAllOppPackage()` 的注释语义是自定义算子优先于内置安装目录算子。
- `OpImplSpaceRegistryV2` 合并函数表时是先注册占位：某个函数槽位已有实现后，后续重复注册只打 warning，不覆盖。
- 因此，如果某个 Python 方案要对标 `IMPL_OP`，它必须接入 `LoadAllOppPackage()` 的自定义 OPP 加载链路，不能放在 `LoadAllOppPackage()` 之后。

这与 Python BaseCustomOp 当前方案不同。Python BaseCustomOp 不写入 `OpImplSpaceRegistryV2`，因此不受该优先级链路约束。

## 框架解析映射注册

`REGISTER_CUSTOM_OP` 用于 parser 侧框架映射，例如 ONNX 原始 op type 到 GE op type 的转换，以及属性解析函数注册。它解决的是“外部框架模型里的节点如何转换成 GE Operator”的问题，不是 GE 算子实现本身。

典型形式：

```cpp
REGISTER_CUSTOM_OP("MyOp")
    .FrameworkType(domi::ONNX)
    .OriginOpType("domain::version::MyOp")
    .ParseParamsFn(ParseParams);
```

加载时机取决于 parser 插件 so 的加载，不等同于 `CustomOpFactory` 或 `OpImplSpaceRegistryV2` 的加载点。缺少该映射时，外部框架模型解析阶段可能无法识别自定义 op；但 GE 原生构图如果直接使用 GE op type，则不一定依赖该映射。

## Python BaseCustomOp 加载点判断

Python BaseCustomOp 放在 `PreProcessForCustomOp()` 期间可以工作，理由如下：

1. C++ BaseCustomOp 也是在 `PreProcessForCustomOp()` 期间通过 custom op so `dlopen` 完成 `CustomOpFactory` 注册。
2. `LoadAllOppPackage()` 处理的是 GERT/IMPL_OP 函数表注册，不消费 `CustomOpFactory`。
3. `GELib::Initialize()` 中的 `CustomOpsKernelInfoStore::Initialize()` 才会读取 `CustomOpFactory` 已注册的 op type。
4. 因此只要 Python BaseCustomOp 在 `GELib::Initialize()` 之前完成注册，就能被 custom engine 支持性检查看到。

推荐顺序：

```text
EnsureReady()
PreProcessForCustomOp()
  -> C++ BaseCustomOp registration
  -> Python BaseCustomOp registration
LoadAllOppPackage()
OpsProtoManager::Initialize()
GELib::Initialize()
```

实现要求：

- `LoadPythonCustomOps()` 只负责加载 Python 自定义算子模块并注册 creator。
- `LoadPythonCustomOps()` 不负责 Python runtime 生命周期管理。
- 若 Python runtime 未 ready，`LoadPythonCustomOps()` 应失败，暴露初始化顺序错误。
- 未发现 Python 自定义算子模块时应跳过，不影响 C++ 自定义算子和 OPP 加载。
- 凡是内部调用 `ge::custom_op::LoadCustomOps()` 的入口都需要先执行 `GePythonRuntimeManager::EnsureReady()`。`GeExecutor::Initialize()` 属于这类入口，必须自持该前置条件，以覆盖 ACL model init callback 等只初始化 GeExecutor 的路径。
- `GeExecutor::FinalizeEx()` 只执行业务态 `UnloadCustomOps()`；`GeExecutor::Finalize()` 用于 standalone executor 生命周期收口，先调用 `FinalizeEx()`，再执行 `ShutdownCustomOpsForProcess()` 和 `GePythonRuntimeManager::ShutdownProcess()`；GE/ATC/aclgrph 等外层生命周期入口仍按各自顺序显式执行进程级清理。

## 边界与风险

1. 同名 `op_type` 不覆盖：`CustomOpFactory` 和 `OpImplSpaceRegistryV2` 都是首次有效注册优先，后续重复注册不覆盖。
2. Python BaseCustomOp 不提供 op proto：仅加载 Python 实现不足以让一个全新 GE op type 可用，还需要定义注册。
3. Python BaseCustomOp 不提供 parser 映射：ONNX/TensorFlow 等外部框架场景仍需对应 parser 侧注册或自动映射能力。
4. 如果未来要 Python 化 `IMPL_OP`，应另行设计接入 `OpImplSpaceRegistryV2` 的方式，不能复用当前 BaseCustomOp 加载结论。

## 遗留事项

1. `ut_python_pass_artifact_selector_utest` 仍沿用历史 artifact selector 命名；当前被测对象已收敛到公共 `python_artifact_utils`，后续可结合测试拆分或删除统一处理。
