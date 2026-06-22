# Python 解释器统一管理设计文档

# 简介

## 目的

本文档描述 GE (Graph Engine) 中 Python 解释器统一管理机制的设计方案。目标读者为 GE 编译器开发人员。

## 范围

本文档包括：
- 新增 `PythonInterpreterManager` 单例类，统一管理 Python 解释器的初始化和析构
- 在 GE 两条入口路径（在线模式 `GEInitializeImpl`、离线模式 `aclgrphBuildInitializeImpl`）中集成统一初始化
- 在对应析构路径中集成统一析构

本文档不包括：
- TBE `HandleManager` 和 Pass `PythonFusionPassPybindBridge` 的内部改造（利用现有所有权检测机制自动适配）
- Python pass 功能本身的设计（参见 `ge_python_pass_design.md`）

# 总体概述

## 软件概述

### 项目介绍

GE 当前存在两个独立的 Python 解释器管理机制：

1. **TBE 组件** — `te::fusion::HandleManager`（`compiler/opcompiler/op_compile_adapter/source/python_adapter/py_decouple.cc`）
   - 通过 `dlsym` 动态加载 CPython API 函数指针
   - 用 `pyEnvStatusBeforeTbe_` 字段跟踪解释器所有权
   - 仅在 TBE 自己初始化的情况下才 finalize

2. **Pass 组件** — `ge::fusion::PythonFusionPassPybindBridge`（`compiler/graph/fusion/pass/python_pass_pybind_bridge.cc`）
   - 通过 pybind11 的 `py::initialize_interpreter()` / `py::finalize_interpreter()` 管理
   - 用 `owns_interpreter_` 字段跟踪解释器所有权
   - 仅在 bridge 自己初始化的情况下才 finalize

随着更多组件需要调用 Python，这种分散管理模式会导致：
- 每个新组件都需要重复实现初始化/所有权检测/finalize 逻辑
- 解释器生命周期难以统一控制
- CPython 不支持同进程内 `Py_Finalize()` + `Py_Initialize()` 反复执行（已有 core dump 教训，详见 `python_pass_ut_finalize_debug.md`）

### 产品环境介绍

本方案在 GE 编译器层（`ge_compiler.so`）新增一个单例管理器，不引入新的动态库依赖，不改变核心库的链接关系。

```
GE 进程
├── PythonInterpreterManager (新增，ge_compiler.so 内)
│   ├── Initialize() → Py_Initialize() via dlsym
│   └── Finalize()   → Py_Finalize() via dlsym
├── Pass PybindBridge (已有，独立 bridge so)
│   └── 检测 Py_IsInitialized() → 跳过自己的 init/finalize
├── TBE HandleManager (已有，ge_compiler.so 内)
│   └── 检测 Py_IsInitialized() → 跳过自己的 init/finalize
└── 未来新组件
    └── 直接使用已初始化的解释器，无需自行管理
```

## 软件功能

核心功能：
1. 在 GE 初始化时统一拉起 Python 解释器（若进程中不存在）
2. 在 GE 析构时统一关闭 Python 解释器（仅当自己拉起的）
3. 为后续组件提供统一的解释器可用性查询接口

## 设计约束

1. **CPython finalize+re-init 限制**：CPython 文档明确声明 `Py_Finalize()` 后再次 `Py_Initialize()` 不可靠，Python 3.12 上尤其严重。因此解释器一旦 finalize，同一进程内不再支持重新 Initialize。
2. **核心库不依赖 pybind11**：`ge_compiler.so`、`ge_executor.so`、`base/` 等核心库当前均不链接 pybind11。本方案使用 dlsym 方式，维持这一架构边界。
3. **不改动现有组件**：TBE 和 Pass 的现有所有权检测逻辑（`Py_IsInitialized()` + `owns_interpreter_` / `pyEnvStatusBeforeTbe_`）已能自动适配"解释器由外部预先拉起"的场景，无需修改。

## 假设和依赖关系

- **不假设** `libpython.so` 已在进程中加载。Manager 先通过 `dlsym(RTLD_DEFAULT, ...)` 探测，若找不到则主动 `dlopen` 加载 `libpython.so`（复用 TBE `HandleManager::LaunchDynamicLib()` 的探测策略）
- 若 `dlsym` 和 `dlopen` 均失败（Python 完全不可用场景），Manager 降级为 no-op
- 系统需安装 Python 3.7+，且 `python3` 命令可用（与 TBE 现有假设一致）

# 特性需求分析 & 设计

## 整体介绍

引入 `PythonInterpreterManager` 单例类，在 GE 生命周期最早期初始化 Python 解释器，在最晚期析构。利用 TBE 和 Pass 现有的所有权检测机制，使它们自动跳过各自的 init/finalize 逻辑，实现"一处管理、多处复用"。

## 功能需求

### 功能需求 1：统一初始化

1. 介绍

   GE 初始化时，在所有 Python 依赖组件之前统一拉起 Python 解释器。

2. 输入

   - 无外部输入参数
   - 内部通过 `dlsym(RTLD_DEFAULT, "Py_IsInitialized")` 探测 Python 可用性

3. 处理

   a. 加锁，检查 `initialized_` 标志，幂等返回
   b. 检查 `finalized_` 标志，若已 finalize 则降级返回（CPython 限制）
   c. `LoadPythonLibrary()` — 加载 `libpython.so`：
      1. 先 `dlsym(RTLD_DEFAULT, "Py_IsInitialized")` 探测符号是否已在进程空间
      2. 若找到 → 符号来自用户 Python 进程或已加载的 `libpython`，使用 `RTLD_DEFAULT` 作为 handle
      3. 若未找到 → 主动 `dlopen` 加载 `libpython.so`（复用 TBE 探测策略）：
         - 运行 `python3 -V`（兜底 `python -V`）获取版本号
         - 构造库名如 `libpython3.9.so.1.0`
         - 先尝试 `python3-config --prefix` 定位路径 → `dlopen(full_path, RTLD_NOW | RTLD_GLOBAL)`
         - 兜底 `dlopen(lib_name, RTLD_NOW | RTLD_GLOBAL)` 从 `LD_LIBRARY_PATH` 搜索
      4. 若 dlopen 也失败，记录 WARNING 日志并返回 SUCCESS（降级为 no-op）
   d. `LoadPythonSymbols()` — 从获得的 handle（`RTLD_DEFAULT` 或 dlopen handle）加载 `Py_Initialize`、`Py_Finalize`、`Py_IsInitialized`、`PyEval_InitThreads`、`PyEval_ThreadsInitialized`、`PyEval_SaveThread`、`PyEval_RestoreThread`、`PyGILState_Check` 函数指针
   e. 调用 `Py_IsInitialized()`，若返回非零（进程中已有解释器），标记 `owns_interpreter_ = false`，设置 `initialized_ = true`，返回
   f. 调用 `Py_Initialize()` 拉起解释器
   g. 调用 `PyEval_InitThreads()` 初始化线程支持（若未初始化）
   h. 若 `PyGILState_Check()` 返回非零，调用 `PyEval_SaveThread()` 释放主线程 GIL（后续组件按需 acquire）
   i. 标记 `owns_interpreter_ = true`，`initialized_ = true`

4. 输出

   - 返回 `Status`：SUCCESS 或错误码
   - 副作用：进程中 Python 解释器处于已初始化状态

### 功能需求 2：统一析构

1. 介绍

   GE 析构时，在所有 Python 依赖组件清理完毕后，统一关闭 Python 解释器。

2. 输入

   - 无外部输入参数

3. 处理

   a. 加锁，检查 `initialized_` 标志，未初始化则直接返回
   b. 若 `!owns_interpreter_`（解释器由外部提供），跳过 finalize，仅清理状态
   c. 若 `thread_state_` 非空，调用 `PyEval_RestoreThread(thread_state_)` 恢复 GIL
   d. 调用 `Py_Finalize()` 终结解释器
   e. 若 Manager 自己 `dlopen` 了 `libpython.so`（`python_handle_` 非空），调用 `dlclose(python_handle_)` 卸载
   f. 清理所有内部状态，设置 `finalized_ = true`

4. 输出

   - 返回 `Status`：SUCCESS

### 功能需求 3：状态查询

1. 介绍

   提供 `IsInitialized()` 接口，供其他组件查询解释器是否可用。

2. 处理

   返回 `initialized_ && !finalized_` 的值。

## 非功能需求

### 可维护性

- 单例模式，与 GE 现有 `GELib`、`GeExecutor` 等管理器风格一致
- 代码量小（预计 < 150 行），逻辑简单
- 不引入新依赖，不改变现有库链接关系

### 可测试性

- Manager 可独立进行 UT 测试
- 现有 pass bridge UT 和 TBE UT 可作为集成回归测试

### 可移植性

- dlsym 为 POSIX 标准 API，Linux 平台通用
- 不依赖特定 Python 版本（通过 dlsym 运行时绑定）

### 可靠性

- 幂等设计，重复调用安全
- `finalized_` 防护，避免 CPython finalize+re-init 问题
- 线程安全（mutex 保护状态变更）

### 平台化要求

不涉及芯片差异。

### 特性交叉分析

详见 [cross_feature_check.md](../cross_feature_check.md)

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 不适用 | 本需求仅涉及解释器生命周期管理，不影响编译优化流程 |
| 动态 Shape | 不适用 | 同上，不涉及运行时 tiling 或动态内存分配 |
| 动态 Shape 静态子图（图拆分） | 不适用 | 不涉及图拆分边界或 DavinciModel 接口变更 |
| 离线场景（atc 编译） | 适用 | `aclgrphBuildInitializeImpl` 是独立的离线编译入口，需要同样集成 Manager 的 Initialize/Finalize |
| 在线场景（框架适配） | 适用 | `GEInitializeImpl` 是在线模式的初始化入口，需要集成 Manager 的 Initialize/Finalize |

## 性能

### 模型编译时长

`PythonInterpreterManager::Initialize()` 仅调用一次 `Py_Initialize()`（约 50-100ms），且位于 GE 初始化阶段，不在编译热路径上。相比现有 TBE 和 Pass 各自检测并可能初始化解释器的开销，统一后反而减少了重复检测。

### OM 大小和加载占用内存

无影响。不新增 OM 字段，不增加运行时内存。

### 执行性能

无影响。Manager 仅在 GE 初始化/析构阶段执行，不参与算子执行路径。

## 接口设计

### 新增/修改接口描述

新增 `PythonInterpreterManager` 类，位于 `compiler/api/gelib/` 目录下。

```cpp
// compiler/api/gelib/python_interpreter_manager.h

class PythonInterpreterManager {
 public:
  static PythonInterpreterManager &Instance();

  Status Initialize();
  Status Finalize();
  bool IsInitialized() const;

 private:
  PythonInterpreterManager() = default;
  ~PythonInterpreterManager();
  PythonInterpreterManager(const PythonInterpreterManager &) = delete;
  PythonInterpreterManager &operator=(const PythonInterpreterManager &) = delete;

  bool LoadPythonLibrary();
  bool LoadPythonSymbols(void *handle);
  bool LaunchPythonLibrary();

  // dlsym 函数指针类型
  using PyInitFn = void (*)();
  using PyFinalizeFn = void (*)();
  using PyIsInitFn = int (*)();
  using PyEvalInitThreadsFn = void (*)();
  using PyEvalThreadsInitFn = int (*)();
  using PyEvalSaveThreadFn = void *(*)();
  using PyEvalRestoreThreadFn = void (*)(void *);
  using PyGILStateCheckFn = int (*)();

  PyInitFn py_initialize_ = nullptr;
  PyFinalizeFn py_finalize_ = nullptr;
  PyIsInitFn py_is_initialized_ = nullptr;
  PyEvalInitThreadsFn py_eval_init_threads_ = nullptr;
  PyEvalThreadsInitFn py_eval_threads_initialized_ = nullptr;
  PyEvalSaveThreadFn py_eval_save_thread_ = nullptr;
  PyEvalRestoreThreadFn py_eval_restore_thread_ = nullptr;
  PyGILStateCheckFn py_gil_state_check_ = nullptr;

  void *python_handle_ = nullptr;  // dlopen handle，非空表示 Manager 自己加载了 libpython
  bool owns_interpreter_ = false;
  bool initialized_ = false;
  bool finalized_ = false;
  void *thread_state_ = nullptr;
  mutable std::mutex mutex_;
};
```

### 接口检查项

| **检查项** | **子检查项** | **是否涉及** |
|------------|-------------|:------------|
| **接口说明** | 接口是否需要评审 | 否，内部接口 |
| **接口说明** | 接口文档中是否明确接口原型、功能、返回值等的说明 | 是 |
| **接口兼容** | 接口行为兼容性 | 是，新增接口，不影响现有行为 |
| **接口约束** | 接口调用不满足约束条件时是否能清晰报错 | 是，Finalize 后再次 Initialize 会记录日志并降级返回 |

## 软件设计

### 关键数据结构

`PythonInterpreterManager` 单例类，成员变量见接口设计章节。

### 关键技术/算法

**libpython.so 加载策略**：分两步探测，复用 TBE `HandleManager::LaunchDynamicLib()` 已验证的策略：

1. **符号探测**：`dlsym(RTLD_DEFAULT, "Py_IsInitialized")` — 若成功，说明 `libpython.so` 已在进程空间（用户 Python 进程或已被其他组件 `dlopen`），直接使用 `RTLD_DEFAULT` 加载所有函数指针
2. **主动加载**：若符号未找到，则：
   - 运行 `python3 -V`（兜底 `python -V`）获取版本号，解析为 `x.y.z`
   - 校验版本 ≥ 3.7
   - 构造库名 `libpython3.y.so.1.0`（3.8+ 无 `m` 后缀，3.7 带 `m` 后缀）
   - 先尝试 `python3-config --prefix` 获取安装路径，拼接为 `prefix/lib/libpython3.y.so.1.0`，`dlopen(full_path, RTLD_NOW | RTLD_GLOBAL)`
   - 兜底直接 `dlopen(lib_name, RTLD_NOW | RTLD_GLOBAL)` 从 `LD_LIBRARY_PATH` 搜索
   - 记录 `python_handle_` 供 Finalize 时 `dlclose`

**所有权判定**：调用 `Py_IsInitialized()` 判断进程中是否已有 Python 解释器。若已有（如用户 Python 进程内嵌 GE），Manager 不拥有解释器，也不负责 finalize。这与 TBE 的 `pyEnvStatusBeforeTbe_` 和 Pass 的 `owns_interpreter_` 逻辑一致。

### 流程设计

**初始化流程**：

```
GEInitializeImpl() / aclgrphBuildInitializeImpl()
  │
  ├─ OpsProtoManager::Initialize()
  │
  ├─ PythonInterpreterManager::Instance().Initialize()    ← 新增
  │   ├─ LoadPythonLibrary()
  │   │   ├─ dlsym(RTLD_DEFAULT, "Py_IsInitialized")
  │   │   │   ├─ 成功 → 符号已在进程空间，handle = RTLD_DEFAULT
  │   │   │   └─ 失败 → LaunchPythonLibrary()
  │   │   │       ├─ python3 -V 获取版本号
  │   │   │       ├─ 构造 libpython3.Y.so.1.0
  │   │   │       ├─ python3-config --prefix → dlopen(full_path)
  │   │   │       └─ 兜底 dlopen(lib_name, RTLD_NOW|RTLD_GLOBAL)
  │   │   └─ LoadPythonSymbols(handle)
  │   ├─ Py_IsInitialized()?
  │   │   ├─ YES → owns_interpreter_ = false, 返回
  │   │   └─ NO  → Py_Initialize()
  │   │            PyEval_InitThreads()
  │   │            PyEval_SaveThread()  // 释放 GIL
  │   │            owns_interpreter_ = true
  │   └─ initialized_ = true
  │
  ├─ fusion::LoadPassPlugins()
  │   └─ PybindBridge::EnsureBridgeReady()
  │       └─ Py_IsInitialized() != 0 → 跳过 py::initialize_interpreter()
  │           owns_interpreter_ = false
  │
  ├─ TBEPluginManager::Instance().InitPreparation()
  │   └─ HandleManager::Initialize()
  │       └─ TE_Py_IsInitialized() != 0 → 跳过 TE_Py_Initialize()
  │           pyEnvStatusBeforeTbe_ = true
  │
  ├─ GELib::Initialize()
  └─ GeExecutor::Initialize()
```

**析构流程**：

```
GEFinalizeV2() / aclgrphBuildFinalize()
  │
  ├─ fusion::ShutdownPassPluginsForProcess()
  │   └─ PybindBridge::Shutdown()
  │       └─ owns_interpreter_ == false → 跳过 py::finalize_interpreter()
  │
  ├─ GeExecutor::FinalizeEx()
  ├─ GELib::Finalize()
  │   └─ (TBE 相关清理)
  ├─ TBEPluginManager::Instance().Finalize()
  │   └─ HandleManager::Finalize()
  │       └─ pyEnvStatusBeforeTbe_ == true → 跳过 TE_Py_Finalize()
  │
  └─ PythonInterpreterManager::Instance().Finalize()    ← 新增
      ├─ owns_interpreter_?
      │   ├─ YES → PyEval_RestoreThread()  // 恢复 GIL
      │   │        Py_Finalize()
      │   │        dlclose(python_handle_)  // 若 Manager 自己 dlopen 了 libpython
      │   └─ NO  → 跳过
      ├─ finalized_ = true
      └─ initialized_ = false
```

### 对子模块的修改

| 模块 | 文件 | 修改内容 |
|------|------|----------|
| compiler/api/gelib | 新增 `python_interpreter_manager.h/.cc` | 新增 Manager 类 |
| compiler/CMakeLists.txt | 源文件列表 | 新增 `api/gelib/python_interpreter_manager.cc` |
| api/session/client | `ge_api_v2.cc` | `GEInitializeImpl()` 新增 Initialize 调用，`GEFinalizeV2()` 新增 Finalize 调用 |
| compiler/api/aclgrph | `ge_ir_build.cc` | `aclgrphBuildInitializeImpl()` 新增 Initialize 调用，`aclgrphBuildFinalize()` 新增 Finalize 调用 |

### 错误处理

#### 系统错误

| 错误场景 | 处理方式 |
|----------|----------|
| dlsym 找不到 Python 符号且 dlopen libpython 也失败 | 记录 WARNING 日志，Initialize 返回 SUCCESS（降级为 no-op） |
| Py_Initialize 失败 | CPython 的 `Py_Initialize()` 在失败时会直接 abort 进程，无法捕获 |
| 内存分配失败 | Manager 不动态分配内存，不涉及 |

#### 接口错误

| 错误场景 | 返回值 |
|----------|--------|
| Finalize 后再次 Initialize | 记录 WARNING 日志，返回 SUCCESS（降级） |
| 未 Initialize 就调用 Finalize | 返回 SUCCESS（幂等） |

## 安全检查

### 编码军规

- 不涉及裸指针管理（dlsym 函数指针为静态生命周期）
- 不涉及资源泄漏（单例生命周期与进程一致）
- 线程安全通过 mutex 保护

### 编码检查项

| **检查项** | **检查项说明** | **是否涉及** |
|------------|---------------|:------------|
| **是否涉及资源生命周期管理** | Python 解释器为进程级资源，Manager 通过 `owns_interpreter_` 明确所有权，Finalize 时仅释放自己初始化的解释器 | 是，已设计 |
| **是否创建新线程** | 不创建新线程。`PyEval_InitThreads()` 初始化 CPython 的线程支持，但不创建线程 | 否 |

## 兼容性检查

- 不影响 OM 文件格式
- 不影响现有 API 接口（`GEInitialize`/`GEFinalize` 等公共 API 签名不变）
- TBE 和 Pass 组件通过现有的 `Py_IsInitialized()` 检测自动适配，无需修改

## DT 设计

### 测试边界

- 测试入口：`PythonInterpreterManager::Initialize()` / `Finalize()`
- 测试出口：`IsInitialized()` 返回值、`Py_IsInitialized()` 返回值
- 打桩模块：无需打桩，直接调用 CPython API

### 测试设计

| **测试类别** | **关键测试项** | **测试方法** | **用例类型** |
|-------------|---------------|-------------|:------------|
| **功能** | Initialize 幂等性 | 连续调用两次 Initialize，验证第二次直接返回 SUCCESS | UT |
| **功能** | Finalize 幂等性 | 连续调用两次 Finalize，验证第二次直接返回 SUCCESS | UT |
| **功能** | finalized_ 防护 | Finalize 后再 Initialize，验证降级返回且不重新拉起解释器 | UT |
| **功能** | 外部解释器场景 | 先调用 Py_Initialize()，再调用 Manager::Initialize()，验证 owns_interpreter_ = false 且 Finalize 不关闭解释器 | UT |
| **功能** | dlsym 失败降级 | Mock dlsym 返回 nullptr，验证 Initialize 返回 SUCCESS 且后续操作为 no-op | UT |
| **兼容性** | Pass bridge 集成 | 在 Manager 先初始化后，验证 pass bridge 跳过自己的 init/finalize | ST |
| **兼容性** | TBE 集成 | 在 Manager 先初始化后，验证 TBE HandleManager 跳过自己的 init/finalize | ST |
| **兼容性** | 在线模式端到端 | GEInitializeV2 → 编译 → GEFinalizeV2 全流程 | ST |
| **兼容性** | 离线模式端到端 | aclgrphBuildInitialize → 编译 → aclgrphBuildFinalize 全流程 | ST |

### 测试框架设计

当前测试框架满足需求，无需新增测试框架。UT 使用现有 gtest 框架，ST 使用现有 ST 框架。

## 验收标准

1. `PythonInterpreterManager` 单例类实现并通过 UT
2. 在线模式（`GEInitializeImpl`/`GEFinalizeV2`）集成并通过现有 ST 回归
3. 离线模式（`aclgrphBuildInitializeImpl`/`aclgrphBuildFinalize`）集成并通过现有 ST 回归
4. TBE 和 Pass 组件在 Manager 先初始化场景下行为正确（跳过各自的 init/finalize）
5. 不引入新的编译依赖（不改变 `ge_compiler.so` 的链接关系）
