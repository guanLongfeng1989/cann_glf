# finalize_and_set_device

演示 GE V2 API 与 ACL 运行时 API 的基本初始化/反初始化流程。

调用顺序：`aclInit` → `GEInitializeV2` → `GEFinalizeV2` → `aclrtSetDevice` → `aclFinalize`。

## 包含的 API（按调用顺序）

| # | API | 头文件 | 说明 |
|---|-----|--------|------|
| 1 | `aclInit` | `acl/acl_rt.h` | 初始化 ACL 运行时环境 |
| 2 | `GEInitializeV2` | `ge/ge_api_v2.h` | 初始化 GE 图引擎，通过 `ge.exec.deviceId` 指定设备 |
| 3 | `GEFinalizeV2` | `ge/ge_api_v2.h` | 反初始化 GE 图引擎 |
| 4 | `aclrtSetDevice` | `acl/acl_rt.h` | 设置当前线程使用的 NPU 设备（在 GE 反初始化之后） |
| 5 | `aclFinalize` | `acl/acl_rt.h` | 反初始化 ACL 运行时环境 |

## 前置依赖

- CANN Toolkit（已安装）
- NPU 设备驱动（需要至少一张可用的昇腾芯片）
- CMake >= 3.5.1
- GCC（支持 C++17）

## 复现步骤

### 1. 设置环境变量

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

该脚本会自动设置 `ASCEND_HOME_PATH`、`PATH` 和 `LD_LIBRARY_PATH`。

### 2. 构建

```bash
mkdir -p build && cmake -B build -S .
cmake --build build
```

### 3. 直接运行（无报错）

```bash
./build/main
```

预期输出：

```
[Info] GEInitializeV2 succeeded (deviceId=0)
[Info] GEFinalizeV2 succeeded
[Info] aclrtSetDevice(0) succeeded
[Info] aclFinalize succeeded
[Info] All done.
```

### 4. 使用 msprof 运行（出现 ERROR 日志）

```bash
msprof --application="./build/main"
```

开启日志打屏并重定向到文件，便于排查：

```bash
export ASCEND_GLOBAL_LOG_LEVEL=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1
msprof --application="./build/main" 2>&1 | tee msprof.log
```

## 注意事项

- `GEInitializeV2` / `GEFinalizeV2` 取代旧版 `GEInitialize` / `GEFinalize`，需链接 `libge_runner_v2.so` 和 `libgraph.so`。
- 设备选择通过 `GEInitializeV2` 的 `ge.exec.deviceId` 选项传入，GE 在初始化阶段自动绑定指定设备。
- 本示例将 `aclrtSetDevice` 放在 `GEFinalizeV2` **之后**，仅用于演示；实际业务场景中 `aclrtSetDevice` 通常在 GE 初始化前调用。
- `GEFinalizeV2` 必须在 `GEInitializeV2` 之后调用，建议在 `aclFinalize` 之前完成 GE 的反初始化。
