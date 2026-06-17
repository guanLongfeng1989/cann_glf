# OM2 Codegen Logging Framework Design

**Date**: 2026-06-16  
**Status**: Approved  
**Scope**: OM2 codegen generated code runtime logging

## 1. Background

OM2 codegen generates standalone C++ runtime libraries from GeModel objects. Each model produces 6 files (interface.h, resources.cpp, kernel_reg.cpp, args_manager.cpp, load_and_run.cpp, Makefile) that compile to a shared library for deployment.

**Problem**: Generated code currently has no logging capability. All error handling macros (`OM2_CHK_STATUS`, `OM2_CHK_RT`, etc.) silently return error codes without diagnostic information. Runtime failures are invisible to operators.

**Solution**: Add a lightweight OM2-specific logging framework that integrates with the existing dlog backend while providing clear identification of codegen-originated logs.

## 2. Design Decisions

### 2.1 Module and Header Identification

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| **MODULE_NAME** | `GE` (compile-time constant) | Consistent with existing GE logging infrastructure, uses same dlog backend |
| **LOG_HEADER** | `"OM2"` (string literal) | Clearly identifies logs as originating from codegen code |
| **Model Name** | Not included | Keeps macros static, simplifies codegen integration |

**Log format**:
```
[LEVEL] [GE](pid,ut):timestamp tid [OM2] function: message
```

### 2.2 API Style: Layered Macros with Runtime Filtering

Chosen over two alternatives (simple macros without filtering, phase-aware macros):
- **Runtime level filtering** via `Om2IsLogEnable()` prevents formatting overhead on disabled log levels
- **Simpler than phase-aware** macros that would require context tracking in codegen
- **Future-proof**: can add phase tracking later without breaking existing logs

### 2.3 Macro Location: Embedded in interface.h

Each generated `{model}_interface.h` contains the complete logging macro definitions as a static code block. No external dependencies beyond `dlog_pub.h` from CANN SDK.

### 2.4 Error Code Strategy: Plain Strings

`OM2_LOGE` accepts plain format strings without integrating GE's `StatusFactory` error code registry. Generated code uses ACL error codes (returned by APIs) without automatic description lookup.

## 3. Macro Definitions

### 3.1 Core Logging Macros

Generated in every `{model}_interface.h`:

```cpp
#include "dlog_pub.h"
#include <sys/syscall.h>
#include <unistd.h>
#include <cinttypes>

#define OM2_MODULE_NAME static_cast<int32_t>(GE)
#define OM2_LOG_HEADER "OM2"

static inline uint64_t Om2GetTid() {
#ifdef __GNUC__
  return static_cast<uint64_t>(syscall(__NR_gettid));
#else
  return static_cast<uint64_t>(GetCurrentThreadId());
#endif
}

static inline bool Om2IsLogEnable(int32_t level) {
  return CheckLogLevel(OM2_MODULE_NAME, level) == 1;
}

#define OM2_LOGD(fmt, ...) \
  do { \
    if (Om2IsLogEnable(DLOG_DEBUG)) { \
      dlog_debug(OM2_MODULE_NAME, "%" PRIu64 " [%s] %s: " fmt, \
                 Om2GetTid(), OM2_LOG_HEADER, __FUNCTION__, ##__VA_ARGS__); \
    } \
  } while (false)

#define OM2_LOGI(fmt, ...) \
  do { \
    if (Om2IsLogEnable(DLOG_INFO)) { \
      dlog_info(OM2_MODULE_NAME, "%" PRIu64 " [%s] %s: " fmt, \
                Om2GetTid(), OM2_LOG_HEADER, __FUNCTION__, ##__VA_ARGS__); \
    } \
  } while (false)

#define OM2_LOGW(fmt, ...) \
  do { \
    if (Om2IsLogEnable(DLOG_WARN)) { \
      dlog_warn(OM2_MODULE_NAME, "%" PRIu64 " [%s] %s: " fmt, \
                Om2GetTid(), OM2_LOG_HEADER, __FUNCTION__, ##__VA_ARGS__); \
    } \
  } while (false)

#define OM2_LOGE(fmt, ...) \
  do { \
    if (Om2IsLogEnable(DLOG_ERROR)) { \
      dlog_error(OM2_MODULE_NAME, "%" PRIu64 " [%s] %s: " fmt, \
                 Om2GetTid(), OM2_LOG_HEADER, __FUNCTION__, ##__VA_ARGS__); \
    } \
  } while (false)
```

### 3.2 Enhanced Error Checking Macros

Existing `OM2_CHK_*` macros enhanced to log on failure:

```cpp
#define OM2_CHK_STATUS(expr, ...) \
  do { \
    if ((expr) != ACL_SUCCESS) { \
      OM2_LOGE(__VA_ARGS__); \
      return ACL_ERROR_FAILURE; \
    } \
  } while (false)

#define OM2_CHK_RT(expr, ...) \
  do { \
    if ((expr) != RT_ERROR_NONE) { \
      OM2_LOGE(__VA_ARGS__); \
      return ACL_ERROR_FAILURE; \
    } \
  } while (false)

#define OM2_CHK_NOTNULL(ptr, ...) \
  do { \
    if ((ptr) == nullptr) { \
      OM2_LOGE(__VA_ARGS__); \
      return ACL_ERROR_FAILURE; \
    } \
  } while (false)

#define OM2_CHK_TRUE(expr, ...) \
  do { \
    if (!(expr)) { \
      OM2_LOGE(__VA_ARGS__); \
      return ACL_ERROR_FAILURE; \
    } \
  } while (false)
```

## 4. Codegen Integration

### 4.1 Macro Injection Method

The logging macros are injected as a pure static `StablePart` (no dynamic substitution needed):

```
InterfaceFileCodeGenerator output order:
1. #include "dlog_pub.h"           ← new
2. #include <sys/syscall.h>        ← new
3. #include <unistd.h>             ← new
4. #include <cinttypes>            ← new
5. Existing struct/class definitions (unchanged)
6. ast_.StablePart(kOm2LogMacros)  ← new static block
7. Enhanced OM2_CHK_* macros       ← modified stable part
```

### 4.2 Lifecycle Logging Injection Points

#### 4.2.1 resources.cpp

| Method | Entry Log | Exit Log | Level |
|--------|-----------|----------|-------|
| `Om2Model()` constructor | "Om2Model created" | - | LOGD |
| `~Om2Model()` destructor | "Om2Model destroyed" | - | LOGD |
| `InitResources()` | "InitResources begin" | "InitResources done" | LOGI |
| `ReleaseResources()` | "ReleaseResources begin" | "ReleaseResources done" | LOGI |

#### 4.2.2 kernel_reg.cpp

| Method | Entry Log | Exit Log | Level |
|--------|-----------|----------|-------|
| `RegisterKernels()` | "RegisterKernels begin" | "RegisterKernels done, N kernels registered" | LOGI |

#### 4.2.3 load_and_run.cpp

| Method | Entry Log | Exit Log | Failure Log | Level |
|--------|-----------|----------|-------------|-------|
| `Load()` | "Load begin" | "Load done" | (via OM2_CHK_STATUS) | LOGI |
| `Run()` | "Run begin" | "Run done" | (via OM2_CHK_STATUS) | LOGI |
| `RunAsync()` | "RunAsync begin" | "RunAsync done" | (via OM2_CHK_STATUS) | LOGI |

#### 4.2.4 C API Wrappers

| Function | Entry Log | Failure Log | Level |
|----------|-----------|-------------|-------|
| `Om2ModelCreate()` | "Om2ModelCreate" | (via OM2_CHK_STATUS) | LOGI |
| `Om2ModelLoad()` | "Om2ModelLoad" | (via OM2_CHK_STATUS) | LOGI |
| `Om2ModelRun()` | "Om2ModelRun" | (via OM2_CHK_STATUS) | LOGI |
| `Om2ModelRunAsync()` | "Om2ModelRunAsync" | (via OM2_CHK_STATUS) | LOGI |
| `Om2ModelDestroy()` | "Om2ModelDestroy" | (via OM2_CHK_STATUS) | LOGI |

**Note**: args_manager.cpp intentionally has no lifecycle logs (reserved for future business logging expansion).

### 4.3 Codegen Source Files to Modify

| File | Changes |
|------|---------|
| `stable_part_provider.h` | Add `StablePartId::kOm2LogMacros` enum value |
| `stable_part_provider.cc` | Add `kOm2LogMacros` static code block; modify `kInterfaceMacros` to include `OM2_LOGE` in failure branches |
| `interface_file_code_generator.cc` | Add 4 new `#include` directives; add `ast_.StablePart(kOm2LogMacros)` after struct/class definitions |
| `resources_file_code_generator.cc` | Inject `OM2_LOGD`/`OM2_LOGI` calls in constructor/destructor/Init/Release method bodies |
| `load_and_run_file_code_generator.cc` | Inject `OM2_LOGI` calls in Load/Run/RunAsync/C API method bodies |
| `kernel_reg_file_code_generator.cc` | Inject `OM2_LOGI` calls in RegisterKernels entry/exit |
| `program_generator.cc` | Add `-lslog` to Makefile LDFLAGS |

**Files unchanged**: `ast_nodes.h`, `cpp_emitter.cc`, `args_manager_file_code_generator.cc`

## 5. Dependency Management

### 5.1 Header Dependencies

Generated `interface.h` adds:
```cpp
#include "dlog_pub.h"        // dlog_debug/info/warn/error declarations
#include <sys/syscall.h>     // syscall(__NR_gettid)
#include <unistd.h>          // syscall function
#include <cinttypes>         // PRIu64 macro
```

All provided by CANN SDK and standard C++ library, no conflicts with existing includes.

### 5.2 Library Dependencies

Generated Makefile LDFLAGS updated:
```makefile
LDFLAGS := -shared -L$(LIB_PATH) -Wl,--no-as-needed -lacl_rt -lslog -Wl,--as-needed
```

Explicit `-lslog` linkage ensures `dlog_*` functions are available at runtime.

## 6. Example Output

### 6.1 Generated interface.h (resnet50)

```cpp
#ifndef INC_FRAMEWORK_RESNET50_INTERFACE_H_
#define INC_FRAMEWORK_RESNET50_INTERFACE_H_

#include <iostream>
#include <cstddef>
#include <vector>
#include <map>
#include <cstdint>
#include "securec.h"
#include "acl/acl.h"
#include "rt.h"
#include "dlog_pub.h"
#include <sys/syscall.h>
#include <unistd.h>
#include <cinttypes>

// ... existing struct/class definitions (BinDataInfo, Om2ArgsTable, Om2Model, etc.) ...

// OM2 Logging Macros
#define OM2_MODULE_NAME static_cast<int32_t>(GE)
#define OM2_LOG_HEADER "OM2"

static inline uint64_t Om2GetTid() {
#ifdef __GNUC__
  return static_cast<uint64_t>(syscall(__NR_gettid));
#else
  return static_cast<uint64_t>(GetCurrentThreadId());
#endif
}

static inline bool Om2IsLogEnable(int32_t level) {
  return CheckLogLevel(OM2_MODULE_NAME, level) == 1;
}

#define OM2_LOGD(fmt, ...) \
  do { \
    if (Om2IsLogEnable(DLOG_DEBUG)) { \
      dlog_debug(OM2_MODULE_NAME, "%" PRIu64 " [%s] %s: " fmt, \
                 Om2GetTid(), OM2_LOG_HEADER, __FUNCTION__, ##__VA_ARGS__); \
    } \
  } while (false)

// ... OM2_LOGI, OM2_LOGW, OM2_LOGE (similar pattern) ...

// Enhanced Error Checking Macros
#define OM2_CHK_STATUS(expr, ...) \
  do { \
    if ((expr) != ACL_SUCCESS) { \
      OM2_LOGE(__VA_ARGS__); \
      return ACL_ERROR_FAILURE; \
    } \
  } while (false)

// ... OM2_CHK_RT, OM2_CHK_NOTNULL, OM2_CHK_TRUE (similar pattern) ...

#endif
```

### 6.2 Generated resources.cpp (resnet50)

```cpp
#include "resnet50_interface.h"

namespace om2 {

Om2Model::Om2Model() {
  OM2_LOGD("Om2Model created");
}

Om2Model::~Om2Model() {
  OM2_LOGD("Om2Model destroyed");
}

aclError Om2Model::InitResources() {
  OM2_LOGI("InitResources begin");
  
  OM2_CHK_STATUS(aclmdlRIBuildBegin(&model_handle_, 0),
                 "aclmdlRIBuildBegin failed");
  
  OM2_CHK_STATUS(aclrtCreateStream(&stream_),
                 "aclrtCreateStream failed");
  
  // ... create notifies, labels, events ...
  
  OM2_LOGI("InitResources done");
  return ACL_SUCCESS;
}

aclError Om2Model::ReleaseResources() {
  OM2_LOGI("ReleaseResources begin");
  
  // ... destroy streams, notifies, labels, events ...
  
  OM2_CHK_STATUS(aclmdlRIBuildEnd(model_handle_),
                 "aclmdlRIBuildEnd failed");
  
  OM2_LOGI("ReleaseResources done");
  return ACL_SUCCESS;
}

}  // namespace om2
```

### 6.3 Generated load_and_run.cpp (resnet50)

```cpp
#include "resnet50_interface.h"

namespace om2 {

aclError Om2Model::Load() {
  OM2_LOGI("Load begin");
  
  DispatchOpContext ctx{...};
  
  for (uint32_t i = 0; i < kOpCount; ++i) {
    OM2_CHK_STATUS(DispatchOp(&kOpDefs[i], ctx),
                   "DispatchOp failed for op %u", i);
  }
  
  OM2_LOGI("Load done");
  return ACL_SUCCESS;
}

aclError Om2Model::Run(Om2ArgsTable &args_table) {
  OM2_LOGI("Run begin");
  
  OM2_CHK_STATUS(CopyArgsToDevice(args_table),
                 "CopyArgsToDevice failed");
  
  OM2_CHK_STATUS(aclmdlRIExecute(model_handle_, stream_, 0),
                 "aclmdlRIExecute failed");
  
  OM2_LOGI("Run done");
  return ACL_SUCCESS;
}

aclError Om2Model::RunAsync(Om2ArgsTable &args_table) {
  OM2_LOGI("RunAsync begin");
  
  OM2_CHK_STATUS(CopyArgsToDevice(args_table),
                 "CopyArgsToDevice failed");
  
  OM2_CHK_STATUS(aclmdlRIExecuteAsync(model_handle_, stream_, 0),
                 "aclmdlRIExecuteAsync failed");
  
  OM2_LOGI("RunAsync done");
  return ACL_SUCCESS;
}

}  // namespace om2

// C API wrappers
aclError Om2ModelCreate(void **model_handle) {
  OM2_LOGI("Om2ModelCreate");
  // ... create Om2Model instance ...
  return ACL_SUCCESS;
}

aclError Om2ModelLoad(void *model_handle) {
  OM2_LOGI("Om2ModelLoad");
  auto *model = static_cast<om2::Om2Model *>(model_handle);
  OM2_CHK_STATUS(model->InitResources(), "InitResources failed");
  OM2_CHK_STATUS(model->RegisterKernels(), "RegisterKernels failed");
  OM2_CHK_STATUS(model->Load(), "Load failed");
  return ACL_SUCCESS;
}

aclError Om2ModelRun(void *model_handle, void *args_table) {
  OM2_LOGI("Om2ModelRun");
  auto *model = static_cast<om2::Om2Model *>(model_handle);
  auto *args = static_cast<om2::Om2ArgsTable *>(args_table);
  OM2_CHK_STATUS(model->UpdateHostArgs(*args), "UpdateHostArgs failed");
  OM2_CHK_STATUS(model->Run(*args), "Run failed");
  return ACL_SUCCESS;
}

aclError Om2ModelDestroy(void *model_handle) {
  OM2_LOGI("Om2ModelDestroy");
  auto *model = static_cast<om2::Om2Model *>(model_handle);
  OM2_CHK_STATUS(model->ReleaseResources(), "ReleaseResources failed");
  delete model;
  return ACL_SUCCESS;
}
```

### 6.4 Runtime Log Output

```
[INFO] [GE](12345,ut):2026-06-16-14:30:45.123.789 67890 [OM2] Om2ModelCreate: Om2ModelCreate
[DEBUG] [GE](12345,ut):2026-06-16-14:30:45.123.790 67890 [OM2] Om2Model: Om2Model created
[INFO] [GE](12345,ut):2026-06-16-14:30:45.123.791 67890 [OM2] Om2ModelLoad: Om2ModelLoad
[INFO] [GE](12345,ut):2026-06-16-14:30:45.123.792 67890 [OM2] InitResources: InitResources begin
[INFO] [GE](12345,ut):2026-06-16-14:30:45.123.800 67890 [OM2] InitResources: InitResources done
[INFO] [GE](12345,ut):2026-06-16-14:30:45.123.801 67890 [OM2] RegisterKernels: RegisterKernels begin
[INFO] [GE](12345,ut):2026-06-16-14:30:45.123.850 67890 [OM2] RegisterKernels: RegisterKernels done, 39 kernels registered
[INFO] [GE](12345,ut):2026-06-16-14:30:45.123.851 67890 [OM2] Load: Load begin
[INFO] [GE](12345,ut):2026-06-16-14:30:45.124.000 67890 [OM2] Load: Load done
[INFO] [GE](12345,ut):2026-06-16-14:30:45.200.000 67890 [OM2] Om2ModelRun: Om2ModelRun
[INFO] [GE](12345,ut):2026-06-16-14:30:45.200.010 67890 [OM2] Run: Run begin
[INFO] [GE](12345,ut):2026-06-16-14:30:45.200.500 67890 [OM2] Run: Run done
[ERROR] [GE](12345,ut):2026-06-16-14:30:46.000.000 67890 [OM2] Run: CopyArgsToDevice failed
[INFO] [GE](12345,ut):2026-06-16-14:30:50.000.000 67890 [OM2] Om2ModelDestroy: Om2ModelDestroy
[DEBUG] [GE](12345,ut):2026-06-16-14:30:50.000.010 67890 [OM2] ~Om2Model: Om2Model destroyed
```

## 7. Testing Strategy

### 7.1 Codegen Unit Tests

| Test | Verification |
|------|--------------|
| `Om2LogMacrosGenerationTest` | Generated `interface.h` contains `OM2_LOGD/I/W/E` macros and `OM2_LOG_HEADER` |
| `LogMacrosIncludeTest` | Generated `interface.h` includes `dlog_pub.h`, `<sys/syscall.h>`, `<unistd.h>`, `<cinttypes>` |
| `EnhancedChkMacrosTest` | `OM2_CHK_STATUS` macro contains `OM2_LOGE` in failure branch |
| `LifecycleLogInjectionTest` | Generated `_resources.cpp`, `_load_and_run.cpp`, `_kernel_reg.cpp` contain expected `OM2_LOGI`/`OM2_LOGE` calls |
| `MakefileSlogLinkageTest` | Generated Makefile LDFLAGS contains `-lslog` |

### 7.2 Integration Tests

1. **Regeneration test**: Regenerate resnet50 model → verify all 6 files contain expected logging code
2. **Compilation test**: Compile regenerated code → verify no errors/warnings
3. **Runtime test**: Execute generated library → verify lifecycle logs appear in output
4. **Error path test**: Force failure (e.g., invalid kernel) → verify `OM2_LOGE` output

## 8. Future Extensions

This design supports future enhancements without breaking changes:

- **Business logging**: Add `OM2_LOGI` calls in `args_manager.cpp` for tensor address tracking
- **Performance metrics**: Add timing logs around `Run()`/`RunAsync()` execution
- **Phase tracking**: Introduce `OM2_LOGI_PHASE(phase, ...)` macro variant for fine-grained filtering
- **Model name**: Add `OM2_MODEL_NAME` macro if multi-model deployment requires disambiguation

## 9. Summary

This design adds a minimal, self-contained logging framework to OM2 codegen output:

- **Static macros** embedded in each `interface.h` (no dynamic substitution)
- **Runtime level filtering** via `Om2IsLogEnable()` for performance
- **Lifecycle coverage**: Init/Load/Run/Release with automatic error logging
- **dlog backend integration**: Consistent with GE logging infrastructure
- **Zero impact on existing codegen**: Pure additive changes to stable parts and file generators