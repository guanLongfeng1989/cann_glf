# ACL GEMM 三路样例 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `examples/acl` 下新增 ACLBLAS、ACLOP、ACLNN 三个 FP16 GEMM 样例，并提供一键脚本校验三路输出完全一致。

**Architecture:** 三个样例各自独立构建、独立运行、独立输出 `output/result.bin`。`aclblas` 和 `aclop` 样例在各自 `model/` 目录生成 singleop JSON 与 OM，并通过 `aclopSetModelDir("../model")` 加载；`aclnn` 样例使用 `Matmul + Muls + Muls + Add` 组合实现同一 GEMM 语义。

**Tech Stack:** C++17、ACL、ACLBLAS、ACLOP、ACLNN、CMake、Bash、ATC。

---

## 文件结构

| 文件 | 职责 |
|------|------|
| `examples/acl/README.md` | 补充 3 个新样例入口。 |
| `examples/acl/scripts/verify_gemm_samples.sh` | 构建、运行并比较 3 个样例输出。 |
| `examples/acl/4_sample_aclblas_gemm/README.md` | ACLBLAS GEMM 样例说明。 |
| `examples/acl/4_sample_aclblas_gemm/CMakeLists.txt` | ACLBLAS 样例顶层 CMake。 |
| `examples/acl/4_sample_aclblas_gemm/scripts/build.sh` | ACLBLAS 样例构建脚本。 |
| `examples/acl/4_sample_aclblas_gemm/scripts/run.sh` | ACLBLAS 样例运行脚本。 |
| `examples/acl/4_sample_aclblas_gemm/src/CMakeLists.txt` | ACLBLAS 样例源码构建配置。 |
| `examples/acl/4_sample_aclblas_gemm/src/sample_aclblas_gemm.cpp` | ACLBLAS GEMM 样例实现。 |
| `examples/acl/5_sample_aclop_gemm/README.md` | ACLOP GEMM 样例说明。 |
| `examples/acl/5_sample_aclop_gemm/CMakeLists.txt` | ACLOP 样例顶层 CMake。 |
| `examples/acl/5_sample_aclop_gemm/scripts/build.sh` | ACLOP 样例构建脚本。 |
| `examples/acl/5_sample_aclop_gemm/scripts/run.sh` | ACLOP 样例运行脚本。 |
| `examples/acl/5_sample_aclop_gemm/src/CMakeLists.txt` | ACLOP 样例源码构建配置。 |
| `examples/acl/5_sample_aclop_gemm/src/sample_aclop_gemm.cpp` | ACLOP GEMM 样例实现。 |
| `examples/acl/6_sample_aclnn_gemm/README.md` | ACLNN GEMM 样例说明。 |
| `examples/acl/6_sample_aclnn_gemm/CMakeLists.txt` | ACLNN 样例顶层 CMake。 |
| `examples/acl/6_sample_aclnn_gemm/scripts/build.sh` | ACLNN 样例构建脚本。 |
| `examples/acl/6_sample_aclnn_gemm/scripts/run.sh` | ACLNN 样例运行脚本。 |
| `examples/acl/6_sample_aclnn_gemm/src/CMakeLists.txt` | ACLNN 样例源码构建配置。 |
| `examples/acl/6_sample_aclnn_gemm/src/sample_aclnn_gemm.cpp` | ACLNN GEMM 样例实现。 |

运行时生成但不提交的产物：

| 路径 | 说明 |
|------|------|
| `examples/acl/4_sample_aclblas_gemm/model/gemm_fp16.json` | ACLBLAS singleop JSON。 |
| `examples/acl/4_sample_aclblas_gemm/model/*.om` | ACLBLAS singleop OM。 |
| `examples/acl/4_sample_aclblas_gemm/output/result.bin` | ACLBLAS FP16 输出。 |
| `examples/acl/5_sample_aclop_gemm/model/gemm_fp16.json` | ACLOP singleop JSON。 |
| `examples/acl/5_sample_aclop_gemm/model/*.om` | ACLOP singleop OM。 |
| `examples/acl/5_sample_aclop_gemm/output/result.bin` | ACLOP FP16 输出。 |
| `examples/acl/6_sample_aclnn_gemm/output/result.bin` | ACLNN FP16 输出。 |

提交约束：执行计划时可以在任务末尾检查 `git diff`，但不得执行 `git commit`，除非用户明确授权。

---

## 公共实现约定

所有 C++ 样例使用相同参数：

```cpp
static constexpr int64_t kM = 64;
static constexpr int64_t kN = 64;
static constexpr int64_t kK = 64;
static constexpr float kAlpha = 2.0F;
static constexpr float kBeta = 2.0F;
static constexpr uint32_t kSeed = 42U;
static constexpr const char *kOutputPath = "../output/result.bin";
```

所有样例使用相同输入生成逻辑：

```cpp
static uint16_t FloatToFp16(float value) {
  return aclFloatToFloat16(value);
}

static void GenerateInputs(std::vector<uint16_t> &a, std::vector<uint16_t> &b, std::vector<uint16_t> &c) {
  srand(kSeed);
  for (auto &value : a) {
    const float fp32 = static_cast<float>(rand() % 2001 - 1000) / 1000.0F;
    value = FloatToFp16(fp32);
  }
  for (auto &value : b) {
    const float fp32 = static_cast<float>(rand() % 2001 - 1000) / 1000.0F;
    value = FloatToFp16(fp32);
  }
  for (auto &value : c) {
    const float fp32 = static_cast<float>(rand() % 2001 - 1000) / 1000.0F;
    value = FloatToFp16(fp32);
  }
}
```

所有样例使用相同输出写入逻辑：

```cpp
static bool WriteResult(const std::vector<uint16_t> &result) {
  if (mkdir("../output", 0750) != 0 && errno != EEXIST) {
    std::cerr << "[ERROR] create output directory failed, errno=" << errno << std::endl;
    return false;
  }
  std::ofstream output(kOutputPath, std::ios::binary | std::ios::trunc);
  if (!output.is_open()) {
    std::cerr << "[ERROR] open result file failed: " << kOutputPath << std::endl;
    return false;
  }
  output.write(reinterpret_cast<const char *>(result.data()), static_cast<std::streamsize>(result.size() * sizeof(uint16_t)));
  if (!output.good()) {
    std::cerr << "[ERROR] write result file failed: " << kOutputPath << std::endl;
    return false;
  }
  return true;
}
```

---

### Task 1: 创建目录与脚本骨架

**Files:**
- Create: `examples/acl/scripts/verify_gemm_samples.sh`
- Create: `examples/acl/4_sample_aclblas_gemm/CMakeLists.txt`
- Create: `examples/acl/4_sample_aclblas_gemm/scripts/build.sh`
- Create: `examples/acl/4_sample_aclblas_gemm/scripts/run.sh`
- Create: `examples/acl/4_sample_aclblas_gemm/src/CMakeLists.txt`
- Create: `examples/acl/5_sample_aclop_gemm/CMakeLists.txt`
- Create: `examples/acl/5_sample_aclop_gemm/scripts/build.sh`
- Create: `examples/acl/5_sample_aclop_gemm/scripts/run.sh`
- Create: `examples/acl/5_sample_aclop_gemm/src/CMakeLists.txt`
- Create: `examples/acl/6_sample_aclnn_gemm/CMakeLists.txt`
- Create: `examples/acl/6_sample_aclnn_gemm/scripts/build.sh`
- Create: `examples/acl/6_sample_aclnn_gemm/scripts/run.sh`
- Create: `examples/acl/6_sample_aclnn_gemm/src/CMakeLists.txt`

- [ ] **Step 1: 创建目录**

Run:

```bash
mkdir -p examples/acl/scripts
mkdir -p examples/acl/4_sample_aclblas_gemm/{model,output,scripts,src}
mkdir -p examples/acl/5_sample_aclop_gemm/{model,output,scripts,src}
mkdir -p examples/acl/6_sample_aclnn_gemm/{output,scripts,src}
```

Expected: 所有目录创建成功。

- [ ] **Step 2: 写三个顶层 `CMakeLists.txt`**

For each sample top-level file, use this content and set the project name accordingly:

```cmake
cmake_minimum_required(VERSION 3.5.1)
project(ACL_GEMM_SAMPLE)
add_subdirectory("./src")
```

Project names:

| File | Project name |
|------|--------------|
| `examples/acl/4_sample_aclblas_gemm/CMakeLists.txt` | `ACL_SAMPLE_ACLBLAS_GEMM` |
| `examples/acl/5_sample_aclop_gemm/CMakeLists.txt` | `ACL_SAMPLE_ACLOP_GEMM` |
| `examples/acl/6_sample_aclnn_gemm/CMakeLists.txt` | `ACL_SAMPLE_ACLNN_GEMM` |

- [ ] **Step 3: 写三个 `scripts/build.sh`**

Use this content for all three samples:

```bash
#!/bin/bash
set -euo pipefail

script_path="$( cd "$(dirname "$BASH_SOURCE")" ; pwd -P )"

target_kernel=""
target_compiler=""

function detect_target_kernel()
{
  local arch
  arch="$(uname -m | tr '[:upper:]' '[:lower:]')"
  if [[ "${arch}" == "x86_64" || "${arch}" == "i686" || "${arch}" == "i386" ]]; then
    target_kernel="x86"
    target_compiler="g++"
  elif [[ "${arch}" == "aarch64" || "${arch}" == "arm64" ]]; then
    target_kernel="arm"
    target_compiler="g++"
  else
    target_kernel="arm"
    target_compiler="g++"
  fi
  echo "[INFO] target kernel: ${target_kernel}, compiler: ${target_compiler}"
}

function build_sample()
{
  rm -rf "${script_path}/../build/intermediates/host"
  mkdir -p "${script_path}/../build/intermediates/host"
  cmake -S "${script_path}/../src" -B "${script_path}/../build/intermediates/host" \
    -DCMAKE_CXX_COMPILER="${target_compiler}" -DCMAKE_SKIP_RPATH=TRUE
  cmake --build "${script_path}/../build/intermediates/host" -- -j"$(nproc)"
}

echo "[INFO] Sample preparation"
detect_target_kernel
build_sample
echo "[INFO] Sample preparation is complete"
```

- [ ] **Step 4: 写三个 `scripts/run.sh`**

Use this content for all three samples:

```bash
#!/bin/bash
set -euo pipefail

script_path="$( cd "$(dirname "$BASH_SOURCE")" ; pwd -P )"

echo "[INFO] The sample starts to run"
cd "${script_path}/../out"
./main
```

- [ ] **Step 5: 写 `src/CMakeLists.txt` for ACLBLAS**

`examples/acl/4_sample_aclblas_gemm/src/CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.5.1)
project(ACL_SAMPLE_ACLBLAS_GEMM_SRC)

add_compile_options(-std=c++17 -Wall -O2)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "../../../out")

set(INC_PATH $ENV{ASCEND_HOME_PATH})
if (NOT DEFINED ENV{ASCEND_HOME_PATH})
  message(WARNING "please source the set_env.sh")
  set(INC_PATH "/usr/local/Ascend/cann")
endif ()

include_directories(${INC_PATH}/include/)
link_directories(${INC_PATH}/lib64 ${INC_PATH}/devlib)

add_executable(main sample_aclblas_gemm.cpp)
target_link_libraries(main ascendcl acl_cblas stdc++)
```

- [ ] **Step 6: 写 `src/CMakeLists.txt` for ACLOP**

`examples/acl/5_sample_aclop_gemm/src/CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.5.1)
project(ACL_SAMPLE_ACLOP_GEMM_SRC)

add_compile_options(-std=c++17 -Wall -O2)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "../../../out")

set(INC_PATH $ENV{ASCEND_HOME_PATH})
if (NOT DEFINED ENV{ASCEND_HOME_PATH})
  message(WARNING "please source the set_env.sh")
  set(INC_PATH "/usr/local/Ascend/cann")
endif ()

include_directories(${INC_PATH}/include/)
link_directories(${INC_PATH}/lib64 ${INC_PATH}/devlib)

add_executable(main sample_aclop_gemm.cpp)
target_link_libraries(main ascendcl stdc++)
```

- [ ] **Step 7: 写 `src/CMakeLists.txt` for ACLNN**

`examples/acl/6_sample_aclnn_gemm/src/CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.5.1)
project(ACL_SAMPLE_ACLNN_GEMM_SRC)

add_compile_options(-std=c++17 -Wall -O2)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "../../../out")

set(INC_PATH $ENV{ASCEND_HOME_PATH})
if (NOT DEFINED ENV{ASCEND_HOME_PATH})
  message(WARNING "please source the set_env.sh")
  set(INC_PATH "/usr/local/Ascend/cann")
endif ()

include_directories(${INC_PATH}/include/)
link_directories(${INC_PATH}/lib64 ${INC_PATH}/devlib)

add_executable(main sample_aclnn_gemm.cpp)
target_link_libraries(main ascendcl acl_op_executor nnopbase opapi opapi_nn stdc++)
```

- [ ] **Step 8: 设置脚本权限并检查状态**

Run:

```bash
chmod +x examples/acl/scripts/verify_gemm_samples.sh || true
chmod +x examples/acl/4_sample_aclblas_gemm/scripts/build.sh examples/acl/4_sample_aclblas_gemm/scripts/run.sh
chmod +x examples/acl/5_sample_aclop_gemm/scripts/build.sh examples/acl/5_sample_aclop_gemm/scripts/run.sh
chmod +x examples/acl/6_sample_aclnn_gemm/scripts/build.sh examples/acl/6_sample_aclnn_gemm/scripts/run.sh
git diff -- examples/acl
```

Expected: 只出现新增样例骨架和脚本权限变化。

---

### Task 2: 实现 ACLBLAS GEMM 样例

**Files:**
- Create: `examples/acl/4_sample_aclblas_gemm/src/sample_aclblas_gemm.cpp`
- Modify: `examples/acl/4_sample_aclblas_gemm/scripts/run.sh`

- [ ] **Step 1: 写 ACLBLAS 样例源码**

Core content requirements for `sample_aclblas_gemm.cpp`:

```cpp
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "acl/acl.h"
#include "acl/ops/acl_cblas.h"

static constexpr int64_t kM = 64;
static constexpr int64_t kN = 64;
static constexpr int64_t kK = 64;
static constexpr float kAlpha = 2.0F;
static constexpr float kBeta = 2.0F;
static constexpr uint32_t kSeed = 42U;
static constexpr const char *kModelDir = "../model";
static constexpr const char *kJsonPath = "../model/gemm_fp16.json";
static constexpr const char *kOutputPath = "../output/result.bin";

#define CHECK_ACL(call, message) do { \
  const aclError ret = (call); \
  if (ret != ACL_SUCCESS) { \
    std::cerr << "[ERROR] " << (message) << " failed, ret=" << ret << std::endl; \
    return false; \
  } \
} while (0)

static bool EnsureDir(const char *path) {
  if (mkdir(path, 0750) != 0 && errno != EEXIST) {
    std::cerr << "[ERROR] create directory failed: " << path << ", errno=" << errno << std::endl;
    return false;
  }
  return true;
}

static bool WriteGemmJson() {
  if (!EnsureDir(kModelDir)) {
    return false;
  }
  std::ofstream json(kJsonPath, std::ios::trunc);
  if (!json.is_open()) {
    std::cerr << "[ERROR] open json failed: " << kJsonPath << std::endl;
    return false;
  }
  json << "[\n"
       << "  {\n"
       << "    \"op\": \"GEMM\",\n"
       << "    \"input_desc\": [\n"
       << "      { \"format\": \"ND\", \"shape\": [64, 64], \"type\": \"float16\" },\n"
       << "      { \"format\": \"ND\", \"shape\": [64, 64], \"type\": \"float16\" },\n"
       << "      { \"format\": \"ND\", \"shape\": [64, 64], \"type\": \"float16\" },\n"
       << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float16\" },\n"
       << "      { \"format\": \"ND\", \"shape\": [], \"type\": \"float16\" }\n"
       << "    ],\n"
       << "    \"output_desc\": [\n"
       << "      { \"format\": \"ND\", \"shape\": [64, 64], \"type\": \"float16\" }\n"
       << "    ],\n"
       << "    \"attr\": [\n"
       << "      { \"name\": \"transpose_a\", \"type\": \"bool\", \"value\": false },\n"
       << "      { \"name\": \"transpose_b\", \"type\": \"bool\", \"value\": false }\n"
       << "    ]\n"
       << "  }\n"
       << "]\n";
  return json.good();
}

static bool CompileSingleOpOm() {
  if (!WriteGemmJson()) {
    return false;
  }
  const char *socVersion = std::getenv("SOC_VERSION");
  const std::string soc = (socVersion == nullptr || std::strlen(socVersion) == 0) ? "Ascend910B3" : socVersion;
  std::stringstream command;
  command << "atc --singleop=" << kJsonPath
          << " --soc_version=" << soc
          << " --op_select_implmode=high_precision"
          << " --precision_mode=must_keep_origin_dtype"
          << " --output=" << kModelDir;
  std::cout << "[INFO] " << command.str() << std::endl;
  const int ret = std::system(command.str().c_str());
  if (ret != 0) {
    std::cerr << "[ERROR] atc failed, ret=" << ret << std::endl;
    return false;
  }
  return true;
}

static void GenerateInputs(std::vector<uint16_t> &a, std::vector<uint16_t> &b, std::vector<uint16_t> &c) {
  srand(kSeed);
  for (auto &value : a) { value = aclFloatToFloat16(static_cast<float>(rand() % 2001 - 1000) / 1000.0F); }
  for (auto &value : b) { value = aclFloatToFloat16(static_cast<float>(rand() % 2001 - 1000) / 1000.0F); }
  for (auto &value : c) { value = aclFloatToFloat16(static_cast<float>(rand() % 2001 - 1000) / 1000.0F); }
}

static bool WriteResult(const std::vector<uint16_t> &result) {
  if (!EnsureDir("../output")) { return false; }
  std::ofstream output(kOutputPath, std::ios::binary | std::ios::trunc);
  if (!output.is_open()) { return false; }
  output.write(reinterpret_cast<const char *>(result.data()), static_cast<std::streamsize>(result.size() * sizeof(uint16_t)));
  return output.good();
}
```

The `main()` implementation must:

```cpp
int main() {
  std::cout << "[INFO] ACLBLAS GEMM sample starts" << std::endl;
  if (!CompileSingleOpOm()) { return 1; }
  if (aclInit(nullptr) != ACL_SUCCESS) { return 1; }
  if (aclrtSetDevice(0) != ACL_SUCCESS) { aclFinalize(); return 1; }
  aclrtStream stream = nullptr;
  if (aclrtCreateStream(&stream) != ACL_SUCCESS) { aclrtResetDevice(0); aclFinalize(); return 1; }
  if (aclopSetModelDir(kModelDir) != ACL_SUCCESS) { aclrtDestroyStream(stream); aclrtResetDevice(0); aclFinalize(); return 1; }

  std::vector<uint16_t> hostA(kM * kK), hostB(kK * kN), hostC(kM * kN), result(kM * kN);
  GenerateInputs(hostA, hostB, hostC);

  void *devA = nullptr, *devB = nullptr, *devC = nullptr, *devAlpha = nullptr, *devBeta = nullptr;
  const size_t bytesA = hostA.size() * sizeof(uint16_t);
  const size_t bytesB = hostB.size() * sizeof(uint16_t);
  const size_t bytesC = hostC.size() * sizeof(uint16_t);
  const uint16_t alpha = aclFloatToFloat16(kAlpha);
  const uint16_t beta = aclFloatToFloat16(kBeta);

  bool ok = true;
  do {
    if (aclrtMalloc(&devA, bytesA, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
        aclrtMalloc(&devB, bytesB, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
        aclrtMalloc(&devC, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
        aclrtMalloc(&devAlpha, sizeof(uint16_t), ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS ||
        aclrtMalloc(&devBeta, sizeof(uint16_t), ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS) { ok = false; break; }
    ok = aclrtMemcpy(devA, bytesA, hostA.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
         aclrtMemcpy(devB, bytesB, hostB.data(), bytesB, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
         aclrtMemcpy(devC, bytesC, hostC.data(), bytesC, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
         aclrtMemcpy(devAlpha, sizeof(uint16_t), &alpha, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
         aclrtMemcpy(devBeta, sizeof(uint16_t), &beta, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    if (!ok) { break; }
    ok = aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N, kM, kN, kK,
                       devAlpha, devA, -1, ACL_FLOAT16,
                       devB, -1, ACL_FLOAT16,
                       devBeta, devC, -1, ACL_FLOAT16,
                       ACL_COMPUTE_HIGH_PRECISION, stream) == ACL_SUCCESS;
    if (!ok || aclrtSynchronizeStream(stream) != ACL_SUCCESS) { ok = false; break; }
    ok = aclrtMemcpy(result.data(), bytesC, devC, bytesC, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    ok = ok && WriteResult(result);
  } while (0);

  if (devA != nullptr) { aclrtFree(devA); }
  if (devB != nullptr) { aclrtFree(devB); }
  if (devC != nullptr) { aclrtFree(devC); }
  if (devAlpha != nullptr) { aclrtFree(devAlpha); }
  if (devBeta != nullptr) { aclrtFree(devBeta); }
  aclrtDestroyStream(stream);
  aclrtResetDevice(0);
  aclFinalize();
  std::cout << (ok ? "[INFO] SAMPLE PASSED" : "[ERROR] SAMPLE FAILED") << std::endl;
  return ok ? 0 : 1;
}
```

- [ ] **Step 2: Build ACLBLAS sample**

Run:

```bash
bash examples/acl/4_sample_aclblas_gemm/scripts/build.sh
```

Expected: `examples/acl/4_sample_aclblas_gemm/out/main` exists.

- [ ] **Step 3: Run ACLBLAS sample on device environment**

Run:

```bash
SOC_VERSION=Ascend910B3 bash examples/acl/4_sample_aclblas_gemm/scripts/run.sh
```

Expected: `examples/acl/4_sample_aclblas_gemm/output/result.bin` exists and has size `8192` bytes.

- [ ] **Step 4: Inspect diff**

Run:

```bash
git diff -- examples/acl/4_sample_aclblas_gemm
```

Expected: only ACLBLAS sample files changed.

---

### Task 3: 实现 ACLOP GEMM 样例

**Files:**
- Create: `examples/acl/5_sample_aclop_gemm/src/sample_aclop_gemm.cpp`

- [ ] **Step 1: 写 ACLOP 样例源码**

Use the same constants, `EnsureDir`, `WriteGemmJson`, `CompileSingleOpOm`, `GenerateInputs`, and `WriteResult` from Task 2. The ACLOP-specific execution block must replace the `aclblasGemmEx` call with descriptor/data-buffer based `aclopExecuteV2`:

```cpp
int64_t shapeA[2] = {kM, kK};
int64_t shapeB[2] = {kK, kN};
int64_t shapeC[2] = {kM, kN};
aclTensorDesc *descA = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeA, ACL_FORMAT_ND);
aclTensorDesc *descB = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeB, ACL_FORMAT_ND);
aclTensorDesc *descC = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeC, ACL_FORMAT_ND);
aclTensorDesc *descScalar = aclCreateTensorDesc(ACL_FLOAT16, 0, nullptr, ACL_FORMAT_ND);
aclDataBuffer *dataA = aclCreateDataBuffer(devA, bytesA);
aclDataBuffer *dataB = aclCreateDataBuffer(devB, bytesB);
aclDataBuffer *dataC = aclCreateDataBuffer(devC, bytesC);
aclDataBuffer *dataAlpha = aclCreateDataBuffer(devAlpha, sizeof(uint16_t));
aclDataBuffer *dataBeta = aclCreateDataBuffer(devBeta, sizeof(uint16_t));
aclTensorDesc *inputDescs[5] = {descA, descB, descC, descScalar, descScalar};
aclDataBuffer *inputs[5] = {dataA, dataB, dataC, dataAlpha, dataBeta};
aclTensorDesc *outputDescs[1] = {descC};
aclDataBuffer *outputs[1] = {dataC};
aclopAttr *attr = aclopCreateAttr();
aclopSetAttrBool(attr, "transpose_a", false);
aclopSetAttrBool(attr, "transpose_b", false);

const aclError execRet = aclopExecuteV2("GEMM", 5, inputDescs, inputs, 1, outputDescs, outputs, attr, stream);
```

Cleanup must destroy all descriptors, buffers, and attr:

```cpp
if (attr != nullptr) { aclopDestroyAttr(attr); }
if (dataA != nullptr) { aclDestroyDataBuffer(dataA); }
if (dataB != nullptr) { aclDestroyDataBuffer(dataB); }
if (dataC != nullptr) { aclDestroyDataBuffer(dataC); }
if (dataAlpha != nullptr) { aclDestroyDataBuffer(dataAlpha); }
if (dataBeta != nullptr) { aclDestroyDataBuffer(dataBeta); }
if (descA != nullptr) { aclDestroyTensorDesc(descA); }
if (descB != nullptr) { aclDestroyTensorDesc(descB); }
if (descC != nullptr) { aclDestroyTensorDesc(descC); }
if (descScalar != nullptr) { aclDestroyTensorDesc(descScalar); }
```

- [ ] **Step 2: Build ACLOP sample**

Run:

```bash
bash examples/acl/5_sample_aclop_gemm/scripts/build.sh
```

Expected: `examples/acl/5_sample_aclop_gemm/out/main` exists.

- [ ] **Step 3: Run ACLOP sample on device environment**

Run:

```bash
SOC_VERSION=Ascend910B3 bash examples/acl/5_sample_aclop_gemm/scripts/run.sh
```

Expected: `examples/acl/5_sample_aclop_gemm/output/result.bin` exists and has size `8192` bytes.

- [ ] **Step 4: Inspect diff**

Run:

```bash
git diff -- examples/acl/5_sample_aclop_gemm
```

Expected: only ACLOP sample files changed.

---

### Task 4: 实现 ACLNN GEMM 样例

**Files:**
- Create: `examples/acl/6_sample_aclnn_gemm/src/sample_aclnn_gemm.cpp`

- [ ] **Step 1: 写 ACLNN 样例源码**

Use the same constants, `EnsureDir`, `GenerateInputs`, and `WriteResult` from Task 2. Add ACLNN includes:

```cpp
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"
```

Tensor creation helper:

```cpp
static aclTensor *CreateTensor2D(int64_t dim0, int64_t dim1, void *data) {
  int64_t shape[2] = {dim0, dim1};
  int64_t stride[2] = {dim1, 1};
  return aclCreateTensor(shape, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shape, 2, data);
}
```

The ACLNN execution block must allocate `devA`, `devB`, `devC`, and `devOut`; create tensors `tensorA`, `tensorB`, `tensorC`, and `tensorOut`; create scalars for `alpha`, `beta`, and `one`; then execute Plan-first order:

```cpp
uint64_t wsMatmul = 0;
uint64_t wsMulsAlpha = 0;
uint64_t wsMulsBeta = 0;
uint64_t wsAdd = 0;
aclOpExecutor *execMatmul = nullptr;
aclOpExecutor *execMulsAlpha = nullptr;
aclOpExecutor *execMulsBeta = nullptr;
aclOpExecutor *execAdd = nullptr;

aclnnStatus status = aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &wsMatmul, &execMatmul);
if (status != OK) { ok = false; }
status = aclnnMulsGetWorkspaceSize(tensorOut, scalarAlpha, tensorOut, &wsMulsAlpha, &execMulsAlpha);
if (status != OK) { ok = false; }
status = aclnnMulsGetWorkspaceSize(tensorC, scalarBeta, tensorC, &wsMulsBeta, &execMulsBeta);
if (status != OK) { ok = false; }
status = aclnnAddGetWorkspaceSize(tensorOut, tensorC, scalarOne, tensorOut, &wsAdd, &execAdd);
if (status != OK) { ok = false; }

uint64_t maxWorkspace = wsMatmul;
maxWorkspace = std::max(maxWorkspace, wsMulsAlpha);
maxWorkspace = std::max(maxWorkspace, wsMulsBeta);
maxWorkspace = std::max(maxWorkspace, wsAdd);
if (maxWorkspace > 0) {
  ok = aclrtMalloc(&workspace, maxWorkspace, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS;
}

status = aclnnMatmul(workspace, wsMatmul, execMatmul, stream);
if (status != OK) { ok = false; }
status = aclnnMuls(workspace, wsMulsAlpha, execMulsAlpha, stream);
if (status != OK) { ok = false; }
status = aclnnMuls(workspace, wsMulsBeta, execMulsBeta, stream);
if (status != OK) { ok = false; }
status = aclnnAdd(workspace, wsAdd, execAdd, stream);
if (status != OK) { ok = false; }
```

Cleanup must destroy all ACLNN objects:

```cpp
if (execMatmul != nullptr) { aclDestroyAclOpExecutor(execMatmul); }
if (execMulsAlpha != nullptr) { aclDestroyAclOpExecutor(execMulsAlpha); }
if (execMulsBeta != nullptr) { aclDestroyAclOpExecutor(execMulsBeta); }
if (execAdd != nullptr) { aclDestroyAclOpExecutor(execAdd); }
if (tensorA != nullptr) { aclDestroyTensor(tensorA); }
if (tensorB != nullptr) { aclDestroyTensor(tensorB); }
if (tensorC != nullptr) { aclDestroyTensor(tensorC); }
if (tensorOut != nullptr) { aclDestroyTensor(tensorOut); }
if (scalarAlpha != nullptr) { aclDestroyScalar(scalarAlpha); }
if (scalarBeta != nullptr) { aclDestroyScalar(scalarBeta); }
if (scalarOne != nullptr) { aclDestroyScalar(scalarOne); }
```

- [ ] **Step 2: Build ACLNN sample**

Run:

```bash
bash examples/acl/6_sample_aclnn_gemm/scripts/build.sh
```

Expected: `examples/acl/6_sample_aclnn_gemm/out/main` exists.

- [ ] **Step 3: Run ACLNN sample on device environment**

Run:

```bash
bash examples/acl/6_sample_aclnn_gemm/scripts/run.sh
```

Expected: `examples/acl/6_sample_aclnn_gemm/output/result.bin` exists and has size `8192` bytes.

- [ ] **Step 4: Inspect diff**

Run:

```bash
git diff -- examples/acl/6_sample_aclnn_gemm
```

Expected: only ACLNN sample files changed.

---

### Task 5: 实现统一验证脚本

**Files:**
- Create: `examples/acl/scripts/verify_gemm_samples.sh`

- [ ] **Step 1: 写验证脚本**

`examples/acl/scripts/verify_gemm_samples.sh`:

```bash
#!/bin/bash
set -euo pipefail

script_path="$( cd "$(dirname "$BASH_SOURCE")" ; pwd -P )"
acl_root="$(cd "${script_path}/.." && pwd -P)"

samples=(
  "4_sample_aclblas_gemm"
  "5_sample_aclop_gemm"
  "6_sample_aclnn_gemm"
)

function build_and_run()
{
  local sample="$1"
  echo "[INFO] Build ${sample}"
  bash "${acl_root}/${sample}/scripts/build.sh"
  echo "[INFO] Run ${sample}"
  bash "${acl_root}/${sample}/scripts/run.sh"
}

function compare_results()
{
  python3 - "$acl_root" <<'PY'
import os
import struct
import sys

acl_root = sys.argv[1]
paths = {
    "ACLBLAS": os.path.join(acl_root, "4_sample_aclblas_gemm", "output", "result.bin"),
    "ACLOP": os.path.join(acl_root, "5_sample_aclop_gemm", "output", "result.bin"),
    "ACLNN": os.path.join(acl_root, "6_sample_aclnn_gemm", "output", "result.bin"),
}
expected_size = 64 * 64 * 2
buffers = {}
for name, path in paths.items():
    if not os.path.exists(path):
        print(f"[ERROR] missing result: {path}")
        sys.exit(1)
    data = open(path, "rb").read()
    if len(data) != expected_size:
        print(f"[ERROR] invalid size for {name}: {len(data)}, expected {expected_size}")
        sys.exit(1)
    buffers[name] = struct.unpack("<" + "H" * (len(data) // 2), data)

def compare(left_name, right_name):
    left = buffers[left_name]
    right = buffers[right_name]
    for index, (left_value, right_value) in enumerate(zip(left, right)):
        if left_value != right_value:
            print(f"[ERROR] {left_name} vs {right_name} mismatch at {index}: {left_value} vs {right_value}")
            return False
    print(f"[INFO] {left_name} vs {right_name}: max_error=0")
    return True

ok = True
ok = compare("ACLBLAS", "ACLNN") and ok
ok = compare("ACLOP", "ACLNN") and ok
ok = compare("ACLBLAS", "ACLOP") and ok
if not ok:
    print("[ERROR] SAMPLE FAILED")
    sys.exit(1)
print("[INFO] SAMPLE PASSED")
PY
}

for sample in "${samples[@]}"; do
  build_and_run "${sample}"
done
compare_results
```

- [ ] **Step 2: 赋予执行权限**

Run:

```bash
chmod +x examples/acl/scripts/verify_gemm_samples.sh
```

Expected: script executable bit is set.

- [ ] **Step 3: Run verification on device environment**

Run:

```bash
SOC_VERSION=Ascend910B3 bash examples/acl/scripts/verify_gemm_samples.sh
```

Expected: prints `ACLBLAS vs ACLNN: max_error=0`, `ACLOP vs ACLNN: max_error=0`, `ACLBLAS vs ACLOP: max_error=0`, and `SAMPLE PASSED`.

---

### Task 6: 补充 README 文档

**Files:**
- Modify: `examples/acl/README.md`
- Create: `examples/acl/4_sample_aclblas_gemm/README.md`
- Create: `examples/acl/5_sample_aclop_gemm/README.md`
- Create: `examples/acl/6_sample_aclnn_gemm/README.md`

- [ ] **Step 1: 更新总 README 样例表**

Append rows to `examples/acl/README.md` table:

```markdown
| ACLBLAS GEMM 样例 | [ACLBLAS GEMM](4_sample_aclblas_gemm/README.md) |
| ACLOP GEMM 样例 | [ACLOP GEMM](5_sample_aclop_gemm/README.md) |
| ACLNN GEMM 样例 | [ACLNN GEMM](6_sample_aclnn_gemm/README.md) |
```

- [ ] **Step 2: 写 ACLBLAS README**

`examples/acl/4_sample_aclblas_gemm/README.md` must include:

```markdown
# ACLBLAS GEMM 样例使用指导

## 功能描述

本样例演示已废弃 `aclblasGemmEx` 接口的 FP16 GEMM 调用方式。样例用于和 `aclopExecuteV2("GEMM")`、ACLNN 组合接口做结果一致性对比。

## 目录结构

```text
├── model              // 运行时生成 gemm_fp16.json 和 singleop OM
├── output             // 运行结果 result.bin
├── scripts            // build.sh 和 run.sh
├── src                // sample_aclblas_gemm.cpp 和 CMakeLists.txt
├── CMakeLists.txt
```

## 环境准备

```bash
source /usr/local/Ascend/cann/set_env.sh
```

如需指定芯片型号：

```bash
export SOC_VERSION=Ascend910B3
```

## 构建运行

```bash
cd examples/acl/4_sample_aclblas_gemm/scripts
bash build.sh
bash run.sh
```

## 预期输出

运行成功后生成 `../output/result.bin`，并输出 `SAMPLE PASSED`。
```

- [ ] **Step 3: 写 ACLOP README**

Use the same structure as ACLBLAS README, replacing title and description with:

```markdown
# ACLOP GEMM 样例使用指导

本样例演示 `aclopExecuteV2("GEMM")` 直接调用路径。样例会在 `model/` 下生成 GEMM singleop JSON 和 OM，并通过 `aclopSetModelDir("../model")` 加载。
```

- [ ] **Step 4: 写 ACLNN README**

Use the same structure, without `model/` section:

```markdown
# ACLNN GEMM 样例使用指导

本样例演示推荐替代路径，使用 `aclnnMatmul + aclnnMuls + aclnnMuls + aclnnAdd` 实现 `C_out = alpha * A * B + beta * C`。
```

- [ ] **Step 5: Document cross-sample verification**

Append this section to all three sample READMEs or the top-level README:

```markdown
## 三路一致性验证

```bash
cd examples/acl
SOC_VERSION=Ascend910B3 bash scripts/verify_gemm_samples.sh
```

验证脚本会依次构建并运行 3 个样例，比较三份 `output/result.bin`。验收标准为三路 FP16 输出逐元素完全一致，`max_error=0`。
```

---

### Task 7: 最终验证与清理

**Files:**
- Verify: all files created or modified in previous tasks.

- [ ] **Step 1: Run build-only verification if no device is available**

Run:

```bash
bash examples/acl/4_sample_aclblas_gemm/scripts/build.sh
bash examples/acl/5_sample_aclop_gemm/scripts/build.sh
bash examples/acl/6_sample_aclnn_gemm/scripts/build.sh
```

Expected: all three `out/main` binaries are generated.

- [ ] **Step 2: Run full verification if device and ATC are available**

Run:

```bash
SOC_VERSION=Ascend910B3 bash examples/acl/scripts/verify_gemm_samples.sh
```

Expected: `SAMPLE PASSED` and three pairwise `max_error=0` lines.

- [ ] **Step 3: Ensure generated artifacts are not staged**

Run:

```bash
git status --short
```

Expected: no `build/`, `out/`, `model/*.om`, or `output/result.bin` files are staged. If generated artifacts appear as untracked files, leave them untracked or add local ignore entries only if the repo already follows that pattern for examples.

- [ ] **Step 4: Final diff review**

Run:

```bash
git diff -- examples/acl docs/superpowers/specs/2026-06-12-acl-gemm-samples-design.md docs/superpowers/plans/2026-06-12-acl-gemm-samples.md
```

Expected: diff matches this plan and approved design; no unrelated files changed.

---

## Self-Review

**Spec coverage:**

| Spec requirement | Covered by |
|------------------|------------|
| 三个独立样例目录 | Task 1 |
| FP16 GEMM 固定参数 | Tasks 2, 3, 4 |
| `aclblas` 和 `aclop` 生成 singleop OM 到 `model/` | Tasks 2, 3 |
| `aclnn` 使用 `Matmul + Muls + Muls + Add` | Task 4 |
| 三路 `result.bin` 严格一致 | Task 5 |
| README 更新 | Task 6 |
| 构建与运行验证 | Task 7 |

**Placeholder scan:** No placeholder or incomplete path remains in this plan.

**Type consistency:** All sample names, source file names, output paths, constants, and script paths match the approved spec.

**Commit policy:** This plan does not require `git commit`; implementation workers must ask before committing.
