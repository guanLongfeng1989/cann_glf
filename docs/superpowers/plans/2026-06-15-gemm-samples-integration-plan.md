# ACL GEMM 示例整合实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将三个独立的 GEMM 示例（ACLBLAS、ACLOP、ACLNN）整合为一个统一示例，在同一运行上下文中演示三种接口并自动比较精度。

**Architecture:** 使用单文件 + 函数封装方案，将三种接口实现封装为独立函数（RunAclblasGemm、RunAclopGemm、RunAclnnGemm），公共代码抽取为共享函数，在主函数中统一初始化、执行并比较精度。

**Tech Stack:** C++17、ACL API（aclblasGemmEx、aclopExecuteV2、aclnnMatmul）、CMake 3.5.1+

---

## 文件结构

### 创建的文件

| 文件路径 | 职责 |
|---------|------|
| `examples/acl/4_sample_acl_gemm/CMakeLists.txt` | 顶层 CMake 配置 |
| `examples/acl/4_sample_acl_gemm/src/CMakeLists.txt` | 子目录 CMake 配置，链接三种接口所需的库 |
| `examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp` | 整合后的主程序，包含公共辅助函数、三种接口实现函数、精度比较函数、主函数 |
| `examples/acl/4_sample_acl_gemm/scripts/build.sh` | 编译脚本 |
| `examples/acl/4_sample_acl_gemm/scripts/run.sh` | 运行脚本 |
| `examples/acl/4_sample_acl_gemm/README.md` | 说明文档，含接口废弃说明 |

### 删除的目录

| 目录路径 | 说明 |
|---------|------|
| `examples/acl/4_sample_aclblas_gemm/` | 原 ACLBLAS 示例目录（完整删除） |
| `examples/acl/5_sample_aclop_gemm/` | 原 ACLOP 示例目录（完整删除） |
| `examples/acl/6_sample_aclnn_gemm/` | 原 ACLNN 示例目录（完整删除） |

### 修改的文件

| 文件路径 | 职责 |
|---------|------|
| `examples/acl/README.md` | 更新链接，移除原三个 GEMM 示例链接，添加整合后示例链接 |

---

## Task 1: 删除旧目录

**Files:**
- Delete: `examples/acl/4_sample_aclblas_gemm/`
- Delete: `examples/acl/5_sample_aclop_gemm/`
- Delete: `examples/acl/6_sample_aclnn_gemm/`

- [ ] **Step 1: 删除三个旧示例目录**

```bash
rm -rf examples/acl/4_sample_aclblas_gemm examples/acl/5_sample_aclop_gemm examples/acl/6_sample_aclnn_gemm
```

- [ ] **Step 2: 验证目录已删除**

Run: `ls examples/acl/`
Expected: 输出中不再包含 `4_sample_aclblas_gemm`、`5_sample_aclop_gemm`、`6_sample_aclnn_gemm`

- [ ] **Step 3: 提交删除操作**

```bash
git add examples/acl/
git commit -m "refactor: 删除原有 GEMM 示例目录，准备整合"
```

---

## Task 2: 创建新目录结构

**Files:**
- Create: `examples/acl/4_sample_acl_gemm/scripts/`
- Create: `examples/acl/4_sample_acl_gemm/src/`

- [ ] **Step 1: 创建目录结构**

```bash
mkdir -p examples/acl/4_sample_acl_gemm/scripts examples/acl/4_sample_acl_gemm/src
```

- [ ] **Step 2: 验证目录已创建**

Run: `ls -R examples/acl/4_sample_acl_gemm/`
Expected:
```text
examples/acl/4_sample_acl_gemm/:
scripts  src

examples/acl/4_sample_acl_gemm/scripts:

examples/acl/4_sample_acl_gemm/src:
```

---

## Task 3: 编写顶层 CMakeLists.txt

**Files:**
- Create: `examples/acl/4_sample_acl_gemm/CMakeLists.txt`

- [ ] **Step 1: 编写顶层 CMakeLists.txt**

```cmake
cmake_minimum_required(VERSION 3.5.1)
project(ACL_SAMPLE_ACL_GEMM)
add_subdirectory("./src")
```

- [ ] **Step 2: 验证文件已创建**

Run: `cat examples/acl/4_sample_acl_gemm/CMakeLists.txt`
Expected: 输出与上述内容一致

---

## Task 4: 编写子目录 CMakeLists.txt

**Files:**
- Create: `examples/acl/4_sample_acl_gemm/src/CMakeLists.txt`

- [ ] **Step 1: 编写子目录 CMakeLists.txt**

```cmake
cmake_minimum_required(VERSION 3.5.1)
project(ACL_SAMPLE_ACL_GEMM_SRC)

add_compile_options(-std=c++17 -Wall -O2)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "../../../out")

set(INC_PATH $ENV{ASCEND_HOME_PATH})
if (NOT DEFINED ENV{ASCEND_HOME_PATH})
  message(WARNING "please source the set_env.sh")
  set(INC_PATH "/usr/local/Ascend/cann")
endif ()

include_directories(${INC_PATH}/include/)
link_directories(${INC_PATH}/lib64 ${INC_PATH}/devlib)

add_executable(main sample_acl_gemm.cpp)
target_link_libraries(main ascendcl acl_cblas acl_op acl_op_executor nnopbase opapi opapi_nn stdc++)
```

**说明**: 链接库包含：
- `ascendcl`: ACL 核心库（三种接口共用）
- `acl_cblas`: ACLBLAS 库（aclblasGemmEx）
- `acl_op`: ACLOP 库（aclopExecuteV2）
- `acl_op_executor nnopbase opapi opapi_nn`: ACLNN 库（aclnnMatmul 等）

- [ ] **Step 2: 验证文件已创建**

Run: `cat examples/acl/4_sample_acl_gemm/src/CMakeLists.txt`
Expected: 输出与上述内容一致

---

## Task 5: 编写 build.sh 脚本

**Files:**
- Create: `examples/acl/4_sample_acl_gemm/scripts/build.sh`

- [ ] **Step 1: 编写 build.sh 脚本**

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

- [ ] **Step 2: 设置脚本权限**

```bash
chmod 750 examples/acl/4_sample_acl_gemm/scripts/build.sh
```

- [ ] **Step 3: 验证文件已创建**

Run: `ls -l examples/acl/4_sample_acl_gemm/scripts/build.sh`
Expected: 输出显示文件存在且权限为 `-rwxr-x---`

---

## Task 6: 编写 run.sh 脚本

**Files:**
- Create: `examples/acl/4_sample_acl_gemm/scripts/run.sh`

- [ ] **Step 1: 编写 run.sh 脚本**

```bash
#!/bin/bash
set -euo pipefail

script_path="$( cd "$(dirname "$BASH_SOURCE")" ; pwd -P )"

echo "[INFO] The sample starts to run"
cd "${script_path}/../out"
./main
```

- [ ] **Step 2: 设置脚本权限**

```bash
chmod 750 examples/acl/4_sample_acl_gemm/scripts/run.sh
```

- [ ] **Step 3: 验证文件已创建**

Run: `ls -l examples/acl/4_sample_acl_gemm/scripts/run.sh`
Expected: 输出显示文件存在且权限为 `-rwxr-x---`

---

## Task 7: 编写公共辅助函数

**Files:**
- Create: `examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`（第 1 部分：公共辅助函数）

- [ ] **Step 1: 创建文件并编写公共辅助函数**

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
#include "acl/acl_op.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_add.h"

static constexpr int64_t kM = 64;
static constexpr int64_t kN = 64;
static constexpr int64_t kK = 64;
static constexpr float kAlpha = 2.0F;
static constexpr float kBeta = 2.0F;
static constexpr float kOne = 1.0F;
static constexpr uint32_t kSeed = 42U;
static constexpr const char *kModelDir = "../model";
static constexpr const char *kJsonPath = "../model/gemm_fp16.json";

static bool CheckAcl(aclError ret, const char *message) {
  if (ret != ACL_SUCCESS) {
    std::cerr << "[ERROR] " << message << " failed, ret=" << ret << std::endl;
    return false;
  }
  return true;
}

static bool CheckAclnn(aclnnStatus ret, const char *message) {
  if (ret != OK) {
    std::cerr << "[ERROR] " << message << " failed, ret=" << ret << std::endl;
    return false;
  }
  return true;
}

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
  if (!json.good()) {
    std::cerr << "[ERROR] write json failed: " << kJsonPath << std::endl;
    return false;
  }
  return true;
}

static bool IsValidSocVersion(const std::string &socVersion) {
  if (socVersion.empty()) {
    return false;
  }
  for (const char ch : socVersion) {
    if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' ||
        ch == '.' || ch == '-') {
      continue;
    }
    return false;
  }
  return true;
}

static bool CompileSingleOpOm() {
  if (!WriteGemmJson()) {
    return false;
  }

  const char *socVersion = std::getenv("SOC_VERSION");
  const std::string soc = (socVersion == nullptr || std::strlen(socVersion) == 0) ? "Ascend910B3" : socVersion;
  if (!IsValidSocVersion(soc)) {
    std::cerr << "[ERROR] invalid SOC_VERSION: " << soc << std::endl;
    return false;
  }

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

static void FreeDeviceMem(void *&devPtr) {
  if (devPtr != nullptr) {
    (void)aclrtFree(devPtr);
    devPtr = nullptr;
  }
}
```

- [ ] **Step 2: 验证文件已创建**

Run: `wc -l examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`
Expected: 输出约 120 行

---

## Task 8: 编写 ACLBLAS 实现函数

**Files:**
- Modify: `examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`（追加 ACLBLAS 函数）

- [ ] **Step 1: 追加 ACLBLAS 实现函数**

```cpp
static bool RunAclblasGemm(aclrtStream stream, 
                           const std::vector<uint16_t> &hostA, 
                           const std::vector<uint16_t> &hostB, 
                           const std::vector<uint16_t> &hostC,
                           std::vector<uint16_t> &result) {
  std::cout << "[INFO] Running ACLBLAS GEMM..." << std::endl;
  
  void *devA = nullptr;
  void *devB = nullptr;
  void *devC = nullptr;
  void *devAlpha = nullptr;
  void *devBeta = nullptr;
  bool ok = true;

  const size_t bytesA = hostA.size() * sizeof(uint16_t);
  const size_t bytesB = hostB.size() * sizeof(uint16_t);
  const size_t bytesC = hostC.size() * sizeof(uint16_t);
  const uint16_t alpha = FloatToFp16(kAlpha);
  const uint16_t beta = FloatToFp16(kBeta);

  ok = CheckAcl(aclrtMalloc(&devA, bytesA, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devA") &&
       CheckAcl(aclrtMalloc(&devB, bytesB, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devB") &&
       CheckAcl(aclrtMalloc(&devC, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devC") &&
       CheckAcl(aclrtMalloc(&devAlpha, sizeof(uint16_t), ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devAlpha") &&
       CheckAcl(aclrtMalloc(&devBeta, sizeof(uint16_t), ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devBeta");
  if (!ok) {
    goto cleanup;
  }

  ok = CheckAcl(aclrtMemcpy(devA, bytesA, hostA.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devA") &&
       CheckAcl(aclrtMemcpy(devB, bytesB, hostB.data(), bytesB, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devB") &&
       CheckAcl(aclrtMemcpy(devC, bytesC, hostC.data(), bytesC, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devC") &&
       CheckAcl(aclrtMemcpy(devAlpha, sizeof(uint16_t), &alpha, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE),
                "aclrtMemcpy devAlpha") &&
       CheckAcl(aclrtMemcpy(devBeta, sizeof(uint16_t), &beta, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE),
                "aclrtMemcpy devBeta");
  if (!ok) {
    goto cleanup;
  }

  ok = CheckAcl(aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N, kM, kN, kK,
                              devAlpha, devA, -1, ACL_FLOAT16,
                              devB, -1, ACL_FLOAT16,
                              devBeta, devC, -1, ACL_FLOAT16,
                              ACL_COMPUTE_HIGH_PRECISION, stream),
                "aclblasGemmEx");
  if (!ok) {
    goto cleanup;
  }

  ok = CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
  if (!ok) {
    goto cleanup;
  }

  ok = CheckAcl(aclrtMemcpy(result.data(), bytesC, devC, bytesC, ACL_MEMCPY_DEVICE_TO_HOST),
                "aclrtMemcpy result");

cleanup:
  FreeDeviceMem(devA);
  FreeDeviceMem(devB);
  FreeDeviceMem(devC);
  FreeDeviceMem(devAlpha);
  FreeDeviceMem(devBeta);
  return ok;
}
```

**说明**: 使用 `goto cleanup` 模式统一清理资源，避免多个 `return` 分支遗漏清理。

- [ ] **Step 2: 验证文件已追加**

Run: `tail -20 examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`
Expected: 输出包含 `return ok;` 和 `}` 作为函数结尾

---

## Task 9: 编写 ACLOP 实现函数

**Files:**
- Modify: `examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`（追加 ACLOP 函数）

- [ ] **Step 1: 追加 ACLOP 辅助函数（资源清理）**

```cpp
static void DestroyDataBuffer(aclDataBuffer *&buffer) {
  if (buffer != nullptr) {
    (void)aclDestroyDataBuffer(buffer);
    buffer = nullptr;
  }
}

static void DestroyTensorDesc(aclTensorDesc *&desc) {
  if (desc != nullptr) {
    (void)aclDestroyTensorDesc(desc);
    desc = nullptr;
  }
}
```

- [ ] **Step 2: 追加 ACLOP 实现函数**

```cpp
static bool RunAclopGemm(aclrtStream stream, 
                         const std::vector<uint16_t> &hostA, 
                         const std::vector<uint16_t> &hostB, 
                         const std::vector<uint16_t> &hostC,
                         std::vector<uint16_t> &result) {
  std::cout << "[INFO] Running ACLOP GEMM..." << std::endl;
  
  void *devA = nullptr;
  void *devB = nullptr;
  void *devC = nullptr;
  void *devAlpha = nullptr;
  void *devBeta = nullptr;
  aclTensorDesc *descA = nullptr;
  aclTensorDesc *descB = nullptr;
  aclTensorDesc *descC = nullptr;
  aclTensorDesc *descAlpha = nullptr;
  aclTensorDesc *descBeta = nullptr;
  aclDataBuffer *bufA = nullptr;
  aclDataBuffer *bufB = nullptr;
  aclDataBuffer *bufC = nullptr;
  aclDataBuffer *bufAlpha = nullptr;
  aclDataBuffer *bufBeta = nullptr;
  aclopAttr *attr = nullptr;
  bool ok = true;

  const size_t bytesA = hostA.size() * sizeof(uint16_t);
  const size_t bytesB = hostB.size() * sizeof(uint16_t);
  const size_t bytesC = hostC.size() * sizeof(uint16_t);
  const uint16_t alpha = FloatToFp16(kAlpha);
  const uint16_t beta = FloatToFp16(kBeta);

  ok = CheckAcl(aclrtMalloc(&devA, bytesA, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devA") &&
       CheckAcl(aclrtMalloc(&devB, bytesB, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devB") &&
       CheckAcl(aclrtMalloc(&devC, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devC") &&
       CheckAcl(aclrtMalloc(&devAlpha, sizeof(uint16_t), ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devAlpha") &&
       CheckAcl(aclrtMalloc(&devBeta, sizeof(uint16_t), ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devBeta");
  if (!ok) {
    goto cleanup;
  }

  ok = CheckAcl(aclrtMemcpy(devA, bytesA, hostA.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devA") &&
       CheckAcl(aclrtMemcpy(devB, bytesB, hostB.data(), bytesB, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devB") &&
       CheckAcl(aclrtMemcpy(devC, bytesC, hostC.data(), bytesC, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devC") &&
       CheckAcl(aclrtMemcpy(devAlpha, sizeof(uint16_t), &alpha, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE),
                "aclrtMemcpy devAlpha") &&
       CheckAcl(aclrtMemcpy(devBeta, sizeof(uint16_t), &beta, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE),
                "aclrtMemcpy devBeta");
  if (!ok) {
    goto cleanup;
  }

  int64_t shapeA[2] = {kM, kK};
  int64_t shapeB[2] = {kK, kN};
  int64_t shapeC[2] = {kM, kN};
  descA = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeA, ACL_FORMAT_ND);
  descB = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeB, ACL_FORMAT_ND);
  descC = aclCreateTensorDesc(ACL_FLOAT16, 2, shapeC, ACL_FORMAT_ND);
  descAlpha = aclCreateTensorDesc(ACL_FLOAT16, 0, nullptr, ACL_FORMAT_ND);
  descBeta = aclCreateTensorDesc(ACL_FLOAT16, 0, nullptr, ACL_FORMAT_ND);
  if (descA == nullptr || descB == nullptr || descC == nullptr || descAlpha == nullptr || descBeta == nullptr) {
    std::cerr << "[ERROR] create tensor desc failed" << std::endl;
    ok = false;
    goto cleanup;
  }

  bufA = aclCreateDataBuffer(devA, bytesA);
  bufB = aclCreateDataBuffer(devB, bytesB);
  bufC = aclCreateDataBuffer(devC, bytesC);
  bufAlpha = aclCreateDataBuffer(devAlpha, sizeof(uint16_t));
  bufBeta = aclCreateDataBuffer(devBeta, sizeof(uint16_t));
  if (bufA == nullptr || bufB == nullptr || bufC == nullptr || bufAlpha == nullptr || bufBeta == nullptr) {
    std::cerr << "[ERROR] create data buffer failed" << std::endl;
    ok = false;
    goto cleanup;
  }

  attr = aclopCreateAttr();
  if (attr == nullptr) {
    std::cerr << "[ERROR] create aclop attr failed" << std::endl;
    ok = false;
    goto cleanup;
  }
  ok = CheckAcl(aclopSetAttrBool(attr, "transpose_a", false), "aclopSetAttrBool transpose_a") &&
       CheckAcl(aclopSetAttrBool(attr, "transpose_b", false), "aclopSetAttrBool transpose_b");
  if (!ok) {
    goto cleanup;
  }

  aclTensorDesc *inputDescs[5] = {descA, descB, descC, descAlpha, descBeta};
  aclDataBuffer *inputs[5] = {bufA, bufB, bufC, bufAlpha, bufBeta};
  aclTensorDesc *outputDescs[1] = {descC};
  aclDataBuffer *outputs[1] = {bufC};
  ok = CheckAcl(aclopExecuteV2("GEMM", 5, inputDescs, inputs, 1, outputDescs, outputs, attr, stream),
                "aclopExecuteV2 GEMM");
  if (!ok) {
    goto cleanup;
  }

  ok = CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
  if (!ok) {
    goto cleanup;
  }

  ok = CheckAcl(aclrtMemcpy(result.data(), bytesC, devC, bytesC, ACL_MEMCPY_DEVICE_TO_HOST),
                "aclrtMemcpy result");

cleanup:
  if (attr != nullptr) {
    (void)aclopDestroyAttr(attr);
  }
  DestroyDataBuffer(bufA);
  DestroyDataBuffer(bufB);
  DestroyDataBuffer(bufC);
  DestroyDataBuffer(bufAlpha);
  DestroyDataBuffer(bufBeta);
  DestroyTensorDesc(descA);
  DestroyTensorDesc(descB);
  DestroyTensorDesc(descC);
  DestroyTensorDesc(descAlpha);
  DestroyTensorDesc(descBeta);
  FreeDeviceMem(devA);
  FreeDeviceMem(devB);
  FreeDeviceMem(devC);
  FreeDeviceMem(devAlpha);
  FreeDeviceMem(devBeta);
  return ok;
}
```

- [ ] **Step 3: 验证文件已追加**

Run: `wc -l examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`
Expected: 输出约 280 行

---

## Task 10: 编写 ACLNN 实现函数

**Files:**
- Modify: `examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`（追加 ACLNN 函数）

- [ ] **Step 1: 追加 ACLNN 辅助函数（资源清理）**

```cpp
static void DestroyTensor(aclTensor *&tensor) {
  if (tensor != nullptr) {
    (void)aclDestroyTensor(tensor);
    tensor = nullptr;
  }
}

static void DestroyScalar(aclScalar *&scalar) {
  if (scalar != nullptr) {
    (void)aclDestroyScalar(scalar);
    scalar = nullptr;
  }
}

static void DestroyExecutor(aclOpExecutor *&executor) {
  if (executor != nullptr) {
    (void)aclDestroyAclOpExecutor(executor);
    executor = nullptr;
  }
}
```

- [ ] **Step 2: 追加 ACLNN 实现函数**

```cpp
static bool RunAclnnGemm(aclrtStream stream, 
                         const std::vector<uint16_t> &hostA, 
                         const std::vector<uint16_t> &hostB, 
                         const std::vector<uint16_t> &hostC,
                         std::vector<uint16_t> &result) {
  std::cout << "[INFO] Running ACLNN GEMM..." << std::endl;
  
  void *devA = nullptr;
  void *devB = nullptr;
  void *devC = nullptr;
  void *devOut = nullptr;
  void *devMulAlpha = nullptr;
  void *devMulBeta = nullptr;
  void *workspace = nullptr;
  aclTensor *tensorA = nullptr;
  aclTensor *tensorB = nullptr;
  aclTensor *tensorC = nullptr;
  aclTensor *tensorOut = nullptr;
  aclTensor *tensorMulAlpha = nullptr;
  aclTensor *tensorMulBeta = nullptr;
  aclScalar *scalarAlpha = nullptr;
  aclScalar *scalarBeta = nullptr;
  aclScalar *scalarOne = nullptr;
  aclOpExecutor *execMatmul = nullptr;
  aclOpExecutor *execMulsAlpha = nullptr;
  aclOpExecutor *execMulsBeta = nullptr;
  aclOpExecutor *execAdd = nullptr;
  bool ok = true;

  const size_t bytesA = hostA.size() * sizeof(uint16_t);
  const size_t bytesB = hostB.size() * sizeof(uint16_t);
  const size_t bytesC = hostC.size() * sizeof(uint16_t);

  ok = CheckAcl(aclrtMalloc(&devA, bytesA, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devA") &&
       CheckAcl(aclrtMalloc(&devB, bytesB, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devB") &&
       CheckAcl(aclrtMalloc(&devC, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devC") &&
       CheckAcl(aclrtMalloc(&devOut, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devOut") &&
       CheckAcl(aclrtMalloc(&devMulAlpha, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devMulAlpha") &&
       CheckAcl(aclrtMalloc(&devMulBeta, bytesC, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc devMulBeta");
  if (!ok) {
    goto cleanup;
  }

  ok = CheckAcl(aclrtMemcpy(devA, bytesA, hostA.data(), bytesA, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devA") &&
       CheckAcl(aclrtMemcpy(devB, bytesB, hostB.data(), bytesB, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devB") &&
       CheckAcl(aclrtMemcpy(devC, bytesC, hostC.data(), bytesC, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy devC");
  if (!ok) {
    goto cleanup;
  }

  int64_t shapeA[2] = {kM, kK};
  int64_t shapeB[2] = {kK, kN};
  int64_t shapeC[2] = {kM, kN};
  int64_t stride[2] = {64, 1};
  tensorA = aclCreateTensor(shapeA, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeA, 2, devA);
  tensorB = aclCreateTensor(shapeB, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeB, 2, devB);
  tensorC = aclCreateTensor(shapeC, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeC, 2, devC);
  tensorOut = aclCreateTensor(shapeC, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeC, 2, devOut);
  tensorMulAlpha = aclCreateTensor(shapeC, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeC, 2, devMulAlpha);
  tensorMulBeta = aclCreateTensor(shapeC, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, shapeC, 2, devMulBeta);
  if (tensorA == nullptr || tensorB == nullptr || tensorC == nullptr || tensorOut == nullptr ||
      tensorMulAlpha == nullptr || tensorMulBeta == nullptr) {
    std::cerr << "[ERROR] aclCreateTensor failed" << std::endl;
    ok = false;
    goto cleanup;
  }

  float alpha = kAlpha;
  float beta = kBeta;
  float one = kOne;
  scalarAlpha = aclCreateScalar(&alpha, ACL_FLOAT);
  scalarBeta = aclCreateScalar(&beta, ACL_FLOAT);
  scalarOne = aclCreateScalar(&one, ACL_FLOAT);
  if (scalarAlpha == nullptr || scalarBeta == nullptr || scalarOne == nullptr) {
    std::cerr << "[ERROR] aclCreateScalar failed" << std::endl;
    ok = false;
    goto cleanup;
  }

  uint64_t wsMatmul = 0;
  uint64_t wsMulsAlpha = 0;
  uint64_t wsMulsBeta = 0;
  uint64_t wsAdd = 0;
  ok = CheckAclnn(aclnnMatmulGetWorkspaceSize(tensorA, tensorB, tensorOut, 0, &wsMatmul, &execMatmul),
                  "aclnnMatmulGetWorkspaceSize") &&
       CheckAclnn(aclnnMulsGetWorkspaceSize(tensorOut, scalarAlpha, tensorMulAlpha, &wsMulsAlpha, &execMulsAlpha),
                  "aclnnMulsGetWorkspaceSize alpha") &&
       CheckAclnn(aclnnMulsGetWorkspaceSize(tensorC, scalarBeta, tensorMulBeta, &wsMulsBeta, &execMulsBeta),
                  "aclnnMulsGetWorkspaceSize beta") &&
       CheckAclnn(aclnnAddGetWorkspaceSize(tensorMulAlpha, tensorMulBeta, scalarOne, tensorOut, &wsAdd, &execAdd),
                  "aclnnAddGetWorkspaceSize");
  if (!ok) {
    goto cleanup;
  }

  const uint64_t maxWorkspace = std::max(std::max(wsMatmul, wsMulsAlpha), std::max(wsMulsBeta, wsAdd));
  if (maxWorkspace > 0) {
    ok = CheckAcl(aclrtMalloc(&workspace, maxWorkspace, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace");
    if (!ok) {
      goto cleanup;
    }
  }

  ok = CheckAclnn(aclnnMatmul(workspace, wsMatmul, execMatmul, stream), "aclnnMatmul") &&
       CheckAclnn(aclnnMuls(workspace, wsMulsAlpha, execMulsAlpha, stream), "aclnnMuls alpha") &&
       CheckAclnn(aclnnMuls(workspace, wsMulsBeta, execMulsBeta, stream), "aclnnMuls beta") &&
       CheckAclnn(aclnnAdd(workspace, wsAdd, execAdd, stream), "aclnnAdd");
  if (!ok) {
    goto cleanup;
  }

  ok = CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
  if (!ok) {
    goto cleanup;
  }

  ok = CheckAcl(aclrtMemcpy(result.data(), bytesC, devOut, bytesC, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy result");

cleanup:
  DestroyExecutor(execMatmul);
  DestroyExecutor(execMulsAlpha);
  DestroyExecutor(execMulsBeta);
  DestroyExecutor(execAdd);
  DestroyScalar(scalarAlpha);
  DestroyScalar(scalarBeta);
  DestroyScalar(scalarOne);
  DestroyTensor(tensorA);
  DestroyTensor(tensorB);
  DestroyTensor(tensorC);
  DestroyTensor(tensorOut);
  DestroyTensor(tensorMulAlpha);
  DestroyTensor(tensorMulBeta);
  FreeDeviceMem(workspace);
  FreeDeviceMem(devA);
  FreeDeviceMem(devB);
  FreeDeviceMem(devC);
  FreeDeviceMem(devOut);
  FreeDeviceMem(devMulAlpha);
  FreeDeviceMem(devMulBeta);
  return ok;
}
```

- [ ] **Step 3: 验证文件已追加**

Run: `wc -l examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`
Expected: 输出约 420 行

---

## Task 11: 编写精度比较函数

**Files:**
- Modify: `examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`（追加精度比较函数）

- [ ] **Step 1: 追加精度比较函数**

```cpp
static bool CompareResults(const std::vector<uint16_t> &r1, 
                           const std::vector<uint16_t> &r2, 
                           const std::vector<uint16_t> &r3,
                           float &max_error) {
  std::cout << "[INFO] Comparing results..." << std::endl;
  
  max_error = 0.0f;
  for (size_t i = 0; i < r1.size(); ++i) {
    const float v1 = aclFloat16ToFloat(r1[i]);
    const float v2 = aclFloat16ToFloat(r2[i]);
    const float v3 = aclFloat16ToFloat(r3[i]);
    
    const float err12 = std::abs(v1 - v2);
    const float err13 = std::abs(v1 - v3);
    const float err23 = std::abs(v2 - v3);
    
    max_error = std::max(max_error, std::max(err12, std::max(err13, err23)));
  }
  
  return max_error == 0.0f;
}
```

**说明**: 使用 `aclFloat16ToFloat` 将 FP16 转换为 FP32 进行比较，计算三种接口结果之间的最大误差。

- [ ] **Step 2: 验证文件已追加**

Run: `tail -20 examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`
Expected: 输出包含 `return max_error == 0.0f;` 和 `}` 作为函数结尾

---

## Task 12: 编写主函数

**Files:**
- Modify: `examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`（追加主函数）

- [ ] **Step 1: 追加主函数**

```cpp
int main() {
  std::cout << "[INFO] ACL GEMM sample starts" << std::endl;
  
  if (!CompileSingleOpOm()) {
    return 1;
  }

  bool aclInitialized = false;
  bool deviceSet = false;
  aclrtStream stream = nullptr;
  bool ok = true;

  do {
    ok = CheckAcl(aclInit(nullptr), "aclInit");
    if (!ok) {
      break;
    }
    aclInitialized = true;

    ok = CheckAcl(aclrtSetDevice(0), "aclrtSetDevice");
    if (!ok) {
      break;
    }
    deviceSet = true;

    ok = CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");
    if (!ok) {
      break;
    }

    ok = CheckAcl(aclopSetModelDir(kModelDir), "aclopSetModelDir");
    if (!ok) {
      break;
    }

    std::vector<uint16_t> hostA(kM * kK);
    std::vector<uint16_t> hostB(kK * kN);
    std::vector<uint16_t> hostC(kM * kN);
    GenerateInputs(hostA, hostB, hostC);

    std::vector<uint16_t> resultAclblas(kM * kN);
    std::vector<uint16_t> resultAclop(kM * kN);
    std::vector<uint16_t> resultAclnn(kM * kN);

    ok = RunAclblasGemm(stream, hostA, hostB, hostC, resultAclblas);
    if (!ok) {
      std::cerr << "[ERROR] ACLBLAS GEMM failed" << std::endl;
      break;
    }

    ok = RunAclopGemm(stream, hostA, hostB, hostC, resultAclop);
    if (!ok) {
      std::cerr << "[ERROR] ACLOP GEMM failed" << std::endl;
      break;
    }

    ok = RunAclnnGemm(stream, hostA, hostB, hostC, resultAclnn);
    if (!ok) {
      std::cerr << "[ERROR] ACLNN GEMM failed" << std::endl;
      break;
    }

    float max_error = 0.0f;
    ok = CompareResults(resultAclblas, resultAclop, resultAclnn, max_error);
    std::cout << "max_error: " << max_error << std::endl;
    std::cout << (ok ? "[INFO] VERIFICATION PASSED" : "[ERROR] VERIFICATION FAILED") << std::endl;
  } while (0);

  if (stream != nullptr) {
    (void)aclrtDestroyStream(stream);
  }
  if (deviceSet) {
    (void)aclrtResetDevice(0);
  }
  if (aclInitialized) {
    (void)aclFinalize();
  }

  std::cout << (ok ? "[INFO] SAMPLE PASSED" : "[ERROR] SAMPLE FAILED") << std::endl;
  return ok ? 0 : 1;
}
```

- [ ] **Step 2: 验证文件完整性**

Run: `wc -l examples/acl/4_sample_acl_gemm/src/sample_acl_gemm.cpp`
Expected: 输出约 500-550 行

---

## Task 13: 编写 README.md

**Files:**
- Create: `examples/acl/4_sample_acl_gemm/README.md`

- [ ] **Step 1: 编写 README.md**

```markdown
# ACL GEMM 样例使用指导

## 功能描述

该样例对比演示三种 ACL 接口执行 GEMM 计算：
- **aclblasGemmEx**（已废弃）：通过已废弃的 ACLBLAS 接口执行 GEMM
- **aclopExecuteV2("GEMM")**（已废弃）：通过已废弃的 ACLOP 接口直接调用 GEMM 算子
- **aclnnMatmul + aclnnMuls + aclnnAdd**（推荐）：通过 ACLNN 组合完成 GEMM 计算

样例使用相同输入数据，依次执行三种接口，自动比较精度并打印 `max_error`。

## 接口废弃说明

| 接口类型       | 状态     | 说明                                         |
|---------------|---------|----------------------------------------------|
| ACLBLAS       | 已废弃   | `aclblasGemmEx` 等接口已废弃，不建议新开发使用 |
| ACLOP         | 已废弃   | `aclopExecuteV2` 等接口已废弃，不建议新开发使用 |
| ACLNN         | 推荐     | 新开发场景应优先使用 ACLNN 接口               |

## 目录结构

```text
├── scripts
│   ├── build.sh                        // sample 编译脚本
│   ├── run.sh                          // sample 运行脚本
├── src
│   ├── CMakeLists.txt                  // 编译配置脚本
│   ├── sample_acl_gemm.cpp             // ACL GEMM 样例实现文件
├── CMakeLists.txt                      // 编译脚本，调用 src 目录下的 CMakeLists 文件
```

## 环境准备

- 通过安装指导 [环境准备](../../../docs/build.md#2-安装软件包) 正确安装 `toolkit` 和 `ops` 包。
- 设置环境变量（假设包安装在 `/usr/local/Ascend/`）：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

- `SOC_VERSION` 为可选环境变量，未设置时默认使用 `Ascend910B3`。如需指定芯片版本，可执行：

```bash
export SOC_VERSION=Ascend910B3
```

## 构建运行

1. 进入样例脚本目录：

```bash
cd examples/acl/4_sample_acl_gemm/scripts
```

2. 编译程序：

```bash
bash build.sh
```

3. 运行程序：

```bash
bash run.sh
```

## 预期输出

执行成功后，屏幕输出包含如下关键日志：

```text
[INFO] ACL GEMM sample starts
[INFO] Running ACLBLAS GEMM...
[INFO] Running ACLOP GEMM...
[INFO] Running ACLNN GEMM...
[INFO] Comparing results...
max_error: 0
[INFO] VERIFICATION PASSED
[INFO] SAMPLE PASSED
```
```

- [ ] **Step 2: 验证文件已创建**

Run: `wc -l examples/acl/4_sample_acl_gemm/README.md`
Expected: 输出约 60-70 行

---

## Task 14: 更新 examples/acl/README.md

**Files:**
- Modify: `examples/acl/README.md`

- [ ] **Step 1: 更新 README.md**

原内容：
```markdown
## ES构图样例

本目录提供了ACL接口相关的各种样例，包括：

| 样例                                                      | 样例链接                                                          |
| --------------------------------------------------------- | ------------------------------------------------------------     |
| Resnet50图像识别样例                                       | [Resnet50](1_sample_resnet50_imagenet_classification/README.md)  |
| Resnet50图像识别dynamic batch样例                          | [Resnet50 dynamic batch](2_sample_resnet50_imagenet_classification_dynamic_batch/README.md) |
| Qwen LLM样例                                              | [Qwen LLM](3_sample_qwen_llm/README.md) |
```

修改为：
```markdown
## ES构图样例

本目录提供了ACL接口相关的各种样例，包括：

| 样例                                                      | 样例链接                                                          |
| --------------------------------------------------------- | ------------------------------------------------------------     |
| Resnet50图像识别样例                                       | [Resnet50](1_sample_resnet50_imagenet_classification/README.md)  |
| Resnet50图像识别dynamic batch样例                          | [Resnet50 dynamic batch](2_sample_resnet50_imagenet_classification_dynamic_batch/README.md) |
| Qwen LLM样例                                              | [Qwen LLM](3_sample_qwen_llm/README.md)                          |
| ACL GEMM样例                                              | [ACL GEMM](4_sample_acl_gemm/README.md)                          |
```

- [ ] **Step 2: 验证文件已更新**

Run: `grep "ACL GEMM" examples/acl/README.md`
Expected: 输出包含 `| ACL GEMM样例 | [ACL GEMM](4_sample_acl_gemm/README.md) |`

---

## Task 15: 编译验证（可选，需设备环境）

**Files:**
- Test: `examples/acl/4_sample_acl_gemm/scripts/build.sh`

**说明**: 此任务需要设备环境和 CANN toolkit 已安装，如环境未准备好可跳过。

- [ ] **Step 1: 进入脚本目录**

```bash
cd examples/acl/4_sample_acl_gemm/scripts
```

- [ ] **Step 2: 编译程序**

Run: `bash build.sh`
Expected: 输出包含 `[INFO] Sample preparation is complete`

- [ ] **Step 3: 验证可执行文件已生成**

Run: `ls -l examples/acl/4_sample_acl_gemm/out/main`
Expected: 输出显示可执行文件存在

---

## Task 16: 提交代码

**Files:**
- Commit: 所有新建和修改的文件

- [ ] **Step 1: 添加所有文件**

```bash
git add examples/acl/4_sample_acl_gemm/ examples/acl/README.md
```

- [ ] **Step 2: 提交代码**

```bash
git commit -m "refactor: 整合 ACL GEMM 示例，对比演示三种接口并自动比较精度

- 删除原有三个独立 GEMM 示例目录
- 创建整合后的 4_sample_acl_gemm 示例
- 三种接口封装为独立函数，在同一运行上下文中演示
- 自动比较精度并打印 max_error
- README 文档明确标注接口废弃状态和推荐路径"
```

- [ ] **Step 3: 验证提交**

Run: `git log --oneline -1`
Expected: 输出显示最新提交信息为上述 commit message

---

## Self-Review Checklist

1. **Spec coverage**: 
   - ✅ Task 1-2 实现目录整合（功能需求1）
   - ✅ Task 7-12 实现代码整合（功能需求2）
   - ✅ Task 13-14 实现 README 文档（功能需求3）
   - ✅ Task 15 实现编译验证（验收标准）
   - ✅ Task 16 实现代码提交（验收标准）

2. **Placeholder scan**: 
   - ✅ 无 TBD/TODO
   - ✅ 所有代码步骤包含完整代码块
   - ✅ 所有命令步骤包含完整命令
   - ✅ 无"类似 Task N"引用

3. **Type consistency**: 
   - ✅ 函数签名一致（RunXxxGemm 函数参数和返回值类型一致）
   - ✅ 辅助函数签名一致（FreeDeviceMem、DestroyDataBuffer 等）