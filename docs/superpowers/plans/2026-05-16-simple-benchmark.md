# ACLBLAS vs ACLNN 极简性能对比测试实现计划

&gt; **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 创建一个独立的简单测试工具，对比 aclblasGemmEx vs aclnnGemm，以及 aclblasGemvEx vs aclnnAddmv 的性能和精度。

**架构：** 单文件 C++ 程序，使用 CMake 构建，调用 ACL 和 aclnn 接口。aclblas 需要通过 ATC 编译 OM 模型并调用 aclopSetModelDir 加载。

**技术栈：** C++11、ACL、aclnn、CMake、ATC

---

## 文件结构

| 文件 | 职责 |
|------|------|
| `simple_benchmark/CMakeLists.txt` | CMake 构建配置 |
| `simple_benchmark/acl_ops.json` | 算子定义，用于 ATC 编译 |
| `simple_benchmark/compile_om.sh` | 编译 OM 的脚本 |
| `simple_benchmark/main.cpp` | 主程序，包含所有测试代码 |

---

## 任务 1：创建目录和基础文件

**文件：**
- 创建：`simple_benchmark/CMakeLists.txt`
- 创建：`simple_benchmark/acl_ops.json`
- 创建：`simple_benchmark/compile_om.sh`

- [ ] **步骤 1：创建目录**

```bash
mkdir -p /mnt/workspace/gitCode/lihuachao/ge_9079/simple_benchmark
```

- [ ] **步骤 2：编写 CMakeLists.txt**

```cmake
cmake_minimum_required(VERSION 3.10)
project(simple_benchmark)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 请根据实际 CANN 安装路径修改
# 常见路径: /usr/local/Ascend/ascend-toolkit/latest、/usr/local/Ascend/nnrt/latest
set(CANN_PATH "/usr/local/Ascend/ascend-toolkit/latest")

include_directories(
    ${CANN_PATH}/include
)

link_directories(
    ${CANN_PATH}/lib64
)

add_executable(simple_benchmark main.cpp)

target_link_libraries(simple_benchmark
    aclnn
    acl_runtime
    ascendcl
    dl
    pthread
)
```

- [ ] **步骤 3：编写 acl_ops.json - 算子定义**

```json
[
  {
    "op": "GEMM",
    "input_desc": [
      { "format": "nd", "shape": [512, 512], "type": "float16" },
      { "format": "nd", "shape": [512, 512], "type": "float16" },
      { "format": "nd", "shape": [512, 512], "type": "float16" },
      { "format": "nd", "shape": [], "type": "float16" },
      { "format": "nd", "shape": [], "type": "float16" }
    ],
    "output_desc": [
      { "format": "nd", "shape": [512, 512], "type": "float16" }
    ],
    "attr": [
      { "name": "transpose_a", "type": "bool", "value": false },
      { "name": "transpose_b", "type": "bool", "value": false }
    ]
  },
  {
    "op": "GEMV",
    "input_desc": [
      { "format": "nd", "shape": [512, 512], "type": "float16" },
      { "format": "nd", "shape": [512], "type": "float16" },
      { "format": "nd", "shape": [512], "type": "float16" },
      { "format": "nd", "shape": [], "type": "float16" },
      { "format": "nd", "shape": [], "type": "float16" }
    ],
    "output_desc": [
      { "format": "nd", "shape": [512], "type": "float16" }
    ],
    "attr": [
      { "name": "transpose", "type": "bool", "value": false }
    ]
  }
]
```

- [ ] **步骤 4：编写 compile_om.sh - 编译脚本**

```bash
#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" &amp;&amp; pwd)"
JSON_PATH="${SCRIPT_DIR}/acl_ops.json"
OUT_DIR="${SCRIPT_DIR}/om_output"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

cd "$OUT_DIR"

# 请根据实际芯片型号修改 soc_version
# 可选: Ascend910B3、Ascend910B、Ascend310P3 等
SOC_VERSION="Ascend910B3"

echo "Compiling OM models with SOC_VERSION: ${SOC_VERSION}"
atc --singleop="$JSON_PATH" --soc_version="${SOC_VERSION}" --output=op_models

echo "OM models compiled at: ${OUT_DIR}/op_models"
```

- [ ] **步骤 5：给脚本执行权限并 Commit**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/simple_benchmark
chmod +x compile_om.sh

cd ..
git add simple_benchmark/CMakeLists.txt
git add simple_benchmark/acl_ops.json
git add simple_benchmark/compile_om.sh
git commit -m "feat: add simple_benchmark build files and operator definitions"
```

---

## 任务 2：创建 main.cpp 基础结构和 ACL 初始化

**文件：**
- 创建：`simple_benchmark/main.cpp`

- [ ] **步骤 1：编写 main.cpp 基础结构**

```cpp
#include &lt;iostream&gt;
#include &lt;vector&gt;
#include &lt;cmath&gt;
#include &lt;cstdlib&gt;
#include &lt;cstring&gt;
#include &lt;string&gt;

#include "acl/acl.h"
#include "acl/ops/acl_cblas.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_gemm.h"
#include "aclnnop/aclnn_addmv.h"

// 全局变量
aclrtStream g_stream = nullptr;

// 辅助函数：FP16 随机数生成（转换为 uint16_t 存储）
static uint16_t RandomFp16() {
    float f = static_cast&lt;float&gt;(rand()) / RAND_MAX * 2.0f - 1.0f;  // [-1, 1]
    return aclFloatToFloat16(f);
}

// 辅助函数：计算两个 FP16 数组的最大绝对误差
static float CheckPrecision(const uint16_t* a, const uint16_t* b, int count) {
    float maxErr = 0.0f;
    for (int i = 0; i &lt; count; i++) {
        float fa = aclFloat16ToFloat(a[i]);
        float fb = aclFloat16ToFloat(b[i]);
        float err = fabs(fa - fb);
        if (err &gt; maxErr) {
            maxErr = err;
        }
    }
    return maxErr;
}

// ACL 初始化
static bool InitializeAcl(const char* omModelPath) {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::cerr &lt;&lt; "[ERROR] aclInit failed, ret=" &lt;&lt; ret &lt;&lt; std::endl;
        return false;
    }

    int deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        std::cerr &lt;&lt; "[ERROR] aclrtSetDevice failed, ret=" &lt;&lt; ret &lt;&lt; std::endl;
        aclFinalize();
        return false;
    }

    ret = aclrtCreateStream(&amp;g_stream);
    if (ret != ACL_SUCCESS) {
        std::cerr &lt;&lt; "[ERROR] aclrtCreateStream failed, ret=" &lt;&lt; ret &lt;&lt; std::endl;
        aclrtResetDevice(deviceId);
        aclFinalize();
        return false;
    }

    // 初始化 ACLNN 框架
    aclnnStatus nnRet = aclnnInit(nullptr);
    if (nnRet != OK) {
        std::cerr &lt;&lt; "[ERROR] aclnnInit failed, ret=" &lt;&lt; nnRet &lt;&lt; std::endl;
        aclrtDestroyStream(g_stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return false;
    }
    std::cout &lt;&lt; "[INFO] ACLNN initialized" &lt;&lt; std::endl;

    // 加载 ACLBLAS OM 模型目录
    if (omModelPath != nullptr &amp;&amp; strlen(omModelPath) &gt; 0) {
        ret = aclopSetModelDir(omModelPath);
        if (ret != ACL_SUCCESS) {
            std::cerr &lt;&lt; "[ERROR] aclopSetModelDir failed, path=" &lt;&lt; omModelPath
                      &lt;&lt; ", ret=" &lt;&lt; ret &lt;&lt; std::endl;
            std::cerr &lt;&lt; "[WARN] ACLBLAS may not work without OM models" &lt;&lt; std::endl;
        } else {
            std::cout &lt;&lt; "[INFO] ACLBLAS OM models loaded from: " &lt;&lt; omModelPath &lt;&lt; std::endl;
        }
    }

    std::cout &lt;&lt; "[INFO] ACL initialized successfully" &lt;&lt; std::endl;
    return true;
}

// ACL 清理
static void CleanupAcl() {
    if (g_stream) {
        aclrtDestroyStream(g_stream);
        g_stream = nullptr;
    }
    aclnnFinalize();
    aclrtResetDevice(0);
    aclFinalize();
}

int main(int argc, char** argv) {
    std::string omPath = "om_output/op_models";
    if (argc &gt; 1) {
        omPath = argv[1];
    }

    std::cout &lt;&lt; "=== ACLBLAS vs ACLNN 性能对比 ===" &lt;&lt; std::endl &lt;&lt; std::endl;

    if (!InitializeAcl(omPath.c_str())) {
        return 1;
    }

    // TODO: 执行 GEMM 测试
    // TODO: 执行 GEMV 测试

    CleanupAcl();
    std::cout &lt;&lt; "[INFO] All done" &lt;&lt; std::endl;
    return 0;
}
```

- [ ] **步骤 2：编译验证基础结构**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/simple_benchmark
mkdir -p build &amp;&amp; cd build
cmake ..
make
```

预期：编译成功，生成 simple_benchmark 可执行文件

- [ ] **步骤 3：Commit**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
git add simple_benchmark/main.cpp
git commit -m "feat: add simple_benchmark main.cpp base structure with ACL init"
```

---

## 任务 3：实现 GEMM 测试 - aclblasGemmEx 部分

**文件：**
- 修改：`simple_benchmark/main.cpp`

- [ ] **步骤 1：添加 GEMM 测试函数声明**

在 `#include` 之后、全局变量之前添加：

```cpp
// GEMM 测试：返回 aclblas 平均耗时(ms)，并输出结果到 outputC1
static bool RunGemmAclblas(int m, int n, int k,
                           const uint16_t* hostA, const uint16_t* hostB, const uint16_t* hostC,
                           uint16_t* outputC1, float&amp; avgMs);
```

- [ ] **步骤 2：添加 GEMM 测试函数实现**

在 `CheckPrecision` 之后、`InitializeAcl` 之前添加：

```cpp
static bool RunGemmAclblas(int m, int n, int k,
                           const uint16_t* hostA, const uint16_t* hostB, const uint16_t* hostC,
                           uint16_t* outputC1, float&amp; avgMs) {
    void* devA = nullptr;
    void* devB = nullptr;
    void* devC = nullptr;
    void* devAlpha = nullptr;
    void* devBeta = nullptr;

    size_t sizeA = m * k * sizeof(uint16_t);
    size_t sizeB = k * n * sizeof(uint16_t);
    size_t sizeC = m * n * sizeof(uint16_t);

    if (aclrtMalloc(&amp;devA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devAlpha, sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devBeta, sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr &lt;&lt; "    [ERROR] aclrtMalloc failed" &lt;&lt; std::endl;
        if (devA) aclrtFree(devA);
        if (devB) aclrtFree(devB);
        if (devC) aclrtFree(devC);
        if (devAlpha) aclrtFree(devAlpha);
        if (devBeta) aclrtFree(devBeta);
        return false;
    }

    uint16_t alphaFp16 = aclFloatToFloat16(1.0f);
    uint16_t betaFp16 = aclFloatToFloat16(1.0f);

    aclrtMemcpy(devA, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devB, sizeB, hostB, sizeB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devC, sizeC, hostC, sizeC, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devAlpha, sizeof(uint16_t), &amp;alphaFp16, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devBeta, sizeof(uint16_t), &amp;betaFp16, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);

    for (int i = 0; i &lt; 10; i++) {
        aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                      m, n, k,
                      devAlpha, devA, -1, ACL_FLOAT16,
                      devB, -1, ACL_FLOAT16,
                      devBeta, devC, -1, ACL_FLOAT16,
                      ACL_COMPUTE_HIGH_PRECISION, g_stream);
    }
    aclrtSynchronizeStream(g_stream);

    aclrtEvent startEvent, endEvent;
    aclrtEventCreate(&amp;startEvent);
    aclrtEventCreate(&amp;endEvent);

    aclrtEventRecord(startEvent, g_stream);
    for (int i = 0; i &lt; 100; i++) {
        aclblasGemmEx(ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
                      m, n, k,
                      devAlpha, devA, -1, ACL_FLOAT16,
                      devB, -1, ACL_FLOAT16,
                      devBeta, devC, -1, ACL_FLOAT16,
                      ACL_COMPUTE_HIGH_PRECISION, g_stream);
    }
    aclrtEventRecord(endEvent, g_stream);
    aclrtEventSynchronize(endEvent);

    float elapsedMs = 0.0f;
    aclrtEventElapsedTime(&amp;elapsedMs, startEvent, endEvent);
    avgMs = elapsedMs / 100.0f;

    aclrtEventDestroy(startEvent);
    aclrtEventDestroy(endEvent);

    aclrtMemcpy(outputC1, sizeC, devC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtSynchronizeStream(g_stream);

    aclrtFree(devA);
    aclrtFree(devB);
    aclrtFree(devC);
    aclrtFree(devAlpha);
    aclrtFree(devBeta);

    return true;
}
```

- [ ] **步骤 3：在 main() 中添加 GEMM 测试占位调用**

在 `main()` 中的 TODO 位置添加：

```cpp
    {
        std::cout &lt;&lt; "--- 测试 1: GEMM (FP16, 512x512x512, N,N, alpha=1.0, beta=1.0) ---" &lt;&lt; std::endl;

        int m = 512, n = 512, k = 512;

        std::vector&lt;uint16_t&gt; hostA(m * k);
        std::vector&lt;uint16_t&gt; hostB(k * n);
        std::vector&lt;uint16_t&gt; hostC(m * n);
        std::vector&lt;uint16_t&gt; hostC1(m * n);
        std::vector&lt;uint16_t&gt; hostC2(m * n);

        srand(12345);
        for (size_t i = 0; i &lt; hostA.size(); i++) hostA[i] = RandomFp16();
        for (size_t i = 0; i &lt; hostB.size(); i++) hostB[i] = RandomFp16();
        for (size_t i = 0; i &lt; hostC.size(); i++) hostC[i] = RandomFp16();

        float aclblasMs = 0.0f;
        float aclnnMs = 0.0f;

        bool ok1 = RunGemmAclblas(m, n, k, hostA.data(), hostB.data(), hostC.data(), hostC1.data(), aclblasMs);
        std::cout &lt;&lt; "aclblasGemmEx: 平均 " &lt;&lt; aclblasMs &lt;&lt; " ms" &lt;&lt; std::endl;

        // TODO: 实现 aclnn 部分
        std::cout &lt;&lt; "aclnnGemm:     (待实现)" &lt;&lt; std::endl;
        std::cout &lt;&lt; std::endl;
    }
```

- [ ] **步骤 4：编译验证**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/simple_benchmark/build
make
```

预期：编译成功

- [ ] **步骤 5：Commit**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
git add simple_benchmark/main.cpp
git commit -m "feat: add aclblasGemmEx test function"
```

---

## 任务 4：实现 GEMM 测试 - aclnnGemm 部分

**文件：**
- 修改：`simple_benchmark/main.cpp`

- [ ] **步骤 1：添加 aclnn GEMM 辅助函数 - 创建 2D tensor**

在 `RunGemmAclblas` 之前添加：

```cpp
static aclTensor* Create2DFp16Tensor(int64_t dim0, int64_t dim1, void* dataPtr) {
    int64_t shape[2] = {dim0, dim1};
    int64_t strides[2] = {dim1, 1};

    return aclCreateTensor(shape, 2, ACL_FLOAT16, strides, 0,
                           ACL_FORMAT_ND, shape, 2, dataPtr);
}
```

- [ ] **步骤 2：添加 RunGemmAclnn 函数声明**

在 `RunGemmAclblas` 声明之后添加：

```cpp
static bool RunGemmAclnn(int m, int n, int k,
                         const uint16_t* hostA, const uint16_t* hostB, const uint16_t* hostC,
                         uint16_t* outputC2, float&amp; avgMs);
```

- [ ] **步骤 3：添加 RunGemmAclnn 函数实现**

在 `RunGemmAclblas` 之后添加：

```cpp
static bool RunGemmAclnn(int m, int n, int k,
                         const uint16_t* hostA, const uint16_t* hostB, const uint16_t* hostC,
                         uint16_t* outputC2, float&amp; avgMs) {
    void* devA = nullptr;
    void* devB = nullptr;
    void* devC = nullptr;
    void* workspace = nullptr;

    size_t sizeA = m * k * sizeof(uint16_t);
    size_t sizeB = k * n * sizeof(uint16_t);
    size_t sizeC = m * n * sizeof(uint16_t);

    if (aclrtMalloc(&amp;devA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devB, sizeB, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devC, sizeC, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr &lt;&lt; "    [ERROR] aclrtMalloc failed" &lt;&lt; std::endl;
        if (devA) aclrtFree(devA);
        if (devB) aclrtFree(devB);
        if (devC) aclrtFree(devC);
        return false;
    }

    aclrtMemcpy(devA, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devB, sizeB, hostB, sizeB, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devC, sizeC, hostC, sizeC, ACL_MEMCPY_HOST_TO_DEVICE);

    aclTensor* tensorA = Create2DFp16Tensor(m, k, devA);
    aclTensor* tensorB = Create2DFp16Tensor(k, n, devB);
    aclTensor* tensorC = Create2DFp16Tensor(m, n, devC);
    aclTensor* tensorOut = Create2DFp16Tensor(m, n, devC);

    float alpha = 1.0f;
    float beta = 1.0f;
    int64_t transA = 0;
    int64_t transB = 0;
    int64_t cubeMathType = -1;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclnnRet = aclnnGemmGetWorkspaceSize(tensorA, tensorB, tensorC,
                                                     alpha, beta, transA, transB, tensorOut,
                                                     cubeMathType, &amp;workspaceSize, &amp;executor);
    if (aclnnRet != OK) {
        std::cerr &lt;&lt; "    [ERROR] aclnnGemmGetWorkspaceSize failed, ret=" &lt;&lt; aclnnRet &lt;&lt; std::endl;
        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorB);
        aclDestroyTensor(tensorC);
        aclDestroyTensor(tensorOut);
        aclrtFree(devA);
        aclrtFree(devB);
        aclrtFree(devC);
        return false;
    }

    if (workspaceSize &gt; 0) {
        if (aclrtMalloc(&amp;workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            std::cerr &lt;&lt; "    [ERROR] aclrtMalloc for workspace failed" &lt;&lt; std::endl;
            aclDestroyTensor(tensorA);
            aclDestroyTensor(tensorB);
            aclDestroyTensor(tensorC);
            aclDestroyTensor(tensorOut);
            aclrtFree(devA);
            aclrtFree(devB);
            aclrtFree(devC);
            return false;
        }
    }

    for (int i = 0; i &lt; 10; i++) {
        aclnnGemm(workspace, workspaceSize, executor, g_stream);
    }
    aclrtSynchronizeStream(g_stream);

    aclrtEvent startEvent, endEvent;
    aclrtEventCreate(&amp;startEvent);
    aclrtEventCreate(&amp;endEvent);

    aclrtEventRecord(startEvent, g_stream);
    for (int i = 0; i &lt; 100; i++) {
        aclnnGemm(workspace, workspaceSize, executor, g_stream);
    }
    aclrtEventRecord(endEvent, g_stream);
    aclrtEventSynchronize(endEvent);

    float elapsedMs = 0.0f;
    aclrtEventElapsedTime(&amp;elapsedMs, startEvent, endEvent);
    avgMs = elapsedMs / 100.0f;

    aclrtEventDestroy(startEvent);
    aclrtEventDestroy(endEvent);

    aclrtMemcpy(outputC2, sizeC, devC, sizeC, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtSynchronizeStream(g_stream);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorB);
    aclDestroyTensor(tensorC);
    aclDestroyTensor(tensorOut);
    aclrtFree(devA);
    aclrtFree(devB);
    aclrtFree(devC);

    return true;
}
```

- [ ] **步骤 4：在 main() 的 GEMM 测试部分调用 RunGemmAclnn 并添加精度检查**

替换 GEMM 测试部分的 TODO：

```cpp
        bool ok2 = RunGemmAclnn(m, n, k, hostA.data(), hostB.data(), hostC.data(), hostC2.data(), aclnnMs);
        std::cout &lt;&lt; "aclnnGemm:     平均 " &lt;&lt; aclnnMs &lt;&lt; " ms" &lt;&lt; std::endl;

        if (ok1 &amp;&amp; ok2) {
            float ratio = aclnnMs / aclblasMs;
            std::cout &lt;&lt; "性能比 (aclnn/aclblas): " &lt;&lt; ratio &lt;&lt; std::endl;

            float maxErr = CheckPrecision(hostC1.data(), hostC2.data(), m * n);
            bool precisionOk = (maxErr &lt; 1e-3f);
            std::cout &lt;&lt; "精度检查: " &lt;&lt; (precisionOk ? "通过" : "失败")
                      &lt;&lt; " (最大误差: " &lt;&lt; maxErr &lt;&lt; ")" &lt;&lt; std::endl;
        }
        std::cout &lt;&lt; std::endl;
```

- [ ] **步骤 5：编译验证**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/simple_benchmark/build
make
```

预期：编译成功

- [ ] **步骤 6：Commit**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
git add simple_benchmark/main.cpp
git commit -m "feat: add aclnnGemm test and precision check for GEMM"
```

---

## 任务 5：实现 GEMV 测试

**文件：**
- 修改：`simple_benchmark/main.cpp`

- [ ] **步骤 1：添加 GEMV 测试函数声明**

在 GEMM 函数声明之后添加：

```cpp
// GEMV 测试
static bool RunGemvAclblas(int m, int n,
                           const uint16_t* hostA, const uint16_t* hostX, const uint16_t* hostY,
                           uint16_t* outputY1, float&amp; avgMs);
static bool RunGemvAclnn(int m, int n,
                         const uint16_t* hostA, const uint16_t* hostX, const uint16_t* hostY,
                         uint16_t* outputY2, float&amp; avgMs);
```

- [ ] **步骤 2：添加 Create1DFp16Tensor 辅助函数**

在 `Create2DFp16Tensor` 之后添加：

```cpp
static aclTensor* Create1DFp16Tensor(int64_t dim0, void* dataPtr) {
    int64_t shape[1] = {dim0};
    int64_t strides[1] = {1};

    return aclCreateTensor(shape, 1, ACL_FLOAT16, strides, 0,
                           ACL_FORMAT_ND, shape, 1, dataPtr);
}
```

- [ ] **步骤 3：添加 RunGemvAclblas 函数实现**

在 `RunGemmAclnn` 之后添加：

```cpp
static bool RunGemvAclblas(int m, int n,
                           const uint16_t* hostA, const uint16_t* hostX, const uint16_t* hostY,
                           uint16_t* outputY1, float&amp; avgMs) {
    void* devA = nullptr;
    void* devX = nullptr;
    void* devY = nullptr;
    void* devAlpha = nullptr;
    void* devBeta = nullptr;

    size_t sizeA = m * n * sizeof(uint16_t);
    size_t sizeX = n * sizeof(uint16_t);
    size_t sizeY = m * sizeof(uint16_t);

    if (aclrtMalloc(&amp;devA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devX, sizeX, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devY, sizeY, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devAlpha, sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devBeta, sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr &lt;&lt; "    [ERROR] aclrtMalloc failed" &lt;&lt; std::endl;
        if (devA) aclrtFree(devA);
        if (devX) aclrtFree(devX);
        if (devY) aclrtFree(devY);
        if (devAlpha) aclrtFree(devAlpha);
        if (devBeta) aclrtFree(devBeta);
        return false;
    }

    uint16_t alphaFp16 = aclFloatToFloat16(1.0f);
    uint16_t betaFp16 = aclFloatToFloat16(1.0f);

    aclrtMemcpy(devA, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devX, sizeX, hostX, sizeX, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devY, sizeY, hostY, sizeY, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devAlpha, sizeof(uint16_t), &amp;alphaFp16, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devBeta, sizeof(uint16_t), &amp;betaFp16, sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE);

    for (int i = 0; i &lt; 10; i++) {
        aclblasGemvEx(ACL_TRANS_N, m, n,
                      devAlpha, devA, -1, ACL_FLOAT16,
                      devX, -1, ACL_FLOAT16,
                      devBeta, devY, -1, ACL_FLOAT16,
                      ACL_COMPUTE_HIGH_PRECISION, g_stream);
    }
    aclrtSynchronizeStream(g_stream);

    aclrtEvent startEvent, endEvent;
    aclrtEventCreate(&amp;startEvent);
    aclrtEventCreate(&amp;endEvent);

    aclrtEventRecord(startEvent, g_stream);
    for (int i = 0; i &lt; 100; i++) {
        aclblasGemvEx(ACL_TRANS_N, m, n,
                      devAlpha, devA, -1, ACL_FLOAT16,
                      devX, -1, ACL_FLOAT16,
                      devBeta, devY, -1, ACL_FLOAT16,
                      ACL_COMPUTE_HIGH_PRECISION, g_stream);
    }
    aclrtEventRecord(endEvent, g_stream);
    aclrtEventSynchronize(endEvent);

    float elapsedMs = 0.0f;
    aclrtEventElapsedTime(&amp;elapsedMs, startEvent, endEvent);
    avgMs = elapsedMs / 100.0f;

    aclrtEventDestroy(startEvent);
    aclrtEventDestroy(endEvent);

    aclrtMemcpy(outputY1, sizeY, devY, sizeY, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtSynchronizeStream(g_stream);

    aclrtFree(devA);
    aclrtFree(devX);
    aclrtFree(devY);
    aclrtFree(devAlpha);
    aclrtFree(devBeta);

    return true;
}
```

- [ ] **步骤 4：添加 RunGemvAclnn 函数实现**

在 `RunGemvAclblas` 之后添加：

```cpp
static bool RunGemvAclnn(int m, int n,
                         const uint16_t* hostA, const uint16_t* hostX, const uint16_t* hostY,
                         uint16_t* outputY2, float&amp; avgMs) {
    void* devA = nullptr;
    void* devX = nullptr;
    void* devY = nullptr;
    void* workspace = nullptr;

    size_t sizeA = m * n * sizeof(uint16_t);
    size_t sizeX = n * sizeof(uint16_t);
    size_t sizeY = m * sizeof(uint16_t);

    if (aclrtMalloc(&amp;devA, sizeA, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devX, sizeX, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(&amp;devY, sizeY, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::cerr &lt;&lt; "    [ERROR] aclrtMalloc failed" &lt;&lt; std::endl;
        if (devA) aclrtFree(devA);
        if (devX) aclrtFree(devX);
        if (devY) aclrtFree(devY);
        return false;
    }

    aclrtMemcpy(devA, sizeA, hostA, sizeA, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devX, sizeX, hostX, sizeX, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(devY, sizeY, hostY, sizeY, ACL_MEMCPY_HOST_TO_DEVICE);

    aclTensor* tensorA = Create2DFp16Tensor(m, n, devA);
    aclTensor* tensorX = Create1DFp16Tensor(n, devX);
    aclTensor* tensorY = Create1DFp16Tensor(m, devY);
    aclTensor* tensorOut = Create1DFp16Tensor(m, devY);

    float alpha = 1.0f;
    float beta = 1.0f;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclnnRet = aclnnAddmvGetWorkspaceSize(tensorA, tensorX, tensorY,
                                                     alpha, beta, tensorOut,
                                                     &amp;workspaceSize, &amp;executor);
    if (aclnnRet != OK) {
        std::cerr &lt;&lt; "    [ERROR] aclnnAddmvGetWorkspaceSize failed, ret=" &lt;&lt; aclnnRet &lt;&lt; std::endl;
        aclDestroyTensor(tensorA);
        aclDestroyTensor(tensorX);
        aclDestroyTensor(tensorY);
        aclDestroyTensor(tensorOut);
        aclrtFree(devA);
        aclrtFree(devX);
        aclrtFree(devY);
        return false;
    }

    if (workspaceSize &gt; 0) {
        if (aclrtMalloc(&amp;workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            std::cerr &lt;&lt; "    [ERROR] aclrtMalloc for workspace failed" &lt;&lt; std::endl;
            aclDestroyTensor(tensorA);
            aclDestroyTensor(tensorX);
            aclDestroyTensor(tensorY);
            aclDestroyTensor(tensorOut);
            aclrtFree(devA);
            aclrtFree(devX);
            aclrtFree(devY);
            return false;
        }
    }

    for (int i = 0; i &lt; 10; i++) {
        aclnnAddmv(workspace, workspaceSize, executor, g_stream);
    }
    aclrtSynchronizeStream(g_stream);

    aclrtEvent startEvent, endEvent;
    aclrtEventCreate(&amp;startEvent);
    aclrtEventCreate(&amp;endEvent);

    aclrtEventRecord(startEvent, g_stream);
    for (int i = 0; i &lt; 100; i++) {
        aclnnAddmv(workspace, workspaceSize, executor, g_stream);
    }
    aclrtEventRecord(endEvent, g_stream);
    aclrtEventSynchronize(endEvent);

    float elapsedMs = 0.0f;
    aclrtEventElapsedTime(&amp;elapsedMs, startEvent, endEvent);
    avgMs = elapsedMs / 100.0f;

    aclrtEventDestroy(startEvent);
    aclrtEventDestroy(endEvent);

    aclrtMemcpy(outputY2, sizeY, devY, sizeY, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtSynchronizeStream(g_stream);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(tensorA);
    aclDestroyTensor(tensorX);
    aclDestroyTensor(tensorY);
    aclDestroyTensor(tensorOut);
    aclrtFree(devA);
    aclrtFree(devX);
    aclrtFree(devY);

    return true;
}
```

- [ ] **步骤 5：在 main() 中添加 GEMV 测试**

在 GEMM 测试之后添加：

```cpp
    {
        std::cout &lt;&lt; "--- 测试 2: GEMV (FP16, m=512,n=512, N, alpha=1.0, beta=1.0) ---" &lt;&lt; std::endl;

        int m = 512, n = 512;

        std::vector&lt;uint16_t&gt; hostA(m * n);
        std::vector&lt;uint16_t&gt; hostX(n);
        std::vector&lt;uint16_t&gt; hostY(m);
        std::vector&lt;uint16_t&gt; hostY1(m);
        std::vector&lt;uint16_t&gt; hostY2(m);

        srand(12345);
        for (size_t i = 0; i &lt; hostA.size(); i++) hostA[i] = RandomFp16();
        for (size_t i = 0; i &lt; hostX.size(); i++) hostX[i] = RandomFp16();
        for (size_t i = 0; i &lt; hostY.size(); i++) hostY[i] = RandomFp16();

        float aclblasMs = 0.0f;
        float aclnnMs = 0.0f;

        bool ok1 = RunGemvAclblas(m, n, hostA.data(), hostX.data(), hostY.data(), hostY1.data(), aclblasMs);
        bool ok2 = RunGemvAclnn(m, n, hostA.data(), hostX.data(), hostY.data(), hostY2.data(), aclnnMs);

        std::cout &lt;&lt; "aclblasGemvEx: 平均 " &lt;&lt; aclblasMs &lt;&lt; " ms" &lt;&lt; std::endl;
        std::cout &lt;&lt; "aclnnAddmv:    平均 " &lt;&lt; aclnnMs &lt;&lt; " ms" &lt;&lt; std::endl;

        if (ok1 &amp;&amp; ok2) {
            float ratio = aclnnMs / aclblasMs;
            std::cout &lt;&lt; "性能比 (aclnn/aclblas): " &lt;&lt; ratio &lt;&lt; std::endl;

            float maxErr = CheckPrecision(hostY1.data(), hostY2.data(), m);
            bool precisionOk = (maxErr &lt; 1e-3f);
            std::cout &lt;&lt; "精度检查: " &lt;&lt; (precisionOk ? "通过" : "失败")
                      &lt;&lt; " (最大误差: " &lt;&lt; maxErr &lt;&lt; ")" &lt;&lt; std::endl;
        }
        std::cout &lt;&lt; std::endl;
    }
```

- [ ] **步骤 6：编译验证**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/simple_benchmark/build
make
```

预期：编译成功

- [ ] **步骤 7：Commit**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
git add simple_benchmark/main.cpp
git commit -m "feat: add complete GEMV test (aclblasGemvEx vs aclnnAddmv)"
```

---

## 任务 6：最终验证和完善

**文件：**
- 创建：`simple_benchmark/README.md`

- [ ] **步骤 1：添加 README.md**

```markdown
# Simple Benchmark: ACLBLAS vs ACLNN

独立的性能对比测试工具。

## 测试场景

1. **GEMM**: aclblasGemmEx vs aclnnGemm
   - FP16, 512x512x512, N,N, alpha=1.0, beta=1.0

2. **GEMV**: aclblasGemvEx vs aclnnAddmv
   - FP16, m=512,n=512, N, alpha=1.0, beta=1.0

## 使用步骤

### 1. 编译 OM 模型（用于 aclblas）

```bash
# 请先修改 compile_om.sh 中的 SOC_VERSION 为实际芯片型号
./compile_om.sh
```

### 2. 编译测试程序

```bash
mkdir -p build &amp;&amp; cd build
# 请先修改 CMakeLists.txt 中的 CANN_PATH
cmake ..
make
```

### 3. 运行测试

```bash
# 使用默认 OM 路径 (om_output/op_models)
./simple_benchmark

# 或指定 OM 路径
./simple_benchmark /path/to/your/om_models
```

## 预期输出

```
=== ACLBLAS vs ACLNN 性能对比 ===

--- 测试 1: GEMM (FP16, 512x512x512, N,N, alpha=1.0, beta=1.0) ---
aclblasGemmEx: 平均 X.XXX ms
aclnnGemm:     平均 Y.XXX ms
性能比 (aclnn/aclblas): Z.ZZZ
精度检查: 通过 (最大误差: 0.000123)

--- 测试 2: GEMV (FP16, m=512,n=512, N, alpha=1.0, beta=1.0) ---
aclblasGemvEx: 平均 X.XXX ms
aclnnAddmv:    平均 Y.XXX ms
性能比 (aclnn/aclblas): Z.ZZZ
精度检查: 通过 (最大误差: 0.000123)
```
```

- [ ] **步骤 2：编译并测试（如果有 NPU 设备可用）**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/simple_benchmark
./compile_om.sh

cd build
make
./simple_benchmark
```

预期：程序正常运行，输出两个测试场景的性能对比，精度检查通过。

- [ ] **步骤 3：Commit 最终版本**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
git add simple_benchmark/README.md
git commit -m "docs: add README and finalize simple_benchmark"
```

---

## 自检

| 检查项 | 状态 |
|--------|------|
| **规格覆盖度** | ✓ 完整覆盖 |
| **占位符扫描** | ✓ 无占位符 |
| **类型一致性** | ✓ 一致 |
| **精确文件路径** | ✓ 所有路径明确 |
| **完整代码块** | ✓ 每个步骤都有代码 |
| **aclopSetModelDir 调用** | ✓ 已添加 |
| **aclnnInit 调用** | ✓ 已添加 |
| **算子 JSON 文件** | ✓ 已添加 |
| **ATC 编译脚本** | ✓ 已添加 |

---

计划已更新完成并保存到 `docs/superpowers/plans/2026-05-16-simple-benchmark.md`。两种执行方式：

**1. 子代理驱动（推荐）** - 每个任务调度一个新的子代理，任务间进行审查，快速迭代

**2. 内联执行** - 在当前会话中使用 executing-plans 执行任务，批量执行并设有检查点

**选哪种方式？**
