# ACLBLAS 到 ACLNN 接口替换验证测试设计

日期: 2026-05-14
状态: 待审查

## 1. 概述

### 1.1 背景

根据 `docs/superpowers/specs/2026-05-13-aclblas-to-aclnn-replacement-analysis.md` 分析，aclblas 模块 12 个接口中：
- **8 个可替换**：FP16/FLOAT/BF16 GEMM/GEMV 接口可替换为 aclnnGemm
- **4 个不可替换**：INT8 接口无对应 aclnn 路径

本设计定义独立 C++ 测试程序，验证每个接口替换前后的功能正确性和性能对比。

### 1.2 目标

1. **功能验证**：可替换接口的计算结果精度对比（误差容忍阈值）
2. **性能对比**：执行时间 + 全链路时间分析
3. **生成报告**：自动生成 Markdown/JSON 格式测试报告

### 1.3 约束

- 测试环境：真实 NPU 硬件，CANN 位于 `/home/developer/Ascend`
- 不依赖现有 UT/ST 测试框架
- 测试覆盖：全部 12 个接口，最小测试矩阵（约 35 个测试点）

---

## 2. 测试框架设计

### 2.1 初始化流程

```cpp
// test_context.h
class TestContext {
public:
    bool Initialize();                    // aclInit + rtSetDevice
    aclrtStream GetStream();              // 获取执行流
    void* AllocateDevice(size_t size);    // aclrtMalloc 封装
    void FreeDevice(void* ptr);           // aclrtFree 封装
    void SyncAndWait();                   // aclrtSynchronize
    void Cleanup();                       // 资源释放

private:
    aclrtStream stream_;
    int32_t deviceId_ = 0;
    bool initialized_ = false;
};
```

**初始化顺序：**
1. `aclInit(nullptr)` — 加载 CANN
2. `aclrtSetDevice(deviceId_)` — 选择 NPU 设备 0
3. `aclrtCreateStream(&stream_)` — 创建默认执行流

### 2.2 计时方案

采用 **方案 B + C 结合**：

```cpp
// timer.h
class NpuTimer {
public:
    void Start();                         // 记录开始时间戳
    void Stop();                          // aclrtSynchronize + 结束时间戳
    double GetElapsedMs();                // 返回毫秒

private:
    double startTime_, endTime_;
};

// 分段计时器
class SegmentedTimer {
public:
    void RecordPrepareStart();
    void RecordPrepareEnd();
    void RecordWorkspaceStart();
    void RecordWorkspaceEnd();
    void RecordExecuteStart();
    void RecordExecuteEnd();

    double GetPrepareMs();
    double GetWorkspaceMs();
    double GetExecuteMs();
    double GetTotalMs();                   // Prepare + Workspace + Execute
};
```

### 2.3 精度对比方案

```cpp
// data_checker.h
class DataChecker {
public:
    // FP16 对比（容忍误差 1e-3）
    bool CompareFloat16(void* result1, void* result2,
                         size_t count, double tolerance = 1e-3);

    // FLOAT 对比（容忍误差 1e-5）
    bool CompareFloat(void* result1, void* result2,
                       size_t count, double tolerance = 1e-5);

    // INT32 对比（严格相等）
    bool CompareInt32(void* result1, void* result2, size_t count);

    double GetMaxError();
    double GetMeanError();

private:
    double maxError_, meanError_;
};
```

---

## 3. 测试用例设计

### 3.1 测试配置矩阵

```cpp
// test_config.h
struct MatrixSize {
    int m, n, k;
    std::string name;
};

// 3 种矩阵规模
static constexpr MatrixSize SMALL  = {64,  64,  64,    "SMALL"};
static constexpr MatrixSize MEDIUM = {256, 256, 256,   "MEDIUM"};
static constexpr MatrixSize LARGE  = {1024, 512, 256,  "LARGE"};

// 单个测试场景
struct TestCase {
    std::string name;
    int m, n, k;
    aclDataType dtypeA, dtypeB, dtypeC;
    aclTransType transA, transB, transC;
    double alpha, beta;
    bool isReplaceable;                   // 是否可替换为 aclnn
    std::string aclnnAlternative;        // 替代接口名称
};
```

### 3.2 测试矩阵（共约 35 个测试点）

| 接口 | 场景数 | 配置组合 | 可替换 |
|------|--------|----------|--------|
| `aclblasGemmEx` | 6 | FP16 × (N, T, NZ) × (SMALL, MEDIUM) | ✓ |
| `aclblasCreateHandleForGemmEx` | 2 | FP16 × N × SMALL | ✓ |
| `aclblasHgemm` | 4 | FP16 × (N, T) × (SMALL, MEDIUM) | ✓ |
| `aclblasCreateHandleForHgemm` | 2 | FP16 × N × SMALL | ✓ |
| `aclblasS8gemm` | 1 | INT8 × N × SMALL | ✗ |
| `aclblasCreateHandleForS8gemm` | 1 | INT8 × N × SMALL | ✗ |
| `aclblasGemvEx` | 4 | FP16 × (N, T) × (SMALL, MEDIUM) | ✓ |
| `aclblasCreateHandleForGemvEx` | 2 | FP16 × N × SMALL | ✓ |
| `aclblasHgemv` | 4 | FP16 × (N, T) × (SMALL, MEDIUM) | ✓ |
| `aclblasCreateHandleForHgemv` | 2 | FP16 × N × SMALL | ✓ |
| `aclblasS8gemv` | 1 | INT8 × N × SMALL | ✗ |
| `aclblasCreateHandleForS8gemv` | 1 | INT8 × N × SMALL | ✗ |

### 3.3 测试结果数据结构

```cpp
// test_result.h
struct TestResult {
    // 基本信息
    std::string testName;
    std::string interfaceName;
    std::string scenario;
    bool isReplaceable;

    // 功能验证
    bool functionalPass;                  // ACLBLAS 调用成功
    bool resultMatch;                     // 结果精度对比通过（仅可替换接口）
    double maxError, meanError;

    // ACLBLAS 性能（方案 B）
    double aclblasTimeMs;                 // 调用 + Sync

    // ACLNN 性能（方案 C 分段）
    double aclnnPrepareMs;                // Tensor 创建 + 参数准备
    double aclnnWorkspaceMs;              // GetWorkspaceSize 调用
    double aclnnExecuteMs;                // Execute 调用 + Sync
    double aclnnTotalMs;                  // Prepare + Workspace + Execute
    double speedupRatio;                  // aclnnTotal / aclblasTime

    // 备注信息
    std::string notes;
    std::string errorMessage;
};
```

### 3.4 INT8 接口处理策略

```cpp
// INT8 接口测试流程
TestResult RunInt8Test(const TestCase& config) {
    TestResult result;
    result.isReplaceable = false;

    // 1. 验证 ACLBLAS 可正常执行
    aclError ret = aclblasS8gemm(...);
    result.aclblasTimeMs = MeasureAndSync();
    result.functionalPass = (ret == ACL_SUCCESS);

    // 2. ACLNN 路径不可用
    result.aclnnTotalMs = 0;
    result.speedupRatio = 0;
    result.notes = "aclnnGemm 不支持 INT8/INT32，接口不可替换";

    return result;
}
```

---

## 4. 报告生成设计

### 4.1 Markdown 报告格式

```markdown
# ACLBLAS 到 ACLNN 接口替换验证报告

## 1. 概要
- 测试日期: YYYY-MM-DD HH:MM:SS
- NPU设备: 设备名称（通过 aclrtGetDeviceInfo 获取）
- CANN版本: 版本号
- 总测试数: N
- 通过数: M（功能验证通过）
- 可替换接口: 8/12

## 2. 可替换接口验证结果

### 2.1 aclblasGemmEx → aclnnGemm

| 场景 | 功能 | 最大误差 | 平均误差 | ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | ACLNN总(ms) | 加速比 |
|------|------|---------|---------|-------------|-------------|---------------|-------------|-------------|--------|
| FP16, N/N/N, 64×64×64 | ✓ | 0.001 | 0.0003 | 0.52 | 0.05 | 0.02 | 0.41 | 0.48 | 0.92 |
| FP16, T/T/N, 256×256×256 | ✓ | 0.002 | 0.0005 | 1.23 | 0.08 | 0.03 | 1.04 | 1.15 | 0.93 |

### 2.2 aclblasHgemm → aclnnGemm
...

## 3. 不可替换接口验证结果

| 接口 | 场景 | ACLBLAS执行 | 备注 |
|------|------|-------------|------|
| aclblasS8gemm | INT8, N/N/N, 64×64×64 | ✓ | aclnnGemm 不支持 INT8 |
| aclblasS8gemv | INT8, N, 64×64 | ✓ | aclnn 无 INT8 GEMV |

## 4. 性能分析汇总

| 接口族 | 平均加速比 | 准备阶段占比 | Workspace占比 | 执行占比 |
|--------|-----------|-------------|--------------|---------|
| GEMM | 0.95 | 5% | 2% | 93% |
| GEMV | 0.93 | 8% | 3% | 89% |

## 5. 结论
- 可替换接口功能验证全部通过
- ACLNN 执行阶段性能与 ACLBLAS 相当
- ACLNN 准备阶段（Tensor创建）有额外开销，适合长期复用场景
- INT8 接口需保留 ACLBLAS 路径或等待 CANN 提供 aclnn INT8 支持
```

### 4.2 JSON 报告格式

```json
{
  "summary": {
    "testDate": "2026-05-14T10:30:00",
    "deviceName": "Ascend 910B",
    "cannVersion": "8.0.RC1",
    "totalTests": 35,
    "passedTests": 31,
    "replaceableCount": 8
  },
  "results": [
    {
      "interface": "aclblasGemmEx",
      "scenario": "FP16, N/N/N, 64x64x64",
      "isReplaceable": true,
      "functionalPass": true,
      "resultMatch": true,
      "maxError": 0.001,
      "meanError": 0.0003,
      "aclblasTimeMs": 0.52,
      "aclnnPrepareMs": 0.05,
      "aclnnWorkspaceMs": 0.02,
      "aclnnExecuteMs": 0.41,
      "aclnnTotalMs": 0.48,
      "speedupRatio": 0.92
    }
  ]
}
```

---

## 5. 目录结构

```
tests/aclblas_aclnn_migration/
├── CMakeLists.txt                    # 编译配置
├── README.md                         # 使用说明
├── main.cpp                          # 入口程序
│
├── framework/                        # 测试框架
│   ├── test_context.h
│   ├── test_context.cpp
│   ├── test_result.h
│   ├── test_result.cpp
│   ├── test_report.h
│   ├── test_report.cpp
│   ├── timer.h
│   └── timer.cpp
│
├── testcases/                        # 测试用例
│   ├── test_config.h
│   ├── gemm_test.h
│   ├── gemm_test.cpp
│   ├── gemv_test.h
│   ├── gemv_test.cpp
│   └── handle_test.cpp
│
├── utils/                            # 工具函数
│   ├── tensor_utils.h
│   ├── tensor_utils.cpp
│   ├── data_generator.h
│   ├── data_generator.cpp
│   ├── data_checker.h
│   └── data_checker.cpp
│
└── results/                          # 输出目录（运行时生成）
    ├── test_report.md
    └── test_report.json
```

---

## 6. 编译配置

```cmake
cmake_minimum_required(VERSION 3.10)
project(aclblas_aclnn_migration_test)

# CANN 路径
set(CANN_ROOT "/home/developer/Ascend")
set(CANN_INC ${CANN_ROOT}/include)
set(CANN_LIB ${CANN_ROOT}/lib64)

# 编译选项
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_FLAGS "-Wall -O2")

# 源文件
file(GLOB_RECURSE SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp
)

# 可执行文件
add_executable(aclblas_aclnn_test ${SOURCES})

# 头文件路径
target_include_directories(aclblas_aclnn_test PRIVATE
    ${CANN_INC}
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# 链接库
target_link_directories(aclblas_aclnn_test PRIVATE ${CANN_LIB})
target_link_libraries(aclblas_aclnn_test PRIVATE
    ascendcl
    acl_op_api
)
```

---

## 7. 运行流程

```bash
# 编译
cd tests/aclblas_aclnn_migration
mkdir build && cd build
cmake .. && make

# 运行测试
./aclblas_aclnn_test

# 输出
# - 控制台打印进度
# - results/test_report.md
# - results/test_report.json
```

---

## 8. 验收标准

| 指标 | 标准 |
|------|------|
| 功能验证 | 可替换接口结果误差 < 1e-3 (FP16) 或 < 1e-5 (FLOAT) |
| 性能对比 | ACLNN 执行时间与 ACLBLAS 差异 < 20% |
| INT8 处理 | 正确标记不可替换，验证 ACLBLAS 可独立运行 |
| 报告完整性 | 包含概要、详细结果、性能分析、结论四个部分 |