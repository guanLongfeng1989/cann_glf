# MINIDAG Profiling Parser 设计文档

## 目标

在 MINIDAG stream 分配流程中，通过解析上一次运行产生的 profiling 数据（`op_summary.csv`），获取每个算子的实际执行信息（名称、耗时、占用核心数等），为后续 stream 分配算法提供基于实际 profiling 数据的决策依据。

## 输入

`msprof --export` 生成的 `op_summary.csv` 文件，通过环境变量 `MINIDAG_PROFILING_PATH` 指定路径。

## 数据结构

```cpp
enum class ProfilingTaskType {
  AI_CORE,
  AI_VECTOR_CORE,
  MIX,
  UNKNOWN
};

struct OperatorProfile {
  std::string name;              // Op Name
  uint64_t task_duration;        // Task Duration (us)
  uint32_t block_num;            // Block Num
  ProfilingTaskType task_type;   // Task Type
  uint32_t mix_block_num;        // Mix Block Num
  uint32_t stream_id;            // Current Stream ID (上次运行的 stream 分配)
  uint32_t aiv_cores;            // AIV 实际占用核心数
  uint32_t aic_cores;            // AI Core 实际占用核心数
};
```

`aiv_cores` / `aic_cores` 计算逻辑：

| Task Type | aic_cores | aiv_cores |
|-----------|-----------|-----------|
| AI_CORE | block_num | 0 |
| AI_VECTOR_CORE | 0 | block_num |
| MIX | block_num | mix_block_num |
| 其他 | 0 | 0 |

## ProfilingParser 类

```cpp
// dag_profiling_parser.h
class ProfilingParser {
public:
  // 解析 CSV，返回所有算子的 profiling 信息
  graphStatus Parse(const std::string &csv_path, std::vector<OperatorProfile> &profiles);
};
```

单一公共方法，直接输出 `vector<OperatorProfile>`，调用方自行处理。

## CSV 解析逻辑

1. 打开 `op_summary.csv`，读取第一行作为 header
2. 定位所需列的索引：Op Name(4)、Task Type(8)、Task Duration(10)、Block Num(11)、Mix Block Num(12)、Stream ID(3)
3. 逐行读取，按逗号分割（处理引号包裹的字段如 Input Shapes）
4. 根据 Task Type 字符串映射为 `ProfilingTaskType` 枚举
5. 计算 `aiv_cores` / `aic_cores`
6. 跳过 header 行和空行

## 集成到 ByPathCover

在 `dag_stream_allocator.cc` 的 `DagStreamAllocator::ByPathCover` 函数中：

1. 检查环境变量 `MINIDAG_PROFILING_PATH`
2. 如果设置了，创建 `ProfilingParser` 实例，解析 CSV
3. 遍历解析结果，通过 `op_name` 匹配 `DAGNode`
4. 将 profiling 数据填充到 `DAGNode::NodeCost` 中
5. 后续 stream 分配基于这些实际数据做决策
6. 如果环境变量未设置或解析失败，不影响原有流程

## 错误处理

| 场景 | 处理方式 |
|------|---------|
| 环境变量未设置 | 跳过 profiling，正常执行原有流程 |
| CSV 文件不存在 | `MINIDAG_LOG_WARN`，跳过 profiling |
| CSV 格式错误（列数不足） | `MINIDAG_LOG_WARN`，跳过 profiling |
| 某算子匹配不到 DAGNode | `MINIDAG_LOG_DEBUG`，该节点保持默认 cost |

## 文件变更

### 新增文件
- `compiler/graph/build/dag/dag_profiling_parser.h` — ProfilingParser 头文件
- `compiler/graph/build/dag/dag_profiling_parser.cc` — ProfilingParser 实现
- `tests/ge/ut/ge/graph/build/dag/dag_profiling_parser_test.cc` — 单元测试

### 修改文件
- `compiler/graph/build/dag/dag_stream_allocator.cc` — ByPathCover 中集成 profiling 解析
- `compiler/graph/build/dag/CMakeLists.txt` — 添加 dag_profiling_parser.cc

## 依赖

无外部依赖。纯 C++ 字符串解析，不引入 sqlite3 或其他库。
