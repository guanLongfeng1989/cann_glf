# MINIDAG Profiling Parser 设计文档

## 目标

在 MINIDAG stream 分配流程中，通过解析上一次运行产生的 profiling 数据（`op_summary.csv`），获取每个算子的实际执行信息（名称、耗时、占用核心数等），为后续 stream 分配算法提供基于实际 profiling 数据的决策依据。

## 输入

`msprof --export` 生成的 `op_summary.csv` 文件，通过环境变量 `MINIDAG_PROFILING_PATH` 指定路径。

## 数据结构

直接使用现有 `NodeCost` 结构，无需定义新的 `OperatorProfile`：

```cpp
// 已有结构（dag_node.h）
struct NodeCost {
  size_t compute_cycles = 0;
  size_t memory_usage = 0;
  size_t bandwidth_usage = 0;
  float execution_time = 0.0f;      // Task Duration (us)
  size_t cube_block_num = 0;        // AI Core 实际占用核心数
  size_t vec_block_num = 0;         // AI Vector Core 实际占用核心数
};
```

字段映射关系：
| CSV 列名 | NodeCost 字段 | 说明 |
|----------|---------------|------|
| Task Duration (us) | execution_time | 执行时间（微秒）|
| Block Num | cube_block_num（AI_CORE 类型）| AI Core 核心数 |
| Block Num | vec_block_num（AI_VECTOR_CORE 类型）| AI Vector 核心数 |
| Mix Block Num | vec_block_num（MIX 类型）| 混合模式的 Vector 核心数 |

## ProfilingParser 类

```cpp
// dag_profiling_parser.h
namespace minidag {

struct ProfilingData {
  std::string op_name;           // Op Name
  float execution_time = 0.0f;    // Task Duration (us)
  size_t cube_block_num = 0;     // AI Core 核心数
  size_t vec_block_num = 0;      // AI Vector 核心数
};

class ProfilingParser {
 public:
  // 解析 CSV，返回 op_name -> ProfilingData 的映射
  static graphStatus Parse(const std::string &csv_path,
                           std::unordered_map<std::string, ProfilingData> &profiles);

 private:
  // 动态查找列索引
  static int32_t FindColumnIndex(const std::vector<std::string> &headers,
                                  const std::string &column_name);
  
  // 解析单行数据
  static graphStatus ParseRow(const std::vector<std::string> &fields,
                               const std::vector<int32_t> &col_indices,
                               ProfilingData &data);
  
  // 计算 aic/aiv 核心数
  static void CalculateCoreCounts(const std::string &task_type,
                                   uint32_t block_num,
                                   uint32_t mix_block_num,
                                   size_t &cube_block_num,
                                   size_t &vec_block_num);
};

}  // namespace minidag
```

## CSV 解析逻辑

### 1. 动态列索引查找

**问题**：不同 msprof 版本的列顺序可能不同，硬编码索引存在兼容性风险。

**解决方案**：读取 header 行，通过列名动态定位索引：

```cpp
int32_t ProfilingParser::FindColumnIndex(const std::vector<std::string> &headers,
                                          const std::string &column_name) {
  for (size_t i = 0; i < headers.size(); ++i) {
    if (headers[i] == column_name) {
      return static_cast<int32_t>(i);
    }
  }
  return -1;  // 未找到
}

// 所需列名
static const std::vector<std::string> kRequiredColumns = {
  "Op Name",           // 算子名称
  "Task Type",         // 任务类型
  "Task Duration (us)", // 执行时间
  "Block Num",         // 块数量
  "Mix Block Num"      // 混合块数量
};
```

### 2. 数据有效性校验

TODO: 待后续补充数据有效性校验逻辑，包括：
- Task Duration 合理性校验（负数、超大值）
- Block Num 合理性校验（0、超大值）
- Mix Block Num 与 Block Num 关系校验

### 3. 核心数计算逻辑

```cpp
void ProfilingParser::CalculateCoreCounts(const std::string &task_type,
                                           uint32_t block_num,
                                           uint32_t mix_block_num,
                                           size_t &cube_block_num,
                                           size_t &vec_block_num) {
  cube_block_num = 0;
  vec_block_num = 0;
  
  if (task_type == "AI_CORE") {
    cube_block_num = block_num;
  } else if (task_type == "AI_VECTOR_CORE") {
    vec_block_num = block_num;
  } else if (task_type == "MIX") {
    cube_block_num = block_num;
    vec_block_num = mix_block_num;
  }
  // 其他类型保持 0
}
```

### 4. 解析流程

1. 打开 `op_summary.csv`，读取第一行作为 header
2. **动态查找**所需列的索引（Op Name、Task Type、Task Duration、Block Num、Mix Block Num）
3. 验证必需列是否存在，缺失则返回错误
4. 逐行读取，处理引号包裹字段（如 Input Shapes）
5. 解析字段，转换类型（TODO: 执行数据校验）
6. 计算 cube_block_num / vec_block_num
7. 以 op_name 为 key 存入 map

## 集成到 DAGAdapter（Adapt 阶段）

### 修改位置

在 `DAGAdapter::ConvertNodes` 函数中集成 profiling 数据：

```cpp
graphStatus DAGAdapter::ConvertNodes(const ConstGraphPtr &ge_graph, minidag::DAGGraph &dag) {
  // 1. 解析 profiling 数据（如果环境变量设置）
  std::unordered_map<std::string, minidag::ProfilingData> profiles;
  const char* profiling_path = std::getenv("MINIDAG_PROFILING_PATH");
  if (profiling_path != nullptr && strlen(profiling_path) > 0) {
    auto ret = minidag::ProfilingParser::Parse(profiling_path, profiles);
    if (ret != minidag::graphStatus::SUCCESS) {
      GELOGW("Parse profiling data failed, using default cost values.");
      profiles.clear();  // 解析失败时继续使用默认值
    }
  }

  auto gnodes = ge_graph->GetDirectNode();
  int64_t topo_id = 0;

  for (const auto& gnode : gnodes) {
    // ... 原有代码：创建 dag_node，获取 op_desc ...

    minidag::NodeCost cost;
    
    // 优先使用 profiling 数据
    AscendString name;
    gnode.GetName(name);
    auto it = profiles.find(name.GetString());
    if (it != profiles.end()) {
      cost.execution_time = it->second.execution_time;
      cost.cube_block_num = it->second.cube_block_num;
      cost.vec_block_num = it->second.vec_block_num;
      GELOGD("Use profiling cost for %s: time=%f, cube=%zu, vec=%zu",
             name.GetString(), cost.execution_time, cost.cube_block_num, cost.vec_block_num);
    } else {
      // Fallback：从 ATTR 获取 block_dim（原有逻辑）
      int32_t block_dim = -1;
      (void)AttrUtils::GetInt(op_desc, TVM_ATTR_NAME_BLOCKDIM, block_dim);
      if (block_dim != -1) {
        if (StreamUtils::IsAicNode(node)) {
          cost.cube_block_num = block_dim;
        }
        if (StreamUtils::IsAivNode(node)) {
          cost.vec_block_num = block_dim;
        }
      }
    }

    // ... 原有代码：设置 serial_flag，topo_id ...
    dag_node->SetCost(cost);
  }
  
  return GRAPH_SUCCESS;
}
```

### 为什么在 Adapt 阶段而非 ByPathCover 阶段？

1. **关注点分离**：`ConvertNodes` 负责构建 DAGNode 及其属性，`ByPathCover` 负责流分配算法
2. **数据可用性**：`ConvertNodes` 阶段已有 GNode 信息，可匹配 profiling 数据
3. **单一职责**：Profiling 解析是数据准备，不属于流分配算法逻辑
4. **更好的可测试性**：Profiling 解析可独立单元测试

## 错误处理

| 场景 | 处理方式 |
|------|---------|
| 环境变量未设置 | 使用原有 ATTR 获取 block_dim |
| CSV 文件不存在 | `GELOGW`，使用默认值继续 |
| 必需列缺失 | `GELOGE`，返回错误，清空 profiles |
| 某行数据格式错误 | `GELOGD`，跳过该行继续 |
| 某算子匹配不到 profiling | `GELOGD`，使用 ATTR 默认值 |
| 数据值异常（负数、超大值） | `GELOGW`，跳过该行或设为默认值 |

## 文件变更

### 新增文件
- `compiler/graph/build/dag/dag_profiling_parser.h` — ProfilingParser 头文件
- `compiler/graph/build/dag/dag_profiling_parser.cc` — ProfilingParser 实现
- `tests/ge/ut/ge/graph/build/dag/dag_profiling_parser_test.cc` — 单元测试

### 修改文件
- `compiler/graph/build/stream/dag_adapter.cc` — ConvertNodes 中集成 profiling 解析
- `compiler/graph/build/dag/CMakeLists.txt` — 添加 dag_profiling_parser.cc

## 依赖

无外部依赖。纯 C++ 字符串解析，不引入 sqlite3 或其他库。

## 测试用例

### 单元测试

1. **动态列索引测试**
   - 正常 header，所有列存在
   - 缺少必需列，返回错误
   - 列顺序变化，正确识别

2. **数据解析测试**
   - 正常数据行
   - 引号包裹字段（如 Input Shapes 包含逗号）
   - 空行、注释行跳过

3. **数据校验测试**
   TODO: 待数据有效性校验功能实现后补充

4. **核心数计算测试**
   - AI_CORE 类型
   - AI_VECTOR_CORE 类型
   - MIX 类型
   - 未知类型

### 集成测试

1. **环境变量未设置** — 使用 ATTR 默认值
2. **环境变量设置，文件有效** — 使用 profiling 数据
3. **环境变量设置，文件无效** — 回退到 ATTR 默认值
4. **部分算子有 profiling 数据** — 混合使用 profiling 和默认值

## 与原方案的主要变更

| 项目 | 原方案 | 改进后 |
|------|--------|--------|
| 列索引 | 硬编码数字索引 | 动态列名查找 |
| 数据结构 | 新增 OperatorProfile | 复用 NodeCost |
| 数据校验 | 无 | TODO |
| 集成位置 | ByPathCover 函数 | DAGAdapter::ConvertNodes |
| 错误处理 | 简单 | 分层细化 |