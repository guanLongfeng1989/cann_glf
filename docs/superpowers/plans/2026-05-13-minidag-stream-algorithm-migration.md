# MiniDAG Stream Algorithm Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port PR 2218's minidag stream multi-stream algorithm (path cover + stream merge) to dev_dag_alg branch with file renaming (dag_ prefix).

**Architecture:** Add new algorithm files (dag_stream_devide.h, dag_cv_stream_merger.h/cc) with complete PR 2218 implementation, modify existing files (dag_stream_allocator.h/cc, dag_stream_allocator_pass.cc) to integrate ByPathCover, environment variables, and base_stream_id alignment with pr_2126.

**Tech Stack:** C++17, GoogleTest, GE Pass registration (REGISTER_CUSTOM_PASS), GE graph API (ge::GNode, ge::ComputeGraphPtr)

---

## File Structure

**新增文件（3个）**：
- `compiler/graph/build/dag/dag_stream_devide.h` - Hopcroft_Karp algorithm（原 stream_devide.h）
- `compiler/graph/build/dag/dag_cv_stream_merger.h` - CvStreamMerger header（原 cv_stream_merger.h）
- `compiler/graph/build/dag/dag_cv_stream_merger.cc` - CvStreamMerger implementation（原 cv_stream_merger.cc）

**修改文件（3个）**：
- `compiler/graph/build/dag/dag_stream_allocator.h:20-33` - 新增 StreamAllocConfig 字段、ByPathCover、IsDataOrOutputNode
- `compiler/graph/build/dag/dag_stream_allocator.cc:14-25` - 替换空实现，完整实现 ByTopological、ByPathCover、IsDataOrOutputNode
- `compiler/graph/build/stream/dag_stream_allocator_pass.cc:17-49` - 新增环境变量读取、base_stream_id、动态 while body NetOutput 处理

**测试文件（3个，重新设计）**：
- `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_test.cc` - ByPathCover 算法测试
- `tests/ge/ut/ge/graph/build/dag/dag_cv_stream_merger_test.cc` - CvStreamMerger 测试
- `tests/ge/ut/ge/graph/build/dag/dag_stream_devide_test.cc` - Hopcroft_Karp 测试

---

### Task 1: 新增 dag_stream_devide.h（Hopcroft_Karp 算法）

**Files:**
- Create: `compiler/graph/build/dag/dag_stream_devide.h`

**说明**：算法实现完全保持 PR 2218 原样，仅修改文件名（stream_devide.h → dag_stream_devide.h）。

- [ ] **Step 1: 从 dev_dag_develop 分支复制文件**

**方法A（推荐）**：直接复制 PR 2218 文件，仅修改头文件保护宏名称
```bash
git show dev_dag_develop:compiler/graph/build/dag/stream_devide.h > compiler/graph/build/dag/dag_stream_devide.h
```

**方法B（手动）**：手动创建文件，完整复制 PR 2218 实现（共145行）

**修改内容**：更新头文件保护宏
```cpp
// 原文件
#ifndef GE_GRAPH_BUILD_DAG_MINIDAG_STREAM_DEVIDE_H_
#define GE_GRAPH_BUILD_DAG_MINIDAG_STREAM_DEVIDE_H_

// 新文件
#ifndef GE_GRAPH_BUILD_DAG_DAG_STREAM_DEVIDE_H_
#define GE_GRAPH_BUILD_DAG_DAG_STREAM_DEVIDE_H_
```

同时修改结尾的 `#endif` 注释：
```cpp
#endif  // GE_GRAPH_BUILD_DAG_DAG_STREAM_DEVIDE_H_
```

- [ ] **Step 2: 验证文件内容正确**

Run: `head -20 compiler/graph/build/dag/dag_stream_devide.h`

Expected:
```
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
...
#ifndef GE_GRAPH_BUILD_DAG_DAG_STREAM_DEVIDE_H_
#define GE_GRAPH_BUILD_DAG_DAG_STREAM_DEVIDE_H_
...
class Hopcroft_Karp {
...
```

- [ ] **Step 3: Commit**

```bash
git add compiler/graph/build/dag/dag_stream_devide.h
git commit -m "feat(minidag): add dag_stream_devide.h (Hopcroft_Karp algorithm)"
```

---

### Task 2: 新增 dag_cv_stream_merger.h（流合并策略头文件）

**Files:**
- Create: `compiler/graph/build/dag/dag_cv_stream_merger.h`

**说明**：算法实现完全保持 PR 2218 原样，仅修改文件名。

- [ ] **Step 1: 从 dev_dag_develop 分支复制文件**

```bash
git show dev_dag_develop:compiler/graph/build/dag/cv_stream_merger.h > compiler/graph/build/dag/dag_cv_stream_merger.h
```

**修改内容**：更新头文件保护宏
```cpp
// 原文件
#ifndef GE_GRAPH_BUILD_DAG_MINIDAG_CV_STREAM_MERGER_H_
#define GE_GRAPH_BUILD_DAG_MINIDAG_CV_STREAM_MERGER_H_

// 新文件
#ifndef GE_GRAPH_BUILD_DAG_DAG_CV_STREAM_MERGER_H_
#define GE_GRAPH_BUILD_DAG_DAG_CV_STREAM_MERGER_H_
```

同时修改结尾的 `#endif` 注释：
```cpp
#endif  // GE_GRAPH_BUILD_DAG_DAG_CV_STREAM_MERGER_H_
```

- [ ] **Step 2: 验证文件内容正确**

Run: `head -20 compiler/graph/build/dag/dag_cv_stream_merger.h`

Expected:
```
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
...
#ifndef GE_GRAPH_BUILD_DAG_DAG_CV_STREAM_MERGER_H_
#define GE_GRAPH_BUILD_DAG_DAG_CV_STREAM_MERGER_H_
...
enum class CvStreamMergeStrategy {
...
```

- [ ] **Step 3: Commit**

```bash
git add compiler/graph/build/dag/dag_cv_stream_merger.h
git commit -m "feat(minidag): add dag_cv_stream_merger.h (stream merge strategy header)"
```

---

### Task 3: 新增 dag_cv_stream_merger.cc（流合并策略实现）

**Files:**
- Create: `compiler/graph/build/dag/dag_cv_stream_merger.cc`

**说明**：算法实现完全保持 PR 2218 原样，仅修改文件名和 include 路径。

- [ ] **Step 1: 从 dev_dag_develop 分支复制文件**

```bash
git show dev_dag_develop:compiler/graph/build/dag/cv_stream_merger.cc > compiler/graph/build/dag/dag_cv_stream_merger.cc
```

**修改内容**：更新 include 路径
```cpp
// 原文件
#include "graph/build/dag/cv_stream_merger.h"
#include "graph/build/dag/dag_log.h"

// 新文件
#include "graph/build/dag/dag_cv_stream_merger.h"
#include "graph/build/dag/dag_log.h"
```

- [ ] **Step 2: 验证文件内容正确**

Run: `head -20 compiler/graph/build/dag/dag_cv_stream_merger.cc`

Expected:
```
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
...
#include "graph/build/dag/dag_cv_stream_merger.h"
...
#include "graph/build/dag/dag_log.h"
```

- [ ] **Step 3: Commit**

```bash
git add compiler/graph/build/dag/dag_cv_stream_merger.cc
git commit -m "feat(minidag): add dag_cv_stream_merger.cc (stream merge strategy implementation)"
```

---

### Task 4: 修改 dag_stream_allocator.h（新增 ByPathCover 等）

**Files:**
- Modify: `compiler/graph/build/dag/dag_stream_allocator.h:20-33`

- [ ] **Step 1: 读取当前文件内容**

Run: `cat compiler/graph/build/dag/dag_stream_allocator.h`

- [ ] **Step 2: 修改 StreamAllocConfig 结构体**

**原内容**：
```cpp
struct StreamAllocConfig {
    int64_t max_stream_id = -1;      // 入参：-1 表示无上限，>=0 表示上限
    int64_t required_streams = 0;    // 出参：策略实际使用的 stream 数量
};
```

**修改为**：
```cpp
struct StreamAllocConfig {
    int64_t max_stream_id = -1;      // 入参：-1 表示无上限，>=0 表示上限（环境变量MINIDAG_STREAM_LIMIT可覆盖）
    int64_t required_streams = 0;    // 出参：策略实际使用的 stream 数量
    int64_t base_stream_id = 0;      // 入参：基准流ID（新增，默认0保持向后兼容）
    CvStreamMergeStrategy merge_strategy = CvStreamMergeStrategy::kStrategy3;  // 新增：策略选择，默认Strategy3
};
```

- [ ] **Step 3: 新增 include**

在文件头部新增：
```cpp
#include "graph/build/dag/dag_cv_stream_merger.h"  // 新增：依赖 CvStreamMergeStrategy 定义
```

- [ ] **Step 4: 新增 ByPathCover 方法声明**

在 `DagStreamAllocator` 类中新增：
```cpp
class DagStreamAllocator {
 public:
  // 内置策略：拓扑序轮询分配
  static void ByTopological(DAGGraph& graph, StreamAllocConfig& config);
  // 新增：内置策略：路径覆盖分配
  static void ByPathCover(DAGGraph& graph, StreamAllocConfig& config);
  DagStreamAllocator() = delete;
 private:
  // 新增：判断是否为Data或NetOutput节点（固定分配stream 0）
  static bool IsDataOrOutputNode(const std::shared_ptr<DAGNode>& node);
};
```

- [ ] **Step 5: 验证修改正确**

Run: `grep -n "ByPathCover" compiler/graph/build/dag/dag_stream_allocator.h`

Expected: 找到 `ByPathCover` 方法声明

- [ ] **Step 6: Commit**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.h
git commit -m "feat(minidag): add ByPathCover and StreamAllocConfig fields to dag_stream_allocator.h"
```

---

### Task 5: 修改 dag_stream_allocator.cc（实现 ByPathCover）

**Files:**
- Modify: `compiler/graph/build/dag/dag_stream_allocator.cc:14-25`

- [ ] **Step 1: 替换空实现为完整实现**

**原内容**：
```cpp
void DagStreamAllocator::ByTopological(DAGGraph &graph, StreamAllocConfig &config) {
  // 空实现：当前拓扑序轮询策略暂时不启用
  auto all_nodes = graph.GetAllNodes();
  MINIDAG_LOG_INFO("ByTopological skipped (empty implementation): graph=%s, nodes=%zu",
                   graph.GetName().c_str(), all_nodes.size());
  config.required_streams = 0;
}
```

**替换为**（完整实现，保持 PR 2218 原样）：
```cpp
void DagStreamAllocator::ByTopological(DAGGraph& graph, StreamAllocConfig& config) {
  auto all_nodes = graph.GetAllNodes();
  MINIDAG_LOG_INFO("ByTopological start: graph=%s, nodes=%zu, max_stream_id=%ld",
                   graph.GetName().c_str(), all_nodes.size(), config.max_stream_id);

  int64_t max_allowed = config.max_stream_id;
  int64_t stream_counter = 0;
  int64_t max_used = 0;

  for (auto& node : all_nodes) {
    if (IsDataOrOutputNode(node)) {
      node->SetStreamId(0);
      MINIDAG_LOG_DEBUG("Data/Output node %s -> stream 0", node->GetName().c_str());
    } else {
      int64_t stream_id;
      if (max_allowed < 0) {
        stream_id = stream_counter + 1;
      } else {
        stream_id = (stream_counter % (max_allowed + 1));
      }
      node->SetStreamId(stream_id);
      max_used = std::max(max_used, stream_id);
      stream_counter++;
      MINIDAG_LOG_DEBUG("Node %s -> stream %ld", node->GetName().c_str(), stream_id);
    }
  }
  config.required_streams = all_nodes.empty() ? 0 : (max_used + 1);
  MINIDAG_LOG_INFO("ByTopological done: required_streams=%ld", config.required_streams);
}

bool DagStreamAllocator::IsDataOrOutputNode(const std::shared_ptr<DAGNode>& node) {
  if (node == nullptr) {
    return false;
  }
  auto type = node->GetType();
  return (type == "Data" || type == "NetOutput");
}

void DagStreamAllocator::ByPathCover(DAGGraph& graph, StreamAllocConfig& config) {
  MINIDAG_LOG_INFO("ByPathCover start: graph=%s, nodes=%zu, max_stream_id=%ld, base_stream_id=%ld",
                   graph.GetName().c_str(), graph.GetNodeCount(),
                   config.max_stream_id, config.base_stream_id);

  // 1. 构建节点ID映射（1-based索引，适配Hopcroft_Karp）
  auto all_nodes = graph.GetAllNodes();
  int32_t node_num = static_cast<int32_t>(all_nodes.size());

  std::map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
  std::map<std::shared_ptr<DAGNode>, int32_t> node_to_id;
  int32_t id = 1;
  for (auto& node : all_nodes) {
    id_to_node[id] = node;
    node_to_id[node] = id++;
  }

  // 2. 构建Hopcroft_Karp算法并添加边
  Hopcroft_Karp hk(node_num);
  for (auto& src : all_nodes) {
    int32_t u = node_to_id[src];
    for (auto& dst : src->GetOutputNodes()) {
      int32_t v = node_to_id[dst];
      hk.add_edge(u, v + node_num, 1);
    }
  }

  // 3. 计算最小路径覆盖
  hk.min_stream();
  auto routes = hk.get_route();

  // 4. 转换为0-based索引路由
  std::vector<std::vector<int32_t>> index_routes;
  for (auto& route : routes) {
    std::vector<int32_t> converted_route;
    for (auto& node_id : route) {
      converted_route.push_back(node_id - 1);
    }
    index_routes.push_back(converted_route);
  }

  // 5. 配置并运行CvStreamMerger
  CvStreamMergeOptions options;
  options.physical_stream_limit = (config.max_stream_id >= 0)
                                   ? static_cast<int32_t>(config.max_stream_id + 1)
                                   : 8;
  options.strategy = config.merge_strategy;
  CvStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  auto status = merger.Merge(graph, index_routes, logical_to_physical);
  if (status != graphStatus::SUCCESS) {
    MINIDAG_LOG_WARN("CvStreamMerger failed, fallback to ByTopological");
    ByTopological(graph, config);
    return;
  }

  // 6. 分配stream_id
  for (size_t logical_stream_idx = 0; logical_stream_idx < routes.size(); ++logical_stream_idx) {
    int32_t physical_stream_idx = logical_to_physical[logical_stream_idx];
    int64_t new_stream_id = config.base_stream_id + physical_stream_idx;

    std::string node_ids_str = "";
    for (auto& node_id : routes[logical_stream_idx]) {
      auto node = id_to_node[node_id];
      node_ids_str += (std::to_string(node->GetTopoId()) + " ");
      node->SetStreamId(new_stream_id);
    }
    MINIDAG_LOG_INFO("logical stream %zu merged to physical stream %d, set as %ld, nodes: %s",
           logical_stream_idx, physical_stream_idx, new_stream_id, node_ids_str.c_str());
  }

  // 7. 计算required_streams
  int32_t max_stream = 0;
  for (auto stream : logical_to_physical) {
    max_stream = std::max(max_stream, stream + 1);
  }
  config.required_streams = max_stream;

  MINIDAG_LOG_INFO("cv logical stream num:%zu, merged physical stream num:%ld",
         routes.size(), config.required_streams);
}
```

- [ ] **Step 2: 新增 include**

在文件头部新增：
```cpp
#include "graph/build/dag/dag_stream_devide.h"     // Hopcroft_Karp
#include "graph/build/dag/dag_cv_stream_merger.h"  // CvStreamMerger
#include <map>                                     // std::map
```

- [ ] **Step 3: 验证编译**

Run: `bash build.sh --ge_compiler -j4 2>&1 | grep -E "dag_stream_allocator|error"`

Expected: 编译成功，无错误

如果编译失败，检查：
- `dag_node.h` 是否有 `GetTopoId()` 方法（如不存在，需要先添加）
- `dag_node.h` 是否有 `GetOutputNodes()` 方法

- [ ] **Step 4: Commit**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.cc
git commit -m "feat(minidag): implement ByPathCover and complete ByTopological in dag_stream_allocator.cc"
```

---

### Task 6: 修改 dag_stream_allocator_pass.cc（Pass 集成和环境变量）

**Files:**
- Modify: `compiler/graph/build/stream/dag_stream_allocator_pass.cc:17-49`

- [ ] **Step 1: 替换 Pass 实现**

**原内容**：
```cpp
ge::Status RunMiniDAGStreamPass(const ge::ConstGraphPtr &graph, ge::StreamPassContext &context) {
  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(graph, dag);
  if (ret != ge::GRAPH_SUCCESS || dag == nullptr) {
    GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph returned %d", ret);
    return ge::FAILED;
  }

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  for (int64_t i = 0; i < config.required_streams; ++i) {
    (void)context.AllocateNextStreamId();
  }

  auto refresh_ret = DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
  return (refresh_ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
}

REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr &graph,
                                    ge::StreamPassContext &context) -> ge::Status {
        return minidag::RunMiniDAGStreamPass(graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

**替换为**（完整实现，保持 PR 2218 原样）：
```cpp
#include <cstdlib>
#include <set>

#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "register/register_custom_pass.h"
#include "graph/ge_context.h"
#include "framework/common/debug/ge_log.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/node_adapter.h"

namespace {

// 对齐pr_2126：判断是否是动态while body的NetOutput节点
bool IsDynamicWhileBodyNetOutput(const ge::GNode& node) {
    ge::AscendString type;
    if (node.GetType(type) != ge::GRAPH_SUCCESS || type != "NetOutput") {
        return false;
    }

    ge::NodePtr node_ptr = ge::NodeAdapter::GNode2Node(node);
    if (node_ptr == nullptr) {
        return false;
    }

    const auto owner_graph = node_ptr->GetOwnerComputeGraph();
    if (owner_graph == nullptr) {
        return false;
    }

    const auto parent_node = owner_graph->GetParentNode();
    if (parent_node == nullptr || parent_node->GetType() != "While") {
        return false;
    }

    constexpr uint32_t kWhileBodyIndex = 1;
    auto body_graph = ge::NodeUtils::GetSubgraph(*parent_node, kWhileBodyIndex);
    ge::ComputeGraphPtr origin_owner_graph = owner_graph->TryGetExtAttr("part_src_graph", ge::ComputeGraphPtr());
    auto while_owner_graph = parent_node->GetOwnerComputeGraph();
    if (while_owner_graph == nullptr) {
        return false;
    }

    return while_owner_graph->GetGraphUnknownFlag() && (origin_owner_graph == body_graph);
}

}  // namespace

REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        GELOGI("Start MiniDAGStreamPass...");
        std::string multi_stream_mode;
        if (ge::GetContext().GetOption("ge.autoMultistreamParallelMode", multi_stream_mode) != ge::GRAPH_SUCCESS ||
            multi_stream_mode != "dag_multi_stream") {
            GELOGI("MiniDAGStreamPass skipped: ge.autoMultistreamParallelMode=%s (require dag_multi_stream)",
                   multi_stream_mode.empty() ? "not set" : multi_stream_mode.c_str());
            return ge::SUCCESS;
        }

        const char* stream_limit_str = std::getenv("MINIDAG_STREAM_LIMIT");
        int64_t effective_max_stream_id = -1;

        if (stream_limit_str != nullptr) {
            int stream_limit_val = atoi(stream_limit_str);
            effective_max_stream_id = stream_limit_val - 1;
            GELOGI("Environment variable MINIDAG_STREAM_LIMIT=%d detected, override max_stream_id to %ld",
                   stream_limit_val, effective_max_stream_id);
        }

        const int64_t base_stream_id = context.AllocateNextStreamId();

        std::shared_ptr<minidag::DAGGraph> dag;
        auto ret = minidag::DAGAdapter::FromGEGraph(graph, dag);
        if (ret != ge::GRAPH_SUCCESS || dag == nullptr) {
            GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph returned error");
            return ge::FAILED;
        }

        minidag::StreamAllocConfig config{effective_max_stream_id, 0, base_stream_id};

        const char* strategy_str = std::getenv("MINIDAG_MERGE_STRATEGY");
        if (strategy_str != nullptr) {
            std::string strategy_val(strategy_str);
            if (strategy_val == "strategy4") {
                config.merge_strategy = minidag::CvStreamMergeStrategy::kStrategy4;
                GELOGI("Environment variable MINIDAG_MERGE_STRATEGY=strategy4 detected, using Strategy4");
            } else if (strategy_val == "strategy3") {
                config.merge_strategy = minidag::CvStreamMergeStrategy::kStrategy3;
                GELOGI("Environment variable MINIDAG_MERGE_STRATEGY=strategy3 detected, using Strategy3");
            } else {
                config.merge_strategy = minidag::CvStreamMergeStrategy::kStrategy3;
                GELOGW("Invalid MINIDAG_MERGE_STRATEGY value: %s, fallback to default Strategy3", strategy_val.c_str());
            }
        }

        minidag::DagStreamAllocator::ByPathCover(*dag, config);

        for (int64_t i = 0; i < config.required_streams; ++i) {
            (void)context.AllocateNextStreamId();
        }

        ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
        if (ret != ge::GRAPH_SUCCESS) {
            return ge::FAILED;
        }

        for (const auto& node : graph->GetDirectNode()) {
            if (IsDynamicWhileBodyNetOutput(node)) {
                int64_t old_stream_id = context.GetStreamId(node);
                context.SetStreamId(node, 0);
                GELOGI("Dynamic while body NetOutput node: stream_id changed from %ld to 0", old_stream_id);
            }
        }

        return ge::SUCCESS;
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

- [ ] **Step 2: 删除 RunMiniDAGStreamPass 函数**

由于新实现直接在 REGISTER_CUSTOM_PASS lambda 中完成，删除原有的 `RunMiniDAGStreamPass` 函数。

- [ ] **Step 3: 验证编译**

Run: `bash build.sh --ge_compiler -j4 2>&1 | grep -E "dag_stream_allocator_pass|error"`

Expected: 编译成功，无错误

- [ ] **Step 4: Commit**

```bash
git add compiler/graph/build/stream/dag_stream_allocator_pass.cc
git commit -m "feat(minidag): integrate ByPathCover, environment variables, and pr_2126 alignment in dag_stream_allocator_pass.cc"
```

---

### Task 7: 检查 dag_node.h/cc 是否需要新增 topo_id

**Files:**
- Check: `compiler/graph/build/dag/dag_node.h`
- Modify: `compiler/graph/build/dag/dag_node.h/cc`（如需要）

- [ ] **Step 1: 检查 dag_node.h 是否有 topo_id 字段**

Run: `grep -n "topo_id\|GetTopoId\|SetTopoId" compiler/graph/build/dag/dag_node.h`

- [ ] **Step 2: 如果不存在，新增 topo_id 字段**

**在 dag_node.h 新增**：
```cpp
class DAGNode {
 public:
  // ... 现有方法
  int32_t GetTopoId() const;
  void SetTopoId(int32_t id);

 private:
  std::string name_;
  std::string type_;
  int32_t topo_id_ = 0;  // 新增：拓扑序 ID
  int64_t stream_id_ = -1;
  // ... 其他字段
};
```

**在 dag_node.cc 新增**：
```cpp
int32_t DAGNode::GetTopoId() const { return topo_id_; }
void DAGNode::SetTopoId(int32_t id) { topo_id_ = id; }
```

- [ ] **Step 3: Commit（如果修改）**

```bash
git add compiler/graph/build/dag/dag_node.h compiler/graph/build/dag/dag_node.cc
git commit -m "feat(minidag): add topo_id field to DAGNode for path cover algorithm"
```

---

### Task 8: 检查 dag_node.h/cc 是否有 GetOutputNodes 方法

**Files:**
- Check: `compiler/graph/build/dag/dag_node.h`

- [ ] **Step 1: 检查 dag_node.h 是否有 GetOutputNodes 方法**

Run: `grep -n "GetOutputNodes" compiler/graph/build/dag/dag_node.h`

- [ ] **Step 2: 如果不存在，检查 dev_dag_develop 分支的实现**

Run: `git show dev_dag_develop:compiler/graph/build/dag/dag_node.h | grep -A5 "GetOutputNodes"`

如果 PR 2218 有此方法，需要移植。

---

### Task 9: 编译验证所有算法文件

- [ ] **Step 1: 完整编译 ge_compiler**

Run: `bash build.sh --ge_compiler -j8`

Expected: 编译成功，无错误

如果编译失败，逐一检查错误信息并修复。

- [ ] **Step 2: 检查编译产物**

Run: `ls -lh output/ge_compiler/libge_compiler.so`

Expected: libge_compiler.so 文件存在

---

### Task 10: 测试设计 - dag_stream_allocator_test.cc

**Files:**
- Create: `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_test.cc`

- [ ] **Step 1: 创建测试文件框架**

```cpp
#include <gtest/gtest.h>
#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_stream_allocator.h"

namespace minidag {
namespace test {

class DagStreamAllocatorTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test");
  }
  std::shared_ptr<DAGGraph> graph_;
};

TEST_F(DagStreamAllocatorTest, ByPathCover_LinearGraph_ReturnsOneStream) {
  // 构建线性图：n1 -> n2 -> n3
  auto n1 = graph_->AddNode("n1", "Op1");
  auto n2 = graph_->AddNode("n2", "Op2");
  auto n3 = graph_->AddNode("n3", "Op3");
  graph_->AddEdge(n1, 0, n2, 0);
  graph_->AddEdge(n2, 0, n3, 0);

  StreamAllocConfig config{-1, 0, 0};
  DagStreamAllocator::ByPathCover(*graph_, config);

  EXPECT_EQ(config.required_streams, 1);
}

TEST_F(DagStreamAllocatorTest, ByPathCover_MultiBranchGraph_ReturnsCorrectStreamCount) {
  // 构建多分支图：n1 -> {n2, n3} -> n4
  auto n1 = graph_->AddNode("n1", "Op1");
  auto n2 = graph_->AddNode("n2", "Op2");
  auto n3 = graph_->AddNode("n3", "Op3");
  auto n4 = graph_->AddNode("n4", "Op4");
  graph_->AddEdge(n1, 0, n2, 0);
  graph_->AddEdge(n1, 0, n3, 0);
  graph_->AddEdge(n2, 0, n4, 0);
  graph_->AddEdge(n3, 0, n4, 0);

  StreamAllocConfig config{-1, 0, 0};
  DagStreamAllocator::ByPathCover(*graph_, config);

  EXPECT_GE(config.required_streams, 1);
  EXPECT_LE(config.required_streams, 4);
}

TEST_F(DagStreamAllocatorTest, ByPathCover_EmptyGraph_ReturnsZero) {
  StreamAllocConfig config{-1, 0, 0};
  DagStreamAllocator::ByPathCover(*graph_, config);

  EXPECT_EQ(config.required_streams, 0);
}

TEST_F(DagStreamAllocatorTest, ByPathCover_WithStreamLimit_RespectsLimit) {
  auto n1 = graph_->AddNode("n1", "Op1");
  auto n2 = graph_->AddNode("n2", "Op2");
  auto n3 = graph_->AddNode("n3", "Op3");
  auto n4 = graph_->AddNode("n4", "Op4");
  graph_->AddEdge(n1, 0, n2, 0);
  graph_->AddEdge(n2, 0, n3, 0);
  graph_->AddEdge(n3, 0, n4, 0);

  StreamAllocConfig config{2, 0, 0};  // max_stream_id=2，对应3个物理流
  DagStreamAllocator::ByPathCover(*graph_, config);

  EXPECT_LE(config.required_streams, 3);
}

TEST_F(DagStreamAllocatorTest, ByPathCover_DataNetOutputNodes_AssignedStreamZero) {
  auto data = graph_->AddNode("data", "Data");
  auto op = graph_->AddNode("op", "Op");
  auto netoutput = graph_->AddNode("netoutput", "NetOutput");
  graph_->AddEdge(data, 0, op, 0);
  graph_->AddEdge(op, 0, netoutput, 0);

  StreamAllocConfig config{-1, 0, 0};
  DagStreamAllocator::ByPathCover(*graph_, config);

  EXPECT_EQ(data->GetStreamId(), 0);
  EXPECT_EQ(netoutput->GetStreamId(), 0);
}

}  // namespace test
}  // namespace minidag
```

- [ ] **Step 2: Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_test.cc
git commit -m "test(minidag): add dag_stream_allocator_test for ByPathCover algorithm"
```

---

### Task 11: 测试设计 - dag_cv_stream_merger_test.cc

**Files:**
- Create: `tests/ge/ut/ge/graph/build/dag/dag_cv_stream_merger_test.cc`

- [ ] **Step 1: 创建测试文件**

```cpp
#include <gtest/gtest.h>
#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_cv_stream_merger.h"

namespace minidag {
namespace test {

class CvStreamMergerTest : public testing::Test {
 protected:
  void SetUp() override {
    dag_ = std::make_shared<DAGGraph>("test");
    options_.physical_stream_limit = 8;
  }
  std::shared_ptr<DAGGraph> dag_;
  CvStreamMergeOptions options_;
};

TEST_F(CvStreamMergerTest, Merge_RespectsPhysicalStreamLimit) {
  // 模拟10条逻辑流路径
  std::vector<std::vector<int32_t>> logical_routes;
  for (int i = 0; i < 10; ++i) {
    logical_routes.push_back({i});
  }

  options_.physical_stream_limit = 4;
  CvStreamMerger merger(options_);
  std::vector<int32_t> logical_to_physical;

  auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);

  EXPECT_EQ(status, graphStatus::SUCCESS);
  EXPECT_EQ(logical_to_physical.size(), 10);

  // 验证物理流索引不超过限制
  for (auto physical_idx : logical_to_physical) {
    EXPECT_LT(physical_idx, 4);
  }
}

TEST_F(CvStreamMergerTest, Strategy3VsStrategy4_CompareResults) {
  std::vector<std::vector<int32_t>> logical_routes = {{0}, {1}, {2}, {3}, {4}, {5}};
  std::vector<int32_t> logical_to_physical_3;
  std::vector<int32_t> logical_to_physical_4;

  options_.strategy = CvStreamMergeStrategy::kStrategy3;
  CvStreamMerger merger3(options_);
  merger3.Merge(*dag_, logical_routes, logical_to_physical_3);

  options_.strategy = CvStreamMergeStrategy::kStrategy4;
  CvStreamMerger merger4(options_);
  merger4.Merge(*dag_, logical_routes, logical_to_physical_4);

  // 验证两种策略都成功
  EXPECT_EQ(logical_to_physical_3.size(), 6);
  EXPECT_EQ(logical_to_physical_4.size(), 6);
}

TEST_F(CvStreamMergerTest, EmptyRoutes_ReturnsSuccess) {
  std::vector<std::vector<int32_t>> logical_routes;
  std::vector<int32_t> logical_to_physical;

  CvStreamMerger merger(options_);
  auto status = merger.Merge(*dag_, logical_routes, logical_to_physical);

  EXPECT_EQ(status, graphStatus::SUCCESS);
  EXPECT_TRUE(logical_to_physical.empty());
}

}  // namespace test
}  // namespace minidag
```

- [ ] **Step 2: Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_cv_stream_merger_test.cc
git commit -m "test(minidag): add dag_cv_stream_merger_test for stream merge strategy"
```

---

### Task 12: 测试设计 - dag_stream_devide_test.cc

**Files:**
- Create: `tests/ge/ut/ge/graph/build/dag/dag_stream_devide_test.cc`

- [ ] **Step 1: 创建测试文件**

```cpp
#include <gtest/gtest.h>
#include "graph/build/dag/dag_stream_devide.h"

namespace {

class HopcroftKarpTest : public testing::Test {
 protected:
  void SetUp() override {}
};

TEST_F(HopcroftKarpTest, MinStream_SimpleGraph_ReturnsCorrectCover) {
  // 5个节点，2条边：1->2, 2->3
  Hopcroft_Karp hk(5);
  hk.add_edge(1, 2 + 5, 1);  // u -> v + node_num
  hk.add_edge(2, 3 + 5, 1);

  int cover = hk.min_stream();
  auto routes = hk.get_route();

  // 最小路径覆盖数 = 节点数 - 最大匹配数 = 5 - 2 = 3
  EXPECT_EQ(cover, 3);
  EXPECT_EQ(routes.size(), 3);
}

TEST_F(HopcroftKarpTest, GetRoute_ReturnsValidPaths) {
  Hopcroft_Karp hk(3);
  hk.add_edge(1, 2 + 3, 1);

  hk.min_stream();
  auto routes = hk.get_route();

  // 验证路径覆盖所有节点
  std::set<int> covered_nodes;
  for (const auto& route : routes) {
    for (int node_id : route) {
      covered_nodes.insert(node_id);
    }
  }
  EXPECT_EQ(covered_nodes.size(), 3);
}

TEST_F(HopcroftKarpTest, SingleNode_ReturnsOnePath) {
  Hopcroft_Karp hk(1);

  int cover = hk.min_stream();
  auto routes = hk.get_route();

  EXPECT_EQ(cover, 1);
  EXPECT_EQ(routes.size(), 1);
  EXPECT_EQ(routes[0].size(), 1);
}

TEST_F(HopcroftKarpTest, EmptyGraph_NoCrash) {
  Hopcroft_Karp hk(0);

  int cover = hk.min_stream();
  auto routes = hk.get_route();

  EXPECT_EQ(cover, 0);
  EXPECT_TRUE(routes.empty());
}

}  // namespace
```

- [ ] **Step 2: Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_stream_devide_test.cc
git commit -m "test(minidag): add dag_stream_devide_test for Hopcroft_Karp algorithm"
```

---

### Task 13: 运行 UT 测试验证

- [ ] **Step 1: 编译 UT 测试**

Run: `bash build.sh --ge_ut -j8`

Expected: 编译成功，生成测试可执行文件

- [ ] **Step 2: 运行 dag 相关测试**

Run: `cd output/ge_ut && ctest -R dag -V`

Expected: 所有 dag 相关测试通过

如果测试失败，检查错误信息并修复。

---

### Task 14: 最终集成验证

- [ ] **Step 1: 运行现有 UT/ST 回归测试**

Run: `bash build.sh --ge_ut --ge_st -j8 && cd output && ctest`

Expected: 所有现有测试通过（确保兼容性）

- [ ] **Step 2: 验证 Pass 开关行为**

验证逻辑：
- 默认情况（未设置 `ge.autoMultistreamParallelMode`）：Pass 跳过，不影响编译流程
- 设置 `ge.autoMultistreamParallelMode=dag_multi_stream`：Pass 执行 ByPathCover

- [ ] **Step 3: 验证环境变量**

测试环境变量：
```bash
export MINIDAG_STREAM_LIMIT=4
export MINIDAG_MERGE_STRATEGY=strategy4
```

验证日志输出包含环境变量读取信息。

- [ ] **Step 4: 最终 Commit**

```bash
git status
git log --oneline -10
```

确认所有变更已提交。

---

## Self-Review Checklist

**完成后自检**：

### 1. Spec Coverage

- ✅ FR1.1（Hopcroft_Karp）: Task 1, 12
- ✅ FR1.2（ByPathCover）: Task 4, 5, 10
- ✅ FR2.1-2.3（CvStreamMerger）: Task 2, 3, 11
- ✅ FR3.1-3.4（Pass 集成）: Task 6
- ✅ F4（测试框架）: Task 10, 11, 12

### 2. Placeholder Scan

- ✅ 无"TBD"、"TODO"、"implement later"
- ✅ 所有代码步骤都有完整实现
- ✅ 所有命令都有预期输出

### 3. Type Consistency

- ✅ `StreamAllocConfig` 字段定义（Task 4）与使用（Task 5, 6）一致
- ✅ `CvStreamMergeStrategy` 枚举（Task 2）与使用（Task 4, 5, 6）一致
- ✅ `Hopcroft_Karp` 类方法（Task 1）与调用（Task 5）一致
- ✅ `DAGNode::GetTopoId()`（Task 7）与调用（Task 5）一致

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-05-13-minidag-stream-algorithm-migration.md`.

**Two execution options:**

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**