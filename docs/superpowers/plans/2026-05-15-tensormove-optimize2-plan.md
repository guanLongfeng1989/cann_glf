# TensorMove 消除优化二期 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 扩展现有 `TensorMoveDeletePass`，支持场景一（variable/const 等特殊源节点下的 TM 消除）和场景二（源节点出多引用到多个 TensorMove），并通过新增的读写冲突检查和内存排布冲突检查保证安全性。

**Architecture:** 修改 `tensor_move_delete_pass.cc` 的 3 条现有规则 + 新增 2 条规则；在 `mem_rw_conflict_optimize.cc` 和 `mem_layout_conflict_util.cc` 中新增对外判断接口；在 `graph_manager.cc` 中新增一行初始化调用。

**Tech Stack:** C++14, GE 图编译器框架, GE_ASSERT/GELOG 宏体系

**涉及文件:**
- 新建: `compiler/graph/optimize/mem_rw_conflict_optimize.h`
- 修改: `compiler/graph/optimize/mem_rw_conflict_optimize.cc` — 暴露接口
- 修改: `compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.h` — 声明
- 修改: `compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.cc` — 实现
- 修改: `compiler/graph/manager/graph_manager.cc` — 初始化调用
- 修改: `compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc` — Rule 修改
- 修改: `tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc` — 测试

---

### Task 1: 新建 mem_rw_conflict_optimize.h 头文件

**Files:**
- Create: `compiler/graph/optimize/mem_rw_conflict_optimize.h`

- [ ] **Step 1: 创建头文件**

```cpp
#ifndef GE_GRAPH_OPTIMIZE_MEM_RW_CONFLICT_OPTIMIZE_H_
#define GE_GRAPH_OPTIMIZE_MEM_RW_CONFLICT_OPTIMIZE_H_

#include "graph/compute_graph.h"

namespace ge {

Status InitRWConflictCheck(const ComputeGraphPtr &compute_graph);

bool WouldDeleteTensorMoveCauseRWConflict(
    const NodePtr &src_node, uint32_t src_out_idx,
    const NodePtr &tm_succ, uint32_t tm_succ_in_idx);

}  // namespace ge

#endif  // GE_GRAPH_OPTIMIZE_MEM_RW_CONFLICT_OPTIMIZE_H_
```

- [ ] **Step 2: 提交**

```bash
git add compiler/graph/optimize/mem_rw_conflict_optimize.h
git commit -m "feat: add mem_rw_conflict_optimize header with InitRWConflictCheck and WouldDeleteTensorMoveCauseRWConflict declarations"
```

---

### Task 2: 实现 InitRWConflictCheck 和 WouldDeleteTensorMoveCauseRWConflict

**Files:**
- Modify: `compiler/graph/optimize/mem_rw_conflict_optimize.cc`

- [ ] **Step 1: 在 mem_rw_conflict_optimize.cc 末尾的 `namespace ge {` 块中添加实现**

在文件末尾 `}  // namespace ge` 之前（约 1053 行），已有 `GraphOptimize::CheckRWConflict` 和 `GraphOptimize::HandleMemoryRWConflict`。在其后添加两个新函数。

将匿名命名空间中已有的内部函数复用：`ReInit()`, `MarkRefRelations()`, `MarkRWTypeForAllSubgraph()`, `GetOutputRWTypeByIndex()`, `GetInputRWTypeByIndex()`, `GetConflictResultBetweenNode()`。

```cpp
// 添加到 mem_rw_conflict_optimize.cc 末尾，位于 namespace ge { 内部，// namespace ge 注释之前

#include "graph/optimize/mem_rw_conflict_optimize.h"

Status InitRWConflictCheck(const ComputeGraphPtr &compute_graph) {
  ReInit();
  GE_CHECK_NOTNULL(compute_graph);
  GE_CHK_STATUS(MarkRefRelations(compute_graph),
                "Mark ref relations failed for %s", compute_graph->GetName().c_str());
  const auto &sub_graph_vec = compute_graph->GetAllSubgraphs();
  if (sub_graph_vec.empty()) {
    return SUCCESS;
  }
  return MarkRWTypeForAllSubgraph(sub_graph_vec);
}

bool WouldDeleteTensorMoveCauseRWConflict(
    const NodePtr &src_node, uint32_t src_out_idx,
    const NodePtr &tm_succ, uint32_t tm_succ_in_idx) {
  if ((src_node == nullptr) || (src_node->GetOpDesc() == nullptr) ||
      (tm_succ == nullptr) || (tm_succ->GetOpDesc() == nullptr)) {
    GELOGW("WouldDeleteTensorMoveCauseRWConflict got null input, conservatively report conflict.");
    return true;
  }

  auto out_rw_type = GetOutputRWTypeByIndex(src_node, src_out_idx, true);
  auto in_rw_type = GetInputRWTypeByIndex(tm_succ, tm_succ_in_idx, true);

  auto result = GetConflictResultBetweenNode(out_rw_type, in_rw_type);
  if (result != ConflictResult::DO_NOTHING) {
    GELOGI("Delete TM would cause RW conflict: src %s(out:%u) rw=%s -> succ %s(in:%u) rw=%s.",
           src_node->GetName().c_str(), src_out_idx, OutputRWTypeToSerialString(out_rw_type).c_str(),
           tm_succ->GetName().c_str(), tm_succ_in_idx, InputRWTypeToSerialString(in_rw_type).c_str());
    return true;
  }
  return false;
}
```

注意：`GetOutputRWTypeByIndex` 和 `GetInputRWTypeByIndex`（及 `GetConflictResultBetweenNode`、`OutputRWTypeToSerialString`、`InputRWTypeToSerialString`）目前定义在匿名命名空间中。需要将它们**移动到 `namespace ge {` 中**（保持文件底部 `namespace ge {` 块的存在），或者改为在匿名命名空间中定义、在 `ge` 命名空间中暴露调用。

最简单的方案：在匿名命名空间末尾（`}  // namespace` 约 933 行）之前，新增函数。这些函数在命名空间内可以访问匿名命名空间的所有符号。

- [ ] **Step 2: 提交**

```bash
git add compiler/graph/optimize/mem_rw_conflict_optimize.cc
git commit -m "feat: add InitRWConflictCheck and WouldDeleteTensorMoveCauseRWConflict to mem_rw_conflict_optimize"
```

---

### Task 3: 实现 WouldDeleteTensorMoveCauseMemConflict

**Files:**
- Modify: `compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.h`
- Modify: `compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.cc`

- [ ] **Step 1: 在头文件 MemLayoutConflictUtil 结构体中添加声明**

在 `mem_layout_conflict_util.h` 的第 122 行附近（`IsCtrlNodeSubgraphExistMemConflictSymbol` 之后，`private:` 之前）添加：

```cpp
  static bool WouldDeleteTensorMoveCauseMemConflict(
      const NodePtr &src_node, int32_t src_out_idx,
      const NodePtr &tm_succ_node, int32_t tm_succ_in_idx,
      const ComputeGraphPtr &graph);
```

- [ ] **Step 2: 在 .cc 文件中实现**

在 `mem_layout_conflict_util.cc` 中添加实现。需要新增轻量级锚点属性获取辅助函数，复用现有 `IsContinuousInput`、`IsNoPaddingContinuousInput`、`IsContinuousOutput`、`IsNoPaddingContinuousOutput`、`IsConst`、`AllRealInputsAreTheSameOutAnchor`、`GetAllRealInPeer`、`GetAllOutAnchors` 等函数。

在匿名命名空间中添加辅助函数：

```cpp
// 获取单个输入锚点的属性类型 —— 轻量版，复用现有 Is* 判断函数
TypeVector GetAnchorInputTypes(const NodePtr &node, int32_t in_idx, const ComputeGraphPtr &graph) {
  TypeVector types;
  if (node == nullptr || graph == nullptr) return types;

  // 子图 NetOutput 用户输出
  if (node->GetType() == NETOUTPUT && NodeUtils::IsNodeInRootGraph(node)) {
    types.emplace_back(ANCHOR_ATTR_USER_MEMORY_OUTPUT);
  }

  if (IsContinuousInput(node)) {
    types.emplace_back(ANCHOR_ATTR_CONTINUOUS_INPUT);
  }
  if (IsNoPaddingContinuousInput(node)) {
    types.emplace_back(ANCHOR_ATTR_NOPADDING_CONTINUOUS_INPUT);
  }

  // RTS 特殊内存类型
  int64_t mem_type = GetAnchorMemType(node, kIn, static_cast<uint32_t>(in_idx));
  if (mem_type != RT_MEMORY_DEFAULT) {
    types.emplace_back(ANCHOR_ATTR_RTS_SPECIAL_TYPE_INPUT);
  }

  if (types.empty()) {
    types.emplace_back(ANCHOR_ATTR_NORMAL_INPUT);
  }
  return types;
}

// 获取单个输出锚点的属性类型 —— 轻量版
TypeVector GetAnchorOutputTypes(const NodePtr &node, int32_t out_idx, const ComputeGraphPtr &graph) {
  TypeVector types;
  if (node == nullptr || graph == nullptr) return types;

  // 根图 DATA 节点 → 用户输入
  if (node->GetType() == DATA && NodeUtils::IsNodeInRootGraph(node)) {
    types.emplace_back(ANCHOR_ATTR_USER_MEMORY_INPUT);
  }

  // 不可变地址输出
  if (IsConst(node) || OpTypeUtils::IsVariableNode(node->GetType())) {
    types.emplace_back(ANCHOR_ATTR_IMMUTABLE_ADDRESS_OUTPUT);
  }

  if (IsContinuousOutput(node)) {
    types.emplace_back(ANCHOR_ATTR_CONTINUOUS_OUTPUT);
  }
  if (IsNoPaddingContinuousOutput(node)) {
    types.emplace_back(ANCHOR_ATTR_NOPADDING_CONTINUOUS_OUTPUT);
  }

  if (types.empty()) {
    types.emplace_back(ANCHOR_ATTR_NORMAL_OUTPUT);
  }
  return types;
}

// 绝对冲突对集合（IMMUTABLE_ADDRESS_OUTPUT + CONTINUOUS_INPUT 等）
bool IsAbsoluteConflict(const AnchorAttribute src_type, const AnchorAttribute succ_type) {
  static const std::set<std::pair<int, int>> kAbsoluteConflicts = {
    {ANCHOR_ATTR_IMMUTABLE_ADDRESS_OUTPUT, ANCHOR_ATTR_CONTINUOUS_INPUT},
    {ANCHOR_ATTR_IMMUTABLE_ADDRESS_OUTPUT, ANCHOR_ATTR_RTS_SPECIAL_TYPE_INPUT},
    {ANCHOR_ATTR_USER_MEMORY_INPUT, ANCHOR_ATTR_CONTINUOUS_INPUT},
    {ANCHOR_ATTR_USER_MEMORY_INPUT, ANCHOR_ATTR_RTS_SPECIAL_TYPE_INPUT},
    {ANCHOR_ATTR_USER_MEMORY_INPUT, ANCHOR_ATTR_UNSUPPORTED_ADDRESS_REFRESH_OPERATOR_INPUT},
  };
  return kAbsoluteConflicts.count({static_cast<int>(src_type), static_cast<int>(succ_type)}) > 0;
}
```

然后在 `namespace ge {` 中实现主函数。由于 `MemLayoutConflictUtil` 的方法需要在 `ge` 命名空间内定义，添加：

```cpp
bool MemLayoutConflictUtil::WouldDeleteTensorMoveCauseMemConflict(
    const NodePtr &src_node, int32_t src_out_idx,
    const NodePtr &tm_succ_node, int32_t tm_succ_in_idx,
    const ComputeGraphPtr &graph) {
  if ((src_node == nullptr) || (tm_succ_node == nullptr) || (graph == nullptr)) {
    GELOGW("WouldDeleteTensorMoveCauseMemConflict got null input, conservatively report conflict.");
    return true;
  }

  auto src_types  = GetAnchorOutputTypes(src_node, src_out_idx, graph);
  auto succ_types = GetAnchorInputTypes(tm_succ_node, tm_succ_in_idx, graph);

  // Step 1: 检查绝对冲突
  for (const auto &st : src_types) {
    for (const auto &tt : succ_types) {
      if (IsAbsoluteConflict(st, tt)) {
        GELOGI("Mem layout conflict (absolute): %s(out:%d) -> %s(in:%d), types %d->%d.",
               src_node->GetName().c_str(), src_out_idx,
               tm_succ_node->GetName().c_str(), tm_succ_in_idx,
               static_cast<int>(st), static_cast<int>(tt));
        return true;
      }
    }
  }

  // Step 2: 检查 IMMUTABLE × NOPADDING_CONTINUOUS_INPUT
  bool src_is_immutable = std::any_of(src_types.begin(), src_types.end(), [](AnchorAttribute t) {
    return t == ANCHOR_ATTR_IMMUTABLE_ADDRESS_OUTPUT;
  });
  bool succ_is_nopadding_continuous_in = std::any_of(succ_types.begin(), succ_types.end(), [](AnchorAttribute t) {
    return t == ANCHOR_ATTR_NOPADDING_CONTINUOUS_INPUT;
  });
  if (src_is_immutable && succ_is_nopadding_continuous_in) {
    if (!AllRealInputsAreTheSameOutAnchor(tm_succ_node)) {
      GELOGI("Mem layout conflict: immutable output -> nopadding continuous input, not all real inputs share same out anchor.");
      return true;
    }
  }

  // Step 3: 检查 USER_MEMORY_INPUT × NOPADDING_CONTINUOUS_INPUT
  bool src_is_user_input = std::any_of(src_types.begin(), src_types.end(), [](AnchorAttribute t) {
    return t == ANCHOR_ATTR_USER_MEMORY_INPUT;
  });
  if (src_is_user_input && succ_is_nopadding_continuous_in) {
    if (!AllRealInputsAreTheSameOutAnchor(tm_succ_node)) {
      GELOGI("Mem layout conflict: user input -> nopadding continuous input, not all real inputs share same out anchor.");
      return true;
    }
  }

  // Step 4: 检查连续输出 → 连续输入排列兼容性
  bool src_is_continuous_out = std::any_of(src_types.begin(), src_types.end(), [](AnchorAttribute t) {
    return t == ANCHOR_ATTR_CONTINUOUS_OUTPUT || t == ANCHOR_ATTR_NOPADDING_CONTINUOUS_OUTPUT;
  });
  bool succ_is_continuous_in = std::any_of(succ_types.begin(), succ_types.end(), [](AnchorAttribute t) {
    return t == ANCHOR_ATTR_CONTINUOUS_INPUT || t == ANCHOR_ATTR_NOPADDING_CONTINUOUS_INPUT;
  });
  if (src_is_continuous_out && succ_is_continuous_in) {
    if (!IsSameOrPartialSame(GetAllOutAnchors(src_node),
                              GetAllRealInPeer(tm_succ_node))) {
      GELOGI("Mem layout conflict: continuous output -> continuous input, arrangement incompatible.");
      return true;
    }
  }

  return false;
}
```

注意：`IsSameOrPartialSame` 需要确认是否已在 `.cc` 文件中定义。如未定义，可作为 Task 3 的子步骤添加（简单的排列匹配逻辑）。

- [ ] **Step 3: 提交**

```bash
git add compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.h
git add compiler/graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.cc
git commit -m "feat: add WouldDeleteTensorMoveCauseMemConflict to MemLayoutConflictUtil"
```

---

### Task 4: 在 graph_manager.cc 中接入 InitRWConflictCheck

**Files:**
- Modify: `compiler/graph/manager/graph_manager.cc`

- [ ] **Step 1: 添加 include**

在文件头部 include 区域（搜索其他 `graph/optimize/` include 所在位置）添加：

```cpp
#include "graph/optimize/mem_rw_conflict_optimize.h"
```

- [ ] **Step 2: 在 OptimizeTensorMove 函数中添加初始化调用**

`OptimizeTensorMove` 函数在 `graph_manager.cc:419`。在第 420 行 `NamesToPass names_to_passes;` 之前插入：

```cpp
Status OptimizeTensorMove(ge::ComputeGraphPtr &compute_graph) {
  GE_CHK_STATUS(InitRWConflictCheck(compute_graph),  // ← 新增行
                "Init RW conflict check failed before TensorMove optimization.");

  NamesToPass names_to_passes;
  TensorMoveDeletePass tensor_move_delete_pass;
  // ... 余下不变
```

即完整变为：

```cpp
Status OptimizeTensorMove(ge::ComputeGraphPtr &compute_graph) {
  GE_CHK_STATUS(InitRWConflictCheck(compute_graph),
                "Init RW conflict check failed before TensorMove optimization.");

  NamesToPass names_to_passes;
  TensorMoveDeletePass tensor_move_delete_pass;

  names_to_passes.emplace_back("TensorMoveDeletePass", &tensor_move_delete_pass);
  GE_TRACE_START(names_to_passes);
  auto ret = GEPass(compute_graph).Run(names_to_passes);
  GE_COMPILE_TRACE_TIMESTAMP_END(names_to_passes, "TensorMoveDeletePass");
  if (ret != SUCCESS) {
    GELOGE(ret, "[Run][GEPasses] optimize for tensor move failed, ret:%d.", ret);
    return ret;
  }

  return SUCCESS;
}
```

- [ ] **Step 3: 提交**

```bash
git add compiler/graph/manager/graph_manager.cc
git commit -m "feat: call InitRWConflictCheck before TensorMove optimization"
```

---

### Task 5: 修改 Rule 1 — 放宽 IsSourceNodeSpecial 限制

**Files:**
- Modify: `compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc`

- [ ] **Step 1: 添加辅助函数 WouldTMSuccessorsOverwriteSource**

在 `IsSourceNodeSpecial` 函数之后（约 62 行之后），`JumpOutFromSubDataToTraceSource` 之前，添加：

```cpp
/**
 * @brief 检查 TensorMove 的任一后继节点是否会通过 Inplace/Atomic 写回源内存
 * @return true  至少一个后继会覆写源内存
 * @return false 所有后继都不会覆写源内存
 */
bool WouldTMSuccessorsOverwriteSource(const TensorMoveDeleteContext &ctx) {
  const auto &tm = ctx.tensor_move;
  const auto tm_out = tm->GetOutDataAnchor(0);
  if (tm_out == nullptr) return true;  // 保守

  for (const auto *succ_in : tm_out->GetPeerInDataAnchorsPtr()) {
    if (succ_in == nullptr) continue;
    const auto succ = succ_in->GetOwnerNode();
    if (succ == nullptr) continue;
    if (WillNodeOverwriteSourceMemory(succ, succ_in->GetIdx())) {
      GELOGI("TM %s successor %s(in:%d) overwrites source memory, cannot delete.",
             tm->GetName().c_str(), succ->GetName().c_str(), succ_in->GetIdx());
      return true;
    }
  }
  return false;
}
```

- [ ] **Step 2: 修改 CheckPathToSourceNodeValid**

定位到第 784-788 行的 `if (IsSourceNodeSpecial(source_node))` 块，修改为：

```cpp
  if (IsSourceNodeSpecial(source_node)) {
    if (!WouldTMSuccessorsOverwriteSource(ctx)) {
      GELOGI("Source node %s of TensorMove %s is special but no successor overwrites source, allow deletion check.",
             source_node->GetName().c_str(), ctx.tensor_move->GetName().c_str());
      return true;  // 放行，由后续 Rule4/Rule5 进一步把关
    }
    GELOGD("Source node %s of TensorMove %s is special and successor overwrites source, cannot delete.",
           source_node->GetName().c_str(), ctx.tensor_move->GetName().c_str());
    return false;
  }
```

注意：`WouldTMSuccessorsOverwriteSource` 需要声明在 `DeleteRule CheckPathToSourceNodeValid` 之前。将其放在匿名命名空间中即可。

- [ ] **Step 3: 提交**

```bash
git add compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc
git commit -m "feat: relax IsSourceNodeSpecial rule — allow deletion when no successor overwrites source memory"
```

---

### Task 6: 修改 Rule 3 — 移除对旁路 TM 的硬拒绝

**Files:**
- Modify: `compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc`

- [ ] **Step 1: 修改 IsSiblingConsumerDeletable**

定位到 `IsSiblingConsumerDeletable` 函数（约 378 行），第 390 行附近：

```cpp
  if (IsTensorMove(sibling_node) || (sibling_node->GetType() == NETOUTPUT) ||
      NodeUtils::IsMultiBranchControlFlowOp(sibling_node)) {
```

修改为（移除 `IsTensorMove(sibling_node) ||`）：

```cpp
  if ((sibling_node->GetType() == NETOUTPUT) ||
      NodeUtils::IsMultiBranchControlFlowOp(sibling_node)) {
```

- [ ] **Step 2: 更新日志信息**

在同一函数中，第 392 行附近的日志信息也同步修改：

```cpp
    GELOGI("Sibling consumer %s(type %s) is NetOutput/control-flow, not supported by "
           "multi-consumer delete rule of tensor move %s.",
```

将这行的 `TensorMove/NetOutput/control-flow` 改为 `NetOutput/control-flow`。

- [ ] **Step 3: 提交**

```bash
git add compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc
git commit -m "feat: remove TensorMove sibling rejection — allow TM siblings as read-only consumers"
```

---

### Task 7: 添加 Rule 4 — 读写冲突检查

**Files:**
- Modify: `compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc`

- [ ] **Step 1: 添加 include**

在文件头部 include 区域添加：

```cpp
#include "graph/optimize/mem_rw_conflict_optimize.h"
#include "graph/optimize/mem_layout_conflict_optimize/mem_layout_conflict_util.h"
```

- [ ] **Step 2: 添加 Rule 4 函数**

在 `CheckSinglePath` 规则之后（约 815 行），`RollbackAddedControlEdges` 之前，添加：

```cpp
DeleteRule CheckRWConflictOnDelete = [](const TensorMoveDeleteContext &ctx) {
  const auto &tm = ctx.tensor_move;
  auto *tm_in = tm->GetInDataAnchor(0);
  auto *tm_out = tm->GetOutDataAnchor(0);
  if ((tm_in == nullptr) || (tm_out == nullptr)) return false;

  auto *peer_out = tm_in->GetPeerOutAnchor();
  if (peer_out == nullptr) return false;
  auto src_node = peer_out->GetOwnerNode();
  if (src_node == nullptr) return false;
  uint32_t src_out_idx = static_cast<uint32_t>(peer_out->GetIdx());

  for (const auto *succ_in : tm_out->GetPeerInDataAnchorsPtr()) {
    if (succ_in == nullptr) continue;
    auto tm_succ = succ_in->GetOwnerNode();
    if (tm_succ == nullptr) continue;
    if (WouldDeleteTensorMoveCauseRWConflict(
            src_node, src_out_idx, tm_succ,
            static_cast<uint32_t>(succ_in->GetIdx()))) {
      GELOGI("Keep TM %s: RW conflict between %s(out:%u) and %s(in:%d).",
             tm->GetName().c_str(), src_node->GetName().c_str(), src_out_idx,
             tm_succ->GetName().c_str(), succ_in->GetIdx());
      return false;
    }
  }
  return true;
};
```

- [ ] **Step 3: 将 Rule 4 加入规则链**

在 `Run` 方法（约 906 行）的 rules 列表中，将 `CheckRWConflictOnDelete` 加入 `CheckSinglePath` 之后：

```cpp
  std::vector<DeleteRule> rules = {
    CheckPathToSourceNodeValid,
    CheckSourceNodeReuse,
    CheckSinglePath,
    CheckRWConflictOnDelete
  };
```

- [ ] **Step 4: 提交**

```bash
git add compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc
git commit -m "feat: add Rule 4 RW conflict check before TensorMove deletion"
```

---

### Task 8: 添加 Rule 5 — 内存排布冲突检查

**Files:**
- Modify: `compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc`

- [ ] **Step 1: 添加 Rule 5 函数**

在 `CheckRWConflictOnDelete` 之后添加：

```cpp
DeleteRule CheckMemLayoutConflictOnDelete = [](const TensorMoveDeleteContext &ctx) {
  const auto &tm = ctx.tensor_move;
  auto *tm_in = tm->GetInDataAnchor(0);
  auto *tm_out = tm->GetOutDataAnchor(0);
  if ((tm_in == nullptr) || (tm_out == nullptr)) return false;

  auto *peer_out = tm_in->GetPeerOutAnchor();
  if (peer_out == nullptr) return false;
  auto src_node = peer_out->GetOwnerNode();
  if (src_node == nullptr) return false;
  int32_t src_out_idx = peer_out->GetIdx();

  auto graph = src_node->GetOwnerComputeGraph();
  if (graph == nullptr) return false;

  for (const auto *succ_in : tm_out->GetPeerInDataAnchorsPtr()) {
    if (succ_in == nullptr) continue;
    auto tm_succ = succ_in->GetOwnerNode();
    if (tm_succ == nullptr) continue;
    if (MemLayoutConflictUtil::WouldDeleteTensorMoveCauseMemConflict(
            src_node, src_out_idx, tm_succ, succ_in->GetIdx(), graph)) {
      GELOGI("Keep TM %s: mem layout conflict between %s(out:%d) and %s(in:%d).",
             tm->GetName().c_str(), src_node->GetName().c_str(), src_out_idx,
             tm_succ->GetName().c_str(), succ_in->GetIdx());
      return false;
    }
  }
  return true;
};
```

- [ ] **Step 2: 将 Rule 5 加入规则链**

```cpp
  std::vector<DeleteRule> rules = {
    CheckPathToSourceNodeValid,
    CheckSourceNodeReuse,
    CheckSinglePath,
    CheckRWConflictOnDelete,
    CheckMemLayoutConflictOnDelete
  };
```

- [ ] **Step 3: 提交**

```bash
git add compiler/graph/passes/standard_optimize/tensor_move_delete_pass.cc
git commit -m "feat: add Rule 5 memory layout conflict check before TensorMove deletion"
```

---

### Task 9: 编写单元测试

**Files:**
- Modify: `tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc`

- [ ] **Step 1: 查看现有测试框架了解结构**

```bash
grep -n "TEST_F\|TEST(" tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc | tail -20
```

- [ ] **Step 2: 添加 Scenario 1 测试 — variable → TM → 纯读后继，TM 可删除**

```cpp
TEST_F(TensorMoveDeletePassTest, DeleteTMWhenSourceIsVariableAndSuccIsReadOnly) {
  // variable -> TensorMove -> Relu (纯读，不覆写)
  ge::OpDescBuilder var_builder("var", VARIABLE);
  auto var_desc = var_builder.AddOutput("y", CreateTensorDesc()).Build();
  auto var_node = CreateNode(var_desc, graph_);

  ge::OpDescBuilder tm_builder("tensormove", TENSORMOVE);
  auto tm_desc = tm_builder.AddInput("x", CreateTensorDesc())
                            .AddOutput("y", CreateTensorDesc())
                            .Build();
  auto tm_node = CreateNode(tm_desc, graph_);

  ge::OpDescBuilder relu_builder("relu", RELU);
  auto relu_desc = relu_builder.AddInput("x", CreateTensorDesc())
                              .AddOutput("y", CreateTensorDesc())
                              .Build();
  auto relu_node = CreateNode(relu_desc, graph_);

  GraphUtils::AddEdge(var_node->GetOutDataAnchor(0), tm_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(tm_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));

  ASSERT_EQ(graph_->GetDirectNodesSize(), 3);

  TensorMoveDeletePass pass;
  NodePtr tm_ptr = tm_node;
  ASSERT_EQ(pass.Run(tm_ptr), SUCCESS);

  // 验证 TensorMove 被删除
  ASSERT_EQ(graph_->GetDirectNodesSize(), 2);
  // 验证 variable 直接连到 relu
  auto relu_in_peer = relu_node->GetInDataAnchor(0)->GetPeerOutAnchor();
  ASSERT_NE(relu_in_peer, nullptr);
  ASSERT_EQ(relu_in_peer->GetOwnerNode(), var_node);
}
```

- [ ] **Step 3: 添加 Scenario 1 测试 — variable → TM → Assign(写回)，TM 保留**

```cpp
TEST_F(TensorMoveDeletePassTest, KeepTMWhenSourceIsVariableAndSuccOverwritesSource) {
  // variable -> TensorMove -> Assign (INPLACE 写回)
  ge::OpDescBuilder var_builder("var", VARIABLE);
  auto var_desc = var_builder.AddOutput("y", CreateTensorDesc()).Build();
  auto var_node = CreateNode(var_desc, graph_);

  ge::OpDescBuilder tm_builder("tensormove", TENSORMOVE);
  auto tm_desc = tm_builder.AddInput("x", CreateTensorDesc())
                            .AddOutput("y", CreateTensorDesc())
                            .Build();
  auto tm_node = CreateNode(tm_desc, graph_);

  // 创建一个带 INPLACE_SUPPORT_INPUT_INDEX 属性的后继
  ge::OpDescBuilder assign_builder("assign", ASSIGN);
  auto assign_output_desc = CreateTensorDesc();
  AttrUtils::SetInt(assign_output_desc, INPLACE_SUPPORT_INPUT_INDEX, 0);
  auto assign_desc = assign_builder.AddInput("x", CreateTensorDesc())
                                   .AddOutput("y", assign_output_desc)
                                   .Build();
  auto assign_node = CreateNode(assign_desc, graph_);

  GraphUtils::AddEdge(var_node->GetOutDataAnchor(0), tm_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(tm_node->GetOutDataAnchor(0), assign_node->GetInDataAnchor(0));

  ASSERT_EQ(graph_->GetDirectNodesSize(), 3);

  TensorMoveDeletePass pass;
  NodePtr tm_ptr = tm_node;
  ASSERT_EQ(pass.Run(tm_ptr), SUCCESS);

  // 验证 TensorMove 未被删除
  ASSERT_EQ(graph_->GetDirectNodesSize(), 3);
}
```

- [ ] **Step 4: 添加 Scenario 2 测试 — src → TM_A, src → TM_B, TM_A 可删除**

```cpp
TEST_F(TensorMoveDeletePassTest, DeleteOneTMWhenSiblingIsTM) {
  // relu -> TM_A -> op1
  // relu -> TM_B -> op2
  ge::OpDescBuilder relu_builder("relu", RELU);
  auto relu_desc = relu_builder.AddInput("x", CreateTensorDesc())
                               .AddOutput("y", CreateTensorDesc())
                               .Build();
  auto relu_node = CreateNode(relu_desc, graph_);

  ge::OpDescBuilder tm_a_builder("tm_a", TENSORMOVE);
  auto tm_a_desc = tm_a_builder.AddInput("x", CreateTensorDesc())
                                .AddOutput("y", CreateTensorDesc())
                                .Build();
  auto tm_a_node = CreateNode(tm_a_desc, graph_);

  ge::OpDescBuilder tm_b_builder("tm_b", TENSORMOVE);
  auto tm_b_desc = tm_b_builder.AddInput("x", CreateTensorDesc())
                                .AddOutput("y", CreateTensorDesc())
                                .Build();
  auto tm_b_node = CreateNode(tm_b_desc, graph_);

  ge::OpDescBuilder op1_builder("op1", RELU);
  auto op1_desc = op1_builder.AddInput("x", CreateTensorDesc())
                             .AddOutput("y", CreateTensorDesc())
                             .Build();
  auto op1_node = CreateNode(op1_desc, graph_);

  ge::OpDescBuilder op2_builder("op2", RELU);
  auto op2_desc = op2_builder.AddInput("x", CreateTensorDesc())
                             .AddOutput("y", CreateTensorDesc())
                             .Build();
  auto op2_node = CreateNode(op2_desc, graph_);

  GraphUtils::AddEdge(relu_node->GetOutDataAnchor(0), tm_a_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(relu_node->GetOutDataAnchor(0), tm_b_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(tm_a_node->GetOutDataAnchor(0), op1_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(tm_b_node->GetOutDataAnchor(0), op2_node->GetInDataAnchor(0));

  ASSERT_GE(graph_->GetDirectNodesSize(), 3U);

  TensorMoveDeletePass pass;
  NodePtr tm_a_ptr = tm_a_node;
  ASSERT_EQ(pass.Run(tm_a_ptr), SUCCESS);

  // TM_A 被删除（TM_B 保留，因为它是 TM_A 的旁路消费者）
  auto nodes = graph_->GetDirectNode();
  bool tm_a_exists = false;
  bool tm_b_exists = false;
  for (auto &n : nodes) {
    if (n->GetName() == "tm_a") tm_a_exists = true;
    if (n->GetName() == "tm_b") tm_b_exists = true;
  }
  ASSERT_FALSE(tm_a_exists);
  ASSERT_TRUE(tm_b_exists);
}
```

- [ ] **Step 5: 添加 RW 冲突检查的接口级别测试**

```cpp
TEST_F(TensorMoveDeletePassTest, RWConflictInterfaceReportsConflict) {
  // 测试接口: variable (Writeable out) -> Relu (ReadOnly in) = 无冲突
  ge::OpDescBuilder var_builder("var", VARIABLE);
  auto var_desc = var_builder.AddOutput("y", CreateTensorDesc()).Build();
  auto var_node = CreateNode(var_desc, graph_);

  ge::OpDescBuilder relu_builder("relu", RELU);
  auto relu_desc = relu_builder.AddInput("x", CreateTensorDesc())
                               .AddOutput("y", CreateTensorDesc())
                               .Build();
  auto relu_node = CreateNode(relu_desc, graph_);

  // 需要先初始化 RW 冲突检查状态
  ASSERT_EQ(InitRWConflictCheck(graph_), SUCCESS);

  bool has_conflict = WouldDeleteTensorMoveCauseRWConflict(
      var_node, 0U, relu_node, 0U);
  // Variable 输出是 Writeable，Relu 输入是 ReadOnly → 无冲突
  ASSERT_FALSE(has_conflict);
}
```

- [ ] **Step 6: 添加内存排布冲突检查的接口级别测试**

```cpp
TEST_F(TensorMoveDeletePassTest, MemLayoutConflictVariableToPhonyConcat) {
  // variable -> TensorMove -> PhonyConcat → 删除 TM 导致 variable 直接连 PhonyConcat
  ge::OpDescBuilder var_builder("var", VARIABLE);
  auto var_desc = var_builder.AddOutput("y", CreateTensorDesc()).Build();
  auto var_node = CreateNode(var_desc, graph_);

  ge::OpDescBuilder concat_builder("phonyconcat", PHONYCONCAT);
  auto concat_desc = concat_builder.AddInput("x1", CreateTensorDesc())
                                   .AddInput("x2", CreateTensorDesc())
                                   .AddOutput("y", CreateTensorDesc())
                                   .Build();
  AttrUtils::SetBool(concat_desc, ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, true);
  auto concat_node = CreateNode(concat_desc, graph_);

  // variable → phonyconcat[0] — 这里有排布冲突
  bool has_conflict = MemLayoutConflictUtil::WouldDeleteTensorMoveCauseMemConflict(
      var_node, 0, concat_node, 0, graph_);
  ASSERT_TRUE(has_conflict);
}
```

- [ ] **Step 7: 编译并运行 UT**

```bash
bash build.sh --ge_compiler -j16
```

然后运行对应的 UT 目标：
```bash
# 具体运行命令见 tests/ 目录下的 CMakeLists.txt 或 ge-dt-runner skill
```

- [ ] **Step 8: 提交**

```bash
git add tests/ge/ut/ge/graph/passes/tensor_move_delete_pass_unittest.cc
git commit -m "test: add UT for new TensorMove deletion scenarios (special source, TM sibling, RW/layout conflict)"
```

---

### Task 10: 编译验证 & 全量构建

- [ ] **Step 1: 编译验证**

```bash
bash build.sh --ge_compiler -j16
```

- [ ] **Step 2: 运行现有 UT 确认无回归**

```bash
# 使用 ge-dt-runner skill 运行 tensor_move_delete_pass 相关 UT
```

- [ ] **Step 3: 提交（如有编译/测试问题修复）**

```bash
git add -u
git commit -m "fix: compilation and test fixes for tensormove optimize2"
```
