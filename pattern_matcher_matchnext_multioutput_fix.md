# PatternMatcher::MatchNext 多输出场景循环退出 Bug —— 根因定位与修复

> 范围：`compiler/graph/fusion/pattern_matcher.cc` 的 `MatchNext` 匹配算法。
> 问题类型：**逻辑 bug**（漏匹配 / 提前中断），与 `pattern_matcher_fix_log.md` 记录的 coredump 系列问题无关。

---

## 1. 问题现象

当 pattern graph 有 **两个及以上输出 tensor** 时，若在目标图中：

- 第 0 个输出 tensor 的 producer 候选有 5 个；
- 第 1 个输出 tensor 的 producer 候选有 4 个；

且第 0 个输出的某个候选在匹配时找不到一致结果，匹配会**提前中断**，本应命中的后续图实例被漏掉。表现为"循环退出逻辑有问题"。

最小复现（UT `UtestPatternMatcher.MultiOutput_Output0MoreProducersThanOutput1_AllMatched`）：

```
pattern:              target（4 个完整实例 + 1 个 decoy exp）:

   data                data_i        ...        data_decoy
    |                    |                          |
   abs1                abs_i                      exp_decoy   (无 abs，分支匹配失败)
  /    \               /    \
exp    relu         exp_i  relu_i
(o0)   (o1)           \     /
                       add_i
                         |
                     netoutput
```

- output0(exp) 候选 5 个：`exp_0..3` + `exp_decoy`；
- output1(relu) 候选 4 个：`relu_0..3`，**以实例逆序创建**，与 exp 候选顺序错位。

期望匹配出 4 个完整实例；**修复前只匹配到 1 个**。

---

## 2. 根因分析

### 2.1 数据结构

`MatchNext` 为每个 pattern 输出维护一个 `MatchCoordinateSeq`，内部用一个**单调递增**的 `sliding_cursor_` 游标遍历该输出在目标图中收集到的候选 producer：

```cpp
struct MatchCoordinateSeq {
  void ResetSlidingCursor() { sliding_cursor_ = -1; }
  MatchCoordinatePtr NextMatchCoordinate() {  // 游标只前进
    return HasNext() ? coordinates_[++sliding_cursor_] : nullptr;
  }
  ...
};
```

### 2.2 两处缺陷

旧实现用"单个栈 + 各输出共享的单调游标"驱动多输出匹配，存在两处致命缺陷：

**缺陷 1：次输出游标跨主坐标从不重置。**
`ResetSlidingCursor()` 虽已定义，但**全代码无任何调用点**。这意味着 `idx_2_coordinate_seqs_[1..N-1]` 的游标只会全局前进，匹配完一个主坐标后不回退。

**缺陷 2：次输出候选耗尽即终止整个枚举。**
旧代码中，当栈顶坐标分支匹配失败、且其所属输出的候选游标已耗尽时：

```cpp
candidates.pop();
auto next_coordinate = idx_2_coordinate_seqs_[curr_out_idx].NextMatchCoordinate();
if (next_coordinate == nullptr) {
  return nullptr;   // ← 直接终止整个匹配
}
```

把"**该输出在当前主坐标下的候选用尽**"误判为"**全图再无任何匹配**"。

### 2.3 失效过程（5 vs 4 + 逆序）

记 output0 候选 `[E0,E1,E2,E3,Edecoy]`，output1 候选逆序 `[R3,R2,R1,R0]`（共享游标 c1，初值 -1）：

| MatchNext 调用 | 主坐标(c0) | 匹配 output1 过程 | 结果 | 调用结束 c1 |
|---|---|---|---|---|
| #1 | E0 | R3✗ R2✗ R1✗ R0✓（c1 一路推进到 3） | 命中 {E0,R0} | **3（耗尽）** |
| #2 | E1 | `seq[1].Next()` → nullptr，栈 pop 后空 | **return nullptr** | — |

E1/E2/E3 本应分别和 R1/R2/R3 组成合法匹配，但 output1 的共享游标在 #1 已耗尽、且 #2 一遇耗尽就 `return nullptr`，于是**只得到 1 个匹配**。当各输出候选数相等且顺序一致时，游标恰好"歪打正着"对齐而不暴露；一旦候选数不一致（5 vs 4）或顺序错位，lockstep 被打破，bug 立即出现。

---

## 3. 修复方案

将脆弱的"单栈 + 共享游标"状态机替换为**显式回溯**：

1. `MatchNext` 沿主序列（output0）逐个推进主坐标，跨外层调用保持枚举进度；
2. 新增 `MatchRemainingOutputs(out_idx, match)` 递归匹配输出 `[out_idx, N)`：
   - **进入每一层都先 `ResetSlidingCursor()`**，对该输出**全量重扫**候选（修复缺陷 1）；
   - 每个候选先对 `MatchResult` 做快照，分支或子层失败则回退快照，尝试下一候选；
   - **某输出候选全部用尽 → 返回 `false` 让上层回溯**，而非中断整个匹配（修复缺陷 2）；
   - 所有输出绑定完成后才做一次 `IsValidMatch` 边界自洽校验；
3. 当前主坐标无一致匹配 → `continue` 到下一个主坐标；主序列耗尽才 `return nullptr`。

核心代码：

```cpp
std::unique_ptr<MatchResult> MatchNext() {
  GE_ASSERT_SUCCESS(Initialize(), "Failed to init pattern matcher.");
  auto &main_coordinate_seq = idx_2_coordinate_seqs_[0];
  MatchCoordinatePtr main_coordinate;
  while ((main_coordinate = main_coordinate_seq.NextMatchCoordinate()) != nullptr) {
    if (!main_coordinate->IsValid()) { continue; }
    auto match = MakeUnique<MatchResult>(pattern_.get());
    if (!MatchBranchByOutTensor(main_coordinate->node, pattern_out_anchors_[0], *match)) {
      continue;  // output0 分支不匹配，换下一个主坐标
    }
    if (MatchRemainingOutputs(1U, *match)) { return match; }
    // 当前主坐标 output0 命中但剩余输出无一致赋值 → 回溯到下一个主坐标，绝不中断
  }
  return nullptr;
}

bool PatternMatcherImpl::MatchRemainingOutputs(size_t out_idx, MatchResult &match) {
  if (out_idx >= pattern_out_anchors_.size()) {
    return IsValidMatch(match);  // 全部输出已绑定，校验边界
  }
  auto &cor_seq = idx_2_coordinate_seqs_[out_idx];
  cor_seq.ResetSlidingCursor();  // 关键：每个主坐标下次输出都从头全量重扫
  MatchCoordinatePtr coordinate;
  while ((coordinate = cor_seq.NextMatchCoordinate()) != nullptr) {
    if (!coordinate->IsValid()) { continue; }
    MatchResult trial_match = match;  // 快照，失败回溯
    if (MatchBranchByOutTensor(coordinate->node, pattern_out_anchors_[out_idx], trial_match) &&
        MatchRemainingOutputs(out_idx + 1U, trial_match)) {
      match = trial_match;
      return true;
    }
  }
  return false;  // 该输出候选耗尽 → 回溯（不中断全局）
}
```

附带清理：删除因改动而孤立的 `FetchNextMainCoordinate` 与 `#include <stack>`。

### 语义一致性

- **单输出 pattern**（N=1）：`MatchRemainingOutputs(1,…)` 立即落到 `out_idx>=N` 分支，等价于旧逻辑直接 `IsValidMatch`，行为不变。
- **每个主坐标最多产出一个匹配**：与旧实现一致（外层每次推进一个主坐标），所有存量用例匹配数量不变。

---

## 4. 维测增强日志

在历史易错的回溯关键节点补充 `[MATCH]` 系列 DEBUG 日志（`ASCEND_GLOBAL_LOG_LEVEL=0` 开启），定位类似问题时可一眼看出候选规模与回溯路径：

| 位置 | 日志 | 作用 |
|---|---|---|
| `MatchNext` 进入 | `Pattern output[i] collected N candidate producer(s)` | **直接暴露各输出候选数是否不一致**（本 bug 的 5 vs 4 触发条件） |
| 主坐标失败 | `[MISS]Main coordinate ... branch mismatch, try next` | output0 分支不匹配，换主坐标 |
| 主坐标回溯 | `[BACKTRACK]Main coordinate ... no consistent assignment for remaining outputs` | output0 命中但次输出凑不齐，回退（旧代码即在此错误中断） |
| 次输出进入 | `Match output[k] over N candidate(s), sliding cursor reset` | 确认游标已按主坐标重置（修复缺陷 1 的可观测点） |
| 次输出候选失败 | `[MISS]Output[k] candidate ... inconsistent, try next` | 单个候选与已匹配部分不一致 |
| 次输出耗尽 | `[BACKTRACK]Output[k] exhausted all N candidate(s), backtrack` | 候选用尽→回溯（旧代码即在此错误 `return nullptr`） |
| 全部绑定 | `All N pattern output(s) assigned, subgraph boundary valid=x` | 边界校验结果 |

实测复现用例日志片段：

```
MatchNext:[MATCH]Pattern output[0] collected 5 candidate producer(s) in target graph.
MatchNext:[MATCH]Pattern output[1] collected 4 candidate producer(s) in target graph.
MatchRemainingOutputs:[MATCH]Match output[1] over 4 candidate(s), sliding cursor reset.
MatchRemainingOutputs:[MATCH][MISS]Output[1] candidate [Relu_8][Relu] inconsistent, try next candidate.
...
```

第一行的 `5` 与第二行的 `4` 即可直接复现并解释 bug 触发条件。

---

## 5. 验证结论

| 验证项 | 结果 |
|---|---|
| `pattern_matcher.cc` 编译（项目原始 `-Wall -Wextra -Werror -std=c++17`） | ✅ 通过 |
| 新增复现 UT（TDD 反证） | 旧码 `size()=1`（期望 4）**失败**；修复后 **=4 通过** |
| `UtestPatternMatcher.*` | **19/19 ✅**（18 原有 + 1 新增），无回归 |
| 14 个 fusion 相关 suite（pattern/match/decompose/rewriter/boundary/node_matcher/fusion_component/pattern_fusion_pass 等） | **110/110 ✅** |
| `ut_fusion_pass_executor_utest` | 38 通过；5 个 `Python*_Pybind*` 失败 —— **对照实验证明旧码同样失败**，根因为 python pybind bridge 环境问题，与本修改无关 |

---

## 6. 改动文件清单

| 文件 | 改动 |
|---|---|
| `compiler/graph/fusion/pattern_matcher.cc` | `MatchNext` 重写为显式回溯；新增 `MatchRemainingOutputs`；`MatchCoordinateSeq` 增加 `Size()`；补充 `[MATCH]` 维测日志；删除孤立的 `FetchNextMainCoordinate` 与 `#include <stack>` |
| `tests/ge/ut/ge/fusion/pattern_matcher_unittest.cc` | 新增 UT `MultiOutput_Output0MoreProducersThanOutput1_AllMatched` |
