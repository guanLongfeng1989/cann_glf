# 线程切换耗时打点说明

## 调用链总览

```
用户线程: GeSession::RunGraphAsync
  → InnerGeSession::RunGraphAsync
    → GraphManager::RunGraphAsync                    [Push Q1]  ← ts[0]
    │
── 线程切换 #1 (prerun_args_v2_q_ 阻塞队列等待) ──
    │
PreRunThreadV2 线程 (ge_comp_prerunV2):              [Pop Q1]   ← ts[1]
  ... CheckIncreBuildAndPreRun 等编译/检查处理 ...
  PushRunArgs                                        [Push Q2]  ← ts[2]
    │
── 线程切换 #2 (run_args_v2_q_ 阻塞队列等待) ──
    │
RunThreadV2 线程 (ge_mdlexecrun):                    [Pop Q2]   ← ts[3]
  ... ExecuteGraphAsync → DataInputTensor ...
  ModelManager::DataInputTensor                      [Push Q3]  ← ts[5]
    │
── 线程切换 #3 (data_inputer_v2_ 阻塞队列等待) ──
    │
RunInternalV2 线程 (std::async):                     [Pop Q3]   ← ts[4]
  ExecuteOnlineModel
    → HybridModelRtV2Executor::Execute
      → TryBatchMemcpy (H2D批拷贝)                   ← H2D打点
      → ModelV2Executor → SequentialExecute          ← 节点级打点(已有)
    → OnComputeDone → callback                       ← callback打点
```

## 输出示例

### 1. 线程切换汇总 (hybrid_model_async_executor.cc)

```
[thj_ts] graph_id=1 ts[0]=1719750000123456789 ts[1]=1719750000123500000 ts[2]=1719750000123550000 ts[3]=1719750000123560000 ts[5]=1719750000123565000 ts[4]=1719750000123570000 q1_wait=43211 prerun=50000 q2_wait=10000 runthread=5000 q3_wait=5000 total=113211
```

| 字段 | 含义 | 对应线程切换 |
|------|------|-------------|
| `ts[0]` | 用户线程 Push 到 Q1 (prerun_args_v2_q_) 前 | 用户线程 |
| `ts[1]` | PreRunThreadV2 从 Q1 Pop 后 | PreRunThreadV2 线程 |
| `ts[2]` | PreRunThreadV2 处理完毕 Push 到 Q2 (run_args_v2_q_) 前 | PreRunThreadV2 线程 |
| `ts[3]` | RunThreadV2 从 Q2 Pop 后 | RunThreadV2 线程 |
| `ts[5]` | ModelManager::DataInputTensor Push 到 Q3 (data_inputer_v2_) 前 | RunThreadV2 线程 |
| `ts[4]` | RunInternalV2 从 Q3 (data_inputer_v2_) Pop 后 | RunInternalV2 线程 (std::async) |
| **q1_wait** = `ts[1]-ts[0]` | **线程切换#1耗时**: 用户线程 → PreRunThreadV2 | 队列1等待时间 |
| **prerun** = `ts[2]-ts[1]` | PreRunThreadV2 处理耗时 (含增量编译检查等) | PreRunThreadV2 线程内 |
| **q2_wait** = `ts[3]-ts[2]` | **线程切换#2耗时**: PreRunThreadV2 → RunThreadV2 | 队列2等待时间 |
| **runthread** = `ts[5]-ts[3]` | RunThreadV2 处理耗时 (含模型加载检查、ExecuteGraphAsync) | RunThreadV2 线程内 |
| **q3_wait** = `ts[4]-ts[5]` | **线程切换#3耗时**: RunThreadV2 → RunInternalV2 | 队列3等待时间 |
| **total** = `ts[4]-ts[0]` | 用户线程到执行线程的端到端延迟 | 全链路 |

### 2. H2D 批拷贝 (hybrid_model_rt_v2_executor.cc)

```
[thj_ts] H2D batch_memcpy start=1719750000123575000 end=1719750000123590000 cost=15000 num_inputs=4
```

| 字段 | 含义 |
|------|------|
| `start` | `TryBatchMemcpy` (rtsMemcpyBatch) 调用前 |
| `end` | `TryBatchMemcpy` 返回后 |
| `cost` | H2D 批拷贝耗时 (纳秒), 即 `end - start` |
| `num_inputs` | 参与批拷贝的输入 tensor 数量 |

### 3. Callback 回调 (graph_manager_utils.cc)

```
[thj_ts] callback modelId=1 ts=1719750000123600000
```

| 字段 | 含义 |
|------|------|
| `modelId` | 模型 ID |
| `ts` | `RunAsyncListener::OnComputeDone` 中调用用户 callback 前的时间戳 |

> 结合 H2D 的 `end` 和 callback 的 `ts`，可推算出 SequentialExecute 执行 + 结果处理的耗时。

## 打点位置与文件对应

| 打点 | 文件 | 函数 |
|------|------|------|
| `ts[0]` | `ge/compiler/graph/manager/graph_manager.cc` | `GraphManager::RunGraphAsync` |
| `ts[1]` | `ge/compiler/graph/manager/graph_manager.cc` | `GraphManager::PreRunThreadV2` |
| `ts[2]` | `ge/compiler/graph/manager/graph_manager.cc` | `GraphManager::PreRunThreadV2` |
| `ts[3]` | `ge/runtime/v1/graph/execute/model_executor.cc` | `ModelExecutor::RunThreadV2` |
| `ts[5]` | `ge/runtime/v1/graph/load/model_manager/model_manager.cc` | `ModelManager::DataInputTensor` |
| `ts[4]` | `ge/runtime/v1/hybrid/executor/hybrid_model_async_executor.cc` | `HybridModelAsyncExecutor::RunInternalV2` |
| H2D | `ge/runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc` | `HybridModelRtV2Executor::Execute` |
| callback | `ge/base/graph/manager/graph_manager_utils.cc` | `RunAsyncListener::OnComputeDone` |
