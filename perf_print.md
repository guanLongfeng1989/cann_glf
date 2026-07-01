# GE 性能打点说明

所有打点均以 `[thj_ts]` 为前缀标识，可通过 `grep thj_ts` 过滤日志。

## 调用链总览

```
用户线程: GeSession::RunGraphAsync
  → InnerGeSession::RunGraphAsync
    → GraphManager::RunGraphAsync                    [Push Q1]  ← ts[0] (仅记录时间戳，不打印)
    │
── 线程切换 #1 (prerun_args_v2_q_ 阻塞队列等待) ──
    │
PreRunThreadV2 线程 (ge_comp_prerunV2):              [Pop Q1]   ← ts[1] (仅记录时间戳，不打印)
  ... CheckIncreBuildAndPreRun 等编译/检查处理 ...
  PushRunArgs                                        [Push Q2]  ← ts[2] (仅记录时间戳，不打印)
    │
── 线程切换 #2 (run_args_v2_q_ 阻塞队列等待) ──
    │
RunThreadV2 线程 (ge_mdlexecrun):                    [Pop Q2]   ← ts[3] (仅记录时间戳，不打印)
  ... ExecuteGraphAsync → DataInputTensor ...
  ModelManager::DataInputTensor                      [Push Q3]  ← ts[5] (仅记录时间戳，不打印)
    │
── 线程切换 #3 (data_inputer_v2_ 阻塞队列等待) ──
    │
RunInternalV2 线程 (std::async):                     [Pop Q3]   ← ts[4] (仅记录时间戳，不打印)
  ExecuteOnlineModel                                 ← 进入 ExecuteOnlineModel 时记录 ts_enter
    → HybridModelRtV2Executor::Execute
      → GetAllocator                                 ← 记录 ts[1] (仅记录时间戳，不打印)
      → 输入处理循环 (AllocDeviceMemory + 批拷贝参数准备) ← 记录 ts[2] (仅记录时间戳，不打印)
      → CheckInputIsOnDevice (含10000次循环)
      → TryBatchMemcpy (H2D批拷贝)                   ← 记录 ts[3]/ts[4] (仅记录时间戳，不打印)
      → ModelV2Executor → SequentialExecute          ← 节点级打点(已有)
    → OnComputeDone → callback                       ← callback 打点 (打印)
```

## 输出格式

每次推理产生 3 行输出，外加首次调用时的环境信息。

---

### 1. 环境信息 (仅首次调用打印一次)

**文件**: `ge/compiler/graph/manager/graph_manager.cc` — `PrintEnvInfoOnce()`

```
[thj_ts] env pid=12345 cpu=3 ncpus=8 nice=0
[thj_ts] cgroup 0::/user.slice/user-1000.slice/session-1.scope
[thj_ts] schedstat 1234567890 9876543210 12345
[thj_ts] environ PATH=/usr/local/bin:/usr/bin:...
[thj_ts] environ LD_LIBRARY_PATH=/usr/local/Ascend/...
[thj_ts] so /usr/local/Ascend/driver/lib64/libascend_hal.so
[thj_ts] so /lib64/libc-2.28.so
[thj_ts] so /lib64/libpthread-2.28.so
...
```

| 字段 | 含义 | 对比关注点 |
|------|------|-----------|
| `pid` | 进程 ID | 区分两个进程 |
| `cpu` | 当前所在 CPU 核 (sched_getcpu) | 是否跨核 |
| `ncpus` | CPU 亲和性可用核数 (sched_getaffinity) | 绑核策略是否一致 |
| `nice` | 进程优先级 (getpriority) | 优先级是否一致 |
| `cgroup` | cgroup 分组 (/proc/self/cgroup) | 是否被不同 cgroup 限流 |
| `schedstat` | 运行时间 等待时间 调度次数 (/proc/self/schedstat) | 调度是否公平 |
| `environ` | 所有环境变量 (/proc/self/environ) | LD_LIBRARY_PATH 等是否一致 |
| `so` | 所有加载的 .so 路径 (/proc/self/maps) | 链接的 so 版本/路径是否一致 |

---

### 2. 锁 Benchmark (每次调用打印)

**文件**: `ge/compiler/graph/manager/graph_manager.cc` — `RunLockBenchmark()`

```
[thj_ts] lock_emplace 10000x cost=123456 ns avg=12 ns
```

| 字段 | 含义 |
|------|------|
| `cost` | 10000 次 `mutex lock_guard + list emplace_back` 总耗时 (纳秒) |
| `avg` | 平均每次耗时 (纳秒) |

综合反映 mutex 加锁/解锁开销 (futex 系统调用) 和内存分配器性能。

---

### 3. 线程切换汇总 (每次调用打印)

**文件**: `ge/runtime/v1/hybrid/executor/hybrid_model_async_executor.cc` — `HybridModelAsyncExecutor::RunInternalV2()`

```
[thj_ts] graph_id=1 ts[0]=1719750000123456789 ts[1]=1719750000123500000 ts[2]=1719750000123550000 ts[3]=1719750000123560000 ts[5]=1719750000123565000 ts[4]=1719750000123570000 q1_wait=43211 prerun=50000 q2_wait=10000 runthread=5000 q3_wait=5000 total=113211
```

| 字段 | 含义 | 对应线程 |
|------|------|---------|
| `ts[0]` | 用户线程 Push 到 Q1 (prerun_args_v2_q_) 前 | 用户线程 |
| `ts[1]` | PreRunThreadV2 从 Q1 Pop 后 | PreRunThreadV2 线程 |
| `ts[2]` | PreRunThreadV2 处理完毕 Push 到 Q2 (run_args_v2_q_) 前 | PreRunThreadV2 线程 |
| `ts[3]` | RunThreadV2 从 Q2 Pop 后 | RunThreadV2 线程 |
| `ts[5]` | ModelManager::DataInputTensor Push 到 Q3 (data_inputer_v2_) 前 | RunThreadV2 线程 |
| `ts[4]` | RunInternalV2 从 Q3 (data_inputer_v2_) Pop 后 | RunInternalV2 线程 (std::async) |
| **q1_wait** = `ts[1]-ts[0]` | **线程切换#1**: 用户线程 → PreRunThreadV2 | Q1 队列等待 |
| **prerun** = `ts[2]-ts[1]` | PreRunThreadV2 处理耗时 (含增量编译检查等) | PreRunThreadV2 线程内 |
| **q2_wait** = `ts[3]-ts[2]` | **线程切换#2**: PreRunThreadV2 → RunThreadV2 | Q2 队列等待 |
| **runthread** = `ts[5]-ts[3]` | RunThreadV2 处理耗时 (含模型加载检查、ExecuteGraphAsync) | RunThreadV2 线程内 |
| **q3_wait** = `ts[4]-ts[5]` | **线程切换#3**: RunThreadV2 → RunInternalV2 | Q3 队列等待 |
| **total** = `ts[4]-ts[0]` | 用户线程到执行线程的端到端延迟 | 全链路 |

---

### 4. Execute 细分 (每次调用打印)

**文件**: `ge/runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc` — `HybridModelRtV2Executor::ExecuteOnlineModel()`

```
[thj_ts] exec_detail to_exec=500 to_alloc=200 to_input_loop=3000 to_h2d=100 h2d_cost=15000 host_exec_flag=0 input_on_device_hbm=1 num_inputs=4
```

| 字段 | 含义 | 数据来源 |
|------|------|---------|
| `to_exec` | 进入 ExecuteOnlineModel → 进入 Execute | `ctr_args.ts[0] - ts_enter_ns` |
| `to_alloc` | 获取 allocator 耗时 (GetAllocator + GetAllocator) | `ctr_args.ts[1] - ctr_args.ts[0]` |
| `to_input_loop` | 输入处理循环 (AllocDeviceMemory + 批拷贝参数准备 + CheckInputIsOnDevice×10000) | `ctr_args.ts[2] - ctr_args.ts[1]` |
| `to_h2d` | CheckInputIsOnDevice 后到 H2D 前 | `ctr_args.ts[3] - ctr_args.ts[2]` |
| `h2d_cost` | H2D 批拷贝 (TryBatchMemcpy/rtsMemcpyBatch) 耗时 | `ctr_args.ts[4]` (end-start) |
| `host_exec_flag` | `run_ctx_.host_exec_flag_` | CtrlArgs 传递 |
| `input_on_device_hbm` | `IsInputPlacementOnDeviceHbm()` (即 `ge.inputPlacement == "DeviceHbm"`) | CtrlArgs 传递 |
| `num_inputs` | 输入 tensor 数量 | `num_inputs_` |

> `to_input_loop` 包含 10000 次 CheckInputIsOnDevice 循环，用于放大 CheckInputIsOnDevice 的性能差异。

---

### 5. Callback 回调 (每次调用打印)

**文件**: `ge/base/graph/manager/graph_manager_utils.cc` — `RunAsyncListener::OnComputeDone()`

```
[thj_ts] callback modelId=1 ts=1719750000123600000
```

| 字段 | 含义 |
|------|------|
| `modelId` | 模型 ID |
| `ts` | `RunAsyncListener::OnComputeDone` 中调用用户 callback 前的时间戳 (纳秒) |

> 结合 exec_detail 的 `h2d_cost` 和 callback 的 `ts`，可推算出 SequentialExecute 执行 + 结果处理的耗时。

---

## 打点位置与文件对应

| 打点 | 文件 | 函数 | 是否打印 |
|------|------|------|:-------:|
| `ts[0]` | `ge/compiler/graph/manager/graph_manager.cc` | `GraphManager::RunGraphAsync` | 否 |
| `ts[1]` | `ge/compiler/graph/manager/graph_manager.cc` | `GraphManager::PreRunThreadV2` | 否 |
| `ts[2]` | `ge/compiler/graph/manager/graph_manager.cc` | `GraphManager::PreRunThreadV2` | 否 |
| `ts[3]` | `ge/runtime/v1/graph/execute/model_executor.cc` | `ModelExecutor::RunThreadV2` | 否 |
| `ts[5]` | `ge/runtime/v1/graph/load/model_manager/model_manager.cc` | `ModelManager::DataInputTensor` | 否 |
| `ts[4]` | `ge/runtime/v1/hybrid/executor/hybrid_model_async_executor.cc` | `HybridModelAsyncExecutor::RunInternalV2` | 否 |
| 汇总 | `ge/runtime/v1/hybrid/executor/hybrid_model_async_executor.cc` | `HybridModelAsyncExecutor::RunInternalV2` | **是** |
| exec_detail | `ge/runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc` | `HybridModelRtV2Executor::ExecuteOnlineModel` | **是** |
| callback | `ge/base/graph/manager/graph_manager_utils.cc` | `RunAsyncListener::OnComputeDone` | **是** |
| 环境信息 | `ge/compiler/graph/manager/graph_manager.cc` | `PrintEnvInfoOnce` | **是** (首次) |
| 锁 benchmark | `ge/compiler/graph/manager/graph_manager.cc` | `RunLockBenchmark` | **是** (每次) |

## 修改的文件清单

| 文件 | 改动说明 |
|------|---------|
| `ge/base/common/model/executor.h` | `RunArgsV2` 添加 `int64_t ts[8]` 字段 |
| `ge/base/common/model/executor.h` | 添加 `#include <stdint.h>` |
| `ge/compiler/graph/manager/graph_manager.cc` | ts[0]/ts[1]/ts[2] 打点 + PrintEnvInfoOnce + RunLockBenchmark + 头文件 |
| `ge/runtime/v1/graph/execute/model_executor.cc` | ts[3] 打点 + 头文件 |
| `ge/runtime/v1/graph/load/model_manager/model_manager.cc` | ts[5] 打点 + 头文件 |
| `ge/runtime/v1/hybrid/executor/hybrid_model_async_executor.cc` | ts[4] 打点 + 汇总打印 + 头文件 |
| `ge/runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc` | exec_detail 细分打点 + CheckInputIsOnDevice×10000 + 头文件 |
| `ge/runtime/v1/hybrid/executor/hybrid_model_executor.h` | `CtrlArgs` 添加 `ts[5]`/`host_exec_flag`/`input_on_device_hbm` |
| `ge/base/graph/manager/graph_manager_utils.cc` | callback 打点 + 头文件 |

## 快速过滤命令

```bash
grep "thj_ts" log | grep "graph_id"     # 线程切换汇总
grep "thj_ts" log | grep "exec_detail"  # Execute 细分
grep "thj_ts" log | grep "callback"     # 回调时间
grep "thj_ts" log | grep "env"          # 环境信息
grep "thj_ts" log | grep "cgroup"       # cgroup 信息
grep "thj_ts" log | grep "schedstat"    # 调度统计
grep "thj_ts" log | grep "environ"      # 环境变量
grep "thj_ts" log | grep "so "          # 加载的 so
grep "thj_ts" log | grep "lock_emplace" # 锁 benchmark
```
