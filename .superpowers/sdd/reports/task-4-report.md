# Task 4 报告：V2 动态图上报过滤

## 实现内容
- 在 `runtime/v2/subscriber/profiler/cann_profiler_v2.cc` 的 `CannProfilerV2::DoProfByNodeId()` 函数开头新增算子级过滤。
- 先获取 `op_type`，再以 `GetGlobalProf()->IsEnabled(ProfilingType::kScale)` 为开关调用 `MsprofCheckOpSwitch(0U, op_type.c_str(), op_type.length())`。
- 当当前算子未使能 profiling 上报时，函数直接返回 `ge::SUCCESS`，避免继续执行后续 V2 上报逻辑。
- 确认当前文件已包含 `aprof_pub.h`，未新增头文件。

## 测试与结果
- 按要求执行编译命令：`bash build.sh --ge_executor -j8`。
- 结果：失败，构建脚本报错 `No environment variable 'ASCEND_HOME_PATH' was found, please check the cann environment configuration.`，属于环境未配置导致，未进入代码编译阶段。

## 修改文件
- `runtime/v2/subscriber/profiler/cann_profiler_v2.cc`
- `.superpowers/sdd/reports/task-4-report.md`

## 自检结论
- 改动范围限制在 brief 指定文件内，逻辑插入位置位于 `DoProfByNodeId()` 开头。
- 使用的 gating 条件与 `MsprofCheckOpSwitch` 调用参数与需求一致。
- 未引入额外接口、配置或非必要重构。

## 风险与关注点
- 当前改动仅通过编译验证；未新增独立 UT，原因是任务要求限定为单文件最小改动且未指定现成用例入口。
- 当前无法完成要求中的编译成功验证，原因是本地缺少 `ASCEND_HOME_PATH` 环境变量，需要先补齐 CANN 环境配置后再重跑 `bash build.sh --ge_executor -j8`。
