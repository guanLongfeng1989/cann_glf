## Task 5 报告

### 实现内容
- 在 `runtime/v2/engine/aicore/launch_kernel/ai_core_launch_kernel.cc` 中新增本地 helper，基于 `KernelContext::GetComputeNodeExtend()` 取得 `ComputeNodeInfo::GetNodeType()`，并在 `AiCoreLaunchKernelWithHandle()`、`AiCoreLaunchMixKernelWithHandle()` 下发前设置 `rtTaskCfgInfo_t.enableProfiling`。
- 在 `runtime/v2/engine/aicpu/kernel/aicpu_launch_kernel.cc` 中新增同类本地 helper，在 `AicpuLaunchTfKernel()`、`AicpuLaunchCCKernel()` 中计算 profiling 开关。
- 对 AICPU 新接口路径，将 `rtTaskCfgInfo_t` 通过 `aclrtLaunchKernelCfg.rtTaskCfgInfo` 传递给 `aclrtLaunchKernelWithHostArgs()`；兼容旧接口路径保持原有 `rtAicpuKernelLaunchExWithArgs(..., flags)` 调用不变。
- 更新 `docs/architecture/modules/runtime/runtime.md`，补充 V2 launch 路径的 profiling 配置说明。

### 测试与结果
- 执行 `bash build.sh --ge_executor -j8`。
- 结果：失败，报错 `No environment variable 'ASCEND_HOME_PATH' was found, please check the cann environment configuration.`，因此未能完成编译验证。
- 额外验证：检查了改动 diff，确认仅修改任务要求的两个代码文件，并同步更新了对应运行时架构文档。

### 变更文件
- `runtime/v2/engine/aicore/launch_kernel/ai_core_launch_kernel.cc`
- `runtime/v2/engine/aicpu/kernel/aicpu_launch_kernel.cc`
- `docs/architecture/modules/runtime/runtime.md`

### 自检结论
- AICore 路径按 brief 要求仅在 `AiCoreLaunchKernelWithHandle()` 和 `AiCoreLaunchMixKernelWithHandle()` 设置 `cfg->enableProfiling`。
- AICPU 路径在 TF/CC 两个 launch 函数都完成了开关计算，并避免改动旧接口签名，降低对未上库 runtime 接口的耦合。
- `op_type` 获取逻辑保持本地最小 helper，不扩散到公共头文件。
- 文档更新范围最小，仅补充与本次变更直接相关的运行时说明。

### 关注点
- 当前环境缺少 `ASCEND_HOME_PATH`，无法完成用户要求的 `--ge_executor` 编译验证；需要在具备 CANN 环境变量的机器上重新执行构建确认。
- AICPU 旧兼容接口 `rtAicpuKernelLaunchExWithArgs` 目前从仓内可见签名仍只接收 `flags`，如果后续 runtime 正式上库也为该接口增加 `rtTaskCfgInfo_t` 传递能力，可再补充兼容路径的 profiling 透传。
