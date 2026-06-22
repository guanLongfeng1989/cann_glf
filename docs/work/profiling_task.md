# 背景
1）profiling开关回调为算子级别的开关预留一个bit
struct MsprofCommandHandle {
    uint64_t profSwitch;
    uint64_t profSwitchHi;
    uint32_t devNums;
    uint32_t devIdList[MSPROF_MAX_DEV_NUM];
    uint32_t modelId;
    uint32_t type;
    uint32_t cacheFlag;
    struct MsprofCommandHandleParams params;
};

2）GE
GE需要判断如果profiling回调中同时有需要输出taskinfo（不管是l0 l1还是l2）的bit以及scale的bit，那么GE需要调用profiling接口判断算子是否使能了profiling，在下发task时只会输出对应opType或opName匹配算子的taskinfo，同时调用runtime时，需要配置prof tag给runtime

# 和SE讨论的中间结论：仅供参考
1）回调->GE->解析，解析完成之后把这些信息放到SingleDiagnoseSwitch里
ProfilingManager：：ProfStartProfiling
2）GE需要判断如果profiling回调中同时有需要输出taskinfo（不管是l0 l1还是l2）的bit以及scale的bit，那么GE需要调用profiling接口判断算子是否使能了profiling
3）在下发task时，只会输出对应opType或opName匹配的算子的taskinfo
需要确认，是不是taskinfo相关的信息不报给profiling模块
静态图：
    GE_ASSERT_SUCCESS(ReportTaskTimeL0Info(prof_model_id), "Report profiling task time l0 info failed.");
    GE_ASSERT_SUCCESS(ReportTaskTimeL1Info(), "Report profiling task time l1 info failed");
动态图：
    ge::Status DoProfByNodeId(NodeIdentity report_node, uint64_t prof_time, uint32_t tid);

4）launch的时候，调用profiling接口判断opType或opName来设置标志位
实际静态图和动态图
静态图：
KernelTaskInfo::Distribute

下发：
aicore
ge::graphStatus AiCoreLaunchKernelWithHandle(KernelContext *context)

aicpu
aicpu_launch_kernel.cc

5）同时调用runtime时，需要配置prof tag给runtime
rtsLaunchKernelWithHostArgs/rtsLaunchKernelWithDevArgs如何适配？

6）是否仅仅涉及aicore，当前看rts只有aicore函数适配了


