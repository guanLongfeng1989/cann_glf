## 背景

`pkg_inc/runtime/runtime` 目录下的接口，**630** 后会添加编译告警，**1230** 后会删除。



## rts 接口

### rts 接口目录说明

```yaml
xxx/Ascend/cann/x86_64-linux/pkg_inc/runtime
	- rt_external.h
	- runtime/  --- 后续删除的目录
		- rt.h
		- rts/
			- rts.h
```



### 接口替换方案

```mermaid
flowchart LR
	A[优先使用 aclrt]
	B[使用仓间接口rt_external.h]
	C[找rts对齐]
	
	A -->|没有| B -->|没有| C
```



## 整体流程

- 业务代码

  - om2 有几处，通知正恺改了
  - fe  和俊谕对齐，fe在改
  - aicpu 对过了，我这边改，然后给他们检视
  - 其他即GE，我改
    - rtsGetThreadLastTaskId   --- 直接用aclrt替换即可
    - rtsMemcpyBatch   --- 唐老师改了
    - rtsDeviceGetCapability   --- rt_external.h里有，aclrt没有对应接口。但是引入rt_external.h后会有很多符号存在歧义，因为 rt.h和rt_external.h中存在大量相同符号，当rt接口替换时，必定会引入rt_external.h而删除rt.h，这个符号不用我动。

- DT

  既然rtsMemcpyBatch已经由唐老师改了，那DT也基本上差不多，昨天就剩一个rtsMemcpyBatch了。

   

好，按照这个方案把之前的 **穿刺代码** 再整理一遍，可以按照上库标准来了。



## 穿刺发现的问题



### 问题1、RT_FEATURE_SYSTEM_TASKID_BIT_WIDTH 在 rt_external.h中没有

rtsDeviceGetCapability 用到的类型 RT_FEATURE_SYSTEM_TASKID_BIT_WIDTH 在 rt_external.h 中没有，需要对齐



解決方案：

1. 用 `rtGetDeviceCapability` 替换 `rtsDeviceGetCapability`
1. 当前缺少仓间接口 `rtGetDeviceCapability`，runtime侧在近期会增加（已对齐的）



所以，我这边可以放到下一次修改，本次先将已经修改的上库。



### 问题2、RT_MQ_QUERY_QUES_ATTR_ENTITY_TYPE 在rt_external.h中没有

```c++
// rt_external.h
typedef enum tagMemQueueQueryCmd {
    RT_MQ_QUERY_QUE_ATTR_OF_CUR_PROC = 0, // input is qid(4bytes), output is rtMemQueueShareAttr_t
    RT_MQ_QUERY_QUES_OF_CUR_PROC = 1,
    RT_MQ_QUERY_CMD_MAX = 2
} rtMemQueueQueryCmd_t;


// rt.h
typedef enum tagMemQueueQueryCmd {
    RT_MQ_QUERY_QUE_ATTR_OF_CUR_PROC = 0, // input is qid(4bytes), output is rtMemQueueShareAttr_t
    RT_MQ_QUERY_QUES_OF_CUR_PROC = 1,
    RT_MQ_QUERY_QUES_ATTR_ENTITY_TYPE = 2,
    RT_MQ_QUERY_CMD_MAX = 3
} rtMemQueueQueryCmd_t;
```



**解决方案：**

RT_MQ_QUERY_QUES_ATTR_ENTITY_TYPE 属于枚举 tagMemQueueQueryCmd，

而 rtMemQueueQuery 会使用 tagMemQueueQueryCmd，

rtMemQueueQuery 接口后续不开放了。待rt接口整改完成后即可删除 RT_MQ_QUERY_QUES_ATTR_ENTITY_TYPE。



### 问题3：暂时不能删除的 引入 rts 头文件的地方

第1处：

```
tests/depends/runtime/src/runtime_stub.cc

#include "runtime/rts/rts_dqs.h"
#include "runtime/rts/rts_kernel.h"


删除的话，会有几个符号找不到。

rtTaskBuffType_t
rtTaskInput_t
rtDqsTaskCfg_t

而这几个符号 rt_external.h 中有，但是引入 rt_external.h 后，会导致很多符号存在歧义问题，原因是 在 rt_external.h 和 rt.h 中都有定义，需要等 rt.h 删除时才可以引入 rt_external.h。

```

> 歧义问题示例：
>
> 符号 'rtMemcpyKind_t' 不明确



第2处：

```
runtime/v1/common/dump/data_dumper.cc

#include "runtime/rts/rts_device.h"

删除后找不到的符号：

rtsDeviceGetCapability
RT_FEATURE_SYSTEM_TASKID_BIT_WIDTH

```



5.21 经过调试，有些地方还是暂时使用 rts 头文件吧，如果切换为 rt_external.h 的话，还是存在歧义符号问题。

目前流水线跑过了。



还有一个点，就是 fe 那边有个接口 rtsGetThreadLastTaskId 接口替换漏掉了，由于其存在，我这边删除打桩符号的话，会影响ut的编译。

已经通知fe尽快合入了。



反正都要再合一次的，要不 rtsGetThreadLastTaskId 打桩符号先不删了，也留一下次吧





后面一单需要修改的内容：

1. 移除 打桩符号 `rtsGetThreadLastTaskId`  （fe没替换，不等了，影响节奏）

   ```
   runtime/v2/engine/aicore/launch_kernel/ai_core_launch_kernel.cc 中使用 rtsGetThreadLastTaskId
   ```

2. 替换 `rtsDeviceGetCapability` （runtime侧要收回rtsDeviceGetCapability，后面使用rtGetDeviceCapability替换，目前仓间没有rtGetDeviceCapability，runtime侧再增加中）

3. 移除所有 rts 头文件（待rt.h的全部移除后，再用rt_external.h替换rts.h，因为替换的话，会引起很多符号的歧义问题）





## 附录

### runtime_stub.h 中 rts 接口梳理

```
## runtime_stub.h

runtime_stub.h -> ascendcl_stub.h -> ascendcl_stub.h是否已添加

1. rtsMemcpyBatch -> aclrtMemcpyBatch                           已添加  唐老师改了
2. rtsGetThreadLastTaskId -> aclrtGetThreadLastTaskId           已添加  已处理
3. rtsDeviceGetCapability rt_external.h中有，不动       这个我不动，这样就不用引入 rt_external.h
4. rtsBinaryLoadFromFile -> aclrtBinaryLoadFromFile             已添加  已处理
5. rtsBinaryLoadFromData -> aclrtBinaryLoadFromData             已添加  已处理
6. rtsFuncGetByName -> aclrtBinaryGetFunction                   已添加  已处理
7. rtsLaunchCpuKernel -> aclrtLaunchKernel                      已添加  已处理
8. rtsLaunchKernelWithHostArgs -> aclrtLaunchKernelWithHostArgs 已添加  已处理

还有几个接口因全局没有搜到调用的地方，就直接删除了。

```

