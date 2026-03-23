# 一、概述

本文档介绍昇腾 CANN 平台 GE 编译阶段动态 Shape（Unknown Shape）的典型触发场景，以及基于 GE 原生 InferShape 日志定位根因算子的通用方法，适用于模型编译过程中动态 Shape 相关问题的分析与排查。

**核心说明**：**动态 Shape（Unknown Shape）指编译期无法推导出固定维度信息（Shape 中包含 -1或-2）**，此类场景会触发 Host 侧动态调度逻辑。问题排查的核心思路是：定位第一个输出变为 Unknown Shape 的算子，该算子即为触发动态 Shape 的根因算子。

<br/>

<span id="dynamic_shape_scenes"></span>
# 二、动态 shape 触发场景

模型编译过程中，触发动态 Shape 或强制动态调度的典型场景如下，各场景均附有相应的核心日志关键词，便于快速识别与定位。

1. **原始模型本身为动态 Shape 模型**

   原始模型的输入 / 输出 Shape 包含动态维度（-1/-2），属于原生动态模型，编译时直接触发动态调度。

   - 排查方法：可通过 [Netron](https://github.com/lutzroeder/netron) 工具查看模型原始输入、输出 Shape 信息，确认是否存在 -1/-2 动态维度。

2. **GE 图编译阶段导致算子输出 Shape 变为动态**

   模型编译过程中，GE 执行 InferShape 等编译逻辑时，部分算子的输出 Shape 被推导为未知维度（-1 或 -2），进而触发动态调度。

   - 说明：该场景为最常见触发方式，具体可结合后续 “根因定位方法”，通过日志找到首个输出变为 Unknown Shape 的算子，追溯具体触发原因。

3. **存在 OpEngine 为 HostCpu 的算子**

   HostCpu 引擎的算子会被标记为 Unknown Shape，触发动态调度。

   - 日志关键字：`unknown as host engine as it relies on the runtime scheduler for execution`

4. **存在 Dynamic TilingDepend 且不支持 Tiling Sink 的算子**

   算子属于 Dynamic TilingDepend 类型，且不支持 Tiling Sink 优化，GE 会强制其走动态调度。

   - 日志关键字：`force unknown as dynamic tilingDependent`

   - 补充说明：Dynamic TilingDepend 算子的判定可通过以下日志确认：

     1. 算子为 TilingDepend 类型且输出为 Unknown Shape，必须走动态调度；

        日志关键字：`后续添加日志以辅助分析定位`

     2. 算子为 TilingDepend 类型且输入非const，Tiling 计算依赖输入数据，编译期无法完成推导，必须走动态调度；

        日志关键字：`is dynamic tilingDependent, index`

5. **存在不支持地址刷新的算子**

   部分算子因自身特性不支持地址刷新，GE 会强制将其标记为 Unknown Shape，触发动态调度。

   - 日志关键字：`force unknown as it does not support address refresh`

6. **纯常量无输入子图强制触发动态调度**

   子图仅包含 NetOutput、无入边的 Const/ConstOp/Variable，且无外部数据输入时，GE 会将其标记为 Unknown Graph，强制走动态调度。

   ```mermaid
   graph LR
       subgraph " "
           Const["Const<br/>无入边"]
           Var["Variable<br/>无入边"]
           NetOutput["NetOutput"]
           
           Const --> NetOutput
           Var --> NetOutput
       end
   ```

   - 日志关键字：`后续添加日志以辅助分析定位`

7. **其他引擎强制标记动态图**

   其他引擎在部分业务场景下，也会将图或子图标记为动态图，使其强制走动态调度流程。

   此类场景的具体定位手段将在文档后续版本中补充。

<br/>

# 三、根因算子定位方法

## 3.1 根因算子说明

**根因算子**是指在 GE 编译阶段，第一个输出 Shape 变为 unknown 的算子。

<br/>

下面是动态 Shape 根因算子定位的整体流程，提供两种常用方法，可根据实际场景选择：

```mermaid
flowchart TD
    A["开始：动态Shape根因定位"] --> B1["方法一：基于离线模型 / Dump图定位（3.2）"]
    A --> B2["方法二：基于GE InferShape日志定位（3.3）"]

    %% 方法一 流程
    B1 --> C1["执行 ATC dump_mode 命令导出JSON图"]
    C1 --> D1["查看JSON，分析算子Shape"]
    D1 --> E1["定位首次出现-1/-2/unknown的根因算子"]

    %% 方法二 流程
    B2 --> C2["开启GE完整日志环境变量"]
    C2 --> D2["执行ATC编译生成日志"]
    D2 --> E2["搜索 before_infer/after_infer 关键字"]
    E2 --> F2["定位首个输出Shape为unknown的根因算子"]

    %% 汇合
    E1 & F2 --> G["匹配动态Shape触发场景"]
    G --> H["完成根因定位"]
```

<br/>

## 3.2 根据离线模型或 Dump 图确认 动态 shape 首次出现的算子

开启 ATC 调试选项 `--dump_mode`，可基于原始模型、离线模型或 GE Dump 图生成包含 Shape 信息的 JSON 文件，用于可视化查看与定位。

```shell
# 原始模型
atc --mode=1 --om=$HOME/module/resnet50_tensorflow.pb --json=$HOME/module/out/tf_resnet50.json --framework=3 --dump_mode=1

# 离线模型
atc --mode=1 --om=$HOME/module/resnet50.om --json=$HOME/module/out/resnet50.json --dump_mode=1

# GE Dump图结构文件
atc --mode=5 --om=$HOME/dump/ge_proto_x.txt --json=$HOME/dump/out/ge_proto_x.json --dump_mode=1
```

> 更多功能可参考官方文档：[--dump_model](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/devaids/atctool/atlasatcparam_16_0081.html)、[--om](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/devaids/atctool/atlasatcparam_16_0013.html)

<br/>

## 3.3 通过日志确认引入动态 shape 的算子

**排查方法**：GE 在 InferShape 执行前后会打印各算子的输入、输出 shape 信息。定位首个输出 shape 由固定维度变为 unknown shape 的算子，即为触发动态 shape 的根因算子。

### 3.3.1 日志开启方式：

排查前需设置环境变量，保证 GE 日志打印完整（推荐开启日志打屏，然后手动重定向将日志保存到本地）：

```bash
# 开启日志打屏。1-开启；0-关闭
export ASCEND_SLOG_PRINT_TO_STDOUT=1

# 日志打印级别
atc --log=info
```

> 更多功能可参考官网文档：[--log](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/devaids/atctool/atlasatcparam_16_0082.html)

### 3.3.2 定位步骤：

1. 找到 GE 日志文件（默认路径：`$HOME/ascend/log`）并打开。
2. 在日志中检索关键字 `before_infer` 和 `after_infer`，按日志输出顺序从上至下遍历检索结果。
3. 定位**第一个**输出 shape 包含 -1或-2（或标记为 unknown shape）的算子，并记录其节点名称（node name）。
4. 该算子即为触发动态 shape 的根因算子。结合本文 [第二章](#dynamic_shape_scenes) 的动态 shape 触发场景及对应日志关键字，可进一步判断其所属动态类型，快速定位触发原因。

<br/>

# 四、重要说明

- 动态 shape 传导逻辑：当首个根因算子输出为 unknown shape 后，所有依赖该算子的下游算子会被级联标记为动态 shape。因此**找到第一个触发节点，即可定位整条动态链**。
- 在部分场景下，即使图中**不存在 unknown shape 算子（无 -1/-2）**，GE 仍可根据**编译策略**，将图或子图强制标记为 unknown graph，使其**走动态 shape 调度流程**。
