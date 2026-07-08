# ads_transpose_fusion_pass - DataTransposeFusionPass 样例

## 功能描述

本样例演示如何使用 `PatternFusionPass` 实现 **Data + Transpose 融合**，并额外提供
`FuseTransposeIntoExtendConv2DPass` 演示在 `kAfterOriginGraphOptimize` 阶段消除
`ExtendConv2D.y0 -> Transpose(NCHW->NHWC)` 的场景。

在昇腾 AI 处理器上，许多算子（如 Conv2D）更倾向于使用 NHWC 格式。若模型输入为 NCHW 格式，
且紧跟一个 NCHW→NHWC 的 Transpose，本 pass 可以删除该 Transpose 并将 Data 节点的输出格式
改为 NHWC，实现 Data 与下游算子的直连，减少中间数据转换。

### 融合规则

```
Before:                      After:

Data(NCHW)                  Data(NHWC)
    |                            |
 Transpose                     NextOp
 (perm=[0,2,3,1])
    |
 NextOp(NHWC)
```

### 格式分析

通过 `verify_format.sh` 脚本可以分析 Data 节点的默认格式。实验结论：

- Data 节点的默认格式为 **NCHW**（`layout: "NCHW"`）
- Transpose 输入侧显示 `layout: "ND"`（格式未传播）
- Data 输出 TensorDesc 携带 `origin_format: "NCHW"`

在 `kBeforeInferShape` 阶段注册本 pass，删除 Transpose 并修改 Data 格式为 NHWC 后，
GE 的 InferFormat 流程会看到 `Data(NHWC) → NextOp(NHWC)`，格式一致，无需插 TransData。

### ExtendConv2D + Transpose 融合规则

`FuseTransposeIntoExtendConv2DPass` 处理 `conv_transpose2.pbtxt` 中 `Conv_1752` 的固定拓扑：

- `conv1` 只连接 5 个输入：x(input0)、filter(input1)、bias(input2)、scale0(input4)、scale1(input7)
- `conv2` 只连接 3 个外部输入：filter(input1)、bias(input2)、scale0(input4)，其 input0 由 `conv1.y1` 提供
- 未连接的可选输入在 pattern 中用 `EsTensorLike(nullptr)` 占位

```
Before:

ExtendConv2D(conv1).y0 -> Transpose([0,2,3,1]) -> consumers
ExtendConv2D(conv1).y1 --------------------------> ExtendConv2D(conv2).input0

After:

ExtendConv2D(new_conv1, NHWC).y0 ---------> consumers
ExtendConv2D(new_conv1, NHWC).y1 ---------> ExtendConv2D(new_conv2, NHWC).input0
```

该 pass 注册在 `kAfterOriginGraphOptimize`，replacement 中会复制原 `conv1/conv2` 的关键属性
并将 `data_format` 改为 `NHWC`。Pattern 输出与 replacement 输出一一对应：
`{transpose, conv2.y0}` 对应 `{new_conv1.y0, new_conv2.y0}`。

## 目录结构

```
├── src
│   ├──data_transpose_fusion_pass.cpp         // Data + Transpose pass 实现文件
│   ├──conv_transpose_fusion_pass.cpp         // ExtendConv2D + Transpose pass 实现文件
├── CMakeLists.txt                             // 编译脚本
├── data
|   ├──gen_onnx.py                             // ONNX 导出脚本
|   ├──verify_format.sh                        // 格式验证脚本
|── gen_es_api
|   |——CMakeLists.txt                          // ES API 生成脚本
```

## 环境要求

- 编译器：GCC >= 7.3.x
- 使用 python 及其依赖库版本：python>=3.9、onnx
- 已完成[环境准备](../../../../../docs/zh/build.md#1-环境准备)。

## 实现步骤

1. 定义类 `DataTransposeFusionPass` 继承 `PatternFusionPass`。
2. 重写基类 `PatternFusionPass` 中的 3 个函数：
   - `Patterns` 定义 `Data → Transpose(perm=[0,2,3,1])` 匹配模板。
   - `MeetRequirements` 校验 perm 值是否为 `[0, 2, 3, 1]`（NCHW→NHWC），且 Data 输出 shape 必须为 4D；非 4D 时跳过融合，不删除 Transpose。
   - `Replacement` 返回仅包含 Data 的替换图，同时将 Data 的格式改为 NHWC。
3. 注册 `DataTransposeFusionPass` 为自定义融合 pass，执行阶段为 `kBeforeInferShape`。

## 程序编译

假设 CANN 软件包的安装目录为 INSTALL_PATH，例如 `/home/HwHiAiUser/Ascend/`。

1. 配置环境变量。

   ```bash
   source ${ASCEND_HOME_PATH}/set_env.sh
   ```

   `${ASCEND_HOME_PATH}` 为 CANN 软件包安装目录下的 cann 路径。请替换相关软件包的实际安装路径。

2. 根据实际情况修改 `CMakeLists.txt` 中的如下信息。
   - ASCEND_PATH：可通过 `set_env.sh` 设置 `$ASCEND_HOME_PATH` 自动指定。
   - PASS_SO_DIR：自定义融合 pass 动态库安装目录名，默认为 `pass_so_dir`。

3. 编译并安装：

   ```bash
   mkdir build && cd build
   cmake ..
   make -j$(nproc) data_transpose_fusion_pass
   make install
   ```

4. 若 build 目录被删除或 pass so 迁移，需将 es so 拷贝到安装目录：

   ```bash
   cp build/es_output/lib64/libes_all.so ${ASCEND_PATH}/opp/vendors/${PASS_SO_DIR}/custom_fusion_passes/
   ```

## 程序运行

### 方式一：格式验证（不安装 pass）

使用 `data/verify_format.sh` 脚本可以直接分析 Data 节点的格式：

```bash
cd data
bash verify_format.sh Ascend910_9362
```

脚本会自动：
1. 生成 ONNX 模型
2. 使用 ATC 编译并 dump 图
3. 分析 Data 节点格式

### 方式二：ATC 离线推理（安装 pass 后验证融合效果）

1. 设置环境变量，dump 出编译过程中的模型图：

   ```bash
   export DUMP_GE_GRAPH=2
   ```

2. 生成 ONNX 模型：

   ```bash
   cd data
   python3 gen_onnx.py
   ```

3. 执行 ATC 编译：

   ```bash
   atc --model=./model.onnx --framework=5 --soc_version=xxx --output=./model
   ```

4. 日志中出现如下打印即表示 pass 已生效：

   ```
   Define pattern for DataTransposeFusionPass
   Define MeetRequirements for DataTransposeFusionPass
   Define replacement for DataTransposeFusionPass
   Data node updated to NHWC format and shape
   ```

5. 对比 dump 图即可验证 Transpose 已被删除，Data 格式已变为 NHWC。

## 清理

测试完成后，执行清理：

```bash
make clean_custom_pass
```
