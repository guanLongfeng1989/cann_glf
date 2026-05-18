# 样例使用指导

## 功能描述

本样例是一个图引擎推理onnx/air/pb离线模型的基础示例，演示了如何利用**GE API**和**ACL API**实现onnx/air/pb离线模型的异步推理流程
本样例主要包含了三种使用场景：
1. 静态模型推理
2. 动态模型推理
3. 带通信算子的模型多进程多卡推理

## 目录结构

```
├── src
│   ├──model_inference.cc               // 模型推理实现文件
│   ├──model_inference.h                // 模型推理头文件
│   ├──tensor_utils.cc         // 构造tensor数据实现文件
|   |──tensor_utils.h          // 构造tensor数据头文件
|   |──args_parser.cc          // 解析输入信息实现文件
|   |──args_parser.h           // 解析输入信息头文件
|   |──run_graph_async.h         // 主函数
├── CMakeLists.txt             // 编译脚本
```

## 环境要求
- 已完成[昇腾AI软件栈在开发环境上的部署](../../docs/build.md#2-安装软件包)

## 实现步骤
1. 图构建：使用aclgrphParseONNX解析onnx模型文件（根据模型的type不同，解析接口不同），构建GE计算图。
2. 图编译与加载：通过GE API(ge::Graph, ge::Session)进行图的编译(Compile)和加载(Load)。
3. 数据准备与执行：根据模型输入结构构造随机数据，使用GE API进行推理。
4. 模型执行结束后，会执行提前注册的callback函数，处理输出数据

## 构建验证

假设toolkit的安装目录为install_path, 例如`/home/HwHiAiUser/Ascend/cann/`

1. 配置环境变量。
   ```bash
   source ${install_path}/set_env.sh
   ```
2. 下载模型到环境，当前样例使用的model目录下的网络模型文件（\*.onnx/\*.air/\*.pb）。

3. 执行如下命令，编译生成可执行文件
   ```
   mkdir build && cd build
   cmake ..
   make
   ```
   执行后，在**build**目录下产生run_graph_exec可执行文件

4. 执行如下命令，运行一个简单的使用GE引擎推理模型的样例。
   ```shell
   # 1. 推理一个静态模型，需要传入output_shapes用来申请输出内存
   ./build/run_graph_exec --model_path="./model/conv2d.onnx" --model_type=2 --device_id=1 --input_shapes="0:[1,1,5,5]" --output_shapes="0:[1,1,5,5]" --is_static_model=true

   # 2. 推理一个动态模型, output_shapes可传可不传
   ./build/run_graph_async --model_path="./model/dynamic_conv2d.onnx" --model_type=2 --device_id=1 --input_shapes="0:[1,3,224,224]" --is_static_model=false
   # 3. 推理一个带通信算子的模型，使用多卡多进程推理，此时推理时需要传入rank_table.json文件，用来创建通信域
   ./build/run_graph_async --model_path="./model/mp_rank1.air" --model_type=1 --device_id=0 --input_shapes="0:[2,2];1:[2,2]" --output_shapes="0:[2,2]" --is_static_model=true --rank_table="./rank_table/rank_table_2p.json" &
   ./build/run_graph_async --model_path="./model/mp_rank1.air" --model_type=1 --device_id=1 --input_shapes="0:[2,2];1:[2,2]" --output_shapes="0:[2,2]" --is_static_model=true --rank_table="./rank_table/rank_table_2p.json" &
   ```