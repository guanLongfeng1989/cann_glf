# 样例使用指导<a name="ZH-CN_TOPIC_0345664697"></a>

## 功能描述<a name="section5991635456363"></a>

本样例以BatchMatMulV2展平融合pass为例，介绍将BatchMatMul展平为MatMul的融合pass实现，
提供atc工具离线编译模型验证方式，pass使用eager style api和融合接口实现。

融合原理：将A[b,m,k] @ B[k,n]的BatchMatMulV2运算，通过Reshape展平为[b*m,k]@[k,n]的MatMulV2运算，
再通过Reshape恢复为[b,m,n]的输出形状。

## 目录结构<a name="section7668345634665"></a>

```
├── src
│   ├──batch_matmul_flatten_pass.cpp  // pass实现文件
├── CMakeLists.txt                     // 编译脚本
├── data
│   ├──gen_onnx.py                     // onnx导出脚本用于ATC离线验证（支持--batch/--m/--k/--n参数）
│   ├──quick_verify.sh                 // 一键式验证脚本（支持传入shape和执行次数）
│   ├──benchmark_model.cpp             // 性能测试程序源码
├── gen_es_api
│   ├──CMakeLists.txt                  // 生成eager style api的编译脚本
```

## 环境要求<a name="section383335652346"></a>

- 编译器：GCC >= 7.3.x
- 使用python及其依赖库版本：python>=3.9、onnx
- 已完成[相关环境准备](../../../../docs/build.md)。

## 实现步骤

1. 定义类`BatchMatmulFlattenPass`继承`PatternFusionPass`。
2. 重写基类`PatternFusionPass`中的3个函数：
    - `Patterns`定义匹配模板，用于在整图中获取与该模板相同的拓扑。
      - `pattern->CaptureTensor()`捕获BatchMatMul节点，用于读取属性和输入shape。
    - `MeetRequirements`对模板匹配到的拓扑进行筛选。
      - 检查输入A为3维、输入B为2维、transpose属性为false。
    - `Replacement`定义替换部分。
      - 构建Reshape+MatMulV2+Reshape替换图，根据shape是否动态选择Const或动态计算reshape目标shape。
      - 使用`InferShapeAndCheckSupport`验证替换图正确性。
3. 注册`BatchMatmulFlattenPass`为自定义融合pass，执行阶段为AfterInferShape。

## 程序编译<a name="section6645633456813"></a>

1. 配置环境变量。

   运行软件包中设置环境变量脚本，命令如下：
    
   ```
   source ${ASCEND_PATH}/set_env.sh
   ```
    
   `${ASCEND_PATH}`为CANN软件包安装目录下的cann路径。请替换相关软件包的实际安装路径，例如`${INSTALL_PATH}/cann`。

2. 根据实际情况修改**CMakeLists.txt**文件中的如下信息。

   - ASCEND_PATH：可以设置默认的软件包路径，如果通过set_env.sh设置了`$ASCEND_HOME_PATH`，无需修改。

   - target_include_directories：需要包含的头文件，对于本示例，无需修改。如果是用户自行开发的代码，当需要添加头文件时，在示例下方直接增加行即可，注意不要删除原有项目。如果网络中有自定义算子，请增加自定义算子的原型定义头文件。

   - target_link_libraries：需要链接的库，对于本示例，无需修改。如果是用户自行开发的代码，当需要添加链接库时，在示例下方直接增加行即可，注意不要删除原有项目。

      > 禁止链接软件包中的其他so，否则后续升级可能会导致兼容性问题。

3. 执行如下命令生成eager style api

   依次执行:

   ```
   mkdir build && cd build
   cmake ..
   ```
   执行后，在**build**目录下产生的es_all_build/generated_code目录中包含es构图api的头文件及源码。

4. 执行make命令编译自定义pass so，成功编译后通过make install将动态库文件libbatch_matmul_flatten_pass.so安装到自定义融合pass目录下。
   可以在make后增加可选参数`-j$(nproc)`用于并行执行构建任务，`$(nproc)`动态获取CPU核心数。
   ```
   make -j$(nproc) batch_matmul_flatten_pass
   make install
    ```

## 程序运行<a name="section4524573456563512"></a>

1. 配置环境变量(如已执行，跳过)。

    - 运行软件包中设置环境变量脚本，命令如下：

      ```
      source ${ASCEND_PATH}/set_env.sh
      ```

      `${ASCEND_PATH}`请替换相关软件包的实际安装路径。

2. 使用ATC离线推理。

     - 设置环境变量，dump出编译过程中的模型图：
       ```
       export DUMP_GE_GRAPH=1
       ```
     - 进入data目录执行.py文件导出onnx（文件中使用了onnx库，运行前请确保安装）：
       ```
       python3 gen_onnx.py
       ```
     - 也可指定shape参数导出不同shape的模型：
       ```
       python3 gen_onnx.py --batch 32 --m 64 --k 512 --n 256
       ```
     - 执行结束后，在data目录下生成.onnx格式的模型文件，名称为model.onnx。
     - 执行ATC工具命令(关于ATC工具的详细说明，请前往[昇腾文档](https://www.hiascend.com/zh/document)搜索文档"ATC离线模型编译工具")，`soc_version`请根据实际环境修改：
       ```
       atc --model=./model.onnx --framework=5 --soc_version=Ascend910B1 --output=./model_fused
       ```
     - 日志打印内容：
       ```
       Define pattern for BatchMatmulFlattenPass
       Define MeetRequirements for BatchMatmulFlattenPass
       Define replacement for BatchMatmulFlattenPass
       Created node: Reshape
       Created node: MatMulV2
       Created node: Reshape
       InferShapeAndCheckSupport success
       ```

3. 查看运行结果

     - 执行完成后，目录下生成一系列dump图文件（.pbtxt和.txt两种格式）。
       对比以下dump图：
         - `ge_proto_xxxxx_graph_x_PreRunBegin.txt`执行前dump图，应包含BatchMatMulV2节点
         - `ge_proto_xxxxx_graph_x_RunCustomPass_AfterInferShape.txt`执行InferShape后的自定义pass dump图，应包含Reshape+MatMulV2+Reshape节点，不再包含BatchMatMulV2节点

       可以发现模型已按预期优化，即BatchMatMulV2被Reshape+MatMulV2+Reshape替换。

4. 一键式验证（可选）

     - 使用quick_verify.sh脚本可一键完成编译、ATC、dump图检查和性能测试：
       ```
       cd data
       ./quick_verify.sh [batch] [m] [k] [n] [test_rounds]
       ```
     - 默认参数：batch=32, m=64, k=512, n=256, test_rounds=3
     - 示例：
       ```
       ./quick_verify.sh              # 使用默认shape
       ./quick_verify.sh 16 128 1024 512 5  # 自定义shape和5轮测试
       ```
     - 脚本会自动：
       1. 检查并编译Pass（如未编译）
       2. 检查并编译benchmark_model
       3. 生成ONNX模型
       4. ATC编译融合模型
       5. 检查dump图验证融合效果
       6. 运行多轮性能测试
       7. 清理所有中间文件

     - 若未获得预期结果，可设置如下环境变量（如使用atc命令，还需添加参数`--log=debug`）让日志打印到屏幕，来定位原因。
       ```bash
        export ASCEND_SLOG_PRINT_TO_STDOUT=1 #日志打印到屏幕
        export ASCEND_GLOBAL_LOG_LEVEL=0 #日志级别为debug级别
       ```