# 样例使用指导

## 功能描述

本样例以 BroadcastTo+LayerNorm 融合为 LayerNormV3 的融合 pass 为例，介绍 CaptureTensor 和多 Pattern 在融合 pass 中的使用。

该 pass 识别图中两个 BroadcastTo 分别扩展 gamma 和 beta 后送入 LayerNorm 的结构，将其替换为 LayerNormV3，其中 `begin_norm_axis` 和 `begin_params_axis` 设置为 -1，`epsilon` 从原始 LayerNorm 节点继承。

**支持两种场景：**
1. **1个输出场景**：只有 y 输出有消费者
2. **3个输出场景**：y、mean、variance 都有消费者

通过定义多个 Pattern 和 MeetRequirements 约束检查，动态返回对应的 Replacement。

## 目录结构

```
├── src
│   └── fuse_broadcastto_layernorm_pass.cpp  // pass实现文件
├── data
│   ├── torch_gen_onnx.py                    // 生成1输出测试ONNX模型的脚本
│   └── torch_gen_onnx_3outputs.py           // 生成3输出测试ONNX模型的脚本
├── CMakeLists.txt                           // 编译脚本
├── gen_es_api
│   └── CMakeLists.txt                       // 生成eager style api的编译脚本
└── README.md                                // 使用说明
```

## 环境要求

- 编译器：GCC >= 7.3.x
- Python >= 3.9
- onnx >= 1.14.0
- 已完成[相关环境准备](../../../../../docs/build.md)。

## 实现步骤

1. 定义类 `FuseBroadcastToLayerNormPass` 继承 `PatternFusionPass`。

2. 重写基类 `PatternFusionPass` 中的 3 个函数：

    - `Patterns` 定义**多个匹配模板**，用于匹配不同输出场景：
      - **Pattern 0（1个输出）**：只有 y 输出有消费者
      - **Pattern 1（3个输出）**：y、mean、variance 都有消费者
      - 每个 Pattern 都使用 `pattern->CaptureTensor()` 捕获 LayerNorm 节点，用于在 Replacement 中读取 epsilon 属性。

    - `MeetRequirements` 定义匹配约束条件：
      - 检查 boundary 的输出数量
      - 只允许 1 个输出或 3 个输出的场景
      - 其他输出数量的场景拒绝融合

    - `Replacement` 定义替换部分，**动态返回对应数量的输出**：
      - `match_result->GetCapturedTensor(kLayerNormCaptureIdx, layernorm_node)` 读取捕获的 LayerNorm 节点。
      - 从原始 LayerNorm 节点读取 epsilon 属性，传递给 LayerNormV3。
      - 创建 LayerNormV3，设置 `begin_norm_axis=-1`, `begin_params_axis=-1`。
      - 根据 boundary 输出数量，返回 1 个输出（y）或 3 个输出（y, mean, rstd）。

3. 注册 `FuseBroadcastToLayerNormPass` 为自定义融合 pass，执行阶段为 BeforeInferShape。

## 程序编译

1. 配置环境变量。

   运行软件包中设置环境变量脚本，命令如下：

   ```
   source ${ASCEND_PATH}/set_env.sh
   ```

   `${ASCEND_PATH}` 为 CANN 软件包安装目录下的 cann 路径。请替换相关软件包的实际安装路径，例如 `${INSTALL_PATH}/cann`。

2. 根据实际情况修改 **CMakeLists.txt** 文件中的如下信息。

   - ASCEND_PATH：可以设置默认的软件包路径，如果通过 set_env.sh 设置了 `$ASCEND_HOME_PATH`，无需修改。

   - target_include_directories：需要包含的头文件，对于本示例，无需修改。如果是用户自行开发的代码，当需要添加头文件时，在示例下方直接增加行即可，注意不要删除原有项目。如果网络中有自定义算子，请增加自定义算子的原型定义头文件。

   - target_link_libraries：需要链接的库，对于本示例，无需修改。如果是用户自行开发的代码，当需要添加链接库时，在示例下方直接增加行即可，注意不要删除原有项目。

      > 禁止链接软件包中的其他 so，否则后续升级可能会导致兼容性问题。

3. 依次执行:

   ```
   mkdir build && cd build
   cmake ..
   ```

4. 执行 make 命令编译自定义 pass so，成功编译后通过 make install 将动态库文件 libfuse_broadcastto_layernorm_pass.so 安装到自定义融合 pass 目录下。
   可以在 make 后增加可选参数 `-j$(nproc)` 用于并行执行构建任务，`$(nproc)` 动态获取 CPU 核心数。
   ```
   make -j$(nproc) fuse_broadcastto_layernorm_pass
   make install
   ```

## 程序运行

1. 配置环境变量(如已执行，跳过)。

    - 运行软件包中设置环境变量脚本，命令如下：

      ```
      source ${ASCEND_PATH}/set_env.sh
      ```

      `${ASCEND_PATH}` 请替换相关软件包的实际安装路径。

2. 生成测试 ONNX 模型。

    **场景1：1个输出（只有 y）**
    - 执行脚本生成只有 y 输出的测试模型：
      ```
      python3 torch_gen_onnx.py
      ```
    - 脚本会在当前目录生成 `model.onnx`，包含以下结构：
      ```
      gamma_small → Expand → gamma_big
      beta_small  → Expand → beta_big
      x, gamma_big, beta_big → LayerNormalization → y
      ```

    **场景2：3个输出（y, mean, variance）**
    - 执行脚本生成 y、mean、variance 都有输出的测试模型：
      ```
      python3 torch_gen_onnx_3outputs.py
      ```
    - 脚本会在当前目录生成 `model_3outputs.onnx`，包含以下结构：
      ```
      gamma_small → Expand → gamma_big
      beta_small  → Expand → beta_big
      x, gamma_big, beta_big → LayerNormalization → y, mean, variance
      mean → Add → mean_plus_1
      variance → Mul → variance_times_2
      y, mean_plus_1, variance_times_2 → Add → Add → output
      ```

3. 使用 ATC 离线推理。

    **验证场景1（1个输出）：**
    - 设置环境变量，dump 出编译过程中的模型图：
      ```
      export DUMP_GE_GRAPH=1
      ```
    - 执行 ATC 工具命令，`soc_version` 请根据实际环境修改：
      ```
      atc --model=./model.onnx --framework=5 --soc_version=xxx --output=./model
      ```
    - 日志打印内容：
      ```
      Define patterns for FuseBroadcastToLayerNormPass
      MeetRequirements for FuseBroadcastToLayerNormPass
      Boundary output num: 1
      MeetRequirements passed
      Define replacement for FuseBroadcastToLayerNormPass
      Returning 1 output (y only)
      LayerNormV3 created successfully
      ```

    **验证场景2（3个输出）：**
    - 执行 ATC 工具命令，`soc_version` 请根据实际环境修改：
      ```
      atc --model=./model_3outputs.onnx --framework=5 --soc_version=xxx --output=./model_3outputs
      ```
    - 日志打印内容：
      ```
      Define patterns for FuseBroadcastToLayerNormPass
      MeetRequirements for FuseBroadcastToLayerNormPass
      Boundary output num: 3
      MeetRequirements passed
      Define replacement for FuseBroadcastToLayerNormPass
      Returning 3 outputs (y, mean, rstd)
      LayerNormV3 created successfully
      ```

4. 查看运行结果

    **场景1验证结果（1个输出）：**

    - 执行完成后，目录下生成一系列 .pbtxt 文件。
      对比以下 dump 图：
        - `ge_onnx_xxxxx_PreRunBegin.pbtxt` 执行前 dump 图
        - `ge_onnx_xxxxx_RunCustomPassBeforeInfershape.pbtxt` 执行 InferShape 前的自定义 pass dump 图

      可以发现模型已按预期优化，即两个 BroadcastTo 与 LayerNorm 被 LayerNormV3 替换。

    - 检查融合结果统计：
      ```
      cat fusion_result.json
      ```
      预期输出包含：
      ```json
      {
        "session_and_graph_id_0_0": {
          "graph_fusion": {
            "FuseBroadcastToLayerNormPass": {
              "effect_times": "1",
              "match_times": "2"
            }
          }
        }
      }
      ```
      说明匹配了 2 次（1个输出和3个输出各一次），但只有 1 次生效（1个输出场景）。

    **场景2验证结果（3个输出）：**

    - 检查融合结果统计：
      ```
      cat fusion_result.json
      ```
      预期输出包含：
      ```json
      {
        "session_and_graph_id_0_0": {
          "graph_fusion": {
            "FuseBroadcastToLayerNormPass": {
              "effect_times": "2",
              "match_times": "2"
            }
          }
        }
      }
      ```
      说明匹配了 2 次，2 次都生效（1个输出和3个输出场景都成功融合）。

    **检查 LayerNormV3 节点属性（两个场景都适用）：**
    ```
    grep -A 50 'op_type: "ge:LayerNormV3"' ge_onnx_00000001_graph_0_RunCustomPassBeforeInfershape.pbtxt | grep -A 2 "begin_norm_axis\|begin_params_axis\|epsilon"
    ```
    预期输出：
    ```
    name: "begin_norm_axis"
    i: -1
    --
    name: "begin_params_axis"
    i: -1
    --
    name: "epsilon"
    f: 1e-06
    ```

   - 若未获得预期结果，可设置如下环境变量（如使用 atc 命令，还需添加参数 `--log=debug`）让日志打印到屏幕，来定位原因。
     ```bash
      export ASCEND_SLOG_PRINT_TO_STDOUT=1 #日志打印到屏幕
      export ASCEND_GLOBAL_LOG_LEVEL=0 #日志级别为debug级别
     ```

## 关键实现细节

### 多 Pattern 定义

定义两个 Pattern 以匹配不同输出场景：

**Pattern 0（1个输出）：**
```cpp
auto [x, gamma_small, shape1, beta_small, shape2] = graph_builder.CreateInputs<5>();
auto gamma_big = es::BroadcastTo(gamma_small, shape1);
auto beta_big = es::BroadcastTo(beta_small, shape2);
auto layernorm = es::LayerNorm(x, gamma_big, beta_big, 0, 0, 0.0000001f);
auto graph = graph_builder.BuildAndReset({layernorm.y});  // 只输出 y
```

**Pattern 1（3个输出）：**
```cpp
auto [x, gamma_small, shape1, beta_small, shape2] = graph_builder.CreateInputs<5>();
auto gamma_big = es::BroadcastTo(gamma_small, shape1);
auto beta_big = es::BroadcastTo(beta_small, shape2);
auto layernorm = es::LayerNorm(x, gamma_big, beta_big, 0, 0, 0.0000001f);
auto graph = graph_builder.BuildAndReset({layernorm.y, layernorm.mean, layernorm.variance});  // 输出 y, mean, variance
```

### CaptureTensor 捕获 LayerNorm 节点

两个 Pattern 都捕获 LayerNorm 节点，用于在 Replacement 中读取 epsilon 属性：

```cpp
pattern->CaptureTensor({*layernorm.y.GetProducer(), 0});
```

### MeetRequirements 约束检查

检查 boundary 的输出数量，只允许 1 个或 3 个输出的场景：

```cpp
bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
  auto boundary = match_result->ToSubgraphBoundary();
  std::vector<SubgraphOutput> all_outputs;
  boundary->GetAllOutputs(all_outputs);
  
  // 只支持 1 个输出或 3 个输出
  if (all_outputs.size() != 1 && all_outputs.size() != 3) {
    return false;
  }
  return true;
}
```

### 动态 Replacement 定义

根据 boundary 输出数量，动态返回对应数量的输出：

```cpp
GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
  // 读取 epsilon 属性
  NodeIo layernorm_node;
  match_result->GetCapturedTensor(kLayerNormCaptureIdx, layernorm_node);
  float epsilon = 0.0000001f;
  layernorm_node.node.GetAttr("epsilon", epsilon);
  
  // 获取 boundary 输出数量
  auto boundary = match_result->ToSubgraphBoundary();
  std::vector<SubgraphOutput> all_outputs;
  boundary->GetAllOutputs(all_outputs);
  size_t num_outputs = all_outputs.size();
  
  // 创建 Replacement
  auto replace_graph_builder = es::EsGraphBuilder("replacement");
  auto [r_x, r_gamma, r_shape1, r_beta, r_shape2] = replace_graph_builder.CreateInputs<5>();
  auto layernormv3 = es::LayerNormV3(r_x, r_gamma, r_beta, -1, -1, epsilon);
  
  // 动态返回对应数量的输出
  if (num_outputs == 1) {
    return replace_graph_builder.BuildAndReset({layernormv3.y});
  } else {
    return replace_graph_builder.BuildAndReset({layernormv3.y, layernormv3.mean, layernormv3.rstd});
  }
}
```

### 重要约束

1. **输入数量必须匹配**：Pattern 有 5 个输入，Replacement 也必须有 5 个输入，即使 `r_shape1` 和 `r_shape2` 不使用。

2. **LayerNormV3 输出约束**：LayerNormV3 算子约束 `output_mean` 和 `output_rstd` 要么都没有消费者，要么都有消费者。因此：
   - 1个输出场景：只返回 `y`
   - 3个输出场景：返回 `y, mean, rstd`

3. **属性继承**：使用 CaptureTensor 捕获原 LayerNorm 节点，从原节点读取 `epsilon` 属性并传递给 LayerNormV3。

4. **多 Pattern 匹配顺序**：GE 框架会按 Pattern 定义顺序依次尝试匹配，第一个匹配成功的 Pattern 会被使用。
