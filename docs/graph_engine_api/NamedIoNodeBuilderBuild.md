# Build<a name="ZH-CN_TOPIC_0000002520225203"></a>

## 产品支持情况<a name="section789110355117"></a>

| 产品 | 是否支持 |
| :--- | :---: |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

## 头文件/库文件<a name="section710017525395"></a>

-   头文件：#include <graph/named_io_node_builder.h>
-   库文件：libgraph.so、libgraph_static.a

## 功能说明<a name="section44282633"></a>

构建节点，执行IR恢复，添加到Graph。Build完成后返回的GNode已被添加到Graph中，携带与运行环境IR兼容的输入/输出IR元信息。

执行流程如下：
1. 参数校验（Type必填、算子已注册、未重复Build）。
2. 创建OpDesc（有端口描述，无IR定义）。
3. 写入用户属性。
4. 恢复IR定义（RecoverOpDescIrDefinition）。
5. 校验输入/输出实例与恢复后的IR兼容（ValidateIrInstance）。
6. 添加节点到Graph。
7. 返回unique_ptr<GNode>，成功时清空error_message。

## 函数原型<a name="section1831611148525"></a>

```
std::unique_ptr<GNode> Build(AscendString &error_message)
```

## 参数说明<a name="section62999336"></a>

| 参数名 | 输入/输出 | 描述 |
| :--- | :---: | :--- |
| error_message | 输出 | 构建失败时的错误信息。成功时error_message被清空。 |

## 返回值说明<a name="section30123069"></a>

| 类型 | 描述 |
| :--- | :--- |
| std::unique_ptr<GNode> | 成功时返回GNode的unique_ptr，已被添加到Graph中。失败时返回nullptr。 |

## 约束说明<a name="section24049045"></a>

-   Build只能调用一次，二次调用返回nullptr并输出错误信息"Build() has already been called on this builder"。
-   节点类型必须在OperatorFactory中有注册，否则Build返回nullptr。
-   输入/输出实例需按IR定义顺序添加，否则Build返回nullptr。
-   Data和NetOutput节点会跳过IR恢复和校验，Build可直接成功。
-   本Builder保证返回的GNode携带与运行环境IR兼容的输入/输出IR元信息，不保证属性完备性校验。如需完备校验，建议使用CompliantNodeBuilder接口。

## 调用示例<a name="section16305113853314"></a>

```
ge::Graph graph("test_graph");
ge::AscendString error_msg;

// 构建一个Add算子节点
auto node = ge::NamedIoNodeBuilder(graph)
    .Type("Add")
    .Name("add_node")
    .AddInput("x1")
    .AddInput("x2")
    .AddOutput("y")
    .Build(error_msg);

if (node != nullptr) {
    // 构建成功，节点已被添加到graph中
} else {
    // 构建失败，查看error_msg获取错误信息
}
```