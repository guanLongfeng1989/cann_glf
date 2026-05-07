# NamedIoNodeBuilder构造函数<a name="ZH-CN_TOPIC_0000002488071607"></a>

## 产品支持情况<a name="section789110355111"></a>

| 产品 | 是否支持 |
| :--- | :---: |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

## 头文件/库文件<a name="section710017525389"></a>

-   头文件：#include <graph/named_io_node_builder.h>
-   库文件：libgraph.so、libgraph_static.a

## 功能说明<a name="zh-cn_topic_0204328165_zh-cn_topic_0182636384_section36893359"></a>

NamedIoNodeBuilder构造函数，创建基于IR恢复的节点构建器对象。

用户按其感知的算子IR版本，依次提供输入/输出实例名称、描述和属性；构建器基于运行环境中已注册的算子IR版本恢复完整IR定义（ir_inputs、ir_outputs、ir_attr_names等），并校验用户提供的输入/输出实例名称、顺序与恢复后的IR兼容。

## 函数原型<a name="zh-cn_topic_0204328165_zh-cn_topic_0182636384_section136951948195410"></a>

```
explicit NamedIoNodeBuilder(Graph &graph)
~NamedIoNodeBuilder()
```

## 参数说明<a name="section144401754174019"></a>

| 参数名 | 输入/输出 | 描述 |
| :--- | :---: | :--- |
| graph | 输入 | 所属的图对象，构建完成的节点将被添加到此图中。 |

## 返回值说明<a name="zh-cn_topic_0204328165_zh-cn_topic_0182636384_section35572113"></a>

构造函数返回NamedIoNodeBuilder类型的对象。

## 约束说明<a name="zh-cn_topic_0204328165_zh-cn_topic_0182636384_section62768826"></a>

-   NamedIoNodeBuilder对象不可拷贝构造和赋值。
-   构建器对象调用Build后不应再次使用。