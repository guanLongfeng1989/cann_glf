# --h2d\_overlapped\_with\_compute

## 产品支持情况

全量芯片支持。

## 功能说明

使能静态shape模型输入H2D拷贝与模型计算重叠。开启后，GE在编译期根据输入Data节点的首个消费节点位置生成拷贝计划，运行期将部分输入H2D拷贝放到模型执行期间，通过copy stream和event等待保证正确性。

## 关联参数

无。

## 参数取值

**参数值：**

- `0`：关闭输入H2D拷贝与模型计算重叠。默认值。
- `1`：开启默认规划策略，由GE自动选择可与模型计算重叠的输入分组。
- 逗号分隔的boundary index列表，例如`44,64,68`：按输入base group的排序结果手动指定分组边界。

boundary index用于描述编译期输入base group序列的边界。GE会先根据输入Data节点的首个消费节点和wait point信息生成base group，再按base group内最早首个消费节点的拓扑序排序；拓扑序更小的base group排在前面。若多个输入的首个消费节点相同，且wait point信息相同，会归入同一个base group，boundary index不能拆分同一个base group内部的输入。若不同base group的最早首个消费节点拓扑序相同，手动配置时以GE日志打印的base group index为准。

例如，配置`44,64,68`表示按上述排序后的base group序列被切分为`[0,44)`、`[44,64)`、`[64,68)`和`[68,N)`四段，其中中间两段`[44,64)`、`[64,68)`进入planned H2D拷贝，首段和尾段保留在模型执行前同步拷贝。

**参数默认值**：`0`

## 推荐配置及收益

该参数适用于静态shape模型，且模型存在较多host输入H2D拷贝开销、模型前段计算能够覆盖部分输入拷贝的场景。默认建议配置为`1`，由GE自动规划；如profiling显示某个planned分组等待过长，可结合GE日志中的base group index和wait point信息，使用boundary index手动调整分组。

## 示例

```bash
atc --h2d_overlapped_with_compute=1 --model=model.onnx ...
```

```bash
atc --h2d_overlapped_with_compute=44,64,68 --model=model.onnx ...
```

## 依赖约束

- 仅对静态shape模型生效。
- 手动配置boundary index时，index必须是非负整数，且按升序排列。
- boundary index基于编译期base group序列，建议以GE日志打印的base group index为准，模型结构变化后需要重新确认。
