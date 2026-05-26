# dag node标签
## 背景
用户期望某一部分node跑在同一个流上，并且当前GE提供了一个标签，打上同一个标签的跑在同一个流上：
op_desc, public_attr::USER_STREAM_LABEL, usr_stream_label
## 目标
在从GE图到minidag图的时候，将标签信息同步到minidag图上，可以给DAGNode增加一个字段用于存储该信息。

# limit
minidag算法部分需要从DAGGraph中获取AIC AIV，需要在graph中新增一个成员，该成员是一个结构体，里面存了这些信息。

# 预留字段
minidag将来可能扩展，对于这些struct需要保留预留的空间以便于后续的字段增加 扩展。