

# 问题
## 存在shape中带有-1/-2的算子

## 模型存在对 Tiling 值有依赖的算子，但是未配置 Tiling 下沉



## unknown shape 与 fixed feature memory

unknown shape 不能用 fixed feature memory，原因是：
1. 内存大小不确定
2. 地址无法固定
3. 复用困难
4. 性能考虑


## HostCpu Engine 被标识为 unknown shape 的原因

- HostCpu Engine 依赖运行时调度器来执行
- 它的执行需要在运行时动态调度，不能在编译器期完全确定
- 因此被标记为 unknown shape，需要运行时动态调度


从图构建向前推

GraphBuilder::Build
```
ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED / ATTR_NAME_GRAPH_UNKNOWN_FLAG
看这两个属性是什么情况被打上的 
```

属性：ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED

找到方法：DynamicShapePartitioner::IsGraphNeedUnknownShapePartition

该方法大致逻辑是：根据已知的情况来判断，如果都不符合，则打上 ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED 
1. 是否有属性 ATTR_NAME_NO_NEED_DYNAMIC_SHAPE_PARTITION。  构造的子图都会打上这个属性
2.   // 动态节点支持no tiling时:
     // 1. 若是子图分档场景，则必须要走静态图；
     // 2. 若存在动态节点，且动态节点支持no tiling，则走静态图(不包括Data及NetOutput)
     // 3. 若非上述场景，存在动态节点就应该走动态图拆分，比如Data(-1)->NetOutput(-1)，必须走动态图拆分，否则加载会出错
3. 前面符合条件的结束。
4. 打上属性 ATTR_NAME_GRAPH_UNKNOWN_FLAG
5. 单算子场景（这里不考虑）
6. 打上属性 ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED（ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED仅有此处会打）


属性：ATTR_NAME_GRAPH_UNKNOWN_FLAG

这个属性打的位置会比较多。


ATTR_NAME_IS_UNKNOWN_SHAPE
