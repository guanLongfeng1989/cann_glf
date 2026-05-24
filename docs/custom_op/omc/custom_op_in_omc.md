# 自定义算子入图支持omc格式

## 需求背景：

omc格式是基于om的另一个编译时om格式，其特点是omc中全是基于taskdef来组织模型中的可执行任务。

当前语言无关自定义算子已经支持在om里的打包。需要分析如何支持omc格式。

## 需求目标：

1. 开发者基于custom op.h开放的接口进行开发，可以考虑扩展当前接口
2. 扩展接口时，只能使用external数据结构。
3. 不将自定义算子的so打包进omc，因为omc不希望在执行时运行so。原因：so对版本要求，升级不稳定。

## 参考：

自定义算子头文件：/home/hugo/code/ge_open/inc/graph_metadef/external/graph/custom_op.h

omc打包代码：/home/hugo/code/ge_open/inc/framework/common/helper/mobile_model_helper.h

## 约束：

不明确的概念、决策都要经过我。