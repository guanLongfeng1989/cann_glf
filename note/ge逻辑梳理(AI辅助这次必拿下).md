## 目录结构



```
- api
- base
- compiler
	- api
	- engines
	- graph
	- graphcompiler
	- host_kernels
	- opcompiler
	- opt_info
- dflow (LLM场景使用，有一套专门的接口，不涉及)
- parser
	- caffe
	- onnx
	- tensorflow
	- common
	- func_to_graph
- runtime
	- v1
	- v2
- graph_metadef -- 这是从metadef仓迁移过来的
	- base
	- exe_graph
	- ops
	- proto   -- 定义caffe\onnx\tf框架的模型结构，便于后面转成GE图结构
	- register

# 整体结构

atc -> parser -> compiler -> OM -> runtime(静态走v1,动态走v2)

```





