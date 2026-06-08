# CompliantNodeBuilder V2 接口兼容性背景说明

## 背景

`CompliantNodeBuilder` 原有的 IR 定义接口使用 `std::vector` 传递结构体参数：

```cpp
CompliantNodeBuilder &IrDefInputs(std::vector<IrInputDef> input_ir_def);
CompliantNodeBuilder &IrDefOutputs(std::vector<IrOutputDef> output_ir_def);
CompliantNodeBuilder &IrDefAttrs(std::vector<IrAttrDef> attr_ir_def);
```

其中 `IrInputDef`、`IrOutputDef`、`IrAttrDef` 内部包含 `std::string` 等 C++ 标准库对象。该接口对外暴露了 C++ ABI 相关的数据结构，当调用方与 GE 使用不同编译器、不同 libstdc++ ABI，或不同 `_GLIBCXX_USE_CXX11_ABI` 配置时，结构体内存布局和对象生命周期可能不一致，从而带来 ABI 兼容风险。

为了解决该问题，GE 已通过 PR 新增 ABI 更稳定的 V2 接口：

```cpp
CompliantNodeBuilder &IrDefInputsV2(const IrInputDefV2 *input_ir_def, size_t input_ir_def_num);
CompliantNodeBuilder &IrDefOutputsV2(const IrOutputDefV2 *output_ir_def, size_t output_ir_def_num);
CompliantNodeBuilder &IrDefAttrsV2(const IrAttrDefV2 *attr_ir_def, size_t attr_ir_def_num);
```

V2 定义对象通过 pimpl 隐藏内部实现，对外避免直接传递包含 `std::string` 的结构体，从而降低外部调用方直接使用 `CompliantNodeBuilder` 时的 C++ ABI 风险。

## 已完成的 GE 侧改动

GE 侧在新增 V2 接口后，也同步修改了部分公共模板函数实现。例如 `EsGraphBuilder::CreateConst<T>` 的模板实现会在头文件中直接构造 `Const` 节点。为了避免外部用户直接实例化该模板时继续命中旧的 ABI 不安全接口，模板内部已切换为：

```cpp
.IrDefOutputsV2(...)
.IrDefAttrsV2(...)
```

这个改动解决的是“外部源码直接使用 GE 公共头文件模板函数，且外部编译环境与 GE ABI 不一致”的问题。

## 新引入的问题

算子包和 GE 包支持独立升降级。算子仓使用新 GE 头文件编译时，如果某个公共模板函数在算子 so 内被实例化，模板内部对 V2 接口的调用会变成算子 so 的动态未定义符号，例如：

```text
U ge::es::CompliantNodeBuilder::IrAttrDefV2::IrAttrDefV2(...)
U ge::es::CompliantNodeBuilder::IrAttrDefV2::~IrAttrDefV2()
U ge::es::CompliantNodeBuilder::IrDefAttrsV2(...)
U ge::es::CompliantNodeBuilder::IrDefOutputsV2(...)
```

这些符号只有新增 V2 接口后的 GE 包才提供。如果该算子 so 被部署到老 GE 包环境中，老 GE 包不包含 V2 符号，动态加载阶段可能因符号无法解析而失败。

因此，这里存在两个目标之间的冲突：

- V2 接口用于解决外部调用 `CompliantNodeBuilder` 时的 C++ ABI 不安全问题。
- 内部算子包需要保持与老 GE 包的二进制兼容，不能在算子 so 中引入老 GE 包没有的 V2 动态符号。

## 根因

问题不一定来自算子源码显式调用 V2 接口。即使算子仓源码中 grep 不到 `IrAttrDefV2`，只要调用了 GE 公共头文件中的模板函数，模板函数就会在算子 so 编译时展开。

典型触发方式是调用 `EsGraphBuilder::CreateConst<T>` 的通用模板重载：

```cpp
builder.CreateConst(value, dims, DT_INT64, FORMAT_ND);
builder.CreateConst(value, dims, DT_FLOAT);
```

该模板实现位于 GE 公共头文件中，内部构造 `Const` 时调用 V2 接口。由于模板在调用方实例化，V2 符号会出现在算子 so 的动态符号表中。

## 涉及的 V2 接口和依赖范围

`CompliantNodeBuilder` 新增的 V2 接口完整包括三类：

```cpp
CompliantNodeBuilder &IrDefInputsV2(const IrInputDefV2 *input_ir_def, size_t input_ir_def_num);
CompliantNodeBuilder &IrDefOutputsV2(const IrOutputDefV2 *output_ir_def, size_t output_ir_def_num);
CompliantNodeBuilder &IrDefAttrsV2(const IrAttrDefV2 *attr_ir_def, size_t attr_ir_def_num);
```

同时，V2 接口会配套使用对应的定义对象：

```cpp
CompliantNodeBuilder::IrInputDefV2
CompliantNodeBuilder::IrOutputDefV2
CompliantNodeBuilder::IrAttrDefV2
```

但当前算子包问题的实际触发路径是 `Const` 构造，因此范围不是完整三类 V2 接口，而是输出和属性两类 V2 符号。

### 当前 `CreateConst<T>` 路径实际引入的 V2 符号

`EsGraphBuilder::CreateConst<T>` 的模板实现直接调用：

```cpp
.IrDefOutputsV2({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
.IrDefAttrsV2({{"value", ge::es::CompliantNodeBuilder::kEsAttrOptional, "VT_TENSOR", av}})
```

这会在算子 so 中间接产生以下动态未定义符号：

```text
U ge::es::CompliantNodeBuilder::IrOutputDefV2::IrOutputDefV2(char const*, ge::es::CompliantNodeBuilder::IrOutputType, char const*)
U ge::es::CompliantNodeBuilder::IrOutputDefV2::~IrOutputDefV2()
U ge::es::CompliantNodeBuilder::IrDefOutputsV2(ge::es::CompliantNodeBuilder::IrOutputDefV2 const*, unsigned long)
U ge::es::CompliantNodeBuilder::IrAttrDefV2::IrAttrDefV2(char const*, ge::es::CompliantNodeBuilder::IrAttrType, char const*, ge::AttrValue const&)
U ge::es::CompliantNodeBuilder::IrAttrDefV2::~IrAttrDefV2()
U ge::es::CompliantNodeBuilder::IrDefAttrsV2(ge::es::CompliantNodeBuilder::IrAttrDefV2 const*, unsigned long)
```

其中构造和析构符号来自 initializer list 中临时 `IrOutputDefV2` / `IrAttrDefV2` 对象的创建和销毁；`IrDefOutputsV2` / `IrDefAttrsV2` 来自 inline wrapper 最终调用的指针版本接口。

### 当前未由 `CreateConst<T>` 引入的 V2 符号

`IrInputDefV2` 和 `IrDefInputsV2` 也是 GE V2 接口的一部分，但当前 `CreateConst<T>` 构造的是 `Const` 节点，该节点没有输入定义，因此该路径不会引入：

```text
ge::es::CompliantNodeBuilder::IrInputDefV2::IrInputDefV2(...)
ge::es::CompliantNodeBuilder::IrInputDefV2::~IrInputDefV2()
ge::es::CompliantNodeBuilder::IrDefInputsV2(...)
```

如果算子仓生产代码后续直接调用 `CompliantNodeBuilder::IrDefInputsV2(...)`，或调用其他在公共头文件中 inline/template 展开的 V2 输入定义构造逻辑，则 `IrInputDefV2` 也会进入风险范围。本次排查中 ops_math 和 ops_nn 生产代码未发现这类直接调用。

### GE 库内部 V2 使用不属于算子 so 侧新增依赖范围

GE 自身实现中也存在 V2 使用，例如 `EsCreateConstInt64`、`EsCreateVariable`、`EsCreateGraphInputWithDetails` 等 C API 的实现可能在 `libeager_style_graph_builder_base.so` 内部调用 V2 接口。该类符号属于 GE 库自身的内部实现依赖，不会因为算子仓调用非模板 C API 而展开到算子 so 中。

本次需要规避的是“新 GE 头文件中的 public template/inline 在算子 so 编译期展开，导致算子 so 自身出现老 GE 包无法解析的 V2 未定义符号”。

## 内部算子仓配合方案

内部算子仓应避免在生产代码中调用会实例化 V2 接口的公共模板函数。对于当前排查到的 `CreateConst` 场景，如果常量类型和格式可以由已有非模板接口覆盖，应切换为非模板重载。

例如，以下写法会命中通用模板，可能引入 V2 符号：

```cpp
builder.CreateConst(shape_value, shape_dims, DT_INT64, FORMAT_ND);
builder.CreateConst(stride_value, stride_dims, DT_INT32, FORMAT_ND);
builder.CreateConst(boundaries, dims, DT_FLOAT);
```

应改为已有的两参非模板重载：

```cpp
builder.CreateConst(shape_value, shape_dims);
builder.CreateConst(stride_value, stride_dims);
builder.CreateConst(boundaries, dims);
```

这些两参重载会调用 `EsCreateConstInt64`、`EsCreateConstInt32`、`EsCreateConstFloat` 等 C 风格导出函数，不会在算子 so 侧展开 `IrDefAttrsV2` / `IrDefOutputsV2`。

## 当前涉及范围

当前在 ops_math 和 ops_nn 的生产代码中，命中通用模板的 `CreateConst` 调用均满足以下条件：

- dtype 为 `DT_INT64`、`DT_INT32` 或 `DT_FLOAT`。
- format 为默认 `FORMAT_ND` 或显式 `FORMAT_ND`。
- 均存在可替代的两参非模板重载。

因此当前可以通过算子仓局部替换完成规避，不需要修改算子逻辑，也不需要改变 GE 包接口。

具体命中范围如下。

ops_math 中需要从通用模板切换到两参非模板重载的调用：

```text
random/drop_out_v3/op_graph/fusion_pass/drop_out_v3_split_fusion_pass.cpp
  builder.CreateConst(shapeValue, info.noiseShapeDims, DT_INT64, FORMAT_ND)
  builder.CreateConst(seed1Value, seed1Dims, DT_INT64, FORMAT_ND)

random/stateless_bernoulli/op_graph/fusion_pass/stateless_bernoulli_fusion_pass.cpp
  replaceGraphBuilder.CreateConst(shapeValue, shapeDims, DT_INT64, FORMAT_ND)
```

ops_nn 中需要从通用模板切换到两参非模板重载的调用：

```text
index/index_put_v2/op_graph/fusion_pass/index_put_v2_fusion_pass.cpp
  builder.CreateConst(strideVec, {static_cast<int64_t>(strideVec.size())}, DT_INT32, FORMAT_ND)
  builder.CreateConst(xShapeSizeVec, {static_cast<int64_t>(xShapeSizeVec.size())}, DT_INT32, FORMAT_ND)

index/bucketize_v2/op_graph/fusion_pass/bucketize_v2_fusion_pass.cpp
  replace_graph_builder.CreateConst(boundaries, dims, DT_FLOAT)
```

以下生产代码中的 `CreateConst` 已经是两参非模板重载，不会在算子 so 侧展开 V2 接口，不属于本次需要修改的范围：

```text
ops_math/conversion/transpose/op_graph/fusion_pass/permute_fusion_pass.cpp
ops_math/conversion/triu/op_graph/fusion_pass/trilu_fusion_pass.cpp
ops_math/math/reduce_mean/op_graph/fusion_pass/globalavgpool_fusion_pass.cpp
```

## 当前 pkg10 包中 opgraph so 统计结果

对当前安装包 `/home/gengc/code/open_source/mypkg10/cann-9.1.0` 进行二进制扫描，包内共有 6 个 `libopgraph_*.so`：

```text
opp/built-in/op_graph/lib/linux/x86_64/libopgraph_cv.so
opp/built-in/op_graph/lib/linux/x86_64/libopgraph_legacy.so
opp/built-in/op_graph/lib/linux/x86_64/libopgraph_math.so
opp/built-in/op_graph/lib/linux/x86_64/libopgraph_nn.so
opp/built-in/op_graph/lib/linux/x86_64/libopgraph_ras.so
opp/built-in/op_graph/lib/linux/x86_64/libopgraph_transformer.so
```

使用以下命令统计每个 so 自身的 V2 动态未定义符号：

```bash
find /home/gengc/code/open_source/mypkg10/cann-9.1.0/opp/built-in/op_graph/lib \
  -type f -name 'libopgraph*.so' -print0 |
  sort -z |
  while IFS= read -r -d '' so_file; do
    count=$(nm -D --undefined-only "${so_file}" --demangle |
      grep -E -c 'Ir(Input|Output|Attr)DefV2|IrDef(Input|Output|Attr)sV2' || true)
    printf '%-28s %s\n' "$(basename "${so_file}")" "${count}"
  done
```

统计结果如下：

| so | `Ir.*V2` 动态未定义符号数 |
|---|---:|
| `libopgraph_cv.so` | 0 |
| `libopgraph_legacy.so` | 0 |
| `libopgraph_math.so` | 6 |
| `libopgraph_nn.so` | 6 |
| `libopgraph_ras.so` | 0 |
| `libopgraph_transformer.so` | 0 |

因此，当前 pkg10 包中只有 `libopgraph_math.so` 和 `libopgraph_nn.so` 涉及 V2 动态未定义符号。

这两个 so 中出现的是同一组符号：

```text
U ge::es::CompliantNodeBuilder::IrOutputDefV2::IrOutputDefV2(char const*, ge::es::CompliantNodeBuilder::IrOutputType, char const*)
U ge::es::CompliantNodeBuilder::IrOutputDefV2::~IrOutputDefV2()
U ge::es::CompliantNodeBuilder::IrDefOutputsV2(ge::es::CompliantNodeBuilder::IrOutputDefV2 const*, unsigned long)
U ge::es::CompliantNodeBuilder::IrAttrDefV2::IrAttrDefV2(char const*, ge::es::CompliantNodeBuilder::IrAttrType, char const*, ge::AttrValue const&)
U ge::es::CompliantNodeBuilder::IrAttrDefV2::~IrAttrDefV2()
U ge::es::CompliantNodeBuilder::IrDefAttrsV2(ge::es::CompliantNodeBuilder::IrAttrDefV2 const*, unsigned long)
```

未发现 `libopgraph_*.so` 引入 `IrInputDefV2` 或 `IrDefInputsV2` 动态未定义符号。这与当前根因一致：触发路径来自 `CreateConst<T>` 构造 `Const` 节点，只涉及输出定义和属性定义，不涉及输入定义。

## 验证方式

修改后，需要检查算子 so 中不再引入 V2 动态符号：

```bash
nm -D libopgraph_math.so --demangle | grep 'Ir.*V2'
nm -D libopgraph_nn.so --demangle | grep 'Ir.*V2'
```

期望没有输出。

同时可以保留对旧接口符号的检查结果作为对比。旧接口符号仍可能存在，这是当前为了兼容老 GE 包可接受的结果：

```text
U ge::es::CompliantNodeBuilder::IrDefAttrs(std::vector<...>)
U ge::es::CompliantNodeBuilder::IrDefInputs(std::vector<...>)
U ge::es::CompliantNodeBuilder::IrDefOutputs(std::vector<...>)
```

## 后续约束建议

为避免类似问题再次出现，建议内部算子仓遵循以下约束：

1. 生产代码中避免调用会在算子 so 侧实例化新增 GE 动态符号的公共模板或 inline 函数。
2. 对 `CreateConst` 场景，优先使用已有的非模板重载。
3. 如果确实需要指定非 `FORMAT_ND`、运行时 dtype，或现有非模板重载无法覆盖，应单独评估是否需要 GE 提供不依赖 V2 符号的 C ABI helper。
4. 算子包构建后增加动态符号门禁，确保 `libopgraph_*.so` 中不出现 `Ir.*V2` 符号。

## 结论

V2 接口本身是为了解决 `CompliantNodeBuilder` 旧接口的 C++ ABI 不安全问题，GE 侧将公共模板实现切换到 V2 也符合外部 ABI 安全目标。但由于内部算子包需要支持与老 GE 包独立升降级，新头文件编译出的算子 so 不能依赖老 GE 包不存在的 V2 符号。

因此，内部算子仓需要配合切换相关调用：在可用非模板接口覆盖的场景下，避免调用会展开 V2 的模板函数，改用已有非模板重载，以保持算子包对老 GE 包的二进制兼容。
