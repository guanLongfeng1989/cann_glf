# 算子仓规避 CompliantNodeBuilder V2 依赖说明

## 结论

ops_math 和 ops_nn 的 opgraph so 需要支持和老 GE 包一起使用。当前新 GE 头文件中的 `CreateConst<T>` 模板会在算子 so 中展开，并引入老 GE 包没有的 `CompliantNodeBuilder` V2 符号。

因此，算子仓生产代码中应避免调用会命中 `CreateConst<T>` 通用模板的写法，优先改用已有的非模板 `CreateConst` 重载。

典型修改：

```cpp
// 避免：命中通用模板，可能在算子 so 中引入 V2 符号
builder.CreateConst(value, dims, DT_INT64, FORMAT_ND);
builder.CreateConst(value, dims, DT_FLOAT);

// 推荐：命中非模板重载
builder.CreateConst(value, dims);
```

## 为什么要改

`CompliantNodeBuilder` 原有接口使用 `std::vector<IrInputDef>`、`std::vector<IrOutputDef>`、`std::vector<IrAttrDef>` 传递 IR 定义。`Ir*Def` 结构体中包含 `std::string`，外部调用方如果和 GE 使用不同编译器 ABI，可能存在内存布局和对象生命周期不一致的问题。

为解决这个 ABI 风险，GE 新增了 V2 接口：

```cpp
IrDefInputsV2(...)
IrDefOutputsV2(...)
IrDefAttrsV2(...)
```

并将部分公共模板函数改成使用 V2。这样可以避免外部用户直接实例化模板时继续使用旧的 ABI 不安全接口。

但算子包和 GE 包支持独立升降级。算子仓如果使用新 GE 头文件编译，模板代码会在算子 so 内展开；如果展开后的代码引用了 V2 符号，该算子 so 部署到老 GE 包环境时，老 GE 包无法提供这些符号，动态加载可能失败。

所以本次算子仓配合的目标是：**不让 opgraph so 自身引入 V2 动态未定义符号**。

## 涉及的 GE V2 接口

GE 新增的 V2 接口全集包括：

```cpp
CompliantNodeBuilder::IrInputDefV2
CompliantNodeBuilder::IrOutputDefV2
CompliantNodeBuilder::IrAttrDefV2

CompliantNodeBuilder::IrDefInputsV2(...)
CompliantNodeBuilder::IrDefOutputsV2(...)
CompliantNodeBuilder::IrDefAttrsV2(...)
```

当前 opgraph so 的问题来自 `CreateConst<T>` 构造 `Const` 节点。`Const` 没有输入，因此当前实际涉及的是 output 和 attr 两类 V2 符号：

```text
IrOutputDefV2 ctor/dtor
IrDefOutputsV2
IrAttrDefV2 ctor/dtor
IrDefAttrsV2
```

当前未发现 `IrInputDefV2` 或 `IrDefInputsV2` 被 `libopgraph_*.so` 引入。

## 当前 pkg10 二进制统计

对当前包 `/home/gengc/code/open_source/mypkg10/cann-9.1.0` 扫描，包内共有 6 个 `libopgraph_*.so`：

| so | `Ir.*V2` 动态未定义符号数 |
|---|---:|
| `libopgraph_cv.so` | 0 |
| `libopgraph_legacy.so` | 0 |
| `libopgraph_math.so` | 6 |
| `libopgraph_nn.so` | 6 |
| `libopgraph_ras.so` | 0 |
| `libopgraph_transformer.so` | 0 |

当前只有 `libopgraph_math.so` 和 `libopgraph_nn.so` 涉及 V2 动态未定义符号。

统计命令：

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

## 当前源码修改范围

当前 ops_math 和 ops_nn 中需要从通用模板切换到非模板重载的生产代码如下。

ops_math：

```text
random/drop_out_v3/op_graph/fusion_pass/drop_out_v3_split_fusion_pass.cpp
  builder.CreateConst(shapeValue, info.noiseShapeDims, DT_INT64, FORMAT_ND)
  builder.CreateConst(seed1Value, seed1Dims, DT_INT64, FORMAT_ND)

random/stateless_bernoulli/op_graph/fusion_pass/stateless_bernoulli_fusion_pass.cpp
  replaceGraphBuilder.CreateConst(shapeValue, shapeDims, DT_INT64, FORMAT_ND)
```

ops_nn：

```text
index/index_put_v2/op_graph/fusion_pass/index_put_v2_fusion_pass.cpp
  builder.CreateConst(strideVec, {static_cast<int64_t>(strideVec.size())}, DT_INT32, FORMAT_ND)
  builder.CreateConst(xShapeSizeVec, {static_cast<int64_t>(xShapeSizeVec.size())}, DT_INT32, FORMAT_ND)

index/bucketize_v2/op_graph/fusion_pass/bucketize_v2_fusion_pass.cpp
  replace_graph_builder.CreateConst(boundaries, dims, DT_FLOAT)
```

这些调用当前都是 `FORMAT_ND`，且 dtype 为 `DT_INT64`、`DT_INT32` 或 `DT_FLOAT`，已有对应的两参非模板重载，可以直接改成：

```cpp
builder.CreateConst(shapeValue, info.noiseShapeDims);
builder.CreateConst(seed1Value, seed1Dims);
replaceGraphBuilder.CreateConst(shapeValue, shapeDims);

builder.CreateConst(strideVec, {static_cast<int64_t>(strideVec.size())});
builder.CreateConst(xShapeSizeVec, {static_cast<int64_t>(xShapeSizeVec.size())});
replace_graph_builder.CreateConst(boundaries, dims);
```

## 后续如何避免

1. 对 `CreateConst`，优先使用已有非模板重载：

```cpp
CreateConst(const std::vector<int64_t> &, const std::vector<int64_t>);
CreateConst(const std::vector<int32_t> &, const std::vector<int64_t>);
CreateConst(const std::vector<uint64_t> &, const std::vector<int64_t>);
CreateConst(const std::vector<uint32_t> &, const std::vector<int64_t>);
CreateConst(const std::vector<float> &, const std::vector<int64_t>);
```

2. 如果需要非 `FORMAT_ND` 或需要额外指定 dtype，优先先用非模板 `CreateConst` 创建 `EsTensorHolder`，再设置 dtype 和 format：

```cpp
auto holder = builder.CreateConst(value, dims);
holder.SetDataType(dtype);
holder.SetFormat(format);
```

不要为了指定 dtype/format 调用通用模板重载：

```cpp
builder.CreateConst(value, dims, dtype, format);
```

3. 构建后增加符号检查门禁，确保 `libopgraph_*.so` 不再引入 V2 符号：

```bash
nm -D libopgraph_math.so --demangle | grep 'Ir.*V2'
nm -D libopgraph_nn.so --demangle | grep 'Ir.*V2'
```

期望没有输出。

## 补充说明

GE 库自身内部使用 V2 不属于本次规避范围。例如 GE 的 C API 实现中可能调用 V2，这些符号由 GE 自身库提供。本次要避免的是：算子仓因为调用 GE 头文件中的模板/inline，在 opgraph so 自身引入老 GE 包无法解析的 V2 动态未定义符号。
