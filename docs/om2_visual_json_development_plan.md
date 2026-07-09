# OM2 Visual JSON 开发计划

## 1. 目标和边界

### 1.1 目标

在 OM2 包中新增一个可视化 JSON 文件：

```text
data/model_%s/debug/visual.json
```

该 JSON 的信息量要和 `GE_DUMP_GRAPH=1` 生成的 `ge_proto_*.txt` 对齐。这里的 txt 指 GE 原生 `ModelDef` 文本，不是 `ge_onnx_*.pbtxt`。

### 1.2 不做什么

不要对齐 pbtxt 的 ONNX 展平格式。

不要生成这些字段：

```text
value_data
data_size
data_omitted
TensorDef.data
```

不要在 `om2_package_helper.cc` 里实现字段转换逻辑。

不要把 JSON writer 设计成依赖 `proto::ModelDef`。当前可以通过 `ModelDef` 作为 adapter 输入，但 writer 和 visual model 不直接绑定 `ModelDef`。

### 1.3 核心原则

```text
当前实现：
GeModel -> ModelDef -> VisualJsonModel -> JSON

未来替换 ModelDef：
GeModel/NewIR -> NewAdapter -> VisualJsonModel -> JSON
```

`ModelDef` 只作为当前 adapter 的输入，用来保证和 txt 同源。`VisualJsonModel` 和 `VisualJsonWriter` 不要依赖 `ModelDef`。

## 2. 现有代码事实

### 2.1 txt 是怎么来的

`ge_proto_*.txt` 来源是 `ModelDef`。

关键代码：

```text
graph_metadef/graph/utils/graph_utils.cc
  GraphUtils::DumpGEGraph()

graph_metadef/graph/serialization/model_serialize.cc
  ModelSerializeImp::SerializeModel()
  ModelSerializeImp::SerializeGraph()
  ModelSerializeImp::SerializeOpDesc()
  ModelSerializeImp::OpDescToAttrDef()

graph_metadef/graph/normal_graph/ge_tensor.cc
  GeTensorSerializeUtils::GeTensorDescAsProto()
```

OM2 当前也已经有类似逻辑：

```text
base/common/helper/om2_package_helper.cc
  Om2PackageHelper::SaveGeGraphProtoTxt()
```

其中当前流程大致是：

```text
GeModel
  -> ge::Model
  -> SaveWithoutSeparate(buffer, false)
  -> proto::ModelDef
  -> TextFormat::PrintToString()
  -> ge_proto_*.txt
```

`SaveWithoutSeparate(buffer, false)` 里的 `false` 是关键，表示不要做结构裁剪，对应 DUMP_ALL 语义。

### 2.2 隐式补字段在哪里

下一个 agent 开发和测试时必须注意：txt 里有一些字段不是 `GetAllAttrs()` 直接取出来的，而是在序列化过程中补进 `ModelDef` 的。

#### OpDesc 隐式 attr

位置：

```text
graph_metadef/graph/serialization/model_serialize.cc
  ModelSerializeImp::OpDescToAttrDef()
```

需要覆盖：

```text
_input_name_key
_input_name_value
_output_name_key
_output_name_value
_opt_input
_ir_attr_names
_ir_inputs_key
_ir_inputs_value
_ir_outputs_key
_ir_outputs_value
```

#### TensorDescriptor 隐式 attr

位置：

```text
graph_metadef/graph/normal_graph/ge_tensor.cc
  GeTensorSerializeUtils::GeTensorDescAsProto()
```

需要覆盖：

```text
origin_format
origin_format_int
format
origin_data_type
origin_shape_initialized
origin_shape
```

同时 `TensorDescriptor` 顶层还会写：

```text
size
weight_size
reuse_input
output_tensor
device_type
input_tensor
real_dim_cnt
reuse_input_index
data_offset
cmps_size
cmps_tab
cmps_tab_offset
dtype
shape
layout
attr
attr_groups
```

这些都要进 visual json。

## 3. 新增文件

新增通用 visualization 模块，不放 OM2 专属目录。

```text
base/common/helper/visualization/
  visual_json_model.h
  visual_json_writer.h
  visual_json_writer.cc
  model_def_visual_adapter.h
  model_def_visual_adapter.cc
  visual_json_serializer.cc

inc/framework/common/helper/visualization/
  visual_json_serializer.h
```

如果 CMake 需要显式加源文件，需要同步修改对应 `CMakeLists.txt`。下一个 agent 需要用 `rg "om2_package_helper.cc|model_saver.cc|helper"` 找到 `base/common/helper` 的构建入口，把新增 `.cc` 加进去。

## 4. 修改文件

```text
base/common/helper/om2_package_helper.cc
inc/framework/common/helper/om2_package_helper.h
base/common/helper/om2/om2_package_contants.h
```

可能还需要修改：

```text
base/common/helper/CMakeLists.txt
```

具体取决于 helper 目录当前构建组织。

## 5. 对外接口设计

新增头文件：

```text
inc/framework/common/helper/visualization/visual_json_serializer.h
```

接口：

```cpp
#ifndef INC_FRAMEWORK_COMMON_HELPER_VISUALIZATION_VISUAL_JSON_SERIALIZER_H_
#define INC_FRAMEWORK_COMMON_HELPER_VISUALIZATION_VISUAL_JSON_SERIALIZER_H_

#include <string>
#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/types.h"
#include "proto/ge_ir.pb.h"

namespace ge {

class VisualJsonSerializer {
 public:
  static Status SerializeFromGeModel(const GeModelPtr &ge_model, std::string &json);
  static Status SerializeFromModelDef(const proto::ModelDef &model_def, std::string &json);
};

}  // namespace ge

#endif
```

实际 include 需要根据仓库现有 `Status`、`GeModelPtr` 定义调整。不要为了接口引入过重依赖；如果编译冲突，可以前置声明 `class GeModel; using GeModelPtr = std::shared_ptr<GeModel>;`，但优先匹配仓库已有头文件风格。

## 6. VisualJsonModel 设计

文件：

```text
base/common/helper/visualization/visual_json_model.h
```

建议只放内部结构，不放业务逻辑。

```cpp
#ifndef BASE_COMMON_HELPER_VISUALIZATION_VISUAL_JSON_MODEL_H_
#define BASE_COMMON_HELPER_VISUALIZATION_VISUAL_JSON_MODEL_H_

#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "external/graph/types.h"  // 如果不需要可不引
#include "nlohmann/json.hpp"

namespace ge {
namespace visualization {

struct VisualAttrValue {
  nlohmann::json value;
  std::string type;
  bool wrapped = false;
};

using VisualAttrMap = std::map<std::string, VisualAttrValue>;

struct VisualAttrGroup {
  std::string type;
  nlohmann::json value;
};

struct VisualAttrGroups {
  VisualAttrMap other_group_attrs;
  std::vector<VisualAttrGroup> groups;
};

struct VisualTensorDesc {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::string layout;

  bool has_out_attr = false;
  int64_t size = 0;
  int64_t weight_size = 0;
  bool reuse_input = false;
  bool output_tensor = false;
  std::string device_type;
  bool input_tensor = false;
  int64_t real_dim_cnt = 0;
  int64_t reuse_input_index = 0;
  int64_t data_offset = 0;
  int64_t cmps_size = 0;
  std::string cmps_tab;
  int64_t cmps_tab_offset = 0;

  VisualAttrMap attrs;
  VisualAttrGroups attr_groups;
};

struct VisualNode {
  std::string name;
  std::string type;
  std::vector<std::string> inputs;

  bool has_out_attr = false;
  int64_t id = 0;
  int64_t stream_id = 0;

  std::vector<std::string> input_names;
  std::vector<std::string> src_names;
  std::vector<int64_t> src_indices;
  std::vector<std::string> dst_names;
  std::vector<int64_t> dst_indices;
  std::vector<int64_t> input_indices;
  std::vector<int64_t> output_indices;
  std::vector<int64_t> workspace;
  std::vector<int64_t> workspace_bytes;
  std::vector<bool> is_input_const;
  std::vector<std::string> subgraph_names;

  std::vector<VisualTensorDesc> input_descs;
  std::vector<VisualTensorDesc> output_descs;
  VisualAttrMap attrs;
  VisualAttrGroups attr_groups;
};

struct VisualGraph {
  std::string name;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  VisualAttrMap attrs;
  VisualAttrGroups attr_groups;
  std::vector<VisualNode> nodes;
};

struct VisualModel {
  std::string name;
  uint32_t version = 0U;
  std::string custom_version;
  VisualAttrMap attrs;
  VisualAttrGroups attr_groups;
  std::vector<VisualGraph> graphs;
};

struct VisualJsonModel {
  std::string format = "ge_visual_json";
  uint32_t format_version = 1U;
  VisualModel model;
};

}  // namespace visualization
}  // namespace ge

#endif
```

注意：

- `VisualJsonModel` 是内部中间结构，不要暴露到 public header。
- 内部结构可以使用 `nlohmann::json` 简化复杂 attr 的承载。
- 如果项目已有 `JsonFile` wrapper，writer 可以输出 `JsonFile` 或 string，但内部模型不建议依赖 OM2 的 wrapper。

## 7. VisualJsonWriter 设计

文件：

```text
base/common/helper/visualization/visual_json_writer.h
base/common/helper/visualization/visual_json_writer.cc
```

接口：

```cpp
namespace ge {
namespace visualization {

class VisualJsonWriter {
 public:
  static Status Write(const VisualJsonModel &model, std::string &json);

 private:
  static nlohmann::json ToJson(const VisualJsonModel &model);
  static nlohmann::json ToJson(const VisualModel &model);
  static nlohmann::json ToJson(const VisualGraph &graph);
  static nlohmann::json ToJson(const VisualNode &node);
  static nlohmann::json ToJson(const VisualTensorDesc &desc);
  static nlohmann::json AttrMapToJson(const VisualAttrMap &attrs);
  static nlohmann::json AttrGroupsToJson(const VisualAttrGroups &attr_groups);
};

}  // namespace visualization
}  // namespace ge
```

writer 规则：

```cpp
if (!attr.wrapped) {
  json_attrs[key] = attr.value;
} else {
  json_attrs[key] = {
      {"type", attr.type},
      {"value", attr.value}
  };
}
```

输出顶层：

```json
{
  "format": "ge_visual_json",
  "format_version": 1,
  "model": {
    "name": "...",
    "version": 0,
    "custom_version": "...",
    "attrs": {},
    "attr_groups": {},
    "graphs": []
  }
}
```

字段命名按文档。如果文档里已有 `nodes/input_desc/output_desc/attr/attr_groups` 的具体命名，下一个 agent 必须以文档为准，不要机械沿用这里的复数形式。这里推荐：

```text
graphs
nodes
inputs
outputs
input_descs
output_descs
attrs
attr_groups
```

如果文档写的是 `input_desc`、`output_desc`，就按文档改 writer。

## 8. ModelDefVisualAdapter 设计

文件：

```text
base/common/helper/visualization/model_def_visual_adapter.h
base/common/helper/visualization/model_def_visual_adapter.cc
```

接口：

```cpp
namespace ge {
namespace visualization {

class ModelDefVisualAdapter {
 public:
  static Status Convert(const proto::ModelDef &model_def, VisualJsonModel &visual_model);

 private:
  static Status ConvertModel(const proto::ModelDef &src, VisualModel &dst);
  static Status ConvertGraph(const proto::GraphDef &src, VisualGraph &dst);
  static Status ConvertNode(const proto::OpDef &src, VisualNode &dst);
  static Status ConvertTensorDesc(const proto::TensorDescriptor &src, VisualTensorDesc &dst);
  static Status ConvertAttrMap(const google::protobuf::Map<std::string, proto::AttrDef> &src,
                               VisualAttrMap &dst);
  static Status ConvertAttrDef(const proto::AttrDef &src, VisualAttrValue &dst);
  static Status ConvertAttrGroups(const proto::AttrGroups &src, VisualAttrGroups &dst);
};

}  // namespace visualization
}  // namespace ge
```

### 8.1 ModelDef 映射

```text
ModelDef.name           -> VisualModel.name
ModelDef.version        -> VisualModel.version
ModelDef.custom_version -> VisualModel.custom_version
ModelDef.attr           -> VisualModel.attrs
ModelDef.attr_groups    -> VisualModel.attr_groups
ModelDef.graph          -> VisualModel.graphs
```

### 8.2 GraphDef 映射

```text
GraphDef.name        -> VisualGraph.name
GraphDef.input       -> VisualGraph.inputs
GraphDef.output      -> VisualGraph.outputs
GraphDef.attr        -> VisualGraph.attrs
GraphDef.attr_groups -> VisualGraph.attr_groups
GraphDef.op          -> VisualGraph.nodes
```

### 8.3 OpDef 映射

必须覆盖 `ge_ir.proto::OpDef` 中所有字段：

```text
name              -> name
type              -> type
input             -> inputs
attr              -> attrs
attr_groups       -> attr_groups
has_out_attr      -> has_out_attr
id                -> id
stream_id         -> stream_id
input_name        -> input_names
src_name          -> src_names
src_index         -> src_indices
dst_name          -> dst_names
dst_index         -> dst_indices
input_i           -> input_indices
output_i          -> output_indices
workspace         -> workspace
workspace_bytes   -> workspace_bytes
is_input_const    -> is_input_const
input_desc        -> input_descs
output_desc       -> output_descs
subgraph_name     -> subgraph_names
```

### 8.4 TensorDescriptor 映射

必须覆盖：

```text
name
dtype
shape.dim
layout
has_out_attr
size
weight_size
reuse_input
output_tensor
device_type
input_tensor
real_dim_cnt
reuse_input_index
data_offset
cmps_size
cmps_tab
cmps_tab_offset
attr
attr_groups
```

`dtype` 建议输出字符串。如果可以复用 `TypeUtils::DataTypeToSerialString`，就输出字符串；如果映射不方便，先输出 proto enum 名或数值，但必须在测试里固定期望。

## 9. AttrDef 映射详细规则

### 9.1 简单类型

```text
s -> wrapped=false, value=string
i -> wrapped=false, value=int64
f -> wrapped=false, value=float
b -> wrapped=false, value=bool
dt -> wrapped=false, value=dtype string or int64
```

注意 `s` 是 bytes 类型承载字符串，需要按现有 txt/Netron 表达习惯处理为 string。

### 9.2 list 类型

按 `AttrDef::ListValue::val_type()` 分支：

```text
VT_LIST_STRING    -> wrapped=false, value=[string]
VT_LIST_INT       -> wrapped=false, value=[int64]
VT_LIST_FLOAT     -> wrapped=false, value=[float]
VT_LIST_BOOL      -> wrapped=false, value=[bool]
VT_LIST_DATA_TYPE -> wrapped=false, value=[dtype string or int64]
```

复杂 list：

```text
VT_LIST_BYTES       -> wrapped=true, type="list_bytes"
VT_LIST_TENSOR_DESC -> wrapped=true, type="list_tensor_desc"
VT_LIST_TENSOR      -> wrapped=true, type="list_tensor"
VT_LIST_GRAPH       -> wrapped=true, type="list_graph"
VT_LIST_NAMED_ATTRS -> wrapped=true, type="list_named_attrs"
```

### 9.3 list_list

```text
list_list_int   -> wrapped=false, value=[[...], [...]]
list_list_float -> wrapped=false, value=[[...], [...]]
```

### 9.4 复杂类型

```text
bt   -> wrapped=true, type="bytes"
td   -> wrapped=true, type="tensor_desc"
t    -> wrapped=true, type="tensor"
g    -> wrapped=true, type="graph"
func -> wrapped=true, type="named_attrs"
```

### 9.5 expression

如果文档允许 expression 作为字符串：

```text
expression -> wrapped=false, value=string
```

如果文档要求复杂类型统一 `type/value`：

```text
expression -> wrapped=true, type="expression", value=string
```

下一个 agent 开发前需要确认文档里的 expression 约定。没有明确约定时，建议先走 wrapped，避免把 bytes 当普通字符串误解。

### 9.6 TensorDef 处理

`AttrDef::t` 映射为：

```json
{
  "type": "tensor",
  "value": {
    "desc": {
      "...": "..."
    }
  }
}
```

明确不要输出：

```text
data
value_data
data_size
data_omitted
```

也不要删除整个 `value` attr。删除整个 `value` 会丢掉 `value.t.desc` 中的 dtype/shape/layout/offset/size 等信息。

## 10. AttrGroups 映射

`ge_ir.proto` 中：

```text
AttrGroups {
  OtherGroupDef other_group_def = 1;
  repeated AttrGroupDef attr_group_def = 2;
}
```

建议输出：

```json
"attr_groups": {
  "other_group": {
    "attrs": {}
  },
  "groups": [
    {
      "type": "tensor_attr_group",
      "value": {}
    },
    {
      "type": "shape_env_attr_group",
      "value": {}
    }
  ]
}
```

`other_group_def.attr` 是 `map<string, AttributeDef>`，只支持简单 `s/i/f/b/bt`。可以复用一个轻量转换函数：

```cpp
static nlohmann::json ConvertAttributeDef(const proto::AttributeDef &src);
```

`AttrGroupDef` 当前至少覆盖：

```text
tensor_attr_group
shape_env_attr_group
```

字段不要 `DebugString()`，必须结构化输出。

## 11. VisualJsonSerializer 实现

文件：

```text
base/common/helper/visualization/visual_json_serializer.cc
```

实现：

```cpp
Status VisualJsonSerializer::SerializeFromGeModel(const GeModelPtr &ge_model, std::string &json) {
  proto::ModelDef model_def;
  GE_ASSERT_SUCCESS(BuildModelDefFromGeModel(ge_model, model_def));
  return SerializeFromModelDef(model_def, json);
}

Status VisualJsonSerializer::SerializeFromModelDef(const proto::ModelDef &model_def, std::string &json) {
  visualization::VisualJsonModel visual_model;
  GE_ASSERT_SUCCESS(visualization::ModelDefVisualAdapter::Convert(model_def, visual_model));
  return visualization::VisualJsonWriter::Write(visual_model, json);
}
```

`BuildModelDefFromGeModel` 可以先放在 `.cc` 匿名 namespace：

```cpp
Status BuildModelDefFromGeModel(const GeModelPtr &ge_model, proto::ModelDef &model_def);
```

逻辑参考当前 `SaveGeGraphProtoTxt()`：

```cpp
GE_ASSERT_NOTNULL(ge_model);
const auto &graph = ge_model->GetGraph();
GE_ASSERT_NOTNULL(graph);

const ModelPtr model_tmp = ge::MakeShared<ge::Model>(ge_model->GetName(), ge_model->GetPlatformVersion());
GE_ASSERT_NOTNULL(model_tmp);
model_tmp->SetGraph(graph);
model_tmp->SetVersion(ge_model->GetVersion());
model_tmp->SetAttr(ge_model->MutableAttrMap());

ge::Buffer model_buffer;
GE_ASSERT_SUCCESS(model_tmp->SaveWithoutSeparate(model_buffer, false));

GE_ASSERT_TRUE(model_def.ParseFromArray(model_buffer.GetData(), model_buffer.GetSize()));
return SUCCESS;
```

注意：当前 `SaveGeGraphProtoTxt()` 前面还调用了：

```cpp
SetOm2CompatibleOmInfoList(ge_model)
```

如果这个 attr 也要进入 txt/json 对齐，应保证 `SaveGeGraphProtoTxt()` 和 `SerializeFromGeModel()` 使用同一套 `BuildModelDefFromGeModel()`，或者都在调用前完成该设置。最稳方式是把公共 helper 放到可以被 txt 和 json 共用的位置，避免两边各自构造。

## 12. OM2 接入

### 12.1 新增常量

文件：

```text
base/common/helper/om2/om2_package_contants.h
```

在 `FORALL_OM2_CONSTANTS` 中新增：

```cpp
DO(OM2_VISUAL_JSON_PATH_FORMAT, "data/model_%s/debug/visual.json");
```

### 12.2 头文件声明

文件：

```text
inc/framework/common/helper/om2_package_helper.h
```

新增 private 方法：

```cpp
static Status SaveVisualJson(std::shared_ptr<ZipArchiveWriter> &zip_writer,
                             const GeModelPtr &ge_model,
                             size_t model_index);
```

### 12.3 实现 SaveVisualJson

文件：

```text
base/common/helper/om2_package_helper.cc
```

新增 include：

```cpp
#include "framework/common/helper/visualization/visual_json_serializer.h"
```

新增函数：

```cpp
Status Om2PackageHelper::SaveVisualJson(std::shared_ptr<ZipArchiveWriter> &zip_writer,
                                        const GeModelPtr &ge_model,
                                        const size_t model_index) {
  std::string json;
  GE_ASSERT_SUCCESS(VisualJsonSerializer::SerializeFromGeModel(ge_model, json));

  const std::string entry_path =
      FormatOm2Path(OM2_VISUAL_JSON_PATH_FORMAT, std::to_string(model_index).c_str());

  GE_ASSERT_TRUE(zip_writer->WriteBytes(entry_path, json.data(), json.size(), true),
                 "[OM2] Failed to write visual json to ZIP, entry:%s", entry_path.c_str());
  GELOGI("[OM2] Saved visual json, size:%zu, entry:%s", json.size(), entry_path.c_str());
  return SUCCESS;
}
```

### 12.4 修改 SaveGraphDebugFiles

当前：

```cpp
GE_ASSERT_SUCCESS(SaveOnnxGraphPbtxt(zip_writer, graph, model_index));
GE_ASSERT_SUCCESS(SaveGeGraphProtoTxt(zip_writer, ge_model, model_index));
```

改为：

```cpp
GE_ASSERT_SUCCESS(SaveOnnxGraphPbtxt(zip_writer, graph, model_index));
GE_ASSERT_SUCCESS(SaveGeGraphProtoTxt(zip_writer, ge_model, model_index));
GE_ASSERT_SUCCESS(SaveVisualJson(zip_writer, ge_model, model_index));
```

## 13. 关于 SaveGeGraphProtoTxt 的 StripConstWeights

当前 `SaveGeGraphProtoTxt()` 中有：

```cpp
StripConstWeights(ge_proto);
```

这个函数会删除 Const/Constant 的整个 `value` attr。

这对 visual json 不适用。visual json 不能删除整个 `value`，只是不输出 `TensorDef.data`。

下一步开发有两种处理：

### 方案 A：visual json 自己重新 BuildModelDef

优点：改动小。

缺点：txt 和 json 的 `ModelDef` 不是同一个对象，严格同源性弱一些。

### 方案 B：抽公共 BuildModelDef，再分别处理输出

推荐方案。

```text
BuildModelDefFromGeModel()
  -> SaveGeGraphProtoTxt()
       如果 txt 仍要兼容现状，可继续 StripConstWeights
  -> SaveVisualJson()
       不 StripConstWeights，adapter 内跳过 TensorDef.data
```

如果验收要求 visual json 对齐 level 1 txt，而当前 OM2 包内 txt 已经 `StripConstWeights`，需要先明确“对齐的是 GE_DUMP_GRAPH=1 原始 txt”还是“OM2 包内 ge_proto txt”。用户当前要求是对齐 `GE_DUMP_GRAPH=1` 的 txt，所以 visual json 不应该因为 OM2 当前 strip 行为少掉 `value.t.desc`。

## 14. 测试计划

### 14.1 单测一：ModelDef 全字段映射

测试目标：

```text
ModelDefVisualAdapter + VisualJsonWriter 能覆盖 ge_ir.proto 中所有需要表达的字段。
```

构造一个 `proto::ModelDef`，不要依赖真实编译图。

必须包含：

```text
ModelDef:
  name/version/custom_version/attr/attr_groups/graph

GraphDef:
  name/input/output/op/attr/attr_groups

OpDef:
  name/type/input/attr/attr_groups/has_out_attr/id/stream_id
  input_name/src_name/src_index/dst_name/dst_index
  input_i/output_i/workspace/workspace_bytes/is_input_const
  input_desc/output_desc/subgraph_name

TensorDescriptor:
  name/dtype/shape/layout/has_out_attr/size/weight_size
  reuse_input/output_tensor/device_type/input_tensor
  real_dim_cnt/reuse_input_index/data_offset/cmps_size
  cmps_tab/cmps_tab_offset/attr/attr_groups

AttrDef:
  s/i/f/b/bt/list/func/td/t/g/list_list_int/dt/list_list_float/expression

AttrGroups:
  other_group_def
  tensor_attr_group
  shape_env_attr_group
```

断言：

```text
simple/list attr 是直接 KV
complex attr 是 type/value
TensorDef.desc 存在
TensorDef.data 不存在
value_data 不存在
data_size 不存在
data_omitted 不存在
```

### 14.2 单测二：隐式字段测试

测试目标：

```text
GeModel -> ModelDef 过程中补进去的字段最终进入 visual json。
```

构造 `ComputeGraph/GeModel/OpDesc/GeTensorDesc`，走：

```cpp
VisualJsonSerializer::SerializeFromGeModel(ge_model, json);
```

必须验证：

```text
_input_name_key
_input_name_value
_output_name_key
_output_name_value
_opt_input
_ir_attr_names
_ir_inputs_key
_ir_inputs_value
_ir_outputs_key
_ir_outputs_value
origin_format
origin_format_int
format
origin_data_type
origin_shape_initialized
origin_shape
```

如果某些字段的触发 API 不好用，不要改生产代码暴露内部状态。可以退一步：

```text
先用真实 GeModel 生成 ModelDef
断言 ModelDef 里存在这些字段
再调用 SerializeFromModelDef
断言 visual json 里也存在这些字段
```

这样仍能证明 adapter/writer 没丢字段。

### 14.3 单测三：OM2 包内容对齐 level 1 txt

测试目标：

```text
OM2 包中的 visual.json 内容不比 level 1 ge_proto txt 少。
```

流程：

```text
1. 生成一个 OM2 包。
2. 从 zip 提取 data/model_0/debug/visual.json。
3. 获取同一模型 level 1 的 ge_proto txt。
4. 用 protobuf TextFormat 解析 ge_proto txt 为 proto::ModelDef。
5. 用 JSON parser 解析 visual.json。
6. 遍历 ModelDef，检查每个非白名单字段在 JSON 中有语义等价表达。
```

白名单只有：

```text
TensorDef.data
```

不能白名单：

```text
TensorDef.desc
value.t.desc
TensorDescriptor.attr
TensorDescriptor.attr_groups
OpDef.attr
OpDef.attr_groups
GraphDef.attr
GraphDef.attr_groups
ModelDef.attr
ModelDef.attr_groups
```

注意：如果 OM2 包内 `ge_proto_*.txt` 仍然经过 `StripConstWeights`，那这个测试不要拿 OM2 包内 txt 作为唯一标准。要么使用 `BuildModelDefFromGeModel(..., DUMP_ALL)` 直接生成 level 1 对照 `ModelDef`，要么生成未 strip 的 level 1 txt。用户要求是对齐 `GE_DUMP_GRAPH=1`，不是对齐 strip 后的 OM2 debug txt。

### 14.4 对齐 checker 建议

不要要求 JSON 路径和 proto 字段名完全一致，因为 JSON schema 与 proto 不同。实现一个语义 checker：

```text
CheckModelDefCovered(model_def, json)
CheckGraphDefCovered(graph_def, json_graph)
CheckOpDefCovered(op_def, json_node)
CheckTensorDescCovered(td, json_td)
CheckAttrMapCovered(attr_map, json_attrs)
CheckAttrDefCovered(attr_def, json_attr)
CheckAttrGroupsCovered(attr_groups, json_attr_groups)
```

其中：

```text
simple/list attr:
  检查 json_attrs[key] 直接等于期望值

complex attr:
  检查 json_attrs[key].type
  检查 json_attrs[key].value

TensorDef:
  检查 desc
  不检查 data
  断言不存在 data/value_data/data_size/data_omitted
```

## 15. 开发顺序

建议按这个顺序做，减少返工。

### Step 1：新增 visualization 空模块并接入构建

新增文件：

```text
visual_json_model.h
visual_json_writer.h/.cc
model_def_visual_adapter.h/.cc
visual_json_serializer.cc
public visual_json_serializer.h
```

先实现最小空函数，保证编译通过。

验证：

```text
增量编译 helper 相关 target
```

### Step 2：实现 VisualJsonWriter

先手工构造 `VisualJsonModel`，测试 writer 输出格式。

验证：

```text
format/format_version/model/graphs/nodes 基础结构正确
wrapped=false 输出直接 KV
wrapped=true 输出 type/value
```

### Step 3：实现 ModelDefVisualAdapter 基础字段

先覆盖：

```text
ModelDef/GraphDef/OpDef/TensorDescriptor 顶层字段
```

验证：

```text
ModelDef 基础字段单测通过
```

### Step 4：实现 AttrDef 全分支

覆盖：

```text
s/i/f/b/bt/list/func/td/t/g/list_list_int/dt/list_list_float/expression
```

验证：

```text
AttrDef 全类型单测通过
TensorDef.data 不输出
```

### Step 5：实现 AttrGroups

覆盖：

```text
other_group_def
tensor_attr_group
shape_env_attr_group
```

验证：

```text
AttrGroups 结构化输出
不使用 DebugString
```

### Step 6：实现 SerializeFromGeModel

复用 `GeModel -> ModelDef` 逻辑。

验证：

```text
GeModel -> visual json 单测通过
隐式字段测试通过
```

### Step 7：接入 OM2

修改 OM2 路径常量、helper 头文件和 `SaveGraphDebugFiles()`。

验证：

```text
OM2 包中出现 data/model_0/debug/visual.json
JSON parse 成功
```

### Step 8：实现内容对齐测试

实现 `ModelDef` vs JSON semantic checker。

验证：

```text
visual json 相比 level 1 ModelDef 除 TensorDef.data 外无缺失
```

## 16. 最终验收标准

必须全部满足：

```text
1. OM2 包内存在 data/model_0/debug/visual.json。
2. visual.json 是合法 JSON。
3. simple/list attrs 直接 KV。
4. complex attrs 使用 type/value。
5. 不输出 value_data。
6. 不输出 TensorDef.data。
7. 不输出 data_size/data_omitted。
8. Const/Constant 的 value 不整项删除；如果 level 1 ModelDef 有 value.t.desc，JSON 中必须有对应 desc。
9. visual.json 相比 GE_DUMP_GRAPH=1 的 ge_proto txt，除 TensorDef.data 外无信息缺失。
10. om2_package_helper.cc 只负责打包写文件，不包含字段转换大逻辑。
11. 后续 om --json、om2 --json 能复用 VisualJsonSerializer。
```

## 17. 风险点

### 17.1 dtype 字符串还是数值

`TensorDescriptor.dtype` 和 `AttrDef.dt` 建议输出字符串。如果工具函数依赖不好处理，可以先输出数值，但测试必须固定。更推荐复用现有类型转换工具，避免 Netron/用户看到裸枚举值。

### 17.2 expression 是 bytes

`AttrDef.expression` 在 proto 中是 bytes。文档如果没明确说按字符串 KV，建议 wrapped：

```json
"expr": {
  "type": "expression",
  "value": "..."
}
```

### 17.3 OM2 当前 txt 可能 strip const weights

如果 OM2 包内 `ge_proto_*.txt` 仍删除整个 `value`，不能用它作为证明 visual json 不少于 `GE_DUMP_GRAPH=1` 的唯一对照。测试要用未 strip 的 DUMP_ALL `ModelDef` 或原始 level 1 txt。

### 17.4 AttrGroups 不要 DebugString

`AttrGroups` 必须结构化输出，否则 JSON 虽然有字符串，但不能算信息结构化对齐。

### 17.5 不要手写 JSON 字符串

全部使用 JSON 库构造，避免转义和 bytes 字段破坏 JSON。
