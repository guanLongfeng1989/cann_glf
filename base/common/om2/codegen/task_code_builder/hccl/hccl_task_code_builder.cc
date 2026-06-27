/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hccl_task_code_builder.h"
#include "common/om2/codegen/task_code_builder/task_code_builder_util.h"
#include "common/om2/codegen/task_code_builder_factory.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/type_utils.h"
#include "framework/common/framework_types_internal.h"

namespace ge {
namespace {
constexpr int32_t kHcclAlignSize = 512;
constexpr uint32_t kMaxAttachedStreams = 16U;

const std::map<int64_t, int32_t> kGeDataTypeToHccl = {
    {static_cast<int64_t>(DT_FLOAT), 4},           // HCCL_DATA_TYPE_FP32
    {static_cast<int64_t>(DT_FLOAT16), 3},         // HCCL_DATA_TYPE_FP16
    {static_cast<int64_t>(DT_DOUBLE), 10},         // HCCL_DATA_TYPE_FP64
    {static_cast<int64_t>(DT_BOOL), 0},            // HCCL_DATA_TYPE_INT8
    {static_cast<int64_t>(DT_INT8), 0},            // HCCL_DATA_TYPE_INT8
    {static_cast<int64_t>(DT_INT16), 1},           // HCCL_DATA_TYPE_INT16
    {static_cast<int64_t>(DT_INT32), 2},           // HCCL_DATA_TYPE_INT32
    {static_cast<int64_t>(DT_INT64), 5},           // HCCL_DATA_TYPE_INT64
    {static_cast<int64_t>(DT_UINT8), 7},           // HCCL_DATA_TYPE_UINT8
    {static_cast<int64_t>(DT_UINT16), 8},          // HCCL_DATA_TYPE_UINT16
    {static_cast<int64_t>(DT_UINT32), 9},          // HCCL_DATA_TYPE_UINT32
    {static_cast<int64_t>(DT_UINT64), 6},          // HCCL_DATA_TYPE_UINT64
    {static_cast<int64_t>(DT_BF16), 11},           // HCCL_DATA_TYPE_BFP16
    {static_cast<int64_t>(DT_HIFLOAT8), 14},       // HCCL_DATA_TYPE_HIF8
    {static_cast<int64_t>(DT_FLOAT8_E5M2), 16},    // HCCL_DATA_TYPE_FP8E5M2
    {static_cast<int64_t>(DT_FLOAT8_E4M3FN), 15},  // HCCL_DATA_TYPE_FP8E4M3
};

const std::map<int32_t, int32_t> kHcclDataTypeSize = {
    {0, 1}, {1, 2}, {2, 4},  {3, 2},  {4, 4},  {5, 8},  {6, 8},  {7, 1},
    {8, 2}, {9, 4}, {10, 8}, {11, 2}, {14, 1}, {15, 1}, {16, 1},
};

bool IsHcomOp(const std::string &op_type) {
  return (op_type == HCOMALLREDUCE) || (op_type == HCOMALLGATHER) || (op_type == HCOMBROADCAST) ||
         (op_type == HCOMSEND) || (op_type == HCOMRECEIVE) || (op_type == HCOMREDUCESCATTER) ||
         (op_type == HCOMREDUCE) || (op_type == HCOMALLTOALLV) || (op_type == HCOMALLTOALLVC) ||
         (op_type == HCOMALLTOALL) || (op_type == HCOMGATHER) || (op_type == HCOMALLGATHERV) ||
         (op_type == HCOMREDUCESCATTERV);
}

bool IsHorovodOp(const std::string &op_type) {
  return (op_type == HVDCALLBACKALLREDUCE) || (op_type == HVDCALLBACKALLGATHER) || (op_type == HVDCALLBACKBROADCAST) ||
         (op_type == HVDWAIT);
}

bool IsCollectiveCommOp(const std::string &op_type) {
  static const std::set<std::string> collective_ops = {
      HCOMALLREDUCE,      HCOMALLGATHER,        HCOMALLGATHERV,       HCOMBROADCAST,        HCOMREDUCESCATTER,
      HCOMREDUCESCATTERV, HCOMREDUCE,           HCOMALLTOALL,         HCOMALLTOALLV,        HCOMALLTOALLVC,
      HCOMGATHER,         HVDCALLBACKALLREDUCE, HVDCALLBACKALLGATHER, HVDCALLBACKBROADCAST,
  };
  return collective_ops.count(op_type) > 0U;
}

int32_t GetHcclDataTypeValue(const ConstOpDescPtr &op_desc, size_t hccl_info_idx) {
  if (op_desc->GetType() == HVDWAIT) {
    return 0;
  }
  ge::DataType src_data_type = ge::DT_FLOAT;
  if (op_desc->GetType() == HCOMRECEIVE) {
    (void)ge::AttrUtils::GetDataType(op_desc, HCOM_ATTR_DATA_TYPE, src_data_type);
  } else {
    const auto input_desc_ptr = op_desc->GetInputDescPtr(static_cast<uint32_t>(hccl_info_idx));
    if (input_desc_ptr != nullptr) {
      src_data_type = input_desc_ptr->GetDataType();
    }
  }
  const auto it = kGeDataTypeToHccl.find(static_cast<int64_t>(src_data_type));
  if (it == kGeDataTypeToHccl.end()) {
    GELOGE(PARAM_INVALID, "[Check][Param] data_type %s not supported for HCCL.",
           ge::TypeUtils::DataTypeToSerialString(src_data_type).c_str());
    return 0;
  }
  return it->second;
}

int32_t GetHcclDataTypeSize(int32_t hccl_data_type) {
  const auto it = kHcclDataTypeSize.find(hccl_data_type);
  return (it != kHcclDataTypeSize.end()) ? it->second : 0;
}

int64_t GetAlignedSize(int64_t input_size) {
  return (input_size + kHcclAlignSize - 1) / kHcclAlignSize * kHcclAlignSize;
}

Status GetHcomCount(const ConstOpDescPtr &op_desc, int32_t hccl_data_type, bool is_allgather, int64_t &count) {
  const int32_t size = GetHcclDataTypeSize(hccl_data_type);
  GE_CHK_BOOL_RET_STATUS(size != 0, PARAM_INVALID, "[Check][Param] data type size is zero.");
  int64_t total_size = 0;
  bool is_continuous_input = false;
  (void)AttrUtils::GetBool(op_desc, ATTR_NAME_CONTINUOUS_INPUT, is_continuous_input);
  if (op_desc->GetType() == HCOMRECEIVE) {
    for (uint32_t i = 0U; i < op_desc->GetOutputsSize(); ++i) {
      int64_t output_size = 0;
      const auto desc_ptr = op_desc->GetOutputDescPtr(i);
      GE_CHECK_NOTNULL(desc_ptr);
      GE_CHK_STATUS_RET(TensorUtils::GetSize(*desc_ptr, output_size));
      total_size += GetAlignedSize(output_size);
    }
  } else {
    for (uint32_t i = 0U; i < op_desc->GetInputsSize(); ++i) {
      int64_t input_size = 0;
      const auto desc_ptr = op_desc->GetInputDescPtr(i);
      GE_CHECK_NOTNULL(desc_ptr);
      GE_CHK_STATUS_RET(TensorUtils::GetSize(*desc_ptr, input_size));
      const int64_t shape_size = desc_ptr->GetShape().IsScalar() ? 1 : desc_ptr->GetShape().GetShapeSize();
      int64_t block_size = 0;
      if (op_desc->GetType() == HCOMREDUCESCATTER) {
        int32_t rank_size = 0;
        (void)AttrUtils::GetInt(op_desc, HCOM_ATTR_RANK_SIZE, rank_size);
        GE_CHK_BOOL_RET_STATUS(rank_size != 0, PARAM_INVALID, "[Check][Param] rank size is zero.");
        block_size = is_continuous_input ? GetAlignedSize(input_size) / rank_size : (shape_size * size) / rank_size;
      } else if (is_allgather) {
        block_size = is_continuous_input ? GetAlignedSize(input_size) : (shape_size * size);
      } else {
        block_size = GetAlignedSize(input_size);
      }
      total_size += block_size;
    }
  }
  count = total_size / size;
  return SUCCESS;
}

int32_t GetReduceOp(const ConstOpDescPtr &op_desc) {
  if (IsHcomOp(op_desc->GetType())) {
    std::string hcom_op_type;
    if (AttrUtils::GetStr(op_desc, HCOM_ATTR_REDUCE_TYPE, hcom_op_type)) {
      if (hcom_op_type == "min") {
        return 3;
      }  // HCCL_REDUCE_MIN
      if (hcom_op_type == "max") {
        return 2;
      }  // HCCL_REDUCE_MAX
      if (hcom_op_type == "prod") {
        return 1;
      }  // HCCL_REDUCE_PROD
      if (hcom_op_type == "sum") {
        return 0;
      }  // HCCL_REDUCE_SUM
    }
  }
  if (IsHorovodOp(op_desc->GetType())) {
    int64_t horovod_op_type = 0;
    (void)AttrUtils::GetInt(op_desc, ATTR_HOROVOD_ATTR_REDUCE_TYPE, horovod_op_type);
    switch (horovod_op_type) {
      case 0:
        return 0;  // SUM
      case 1:
        return 3;  // MIN
      case 2:
        return 2;  // MAX
      case 3:
        return 1;  // PROD
      default:
        break;
    }
  }
  return 0;
}

int64_t GetRootId(const ConstOpDescPtr &op_desc) {
  const auto &op_type = op_desc->GetType();
  if (op_type == HCOMBROADCAST || op_type == HCOMGATHER || op_type == HVDCALLBACKBROADCAST || op_type == HCOMREDUCE) {
    int64_t root_id = 0;
    (void)AttrUtils::GetInt(op_desc, HCOM_ATTR_ROOT_RANK, root_id);
    return root_id;
  }
  return 0;
}
}  // namespace

int64_t HcclTaskCodeBuilder::ParseOpIndex(const domi::TaskDef &task_def) {
  const auto &hccl_def = task_def.kernel_hccl();
  return static_cast<int64_t>(hccl_def.op_index());
}

bool HcclTaskCodeBuilder::SupportsTableDriven() const {
  return true;
}

ModelTaskType HcclTaskCodeBuilder::GetTaskType() const {
  return task_type_;
}

Status HcclTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  GE_ASSERT_SUCCESS(TaskCodeBuilder::Contribute(context));
  task_type_ = context.task_type;
  GE_CHECK_NOTNULL(context.op_desc);

  static std::atomic<uint32_t> hccl_task_id(0U);
  task_id_ = hccl_task_id.fetch_add(1U);

  const auto &hccl_def = context.task_def.kernel_hccl();
  hccl_type_ = hccl_def.hccl_type();
  op_type_name_ = context.op_desc->GetType();
  is_collective_comm_ = IsCollectiveCommOp(op_type_name_);

  const std::string &private_def_temp = context.task_def.private_def();
  if (!private_def_temp.empty()) {
    private_def_data_.assign(private_def_temp.begin(), private_def_temp.end());
  }

  op_kernel_lib_name_ = "hcom_graph_adaptor";

  if (!hccl_def.input_zero_copy_flag().empty()) {
    for (int32_t idx = 0; idx < hccl_def.input_zero_copy_flag_size(); ++idx) {
      const int32_t flag = hccl_def.input_zero_copy_flag(idx);
      if (flag == 1) {
        support_zero_copy_ = true;
      }
      input_zero_copy_flags_.emplace_back(flag);
    }
  }
  if (!hccl_def.output_zero_copy_flag().empty()) {
    for (int32_t idx = 0; idx < hccl_def.output_zero_copy_flag_size(); ++idx) {
      output_zero_copy_flags_.emplace_back(hccl_def.output_zero_copy_flag(idx));
    }
  }

  const bool is_hcom = IsHcomOp(op_type_name_);
  const bool is_horovod = IsHorovodOp(op_type_name_);
  if (is_hcom) {
    data_type_ = GetHcclDataTypeValue(context.op_desc, 0U);
    GE_ASSERT_SUCCESS(GetHcomCount(context.op_desc, data_type_, hccl_type_ == HCOMALLGATHER, count_));
    root_id_ = GetRootId(context.op_desc);
    reduce_op_ = GetReduceOp(context.op_desc);
  } else if (is_horovod) {
    if (op_type_name_ != HVDWAIT) {
      for (size_t i = 0U; i < context.op_desc->GetInputsSize(); i++) {
        data_type_ = GetHcclDataTypeValue(context.op_desc, i);
      }
    }
    reduce_op_ = GetReduceOp(context.op_desc);
  }

  int64_t stream_num = 0;
  if (!AttrUtils::GetInt(context.op_desc, "used_stream_num", stream_num) || (stream_num < 0)) {
    used_stream_num_ = 0;
  } else {
    used_stream_num_ = stream_num;
  }

  attached_stream_ids_ = context.op_desc->GetAttachedStreamIds();

  has_overflow_ = AttrUtils::HasAttr(context.op_desc, GLOBALWORKSPACE_TYPE);

  GE_ASSERT_SUCCESS(ResolveTaskAddrs(context));

  const uint32_t args_size =
      static_cast<uint32_t>((input_addrs_.size() + output_addrs_.size() + workspace_addrs_.size()) * sizeof(uint64_t));
  if (args_size > 0U) {
    hccl_args_entry_.table_index = *context.next_args_table_index;
    hccl_args_entry_.args_size = args_size;
    hccl_args_entry_.host_offset = *context.next_host_args_offset;
    has_args_table_entry_ = true;
    args_table_entry_ = &hccl_args_entry_;
    ++(*context.next_args_table_index);
    *context.next_host_args_offset += Om2ModelUtils::ArgsSizeAlign8(args_size);
  }

  return SUCCESS;
}

Status HcclTaskCodeBuilder::ResolveTaskAddrs(TaskSemanticContributeContext &context) {
  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveWorkspaceAddrs(context, workspace_addrs_));
  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveInputAddrs(context, input_addrs_));
  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveOutputAddrs(context, true, output_addrs_));
  return SUCCESS;
}

std::vector<OpArgBuildData> HcclTaskCodeBuilder::BuildOrderedArgs() const {
  std::vector<OpArgBuildData> ordered_args;
  uint64_t current_offset = 0U;
  const auto add_addr = [&](const AddrSemantic &addr, int32_t arg_type) {
    OpArgBuildData arg;
    arg.type = arg_type;
    arg.mem_src = 0U;
    arg.offset = static_cast<uint64_t>(addr.mem_offset);
    arg.size = addr.byte_size;
    if (addr.tensor_info.has_value()) {
      arg.data_type = addr.tensor_info->data_type;
      arg.format = addr.tensor_info->format;
      arg.shape_dims = addr.tensor_info->shape_dims;
    }
    if (addr.memory_type == (kSessionScopeMemoryMask | RT_MEMORY_HBM)) {
      arg.mem_src = 0xFFFFFFFFU;
    }
    arg.args_offset = current_offset;
    current_offset += sizeof(uint64_t);
    ordered_args.push_back(std::move(arg));
  };

  for (const auto &addr : input_addrs_) {
    if (addr.kind == AddrValueKind::kConstTensor) {
      OpArgBuildData arg;
      arg.type = OP_ARG_CONST_TENSOR;
      arg.mem_src = addr.const_index.has_value() ? static_cast<uint32_t>(*addr.const_index + 1U) : 0U;
      arg.offset = 0U;
      if (addr.tensor_info.has_value()) {
        arg.size = addr.tensor_info->size;
        arg.data_type = addr.tensor_info->data_type;
        arg.format = addr.tensor_info->format;
        arg.shape_dims = addr.tensor_info->shape_dims;
      }
      arg.args_offset = current_offset;
      current_offset += sizeof(uint64_t);
      ordered_args.push_back(std::move(arg));
    } else {
      add_addr(addr, OP_ARG_INPUT);
    }
  }
  for (const auto &addr : output_addrs_) {
    if (addr.kind == AddrValueKind::kOptionalEmpty) {
      OpArgBuildData arg;
      arg.type = OP_ARG_OPTIONAL_EMPTY;
      arg.args_offset = current_offset;
      current_offset += sizeof(uint64_t);
      ordered_args.push_back(std::move(arg));
    } else {
      add_addr(addr, OP_ARG_OUTPUT);
    }
  }
  for (const auto &addr : workspace_addrs_) {
    add_addr(addr, OP_ARG_WORKSPACE);
  }
  return ordered_args;
}

OpDefBuildData HcclTaskCodeBuilder::GetOpDefBuildData() const {
  OpDefBuildData data;
  data.ordered_args = BuildOrderedArgs();
  HcclTaskData hccl;
  hccl.op_kernel_lib_name = op_kernel_lib_name_;
  hccl.op_type_name = op_type_name_;
  hccl.private_def_data = private_def_data_;
  hccl.args_idx = has_args_table_entry_ ? static_cast<uint32_t>(hccl_args_entry_.table_index) : 0U;
  hccl.num_io_addrs = static_cast<uint32_t>(data.ordered_args.size());
  hccl.input_size = static_cast<uint32_t>(input_addrs_.size());
  hccl.output_size = static_cast<uint32_t>(output_addrs_.size());
  hccl.task_id = task_id_;
  hccl.stream_id = header_.stream_id;
  hccl.used_stream_num = used_stream_num_;
  hccl.attached_stream_ids = attached_stream_ids_;
  hccl.has_overflow = has_overflow_;
  hccl.is_collective_comm = is_collective_comm_;
  data.task_specific = std::move(hccl);
  return data;
}

std::string HcclTaskCodeBuilder::SerializeBytesToOctalString(const std::vector<uint8_t> &buffer) const {
  std::ostringstream oss;
  for (const auto byte : buffer) {
    oss << "\\" << std::oct << std::setw(3) << std::setfill('0') << static_cast<int>(byte);
  }
  return oss.str();
}

Status HcclTaskCodeBuilder::RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields,
                                                   uint32_t dispatch_type) {
  TaskCodeBuilder::RenderOpDefTableFields(fields, dispatch_type);
  const auto &opdef_data = GetOpDefBuildData();
  const auto &hccl = std::get<HcclTaskData>(opdef_data.task_specific);

  auto private_def_arg = Arg(nullptr);
  if (!hccl.private_def_data.empty()) {
    const auto octal_str = SerializeBytesToOctalString(hccl.private_def_data);
    private_def_arg = ast_.ReinterpretCast("const uint8_t *", Arg::StringLiteral(octal_str));
  }

  auto attached_ids = std::vector<Arg>{};
  for (size_t i = 0U; i < kMaxAttachedStreams; ++i) {
    if (i < hccl.attached_stream_ids.size()) {
      attached_ids.emplace_back(hccl.attached_stream_ids[i]);
    } else {
      attached_ids.emplace_back(-1);
    }
  }

  auto hccl_fields = std::vector<std::pair<std::string, Arg>>{
      {"op_type_name", Arg::StringLiteral(hccl.op_type_name)},
      {"op_kernel_lib_name", Arg::StringLiteral(hccl.op_kernel_lib_name)},
      {"private_def", private_def_arg},
      {"private_def_len", static_cast<int64_t>(hccl.private_def_data.size())},
      {"args_idx", static_cast<int64_t>(hccl.args_idx)},
      {"num_io_addrs", static_cast<int64_t>(hccl.num_io_addrs)},
      {"input_size", static_cast<int64_t>(hccl.input_size)},
      {"output_size", static_cast<int64_t>(hccl.output_size)},
      {"task_id", static_cast<int64_t>(hccl.task_id)},
      {"stream_id", hccl.stream_id},
      {"used_stream_num", hccl.used_stream_num},
      {"attached_stream_ids", ast_.InitList(attached_ids)},
      {"num_attached_streams", static_cast<int64_t>(hccl.attached_stream_ids.size())},
      {"has_overflow", hccl.has_overflow},
      {"is_collective_comm", hccl.is_collective_comm},
  };
  fields.push_back(
      {"task_data", ast_.InitListWithDesignators({{"hccl", ast_.InitListWithDesignators(hccl_fields, true)}}, true)});
  return SUCCESS;
}

Status HcclTaskCodeBuilder::RenderDistribution(std::vector<BodyItem> &items) {
  (void)items;
  return SUCCESS;
}

Status HcclTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto so_handles = ast_.Var("const std::map<std::string, void*> &", "so_handles");
  auto lib_name = ast_.Var("const std::string &", "op_kernel_lib_name");
  auto func_name = ast_.Var("const std::string &", "func_name");
  auto task = ast_.Var("GETaskInfo &", "task");
  auto it = ast_.Var("auto", "it");
  auto fn = ast_.Var("auto", "fn");
  items.push_back(ast_.DefineFunction(
      "CallSoFunc", {so_handles, lib_name, func_name, task}, "int32_t",
      ast_.Body({
          ast_.VarDecl(it, so_handles.Attr("find")(lib_name)),
          ast_.If(it == so_handles.Attr("end")(), {ast_.Return("ACL_ERROR_FAILURE")}),
          ast_.VarDecl(fn, ast_.ReinterpretCast("int32_t (*)(GETaskInfo &)",
                                                ast_.Call("mmDlsym", {it.Attr("second"), func_name.Attr("c_str")()}))),
          ast_.If(fn == nullptr, {ast_.Return("ACL_ERROR_FAILURE")}),
          ast_.Return(fn(task)),
      })));
  return SUCCESS;
}

std::vector<BodyItem> HcclTaskCodeBuilder::BuildDispatchSetup(const VarRef &op, const VarRef &ctx) {
  return {
      ast_.VarDecl(ast_.Var("ArgsInfo *", "args_info"),
                   ctx.Attr("args_table").Attr("GetArgsInfo")(op.Arrow("task_data").Attr("hccl").Attr("args_idx"))),
      ChkNotNull(ast_.Var("", "args_info")),
      ast_.VarDecl(ast_.Var("std::vector<uint64_t>", "ordered_io_addrs")),
      ast_.VarDecl(ast_.Var("std::vector<Om2TaskIoEntry>", "report_inputs")),
      ast_.VarDecl(ast_.Var("std::vector<Om2TaskIoEntry>", "report_outputs")),
      ast_.VarDecl(ast_.Var("std::vector<uint64_t>", "report_workspace_addrs")),
      ast_.VarDecl(ast_.Var("std::vector<uint64_t>", "report_workspace_sizes")),
  };
}

BodyItem HcclTaskCodeBuilder::BuildDispatchLoop(const VarRef &op, const VarRef &ctx) {
  auto a = ast_.Var("const auto &", "a");
  return ast_.For(
      ast_.VarDecl("uint32_t", "j", ast_.UInt(0)),
      ast_.Var("", "j") < op.Arrow("task_data").Attr("hccl").Attr("num_io_addrs"), ast_.PostInc(ast_.Var("", "j")),
      std::initializer_list<BodyItem>{
          ast_.VarDecl(a, op.Arrow("argsInfo")[ast_.Var("", "j")]),
          ast_.VarDecl(ast_.Var("uint64_t", "_addr"), ast_.UInt(0)),
          ast_.Switch(
              ast_.Var("", "a").Attr("type"),
              std::vector<BodyItem>{
                  ast_.Case(ast_.Var("", "OP_ARG_INPUT")),
                  ast_.Case(ast_.Var("", "OP_ARG_OUTPUT")),
                  ast_.Case(ast_.Var("", "OP_ARG_CONST_TENSOR")),
                  ast_.Block({
                      ast_.Assign(ast_.Var("", "_addr"),
                                  ast_.ReinterpretCast("uint64_t", ctx.Attr("total_dev_mem_ptr") +
                                                                       ast_.Var("", "a").Attr("addr").Attr("offset"))),
                  }),
                  ast_.Case(ast_.Var("", "OP_ARG_WORKSPACE")),
                  ast_.Block({
                      ast_.Assign(ast_.Var("", "_addr"),
                                  ast_.ReinterpretCast("uint64_t", ctx.Attr("total_dev_mem_ptr") +
                                                                       ast_.Var("", "a").Attr("addr").Attr("offset"))),
                  }),
                  ast_.Case(Arg(nullptr)),
                  ast_.Block({ast_.Break()}),
              }),
          ast_.Var("", "ordered_io_addrs").PushBack(ast_.Var("", "_addr")),
      });
}

std::vector<BodyItem> HcclTaskCodeBuilder::BuildDistribution(const VarRef &op, const VarRef &ctx) {
  auto hccl_data = op.Arrow("task_data").Attr("hccl");
  auto info = ast_.Var("GETaskKernelHcclInfo", "info");
  auto ge_task = ast_.Var("GETaskInfo", "ge_task");
  auto stream_id = hccl_data.Attr("stream_id");
  auto stream_it = ast_.Var("auto", "stream_it");

  std::vector<BodyItem> body;
  body.push_back(ast_.VarDecl(info, ast_.InitList({})));
  body.push_back(ast_.Assign(info.Attr("hccl_type"), Arg::StringLiteral(hccl_type_)));
  body.push_back(ast_.Assign(info.Attr("dataType"), data_type_));
  body.push_back(ast_.Assign(info.Attr("count"), count_));
  body.push_back(ast_.Assign(info.Attr("rootId"), root_id_));
  body.push_back(ast_.Assign(info.Attr("opType"), static_cast<int32_t>(0)));
  body.push_back(ast_.Assign(info.Attr("workSpaceMemSize"), static_cast<int64_t>(workspace_mem_size_)));
  body.push_back(ast_.Assign(info.Attr("hcclQosCfg"), hccl_qos_cfg_));
  {
    std::vector<Arg> flags_args;
    for (const auto flag : input_zero_copy_flags_) {
      flags_args.emplace_back(static_cast<int64_t>(flag));
    }
    body.push_back(ast_.Assign(info.Attr("inputZeroCopyFlags"), ast_.InitList(flags_args)));
  }
  {
    std::vector<Arg> flags_args;
    for (const auto flag : output_zero_copy_flags_) {
      flags_args.emplace_back(static_cast<int64_t>(flag));
    }
    body.push_back(ast_.Assign(info.Attr("outputZeroCopyFlags"), ast_.InitList(flags_args)));
  }

  body.push_back(ast_.VarDecl(stream_it, hccl_follow_stream_map_.Attr("find")(stream_id)));
  body.push_back(ast_.If(stream_it == hccl_follow_stream_map_.Attr("end")(), {ast_.Return("ACL_ERROR_FAILURE")}));
  body.push_back(ast_.Assign(info.Attr("hcclStreamList"), stream_it.Attr("second")));

  body.push_back(
      ast_.If(ast_.Var("", "ordered_io_addrs").Attr("size")() > ast_.UInt(0),
              {
                  ast_.Assign(info.Attr("inputDataAddr"),
                              ast_.ReinterpretCast("void *", ast_.Var("", "ordered_io_addrs")[ast_.UInt(0)])),
              }));
  if (!input_addrs_.empty()) {
    body.push_back(ast_.Assign(info.Attr("inputDataAddrs"), ast_.Var("", "ordered_io_addrs").Attr("data")()));
  }

  body.push_back(ast_.If(hccl_data.Attr("has_overflow"),
                         {
                             ast_.VarDecl(ast_.Var("void *", "overflow"), ctx.Attr("overflow_addr")),
                             info.Attr("global_workspace_addr").PushBack(ast_.Var("", "overflow")),
                         }));

  body.push_back(ast_.VarDecl(ge_task, ast_.InitList({})));
  body.push_back(ast_.Assign(ge_task.Attr("id"), hccl_data.Attr("task_id")));
  body.push_back(ast_.Assign(ge_task.Attr("type"), static_cast<uint16_t>(ModelTaskType::MODEL_TASK_HCCL)));
  body.push_back(ast_.Assign(ge_task.Attr("stream"), ctx.Attr("stream")));
  body.push_back(ge_task.Attr("kernelHcclInfo").PushBack(info));

  body.push_back(ast_.VarDecl(ast_.Var("int32_t", "ret"),
                              ast_.Call("CallSoFunc", {so_handles_, hccl_data.Attr("op_kernel_lib_name"),
                                                       Arg::StringLiteral("LoadTask"), ge_task})));
  body.push_back(ast_.If(ast_.Var("", "ret") != 0, {ast_.Return("ACL_ERROR_FAILURE")}));

  body.push_back(
      ast_.If(hccl_data.Attr("is_collective_comm"),
              {
                  ast_.IgnoreOutput(ast_.Call("aclrtCacheLastTaskExtendInfo",
                                              {Arg::StringLiteral("{\"taskType\":\"communication\"}"),
                                               static_cast<int64_t>(strlen("{\"taskType\":\"communication\"}"))})),
              }));

  body.push_back(ast_.Return("ACL_SUCCESS"));
  return body;
}

Status HcclTaskCodeBuilder::RenderDispatchOpCaseBody(std::vector<BodyItem> &items) {
  auto op = ast_.Var("const OpDef *", "op");
  auto ctx = ast_.Var("const DispatchOpContext &", "ctx");

  auto setup = BuildDispatchSetup(op, ctx);
  items.insert(items.end(), setup.begin(), setup.end());
  items.push_back(BuildDispatchLoop(op, ctx));
  auto distribution = BuildDistribution(op, ctx);
  items.insert(items.end(), distribution.begin(), distribution.end());
  return SUCCESS;
}

Status HcclTaskCodeBuilder::RenderInitResource(std::vector<BodyItem> &items) {
  const auto stream_id = header_.stream_id;

  if (used_stream_num_ > 0 && IsHcomOp(op_type_name_)) {
    auto stream_it = ast_.Var("auto", "stream_it");
    items.push_back(ast_.VarDecl(stream_it, hccl_follow_stream_map_.Attr("find")(stream_id)));
    auto follow_stream = ast_.Var("aclrtStream", "follow_stream");
    uint32_t flags = 0x01U | 0x40U;  // RT_STREAM_PERSISTENT | RT_STREAM_FORCE_COPY
    if (has_overflow_) {
      flags |= 0x400U;
    }  // RT_STREAM_OVERFLOW
    items.push_back(
        ast_.If(stream_it == hccl_follow_stream_map_.Attr("end")(),
                {
                    ast_.VarDecl(follow_stream, nullptr),
                    ChkStatus(ast_.Call("aclrtCreateStreamWithConfig", {follow_stream.Addr(), ast_.UInt(0U), flags})),
                    ChkStatus(ast_.Call("aclmdlRIBindStream", {model_handle_, follow_stream, ast_.UInt(0U)})),
                    hccl_follow_stream_map_[stream_id].PushBack(follow_stream),
                }));
  }

  auto info = ast_.Var("GETaskKernelHcclInfo", "info");
  items.push_back(ast_.VarDecl(info, ast_.InitList({})));
  items.push_back(ast_.Assign(info.Attr("hccl_type"), Arg::StringLiteral(hccl_type_)));
  items.push_back(ast_.Assign(info.Attr("dataType"), data_type_));
  items.push_back(ast_.Assign(info.Attr("count"), count_));
  items.push_back(ast_.Assign(info.Attr("rootId"), root_id_));
  items.push_back(ast_.Assign(info.Attr("opType"), static_cast<int32_t>(0)));
  items.push_back(ast_.Assign(info.Attr("workSpaceMemSize"), static_cast<int64_t>(workspace_mem_size_)));
  items.push_back(ast_.Assign(info.Attr("hcclQosCfg"), hccl_qos_cfg_));
  if (!input_zero_copy_flags_.empty()) {
    std::vector<Arg> flags_args;
    for (const auto flag : input_zero_copy_flags_) {
      flags_args.emplace_back(static_cast<int64_t>(flag));
    }
    items.push_back(ast_.Assign(info.Attr("inputZeroCopyFlags"), ast_.InitList(flags_args)));
  }
  if (!output_zero_copy_flags_.empty()) {
    std::vector<Arg> flags_args;
    for (const auto flag : output_zero_copy_flags_) {
      flags_args.emplace_back(static_cast<int64_t>(flag));
    }
    items.push_back(ast_.Assign(info.Attr("outputZeroCopyFlags"), ast_.InitList(flags_args)));
  }

  auto stream_it = ast_.Var("auto", "stream_it");
  items.push_back(ast_.VarDecl(stream_it, hccl_follow_stream_map_.Attr("find")(stream_id)));
  items.push_back(ast_.If(stream_it != hccl_follow_stream_map_.Attr("end")(),
                          {
                              ast_.Assign(info.Attr("hcclStreamList"), stream_it.Attr("second")),
                          }));

  items.push_back(hccl_infos_.PushBack(info));

  auto ge_task = ast_.Var("GETaskInfo", "ge_task");
  items.push_back(ast_.VarDecl(ge_task, ast_.InitList({})));
  items.push_back(ast_.Assign(ge_task.Attr("id"), task_id_));
  items.push_back(ast_.Assign(ge_task.Attr("type"), static_cast<uint16_t>(ModelTaskType::MODEL_TASK_HCCL)));
  items.push_back(ast_.Assign(ge_task.Attr("stream"), stream_list_[stream_id]));
  if (!private_def_data_.empty()) {
    items.push_back(ast_.Assign(ge_task.Attr("privateDefLen"), static_cast<uint32_t>(private_def_data_.size())));
  }

  items.push_back(ChkStatus(ast_.Call("CallSoFunc", {so_handles_, Arg::StringLiteral(op_kernel_lib_name_),
                                                     Arg::StringLiteral("PrepareTask"), ge_task})));

  return SUCCESS;
}

Status HcclTaskCodeBuilder::RenderReleaseResource(std::vector<BodyItem> &items) {
  auto ge_task = ast_.Var("GETaskInfo", "ge_task");
  items.push_back(ast_.VarDecl(ge_task, ast_.InitList({})));
  items.push_back(ast_.Assign(ge_task.Attr("id"), task_id_));
  items.push_back(ast_.Assign(ge_task.Attr("type"), static_cast<uint16_t>(ModelTaskType::MODEL_TASK_HCCL)));

  items.push_back(ast_.IgnoreOutput(ast_.Call("CallSoFunc", {so_handles_, Arg::StringLiteral(op_kernel_lib_name_),
                                                             Arg::StringLiteral("UnloadTask"), ge_task})));

  auto kv = ast_.Var("auto &", "kv");
  auto stream = ast_.Var("auto &", "stream");
  items.push_back(
      ast_.RangeFor(kv, hccl_follow_stream_map_,
                    {
                        ast_.RangeFor(stream, kv.Attr("second"),
                                      {
                                          ast_.IgnoreOutput(ast_.Call("aclmdlRIUnBindStream", {model_handle_, stream})),
                                          ast_.IgnoreOutput(ast_.Call("aclrtDestroyStream", {stream})),
                                      }),
                    }));

  return SUCCESS;
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_HCCL, HcclTaskCodeBuilder);
}  // namespace ge
