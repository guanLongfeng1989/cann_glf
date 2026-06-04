/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cmo_addr_task_code_builder.h"

#include <cinttypes>

#include "common/om2/codegen/task_code_builder_factory.h"
#include "common/om2/codegen/om2_model_utils.h"
#include "common/ge_common/debug/ge_log.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/tensor_utils.h"

namespace {
constexpr uint64_t kAlignment = 64U;
constexpr uint32_t kMaxPrefetchLen = 120U * 1024U * 1024U;
constexpr char_t const *kAttrMaxSize = "max_size";
constexpr char_t const *kAttrAddrOffset = "offset";
}

namespace ge {
void CmoAddrTaskCodeBuilder::AppendOrderedArgValue(const AddrSemantic &semantic, uint64_t current_host_offset) {
  if (semantic.memory_app == MemoryAppType::kModelIo) {
    io_addr_refresh_records_.push_back(
        IoAddrRefreshRecord{static_cast<uint64_t>(semantic.compile_state_io_addr_offset), current_host_offset});
    GELOGI("[OM2]append addr offset map: compile offset[%lu], args info offset[%lu]",
           static_cast<uint64_t>(semantic.compile_state_io_addr_offset), current_host_offset);
  }
  ordered_arg_values_.push_back(semantic);
}

std::string CmoAddrTaskCodeBuilder::BuildAutoArgsFormat(const TaskSemanticContributeContext &context) {
  const GeTensorDesc &tensor_desc = context.op_desc->GetInputDesc(0U);
  int64_t num_cnt = tensor_desc.GetShape().IsScalar() ? 1 : tensor_desc.GetShape().GetShapeSize();
  int64_t shape_len = GetSizeInBytes(num_cnt, tensor_desc.GetDataType());
  GE_ASSERT_TRUE(shape_len > 0);
  int64_t offset{0};
  (void)AttrUtils::GetInt(context.op_desc, kAttrAddrOffset, offset);
  GE_ASSERT_TRUE((offset >= 0) && (offset < shape_len),
                 "[OM2] CmoAddr offset %" PRId64 " out of range [0, %" PRId64 ").", offset, shape_len);
  shape_len -= offset;
  uint32_t max_size{0U};
  (void)AttrUtils::GetInt(context.op_desc, kAttrMaxSize, max_size);
  if (max_size == 0U) {
    max_size = kMaxPrefetchLen;
  }
  uint32_t len_inner = std::min(static_cast<uint32_t>(shape_len), max_size);
  std::string format_str = "{}{.32b}{#.32b" + std::to_string(len_inner) + "}{i_instance0*}{}";
  GELOGI("CmoAddrTaskCodeBuilder: auto format, shape_len[%" PRId64 "], offset[%" PRId64
         "], max_size[%u], len_inner[%u]",
         shape_len, offset, max_size, len_inner);
  return format_str;
}

Status CmoAddrTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  GE_ASSERT_NOTNULL(context.runtime);
  GE_ASSERT_NOTNULL(context.op_desc);

  const domi::CmoAddrTaskDef &cmo_addr_task = context.task_def.cmo_addr_task();

  cmo_op_code_ = cmo_addr_task.cmo_op_code();

  args_format_str_ = cmo_addr_task.args_format().empty()
                         ? BuildAutoArgsFormat(context)
                         : cmo_addr_task.args_format();
  GE_ASSERT_SUCCESS(ArgsFormatDesc::Parse(context.op_desc, args_format_str_, arg_descs_));

  uint64_t logical_src_mem_type = 0U;
  AddrSemantic src_addr_node;
  GE_ASSERT_SUCCESS(Om2ModelUtils::GetRtAddress(context, static_cast<uintptr_t>(cmo_addr_task.src()),
                                                logical_src_mem_type, src_addr_node, true, 0U));

  GE_ASSERT_SUCCESS(BuildOrderedArgs(context, src_addr_node));

  GE_ASSERT_TRUE(header_.stream_id < context.runtime->stream_num, "[OM2][Check][Param] stream list size:%u, cur:%u!",
                 context.runtime->stream_num, header_.stream_id);
  GELOGI("CmoAddrTaskCodeBuilder: op[%s], cmo_op_code[%u], args_format[%s], stream_id[%u]",
         context.op_desc->GetName().c_str(), cmo_op_code_, args_format_str_.c_str(), header_.stream_id);

  return SUCCESS;
}

Status CmoAddrTaskCodeBuilder::BuildOrderedArgs(TaskSemanticContributeContext &context,
                                                const AddrSemantic &src_addr_node) {
  const uint64_t current_host_offset = *context.next_host_args_offset;
  align_offset_ = (current_host_offset + kAlignment - 1) / kAlignment * kAlignment - current_host_offset;

  args_size_ = 0U;
  arg_sizes_.clear();
  bool io_encountered = false;
  for (const auto &arg_desc : arg_descs_) {
    if (arg_desc.addr_type == AddrType::INPUT_INSTANCE && !io_encountered) {
      GELOGI("align_offset: %zu, io_offset: %zu", align_offset_, args_size_);
      io_offset_ = args_size_;
      io_encountered = true;
    }
    if (arg_desc.addr_type == AddrType::INPUT_INSTANCE) {
      AppendOrderedArgValue(src_addr_node, current_host_offset + align_offset_ + args_size_);
    }
    size_t arg_size = 0U;
    GE_ASSERT_SUCCESS(ArgsFormatDesc::GetArgSize(context.op_desc, arg_desc, arg_size));
    args_size_ += arg_size;
    arg_sizes_.push_back(arg_size);
  }

  entry_.emplace();
  entry_->table_index = *context.next_args_table_index;
  total_args_size_ = align_offset_ + args_size_ + kAlignment;
  entry_->args_size = total_args_size_;
  entry_->host_offset = *context.next_host_args_offset;
  args_table_entry_ = &(*entry_);
  ++(*context.next_args_table_index);
  *context.next_host_args_offset += Om2ModelUtils::ArgsSizeAlign8(entry_->args_size);
  return SUCCESS;
}

Status CmoAddrTaskCodeBuilder::CollectIoAddrVars(std::vector<BodyItem> &items, std::vector<Arg> &args_vars) {
  for (const auto &semantic : ordered_arg_values_) {
    if (semantic.kind == AddrValueKind::kInputInstance || semantic.kind == AddrValueKind::kOutputInstance) {
      if (!semantic.tensor_info.has_value()) {
        GELOGE(FAILED, "[OM2] CmoAddrAsync tensor info is required for %s.", semantic.symbol_hint.c_str());
        return FAILED;
      }
      const auto &tensor_info = *semantic.tensor_info;
      const std::string shape_var_name = semantic.symbol_hint + "_shape";
      items.push_back(
          ast_.VarDecl("std::vector<int64_t>", shape_var_name, ast_.InitList(ConvertToArgs(tensor_info.shape_dims))));
      auto &base_ptr = (semantic.memory_type == (kSessionScopeMemoryMask | RT_MEMORY_HBM))
                           ? session_scope_mem_ptr_ : total_dev_mem_ptr_;
      items.push_back(ast_.VarDecl(
          "Om2Tensor", semantic.symbol_hint,
          ast_.Call("BuildOm2Tensor",
                    {GetAddr(base_ptr, semantic.mem_offset), ast_.ULong(tensor_info.size),
                     tensor_info.data_type, tensor_info.format, ast_.Var("std::vector<int64_t>", shape_var_name)})));
      args_vars.emplace_back(ast_.Var("auto", semantic.symbol_hint));
    } else if (semantic.kind == AddrValueKind::kConstTensor) {
      if (!semantic.tensor_info.has_value()) {
        GELOGE(FAILED, "[OM2] CmoAddrAsync tensor info is required for %s.", semantic.symbol_hint.c_str());
        return FAILED;
      }
      const auto &tensor_info = *semantic.tensor_info;
      const std::string shape_var_name = semantic.symbol_hint + "_shape";
      items.push_back(
          ast_.VarDecl("std::vector<int64_t>", shape_var_name, ast_.InitList(ConvertToArgs(tensor_info.shape_dims))));
      const auto device_addr = semantic.const_index.has_value()
                                   ? Arg(constants_[static_cast<int64_t>(*semantic.const_index)])
                                   : Arg(GetAddr(total_dev_mem_ptr_, semantic.mem_offset));
      items.push_back(ast_.VarDecl(
          "Om2Tensor", semantic.symbol_hint,
          ast_.Call("BuildOm2Tensor",
                    {device_addr, ast_.ULong(tensor_info.size),
                     tensor_info.data_type, tensor_info.format, ast_.Var("std::vector<int64_t>", shape_var_name)})));
      args_vars.emplace_back(ast_.Var("auto", semantic.symbol_hint));
    } else {
      GELOGE(FAILED, "[OM2] CmoAddrAsync unsupported addr kind %d.", static_cast<int32_t>(semantic.kind));
      return FAILED;
    }
  }
  return SUCCESS;
}

void CmoAddrTaskCodeBuilder::RenderCustomValueWriteback(std::vector<BodyItem> &items) {
  size_t host_offset = align_offset_;
  for (size_t i = 0; i < arg_descs_.size(); ++i) {
    if (arg_descs_[i].addr_type == AddrType::CUSTOM_VALUE) {
      const uint64_t value = *reinterpret_cast<const uint64_t *>(arg_descs_[i].reserved);
      auto host_base = args_table_.Attr("GetArgsInfo")(static_cast<int64_t>(entry_->table_index)).Arrow("host_addr");
      auto target_ptr = ast_.ReinterpretCast(
          arg_descs_[i].ir_idx == static_cast<int32_t>(ArgsFormatWidth::BIT32) ? "uint32_t *" : "uint64_t *",
          ast_.Call("ValueToPtr", {ast_.Call("PtrToValue", {host_base}) + host_offset}));
      if (arg_descs_[i].ir_idx == static_cast<int32_t>(ArgsFormatWidth::BIT32)) {
        items.push_back(ast_.Assign(ast_.Deref(target_ptr), ast_.StaticCast("uint32_t", value)));
      } else {
        items.push_back(ast_.Assign(ast_.Deref(target_ptr), ast_.UInt(value)));
      }
    }
    host_offset += arg_sizes_[i];
  }
}


Status CmoAddrTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto op_name = ast_.Var("const char_t *const", "op_name");
  auto args_addr = ast_.Var("void *", "args_addr");
  auto args_size = ast_.Var("uint32_t", "args_size");
  auto cmo_op_code = ast_.Var("rtCmoOpCode_t", "cmo_op_code");
  auto stream = ast_.Var("aclrtStream", "stream");
  auto flag = ast_.Var("uint32_t", "flag");

  items.push_back(ast_.DefineFunction(
      "KernelCmoAddrTaskDistribute", {op_name, args_addr, args_size, cmo_op_code, stream, flag}, "aclError",
      {
          ChkRt(RtSetTaskTag(op_name)),
          ChkRt(ast_.Call("rtCmoAddrTaskLaunch", {args_addr, args_size, cmo_op_code, stream, flag})),
          ast_.Return("ACL_SUCCESS"),
      }));

  return SUCCESS;
}

int64_t CmoAddrTaskCodeBuilder::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::CmoAddrTaskDef &cmo_addr_task = task_def.cmo_addr_task();
  return static_cast<int64_t>(cmo_addr_task.op_index());
}

OpDefBuildData CmoAddrTaskCodeBuilder::GetOpDefBuildData() const {
  OpDefBuildData data{};

  // Convert ordered_arg_values_ (IO addrs) to OpArgBuildData entries in ordered_args
  for (const auto &semantic : ordered_arg_values_) {
    OpArgBuildData arg;
    arg.ptr_idx = 0U;
    arg.offset = static_cast<uint64_t>(semantic.mem_offset);
    arg.is_session_scope = (semantic.memory_type == (kSessionScopeMemoryMask | RT_MEMORY_HBM));
    if (semantic.tensor_info.has_value()) {
      const auto &tensor_info = *semantic.tensor_info;
      arg.type = (semantic.kind == AddrValueKind::kInputInstance) ? 0 : 13;
      arg.size = tensor_info.size;
      arg.data_type = tensor_info.data_type;
      arg.format = tensor_info.format;
      arg.shape_dims = tensor_info.shape_dims;
    } else {
      arg.type = 13;
    }
    data.ordered_args.push_back(std::move(arg));
  }

  // Add CUSTOM_VALUE entries to ordered_args for runtime writeback
  size_t host_offset = align_offset_;
  for (size_t i = 0; i < arg_descs_.size(); ++i) {
    if (arg_descs_[i].addr_type == AddrType::CUSTOM_VALUE) {
      OpArgBuildData arg;
      arg.type = 13;
      arg.offset = static_cast<uint64_t>(host_offset);
      arg.custom_value = *reinterpret_cast<const uint64_t *>(arg_descs_[i].reserved);
      arg.size = (arg_descs_[i].ir_idx == static_cast<int32_t>(ArgsFormatWidth::BIT32)) ? 4U : 8U;
      data.ordered_args.push_back(std::move(arg));
    }
    host_offset += arg_sizes_[i];
  }

  data.task_specific = CmoAddrTaskData{static_cast<uint32_t>(args_size_), static_cast<uint32_t>(align_offset_), cmo_op_code_, header_.stream_id, static_cast<uint32_t>(entry_->table_index), static_cast<uint32_t>(io_offset_), static_cast<uint32_t>(ordered_arg_values_.size()), false};
  return data;
}

Status CmoAddrTaskCodeBuilder::RenderDispatchCase(std::vector<BodyItem> &items) {
  auto op = ast_.Var("const OpDef *", "op");
  auto ctx = ast_.Var("const DispatchOpContext &", "ctx");
  auto args_info = ast_.Var("ArgsInfo *", "args_info");
  const auto args_table_idx = op.Arrow("task_data").Attr("cmo_addr").Attr("args_table_idx");
  items.push_back(ast_.VarDecl(args_info, ctx.Attr("args_table").Attr("GetArgsInfo")(args_table_idx)));
  const auto args_size_arg = Arg(op.Arrow("task_data").Attr("cmo_addr").Attr("args_size"));
  const auto dev_addr = args_info.Arrow("dev_addr");
  const auto host_addr = args_info.Arrow("host_addr");
  const auto align_offset = Arg(op.Arrow("task_data").Attr("cmo_addr").Attr("align_offset"));
  const auto dev_addr_off = ast_.Call("GET_ADDR", {dev_addr, align_offset});
  const auto host_addr_off = ast_.Call("GET_ADDR", {host_addr, align_offset});

  // -- Build IO addr vector at runtime (iterate IO entries only, using num_io_addrs) --
  auto iow_addr = ast_.Var("std::vector<uint64_t>", "iow_addr");
  items.emplace_back(ast_.VarDecl(iow_addr));
  items.emplace_back(ast_.For(
      ast_.VarDecl("uint32_t", "_i", ast_.UInt(0U)),
      ast_.Var("", "_i") < op.Arrow("task_data").Attr("cmo_addr").Attr("num_io_addrs"),
      ast_.PostInc(ast_.Var("", "_i")),
      {iow_addr.PushBack(ast_.ReinterpretCast("uint64_t",
          ast_.Call("ResolveOpAddr",
              {op.Arrow("args")[ast_.Var("", "_i")].Attr("ptr_idx"),
               op.Arrow("args")[ast_.Var("", "_i")].Attr("offset"),
               op.Arrow("args")[ast_.Var("", "_i")].Attr("is_session_scope"),
               ctx.Attr("total_dev_mem_ptr"),
               ctx.Attr("session_scope_mem_ptr"),
               ctx.Attr("constants")})))}
      ));


  // -- KernelCmoAddrTaskDistribute --
  items.push_back(ChkStatus(ast_.Call("KernelCmoAddrTaskDistribute", {
      Arg(op.Arrow("op_name")),
      Arg(dev_addr_off),
      args_size_arg,
      Arg(ast_.StaticCast("rtCmoOpCode_t", op.Arrow("task_data").Attr("cmo_addr").Attr("cmo_op_code"))),
      Arg(ctx.Attr("stream_list")[op.Arrow("task_data").Attr("cmo_addr").Attr("stream_id")]),
      Arg(ast_.UInt(0)),
  })));

  // -- D2H memcpy --
  items.push_back(ChkStatus(ast_.Call("aclrtMemcpy", {
      Arg(host_addr_off), args_size_arg, Arg(dev_addr_off), args_size_arg,
      "ACL_MEMCPY_DEVICE_TO_HOST",
  })));

  // -- MemcpyS: sync IO addrs to host args table --
  // Total offset = align_offset + io_offset (runtime from table)
  items.push_back(ChkStatus(MemcpyS(
      ast_.Call("ValueToPtr", {
          ast_.Call("PtrToValue", {
              ctx.Attr("args_table").Attr("GetArgsInfo")(args_table_idx).Arrow("host_addr")}) +
          op.Arrow("task_data").Attr("cmo_addr").Attr("align_offset") +
          op.Arrow("task_data").Attr("cmo_addr").Attr("io_offset")}),
      ctx.Attr("args_table").Attr("GetArgsInfo")(args_table_idx).Arrow("size") -
          (op.Arrow("task_data").Attr("cmo_addr").Attr("align_offset") +
           op.Arrow("task_data").Attr("cmo_addr").Attr("io_offset")),
      iow_addr.Data(), iow_addr.Size() * ast_.Sizeof("uint64_t"))));

  // -- CustomValueWriteback: restore CUSTOM_VALUE entries in host args table --
  // Iterate CUSTOM_VALUE args (type 13) at indices [num_io_addrs, num_args)
  auto cv_off = ast_.Var("uint32_t", "_cv_off");
  items.emplace_back(ast_.VarDecl(cv_off, op.Arrow("task_data").Attr("cmo_addr").Attr("align_offset")));
  items.emplace_back(ast_.For(
      ast_.VarDecl("uint32_t", "_j", op.Arrow("task_data").Attr("cmo_addr").Attr("num_io_addrs")),
      ast_.Var("", "_j") < op.Arrow("num_args"),
      ast_.PostInc(ast_.Var("", "_j")),
      {ast_.If(Arg(op.Arrow("args")[ast_.Var("", "_j")].Attr("size") == ast_.UInt(4U)),
          {ast_.Assign(
              ast_.Deref(ast_.ReinterpretCast("uint32_t *",
                  ast_.Call("ValueToPtr", {
                      ast_.Call("PtrToValue", {
                          ctx.Attr("args_table").Attr("GetArgsInfo")(args_table_idx).Arrow("host_addr")}) +
                      ast_.Var("", "_cv_off")}))),
              ast_.StaticCast("uint32_t",
                  op.Arrow("args")[ast_.Var("", "_j")].Attr("custom_value")))}),
      ast_.If(Arg(op.Arrow("args")[ast_.Var("", "_j")].Attr("size") != ast_.UInt(4U)),
          {ast_.Assign(
              ast_.Deref(ast_.ReinterpretCast("uint64_t *",
                  ast_.Call("ValueToPtr", {
                      ast_.Call("PtrToValue", {
                          ctx.Attr("args_table").Attr("GetArgsInfo")(args_table_idx).Arrow("host_addr")}) +
                      ast_.Var("", "_cv_off")}))),
              op.Arrow("args")[ast_.Var("", "_j")].Attr("custom_value")))}),
      ast_.Assign(cv_off, ast_.Var("", "_cv_off") +
          op.Arrow("args")[ast_.Var("", "_j")].Attr("size"))},
      ));

  return SUCCESS;
}

Status CmoAddrTaskCodeBuilder::RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields, uint32_t dispatch_type) {
  TaskCodeBuilder::RenderOpDefTableFields(fields, dispatch_type);
  const auto data = std::get<CmoAddrTaskData>(GetOpDefBuildData().task_specific);
  fields.push_back({"task_data", ast_.InitListWithDesignators(
      {{"cmo_addr", ast_.InitList({data.args_size, data.align_offset, data.cmo_op_code, data.stream_id, data.args_table_idx, data.io_offset, data.num_io_addrs, data.io_refresh})}})});
  return SUCCESS;
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_CMO_ADDR, CmoAddrTaskCodeBuilder);
}  // namespace ge
