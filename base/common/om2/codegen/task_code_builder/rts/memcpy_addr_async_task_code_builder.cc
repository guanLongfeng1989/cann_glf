/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "memcpy_addr_async_task_code_builder.h"

#include <cinttypes>

#include "common/om2/codegen/task_code_builder_factory.h"
#include "common/om2/codegen/om2_model_utils.h"

namespace {
constexpr uint64_t kAlignment = 64U;
}

namespace ge {
void MemcpyAddrAsyncTaskCodeBuilder::AppendOrderedArgValue(const AddrSemantic &semantic,
                                                           uint64_t current_host_offset) {
  if (semantic.memory_app == MemoryAppType::kModelIo) {
    io_addr_refresh_records_.push_back(
        IoAddrRefreshRecord{static_cast<uint64_t>(semantic.compile_state_io_addr_offset), current_host_offset});
    GELOGI("[OM2]append addr offset map: compile offset[%lu], args info offset[%lu]",
           static_cast<uint64_t>(semantic.compile_state_io_addr_offset), current_host_offset);
  }
  ordered_arg_values_.push_back(semantic);
}

Status MemcpyAddrAsyncTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  GE_ASSERT_NOTNULL(context.runtime);
  GE_ASSERT_NOTNULL(context.op_desc);
  GE_ASSERT_NOTNULL(context.op_index_to_count_map);
  const domi::MemcpyAsyncDef &memcpy_async = context.task_def.memcpy_async();

  ResolveInternalIndex(context);

  args_format_str_ = memcpy_async.args_format().empty() ?
                      "{}{}{i_instance0*}{o_instance0*}" :
                      memcpy_async.args_format();
  GE_ASSERT_SUCCESS(ArgsFormatDesc::Parse(context.op_desc, args_format_str_, arg_descs_));

  uint64_t logical_src_mem_type = 0U;
  uint64_t logical_dst_mem_type = 0U;
  AddrSemantic src_addr_node;
  AddrSemantic dst_addr_node;
  GELOGI("[OM2][MemcpyAddrAsync] op=%s, src_logic_addr=0x%" PRIx64 ", dst_logic_addr=0x%" PRIx64
         ", internal_index=%u, op_index=%u",
         context.op_desc->GetName().c_str(), static_cast<uint64_t>(memcpy_async.src()),
         static_cast<uint64_t>(memcpy_async.dst()), internal_index_, memcpy_async.op_index());
  GE_ASSERT_SUCCESS(Om2ModelUtils::GetRtAddress(context, static_cast<uintptr_t>(memcpy_async.src()),
                                                logical_src_mem_type, src_addr_node, true, internal_index_));
  GELOGI("[OM2][MemcpyAddrAsync] src resolved: kind=%d, memory_app=%d, symbol_hint=%s, mem_offset=%" PRId64
         ", is_reused=%d, has_tensor_info=%d",
         static_cast<int>(src_addr_node.kind), static_cast<int>(src_addr_node.memory_app),
         src_addr_node.symbol_hint.c_str(), src_addr_node.mem_offset,
         src_addr_node.is_reused_from_upstream, src_addr_node.tensor_info.has_value());
  GE_ASSERT_SUCCESS(Om2ModelUtils::GetRtAddress(context, static_cast<uintptr_t>(memcpy_async.dst()),
                                                logical_dst_mem_type, dst_addr_node, false, internal_index_));
  GELOGI("[OM2][MemcpyAddrAsync] dst resolved: kind=%d, memory_app=%d, symbol_hint=%s, mem_offset=%" PRId64
         ", is_reused=%d, has_tensor_info=%d",
         static_cast<int>(dst_addr_node.kind), static_cast<int>(dst_addr_node.memory_app),
         dst_addr_node.symbol_hint.c_str(), dst_addr_node.mem_offset,
         dst_addr_node.is_reused_from_upstream, dst_addr_node.tensor_info.has_value());

  GE_ASSERT_SUCCESS(CalcArgSizes(context));

  dst_max_ = memcpy_async.dst_max();
  count_ = memcpy_async.count();
  kind_ = memcpy_async.kind();

  GE_ASSERT_SUCCESS(BuildOrderedArgs(context, src_addr_node, dst_addr_node));

  GE_ASSERT_TRUE(header_.stream_id < context.runtime->stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime->stream_num, header_.stream_id);
  GELOGI("Memcpy Addr Async Task Codegen: op[%s], dst max[%" PRIu64 "], count[%" PRIu64
         "], kind[%u], stream id[%u].",
         context.op_desc->GetName().c_str(), dst_max_, count_, kind_, header_.stream_id);
  GELOGI("op_index %u, op_id %" PRId64, memcpy_async.op_index(), context.op_desc->GetId());
  return SUCCESS;
}

void MemcpyAddrAsyncTaskCodeBuilder::ResolveInternalIndex(TaskSemanticContributeContext &context) {
  auto it = context.op_index_to_count_map->find(header_.op_index);
  if (it == context.op_index_to_count_map->end()) {
    internal_index_ = 0;
    (*context.op_index_to_count_map)[header_.op_index] = 1;
  } else {
    internal_index_ = it->second;
    ++(*context.op_index_to_count_map)[header_.op_index];
  }
}

Status MemcpyAddrAsyncTaskCodeBuilder::CalcArgSizes(const TaskSemanticContributeContext &context) {
  args_size_ = 0U;
  arg_sizes_.clear();
  for (const auto &arg_desc : arg_descs_) {
    size_t arg_size = 0U;
    GE_ASSERT_SUCCESS(ArgsFormatDesc::GetArgSize(context.op_desc, arg_desc, arg_size));
    args_size_ += arg_size;
    arg_sizes_.push_back(arg_size);
  }
  return SUCCESS;
}

Status MemcpyAddrAsyncTaskCodeBuilder::BuildOrderedArgs(TaskSemanticContributeContext &context,
                                                        const AddrSemantic &src_addr_node,
                                                        const AddrSemantic &dst_addr_node) {
  const uint64_t current_host_offset = *context.next_host_args_offset;
  align_offset_ = (current_host_offset + kAlignment - 1) / kAlignment * kAlignment - current_host_offset;

  // 首个IO地址的偏移量将被记录，其与align_offset之和作为后续地址刷新的总偏移
  // + ------------ + --------- + ------- + --- +
  // | align_offset | io_offset | src|dst | ... |
  // + ------------ + --------- + ------- + --- +
  // |<-  aligned_io_offset_  ->|
  bool io_encountered = false;
  size_t io_offset = 0;
  for (const auto &arg_desc : arg_descs_) {
    if ((arg_desc.addr_type == AddrType::INPUT_INSTANCE || arg_desc.addr_type == AddrType::OUTPUT_INSTANCE) &&
        !io_encountered) {
      GELOGI("align_offset: %zu, io_offset: %zu", align_offset_, io_offset);
      aligned_io_offset_ = align_offset_ + io_offset;
      io_encountered = true;
    }
    if (arg_desc.addr_type == AddrType::INPUT_INSTANCE) {
      AppendOrderedArgValue(src_addr_node, current_host_offset + align_offset_ + io_offset);
    } else if (arg_desc.addr_type == AddrType::OUTPUT_INSTANCE) {
      AppendOrderedArgValue(dst_addr_node, current_host_offset + align_offset_ + io_offset);
    }
    GE_ASSERT_SUCCESS(ArgsFormatDesc::GetArgSize(context.op_desc, arg_desc, io_offset));
  }

  entry_.table_index = *context.next_args_table_index;
  entry_.args_size = align_offset_ + io_offset;
  entry_.host_offset = *context.next_host_args_offset;
  args_table_entry_ = &entry_;
  ++(*context.next_args_table_index);
  *context.next_host_args_offset += Om2ModelUtils::ArgsSizeAlign8(entry_.args_size);
  return SUCCESS;
}


void MemcpyAddrAsyncTaskCodeBuilder::CollectIoAddrVars(std::vector<BodyItem> &items,
                                                       std::vector<Arg> &args_vars) {
  GELOGI("[OM2][CollectIoAddrVars] ordered_arg_values size=%zu", ordered_arg_values_.size());
  for (size_t i = 0; i < ordered_arg_values_.size(); ++i) {
    const auto &semantic = ordered_arg_values_[i];
    if (!semantic.tensor_info.has_value()) {
      GELOGE(FAILED, "[OM2] MemcpyAddrAsync tensor info is required for %s.",
              semantic.symbol_hint.c_str());
      return;
    }
    const auto &tensor_info = *semantic.tensor_info;
    const std::string shape_var_name = semantic.symbol_hint + "_shape";
    items.push_back(
        ast_.VarDecl("std::vector<int64_t>", shape_var_name, ast_.InitList(ConvertToArgs(tensor_info.shape_dims))));
    const auto device_addr = (semantic.kind == AddrValueKind::kConstTensor && semantic.const_index.has_value())
                                 ? Arg(constants_[static_cast<int64_t>(*semantic.const_index)])
                                 : Arg(GetAddr(total_dev_mem_ptr_, semantic.mem_offset));
    items.push_back(ast_.VarDecl("Om2Tensor", semantic.symbol_hint, ast_.Call("BuildOm2Tensor", {
        device_addr,
        ast_.ULong(tensor_info.size),
        tensor_info.data_type,
        tensor_info.format,
        ast_.Var("std::vector<int64_t>", shape_var_name)})));
    args_vars.emplace_back(ast_.Var("auto", semantic.symbol_hint));
  }
}

void MemcpyAddrAsyncTaskCodeBuilder::RenderCustomValueWriteback(std::vector<BodyItem> &items) {
  size_t host_offset = align_offset_;
  for (size_t i = 0; i < arg_descs_.size(); ++i) {
    if (arg_descs_[i].addr_type == AddrType::CUSTOM_VALUE) {
      const uint64_t value = *(PtrToPtr<uint8_t, uint64_t>(arg_descs_[i].reserved));
      auto host_base_expr = ast_.Call("ValueToPtr", {ast_.Call("PtrToValue",
          {args_table_.Attr("GetArgsInfo")(static_cast<int64_t>(entry_.table_index)).Arrow("host_addr")}) +
           ast_.UInt(host_offset)});
      if (arg_descs_[i].ir_idx == static_cast<int32_t>(ArgsFormatWidth::BIT32)) {
        auto target_ptr = ast_.ReinterpretCast("uint32_t *", host_base_expr);
        items.push_back(ast_.Assign(ast_.Deref(target_ptr), ast_.StaticCast("uint32_t", value)));
      } else {
        auto target_ptr = ast_.ReinterpretCast("uint64_t *", host_base_expr);
        items.push_back(ast_.Assign(ast_.Deref(target_ptr), ast_.UInt(value)));
      }
    }
    host_offset += arg_sizes_[i];
  }
}

Status MemcpyAddrAsyncTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto op_name = ast_.Var("const char_t *const", "op_name");
  auto src_addr = ast_.Var("void *", "src_addr");
  auto dst_max = ast_.Var("uint64_t", "dst_max");
  auto count = ast_.Var("uint64_t", "count");
  auto kind = ast_.Var("const rtMemcpyKind_t", "kind");
  auto stream = ast_.Var("aclrtStream &", "stream");
  auto qos_cfg = ast_.Var("const uint32_t", "qos_cfg");
  items.push_back(ast_.DefineFunction("KernelMemcpyAddrAsyncDistribute",
      {op_name, src_addr, dst_max, count, kind, stream, qos_cfg}, "aclError", {
          ChkRt(RtSetTaskTag(op_name)),
          ChkRt(ast_.Call("rtMemcpyAsyncPtr", {
              src_addr,
              dst_max,
              count,
              kind,
              stream,
              qos_cfg})),
          ast_.Return("ACL_SUCCESS"),
      }));
  return SUCCESS;
}

int64_t MemcpyAddrAsyncTaskCodeBuilder::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::MemcpyAsyncDef &memcpy_async = task_def.memcpy_async();
  return static_cast<int64_t>(memcpy_async.op_index());
}

OpDefBuildData MemcpyAddrAsyncTaskCodeBuilder::GetOpDefBuildData() const {
  OpDefBuildData data{};

  // Convert ordered_arg_values_ (IO addrs) to OpArgBuildData entries in ordered_args
  for (const auto &semantic : ordered_arg_values_) {
    OpArgBuildData arg;
    switch (semantic.kind) {
      case AddrValueKind::kInputInstance:
        arg.type = 0;
        break;
      case AddrValueKind::kOutputInstance:
        arg.type = 1;
        break;
      case AddrValueKind::kConstTensor:
        arg.type = 3;
        arg.ptr_idx = semantic.const_index.has_value() ? static_cast<uint32_t>(*semantic.const_index + 1) : 0U;
        break;
      default:
        arg.type = 13;
        break;
    }
    arg.ptr_idx = 0U;
    arg.offset = static_cast<uint64_t>(semantic.mem_offset);
    arg.is_session_scope = (semantic.memory_type == (kSessionScopeMemoryMask | RT_MEMORY_HBM));
    if (semantic.tensor_info.has_value()) {
      const auto &tensor_info = *semantic.tensor_info;
      arg.size = tensor_info.size;
      arg.data_type = tensor_info.data_type;
      arg.format = tensor_info.format;
      arg.shape_dims = tensor_info.shape_dims;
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
      arg.custom_value = *(PtrToPtr<uint8_t, uint64_t>(arg_descs_[i].reserved));
      arg.size = (arg_descs_[i].ir_idx == static_cast<int32_t>(ArgsFormatWidth::BIT32)) ? 4U : 8U;
      data.ordered_args.push_back(std::move(arg));
    }
    host_offset += arg_sizes_[i];
  }

  data.task_specific = MemcpyAddrTaskData{dst_max_, count_, kind_, static_cast<uint32_t>(align_offset_), static_cast<uint32_t>(args_size_), header_.stream_id, static_cast<uint32_t>(entry_.table_index), static_cast<uint32_t>(aligned_io_offset_), false};
  return data;
}

Status MemcpyAddrAsyncTaskCodeBuilder::RenderDispatchCase(std::vector<BodyItem> &items) {
  auto op = ast_.Var("const OpDef *", "op");
  auto ctx = ast_.Var("const DispatchOpContext &", "ctx");
  auto args_info = ast_.Var("ArgsInfo *", "args_info");
  const auto args_table_idx = op.Arrow("task_data").Attr("memcpy_addr").Attr("args_table_idx");
  items.push_back(ast_.VarDecl(args_info, ctx.Attr("args_table").Attr("GetArgsInfo")(args_table_idx)));
  const auto dev_addr = args_info.Arrow("dev_addr");
  const auto host_addr = args_info.Arrow("host_addr");
  const auto align_offset = Arg(op.Arrow("task_data").Attr("memcpy_addr").Attr("align_offset"));
  const auto dev_addr_off = ast_.Call("GET_ADDR", {dev_addr, align_offset});
  const auto host_addr_off = ast_.Call("GET_ADDR", {host_addr, align_offset});

  // -- Build IO addr vector at runtime (replaces CollectIoAddrVars + FlattenHostArgs) --
  auto iow_addr = ast_.Var("std::vector<uint64_t>", "iow_addr");
  items.emplace_back(ast_.VarDecl(iow_addr));
  items.emplace_back(ast_.For(
      ast_.VarDecl("uint32_t", "_i", ast_.UInt(0U)),
      ast_.Var("", "_i") < op.Arrow("num_args"),
      ast_.PostInc(ast_.Var("", "_i")),
      std::initializer_list<BodyItem>{
          ast_.If(Arg(op.Arrow("args")[ast_.Var("", "_i")].Attr("type") != ast_.UInt(13)),
              std::initializer_list<BodyItem>{
                  iow_addr.PushBack(ast_.ReinterpretCast("uint64_t",
                      ast_.Call("ResolveOpAddr",
                          {op.Arrow("args")[ast_.Var("", "_i")].Attr("ptr_idx"),
                           op.Arrow("args")[ast_.Var("", "_i")].Attr("offset"),
                           op.Arrow("args")[ast_.Var("", "_i")].Attr("is_session_scope"),
                           ctx.Attr("total_dev_mem_ptr"),
                           ctx.Attr("session_scope_mem_ptr"),
                           ctx.Attr("constants")})))})
      }));


  // -- KernelMemcpyAddrAsyncDistribute --
  items.push_back(ChkStatus(ast_.Call("KernelMemcpyAddrAsyncDistribute", {
      Arg(op.Arrow("op_name")),
      Arg(dev_addr_off),
      Arg(op.Arrow("task_data").Attr("memcpy_addr").Attr("dst_max")),
      Arg(op.Arrow("task_data").Attr("memcpy_addr").Attr("count")),
      Arg(ast_.StaticCast("rtMemcpyKind_t", op.Arrow("task_data").Attr("memcpy_addr").Attr("kind"))),
      Arg(ctx.Attr("stream_list")[op.Arrow("task_data").Attr("memcpy_addr").Attr("stream_id")]),
      Arg(ast_.UInt(0)),
  })));

  // -- D2H memcpy --
  items.push_back(ChkStatus(ast_.Call("aclrtMemcpy", {
      Arg(host_addr_off),
      Arg(op.Arrow("task_data").Attr("memcpy_addr").Attr("args_size")),
      Arg(dev_addr_off),
      Arg(op.Arrow("task_data").Attr("memcpy_addr").Attr("args_size")),
      "ACL_MEMCPY_DEVICE_TO_HOST",
  })));

  // -- MemcpyS: sync IO addrs to host args table (using table aligned_io_offset) --
  items.push_back(ChkStatus(MemcpyS(
      ast_.Call("ValueToPtr", {
          ast_.Call("PtrToValue", {
              ctx.Attr("args_table").Attr("GetArgsInfo")(args_table_idx).Arrow("host_addr")}) +
          op.Arrow("task_data").Attr("memcpy_addr").Attr("aligned_io_offset")}),
      ctx.Attr("args_table").Attr("GetArgsInfo")(args_table_idx).Arrow("size") -
          op.Arrow("task_data").Attr("memcpy_addr").Attr("aligned_io_offset"),
      iow_addr.Data(), iow_addr.Size() * ast_.Sizeof("uint64_t"))));

  // -- CustomValueWriteback: restore CUSTOM_VALUE entries in host args table --
  auto cv_off = ast_.Var("uint32_t", "_cv_off");
  items.emplace_back(ast_.VarDecl(cv_off, op.Arrow("task_data").Attr("memcpy_addr").Attr("align_offset")));
  items.emplace_back(ast_.For(
      ast_.VarDecl("uint32_t", "_j", ast_.UInt(0U)),
      ast_.Var("", "_j") < op.Arrow("num_args"),
      ast_.PostInc(ast_.Var("", "_j")),
      {
          ast_.If(Arg(op.Arrow("args")[ast_.Var("", "_j")].Attr("type") == ast_.UInt(13)),
              {
                  ast_.If(Arg(op.Arrow("args")[ast_.Var("", "_j")].Attr("size") == ast_.UInt(4U)),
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
              op.Arrow("args")[ast_.Var("", "_j")].Attr("size")),
      }));

  return SUCCESS;
}

Status MemcpyAddrAsyncTaskCodeBuilder::RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields, uint32_t dispatch_type) {
  TaskCodeBuilder::RenderOpDefTableFields(fields, dispatch_type);
  const auto data = std::get<MemcpyAddrTaskData>(GetOpDefBuildData().task_specific);
  fields.push_back({"task_data", ast_.InitListWithDesignators(
      {{"memcpy_addr", ast_.InitList({static_cast<int64_t>(data.dst_max), static_cast<int64_t>(data.count), data.kind, data.align_offset, data.args_size, data.stream_id, data.args_table_idx, data.aligned_io_offset, data.io_refresh})}})});
  return SUCCESS;
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_MEMCPY_ADDR_ASYNC, MemcpyAddrAsyncTaskCodeBuilder);
}  // namespace ge
