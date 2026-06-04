/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dsa_task_code_builder.h"

#include <cinttypes>

#include "common/om2/codegen/task_code_builder/task_code_builder_util.h"
#include "common/om2/codegen/task_code_builder_factory.h"
#include "common/om2/codegen/om2_model_utils.h"
#include "common/ge_common/ge_types.h"

namespace ge {
namespace {
constexpr uint32_t kMask32Bits = 0xFFFFFFFFU;
constexpr uint32_t kDsaKernelCredit = 100U;

// DSA input address layout indices
constexpr size_t kDSAInput1AddrIndex = 2U;
constexpr size_t kDSAInput2AddrIndex = 3U;

// DSA RtGeneralCtrl parameters
constexpr uint32_t kDSARtGeneralCtrlInputCnt = 4U;
constexpr uint32_t kDSARtGeneralCtrlSubType = 11U;
}

Status DSATaskCodeBuilder::InitSqe(const domi::DSATaskDef &dsa_task) {
  dsa_sqe_.sqe_type = static_cast<uint8_t>(dsa_task.sqe_type());
  dsa_sqe_.start = static_cast<uint8_t>(dsa_task.start());
  dsa_sqe_.distribution_type = static_cast<uint8_t>(dsa_task.distribution_type());
  dsa_sqe_.data_type = static_cast<uint8_t>(dsa_task.data_type());
  dsa_sqe_.alg_type = static_cast<uint8_t>(dsa_task.alg_type());
  dsa_sqe_.param_vld_bitmap = static_cast<uint8_t>(dsa_task.input_vld());
  dsa_sqe_.param_addr_val_bitmap = static_cast<uint8_t>(dsa_task.input_value_addr_flag());

  // Seed: could be address or immediate value
  dsa_sqe_.seed_is_addr = (dsa_task.seed_value_or_ptr() == kDSASetInputAddr);
  if (!dsa_sqe_.seed_is_addr) {
    const std::string &seed_bytes = dsa_task.args().seed_value_or_addr();
    if (seed_bytes.size() == sizeof(uint64_t)) {
      GE_ASSERT_EOK(memcpy_s(&dsa_sqe_.seed_value, sizeof(uint64_t), seed_bytes.c_str(), sizeof(uint64_t)));
    }
  }

  // Random count: could be address or immediate value
  dsa_sqe_.random_count_is_addr = (dsa_task.random_count_value_or_ptr() == kDSASetInputAddr);
  if (!dsa_sqe_.random_count_is_addr) {
    const std::string &count_bytes = dsa_task.args().random_count_value_or_addr();
    if (count_bytes.size() == sizeof(uint64_t)) {
      GE_ASSERT_EOK(memcpy_s(&dsa_sqe_.random_count_value, sizeof(uint64_t), count_bytes.c_str(), sizeof(uint64_t)));
    }
  }

  // Input1 for HBM workspace
  dsa_sqe_.input1_is_addr = (dsa_task.input1_value_or_ptr() == kDSASetInputAddr);
  if (!dsa_sqe_.input1_is_addr) {
    const std::string &input1_bytes = dsa_task.args().input1_value_or_addr();
    if (input1_bytes.size() == sizeof(uint64_t)) {
      GE_ASSERT_EOK(memcpy_s(&dsa_sqe_.input1_value, sizeof(uint64_t), input1_bytes.c_str(), sizeof(uint64_t)));
    }
  }

  // Input2 for HBM workspace
  dsa_sqe_.input2_is_addr = (dsa_task.input2_value_or_ptr() == kDSASetInputAddr);
  if (!dsa_sqe_.input2_is_addr) {
    const std::string &input2_bytes = dsa_task.args().input2_value_or_addr();
    if (input2_bytes.size() == sizeof(uint64_t)) {
      GE_ASSERT_EOK(memcpy_s(&dsa_sqe_.input2_value, sizeof(uint64_t), input2_bytes.c_str(), sizeof(uint64_t)));
    }
  }
  return SUCCESS;
}

Status DSATaskCodeBuilder::InitHbmArgsTable(TaskSemanticContributeContext &context) {
  const std::vector<int64_t> workspace_bytes = context.op_desc->GetWorkspaceBytes();
  GE_ASSERT_TRUE(!workspace_bytes.empty(), "[OM2][Check][Param] DSA op %s workspace bytes is empty",
                 header_.op_name.c_str());
  const size_t wks_count = workspace_addrs_.size();
  GE_ASSERT_TRUE((wks_count > 0U) && (workspace_bytes.size() >= wks_count),
                 "[OM2][Check][Param] DSA op %s workspace addr count %zu or bytes list size %zu invalid",
                 header_.op_name.c_str(), wks_count, workspace_bytes.size());

  const uint64_t dev_size = static_cast<uint64_t>(MemSizeAlign(
      static_cast<size_t>(workspace_bytes[wks_count - 1U]), static_cast<uint32_t>(sizeof(uint64_t))));
  const uint64_t io_size = sizeof(uint64_t) * (input_addrs_.size() + output_addrs_.size());
  hbm_args_len_ = dev_size + io_size;

  hbm_entry_.emplace();
  hbm_entry_->table_index = *context.next_args_table_index;
  hbm_entry_->args_size = static_cast<uint32_t>(hbm_args_len_);
  hbm_entry_->host_offset = *context.next_host_args_offset;
  args_table_entry_ = &(*hbm_entry_);
  ++(*context.next_args_table_index);
  *context.next_host_args_offset += Om2ModelUtils::ArgsSizeAlign8(hbm_entry_->args_size);

  for (auto &addr : input_addrs_) {
    if (addr.memory_app == MemoryAppType::kModelIo) {
      io_addr_refresh_records_.push_back(
          IoAddrRefreshRecord{static_cast<uint64_t>(addr.compile_state_io_addr_offset),
                              hbm_entry_->host_offset});
    }
  }
  for (auto &addr : output_addrs_) {
    if (addr.memory_app == MemoryAppType::kModelIo) {
      io_addr_refresh_records_.push_back(
          IoAddrRefreshRecord{static_cast<uint64_t>(addr.compile_state_io_addr_offset),
                              hbm_entry_->host_offset});
    }
  }
  return SUCCESS;
}

Status DSATaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  task_type_ = context.task_type;
  GE_ASSERT_NOTNULL(context.runtime);
  GE_ASSERT_NOTNULL(context.op_desc);

  const domi::DSATaskDef &dsa_task = context.task_def.dsa_task();

  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveInputAddrs(context, input_addrs_));
  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveOutputAddrs(context, false, output_addrs_));
  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveWorkspaceAddrs(context, workspace_addrs_));

  GE_ASSERT_TRUE(output_addrs_.size() == kDSAOutputAddrSize,
                 "[OM2][Check][Param] DSA op %s output addr size %zu != %zu",
                 header_.op_name.c_str(), output_addrs_.size(), kDSAOutputAddrSize);
  GE_ASSERT_TRUE(input_addrs_.size() >= kDSAInputAddrSize,
                 "[OM2][Check][Param] DSA op %s input addr size %zu < %zu",
                 header_.op_name.c_str(), input_addrs_.size(), kDSAInputAddrSize);
  GE_ASSERT_TRUE(!workspace_addrs_.empty(), "[OM2][Check][Param] DSA op %s has no workspace addrs",
                 header_.op_name.c_str());

  GE_ASSERT_SUCCESS(InitSqe(dsa_task));
  GE_ASSERT_SUCCESS(InitHbmArgsTable(context));

  GE_ASSERT_TRUE(header_.stream_id < context.runtime->stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime->stream_num, header_.stream_id);
  GELOGI("DSA Task Codegen: op[%s], sqe_type[%u], stream_id[%u].",
         header_.op_name.c_str(), dsa_sqe_.sqe_type, header_.stream_id);
  return SUCCESS;
}

void DSATaskCodeBuilder::RenderAddrLowHigh(const ExprRef &sqe_attr_low, const ExprRef &sqe_attr_high,
                                           const std::string &addr_expr, std::vector<BodyItem> &items) const {
  items.push_back(ast_.Assign(sqe_attr_low,
      ast_.StaticCast("uint32_t",
          ast_.ReinterpretCast("uintptr_t", addr_expr) & ast_.UInt(kMask32Bits))));
  items.push_back(ast_.Assign(sqe_attr_high,
      ast_.StaticCast("uint32_t",
          ast_.ReinterpretCast("uintptr_t", addr_expr) >> k32Bits)));
}

void DSATaskCodeBuilder::RenderSqeAddrFields(const VarRef &sqe_var, std::vector<BodyItem> &items) {
  // 1. dsaCfgResultAddr = output_addrs_[0]
  RenderAddrLowHigh(sqe_var.Attr("dsaCfgResultAddrLow"), sqe_var.Attr("dsaCfgResultAddrHigh"),
                    "ValueToPtr(" + output_addrs_[0U].symbol_hint + ".device_address)", items);

  // 2. dsaCfgStateAddr
  std::string state_addr;
  if (workspace_addrs_.size() == kDSAWorkspaceAddrSize) {
    state_addr = workspace_addrs_[0U].symbol_hint;
  } else {
    state_addr = "ValueToPtr(" + input_addrs_[input_addrs_.size() - 1U].symbol_hint + ".device_address)";
  }
  RenderAddrLowHigh(sqe_var.Attr("dsaCfgStateAddrLow"), sqe_var.Attr("dsaCfgStateAddrHigh"),
                    state_addr, items);

  // 3. dsaCfgParamAddr
  auto param_addr_var = ast_.Var("uint64_t", "op" + std::to_string(header_.op_index) + "_dsa_param_addr");
  items.push_back(ast_.VarDecl(param_addr_var,
      ast_.StaticCast("uint64_t",
          ast_.ReinterpretCast("uintptr_t",
              args_table_.Attr("GetArgsInfo")(static_cast<int64_t>(hbm_entry_->table_index)).Arrow("dev_addr")))));
  items.push_back(ast_.Assign(sqe_var.Attr("dsaCfgParamAddrLow"),
      ast_.StaticCast("uint32_t", param_addr_var & ast_.UInt(kMask32Bits))));
  items.push_back(ast_.Assign(sqe_var.Attr("dsaCfgParamAddrHigh"),
      ast_.StaticCast("uint32_t", param_addr_var >> k32Bits)));
}

void DSATaskCodeBuilder::RenderSqeVarFields(const VarRef &sqe_var, std::vector<BodyItem> &items) {
  // 4. dsaCfgSeed
  auto seed_var = ast_.Var("uint64_t", "op" + std::to_string(header_.op_index) + "_dsa_seed");
  if (dsa_sqe_.seed_is_addr) {
    items.push_back(ast_.VarDecl(seed_var, ast_.Var("auto", input_addrs_[1U].symbol_hint).Attr("device_address")));
  } else {
    items.push_back(ast_.VarDecl(seed_var, ast_.UInt(dsa_sqe_.seed_value)));
  }
  items.push_back(ast_.Assign(sqe_var.Attr("dsaCfgSeedLow"),
      ast_.StaticCast("uint32_t", seed_var & ast_.UInt(kMask32Bits))));
  items.push_back(ast_.Assign(sqe_var.Attr("dsaCfgSeedHigh"),
      ast_.StaticCast("uint32_t", seed_var >> k32Bits)));

  // 5. dsaCfgNumber
  auto count_var = ast_.Var("uint64_t", "op" + std::to_string(header_.op_index) + "_dsa_count");
  if (dsa_sqe_.random_count_is_addr) {
    items.push_back(ast_.VarDecl(count_var, ast_.Var("auto", input_addrs_[0U].symbol_hint).Attr("device_address")));
  } else {
    items.push_back(ast_.VarDecl(count_var, ast_.UInt(dsa_sqe_.random_count_value)));
  }
  items.push_back(ast_.Assign(sqe_var.Attr("dsaCfgNumberLow"),
      ast_.StaticCast("uint32_t", count_var & ast_.UInt(kMask32Bits))));
  items.push_back(ast_.Assign(sqe_var.Attr("dsaCfgNumberHigh"),
      ast_.StaticCast("uint32_t", count_var >> k32Bits)));
}

void DSATaskCodeBuilder::BuildIoArgsVars(std::vector<Arg> &io_args_vars, std::vector<BodyItem> &items) {
  // input1/input2
  if (dsa_sqe_.input1_is_addr) {
    io_args_vars.emplace_back(input_addrs_[kDSAInput1AddrIndex].symbol_hint);
    if ((input_addrs_.size() == kDSAStateInputAddrSize) ||
        ((input_addrs_.size() == kDSAArgsInputAddrSize) && (workspace_addrs_.size() == kDSAWorkspaceAddrSize))) {
      io_args_vars.emplace_back(input_addrs_[kDSAInput2AddrIndex].symbol_hint);
    }
  } else {
    auto input1_var = ast_.Var("uint64_t", "op" + std::to_string(header_.op_index) + "_dsa_input1");
    items.push_back(ast_.VarDecl(input1_var, ast_.UInt(dsa_sqe_.input1_value)));
    io_args_vars.emplace_back(input1_var);
    auto input2_var = ast_.Var("uint64_t", "op" + std::to_string(header_.op_index) + "_dsa_input2");
    if ((input_addrs_.size() == kDSAStateInputAddrSize) ||
        ((input_addrs_.size() == kDSAArgsInputAddrSize) && (workspace_addrs_.size() == kDSAWorkspaceAddrSize))) {
      items.push_back(ast_.VarDecl(input2_var, ast_.UInt(dsa_sqe_.input2_value)));
    } else {
      items.push_back(ast_.VarDecl(input2_var, ast_.UInt(0U)));
    }
    io_args_vars.emplace_back(input2_var);
  }
  // input/output addrs
  for (auto &addr : input_addrs_) {
    io_args_vars.emplace_back(addr.symbol_hint);
  }
  for (auto &addr : output_addrs_) {
    io_args_vars.emplace_back(addr.symbol_hint);
  }
}

void DSATaskCodeBuilder::RenderHbmArgsCopy(const VarRef &sqe_var, std::vector<BodyItem> &items) {
  std::vector<Arg> io_args_vars;
  BuildIoArgsVars(io_args_vars, items);

  auto ioaddr_var = ast_.Var("std::vector<uint64_t>",
                              "op" + std::to_string(header_.op_index) + "_dsa_iow_addr");
  items.emplace_back(ast_.VarDecl(ioaddr_var, FlattenHostArgs(io_args_vars)));

  items.push_back(ChkStatus(MemcpyS(
      args_table_.Attr("GetArgsInfo")(static_cast<int64_t>(hbm_entry_->table_index)).Arrow("host_addr"),
      args_table_.Attr("GetArgsInfo")(static_cast<int64_t>(hbm_entry_->table_index)).Arrow("size"),
      ioaddr_var.Data(), ioaddr_var.Size() * ast_.Sizeof("uint64_t"))));

  items.push_back(ChkStatus(AclrtMemcpy(
      args_table_.Attr("GetArgsInfo")(static_cast<int64_t>(hbm_entry_->table_index)).Arrow("dev_addr"),
      hbm_entry_->args_size,
      ioaddr_var.Data(), ioaddr_var.Size() * ast_.Sizeof("uint64_t"),
      "ACL_MEMCPY_HOST_TO_DEVICE")));

  items.push_back(ChkRt(RtSetTaskTag(ast_.Str(header_.op_name))));

  // 根据GetIsDataDump结果设置dump flag: true -> 2, false -> 0
  const std::string var_prefix = "op" + std::to_string(header_.op_index) + "_dsa_";
  auto is_data_dump_var = ast_.Var("const uint8_t", var_prefix + "is_data_dump");
  items.emplace_back(ast_.VarDecl(is_data_dump_var,
      ast_.Call("GetIsDataDump", {Arg::StringLiteral(header_.op_name), model_id_, instance_handle_})));
  auto dump_flag_var = ast_.Var("const uint32_t", var_prefix + "dump_flag");
  items.emplace_back(ast_.VarDecl(dump_flag_var,
      is_data_dump_var * ast_.UInt(2U)));

  items.push_back(ChkStatus(ast_.Call("KernelDsaTaskDistribute", {
      sqe_var.Ref().Addr(),
      ast_.StaticCast("uint32_t", ast_.Sizeof("rtStarsDsaSqe_t")),
      stream_list_[static_cast<int>(header_.stream_id)],
      dump_flag_var})));
  (void)TaskCodeBuilderUtil::AppendReportLaunchedTaskCall(
      ast_, items, "op" + std::to_string(header_.op_index) + "_dsa", header_,
      hbm_entry_.has_value() ? &(*hbm_entry_) : nullptr, input_addrs_, output_addrs_, workspace_addrs_,
      ModelTaskType::MODEL_TASK_DSA, stream_list_[static_cast<int64_t>(header_.stream_id)], model_id_,
      instance_handle_, args_table_, false, true);
}


Status DSATaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto sqe = ast_.Var("const void *const", "sqe");
  auto sqe_len = ast_.Var("const uint32_t", "sqeLen");
  auto stream = ast_.Var("aclrtStream &", "stream");
  auto flag = ast_.Var("const uint32_t", "flag");

  auto inputs = ast_.Var("std::array<uintptr_t, 4>", "inputs");

  items.push_back(ast_.DefineFunction("KernelDsaTaskDistribute",
      {sqe, sqe_len, stream, flag}, "aclError", {
      ast_.VarDecl(inputs, ast_.InitList({
          ast_.ReinterpretCast("uintptr_t", sqe),
          ast_.StaticCast("uintptr_t", sqe_len),
          ast_.ReinterpretCast("uintptr_t", stream),
          ast_.StaticCast("uintptr_t", flag),
      })),
      ChkRt(RtGeneralCtrl(inputs[0].Addr(),
                           ast_.StaticCast("uint32_t", kDSARtGeneralCtrlInputCnt),
                           ast_.StaticCast("uint32_t", kDSARtGeneralCtrlSubType))),
      ast_.Return("ACL_SUCCESS"),
  }));
  return SUCCESS;
}

int64_t DSATaskCodeBuilder::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::DSATaskDef &dsa_task = task_def.dsa_task();
  return static_cast<int64_t>(dsa_task.op_index());
}

OpDefBuildData DSATaskCodeBuilder::GetOpDefBuildData() const {
  OpDefBuildData data{};
  // The flat ordered_args order matches BuildIoArgsVars:
  // [input1/immediate, input2/immediate, *input_addrs_, *output_addrs_, *workspace_addrs_]
  uint64_t current_args_offset = 0U;
  // input1 / input2 占位（内部处理，Report 跳过）
  const auto add_placeholder = [&]() {
    OpArgBuildData arg;
    arg.type = 7;
    arg.args_offset = current_args_offset;
    current_args_offset += 8U;
    data.ordered_args.push_back(std::move(arg));
  };
  add_placeholder();
  add_placeholder();
  // input_addrs_ entries
  for (const auto &addr : input_addrs_) {
    OpArgBuildData arg;
    arg.type = addr.tensor_info.has_value() ? 0 : 13;
    arg.ptr_idx = 0U;
    arg.offset = static_cast<uint64_t>(addr.mem_offset);
    if (addr.tensor_info.has_value()) {
      arg.size = addr.tensor_info->size;
      arg.data_type = addr.tensor_info->data_type;
      arg.format = addr.tensor_info->format;
      arg.shape_dims = addr.tensor_info->shape_dims;
    }
    arg.is_session_scope = (addr.memory_type == (kSessionScopeMemoryMask | RT_MEMORY_HBM));
    arg.args_offset = current_args_offset;
    current_args_offset += 8U;
    data.ordered_args.push_back(std::move(arg));
  }
  // output_addrs_ entries
  for (const auto &addr : output_addrs_) {
    OpArgBuildData arg;
    arg.type = addr.tensor_info.has_value() ? 1 : 13;
    arg.ptr_idx = 0U;
    arg.offset = static_cast<uint64_t>(addr.mem_offset);
    if (addr.tensor_info.has_value()) {
      arg.size = addr.tensor_info->size;
      arg.data_type = addr.tensor_info->data_type;
      arg.format = addr.tensor_info->format;
      arg.shape_dims = addr.tensor_info->shape_dims;
    }
    arg.is_session_scope = (addr.memory_type == (kSessionScopeMemoryMask | RT_MEMORY_HBM));
    arg.args_offset = current_args_offset;
    current_args_offset += 8U;
    data.ordered_args.push_back(std::move(arg));
  }
  // workspace_addrs_ entries
  for (const auto &addr : workspace_addrs_) {
    OpArgBuildData arg;
    arg.type = 2;
    arg.ptr_idx = 0U;
    arg.offset = static_cast<uint64_t>(addr.mem_offset);
    arg.size = addr.byte_size;
    arg.is_session_scope = (addr.memory_type == (kSessionScopeMemoryMask | RT_MEMORY_HBM));
    arg.args_offset = current_args_offset;
    current_args_offset += 8U;
    data.ordered_args.push_back(std::move(arg));
  }
  const uint32_t num_inputs = static_cast<uint32_t>(input_addrs_.size());
  const uint32_t output_base = 2U + num_inputs;  // first output in flat list
  const uint32_t state_from_ws = (workspace_addrs_.size() == kDSAWorkspaceAddrSize) ? 1U : 0U;
  data.task_specific = DsaTaskData{dsa_sqe_.sqe_type, static_cast<uint32_t>(sizeof(rtStarsDsaSqe_t)),
                                    header_.stream_id, 0U,
                                    dsa_sqe_.start, dsa_sqe_.distribution_type, dsa_sqe_.data_type, dsa_sqe_.alg_type,
                                    dsa_sqe_.param_vld_bitmap, dsa_sqe_.param_addr_val_bitmap,
                                    dsa_sqe_.seed_value, dsa_sqe_.seed_is_addr,
                                    dsa_sqe_.random_count_value, dsa_sqe_.random_count_is_addr,
                                    dsa_sqe_.input1_value, dsa_sqe_.input1_is_addr,
                                    dsa_sqe_.input2_value, dsa_sqe_.input2_is_addr,
                                    static_cast<uint32_t>(hbm_entry_.has_value() ? hbm_entry_->table_index : 0U),
                                    static_cast<uint32_t>(hbm_entry_.has_value() ? hbm_entry_->args_size : 0U),
                                    /*idx_output=*/output_base,
                                    /*idx_state=*/state_from_ws ? 0U : (output_base - 1U),
                                    /*idx_seed=*/3U,            // input_addrs_[1] at index 3
                                    /*idx_count=*/2U,            // input_addrs_[0] at index 2
                                    /*idx_input1=*/kDSAInput1AddrIndex + 2U,  // input_addrs_[2] at index 4
                                    /*idx_input2=*/kDSAInput2AddrIndex + 2U,  // input_addrs_[3] at index 5
                                    state_from_ws != 0U,
                                    static_cast<uint32_t>(task_type_), {}};
  return data;
}

Status DSATaskCodeBuilder::RenderDispatchCase(std::vector<BodyItem> &items) {
  auto op = ast_.Var("const OpDef *", "op");
  auto ctx = ast_.Var("const DispatchOpContext &", "ctx");

  items.push_back(
      ast_.Comment("=== DSA op ==="));

  // --- 1. Declare SQE struct, zero-init ---
  auto sqe = ast_.Var("rtStarsDsaSqe_t", "sqe");
  items.push_back(ast_.VarDecl(sqe, ast_.InitList({})));

  // --- 2. SQE scalar fields ---
  auto d = op.Arrow("task_data").Attr("dsa");
  items.push_back(ast_.Assign(sqe.Attr("sqeHeader").Attr("type"), d.Attr("sqe_type")));
  items.push_back(ast_.Assign(sqe.Attr("start"), d.Attr("start")));
  items.push_back(ast_.Assign(sqe.Attr("functionType"), d.Attr("distribution_type")));
  items.push_back(ast_.Assign(sqe.Attr("dataType"), d.Attr("data_type")));
  items.push_back(ast_.Assign(sqe.Attr("algoType"), d.Attr("alg_type")));
  items.push_back(ast_.Assign(sqe.Attr("paramVldBitmap"), d.Attr("param_vld_bitmap")));
  items.push_back(ast_.Assign(sqe.Attr("paramAddrValBitmap"), d.Attr("param_addr_val_bitmap")));
  items.push_back(ast_.Assign(sqe.Attr("kernelCredit"), ast_.UInt(kDsaKernelCredit)));

  // --- 3. SQE address fields ---
  // Resolve op->args[i] via ResolveOpAddr
  auto argAddr = [&](uint32_t idx) -> Arg {
    return ast_.Call("ResolveOpAddr",
        {op.Arrow("args")[idx].Attr("ptr_idx"), op.Arrow("args")[idx].Attr("offset"),
         op.Arrow("args")[idx].Attr("is_session_scope"), ctx.Attr("total_dev_mem_ptr"),
         ctx.Attr("session_scope_mem_ptr"), ctx.Attr("constants")});
  };

  // Split a uintptr into (low32, high32) on SQE fields
  auto doSplit = [&](const char *var_name, Arg low_attr, Arg high_attr, Arg addr_expr) {
    items.push_back(ast_.VarDecl(ast_.Var("uintptr_t", var_name),
        ast_.ReinterpretCast("uintptr_t", std::move(addr_expr))));
    items.push_back(ast_.Assign(low_attr,
        ast_.StaticCast("uint32_t", ast_.Var("", var_name) & ast_.UInt(kMask32Bits))));
    items.push_back(ast_.Assign(high_attr,
        ast_.StaticCast("uint32_t", ast_.Var("", var_name) >> ast_.UInt(32U))));
  };

  // Resolve op->args[i] via ResolveOpAddr (runtime index)
  auto argAddrExpr = [&](Arg idx) -> Arg {
    return ast_.Call("ResolveOpAddr",
        {op.Arrow("args")[idx].Attr("ptr_idx"), op.Arrow("args")[idx].Attr("offset"),
         op.Arrow("args")[idx].Attr("is_session_scope"), ctx.Attr("total_dev_mem_ptr"),
         ctx.Attr("session_scope_mem_ptr"), ctx.Attr("constants")});
  };

  // dsaCfgResultAddr = output addr (from table idx_output)
  doSplit("_result_addr",
      sqe.Attr("dsaCfgResultAddrLow"), sqe.Attr("dsaCfgResultAddrHigh"),
      argAddrExpr(d.Attr("idx_output")));
  // dsaCfgStateAddr = workspace addr or last input (from table idx_state)
  doSplit("_state_addr",
      sqe.Attr("dsaCfgStateAddrLow"), sqe.Attr("dsaCfgStateAddrHigh"),
      argAddrExpr(d.Attr("idx_state")));
  // dsaCfgParamAddr = args table dev_addr
  {
    auto a = ast_.Var("ArgsInfo *", "ai");
    items.push_back(ast_.VarDecl(a,
        ctx.Attr("args_table").Attr("GetArgsInfo")(d.Attr("hbm_table_index"))));
    doSplit("_param_addr",
        sqe.Attr("dsaCfgParamAddrLow"), sqe.Attr("dsaCfgParamAddrHigh"), a.Arrow("dev_addr"));
  }
  // dsaCfgSeed
  {
    auto v = ast_.Var("uint64_t", "_seed");
    items.push_back(ast_.VarDecl(v, d.Attr("seed_value")));
    items.push_back(ast_.If(Arg(!d.Attr("seed_is_addr")),
        {ast_.Assign(v,
            ast_.ReinterpretCast("uint64_t", argAddr(3U)))}));
    doSplit("_seed_addr",
        sqe.Attr("dsaCfgSeedLow"), sqe.Attr("dsaCfgSeedHigh"), v);
  }
  // dsaCfgNumber
  {
    auto v = ast_.Var("uint64_t", "_cnt");
    items.push_back(ast_.VarDecl(v, d.Attr("random_count_value")));
    items.push_back(ast_.If(Arg(!d.Attr("random_count_is_addr")),
        {ast_.Assign(v,
            ast_.ReinterpretCast("uint64_t", argAddr(2U)))}));
    doSplit("_cnt_addr",
        sqe.Attr("dsaCfgNumberLow"), sqe.Attr("dsaCfgNumberHigh"), v);
  }

  // --- 4. HBM IO args copy ---
  // Build flat uint64 vector: [input1/immed, input2/immed, all_inputs, all_outputs]
  auto iov = ast_.Var("std::vector<uint64_t>", "iov");
  items.push_back(ast_.VarDecl(iov));
  items.push_back(ast_.Call("", {iov.Attr("reserve")(op.Arrow("num_args"))}));

  // input1: immediate or addr (runtime branch from table)
  {
    auto v = ast_.Var("uint64_t", "_in1");
    items.push_back(ast_.VarDecl(v));
    items.push_back(ast_.If(Arg(d.Attr("input1_is_addr")),
        {ast_.Assign(v,
            ast_.ReinterpretCast("uint64_t", argAddrExpr(ast_.UInt(kDSAInput1AddrIndex + 2U))))},
        {ast_.Assign(v, d.Attr("input1_value"))}));
    items.push_back(ast_.Call("", {iov.Attr("push_back")(v)}));
  }
  // input2: immediate or addr (runtime branch from table)
  {
    auto v = ast_.Var("uint64_t", "_in2");
    items.push_back(ast_.VarDecl(v));
    items.push_back(ast_.If(Arg(d.Attr("input2_is_addr")),
        {ast_.Assign(v,
            ast_.ReinterpretCast("uint64_t", argAddrExpr(ast_.UInt(kDSAInput2AddrIndex + 2U))))},
        {ast_.Assign(v, d.Attr("input2_value"))}));
    items.push_back(ast_.Call("", {iov.Attr("push_back")(v)}));
  }
  // All remaining args (input_addrs[0..N-1], output_addrs[0..M-1])
  items.push_back(ast_.For(
      ast_.VarDecl("uint32_t", "_i", ast_.UInt(2U)),
      ast_.Var("", "_i") < op.Arrow("num_args"),
      ast_.PostInc(ast_.Var("", "_i")),
      {ast_.Call("", {iov.Attr("push_back")(
          ast_.ReinterpretCast("uint64_t",
              ast_.Call("ResolveOpAddr",
                  {op.Arrow("args")[ast_.Var("", "_i")].Attr("ptr_idx"),
                   op.Arrow("args")[ast_.Var("", "_i")].Attr("offset"),
                   op.Arrow("args")[ast_.Var("", "_i")].Attr("is_session_scope"),
                   ctx.Attr("total_dev_mem_ptr"), ctx.Attr("session_scope_mem_ptr"),
                   ctx.Attr("constants")})))})}
  ));
  // Host-to-device memcpy for IO args
  {
    auto a = ast_.Var("ArgsInfo *", "ai2");
    items.push_back(ast_.VarDecl(a,
        ctx.Attr("args_table").Attr("GetArgsInfo")(d.Attr("hbm_table_index"))));
    items.push_back(ChkStatus(ast_.Call("aclrtMemcpy",
        {a.Arrow("host_addr"), a.Arrow("size"),
         iov.Data(), iov.Size() * ast_.Sizeof("uint64_t"),
         "ACL_MEMCPY_HOST_TO_DEVICE"})));
  }

  // --- 5. RT tag ---
  items.push_back(ChkRt(ast_.Call("RtSetTaskTag", {op.Arrow("op_name")})));

  // --- 6. Dump flag ---
  auto dd = ast_.Var("uint8_t", "dd");
  items.push_back(ast_.VarDecl(dd,
      ast_.Call("GetIsDataDump",
          {op.Arrow("op_name"), ctx.Attr("model_id"), ctx.Attr("instance_handle")})));
  auto df = ast_.Var("const uint32_t", "df");
  items.push_back(ast_.VarDecl(df, ast_.StaticCast("uint32_t", dd) * ast_.UInt(2U)));

  // --- 7. KernelDsaTaskDistribute with 4 args ---
  items.push_back(ChkStatus(ast_.Call("KernelDsaTaskDistribute",
      {sqe.Addr(),
       ast_.StaticCast("uint32_t", ast_.Sizeof("rtStarsDsaSqe_t")),
       ctx.Attr("stream_list")[d.Attr("stream_id")],
       df})));

  // -- 构造 IO Report 信息 --
  auto dsa_io_tensors = ast_.Var("std::vector<Om2Tensor>", "dsa_io_tensors");
  items.push_back(ast_.VarDecl(dsa_io_tensors));
  items.push_back(ast_.Call("", {dsa_io_tensors.Attr("reserve")(op.Arrow("num_args"))}));
  auto dsa_report_inputs = ast_.Var("std::vector<Om2TaskIoEntry>", "dsa_report_inputs");
  items.push_back(ast_.VarDecl(dsa_report_inputs));
  auto dsa_report_outputs = ast_.Var("std::vector<Om2TaskIoEntry>", "dsa_report_outputs");
  items.push_back(ast_.VarDecl(dsa_report_outputs));
  auto dsa_report_ws_addrs = ast_.Var("std::vector<uint64_t>", "dsa_report_ws_addrs");
  items.push_back(ast_.VarDecl(dsa_report_ws_addrs));
  auto dsa_report_ws_sizes = ast_.Var("std::vector<uint64_t>", "dsa_report_ws_sizes");
  items.push_back(ast_.VarDecl(dsa_report_ws_sizes));

  items.push_back(ast_.For(
      ast_.VarDecl("uint32_t", "_i", ast_.UInt(0)),
      ast_.Var("", "_i") < op.Arrow("num_args"),
      ast_.PostInc(ast_.Var("", "_i")), {
          ast_.If(
              (op.Arrow("args")[ast_.Var("", "_i")].Attr("type") == ast_.UInt(0)) ||
              (op.Arrow("args")[ast_.Var("", "_i")].Attr("type") == ast_.UInt(1)),
              {
                  ast_.VarDecl(ast_.Var("Om2Tensor", "_t"), ast_.InitList({})),
                  ast_.Assign(ast_.Var("", "_t").Attr("device_address"),
                      ast_.ReinterpretCast("uint64_t",
                          ast_.Call("ResolveOpAddr",
                              {op.Arrow("args")[ast_.Var("", "_i")].Attr("ptr_idx"),
                               op.Arrow("args")[ast_.Var("", "_i")].Attr("offset"),
                               op.Arrow("args")[ast_.Var("", "_i")].Attr("is_session_scope"),
                               ctx.Attr("total_dev_mem_ptr"),
                               ctx.Attr("session_scope_mem_ptr"),
                               ctx.Attr("constants")}))),
                  ast_.Assign(ast_.Var("", "_t").Attr("size"), op.Arrow("args")[ast_.Var("", "_i")].Attr("size")),
                  ast_.Assign(ast_.Var("", "_t").Attr("data_type"), op.Arrow("args")[ast_.Var("", "_i")].Attr("data_type")),
                  ast_.Assign(ast_.Var("", "_t").Attr("format"), op.Arrow("args")[ast_.Var("", "_i")].Attr("format")),
                  ast_.Assign(ast_.Var("", "_t").Attr("shape_dims"), op.Arrow("args")[ast_.Var("", "_i")].Attr("shape")),
                  ast_.Assign(ast_.Var("", "_t").Attr("shape_dims_num"), op.Arrow("args")[ast_.Var("", "_i")].Attr("num_shape_dims")),
                  dsa_io_tensors.PushBack(ast_.Var("", "_t")),
                  ast_.VarDecl(ast_.Var("Om2TaskIoEntry", "_entry"), ast_.InitList({
                      dsa_io_tensors.Attr("back").Addr(),
                      op.Arrow("args")[ast_.Var("", "_i")].Attr("args_offset")})),
                  ast_.If(
                      op.Arrow("args")[ast_.Var("", "_i")].Attr("type") == ast_.UInt(0),
                      {dsa_report_inputs.PushBack(ast_.Var("", "_entry"))},
                      {dsa_report_outputs.PushBack(ast_.Var("", "_entry"))})
              },
              {ast_.If(
                  op.Arrow("args")[ast_.Var("", "_i")].Attr("type") == ast_.UInt(2),
                  {
                      ast_.VarDecl(ast_.Var("void *", "_ws_addr"),
                          ast_.Call("ResolveOpAddr",
                              {op.Arrow("args")[ast_.Var("", "_i")].Attr("ptr_idx"),
                               op.Arrow("args")[ast_.Var("", "_i")].Attr("offset"),
                               op.Arrow("args")[ast_.Var("", "_i")].Attr("is_session_scope"),
                               ctx.Attr("total_dev_mem_ptr"),
                               ctx.Attr("session_scope_mem_ptr"),
                               ctx.Attr("constants")})),
                      dsa_report_ws_addrs.PushBack(
                          ast_.ReinterpretCast("uint64_t", ast_.Var("", "_ws_addr"))),
                      dsa_report_ws_sizes.PushBack(
                          op.Arrow("args")[ast_.Var("", "_i")].Attr("size")),
                  })}
          ),
      }));

  // -- Report with is_raw_address=1 --
  auto dsa_report_inputs_ptr = ast_.Var("const Om2TaskIoEntry *", "dsa_report_inputs_ptr");
  items.push_back(ast_.VarDecl(dsa_report_inputs_ptr, Arg(nullptr)));
  items.push_back(ast_.If(!dsa_report_inputs.Empty(),
      {ast_.Assign(dsa_report_inputs_ptr, dsa_report_inputs.Data())}));
  auto dsa_report_outputs_ptr = ast_.Var("const Om2TaskIoEntry *", "dsa_report_outputs_ptr");
  items.push_back(ast_.VarDecl(dsa_report_outputs_ptr, Arg(nullptr)));
  items.push_back(ast_.If(!dsa_report_outputs.Empty(),
      {ast_.Assign(dsa_report_outputs_ptr, dsa_report_outputs.Data())}));
  auto dsa_report_ws_addrs_ptr = ast_.Var("const uint64_t *", "dsa_report_ws_addrs_ptr");
  items.push_back(ast_.VarDecl(dsa_report_ws_addrs_ptr, Arg(nullptr)));
  items.push_back(ast_.If(!dsa_report_ws_addrs.Empty(),
      {ast_.Assign(dsa_report_ws_addrs_ptr, dsa_report_ws_addrs.Data())}));
  auto dsa_report_ws_sizes_ptr = ast_.Var("const uint64_t *", "dsa_report_ws_sizes_ptr");
  items.push_back(ast_.VarDecl(dsa_report_ws_sizes_ptr, Arg(nullptr)));
  items.push_back(ast_.If(!dsa_report_ws_sizes.Empty(),
      {ast_.Assign(dsa_report_ws_sizes_ptr, dsa_report_ws_sizes.Data())}));

  {
    auto hbm_ai = ast_.Var("ArgsInfo *", "hbm_ai");
    items.push_back(ast_.VarDecl(hbm_ai,
        ctx.Attr("args_table").Attr("GetArgsInfo")(d.Attr("hbm_table_index"))));
    items.push_back(ChkStatus(ast_.Call("ReportLaunchedOm2Task", {
        op.Attr("op_name"),
        op.Attr("op_type"),
        op.Attr("op_desc_id"),
        ast_.ReinterpretCast("uintptr_t", hbm_ai.Arrow("dev_addr")),
        hbm_ai.Arrow("size"),
        dsa_report_inputs_ptr,
        ast_.StaticCast("uint64_t", dsa_report_inputs.Size()),
        dsa_report_outputs_ptr,
        ast_.StaticCast("uint32_t", dsa_report_outputs.Size()),
        dsa_report_ws_addrs_ptr,
        dsa_report_ws_sizes_ptr,
        ast_.StaticCast("uint32_t", dsa_report_ws_sizes.Size()),
        d.Attr("task_type"),
        ctx.Attr("stream_list")[d.Attr("stream_id")],
        ctx.Attr("model_id"),
        ctx.Attr("instance_handle"),
        ast_.UInt(1U)})));  // is_raw_address = true
  }

  return SUCCESS;
}

Status DSATaskCodeBuilder::RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields, uint32_t dispatch_type) {
  TaskCodeBuilder::RenderOpDefTableFields(fields, dispatch_type);
  const auto data = std::get<DsaTaskData>(GetOpDefBuildData().task_specific);
  fields.push_back({"task_data", ast_.InitListWithDesignators(
      {{"dsa", ast_.InitList({data.sqe_type, data.sqe_size, data.stream_id, data.dump_flag,
                               data.start, data.distribution_type, data.data_type, data.alg_type,
                               data.param_vld_bitmap, data.param_addr_val_bitmap,
                               static_cast<int64_t>(data.seed_value), static_cast<int64_t>(data.seed_is_addr),
                               static_cast<int64_t>(data.random_count_value), static_cast<int64_t>(data.random_count_is_addr),
                               static_cast<int64_t>(data.input1_value), static_cast<int64_t>(data.input1_is_addr),
                               static_cast<int64_t>(data.input2_value), static_cast<int64_t>(data.input2_is_addr),
                               data.hbm_table_index, data.hbm_args_size,
                               data.idx_output, data.idx_state,
                               data.idx_seed, data.idx_count,
                               data.idx_input1, data.idx_input2,
                               static_cast<int64_t>(data.state_from_workspace),
                               static_cast<int64_t>(data.task_type)})}})});
  return SUCCESS;
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_DSA, DSATaskCodeBuilder);
}  // namespace ge
