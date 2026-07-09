/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/load/model_manager/task_info/ge/custom_task_info.h"

#include <cinttypes>
#include <limits>
#include <set>

#include "acl/acl_rt.h"
#include "common/checker.h"
#include "common/ge_common/ge_types.h"
#include "common/kernel_handles_manager/kernel_handle_utils.h"
#include "common/tbe_handle_store/tbe_handle_store.h"
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "exe_graph/runtime/update_args_context.h"
#include "framework/runtime/args_handler.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/debug/ge_util.h"
#include "graph/load/model_manager/model_manager.h"
#include "graph/load/model_manager/model_utils.h"
#include "graph/manager/graph_var_manager.h"
#include "graph/utils/args_format_desc_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/custom_op.h"
#include "graph/custom_op_registry.h"
#include "graph/load/model_manager/sink_only_allocator.h"
#include "graph/load/model_manager/task_info/ge/sink_op_args_handler.h"
#include "graph/manager/graph_var_manager.h"
#include "graph/utils/node_utils.h"

namespace ge {

namespace {
const ge::char_t *const kDumpOutput = "output";
const ge::char_t *const kDumpInput = "input";
constexpr size_t kCustomOpArgsReserved = 16UL;
constexpr size_t kCustomOpArgsFieldSize = sizeof(void *);
constexpr const char_t *kDefaultCustomKernelMagic = "RT_DEV_BINARY_MAGIC_ELF_AIVEC";

bool IsInputDescValid(const ge::GeTensorDesc &input_desc, size_t &invalid_index_num) {
  if (input_desc.IsValid() != ge::GRAPH_SUCCESS) {
    if (invalid_index_num < std::numeric_limits<size_t>::max()) {
      invalid_index_num++;
    }
    return false;
  }
  return true;
}

void GetStorageShape(const ge::GeTensorDesc &tensor_desc, gert::StorageShape &storage_shape) {
  const auto &storage_dims = tensor_desc.GetShape().GetDims();
  for (const auto &dim : storage_dims) {
    (void)storage_shape.MutableStorageShape().AppendDim(dim);
  }
  const auto &origin_dims = tensor_desc.GetOriginShape().GetDims();
  for (const auto &dim : origin_dims) {
    (void)storage_shape.MutableOriginShape().AppendDim(dim);
  }
}

// inputs layout is input tensors
std::vector<void *> GetHoldersRawPtr(const std::vector<std::unique_ptr<uint8_t[]>> &holders) {
  std::vector<void *> holderRawPtr;
  holderRawPtr.reserve(holders.size());
  for (const auto &holder : holders) {
    (void)holderRawPtr.emplace_back(holder.get());
  }
  return holderRawPtr;
}

Status GetCustomKernelBinaryMagic(const OpDescPtr &op_desc, int32_t &binary_magic) {
  GE_ASSERT_NOTNULL(op_desc);
  std::string magic_value;
  (void)AttrUtils::GetStr(op_desc, TVM_ATTR_NAME_MAGIC, magic_value);
  if (magic_value.empty()) {
    magic_value = kDefaultCustomKernelMagic;
    GELOGW("Custom op %s(%s) has no %s attr, use default magic %s.", op_desc->GetNamePtr(), op_desc->GetTypePtr(),
           TVM_ATTR_NAME_MAGIC.c_str(), magic_value.c_str());
  }

  if (magic_value == "RT_DEV_BINARY_MAGIC_ELF") {
    binary_magic = RT_DEV_BINARY_MAGIC_ELF;
    return SUCCESS;
  }
  if (magic_value == "RT_DEV_BINARY_MAGIC_ELF_AIVEC") {
    binary_magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    return SUCCESS;
  }
  if (magic_value == "RT_DEV_BINARY_MAGIC_ELF_AICUBE") {
    binary_magic = RT_DEV_BINARY_MAGIC_ELF_AICUBE;
    return SUCCESS;
  }

  GELOGE(PARAM_INVALID, "[CUSTOM OP] invalid %s attr %s for op %s(%s)", TVM_ATTR_NAME_MAGIC.c_str(),
         magic_value.c_str(), op_desc->GetNamePtr(), op_desc->GetTypePtr());
  return PARAM_INVALID;
}

std::string MakeCustomKernelBinName(const uint32_t model_id, const OpDescPtr &op_desc, const std::string &kernel_name) {
  return std::to_string(model_id) + "_" + op_desc->GetName() + "_" + kernel_name;
}
}  // namespace

void CustomTaskInfo::SetCustomDumpInfo(const DumpProperties &dump_properties, DumpOp &dump_op) const {
  std::vector<uintptr_t> input_addrs;
  std::vector<uintptr_t> output_addrs;
  input_addrs.reserve(input_data_addrs_.size());
  output_addrs.reserve(output_data_addrs_.size());
  for (const auto addr : input_data_addrs_) {
    input_addrs.emplace_back(static_cast<uintptr_t>(addr));
  }
  for (const auto addr : output_data_addrs_) {
    output_addrs.emplace_back(static_cast<uintptr_t>(addr));
  }

  dump_op.SetDumpInfo(dump_properties, op_desc_, input_addrs, output_addrs, stream_);
  if (davinci_model_->IsKnownNode()) {
    dump_op.SetLoopAddr(davinci_model_->GetGlobalStep(), 0U, 0U);
  } else {
    dump_op.SetLoopAddr(davinci_model_->GetGlobalStep(), davinci_model_->GetLoopPerIter(),
                        davinci_model_->GetLoopCond());
  }
  dump_op.SetDynamicModelInfo(davinci_model_->GetDumpModelName(), davinci_model_->GetOmName(),
                              davinci_model_->GetDumpModelId());
  dump_op.SetRootGraphName(davinci_model_->GetRootGraphName());
}

Status CustomTaskInfo::UpdateCustomDumpAddrs(const std::vector<uint64_t> &input_addrs_value,
                                             const std::vector<uint64_t> &output_addrs_value) {
  GE_CHECK_NOTNULL(davinci_model_);
  GE_CHECK_NOTNULL(op_desc_);
  if (!davinci_model_->OpNeedDump(op_desc_->GetName())) {
    return SUCCESS;
  }

  GELOGI("UpdateCustomDumpAddrs: op_name=%s, inputs=%zu, outputs=%zu", op_desc_->GetName().c_str(),
         input_addrs_value.size(), output_addrs_value.size());
  std::vector<uintptr_t> input_addrs;
  std::vector<uintptr_t> output_addrs;
  input_addrs.reserve(input_addrs_value.size());
  output_addrs.reserve(output_addrs_value.size());
  for (const auto addr : input_addrs_value) {
    input_addrs.emplace_back(static_cast<uintptr_t>(addr));
  }
  for (const auto addr : output_addrs_value) {
    output_addrs.emplace_back(static_cast<uintptr_t>(addr));
  }

  GE_CHK_STATUS_RET(input_custom_dump_.UpdateAddrs(input_addrs, {}), "[Update][CustomDumpAddrs] fail! op:%s",
                    op_desc_->GetName().c_str());
  GE_CHK_STATUS_RET(output_custom_dump_.UpdateAddrs({}, output_addrs), "[Update][CustomDumpAddrs] fail! op:%s",
                    op_desc_->GetName().c_str());
  return SUCCESS;
}

Status CustomTaskInfo::InsertDumpOp(const std::string &dump_mode) {
  GE_CHECK_NOTNULL(davinci_model_);
  GE_CHECK_NOTNULL(op_desc_);
  if (!davinci_model_->OpNeedDump(op_desc_->GetName())) {
    return SUCCESS;
  }

  GELOGI("Data Dump is on, dump custom op for node: %s, type: %s.", op_desc_->GetName().c_str(),
         op_desc_->GetType().c_str());
  auto custom_dump_properties = davinci_model_->GetDumpProperties();
  DumpOp *dump_op = nullptr;
  if (dump_mode == kDumpInput) {
    if (custom_dump_properties.GetDumpMode() == kDumpOutput) {
      return SUCCESS;
    }
    GELOGI("Insert input dump op for custom node: %s, type: %s.", op_desc_->GetName().c_str(),
           op_desc_->GetType().c_str());
    custom_dump_properties.ClearOpDebugFlag();
    custom_dump_properties.SetDumpMode(kDumpInput);
    dump_op = &input_custom_dump_;
  } else if (dump_mode == kDumpOutput) {
    if (custom_dump_properties.GetDumpMode() == kDumpInput) {
      return SUCCESS;
    }
    GELOGI("Insert output dump op for custom node: %s, type: %s.", op_desc_->GetName().c_str(),
           op_desc_->GetType().c_str());
    custom_dump_properties.ClearOpDebugFlag();
    custom_dump_properties.SetDumpMode(kDumpOutput);
    dump_op = &output_custom_dump_;
  } else {
    return SUCCESS;
  }

  SetCustomDumpInfo(custom_dump_properties, *dump_op);
  return dump_op->LaunchDumpOp(false, false);
}

Status CustomTaskInfo::ParseTaskRunParam(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                                         TaskRunParam &task_run_param) {
  GELOGI("CustomTaskInfo  ParseTaskRunParam start");
  const domi::KernelDef &kernel_def = task_def.kernel();
  domi::KernelContext context = kernel_def.context();

  GE_CHECK_NOTNULL(davinci_model);
  op_desc_ = davinci_model->GetOpByIndex(context.op_index());
  GE_CHECK_NOTNULL(op_desc_);

  const RuntimeParam &rts_param = davinci_model->GetRuntimeParam();
  input_data_addrs_ = ModelUtils::GetInputAddrsValue(rts_param, op_desc_, input_mem_types_);
  output_data_addrs_ = ModelUtils::GetOutputAddrsValue(rts_param, op_desc_, output_mem_types_);
  workspace_addrs_ = ModelUtils::GetWorkspaceDataAddrsValue(rts_param, op_desc_, workspace_mem_types_);

  AscendString op_type(op_desc_->GetType().c_str());
  const auto &custom_op_registry = davinci_model->GetCustomOpRegistry();
  GE_ASSERT_NOTNULL(custom_op_registry, "[CUSTOM OP] custom op registry is nullptr for op %s.",
                    op_desc_->GetName().c_str());
  args_refresh_strategy_ = custom_op_registry->GetArgsRefreshStrategy(op_type);
  is_args_refreshable_ = args_refresh_strategy_ != ArgsRefreshStrategy::kNone;

  if (args_refresh_strategy_ == ArgsRefreshStrategy::kAnnotatedArgs) {
    return ParseAnnotatedArgsTaskRunParam(kernel_def, context, task_run_param);
  }

  for (size_t i = 0UL; i < input_data_addrs_.size(); i++) {
    task_run_param.parsed_input_addrs.push_back({input_data_addrs_[i], input_mem_types_[i], is_args_refreshable_, {0}});
  }
  for (size_t i = 0UL; i < output_data_addrs_.size(); i++) {
    task_run_param.parsed_output_addrs.push_back(
        {output_data_addrs_[i], output_mem_types_[i], is_args_refreshable_, {0}});
  }
  for (size_t i = 0UL; i < workspace_addrs_.size(); i++) {
    task_run_param.parsed_workspace_addrs.push_back(
        {workspace_addrs_[i], workspace_mem_types_[i], is_args_refreshable_, {0}});
  }
  const auto io_count = input_data_addrs_.size() + output_data_addrs_.size();
  const auto args_size = (io_count + kCustomOpArgsReserved) * kCustomOpArgsFieldSize;
  task_run_param.args_descs.push_back({static_cast<int64_t>(args_size), args_placement_});
  GELOGI("Get args size[%zu] of op[%s], is known node[%d], task_type: %d, placement: %d.", args_size,
         op_desc_->GetName().c_str(), static_cast<int32_t>(davinci_model->IsFeatureBaseRefreshable()),
         static_cast<int32_t>(static_cast<ModelTaskType>(task_def.type())), args_placement_);
  return SUCCESS;
}

Status CustomTaskInfo::ParseAnnotatedArgsTaskRunParam(const domi::KernelDef &kernel_def,
                                                      const domi::KernelContext &context,
                                                      TaskRunParam &task_run_param) {
  args_data_from_taskdef_.clear();
  arg_descs_from_taskdef_.clear();
  args_size_from_taskdef_ = 0UL;
  kernel_name_.clear();
  block_dim_ = 1U;
  has_annotated_args_ = false;

  const auto &args_format_str = context.args_format();
  GE_ASSERT_TRUE(!args_format_str.empty(), "[CUSTOM OP] kAnnotatedArgs requires non-empty args_format for op %s",
                 op_desc_->GetNamePtr());
  GE_ASSERT_SUCCESS(ArgsFormatDescUtils::Parse(args_format_str, arg_descs_from_taskdef_));
  const size_t args_count = static_cast<size_t>(context.args_count());
  GE_ASSERT_TRUE(args_count == arg_descs_from_taskdef_.size(),
                 "[CUSTOM OP] kAnnotatedArgs args_count %zu does not match parsed arg_descs size %zu for op %s",
                 args_count, arg_descs_from_taskdef_.size(), op_desc_->GetNamePtr());
  const auto &kernel_args = kernel_def.args();
  const size_t args_size = static_cast<size_t>(kernel_def.args_size());
  GE_ASSERT_TRUE(kernel_args.size() == args_size,
                 "[CUSTOM OP] kAnnotatedArgs kernel.args().size() %zu does not match args_size %zu for op %s",
                 kernel_args.size(), args_size, op_desc_->GetNamePtr());
  GE_ASSERT_TRUE(args_count <= (std::numeric_limits<size_t>::max() / sizeof(uint64_t)),
                 "[CUSTOM OP] kAnnotatedArgs args_count %zu * sizeof(uint64_t) overflows for op %s", args_count,
                 op_desc_->GetNamePtr());
  GE_ASSERT_TRUE(args_size == args_count * sizeof(uint64_t),
                 "[CUSTOM OP] kAnnotatedArgs args_size %zu != args_count * sizeof(uint64_t) for op %s", args_size,
                 op_desc_->GetNamePtr());

  GE_ASSERT_TRUE(!kernel_def.kernel_name().empty(), "[CUSTOM OP] kAnnotatedArgs kernel_name is empty for op %s",
                 op_desc_->GetNamePtr());
  GE_ASSERT_TRUE(kernel_def.block_dim() > 0U, "[CUSTOM OP] kAnnotatedArgs block_dim is 0 for op %s",
                 op_desc_->GetNamePtr());

  args_size_from_taskdef_ = args_size;
  args_data_from_taskdef_.assign(kernel_args.begin(), kernel_args.end());
  kernel_name_ = kernel_def.kernel_name();
  block_dim_ = kernel_def.block_dim();
  has_annotated_args_ = true;

  std::set<std::pair<ge::AddrType, int32_t>> referenced_io;
  GE_ASSERT_SUCCESS(CollectAnnotatedReferencedIo(referenced_io));
  AppendAnnotatedArgsAddrs(referenced_io, task_run_param);
  task_run_param.args_descs.push_back(
      {static_cast<int64_t>(MemSizeAlign(args_size, sizeof(uintptr_t))), args_placement_});
  GELOGI("kAnnotatedArgs parsed args[%zu] of op[%s], placement: %d.", args_size, op_desc_->GetName().c_str(),
         args_placement_);
  return SUCCESS;
}

Status CustomTaskInfo::CollectAnnotatedReferencedIo(std::set<std::pair<ge::AddrType, int32_t>> &referenced_io) const {
  for (const auto &desc : arg_descs_from_taskdef_) {
    if (desc.addr_type == ge::AddrType::CUSTOM_VALUE) {
      continue;
    }
    GE_ASSERT_TRUE(desc.ir_idx >= 0, "[CUSTOM OP] kAnnotatedArgs ArgDesc ir_idx %d is invalid for op %s", desc.ir_idx,
                   op_desc_->GetNamePtr());
    const size_t index = static_cast<size_t>(desc.ir_idx);
    if (desc.addr_type == ge::AddrType::INPUT) {
      GE_ASSERT_TRUE(index < input_data_addrs_.size(),
                     "[CUSTOM OP] kAnnotatedArgs ArgDesc INPUT ir_idx %d out of range %zu for op %s", desc.ir_idx,
                     input_data_addrs_.size(), op_desc_->GetNamePtr());
      referenced_io.emplace(ge::AddrType::INPUT, desc.ir_idx);
    } else if (desc.addr_type == ge::AddrType::OUTPUT) {
      GE_ASSERT_TRUE(index < output_data_addrs_.size(),
                     "[CUSTOM OP] kAnnotatedArgs ArgDesc OUTPUT ir_idx %d out of range %zu for op %s", desc.ir_idx,
                     output_data_addrs_.size(), op_desc_->GetNamePtr());
      referenced_io.emplace(ge::AddrType::OUTPUT, desc.ir_idx);
    } else if (desc.addr_type == ge::AddrType::WORKSPACE) {
      GE_ASSERT_TRUE(index < workspace_addrs_.size(),
                     "[CUSTOM OP] kAnnotatedArgs ArgDesc WORKSPACE ir_idx %d out of range %zu for op %s", desc.ir_idx,
                     workspace_addrs_.size(), op_desc_->GetNamePtr());
      referenced_io.emplace(ge::AddrType::WORKSPACE, desc.ir_idx);
    } else {
      GELOGE(FAILED, "[CUSTOM OP] kAnnotatedArgs unsupported ArgDesc type %d for op %s",
             static_cast<int32_t>(desc.addr_type), op_desc_->GetNamePtr());
      return FAILED;
    }
  }
  return SUCCESS;
}

void CustomTaskInfo::AppendAnnotatedArgsAddrs(const std::set<std::pair<ge::AddrType, int32_t>> &referenced_io,
                                              TaskRunParam &task_run_param) const {
  for (size_t i = 0UL; i < input_data_addrs_.size(); i++) {
    const bool support_refresh = referenced_io.count({ge::AddrType::INPUT, static_cast<int32_t>(i)}) > 0U;
    AddrDesc addr_desc = {input_data_addrs_[i], input_mem_types_[i], support_refresh, {0}};
    addr_desc.participate_in_args_refresh = support_refresh;
    task_run_param.parsed_input_addrs.push_back(addr_desc);
  }
  for (size_t i = 0UL; i < output_data_addrs_.size(); i++) {
    const bool support_refresh = referenced_io.count({ge::AddrType::OUTPUT, static_cast<int32_t>(i)}) > 0U;
    AddrDesc addr_desc = {output_data_addrs_[i], output_mem_types_[i], support_refresh, {0}};
    addr_desc.participate_in_args_refresh = support_refresh;
    task_run_param.parsed_output_addrs.push_back(addr_desc);
  }
  for (size_t i = 0UL; i < workspace_addrs_.size(); i++) {
    const bool support_refresh = referenced_io.count({ge::AddrType::WORKSPACE, static_cast<int32_t>(i)}) > 0U;
    AddrDesc addr_desc = {workspace_addrs_[i], workspace_mem_types_[i], support_refresh, {0}};
    addr_desc.participate_in_args_refresh = support_refresh;
    task_run_param.parsed_workspace_addrs.push_back(addr_desc);
  }
}

Status CustomTaskInfo::Init(const domi::TaskDef &task_def, DavinciModel *const davinci_model, const PisToArgs &args,
                            const PisToPersistentWorkspace &persistent_workspace, const IowAddrs &iow_addrs) {
  GE_CHECK_NOTNULL(davinci_model);
  GE_CHECK_NOTNULL(op_desc_);
  GELOGI("CustomTaskInfo Init Start, op: %s", op_desc_->GetNamePtr());

  (void)persistent_workspace;
  davinci_model_ = davinci_model;
  GE_CHK_STATUS_RET_NOLOG(SetStream(task_def.stream_id(), davinci_model_->GetStreamList()));

  UpdateIoAndWorkspaceAddrs(iow_addrs);
  stream_id_ = task_def.stream_id();
  GE_ASSERT_TRUE((args[static_cast<size_t>(args_placement_)].dev_addr != 0U),
                 "[Check][Param] Op:%s, dev addr is nullptr.", op_desc_->GetName().c_str());
  auto mem_block_manager_allocator = davinci_model_->GetAllocator();
  sink_only_allocator_ = ComGraphMakeShared<gert::memory::SinkOnlyAllocator>();
  sink_only_allocator_->SetAllocator(mem_block_manager_allocator);

  GELOGI("CustomTaskInfo Init Success, node: %s, logic stream id: %u, stream: %p.", op_desc_->GetName().c_str(),
         task_def.stream_id(), stream_);
  return SUCCESS;
}

void CustomTaskInfo::UpdateIoAndWorkspaceAddrs(const IowAddrs &iow_addrs) {
  for (size_t i = 0UL; i < input_data_addrs_.size(); i++) {
    input_data_addrs_[i] =
        (iow_addrs.input_logic_addrs.empty()) ? input_data_addrs_[i] : iow_addrs.input_logic_addrs[i].logic_addr;
    input_mem_types_[i] =
        (iow_addrs.input_logic_addrs.empty()) ? input_mem_types_[i] : iow_addrs.input_logic_addrs[i].memory_type;
  }

  for (size_t i = 0UL; i < output_data_addrs_.size(); i++) {
    output_data_addrs_[i] =
        (iow_addrs.output_logic_addrs.empty()) ? output_data_addrs_[i] : iow_addrs.output_logic_addrs[i].logic_addr;
    output_mem_types_[i] =
        (iow_addrs.output_logic_addrs.empty()) ? output_mem_types_[i] : iow_addrs.output_logic_addrs[i].memory_type;
  }

  for (size_t i = 0UL; i < workspace_addrs_.size(); i++) {
    workspace_addrs_[i] =
        (iow_addrs.workspace_logic_addrs.empty()) ? workspace_addrs_[i] : iow_addrs.workspace_logic_addrs[i].logic_addr;
    workspace_mem_types_[i] = (iow_addrs.workspace_logic_addrs.empty())
                                  ? workspace_mem_types_[i]
                                  : iow_addrs.workspace_logic_addrs[i].memory_type;
  }
}
Status CustomTaskInfo::ConstructCustomKernelContextInputsOutputs(
    const ge::OpDescPtr &op_desc, std::vector<std::unique_ptr<uint8_t[]>> &inputs,
    std::vector<std::unique_ptr<uint8_t[]>> &outputs) const {
  size_t invalid_index_num = 0UL;
  for (size_t i = 0UL; i < op_desc->GetAllInputsSize(); i++) {
    if (!IsInputDescValid(op_desc->GetInputDesc(static_cast<uint32_t>(i)), invalid_index_num)) {
      GELOGD("input desc is not valid, skip add input[%zu] into context inputs.", i);
      continue;
    }
    gert::StorageShape storage_shape;
    auto input_desc = op_desc->MutableInputDesc(i);
    GE_ASSERT_NOTNULL(input_desc);
    GetStorageShape(*input_desc, storage_shape);
    // init tensor address, if cannot get const tensor input, set it to nullptr
    const size_t instance_index = i - invalid_index_num;
    GE_ASSERT_TRUE((input_data_addrs_.size() > instance_index),
                   "instance_index %zu is invalid, %zu - %zu, total input size %zu", instance_index, i,
                   invalid_index_num, input_data_addrs_.size());
    gert::TensorAddress address = ValueToPtr(input_data_addrs_[instance_index]);
    std::unique_ptr<uint8_t[]> tensor_holder = ge::ComGraphMakeUnique<uint8_t[]>(sizeof(gert::Tensor));
    GE_ASSERT_NOTNULL(tensor_holder, "Create context holder inputs failed.");
    new (tensor_holder.get()) gert::Tensor(storage_shape, {input_desc->GetOriginFormat(), input_desc->GetFormat(), {}},
                                           gert::kOnDeviceHbm, input_desc->GetDataType(), address);
    (void)inputs.emplace_back(std::move(tensor_holder));
  }
  for (size_t i = 0UL; i < op_desc->GetOutputsSize(); i++) {
    gert::StorageShape storage_shape;
    auto output_desc = op_desc->MutableOutputDesc(i);
    GE_ASSERT_NOTNULL(output_desc);
    GetStorageShape(*output_desc, storage_shape);
    GE_ASSERT_TRUE((output_data_addrs_.size() > i), "output index %zu is invalid, total output size %zu", i,
                   output_data_addrs_.size());
    gert::TensorAddress address = ValueToPtr(output_data_addrs_[i]);
    std::unique_ptr<uint8_t[]> tensor_holder = ge::ComGraphMakeUnique<uint8_t[]>(sizeof(gert::Tensor));
    GE_ASSERT_NOTNULL(tensor_holder, "Create context holder outputs failed.");
    new (tensor_holder.get())
        gert::Tensor(storage_shape, {output_desc->GetOriginFormat(), output_desc->GetFormat(), {}}, gert::kOnDeviceHbm,
                     output_desc->GetDataType(), address);
    (void)outputs.emplace_back(std::move(tensor_holder));
  }
  return SUCCESS;
}

Status CustomTaskInfo::Distribute() {
  GE_ASSERT_NOTNULL(op_desc_);
  GELOGI("CustomTaskInfo Distribute Start, op: %s", op_desc_->GetName().c_str());
  const TaskProfGuarder prof_guarder(this);

  AscendString op_type(op_desc_->GetType().c_str());
  GE_ASSERT_NOTNULL(davinci_model_);
  const auto &custom_op_registry = davinci_model_->GetCustomOpRegistry();
  GE_ASSERT_NOTNULL(custom_op_registry, "[CUSTOM OP] custom op registry is nullptr for op %s.",
                    op_desc_->GetName().c_str());
  BaseCustomOp *custom_op_ptr = custom_op_registry->CreateOrGetCustomOp(op_type);
  GE_ASSERT_NOTNULL(custom_op_ptr, "[CUSTOM OP] custom op %s is not found in registry.", op_desc_->GetType().c_str());

  args_update_op_ = dynamic_cast<ArgsUpdater *>(custom_op_ptr);
  if (args_update_op_ != nullptr) {
    GELOGI("ArgsUpdater operator detected: %s", op_desc_->GetName().c_str());
  }

  GE_ASSERT_SUCCESS(ConstructCustomKernelContextInputsOutputs(op_desc_, inputs_holder_, outputs_holder_));

  if (args_refresh_strategy_ == ArgsRefreshStrategy::kAnnotatedArgs) {
    return DistributeAnnotatedArgsFromTaskDef();
  }

  args_handler_ = ge::ComGraphMakeUnique<SinkOpArgsHandler>(this);
  GE_ASSERT_NOTNULL(args_handler_);
  std::vector<void *> additional_inputs = {sink_only_allocator_.get(), stream_};
  std::vector<void *> additional_outputs = {&ws_vec_, args_handler_.get()};

  eager_context_holder_ = gert::KernelRunContextBuilder()
                              .Inputs(GetHoldersRawPtr(inputs_holder_))
                              .Inputs(additional_inputs)
                              .Outputs(GetHoldersRawPtr(outputs_holder_))
                              .Outputs(additional_outputs)
                              .Build(op_desc_);
  auto eager_context = reinterpret_cast<gert::EagerOpExecutionContext *>(eager_context_holder_.context_);
  auto *eager_execute_op_ptr = dynamic_cast<ge::EagerExecuteOp *>(custom_op_ptr);
  if (eager_execute_op_ptr == nullptr) {
    GELOGW("%s is custom op but did not implement EagerExecuteOp", eager_context->GetNodeType());
    return ge::GRAPH_FAILED;
  }
  GE_CHK_STATUS_RET(InsertDumpOp(kDumpInput), "Insert custom input dump op failed, node: %s", op_desc_->GetNamePtr());
  GE_ASSERT_SUCCESS(eager_execute_op_ptr->Execute(eager_context));
  GE_CHK_STATUS_RET(InsertDumpOp(kDumpOutput), "Insert custom output dump op failed, node: %s", op_desc_->GetNamePtr());

  GE_ASSERT_SUCCESS(InitArgsIoAddrsUpdater());

  input_count_ = input_data_addrs_.size();
  output_count_ = output_data_addrs_.size();

  GELOGI("CustomTaskInfo Distribute Success, node: %s, stream_id: %u, stream: %p, task_id: %u",
         op_desc_->GetName().c_str(), stream_id_, stream_, task_id_);
  return SUCCESS;
}

Status CustomTaskInfo::DistributeAnnotatedArgsFromTaskDef() {
  GE_ASSERT_TRUE(has_annotated_args_, "Annotated args taskdef data is not parsed, op=%s", op_desc_->GetNamePtr());
  GE_ASSERT_TRUE(!args_data_from_taskdef_.empty(), "Annotated args bytes are empty, op=%s", op_desc_->GetNamePtr());
  GE_ASSERT_TRUE(args_data_from_taskdef_.size() == args_size_from_taskdef_,
                 "Annotated args bytes size %zu does not match args_size %zu, op=%s", args_data_from_taskdef_.size(),
                 args_size_from_taskdef_, op_desc_->GetNamePtr());
  GE_ASSERT_TRUE(args_size_from_taskdef_ <= std::numeric_limits<uint32_t>::max(),
                 "Annotated args size %zu exceeds uint32 max, op=%s", args_size_from_taskdef_, op_desc_->GetNamePtr());

  const auto *const dev_args =
      MallocReadOnlyDevArgsImpl(args_data_from_taskdef_.data(), args_size_from_taskdef_, arg_descs_from_taskdef_.data(),
                                arg_descs_from_taskdef_.size());
  GE_ASSERT_NOTNULL(dev_args, "Malloc annotated args failed, op=%s", op_desc_->GetNamePtr());
  GE_ASSERT_TRUE(dev_args->args_size <= std::numeric_limits<uint32_t>::max(),
                 "Annotated device args size %zu exceeds uint32 max, op=%s", dev_args->args_size,
                 op_desc_->GetNamePtr());

  const auto kernel_bin = davinci_model_->FindTbeKernelBin(kernel_name_);
  GE_ASSERT_NOTNULL(kernel_bin, "[CUSTOM OP] cannot find kernel bin %s for op %s(%s)", kernel_name_.c_str(),
                    op_desc_->GetNamePtr(), op_desc_->GetTypePtr());

  int32_t binary_magic = 0;
  GE_ASSERT_SUCCESS(GetCustomKernelBinaryMagic(op_desc_, binary_magic));
  AicoreRegisterInfo aicore_register_info;
  aicore_register_info.magic = binary_magic;
  aicore_register_info.kernel_bin = kernel_bin;
  aicore_register_info.kernel_bin_name = MakeCustomKernelBinName(davinci_model_->GetModelId(), op_desc_, kernel_name_);
  KernelRegisterInfo register_info = aicore_register_info;

  auto kernel_handles_manager = davinci_model_->GetKernelHandlesManager(KernelHandleType::kAicore);
  GE_ASSERT_NOTNULL(kernel_handles_manager);
  const auto bin_name = kernel_handles_manager->GenerateKey(register_info);
  auto bin_handle = kernel_handles_manager->GetOrRegisterKernel(register_info, bin_name);
  GE_ASSERT_NOTNULL(bin_handle);
  auto func_handle = KernelHandleUtils::GetFuncHandle(bin_handle, kernel_name_);
  GE_ASSERT_NOTNULL(func_handle);

  SetTaskTag(op_desc_->GetNamePtr());
  LaunchKernelParam launch_kernel_param;
  launch_kernel_param.args = dev_args->args_data;
  launch_kernel_param.args_size = static_cast<uint32_t>(dev_args->args_size);
  launch_kernel_param.block_dim = block_dim_;
  launch_kernel_param.stream = stream_;
  GE_ASSERT_SUCCESS(KernelHandleUtils::LaunchKernel(func_handle, launch_kernel_param));
  GE_ASSERT_RT_OK(aclrtGetThreadLastTaskId(&task_id_));
  int32_t rt_stream_id = 0;
  GE_ASSERT_RT_OK(aclrtStreamGetId(stream_, &rt_stream_id));
  stream_id_ = static_cast<uint32_t>(rt_stream_id);
  CacheLastTaskExtendInfoIfCollective(op_desc_->GetName(), op_desc_->GetType());
  input_count_ = input_data_addrs_.size();
  output_count_ = output_data_addrs_.size();
  GELOGI(
      "CustomTaskInfo distribute annotated args from TaskDef success, node: %s, kernel: %s, stream_id: %u, "
      "stream: %p, task_id: %u",
      op_desc_->GetName().c_str(), kernel_name_.c_str(), stream_id_, stream_, task_id_);
  return SUCCESS;
}

Status CustomTaskInfo::Release() {
  aclrtContext ctx = nullptr;
  GE_CHK_RT(aclrtGetCurrentContext(&ctx));
  args_update_op_ = nullptr;
  sink_only_allocator_.reset();
  return SUCCESS;
}

int64_t CustomTaskInfo::ParseOpIndex(const domi::TaskDef &task_def) const {
  const domi::KernelDef &kernel_def = task_def.kernel();
  domi::KernelContext context = kernel_def.context();
  return static_cast<int64_t>(context.op_index());
}

void CustomTaskInfo::PostProcess(const domi::TaskDef &task_def) {
  const domi::KernelDef &kernel_def = task_def.kernel();
  const domi::KernelContext &context = kernel_def.context();
  davinci_model_->SaveDfxInfo(context.op_index(), task_def, *this);
}

const gert::KernelArgs *CustomTaskInfo::MallocReadOnlyDevArgsImpl(void *host_args, size_t args_size) {
  GE_ASSERT_TRUE(host_args != nullptr && args_size != 0U && davinci_model_ != nullptr);

  if (is_args_refreshable_) {
    // 使用预留段分配，支持地址刷新
    ArgsAllocationResult result;
    GE_ASSERT_SUCCESS(davinci_model_->AllocateArgsBuffer(args_size, args_placement_, result));

    GE_ASSERT_EOK(memcpy_s(result.host_addr, args_size, host_args, args_size));

    gert::KernelArgs host_args_entry;
    host_args_entry.args_data = result.host_addr;
    host_args_entry.args_size = args_size;
    host_args_entry.placement = gert::Placement::kPlacementHost;
    kernel_args_host_deque_.push_back(host_args_entry);

    gert::KernelArgs device_args;
    device_args.args_data = reinterpret_cast<void *>(result.device_addr);
    device_args.args_size = args_size;
    device_args.placement = gert::Placement::kPlacementDevice;
    kernel_args_device_deque_.push_back(device_args);

    args_allocation_results_.push_back(result);

    GELOGI(
        "MallocReadOnlyDevArgsImpl: reserved path, task_id=%u, args_size=%zu, "
        "host_addr=%p, device_addr=0x%" PRIx64 ", is_from_reserved=%d, pool_index=%u",
        task_id_, args_size, result.host_addr, result.device_addr, result.is_from_reserved, result.extra_pool_index);

    return &kernel_args_device_deque_.back();
  }

  // 直接分配动态内存 + H2D 拷贝，当前 args_placement_ 仅支持 HBM
  void *device_ptr = davinci_model_->MallocDynamicMemory(args_size, RT_MEMORY_HBM);
  GE_ASSERT_NOTNULL(device_ptr);

  GE_ASSERT_RT_OK(aclrtMemcpy(device_ptr, args_size, host_args, args_size, ACL_MEMCPY_HOST_TO_DEVICE));

  gert::KernelArgs device_args;
  device_args.args_data = device_ptr;
  device_args.args_size = args_size;
  device_args.placement = gert::Placement::kPlacementDevice;
  kernel_args_device_deque_.push_back(device_args);

  GELOGI("MallocReadOnlyDevArgsImpl: dynamic path, task_id=%u, args_size=%zu, device_addr=%p", task_id_, args_size,
         device_ptr);

  return &kernel_args_device_deque_.back();
}

Status CustomTaskInfo::ResolveAnnotatedArgDesc(const ge::ArgDesc &arg_desc, uint64_t &logical_addr,
                                               ge::AddrType &addr_type) const {
  addr_type = arg_desc.addr_type;
  if (arg_desc.ir_idx < 0) {
    GELOGE(FAILED, "Annotated arg desc ir_idx is invalid, op=%s, type=%d, ir_idx=%d", op_desc_->GetNamePtr(),
           static_cast<int32_t>(arg_desc.addr_type), arg_desc.ir_idx);
    return FAILED;
  }

  const size_t index = static_cast<size_t>(arg_desc.ir_idx);
  if (arg_desc.addr_type == ge::AddrType::INPUT) {
    GE_ASSERT_TRUE(index < input_data_addrs_.size(), "Annotated args input index %zu out of range %zu", index,
                   input_data_addrs_.size());
    logical_addr = input_data_addrs_[index];
    return SUCCESS;
  }
  if (arg_desc.addr_type == ge::AddrType::OUTPUT) {
    GE_ASSERT_TRUE(index < output_data_addrs_.size(), "Annotated args output index %zu out of range %zu", index,
                   output_data_addrs_.size());
    logical_addr = output_data_addrs_[index];
    return SUCCESS;
  }
  if (arg_desc.addr_type == ge::AddrType::WORKSPACE) {
    GE_ASSERT_TRUE(index < workspace_addrs_.size(), "Annotated args workspace index %zu out of range %zu", index,
                   workspace_addrs_.size());
    logical_addr = workspace_addrs_[index];
    return SUCCESS;
  }

  GELOGE(FAILED, "Unsupported annotated arg desc type %d, op=%s", static_cast<int32_t>(arg_desc.addr_type),
         op_desc_->GetNamePtr());
  return FAILED;
}

Status CustomTaskInfo::ResolveAnnotatedLogicalAddr(uint64_t logical_addr, MemAllocationAndOffset &mem_allocation) {
  GE_CHECK_NOTNULL(davinci_model_);
  auto &logical_mem_allocations = davinci_model_->GetLogicalMemAllocation();
  GE_ASSERT_TRUE(!logical_mem_allocations.empty(), "Logical mem allocation is empty, op=%s", op_desc_->GetNamePtr());

  const size_t absolute_id = logical_mem_allocations.size() - 1U;
  size_t matched_id = absolute_id;
  bool matched = false;
  for (auto &allocation : logical_mem_allocations) {
    const uint64_t start = allocation.logical_addr;
    uint64_t end = 0U;
    GE_ASSERT_TRUE(!ge::AddOverflow(start, allocation.data_size, end),
                   "Annotated args logical allocation overflow, op=%s", op_desc_->GetNamePtr());
    if ((logical_addr >= start) && (logical_addr < end)) {
      allocation.hit_count++;
      matched_id = static_cast<size_t>(allocation.id);
      matched = true;
      break;
    }
  }

  if (!matched) {
    matched_id = absolute_id;
  }
  GE_ASSERT_TRUE(matched_id < logical_mem_allocations.size(),
                 "Annotated args allocation id %zu out of range %zu, op=%s", matched_id, logical_mem_allocations.size(),
                 op_desc_->GetNamePtr());
  const auto &matched_allocation = logical_mem_allocations[matched_id];
  GE_ASSERT_TRUE(logical_addr >= matched_allocation.logical_addr,
                 "Annotated args logical addr 0x%" PRIx64 " is smaller than allocation base 0x%" PRIx64 ", op=%s",
                 logical_addr, matched_allocation.logical_addr, op_desc_->GetNamePtr());
  mem_allocation.id = matched_id;
  mem_allocation.offset = logical_addr - matched_allocation.logical_addr;
  mem_allocation.type = matched_allocation.type;
  return SUCCESS;
}

Status CustomTaskInfo::BuildAnnotatedArgsRefreshRecord(void *host_args_addr, size_t host_args_size,
                                                       const ge::ArgDesc *arg_descs, size_t arg_desc_count,
                                                       AnnotatedArgsRefreshRecord &record) {
  GE_ASSERT_NOTNULL(host_args_addr);
  GE_ASSERT_NOTNULL(arg_descs);
  GE_ASSERT_TRUE(arg_desc_count <= (std::numeric_limits<size_t>::max() / sizeof(uint64_t)));
  GE_ASSERT_TRUE(arg_desc_count * sizeof(uint64_t) <= host_args_size);

  record.host_args_addr = host_args_addr;
  record.host_args_size = host_args_size;
  record.slots.reserve(arg_desc_count);
  for (size_t i = 0UL; i < arg_desc_count; ++i) {
    const auto &desc = arg_descs[i];
    if (desc.addr_type == ge::AddrType::CUSTOM_VALUE) {
      continue;
    }

    uint64_t logical_addr = 0UL;
    ge::AddrType addr_type = ge::AddrType::CUSTOM_VALUE;
    GE_ASSERT_SUCCESS(ResolveAnnotatedArgDesc(desc, logical_addr, addr_type));

    AnnotatedArgSlotRefreshInfo slot;
    slot.byte_offset = i * sizeof(uint64_t);
    slot.addr_type = addr_type;
    slot.ir_idx = desc.ir_idx;
    GE_ASSERT_SUCCESS(ResolveAnnotatedLogicalAddr(logical_addr, slot.mem_allocation));
    record.slots.emplace_back(std::move(slot));
  }

  if (record.slots.empty()) {
    GELOGI("Annotated args contains no refreshable address slot, op=%s", op_desc_->GetNamePtr());
  }
  return SUCCESS;
}

const gert::KernelArgs *CustomTaskInfo::MallocReadOnlyDevArgsImpl(void *host_args, size_t args_size,
                                                                  const ge::ArgDesc *arg_descs, size_t arg_desc_count) {
  const size_t old_host_size = kernel_args_host_deque_.size();
  const size_t old_device_size = kernel_args_device_deque_.size();
  const size_t old_allocation_size = args_allocation_results_.size();
  const size_t old_annotated_record_size = annotated_args_refresh_records_.size();

  const auto *dev_args = MallocReadOnlyDevArgsImpl(host_args, args_size);
  if (dev_args == nullptr) {
    return nullptr;
  }
  if (args_refresh_strategy_ != ArgsRefreshStrategy::kAnnotatedArgs) {
    return dev_args;
  }

  if (kernel_args_host_deque_.empty()) {
    GELOGE(FAILED, "Annotated args refresh requires host args entry, task_id=%u", task_id_);
    kernel_args_host_deque_.resize(old_host_size);
    kernel_args_device_deque_.resize(old_device_size);
    args_allocation_results_.resize(old_allocation_size);
    annotated_args_refresh_records_.resize(old_annotated_record_size);
    return nullptr;
  }

  AnnotatedArgsRefreshRecord record;
  if (BuildAnnotatedArgsRefreshRecord(kernel_args_host_deque_.back().args_data,
                                      kernel_args_host_deque_.back().args_size, arg_descs, arg_desc_count,
                                      record) != SUCCESS) {
    kernel_args_host_deque_.resize(old_host_size);
    kernel_args_device_deque_.resize(old_device_size);
    args_allocation_results_.resize(old_allocation_size);
    annotated_args_refresh_records_.resize(old_annotated_record_size);
    return nullptr;
  }
  annotated_args_refresh_records_.emplace_back(std::move(record));
  return dev_args;
}

const std::deque<gert::KernelArgs> &CustomTaskInfo::GetKernelArgsDeque(gert::Placement placement) const {
  if (placement == gert::Placement::kPlacementHost) {
    return kernel_args_host_deque_;
  } else {
    return kernel_args_device_deque_;
  }
}

Status CustomTaskInfo::GetAnnotatedArgsRefreshInfos(std::vector<AnnotatedArgsRefreshInfo> &infos) const {
  for (size_t record_index = 0UL; record_index < annotated_args_refresh_records_.size(); ++record_index) {
    const auto &record = annotated_args_refresh_records_[record_index];
    for (const auto &slot : record.slots) {
      AnnotatedArgsRefreshInfo info;
      info.args_record_index = record_index;
      info.refresh_info.id = static_cast<uint32_t>(slot.mem_allocation.id);
      info.refresh_info.offset = slot.mem_allocation.offset;
      info.refresh_info.io_index = slot.ir_idx < 0 ? 0UL : static_cast<uint64_t>(slot.ir_idx);
      info.refresh_info.args_offset = static_cast<uint64_t>(slot.byte_offset);
      info.refresh_info.placement = args_placement_;
      info.refresh_info.args_format_policy = ArgsFormatPolicy::kAddrAll;
      infos.emplace_back(info);
    }
  }
  return SUCCESS;
}

Status CustomTaskInfo::UpdateHostArgs(void *base_addr, size_t mem_size) {
  if (args_refresh_strategy_ == ArgsRefreshStrategy::kAnnotatedArgs) {
    return SUCCESS;
  }
  if (args_refresh_strategy_ != ArgsRefreshStrategy::kUpdateCallback) {
    return SUCCESS;
  }
  GE_ASSERT_NOTNULL(args_update_op_);

  auto *active_mem_base_addr = reinterpret_cast<uint64_t *>(base_addr);
  if (active_mem_base_addr == nullptr || mem_size == 0) {
    GELOGE(FAILED, "active_mem_base_addr is null or mem_size is zero, task_id=%u", task_id_);
    return FAILED;
  }

  std::vector<MemAllocationAndOffset> mem_allocs;
  args_io_addrs_updater_.GetArgsMemAllocationAndOffset(mem_allocs);

  if (mem_allocs.empty()) {
    GELOGE(FAILED, "mem_allocs is empty, no I/O addresses to update, task_id=%u", task_id_);
    return FAILED;
  }

  size_t io_index = 0;
  for (const auto &mem_alloc : mem_allocs) {
    uint64_t allocation_id = mem_alloc.id;
    uint64_t offset = mem_alloc.offset;

    if (allocation_id >= mem_size) {
      GELOGE(FAILED, "allocation_id %" PRIu64 " out-of-bounds (max %" PRIu64 "), io_index=%zu, task_id=%u",
             allocation_id, mem_size - 1, io_index, task_id_);
      return FAILED;
    }

    uint64_t new_addr = active_mem_base_addr[allocation_id] + offset;

    gert::Tensor *tensor = nullptr;
    if (io_index < input_count_) {
      input_data_addrs_[io_index] = new_addr;
      auto *chain = eager_context_holder_.context_->MutableInput(io_index);
      if (chain != nullptr) {
        tensor = chain->GetPointer<gert::Tensor>();
      }
    } else if (io_index < input_count_ + output_count_) {
      size_t output_index = io_index - input_count_;
      output_data_addrs_[output_index] = new_addr;
      auto *chain = eager_context_holder_.context_->GetOutput(output_index);
      if (chain != nullptr) {
        tensor = chain->GetPointer<gert::Tensor>();
      }
    }

    if (tensor != nullptr) {
      tensor->MutableTensorData().SetAddr(reinterpret_cast<void *>(new_addr), nullptr);
      const bool is_input = io_index < input_count_;
      GELOGI(
          "UpdateHostArgs: op_name=%s, io_index=%zu, %s[%zu], "
          "allocation_id=%" PRIu64 ", offset=%" PRIu64 ", new_addr=0x%" PRIx64,
          op_desc_->GetName().c_str(), io_index, is_input ? "input" : "output",
          is_input ? io_index : io_index - input_count_, allocation_id, offset, new_addr);
    }

    io_index++;
  }

  auto *ctx = reinterpret_cast<gert::UpdateArgsContext *>(eager_context_holder_.context_);
  graphStatus ret = args_update_op_->UpdateHostArgs(ctx);
  if (ret != GRAPH_SUCCESS) {
    GELOGE(FAILED, "Operator UpdateHostArgs failed, task_id=%u", task_id_);
    return FAILED;
  }

  GE_ASSERT_SUCCESS(UpdateCustomDumpAddrs(input_data_addrs_, output_data_addrs_));

  GELOGD("UpdateHostArgs succeeded, task_id=%u, updated %zu I/O addresses", task_id_, io_index);
  return SUCCESS;
}

Status CustomTaskInfo::InitArgsIoAddrsUpdater() {
  ArgsIoAddrsUpdater::OpInfo op_info{op_desc_->GetName(), op_desc_->GetType()};

  if (args_update_op_ != nullptr) {
    std::vector<uint64_t> logical_addrs;
    logical_addrs.insert(logical_addrs.end(), input_data_addrs_.begin(), input_data_addrs_.end());
    logical_addrs.insert(logical_addrs.end(), output_data_addrs_.begin(), output_data_addrs_.end());

    std::vector<uint64_t> mem_types;
    mem_types.insert(mem_types.end(), input_mem_types_.begin(), input_mem_types_.end());
    mem_types.insert(mem_types.end(), output_mem_types_.begin(), output_mem_types_.end());

    GE_ASSERT_SUCCESS(
        args_io_addrs_updater_.Init(davinci_model_->GetLogicalMemAllocation(), logical_addrs, mem_types, op_info));
    GELOGI("ArgsUpdater operator stored: %s", op_desc_->GetName().c_str());
  }

  return SUCCESS;
}

REGISTER_TASK_INFO(MODEL_TASK_CUSTOM_KERNEL, CustomTaskInfo);
}  // namespace ge
