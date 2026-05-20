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

#include "common/checker.h"
#include "graph/debug/ge_util.h"
#include "common/tbe_handle_store/tbe_handle_store.h"
#include "graph/load/model_manager/model_manager.h"
#include "graph/load/model_manager/model_utils.h"
#include "graph/load/model_manager/va_pool_manager.h"
#include "graph/manager/graph_var_manager.h"
#include "graph/utils/node_utils.h"
#include "graph/custom_op_factory.h"
#include "graph/custom_op.h"
#include "graph/load/model_manager/sink_only_allocator.h"
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "exe_graph/runtime/update_args_context.h"
#include "graph/load/model_manager/task_info/ge/sink_op_args_handler.h"
#include "framework/runtime/args_handler.h"

namespace ge {

namespace {
bool IsInputDescValid(const ge::GeTensorDesc &input_desc, size_t &invalid_index_num) {
  if (input_desc.IsValid() != ge::GRAPH_SUCCESS) {
    if (invalid_index_num < std::numeric_limits<size_t>::max()) {
      invalid_index_num++;
    }
    return false;
  }
  return true;
}

void GetStorageShape(const ge::GeTensorDesc &input_desc, gert::StorageShape &storage_shape) {
  const auto &dims = input_desc.GetShape().GetDims();
  GELOGI("shape is %s", input_desc.GetShape().ToString().c_str());
  for (const auto &dim : dims) {
    (void)storage_shape.MutableOriginShape().AppendDim(dim);
    (void)storage_shape.MutableStorageShape().AppendDim(dim);
  }
}
std::vector<void *> GetHoldersRawPtr(const std::vector<std::unique_ptr<uint8_t[]>> &holders) {
  std::vector<void *> holderRawPtr;
  holderRawPtr.reserve(holders.size());
  for (const auto &holder : holders) {
    (void)holderRawPtr.emplace_back(holder.get());
  }
  return holderRawPtr;
}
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
  for (size_t i = 0UL; i < input_data_addrs_.size(); i++) {
    task_run_param.parsed_input_addrs.push_back({input_data_addrs_[i], input_mem_types_[i], false, {0}});
  }
  for (size_t i = 0UL; i < output_data_addrs_.size(); i++) {
    task_run_param.parsed_output_addrs.push_back({output_data_addrs_[i], output_mem_types_[i], false, {0}});
  }
  for (size_t i = 0UL; i < workspace_addrs_.size(); i++) {
    task_run_param.parsed_workspace_addrs.push_back({workspace_addrs_[i], workspace_mem_types_[i], false, {0}});
  }
  const auto mem_size = input_data_addrs_.size() + output_data_addrs_.size() + workspace_addrs_.size();
  task_run_param.args_descs.push_back(
      {static_cast<int64_t>(MemSizeAlign(mem_size, sizeof(uintptr_t))), args_placement_});
  GELOGI(
       "Get args size[%u] of op[%s], is known node[%d], task_type: %d, placement: %d.",
       mem_size, op_desc_->GetName().c_str(),
       static_cast<int32_t>(davinci_model->IsFeatureBaseRefreshable()), static_cast<int32_t>(static_cast<ModelTaskType>(task_def.type())),
       args_placement_);
  return SUCCESS;
}

Status CustomTaskInfo::Init(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                                 const PisToArgs &args, const PisToPersistentWorkspace &persistent_workspace,
                                 const IowAddrs &iow_addrs) {
  GE_CHECK_NOTNULL(davinci_model);
  GE_CHECK_NOTNULL(op_desc_);
  GELOGI("CustomTaskInfo Init Start, op: %s", op_desc_->GetNamePtr());

  (void)persistent_workspace;
  davinci_model_ = davinci_model;
  GE_CHK_STATUS_RET_NOLOG(SetStream(task_def.stream_id(), davinci_model_->GetStreamList()));

  UpdateIoAndWorkspaceAddrs(iow_addrs);
  GE_ASSERT_TRUE((args[static_cast<size_t>(args_placement_)].dev_addr != 0U),
                 "[Check][Param] Op:%s, dev addr is nullptr.", op_desc_->GetName().c_str());
  auto mem_block_manager_allocator = davinci_model_->GetAllocator();
  sink_only_allocator_ = ComGraphMakeShared<gert::memory::SinkOnlyAllocator>();
  sink_only_allocator_->SetAllocator(mem_block_manager_allocator);

  GELOGI("CustomTaskInfo Init Success, node: %s, logic stream id: %u, stream: %p.",
    op_desc_->GetName().c_str(), task_def.stream_id(), stream_);
  return SUCCESS;
}

void CustomTaskInfo::UpdateIoAndWorkspaceAddrs(const IowAddrs &iow_addrs) {
  for (size_t i = 0UL; i < input_data_addrs_.size(); i++) {
    input_data_addrs_[i] = (iow_addrs.input_logic_addrs.empty())
                           ? input_data_addrs_[i] : iow_addrs.input_logic_addrs[i].logic_addr;
    input_mem_types_[i] = (iow_addrs.input_logic_addrs.empty())
                          ? input_mem_types_[i] : iow_addrs.input_logic_addrs[i].memory_type;
  }

  for (size_t i = 0UL; i < output_data_addrs_.size(); i++) {
    output_data_addrs_[i] = (iow_addrs.output_logic_addrs.empty())
                            ? output_data_addrs_[i] : iow_addrs.output_logic_addrs[i].logic_addr;
    output_mem_types_[i] = (iow_addrs.output_logic_addrs.empty())
                           ? output_mem_types_[i] : iow_addrs.output_logic_addrs[i].memory_type;
  }

  for (size_t i = 0UL; i < workspace_addrs_.size(); i++) {
    workspace_addrs_[i] = (iow_addrs.workspace_logic_addrs.empty())
                          ? workspace_addrs_[i] : iow_addrs.workspace_logic_addrs[i].logic_addr;
    workspace_mem_types_[i] = (iow_addrs.workspace_logic_addrs.empty())
                              ? workspace_mem_types_[i] : iow_addrs.workspace_logic_addrs[i].memory_type;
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
    const size_t instance_index = i - invalid_index_num;
    GE_ASSERT_TRUE((input_data_addrs_.size() > instance_index),
                   "instance_index %zu is invalid, %zu - %zu, total input size %zu",
                   instance_index, i, invalid_index_num, input_data_addrs_.size() );
    gert::TensorAddress address = ValueToPtr(input_data_addrs_[instance_index]);
    std::unique_ptr<uint8_t[]> tensor_holder = ge::ComGraphMakeUnique<uint8_t[]>(sizeof(gert::Tensor));
    GE_ASSERT_NOTNULL(tensor_holder, "Create context holder inputs failed.");
    new (tensor_holder.get())
        gert::Tensor(storage_shape, {input_desc->GetOriginFormat(), input_desc->GetFormat(), {}},
                     gert::kOnDeviceHbm, input_desc->GetDataType(), address);
    (void)inputs.emplace_back(std::move(tensor_holder));
  }
  for (size_t i = 0UL; i < op_desc->GetOutputsSize(); i++) {
    gert::StorageShape storage_shape;
    auto output_desc = op_desc->MutableOutputDesc(i);
    GE_ASSERT_NOTNULL(output_desc);
    GetStorageShape(*output_desc, storage_shape);
    GE_ASSERT_TRUE((output_data_addrs_.size() > i),
                   "output index %zu is invalid, total output size %zu", i, output_data_addrs_.size() );
    gert::TensorAddress address = ValueToPtr(output_data_addrs_[i]);
    std::unique_ptr<uint8_t[]> tensor_holder = ge::ComGraphMakeUnique<uint8_t[]>(sizeof(gert::Tensor));
    GE_ASSERT_NOTNULL(tensor_holder, "Create context holder outputs failed.");
    new (tensor_holder.get())
        gert::Tensor(storage_shape, {output_desc->GetOriginFormat(), output_desc->GetFormat(), {}},
                     gert::kOnDeviceHbm, output_desc->GetDataType(), address);
    (void)outputs.emplace_back(std::move(tensor_holder));
  }
  return SUCCESS;
}

Status CustomTaskInfo::Distribute() {
  GE_ASSERT_NOTNULL(op_desc_);
  GELOGI("CustomTaskInfo Distribute Start, op: %s", op_desc_->GetName().c_str());
  const TaskProfGuarder prof_guarder(this);

  AscendString op_type(op_desc_->GetType().c_str());
  auto custom_op_ptr = CustomOpFactory::CreateOrGetCustomOp(op_type);
  GE_ASSERT_NOTNULL(custom_op_ptr);

  args_update_op_ = dynamic_cast<ArgsUpdateSinkableOp*>(custom_op_ptr);
   if (args_update_op_ != nullptr) {
    GELOGI("Mode B operator detected: %s", op_desc_->GetName().c_str());
  }

  std::vector<std::unique_ptr<uint8_t[]>> inputs_holder;
  std::vector<std::unique_ptr<uint8_t[]>> outputs_holder;
  GE_ASSERT_SUCCESS(ConstructCustomKernelContextInputsOutputs(op_desc_, inputs_holder, outputs_holder));

  args_handler_ = std::make_unique<SinkOpArgsHandler>(this);
  std::vector<void*> additional_inputs = {sink_only_allocator_.get(), stream_, args_handler_.get()};

  std::vector<void*> additional_outputs;
  additional_outputs.push_back(&ws_vec_);
  additional_outputs.push_back(&ws_addr_vec_);

  eager_context_holder_ = gert::KernelRunContextBuilder()
      .Inputs(GetHoldersRawPtr(inputs_holder))
      .Inputs(additional_inputs)
      .Outputs(GetHoldersRawPtr(outputs_holder))
      .Outputs(additional_outputs)
      .Build(op_desc_);
  auto eager_context = reinterpret_cast<gert::EagerOpExecutionContext *>(eager_context_holder_.context_);
  auto *eager_execute_op_ptr = dynamic_cast<ge::EagerExecuteOp*>(custom_op_ptr);
  if (eager_execute_op_ptr == nullptr) {
    GELOGW("%s is custom op but did not implement EagerExecuteOp", eager_context->GetNodeType());
    return ge::GRAPH_FAILED;
  }
  GE_ASSERT_SUCCESS(eager_execute_op_ptr->Execute(eager_context));

  GE_ASSERT_SUCCESS(InitArgsIoAddrsUpdater());

  PopulateVaPoolArgsInfo();

  input_count_ = input_data_addrs_.size();
  output_count_ = output_data_addrs_.size();

  GELOGI(
      "CustomTaskInfo Distribute Success, node: %s, stream_id: %u, stream: %p, task_id: %u",
      op_desc_->GetName().c_str(), stream_id_, stream_, task_id_);
  return SUCCESS;
}

Status CustomTaskInfo::Release() {
  rtContext_t ctx = nullptr;
  GE_CHK_RT(rtCtxGetCurrent(&ctx));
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
  const domi::KernelContext& context = kernel_def.context();
  davinci_model_->SaveDfxInfo(context.op_index(), task_def, *this);
}

gert::KernelArgs* CustomTaskInfo::MallocAndSetDevArgsImpl(gert::AnnotatedKernelArgs &args) {
  GE_ASSERT_TRUE(args.GetData() != nullptr && args.GetSize() != 0U && davinci_model_ != nullptr);

  SaveSlotDescs(args.GetSlotDescs());

  auto &va_pool = davinci_model_->GetVaPoolManager();
  AllocationResult result;
  GE_ASSERT_SUCCESS(va_pool.Allocate(args.GetSize(), result));

  std::memcpy(result.host_addr, args.GetData(), args.GetSize());

  gert::KernelArgs host_args;
  host_args.args_data = result.host_addr;
  host_args.args_size = args.GetSize();
  host_args.placement = gert::Placement::kPlacementHost;
  kernel_args_host_vec_.push_back(host_args);

  gert::KernelArgs device_args;
  device_args.args_data = result.va_ptr;
  device_args.args_size = args.GetSize();
  device_args.placement = gert::Placement::kPlacementDevice;
  kernel_args_device_vec_.push_back(device_args);

  segment_id_vec_.push_back(result.segment_id);
  annotated_args_vec_.push_back(&args);

  args_size_ += args.GetSize();

  return &kernel_args_device_vec_.back();
}

gert::KernelArgs* CustomTaskInfo::MallocAndSetDevArgsImpl(void *host_args, size_t args_size) {
  GE_ASSERT_TRUE(host_args != nullptr && args_size != 0U && davinci_model_ != nullptr);

  auto &va_pool = davinci_model_->GetVaPoolManager();
  AllocationResult result;
  GE_ASSERT_SUCCESS(va_pool.Allocate(args_size, result));

  std::memcpy(result.host_addr, host_args, args_size);

  gert::KernelArgs host_args_entry;
  host_args_entry.args_data = result.host_addr;
  host_args_entry.args_size = args_size;
  host_args_entry.placement = gert::Placement::kPlacementHost;
  kernel_args_host_vec_.push_back(host_args_entry);

  gert::KernelArgs device_args;
  device_args.args_data = result.va_ptr;
  device_args.args_size = args_size;
  device_args.placement = gert::Placement::kPlacementDevice;
  kernel_args_device_vec_.push_back(device_args);

  segment_id_vec_.push_back(result.segment_id);
  annotated_args_vec_.push_back(nullptr);

  args_size_ += args_size;

  return &kernel_args_device_vec_.back();
}

const std::vector<gert::KernelArgs>& CustomTaskInfo::GetKernelArgsVec(gert::Placement placement) const {
  if (placement == gert::Placement::kPlacementHost) {
    return kernel_args_host_vec_;
  } else {
    return kernel_args_device_vec_;
  }
}

const std::vector<VaPoolArgsInfo>& CustomTaskInfo::GetVaPoolArgsInfo() const {
  return va_pool_args_info_;
}

void CustomTaskInfo::PopulateVaPoolArgsInfo() {
  for (size_t i = 0U; i < kernel_args_host_vec_.size(); ++i) {
    VaPoolArgsInfo info;
    info.segment_id = segment_id_vec_[i];
    info.args_size = kernel_args_host_vec_[i].args_size;
    info.host_addr = kernel_args_host_vec_[i].args_data;
    info.device_addr = kernel_args_device_vec_[i].args_data;
    va_pool_args_info_.push_back(info);
  }
}

Status CustomTaskInfo::UpdateHostArgs(void* base_addr, size_t mem_size) {
  if (args_update_op_ == nullptr) {
    GELOGE(FAILED, "UpdateHostArgs called on non-Mode B operator, task_id=%u", task_id_);
    return FAILED;
  }
  auto* active_mem_base_addr = reinterpret_cast<uint64_t*>(base_addr);
  graphStatus ret = UpdateHostArgsImpl(active_mem_base_addr, mem_size);
  return (ret == GRAPH_SUCCESS) ? SUCCESS : FAILED;
}

void CustomTaskInfo::SaveSlotDescs(const std::vector<gert::ArgSlotDesc> &descs) {
  slot_descs_ = descs;
}

Status CustomTaskInfo::InitArgsIoAddrsUpdater() {
  ArgsIoAddrsUpdater::OpInfo op_info{op_desc_->GetName(), op_desc_->GetType()};

  if (args_update_op_ != nullptr) {
    std::vector<uint64_t> logical_addrs;
    logical_addrs.insert(logical_addrs.end(), input_data_addrs_.begin(), input_data_addrs_.end());
    logical_addrs.insert(logical_addrs.end(), output_data_addrs_.begin(), output_data_addrs_.end());
    for (const auto &ws_addr : ws_addr_vec_) {
      logical_addrs.push_back(static_cast<uint64_t>(ws_addr));
    }

    std::vector<uint64_t> mem_types;
    mem_types.insert(mem_types.end(), input_mem_types_.begin(), input_mem_types_.end());
    mem_types.insert(mem_types.end(), output_mem_types_.begin(), output_mem_types_.end());
    for (size_t i = 0U; i < ws_addr_vec_.size(); i++) {
      mem_types.push_back(static_cast<uint64_t>(MemoryAppType::kMemoryTypeFix));
    }

    GE_ASSERT_SUCCESS(args_io_addrs_updater_.Init(davinci_model_->GetLogicalMemAllocation(),
                                                   logical_addrs, mem_types, op_info));
    GELOGI("Mode B operator stored: %s", op_desc_->GetName().c_str());
    return SUCCESS;
  }

  if (!slot_descs_.empty()) {
    std::vector<uint64_t> logical_addrs;
    std::vector<uint64_t> mem_types;

    for (const auto &slot : slot_descs_) {
      uint64_t addr = 0U;
      uint64_t mem_type = static_cast<uint64_t>(MemoryAppType::kMemoryTypeFix);

      if (slot.type == gert::ArgSlotType::INPUT) {
        if (slot.io_index >= input_data_addrs_.size()) {
          GELOGE(FAILED, "INPUT slot.io_index(%zu) >= input_data_addrs size(%zu), task_id=%u",
                 slot.io_index, input_data_addrs_.size(), task_id_);
          return FAILED;
        }
        addr = input_data_addrs_[slot.io_index];
        mem_type = input_mem_types_[slot.io_index];
      } else if (slot.type == gert::ArgSlotType::OUTPUT) {
        if (slot.io_index >= output_data_addrs_.size()) {
          GELOGE(FAILED, "OUTPUT slot.io_index(%zu) >= output_data_addrs size(%zu), task_id=%u",
                 slot.io_index, output_data_addrs_.size(), task_id_);
          return FAILED;
        }
        addr = output_data_addrs_[slot.io_index];
        mem_type = output_mem_types_[slot.io_index];
      } else if (slot.type == gert::ArgSlotType::WORKSPACE) {
        if (slot.io_index >= ws_addr_vec_.size()) {
          GELOGE(FAILED, "WORKSPACE slot.io_index(%zu) >= ws_addr_vec size(%zu), task_id=%u",
                 slot.io_index, ws_addr_vec_.size(), task_id_);
          return FAILED;
        }
        addr = static_cast<uint64_t>(ws_addr_vec_[slot.io_index]);
        mem_type = static_cast<uint64_t>(MemoryAppType::kMemoryTypeFix);
      }

      logical_addrs.push_back(addr);
      mem_types.push_back(mem_type);
    }

    GE_ASSERT_SUCCESS(args_io_addrs_updater_.Init(davinci_model_->GetLogicalMemAllocation(),
                                                   logical_addrs, mem_types, op_info));
    GELOGI("Mode A ArgsIoAddrsUpdater initialized: %zu slots", slot_descs_.size());
  }

  return SUCCESS;
}

Status CustomTaskInfo::GetTaskArgsRefreshInfos(std::vector<TaskArgsRefreshInfo> &infos) {
  if (slot_descs_.empty() || kernel_args_host_vec_.empty()) {
    infos.clear();
    return SUCCESS;
  }

  std::vector<MemAllocationAndOffset> mem_allocs;
  args_io_addrs_updater_.GetArgsMemAllocationAndOffset(mem_allocs);

  if (mem_allocs.size() != slot_descs_.size()) {
    GELOGE(FAILED, "mem_allocs size(%zu) != slot_descs size(%zu), task_id=%u",
           mem_allocs.size(), slot_descs_.size(), task_id_);
    return FAILED;
  }

  args_io_addrs_updater_.GenArgsRefreshInfos(infos, 0, ArgsPlacement::kArgsPlacementHbm);

  if (!kernel_args_host_vec_.empty() && !kernel_args_device_vec_.empty()) {
    uint64_t host_args_addr = reinterpret_cast<uint64_t>(kernel_args_host_vec_[0].args_data);
    uint64_t device_args_addr = reinterpret_cast<uint64_t>(kernel_args_device_vec_[0].args_data);
    for (size_t i = 0U; i < infos.size(); i++) {
      infos[i].args_host_addr = host_args_addr + infos[i].args_offset;
      infos[i].args_device_addr = device_args_addr + infos[i].args_offset;

      GELOGI("[GetTaskArgsRefreshInfos] slot[%zu]: id=%u, mem_offset=0x%" PRIx64 ", "
             "args_offset=%zu, args_host=0x%" PRIx64 ", args_dev=0x%" PRIx64,
             i, infos[i].id, infos[i].offset, infos[i].args_offset,
             infos[i].args_host_addr, infos[i].args_device_addr);
    }
  }

  return SUCCESS;
}

graphStatus CustomTaskInfo::UpdateHostArgsImpl(uint64_t* active_mem_base_addr, size_t size) {
  if (args_update_op_ == nullptr) {
    GELOGE(GRAPH_FAILED, "UpdateHostArgs called on non-Mode B operator, task_id=%u", task_id_);
    return GRAPH_FAILED;
  }

  if (active_mem_base_addr == nullptr || size == 0) {
    GELOGE(GRAPH_FAILED, "active_mem_base_addr is null or size is zero, task_id=%u", task_id_);
    return GRAPH_FAILED;
  }

  std::vector<MemAllocationAndOffset> mem_allocs;
  args_io_addrs_updater_.GetArgsMemAllocationAndOffset(mem_allocs);

  if (mem_allocs.empty()) {
    GELOGE(GRAPH_FAILED, "mem_allocs is empty, no I/O addresses to update, task_id=%u", task_id_);
    return GRAPH_FAILED;
  }

  size_t io_index = 0;
  for (const auto &mem_alloc : mem_allocs) {
    uint64_t allocation_id = mem_alloc.id;
    uint64_t offset = mem_alloc.offset;

    if (allocation_id >= size) {
      GELOGE(GRAPH_FAILED, "allocation_id %lu out-of-bounds (max %lu), io_index=%zu, task_id=%u",
             allocation_id, size - 1, io_index, task_id_);
      return GRAPH_FAILED;
    }

    uint64_t new_addr = active_mem_base_addr[allocation_id] + offset;

    gert::Tensor* tensor = nullptr;
    if (io_index < input_count_) {
      auto* chain = eager_context_holder_.context_->MutableInput(io_index);
      if (chain != nullptr) {
        tensor = chain->GetPointer<gert::Tensor>();
      }
    } else if (io_index < input_count_ + output_count_) {
      size_t output_index = io_index - input_count_;
      auto* chain = eager_context_holder_.context_->GetOutput(output_index);
      if (chain != nullptr) {
        tensor = chain->GetPointer<gert::Tensor>();
      }
    }

    if (tensor != nullptr) {
      tensor->MutableTensorData().SetAddr(reinterpret_cast<void*>(new_addr), nullptr);
      GELOGI("UpdateHostArgs: io_index=%zu, allocation_id=%lu, offset=%lu, new_addr=0x%lx",
             io_index, allocation_id, offset, new_addr);
    }

    io_index++;
  }

  auto* ctx = reinterpret_cast<gert::UpdateArgsContext*>(eager_context_holder_.context_);
  graphStatus ret = args_update_op_->UpdateHostArgs(ctx);

  if (ret != GRAPH_SUCCESS) {
    GELOGE(ret, "Operator UpdateHostArgs failed, task_id=%u", task_id_);
    return ret;
  }

  GELOGD("UpdateHostArgs succeeded, task_id=%u, updated %zu I/O addresses", task_id_, io_index);
  return GRAPH_SUCCESS;
}

REGISTER_TASK_INFO(MODEL_TASK_CUSTOM_KERNEL, CustomTaskInfo);
}  // namespace ge