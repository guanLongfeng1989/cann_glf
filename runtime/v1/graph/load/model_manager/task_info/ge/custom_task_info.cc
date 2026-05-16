/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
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
#include "graph/load/model_manager/task_info/ge/sink_op_kernel_launcher.h"
#include "framework/runtime/kernel_launcher.h"

namespace ge {

CustomTaskInfo::~CustomTaskInfo() {
  davinci_model_ = nullptr;
}

}  // namespace ge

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
// inputs layout is input tensors
std::vector<void *> GetHoldersRawPtr(const std::vector<std::unique_ptr<uint8_t[]>> &holders) {
  std::vector<void *> holderRawPtr;
  holderRawPtr.reserve(holders.size());
  for (const auto &holder : holders) {
    (void)holderRawPtr.emplace_back(holder.get());
  }
  return holderRawPtr;
}
}

namespace ge {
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
  // todo: model args manager功能适配完毕后, 此处新增input_data_addrs_和iow_addrs.input_logic_addrs相等的校验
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
    // init tensor address, if can not get const tensor input, set it to nullptr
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

  // Mode B detection before Context construction
  auto* args_update_op = dynamic_cast<ArgsUpdateSinkableOp*>(custom_op_ptr);
  std::vector<std::unique_ptr<uint8_t[]>> inputs_holder;
  std::vector<std::unique_ptr<uint8_t[]>> outputs_holder;
  GE_ASSERT_SUCCESS(ConstructCustomKernelContextInputsOutputs(op_desc_, inputs_holder, outputs_holder));

  std::vector<void *> ws_vec;

  // Construct Context with AdditionalInput placeholders
std::vector<void*> additional_inputs;
 kernel_launcher_ = std::make_unique<SinkOpKernelLauncher>(this);
 if (args_update_op != nullptr) {
     // Mode B: kKernelLauncher only (no ArgsMemoryInfo placeholder)
     additional_inputs = {sink_only_allocator_.get(), stream_,
                          kernel_launcher_.get()};
     GELOGI("Mode B operator detected: %s", op_desc_->GetName().c_str());
   } else {
     // Mode A: kKernelLauncher only
     additional_inputs = {sink_only_allocator_.get(), stream_,
                          kernel_launcher_.get()};
   }
 
   // AdditionalOutputs: workspace + kernel_args (Mode B only)
   std::vector<void*> additional_outputs;
   additional_outputs.push_back(&ws_vec);
   if (args_update_op != nullptr) {
     additional_outputs.push_back(&kernel_args_host_);
     additional_outputs.push_back(&kernel_args_device_);
   }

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

  // Init ArgsIoAddrsUpdater after Execute (slot_descs_ filled for Mode A)
  ArgsIoAddrsUpdater::OpInfo op_info{op_desc_->GetName(), op_desc_->GetType()};
  
  // Get workspace address from ws_vec (filled by Execute's MallocWorkSpace calls)
  uint64_t workspace_addr = 0U;
  if (!ws_vec.empty()) {
    workspace_addr = reinterpret_cast<uint64_t>(ws_vec.front());
  }

  if (args_update_op != nullptr) {
    // Mode B: ArgsIoAddrsUpdater for allocation mapping only (no refresh)
    std::vector<uint64_t> logical_addrs;
    logical_addrs.insert(logical_addrs.end(), input_data_addrs_.begin(), input_data_addrs_.end());
    logical_addrs.insert(logical_addrs.end(), output_data_addrs_.begin(), output_data_addrs_.end());
    if (workspace_addr != 0U) {
      logical_addrs.push_back(workspace_addr);
    }

    std::vector<uint64_t> mem_types;
    mem_types.insert(mem_types.end(), input_mem_types_.begin(), input_mem_types_.end());
    mem_types.insert(mem_types.end(), output_mem_types_.begin(), output_mem_types_.end());
    if (workspace_addr != 0U) {
      mem_types.push_back(static_cast<uint64_t>(MemoryAppType::kMemoryTypeFix));
    }

    GE_ASSERT_SUCCESS(args_io_addrs_updater_.Init(davinci_model_->GetLogicalMemAllocation(),
                                                   logical_addrs, mem_types, op_info));
    args_update_op_ = args_update_op;
    GELOGI("Mode B operator stored: %s", op_desc_->GetName().c_str());
  } else if (!slot_descs_.empty()) {
    // Mode A: ArgsIoAddrsUpdater for framework auto-refresh, ordered by slot_descs_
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
        addr = workspace_addr;
        mem_type = static_cast<uint64_t>(MemoryAppType::kMemoryTypeFix);
      }

      logical_addrs.push_back(addr);
      mem_types.push_back(mem_type);
    }

    GE_ASSERT_SUCCESS(args_io_addrs_updater_.Init(davinci_model_->GetLogicalMemAllocation(),
                                                   logical_addrs, mem_types, op_info));
    GELOGI("Mode A ArgsIoAddrsUpdater initialized: %zu slots", slot_descs_.size());
  }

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

// Mode A: AnnotatedKernelArgs
ge::graphStatus CustomTaskInfo::DoLaunchKernel(gert::aclrtFuncHandle func_handle,
                                                  uint32_t num_blocks,
                                                  gert::AnnotatedKernelArgs &args,
                                                  gert::aclrtLaunchKernelCfg *cfg,
                                                  gert::rtStream stream) {
  GE_ASSERT_NOTNULL(args.GetData());
  GE_ASSERT_TRUE(args.GetSize() > 0U);
  
  // 提取buffer并保存slot_descs（Mode A特有）
  SaveSlotDescs(args.GetSlotDescs());
  
  return DoLaunchKernelImpl(func_handle, num_blocks, args.GetData(), 
                             args.GetSize(), cfg, stream);
}

// Mode B: KernelArgs
ge::graphStatus CustomTaskInfo::DoLaunchKernel(gert::aclrtFuncHandle func_handle,
                                                  uint32_t num_blocks,
                                                  const gert::KernelArgs &args,
                                                  gert::aclrtLaunchKernelCfg *cfg,
                                                  gert::rtStream stream) {
  GE_ASSERT_NOTNULL(args.args_data);
  GE_ASSERT_TRUE(args.args_size > 0U);
  
  return DoLaunchKernelImpl(func_handle, num_blocks, args.args_data, 
                             args.args_size, cfg, stream);
}

// 内部实现（Mode A/B共用）
ge::graphStatus CustomTaskInfo::DoLaunchKernelImpl(gert::aclrtFuncHandle func_handle,
                                                      uint32_t num_blocks,
                                                      const void *args_data,
                                                      size_t args_size,
                                                      gert::aclrtLaunchKernelCfg *cfg,
                                                      gert::rtStream stream) {
  GE_ASSERT_NOTNULL(davinci_model_);
  GE_ASSERT_NOTNULL(func_handle);
  GE_ASSERT_NOTNULL(args_data);
  GE_ASSERT_TRUE(args_size > 0U);

  auto &va_pool = davinci_model_->GetVaPoolManager();
  AllocationResult result;
  Status st = va_pool.Allocate(args_size, result);
  if (st != SUCCESS) {
    return static_cast<ge::graphStatus>(st);
  }

  host_args_addr_ = reinterpret_cast<uint64_t>(result.host_addr);
  device_args_addr_ = reinterpret_cast<uint64_t>(result.va_ptr);
  segment_id_ = result.segment_id;
  args_size_ = args_size;

  std::memcpy(result.host_addr, args_data, args_size);

  // Mode B: 填充KernelArgs到AdditionalOutput
  if (args_update_op_ != nullptr) {
    kernel_args_host_.args_data = result.host_addr;
    kernel_args_host_.args_size = args_size;
    kernel_args_host_.placement = gert::Placement::kPlacementHost;
    
    kernel_args_device_.args_data = result.va_ptr;
    kernel_args_device_.args_size = args_size;
    kernel_args_device_.placement = gert::Placement::kPlacementDevice;

    auto* eager_context = reinterpret_cast<gert::EagerOpExecutionContext*>(eager_context_holder_.context_);
    if (eager_context != nullptr) {
      const auto compute_node_info = eager_context->GetComputeNodeInfo();
      if (compute_node_info != nullptr) {
        size_t additional_output_start = static_cast<size_t>(compute_node_info->GetOutputsNum());
        size_t kernel_args_host_index = additional_output_start +
            static_cast<size_t>(gert::EagerOpExecutionContext::AdditionalOutputIndex::kKernelArgsHost);
        auto* chain_args_host = eager_context_holder_.context_->GetOutput(kernel_args_host_index);
        if (chain_args_host != nullptr) {
          chain_args_host->Set(&kernel_args_host_, nullptr);
        }
        
        size_t kernel_args_device_index = additional_output_start +
            static_cast<size_t>(gert::EagerOpExecutionContext::AdditionalOutputIndex::kKernelArgsDevice);
        auto* chain_args_device = eager_context_holder_.context_->GetOutput(kernel_args_device_index);
        if (chain_args_device != nullptr) {
          chain_args_device->Set(&kernel_args_device_, nullptr);
        }
      }
    }
  }

  auto ret = aclrtLaunchKernelV2(func_handle, num_blocks, result.va_ptr, args_size,
                                 static_cast<aclrtLaunchKernelCfg*>(cfg), stream);
  if (ret != ACL_SUCCESS) {
    GELOGE(FAILED, "aclrtLaunchKernelV2 failed, ret=%d", ret);
    return ge::GRAPH_FAILED;
  }

  return ge::GRAPH_SUCCESS;
}

void CustomTaskInfo::SaveSlotDescs(const std::vector<gert::ArgSlotDesc> &descs) {
  slot_descs_ = descs;
}

Status CustomTaskInfo::GetTaskArgsRefreshInfos(std::vector<TaskArgsRefreshInfo> &infos) {
  if (slot_descs_.empty()) {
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

  // Generate base refresh infos (id, offset, args_offset from ArgsIoAddrsUpdater)
  args_io_addrs_updater_.GenArgsRefreshInfos(infos, 0, ArgsPlacement::kArgsPlacementHbm);

  // Fix args_host_addr, args_device_addr using args_offset
  for (size_t i = 0U; i < infos.size(); i++) {
    infos[i].args_host_addr = host_args_addr_ + infos[i].args_offset;
    infos[i].args_device_addr = device_args_addr_ + infos[i].args_offset;

    GELOGI("[GetTaskArgsRefreshInfos] slot[%zu]: id=%u, mem_offset=0x%" PRIx64 ", "
           "args_offset=%zu, args_host=0x%" PRIx64 ", args_dev=0x%" PRIx64,
           i, infos[i].id, infos[i].offset, infos[i].args_offset,
           infos[i].args_host_addr, infos[i].args_device_addr);
  }

  return SUCCESS;
}

graphStatus CustomTaskInfo::UpdateHostArgs(uint64_t* active_mem_base_addr, size_t size) {
  if (args_update_op_ == nullptr) {
    GELOGE(GRAPH_FAILED, "UpdateHostArgs called on non-Mode B operator, task_id=%u", task_id_);
    return GRAPH_FAILED;
  }

  if (active_mem_base_addr == nullptr || size == 0) {
    GELOGE(GRAPH_FAILED, "active_mem_base_addr is null or size is zero, task_id=%u", task_id_);
    return GRAPH_FAILED;
  }

  // Step 1: Get MemAllocationAndOffset for all I/O
  std::vector<MemAllocationAndOffset> mem_allocs;
  args_io_addrs_updater_.GetArgsMemAllocationAndOffset(mem_allocs);

  if (mem_allocs.empty()) {
    GELOGE(GRAPH_FAILED, "mem_allocs is empty, no I/O addresses to update, task_id=%u", task_id_);
    return GRAPH_FAILED;
  }

  // Step 2: Update I/O addresses in Context
  // mem_allocs layout: [input_addrs][output_addrs][workspace_addr(optional)]
  size_t io_index = 0;
  for (const auto &mem_alloc : mem_allocs) {
    uint64_t allocation_id = mem_alloc.id;
    uint64_t offset = mem_alloc.offset;

    if (allocation_id >= size) {
      GELOGE(GRAPH_FAILED, "allocation_id %lu out-of-bounds (max %lu), io_index=%zu, task_id=%u",
             allocation_id, size - 1, io_index, task_id_);
      return GRAPH_FAILED;
    }

    // Calculate new address
    uint64_t new_addr = active_mem_base_addr[allocation_id] + offset;

    // Update Context I/O addresses
    // Context stores Tensor objects, need to update Tensor's internal address
    if (io_index < input_count_) {
      // Update input address
      auto* chain = eager_context_holder_.context_->MutableInput(io_index);
      if (chain != nullptr) {
        auto* tensor = chain->GetPointer<gert::Tensor>();
        if (tensor != nullptr) {
          gert::TensorData new_tensor_data(reinterpret_cast<void*>(new_addr));
          tensor->SetData(std::move(new_tensor_data));
          GELOGD("UpdateHostArgs: input io_index=%zu, allocation_id=%lu, offset=%lu, new_addr=0x%lx",
                 io_index, allocation_id, offset, new_addr);
        } else {
          GELOGW("UpdateHostArgs: input tensor nullptr, io_index=%zu, skip update", io_index);
        }
      } else {
        GELOGW("UpdateHostArgs: input chain nullptr, io_index=%zu, skip update", io_index);
      }
    } else if (io_index < input_count_ + output_count_) {
      // Update output address
      size_t output_index = io_index - input_count_;
      auto* chain = eager_context_holder_.context_->GetOutput(output_index);
      if (chain != nullptr) {
        auto* tensor = chain->GetPointer<gert::Tensor>();
        if (tensor != nullptr) {
          gert::TensorData new_tensor_data(reinterpret_cast<void*>(new_addr));
          tensor->SetData(std::move(new_tensor_data));
          GELOGD("UpdateHostArgs: output io_index=%zu (output_index=%zu), allocation_id=%lu, offset=%lu, new_addr=0x%lx",
                 io_index, output_index, allocation_id, offset, new_addr);
        } else {
          GELOGW("UpdateHostArgs: output tensor nullptr, output_index=%zu, skip update", output_index);
        }
      } else {
        GELOGW("UpdateHostArgs: output chain nullptr, output_index=%zu, skip update", output_index);
      }
    } else {
      // Workspace - address is fixed, skip update
      GELOGD("UpdateHostArgs: workspace io_index=%zu, allocation_id=%lu, offset=%lu, skip address update",
             io_index, allocation_id, offset);
    }

    io_index++;
  }

  // Step 3: Cast Context to UpdateArgsContext and call operator's UpdateHostArgs
  auto* ctx = reinterpret_cast<gert::UpdateArgsContext*>(eager_context_holder_.context_);
  graphStatus ret = args_update_op_->UpdateHostArgs(ctx);

  if (ret != GRAPH_SUCCESS) {
    GELOGE(ret, "Operator UpdateHostArgs failed, task_id=%u, operator will terminate refresh", task_id_);
    return ret;
  }

  GELOGD("UpdateHostArgs succeeded, task_id=%u, updated %zu I/O addresses", task_id_, io_index);
  return GRAPH_SUCCESS;
}


REGISTER_TASK_INFO(MODEL_TASK_CUSTOM_KERNEL, CustomTaskInfo);
}  // namespace ge
