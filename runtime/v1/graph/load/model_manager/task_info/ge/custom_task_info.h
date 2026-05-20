/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_GRAPH_ENGINE_EAGER_TASK_INFO_H
#define CANN_GRAPH_ENGINE_EAGER_TASK_INFO_H

#include "graph/args_format_desc.h"
#include "graph/op_desc.h"
#include "graph/def_types.h"
#include "graph/load/model_manager/task_info/task_info.h"
#include "graph/load/model_manager/task_info/args_format/args_format_utils.h"
#include "graph/load/model_manager/task_info/args_io_addrs_updater.h"
#include "graph/ge_context.h"
#include "graph/utils/attr_utils.h"
#include "framework/omg/parser/parser_types.h"
#include "framework/common/types.h"
#include "graph/load/model_manager/sink_only_allocator.h"
#include "register/op_tiling_registry.h"
#include "exe_graph/runtime/annotated_kernel_args.h"
#include "graph/custom_op.h"
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "framework/runtime/args_handler.h"

namespace ge {
using aclrtFuncHandle = void *;
using rtStream = void *;
class SinkOpArgsHandler;
class CustomTaskInfo : public TaskInfo {
  friend class SinkOpArgsHandler;
 public:
  CustomTaskInfo() = default;
  ~CustomTaskInfo() override { davinci_model_ = nullptr; }

  Status ParseTaskRunParam(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                           TaskRunParam &task_run_param) override;

  Status Init(const domi::TaskDef &task_def, DavinciModel *const davinci_model, const PisToArgs &args = {},
              const PisToPersistentWorkspace &persistent_workspace = {},
              const IowAddrs &iow_addrs = {{}, {}, {}}) override;

  Status Distribute() override;

Status Release() override;

uint32_t GetTaskID() const override {
  return task_id_;
}

uint32_t GetStreamId() const override {
  return stream_id_;
}

void PostProcess(const domi::TaskDef &task_def) override;

int64_t ParseOpIndex(const domi::TaskDef &task_def) const override;

Status GetTaskArgsRefreshInfos(std::vector<TaskArgsRefreshInfo> &infos) override;

  void SaveSlotDescs(const std::vector<gert::ArgSlotDesc> &descs);

bool IsModeA() const { return !slot_descs_.empty(); }
  
  bool IsModeB() const { return args_update_op_ != nullptr; }
  
  ArgsUpdateSinkableOp* GetArgsUpdateOp() const { return args_update_op_; }
    
  const std::vector<VaPoolArgsInfo>& GetVaPoolArgsInfo() const override;
  
  const std::vector<ArgsAllocationResult>& GetArgsAllocationResults() const override {
    return args_allocation_results_;
  }
  
  bool NeedArgsRefresh() const override { return args_update_op_ != nullptr; }
  
  Status UpdateHostArgs(void* base_addr, size_t mem_size) override;
    
  size_t GetArgsSize() const { return args_size_; }

  const std::vector<gert::KernelArgs>& GetKernelArgsVec(gert::Placement placement) const;

private:
   void UpdateIoAndWorkspaceAddrs(const IowAddrs &iow_addrs);

   Status ConstructCustomKernelContextInputsOutputs(const ge::OpDescPtr &op_desc,
                                                    std::vector<std::unique_ptr<uint8_t[]>> &inputs,
                                                    std::vector<std::unique_ptr<uint8_t[]>> &outputs) const;
   
   Status InitArgsIoAddrsUpdater();
   
   gert::KernelArgs* MallocAndSetDevArgsImpl(gert::AnnotatedKernelArgs &args);
   
   gert::KernelArgs* MallocAndSetDevArgsImpl(void *host_args, size_t args_size);
   
   void PopulateVaPoolArgsInfo();
   
   graphStatus UpdateHostArgsImpl(uint64_t* active_mem_base_addr, size_t size);
  
  DavinciModel *davinci_model_{};
  uint32_t task_id_{0U};
  uint32_t stream_id_{0U};
  OpDescPtr op_desc_;

  ArgsPlacement args_placement_{ArgsPlacement::kArgsPlacementHbm};
  std::vector<uint64_t> input_data_addrs_;
  std::vector<uint64_t> output_data_addrs_;
  std::vector<uint64_t> workspace_addrs_;
  std::vector<uint64_t> input_mem_types_;
  std::vector<uint64_t> output_mem_types_;
  std::vector<uint64_t> workspace_mem_types_;
  gert::KernelContextHolder eager_context_holder_{};
  std::shared_ptr<gert::memory::SinkOnlyAllocator> sink_only_allocator_;

  ArgsIoAddrsUpdater args_io_addrs_updater_;
  std::vector<gert::ArgSlotDesc> slot_descs_;
  ArgsUpdateSinkableOp *args_update_op_ = nullptr;
  size_t input_count_ = 0;
  size_t output_count_ = 0;
  std::unique_ptr<gert::ArgsHandler> args_handler_;
  std::vector<gert::KernelArgs> kernel_args_host_vec_;
  std::vector<gert::KernelArgs> kernel_args_device_vec_;
  std::vector<ArgsAllocationResult> args_allocation_results_;
  std::vector<gert::AnnotatedKernelArgs*> annotated_args_vec_;
  size_t args_size_ = 0;
  std::vector<void *> ws_vec_;
  std::vector<uintptr_t> ws_addr_vec_;
std::vector<VaPoolArgsInfo> va_pool_args_info_;
  std::vector<uint32_t> segment_id_vec_;
};
}  // namespace ge
#endif  // CANN_GRAPH_ENGINE_EAGER_TASK_INFO_H
