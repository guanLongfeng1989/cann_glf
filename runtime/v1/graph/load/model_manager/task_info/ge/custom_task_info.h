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
#include "exe_graph/runtime/args_update_sinkable_op.h"  // Mode B support
#include "exe_graph/runtime/eager_op_execution_context.h"

namespace ge {
using aclrtFuncHandle = void *;
using rtStream = void *;
class CustomTaskInfo : public TaskInfo {
 public:
  CustomTaskInfo() = default;
  ~CustomTaskInfo() override {
    davinci_model_ = nullptr;
  }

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

  // Mode A: AnnotatedKernelArgs
  ge::graphStatus DoLaunchKernel(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                                  gert::AnnotatedKernelArgs &args,
                                  gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream);

  // Mode B: KernelArgs
  ge::graphStatus DoLaunchKernel(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                                  const gert::KernelArgs &args,
                                  gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream);

  void SaveSlotDescs(const std::vector<gert::ArgSlotDesc> &descs);

bool IsModeA() const { return !slot_descs_.empty(); }
  
  bool IsModeB() const { return args_update_op_ != nullptr; }
  
ArgsUpdateSinkableOp* GetArgsUpdateOp() const { return args_update_op_; }
   
   graphStatus UpdateHostArgs(uint64_t* active_mem_base_addr, size_t size);
   
   size_t GetArgsSize() const { return args_size_; }
   
   uint32_t GetSegmentId() const { return segment_id_; }
   
   uint64_t GetHostArgsAddr() const { return host_args_addr_; }
   
   uint64_t GetDeviceArgsAddr() const { return device_args_addr_; }

 private:
  void UpdateIoAndWorkspaceAddrs(const IowAddrs &iow_addrs);

  Status ConstructCustomKernelContextInputsOutputs(const ge::OpDescPtr &op_desc,
                                                   std::vector<std::unique_ptr<uint8_t[]>> &inputs,
                                                   std::vector<std::unique_ptr<uint8_t[]>> &outputs) const;
  
  // 内部实现（Mode A/B共用）
  ge::graphStatus DoLaunchKernelImpl(gert::aclrtFuncHandle func_handle, uint32_t num_blocks,
                                      const void *args_data, size_t args_size,
                                      gert::aclrtLaunchKernelCfg *cfg, gert::rtStream stream);
  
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
  ArgsUpdateSinkableOp *args_update_op_ = nullptr;  // Mode B: operator pointer (nullptr if not Mode B)
  size_t input_count_ = 0;  // Input count for I/O address update
  size_t output_count_ = 0;  // Output count for I/O address update
  uint64_t host_args_addr_ = 0;
  uint64_t device_args_addr_ = 0;
  uint32_t segment_id_ = 0;
  size_t args_size_ = 0;
  std::unique_ptr<gert::KernelLauncher> kernel_launcher_;
  gert::KernelArgs kernel_args_host_;   // Mode B: host args for UpdateHostArgs
  gert::KernelArgs kernel_args_device_; // Mode B: device args for H2D destination
};
 }  // namespace ge
#endif  // CANN_GRAPH_ENGINE_EAGER_TASK_INFO_H
