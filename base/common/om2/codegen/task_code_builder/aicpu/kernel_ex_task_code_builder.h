/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_AICPU_KERNEL_EX_TASK_CODE_BUILDER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_AICPU_KERNEL_EX_TASK_CODE_BUILDER_H_

#include "common/om2/codegen/om2_aicpu_ext_info_handler.h"
#include "common/om2/codegen/task_code_builder/task_code_builder.h"

namespace ge {
struct KernelExBuildData {
  std::vector<OpArgDesc> ordered_args;
  uint32_t block_dim{0U}, stream_id{0U}, func_idx{0U}, tf_session_func_idx{0U};
  uint32_t args_table_idx{0U}, num_io_addrs{0U};
  uint32_t deploy_type{0U}, mem_type{0U}, memcpy_kind{0U};
  uint32_t schedule_mode{0U}, block_dim_offset{0U};
  uint32_t is_block_task_prefetch{0U}, time_out{0U};
  std::string engine_type;
  uint32_t task_type{0U};
  std::vector<uint8_t> args_blob, task_info_blob, ext_info_blob;
};

class KernelExTaskCodeBuilder : public TaskCodeBuilder {
 public:
  using TaskCodeBuilder::TaskCodeBuilder;
  static constexpr const char *kDispatchFuncName = "DispatchKernelEx";
  static constexpr uint32_t kDispatchType = 20;
  std::string GetFuncName() const override { return kDispatchFuncName; }
  Status RenderDistHelper(std::vector<DeclNode *> &items) override;
  Status Contribute(TaskSemanticContributeContext &context) override;
  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;
  Status RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields) override;

  KernelExBuildData &GetBuildData();
  KernelExBuildData build_data_;
private:
  static std::string SerializeBytesToOctalString(const std::vector<uint8_t> &buffer);
  Status InitIowAddrRefreshInfo(uint64_t current_offset);
  Status InitLaunchInfo(const TaskSemanticContributeContext &context);
  Status InitTaskExtInfo(const TaskSemanticContributeContext &context);
  Status InitTaskExInfo(const TaskSemanticContributeContext &context);
  Status InitArgsTableInfo(const TaskSemanticContributeContext &context);
  Expr *BuildLaunchConfigExpr(const LaunchConfigSemantic &launch_config, Arg is_data_dump = {}) const;
  VarRef AppendLaunchConfigSetup(size_t op_index, std::vector<BodyItem> &items, Arg is_data_dump = {}) const;
  FunctionDef *BuildAssembleTfAicpuArgs() const;
  FunctionDef *BuildTfAicpuKernelTaskDistribute() const;
  FunctionDef *BuildAssembleTfAicpuExSessionIdInfo() const;
  FunctionDef *BuildAssembleTfAicpuExKernelIdInfo() const;
  FunctionDef *BuildAssembleTfAicpuExWorkSpaceAddrInfo() const;
  FunctionDef *BuildAssembleTfAicpuExInputOutputAddrInfo() const;
  FunctionDef *BuildAssembleTfAicpuExExtInfo() const;

  KernelTaskSemantic semantic_;
  rtMemType_t mem_type_{RT_MEMORY_HBM};
  int32_t deploy_type_flag_{0};
  aclrtMemcpyKind memcpy_kind_{ACL_MEMCPY_HOST_TO_DEVICE};
  std::string task_def_kernel_ex_args_;
  size_t task_def_kernel_ex_args_size_;
  std::string task_def_kernel_ex_task_info_;
  size_t task_def_kernel_ex_task_info_size_;
  std::string task_def_kernel_ex_ext_info_;
  size_t task_def_kernel_ex_ext_info_size_;
  size_t ext_info_len_;
  uint8_t *ext_info_;
  std::vector<uint8_t> ext_info_buffer_;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_AICPU_KERNEL_EX_TASK_CODE_BUILDER_H_
