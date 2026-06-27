/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_HCCL_HCCL_TASK_CODE_BUILDER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_HCCL_HCCL_TASK_CODE_BUILDER_H_

#include "common/om2/codegen/task_code_builder/task_code_builder.h"
#include "common/om2/codegen/om2_model_utils.h"
#include "common/opskernel/ge_task_info.h"

namespace ge {
class HcclTaskCodeBuilder : public TaskCodeBuilder {
 public:
  using TaskCodeBuilder::TaskCodeBuilder;
  Status RenderDistribution(std::vector<BodyItem> &items) override;
  Status RenderDistHelper(std::vector<DeclNode *> &items) override;
  Status Contribute(TaskSemanticContributeContext &context) override;
  Status RenderInitResource(std::vector<BodyItem> &items) override;
  Status RenderReleaseResource(std::vector<BodyItem> &items) override;
  Status RenderDispatchOpCaseBody(std::vector<BodyItem> &items) override;
  Status RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields, uint32_t dispatch_type) override;
  bool SupportsTableDriven() const override;
  ModelTaskType GetTaskType() const override;
  OpDefBuildData GetOpDefBuildData() const override;
  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;

 private:
  Status ResolveTaskAddrs(TaskSemanticContributeContext &context);
  Status AssembleBuildData();
  std::vector<OpArgBuildData> BuildOrderedArgs() const;
  std::vector<BodyItem> BuildDispatchSetup(const VarRef &op, const VarRef &ctx);
  BodyItem BuildDispatchLoop(const VarRef &op, const VarRef &ctx);
  std::vector<BodyItem> BuildDistribution(const VarRef &op, const VarRef &ctx);
  std::string SerializeBytesToOctalString(const std::vector<uint8_t> &buffer) const;

  // 编译期提取的静态数据（供 RenderInitResource）
  std::string hccl_type_;
  std::string input_name_;
  int32_t data_type_{0};
  int32_t reduce_op_{0};
  int64_t count_{0};
  int64_t root_id_{0};
  uint64_t workspace_mem_size_{0U};
  std::vector<int64_t> dims_;
  std::vector<int32_t> input_zero_copy_flags_;
  std::vector<int32_t> output_zero_copy_flags_;
  bool support_zero_copy_{false};
  uint32_t hccl_qos_cfg_{0U};

  // 编译期提取的编址元数据（供 GetOpDefBuildData + RenderOpDefTableFields）
  std::string op_kernel_lib_name_;
  std::string op_type_name_;
  std::vector<uint8_t> private_def_data_;
  uint32_t task_id_{0U};
  int64_t used_stream_num_{0};
  std::vector<int64_t> attached_stream_ids_;
  bool has_overflow_{false};
  bool is_collective_comm_{false};

  // 地址语义
  std::vector<AddrSemantic> input_addrs_;
  std::vector<AddrSemantic> output_addrs_;
  std::vector<AddrSemantic> workspace_addrs_;
  ArgsTableEntrySemantic hccl_args_entry_;
  bool has_args_table_entry_{false};

  ModelTaskType task_type_{ModelTaskType::MODEL_TASK_HCCL};
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_HCCL_HCCL_TASK_CODE_BUILDER_H_
