/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_FE_CMO_TASK_CODE_BUILDER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_FE_CMO_TASK_CODE_BUILDER_H_

#include "common/om2/codegen/task_code_builder/task_code_builder.h"
#include "rt_external.h"

namespace ge {
struct CmoBuildData {
  std::vector<OpArgDesc> ordered_args;
  uint32_t qos{0U}, part_id{0U}, pmg{0U}, cmo_type{0U}, op_code{0U};
  uint32_t num_inner{0U}, num_outer{0U}, logic_id{0U}, length_inner{0U};
  uint32_t strider_outer{0U}, strider_inner{0U}, stream_id{0U};
  uint64_t source_addr{0U};
};

class CmoTaskCodeBuilder : public TaskCodeBuilder {
  static constexpr const char *kDispatchFuncName = "DispatchCmo";
  static constexpr OpDispatchType::Value kDispatchType = OpDispatchType::DISPATCH_CMO;

 public:
  using TaskCodeBuilder::TaskCodeBuilder;
  Status Contribute(TaskSemanticContributeContext &context) override;
  Status RenderDistHelper(std::vector<DeclNode *> &items) override;
  std::string GetFuncName() const override;
  Status RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields) override;

 private:
  Status AssembleBuildData();
  CmoBuildData build_data_;
  rtCmoTaskInfo_t cmo_task_info_{};
  AddrSemantic source_addr_{};
};

}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_FE_CMO_TASK_CODE_BUILDER_H_
