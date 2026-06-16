/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_RTS_CMO_ADDR_TASK_CODE_BUILDER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_RTS_CMO_ADDR_TASK_CODE_BUILDER_H_

#include "common/om2/codegen/task_code_builder/task_code_builder.h"
#include "graph/args_format_desc.h"

namespace ge {
struct CmoAddrBuildData {
  std::vector<OpArgDesc> ordered_args;
  uint32_t args_size{0U}, align_offset{0U}, cmo_op_code{0U};
  uint32_t stream_id{0U}, args_table_idx{0U};
  uint32_t io_offset{0U}, num_io_addrs{0U};
  bool io_refresh{false};
};

class CmoAddrTaskCodeBuilder : public TaskCodeBuilder {
 public:
  using TaskCodeBuilder::TaskCodeBuilder;
  std::string GetFuncName() const override;
  Status Contribute(TaskSemanticContributeContext &context) override;
  static constexpr const char *kDispatchFuncName = "DispatchCmoAddr";
  static constexpr uint32_t kDispatchType = 18U;
  Status RenderDistHelper(std::vector<DeclNode *> &items) override;
  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;
  Status RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields) override;

 private:
  CmoAddrBuildData &GetBuildData();
  CmoAddrBuildData build_data_;
  Status BuildOrderedArgs(TaskSemanticContributeContext &context, const AddrSemantic &src_addr_node);
  void AppendOrderedArgValue(const AddrSemantic &semantic, uint64_t current_host_offset);
  Status CollectIoAddrVars(std::vector<BodyItem> &items, std::vector<Arg> &args_vars);
  void RenderCustomValueWriteback(std::vector<BodyItem> &items);
  std::string BuildAutoArgsFormat(const TaskSemanticContributeContext &context) const;

  std::string args_format_str_;
  std::vector<ArgDesc> arg_descs_;
  std::vector<AddrSemantic> ordered_arg_values_;

  // + ------------ + --------- + ------- + --- +
  // | align_offset | io_offset | src | |64B |
  // + ------------ + --------- + ------- + --- +
  //                |<- args_size_    ->|
  // + ------------ + --------- + ------- + --- +
  // |<-          total_args_size_         ->|

  std::vector<size_t> arg_sizes_;
  size_t args_size_{0U};
  size_t align_offset_{0U};
  size_t io_offset_{0U};
  size_t total_args_size_{0U};
  uint32_t cmo_op_code_{0U};
  std::optional<ArgsTableEntrySemantic> entry_;
  std::vector<CustomValueEntry> custom_values_;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_RTS_CMO_ADDR_TASK_CODE_BUILDER_H_
