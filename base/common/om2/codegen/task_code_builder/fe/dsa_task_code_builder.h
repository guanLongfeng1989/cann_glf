/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_FE_DSA_TASK_CODE_BUILDER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_FE_DSA_TASK_CODE_BUILDER_H_

#include "common/om2/codegen/task_code_builder/task_code_builder.h"

namespace ge {

struct DsaSqeSemantic {
  // SQE scalar fields (filled in Contribute from DSATaskDef, aligns with v1 InitSqe)
  uint8_t sqe_type{0U};
  uint8_t start{0U};
  uint8_t distribution_type{0U};
  uint8_t data_type{0U};
  uint8_t alg_type{0U};
  uint8_t param_vld_bitmap{0U};
  uint8_t param_addr_val_bitmap{0U};

  // Seed: addr mode uses input_addrs_[1], immediate mode stores seed_value
  uint64_t seed_value{0U};
  bool seed_is_addr{false};
  // Random count: addr mode uses input_addrs_[0], immediate mode stores random_count_value
  uint64_t random_count_value{0U};
  bool random_count_is_addr{false};
  // Input1 for HBM workspace: addr mode uses input_addrs_[2], immediate mode stores input1_value
  uint64_t input1_value{0U};
  bool input1_is_addr{false};
  // Input2 for HBM workspace: addr mode uses input_addrs_[3], immediate mode stores input2_value
  uint64_t input2_value{0U};
  bool input2_is_addr{false};
};

struct DsaTaskData {
  uint32_t sqe_type, sqe_size, stream_id; uint8_t dump_flag;
  uint32_t start, distribution_type, data_type, alg_type;
  uint32_t param_vld_bitmap, param_addr_val_bitmap;
  uint64_t seed_value; bool seed_is_addr;
  uint64_t random_count_value; bool random_count_is_addr;
  uint64_t input1_value; bool input1_is_addr;
  uint64_t input2_value; bool input2_is_addr;
  uint32_t hbm_table_index, hbm_args_size;
  uint32_t idx_output, idx_state, idx_seed, idx_count;
  uint32_t idx_input1, idx_input2;
  bool state_from_workspace;
  bool has_input2{true};
  uint32_t task_type;
  std::vector<uint8_t> sqe_raw_data;
};

struct DsaBuildData {
  std::vector<OpArgDesc> ordered_args;
  DsaTaskData task_data;
};

class DSATaskCodeBuilder : public TaskCodeBuilder {
 public:
  static constexpr const char *kDispatchFuncName = "DispatchDsa";
  static constexpr uint32_t kDispatchType = 19;
  using TaskCodeBuilder::TaskCodeBuilder;
  Status Contribute(TaskSemanticContributeContext &context) override;
  Status RenderDistHelper(std::vector<DeclNode *> &items) override;
  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;
  std::string GetFuncName() const override;
  Status RenderOpDefTableFields(std::vector<std::pair<std::string, Arg>> &fields) override;

 private:
  DsaBuildData &GetBuildData();
  DsaBuildData build_data_;
  ModelTaskType task_type_{ModelTaskType::MODEL_TASK_NOP};
  Status InitSqe(const domi::DSATaskDef &dsa_task);
  Status InitHbmArgsTable(TaskSemanticContributeContext &context);
  void RenderSqeAddrFields(const VarRef &sqe_var, std::vector<BodyItem> &items);
  void RenderSqeVarFields(const VarRef &sqe_var, std::vector<BodyItem> &items);
  void RenderHbmArgsCopy(const VarRef &sqe_var, std::vector<BodyItem> &items);
  void BuildIoArgsVars(std::vector<Arg> &io_args_vars, std::vector<BodyItem> &items);
  void RenderAddrLowHigh(const ExprRef &sqe_attr_low, const ExprRef &sqe_attr_high,
                         const std::string &addr_expr, std::vector<BodyItem> &items) const;

  DsaSqeSemantic dsa_sqe_;

  // Address semantics
  std::vector<AddrSemantic> input_addrs_;
  std::vector<AddrSemantic> output_addrs_;
  std::vector<AddrSemantic> workspace_addrs_;

  // HBM args table entry (for IO refresh)
  std::optional<ArgsTableEntrySemantic> hbm_entry_;
  uint64_t hbm_args_len_{0U};
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_FE_DSA_TASK_CODE_BUILDER_H_
