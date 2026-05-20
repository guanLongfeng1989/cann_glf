/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cmo_task_code_builder.h"

#include "common/om2/codegen/task_code_builder_factory.h"
#include "common/om2/codegen/om2_model_utils.h"
#include "common/ge_common/debug/ge_log.h"

namespace ge {
Status CmoTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  GE_ASSERT_NOTNULL(context.runtime);

  const domi::CmoTaskDef &cmo_task_def = context.task_def.cmo_task();

  cmo_semantic_.cmo_type = static_cast<uint16_t>(cmo_task_def.cmo_type());
  cmo_semantic_.logic_id = cmo_task_def.logic_id();
  cmo_semantic_.op_code = static_cast<uint16_t>(cmo_task_def.op_code());
  cmo_semantic_.qos = static_cast<uint8_t>(cmo_task_def.qos());
  cmo_semantic_.part_id = static_cast<uint8_t>(cmo_task_def.part_id());
  cmo_semantic_.pmg = static_cast<uint8_t>(cmo_task_def.pmg());
  cmo_semantic_.num_inner = static_cast<uint16_t>(cmo_task_def.num_inner());
  cmo_semantic_.num_outer = static_cast<uint16_t>(cmo_task_def.num_outer());
  cmo_semantic_.length_inner = cmo_task_def.length_inner();
  cmo_semantic_.strider_outer = cmo_task_def.strider_outer();
  cmo_semantic_.strider_inner = cmo_task_def.strider_inner();

  uint64_t logical_mem_type = 0U;
  AddrSemantic addr_node;
  GE_ASSERT_SUCCESS(Om2ModelUtils::GetRtAddress(context, static_cast<uintptr_t>(cmo_task_def.source_addr()),
                                                logical_mem_type, addr_node, true, 0U));

  cmo_semantic_.source_addr = static_cast<uint64_t>(addr_node.mem_offset);

  GELOGI(
      "CmoTaskCodeBuilder: cmo_type[%u], logic_id[%u], op_code[%u], qos[%u], part_id[%u], pmg[%u], "
      "num_inner[%u], num_outer[%u], length_inner[%u], source_addr[0x%" PRIx64
      "], "
      "strider_outer[%u], strider_inner[%u], stream_id[%u]",
      cmo_semantic_.cmo_type, cmo_semantic_.logic_id, cmo_semantic_.op_code, cmo_semantic_.qos, cmo_semantic_.part_id,
      cmo_semantic_.pmg, cmo_semantic_.num_inner, cmo_semantic_.num_outer, cmo_semantic_.length_inner,
      cmo_semantic_.source_addr, cmo_semantic_.strider_outer, cmo_semantic_.strider_inner, header_.stream_id);

  return SUCCESS;
}

Status CmoTaskCodeBuilder::RenderDistribution(std::vector<BodyItem> &items) {
  items.push_back(
      ast_.Comment("============================= " + header_.op_name + " (CMO) ==============================="));

  items.push_back(ast_.VarDecl(
      "rtCmoTaskInfo_t", "cmo_info",
      ast_.InitList({ast_.StaticCast("uint16_t", cmo_semantic_.cmo_type), ast_.UInt(cmo_semantic_.logic_id),
                     ast_.StaticCast("uint8_t", cmo_semantic_.qos), ast_.StaticCast("uint8_t", cmo_semantic_.part_id),
                     ast_.StaticCast("uint8_t", cmo_semantic_.pmg), ast_.StaticCast("uint16_t", cmo_semantic_.op_code),
                     ast_.StaticCast("uint16_t", cmo_semantic_.num_inner),
                     ast_.StaticCast("uint16_t", cmo_semantic_.num_outer), ast_.UInt(cmo_semantic_.length_inner),
                     ast_.ULong(cmo_semantic_.source_addr), ast_.UInt(cmo_semantic_.strider_outer),
                     ast_.UInt(cmo_semantic_.strider_inner)})));

  auto cmo_info_var = ast_.Var("rtCmoTaskInfo_t", "cmo_info");
  items.push_back(ChkStatus(ast_.Call(
      "KernelCmoTaskDistribute", {cmo_info_var, stream_list_[static_cast<int>(header_.stream_id)], ast_.UInt(0)})));

  return SUCCESS;
}

Status CmoTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto cmo_info = ast_.Var("rtCmoTaskInfo_t", "cmo_info");
  auto stream = ast_.Var("aclrtStream", "stream");
  auto flag = ast_.Var("uint32_t", "flag");

  auto inputs = ast_.Var("std::array<uintptr_t, 3U>", "inputs");
  items.push_back(ast_.DefineFunction(
      "KernelCmoTaskDistribute", {cmo_info, stream, flag}, "aclError",
      {ast_.VarDecl(inputs,
                    ast_.InitList({ast_.ReinterpretCast("uintptr_t", cmo_info.Addr()),
                                   ast_.ReinterpretCast("uintptr_t", stream), ast_.StaticCast("uintptr_t", flag)})),
       ChkRt(RtGeneralCtrl(inputs[0].Addr(), ast_.StaticCast("uint32_t", 3), ast_.StaticCast("uint32_t", 1))),
       ast_.Return("ACL_SUCCESS")}));

  return SUCCESS;
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_CMO, CmoTaskCodeBuilder);
}  // namespace ge